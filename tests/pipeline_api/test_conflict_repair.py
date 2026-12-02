"""Schedule first, then repair what the tile maps say conflicts (``pipeline.plans``).

``P.schedule`` proposes tilings, reads the conflicts off their tile maps, asks the second
pass for a repair once per conflict whatever the tiling, and keeps the tilings that have
one and build. Lowering does none of this. CPU only (``test_search_*`` also run the update
search).
"""

from collections import Counter

import cleave
import cleave.lang as cl
from cleave import pipeline as P
from cleave.frontend import trace
from cleave.ir.update_rule import Repair, show
from cleave.pipeline import plans as plans_module
from cleave.pipeline import update as update_module
from cleave.pipeline.superopt import GraphSet
from cleave.pipeline.update import engine
from tests import _explicit_softmax as X
from tests.update._programs import (l2_normalized, mean_shifted, rms_normalized, sum_normalized,
                                    sum_shifted)

ROW = dict(H=32, SQ=64, D=64)
TOPK = 100000


def scheduled(fn, shapes, topk=TOPK):
    graphs = GraphSet.identity(trace(fn, shapes, cl.f16))
    return graphs, P.schedule(graphs, P.ScheduleConfig(topk=topk))


def counting(monkeypatch) -> list:
    """Every conflict the engine is run for from here on (no memo, no store)."""
    ran = []
    real = engine.run

    def run(flat_graph, conflict, recipe, **kw):
        ran.append((conflict.full, tuple(conflict.loops)))
        return real(flat_graph, conflict, recipe, **kw)

    monkeypatch.setattr(engine, "run", run)
    monkeypatch.setattr(update_module, "_DERIVED", {})
    return ran


def test_lowering_looks_for_no_conflict():
    """A lowered graph says how to build itself again and nothing else: no search ran, and
    nothing on it or its nodes names a conflict."""
    (graph,) = list(GraphSet.identity(trace(X.flash_attention, dict(ROW, SKV=1024), cl.f16)))
    (ir,) = plans_module.lower(graph)
    assert ir.update_recipe.kind == "identity"
    assert not hasattr(ir, "derivations")
    assert not any(hasattr(n, "repair") for n in ir.nodes)


def test_search_one_search_serves_every_tiling_of_a_conflict(monkeypatch, tmp_path):
    """Twelve tilings of attention at 256 keys loop under the max, each with the same
    conflict at another step: the second pass runs once, and each carries its repair."""
    ran = counting(monkeypatch)
    with cleave.Session(cache_root=tmp_path):  # an empty store: the search has to run
        _, plans = scheduled(X.flash_attention, dict(ROW, SKV=256))
    looped = [p for p in plans if p.tile.conflicts]
    assert (len(plans), len(looped)) == (16, 12)
    assert len(ran) == 1
    steps = Counter(p.tile.conflicts[0].step for p in looped)
    assert steps == {32: 4, 64: 4, 128: 4}
    (repair,) = {p.tile.repairs[p.tile.conflicts[0].full] for p in looped}  # one for all
    assert isinstance(repair, Repair) and [show(u) for _, u in repair.updates] == [
        "max(a, r)", "(r + (a * exp((m - m'))))", "(r + (a * exp((m - m'))))"]
    assert plans.rejected == Counter()


def test_search_the_repair_of_a_conflict_does_not_depend_on_the_extents(monkeypatch, tmp_path):
    """The key of a conflict has no extents and no tiles in it: 4096 keys ask for the
    repair 256 keys found."""
    ran = counting(monkeypatch)
    with cleave.Session(cache_root=tmp_path):  # an empty store: the search has to run
        _, short = scheduled(X.flash_attention, dict(ROW, SKV=256))
        _, long = scheduled(X.flash_attention, dict(ROW, SKV=4096))
    assert len(ran) == 1
    assert long and all(p.tile.conflicts for p in long)  # a 4096-key row never fits one tile
    a = next(p for p in short if p.tile.conflicts).tile
    b = long[0].tile
    assert a.repairs[a.conflicts[0].full].key == b.repairs[b.conflicts[0].full].key


def test_search_a_conflict_without_a_repair_rejects_its_tilings_and_says_why():
    """A mean shift has no update. Its tilings that walk the row are rejected with the
    engine's reason; those that hold the row whole have no conflict and stay."""
    _, plans = scheduled(mean_shifted, dict(R=64, C=256, D=64))
    assert plans and not any(p.tile.conflicts for p in plans)
    assert plans.refused == []
    (reason, count), = plans.rejected.items()
    assert reason.startswith("g0 solo main: ") and "no update of " in reason
    assert "within 5 ops reproduces the flat graph on its prefixes" in reason and count > 0
    assert "tilings rejected: " in plans.summary()


def test_search_a_row_too_long_for_one_tile_has_no_plan_without_a_repair():
    _, plans = scheduled(mean_shifted, dict(R=64, C=4096, D=64))
    assert len(plans) == 0
    reasons = {r.reason for r in plans.refused}
    assert len(reasons) == 1
    (reason,) = reasons
    assert reason.startswith("ScheduleRejected: no tiling candidates (")
    assert " rejected: " in reason and "no update of " in reason


def test_search_programs_that_are_not_attention_are_repaired_the_same_way():
    """A carried sum, an L1 and an L2 norm and an RMS norm with its eps in front of the
    contraction over their dim: at 4096 columns every tiling loops, and every one is
    repaired with the update the second pass found for that program."""
    expected = {
        sum_shifted: ["(a + r)", "(r + (a * exp((m - m'))))", "(r + (a * exp((m - m'))))"],
        sum_normalized: ["(a + r)", "(r + (a * (m / m')))"],
        l2_normalized: ["(a + r)", "(r + (a * sqrt((m / m'))))"],
        rms_normalized: ["(a + r)", "(r + (a * (rsqrt(m') / rsqrt(m))))"],
    }
    for fn, updates in expected.items():
        _, plans = scheduled(fn, dict(R=64, C=4096, D=64))
        assert plans and plans.rejected == Counter(), fn.__name__
        found = {tuple(show(u) for _, u in p.tile.repairs[c.full].updates)
                 for p in plans for c in p.tile.conflicts}
        assert found == {tuple(updates)}, fn.__name__


def test_topk_counts_the_plans_that_stay():
    """The cut is taken after the repair: with the first tilings rejected, ``topk`` plans
    still come back, all of them built."""
    graphs = GraphSet.identity(trace(X.flash_attention, dict(ROW, SKV=1024), cl.f16))
    every = P.schedule(graphs, P.ScheduleConfig(topk=TOPK))
    turned_down = {every[i].label.split(" ", 4)[-1] for i in range(3)}
    hints = {"accept": lambda cand: plans_module.describe_tile(cand) not in turned_down}
    four = P.schedule(graphs, P.ScheduleConfig(topk=4, hints=hints))
    assert len(four) == 4
    assert [p.label.split(" ", 4)[-1] for p in four] == [
        p.label.split(" ", 4)[-1] for p in every[3:7]]
