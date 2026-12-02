"""Conflicts whose bigger tile is not a max's, through the same path as a softmax's (CPU).

A conflict is a tiling whose tile maps disagree: a reduction held whole against a loop that
walks its dim (``schedule.conflicts``); which op that reduction is plays no part in finding
it, in searching the updates of its loop or in building the loop. Here it is a sum:

* ``exp(y - sum(y))``: the row sum and the value matmul loop under the sum of the row. The
  same search finds the same repair as for a max, ``a * exp(m - m')``, the same tests
  confirm it, and the loop carries the sum (from zero, its ``carry_init``, folded by its own
  op, ``a + r``) next to them;
* its traced order: two conflicts, and no update reproduces either (the value matmul reads
  the finished row sum; the exp it reads changes with the first sum);
* ``(x / sum(x)) @ v``: the update divides by the running sum, ``a * (m / m') + r``. The test
  is random, so it cannot tell that a running sum may be zero where the finished one is not
  (the kernel would then divide by zero where the program does not): that is the price of
  testing instead of proving, the one the first pass pays for the program's own divisions;
* ``(x / |x|) @ v``: a norm in front of the contraction over its own dim, repaired by
  ``a * sqrt(m / m') + r``. Its test data divides by zero in the field now and then (a
  running sum of squares that is zero in a residue): those elements are skipped in that
  residue, and the rule is found whatever the draw;
* ``exp(y - mean(y))``: no rule. On a prefix of ``n`` elements the mean is the sum over
  ``n``, which no update over the value before and after the step gives.

``test_search_*`` run the superoptimizer first.
"""

import time
from collections import Counter

import pytest

pytest.importorskip("torch")

from cleave.ir.graph_utils import graph_tiers
from cleave.ir.ops import ReduceSum
from cleave.ir.update_rule import conflict_key, rescaled, show
from cleave.pipeline import plans
from cleave.pipeline.update import engine
from cleave.schedule.repair import sites
from cleave.schedule.tiling import schedule_kernel

from ._attention import FACTOR
from ._programs import (conflicts, derivation, identity, l2_normalized, lowered, mean_shifted,
                        searched, sum_normalized, sum_shifted, the_conflict)

ROWS = tuple(dict(R=64, C=256, D=64).items())
SUM = ("add", "a", "r")  # a sum folds its tile in by its own op
NO_UPDATE = "no update of {} within 5 ops reproduces the flat graph on its prefixes"


def _graph(graphs, tail):
    (graph,) = [g for g in graphs if g.summary().endswith(tail)]
    return graph


def _key_step(cand):
    (step,) = {int(x) for v in cand.rstep_map.values() for x in (v or {}).values()}
    return step


def tilings(ir):
    """``(tilings kept, reasons of the others)`` as the pipeline searches ``ir``: the
    second pass is asked for every conflict a tiling shows."""
    reasons = Counter()
    return plans._search(ir, 1000, False, None, reasons), reasons


def test_search_a_sum_in_front_of_its_sums_is_carried_by_their_loop():
    _, graphs = searched(sum_shifted, ROWS)
    (ir,) = plans.lower(_graph(graphs, "sum>matmul>div"))
    conflict = the_conflict(ir)
    full = next(n for n in ir.nodes if n.name == conflict.full)
    assert type(full) is ReduceSum and len(conflict.loops) == 2
    kept, reasons = tilings(ir)
    assert not reasons
    (d,) = ir.derivations
    record = d.record()
    assert (record.full, record.loops) == (full.name, conflict.loops)
    assert record.updates == ((full.name, SUM),) + tuple(
        (acc, rescaled(FACTOR)) for acc in record.loops)
    assert record.factors() == {acc: FACTOR for acc in record.loops}
    assert record.key == conflict_key(ir, full.name, record.loops)
    assert {s: show(u) for s, u in d.chosen.items()} == {
        full.name: "(a + r)", **{acc: "(r + (a * exp((m - m'))))" for acc in record.loops}}

    # every tiling is built: the looped ones carry the sum from zero, the others hold the
    # row whole (they stay candidates next to the looped ones)
    steps = {}
    for cand in kept:
        tiled = schedule_kernel(cand)
        found = sites(tiled)
        step = _key_step(cand)
        steps[step] = bool(found)
        if not found:
            assert not cand.conflicts and not cand.repairs
            continue
        assert cand.repairs == {full.name: record}
        (site,) = found
        assert site.full == full.name and set(site.repaired) == set(record.loops)
        tier = next(t for t, o in graph_tiers(tiled) if o is not None and o.name == site.tier)
        carried = next(n for n in tier.nodes if n.name == full.name)
        assert any(carried is n for n in tier.accum_nodes) and carried.accum_init is None
        assert [n.name for n in tier.lag_nodes] == [f"{full.name}_prev"]
    assert steps == {32: True, 64: True, 128: True, 256: False}


def test_search_the_traced_order_of_a_sum_shift_says_why_twice():
    _, graphs = searched(sum_shifted, ROWS)
    (ir,) = plans.lower(_graph(graphs, "sum>div>matmul"))
    first, second = conflicts(ir)
    assert (first.full, second.full) == ("reduction_1_3", "reduction_1_6")
    assert plans.repair_of(ir, first) == NO_UPDATE.format("mma_8")
    # (every state of the loop is searched, the reduction with the bigger tile first:
    # under the second sum it is that sum itself that has no update, before the matmul is
    # looked at)
    assert plans.repair_of(ir, second) == NO_UPDATE.format("reduction_1_6")
    assert [(d.full, d.refused) for d in ir.derivations] == [
        ("reduction_1_3", NO_UPDATE.format("mma_8")),
        ("reduction_1_6", NO_UPDATE.format("reduction_1_6"))]
    # the tilings that show a conflict are rejected with the reason of the first one they
    # show, and no tiling that is left has a repair
    kept, reasons = tilings(ir)
    assert set(reasons) == {"reduction_1_3: " + NO_UPDATE.format("mma_8")}
    assert kept and all(not cand.conflicts and not cand.repairs for cand in kept)


def test_search_a_division_by_a_running_sum_divides_by_the_running_sum():
    _, graphs = searched(sum_normalized, ROWS)
    (ir,) = plans.lower(_graph(graphs, "sum>div>matmul"))
    conflict = the_conflict(ir)
    t0 = time.perf_counter()
    record = plans.repair_of(ir, conflict)
    assert time.perf_counter() - t0 < 10.0
    (d,) = ir.derivations
    assert not d.refused and d.updates == (
        ("reduction_1_2", SUM), ("mma_4", rescaled(("div", "m", "m'"))))
    assert record == d.record() and record.factors() == {"mma_4": ("div", "m", "m'")}
    kept, reasons = tilings(ir)
    assert not reasons and any(cand.repairs == {"reduction_1_2": record} for cand in kept)
    # the other graph, which divides after the matmul, has no conflict at all
    (other,) = plans.lower(_graph(graphs, "sum>matmul>div"))
    kept, reasons = tilings(other)
    assert kept and not reasons and all(not cand.conflicts for cand in kept)
    assert conflicts(other) == [] and not hasattr(other, "derivations")


def test_a_norm_in_front_of_its_contraction_is_repaired_by_the_ratio_of_its_norms():
    """The value matmul loops under the sum of squares it divides the row by (through its
    square root). Some of its test data divides by zero in a residue; that is skipped there,
    and the rule is the ratio of the norms before and after the step."""
    d = derivation(identity(l2_normalized, dict(R=64, C=256, D=64)))
    assert not d.refused, d.refused
    (acc,) = d.loops
    assert show(d.chosen[acc]) == "(r + (a * sqrt((m / m'))))"
    assert show(d.chosen[d.full]) == "(a + r)"
    cases, _ = engine.reference_data(d.flat)
    *_, excluded = engine.hole_blocks(cases, d.full, acc)
    assert excluded.any() and not (excluded == 3).all()


def test_a_mean_shift_has_no_rule():
    """The conflict is the row sum the mean divides by the dim's extent; on each prefix that
    extent is the prefix's, so no update over the sums before and after the step repairs
    the accumulators."""
    graph = identity(mean_shifted, dict(R=64, C=256, D=64))
    assert sum(type(n).__name__ == "ReduceSum" for n in lowered(graph).nodes) == 2
    d = derivation(graph)
    assert d.refused.startswith("no update of ") and "reproduces the flat graph" in d.refused
