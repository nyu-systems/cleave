"""The pipeline's search keeps the tilings that have a kernel, before the top-k cut (CPU).

For a graph in which a reduction is held whole (the row max of a softmax, the row sum in
front of a value matmul) the policy proposes tilings whose tile maps conflict: a loop walks
the dim under that reduction (``schedule.conflicts``). Such a tiling has a kernel only with
a repair for every conflict of it, and only where the loop can carry it.
``pipeline.plans._search`` hands ``search_tiling`` a ``repair`` callback that asks the
second pass (``plans.repair_of``) and then runs the build itself (``schedule_kernel``):
what it turns down is dropped before the cut, and counted by reason.

The graphs here are lowered as the pipeline lowers them (``plans.lower``: they say how to
be built again), so the second pass is the real one.
"""

from collections import Counter

import pytest

pytest.importorskip("tilelang")
pytest.importorskip("tvm")

import cleave.lang as cl
import cleave.schedule.repair as repair
from cleave import pipeline as P
from cleave.core.errors import ScheduleRejected
from cleave.frontend import trace
from cleave.pipeline import plans
from cleave.pipeline.superopt import GraphSet
from cleave.schedule import search_tiling
from cleave.schedule.policy.default import REGISTER_OPERAND_CONFLICT
from cleave.schedule.tiling import schedule_kernel

from tests import _explicit_softmax as X

SMALL = dict(H=32, SQ=64, SKV=256, D=64)


def _graphs(fn, shapes):
    return GraphSet.identity(trace(fn, shapes, cl.f16))


def _lowered(fn, shapes):
    """The identity graph of ``fn`` as the pipeline lowers it."""
    (graph,) = list(_graphs(fn, shapes))
    (ir,) = plans.lower(graph)
    return ir


@pytest.fixture(scope="module")
def traced():
    """Traced-order attention at S_KV=256: a loop over the keys is under the row max and
    under the row sum, and the second pass has no update for it; only the tilings that
    hold the row whole build."""
    return _lowered(X.traced_attention, SMALL)


@pytest.fixture(scope="module")
def flash():
    """The flash form at S_KV=256: its one conflict (the row max) has a repair."""
    return _lowered(X.flash_attention, SMALL)


# why the 12 tilings of ``traced`` that walk the row are turned down
NO_UPDATE = ("reduce_max_2_5: no update of mma_10 within 5 ops reproduces the flat graph on "
             "its prefixes")


def _kinds(tiles):
    return Counter("looped" if repair.sites(schedule_kernel(t)) else "one tile" for t in tiles)


def test_topk_is_cut_after_the_repair(traced):
    # The policy's own first four all walk the row under the max and the row sum: two
    # conflicts each, no repair, no kernel.
    first = search_tiling(traced, topk=4, repair=lambda cand: True)
    assert len(first) == 4
    for cand in first:
        assert len(cand.conflicts) == 2
        with pytest.raises(ScheduleRejected, match="the tiling has no repair for it"):
            schedule_kernel(cand)
    rejected = Counter()
    tiles = plans._search(traced, 4, False, None, rejected)
    assert len(tiles) == 4 and _kinds(tiles) == {"one tile": 4}
    assert X.NO_RULE in NO_UPDATE and rejected == {NO_UPDATE: 12}


def test_a_user_accept_hint_still_applies(traced):
    asked = []

    def user(cand):
        asked.append(cand)
        return cand.output_tile[-1] == 64

    rejected = Counter()
    tiles = plans._search(traced, 1000, False, {"accept": user}, rejected)
    assert len(tiles) == 2 and {t.output_tile[-1] for t in tiles} == {64}
    assert _kinds(tiles) == {"one tile": 2}
    # The hint is asked first, about every tiling (``emit_config``), and only the 8 it lets
    # through are handed to the repair: 6 of them walk the row and have none.
    assert len(asked) == 16 and sum(bool(cand.conflicts) for cand in asked) == 12
    assert rejected == {NO_UPDATE: 6}


def test_a_bug_inside_the_repair_is_a_refused_graph_that_names_it(flash, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(repair, "assemble", broken)
    with pytest.raises(ScheduleRejected, match="^RuntimeError: boom$"):
        plans._search(flash, 4, False, None)
    planset = P.schedule(_graphs(X.flash_attention, SMALL),
                         P.ScheduleConfig(topk=4, fusion="off"))
    assert len(planset) == 0
    assert [r.reason for r in planset.refused] == ["ScheduleRejected: RuntimeError: boom"]
    assert "1x ScheduleRejected: RuntimeError: boom" in planset.summary()


UNIT_EXTENT = "a unit extent that is not a batch dim"
UNIT_DIM = "a unit dim that is not a batch dim has no tile"
# a tiling that walks the row of a returned softmax: its exp is needed whole by the division
# and a slice at a time by the row sum (``TileDict.unresolved``)
WALKED_ROW = "per iteration"


@pytest.mark.parametrize("fn, shapes, reasons", [
    # 16384 columns: every tiling that walks the row has no kernel (the exp is read by the
    # division, outside the loop), so the row has to be in one block, and the only tiling
    # that holds it there has one row, which no kernel has (a unit extent)
    (X.softmax_rows, dict(R=64, C=16384), (UNIT_EXTENT, WALKED_ROW)),
    # the max has a repair; every tiling would have a value matmul reading one row of the
    # exp's registers
    (X.flash_attention, dict(H=2, SQ=1, SKV=256, D=64), (REGISTER_OPERAND_CONFLICT,)),
    # the row of 64 fits, and the one tiling that holds it has one row
    (X.softmax_rows, dict(R=1, C=64), (UNIT_DIM,)),
], ids=["returned_softmax_long_row", "carried_max_one_query", "returned_softmax_one_row"])
def test_no_candidate_left_says_why(fn, shapes, reasons):
    """A graph with no tiling left is refused once, and the refusal counts the tilings that
    were turned down, by reason."""
    planset = P.schedule(_graphs(fn, shapes), P.ScheduleConfig(topk=16, fusion="off"))
    assert len(planset) == 0
    (refusal,) = planset.refused
    assert isinstance(refusal.error, ScheduleRejected)
    text, head = str(refusal.error), f"{plans.NO_TILING} ("
    assert text.startswith(head) and text.endswith(")"), text
    counted = text[len(head):-1]
    assert counted.split(" rejected: ")[0].isdigit() and "x " in counted, counted
    assert planset.summary().splitlines()[1].startswith(
        f"  refused: 1x ScheduleRejected: {head[:40]}")
    for reason in reasons:
        assert reason in counted, counted


def test_reason_key_folds_bare_numbers_only():
    key = repair.reason_key
    assert key(ScheduleRejected(
        "reduce_max_2_5: the dim it reduces is spread over grid blocks (128 of 4096 per "
        "block); a value")) == ("reduce_max_2_5: the dim it reduces is spread over grid "
                                "blocks (N of N per block); a value")
    assert key(ScheduleRejected(
        "GraphNode_reduction_0_4 runs 1024 iterations but dim 0 of exp_2 is cut into 32 "
        "tiles (128 of 4096)"
    )) == ("GraphNode_reduction_0_4 runs N iterations but dim N of exp_2 is cut into N "
           "tiles (N of N)")
    assert key(ScheduleRejected("reduce_max_2_5: its tile (1,) holds a single row\nmore")) == (
        "reduce_max_2_5: its tile (N,) holds a single row")
