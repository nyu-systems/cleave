"""The conflicts of a tiling are read off its tile maps (``schedule.conflicts``).

The steps algorithm offers a reduction that another reduction over its dim is computed from
only its full extent, and the reductions under it every step. A tiling that steps one of
those then asks one value for two tiles in one iteration -- the held reduction for the whole
dim, the loop for a slice -- and that disagreement is the conflict. The policy finds it while
it rates the tiling, restricts the bigger tile to the loop's step and rates that: the
candidate is the kernel a repair gives it. Whether a repair exists is asked afterwards
(``search_tiling(repair=...)``). CPU only; nothing is searched for an update here.
"""

import pytest

import cleave.lang as cl
from cleave.ir.ops import Matmul, ReduceMax, ReduceSum
from cleave.schedule.conflicts import TileConflict, disagreements
from cleave.schedule.search import _policy, probe_conflicts, search_tiling
from tests import _explicit_softmax as X

ROW = dict(H=32, SQ=64, D=64)
TILE = [1, 64, 32]


def flash(skv: int):
    """``(ir, policy, max, row sum, value matmul, scores)`` of flash attention at ``skv`` keys."""
    ir = X.lowered(X.flash_attention, dict(ROW, SKV=skv))
    policy = _policy(ir)
    by_cls = lambda cls: [n for n in policy.ordered_nodes if type(n) is cls]  # noqa: E731
    (full,), (rowsum,), (_, value) = by_cls(ReduceMax), by_cls(ReduceSum), by_cls(Matmul)
    return ir, policy, full, rowsum, value, full.inputs[0].src_node


def steps(policy, **named) -> dict:
    """The step map the walk starts from, with the reductions named in ``named`` (by node
    name) at the given step."""
    base = policy._start_siblings_together(
        {n: policy._assign_reduce_step(n) for n in policy.ordered_nodes})
    out = {n: dict(v) for n, v in base.items()}
    for n in policy.ordered_nodes:
        if n.name in named:
            out[n] = {k: named[n.name] for k in out[n]}
    return out


# ------------------------------------------------------------------- the steps algorithm


def test_the_reduction_others_are_computed_from_is_offered_its_extent_only():
    _, policy, full, rowsum, value, _ = flash(1024)
    assert list(policy.get_node_reduce_step_candidates(full).values()) == [[1024]]
    for loop in (rowsum, value):
        (offered,) = policy.get_node_reduce_step_candidates(loop).values()
        assert offered[-1] == 1024 and {32, 64, 128, 256} <= set(offered)


def test_a_graph_in_which_nothing_is_held_is_asked_nothing():
    def matmul(a: cl.Tensor["M", "K"], b: cl.Tensor["K", "N"]):
        return a @ b

    ir = X.lowered(matmul, dict(M=256, K=256, N=256))
    assert _policy(ir)._full_extent_reduction_axis_ids == {}
    assert probe_conflicts(ir) == ()

    def never(cand):
        raise AssertionError("a graph without a held reduction was asked for a repair")

    plain = search_tiling(ir, topk=1000)
    asked = search_tiling(ir, topk=1000, repair=never)
    assert plain and [c.rstep_map for c in asked] == [c.rstep_map for c in plain]
    assert all(c.conflicts == () for c in plain)


# ------------------------------------------------------------------------- the detector


@pytest.mark.parametrize("skv, step", [(256, 64), (1024, 128), (4096, 32)])
def test_a_loop_under_the_max_asks_the_scores_for_two_tiles(skv, step):
    """The max asks for the whole row of the scores, ``S - m`` for the loop's slice: one
    conflict, on that value and that dim, whatever the extents."""
    _, policy, full, rowsum, value, scores = flash(skv)
    named = {rowsum.name: step, value.name: step}
    restricted, conflicts, carried, unresolved = policy._resolve(TILE, steps(policy, **named))
    assert conflicts == (TileConflict(
        value=scores.name, dim=2, full=full.name, axis=full.raxis[0].var.name,
        extent=skv, step=step, loops=(value.name, rowsum.name)),)
    assert unresolved == ""
    # the bigger tile is restricted to the loop's step, and the loop carries that reduction
    assert list(restricted[full].values()) == [step]
    assert {k.name: [n.name for n in v] for k, v in carried.items()} == {
        full.name: [value.name, rowsum.name]}


def test_the_whole_row_in_one_tile_has_no_conflict():
    _, policy, full, rowsum, value, _ = flash(256)
    given = steps(policy, **{rowsum.name: 256, value.name: 256})
    restricted, conflicts, carried, unresolved = policy._resolve(TILE, given)
    assert (conflicts, carried, unresolved) == ((), {}, "") and restricted is given


def test_the_traced_order_shows_its_max_once_the_row_sum_under_it_steps():
    """``(e / sum(e)) @ v``: the row sum is held too (the matmul is computed from it), so
    at first only the exp is asked for two tiles. With the row sum restricted, the scores
    are: both conflicts are found, each with the loops the repaired tiling has under it."""
    ir = X.lowered(X.traced_attention, dict(ROW, SKV=1024))
    found = probe_conflicts(ir)
    by_name = {n.name: n for n in ir.nodes}
    assert [type(by_name[c.full]) for c in found] == [ReduceMax, ReduceSum]
    top, inner = found
    assert top.loops == (inner.full, *inner.loops) and len(inner.loops) == 1
    assert type(by_name[inner.loops[0]]) is Matmul
    assert (top.extent, inner.extent) == (1024, 1024) and top.step == inner.step


def test_two_reductions_that_only_share_an_input_are_no_conflict():
    """``(a @ b) @ b``: the first product is held whole inside the loop of the second and
    asks for all of ``b`` where the loop asks for a slice of it. What the loop walks of the
    product is another dim, so every slice it reads is finished: nothing to repair."""
    def chain(a: cl.Tensor["M", "K"], b: cl.Tensor["K", "K"]):
        return (a @ b) @ b

    ir = X.lowered(chain, dict(M=256, K=256))
    policy = _policy(ir)
    first, second = [n for n in policy.ordered_nodes if type(n) is Matmul]
    assert first in policy._full_extent_reduction_axis_ids
    assert probe_conflicts(ir) == ()
    tilings = search_tiling(ir, topk=1000)
    assert tilings and all(c.conflicts == () for c in tilings)
    assert any(list(c.rstep_map[second].values())[0] < 256 for c in tilings)


def test_tiles_are_compared_whatever_asks_for_them():
    """``disagreements`` reads the asks alone: a value is asked whole by one reader and a
    slice per iteration by another. Readers that agree, two loops out of step and a
    smaller block tile are not that."""
    class Reader:
        def __init__(self, name):
            self.name = name

    a, b, value = Reader("a"), Reader("b"), Reader("value")
    whole, sliced = ((64, 1024), (64, 1024)), ((64, 1024), (64, 128))
    assert list(disagreements({value: [(a, *whole), (b, *sliced)]})) == [
        (value, 1, 1024, [(b, 128)])]
    assert list(disagreements({value: [(a, *whole), (b, *whole)]})) == []
    assert list(disagreements({value: [(a, *sliced), (b, *sliced)]})) == []
    out_of_step = ((64, 1024), (64, 256))
    assert list(disagreements({value: [(a, *out_of_step), (b, *sliced)]})) == []
    narrower_block = ((64, 128), (64, 128))
    assert list(disagreements({value: [(a, *whole), (b, *narrower_block)]})) == []


# ------------------------------------------------------- rated as the kernel it becomes


def test_a_conflicting_tiling_is_rated_as_its_repaired_kernel():
    """At 1024 keys the max alone would need the scores whole (64 x 1024 float32 in a block
    whose cap is 164 KB): rated at face value no tiling would exist. The candidate holds
    the restricted steps, and its cost is that of the same steps given outright."""
    _, policy, full, rowsum, value, scores = flash(1024)
    proposed = steps(policy, **{rowsum.name: 128, value.name: 128})
    cand = policy.compute_tile_dict(TILE, proposed)
    assert cand.valid and cand.smem_cost <= policy.arch.smem_cap
    assert [list(cand.rstep_map[n].values()) for n in (full, rowsum, value)] == [[128]] * 3
    assert list(cand.itile_map[scores])[-1] == 128
    assert 64 * 1024 * 4 > policy.arch.smem_cap  # the scores, whole, would not fit
    outright = policy.compute_tile_dict(
        TILE, steps(policy, **{full.name: 128, rowsum.name: 128, value.name: 128}))
    assert (outright.valid, outright.smem_cost, outright.traffic, outright.num_wave) == (
        cand.valid, cand.smem_cost, cand.traffic, cand.num_wave)
    assert outright.conflicts == cand.conflicts and len(cand.conflicts) == 1


def test_long_rows_are_proposed_and_every_proposal_carries_its_conflict():
    """4096 keys never fit one tile: every tiling loops, and every one has the conflict.
    A search that is given no repair returns none of them."""
    ir, policy, full, rowsum, value, _ = flash(4096)
    seen = []

    def keep(cand):
        seen.append(cand)
        return True

    tilings = search_tiling(ir, topk=1000, repair=keep)
    assert tilings and len(seen) == len(tilings)
    for cand in tilings:
        (conflict,) = cand.conflicts
        assert (conflict.full, conflict.extent) == (full.name, 4096)
        assert conflict.step == list(cand.rstep_map[rowsum].values())[0] < 4096
    assert search_tiling(ir, topk=1000) == []


def test_the_cut_counts_the_tilings_that_stay():
    """``topk`` is taken after the repair is asked: rejecting the first tilings does not
    cost the ones behind them their place."""
    ir, *_ = flash(1024)
    every = search_tiling(ir, topk=1000, repair=lambda cand: True)
    assert len(every) > 7
    asked = []

    def repair(cand):
        asked.append(cand)
        return len(asked) > 3  # the first three it is asked about are turned down

    kept = search_tiling(ir, topk=4, repair=repair)
    label = lambda c: (tuple(c.output_tile), c.n_threads, str(c.rstep_map))  # noqa: E731
    assert len(asked) == len(every)
    assert [label(c) for c in kept] == [label(c) for c in every[3:7]]
