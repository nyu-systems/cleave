"""The state of a repaired loop is written out, then folded in place (``schedule.repair``).

``apply_tiling`` returns a tiling whose conflict was repaired with the loop's state as
tensors of its inner graph: per state ``X_prev`` (what it was when the iteration began),
the nodes of the update the second pass found, and ``X_new``, fed back to ``X_prev`` of the
next iteration (``Graph.feedback``). ``schedule_kernel`` folds each state into the buffer
of its own reduction, which is what the code generator takes. CPU only; the repairs are
written by hand (``tests._explicit_softmax``).
"""

import pytest

from cleave.core.errors import ScheduleRejected
from cleave.ir.graph import StatePrev
from cleave.ir.graph_utils import graph_tiers
from cleave.ir.ops import NEG_FLT_MAX, Add, Copy, Exp, Matmul, Max, Mul, ReduceMax, ReduceSum, Sub
from cleave.ir.update_rule import Conflict, Repair, conflict_key, rescaled
from cleave.runtime.compile import build_candidate_code
from cleave.schedule import apply_tiling
from cleave.schedule.repair import RepairRefused, fuse_loop_state, sites
from cleave.schedule.tiling import schedule_kernel
from tests import _explicit_softmax as X

SHAPES = dict(H=32, SQ=64, SKV=1024, D=64)


def looped(fn=X.flash_attention, shapes=SHAPES):
    """``(ir, a 128-thread tiling of it that loops under its max)``."""
    ir = X.repaired_ir(fn, shapes)
    cand = next(c for c in X.candidates(ir) if c.conflicts and c.n_threads == 128)
    return ir, cand


def loop(tiled):
    (tier,) = [tier for tier, owner in graph_tiers(tiled) if owner is not None]
    return tier, {n.name: n for n in tier.nodes}


def operands(node) -> list:
    return [e.src_node.name for e in sorted(node.inputs, key=lambda e: e.dst_id)]


def names(ir):
    one = lambda cls, nth=0: [n.name for n in ir.nodes if type(n) is cls][nth]  # noqa: E731
    return one(ReduceMax), one(ReduceSum), one(Matmul, 1)


def test_a_repaired_loop_has_its_state_written_out():
    ir, cand = looped()
    m, l, acc = names(ir)
    tier, by = loop(apply_tiling(cand))
    # every state has what it was and what it becomes, and the loop feeds one to the other
    assert {new.name: prev.name for new, prev in tier.feedback.items()} == {
        f"{m}_new": f"{m}_prev", f"{l}_new": f"{l}_prev", f"{acc}_new": f"{acc}_prev"}
    prevs = {n.name: n for n in tier.nodes if isinstance(n, StatePrev)}
    assert sorted(prevs) == sorted(f"{s}_prev" for s in (m, l, acc))
    assert all(not n.inputs for n in prevs.values())  # filled by the loop, not by an edge
    assert [prevs[f"{s}_prev"].init for s in (m, l, acc)] == [NEG_FLT_MAX, None, None]
    # m_new = Max(m_prev, RowMax(S_t)); alpha = Exp(Sub(m_prev, m_new))
    assert type(by[f"{m}_new"]) is Max and operands(by[f"{m}_new"]) == [f"{m}_prev", m]
    (alpha,) = [n for n in tier.nodes if type(n) is Exp and n.name.startswith(f"{m}_upd")]
    (shift,) = [by[name] for name in operands(alpha)]
    assert type(shift) is Sub and operands(shift) == [f"{m}_prev", f"{m}_new"]
    # X_new = Add(Mul(X_prev, alpha), the reduction of the tile)
    for state in (l, acc):
        new, scaled = by[f"{state}_new"], by[f"{state}_scaled"]
        assert type(new) is Add and operands(new) == [scaled.name, state]
        assert type(scaled) is Mul and operands(scaled) == [f"{state}_prev", alpha.name]
    # the tile is computed with the new max: S_t - m_new
    (shifted,) = [n for n in tier.nodes if type(n) is Sub and n is not shift]
    assert operands(shifted)[1] == f"{m}_new"
    # what leaves the loop is X_new; nothing is kept in place yet
    assert [n.name for n in tier.accum_nodes] == [f"{l}_new", f"{acc}_new", f"{m}_new"]
    assert tier.lag_nodes == [] and tier.accum_scale == {}


def test_the_code_generator_gets_each_state_folded_into_its_own_buffer():
    ir, cand = looped()
    m, l, acc = names(ir)
    tier, by = loop(schedule_kernel(cand))
    assert tier.feedback == {}
    assert not any(isinstance(n, (StatePrev, Max)) for n in tier.nodes)
    assert not any(n.name.endswith(("_new", "_scaled")) for n in tier.nodes)
    # the reductions hold the state: the max from its start value, the sums from zero
    assert [n.name for n in tier.accum_nodes] == [l, acc, m]
    assert by[m].accum_init == NEG_FLT_MAX
    # what the max was is a snapshot taken before its buffer is updated
    (lag,) = tier.lag_nodes
    assert type(lag) is Copy and lag.name == f"{m}_prev" and operands(lag) == [m]
    (alpha,) = set(tier.accum_scale.values())
    assert type(alpha) is Exp and operands(by[operands(alpha)[0]]) == [f"{m}_prev", m]
    assert {n.name for n in tier.accum_scale} == {l, acc}
    (shifted,) = [n for n in tier.nodes if type(n) is Sub and not n.name.startswith(f"{m}_upd")]
    assert operands(shifted)[1] == m
    (site,) = sites(schedule_kernel(cand))
    assert (site.full, site.extent, set(site.repaired)) == (m, 1024, {l, acc})


def test_folding_twice_changes_nothing_and_the_kernel_is_generated_from_the_folded_loop():
    _, cand = looped()
    tiled = schedule_kernel(cand)
    before = [(n.name, operands(n)) for n in loop(tiled)[0].nodes]
    assert [(n.name, operands(n)) for n in loop(fuse_loop_state(tiled))[0].nodes] == before
    text = build_candidate_code(cand)
    m = names(cand.flat_graph)[0]
    assert f"t_{m}_prev" in text and "_new" not in text and "_scaled" not in text


def test_a_tiling_without_a_conflict_is_built_as_it_always_was():
    ir = X.repaired_ir(X.flash_attention, dict(SHAPES, SKV=256))
    whole = next(c for c in X.candidates(ir) if not c.conflicts)
    for tiled in (apply_tiling(whole), schedule_kernel(whole)):
        assert all(tier.feedback == {} and tier.lag_nodes == [] and tier.accum_scale == {}
                   for tier, _ in graph_tiers(tiled))
        assert sites(tiled) == []


def test_a_conflict_without_a_repair_has_no_kernel():
    ir, cand = looped()
    cand.repairs = {}
    with pytest.raises(ScheduleRejected, match="has no repair for it"):
        apply_tiling(cand)


def test_an_update_no_loop_keeps_in_place_is_refused_before_anything_is_built():
    """A repair whose update scales the tile instead of the old value reproduces nothing a
    reduction folds into its own buffer. It is refused when the loop is looked at, with the
    update named; the candidate's graph is not half edited."""
    ir, cand = looped()
    (conflict,) = cand.conflicts
    m, l, acc = names(ir)
    factor = X.FACTOR
    updates = ((m, ("max", "a", "r")), (acc, rescaled(factor)),
               (l, ("add", "a", ("mul", "r", factor))))
    cand.repairs = {m: Repair(m, tuple(conflict.loops), updates,
                              conflict_key(ir, m, tuple(conflict.loops)))}
    with pytest.raises(RepairRefused, match=f"the update of {l}.*cannot keep it in place"):
        apply_tiling(cand)
    cand.repairs = {m: X.hand_repair(ir, Conflict(m, tuple(conflict.loops)))}
    assert sites(schedule_kernel(cand))  # the same candidate still builds with a real one


def test_a_carried_sum_is_folded_by_its_own_add():
    """``exp(y - sum(y))``: the state the loop carries is a sum. Its update is ``a + r``,
    written out as an ``Add`` and folded as the row sum's own accumulation from zero."""
    from tests.update._programs import sum_shifted

    ir = X.repaired_ir(sum_shifted, dict(R=64, C=1024, D=64))
    cand = next(c for c in X.candidates(ir) if c.conflicts and c.n_threads == 128)
    (conflict,) = cand.conflicts
    s = conflict.full
    tier, by = loop(apply_tiling(cand))
    assert type(by[f"{s}_new"]) is Add and operands(by[f"{s}_new"]) == [f"{s}_prev", s]
    assert next(n for n in tier.nodes if n.name == f"{s}_prev").init is None
    folded, by = loop(schedule_kernel(cand))
    assert getattr(by[s], "accum_init", None) is None  # a sum starts cleared
    assert [n.name for n in folded.lag_nodes] == [f"{s}_prev"]
    assert {n.name for n in folded.accum_scale} == set(conflict.loops)
