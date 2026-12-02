"""``pipeline.plans.lower`` of a ``cl.softmax`` program: the max is in the flat graph (CPU).

``cl.softmax`` records ``exp(x - max(x)) / sum``, and the flat graph keeps it as written: a
``ReduceMax`` and the subtraction ahead of the exp, which ``runtime.inputs.softmax_axis``
recognizes as the exp of an exact softmax. Lowering looks for nothing else. A tiling that
steps a reduction under the max has tile maps that conflict (``schedule.conflicts``), and
``schedule`` asks the second pass for the repair of each conflict (``plans.repair_of``): a
tiling that has one carries it (``TileDict.repairs``), one that has none is rejected with
the reason (``PlanSet.rejected``), and a graph that has no tiling says the reasons in the
plan summary. At a split factor, a solo graph of a program split over its softmax dim
lowers to a partial and a combine built from its loop state, each a flat graph with its
own max and its own repair (the pair, its refusals and its plans:
``tests/pipeline_api/test_softmax_split.py``).
"""

import re
from collections import Counter

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tilelang")

import cleave.lang as cl
from cleave import pipeline as P
from cleave.frontend import trace
from cleave.ir.ops import Exp, ReduceMax, Sub
from cleave.ir.update_rule import Repair, conflict_key
from cleave.pipeline.plans import NO_TILING, _search, describe_tile, lower, repair_of
from cleave.pipeline.superopt import GraphSet
from cleave.runtime.inputs import softmax_axis
from cleave.runtime.reference import fingerprint_seed
from cleave.schedule.search import probe_conflicts
from tests._explicit_softmax import stable_exp

FACTOR = ("exp", ("sub", "m", "m'"))


def flash(q: cl.Tensor["H", "SQ", "D"], k: cl.Tensor["H", "SKV", "D"], v: cl.Tensor["H", "SKV", "D"]):
    e = stable_exp((q @ k.mT) / q.shape[-1] ** 0.5, -1)
    return (e @ v) / cl.sum(e, -1, keepdim=True)


def flash_twin(q: cl.Tensor["H", "SQ", "D"], k: cl.Tensor["H", "SKV", "D"], v: cl.Tensor["H", "SKV", "D"]):
    e = cl.exp((q @ k.mT) / q.shape[-1] ** 0.5)  # the same records without the max
    return (e @ v) / cl.sum(e, -1, keepdim=True)


def traced(q: cl.Tensor["H", "SQ", "D"], k: cl.Tensor["H", "SKV", "D"], v: cl.Tensor["H", "SKV", "D"]):
    return cl.softmax((q @ k.mT) / q.shape[-1] ** 0.5, -1) @ v


def softmax(x: cl.Tensor["R", "C"]):
    return cl.softmax(x, -1)


def mean_shift(x: cl.Tensor["R", "C"]):
    """A softmax shifted by the row mean: on a prefix the mean is the prefix's, so no update
    of the row sum reproduces the flat graph."""
    e = cl.exp(x - x.mean(-1, keepdim=True))
    return e / cl.sum(e, -1, keepdim=True)


def cube(x: cl.Tensor["R", "C"]):
    e = stable_exp(x, -1)
    return (e * e) / cl.sum(e, -1, keepdim=True)


SHAPES = dict(H=32, SQ=64, SKV=4096, D=64)
SHORT = dict(H=32, SQ=64, SKV=256, D=64)


def _exps(ir):
    return [n for n in ir.nodes if type(n) is Exp]


def _lowered(fn, sizes, dtype=cl.f16):
    prog = trace(fn, sizes, dtype)
    (graph,) = GraphSet.identity(prog)
    (ir,) = lower(graph)
    return prog, ir


def _kind(ir, name) -> str:
    return type(next(n for n in ir.nodes if n.name == name)).__name__


def _held_to(repair, ir, full) -> None:
    """``repair`` is the one the second pass finds for a softmax's max on ``ir``: the max
    folds its tile in by its own op, every loop under it is rescaled by ``exp(m - m')``
    and then adds its tile, and the key is this graph's."""
    assert isinstance(repair, Repair) and repair.full == full.name
    assert repair.update(full.name) == ("max", "a", "r")
    assert tuple(repair.factors().items()) == tuple((acc, FACTOR) for acc in repair.loops)
    assert repair.key == conflict_key(ir, full.name, repair.loops)


def test_a_looped_tiling_of_the_identity_graph_carries_the_found_repair():
    """The tilings of the flash form at S_KV = 4096 loop under the max: each carries the
    repair of that conflict, found once for the graph whatever the tiling."""
    _, ir = _lowered(flash, SHAPES)
    (full,) = [n for n in ir.nodes if type(n) is ReduceMax]
    rejected = Counter()
    cands = _search(ir, 4, False, None, rejected)
    assert len(cands) == 4 and not rejected
    for cand in cands:
        (conflict,) = cand.conflicts
        assert conflict.full == full.name and set(cand.repairs) == {full.name}
        repair = cand.repairs[full.name]
        assert [_kind(ir, name) for name in repair.loops] == ["Matmul", "ReduceSum"]
        assert tuple(conflict.loops) == tuple(repair.loops)
        _held_to(repair, ir, full)
    assert len(ir.derivations) == 1 and not ir.derivations[0].refused


def test_flat_graph_has_the_max_ahead_of_the_exp():
    """The plain twin's nodes plus the max and the subtraction, which the exp reads: the
    exp is the exp of an exact softmax over the last axis by structure. The validation
    inputs are seeded by the flat graph, so they are not the twin's."""
    _, ir = _lowered(flash, SHAPES)
    _, twin = _lowered(flash_twin, SHAPES)
    (exp,) = _exps(ir)
    sub = exp.inputs[0].src_node
    (full,) = [n for n in ir.nodes if type(n) is ReduceMax]
    assert type(sub) is Sub and {e.src_node.name for e in sub.inputs} == {
        full.name, full.inputs[0].src_node.name}
    assert softmax_axis(exp) == -1 and [softmax_axis(e) for e in _exps(twin)] == [None]
    kinds = sorted(type(n).__name__ for n in ir.nodes)
    assert kinds == sorted([type(n).__name__ for n in twin.nodes] + ["ReduceMax", "Sub"])
    assert full.get_dtype(0) == "float32"  # the statistic is float32 over float16 scores
    assert fingerprint_seed(ir) != fingerprint_seed(twin)


@pytest.mark.parametrize("fn, sizes, why", [
    # the max, then the row sum under it: no update of the value matmul under the max, and
    # none of the row sum itself once it loops under that max
    (traced, SHORT, ("reduce_max_2_5: no update of ", "reduction_2_8: no update of ")),
    (mean_shift, dict(R=64, C=256), ("reduction_1_1: no update of ",)),
], ids=["traced_256", "mean_shift_256"])
def test_a_conflict_without_a_repair_leaves_the_other_tilings_as_they_are(fn, sizes, why):
    """A graph whose conflicts have no repair: the second pass says why of each, and the
    plans are the tilings without a conflict that the build schedules, as ``search_tiling``
    lists them for the same graph when nothing repairs anything, in the same order."""
    from cleave.core.errors import ScheduleRejected
    from cleave.schedule import search_tiling
    from cleave.schedule.tiling import schedule_kernel

    def builds(cand) -> bool:
        if cand.conflicts:  # nothing repairs it here: it has no kernel to build
            return False
        try:
            schedule_kernel(cand)
        except ScheduleRejected:
            return False
        return True

    prog, ir = _lowered(fn, sizes)
    conflicts = probe_conflicts(ir)
    reasons = [f"{c.full}: {repair_of(ir, c)}" for c in conflicts]
    assert len(reasons) == len(why) and all(w in r for w, r in zip(why, reasons))
    plans = P.schedule(GraphSet.identity(prog), P.ScheduleConfig(topk=16))
    assert not plans.refused
    with_reason = [describe_tile(p.tile) for p in plans]
    assert with_reason and not any(p.tile.conflicts or p.tile.repairs for p in plans)
    assert with_reason == [describe_tile(t) for t in search_tiling(ir, topk=16, accept=builds)]
    # a tiling the pipeline rejected for a conflict says that conflict's reason
    for told in plans.rejected:
        reason = told.removeprefix("g0 solo main: ")
        if reason.split(": ")[0] in [c.full for c in conflicts]:
            assert reason in reasons, told


def test_schedule_keeps_looped_plans_and_reports_no_refusal():
    """The flash form at S_KV = 4096: every plan loops over the keys with the max carried;
    the plain twin, without a max, has the same number of tilings."""
    from cleave.schedule import apply_tiling
    from cleave.schedule.repair import sites

    prog = trace(flash, SHAPES, cl.f16)
    plans = P.schedule(GraphSet.identity(prog), P.ScheduleConfig(topk=4))
    twin = P.schedule(GraphSet.identity(trace(flash_twin, SHAPES, cl.f16)), P.ScheduleConfig(topk=4))
    assert len(plans) == len(twin) == 4 and not plans.refused and not plans.rejected
    for plan in plans:
        (site,) = sites(apply_tiling(plan.tile))
        assert site.extent == site.block == 4096 and 1 < site.step < 4096
        (full,) = [n for n in plan.tile.flat_graph.nodes if type(n) is ReduceMax]
        # the candidate carries the repair of its conflict, found for its flat graph
        assert site.full == full.name and set(plan.tile.repairs) == {full.name}
        _held_to(plan.tile.repairs[full.name], plan.tile.flat_graph, full)


def test_refusal_reason_reaches_the_plan_summary():
    """A row longer than a block whose exp is also read where it is not summed (the square
    of the softmax's numerator): the max has its repair, but every loop over the row would
    hand the exp, computed per iteration, to the product outside it, which needs it whole.
    No tiling, and the summary says why."""
    prog = trace(cube, dict(R=64, C=16384), cl.f16)
    plans = P.schedule(GraphSet.identity(prog), P.ScheduleConfig(topk=4))
    assert not plans and plans.refused  # (fusion="auto": once unforced, once forced)
    for refusal in plans.refused:
        text = str(refusal.error)
        assert text.startswith("no tiling candidates ("), text
        # The tile maps say it, before anything is built: the product asks for the exp of
        # the whole row, the row sum for a slice of it. (It was ``apply_tiling``'s "exp_N
        # is computed per iteration of GraphNode_... but also read by mul_N outside it".)
        assert re.search(r"exp_\d+ is needed whole \(N along its dim N\) and N per iteration "
                         r"by reduction_\w+", text), text
        assert refusal.reason in plans.summary()


def test_a_carried_max_is_not_blamed_when_the_policy_makes_no_tiling():
    """MHA at D = 2048 over 4096 keys: the conflict of the flash form's max has its repair,
    yet no tiling fits (the 2048-wide head dim under a key loop). The refusal is NO_TILING
    and names no conflict."""
    wide = dict(H=1, SQ=64, SKV=4096, D=2048)
    prog, ir = _lowered(flash, wide)
    (full,) = [n for n in ir.nodes if type(n) is ReduceMax]
    (conflict,) = probe_conflicts(ir)
    _held_to(repair_of(ir, conflict), ir, full)
    plans = P.schedule(GraphSet.identity(prog), P.ScheduleConfig(topk=1000))
    assert not plans and plans.refused
    for refusal in plans.refused:
        assert str(refusal.error) == NO_TILING, str(refusal.error)


def test_search_graphs_keep_the_max():
    """The max is an opaque reduction of the searched graph: every graph the search returns
    for ``cl.softmax`` has it, and its exp is an exact softmax by structure."""
    prog = trace(softmax, dict(R=16, C=256), cl.f16)
    graphs = P.superoptimize(prog, P.SuperoptConfig(cache=False))
    assert len(graphs) >= 1 and all({"max", "sub"} <= set(g.ops) for g in graphs)
    for graph in graphs:
        (ir,) = lower(graph)
        (exp,) = _exps(ir)
        assert softmax_axis(exp) == -1
        # the conflict of a returned softmax has its repair (it is the looped tilings that
        # have no kernel, not the max that has no update)
        (full,) = [n for n in ir.nodes if type(n) is ReduceMax]
        (conflict,) = probe_conflicts(ir)
        _held_to(repair_of(ir, conflict), ir, full)


def test_search_of_attention_repairs_the_flash_form_only():
    """The flash form (row sum and value matmul siblings) gets the found repair, and its
    plans loop under the max; the traced order, whose value matmul reads the finished row
    sum, has none, and its looped tilings are rejected with the reason."""
    prog = trace(traced, dict(H=4, SQ=64, SKV=1024, D=64), cl.f16)
    graphs = P.superoptimize(prog, P.SuperoptConfig(max_ops=13, cache=False))
    found = {}
    for graph in graphs:
        assert not graph.is_split
        (ir,) = lower(graph)
        (full,) = [n for n in ir.nodes if type(n) is ReduceMax]
        assert softmax_axis(_exps(ir)[0]) == -1
        conflicts = probe_conflicts(ir)
        assert conflicts[0].full == full.name
        found[graph.summary()] = (graph, ir, [(c.full, repair_of(ir, c)) for c in conflicts])
    assert sorted(found) == ["solo matmul>div>max>sub>exp>sum>div>matmul",
                             "solo matmul>div>max>sub>exp>sum>matmul>div"]
    flash_graph, ir, ((name, repair),) = found["solo matmul>div>max>sub>exp>sum>matmul>div"]
    _held_to(repair, ir, next(n for n in ir.nodes if n.name == name))
    traced_graph, _, ((name, why), (name_sum, why_sum)) = found[
        "solo matmul>div>max>sub>exp>sum>div>matmul"]
    assert name.startswith("reduce_max_") and isinstance(why, str) and "no update of " in why
    assert name_sum.startswith("reduction_") and "no update of " in why_sum  # the row sum

    # ... and that is what ``schedule`` makes of them. At 1024 keys every tiling loops: the
    # flash form's carry the repair, the traced order's are all rejected with the reason.
    plans = P.schedule(graphs, P.ScheduleConfig(topk=4))
    assert len(plans) == 4 and all(p.graph is flash_graph and p.tile.conflicts for p in plans)
    (refusal,) = plans.refused
    assert refusal.graph_index == traced_graph.index
    text = str(refusal.error)
    assert text.startswith(f"{NO_TILING} (") and text.endswith(f"x {name}: {why})"), text


def test_search_the_flash_form_split_lowers_to_two_flat_graphs_with_their_own_repairs():
    """``lower(solo graph, f)`` of a program split over its softmax dim: the partial and the
    combine built from the flash form's loop state are each a flat graph with the max ahead
    of its exp, and each gets the repair found for that graph (keyed by it, not by the
    solo graph). The keys have no extents, so every split factor shares one derivation per
    stage. Without a factor the flash form lowers alone, as for an unsplit program."""
    prog = trace(traced, dict(H=4, SQ=64, SKV=1024, D=64), cl.f16)
    graphs = P.superoptimize(prog, P.SuperoptConfig(split=("SKV",), max_ops=13, cache=False))
    assert graphs.state_split == ("SKV",) and not [g for g in graphs if g.is_split]
    (graph,) = [g for g in graphs if g.summary().endswith("sum>matmul>div")]
    (solo,) = lower(graph)
    (full,) = [n for n in solo.nodes if type(n) is ReduceMax]
    (conflict,) = probe_conflicts(solo)
    keys = {"solo": {repair_of(solo, conflict).key}}
    for factor in (4, 8):
        for role, stage in zip(("partial", "combine"), lower(graph, factor)):
            (full,) = [n for n in stage.nodes if type(n) is ReduceMax]
            (conflict,) = probe_conflicts(stage)
            repair = repair_of(stage, conflict)
            _held_to(repair, stage, full)
            assert len(stage.derivations) == 1 and not stage.derivations[0].refused
            (exp,) = _exps(stage)
            sub = exp.inputs[0].src_node
            assert type(sub) is Sub and full in [e.src_node for e in sub.inputs]
            keys.setdefault(role, set()).add(repair.key)
    assert {role: len(k) for role, k in keys.items()} == {"solo": 1, "partial": 1, "combine": 1}
    assert len(set.union(*keys.values())) == 3
