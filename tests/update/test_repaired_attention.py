"""The searched updates, end to end, on MHA attention.

``test_search_*`` run the superoptimizer, the tiling search and the update search on the
CPU; ``test_gpu_*`` validate a kernel (root conftest marks). The other tests need neither:
they give the tilings of an identity graph a repair by hand and test what reads it.

``cl.softmax`` records ``exp(x - max(x)) / sum``. The flat search returns the flash form
(the row sum and the value matmul are siblings) and the traced order. A tiling of the flash
form that walks the keys has tile maps that disagree (the max asks for the row whole, the
loop for a slice of it): the second pass finds an update for every state of that loop, and
``apply_tiling`` builds it with the max carried. The traced order has no repair: its tilings
that walk the keys are rejected, with the reason.
"""

import copy
import dataclasses
import functools
import re
from collections import Counter

import pytest

torch = pytest.importorskip("torch")

import cleave.lang as cl
from cleave import pipeline as P
from cleave.core.errors import ScheduleRejected
from cleave.ir.graph_utils import graph_tiers
from cleave.ir.ops import NEG_FLT_MAX, Div, Matmul, ReduceMax, ReduceSum
from cleave.ir.update_rule import conflict_key, rescaled, show
from cleave.pipeline import plans as plans_module
from cleave.runtime.compile import build_candidate
from cleave.schedule import repair, search_tiling
from cleave.schedule.repair import FOREIGN_REPAIR, RepairRefused, assemble, fuse_loop_state, sites
from cleave.schedule.tiling import (
    absorbed_reductions,
    apply_tiling,
    reduction_ancestors,
    schedule_kernel,
    scheduled_reductions,
)
from tests._explicit_softmax import repairer
from tests._tolerances import tolerance_for

from ._attention import FACTOR, flash, flash_by_hand, lowered, mha, node_of, pick, repair_by_hand, steps
from ._attention import traced as traced_order
from ._programs import conflicts

TOPK = 100000  # every tiling
NO_UPDATE = "no update of {} within 5 ops reproduces the flat graph on its prefixes"
# The tiling whose kernel text and GPU validation are pinned below.
KERNEL = dict(tile=[1, 128, 64], threads=128, d_step=64, kv_step=32)


@functools.lru_cache(maxsize=None)
def scheduled(sq: int, skv: int):
    """``(graphs, plans)`` of MHA attention at ``max_ops=11``, every tiling."""
    _, graphs = mha(sq, skv)
    return graphs, P.schedule(graphs, P.ScheduleConfig(topk=TOPK))


def repaired_node(graph):
    """The node of a scheduled (tier) graph whose repair is still on it."""
    (node,) = [n for n in graph.nodes if getattr(n, "repair", None) is not None]
    return node


def loop_tier(tiled):
    (tier,) = [tier for tier, owner in graph_tiers(tiled) if owner is not None]
    return tier


# ------------------------------------------------------------------------------ the pipeline


def test_search_mha_prefill_is_looped_with_its_max_carried_in_the_flash_form():
    graphs, plans = scheduled(4096, 4096)
    assert sorted(g.summary() for g in graphs) == [
        "solo matmul>div>max>sub>exp>sum>div>matmul", "solo matmul>div>max>sub>exp>sum>matmul>div"]
    flash_graph, traced_graph = flash(graphs), traced_order(graphs)

    # ---- the flash form: every tiling walks the keys under the max, and has the repair the
    # second pass found for this very graph (52 plans: the 16 that read the exp's registers
    # with 8 rows a warp, 64 query rows over 256 threads, are no candidates,
    # TCPolicy._register_operand_layout_conflict)
    assert len(plans) == 52 and {p.graph_index for p in plans} == {flash_graph.index}
    assert not plans.rejected
    (flat,) = {id(p.tile.flat_graph): p.tile.flat_graph for p in plans}.values()
    full = node_of(flat, ReduceMax)
    row_sum, value_matmul = node_of(flat, ReduceSum), node_of(flat, Matmul, 1)
    (derivation,) = flat.derivations
    assert not derivation.refused
    record = derivation.record()
    assert record.full == full.name and set(record.loops) == {row_sum.name, value_matmul.name}
    assert record.updates == ((full.name, ("max", "a", "r")),) + tuple(
        (acc, rescaled(FACTOR)) for acc in record.loops)
    assert record.factors() == {acc: FACTOR for acc in record.loops}
    assert record.key == conflict_key(flat, full.name, record.loops)
    assert {state: show(update) for state, update in derivation.chosen.items()} == {
        full.name: "max(a, r)", **{acc: "(r + (a * exp((m - m'))))" for acc in record.loops}}

    # ---- every one of the 52 candidates is built, with the max carried by the loop
    for plan in plans:
        tile = plan.tile
        (conflict,) = tile.conflicts
        assert (conflict.full, conflict.loops, conflict.extent) == (full.name, record.loops, 4096)
        assert tile.repairs == {full.name: record} and not tile.unresolved
        assert {n.name: [x.name for x in under] for n, under in tile.carried.items()} == {
            full.name: list(record.loops)}
        # the max steps with the sums it is carried for, one loop counter for the three
        own = {n.name: [int(x) for x in v.values()] for n, v in tile.rstep_map.items()}
        assert own[full.name] == own[record.loops[0]] == own[record.loops[1]] == [conflict.step]
        tiled = schedule_kernel(tile)
        (site,) = sites(tiled)
        assert site.full == full.name and site.extent == site.block == 4096
        assert 1 < site.step < 4096 and set(site.repaired) == set(record.loops)
        assert site.step == conflict.step
        tier = loop_tier(tiled)
        assert site.tier == next(o.name for t, o in graph_tiers(tiled) if t is tier)
        carried = next(n for n in tier.nodes if n.name == full.name)
        assert any(carried is n for n in tier.accum_nodes) and carried.accum_init == NEG_FLT_MAX
        assert carried.repair is None and carried.site == site  # consumed on the copy
        assert [n.name for n in tier.lag_nodes] == [f"{full.name}_prev"]
        assert {acc.name: factor.name for acc, factor in tier.accum_scale.items()} == {
            acc: f"{full.name}_upd1" for acc in record.loops}
        assert not tier.feedback  # the state is folded into the accumulators' buffers
    # the flat graph is the program's own: nothing is written on it
    assert getattr(full, "repair", None) is None and full.accum_init == -float("inf")

    # ---- the traced order: the value matmul reads the finished row sum. No tiling holds a
    # row of 4096 keys whole, and every tiling that walks it is rejected
    (refusal,) = plans.refused
    assert (refusal.graph_index, refusal.variant, refusal.role) == (traced_graph.index, "solo", "main")
    (ir,) = plans_module.lower(traced_graph)
    names = dict(full=node_of(ir, ReduceMax).name, total=node_of(ir, ReduceSum).name,
                 reader=node_of(ir, Matmul, 1).name)
    # two conflicts, the max and the row sum under it, and neither has a repair: under the
    # max no update of the value matmul (it reads the finished row sum), under the row sum
    # none of that sum itself (what it sums changes with the max)
    the_max, the_sum = conflicts(ir)
    assert (the_max.full, the_sum.full) == (names["full"], names["total"])
    why = NO_UPDATE.format(names["reader"])
    assert plans_module.repair_of(ir, the_max) == why
    assert plans_module.repair_of(ir, the_sum) == NO_UPDATE.format(names["total"])
    assert [d.full for d in ir.derivations] == [names["full"], names["total"]]
    # (the reasons are those of the tilings, each rejected for the first conflict it shows)
    assert str(refusal.error) == (
        f"{plans_module.NO_TILING} (64 rejected: 64x {names['full']}: {why})")


def test_search_a_short_row_has_one_tile_plans_as_well():
    """S_KV = 256 fits one block: next to the looped tilings of the flash form there are
    the ones that hold the row whole, where the flat graph's own max is right as it stands
    and nothing is assembled; the traced order is served by those alone."""
    graphs, plans = scheduled(64, 256)
    flash_graph, traced_graph = flash(graphs), traced_order(graphs)
    # (64 query rows have no 256-thread tiling: the value matmul would read 8 rows a warp
    # of the exp's registers, TCPolicy._register_operand_layout_conflict)
    assert len(plans) == 20 and not plans.refused
    kinds = Counter()
    for plan in plans:
        tiled = schedule_kernel(plan.tile)
        looped = bool(sites(tiled))
        kinds[plan.graph_index, "looped" if looped else "one tile"] += 1
        assert looped == bool(plan.tile.conflicts) == bool(plan.tile.repairs)
        if not looped and plan.graph_index == flash_graph.index:
            # the tiling walks no loop under the max: its tile maps agree, it has no repair,
            # and nothing is carried
            assert not tiled.lag_nodes and not tiled.accum_scale
    assert kinds == {(flash_graph.index, "looped"): 12, (flash_graph.index, "one tile"): 4,
                     (traced_graph.index, "one tile"): 4}
    # the tilings of the traced order that walk the keys have no repair, and say why
    (flat,) = {id(p.tile.flat_graph): p.tile.flat_graph for p in plans
               if p.graph_index == traced_graph.index}.values()
    why = NO_UPDATE.format(node_of(flat, Matmul, 1).name)
    assert plans.rejected == {
        f"g{traced_graph.index} solo main: {node_of(flat, ReduceMax).name}: {why}": 12}
    # a one-tile kernel of either graph is generated (the validator has nothing to object to)
    for graph in (flash_graph, traced_graph):
        plan = next(p for p in plans if p.graph_index == graph.index
                    and not sites(schedule_kernel(p.tile)))
        code, _ = build_candidate(plan.tile)
        assert "ukernel_reduce_max" in code and "ukernel_rescale" not in code
        assert "_prev" not in code


def test_search_the_searched_kernel_carries_the_max_in_the_rolling_order():
    """For one tiling of MHA prefill the kernel assembled from the searched updates has the
    loop body of a rolling kernel: the lag copy before the max, the factor of the rule, the
    repair in front of each accumulator's own macro, and the max started at -FLT_MAX."""
    _, new_plans = scheduled(4096, 4096)
    new = pick(new_plans, **KERNEL)
    assert steps(new.tile) == [64, 32, 32, 32]
    new_code, _ = build_candidate(new.tile)
    body = new_code[new_code.index("def GraphNode_reduction_2_8_iter"):]
    order = ["ukernel_copy_1dims_rr(t_reduce_max_2_5, t_reduce_max_2_5_prev)",
             "ukernel_reduce_max_axis2_rr(t_div_4, t_reduce_max_2_5)",
             "(t_reduce_max_2_5_prev, t_reduce_max_2_5, t_reduce_max_2_5_upd0)",
             "ukernel_exp_1dims_rr(t_reduce_max_2_5_upd0, t_reduce_max_2_5_upd1)",
             "ukernel_rescale_1dims_rr(t_reduce_max_2_5_upd1, t_reduction_2_8)",
             "ukernel_reduction_axis2_rr(t_exp_7, t_reduction_2_8)",
             "ukernel_rescale_lead1_2dims_rr(t_reduce_max_2_5_upd1, t_mma_9)",
             "ukernel_mma_rsr(t_exp_7_cast,"]
    flat = re.sub(r"\s+", " ", body)
    places = [flat.index(statement) for statement in order]
    assert places == sorted(places)
    assert "T.fill(t_reduce_max_2_5, -3.4028234663852886e38)" in new_code
    assert "T.clear(t_reduction_2_8)" in new_code and "T.clear(t_mma_9)" in new_code


def test_gpu_the_searched_kernel_validates_on_every_adversarial_case(tmp_path, monkeypatch,
                                                                    request):
    """That kernel on a GPU, at the bound the exact attention declares (rtol 5e-3, the
    bound of ``demo/mha_prefill.py`` as well): normal inputs and the six adversarial
    softmax cases, which a graph whose exp reads ``x - max(x)`` is held to by structure."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    import json
    import os
    from pathlib import Path

    from cleave.runtime.inputs import ADVERSARIAL

    monkeypatch.setenv("CLEAVE_CACHE_ROOT", str(tmp_path / "cache"))
    log = os.environ.get("CLEAVE_VALIDATION_LOG")  # the session's own, when it keeps one
    if not log:
        log = str(tmp_path / "validation.jsonl")
        monkeypatch.setenv("CLEAVE_VALIDATION_LOG", log)
    tolerance = tolerance_for("exact_attention")
    assert tolerance.rtol == 5e-3 and tolerance.atol == 0
    _, plans = scheduled(4096, 4096)
    plan = pick(plans, **KERNEL)
    built = P.build(plans.filter(lambda p: p is plan),
                    config=P.EvalConfig(warmup=2, iters=20, max_parallel=1, tolerance=tolerance))
    (result,) = built.results
    assert result.ok, (result.stage, str(result.error)[:2000])
    assert result.cases == ("normal",) + ADVERSARIAL and len(result.cases) == 7
    assert not result.cases_note
    records = [json.loads(line) for line in Path(log).read_text().splitlines()]
    mine = [r for r in records if request.node.name in r["context"]]
    passed = Counter(r["what"] for r in mine if r["kind"] is None)
    assert passed == {"": 1, **{f"{case} inputs": 1 for case in ADVERSARIAL}}, mine
    assert all(o["rel"] <= tolerance.rtol for r in mine for o in r["outputs"])


# --------------------------------------------------- a repair is used on its own graph only

SHORT = dict(H=32, SQ=64, SKV=256, D=64)


def tilings(ir):
    """``(tilings kept, reasons of the others)`` of ``ir`` with its conflicts repaired by
    hand (``repair_by_hand``), decided as the pipeline decides them."""
    asked = repairer(ir)
    return list(search_tiling(ir, topk=TOPK, repair=asked)), asked.reasons


def unassembled(cand, monkeypatch):
    """``apply_tiling(cand)`` up to its tail: the loop is built and the max registered as
    carried, but the state of the loop is not written out yet. Returns the tiled graph."""
    with monkeypatch.context() as patch:
        patch.setattr(repair, "assemble", lambda tiled, flat_graph=None: tiled)
        return apply_tiling(cand)


def looped_candidate(ir):
    kept, _ = tilings(ir)
    return next(cand for cand in kept if sites(schedule_kernel(cand)))


def test_assemble_refuses_a_repair_of_another_graph_before_it_edits(monkeypatch):
    """The repair says which graph its updates were found for. For any other graph --
    another key, another loop membership, the graph itself after an edit -- the tiling has
    no kernel, and says why."""
    ir = lowered(flash_by_hand, SHORT)
    full, record = repair_by_hand(ir)
    cand = looped_candidate(ir)
    assert cand.repairs == {full.name: record} and cand.flat_graph is ir
    tiled = unassembled(cand, monkeypatch)
    assert not sites(tiled) and repaired_node(loop_tier(tiled)).repair == record
    before = [n.name for n in loop_tier(tiled).nodes]
    other = ir.clone()
    node_of(other, Div).const = 2.0  # the scaling of the scores: another function
    assert FOREIGN_REPAIR == "its repair was found for another graph"
    for flat_graph in (other, None):
        with pytest.raises(RepairRefused) as refusal:
            assemble(tiled, flat_graph)
        assert str(refusal.value) == f"{full.name}: its repair was found for another graph"
        # nothing was edited: the same nodes, no state added, the repair still there
        tier = loop_tier(tiled)
        assert [n.name for n in tier.nodes] == before
        assert not tier.lag_nodes and not tier.accum_scale and not tier.feedback
        assert tiled.locked and repaired_node(tier).repair == record
    # the same through the candidate: a repair with another key or another loop membership,
    # and the candidate's own flat graph edited in place after the repair was found
    for foreign in (dataclasses.replace(record, key="0" * 64),
                    dataclasses.replace(record, loops=record.loops[::-1])):
        stale = copy.copy(cand)
        stale.repairs = {full.name: foreign}
        with pytest.raises(RepairRefused) as refusal:
            schedule_kernel(stale)
        assert str(refusal.value) == f"{full.name}: {FOREIGN_REPAIR}"
    node_of(ir, Div).const = 2.0
    with pytest.raises(RepairRefused) as refusal:
        schedule_kernel(cand)
    assert str(refusal.value) == f"{full.name}: {FOREIGN_REPAIR}"
    node_of(ir, Div).const = 8.0  # undone: the repair is the graph's own again
    assert sites(schedule_kernel(cand))
    # ... so the same tiled graph is assembled once it is asked with its own flat graph: the
    # state of the loop is written out, ``X_prev`` and ``X_new`` per state with the nodes of
    # its update in between
    assert assemble(tiled, cand.flat_graph) is tiled
    (site,) = sites(tiled)
    tier = loop_tier(tiled)
    assert set(site.repaired) == set(record.loops)
    assert {new.name: prev.name for new, prev in tier.feedback.items()} == {
        f"{state}_new": f"{state}_prev" for state in (full.name, *record.loops)}
    assert [n.name for n in tier.nodes] == before + [
        f"{full.name}_prev", f"{full.name}_new", f"{full.name}_upd0", f"{full.name}_upd1"] + [
        f"{acc}_{part}" for acc in site.repaired for part in ("prev", "scaled", "new")]
    assert assemble(tiled, cand.flat_graph) is tiled and len(sites(tiled)) == 1  # consumed
    # ... and folded into the accumulators' buffers for the code generator: what is left is
    # the lag copy of the max and the factor
    assert fuse_loop_state(tiled) is tiled
    assert not tier.feedback and [n.name for n in tier.lag_nodes] == [f"{full.name}_prev"]
    assert [n.name for n in tier.nodes] == before + [
        f"{full.name}_prev", f"{full.name}_upd0", f"{full.name}_upd1"]


def test_assemble_refuses_a_factor_without_a_tile_op_before_it_edits(monkeypatch):
    """L14, decided with everything else a tiling can be refused for: before a node is
    touched."""
    ir = lowered(flash_by_hand, SHORT)
    full, record = repair_by_hand(ir)
    cand = looped_candidate(ir)
    cand.repairs = {full.name: dataclasses.replace(
        record, updates=(record.updates[0],) + tuple(
            (acc, rescaled(("max", "m", "m'"))) for acc in record.loops))}
    # (the key does not hold the updates: they are what it is the key of)
    tiled = unassembled(cand, monkeypatch)
    before = [n.name for n in loop_tier(tiled).nodes]
    with pytest.raises(RepairRefused) as refusal:
        assemble(tiled, cand.flat_graph)
    assert str(refusal.value) == f"{full.name}: the repair uses 'max', which has no tile op"
    assert [n.name for n in loop_tier(tiled).nodes] == before and not loop_tier(tiled).lag_nodes
    assert not loop_tier(tiled).feedback
    assert not [e for e in repaired_node(loop_tier(tiled)).outputs
                if e.dst_node.name.endswith("_prev")]


# ------------------------------------------- a carried max steps with its loop, or not at all


def with_steps(cand, **steps):
    """``cand`` with the reduction steps of the named nodes replaced: a step map the policy
    does not emit, built by hand."""
    stepped = copy.copy(cand)
    stepped.rstep_map = {node: {axis: steps.get(node.name, step) for axis, step in own.items()}
                         for node, own in cand.rstep_map.items()}
    return stepped


def test_a_carried_max_is_not_absorbed_by_the_loop_that_carries_it():
    """``absorbed_reductions(carried=)``: an ancestor that iterates under an iterating
    descendant is absorbed into its loop and held whole -- except the value that loop
    carries (``TileDict.carried``, the conflicts of the candidate's tile maps), with respect
    to the descendants it is carried for."""
    ir = lowered(flash_by_hand, SHORT)
    full, record = repair_by_hand(ir)
    base = looped_candidate(ir)
    nodes, _ = scheduled_reductions(ir)
    ancestors, carried = reduction_ancestors(nodes), base.carried
    assert {n.name: [x.name for x in under] for n, under in carried.items()} == {
        full.name: list(record.loops)}
    scores = node_of(ir, Matmul).name
    step_map = with_steps(base, **{scores: 32}).rstep_map  # every reduction iterates
    names = lambda found: sorted(n.name for n in found)  # noqa: E731
    assert names(absorbed_reductions(nodes, step_map, ancestors)) == sorted([scores, full.name])
    assert names(absorbed_reductions(nodes, step_map, ancestors, {})) == sorted([scores, full.name])
    assert names(absorbed_reductions(nodes, step_map, ancestors, carried)) == [scores]
    # carried for one of its descendants only: still absorbed by the loop of the other
    (key,) = carried
    one = {key: carried[key][:1]}
    assert names(absorbed_reductions(nodes, step_map, ancestors, one)) == sorted([scores, full.name])


def flash_and_its_max(q: cl.Tensor["H", "SQ", "D"], k: cl.Tensor["H", "SKV", "D"],
                      v: cl.Tensor["H", "SKV", "D"]):
    """The flash form that also returns its row max (what a split partial hands on)."""
    s = (q @ k.mT) / q.shape[-1] ** 0.5
    m = cl.max(s, -1, keepdim=True)
    e = cl.exp(s - m)
    return (e @ v) / cl.sum(e, -1, keepdim=True), m


def test_a_returned_max_leaves_its_loop_as_carried_state(monkeypatch):
    """``carry_early``: a carried value that is read outside its loop is registered as an
    accumulator of the loop while ``apply_tiling`` is still building. Otherwise the max
    would be one more per-iteration value that is read outside, which is a refusal."""
    ir = lowered(flash_and_its_max, SHORT)
    full, record = repair_by_hand(ir)
    assert sorted(type(e.dst_node).__name__ for e in full.outputs) == ["OutputNode", "Sub"]
    kept, reasons = tilings(ir)
    kinds = Counter("looped" if sites(schedule_kernel(cand)) else "one tile" for cand in kept)
    # (12 more tilings were proposed and refused: they stepped the max alone, ahead of sums
    # held whole, and the steps algorithm no longer offers the max a step of its own)
    assert kinds == {"looped": 12, "one tile": 4} and not reasons
    cand = looped_candidate(ir)
    tier = loop_tier(schedule_kernel(cand))
    assert [n.name for n in tier.accum_nodes][-1] == full.name  # after the loop's own
    assert {n.name for n in tier.accum_nodes} == {full.name, *record.loops}
    code, _ = build_candidate(cand)
    assert f"T.fill(t_{full.name}, -3.4028234663852886e38)" in code
    assert f"ukernel_copy_1dims_rr(t_{full.name}, t_{full.name}_prev)" in re.sub(r"\s+", " ", code)
    with monkeypatch.context() as patch:
        patch.setattr(repair, "carry_early", lambda main, rstep_map: None)
        with pytest.raises(ScheduleRejected) as refusal:
            apply_tiling(cand)
    assert str(refusal.value).startswith(
        f"{full.name} is computed per iteration of {tier_owner(schedule_kernel(cand))} but "
        "also read by ")


def tier_owner(tiled) -> str:
    (owner,) = [owner.name for _, owner in graph_tiers(tiled) if owner is not None]
    return owner


# --------------------------------------------------------------------------- the validator


def test_codegen_refuses_a_repair_that_was_not_assembled(monkeypatch):
    """A max that its loop carries (or steps) with its repair still on it has no lag
    copy and no rescaled accumulators. Emitting it would rescale nothing: the sums would be
    relative to the max of one slice."""
    from cleave.codegen import TilelangCodeGen

    ir = lowered(flash_by_hand, SHORT)
    full, _ = repair_by_hand(ir)
    cand = looped_candidate(ir)
    tiled = unassembled(cand, monkeypatch)
    with pytest.raises(AssertionError) as error:
        TilelangCodeGen().gen(tiled)
    assert (f"{full.name!r} has a repair that was not assembled; emitting it as a "
            "plain reduction would reduce one slice") in str(error.value)
    # the same candidate, assembled, is generated ...
    code, _ = build_candidate(cand)
    assert f"t_{full.name}_prev" in code and "ukernel_rescale" in code
    # ... and so is a tiling that holds the row whole, which has no conflict and no repair
    kept, _ = tilings(ir)
    whole = next(c for c in kept if not sites(schedule_kernel(c)))
    assert not whole.conflicts and not whole.repairs
    code, _ = build_candidate(whole)
    assert "ukernel_rescale" not in code


def test_codegen_refuses_a_repaired_max_that_only_steps(monkeypatch):
    """A max with its repair still on it that is not registered as carried either, but
    whose operand tile is a slice of its block along the reduced dim."""
    from cleave.codegen import TilelangCodeGen

    ir = lowered(flash_by_hand, SHORT)
    full, _ = repair_by_hand(ir)
    cand = looped_candidate(ir)
    with monkeypatch.context() as patch:
        patch.setattr(repair, "carry_early", lambda main, rstep_map: None)
        tiled = unassembled(cand, patch)
    tier = loop_tier(tiled)
    assert not any(n.name == full.name for n in tier.accum_nodes)
    with pytest.raises(AssertionError, match="has a repair that was not assembled"):
        TilelangCodeGen().gen(tiled)
