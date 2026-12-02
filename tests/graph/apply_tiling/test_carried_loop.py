"""The repair of a loop under a max on tiled graphs: ``cleave.schedule.repair`` (CPU).

The flat graph keeps the stable softmax as it is written, ``exp(x - max(x)) / sum``. A
tiling that steps a reduction under that max has tile maps that disagree (a conflict,
``schedule.conflicts``) and carries a repair for it (``TileDict.repairs``). ``apply_tiling``
builds the loop it always built and ends with :func:`~cleave.schedule.repair.assemble`,
which writes the state of that loop out (``X_prev``, the nodes of each update, ``X_new``:
``Graph.feedback``); ``schedule_kernel`` folds it in place
(:func:`~cleave.schedule.repair.fuse_loop_state`): the max becomes carried state of the
loop (started at ``-FLT_MAX``, snapshot before it folds in the tile), and every accumulator
under it is multiplied by the factor of its update right before its own macro. Where the
row is whole in one tile there is no conflict: the flat graph's own max is right as it
stands and nothing is assembled. The repairs are written by hand
(``tests/_explicit_softmax.py``), keyed by the graph itself, as the second pass finds them.

Pinned here: the hook and what it leaves alone, the carried tier and its text, the returned
max, the one-tile tilings, the tiers the tiler builds, the properties (idempotent, clones,
hash seed), lowering without a GPU, and every refusal a tiling can be refused for (L1-L15,
and C1, C2 for a step map in which the max does not step with its loop).
"""

import copy
import dataclasses
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("tilelang")
pytest.importorskip("tvm")

from tilelang.carver.roller.node import Edge

import cleave.schedule.repair as stream
from cleave.codegen import TilelangCodeGen, passes
from cleave.core.errors import ScheduleRejected
from cleave.ir.graph import AccumEdge, GraphNode, Iterator, StatePrev
from cleave.ir.graph_utils import graph_tiers, tmap_by_name
from cleave.ir.ops import NEG_FLT_MAX, Copy, Exp, Matmul, Max, ReduceMax, ReduceSum, Sub
from cleave.ir.update_rule import rescaled
from cleave.runtime.compile import build_candidate_code
from cleave.schedule import apply_tiling, search_tiling
from cleave.schedule.tiling import schedule_kernel

from tests import _explicit_softmax as X
from tests._lowering import lower_to_cuda

ROOT = Path(__file__).resolve().parents[3]
PREFILL = dict(H=32, SQ=4096, SKV=4096, D=64)
SMALL = dict(H=32, SQ=64, SKV=256, D=64)
COLUMN = dict(H=4, K=4096, N=256)


# ------------------------------------------------------------------------------- helpers


def _steps(cand) -> dict:
    return {n.name: int(next(iter(v.values()))) for n, v in cand.rstep_map.items() if v}


def _proposed(ir, **kw) -> list:
    """Every tiling the policy proposes for ``ir``, each conflict with the repair ``ir.hand``
    names (``X.repairer``). Nothing is built: a tiling the loop cannot carry its max in is
    still in the list."""
    return search_tiling(ir, topk=1000, repair=X.repairer(ir, build=False), **kw)


def _pick(ir, tile, threads=128, **steps):
    """The candidate with this output tile, thread count and reduction steps (by name)."""
    for cand in _proposed(ir):
        if list(cand.output_tile) == tile and cand.n_threads == threads and _steps(cand) == steps:
            return cand
    raise AssertionError(f"no candidate tile={tile} threads={threads} steps={steps}")


def _attention(fn, shapes, *refused):
    """A lowered attention graph with the repair of its conflict, and its nodes by role."""
    ir = X.repaired_ir(fn, shapes, *refused)
    matmuls = [n for n in ir.nodes if type(n) is Matmul]
    return SimpleNamespace(
        ir=ir,
        max=X.maxes(ir)[0],
        exp=X.exps(ir)[0],
        rowsum=next(n for n in ir.nodes if type(n) is ReduceSum),
        score=matmuls[0],
        value=matmuls[-1],
    )


def _find(tiled, name):
    """``(tier, owner, node)`` of the node called ``name``."""
    for tier, owner in graph_tiers(tiled):
        for node in tier.nodes:
            if node.name == name:
                return tier, owner, node
    raise AssertionError(f"no node {name!r}")


def _loops(tiled):
    return [(tier, owner) for tier, owner in graph_tiers(tiled) if owner is not None]


def _names(tiled):
    return [(None if owner is None else owner.name, [n.name for n in tier.nodes])
            for tier, owner in graph_tiers(tiled)]


def _operands(node) -> list:
    return [e.src_node for e in sorted(node.inputs, key=lambda e: e.dst_id)]


def _unassembled(cand, monkeypatch):
    """The tiled graph as the tiler alone builds it, the repair still on the tiled max:
    what ``assemble`` is handed by ``apply_tiling``, open to doctoring."""
    with monkeypatch.context() as patch:
        patch.setattr(stream, "assemble", lambda tiled, flat_graph=None: tiled)
        return apply_tiling(cand)


def _code(tiled) -> str:
    """The passes and codegen ``build_candidate_code`` runs after ``schedule_kernel``."""
    g = passes.annotate_args(tiled, is_main=True)
    g = passes.annotate_tinfo(g, is_main=True)
    g = passes.annotate_tc_layout(g)
    g = passes.annotate_fragment_layout_conflicts(g)
    return TilelangCodeGen().gen(g)


def _calls(code, macro):
    """The statements of one macro body, one per line, allocations folded onto one line."""
    start = code.index(f"def {macro}(")
    body = code[code.index("):\n", start) + 3:]
    body = body[: body.index("\n\n\n")] if "\n\n\n" in body else body
    return [re.sub(r"\s+", " ", s).strip() for s in re.split(r"\n(?=    \S)", body) if s.strip()]


def _macro_calls(code, macro):
    return [s for s in _calls(code, macro) if s.startswith("ukernel_")]


def _retile(tier, node, *, shape=None, tile=None):
    it = tmap_by_name(tier)[node.name]
    tier.tmap[node] = Iterator(
        it.offset, shape=it.shape if shape is None else shape,
        tile_size=it.tile_size if tile is None else tile, axes=it.axes,
    )


def _no_state(tiled) -> bool:
    """Whether no tier of ``tiled`` has loop state, written out or folded in place."""
    return not any(
        tier.feedback or tier.lag_nodes or tier.accum_scale
        or [n for n in tier.nodes
            if n.name.endswith(("_prev", "_new", "_scaled", "_upd0", "_upd1"))]
        for tier, _ in graph_tiers(tiled))


@pytest.fixture(scope="module")
def prefill():
    a = _attention(X.flash_attention, PREFILL)
    a.cand = _pick(a.ir, [1, 128, 64], **{a.score.name: 64, a.max.name: 32,
                                         a.rowsum.name: 32, a.value.name: 32})
    return a


@pytest.fixture(scope="module")
def small():
    a = _attention(X.flash_attention, SMALL)
    looped = {a.score.name: 64, a.max.name: 32, a.rowsum.name: 32, a.value.name: 32}
    whole = {a.score.name: 64, a.max.name: 256, a.rowsum.name: 256, a.value.name: 256}
    a.looped = _pick(a.ir, [1, 64, 32], **looped)
    a.one_tile = _pick(a.ir, [1, 64, 32], **whole)
    return a


@pytest.fixture(scope="module")
def returned():
    """The flash form that also returns its max."""
    a = _attention(X.flash_and_its_max, SMALL)
    a.cand = _pick(a.ir, [1, 64, 32], **{a.score.name: 64, a.max.name: 32,
                                        a.rowsum.name: 32, a.value.name: 32})
    return a


# ---------------------------------------------------------------------- the hook, and off


def test_a_tiling_without_a_conflict_never_reaches_the_repair(monkeypatch):
    ir = X.lowered(X.flash_attention, SMALL)

    def tripwire(*args, **kwargs):
        raise AssertionError("the repair ran on a tiling without a conflict")

    for hook in ("assemble", "carry_early", "fuse_loop_state"):
        monkeypatch.setattr(stream, hook, tripwire)
    # searched without a repair: the tilings whose tile maps agree
    cands = search_tiling(ir, topk=1000)
    assert cands and not any(c.conflicts for c in cands)
    for cand in cands:
        for build in (apply_tiling, schedule_kernel):
            try:
                tiled = build(cand)
            except ScheduleRejected:
                continue  # what the tiler refuses, it refuses as before
            assert _no_state(tiled)


def test_the_engine_is_not_even_imported_by_the_tiler(tmp_path):
    """Tiling a graph is the scheduler's business: the update search is not loaded for it,
    with or without a max in the graph, and not for a loop that is handed its repair."""
    script = (
        "import sys\n"
        "from cleave.schedule import apply_tiling, search_tiling\n"
        "from cleave.schedule.tiling import schedule_kernel\n"
        "from tests._graphs import mha_bhsd_graph\n"
        "from tests import _explicit_softmax as X\n"
        "shapes = dict(H=32, SQ=64, SKV=256, D=64)\n"
        "for ir in (mha_bhsd_graph(1, 32, 4096, 4096, 64),\n"
        "           X.lowered(X.flash_attention, shapes)):\n"
        "    cands = search_tiling(ir, topk=4)\n"
        "    assert cands\n"
        "    for c in cands:\n"
        "        try:\n"
        "            apply_tiling(c)\n"
        "        except Exception as e:\n"
        "            assert type(e).__name__ == 'ScheduleRejected', e\n"
        "looped = [c for c in X.candidates(X.repaired_ir(X.flash_attention, shapes), topk=4)\n"
        "          if c.conflicts]\n"
        "assert looped\n"
        "for c in looped:\n"
        "    schedule_kernel(c)\n"
        "loaded = [m for m in ('cleave.pipeline.update',) if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CLEAVE_CACHE_ROOT=str(tmp_path))
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "python"), env.get("PYTHONPATH", "")]
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_assemble_returns_a_graph_without_a_repair_as_it_came(small, monkeypatch):
    tiled = _unassembled(small.looped, monkeypatch)
    _find(tiled, small.max.name)[2].repair = None
    before = _names(tiled)

    def tripwire(graph):
        raise AssertionError("a graph without a repair was opened for editing")

    monkeypatch.setattr(stream, "edit_graph", tripwire)
    assert stream.assemble(tiled, small.ir) is tiled
    assert _names(tiled) == before and tiled.locked


# ------------------------------------------------------------------------------- looped


def test_carried_tier(prefill):
    m, rowsum, value = prefill.max, prefill.rowsum, prefill.value
    tiled = schedule_kernel(prefill.cand)
    (loop, owner), = _loops(tiled)
    carried = _find(tiled, m.name)[2]
    m_prev, step, alpha = (_find(tiled, f"{m.name}_{s}")[2] for s in ("prev", "upd0", "upd1"))

    # the carried max is appended: the reductions keep their accumulator positions
    assert [n.name for n in loop.accum_nodes] == [rowsum.name, value.name, m.name]
    assert loop.accum_nodes[2] is carried and [n.name for n in loop.lag_nodes] == [m_prev.name]
    assert {acc.name: f.name for acc, f in loop.accum_scale.items()} == {
        rowsum.name: alpha.name, value.name: alpha.name}
    assert all(f is alpha for f in loop.accum_scale.values())
    assert owner.get_shape(2) == carried.get_shape(0)
    assert not loop.feedback  # folded in place: nothing is left written out

    # wiring: the max and the shifted scores are the flat graph's; the repair is the update's
    scores = carried.inputs[0].src_node
    assert scores.name == "div_4" and scores.out_dtype == "float32"
    shifted = _find(tiled, "sub_6")[2]
    assert [e.src_node for e in shifted.inputs] == [scores, carried]
    assert _find(tiled, prefill.exp.name)[2].inputs[0].src_node is shifted
    assert type(m_prev) is Copy and m_prev.inputs[0].src_node is carried
    assert type(step) is Sub and [e.src_node for e in step.inputs] == [m_prev, carried]
    assert type(alpha) is Exp and alpha.inputs[0].src_node is step
    for node in (carried, m_prev, step, alpha, shifted):
        assert node.out_dtype == "float32", node.name

    # the sentinel is this instance's start value; the class default is still the identity
    assert carried.accum_init == NEG_FLT_MAX and ReduceMax.accum_init == -float("inf")
    assert ReduceMax.carry_init == NEG_FLT_MAX
    assert all(getattr(acc, "accum_init", None) is None for acc in loop.accum_nodes[:2])

    # the repair is consumed on the tiled node; the candidate keeps it, and the flat graph
    # has none and gains nothing
    site = carried.site
    assert carried.repair is None and prefill.cand.repairs[m.name] is not None
    assert site == stream.Site(m.name, owner.name, axis=1, extent=4096, block=4096, step=32,
                               repaired=(rowsum.name, value.name))
    assert stream.sites(tiled) == [site]
    assert not [n for n in prefill.ir.nodes if n.name.startswith(f"{m.name}_")]
    assert "repair" not in vars(m) and "site" not in vars(m)
    assert m.accum_init == -float("inf") and "accum_init" not in vars(m)

    # what ``apply_tiling`` hands over: the same loop with its state written out
    explicit = apply_tiling(prefill.cand)
    (loop, _), = _loops(explicit)
    states = (rowsum.name, value.name, m.name)
    assert [n.name for n in loop.accum_nodes] == [f"{s}_new" for s in states]
    assert {new.name: prev.name for new, prev in loop.feedback.items()} == {
        f"{s}_new": f"{s}_prev" for s in states}
    assert all(type(prev) is StatePrev and not prev.inputs for prev in loop.feedback.values())
    assert {prev.name: prev.init for prev in loop.feedback.values()} == {
        f"{rowsum.name}_prev": None, f"{value.name}_prev": None, f"{m.name}_prev": NEG_FLT_MAX}
    m_new = _find(explicit, f"{m.name}_new")[2]
    assert type(m_new) is Max and [n.name for n in _operands(m_new)] == [f"{m.name}_prev", m.name]
    # the tile is shifted by the new max, and the old one is rescaled away from it
    assert _operands(_find(explicit, "sub_6")[2])[1] is m_new
    assert [n.name for n in _operands(_find(explicit, f"{m.name}_upd0")[2])] == [
        f"{m.name}_prev", f"{m.name}_new"]
    assert not loop.lag_nodes and not loop.accum_scale
    assert stream.sites(explicit) == [site]


def test_carried_kernel_text(prefill):
    m, l, o = prefill.max.name, prefill.rowsum.name, prefill.value.name
    code = build_candidate_code(prefill.cand)
    owner = _loops(schedule_kernel(prefill.cand))[0][1].name
    # per iteration: snapshot, fold the tile's max in, the flat graph's shift and exp, the
    # update's factor, and each accumulator repaired right before it accumulates
    calls = [re.sub(r"PlaceHolder_\w+", "P", c) for c in _macro_calls(code, f"{owner}_iter")]
    assert calls[2:] == [
        f"ukernel_copy_1dims_rr(t_{m}, t_{m}_prev)",
        f"ukernel_reduce_max_axis2_rr(t_div_4, t_{m})",
        f"ukernel_sub_broadcast_0_2dims_rrr(t_div_4, t_{m}, t_sub_6)",
        "ukernel_exp_2dims_rr(t_sub_6, t_exp_7)",
        f"ukernel_sub_1dims_rrr(t_{m}_prev, t_{m}, t_{m}_upd0)",
        f"ukernel_exp_1dims_rr(t_{m}_upd0, t_{m}_upd1)",
        f"ukernel_rescale_1dims_rr(t_{m}_upd1, t_{l})",
        f"ukernel_reduction_axis2_rr(t_exp_7, t_{l})",
        f"ukernel_rescale_lead1_2dims_rr(t_{m}_upd1, t_{o})",
        f"ukernel_mma_rsr(t_exp_7_cast, P, t_{o})",
    ]
    # the parent tier fills the carried max with the sentinel and clears the sums
    main = _calls(code, "main_kernel_iter")
    assert f"T.fill(t_{m}, -3.4028234663852886e38)" in main
    assert f"T.clear(t_{l})" in main and f"T.clear(t_{o})" in main
    assert "infinity" not in code
    assert f"t_{m}: T.Tensor((128), \"float32\")" in code


def test_carried_over_the_first_non_batch_axis():
    ir = X.repaired_ir(X.column_average, COLUMN)
    (m,) = X.maxes(ir)
    sums = [n for n in ir.nodes if type(n) is ReduceSum]
    cand = _pick(ir, [1, 64], **{m.name: 32, **{n.name: 32 for n in sums}})
    tiled = schedule_kernel(cand)
    loop, owner, carried = _find(tiled, m.name)
    shifted = _find(tiled, "sub_3")[2]
    (site,) = stream.sites(tiled)

    # flat axis 1 of (H, K, N) is axis 0 of the loop's (K-slice, N) tile
    assert site.axis == 0 and (site.extent, site.block, site.step) == (4096, 4096, 32)
    assert (carried.axis, carried.axis_arg) == (0, 0) and shifted.broadcast == 1
    assert tuple(tmap_by_name(loop)[m.name].tile_size) == (64,)
    code = build_candidate_code(cand)
    calls = _macro_calls(code, f"{owner.name}_iter")
    assert any(c.startswith("ukernel_reduce_max_axis0_rr(") for c in calls)
    assert any(c.startswith("ukernel_sub_broadcast_1_2dims_rrr(") for c in calls)
    assert sum(c.startswith("ukernel_rescale_1dims_rr(") for c in calls) == 2


def test_a_returned_max_is_carried_not_duplicated(returned):
    """The max a split partial hands on next to its sums: the loop's own carried max (a
    float32 statistic) is what leaves the kernel, stored in the dtype the program returns
    it in; no second max."""
    m = returned.max.name
    tiled = schedule_kernel(returned.cand)
    (loop, owner), = _loops(tiled)
    carried = _find(tiled, m)[2]
    assert sum(type(n) is ReduceMax for t, _ in graph_tiers(tiled) for n in t.nodes) == 1
    assert [n.name for n in loop.accum_nodes] == [returned.rowsum.name, returned.value.name, m]
    assert carried.accum_init == NEG_FLT_MAX and carried.inputs[0].src_node.name == "div_4"
    assert _find(tiled, f"{m}_prev")[2].inputs[0].src_node is carried
    assert {acc.name for acc in loop.accum_scale} == {returned.value.name, returned.rowsum.name}
    outputs = [n for n in tiled.nodes if n.is_output()]
    assert [str(n.get_dtype(0)) for n in outputs] == ["float16", "float16"]
    assert carried.out_dtype == "float32" and outputs[1].inputs[0].src_node.name == owner.name
    # written out, what leaves the loop for that output is the max's new value
    explicit = apply_tiling(returned.cand)
    (edge,) = [n for n in explicit.nodes if n.is_output()][1].inputs
    assert isinstance(edge, AccumEdge) and edge.accum_node.name == f"{m}_new"
    code = build_candidate_code(returned.cand)
    assert f"T.fill(t_{m}, -3.4028234663852886e38)" in _calls(code, "main_kernel_iter")
    assert f"ukernel_copy_1dims_rr(t_{m}, t_{m}_prev)" in _macro_calls(code, f"{owner.name}_iter")


# ------------------------------------------------------------------------------ one tile


def test_one_tile(small):
    m = small.max
    tiled = apply_tiling(small.one_tile)
    tier, owner, node = _find(tiled, m.name)
    assert tier is tiled and owner is None  # the whole row is in the block's tile
    assert stream.sites(tiled) == []
    # nothing assembled: the tiling has no conflict (it steps no loop under the max), so
    # the tiled max has no repair and starts at the identity
    assert not small.one_tile.conflicts and not small.one_tile.repairs
    assert getattr(node, "repair", None) is None and "accum_init" not in vars(node)
    assert _no_state(tiled) and _no_state(schedule_kernel(small.one_tile))

    main = _macro_calls(build_candidate_code(small.one_tile), "main_kernel_iter")
    at = main.index(f"ukernel_reduce_max_axis2_rr_clear(t_div_4, t_{m.name})")
    assert main[at + 1: at + 3] == [
        f"ukernel_sub_broadcast_0_2dims_rrr(t_div_4, t_{m.name}, t_sub_6)",
        "ukernel_exp_2dims_rr(t_sub_6, t_exp_7)",
    ]
    assert "T.fill" not in "".join(main) and "rescale" not in "".join(main)


def test_one_tile_reads_a_loop_accumulator_through_an_accum_edge():
    """``softmax(q @ k.mT) @ v`` in traced order: with QK^T looped over D the max and the
    shifted scores read an accumulator of that loop, both through an ``AccumEdge``. (The
    traced order has no repair: only the tilings that hold the row whole build.)"""
    a = _attention(X.unscaled_attention, SMALL, X.NO_RULE, X.NO_RULE)
    repair = X.repairer(a.ir, build=False)
    cands = search_tiling(a.ir, topk=1000, repair=repair)
    built = []
    for cand in cands:
        try:
            built.append((cand, apply_tiling(cand)))
        except ScheduleRejected:
            pass
    # (64 query rows have no 256-thread tiling: the value matmul would read 8 rows a warp
    # of the exp's registers, TCPolicy._register_operand_layout_conflict)
    # 16 tilings as before; the 12 that loop under the max are rejected with the engine's
    # reason instead of being refused by the tiler
    assert len(built) == 4 and len(cands) == 4
    assert repair.reasons == {a.ir.hand[a.max.name]: 12}
    through_loop = 0
    for cand, tiled in built:
        m = _find(tiled, a.max.name)[2]
        shifted = _find(tiled, next(n.name for n in a.ir.nodes if type(n) is Sub))[2]
        assert stream.sites(tiled) == []
        edges = [m.inputs[0], shifted.inputs[0]]
        if isinstance(edges[0].src_node, GraphNode):
            through_loop += 1
            for edge in edges:
                assert isinstance(edge, AccumEdge) and edge.accum_node.name == a.score.name
                assert any(edge is e for e in edge.src_node.outputs)
        assert "ukernel_reduce_max_axis2_rr_clear(" in build_candidate_code(cand)
    assert through_loop == 2


def test_one_tile_over_the_first_axis():
    ir = X.repaired_ir(X.column_average_2d, dict(K=256, N=1024))
    (m,) = X.maxes(ir)
    sums = [n for n in ir.nodes if type(n) is ReduceSum]
    cand = _pick(ir, [32], **{m.name: 256, **{n.name: 256 for n in sums}})
    tiled = apply_tiling(cand)
    tier, owner, node = _find(tiled, m.name)
    assert owner is None and (node.axis, node.axis_arg) == (0, 0)
    assert next(n for n in tier.nodes if type(n) is Sub).broadcast == 1
    assert stream.sites(tiled) == []
    main = _macro_calls(build_candidate_code(cand), "main_kernel_iter")
    assert main[0].startswith("ukernel_reduce_max_axis0_gr_clear(")
    assert main[1].startswith("ukernel_sub_broadcast_1_2dims_rrr(")


# ------------------------------------------------------------ the tiers the tiler builds


@pytest.mark.parametrize(
    ("fn", "shapes", "kinds"),
    [
        (X.flash_attention, SMALL, {"looped", "one tile"}),
        (X.column_average, COLUMN, {"looped", "one tile"}),
        (X.column_average_2d, dict(K=4096, N=1024), {"looped", "one tile"}),
    ],
    ids=["last_axis", "first_axis_behind_a_batch_dim", "first_axis"],
)
def test_the_max_is_emitted_with_the_dim_of_the_sums_next_to_it(fn, shapes, kinds):
    """The max is a reduction over the softmax axis like the sums in its tier and gets its
    emitted ``dim`` the way they get theirs (``rebase_reduction_axis``, on the tile its
    operand is stored in): in every tiling that builds, looped or not, the two agree."""
    ir = X.repaired_ir(fn, shapes)
    (m,) = X.maxes(ir)
    seen = set()
    for cand in _proposed(ir):
        try:
            tiled = apply_tiling(cand)
        except ScheduleRejected:
            continue
        tier, _, node = _find(tiled, m.name)
        sums = [n for n in tier.nodes if type(n) is ReduceSum
                and (n.flat_axis, n.flat_axis_arg) == (node.flat_axis, node.flat_axis_arg)]
        assert sums, _names(tiled)
        for s in sums:
            assert (node.axis, node.axis_arg) == (s.axis, s.axis_arg), (cand.output_tile, s.name)
        seen.add("looped" if stream.sites(tiled) else "one tile")
    assert seen == kinds


def test_a_loop_tile_of_one_column_is_refused_as_a_single_row():
    """A loop tier carries the dims its block stores. Where a block holds one column of a
    column softmax, the tile of the max is empty of rows: the axis is found where the tile
    says it is (``Iterator.position``), and the refusal says what is wrong with the tiling."""
    ir = X.repaired_ir(X.column_average, COLUMN)
    (m,) = X.maxes(ir)
    reasons, single = Counter(), None
    for cand in _proposed(ir):
        try:
            apply_tiling(cand)
        except ScheduleRejected as e:
            reasons[stream.reason_key(e)] += 1
            if "holds a single row" in str(e):
                single = single or cand
    assert reasons == {
        f"{m.name}: its tile (N,) holds a single row": 11,
        f"{m.name}: one element of the reduced dim per iteration; the tile would lose that "
        "axis": 9,
    }
    assert single is not None


def test_added_nodes_say_which_dims_their_tiles_carry(small):
    """A loop tier's ``Iterator`` records the dims it carries (``axes``). The nodes the
    assembly adds for the max are row vectors like the max and carry what it carries; the
    ones it adds for an accumulator are tiled like the accumulator."""
    column = X.repaired_ir(X.column_average, COLUMN)
    (cm,) = X.maxes(column)
    sums = [n for n in column.nodes if type(n) is ReduceSum]
    looped = [
        (small.max.name, small.looped),  # (H, SQ, SKV): the softmax axis is the last one
        (cm.name, _pick(column, [1, 64], **{cm.name: 32, **{n.name: 32 for n in sums}})),
    ]

    def same(its, added, like):
        assert its[added].axes == its[like].axes
        assert tuple(its[added].tile_size) == tuple(its[like].tile_size)
        assert tuple(its[added].shape) == tuple(its[like].shape)

    for name, cand in looped:
        # written out (``apply_tiling``), then folded in place (``schedule_kernel``)
        for tiled, added in ((apply_tiling(cand), ("prev", "new", "upd0", "upd1")),
                             (schedule_kernel(cand), ("prev", "upd0", "upd1"))):
            tier, owner, _ = _find(tiled, name)
            its = tmap_by_name(tier)
            assert owner is not None and its[name].axes == (1,)
            for suffix in added:
                same(its, f"{name}_{suffix}", name)
            under = [new.name[: -len("_new")] for new in tier.feedback if new.name != f"{name}_new"]
            assert len(under) == (2 if tier.feedback else 0)
            for state in under:  # an accumulator under the max: rescaled, then added to
                for suffix in ("prev", "scaled", "new"):
                    same(its, f"{state}_{suffix}", state)
    # the main tier's tiles are over every dim and record nothing
    tiled = apply_tiling(small.one_tile)
    tier, owner, _ = _find(tiled, small.max.name)
    assert owner is None and tmap_by_name(tier)[small.max.name].axes is None


def test_a_unit_batch_dim_leads_like_any_other():
    """The accumulators must lead with the max's own dims (``Rescale(lead)`` multiplies
    element ``[i, ..]`` by factor element ``[i]``), which is read off where each output dim
    comes from. A unit dim comes from nowhere -- one head, a batch of one (MLA decode) --
    on both sides, and is the same dim: every looped tiling is assembled."""
    ir = X.repaired_ir(X.flash_attention, dict(H=1, SQ=64, SKV=256, D=64))
    (m,) = X.maxes(ir)
    assert int(m.get_shape()[0]) == 1
    built = Counter()
    for cand in _proposed(ir):
        try:
            tiled = schedule_kernel(cand)
        except ScheduleRejected as e:
            raise AssertionError(f"refused: {e}") from e
        built["looped" if stream.sites(tiled) else "one tile"] += 1
    assert built["looped"] > 0, built


def test_a_max_of_logits_in_storage_reads_them_as_stored():
    """``softmax(x) @ v`` with ``x`` an fp16 input: the max reads storage and is float32;
    the subtraction and the exp are float32 compute nodes of the flat graph, so nothing has
    to be rebuilt for the carried form."""
    ir = X.repaired_ir(X.flash_rows, dict(R=256, C=4096, D=64))
    (m,) = X.maxes(ir)
    (exp,) = X.exps(ir)
    assert (m.dtype, m.out_dtype) == ("float16", "float32")
    assert exp.dtype == "float32" and exp.inputs[0].src_node.out_dtype == "float32"
    reducers = [n for n in ir.nodes if type(n) in (ReduceSum, Matmul)]
    # (the policy starts a max of 16-bit logits where its read fills a transaction, 64
    # keys, and what loops with it starts there too)
    cand = _pick(ir, [128, 64], **{m.name: 64, **{n.name: 64 for n in reducers}})
    tiled = schedule_kernel(cand)
    (site,) = stream.sites(tiled)
    tier, _, node = _find(tiled, m.name)
    assert node.inputs[0].src_node.is_placeholder() and _find(tiled, exp.name)[2].dtype == "float32"
    assert set(site.repaired) == {n.name for n in reducers}
    assert "ukernel_rescale" in build_candidate_code(cand)


# ---------------------------------------------------------------------------- properties


@pytest.mark.parametrize("which", ["looped", "one_tile"])
def test_idempotent(small, which):
    cand = getattr(small, which)
    tiled = apply_tiling(cand)
    before = _names(tiled)
    assert stream.assemble(tiled, small.ir) is tiled and _names(tiled) == before
    assert stream.fuse_loop_state(tiled) is tiled
    folded = _names(tiled)
    assert (folded == before) == (which == "one_tile")
    assert stream.fuse_loop_state(tiled) is tiled and _names(tiled) == folded
    assert stream.assemble(tiled, small.ir) is tiled and _names(tiled) == folded
    assert _code(tiled) == build_candidate_code(cand)


@pytest.mark.parametrize("which", ["looped", "one_tile"])
def test_clone_generates_the_same_text(small, which):
    tiled = apply_tiling(getattr(small, which))
    clone = tiled.clone()
    # the state that is written out is the clone's own (``Graph.feedback`` names its
    # nodes): each graph is folded by itself, the clone first
    assert _code(stream.fuse_loop_state(clone)) == _code(stream.fuse_loop_state(tiled))


_SEED_SCRIPT = """
import hashlib, json
from cleave.core.errors import ScheduleRejected
from cleave.runtime.compile import build_candidate_code
from cleave.schedule import search_tiling
from tests import _explicit_softmax as X

out = {}
for name, fn, shapes, refused in (
    ("attention", X.flash_attention, dict(H=32, SQ=64, SKV=256, D=64), ()),
    ("rows", X.flash_rows, dict(R=256, C=4096, D=64), ()),
    ("softmax", X.softmax_rows, dict(R=64, C=1024), ()),
):
    ir = X.repaired_ir(fn, shapes, *refused)
    cands = search_tiling(ir, topk=1000, repair=X.repairer(ir, build=False))
    for i, cand in enumerate(cands):
        try:
            code = build_candidate_code(cand)
        except ScheduleRejected as e:
            out[f"{name} {i}"] = f"refused: {e}"
            continue
        kind = "looped" if "ukernel_rescale" in code else "one-tile"
        out[f"{name} {i}"] = kind + " " + hashlib.sha256(code.encode()).hexdigest()
print(json.dumps(out))
"""


def test_text_does_not_depend_on_the_hash_seed(tmp_path):
    """The assembly edits a locked graph, whose node-keyed dicts hash placeholders and loop
    nodes by structure: an edit that leaves one of them keyed by a stale hash loses the
    entry, or not, depending on the process hash seed. Every candidate of three graphs --
    an attention whose max reads a float32 tile, one whose max reads fp16 storage, and a
    returned softmax, whose every tiling that loops the row is rejected before it gets here
    (its exp is read next to the row sum, outside the loop) -- generates the same text, or
    is refused alike, under three seeds."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CLEAVE_CACHE_ROOT=str(tmp_path))
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "python"), env.get("PYTHONPATH", "")]
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", _SEED_SCRIPT], cwd=ROOT,
                         env=dict(env, PYTHONHASHSEED=str(seed)),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for seed in (0, 1, 2)
    ]
    results = []
    for proc in procs:
        out, err = proc.communicate()
        assert proc.returncode == 0, err[-2000:]
        results.append(json.loads(out.strip().splitlines()[-1]))

    first = results[0]
    assert all(other == first for other in results[1:])
    served = {"attention": {"looped", "one-tile"}, "rows": {"looped"}, "softmax": {"one-tile"}}
    for graph, kinds in served.items():
        got = {v.split()[0] for k, v in first.items() if k.startswith(graph)}
        assert got - {"refused:"} == kinds, (graph, got)


def test_every_assembly_builds_its_own_nodes(small):
    """Two tilings of one flat graph get distinct loop state; the flat graph and the
    candidate's repair are left as they were."""
    repair = small.looped.repairs[small.max.name]
    first, second = apply_tiling(small.looped), apply_tiling(small.looped)
    names = [f"{small.max.name}_{s}" for s in ("prev", "new", "upd0", "upd1")] + [
        f"{acc.name}_{s}" for acc in (small.rowsum, small.value)
        for s in ("prev", "scaled", "new")]
    for name in names:
        assert _find(first, name)[2] is not _find(second, name)[2]
    assert _code(stream.fuse_loop_state(first)) == _code(stream.fuse_loop_state(second))
    assert not [n for n in small.ir.nodes if n.name in names]
    assert "repair" not in vars(small.max) and "site" not in vars(small.max)
    assert small.looped.repairs == {small.max.name: repair}
    assert repair == X.hand_repair(small.ir, *X.conflicts_of(small.ir))


# ------------------------------------------------------------------------------ lowering


def test_carried_kernel_lowers_without_a_gpu(prefill):
    m = prefill.max.name
    cuda = lower_to_cuda(build_candidate_code(prefill.cand))
    # the carried max starts at the most negative finite float32, not at -inf
    assert "-0x1.fffffep+127f" in cuda
    # the snapshot is taken before the max of this tile is folded in ...
    snapshot = cuda.index(f"t_{m}_prev[")
    snapshot = cuda.index(f"t_{m}_prev[", snapshot + 1)  # past the declaration
    fold = cuda.index("tl::MaxOp")
    assert snapshot < fold
    # ... and both accumulators are multiplied by the factor before this tile is added
    alpha = cuda.index(f"t_{m}_upd1[", cuda.index(f"expf(t_{m}_upd0["))
    assert fold < alpha < cuda.index("tl::SumOp")
    assert len(re.findall(rf"\* t_{m}_upd1\[", cuda)) == 2


def test_one_tile_kernel_lowers_without_a_gpu(small):
    cuda = lower_to_cuda(build_candidate_code(small.one_tile))
    assert cuda.index("tl::MaxOp") < cuda.index("expf(") < cuda.index("tl::SumOp")
    assert "0x1.fffffep+127f" not in cuda


def test_returned_max_kernel_lowers_without_a_gpu(returned):
    cuda = lower_to_cuda(build_candidate_code(returned.cand))
    assert "-0x1.fffffep+127f" in cuda
    assert len(re.findall(rf"\* t_{returned.max.name}_upd1\[", cuda)) == 2


# ------------------------------------------------------------------------------ refusals
#
# Each doctor edits the unassembled tiled graph of the looped tiling of ``small`` (or the
# repair on its max) into the state one refusal is for; ``assemble`` must refuse it with
# its text and edit nothing.


def _repair(t, **changes):
    t.max.repair = dataclasses.replace(t.max.repair, **changes)


def _axis_outside_the_tile(t):  # L1: the scores' tile carries the queries only
    scores = t.max.inputs[0].src_node
    it = tmap_by_name(t.tier)[scores.name]
    t.tier.tmap[scores] = Iterator(it.offset, shape=(64,), tile_size=(64,), axes=(1,))


def _block_holds_half_the_row(t):  # L2
    _retile(t.tier, t.max.inputs[0].src_node, shape=(64, 128))


def _one_element_steps(t):  # L3
    _retile(t.tier, t.max.inputs[0].src_node, tile=(64, 1))


def _wrong_trip_count(t):  # L4
    t.tier.extent = 4


def _not_float32(t):  # L5
    t.max.out_dtype = "float16"


def _single_row(t):  # L6
    _retile(t.tier, t.max, tile=(1,))


def _reduction_not_in_the_loop(t):  # L7
    _repair(t, loops=t.max.repair.loops + ("nope",),
            updates=t.max.repair.updates + (("nope", rescaled(X.FACTOR)),))


def _accumulator_without_a_rule(t):  # L8
    _repair(t, loops=tuple(name for name in t.max.repair.loops if name != t.value.name),
            updates=tuple(u for u in t.max.repair.updates if u[0] != t.value.name))


def _accumulator_starts_elsewhere(t):  # L9
    t.rowsum.accum_init = 1.0


def _already_repaired(t):  # L10
    t.tier.accum_scale[t.rowsum] = next(n for n in t.tier.nodes if n.name.startswith("div_"))


def _rows_do_not_lead(t):  # L11
    _retile(t.tier, t.value, tile=(32, 32))


def _unit_extent_accumulator(t):  # L12
    _retile(t.tier, t.value, tile=(64, 1))


def _read_outside(t):  # L13
    reader = next(n for n in t.tiled.nodes if n.name.startswith("div_"))
    t.exp._out_edges.append(Edge(t.exp, reader, 0, 0))


def _no_tile_op(t):  # L14
    _repair(t, updates=tuple(
        (state, update if state == t.max.name else rescaled(("max", "m", "m'")))
        for state, update in t.max.repair.updates))


def _update_not_kept_in_place(t):  # L15: the tile is scaled, not the old value
    _repair(t, updates=tuple(
        (state, ("add", "a", ("mul", "r", X.FACTOR)) if state == t.rowsum.name else update)
        for state, update in t.max.repair.updates))


REFUSALS = [
    (_axis_outside_the_tile, r"the dim it reduces is not in the tile \(64,\) of its operand"),
    (_block_holds_half_the_row,
     r"the dim it reduces is spread over grid blocks \(128 of 256 per block\); a value "
     r"cannot be carried across blocks"),
    (_one_element_steps,
     r"one element of the reduced dim per iteration; the tile would lose that axis"),
    (_wrong_trip_count,
     r"GraphNode_\w+ iterates 4 times but the reduced dim is stepped 32 of 256"),
    (_not_float32, r"it is float16; a carried value starts at a float32 number"),
    (_single_row, r"its tile \(1,\) holds a single row"),
    (_reduction_not_in_the_loop,
     r"\['nope'\] read\(s\) it but not as accumulator\(s\) of the loop GraphNode_\w+ that "
     r"steps its dim"),
    (_accumulator_without_a_rule,
     r"accumulator mma_\d+ of GraphNode_\w+ is computed from it but has no update rule"),
    (_accumulator_starts_elsewhere,
     r"accumulator reduction_\w+ starts at 1.0; a repaired accumulator must start at zero"),
    (_already_repaired,
     r"accumulator reduction_\w+ is already repaired; one repair per accumulator"),
    (_rows_do_not_lead,
     r"accumulator mma_\d+ tile \(32, 32\) does not lead with the row tile \(64,\)"),
    (_unit_extent_accumulator, r"accumulator mma_\d+ has a unit extent in its tile \(64, 1\)"),
    (_read_outside,
     r"exp_\d+, computed from it per iteration, is read by \['div_\d+'\] outside GraphNode_\w+"),
    (_no_tile_op, r"the repair uses 'max', which has no tile op"),
    (_update_not_kept_in_place,
     r"the update of reduction_\w+, \(a \+ \(r \* exp\(\(m - m'\)\)\)\), is not its own op on "
     r"its old value and its tile, with or without one multiplication first; the loop "
     r"cannot keep it in place"),
]


def _doctored(a, cand, doctor, monkeypatch):
    tiled = _unassembled(cand, monkeypatch)
    tier, owner, m = _find(tiled, a.max.name)
    t = SimpleNamespace(tiled=tiled, tier=tier, owner=owner, max=m,
                        exp=_find(tiled, a.exp.name)[2])
    for role in ("rowsum", "value"):
        setattr(t, role, _find(tiled, getattr(a, role).name)[2])
    doctor(t)
    return t


def _assert_refused(t, flat_graph, text, name):
    before = _names(t.tiled)
    with pytest.raises(stream.RepairRefused) as raised:
        stream.assemble(t.tiled, flat_graph)
    assert re.fullmatch(rf"{name}: {text}", str(raised.value)), str(raised.value)
    assert isinstance(raised.value, ScheduleRejected)
    # nothing was edited: same nodes, still locked, the repair still there
    assert _names(t.tiled) == before and t.tiled.locked
    tier = _find(t.tiled, name)[0]
    assert not tier.feedback and not tier.lag_nodes
    assert _find(t.tiled, name)[2].repair is not None


@pytest.mark.parametrize(("doctor", "text"), REFUSALS,
                         ids=[d.__name__.lstrip("_") for d, _ in REFUSALS])
def test_looped_tiling_refused(small, doctor, text, monkeypatch):
    t = _doctored(small, small.looped, doctor, monkeypatch)
    assert t.owner is not None
    _assert_refused(t, small.ir, text, small.max.name)


def test_every_refusal_text_is_pinned():
    """L1-L14 of the design and the update a loop cannot keep in place (L15), each exactly
    once above."""
    assert len(REFUSALS) == 15 and len({d for d, _ in REFUSALS}) == 15


def test_a_doctored_tiling_is_assembled_once_put_right(small, monkeypatch):
    """The refusals are about the tiling: the same unassembled graph, undoctored, is."""
    t = _doctored(small, small.looped, lambda t: None, monkeypatch)
    assert stream.assemble(t.tiled, small.ir) is t.tiled
    assert [s.full for s in stream.sites(t.tiled)] == [small.max.name]


def test_one_accumulator_repaired_for_two_maxes_is_refused():
    """``sum(pa * pb)`` sits under the maxes of two softmaxes. With a repair for both, the
    assembly still keeps one factor per accumulator: the sum would be repaired for one of
    them only (``Graph.accum_scale`` holds one factor), so the tiling is refused."""
    ir = X.repaired_ir(X.two_softmaxes, dict(R=256, C=4096), None, None)
    first, second = X.conflicts_of(ir)
    (shared,) = set(first.loops) & set(second.loops)
    texts, built = Counter(), Counter()
    for cand in _proposed(ir):
        try:
            tiled = apply_tiling(cand)
        except stream.RepairRefused as e:
            texts[stream.reason_key(e)] += 1
            continue
        built["looped" if stream.sites(tiled) else "one tile"] += 1
    wanted = {f"{x}: accumulator {shared} is already repaired; one repair per accumulator"
              for x in (first.full, second.full)}
    assert set(texts) & wanted and built == {"one tile": 2}, (texts, built)


# ------------------------------------------------------------- out-of-step step maps, C1/C2
#
# The policy resolves a conflict to steps that agree: the max steps with the loop that
# carries it (``DefaultPolicy._resolve``). A step map made by hand is held to that by
# ``apply_tiling`` (``tiling._refuse_carried_out_of_step``), before anything is built.


def _restepped(cand, **steps):
    """``cand`` with the reduction steps of the named nodes replaced, its conflict and its
    repair kept: a step map the policy does not emit, built by hand."""
    stepped = copy.copy(cand)
    stepped.rstep_map = {node: {axis: steps.get(node.name, step) for axis, step in own.items()}
                         for node, own in cand.rstep_map.items()}
    return stepped


def _carried_by(m, loop, step, own):
    return (f"{m} is carried by the loop of {loop}, which steps {step}, but is itself stepped "
            f"{own}: one loop counter advances both")


def _needed_whole(m, reader, own):
    return (f"{m} is stepped {own} but {reader}, which reads its finished value, is not: the "
            "value would be needed whole and per iteration at once")


# label -> (steps of (max, row sum, value matmul), what apply_tiling says (None: it builds))
OUT_OF_STEP = {
    "in step": ((32, 32, 32), lambda a: None),
    "the max whole, the sums stepped": (
        (256, 32, 32), lambda a: _carried_by(a.max.name, a.value.name, 32, 256)),
    "the max stepped 64, the sums 32": (
        (64, 32, 32), lambda a: _carried_by(a.max.name, a.value.name, 32, 64)),
    "only the row sum stepped": (
        (256, 32, 256), lambda a: _carried_by(a.max.name, a.rowsum.name, 32, 256)),
    "only the value matmul stepped": (
        (256, 256, 32), lambda a: _carried_by(a.max.name, a.value.name, 32, 256)),
    "the max and the row sum stepped, the value matmul whole": (
        (32, 32, 256), lambda a: _needed_whole(a.max.name, a.value.name, 32)),
    # (the conflict says the max is carried, whatever the map steps; a map that stepped
    # no loop under the max used not to carry it, and got the tiler's refusal of a loop
    # of the max alone)
    "the max stepped alone": (
        (32, 256, 256), lambda a: _needed_whole(a.max.name, a.value.name, 32)),
}


@pytest.mark.parametrize("label", list(OUT_OF_STEP))
def test_out_of_step_maps(small, label):
    """The hand-built step maps of the design (C1 four times, C2 twice) and the map that is
    in step, on the looped tiling of the flash graph with its conflict and its repair: the
    exact refusal of ``apply_tiling``, and nothing written on the flat graph."""
    (m, l, o), wanted = OUT_OF_STEP[label]
    cand = _restepped(small.looped, **{small.max.name: m, small.rowsum.name: l,
                                      small.value.name: o})
    assert cand.conflicts and cand.repairs
    if wanted(small) is None:
        assert [s.full for s in stream.sites(apply_tiling(cand))] == [small.max.name]
    else:
        with pytest.raises(ScheduleRejected) as refusal:
            apply_tiling(cand)
        assert str(refusal.value) == wanted(small), label
    assert "repair" not in vars(small.max) and "site" not in vars(small.max)


def test_a_taken_node_name_is_a_bug_not_a_refusal(small, monkeypatch):
    tiled = _unassembled(small.looped, monkeypatch)
    next(n for n in tiled.nodes if n.name.startswith("div_")).name = f"{small.max.name}_prev"
    with pytest.raises(AssertionError, match="already taken in this graph"):
        stream.assemble(tiled, small.ir)


def test_every_codegen_caller_gets_the_assembly(prefill):
    """The assembly is the tail of ``apply_tiling`` and the fold of its state the next step
    of ``schedule_kernel``, so a caller that schedules and runs the codegen passes itself
    -- the snapshot mirror does -- emits the same kernel as the default build, not a max
    of one slice. One that stops at ``apply_tiling`` emits nothing: the code generator
    refuses a loop whose state is still written out."""
    from tests.pipeline._pipeline import _build_code

    code = _build_code(prefill.cand, False)
    assert code == build_candidate_code(prefill.cand)
    assert f"ukernel_rescale_1dims_rr(t_{prefill.max.name}_upd1" in code
    with pytest.raises(AssertionError, match="of this loop is still explicit"):
        _code(apply_tiling(prefill.cand))
