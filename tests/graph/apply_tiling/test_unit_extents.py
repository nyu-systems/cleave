"""A loop tier is handed the tiles its parent stores.

A kernel stores a tile without its unit extents: the block's tile of a tensor is loaded,
or allocated, at the dims the block holds more than one element of. A loop is a macro
called with those buffers, and its own tiles (``Graph.tmap`` of the tier) say how it slices
them, so a tier tile has to have exactly the dims of the stored block tile.

``apply_tiling`` used to decide that by another rule -- keep a dim unless it is a batch dim
the *iteration* holds one element of -- which is the stored rank only when no other unit
extent is around. Two kinds of tiling fell outside it:

* a block one row (or one column) wide. The row dim is not a batch dim, so the tier kept
  it, and sliced a buffer that does not have it: ``Buffer is 1-dimensional (shape=(4096,)),
  but 2 index(es) were provided``. Every looped single-row candidate failed there;
* a loop that walks a batch dim one element at a time (a split axis at step 1). The tier
  dropped the dim although the block stores all of it, so every iteration was handed the
  whole block, and the paged recognizer read the row tile for the split step.

The first kind now builds and validates. The second is handed the right slices but still
has no kernel: the slice has no reduced axis left for ``T.reduce_*`` to name.

Two more things stood between a single-row tiling and a kernel, both in what is emitted:

* a value the block computes one element of (the row sum of a single row that is not
  looped, an elementwise op on it) was allocated as a scalar, ``T.alloc_fragment(())``,
  while the tier's parameters, the slices it is handed and a loop's accumulators all
  spell such a tile 1-D: the copy into the output failed on ``()`` against ``(1,)``;
* a loop that loads one column (or one element) per iteration was emitted as
  ``T.Pipelined`` with nothing TileLang can transfer, which loses the loop variable
  ("variables (i0,) are used, but are not passed in as API arguments").
"""

import re

import pytest

pytest.importorskip("tilelang")
pytest.importorskip("tvm")

from cleave.codegen.operands import kept_extents
from cleave.dynamic.paging import read_dense_combine
from cleave.ir.graph import Graph, GraphNode, OutputNode, PlaceHolderNode
from cleave.ir.graph_utils import find_topo_sort, gather_all_nodes
from cleave.ir.ops import Div, ReduceSum, wire_input
from cleave.runtime.compile import build_candidate_code
from cleave.schedule import apply_tiling

from tests._graphs import (
    batched_matmul_splitk_combine_graph,
    matmul_splitk_combine_graph,
    rowsum_graph,
)
from tests._lowering import lower_to_cuda
from tests._tolerances import tolerance_for
from tests.graph.apply_tiling._test_utils import (
    assert_candidate_compiles_and_runs,
    build_tiled_candidate,
)


def _candidate(graph, output_tile, **steps):
    rstep = {
        node.name: {} if node.name not in steps else {node.raxis[0].var.name: steps[node.name]}
        for node in graph.nodes
        if not node.is_placeholder() and not node.is_output()
    }
    assert set(steps) <= set(rstep), f"no such reduction: {set(steps) - set(rstep)}"
    return build_tiled_candidate(graph, output_tile, rstep)


def _loop(scheduled):
    (loop,) = [n for n in scheduled.nodes if isinstance(n, GraphNode)]
    return loop.graph


def _ints(extents):
    return tuple(int(e) for e in extents)


# name -> (graph builder, dims, output tile, steps, the operand's tier tile: (tile, of, axes))
SINGLE_ROW = {
    "rowsum_one_row": (rowsum_graph, (4096, 4096), [1], dict(rowsum_0=64),
                       ((64,), (4096,), (1,))),
    "combine_one_row": (matmul_splitk_combine_graph, (4, 128, 128), [1, 32], dict(reduction_0=2),
                        ((2, 32), (4, 32), (0, 2))),
    "combine_one_column": (matmul_splitk_combine_graph, (4, 128, 128), [32, 1], dict(reduction_0=2),
                           ((2, 32), (4, 32), (0, 1))),
    "batched_combine_one_row": (batched_matmul_splitk_combine_graph, (2, 4, 128, 128), [1, 1, 64],
                                dict(reduction_0=2), ((2, 64), (4, 64), (1, 3))),
    # every extent of the block is 1: the tile is stored 1-D, with its last dim
    "combine_one_element": (matmul_splitk_combine_graph, (4, 128, 128), [1, 1], dict(reduction_0=2),
                            ((2,), (4,), (0,))),
}
STEP_ONE = {
    "combine_step_one": (matmul_splitk_combine_graph, (4, 128, 128), [2, 16], dict(reduction_0=1),
                         ((1, 2, 16), (4, 2, 16), (0, 1, 2))),
    "batched_combine_step_one": (batched_matmul_splitk_combine_graph, (2, 4, 128, 128), [1, 2, 32],
                                 dict(reduction_0=1), ((1, 2, 32), (4, 2, 32), (1, 2, 3))),
}
# Tilings the old rule already got right: nothing about them may move.
CONTROLS = {
    "rowsum_eight_rows": (rowsum_graph, (4096, 4096), [8], dict(rowsum_0=64),
                          ((8, 64), (8, 4096), (0, 1))),
    "combine_step_two": (matmul_splitk_combine_graph, (4, 128, 128), [2, 16], dict(reduction_0=2),
                         ((2, 2, 16), (4, 2, 16), (0, 1, 2))),
    "batched_combine_step_two": (batched_matmul_splitk_combine_graph, (2, 4, 128, 128), [1, 2, 32],
                                 dict(reduction_0=2), ((2, 2, 32), (4, 2, 32), (1, 2, 3))),
}
TILINGS = {**SINGLE_ROW, **STEP_ONE, **CONTROLS}


@pytest.mark.parametrize("name", sorted(TILINGS))
def test_a_loop_tier_carries_the_dims_its_block_stores(name):
    build, dims, output_tile, steps, (tile, whole, axes) = TILINGS[name]
    scheduled = apply_tiling(_candidate(build(*dims), output_tile, **steps))
    tier = _loop(scheduled)

    (operand,) = [n for n in tier.nodes if isinstance(n, PlaceHolderNode)]
    it = tier.tmap[operand]
    assert (_ints(it.tile_size), _ints(it.shape), it.axes) == (tile, whole, axes)
    # ... which is the buffer the main tier stores for it and calls the loop with
    block_tile = scheduled.tmap[tier.binding[operand.name]].tile_size
    assert list(_ints(it.shape)) == (kept_extents(_ints(block_tile)) or [1])
    # ... and the dims of the node the tile stands for
    assert all(int(block_tile[axis]) == extent for axis, extent in zip(it.axes, it.shape))

    # An accumulator is not sliced by its loop, so its tile is its stored buffer as it is:
    # the tier allocates it at the tile and the reader indexes it at the stored rank.
    for node in tier.accum_nodes:
        acc = _ints(tier.tmap[node].tile_size)
        assert list(acc) == (kept_extents(acc) or [1]), (node.name, acc)


@pytest.mark.parametrize("name", sorted(SINGLE_ROW))
def test_a_loop_over_a_single_row_block_slices_the_stored_tile(name):
    """In the generated text: the loop declares its operand as the buffer it is called
    with, and indexes it with one slice per dim of that buffer."""
    build, dims, output_tile, steps, (tile, whole, _) = SINGLE_ROW[name]
    code = build_candidate_code(_candidate(build(*dims), output_tile, **steps))

    declared = [
        tuple(int(e) for e in shape.split(",") if e.strip())
        for shape in re.findall(r"PlaceHolder_A: T\.Tensor\(\(([^)]*)\)", code)
    ]
    # one iteration's tile, the loop's operand, the block's stored tile, the whole tensor
    assert declared == [tile, whole, whole, dims], declared
    # the loop's own slice of it comes first in the text, the grid's slice of the tensor last
    in_loop, in_grid = re.findall(
        r"PlaceHolder_A=_S\(\s*PlaceHolder_A\[(.*?)\],\s*squeeze_dim", code, flags=re.S
    )
    assert (in_loop.count(":"), in_grid.count(":")) == (len(whole), len(dims)), (in_loop, in_grid)


# The innermost extent of what the loop loads per iteration: a row of 32 or 64 elements, or
# -- one column, one element -- a single one, which TileLang cannot transfer in a pipeline.
LOOP_KIND = {
    "rowsum_one_row": "Pipelined",
    "combine_one_row": "Pipelined",
    "batched_combine_one_row": "Pipelined",
    "combine_one_column": "serial",
    "combine_one_element": "serial",
}


@pytest.mark.parametrize("name", sorted(SINGLE_ROW))
def test_a_loop_over_a_single_row_block_lowers(name):
    """CPU: TileLang takes the kernel. It used to stop at the first slice of the loop; a
    loop over single columns or single elements then stopped at the end of lowering, with
    its loop variable left outside the loop, until such a loop was emitted serially."""
    build, dims, output_tile, steps, _ = SINGLE_ROW[name]
    code = build_candidate_code(_candidate(build(*dims), output_tile, **steps))
    assert re.findall(r"for i0 in T\.(\w+)\(", code) == [LOOP_KIND[name]]
    assert "main_kernel" in lower_to_cuda(code)


@pytest.mark.parametrize("name", sorted(SINGLE_ROW))
def test_a_loop_over_a_single_row_block_validates(name):
    """GPU: the kernel of a looped single-row tiling is correct."""
    build, dims, output_tile, steps, _ = SINGLE_ROW[name]
    cand = _candidate(build(*dims), output_tile, **steps)
    assert_candidate_compiles_and_runs(cand, tolerance_for(build))


# -------------------------------------------------- a block that computes one element
def _one_row_not_looped():
    return _candidate(rowsum_graph(4096, 4096), [1], rowsum_0=4096)


def test_a_tile_of_one_element_is_allocated_one_dimensional():
    """The row sum of a single row, not looped: the block computes one element. Its
    buffer was allocated as a scalar while the output slice it is copied into is 1-D
    ("StructuralEqual check failed ... () ... (1,)"); every such candidate died at
    parse. It is allocated the way the rest of the kernel spells an all-unit tile."""
    code = build_candidate_code(_one_row_not_looped())
    assert "for i0 in" not in code
    assert re.findall(r"t_rowsum_0 = T\.alloc_fragment\(\((.*?)\), ", code) == ["1,"]
    assert "OutputNode: T.Tensor((1), " in code
    assert "main_kernel" in lower_to_cuda(code)


def test_an_elementwise_op_on_one_element_lowers():
    """CPU: ``rowsum(x) / y`` on single rows -- the divide's tile, and both its operands',
    hold one element -- whether the row sum is looped or not (7 of this program's 46
    tilings; TileLang: "ValueError: ()")."""
    import cleave.lang as cl
    from cleave.frontend import trace
    from cleave.pipeline.plans import lower
    from cleave.pipeline.superopt import GraphSet
    from cleave.schedule import search_tiling

    def rowsum_over(x: cl.Tensor["R", "C"], y: cl.Tensor["R", "ONE"]):
        return cl.sum(x, -1, keepdim=True) / y

    (graph,) = GraphSet.identity(trace(rowsum_over, dict(R=64, C=4096, ONE=1), cl.f16))
    (ir,) = lower(graph)
    single_rows = [c for c in search_tiling(ir, topk=1000) if list(c.output_tile) == [1]]
    steps = sorted(int(v) for c in single_rows for r in c.rstep_map.values() for v in r.values())
    assert steps[0] < 4096 and steps[-1] == 4096  # looped and not
    for cand in (single_rows[0], single_rows[-1]):
        code = build_candidate_code(cand)
        assert "T.alloc_fragment((), " not in code
        assert "main_kernel" in lower_to_cuda(code)


def test_a_block_that_computes_one_element_validates():
    """GPU: the single row that is not looped, against the reference."""
    assert_candidate_compiles_and_runs(_one_row_not_looped(), tolerance_for(rowsum_graph))


# ------------------------------------------------- a split axis walked one partial at a time
def _dense_combine_graph(split, rows, cols, from_end=False):
    """The combine the paged path reads: ``(split, rows)`` and ``(split, rows, cols)``
    partials summed over the split axis, then divided. ``from_end`` names that axis from
    the end (``-2`` and ``-3``)."""
    rowsum = ReduceSum((split, rows), axis=-2 if from_end else 0, dtype="float32",
                       out_dtype="float32", name="rowsum_combine_0")
    value = ReduceSum((split, rows, cols), axis=-3 if from_end else 0, dtype="float32",
                      out_dtype="float32", name="value_combine_0")
    div = Div((rows, cols), broadcast=0, dtype="float32", out_dtype="float32", name="div_0")
    wire_input(value, div, 0)
    wire_input(rowsum, div, 1)
    OutputNode(div, dtype="float16")
    nodes = gather_all_nodes(rowsum, value, div)
    return Graph(nodes=find_topo_sort([n for n in nodes if n.is_output()]))


@pytest.mark.parametrize("from_end", [False, True], ids=["from_front", "from_end"])
@pytest.mark.parametrize("rows", [1, 2, 4, 16])
@pytest.mark.parametrize("step", [1, 2, 4])
def test_the_recognizer_reads_the_split_step_off_the_split_axis(rows, step, from_end):
    """``read_dense_combine`` takes the value sum's step from the leading extent of its
    operand's tier tile. At step 1 the tier used to drop the split dim, so that extent was
    the row tile: 2, 4 and 4 for row tiles 2, 4 and 16 (capped at the split count)."""
    graph = _dense_combine_graph(4, 16, 64, from_end=from_end)
    cand = _candidate(graph, [rows, 64], value_combine_0=step, rowsum_combine_0=step)
    comb = read_dense_combine(apply_tiling(cand))
    assert (comb.split, comb.split_step) == (4, step)


def test_the_recognizer_asks_which_axis_a_sum_was_built_to_reduce():
    """Sums over the *rows* of each partial, not over the split axis: per-split
    normalisation, not a split combine. With one partial per block the split dim is a unit
    extent of every tile, so the emitted ``dim`` of both sums is 0 -- the first axis of
    the stored tile -- and the recognizer, which tested the emitted axis, took the graph
    for a combine over the split axis."""
    from cleave.dynamic.paging.recognize import NotDenseAttention

    split, rows, cols = 4, 16, 64
    rowsum = ReduceSum((split, rows), axis=1, dtype="float32", out_dtype="float32",
                       name="rowsum_combine_0")
    value = ReduceSum((split, rows, cols), axis=1, dtype="float32", out_dtype="float32",
                      name="value_combine_0")
    div = Div((split, cols), broadcast=0, dtype="float32", out_dtype="float32", name="div_0")
    wire_input(value, div, 0)
    wire_input(rowsum, div, 1)
    OutputNode(div, dtype="float16")
    nodes = gather_all_nodes(rowsum, value, div)
    graph = Graph(nodes=find_topo_sort([n for n in nodes if n.is_output()]))

    tiled = apply_tiling(_candidate(graph, [1, 64], value_combine_0=rows, rowsum_combine_0=rows))
    sums = {n.name: n for n in tiled.nodes if isinstance(n, ReduceSum)}
    assert {(n.flat_axis, n.axis, n.stored_axis) for n in sums.values()} == {(1, 0, 0)}
    with pytest.raises(NotDenseAttention, match=r"expected two reductions over the leading "
                                                r"\(split\) axis, got .*'rowsum_combine_0', 1"):
        read_dense_combine(tiled)


# ------------------------------------------- what a unit extent still leaves without a kernel
#
# A kernel stores a tile without its unit extents, and three kinds of op are emitted for
# the rank of the tensor, not of the tile. A tiling that hands one of them a buffer of
# lower rank used to be built and handed to TileLang, where it died with whatever the
# missing dim produced first ("Invalid reduce output shape", "not enough values to unpack",
# "Can't deduce copy extents", "Swizzle layout expects rank >= 2"). The default build
# refuses it, typed and with the reason.


def _build(cand):
    from cleave.core.errors import ScheduleRejected

    try:
        return build_candidate_code(cand), None
    except ScheduleRejected as refusal:
        return None, str(refusal)


@pytest.mark.parametrize("name", sorted(STEP_ONE))
def test_a_reduction_stepped_one_element_at_a_time_is_a_typed_refusal(name):
    build, dims, output_tile, steps, _ = STEP_ONE[name]
    cand = _candidate(build(*dims), output_tile, **steps)
    # apply_tiling schedules it: the paged path reads such a tiling (read_dense_combine)
    # and emits its own kernel for it.
    assert _loop(apply_tiling(cand)).extent == 4
    code, refusal = _build(cand)
    assert code is None and refusal == (
        "reduction_0 is handed one element of the axis it reduces per step (4 in all): the "
        "stored slice has no such axis to reduce over")


def test_an_elementwise_op_on_a_single_row_tile_is_a_typed_refusal():
    from tests._graphs import mha_split_combine_graph

    cand = _candidate(mha_split_combine_graph(32, 4, 4096, 64), [1, 1, 64],
                      value_combine_0=2, rowsum_combine_0=2)
    code, refusal = _build(cand)
    assert code is None and refusal == (
        "div_0 indexes 2 dims but its tile (1, 1, 64) is stored with 1: a unit extent that is "
        "not a batch dim is squeezed out of the tile")


def test_a_single_row_matmul_is_a_typed_refusal():
    from tests._graphs import matmul_graph

    graph = matmul_graph(128, 128, 4096)
    (mma,) = [n for n in graph.nodes if n.name == "mma_0"]
    cand = _candidate(graph, [1, 32], mma_0=32)
    code, refusal = _build(cand)
    assert code is None and refusal == (
        "mma_0: its result tile (32,) is stored with 1 dim(s); a matmul takes 2-D operands "
        "and gives a 2-D result, so a single row or column has no kernel")
    # the same matmul on a block of rows is built as ever
    code, refusal = _build(_candidate(matmul_graph(128, 128, 4096), [64, 32], mma_0=32))
    assert refusal is None and "T.gemm" in code


@pytest.mark.parametrize("name", sorted({**SINGLE_ROW, **CONTROLS}))
def test_reductions_on_single_row_tiles_are_not_refused(name):
    """What the refusals leave alone: a reduction is emitted for the stored tile (its
    ``dim`` is rebased), so a single row, column or element still has a kernel."""
    build, dims, output_tile, steps, _ = {**SINGLE_ROW, **CONTROLS}[name]
    code, refusal = _build(_candidate(build(*dims), output_tile, **steps))
    assert refusal is None and "main_kernel" in code


# fixture -> (candidates, kernels built, refusals by reason)
STEP = "is handed one element of the axis it reduces per step"
ROW = "a unit extent that is not a batch dim is squeezed out of the tile"
OUTCOMES = {
    "mha_split_combine": (lambda: __import__("tests._graphs", fromlist=["g"]).mha_split_combine_graph(
        32, 4, 4096, 64), 87, 34, {STEP: 44, ROW: 9}),
    "rmsnorm_split_combine": (
        lambda: __import__("tests._graphs", fromlist=["g"]).rmsnorm_matmul_split_combine_graph(
            4, 1024, 6144, 4096), 24, 6, {STEP: 9, ROW: 9}),
}


@pytest.mark.parametrize("program, shapes, repaired", [
    # exp(x - max(x)) / sum: its divide reads the exp next to the sum, outside the sum's
    # loop: every tiling that loops the row is rejected, every one that is kept holds it whole
    ("softmax_rows", dict(R=64, C=1024), False),
    # sum_k(softmax_k(x) * y): the tilings that loop under the max are repaired, and the
    # assembly refuses some of them (a single row, one element of the dim per iteration)
    ("column_average", dict(H=4, K=256, N=64), True),
], ids=["whole_rows", "repaired_loops"])
def test_the_filter_of_repaired_tilings_schedules_as_the_build_does(
        program, shapes, repaired, monkeypatch, tmp_path):
    """The pipeline's search of a graph that holds a reduction whole (``plans._search``)
    keeps a candidate iff the default build schedules it: both go through
    ``schedule_kernel``. The refusals above are the build's, not ``apply_tiling``'s, so a
    filter that asked ``apply_tiling`` alone agreed with the build only as long as the
    assembly happened to refuse the same tilings first."""
    from collections import Counter

    import cleave.lang as cl
    import cleave.schedule as schedule
    from cleave.core.errors import ScheduleRejected
    from cleave.frontend import trace
    from cleave.pipeline import plans
    from cleave.pipeline.superopt import GraphSet
    from cleave.schedule import tiling
    from tests import _explicit_softmax as X

    monkeypatch.setenv("CLEAVE_CACHE_ROOT", str(tmp_path))  # the second pass stores what it finds
    (graph,) = list(GraphSet.identity(trace(getattr(X, program), shapes, cl.f16)))
    (ir,) = plans.lower(graph)

    # every candidate the search asks its filter about, with the answer
    asked, search_tiling = [], schedule.search_tiling

    def listening(flat_graph, *, repair, **kw):
        def heard(cand):
            asked.append((cand, repair(cand)))
            return asked[-1][1]

        return search_tiling(flat_graph, repair=heard, **kw)

    monkeypatch.setattr(schedule, "search_tiling", listening)
    rejected = Counter()
    kept = plans._search(ir, 1000, False, None, rejected)
    assert [ok for _, ok in asked] == [_build(c)[0] is not None for c, _ in asked]
    served = [c for c, ok in asked if ok]
    assert served and len(served) < len(asked)
    assert len(kept) == len(served) and all(a is b for a, b in zip(kept, served))
    assert any(c.conflicts for c in served) == repaired
    assert sum(rejected.values()) == len(asked) - len(served)
    # the build's own refusals (above) are among them: ``apply_tiling`` built those tilings
    own = Counter({reason: n for reason, n in rejected.items() if STEP in reason or ROW in reason})
    assert own and len(own) < len(rejected)

    # By construction: whatever the build's own check refuses, the filter refuses, for
    # the same reason.
    def refuse_everything(main):
        raise ScheduleRejected("probe: no kernel for this graph")

    monkeypatch.setattr(tiling, "refuse_unit_extents", refuse_everything)
    n_asked = len(asked)
    del asked[:]
    probed = Counter()
    assert plans._search(ir, 1000, False, None, probed) == []
    assert len(asked) == n_asked and not any(ok for _, ok in asked)
    # what is turned down before the build's own check (by the tile maps, by the assembly)
    # keeps its reason; every tiling ``apply_tiling`` builds, served before or not, is
    # refused by the probe
    assert probed == rejected - own + Counter(
        {"probe: no kernel for this graph": len(served) + sum(own.values())})
    assert {_build(c) for c in served} == {(None, "probe: no kernel for this graph")}


@pytest.mark.parametrize("name", sorted(OUTCOMES))
def test_every_candidate_is_built_or_refused_with_a_reason(name):
    """Every tiling the policy proposes for the two split combines: a kernel, or a typed
    refusal -- nothing else escapes the build (anything but ``ScheduleRejected`` propagates
    out of ``_build``)."""
    from collections import Counter

    from cleave.schedule import search_tiling

    build, n_candidates, n_built, refusals = OUTCOMES[name]
    cands = search_tiling(build(), topk=1000)
    assert len(cands) == n_candidates
    built, reasons = 0, Counter()
    for cand in cands:
        code, refusal = _build(cand)
        if code is not None:
            built += 1
            continue
        (reason,) = [r for r in (STEP, ROW) if r in refusal]
        reasons[reason] += 1
    assert (built, dict(reasons)) == (n_built, refusals)
