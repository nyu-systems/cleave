from ...ir.graph_utils import find_topo_sort
from .common import (
    coalesced_factor,
    get_all_round_factors,
    coalesced_tensor_shape,
)
from .bestfit import BestFit
from .hint import INTER, INTRA, TileDict, Stride
from ...ir.graph import ComputeOpNode, ViewOpNode
from ...core.errors import ScheduleRejected
from ...ir.analysis import (
    build_output_axis_provenance,
    build_reduction_axis_provenance,
    build_reduction_operand_provenance,
    find_orthogonal_reduction_groups,
    get_output_axis_tokens,
)
from ...ir.analysis import is_mla_value_gemm
from ...ir.ops import Copy, Div, Matmul, Mul, ReduceMax, ReduceSum
from ...ir.ops.elementwise import BinaryElementwise
from ..conflicts import find as find_conflicts
from ..conflicts import loops_under as conflict_loops
from ..conflicts import record as record_ask
from ..conflicts import unresolved as unresolved_asks
from ..tiling import (
    _reduces_batch_axis,
    absorbed_axis_conflict,
    absorbed_reductions,
    reduction_ancestors,
    scheduled_reductions,
)

import copy
from dataclasses import replace
import numpy as np
import tvm
from queue import Queue, PriorityQueue


DEFAULT_N_THREADS = 128

# Accumulation contexts (see ``DefaultPolicy._for_assignment``). An ``inter`` output is
# summed across CTAs with an atomic add into an fp32 buffer: every element of its block is
# read and written back once per CTA, hence the weight on its 4-byte elements.
ATOMIC_ACCUM_BYTES = 4
ATOMIC_COST_WEIGHT = 2
# Why ``TCPolicy`` proposes no thread count for a tiling (``_register_operand_layout_conflict``).
REGISTER_OPERAND_CONFLICT = (
    "a matmul would read its first operand from another matmul's accumulator in registers "
    "with fewer than 16 rows a warp, or over two warp groups at another M than 128, which "
    "TileLang cannot lay out"
)
# ... and for a tiling whose reduction over a matmul's rows TileLang cannot lower
# (``_row_reduction_layout_conflict``).
ROW_REDUCTION_CONFLICT = (
    "a reduction over the rows of a matmul's accumulator would hold more than 16 of those "
    "rows a warp, which TileLang's reduction cannot lower"
)
# ... and for a tiling whose matmul tile TileLang cannot partition among the warps or lay out
# (``_gemm_tile_conflict``).
GEMM_TILE_CONFLICT = (
    "a matmul's tile would give a warp fewer than 16 rows or 8 columns, or have more than 64 "
    "rows that 64 does not divide, or, on two warp groups, a number of rows 128 does not "
    "divide by a number of columns 32 does not divide, which TileLang cannot partition or "
    "lay out"
)
# Ops an inter output may apply between its reduction and the output: linear in the
# reduction's result (one input; a scalar operand is folded into the op), so the sum of
# the per-CTA partials is the output.
_LINEAR_POST_OPS = (Mul, Div, Copy)


def _reads_placeholder(src) -> bool:
    """Whether a gemm operand produced by ``src`` is a placeholder (seen through views),
    which codegen loads rather than holds as a computed fragment."""
    while isinstance(src, ViewOpNode) and src.inputs:
        src = src.inputs[0].src_node
    return src.is_placeholder()


class DefaultPolicy:
    # Whether the walk over the output tiles may add a power of two up to 32 that does not
    # divide an axis (``dfs_smem_tile``); ``TCPolicy`` takes dividing steps only.
    PADDED_OUTPUT_TILES = True

    def __init__(self, output_nodes, arch, flat_graph=None) -> None:
        self.arch = arch
        self.ordered_nodes = list(
            filter(
                lambda n: not n.is_placeholder() and not n.is_output(),
                find_topo_sort(output_nodes),
            )
        )

        self.output_nodes = []
        for node in self.ordered_nodes:
            is_topo_output = True
            for edge in node.outputs:
                if not edge.dst_node.is_output():
                    is_topo_output = False
            if is_topo_output:
                self.output_nodes.append(node)

        # pre-compute reduction-axis provenance once and reuse during tile evaluation.
        self.output_axis_provenance = build_output_axis_provenance(self.ordered_nodes)
        self.reduction_operand_provenance = build_reduction_operand_provenance(
            self.ordered_nodes, self.output_axis_provenance
        )
        self.reduction_axis_provenance = build_reduction_axis_provenance(
            self.ordered_nodes, self.output_axis_provenance,
            self.reduction_operand_provenance,
        )
        self.reduction_axis_overlap_pairs = self._build_reduction_axis_overlap_pairs()
        # Asked for every pair of reductions of every step map the search rates (see
        # _kernel_rstep_map); it does not depend on the steps, so it is built once.
        self._reduction_ancestors = reduction_ancestors(self.ordered_nodes)
        # The steps algorithm: a reduction whose value another reduction over the same dim
        # is computed from (an ancestor of an overlap pair: the row max in front of a
        # softmax's sums, the sum of squares of an RMS norm in front of a contraction over
        # the normed dim) is finished before anything reads it, so it is offered its full
        # extent only. The reductions under it are offered every step. A tiling that steps
        # one of those has tile maps that disagree -- the ancestor holds the dim whole, the
        # loop walks it -- and that disagreement is the conflict (``schedule.conflicts``):
        # it is found on the candidate's tile maps, restricted to the loop's step and
        # rated as the kernel a repair gives it (``_resolve``); whether a repair exists is
        # asked after the walk (``emit_config``).
        # TODO(david): a conflict with no repair could instead be resolved by a nested
        # itGraph (a two pass approach: the ancestor's own loop first, then the loop of
        # the reductions under it over the finished value).
        self._full_extent_reduction_axis_ids = {}
        for (anc, _desc), axis_pairs in self.reduction_axis_overlap_pairs.items():
            self._full_extent_reduction_axis_ids.setdefault(anc, set()).update(
                anc_ax for (anc_ax, _desc_ax) in axis_pairs
            )
        self.compatible_reduction_groups = self._get_compatible_reduction_groups()
        self.flat_graph = flat_graph
        self.canonical_output_node = self._select_canonical_output_node()
        # Output groups that reduce over orthogonal axes (attention backward: dQ sums over
        # SKV, dK/dV over SQ). Empty for every other graph, which keeps the policy as is.
        self.reduction_groups = find_orthogonal_reduction_groups(
            self.ordered_nodes,
            self.output_nodes,
            self.output_axis_provenance,
            self.reduction_axis_provenance,
        )
        # Set only on the per-assignment copies made by ``_for_assignment``.
        self.accumulation = {}
        self._scheduled = None  # built on first use, see _absorbed_conflict
        self._kernel_ratings = {}  # (output tile, kernel steps) -> its rating, see _rate_kernel
        # Why candidates were invalid for an absorbed axis (``_as_candidate``); a list only
        # on the per-assignment copies, which report it when no tiling is left.
        self._absorbed_refusals = None

    def _select_canonical_output_node(self):
        if not self.output_nodes:
            return None

        canonical = self.output_nodes[0]
        canonical_rank = len(canonical.get_space_dim())
        for node in self.output_nodes[1:]:
            rank = len(node.get_space_dim())
            if rank > canonical_rank:
                canonical = node
                canonical_rank = rank
        return canonical

    def _get_visible_output_shape(self, node):
        shape = list(node.get_space_dim())
        batch_flags = self._get_visible_batch_dim_flags(node)
        if len(batch_flags) != len(shape):
            return shape

        batch_extents = [
            int(extent) for extent, is_batch_dim in zip(shape, batch_flags) if is_batch_dim
        ]
        non_batch_extents = [
            int(extent) for extent, is_batch_dim in zip(shape, batch_flags) if not is_batch_dim
        ]
        if not batch_extents:
            return shape
        return [int(np.prod(batch_extents))] + non_batch_extents

    def _get_visible_output_batch_dim_flags(self, node):
        visible_shape = self._get_visible_output_shape(node)
        full_shape = list(node.get_space_dim())
        if len(visible_shape) == len(full_shape):
            return self._get_visible_batch_dim_flags(node)
        return [True] + [False] * (len(visible_shape) - 1)

    def _expand_output_tile_to_node_rank(self, node, tile):
        shape = list(node.get_space_dim())
        tile = list(tile)
        if len(tile) == len(shape):
            return tile

        batch_flags = self._get_visible_batch_dim_flags(node)
        if len(batch_flags) != len(shape):
            return tile

        batch_axes = [i for i, is_batch_dim in enumerate(batch_flags) if is_batch_dim]
        non_batch_axes = [i for i, is_batch_dim in enumerate(batch_flags) if not is_batch_dim]
        if not batch_axes:
            return tile
        if len(tile) != 1 + len(non_batch_axes):
            return tile
        if int(tile[0]) != 1:
            raise NotImplementedError(
                "Collapsed batch tiles greater than 1 are not supported."
            )

        expanded_tile = []
        non_batch_idx = 1
        for axis in range(len(shape)):
            if axis in batch_axes:
                expanded_tile.append(1)
            else:
                expanded_tile.append(int(tile[non_batch_idx]))
                non_batch_idx += 1
        return expanded_tile

    def _project_canonical_tile_to_output(self, canonical_tile, node):
        """The tile of output ``node`` under the tile of the canonical output.

        One launch grid serves every output of a kernel, and it is the canonical
        output's: another output is tiled, launched and stored on the axes of the
        canonical one that its own axes are paired with -- the batch axes in order, then
        its other axes onto the leading non-batch axes of the canonical output. An
        output whose axes do not pair that way has no tile for any candidate: the graph
        is refused here, with the reason, instead of ending the search with an
        exception that names no output (``NotImplementedError``, for ``x @ w`` next to
        ``sum(w, 0)`` whenever ``M != N``, and for ``exp(x) @ b`` next to ``exp(x) * 2``).
        The pairing is by position and extent; ``apply_tiling`` checks it against the
        graph for each tiling (``_refuse_siblings_on_another_axis``).
        """
        canonical_node = self.canonical_output_node
        if canonical_node is None or node == canonical_node:
            return list(canonical_tile)

        canonical_shape = list(canonical_node.get_space_dim())
        node_shape = list(node.get_space_dim())

        def refuse(why):
            return ScheduleRejected(
                f"{node.name} {tuple(int(e) for e in node_shape)} is an output next to "
                f"{canonical_node.name} {tuple(int(e) for e in canonical_shape)}, whose "
                f"launch grid serves every output of the kernel: {why}"
            )

        canonical_batch_flags = self._get_visible_batch_dim_flags(canonical_node)
        node_batch_flags = self._get_visible_batch_dim_flags(node)
        if len(canonical_batch_flags) != len(canonical_shape) or len(node_batch_flags) != len(
            node_shape
        ):
            raise refuse("its batch axes are not known")

        canonical_batch_axes = [
            i for i, is_batch_dim in enumerate(canonical_batch_flags) if is_batch_dim
        ]
        node_batch_axes = [
            i for i, is_batch_dim in enumerate(node_batch_flags) if is_batch_dim
        ]
        if len(node_batch_axes) != len(canonical_batch_axes):
            raise refuse(
                f"it has {len(node_batch_axes)} batch axes and the grid "
                f"{len(canonical_batch_axes)}"
            )

        canonical_non_batch_axes = [
            i for i, is_batch_dim in enumerate(canonical_batch_flags) if not is_batch_dim
        ]
        node_non_batch_axes = [
            i for i, is_batch_dim in enumerate(node_batch_flags) if not is_batch_dim
        ]
        if len(node_non_batch_axes) > len(canonical_non_batch_axes):
            raise refuse(
                f"it has {len(node_non_batch_axes)} axes behind the batch axes and the "
                f"grid {len(canonical_non_batch_axes)}"
            )

        projected_tile = [int(canonical_tile[axis]) for axis in canonical_batch_axes]
        for idx, axis in enumerate(node_non_batch_axes):
            canonical_axis = canonical_non_batch_axes[idx]
            if int(node_shape[axis]) != int(canonical_shape[canonical_axis]):
                raise refuse(
                    f"its axis {axis} would be launched on axis {canonical_axis} of the "
                    f"grid, which has {int(canonical_shape[canonical_axis])} elements "
                    f"where it has {int(node_shape[axis])}"
                )
            projected_tile.append(int(canonical_tile[canonical_axis]))
        return projected_tile

    def _normalize_shape_to_source_rank(
        self, node, shape, src_shape, formal_shape=None
    ):
        shape = list(shape)
        src_shape = list(src_shape)
        if formal_shape is not None:
            formal_shape = [node.extent_wrapper(dim) for dim in formal_shape]

        if len(shape) > len(src_shape):
            if formal_shape is None or len(formal_shape) != len(shape):
                return None

            projected_shape = []
            src_idx = 0
            for dim_idx, (extent, formal_extent) in enumerate(zip(shape, formal_shape)):
                remaining_shape_dims = len(shape) - dim_idx
                remaining_src_dims = len(src_shape) - src_idx
                if remaining_shape_dims > remaining_src_dims and int(formal_extent) == 1:
                    continue
                if src_idx >= len(src_shape):
                    return None
                projected_shape.append(extent)
                src_idx += 1

            if len(projected_shape) != len(src_shape):
                return None
            shape = projected_shape
        elif len(shape) < len(src_shape):
            shape = [1] * (len(src_shape) - len(shape)) + shape

        return [node.extent_wrapper(j) for j in list(map(min, zip(shape, src_shape)))]

    def _normalize_input_shapes_to_source_rank(self, node, input_shapes):
        normalized_shapes = list(input_shapes)
        for i, edge in enumerate(node.inputs):
            if i >= len(normalized_shapes):
                break
            src_shape = edge.src_node.get_shape(edge.src_id)
            formal_shape = (
                node.input_buffers[i].shape if i < len(node.input_buffers) else src_shape
            )
            normalized_shape = self._normalize_shape_to_source_rank(
                node,
                normalized_shapes[i],
                src_shape,
                formal_shape=formal_shape,
            )
            if normalized_shape is not None:
                normalized_shapes[i] = normalized_shape
        return normalized_shapes

    def _get_output_tile_map(self, tile):
        tile_map = {}
        canonical_tile = self._expand_output_tile_to_node_rank(
            self.canonical_output_node, tile
        )
        for node in self.output_nodes:
            if self.accumulation.get(node) == INTER:
                tile_map[node] = self._inter_block_tile(node)
                continue
            tile_map[node] = self._project_canonical_tile_to_output(
                canonical_tile, node
            )
        return tile_map

    def _get_visible_batch_dim_flags(self, node):
        shape = list(node.get_space_dim())
        batch_flags = list(getattr(node, "is_batch_dim", []))
        if not batch_flags:
            return [False for _ in shape]
        if len(batch_flags) == len(shape):
            return batch_flags

        n_non_batch_dims = sum(1 for is_batch_dim in batch_flags if not is_batch_dim)
        visible_batch_dims = max(0, min(len(shape), len(shape) - n_non_batch_dims))
        return [i < visible_batch_dims for i in range(len(shape))]

    def _propagate_inputs_full_rank(self, node, tile, rstep=None):
        if rstep is None:
            rstep = {}
        if isinstance(node, Matmul):
            direct = self._propagate_matmul_inputs_by_batch_axis(node, tile, rstep)
            if direct is not None:
                return direct
        compensated_shapes = self._propagate_inputs_from_output_rank_collapse(
            node, tile, rstep
        )
        if compensated_shapes is not None:
            return compensated_shapes

        raw_base_shapes = list(node.propagate_inputs(tile, rstep=rstep))
        base_shapes = self._normalize_input_shapes_to_source_rank(node, raw_base_shapes)
        if not self._has_input_rank_drop(node, raw_base_shapes) and not self._has_input_rank_drop(
            node, base_shapes
        ):
            return base_shapes

        recovery_candidates = self._get_input_shape_recovery_candidates(
            node, tile, rstep
        )
        return self._merge_input_shape_recovery(
            node, raw_base_shapes, base_shapes, recovery_candidates
        )

    @staticmethod
    def _propagate_matmul_inputs_by_batch_axis(node, tile, rstep):
        """The operand tiles of a batched matmul whose batch tile is not one run of its
        fused batch index, read off the batch axes one by one; else ``None``.

        The matmul's stage fuses its batch axes into one index, and the stage-rank path
        (``_compress_tile_to_stage_rank``) multiplies their tiles into one extent. That is
        a box of the batch axes only while every axis behind the first one with a tile
        above 1 is held whole. A sum over a leading batch axis (OPM's sum over c of
        ``(a @ b) @ w``, batch axes (c, j)) holds c whole and walks j: tile (32, 1) fused
        to 32 was read back as one c and 32 j, and the operands were tiled on the wrong
        axes. Each operand's batch axis is its output axis, or 1 where it broadcasts."""
        nb = node.n_batch_dims
        if nb < 2 or len(tile) != nb + 2:
            return None
        batch_tile = [int(t) for t in tile[:nb]]
        batch_shape = [int(d) for d in node.batch_dims]
        first = next((i for i, t in enumerate(batch_tile) if t > 1), None)
        if first is None or all(
            t == d for t, d in zip(batch_tile[first + 1:], batch_shape[first + 1:])
        ):
            return None  # one run: the stage-rank path reads it right
        k_tile = int(node.K)
        if node.raxis:
            k_tile = int(rstep.get(node.raxis[0].var.name, k_tile))

        def operand_batch(input_batch_dims):
            mapped = []
            for t, out_dim, in_dim in zip(batch_tile, batch_shape, input_batch_dims):
                in_dim = int(in_dim)
                if in_dim == out_dim:
                    mapped.append(t)
                elif in_dim == 1:
                    mapped.append(1)
                else:
                    return None  # a partial broadcast: left to the general path
            return mapped

        a_batch = operand_batch(node.input_batch_dims_A)
        b_batch = operand_batch(node.input_batch_dims_B)
        if a_batch is None or b_batch is None:
            return None
        m_tile, n_tile = int(tile[nb]), int(tile[nb + 1])
        a = a_batch + ([k_tile, m_tile] if node.transpose_A else [m_tile, k_tile])
        b = b_batch + ([n_tile, k_tile] if node.transpose_B else [k_tile, n_tile])
        return [a, b]

    def _has_input_rank_drop(self, node, input_shapes):
        for i, edge in enumerate(node.inputs):
            if i >= len(input_shapes):
                return True
            src_shape = edge.src_node.get_shape(edge.src_id)
            if len(input_shapes[i]) != len(src_shape):
                return True
        return False

    def _get_input_shape_recovery_candidates(self, node, tile, rstep):
        candidates = []
        compensated_shapes = self._propagate_inputs_from_output_rank_collapse(
            node, tile, rstep
        )
        if compensated_shapes is not None:
            candidates.append(compensated_shapes)
        if node.reduction_block is not None:
            try:
                candidates.append(node.propagate_inputs_on_reduction(tile, rstep=rstep))
            except Exception:
                pass
        return candidates

    def _merge_input_shape_recovery(
        self, node, raw_base_shapes, base_shapes, recovery_candidates
    ):
        normalized_shapes = list(base_shapes)

        for i, edge in enumerate(node.inputs):
            src_shape = edge.src_node.get_shape(edge.src_id)
            raw_shape = raw_base_shapes[i] if i < len(raw_base_shapes) else None
            needs_recovery = raw_shape is None or len(raw_shape) != len(src_shape)
            if not needs_recovery and len(normalized_shapes[i]) == len(src_shape):
                continue

            for candidate_shapes in recovery_candidates:
                if candidate_shapes is None or i >= len(candidate_shapes):
                    continue
                candidate = self._normalize_shape_to_source_rank(
                    node,
                    candidate_shapes[i],
                    src_shape,
                    formal_shape=(
                        node.input_buffers[i].shape
                        if i < len(node.input_buffers)
                        else src_shape
                    ),
                )
                if candidate is None:
                    continue
                normalized_shapes[i] = candidate
                break

        return normalized_shapes

    def _compress_tile_to_stage_rank(self, node, tile):
        """``tile`` (in the node's output space) in its stage's spatial space, when the stage
        fuses output dims (e.g. a batched matmul reindexed to one batch dim); else ``None``."""
        if len(node.output_buffers) == 0:
            return None

        try:
            target_block = (
                node.reduction_block
                if node.reduction_block is not None
                else node.schedule_stages[0]
            )
            block_info = node.block_analyzer.get_block_info(target_block)
            spatial_extents = [
                int(node.extent_wrapper(it.dom.extent))
                for it in block_info.iters
                if it.kind == "S"
            ]
        except Exception:
            return None

        output_shape = list(node.get_shape(0))
        if len(tile) != len(output_shape) or len(spatial_extents) >= len(output_shape):
            return None

        compressed_tile = []
        logical_idx = 0
        for spatial_extent in spatial_extents:
            if logical_idx >= len(output_shape):
                return None

            grouped_extent = 1
            grouped_tile = 1
            while logical_idx < len(output_shape) and grouped_extent < spatial_extent:
                grouped_extent *= int(output_shape[logical_idx])
                grouped_tile *= int(tile[logical_idx])
                logical_idx += 1

            if grouped_extent != spatial_extent:
                return None
            compressed_tile.append(grouped_tile)

        if logical_idx != len(output_shape):
            return None
        return compressed_tile

    def _propagate_inputs_from_output_rank_collapse(self, node, tile, rstep):
        compressed_tile = self._compress_tile_to_stage_rank(node, tile)
        if compressed_tile is None:
            return None

        compensated = []
        if node.reduction_block is not None:
            try:
                compressed_shapes = node.propagate_inputs_on_reduction(
                    compressed_tile, rstep=rstep
                )
            except Exception:
                return None
            if len(compressed_shapes) != len(node.input_buffers):
                return None
            for i, shape in enumerate(compressed_shapes):
                src_shape = node.inputs[i].src_node.get_shape(node.inputs[i].src_id)
                trimmed = self._normalize_shape_to_source_rank(
                    node,
                    shape,
                    src_shape,
                    formal_shape=node.input_buffers[i].shape,
                )
                if trimmed is None:
                    return None
                compensated.append(trimmed)
            return compensated

        targets = [t.name for t in node.args[: len(node.input_buffers)]]
        try:
            raw_shapes, _ = node.propagate(compressed_tile, rstep, targets)
        except Exception:
            return None

        for i, arg in enumerate(node.args[: len(node.input_buffers)]):
            src_shape = node.inputs[i].src_node.get_shape(node.inputs[i].src_id)
            trimmed = self._normalize_shape_to_source_rank(
                node,
                raw_shapes[arg.name],
                src_shape,
                formal_shape=node.input_buffers[i].shape,
            )
            if trimmed is None:
                return None
            compensated.append(trimmed)

        return compensated if len(compensated) == len(node.input_buffers) else None

    def compute_workload_per_item(self, output_tile) -> float:
        op_tile_map = self._get_output_tile_map(output_tile)
        compute = 0
        num_item = int(np.prod(output_tile))
        for node in reversed(self.ordered_nodes):
            tile = op_tile_map[node]
            dep = self._propagate_inputs_full_rank(node, tile)
            compute += int(np.prod(tile))
            for i, edge in enumerate(node.inputs):
                op_tile_map[edge.src_node] = dep[i]
        return float(compute / num_item)

    # get the minimum tile that could satisfy no redundancy computation
    def get_base_tile(self):
        out_node = self.canonical_output_node
        shape = self._get_visible_output_shape(out_node)
        visible_batch_flags = self._get_visible_output_batch_dim_flags(out_node)
        base_tile = [1 for _ in shape]
        wpi = self.compute_workload_per_item(base_tile)
        for dim, n in enumerate(shape):
            if visible_batch_flags[dim]:
                continue
            factors = [n]
            for factor in factors:
                if factor == base_tile[dim]:
                    continue
                tile = base_tile.copy()
                tile[dim] = factor
                new_wpi = self.compute_workload_per_item(tile)
                if new_wpi < wpi:
                    wpi, base_tile = new_wpi, tile
                else:
                    break

        return base_tile

    def get_node_reduce_step_candidates(self, node):
        # The steps of a reduction axis divide its extent: nothing pads the last tile of a
        # reduction. For an odd extent that leaves 1 and the extent itself (the whole axis
        # in one step); a power of two below it divides nothing, and ``apply_tiling``
        # refuses a step that does not divide.
        full_extent_axes = self._full_extent_reduction_axis_ids.get(node, set())
        results = {}
        for ax_id, k_iter in enumerate(node.raxis):
            if isinstance(node, ReduceSum) and _reduces_batch_axis(node):
                # A batch axis is looped one slice per step: a block holds one element
                # of every batch axis, so a step of more would leave the ops under the
                # loop (a matmul) a tile of one rank too many.
                results[k_iter.var.name] = [1]
                continue
            if ax_id in full_extent_axes:
                # Overlaps an ancestor reduction (see __init__): must stay full so
                # the fused reduction is computed over the whole axis.
                results[k_iter.var.name] = [int(k_iter.dom.extent)]
                continue
            results[k_iter.var.name] = get_all_round_factors(int(k_iter.dom.extent))
        return results

    def _assign_reduce_step(self, node):
        if node.reduction_block is None:
            return {}

        raxis = node.raxis
        tile = [1] * len(node.get_space_dim())
        all_steps = self.get_node_reduce_step_candidates(node)

        def sim(a: int, b: int):
            return (2 * a * b) / (a * a + b * b)

        def _score(rstep_id):
            rstep = {k: all_steps[k][rstep_id[k]] for k in rstep_id}
            score = 0
            shape = self._propagate_inputs_full_rank(node, tile, rstep=rstep)
            for i, input_buffer in enumerate(node.input_buffers):
                read_transaction_elements = self.arch.transaction_size[1] // (
                    (node.get_buffer_dtype(input_buffer).bits + 7) // 8
                )
                score += sim(
                    int(coalesced_factor(shape[i], input_buffer.shape)),
                    read_transaction_elements,
                )
            return score

        def _enlarge(rstep_id):
            candidates = []
            candidates.append((rstep_id, _score(rstep_id)))
            for ax in rstep_id:
                if rstep_id[ax] + 1 == len(all_steps[ax]):
                    continue
                r = rstep_id.copy()
                r[ax] += 1
                candidates.append((r, _score(r)))
            best = max(candidates, key=lambda x: x[1])
            return best

        # enlarge rstep to ensure read is coaleased
        cur_rstep_id = {ax.var.name: 0 for ax in raxis}
        cur_score = _score(cur_rstep_id)
        while True:
            if cur_score == 0:
                break
            new_rstep, new_score = _enlarge(cur_rstep_id)
            if new_score <= cur_score:
                break
            else:
                cur_rstep_id, cur_score = new_rstep, new_score
        rstep = {k: all_steps[k][cur_rstep_id[k]] for k in cur_rstep_id}
        return rstep

    def _build_reduction_axis_overlap_pairs(self):
        from ...ir.graph_utils import get_op_ancestors

        reduction_nodes = [
            n for n in self.ordered_nodes if n in self.reduction_axis_provenance
        ]
        overlap_pairs = {}
        memo_ancestors = {
            n: [
                a
                for a in get_op_ancestors(n, self.ordered_nodes)
                if a in reduction_nodes
            ]
            for n in reduction_nodes
        }

        for desc_node in reduction_nodes:
            desc_axis_tokens = self.reduction_axis_provenance[desc_node]
            for anc_node in memo_ancestors[desc_node]:
                anc_axis_tokens = self.reduction_axis_provenance[anc_node]
                shared_axis_pairs = set()
                for anc_ax, anc_tokens in enumerate(anc_axis_tokens):
                    if not anc_tokens:
                        continue
                    for desc_ax, desc_tokens in enumerate(desc_axis_tokens):
                        if not desc_tokens:
                            continue
                        if anc_tokens.intersection(desc_tokens):
                            shared_axis_pairs.add((anc_ax, desc_ax))

                if shared_axis_pairs:
                    overlap_pairs[(anc_node, desc_node)] = shared_axis_pairs

        return overlap_pairs

    def _compute_memory_traffic(self, output_tile, rstep_map, asks=None):
        """``(traffic, tile map, iteration tile map)`` of a step map: every node's tiles,
        from the outputs back. ``asks`` (a dict) is filled with what every reader asked of
        every value (``schedule.conflicts.record``); a value keeps one tile, its first
        reader's."""
        op_tile_map = self._get_output_tile_map(output_tile)
        op_itile_map = op_tile_map.copy()
        if self.accumulation:
            loop_step = self._intra_loop_step(rstep_map)
            for node, loop_dim in self._inter_loop_dims.items():
                itile = list(op_itile_map[node])
                itile[loop_dim] = loop_step
                op_itile_map[node] = itile
        traffic = 0
        for node in reversed(self.ordered_nodes):
            tile, itile = op_tile_map[node], op_itile_map[node]
            if self.accumulation and node in self._inter_rstep_dims:
                # An inter reduction sums its block's slice of the axis the launch
                # tiles (one step per CTA), not the whole axis.
                input_shapes = self._propagate_inputs_full_rank(
                    node, tile, rstep=rstep_map[node]
                )
            else:
                input_shapes = self._propagate_inputs_full_rank(node, tile)
            input_iter_shapes = self._propagate_inputs_full_rank(
                node, itile, rstep=rstep_map[node]
            )
            # the tile is in the node's output space; a stage that fuses output dims reads
            # it in its own (fewer) dims
            output_shapes = node.propagate_outputs(
                self._compress_tile_to_stage_rank(node, tile) or tile
            )
            for i, edge in enumerate(node.inputs):
                op_tile_map[edge.src_node], op_itile_map[edge.src_node] = (
                    input_shapes[i],
                    input_iter_shapes[i],
                )
                if asks is not None:
                    record_ask(asks, node, edge.src_node, input_shapes[i], input_iter_shapes[i])
                if edge.src_node.is_placeholder():
                    nbytes = (edge.src_node.get_dtype().bits + 7) // 8
                    read_transaction_elements = self.arch.transaction_size[1] // nbytes
                    traffic += (
                        coalesced_tensor_shape(
                            input_shapes[i],
                            edge.src_node.get_shape(),
                            read_transaction_elements,
                        )
                        * nbytes
                    )
                # TODO (david): add extra traffic whenever we need to load from higher-level memory again?
                # e.g., nodes out of reduction block?
            for edge in node.outputs:
                if edge.dst_node.is_output() and (
                    not list(output_shapes[edge.src_id]) or not list(node.get_shape(edge.src_id))
                ):
                    # A reduction of every dim of its operand (``sum(x, 0)`` of a vector,
                    # ``sum(sum(x, -1), -2)``) is stored as a scalar: its output, or its
                    # tile, has no dim, whatever the tiling. The traffic below would die
                    # on it.
                    raise ScheduleRejected(
                        f"{node.name}: every dim of the output is reduced to one element, "
                        "so its tile has no dim; a unit dim that is not a batch dim has "
                        "no tile"
                    )
                if edge.dst_node.is_output() and self.accumulation.get(node) == INTER:
                    # summed across CTAs: an atomic add per element of the block
                    traffic += (
                        coalesced_tensor_shape(
                            tile,
                            node.get_shape(edge.src_id),
                            self.arch.transaction_size[0] // ATOMIC_ACCUM_BYTES,
                        )
                        * ATOMIC_ACCUM_BYTES
                        * ATOMIC_COST_WEIGHT
                    )
                elif edge.dst_node.is_output():
                    nbytes = (edge.src_node.get_dtype().bits + 7) // 8
                    write_transaction_elements = self.arch.transaction_size[0] // nbytes
                    traffic += (
                        coalesced_tensor_shape(
                            output_shapes[edge.src_id],
                            node.get_shape(edge.src_id),
                            write_transaction_elements,
                        )
                        * nbytes
                    )

        return traffic, op_tile_map, op_itile_map

    def compute_node_stride_map(self, node, td: TileDict):
        output_strides = {
            int(i + len(node.input_buffers)): Stride()
            for i, _ in enumerate(node.output_buffers)
        }
        tensor_strides = {}
        return output_strides, tensor_strides

    def _compute_stride_map(self, td: TileDict):
        output_strides_map = {}
        tensor_strides_map = {}
        for node in self.ordered_nodes:
            output_strides_map[node], tensor_strides_map[node] = (
                self.compute_node_stride_map(node, td)
            )
        td.output_strides_map, td.tensor_strides_map = (
            output_strides_map,
            tensor_strides_map,
        )

    def infer_node_smem_usage(self, td, node, own_loops):
        # view ops are alias-only and should not contribute internal shared-memory footprint.
        if isinstance(node, ViewOpNode):
            return 0, []
        internal, cached = node.footprint(
            td.get_itile(node), td.get_rstep(node), td.tensor_strides_map[node]
        )
        return internal + self._staged_operand_bytes(td, node, own_loops), cached

    def _staged_operand_indices(self, node, own_loops):
        """Inputs of ``node`` that codegen copies from registers into shared memory.

        Mirrors two stagings of ``codegen/passes.py`` on the graph ``apply_tiling`` builds:
        a computed gemm operand read transposed (``annotate_tinfo``: ``P^T @ dO``), and a
        row sum of plain loads broadcast into a gemm-derived fragment of the same loop body
        (``annotate_fragment_layout_conflicts``: ``dP - sum_D(dO * o)``). ``own_loops``: the
        reductions that get a loop of their own; their consumers read them through the loop
        node, which that pass does not look through on the gemm side (it does for the row
        sum's operand: a gemm in its own loop makes it gemm-derived too). The older
        two-fragment gemm staging is not counted: a gemm that reads no placeholder (QKNorm's
        ``q_n @ k_n^T``) has both operands staged by it, whether or not one is read
        transposed, so the transposed operand adds no buffer of its own there.
        """
        if isinstance(node, Matmul):
            if not any(_reads_placeholder(e.src_node) for e in node.inputs):
                return ()
            return tuple(
                i
                for i, (edge, flag) in enumerate(
                    zip(node.inputs, (node.transpose_A, node.transpose_B))
                )
                if flag and isinstance(edge.src_node, ComputeOpNode)
            )
        if not (
            isinstance(node, BinaryElementwise)
            and node.const is None
            and node.broadcast != -1
            and len(node.inputs) == 2
        ):
            return ()

        def has_matmul_ancestor(start, through_loops=False):
            stack, seen = [start], set()
            while stack:
                n = stack.pop()
                if id(n) in seen or (n in own_loops and not through_loops):
                    continue
                seen.add(id(n))
                if isinstance(n, Matmul):
                    return True
                stack.extend(e.src_node for e in getattr(n, "inputs", []))
            return False

        lhs, rhs = (e.src_node for e in node.inputs)
        if (
            isinstance(rhs, ReduceSum)
            and rhs not in own_loops
            and has_matmul_ancestor(lhs)
            and not has_matmul_ancestor(rhs, through_loops=True)
        ):
            return (1,)
        return ()

    def _staged_operand_bytes(self, td, node, own_loops):
        """Shared bytes of the staging buffers codegen allocates for ``node``'s inputs:
        the producer's tile in the consumer's input dtype (``_resolve_operand``).
        """
        total = 0
        for i in self._staged_operand_indices(node, own_loops):
            src = node.inputs[i].src_node
            nbytes = (tvm.DataType(node.dtype).bits + 7) // 8
            total += int(np.prod(td.get_itile(src))) * nbytes
        return total

    def _own_loop_reductions(self, td):
        """The reductions ``apply_tiling`` gives a loop node of their own."""
        from ..tiling import _iterative_reductions, absorbed_reductions

        absorbed = absorbed_reductions(self.ordered_nodes, td.rstep_map)
        return {
            n for n in _iterative_reductions(self.ordered_nodes, td.rstep_map)
            if n not in absorbed
        }

    def _compute_shared_memory_usage(self, td):
        self._compute_stride_map(td)
        allocator = BestFit()
        block_map = {}
        processed = set()
        cached_tensors_map = {}
        own_loops = self._own_loop_reductions(td)

        def resolve_materialized_source(node, out_id):
            visited = set()
            src_node, src_id = node, out_id
            while isinstance(src_node, ViewOpNode):
                key = (src_node, src_id)
                if key in visited:
                    break
                visited.add(key)
                if not src_node.inputs:
                    break
                in_edge = src_node.inputs[0]
                src_node, src_id = in_edge.src_node, in_edge.src_id
            return src_node, src_id

        def has_unprocessed_consumer(node, out_id):
            for edge in node.outputs:
                if edge.src_id != out_id:
                    continue
                dst = edge.dst_node
                if isinstance(dst, ViewOpNode):
                    if len(dst.outputs) == 0:
                        if dst not in processed:
                            return True
                        continue
                    view_out_ids = {out_edge.src_id for out_edge in dst.outputs}
                    for view_out_id in view_out_ids:
                        if has_unprocessed_consumer(dst, view_out_id):
                            return True
                    continue
                if dst.is_output():
                    # a returned value is stored, not held: its output node is not
                    # one of ordered_nodes and so is never processed
                    continue
                if dst not in processed:
                    return True
            return False

        def can_free(node, out_id):
            return not has_unprocessed_consumer(node, out_id)

        for node in self.ordered_nodes:
            node_internal_bytes, cached_tensors_map[node] = self.infer_node_smem_usage(
                td, node, own_loops
            )
            block = allocator.malloc(node_internal_bytes)
            allocator.free(block)
            # free inputs
            processed.add(node)
            for edge in node.inputs:
                src_node, src_id = resolve_materialized_source(
                    edge.src_node, edge.src_id
                )
                if src_node.is_placeholder():
                    continue
                if can_free(src_node, src_id):
                    block = block_map.pop((src_node, src_id), None)
                    if block is not None:
                        allocator.free(block)
            # alloc outputs
            for edge in node.outputs:
                if isinstance(node, ViewOpNode):
                    continue
                if (
                    not edge.dst_node.is_output()
                    and (node, edge.src_id) not in block_map
                ):
                    dtype_bytes = (node.get_dtype(edge.src_id).bits + 7) // 8
                    stride = td.output_strides_map[node][len(node.inputs) + edge.src_id]
                    output_elem = stride.compute_elements_from_shape(td.get_itile(node))
                    block_map[(node, edge.src_id)] = allocator.malloc(
                        output_elem * dtype_bytes
                    )

        assert not block_map, (
            "the shared-memory model never gave back the blocks of "
            f"{sorted(f'{node.name}:{out_id}' for node, out_id in block_map)}"
        )
        return allocator.limit, cached_tensors_map

    def _kernel_rstep_map(self, rstep_map, carried=None):
        """The steps of the kernel ``apply_tiling`` generates for ``rstep_map``.

        A reduction absorbed into a descendant's loop is scheduled over its whole axis,
        whatever step the map gives it (``schedule.tiling.absorbed_reductions``); one the
        loop carries (``carried``: ``{reduction: the loops it steps with}``) is not.
        Returns ``rstep_map`` itself when nothing is absorbed.
        """
        absorbed = absorbed_reductions(
            self.ordered_nodes, rstep_map, self._reduction_ancestors, carried
        )
        if not absorbed:
            return rstep_map
        kernel_rstep_map = dict(rstep_map)
        for node in absorbed:
            steps = dict(rstep_map[node])
            steps[node.raxis[0].var.name] = int(node.raxis[0].dom.extent)
            kernel_rstep_map[node] = steps
        return kernel_rstep_map

    def _resolve(self, output_tile, rstep_map):
        """``(steps, conflicts, carried, unresolved)`` of a step map: the conflicts of its
        tile maps (``schedule.conflicts``), and the steps with each one's bigger tile
        restricted to the step of the loop under it -- the tiling its repair builds.

        A reduction the steps algorithm holds whole inside a loop that walks its dim is
        asked for the whole dim where the loop asks for a slice: the tile maps disagree.
        Restricted, it steps with the loop, which carries it (``carried``: ``{reduction:
        the loops it steps with}``), and the maps agree. Detecting again finds what the
        first disagreement hid (the max of a softmax written in its traced order shows
        once the row sum under it steps), to a fixed point. ``unresolved``: why the maps
        of a candidate with a conflict still disagree afterwards ("" = they agree); such a
        tiling has no kernel. A graph in which nothing is held whole has no conflict.
        """
        if not self._full_extent_reduction_axis_ids:
            return rstep_map, (), {}, ""
        steps, carried, held = rstep_map, {}, {}
        for _ in range(len(self._full_extent_reduction_axis_ids) + 1):
            asks = {}
            kernel = self._kernel_rstep_map(steps, carried)
            self._compute_memory_traffic(output_tile, kernel, asks)
            found = [c for c in find_conflicts(self, asks, kernel) if c.full not in held]
            if not found:
                break
            steps = dict(steps)
            for c in found:
                full = next(n for n in self.ordered_nodes if n.name == c.full)
                if not c.step:
                    return rstep_map, (c,), {}, (
                        f"{c.full} is needed whole by reductions that step its dim "
                        f"differently ({', '.join(c.loops)})")
                steps[full] = {**steps[full], c.axis: c.step}
                held[c.full] = (full, c)
            # the loops of each conflict as the restricted tiling has them: a reduction
            # that was itself restricted steps under the ones above it
            for full, c in held.values():
                axis_id = next(i for i, ax in enumerate(full.raxis) if ax.var.name == c.axis)
                carried[full] = [n for n, _ in conflict_loops(self, full, axis_id, steps)]
        if not held:
            return rstep_map, (), {}, ""
        conflicts = tuple(
            replace(c, loops=tuple(n.name for n in carried[full])) for full, c in held.values()
        )
        return steps, conflicts, carried, unresolved_asks(asks)

    def probe_conflicts(self) -> tuple:
        """The conflicts of the finest tiling there is: one output element a block, every
        reduction one element a step, the ones the steps algorithm holds whole at their
        extent. What a loop over a dim has to carry, whatever tilings the graph's own
        extents leave it (a row that one step holds is never walked, and a split of it
        is): asked before any tiling is searched (a split built from the loop state,
        ``pipeline.plans.state_pair``)."""
        tile = [1] * len(self._get_visible_output_shape(self.canonical_output_node))
        finest = {}
        for node in self.ordered_nodes:
            held = self._full_extent_reduction_axis_ids.get(node, set())
            finest[node] = {} if node.reduction_block is None else {
                ax.var.name: int(ax.dom.extent) if ax_id in held else 1
                for ax_id, ax in enumerate(node.raxis)
            }
        return self._resolve(tile, finest)[1]

    def _absorbed_conflict(self, rstep_map, carried=None):
        """Why ``apply_tiling`` would refuse ``rstep_map`` over an absorbed axis, or None."""
        if self._scheduled is None:
            scheduled = (self.ordered_nodes, self.reduction_axis_provenance)
            if self.flat_graph is not None:
                try:
                    # The provenance apply_tiling itself decides on (split views removed).
                    scheduled = scheduled_reductions(self.flat_graph)
                except NotImplementedError:
                    # A split apply_tiling cannot take apart: it refuses every candidate
                    # of this graph for that reason, whatever is answered here.
                    pass
            self._scheduled = (*scheduled, reduction_ancestors(scheduled[0]))
        ordered_nodes, red_tokens, ancestors = self._scheduled
        return absorbed_axis_conflict(
            ordered_nodes, rstep_map, red_tokens, ancestors, carried
        )

    def _rate_kernel(self, output_tile, kernel_rstep_map):
        """``_rate_steps`` of a kernel's own steps, rated once per search.

        Every state of the walk that differs only in the steps of its absorbed
        reductions has the same kernel, and a walk visits many of them.
        """
        key = (
            tuple(output_tile),
            tuple((k, tuple(v.items())) for k, v in kernel_rstep_map.items()),
        )
        kernel = self._kernel_ratings.get(key)
        if kernel is None:
            kernel = self._kernel_ratings[key] = self._rate_steps(
                output_tile, kernel_rstep_map
            )
        return kernel

    def _as_candidate(self, state: TileDict) -> TileDict:
        """``state`` with the verdict of the kernel it generates.

        ``_rate_steps`` rates a step map at face value. That is the kernel's rating
        unless a reduction is absorbed: the kernel then holds that reduction's whole axis
        in every iteration, so it needs more shared memory than the steps suggest, and
        may not fit at all. Validity, shared memory and waves (hence rank) are taken from
        the kernel's own steps; a step map ``apply_tiling`` refuses has no kernel and is
        invalid. The tile maps stay those of the given steps: ``apply_tiling`` derives
        the kernel's from them, pinning the absorbed axes itself.
        """
        if state.unresolved:
            # Its tile maps still disagree: it has no kernel. It stays a candidate so that
            # whoever is asked for its repair can say why it has none (``emit_config``).
            return state
        kernel_rstep_map = self._kernel_rstep_map(state.rstep_map, state.carried)
        if kernel_rstep_map is state.rstep_map:
            return state
        if self._absorbed_refusals is not None:
            # An accumulation assignment (``_for_assignment``) is rated at face value: its
            # loop step is the one step of its intra reductions, which a kernel step map
            # holding one of them whole does not have. A step map ``apply_tiling`` refuses
            # is invalid, and why is kept for the report (``_propose_assignment_tiles``).
            conflict = self._absorbed_conflict(state.rstep_map, state.carried)
            if conflict is None:
                return state
            self._absorbed_refusals.append(conflict)
            cand = copy.copy(state)
            cand.valid = False
            return cand
        kernel = self._rate_kernel(state.output_tile, kernel_rstep_map)
        cand = copy.copy(state)
        cand.traffic, cand.smem_cost = kernel.traffic, kernel.smem_cost
        cand.cached_tensors_map = kernel.cached_tensors_map
        cand.grid_size, cand.block_per_SM = kernel.grid_size, kernel.block_per_SM
        cand.num_wave = kernel.num_wave
        cand.valid = kernel.valid and self._absorbed_conflict(
            state.rstep_map, state.carried) is None
        return cand

    def compute_tile_dict(self, output_tile: list[int], rstep_map):
        """The candidate for ``(output_tile, rstep_map)``, rated as the kernel it generates."""
        return self._as_candidate(self._rate_steps(output_tile, rstep_map))

    def _rate_steps(self, output_tile: list[int], rstep_map):
        """Tiles and cost of ``rstep_map`` at face value: every reduction at its own step
        (an inter reduction of an accumulation assignment at its launch tile), with the
        conflicts of its tile maps repaired (``_resolve``): the candidate holds the steps
        the repair gives it and what it repaired (``conflicts``, ``carried``)."""
        if self.accumulation:
            rstep_map = self._assignment_rstep_map(output_tile, rstep_map)
            if rstep_map is None:
                td = TileDict(output_tile, {}, flat_graph=self.flat_graph)
                td.valid = False
                return td
        rstep_map, conflicts, carried, unresolved = self._resolve(output_tile, rstep_map)
        td = TileDict(output_tile, rstep_map, flat_graph=self.flat_graph)
        td.n_threads = DEFAULT_N_THREADS
        td.accumulation = dict(self.accumulation)
        td.conflicts, td.carried, td.unresolved = conflicts, carried, unresolved
        td.traffic, td.tile_map, td.itile_map = self._compute_memory_traffic(
            output_tile, rstep_map
        )
        td.smem_cost, td.cached_tensors_map = self._compute_shared_memory_usage(td)
        if td.smem_cost > self.arch.smem_cap:
            td.valid = False
            return td
        output_shape = self._get_visible_output_shape(self.canonical_output_node)
        td.grid_size = int(
            np.prod([(y + x - 1) // x for x, y in zip(output_tile, output_shape)])
        )
        # estimated reg usage
        reg_usage = int(
            2
            * max(
                [
                    np.prod(td.get_itile(node)) * node.get_dtype().bits / 32
                    for node in self.ordered_nodes
                ]
            )
        )
        if reg_usage > self.arch.reg_cap:
            td.valid = False
            return td
        td.block_per_SM = min(
            self.arch.max_smem_usage // max(td.smem_cost, 1),
            self.arch.reg_cap // max(reg_usage, 1),
            self.arch.sm_partition,
        )
        td.num_wave = int(
            np.ceil(td.grid_size / int(td.block_per_SM * self.arch.compute_max_core))
        )
        return td

    def dfs_smem_tile(self, init_tile, rstep_map):
        visible_shape = self._get_visible_output_shape(self.canonical_output_node)
        _steps = [get_all_round_factors(n) for n in visible_shape]
        for axis, (step, t, n) in enumerate(zip(_steps, init_tile, visible_shape)):
            if t not in step:
                # The walk grows the tile through the steps of each axis (the powers of two
                # that divide its extent, and the extent), from the base tile. The
                # tensor-core policy starts at its own tile whatever the extent is: 64 rows
                # for 96 or 100, 32 columns for 48. The lookup below would die on it.
                raise ScheduleRejected(
                    f"{self.canonical_output_node.name}: axis {axis} of the output has "
                    f"{int(n)} elements and its tile starts at {int(t)}, which is none of "
                    f"that axis's steps {[int(s) for s in step]}; an output tile is not padded"
                )
        steps = [step[step.index(t) :] for step, t in zip(_steps, init_tile)]
        visible_batch_flags = self._get_visible_output_batch_dim_flags(
            self.canonical_output_node
        )
        steps = [
            (
                [
                    1,
                ]
                if visible_batch_flags[i]
                else step
            )
            for i, step in enumerate(steps)
        ]
        for i in range(len(steps)):
            added = list(
                filter(
                    lambda s: s < steps[i][-1]
                    and s > steps[i][0]
                    and s not in steps[i]
                    and (self.PADDED_OUTPUT_TILES or int(visible_shape[i]) % s == 0),
                    [2, 4, 8, 16, 32],
                )
            )
            steps[i].extend(added)
            steps[i] = sorted(steps[i])
        visited_tiles = {}
        queue = Queue()

        def add_to_queue(tile):
            if tuple(tile) in visited_tiles:
                return
            # Face value, as in expand_iterative_tiles: these tiles only seed that walk.
            td = self._rate_steps(tile, rstep_map)
            visited_tiles[tuple(tile)] = td
            if td.valid:
                queue.put(tile)

        add_to_queue(init_tile)
        while not queue.empty():
            tile = queue.get()
            dim_ids = [step.index(t) for step, t in zip(steps, tile)]
            for i in reversed(range(len(dim_ids))):
                if dim_ids[i] + 1 < len(steps[i]):
                    new_tile = tile.copy()
                    new_tile[i] = steps[i][dim_ids[i] + 1]
                    add_to_queue(new_tile)

        visited_tiles = filter(lambda td: td.valid, visited_tiles.values())
        return list(visited_tiles)

    def expand_iterative_tiles(self, base_tiles, base_rstep_map):
        def prio(td):
            return (td.traffic + 1) * td.num_wave

        tile_counter = 0

        def add_to_queue(tile, rstep_map):
            nonlocal tile_counter
            if (
                tuple(tile),
                tuple((k, tuple(v.items())) for k, v in rstep_map.items()),
            ) in visited_tiles:
                return
            # The walk prunes on the steps at face value, as it always did: a state whose
            # kernel does not fit is still the way to the states behind it (an absorbed
            # reduction stops being one once its descendant reaches its extent), so
            # pruning on the kernel would lose those. What is emitted is rated as the
            # kernel.
            state = self._rate_steps(tile, rstep_map)
            visited_tiles[
                (
                    tuple(tile),
                    tuple((k, tuple(v.items())) for k, v in rstep_map.items()),
                )
            ] = self._as_candidate(state)
            if state.valid:
                queue.put((prio(state), tile_counter, (tile, rstep_map)))
                tile_counter += 1

        visited_tiles = {}
        queue = PriorityQueue()
        for base_td in base_tiles:
            _steps = {
                n: list(self.get_node_reduce_step_candidates(n).values())[0]
                for n in base_rstep_map
                if n.raxis
            }
            steps = {}
            for n, step in _steps.items():
                base = base_rstep_map[n][n.raxis[0].var.name]
                if base not in step:
                    # The walk only knows the steps that divide the extent: nothing pads
                    # the last tile of a reduction. `_assign_reduce_step` starts every
                    # reduction at one of them (a start outside them, "for the case of
                    # padding", would end the lookup below in a ValueError); a start from
                    # anywhere else is refused here, with the reason.
                    raise ScheduleRejected(
                        f"{n.name}: its reduction over {int(n.raxis[0].dom.extent)} elements "
                        f"starts at step {base}, which does not divide it; "
                        "the last tile of a reduction is not padded"
                    )
                steps[n] = step[step.index(base) :]

            add_to_queue(base_td.output_tile, base_rstep_map)
            while not queue.empty():
                _, _, (tile, rstep_map) = queue.get()
                rdim_ids = {
                    n: [step.index(rstep_map[n][ax.var.name]) for ax in n.raxis]
                    for n, step in steps.items()
                    if n in rstep_map and n.raxis
                }

                for group in self.compatible_reduction_groups:
                    node = group[0]
                    assert (
                        node in rdim_ids
                    ), "Node with no reduction axis in compatible reduction group"
                    dim_id = rdim_ids[node]

                    def can_step(member, i):
                        return (
                            member in rdim_ids
                            and i < len(rdim_ids[member])
                            and rdim_ids[member][i] + 1 < len(steps[member])
                        )

                    for i in reversed(range(len(dim_id))):
                        # The group steps while any member still can, each member that can
                        # taking its next step: a group whose first member is already at
                        # its extent still walks the others (the row max of
                        # ``softmax(x, -1) * softmax(x, 0)``, grouped with the column max
                        # because both read ``x``, held the column max at its first step).
                        if any(can_step(member, i) for member in group):
                            new_rstep_map = rstep_map.copy()

                            for member in group:
                                if can_step(member, i):
                                    member_dim_id = rdim_ids[member]
                                    new_rstep = new_rstep_map[member].copy()
                                    new_rstep[member.raxis[i].var.name] = steps[member][
                                        member_dim_id[i] + 1
                                    ]
                                    new_rstep_map[member] = new_rstep

                            add_to_queue(tile, new_rstep_map)

        visited_tiles = filter(lambda td: td.valid, visited_tiles.values())
        sorted_tiles = sorted(visited_tiles, key=lambda td: prio(td))
        return sorted_tiles

    def _one_per_kernel(self, candidates):
        """``candidates`` (ranked) without the ones that repeat a kernel by the step of a
        reduction under one that is held whole.

        The steps algorithm offers such a reduction every step
        (``get_node_reduce_step_candidates``). Where another loop absorbs it, the kernel
        holds it whole whatever step it was given (``_kernel_rstep_map``): all of those
        steps are one kernel, rated once (``_rate_kernel``) and ranked together, ahead of
        every other kernel (the sum over the queries of a softmax over them, inside the
        loop of the matmul that follows: seven tilings a kernel). One of them stays, in
        the first one's place: the one whose steps are the kernel's own if the walk came
        by it, else the first.

        A candidate whose tile maps still disagree has no kernel and is left alone. (The
        candidates of an accumulation assignment are rated at face value, not as a kernel,
        and do not come by here.)
        """
        under = {desc for (_anc, desc) in self.reduction_axis_overlap_pairs}
        if not under:
            return candidates
        kept, slots = [], {}
        for cand in candidates:
            if cand.unresolved:
                kept.append(cand)
                continue
            kernel = self._kernel_rstep_map(cand.rstep_map, cand.carried)
            key = (
                tuple(cand.output_tile),
                cand.conflicts,
                tuple(
                    (node.name, tuple((kernel if node in under else cand.rstep_map)[node].items()))
                    for node in cand.rstep_map
                ),
            )
            own = all(cand.rstep_map[node] == kernel[node] for node in under)
            slot = slots.get(key)
            if slot is None:
                slots[key] = (len(kept), own)
                kept.append(cand)
            elif own and not slot[1]:
                kept[slot[0]] = cand
                slots[key] = (slot[0], True)
        return kept

    def _start_siblings_together(self, base_iter_map):
        """``base_iter_map`` with the reductions that share an axis started at one step.

        ``_assign_reduce_step`` picks the smallest step of each reduction on its own (a
        tensor-core matmul by the byte width of its operand, any other reduction by its
        read pattern), and ``expand_iterative_tiles`` then enlarges the steps of a
        compatible group in lockstep: members that start apart stay apart. Two members
        that reduce the same axis of the same tensor -- the row sum and the value matmul
        of a flash-form softmax -- end up in one loop, which has one trip count; with
        different steps it miscounts the tiles of one of them, so ``apply_tiling``
        refuses every such candidate (float32 operands: the matmul starts at 16, the
        row sum at 32, and the softmax had no tiling at all).

        Such members start at the largest of their own smallest steps: none goes below
        what it asked for, and from there the lockstep keeps them equal. A reduction held
        whole above them walks its dim at their step once the tiling is repaired
        (``_resolve``), so the smallest step it would take on its own counts as theirs
        do. A member whose axis is pinned to its full extent, or that cannot take that
        step, is left as it is; so is any reduction that shares no axis with a member of
        its group and sits under no reduction that is held whole.
        """
        aligned = dict(base_iter_map)

        def own_start(node) -> int:
            """The smallest step ``node`` would take if it were not held whole."""
            held = self._full_extent_reduction_axis_ids.pop(node)
            try:
                return int(self._assign_reduce_step(node)[node.raxis[0].var.name])
            finally:
                self._full_extent_reduction_axis_ids[node] = held

        for group in self.compatible_reduction_groups:
            members = [
                n
                for n in group
                if len(n.raxis) == 1
                and 0 not in self._full_extent_reduction_axis_ids.get(n, set())
                and self.reduction_axis_provenance.get(n, [set()])[0]
            ]
            # members that reduce one tensor dim: connected through shared axis tokens
            clusters = []
            for node in members:
                tokens = set(self.reduction_axis_provenance[node][0])
                joined = [c for c in clusters if c[1] & tokens]
                for c in joined:
                    clusters.remove(c)
                clusters.append(
                    (
                        [m for c in joined for m in c[0]] + [node],
                        set().union(tokens, *(c[1] for c in joined)),
                    )
                )
            for nodes, _ in clusters:
                above = [
                    anc for (anc, desc) in self.reduction_axis_overlap_pairs
                    if desc in nodes and len(anc.raxis) == 1
                    and anc in self._full_extent_reduction_axis_ids
                ]
                if len(nodes) < 2 and not above:
                    continue
                names = [n.raxis[0].var.name for n in nodes]
                start = max(
                    [int(base_iter_map[n][name]) for n, name in zip(nodes, names)]
                    + [own_start(anc) for anc in above]
                )
                for node, name in zip(nodes, names):
                    if start in self.get_node_reduce_step_candidates(node)[name]:
                        aligned[node] = {**base_iter_map[node], name: start}
        return aligned

    def propose_iterative_tiles(self, base_tile):
        # 1. find minimum reduction step for each reduction node; reductions that will
        #    share a loop axis start together
        base_iter_map = self._start_siblings_together(
            {node: self._assign_reduce_step(node) for node in self.ordered_nodes}
        )

        # 2. find all possible output tiles that work with the minumum reduction step
        base_iter_tiles = self.dfs_smem_tile(base_tile, base_iter_map)

        # 3. for each output tile, try to expand the reduction steps
        smem_tile_candidates = self.expand_iterative_tiles(
            base_iter_tiles, base_iter_map
        )

        return smem_tile_candidates

    def emit_config(self, topk, accept=None, repair=None):
        """The top ``topk`` candidates. ``repair`` is asked about every candidate of a graph
        in which the steps algorithm holds a reduction whole: it gives a candidate whose
        tile maps had conflicts their repair (``TileDict.repairs``) and says whether the
        candidate stays (a candidate whose tile maps still disagree, ``unresolved``, is
        handed over too: it has no kernel, and the answer says why). Without one, a
        candidate with a conflict has no kernel and is dropped. ``accept`` drops
        candidates too, first; both before the cut."""
        if self.reduction_groups:
            smem_tile_candidates = self._propose_assignment_tiles()
        else:
            base_tile = self.get_base_tile()
            if base_tile is None:
                return []
            smem_tile_candidates = self.propose_iterative_tiles(base_tile)
            # Filtered here, not marked invalid: the tile walk still passes through such tiles.
            smem_tile_candidates = self._one_per_kernel([
                c for c in smem_tile_candidates if not self._reads_placeholder_unevenly(c)
            ])
        smem_tile_candidates = self.get_num_threads(smem_tile_candidates)
        if accept is not None:
            smem_tile_candidates = [c for c in smem_tile_candidates if accept(c)]
        if repair is None:
            smem_tile_candidates = [c for c in smem_tile_candidates if not c.conflicts]
        elif self._full_extent_reduction_axis_ids:
            smem_tile_candidates = [c for c in smem_tile_candidates if repair(c)]

        return smem_tile_candidates[:topk]

    # ---- accumulation contexts (orthogonal reduction groups) ------------------------
    #
    # With reduction groups over orthogonal axes (``self.reduction_groups``) one CTA can
    # hold only one group's output tile still: it owns that tile (the launch tile) and
    # loops over the group's reduction axis, accumulating the group in registers
    # (``intra``). Every other group (``inter``) is summed over the axis the launch tiles:
    # each iteration computes a partial of its output for the tile the loop variable
    # selects, and the CTAs add their partials up (atomic adds). Each assignment (which
    # group is intra) is searched by a copy of the policy (``_for_assignment``) and all are
    # ranked together, the atomic adds counted in the traffic.

    def _propose_assignment_tiles(self):
        candidates, absorbed_conflicts = [], []
        for intra_id in range(len(self.reduction_groups)):
            policy = self._for_assignment(intra_id)
            if policy is None:
                continue
            base_tile = policy._pin_full_launch_dims(policy.get_base_tile())
            # the uneven-read filter needs the assignment's policy: an inter reduction reads
            # only its block's slice of the axis the launch tiles
            for c in policy.propose_iterative_tiles(base_tile):
                if policy._reads_placeholder_unevenly(c):
                    continue
                candidates.append(c)
            # A tiling that needs a second loop -- a reduction feeding a loop's reductions
            # over its own axis (``delta = rowsum(P*dP)`` over SKV of the naive
            # attention-backward dS, inside the loop over SKV) must be complete before the
            # loop's first iteration -- is invalid as the kernel it generates
            # (``_as_candidate``); ``apply_tiling`` does not build that second loop.
            absorbed_conflicts += policy._absorbed_refusals
        if not candidates and absorbed_conflicts:
            raise ScheduleRejected(
                "every tiling needs a second loop: " + absorbed_conflicts[0]
            )
        # each assignment's list is sorted by this key already (expand_iterative_tiles);
        # the stable sort keeps assignment order on ties
        return sorted(candidates, key=lambda td: (td.traffic + 1) * td.num_wave)

    def _for_assignment(self, intra_id):
        """This policy with group ``intra_id`` intra and the others inter, or ``None``.

        ``None`` when the assignment cannot be scheduled: an inter output whose reduction
        is not a single-axis reduction feeding it through linear ops only, an axis that
        does not map onto exactly one dim of the launch tile or the inter output, or an
        intra reduction over more than one axis.
        """
        intra = self.reduction_groups[intra_id]
        inter = [g for i, g in enumerate(self.reduction_groups) if i != intra_id]
        if any(len(r.raxis) != 1 for r in intra.reductions):
            return None

        # the first highest-rank intra output in graph output order, as apply_tiling picks
        outputs = list(intra.outputs)
        if self.flat_graph is not None:
            order = [n.inputs[0].src_node for n in self.flat_graph.nodes if n.is_output()]
            outputs.sort(key=lambda n: order.index(n) if n in order else len(order))
        canonical = outputs[0]
        for node in outputs[1:]:
            if len(node.get_space_dim()) > len(canonical.get_space_dim()):
                canonical = node
        canonical_flags = self._get_visible_batch_dim_flags(canonical)
        canonical_vis = self._visible_dim_ids(canonical)

        def dim_tokens(node, dim):
            return get_output_axis_tokens(self.output_axis_provenance, node, 0, dim)

        def red_tokens(node):
            return set().union(*self.reduction_axis_provenance.get(node, [set()]))

        inter_rstep_dims, inter_loop_dims, launch_dims = {}, {}, set()
        for group in inter:
            for out in group.outputs:
                reds = [r for r in group.reductions if r in self._reduction_chain(out)]
                if len(reds) != 1 or len(reds[0].raxis) != 1:
                    return None
                (red,) = reds
                if not self._is_linear_chain(out, red):
                    return None
                dims = [
                    d
                    for d, is_batch in enumerate(canonical_flags)
                    if not is_batch and dim_tokens(canonical, d) & red_tokens(red)
                ]
                if len(dims) != 1:
                    return None
                inter_rstep_dims[red] = canonical_vis[dims[0]]
                launch_dims.add(canonical_vis[dims[0]])

                out_flags = self._get_visible_batch_dim_flags(out)
                if sum(out_flags) != sum(canonical_flags):
                    return None
                loop_dims = [
                    d
                    for d, is_batch in enumerate(out_flags)
                    if not is_batch and dim_tokens(out, d) & intra.axis_tokens
                ]
                if len(loop_dims) != 1:
                    return None
                inter_loop_dims[out] = loop_dims[0]

        policy = copy.copy(self)
        policy._absorbed_refusals = []
        policy.canonical_output_node = canonical
        policy.accumulation = {o: INTRA for o in intra.outputs}
        policy.accumulation.update({o: INTER for g in inter for o in g.outputs})
        policy._intra_reductions = tuple(intra.reductions)
        policy._inter_rstep_dims = inter_rstep_dims
        policy._inter_loop_dims = inter_loop_dims
        # launch dims that no inter reduction runs over stay whole: a CTA must cover all
        # of them, or two CTAs would add the same partial of an inter output
        policy._full_launch_dims = [
            v
            for d, (v, is_batch) in enumerate(zip(canonical_vis, canonical_flags))
            if not is_batch and v not in launch_dims
        ]
        # an inter reduction's step is set by the launch tile, not searched
        policy.compatible_reduction_groups = [
            kept
            for kept in (
                [n for n in group if n not in inter_rstep_dims]
                for group in self.compatible_reduction_groups
            )
            if kept
        ]
        return policy

    def _visible_dim_ids(self, node):
        """For each dim of ``node``, its dim in the visible (batch-collapsed) shape."""
        flags = self._get_visible_batch_dim_flags(node)
        if len(self._get_visible_output_shape(node)) == len(flags):
            return list(range(len(flags)))
        ids, next_id = [], 1
        for is_batch in flags:
            ids.append(0 if is_batch else next_id)
            next_id += 0 if is_batch else 1
        return ids

    def _reduction_chain(self, out):
        """``out`` and the single-input nodes below it, down to the first reduction."""
        chain, node = [], out
        while True:
            chain.append(node)
            if node.raxis or len(node.inputs) != 1:
                return chain
            node = node.inputs[0].src_node

    def _is_linear_chain(self, out, red):
        chain = self._reduction_chain(out)
        return chain[-1] is red and all(
            type(n) in _LINEAR_POST_OPS for n in chain[:-1]
        )

    def _inter_block_tile(self, node):
        """An inter output's block: whole but for a single entry of each batch dim."""
        flags = self._get_visible_batch_dim_flags(node)
        return [
            1 if is_batch else int(extent)
            for extent, is_batch in zip(node.get_space_dim(), flags)
        ]

    def _intra_loop_step(self, rstep_map):
        (step,) = {
            int(next(iter(rstep_map[r].values()))) for r in self._intra_reductions
        }
        return step

    def _pin_full_launch_dims(self, tile):
        tile = list(tile)
        shape = self._get_visible_output_shape(self.canonical_output_node)
        for dim in self._full_launch_dims:
            tile[dim] = int(shape[dim])
        return tile

    def _assignment_rstep_map(self, output_tile, rstep_map):
        """``rstep_map`` with each inter reduction stepped by its launch tile, or ``None``.

        ``None`` for a tiling this assignment cannot run: a launch dim of
        ``_full_launch_dims`` split, intra reductions stepped differently (they share
        one loop), or no loop at all (the intra axis in one step).
        """
        shape = self._get_visible_output_shape(self.canonical_output_node)
        if any(int(output_tile[d]) != int(shape[d]) for d in self._full_launch_dims):
            return None
        steps = {
            int(next(iter(rstep_map[r].values()))) for r in self._intra_reductions
        }
        if len(steps) != 1:
            return None
        (step,) = steps
        if all(step >= int(r.raxis[0].dom.extent) for r in self._intra_reductions):
            return None
        rstep_map = dict(rstep_map)
        for red, dim in self._inter_rstep_dims.items():
            rstep_map[red] = {red.raxis[0].var.name: int(output_tile[dim])}
        return rstep_map

    def _reads_placeholder_unevenly(self, td) -> bool:
        """Whether two consumers of one input need different tiles of it.

        A placeholder gets one tile per CTA; e.g. ``k`` in ``(q @ k^T) @ k`` needs every
        column for the score but only the output's column tile for the second matmul, so a
        tile narrower than the head dim would hand that matmul the wrong operand.
        """
        seen = {}
        for node in self.ordered_nodes:
            if self.accumulation and node in self._inter_rstep_dims:
                # an inter reduction reads only its block's slice of the axis the launch tiles
                shapes = self._propagate_inputs_full_rank(
                    node, td.tile_map[node], rstep=td.rstep_map[node]
                )
            else:
                shapes = self._propagate_inputs_full_rank(node, td.tile_map[node])
            for edge, shape in zip(node.inputs, shapes):
                if not edge.src_node.is_placeholder():
                    continue
                tile = tuple(int(x) for x in shape)
                if seen.setdefault(edge.src_node, tile) != tile:
                    return True
        return False

    def get_num_threads(self, candidates):
        for candidate in candidates:
            candidate.n_threads = DEFAULT_N_THREADS
        return candidates

    def _get_compatible_reduction_groups(self):
        reduction_nodes = [n for n in self.ordered_nodes if n.raxis]

        memo_ancestors = self._reduction_ancestors

        def get_descendant_reduction_nodes(node):
            from ...ir.graph_utils import gather_all_nodes

            descendants = gather_all_nodes(
                node, ascending=False, descending=True, change_name=False
            )
            return {d for d in descendants if d in reduction_nodes and d != node}

        memo_descendant_reductions = {
            n: get_descendant_reduction_nodes(n) for n in reduction_nodes
        }

        def are_compatible(node1, node2):
            # 1. intersecting ancestor path
            if not memo_ancestors[node1].intersection(memo_ancestors[node2]):
                return False

            # 2. siblings (neither feeds the other) that share an ancestor run in one
            # loop: apply_tiling merges a reduction into the loop it shares a node or
            # an input with, and the loop has one counter, so they have to step
            # together (LoRA's X@W and X@A, which share X)
            if node1 not in memo_ancestors[node2] and node2 not in memo_ancestors[node1]:
                return True

            # 3. descendant reduction nodes must match
            if memo_descendant_reductions[node1] != memo_descendant_reductions[node2]:
                return False

            return True

        adj = {n: [] for n in reduction_nodes}
        for i in range(len(reduction_nodes)):
            for j in range(i + 1, len(reduction_nodes)):
                node1, node2 = reduction_nodes[i], reduction_nodes[j]
                if are_compatible(node1, node2):
                    adj[node1].append(node2)
                    adj[node2].append(node1)

        groups = []
        visited = set()
        for node in reduction_nodes:
            if node not in visited:
                group = []
                q = [node]
                visited.add(node)
                head = 0
                while head < len(q):
                    curr = q[head]
                    head += 1
                    group.append(curr)
                    for neighbor in adj[curr]:
                        if neighbor not in visited:
                            visited.add(neighbor)
                            q.append(neighbor)
                groups.append(group)

        return groups


class TCPolicy(DefaultPolicy):
    def __init__(self, output_nodes, arch, flat_graph=None):
        super().__init__(output_nodes, arch, flat_graph=flat_graph)
        self.wmma = [64, 32, 32]  # M, N, K

    def _assign_reduce_step(self, node):
        if not node.get_tag("tensorcore_config"):
            return super()._assign_reduce_step(node)
        if node.reduction_block is None:
            # A matmul whose contraction has one element (the rank-1 product ``x^T * s`` of
            # an RMSNorm at M = 1, ``(K, 1) @ (1, N)``): the carver's schedule simplifies the
            # unit reduction axis away, so the block has no reduction at all. A tensor-core
            # gemm steps that axis in multiples of 16 (8 for float32), which 1 is none of.
            raise ScheduleRejected(
                f"{node.name} contracts 1 element (its unit reduction axis is simplified "
                "away): a tensor-core matmul steps its reduction axis in multiples of 16 "
                "(8 for float32 operands), and none divides that extent"
            )
        # get reduce input size
        target_transaction = self.arch.transaction_size[0] * 2
        # 512 bytes // type bits
        reduce_input_dtype = node.get_buffer_dtype(
            node.block_analyzer.get_input_buffers(node.reduction_block)[0]
        )
        basic = (target_transaction * 8) // reduce_input_dtype.bits

        full_extent_axes = self._full_extent_reduction_axis_ids.get(node, set())
        result = {}
        for ax_id, iter_info in enumerate(node.raxis):
            iter_name = iter_info.var.name
            iter_dom = iter_info.dom.extent
            if ax_id in full_extent_axes:
                # Overlaps an ancestor reduction (see __init__): seed at full so
                # the fused reduction is correct (never a partial-axis slice).
                result[iter_name] = int(iter_dom)
            elif iter_dom % 16 > 0:
                # No multiple of 16 divides this extent. 16 (or ``basic``) was given here
                # "for the case of padding": a step that is none of the axis's candidates,
                # and the walk over the candidates then died on it (``ValueError: 16 is not
                # in list``; K = 8, 24, 40: the graph had no tiling, and no reason).
                if reduce_input_dtype.bits <= 16:
                    # TileLang's gemm takes 16-bit operands in K blocks of a multiple of
                    # 16. Every step of this axis is something else: it asserts on 24 or
                    # 40, and for 8 it emits a kernel that computes something else.
                    raise ScheduleRejected(
                        f"{node.name} contracts {int(iter_dom)} {reduce_input_dtype} "
                        "elements: a tensor-core matmul of 16-bit operands steps its "
                        "reduction axis in multiples of 16, and none divides that extent"
                    )
                # A wider operand (float32, multiplied as tf32) is contracted in K blocks
                # of 8. Over a multiple of 8 it is stepped like any reduction; the steps of
                # any other extent (4 and the extent itself, for 12 or 100) are none of
                # them a multiple of 8, and TileLang refuses every kernel built on one.
                if int(iter_dom) % 8:
                    raise ScheduleRejected(
                        f"{node.name} contracts {int(iter_dom)} {reduce_input_dtype} "
                        "elements: a tensor-core matmul of float32 operands steps its "
                        "reduction axis in multiples of 8, and none divides that extent"
                    )
                return super()._assign_reduce_step(node)
            elif iter_dom % basic == 0:
                result[iter_name] = basic
            else:
                return super()._assign_reduce_step(node)
        return result

    # The smallest output tile a tensor-core matmul has, per axis (rows, columns): TileLang's
    # gemm fragment needs ``warp_m % 16 == 0`` and ``warp_n % 8 == 0``.
    TC_MIN_TILE = (16, 8)
    # The walk over the output tiles takes only steps that divide an axis (no step of 32 for
    # 48 columns or 80 rows): a tensor-core output tile is not padded.
    PADDED_OUTPUT_TILES = False

    def get_base_tile(self):
        """The output tile the walk starts from: per non-batch axis the largest of the
        axis's steps (the powers of two that divide its extent, and the extent) at or below
        the tensor-core tile (64 rows, 32 columns). The tensor-core tile itself is none of
        the steps of 96 or 80 rows or 48 columns, and the walk would refuse every such
        matmul from it. A start below the smallest tile a tensor-core matmul has
        (``TC_MIN_TILE``: 100 rows, whose steps are 1, 2, 4 and 100) is refused with that
        reason: an output tile is not padded."""
        out_node = self.canonical_output_node
        shape = self._get_visible_output_shape(out_node)
        visible_batch_flags = self._get_visible_output_batch_dim_flags(out_node)
        visible_batch_dims = sum(1 for is_batch_dim in visible_batch_flags if is_batch_dim)
        base_tile = []
        for i, extent in enumerate(shape):
            if i < visible_batch_dims:
                base_tile.append(1)
                continue
            axis = i - visible_batch_dims
            start = min(self.wmma[axis], int(extent))
            steps = get_all_round_factors(int(extent))
            snapped = max(step for step in steps if step <= start)
            least = self.TC_MIN_TILE[axis] if axis < len(self.TC_MIN_TILE) else 1
            if snapped < min(least, int(extent)):
                raise ScheduleRejected(
                    f"{out_node.name}: axis {i} of the output has {int(extent)} elements and "
                    f"no step of {least} to {int(self.wmma[axis])} (its steps: "
                    f"{[int(x) for x in steps]}); a tensor-core tile is not padded"
                )
            base_tile.append(snapped)
        return base_tile

    # Thread counts (i.e. warp counts, warp_size=32) tried per tile candidate.
    # 128/256 (4/8 warps) are the primary configs for every tensorcore graph;
    # 64/32 (2/1 warps) are added ONLY for candidates that contain a matmul whose
    # output tile is too small to place 4 warps (see below), so ordinary
    # operators pay no extra compile time.
    PRIMARY_N_THREADS = (DEFAULT_N_THREADS, 256)
    LOW_N_THREADS = (64, 32)

    def _requires_low_thread_counts(self, candidate):
        """Does this candidate have a matmul tile that 128 threads cannot tile?

        A fused kernel uses a single thread count for all its matmuls, and
        tilelang's ``makeGemmFragmentC`` requires ``warp_m % 16 == 0`` and
        ``warp_n % 8 == 0`` (``warp_m = block_m / m_warp``, ``warp_n = block_n /
        n_warp``). A matmul output tile ``(block_m, block_n)`` therefore admits at
        most ``(block_m // 16) * (block_n // 8)`` warps. When that ceiling is below
        4, 128 threads (4 warps) and 256 (8 warps) both fail to compile and only
        1-2 warp (32/64-thread) configs can schedule -- the case hit by LoRA's
        ``(16, 16)`` down-projection ``X@A`` tile (1 * 2 = 2 warps). Ordinary
        matmul tiles (e.g. ``(64, 32)`` -> 16 warps) never trip this, so they keep
        just the 128/256 configs.
        """
        for node in self.ordered_nodes:
            if not node.get_tag("tensorcore_config"):
                continue
            tile = candidate.get_tile(node)
            if len(tile) < 2:
                continue
            block_m, block_n = int(tile[-2]), int(tile[-1])
            if (block_m // 16) * (block_n // 8) < 4:
                return True
        return False

    @staticmethod
    def _reads_gemm_accumulator(node):
        """Does ``node`` compute (through register ops only) from a gemm accumulator?"""
        stack, seen = [node], set()
        while stack:
            current = stack.pop()
            if isinstance(current, Matmul):
                return True
            if current in seen or not isinstance(current, (ComputeOpNode, ViewOpNode)):
                continue
            seen.add(current)
            stack.extend(edge.src_node for edge in current.inputs)
        return False

    def _register_operand_layout_conflict(self, candidate, n_threads):
        """Would a gemm read its A operand from registers in a layout TileLang cannot match?

        TileLang 0.1.13 limitation on sm_90 (the vendored TileLang cannot be patched): the
        accumulator layout of a gemm and the register A-operand layout of a later gemm fed
        from it (directly or through elementwise ops, e.g. FlashAttention's
        ``exp(q k^T) @ v``) differ unless the block's M gives every warp at least 16 rows,
        and, with two warpgroups (256 threads), exactly 16 (M = 128); lowering fails with
        ``Layout infer conflict between <frag> and <frag>/A_ptr``. M is the gemm's tile in
        one iteration (``get_itile``), the tile codegen multiplies. An A operand computed
        only from loaded tiles lowers at every M. Repros (lowering only, no GPU), in
        cleave-attn-bwd-evidence/scratch: p8-staging/repro_rs_gemm_layout.py,
        p8b-rsgemm/repro_variants.py (32..256 threads x M 16..256), p13-merged/repro_rs_m32.py.
        A transposed A, or a gemm whose operands are both computed, is staged through
        shared memory by codegen, so it is not read from registers; so is MLA decode's
        value gemm under ``mla_decode_pass``, and an A operand the graph already marks
        ``stage_fragment_operands_in_shared`` (the paged layers' value matmul): staged, it
        lowers at every M (scratch/p8c-paged/repro_policy.py).
        """
        if getattr(self.arch, "sm_version", None) != 90:
            return False
        warps = n_threads // 32
        for node in self.ordered_nodes:
            if not isinstance(node, Matmul) or node.transpose_A:
                continue
            a_src, b_src = (edge.src_node for edge in node.inputs)
            if not isinstance(a_src, ComputeOpNode) or isinstance(b_src, ComputeOpNode):
                continue
            if not self._reads_gemm_accumulator(a_src):
                continue
            if 0 in node.stage_fragment_operands_in_shared:
                # Codegen copies A to shared first (a paged layer's value matmul, marked by
                # cleave.dynamic.paging.stage_as_layer): no register A operand, no conflict.
                continue
            if is_mla_value_gemm(node):
                # CompilerPassOptions.mla_decode_pass stages this A operand through shared
                # (codegen/passes.py), and the candidate then compiles.
                continue
            # The gemm codegen emits multiplies the tile of one iteration of the loop it is
            # in: for an inter output (``dQ = dS @ k`` summed across CTAs) that is a step of
            # the looped axis, not the block that spans it.
            tile = candidate.get_itile(node)
            if len(tile) < 2:
                # A matmul whose output keeps one dim (``[1, N]``: a keepdim row of a
                # vector-matrix product) has no rows in its tile to share among warps; its
                # tilings are refused when they are built (a unit dim that is not a batch
                # dim has no tile), with that reason.
                continue
            rows_per_warp = int(tile[-2]) / warps
            if rows_per_warp < 16 or (warps > 4 and rows_per_warp != 16):
                if self._staged_as_misplaced(node, tile, n_threads):
                    continue
                return True
        return False

    @staticmethod
    def _staged_as_misplaced(node, tile, n_threads):
        """Does codegen stage ``node``'s A operand through shared memory for its rows?

        A block two warp groups tall that takes more than one instruction per group gets
        its first operand from shared memory whatever it is computed from
        (``codegen.passes.stage_misplaced_register_operands``: TileLang would multiply the
        fragment on the wrong rows): such a gemm reads no register A operand either, and
        its kernels compile and validate (``tile=[1, 256, 64]`` of the MHA prefill at 256
        threads).
        """
        from ...codegen.passes import register_operand_is_misplaced

        if node.dtype not in ("float16", "bfloat16"):
            return False
        try:
            rows, cols = int(tile[-2]), int(tile[-1])
        except (TypeError, ValueError):
            return False
        return register_operand_is_misplaced(node.warp_policy, rows, cols, n_threads)

    @staticmethod
    def _gemm_under(node):
        """The matmul whose accumulator fragment ``node`` is computed from through
        elementwise and view ops (no reduction between them), or None."""
        stack, seen = [node], set()
        while stack:
            current = stack.pop()
            if isinstance(current, Matmul):
                return current
            if (
                id(current) in seen
                or not isinstance(current, (ComputeOpNode, ViewOpNode))
                or getattr(current, "raxis", None)
            ):
                continue
            seen.add(id(current))
            stack.extend(edge.src_node for edge in current.inputs)
        return None

    def _row_reduction_layout_conflict(self, candidate, n_threads):
        """Would a reduction over the rows of a gemm accumulator get more than 16 of them a
        warp?

        TileLang 0.1.13 limitation on sm_90 (the vendored TileLang cannot be patched): a sum
        or max over dim -2 of a fragment laid out as a gemm's accumulator (directly or
        through elementwise ops: the row sum of ``exp(w^T x^T)`` that a per-output search
        writes for ``rowsum(exp(x w))``, the max of a softmax over the queries) lowers only
        while every warp holds at most 16 of the reduced rows; with more, lowering fails
        with ``ReduceOp cannot lower a layout where a source index depends on a
        thread-owned reduce segment``. The rows a warp are the reduction's step over the
        warps TileLang lays along the gemm's rows (``codegen.passes.wgmma_row_warps``; all
        the warps for a gemm below 64 rows). Measured on CPU lowering for sm_90: every one of
        30 such tilings with 32 or 64 rows a warp failed, and every one with 16 or fewer
        but two lowered (2 at 256 threads with 16 rows a warp fail as well, and stay).
        """
        from ...codegen.passes import wgmma_row_warps

        if getattr(self.arch, "sm_version", None) != 90:
            return False
        warps = n_threads // 32
        for node in self.ordered_nodes:
            if not isinstance(node, (ReduceSum, ReduceMax)) or not node.raxis:
                continue
            src = node.inputs[0].src_node
            if node.axis != len(src.get_shape()) - 2:
                continue
            gemm = self._gemm_under(src)
            if gemm is None:
                continue
            try:
                (rows,) = [int(step) for step in candidate.get_rstep(node).values()]
                cols = int(candidate.get_itile(gemm)[-1])
            except (TypeError, ValueError, IndexError):
                continue
            row_warps = wgmma_row_warps(gemm.warp_policy, rows, cols, n_threads) or (warps,)
            if min(rows // w for w in row_warps) > 16:
                return True
        return False

    def _gemm_tile_conflict(self, candidate, n_threads):
        """Would TileLang fail to partition or lay out a matmul's tile on ``n_threads``?

        Measured on sm_90 by lowering every (tile, threads) the policy proposes for plain
        float16 matmuls of 80, 96, 112, 160 rows and 16, 48, 80 columns and for attention
        over 96 queries (TileLang 0.1.13, device compile; the vendored TileLang cannot be
        patched). Each of these fails, and every other proposed pair lowered:

        * fewer than 16 rows or 8 columns a warp: ``makeGemmFragmentC`` needs ``warp_m % 16
          == 0`` and ``warp_n % 8 == 0``, so a ``(m, n)`` tile has room for at most
          ``(m // 16) * (n // 8)`` warps ("No valid warp partition for T.gemm: M=16, N=32
          cannot be evenly covered by 8 warps"). Judged for a tile of at least 16 x 8 only:
          a smaller one is not the tile codegen multiplies (a step of one query of the
          softmax over the queries emits the kernel of its step of 16), and the register
          operand rule speaks for the one-query attention;
        * more than 64 rows that 64 does not divide (80, 96, 112, 160): the warp-group MMA
          takes them, and cannot split them on 4 or on 8 warps ("No valid warp partition for
          T.gemm (Warp-Group MMA): M=96");
        * on two warp groups (256 threads), a tile 128 does not divide in rows -- the
          non-warp-group MMA -- whose columns 32 does not divide (16, 48, 80): its shared
          second operand is laid out two ways ("Get different layout for <B>").

        sm_90 only, like the other layout rules. The tile is the gemm's tile of one iteration
        (``get_itile``), the one codegen multiplies. Not judged: a paged layer's dense body
        (``paging.stage_as_layer`` marks it), whose kernel the layer rebuilds around the
        tiling with gemms of its own (its decode tiling of 16 query rows by 32 keys on 256
        threads validates), and a tile that does not have the gemm's rank (a unit dim it
        misses is refused when the tiling is built, with that reason).
        """
        if getattr(self.arch, "sm_version", None) != 90:
            return False
        if getattr(self.flat_graph, "paged_layer", None) is not None:
            return False
        warps = n_threads // 32
        for node in self.ordered_nodes:
            if not isinstance(node, Matmul) or not node.get_tag("tensorcore_config"):
                continue
            tile = candidate.get_itile(node)
            if len(tile) < 2 or len(tile) != len(node.get_shape()):
                continue
            try:
                rows, cols = int(tile[-2]), int(tile[-1])
            except (TypeError, ValueError):
                continue
            if rows >= 16 and cols >= 8 and (rows // 16) * (cols // 8) < warps:
                return True
            if rows > 64 and rows % 64:
                return True
            if warps > 4 and rows % 128 and cols % 32:
                return True
        return False

    def get_num_threads(self, candidates):
        expanded_candidates, conflicts, row_conflicts, tile_conflicts = [], 0, 0, 0
        for candidate in candidates:
            n_threads_options = list(self.PRIMARY_N_THREADS)
            if self._requires_low_thread_counts(candidate):
                n_threads_options.extend(self.LOW_N_THREADS)
            for n_threads in n_threads_options:
                if self._register_operand_layout_conflict(candidate, n_threads):
                    conflicts += 1
                    continue
                if self._row_reduction_layout_conflict(candidate, n_threads):
                    row_conflicts += 1
                    continue
                if self._gemm_tile_conflict(candidate, n_threads):
                    tile_conflicts += 1
                    continue
                expanded = copy.copy(candidate)
                expanded.n_threads = n_threads
                expanded_candidates.append(expanded)
        if self.flat_graph is not None:
            # Where this leaves the graph no tiling at all, that is why, and nothing else
            # says so: the schedule's report reads it off the graph (``GEMM_TILE_CONFLICT``,
            # ``REGISTER_OPERAND_CONFLICT``, ``ROW_REDUCTION_CONFLICT``;
            # ``pipeline.plans._no_tiling``).
            self.flat_graph.gemm_tile_conflicts = 0 if expanded_candidates else tile_conflicts
            self.flat_graph.register_operand_conflicts = (
                0 if expanded_candidates else conflicts
            )
            self.flat_graph.row_reduction_conflicts = (
                0 if expanded_candidates else row_conflicts
            )
        return expanded_candidates
