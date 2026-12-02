from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, NamedTuple, Optional, Set, Tuple

from .graph import OutputNode, PlaceHolderNode
from tvm import tirx  # after ..graph: tilelang puts tvm on sys.path
from .ops import (
    Add,
    Div,
    Exp,
    MaskedDiv,
    Matmul,
    Max,
    ReduceMax,
    Mul,
    RSqrt,
    ReduceSum,
    Silu,
    SplitView,
    Sqrt,
    Sub,
)


def expr_uses_var(expr, var) -> bool:
    if expr is None:
        return False
    found = False

    def _visitor(node):
        nonlocal found
        if found:
            return
        if isinstance(node, tirx.Var) and (
            node.same_as(var) or (node.name == var.name and node.dtype == var.dtype)
        ):
            found = True

    tirx.stmt_functor.post_order_visit(expr, _visitor)
    return found


def _identity_axis_map(
    producer_rank: int, consumer_rank: Optional[int] = None
) -> List[Set[int]]:
    if consumer_rank is None:
        return [{axis} for axis in range(producer_rank)]
    return [{axis} if axis < consumer_rank else set() for axis in range(producer_rank)]


def _matmul_axes(consumer, input_id, producer_rank, consumer_rank):
    n_batch = consumer.n_batch_dims
    axis_map = [set() for _ in range(producer_rank)]
    producer_batch_rank = max(0, producer_rank - 2)
    input_batch_dims = (
        consumer.input_batch_dims_A if input_id == 0 else consumer.input_batch_dims_B
    )
    consumer_batch_axes = []
    remaining_producer_axes = producer_batch_rank
    for axis, input_extent in enumerate(input_batch_dims):
        remaining_candidate_axes = n_batch - axis
        if remaining_candidate_axes <= remaining_producer_axes or int(input_extent) != 1:
            consumer_batch_axes.append(axis)
            remaining_producer_axes -= 1
        if remaining_producer_axes == 0:
            break

    if len(consumer_batch_axes) != producer_batch_rank:
        batch_axis_offset = max(0, n_batch - producer_batch_rank)
        consumer_batch_axes = list(
            range(batch_axis_offset, batch_axis_offset + producer_batch_rank)
        )

    for producer_batch_axis, output_batch_axis in enumerate(consumer_batch_axes):
        if output_batch_axis < n_batch:
            axis_map[producer_batch_axis].add(output_batch_axis)
    if input_id == 0:
        m_axis = producer_rank - (1 if consumer.transpose_A else 2)
        if 0 <= m_axis < producer_rank:
            axis_map[m_axis].add(n_batch)
    elif input_id == 1:
        n_axis = producer_rank - (2 if consumer.transpose_B else 1)
        if 0 <= n_axis < producer_rank:
            axis_map[n_axis].add(n_batch + 1)
    return axis_map


def _split_axes(consumer, input_id, producer_rank, consumer_rank):
    axis_map = [set() for _ in range(producer_rank)]
    for producer_axis in range(producer_rank):
        if producer_axis == consumer.axis:
            if 0 <= consumer.split_pos < consumer_rank:
                axis_map[producer_axis].add(consumer.split_pos)
            if 0 <= consumer.inner_pos < consumer_rank:
                axis_map[producer_axis].add(consumer.inner_pos)
            continue

        consumer_axis = producer_axis + (1 if consumer.split_pos <= producer_axis else 0)
        if 0 <= consumer_axis < consumer_rank:
            axis_map[producer_axis].add(consumer_axis)
    return axis_map


def _reduction_axes(consumer, input_id, producer_rank, consumer_rank):
    axis_map = [set() for _ in range(producer_rank)]
    for producer_axis in range(producer_rank):
        if producer_axis == consumer.axis:
            continue
        consumer_axis = producer_axis if producer_axis < consumer.axis else producer_axis - 1
        if 0 <= consumer_axis < consumer_rank:
            axis_map[producer_axis].add(consumer_axis)
    return axis_map


def _binary_axes(consumer, input_id, producer_rank, consumer_rank):
    if input_id == 0 or consumer.const is not None or consumer.broadcast == -1:
        return _identity_axis_map(producer_rank, consumer_rank=consumer_rank)
    if consumer.broadcast == 0:
        # B is A without its last axis: every B axis is the same-numbered consumer axis.
        # (Identical to the rule below while B is `(*batch, M)`; needed once the product
        # keeps more than two non-batch dims, where "B's last axis" is not `n_batch`.)
        return _identity_axis_map(producer_rank, consumer_rank=consumer_rank)

    n_batch = consumer.n_batch_dims
    axis_map = [set() for _ in range(producer_rank)]
    for batch_axis in range(min(n_batch, producer_rank)):
        axis_map[batch_axis].add(batch_axis)
    if producer_rank > n_batch:
        consumer_axis = n_batch + consumer.broadcast
        if 0 <= consumer_axis < consumer_rank:
            axis_map[producer_rank - 1].add(consumer_axis)
    return axis_map


def _identity_axes(consumer, input_id, producer_rank, consumer_rank):
    return _identity_axis_map(producer_rank, consumer_rank=consumer_rank)


AXIS_MAPPERS = {
    "matmul": _matmul_axes,
    "split": _split_axes,
    "reduction": _reduction_axes,
    "binary": _binary_axes,
    "identity": _identity_axes,
}

# Axis-map kind per consumer class, matched on the exact type. Unlisted classes
# (OutputNode, unary ops, ...) map identically.
AXIS_MAP = {
    Matmul: "matmul",
    SplitView: "split",
    ReduceSum: "reduction",
    ReduceMax: "reduction",
    Add: "binary",
    Sub: "binary",
    Mul: "binary",
    Div: "binary",
    MaskedDiv: "binary",
    Max: "binary",
    Exp: "identity",
    RSqrt: "identity",
    Sqrt: "identity",
    Silu: "identity",
}


def axis_map_kind(cls) -> Optional[str]:
    return AXIS_MAP.get(cls)


def _map_input_axes_to_consumer_axes(
    consumer,
    input_id: int,
    producer_rank: int,
) -> List[Set[int]]:
    consumer_rank = len(consumer.get_shape()) if hasattr(consumer, "get_shape") else 0
    mapper = AXIS_MAPPERS[AXIS_MAP.get(type(consumer), "identity")]
    return mapper(consumer, input_id, producer_rank, consumer_rank)


def infer_output_axis_dependencies(
    output_node: OutputNode, siblings=()
) -> Dict[str, List[Set[int]]]:
    """For every node, the axes of ``output_node`` that each of its dims is indexed by.

    The grid is launched over the axes of one output (the canonical one), so this is what
    says which launch coordinate walks which dim of a tensor. ``siblings`` are the graph's
    other outputs, each with the canonical axis its own axes are launched on
    (``(output node, [canonical axis per axis])``): a node that only they descend from --
    the row sum next to the value matmul of a split-attention partial -- is not an
    ancestor of the canonical output and has no dependency on it otherwise. What the
    canonical output gives a node is never changed by a sibling.
    """
    return launch_axis_dependencies(output_node, siblings)[0]


class AxisDisagreement(NamedTuple):
    """A dim that a sibling output and the view in force do not index by the same axes."""

    sibling: str  # the output whose launch axes are in question
    node: str  # an ancestor it shares with an output that came before it
    dim: int
    axes: FrozenSet[int]  # the launch axes that index the dim, as the grid is built
    sibling_axes: FrozenSet[int]  # the ones that would, were the sibling right


def launch_axis_dependencies(
    output_node: OutputNode, siblings=()
) -> Tuple[Dict[str, List[Set[int]]], List[AxisDisagreement]]:
    """``infer_output_axis_dependencies`` and where the siblings contradict it.

    A sibling is launched on canonical axes that were chosen for it by position and extent
    (``schedule.tiling._get_same_launch_output_axis_map``), which says nothing about what
    its data is indexed by. Followed back from the sibling, those axes give every one of
    its ancestors a view of its own; an ancestor that the canonical output (or an earlier
    sibling) also has keeps the view it had, and each dim on which the two differ is
    reported. ``sum(w, 0)`` next to ``x @ w`` with as many rows as columns is launched on
    the rows while ``w`` is sliced by the columns; ``exp(x) * 2`` next to ``exp(x) @ b``
    is launched on the columns of the product while ``exp(x)`` holds the contracted axis
    whole. Whether that is a wrong kernel depends on the grid: see
    ``schedule.tiling._refuse_siblings_on_another_axis``.
    """
    if len(output_node.inputs) == 0:
        return {}, []
    output_src = output_node.inputs[0].src_node
    output_rank = len(output_src.get_shape(output_node.inputs[0].src_id))
    deps = _axis_dependencies(output_node, [{axis} for axis in range(output_rank)])
    disagreements: List[AxisDisagreement] = []
    for sibling, axis_map in siblings:
        if len(sibling.inputs) == 0:
            continue
        seen_from_sibling = _axis_dependencies(sibling, [{axis} for axis in axis_map])
        for name, node_deps in seen_from_sibling.items():
            in_force = deps.setdefault(name, node_deps)
            if in_force is node_deps:
                continue
            for dim, (axes, sibling_axes) in enumerate(zip(in_force, node_deps)):
                if axes != sibling_axes:
                    disagreements.append(
                        AxisDisagreement(
                            sibling.name, name, dim, frozenset(axes), frozenset(sibling_axes)
                        )
                    )
    return deps, disagreements


def _axis_dependencies(output_node: OutputNode, axes: List[Set[int]]) -> Dict[str, List[Set[int]]]:
    """The dims of every ancestor of ``output_node`` in terms of ``axes``, the launch axes
    that index the dims of ``output_node`` itself."""
    output_src = output_node.inputs[0].src_node
    deps: Dict[str, List[Set[int]]] = {
        output_node.name: [set(s) for s in axes],
        output_src.name: [set(s) for s in axes],
    }
    worklist = [output_src]

    while worklist:
        consumer = worklist.pop()
        consumer_deps = deps.get(consumer.name)
        if consumer_deps is None:
            continue

        for input_edge in consumer.inputs:
            producer = input_edge.src_node
            producer_rank = len(producer.get_shape(input_edge.src_id))
            axis_map = _map_input_axes_to_consumer_axes(
                consumer, input_edge.dst_id, producer_rank
            )
            propagated = [set() for _ in range(producer_rank)]

            for producer_axis, consumer_axes in enumerate(axis_map):
                for consumer_axis in consumer_axes:
                    if 0 <= consumer_axis < len(consumer_deps):
                        propagated[producer_axis].update(consumer_deps[consumer_axis])

            existing = deps.get(producer.name)
            if existing is None or len(existing) != producer_rank:
                deps[producer.name] = propagated
                worklist.append(producer)
                continue

            changed = False
            for axis, propagated_axes in enumerate(propagated):
                prev_len = len(existing[axis])
                existing[axis].update(propagated_axes)
                if len(existing[axis]) != prev_len:
                    changed = True
            if changed:
                worklist.append(producer)

    return deps


def get_output_axis_tokens(
    provenance: Dict[Tuple[object, int], List[Set[Tuple[int, int, int]]]],
    node,
    output_id: int,
    dim_id: int,
):
    token_map = provenance.get((node, output_id))
    if token_map is None or dim_id < 0 or dim_id >= len(token_map):
        return set()
    return token_map[dim_id]


def get_placeholder_axis_token(node, output_id: int, dim_id: int):
    return (id(node), output_id, dim_id)


def match_statement(node, block):
    if block is None:
        return None
    block_name = node.block_analyzer.get_block_name(block)
    for dep in getattr(node.ana, "deps", []):
        if node.block_analyzer.get_block_name(dep.block) == block_name:
            return dep
    return None


def build_output_axis_provenance(ordered_nodes):
    provenance = {}
    for node in ordered_nodes:
        for edge in node.inputs:
            key = (edge.src_node, edge.src_id)
            if key in provenance:
                continue
            if not edge.src_node.is_placeholder():
                continue
            src_ndim = len(edge.src_node.get_shape(edge.src_id))
            provenance[key] = [
                {
                    get_placeholder_axis_token(
                        edge.src_node, edge.src_id, dim_id
                    )
                }
                for dim_id in range(src_ndim)
            ]

        if len(node.output_buffers) == 0:
            continue

        output_id = 0
        out_shape = node.get_shape(output_id)
        out_tokens = [set() for _ in out_shape]

        target_block = (
            node.reduction_block
            if node.reduction_block is not None
            else node.schedule_stages[0]
        )
        block_info = node.block_analyzer.get_block_info(target_block)
        spatial_iters = [it for it in block_info.iters if it.kind == "S"]

        input_buffers = node.block_analyzer.get_input_buffers(target_block)
        output_buffer = node.block_analyzer.get_output_buffers(target_block)[0]
        if spatial_iters:
            out_axis_vars = [it.var for it in spatial_iters]
            out_dim_offset = len(out_shape) - len(out_axis_vars)
            try:
                input_expr_map = node.ana.get_input_exprs(
                    {output_buffer.name: out_axis_vars}
                )
            except Exception:
                input_expr_map = {}

            for axis_id, axis_var in enumerate(out_axis_vars):
                out_dim_id = out_dim_offset + axis_id
                if out_dim_id < 0 or out_dim_id >= len(out_tokens):
                    continue
                axis_tokens = set(out_tokens[out_dim_id])
                for edge in node.inputs:
                    if edge.dst_id >= len(input_buffers):
                        continue
                    input_buffer = input_buffers[edge.dst_id]
                    input_expr = input_expr_map.get(input_buffer.name)
                    if input_expr is None:
                        continue
                    src_shape = edge.src_node.get_shape(edge.src_id)
                    dim_offset = len(src_shape) - len(input_expr)
                    for local_dim, expr in enumerate(input_expr):
                        src_dim = dim_offset + local_dim
                        if src_dim < 0 or src_dim >= len(src_shape):
                            continue
                        if expr_uses_var(expr, axis_var):
                            axis_tokens.update(
                                get_output_axis_tokens(
                                    provenance, edge.src_node, edge.src_id, src_dim
                                )
                            )
                out_tokens[out_dim_id] = axis_tokens

        provenance[(node, output_id)] = out_tokens

        for extra_output_id in range(1, node.num_outputs()):
            if (node, extra_output_id) in provenance:
                continue
            out_shape = node.get_shape(extra_output_id)
            provenance[(node, extra_output_id)] = [
                set() for _ in range(len(out_shape))
            ]

    return provenance


def build_reduction_operand_provenance(ordered_nodes, output_axis_provenance):
    """``{reduction: [{operand index: tokens}, ...]}``, one dict per reduction axis: the
    source dims each operand is walked along by that axis. A contraction walks both of its
    operands along its axis, each along a dim of its own."""
    provenance = {}
    for node in ordered_nodes:
        if node.reduction_block is None or not node.raxis:
            continue

        stmt = match_statement(node, node.reduction_block)
        axis_tokens = [{} for _ in node.raxis]
        if stmt is None:
            provenance[node] = axis_tokens
            continue

        reduction_input_buffers = node.block_analyzer.get_input_buffers(
            node.reduction_block
        )
        for ax_id, raxis in enumerate(node.raxis):
            for edge in node.inputs:
                buffer_name = reduction_input_buffers[edge.dst_id].name
                input_regions = stmt.dependent_region.get(buffer_name, [])
                if not input_regions:
                    continue
                src_shape = edge.src_node.get_shape(edge.src_id)
                for region in input_regions:
                    dim_offset = len(src_shape) - len(region)
                    for local_dim, expr in enumerate(region):
                        src_dim = dim_offset + local_dim
                        if src_dim < 0 or src_dim >= len(src_shape):
                            continue
                        if expr_uses_var(expr, raxis.var):
                            axis_tokens[ax_id].setdefault(edge.dst_id, set()).update(
                                get_output_axis_tokens(
                                    output_axis_provenance,
                                    edge.src_node,
                                    edge.src_id,
                                    src_dim,
                                )
                            )
        provenance[node] = axis_tokens

    return provenance


def build_reduction_axis_provenance(ordered_nodes, output_axis_provenance, operands=None):
    """``{reduction: [tokens, ...]}``, one set per reduction axis: the source dims the axis
    runs over, through any operand (``operands``:
    :func:`build_reduction_operand_provenance` of the same nodes, where the caller has it)."""
    if operands is None:
        operands = build_reduction_operand_provenance(ordered_nodes, output_axis_provenance)
    return {
        node: [set().union(*by_operand.values()) for by_operand in axes]
        for node, axes in operands.items()
    }


@dataclass(frozen=True)
class ReductionGroup:
    """Outputs that accumulate over the same reduction axis.

    ``outputs`` are the nodes that feed an ``OutputNode`` (in the order given),
    ``reductions`` the nearest reduction of each (the one that sums into it), and
    ``axis_tokens`` the source axes those reductions run over (provenance tokens).
    """

    outputs: Tuple[object, ...]
    reductions: Tuple[object, ...]
    axis_tokens: FrozenSet[Tuple[int, int, int]]


def nearest_reductions(node, ordered_nodes) -> List[object]:
    """The reductions reached from ``node`` (itself included) through non-reductions."""
    members = set(ordered_nodes)
    found, seen, stack = [], set(), [node]
    while stack:
        n = stack.pop()
        if n in seen or n not in members:
            continue
        seen.add(n)
        if n.raxis:
            found.append(n)
            continue
        stack.extend(edge.src_node for edge in n.inputs)
    return [n for n in ordered_nodes if n in found]


def find_orthogonal_reduction_groups(
    ordered_nodes,
    output_nodes,
    output_axis_provenance,
    reduction_axis_provenance,
) -> List[ReductionGroup]:
    """The outputs partitioned into reduction groups over orthogonal axes, or ``[]``.

    Each output sums over the axes of its nearest reductions; outputs whose axes
    overlap form one group. Two groups are orthogonal when each sums over an axis the
    other keeps as an output axis (attention backward: dK, dV sum over SQ and keep
    SKV; dQ sums over SKV and keeps SQ). One CTA can then hold only one group's output
    tile still while it loops over the other axis.

    Returns ``[]`` (the feature is inactive) unless there are at least two groups, every
    output has a reduction with known axes, and every pair of groups is orthogonal.
    """
    if len(output_nodes) < 2:
        return []

    def red_tokens(node):
        tokens = set()
        for axis_tokens in reduction_axis_provenance.get(node, []):
            tokens |= axis_tokens
        return tokens

    def out_tokens(node):
        tokens = set()
        for axis_tokens in output_axis_provenance.get((node, 0), []):
            tokens |= axis_tokens
        return tokens

    per_output = []
    for out in output_nodes:
        reductions = nearest_reductions(out, ordered_nodes)
        tokens = set()
        for r in reductions:
            tokens |= red_tokens(r)
        if not reductions or not tokens:
            return []
        per_output.append((out, reductions, tokens))

    # outputs whose reduction axes overlap accumulate over the same loop
    parent = list(range(len(per_output)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(per_output)):
        for j in range(i + 1, len(per_output)):
            if per_output[i][2] & per_output[j][2]:
                parent[find(j)] = find(i)

    members: Dict[int, List[int]] = {}
    for i in range(len(per_output)):
        members.setdefault(find(i), []).append(i)
    if len(members) < 2:
        return []

    groups = []
    for idx in members.values():
        reductions = []
        for i in idx:
            reductions += [r for r in per_output[i][1] if r not in reductions]
        groups.append(
            ReductionGroup(
                outputs=tuple(per_output[i][0] for i in idx),
                reductions=tuple(reductions),
                axis_tokens=frozenset().union(*(per_output[i][2] for i in idx)),
            )
        )

    kept = [frozenset().union(*(out_tokens(o) for o in g.outputs)) for g in groups]
    for a in range(len(groups)):
        for b in range(a + 1, len(groups)):
            if not (groups[a].axis_tokens & kept[b] and groups[b].axis_tokens & kept[a]):
                return []
    return groups


def is_mla_value_gemm(node) -> bool:
    """The value gemm ``exp(...) @ kv`` of MLA decode, whose kv also feeds the score gemm.

    ``annotate_mla_accumulation_layout_conflict`` stages its softmax operand through shared.
    """
    if not isinstance(node, Matmul) or len(node.inputs) != 2:
        return False
    lhs_node = node.inputs[0].src_node
    rhs_node = node.inputs[1].src_node
    if not isinstance(lhs_node, Exp) or not isinstance(rhs_node, PlaceHolderNode):
        return False
    if not any(isinstance(edge.dst_node, ReduceSum) for edge in lhs_node.outputs):
        return False
    worklist = [edge.src_node for edge in lhs_node.inputs]
    visited = set()
    while worklist:
        cur_node = worklist.pop()
        cur_node_id = id(cur_node)
        if cur_node_id in visited:
            continue
        visited.add(cur_node_id)
        if isinstance(cur_node, Matmul) and len(cur_node.inputs) == 2:
            if cur_node.transpose_B and cur_node.inputs[1].src_node is rhs_node:
                return True
        worklist.extend(edge.src_node for edge in getattr(cur_node, "inputs", []))
    return False
