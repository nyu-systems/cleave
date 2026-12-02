"""Conflicts of a tiling, read off its tile maps.

The policy gives every node of a candidate one tile per grid block and one per loop
iteration, from the outputs back: each reader asks its operands for the tile it needs
(``DefaultPolicy._compute_memory_traffic``). Readers can disagree. Two of them asking one
value for different per-iteration tiles along a dim, where the bigger ask is the whole block
and the smaller ones are slices of it, is an iteration of a loop in which one reader needs
the dim whole and the others walk it:

    scores  [1, 64, 1024]   asked whole by the row max, 128 keys an iteration by ``S - m``

That is all a conflict is. No op is named: the tiles are compared, whatever asks for them.

What can be done about one is read off the same disagreement. The reader that needs the dim
whole is, or feeds, a reduction over that dim that the steps algorithm holds at its full
extent (``DefaultPolicy._full_extent_reduction_axis_ids``); the readers that walk it feed
reductions that step it in an operand computed from that value (:func:`loops_under`). The
repair restricts the bigger tile to the loop's step and makes the loop carry the value
(``schedule.repair``); which update each state of that loop then needs is the second
pass's to find (``pipeline.update``).

Two reductions that only share an input are not that: ``a @ b`` held whole inside the loop
of ``(a @ b) @ b`` is asked for all of ``b`` where the loop asks for a slice of it, but what
the loop walks of the product is another dim, and every slice it reads is finished.

A disagreement of any other shape is not repaired here: over an input it is two reads of
global memory (``_reads_placeholder_unevenly`` judges the grid-level form), over a computed
value the tiling has no kernel (:func:`unresolved`).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ir.graph_utils import get_op_ancestors


@dataclass(frozen=True)
class TileConflict:
    """One conflict of a candidate's tile maps, and what it takes to repair it."""

    value: str  # the value whose readers ask for different tiles
    dim: int  # the dim of it they disagree on
    full: str  # the reduction that holds that dim at its full extent (the bigger tile)
    axis: str  # its reduction axis
    extent: int  # what it asks for: the whole dim
    step: int  # what the loop asks for per iteration (0: the loops under it are out of step)
    loops: tuple  # names of the reductions that step the dim under ``full``, in graph order


def _ints(shape) -> tuple:
    return tuple(int(x) for x in shape)


def record(asks: dict, reader, operand, block, iteration) -> None:
    """Note what ``reader`` asks of ``operand``: its block tile and its iteration tile."""
    asks.setdefault(operand, []).append((reader, _ints(block), _ints(iteration)))


def disagreements(asks: dict):
    """``(value, dim, whole extent, [(reader, step), ...])`` for every value and dim on
    which one reader asks for the whole block and others for a slice of it per iteration."""
    for value, readers in asks.items():
        if len(readers) < 2:
            continue
        rank = len(readers[0][2])
        if any(len(block) != rank or len(it) != rank for _, block, it in readers):
            continue  # asked in another rank (a view in between): not comparable here
        for dim in range(rank):
            steps = {it[dim] for _, _, it in readers}
            if len(steps) < 2:
                continue
            big = max(steps)
            if any(it[dim] == big and it[dim] != block[dim] for _, block, it in readers):
                continue  # the bigger reader walks the dim too: two loops out of step
            small = [(r, it[dim]) for r, block, it in readers if it[dim] < big]
            if any(it[dim] >= block[dim] for _, block, it in readers if it[dim] < big):
                continue  # a smaller block tile, not a slice per iteration
            yield value, dim, big, small


def _steps_of(node, rstep_map) -> dict:
    return {ax.var.name: int(rstep_map[node][ax.var.name]) for ax in node.raxis}


def _walks(policy, full, axis_id: int, node, desc_ax: int) -> bool:
    """Whether ``node`` walks, along its axis ``desc_ax``, a dim ``full`` reduces along
    ``axis_id`` in an operand that is computed from ``full``: that operand still varies
    along the dim ``full`` took whole, so a slice of it needs ``full`` finished."""
    held = policy.reduction_axis_provenance[full][axis_id]
    by_operand = policy.reduction_operand_provenance[node][desc_ax]
    for edge in node.inputs:
        src = edge.src_node
        if not held & by_operand.get(edge.dst_id, set()):
            continue
        if src is full or full in get_op_ancestors(src):
            return True
    return False


def loops_under(policy, full, axis_id: int, rstep_map) -> list:
    """``[(reduction, step)]``: the reductions that step, below its extent, a dim ``full``
    reduces along its axis ``axis_id``, in an operand computed from ``full`` (graph order)."""
    found = []
    for node in policy.ordered_nodes:
        pairs = policy.reduction_axis_overlap_pairs.get((full, node))
        if not pairs:
            continue
        steps = _steps_of(node, rstep_map)
        for anc_ax, desc_ax in sorted(pairs):
            axis = node.raxis[desc_ax]
            if (anc_ax == axis_id and steps[axis.var.name] < int(axis.dom.extent)
                    and _walks(policy, full, axis_id, node, desc_ax)):
                found.append((node, steps[axis.var.name]))
                break
    return found


def find(policy, asks: dict, rstep_map) -> list:
    """The conflicts of a candidate: per reduction held whole against a loop that walks its
    dim, one :class:`TileConflict`. ``asks`` is what every reader asked of every value
    (:func:`record`) under ``rstep_map``, the steps of the kernel the candidate generates."""
    found = {}
    for value, dim, _, _ in disagreements(asks):
        tokens = policy.output_axis_provenance.get((value, 0))
        if tokens is None or dim >= len(tokens) or not tokens[dim]:
            continue
        for full in policy.ordered_nodes:
            for axis_id in sorted(policy._full_extent_reduction_axis_ids.get(full, ())):
                if full.name in found:
                    continue
                if not policy.reduction_axis_provenance[full][axis_id] & tokens[dim]:
                    continue
                axis = full.raxis[axis_id]
                extent = int(axis.dom.extent)
                if int(rstep_map[full][axis.var.name]) < extent:
                    continue  # it already steps with the loop
                loops = loops_under(policy, full, axis_id, rstep_map)
                if not loops:
                    continue
                steps = {s for _, s in loops}
                found[full.name] = TileConflict(
                    value.name, dim, full.name, axis.var.name, extent,
                    steps.pop() if len(steps) == 1 else 0,
                    tuple(node.name for node, _ in loops))
    order = {n.name: i for i, n in enumerate(policy.ordered_nodes)}
    return sorted(found.values(), key=lambda c: order[c.full])


def unresolved(asks: dict) -> str:
    """Why the tile maps still disagree on a computed value, or "": such a value exists once
    per iteration, as that iteration's slice, and cannot also be read whole."""
    for value, dim, big, small in disagreements(asks):
        if value.is_placeholder():
            continue
        reader, step = small[0]
        return (f"{value.name} is needed whole ({big} along its dim {dim}) and {step} per "
                f"iteration by {reader.name}")
    return ""
