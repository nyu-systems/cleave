"""The repair of a tiling whose tile maps had a conflict, on the scheduled graph.

A tiling can step a reduction under a value that needs the whole dim: a reduction over that
dim whose finished value the loop reads (the row max of ``exp(x - max(x)) / sum(...)``, the
sum of ``exp(x - sum(x))``). Its tile maps disagree (``schedule.conflicts``), and the
policy restricts the bigger tile to the loop's step: the loop walks the value's dim too.
What it then holds per iteration is the value over the tiles so far, and everything the
loop accumulated was computed from an older one. The second pass says how each of them
becomes the next (``cleave.pipeline.update``): the candidate carries a ``Repair``
(``cleave.ir.update_rule``) per conflict, and ``apply_tiling`` writes it on the conflict's
reduction of the graph it schedules.

:func:`assemble`, called at the tail of ``apply_tiling`` on the loop it always built, makes
that reduction state of the loop (starting at its class's ``carry_init``) and gives each
reduction under it its update through the loop-carried mechanism (``GraphNode.carry``,
``Graph.lag_nodes``, ``Graph.accum_scale``). Nothing is scheduled again. A tiling the loop
cannot carry it in is dropped (``RepairRefused``).

A tiling without a conflict has no repair, and nothing here runs for it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..core.errors import ScheduleRejected
from ..ir.graph import AccumEdge, ComputeOpNode, Graph, Iterator
from ..ir.graph_utils import edit_graph, graph_tiers, tmap_by_name
from ..ir.ops import Copy, Exp, Matmul, wire_input
from ..ir.rolling import STAT_DTYPE, build_expression, check_expression
from ..ir.update_rule import conflict_key

__all__ = ["FOREIGN_REPAIR", "RepairRefused", "Site", "assemble", "carry_early", "sites"]

# A repair is used only on the graph it was found for (``update_rule.conflict_key``).
FOREIGN_REPAIR = "its repair was found for another graph"


class RepairRefused(ScheduleRejected):
    """This tiling cannot carry the full-extent value; the candidate is dropped."""


def _foreign(record, flat_graph, full: str) -> bool:
    """Whether ``record`` was found for another graph than ``flat_graph``."""
    return flat_graph is None or record.full != full or record.key != conflict_key(
        flat_graph, full, tuple(record.loops))


# ------------------------------------------------------------------------------ assembly
#
# Everything below edits a finished tiled graph: the max and the shifted scores already
# exist in the flat graph, so only the carried state and the repair are added.


def _stored_tile(tier, edge) -> Iterator:
    """The tile of the value ``edge`` reads, in the tier that stores it: an accumulator's
    buffer is the one its loop's own tier allocates."""
    if isinstance(edge, AccumEdge):
        return tmap_by_name(edge.src_node.graph)[edge.accum_node.name]
    return tmap_by_name(tier)[edge.src_node.name]


def _is(node, nodes) -> bool:
    return any(node is n for n in nodes)


def _squeezed(tile) -> list:
    return [int(t) for t in tile if int(t) != 1]


def _descends(node, ancestor, tier) -> bool:
    """Whether ``node`` is computed from ``ancestor`` inside ``tier``."""
    stack, seen = [node], set()
    while stack:
        n = stack.pop()
        if n is ancestor:
            return True
        if id(n) in seen:
            continue
        seen.add(id(n))
        stack.extend(e.src_node for e in n.inputs if _is(e.src_node, tier.nodes))
    return False


def _weighted_slices(tier, exp, accs) -> list:
    """The slices the loop of ``tier`` loads that are multiplied into the softmax's output:
    placeholders the loop cuts per iteration from which a rescaled accumulator of ``accs``
    is computed without passing through ``exp``, read by something other than a matmul.

    A pipelined loop keeps the slices of several iterations in one buffer and loads the
    next ones while the body runs; the body says when it is done with a slice, and the
    slot is loaded again. A matmul reads its slice in place, before that. Any other op
    first copies the slice into registers, and what tells the loader that the slot is
    free is not something the device compiler treats as touching memory: it may read the
    slot later, where the values are used. Here they are used last by the sums over the
    softmax axis, one cross-thread reduction per element, behind the running max and the
    rescale. Measured on a split combine (8 partials, 64 value columns a thread, slots
    reused after 3 iterations): columns 24 and up of every row came from a later
    iteration's partials, a different count of them on every launch.

    A plain loop loads one slice, waits for it and uses it; nothing is loaded behind its
    back. The slices of the scores (which pass through the exp) and of a value matmul are
    not in this list: every attention kernel keeps its pipeline.
    """
    tmaps = tmap_by_name(tier)
    found, stack, seen = [], list(accs), set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        for edge in node.inputs:
            src = edge.src_node
            if src is exp or not _is(src, tier.nodes):
                continue
            if not src.is_placeholder():
                stack.append(src)
                continue
            it = tmaps[src.name]
            cut = any(int(whole) != int(part) for whole, part in zip(it.shape, it.tile_size))
            if cut and type(node) is not Matmul and not _is(src, found):
                found.append(src)
    return found


def _reason_key(error) -> str:
    """A refusal's first line with bare numbers folded, so one reason counts once whatever
    the tile sizes were. Digits that belong to a name (``exp_5``) are kept."""
    line = (str(error).splitlines() or [""])[0]
    return re.sub(r"(?<![\w.\-])\d+(?![\w.])", "N", line)[:200]


@dataclass(frozen=True)
class Site:
    """Where a full-extent value ended up looped, and what it was given."""

    full: str
    tier: str
    axis: int  # the looped dim in the stored tile of the max's operand
    extent: int  # of that dim in the flat graph
    block: int  # ... held by one grid block
    step: int  # ... held by one iteration
    repaired: tuple  # names of the accumulators that got a repair


def _refused(node, text) -> RepairRefused:
    return RepairRefused(f"{node.name}: {text}")


def _other_lead(flat_graph, full, acc):
    """Why the leading dims of ``acc`` are not the dims of ``full``, or None.

    The repair multiplies ``acc`` by a factor tiled like ``full`` (``Rescale(lead)``):
    element ``[i, ..., j]`` of the accumulator by element ``[i, ...]`` of the factor. That
    is right only where the leading dims of the accumulator ARE the dims of ``full``, which
    their tile extents cannot tell when two of them are equal (``(v @ e) / sum(e, 0)``
    leads with the rows of ``v``; its max is indexed by its columns). It is read off the
    output-axis provenance of the flat graph (which input dims each output dim is), as the
    policy reads it: dim ``k`` of ``acc`` must come from where dim ``k`` of ``full`` comes
    from, and no other dim of ``acc`` may. Where one input dim is both (``(x^T @ e) /
    sum(e, 0)``: the rows of the accumulator and the columns it sums under the max are the
    columns of ``x``), provenance cannot say which dim the factor belongs to, and it is
    the trailing one.

    A dim with no provenance on either side is left to the tile check before this one: a
    unit dim comes from nowhere (one head, MLA decode's batch of one), and so does a dim
    the analysis does not follow through a view (the heads of a split partial)."""
    if flat_graph is None:
        return None  # a repair is used only on the graph it was found for
    from .tiling import _scheduled_axes

    tokens = {(n.name, out): t for (n, out), t in _scheduled_axes(flat_graph).out_tokens.items()}
    rows, lead = tokens.get((full.name, 0)), tokens.get((acc.name, 0))
    if rows is None or lead is None:
        return f"its dim 0 is not dim 0 of {full.name}"
    for k, dim in enumerate(rows):
        if k >= len(lead) or bool(dim) != bool(lead[k]) or (dim and not dim & lead[k]):
            return f"its dim {k} is not dim {k} of {full.name}"
        also = next((j for j, other in enumerate(lead) if j != k and dim & other), None)
        if also is not None:
            return f"dim {k} of {full.name} is also its dim {also}"
    return None


def _locate(tier, owner, full, record, flat_graph=None):
    """Classify one full-extent node with a repair from the tier that was built (read-only).

    ``None``: its dim is whole in the tile it is computed from (the main tier, or a loop
    that steps another dim): the flat graph's own max is right as it stands. A ``Site``:
    the tier's loop steps its dim. Anything a tiling can be refused for is decided here,
    before a node is touched. ``flat_graph`` is the graph the tiling is of.
    """
    if owner is None:
        return None
    where = owner.name
    if not hasattr(full, "position_in"):
        raise _refused(full, "the loop carries the value of a reduction of one operand")
    edge = full.inputs[0]
    operand = _stored_tile(tier, edge)
    # The tile is over the dims of the value the max reads in this tier. That is not the
    # max's own operand where it read an input through a split view (``apply_tiling``
    # takes the views out: the logits of a split partial), so the reduced dim is mapped
    # onto it (``ReduceSum.position_in``), and its extent is the max's own.
    axis = full.position_in(operand)
    if axis is None:
        raise _refused(full, f"the dim it reduces is not in the tile "
                             f"{tuple(operand.tile_size)} of its operand")
    extent = int(full.dims[full.flat_axis])
    block, step = int(operand.shape[axis]), int(operand.tile_size[axis])
    if step == block:
        return None
    if block < extent:
        raise _refused(full, f"the dim it reduces is spread over grid blocks ({block} of "
                             f"{extent} per block); a value cannot be carried across blocks")
    if step == 1:
        raise _refused(full, "one element of the reduced dim per iteration; the tile "
                             "would lose that axis")
    if not isinstance(tier.extent, int) or tier.extent * step != block:
        raise _refused(full, f"{where} iterates {tier.extent} times but the reduced dim is "
                             f"stepped {step} of {block}")
    if full.out_dtype != STAT_DTYPE:
        raise _refused(full, f"it is {full.out_dtype}; a carried value starts at a "
                             f"{STAT_DTYPE} number")
    tmaps = tmap_by_name(tier)
    rows = _squeezed(tmaps[full.name].tile_size)
    if not rows:
        raise _refused(full, f"its tile {tuple(tmaps[full.name].tile_size)} holds a single row")
    rules = record.factors()
    under = [n for n in tier.accum_nodes if n is not full and _descends(n, full, tier)]
    missing = sorted(set(rules) - {n.name for n in under})
    if missing:
        raise _refused(full, f"{missing} read(s) it but not as accumulator(s) of the loop "
                             f"{where} that steps its dim")
    for acc in under:
        if acc.name not in rules:
            raise _refused(full, f"accumulator {acc.name} of {where} is computed from it but "
                                 "has no update rule")
        if getattr(acc, "accum_init", None) is not None:
            raise _refused(full, f"accumulator {acc.name} starts at {acc.accum_init}; a "
                                 "repaired accumulator must start at zero")
        if any(a is acc for a in tier.accum_scale):
            raise _refused(full, f"accumulator {acc.name} is already repaired; one repair "
                                 "per accumulator")
        acc_tile = tuple(int(t) for t in tmaps[acc.name].tile_size)
        if _squeezed(acc_tile)[: len(rows)] != rows:
            raise _refused(full, f"accumulator {acc.name} tile {acc_tile} does not lead with "
                                 f"the row tile {tuple(rows)}")
        other = _other_lead(flat_graph, full, acc)
        if other is not None:
            raise _refused(full, f"accumulator {acc.name} tile {acc_tile} does not lead with "
                                 f"the row tile {tuple(rows)}: {other}")
        if len(_squeezed(acc_tile)) != len(acc_tile):
            raise _refused(full, f"accumulator {acc.name} has a unit extent in its tile "
                                 f"{acc_tile}")
    for node in tier.nodes:  # nothing computed from the per-iteration max leaves the loop
        if isinstance(node, ComputeOpNode) and not _is(node, tier.accum_nodes) \
                and _descends(node, full, tier):
            outside = [e.dst_node.name for e in node.outputs if not _is(e.dst_node, tier.nodes)]
            if outside:
                raise _refused(full, f"{node.name}, computed from it per iteration, is read "
                                     f"by {outside} outside {where}")
    for factor in rules.values():  # every repair has tile ops
        if factor is None:
            continue
        try:
            check_expression(factor, stem=full.name)
        except ValueError as e:
            raise RepairRefused(str(e)) from e
    return Site(full.name, where, axis, extent, block, step, tuple(n.name for n in under))


def _exp_class(full, tier):
    """The exp between the max and what it feeds, or None: the repair uses the same base
    as the values it repairs."""
    stack, seen = [full], set()
    while stack:
        n = stack.pop()
        for e in n.outputs:
            d = e.dst_node
            if id(d) in seen or not _is(d, tier.nodes):
                continue
            seen.add(id(d))
            if isinstance(d, Exp):
                return d
            stack.append(d)
    return None


def carry_early(main, rstep_map) -> None:
    """Register every full-extent value with a repair that its loop steps as carried state of
    that loop, while ``apply_tiling`` is still building (before the main node list is
    walked from the outputs): a value that is also read OUTSIDE the loop -- the max a split
    partial returns next to its sums -- has to leave the loop as an accumulator, like any
    other value that does. Appended after the loop's own accumulators; ``assemble`` adds
    the lag copy and the repairs at the tail."""
    for tier, owner in graph_tiers(main):
        if owner is None:
            continue
        for node in list(tier.nodes):
            if getattr(node, "repair", None) is None or node not in rstep_map:
                continue
            steps = list(rstep_map[node].values())
            if steps and int(steps[0]) < int(node.raxis[0].dom.extent):
                owner.carry(node)


def _carry(tier, owner, full, record, site, taken):
    """Make ``full`` carried state of its loop and repair what was accumulated under it.
    Only called inside ``edit_graph``."""
    rows = tuple(int(s) for s in full.get_shape())
    nb = full.n_batch_dims
    it = tmap_by_name(tier)[full.name]
    exp = _exp_class(full, tier)
    lag = Copy(rows, name=f"{full.name}_prev", dtype=STAT_DTYPE, out_dtype=STAT_DTYPE,
               n_batch_dims=nb)
    wire_input(full, lag, 0)
    made = {}
    factors = {
        name: build_expression(expr, {"m": lag, "m'": full}, made, stem=full.name, rows=rows,
                               n_batch_dims=nb, exp_cls=Exp if exp is None else type(exp))
        for name, expr in record.factors().items() if expr is not None
    }
    new_nodes = [lag] + list(made.values())
    clash = sorted({n.name for n in new_nodes} & taken)
    assert not clash, f"{full.name}: node name(s) {clash} are already taken in this graph"
    taken.update(n.name for n in new_nodes)
    for n in new_nodes:
        tier.tmap[n] = Iterator(it.offset, it.shape, it.tile_size, it.axes)
    tier.nodes.extend(new_nodes)
    # Where the carried value starts (this instance only; the class default stays the
    # identity of the reducer).
    full.accum_init = type(full).carry_init
    owner.carry(full)  # appended after the loop's own accumulators
    tier.lag_nodes.append(lag)
    accs = [acc for acc in tier.accum_nodes if acc.name in site.repaired]
    for acc in accs:
        if acc.name in factors:
            tier.accum_scale[acc] = factors[acc.name]
    if exp is not None and _weighted_slices(tier, exp, accs):
        tier.loop_kind = "serial"
    full.repair, full.site = None, site  # repaired on this (tiled) copy


def _to_repair(graph) -> list:
    """The nodes of a tiled graph that carry a repair: ``(tier, owner, node)``."""
    return [
        (tier, owner, n)
        for tier, owner in graph_tiers(graph)
        for n in tier.nodes
        if getattr(n, "repair", None) is not None
    ]


def sites(tiled) -> list:
    """The ``Site`` of every full-extent value of a tiled graph that :func:`assemble`
    made carried state of its loop."""
    return [n.site for tier, _ in graph_tiers(tiled) for n in tier.nodes
            if getattr(n, "site", None) is not None]


def assemble(tiled: Graph, flat_graph=None) -> Graph:
    """Apply every repair of a tiled graph, in place.

    ``flat_graph`` is the graph the tiling is of. A repair is used only where it was found
    for that graph (checked before anything is edited). ``RepairRefused`` if this tiling
    cannot carry a value; nothing has been edited then.
    """
    plan, claimed = [], set()
    for tier, owner, full in _to_repair(tiled):
        record = full.repair
        site = _locate(tier, owner, full, record, flat_graph)
        if site is None:
            if any(full is n for n in tier.accum_nodes):
                # ``carry_early`` registered it from its step, but the loop does not step
                # its dim (the tile holds that dim whole): carried, it would fold slices of
                # other values across the iterations.
                raise _refused(full, f"the loop of {owner.name} carries it but does not step "
                                     "the dim it reduces")
            continue
        if _foreign(record, flat_graph, full.name):
            raise _refused(full, FOREIGN_REPAIR)
        # One factor per accumulator (``Graph.accum_scale``): a sum that two carried values
        # repair (``sum(pa * pb)`` under the maxes of two softmaxes) would keep the factor
        # of the last one only. ``_locate`` reads the tier as it is, before either is added.
        for name in site.repaired:
            if (id(tier), name) in claimed:
                raise _refused(full, f"accumulator {name} is already repaired; one repair "
                                     "per accumulator")
            claimed.add((id(tier), name))
        plan.append((tier, owner, full, site))
    if not plan:
        return tiled
    taken = {n.name for tier, _ in graph_tiers(tiled) for n in tier.nodes}
    with edit_graph(tiled):
        for tier, owner, full, site in plan:
            _carry(tier, owner, full, full.repair, site, taken)
    return tiled


def reason_key(error) -> str:
    """A refusal's first line with bare numbers folded, so one reason counts once whatever
    the tile sizes were. Digits that belong to a name (``exp_5``) are kept."""
    return _reason_key(error)
