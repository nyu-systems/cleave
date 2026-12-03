"""Softmax programs written with their max, and the repairs the tiling tests use (CPU).

The flat graph keeps the stable softmax as it is written, ``exp(x - max(x)) / sum(...)``:
the max is an ordinary reduction. The programs here write it out (``cl.max``, ``cl.exp``,
``cl.sum``; ``cl.softmax`` records the same), and they are lowered as identity graphs.

A tiling that steps a reduction under the max has tile maps that disagree: a conflict
(``schedule.conflicts``), which ``pipeline.plans`` repairs with the updates the second pass
finds. The tests of the scheduler and of the repair do not run that search:
:func:`repaired_ir` lists the conflicts of the tiling the search starts from
(:func:`conflicts_of`), CHECKS them against what the test expects, and notes on the graph
what each gets (``ir.hand``): a repair written by hand (:func:`hand_repair`: the update the
engine finds for every program here, ``acc * exp(m - m') + tile``, and the max by its own
op), or the engine's own reason for none. :func:`candidates` searches the tilings with
those. The repair is then held to what it was given; whether that is right is the engine's
business (``tests/update``).
"""

from __future__ import annotations

import cleave.lang as cl
from cleave.frontend import trace
from cleave.ir.ops import Exp, ReduceMax
from cleave.ir.update_rule import Conflict, Repair, conflict_key, rescaled
from cleave.pipeline.plans import _lower_structure
from cleave.pipeline.superopt import GraphSet

FACTOR = ("exp", ("sub", "m", "m'"))  # acc *= exp(m - m'), then the accumulator's own macro
# the engine's refusal of a conflict that no update of the accumulator form reproduces on
# its prefixes (``pipeline.update.texts.NO_RULE``)
NO_RULE = "no update of"


def stable_exp(x, dim: int = -1):
    """``exp(x - max(x, dim))``: what ``cl.softmax`` records."""
    return cl.exp(x - cl.max(x, dim, keepdim=True))


# ------------------------------------------------------------------------------- programs


def flash_attention(q: cl.Tensor["H", "SQ", "D"], k: cl.Tensor["H", "SKV", "D"],
                    v: cl.Tensor["H", "SKV", "D"]):
    """Flash form: the row sum and the value matmul are siblings, the division comes last."""
    e = stable_exp((q @ k.mT) / q.shape[-1] ** 0.5)
    return (e @ v) / cl.sum(e, -1, keepdim=True)


def traced_attention(q: cl.Tensor["H", "SQ", "D"], k: cl.Tensor["H", "SKV", "D"],
                     v: cl.Tensor["H", "SKV", "D"]):
    """Traced order: normalize, then the value matmul, which reads the finished row sum."""
    e = stable_exp((q @ k.mT) / q.shape[-1] ** 0.5)
    return (e / cl.sum(e, -1, keepdim=True)) @ v


def unscaled_attention(q: cl.Tensor["H", "SQ", "D"], k: cl.Tensor["H", "SKV", "D"],
                       v: cl.Tensor["H", "SKV", "D"]):
    """Traced order without the 1/sqrt(d): the max and the exp read the QK^T matmul itself."""
    e = stable_exp(q @ k.mT)
    return (e / cl.sum(e, -1, keepdim=True)) @ v


def flash_and_its_max(q: cl.Tensor["H", "SQ", "D"], k: cl.Tensor["H", "SKV", "D"],
                      v: cl.Tensor["H", "SKV", "D"]):
    """The flash form that also returns its row max (what a split partial hands on)."""
    s = (q @ k.mT) / q.shape[-1] ** 0.5
    m = cl.max(s, -1, keepdim=True)
    e = cl.exp(s - m)
    return (e @ v) / cl.sum(e, -1, keepdim=True), m


def softmax_rows(x: cl.Tensor["R", "C"]):
    """A softmax that is returned itself."""
    e = stable_exp(x)
    return e / cl.sum(e, -1, keepdim=True)


def softmax_mid(x: cl.Tensor["H", "C", "R"]):
    """Softmax over the middle axis of a batched input."""
    e = stable_exp(x, 1)
    return e / cl.sum(e, 1, keepdim=True)


def flash_rows(x: cl.Tensor["R", "C"], v: cl.Tensor["C", "D"]):
    """Flash form whose logits are an input: the max and the subtraction read storage."""
    e = stable_exp(x)
    return (e @ v) / cl.sum(e, -1, keepdim=True)


def softmax_over_queries(q: cl.Tensor["H", "SQ", "D"], k: cl.Tensor["H", "SKV", "D"],
                         v: cl.Tensor["H", "SKV", "D"]):
    """Attention normalized over the queries (``dim=-2``): every key's column sums to 1."""
    e = stable_exp((q @ k.mT) / q.shape[-1] ** 0.5, -2)
    return (e / cl.sum(e, -2, keepdim=True)) @ v


def column_average(x: cl.Tensor["H", "K", "N"], y: cl.Tensor["H", "K", "N"]):
    """``sum_k(softmax_k(x) * y)``: the softmax axis is the FIRST non-batch axis; both sums
    reduce it, so their accumulators lead with the remaining axis ``N``."""
    e = stable_exp(x, 1)
    return cl.sum(e * y, 1, keepdim=True) / cl.sum(e, 1, keepdim=True)


def column_average_2d(x: cl.Tensor["K", "N"], y: cl.Tensor["K", "N"]):
    """:func:`column_average` without the batch dim."""
    e = stable_exp(x, 0)
    return cl.sum(e * y, 0, keepdim=True) / cl.sum(e, 0, keepdim=True)


def two_softmaxes(a: cl.Tensor["R", "C"], b: cl.Tensor["R", "C"]):
    """``sum(pa * pb) / (sum(pa) * sum(pb))``: one sum is computed from both maxes."""
    pa, pb = stable_exp(a), stable_exp(b)
    s = cl.sum(pa * pb, -1, keepdim=True)
    return s / (cl.sum(pa, -1, keepdim=True) * cl.sum(pb, -1, keepdim=True))


def max_normalized(x: cl.Tensor["R", "C"], v: cl.Tensor["C", "D"]):
    """``(e @ v) / max(e)``: a max of the shifted exp loops under the max of the logits."""
    e = stable_exp(x)
    return (e @ v) / cl.max(e, -1, keepdim=True)


def column_weighted(v: cl.Tensor["M", "K"], x: cl.Tensor["K", "N"]):
    """``(v @ e) / sum(e, 0)``: the max is indexed by the accumulator's TRAILING axis."""
    e = stable_exp(x, 0)
    return (v @ e) / cl.sum(e, 0, keepdim=True)


def self_weighted(x: cl.Tensor["K", "N"]):
    """``(x^T @ e) / sum(e, 0)``: :func:`column_weighted` with ``v = x^T``. One input dim,
    the columns of ``x``, is both the accumulator's rows and the max's: the factor still
    belongs to the accumulator's TRAILING axis."""
    e = stable_exp(x, 0)
    return (x.mT @ e) / cl.sum(e, 0, keepdim=True)


def sum_next_to_exp(x: cl.Tensor["R", "C"]):
    """``sum(e + l) / l``: the exp is added to its own finished row sum."""
    e = stable_exp(x)
    l = cl.sum(e, -1, keepdim=True)
    return cl.sum(e + l, -1, keepdim=True) / l


# ----------------------------------------------------------------------------- lowering


def lowered(fn, shapes, dtype=cl.f16):
    """The identity (un-searched) graph of ``fn``, lowered to IR without the derivation
    ``plans.lower`` adds (no record, no refusal list)."""
    (graph,) = list(GraphSet.identity(trace(fn, shapes, dtype)))
    (ir,) = _lower_structure(graph, graph.structure)
    return ir


def exps(ir) -> list:
    return [n for n in ir.nodes if type(n) is Exp]


def maxes(ir) -> list:
    return [n for n in ir.nodes if type(n) is ReduceMax]


def conflicts_of(ir) -> list:
    """The conflicts of ``ir`` (``ir.update_rule.Conflict``, graph order) as the tile maps
    of the tiling its search starts from show them (``schedule.search.probe_conflicts``):
    every reduction at its smallest step, the ones a later reduction over their dim is
    computed from at their full extent."""
    from cleave.schedule.search import probe_conflicts

    return [Conflict(c.full, tuple(c.loops)) for c in probe_conflicts(ir)]


def hand_repair(ir, conflict, factor=FACTOR) -> Repair:
    """The repair of ``conflict`` written by hand, keyed by ``ir`` itself: the full-extent
    value folds its tile in by its own op, every loop under it is rescaled by ``factor``
    and then adds its tile."""
    full = next(n for n in ir.nodes if n.name == conflict.full)
    updates = ((conflict.full, (type(full).combine, "a", "r")),) + tuple(
        (name, rescaled(factor)) for name in conflict.loops)
    return Repair(conflict.full, tuple(conflict.loops), updates,
                  conflict_key(ir, conflict.full, tuple(conflict.loops)))


def engine_refusal(fn, shapes, ir, conflict, dtype=cl.f16) -> str:
    """What the engine says of a conflict of ``fn``'s identity graph (lowered to ``ir``):
    its refusal, or ``""`` where it finds a repair."""
    from cleave.pipeline.update import engine
    from cleave.pipeline.update.instantiate import Recipe

    (graph,) = list(GraphSet.identity(trace(fn, shapes, dtype)))
    d = engine.run(ir, conflict, Recipe.of(graph),
                   key=conflict_key(ir, conflict.full, tuple(conflict.loops)))
    return d.refused


def repaired_ir(fn, shapes, *refused, dtype=cl.f16, factor=FACTOR):
    """Lower ``fn`` and check its conflicts against ``refused``: one entry per conflict in
    graph order, ``None`` for one the test repairs by hand or a phrase of the reason the
    engine gives it no repair (:func:`engine_refusal`). No entry at all: every conflict is
    repaired by hand. ``ir.hand`` then maps each conflict's full-extent node to ``factor``
    or to the engine's reason; :func:`candidates` and :func:`repairer` read it."""
    ir = lowered(fn, shapes, dtype)
    found = conflicts_of(ir)
    refused = refused or (None,) * len(found)
    assert len(refused) == len(found), f"{len(found)} conflicts, {len(refused)} expectations"
    ir.hand = {}
    for conflict, want in zip(found, refused):
        if want is None:
            ir.hand[conflict.full] = factor
        else:
            why = engine_refusal(fn, shapes, ir, conflict, dtype)
            assert want in why, (conflict.full, why, want)
            ir.hand[conflict.full] = f"{conflict.full}: {why}"
    return ir


def repairer(ir, build: bool = True):
    """A ``search_tiling(repair=...)`` callback for ``ir``: every conflict of a candidate
    gets the repair ``ir.hand`` names (:func:`hand_repair` with its factor; a graph without
    ``hand`` repairs every conflict with ``FACTOR``), and the candidate stays iff none of
    them is refused there and -- with ``build`` -- the build schedules it
    (``schedule_kernel``), as ``pipeline.plans`` decides it. ``repair.reasons`` counts the
    rejections by reason."""
    from collections import Counter

    from cleave.core.errors import ScheduleRejected
    from cleave.schedule.repair import reason_key
    from cleave.schedule.tiling import schedule_kernel

    hand = getattr(ir, "hand", None)

    def repair(cand) -> bool:
        if cand.unresolved:
            repair.reasons[reason_key(cand.unresolved)] += 1
            return False
        repairs = {}
        for c in cand.conflicts:
            given = FACTOR if hand is None else hand.get(c.full, FACTOR)
            if isinstance(given, str):
                repair.reasons[given] += 1
                return False
            repairs[c.full] = hand_repair(ir, Conflict(c.full, tuple(c.loops)), given)
        cand.repairs = repairs
        if build:
            try:
                schedule_kernel(cand)
            except ScheduleRejected as e:
                repair.reasons[reason_key(e)] += 1
                return False
        return True

    repair.reasons = Counter()
    return repair


def candidates(ir, topk: int = 100000, **kw) -> list:
    """The tilings of ``ir`` with its conflicts repaired by hand (:func:`repairer`)."""
    from cleave.schedule import search_tiling

    return list(search_tiling(ir, topk=topk, repair=repairer(ir), **kw))


def chained_reference(partial, combine, program, inputs):
    """``(crossing, outputs)``: the torch reference of a split pair on a Program's inputs.
    ``crossing`` are the partial's outputs in boundary order (the tensors that cross the
    cut); the combine reads each by its boundary record, as ``Kernel.__call__`` feeds a
    combine kernel."""
    from cleave.pipeline.plans import bind_inputs
    from cleave.runtime.reference import execute, output_order, placeholder_order

    names = bind_inputs(partial, program)
    assert names is not None, "the partial's placeholders do not bind to the program inputs"
    by_name = dict(zip(names, inputs))
    outs = execute(partial, [by_name[p.name] for p in placeholder_order(partial)])
    crossing = {o.boundary.index: x for o, x in zip(output_order(partial), outs)}
    outputs = execute(combine, [crossing[p.boundary.index] for p in placeholder_order(combine)])
    return [crossing[i] for i in sorted(crossing)], outputs
