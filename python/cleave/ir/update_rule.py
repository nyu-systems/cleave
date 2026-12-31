"""Searched update rules: the plain data the scheduler, the engine and the repair share.

A tiling that loops over a dim can hold a value whose tile is the whole dim -- a reduction
over that dim whose finished value the loop reads (a row max, a row sum). The tile maps of
such a tiling disagree: that is a :class:`Conflict`, the node with the bigger tile and the
reductions that loop under it. Where an update was found for every state of that loop
(``cleave.pipeline.update``), the tiling carries a :class:`Repair`, and the loop is built
with its state explicit (``cleave.schedule.repair``).

Everything here is data, hashing and expression helpers; nothing above ``ir`` is imported.

An *expression* is a nested tuple over leaves: ``"a"`` (a state before the iteration),
``"r"`` (what the tile gives: the state's own op on the tile alone, computed with the new
value of what it reads), and for a state that reads the conflict's bigger node ``"m"`` /
``"m'"`` (that node before / after the iteration); ``(unary, e)``; or ``(op, e1, e2)`` with
``op`` in ``add sub mul div max``. Constants never occur. The bigger node's value is the one
the loop carries: with the constant the flat graph adds to it before anything else reads it
(:class:`Offset`) in it.
"""

from __future__ import annotations

import hashlib
import json
import operator
from dataclasses import dataclass

# ----------------------------------------------------------------------------------- data


@dataclass(frozen=True)
class Conflict:
    """One conflict of a tiling's tile maps: a node whose tile holds a dim whole and the
    reductions that loop over that dim under it.

    It is also the state of the loop: ``full`` and ``loops``. Nothing else is state.
    """

    full: str  # name of the node with the bigger tile (it holds the dim at its full extent)
    loops: tuple  # names of the reductions that loop under it, in graph order


@dataclass(frozen=True)
class Repair:
    """What makes a conflicting tiling a loop: one update per state, found by the search.

    ``updates``: ``((state name, update expression), ...)``, ``full`` first, then ``loops``
    in order. ``full``'s update reads ``a`` and ``r`` only; a loop's may also read ``m`` and
    ``m'``. ``key`` is ``conflict_key`` of the graph the updates were found for; a repair
    is used only on a graph with that key.
    """

    full: str
    loops: tuple
    updates: tuple
    key: str

    def update(self, state: str):
        return dict(self.updates)[state]

    def factors(self) -> dict:
        """``{loop: factor or None}``: the in-place rescale of each loop's update
        (:func:`factor_of`; None for one that only accumulates)."""
        return {name: factor_of(self.update(name)) for name in self.loops}


@dataclass(frozen=True)
class Offset:
    """A constant the flat graph adds to a full-extent value before anything else reads it.

    ``(m / k) + c`` is ``(m + c * k) / k``: where the only reader of a value that adds its
    tiles is a chain of multiplications and divisions by constants that ends in the
    addition of one, a loop carries the value with that constant in it. It starts at the
    constant in the value's own units (:meth:`value`) instead of zero, and the node that
    added it (``adder``) is not in the loop. What the states read is the same, and it is
    never computed from a zero: ``rsqrt(mean(x * x) + eps)`` is finite before the first
    tile.
    """

    adder: str  # name of the node that adds the constant
    const: float  # the constant it adds
    scales: tuple  # (("mul" | "div", constant), ...) between the value and the adder, in order

    def value(self, scalar=float, mul=operator.mul, div=operator.truediv):
        """The constant in the units of the value, in floating point -- or, with
        ``scalar``, ``mul`` and ``div`` of another arithmetic, in that one (the field the
        update search tests in)."""
        out = scalar(self.const)
        for op, k in reversed(self.scales):
            out = div(out, scalar(k)) if op == "mul" else mul(out, scalar(k))
        return out

    def scaled(self, carried):
        """What the adder's readers read of ``carried``, the value with the constant in it:
        the scales alone."""
        for op, k in self.scales:
            carried = carried * k if op == "mul" else carried / k
        return carried


def offset_of(flat_graph, full: str):
    """The :class:`Offset` of node ``full`` of ``flat_graph``, or None: its value adds its
    tiles, and the only path from it is through one-operand multiplications and divisions by
    a constant to the addition of one, every value on the way in the dtype of ``full``."""
    from .ops import Add, Div, Mul

    node = next(n for n in flat_graph.nodes if n.name == full)
    if getattr(type(node), "combine", None) != "add":
        return None
    dtype, scales = _dtype_of(node), []
    while len(node.outputs) == 1:
        node = node.outputs[0].dst_node
        const = getattr(node, "const", None)
        if (type(node) not in (Add, Mul, Div) or not const or node.const_on_left
                or _dtype_of(node) != dtype):
            return None
        if type(node) is Add:
            return Offset(node.name, float(const), tuple(scales))
        scales.append(("mul" if type(node) is Mul else "div", float(const)))
    return None


# ---------------------------------------------------------------------------- expressions

BINARY = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
COMMUTATIVE = ("add", "mul", "max")


def show(expr) -> str:
    """``expr`` as text, fully parenthesized: ``(r + (a * exp((m - m'))))``, ``max(a, r)``."""
    if isinstance(expr, str):
        return expr
    op, *args = expr
    if op in BINARY:
        return f"({show(args[0])} {BINARY[op]} {show(args[1])})"
    return f"{op}({', '.join(show(a) for a in args)})"


def size(expr) -> int:
    """Op nodes of the tree (a shared subterm counts every time it is written)."""
    return 0 if isinstance(expr, str) else 1 + sum(size(a) for a in expr[1:])


def subterms(*exprs) -> list:
    """The distinct op subterms of ``exprs`` taken together, operands before the op that
    reads them, in the order they are first needed: the nodes ``ir.rolling.build_expression``
    makes for them, and what they cost a loop per iteration."""
    found = []

    def walk(e):
        if isinstance(e, str) or e in found:
            return
        for x in e[1:]:
            walk(x)
        if e not in found:
            found.append(e)

    for e in exprs:
        walk(e)
    return found


def uses(expr, leaf: str) -> bool:
    """Whether ``leaf`` occurs in ``expr``."""
    return expr == leaf if isinstance(expr, str) else any(uses(x, leaf) for x in expr[1:])


# What a loop can emit in place. A state's buffer is folded by its own op (the reduction's
# macro without a clear), optionally after one in-place multiplication:
#
#   accumulate   op(a, r)     the state's own op on its old value and the tile
#   rescale      a * F + r    ``F`` over ``m`` and ``m'`` only: ``acc *= F``, then the
#                             accumulator's own macro adds the tile


def accumulates(update, op: str) -> bool:
    """Whether ``update`` is ``op(a, r)`` (up to the order of the operands of a commutative
    ``op``): the state's own op folds the tile into it, nothing else."""
    if isinstance(update, str) or update[0] != op or len(update) != 3:
        return False
    return (update[1], update[2]) == ("a", "r") or (
        op in COMMUTATIVE and (update[1], update[2]) == ("r", "a"))


def factor_of(update):
    """The factor ``F`` of an update of the form "rescale, then accumulate", or None.

    ``update`` is ``("add", "r", ("mul", "a", F))`` up to the order of the operands of
    ``add`` and ``mul``, and ``F`` uses neither ``"a"`` nor ``"r"``. Anything else has no
    factor: the loop multiplies an accumulator in place and then lets its own macro add
    the tile, nothing more.
    """
    if isinstance(update, str) or update[0] != "add":
        return None
    x, y = update[1], update[2]
    g = x if y == "r" else y if x == "r" else None
    if g is None or isinstance(g, str) or g[0] != "mul":
        return None
    factor = g[2] if g[1] == "a" else g[1] if g[2] == "a" else None
    if factor is None or uses(factor, "a") or uses(factor, "r"):
        return None
    return factor


def rescaled(factor):
    """The update that rescales by ``factor`` and then accumulates: ``a * factor + r``."""
    return ("add", "r", ("mul", "a", factor))


# ------------------------------------------------------------------------------- identity
#
# What makes two flat graphs the same loop structure. An update holds for every shape and
# every tile of a loop structure, so the key has no extents and no tiling in it.
#
# Every attribute of a class lowering can emit (``lower.convert._RULES``) that says what a
# node computes or how it is laid out is in exactly one of the two lists
# (``tests/update/test_update_rule.py`` checks every ``_macro_attrs`` entry of those classes):
#
# SEMANTIC: changes what the node computes. EXTENTS: made of extents (``factor`` is the
# number of splits of a ``SplitView``: the partials of every split factor share one key), or
# a storage / layout choice that does not change the value. (Not listed: a node's name and
# wiring, which the signature holds itself; ``out_dtype``, which it holds with ``dtypes``;
# and bookkeeping that does not reach the value: ``op_index``, ``input_index``, ``boundary``.)
SEMANTIC = (
    "n_batch_dims", "is_batch_dim", "input_is_batch_dim",
    "const", "const_on_left", "broadcast", "denom_floor",
    "axis", "flat_axis", "axis_arg", "flat_axis_arg",
    "transpose_A", "transpose_B", "perm", "split_dim_is_batch", "split_pos", "inner_pos",
    "accum_init",
)
EXTENTS = (
    # extents
    "dims", "output_dims", "batch_dims", "raxis", "M", "N", "K",
    "src_shape", "input_shape", "output_shape", "inner_extent", "factor",
    "input_batch_dims_A", "input_batch_dims_B",
    # storage / layout
    "dtype", "resolve_operand_layout", "warp_policy", "stored_axis", "unit_step",
)
KEY_VERSION = 2


def _dtype_of(node) -> str:
    try:
        return str(node.get_dtype(0))
    except IndexError:  # a placeholder whose dtype slot was never filled
        return ""


def signature(graph, dtypes: bool) -> list:
    """``graph`` as plain data, without extents: per node, in order, its class, name,
    wiring (by operand), semantic attributes and -- with ``dtypes`` -- the dtype of its
    value and the dtype it computes in."""
    rows = []
    for n in graph.nodes:
        edges = sorted(getattr(n, "inputs", ()), key=lambda e: e.dst_id)
        row = [
            type(n).__name__,
            n.name,
            [[e.src_node.name, int(e.src_id), int(e.dst_id)] for e in edges],
            [[k, repr(getattr(n, k))] for k in SEMANTIC if hasattr(n, k)],
        ]
        if dtypes:
            out_dtype = getattr(n, "out_dtype", None)
            row.append([_dtype_of(n)] + ([str(out_dtype)] if out_dtype is not None else []))
        else:
            row.append([])
        rows.append(row)
    return rows


def conflict_key(flat_graph, full: str, loops: tuple) -> str:
    """The identity of one conflict, whatever the tiling that shows it: the flat graph
    (``signature`` with dtypes), the node with the bigger tile and the reductions that loop
    under it. A ``Repair`` is found for, cached by and used on exactly this."""
    payload = [signature(flat_graph, dtypes=True), full, list(loops), KEY_VERSION]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()
