"""Ranking of the emittable updates that reproduce the flat graph: accuracy, cost.

The test is exact, in a finite field; two updates that agree there can differ by orders of
magnitude in floating point (``a * exp(m - m')`` against ``a * exp(m) / exp(m')``), so
every combination of the holes' updates is replayed as the kernel runs it:

  * the flat graph re-instantiated in the program's dtype (a float16 operand is rounded
    where the kernel rounds it), a float32 state starting at the full-extent value's start
    value and zeros, per tile the full-extent value by its own update (old value, its value
    over the tile), the tile computation by the flat graph with that new value given, each
    state under it by its update with every subterm over ``m``, ``m'`` evaluated as a node,
    and at the end the flat graph's own epilogue on the final state, compared with the flat
    graph on the whole input;
  * on ``normal @ 32`` (8 tiles), ``normal @ 4`` (the first iteration alone) and every
    adversarial case of the graph at 32 (``runtime.inputs.adversarial_cases``).

A combination is REJECTED when, on any case, a subterm of a factor, a carried accumulator
(after any iteration) or an output is non-finite, the carried full-extent value at the end
is not the flat graph's (``reference.folds_to``: within float32 rounding), or an output is
more than ``OFF`` times its resolution (``rho`` below, or one ulp of the dtype the program
computes in where that is coarser) off the flat graph's: that is no rounding, it is another
value. (The field the rules are found in cannot see everything
a float can: an ``exp`` reads its argument's residue mod Q, and the residue of an ``exp`` is
always 0, so an ``exp`` of an ``exp`` does not depend on the inner one there. The replay
sees it.) The rest are ordered by the key ``(grade, cost, size, text)``, smallest first:

  grade   accuracy at the output's resolution: with ``rho = ulp(output dtype) + n_tiles *
          2^-23`` and ``f = max(best error on the case, rho)``, an error ``v`` has grade
          ``max(0, ceil(log4(max(v, f) / f)) - 1)``; the combination's is its largest.
          Grade 0 = within 4x of what the output can resolve.
  cost    distinct op nodes of the factors taken together (what the loop pays per iteration
          on top of the states' own ops)
  size    sum of the tree sizes of the updates
  text    the updates' texts in state-name order (the deterministic tie-break)

No FP64: the replay runs in the program's dtype with a float32 state.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

from ...ir.update_rule import factor_of, show, size, subterms, uses
from ...runtime.reference import values
from .reference import Flat, folds_to

ULP = {"float16": 2.0 ** -10, "bfloat16": 2.0 ** -7, "float32": 2.0 ** -23}
# An output this many resolutions off the flat graph's is another value (grade 3 and up).
OFF = 64


def _silu(x):
    return x * x.sigmoid()


# The search's unary ops (``search.UNARY``) in floating point.
UNARY = {"exp": lambda x: x.exp(), "sqrt": lambda x: x.sqrt(), "rsqrt": lambda x: x.rsqrt(),
         "silu": _silu}


def evaluate(expr, env, memo=None):
    """A searched expression on torch tensors; a row operand broadcasts over the trailing
    axes of a wide one. ``memo`` (expression -> value) shares subterms."""
    import torch

    if isinstance(expr, str):
        return env[expr]
    if memo is not None and expr in memo:
        return memo[expr]
    op, *args = expr
    vals = [evaluate(a, env, memo) for a in args]
    if op in UNARY:
        out = UNARY[op](vals[0])
    else:
        x, y = vals
        if x.dim() < y.dim():
            x = x.reshape(x.shape + (1,) * (y.dim() - x.dim()))
        elif y.dim() < x.dim():
            y = y.reshape(y.shape + (1,) * (x.dim() - y.dim()))
        out = {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div,
               "max": torch.maximum}[op](x, y)
    if memo is not None:
        memo[expr] = out
    return out


@dataclass
class Replay:
    finite: bool  # every factor subterm, carried accumulator and output, at every iteration
    same_value: bool  # the carried full-extent value at the end is the graph's (folds_to)
    error: float  # largest output difference relative to the largest reference entry
    why: str = ""  # what failed first: "non-finite <what> at tile <k>" or the carried value


def _context(update) -> list:
    """The subterms of ``update`` over ``m`` and ``m'`` alone: what a loop computes once per
    iteration for it, as nodes of their own (a factor and its parts)."""
    return [s for s in subterms(update) if not uses(s, "a") and not uses(s, "r")]


def replay(kernel: Flat, updates: dict, n: int, distribution: str, *, seed: int = 0) -> Replay:
    """The loop the updates define (state name -> update), run over ``n // kernel.tile``
    tiles of one sample."""
    import torch

    t, full = kernel.tile, kernel.full
    inputs = kernel.sample(n, seed, distribution)
    ref_env, reference = values(kernel.graph(n), inputs)
    state = kernel.start({k: ref_env[k].float() for k in (full, *kernel.accs)})
    why = ""
    for k, p in enumerate(range(0, n, t)):
        own = kernel.state(inputs, p, t)
        m_old = state[full]
        m_new = evaluate(updates[full], {"a": m_old, "r": own[full]}).float()
        tile = kernel.state(inputs, p, t, given=kernel.read_as(m_new))
        shared = {}  # the subterms over m, m' are one node each, whoever reads them
        new = {full: m_new}
        for acc in kernel.accs:
            env = {"a": state[acc], "r": tile[acc], "m": m_old, "m'": m_new}
            for sub in _context(updates[acc]):
                value = evaluate(sub, env, shared)
                if not why and not bool(torch.isfinite(value).all()):
                    why = f"non-finite {show(sub)} at tile {k}"
            new[acc] = evaluate(updates[acc], env, dict(shared)).float()
            if not why and not bool(torch.isfinite(new[acc]).all()):
                why = f"non-finite {acc} after tile {k}"
        state = new
    same_value = folds_to(state[full], kernel.carried(ref_env[full].float()),
                          lambda: kernel.magnitude(inputs, 0, n), n)
    _, outputs = values(kernel.graph(n), inputs, given={
        **{acc: state[acc] for acc in kernel.accs}, **kernel.read_as(state[full])})
    worst = 0.0
    for out, ref in zip(outputs, reference):
        if not why and not bool(torch.isfinite(out.float()).all()):
            why = "non-finite output"
        scale = float(ref.float().abs().max()) or 1.0
        worst = max(worst, float((out.float() - ref.float()).abs().max()) / scale)
    if not why and not same_value:
        why = f"the carried {kernel.full} is not the flat graph's"
    return Replay(not why.startswith("non-finite"), same_value, worst, why)


def resolution(kernel: Flat, cases) -> float:
    """``rho``: one ulp of the widest-ulp output dtype plus a float32 ulp per tile."""
    graph = kernel.graph(max(n for n, _ in cases))
    dtypes = {str(o.get_dtype(0)) for o in graph.nodes if o.is_output()}
    ulp = max(ULP.get(d, ULP["float32"]) for d in dtypes) if dtypes else ULP["float32"]
    tiles = max(n for n, _ in cases) // kernel.tile
    return ulp + tiles * ULP["float32"]


def grade(v: float, best: float, rho: float) -> int:
    """The grade of an error ``v`` on a case whose best finite error is ``best``."""
    f = max(best, rho)
    return max(0, math.ceil(math.log(max(v, f) / f) / math.log(4.0)) - 1)


@dataclass
class Ranked:
    rules: dict  # state -> update expression
    factors: dict  # state -> factor expression (``factor_of``; None: it only accumulates)
    replays: dict  # case label -> Replay
    rejected: str = ""  # "" = ranked; else "<why> on <case>"
    case: str = ""  # the first case it was rejected on
    grade: int = 0
    cost: int = 0
    size: int = 0
    text: str = ""

    @property
    def errors(self) -> dict:
        return {c: r.error for c, r in self.replays.items()}

    @property
    def key(self) -> tuple:
        return (self.grade, self.cost, self.size, self.text)


def order(rows: list, rho: float) -> list:
    """Grade the rows that are not rejected and sort them by the key; the rejected ones
    are returned separately (in their input order): ``(ranked, rejected)``."""
    kept = [r for r in rows if not r.rejected]
    cases = list(rows[0].replays) if rows else []
    best = {c: min((r.replays[c].error for r in kept), default=float("inf")) for c in cases}
    for r in kept:
        r.grade = max((grade(r.replays[c].error, best[c], rho) for c in cases), default=0)
    return sorted(kept, key=lambda r: r.key), [r for r in rows if r.rejected]


def rank(kernel: Flat, states: tuple, choices: dict, cases: list):
    """Every combination of the holes' updates, ``(ranked best first, rejected)``.

    ``states``: the full-extent value, then the states under it; ``choices``: state ->
    updates that reproduce the flat graph and that a loop can emit. ``cases``:
    ``(n, distribution)``."""
    rho = resolution(kernel, cases)
    # what an output can be off by rounding: at the coarser of its own dtype and the one the
    # program computes in (a combine returns float32 of float16 values)
    off = OFF * max(rho, ULP.get(kernel.dtype, ULP["float32"]))
    rows = []
    for combo in itertools.product(*(choices[s] for s in states)):
        rules = dict(zip(states, combo))
        factors = {s: factor_of(u) for s, u in rules.items()}
        replays = {f"{d}@{n}": replay(kernel, rules, n, d) for n, d in cases}
        for r in replays.values():
            if not r.why and r.error > off:
                r.why = f"an output {r.error:.1e} off the flat graph's, {OFF}x its resolution"
        case = next((c for c, r in replays.items() if r.why), "")
        rows.append(Ranked(
            rules, factors, replays, f"{replays[case].why} on {case}" if case else "", case,
            cost=len(subterms(*(f for f in factors.values() if f is not None))),
            size=sum(size(u) for u in rules.values()),
            text="; ".join(f"{s}' = {show(rules[s])}" for s in sorted(rules))))
    return order(rows, rho)
