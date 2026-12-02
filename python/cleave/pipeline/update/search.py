"""Bounded bottom-up enumeration of updates, tested exactly in the field.

A loop carries state. What each state becomes after an iteration is searched whole: an
expression (``cleave.ir.update_rule``) over

    leaves   ``a``, the state before the iteration, and ``r``, what the tile gives (the
             state's own op on the tile alone); for a state that reads the conflict's bigger
             node also ``m`` / ``m'``, that node before and after the iteration;
    ops      + - * /, the unary functions the flat graph applies between the bigger node
             and the states under it (``UNARY``: exp, sqrt, rsqrt, silu), and the binary
             form of the state's own reduction (``max`` for a max). No constant, no
             reduction, no matmul.

An update is a match when it equals the program's own new state. Every value is a field
element (``field``, the first pass's fingerprint semantics) of the test data
(``reference``): the program's states on prefixes of the looped dim, every row of every
case. The enumeration runs on a SAMPLE of them -- ``ROWS_PER_CASE`` rows of every case,
``SAMPLE_COLS`` columns of a wide state -- and an update whose sampled value equals the
target is CONFIRMED on every element; only a confirmed one is a match. Equality is exact:
no tolerance anywhere.

Equality is per residue. Where a value is computed from a division by zero in a residue
(``field.zero_bits``: the native convention stands in for the quotient), it tests nothing in
that residue: an element is compared in the residues in which neither the program's test
data (``excluded``) nor the update divides by zero (:func:`equal`). That alone would let an
update excuse itself: one that divides by zero mod P on every element is compared mod Q
only, where everything computed from an ``exp`` is 0 and so is it. A residue in which the
target is 0 on every element says nothing about this state; the others are *live*
(:func:`live_residues`), and an update must stay compared in a live residue on all but one
in ``COVER`` of the elements the data tests in one (:func:`agrees`). A divisor that is zero
by chance is zero on about one element in a hundred; one that is zero by construction (on
every element, on the first iteration, wherever the bigger node did not move) on a
quarter of them or more.

Values are *row* values (the shape of the bigger node: ``m``, ``m'``, a narrow state) or
*wide* ones (a state with trailing dims); a row value broadcasts over a wide one, and only
values of the target's shape are tested.

Size = number of op nodes. Level ``k`` holds the values of every expression of size ``k``:
unary on level ``k-1``, binary on levels ``x + y = k - 1`` (commutative ops form each
unordered pair once). Every formed expression is tested BEFORE the merge, and every one that
matches is collected: the search never stops at a match. Intermediates are merged by value
(a 64-bit hash of value and zero bits on the sample; the first expression wins), so a match
is one spelling of its value. The last level is not kept; it is formed on ``PROBE`` sample
elements first and only what equals the target there on the whole sample (the same
matches, a fraction of the work).

``family="rescale"`` enumerates the factors ``F`` over the leaves other than ``a`` and ``r``
and tests ``a * F + r``: the spelling a loop can emit, which the merge above may have
dropped for an equal one (``m * (a / m') + r``).

Deterministic: fixed leaf order, op order, level order, sample, hash.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field as dfield

import numpy as np

from ...ir.update_rule import COMMUTATIVE, rescaled, show, size
from . import field as F

BINARY = ("add", "sub", "mul", "div")
ROWS_PER_CASE = 6
SAMPLE_COLS = 4
PROBE = 4  # sample elements the last level is formed on first
COVER = 8  # an update is compared in a live residue on all but 1/COVER of the elements
_CHUNK = 1 << 21  # elements formed per numpy call

PQ, P, Q = F.PQ, F.P, F.Q
_EXP = F._EXP.numpy()
_INV_P, _INV_Q = F._INV_P.numpy(), F._INV_Q.numpy()
_SQRT_P, _SQRT_Q = F._SQRT_P.numpy(), F._SQRT_Q.numpy()
_RANK, _UNRANK = F.RANK.numpy(), F.UNRANK.numpy()
_ONE = F.scalar(1.0)


def _crt(p, q):
    return (p * F._UNIT_P + q * F._UNIT_Q) % PQ


def _div(x, y):
    return _crt((x % P) * _INV_P[y % P] % P, (x % Q) * _INV_Q[y % Q] % Q)


def _sqrt(x):
    return _crt(_SQRT_P[x % P], _SQRT_Q[x % Q])


def _silu(x):
    q = x % Q
    return _EXP[q] * q * F._UNIT_P % PQ


def _max(x, y):
    return _UNRANK[np.maximum(_RANK[x % PQ], _RANK[y % PQ])]


OPS = {
    "add": lambda x, y: (x + y) % PQ,
    "sub": lambda x, y: (x - y) % PQ,
    "mul": lambda x, y: (x * y) % PQ,
    "div": _div,
    "max": _max,  # the max by its laws (``field.maximum``)
}
UNARY = {
    "exp": lambda x: _EXP[x % Q] * F._UNIT_P % PQ,
    "sqrt": _sqrt,
    "rsqrt": lambda x: _div(np.full_like(x, _ONE), _sqrt(x)),
    "silu": _silu,
}


@dataclass
class Result:
    hole: str
    budget: int  # ops of the update
    unary: tuple
    binary: tuple
    family: str = ""  # "" = whole updates; "rescale" = factors of ``a * F + r``
    formed: list = dfield(default_factory=list)  # expressions formed per level (1..budget)
    kept: list = dfield(default_factory=list)  # distinct values kept per level
    sampled: int = 0  # expressions that matched the sample
    matches: list = dfield(default_factory=list)  # confirmed updates, smallest first
    elements: tuple = (0, 0)  # (sampled, all) elements of the test data
    seconds: float = 0.0

    @property
    def visited(self) -> int:
        return sum(self.formed)


def evaluate(expr, env):
    """A searched expression on field blocks; a row operand broadcasts over a wide one."""
    if isinstance(expr, str):
        return env[expr]
    op, *args = expr
    vals = [evaluate(a, env) for a in args]
    if op in UNARY:
        return UNARY[op](vals[0])
    return OPS[op](vals[0], vals[1])


def _zero_bits(y):
    return (y % P == 0).astype(np.int64) | ((y % Q == 0).astype(np.int64) << 1)


def evaluate_zeros(expr, env):
    """``(value, bits)`` of :func:`evaluate`: ``bits`` where the expression itself divides by
    zero (a ``div`` or ``rsqrt`` of an element that is zero in a residue)."""
    if isinstance(expr, str):
        return env[expr], np.zeros_like(env[expr])
    op, *args = expr
    pairs = [evaluate_zeros(a, env) for a in args]
    vals = [v for v, _ in pairs]
    bits = pairs[0][1] if len(pairs) == 1 else pairs[0][1] | pairs[1][1]
    if op == "div":
        bits = bits | _zero_bits(vals[1])
    elif op == "rsqrt":
        bits = bits | _zero_bits(vals[0])
    value = UNARY[op](vals[0]) if op in UNARY else OPS[op](vals[0], vals[1])
    return value, bits


# ----------------------------------------------------------------------------- the test


def live_residues(target, excluded) -> int:
    """The residues in which ``target`` says something: bit 1 (P) / bit 2 (Q) where it is
    not zero on every element the data tests there."""
    target, excluded = np.asarray(target), np.asarray(excluded)
    return (int((((target % P) != 0) & ((excluded & 1) == 0)).any())
            | (int((((target % Q) != 0) & ((excluded & 2) == 0)).any()) << 1))


def equal(got, want, excluded, bits) -> np.ndarray:
    """Per element: ``got`` equals ``want`` in every residue in which neither the data
    (``excluded``) nor the update (``bits``) divides by zero (bit 1: P, bit 2: Q)."""
    skip = excluded | bits
    diff = (np.asarray(got) - np.asarray(want)) % PQ
    return (((diff % P) == 0) | ((skip & 1) != 0)) & (((diff % Q) == 0) | ((skip & 2) != 0))


def uncovered(excluded, bits, live: int) -> np.ndarray:
    """Per element: the data tests it in a live residue and the update, dividing by zero
    there, is compared in none."""
    return ((live & ~excluded) != 0) & ((live & ~(excluded | bits)) == 0)


def agrees(update, leaves: dict, target, excluded) -> bool:
    """Whether ``update`` gives ``target`` on the test data: equal on every element
    (:func:`equal`), and compared in a live residue on all but one in ``COVER`` of the
    elements the data tests in one (module docstring)."""
    target = np.asarray(target)
    live = live_residues(target, excluded)
    got, bits = evaluate_zeros(update, leaves)
    got = np.broadcast_to(got, target.shape)
    bits = np.broadcast_to(bits, target.shape)
    if not equal(got, target, excluded, bits).all():
        return False
    tested = int(((live & ~excluded) != 0).sum())
    return tested > 0 and int(uncovered(excluded, bits, live).sum()) * COVER <= tested


def sample(cases: int, rows: int, width: int):
    """``(row indices, column indices)`` of the sample: ``ROWS_PER_CASE`` rows spread over
    each of ``cases`` cases of ``rows`` rows, ``SAMPLE_COLS`` columns spread over ``width``."""
    per = np.unique(np.linspace(0, rows - 1, min(rows, ROWS_PER_CASE)).round().astype(int))
    idx = np.concatenate([c * rows + per for c in range(cases)])
    cols = np.unique(np.linspace(0, width - 1, min(width, SAMPLE_COLS)).round().astype(int))
    return idx, cols


# ----------------------------------------------------------------------- the enumeration


class _Pool:
    """The kept expressions of one level and one shape (row or wide): their sample values
    (int16), zero bits (int8) and how each was formed."""

    def __init__(self, pid: int, level: int, wide: bool):
        self.pid, self.level, self.wide = pid, level, wide
        self.names = None  # level 0: the leaves
        self._v, self._b, self._m = [], [], []
        self.vals = self.bits = self.meta = None

    def add(self, vals, bits, meta):
        self._v.append(vals.astype(np.int16))
        self._b.append(bits.astype(np.int8))
        self._m.append(meta)

    def close(self, shape):
        self.vals = np.concatenate(self._v) if self._v else np.zeros((0,) + shape, np.int16)
        self.bits = np.concatenate(self._b) if self._b else np.zeros((0,) + shape, np.int8)
        self.meta = np.concatenate(self._m) if self._m else np.zeros((0, 5), np.int32)
        self._v = self._b = self._m = None

    @property
    def count(self) -> int:
        return self.vals.shape[0]


def enumerate_updates(hole: str, leaves: dict, target: np.ndarray, *, cases: int,
                      budget: int = 4, unary=(), binary=BINARY, excluded=None,
                      family: str = "") -> Result:
    """Every update of at most ``budget`` ops over ``leaves`` that equals ``target`` on the
    test data (:func:`agrees`).

    ``leaves``: int64 field blocks, the rows of ``cases`` cases stacked, ``(n, w)`` (wide)
    or ``(n, 1)`` (row), in the order they are enumerated; ``target`` is ``(n, w)``;
    ``excluded`` ``(n, w)`` the residues each element tests nothing in (none by default).
    ``family="rescale"``: the factors over the leaves other than ``a`` and ``r``, at most
    ``budget - 2`` ops, tested as ``a * F + r`` (the matches are those updates).
    """
    t0 = time.perf_counter()
    target = np.asarray(target, dtype=np.int64)
    n_all, width = target.shape
    excluded = (np.zeros_like(target) if excluded is None
                else np.asarray(excluded, dtype=np.int64))
    rows, cols = sample(cases, n_all // cases, width)
    full = {k: np.asarray(v, dtype=np.int64) for k, v in leaves.items()}
    goal, skip = target[rows][:, cols], excluded[rows][:, cols]
    n, W = goal.shape
    res = Result(hole, budget, tuple(unary), tuple(binary), family,
                 elements=(goal.size, target.size))
    live = live_residues(target, excluded)
    tested_goal = int(((live & ~skip) != 0).sum())  # sample elements the data tests

    def cut(name):
        x = full[name][rows]
        return x[:, cols] if x.shape[1] > 1 else x

    rescale = family == "rescale"
    names = [k for k in full if not (rescale and k in ("a", "r"))]
    ops_budget = budget - 2 if rescale else budget
    if rescale:
        a_s, r_s = cut("a"), cut("r")
    if ops_budget < 0 or not tested_goal:
        res.seconds = time.perf_counter() - t0
        return res
    opnames = list(unary) + list(binary)
    opcode = {op: i for i, op in enumerate(opnames)}
    pools = []

    def expr_of(pid: int, i: int):
        pool = pools[pid]
        if pool.level == 0:
            return pool.names[i]
        op, lp, li, rp, ri = (int(x) for x in pool.meta[i])
        if rp < 0:
            return (opnames[op], expr_of(lp, li))
        return (opnames[op], expr_of(lp, li), expr_of(rp, ri))

    def formed_expr(meta_row):
        op, lp, li, rp, ri = (int(x) for x in meta_row)
        if rp < 0:
            return (opnames[op], expr_of(lp, li))
        return (opnames[op], expr_of(lp, li), expr_of(rp, ri))

    def confirm(expr):
        """A sample match, tested on every element."""
        res.sampled += 1
        update = rescaled(expr) if rescale else expr
        if agrees(update, full, target, excluded):
            res.matches.append(update)

    def as_update(vals, bits):
        """The values a candidate block is tested as, or None (a shape that is not the
        target's)."""
        if rescale:
            return (r_s[None] + a_s[None] * vals) % PQ, bits
        if vals.shape[2] != W:
            return None
        return vals, bits

    def hits(vals, bits) -> np.ndarray:
        """Which candidates ``(c, n, w)`` match the sample."""
        c = vals.shape[0]
        made = as_update(vals, bits)
        if made is None or not c:
            return np.zeros(c, dtype=bool)
        got, b = made
        b = np.broadcast_to(b, got.shape)
        ok = equal(got, goal[None], skip[None], b).reshape(c, -1).all(axis=1)
        if ok.any():
            miss = uncovered(skip[None], b[ok], live).reshape(int(ok.sum()), -1).sum(axis=1)
            ok[np.nonzero(ok)[0][miss * COVER > tested_goal]] = False
        return ok

    # ---- merge keys: a 64-bit hash of (value, zero bits) on the sample, per shape
    rng = np.random.default_rng(20261202)
    weights = {False: [(rng.integers(0, 2 ** 62, (n, 1), dtype=np.int64) * 2 + 1).astype(np.uint64)
                       for _ in range(2)],
               True: [(rng.integers(0, 2 ** 62, (n, W), dtype=np.int64) * 2 + 1).astype(np.uint64)
                      for _ in range(2)]}
    seen = {False: set(), True: set()}

    def keys(vals, bits, wide: bool) -> np.ndarray:
        c = vals.shape[0]
        wv, wb = weights[wide]
        h = (vals.reshape(c, -1).astype(np.uint64) * wv.reshape(-1)).sum(axis=1)
        h += (np.broadcast_to(bits, vals.shape).reshape(c, -1).astype(np.uint64)
              * wb.reshape(-1)).sum(axis=1)
        return h

    def keep(pool, vals, bits, meta):
        """Add the values of a block that no kept expression of this shape has."""
        if not vals.shape[0]:
            return
        bits = np.broadcast_to(bits, vals.shape)
        k = keys(vals, bits, pool.wide)
        _, first = np.unique(k, return_index=True)
        first.sort()
        mine = seen[pool.wide]
        fresh = [j for j, h in enumerate(k[first].tolist()) if h not in mine]
        if not fresh:
            return
        sel = first[fresh]
        mine.update(k[sel].tolist())
        pool.add(vals[sel], bits[sel], meta[sel])

    def meta_of(op, A, ii, B=None, jj=None):
        m = np.empty((len(ii), 5), dtype=np.int32)
        m[:, 0], m[:, 1], m[:, 2] = opcode[op], A.pid, ii
        m[:, 3] = -1 if B is None else B.pid
        m[:, 4] = 0 if B is None else jj
        return m

    def handle(new, last, wide, vals, bits, meta):
        """A block of formed candidates: test, then (below the last level) merge."""
        for i in np.nonzero(hits(vals, bits))[0]:
            confirm(formed_expr(meta[i]))
        if not last:
            keep(new[wide], vals, bits, meta)

    def new_level(level):
        new = {}
        for wide in ((False, True) if W > 1 else (False,)):
            new[wide] = _Pool(len(pools), level, wide)
            pools.append(new[wide])
        return new

    def close(new):
        for wide, pool in new.items():
            pool.close((n, W if wide else 1))

    # ---- the probe: a few sample elements on rows where nothing is zero, spread out
    probe = None
    if not rescale:
        good = (skip == 0).all(axis=1)
        for name in names:
            good &= (cut(name) != 0).all(axis=1)
        pick = np.nonzero(good)[0]
        pick = pick if len(pick) >= PROBE else np.arange(n)
        er = pick[np.unique(np.linspace(0, len(pick) - 1, min(PROBE, len(pick))).round()
                            .astype(int))]
        ec = np.arange(len(er)) % W
        probe = (er, ec, goal[er, ec], skip[er, ec])

    def on_probe(x):
        er, ec = probe[0], probe[1]
        return x[:, er, ec if x.shape[2] > 1 else np.zeros_like(ec)].astype(np.int64)

    def form_unary(new, last, op, A):
        per = max(1, _CHUNK // (n * A.vals.shape[2]))
        count = 0
        for i0 in range(0, A.count, per):
            va = A.vals[i0:i0 + per].astype(np.int64)
            bits = A.bits[i0:i0 + per].astype(np.int64)
            if op == "rsqrt":
                bits = bits | _zero_bits(va)
            count += va.shape[0]
            handle(new, last, A.wide, UNARY[op](va), bits,
                   meta_of(op, A, np.arange(i0, i0 + va.shape[0])))
        return count

    def form_binary(new, last, op, A, B, same):
        if not A.count or not B.count:
            return 0
        wide = A.wide or B.wide
        if last and probe is not None:
            return form_last(op, A, B, same, wide)
        w = W if wide else 1
        per = max(1, _CHUNK // (B.count * n * w))
        count = 0
        for i0 in range(0, A.count, per):
            i1 = min(A.count, i0 + per)
            j0 = i0 if same else 0
            va = A.vals[i0:i1].astype(np.int64)[:, None]
            vb = B.vals[j0:].astype(np.int64)[None]
            out = OPS[op](va, vb)
            bits = A.bits[i0:i1].astype(np.int64)[:, None] | B.bits[j0:].astype(np.int64)[None]
            if op == "div":
                bits = bits | _zero_bits(vb)
            ii = np.repeat(np.arange(i0, i1), B.count - j0)
            jj = np.tile(np.arange(j0, B.count), i1 - i0)
            out = out.reshape((-1,) + out.shape[2:])
            bits = np.broadcast_to(bits, (i1 - i0, B.count - j0) + bits.shape[2:])
            bits = bits.reshape((-1,) + bits.shape[2:])
            if same:  # a commutative op on one pool: i <= j only
                pick = ii <= jj
                out, bits, ii, jj = out[pick], bits[pick], ii[pick], jj[pick]
            count += out.shape[0]
            handle(new, last, wide, out, bits, meta_of(op, A, ii, B, jj))
        return count

    def form_last(op, A, B, same, wide):
        """The last level on the probe elements; what equals the target there on the whole
        sample, and what matches the sample on every element."""
        count = 0
        if wide != (W > 1):  # not the target's shape: formed (and counted), never tested
            total = A.count * B.count
            return total - (A.count * (A.count - 1) // 2 if same else 0)
        pa_all, pb_all = on_probe(A.vals), on_probe(B.vals)
        ba_all, bb_all = on_probe(A.bits), on_probe(B.bits)
        goal_p, skip_p = probe[2], probe[3]
        per = max(1, _CHUNK // (B.count * len(goal_p)))
        for i0 in range(0, A.count, per):
            i1 = min(A.count, i0 + per)
            j0 = i0 if same else 0
            pa, pb = pa_all[i0:i1][:, None], pb_all[j0:][None]
            bits = ba_all[i0:i1][:, None] | bb_all[j0:][None]
            if op == "div":
                bits = bits | _zero_bits(pb)
            ok = equal(OPS[op](pa, pb), goal_p[None, None], skip_p[None, None], bits).all(axis=2)
            ii, jj = np.nonzero(ok)
            ii, jj = ii + i0, jj + j0
            pairs = (i1 - i0) * (B.count - j0)
            if same:
                pairs -= (i1 - i0) * (i1 - i0 - 1) // 2
                pick = ii <= jj
                ii, jj = ii[pick], jj[pick]
            count += pairs
            if not len(ii):
                continue
            va, vb = A.vals[ii].astype(np.int64), B.vals[jj].astype(np.int64)
            fb = A.bits[ii].astype(np.int64) | B.bits[jj].astype(np.int64)
            if op == "div":
                fb = fb | _zero_bits(vb)
            for s in np.nonzero(hits(OPS[op](va, vb), fb))[0]:
                confirm((op, expr_of(A.pid, int(ii[s])), expr_of(B.pid, int(jj[s]))))
        return count

    # ---- level 0: the leaves (tested like any other expression)
    levels = [new_level(0)]
    for wide, pool in levels[0].items():
        mine = [k for k in names if (full[k].shape[1] > 1) == wide]
        pool.names = mine
        if not mine:
            continue
        vals = np.stack([cut(k) for k in mine])
        bits = np.zeros_like(vals)
        for i in np.nonzero(hits(vals, bits))[0]:
            confirm(mine[int(i)])
        seen[wide].update(keys(vals, bits, wide).tolist())
        pool.add(vals, bits, np.zeros((len(mine), 5), np.int32))
    close(levels[0])

    for k in range(1, ops_budget + 1):
        last = k == ops_budget
        new = new_level(k)
        formed = 0
        for A in levels[k - 1].values():  # unary on level k - 1
            for op in unary:
                if A.count:
                    formed += form_unary(new, last, op, A)
        for x in range(0, k):  # binary: sizes x + y = k - 1
            y = k - 1 - x
            for A in levels[x].values():
                for B in levels[y].values():
                    for op in binary:
                        comm = op in COMMUTATIVE
                        if comm and (x, A.wide) > (y, B.wide):
                            continue  # the unordered pair of pools once
                        formed += form_binary(new, last, op, A, B, comm and A is B)
        close(new)
        levels.append(new)
        res.formed.append(formed)
        res.kept.append(sum(p.count for p in new.values()))
    res.seconds = time.perf_counter() - t0
    res.matches.sort(key=lambda m: (size(m), show(m)))
    return res
