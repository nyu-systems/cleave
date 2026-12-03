"""The derivation of one loop's updates: test data -> enumeration -> float replay.

Every state of the loop is a hole, searched alike: the conflict's bigger node first (its
update reads its old value and its value on the tile), then each reduction that loops under
it (old value, the tile's result, the bigger node before and after). A hole is searched by
size, smallest first, and stops at the first size with an update the loop can emit in place
(``update_rule.accumulates`` / ``factor_of``); those spellings are tested directly, since
the enumeration keeps one expression per value.

``run`` never raises: every reason a conflict gets no repair is one of the refusals of
``texts`` (no test, no update, no update survives the replay), and an unexpected exception
is ``BUG``, which names itself.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ...ir.rolling import check_expression
from ...ir.update_rule import Repair, accumulates, factor_of, show, size
from . import rank as rank_module
from . import reference as ref
from . import search as search_module
from .texts import NO_EMIT, NO_REPLAY, NO_RULE, Refused, bug

MAX_BUDGET = 5  # ops of an update; every size from 1 up is tried
RANK_CASES = ((32, "normal"), (4, "normal"))  # plus the adversarial cases of the graph, at 32
RANK_N = 32


@dataclass
class Hole:
    state: str
    wide: bool
    own: str = ""  # the binary form of the state's own op ("" where its class declares none)
    leaves: tuple = ()
    search: object = None  # search.Result of the last budget tried
    matches: list = field(default_factory=list)  # updates that reproduce the graph
    emittable: list = field(default_factory=list)  # the ones the loop can emit in place
    tried: list = field(default_factory=list)  # search.Result per budget


@dataclass
class Derivation:
    key: str
    full: str
    loops: tuple
    cases: list = field(default_factory=list)  # labels of the test cases
    holes: list = field(default_factory=list)  # Hole, ``full`` first
    ranked: list = field(default_factory=list)  # rank.Ranked, best first
    rejected: list = field(default_factory=list)  # (combination text, why)
    chosen: dict = field(default_factory=dict)  # state -> update expression
    updates: tuple = ()  # ((state, update expression), ...): ``full``, then ``loops``
    refused: str = ""  # why no repair was derived ("" = derived)
    timings: dict = field(default_factory=dict)
    budget: int = 0  # the largest budget a hole was searched at
    unary: tuple = ()
    offset: object = None  # update_rule.Offset: the constant ``full`` is carried with
    seconds: float = 0.0
    from_store: bool = False  # read back from ``store`` (tested again), not derived here
    bug: bool = False  # refused with BUG: an unexpected exception (never stored)
    # ``Recipe.key`` of a refusal: it is kept for that recipe only ("" for a repair, which
    # holds for the loop structure).
    recipe_key: str = ""
    report_text: str = ""  # the report of a derivation read from the store
    references: list = field(default_factory=list, repr=False)  # reference.Case
    flat: object = field(default=None, repr=False)  # the instances of the test data
    kernel: object = field(default=None, repr=False)  # the program-dtype replay instances

    def record(self) -> Repair:
        return Repair(self.full, self.loops, self.updates, self.key)

    def light(self) -> "Derivation":
        """The derivation without its instances and test data: what the process keeps per
        loop structure (the report needs none of them)."""
        from dataclasses import replace

        return replace(self, references=[], flat=None, kernel=None)


# The unary ops of the IR, by the name the search and the repair give them.
def _unary_classes():
    from ...ir.ops import Exp, RSqrt, Silu, Sqrt

    return {Exp: "exp", Sqrt: "sqrt", RSqrt: "rsqrt", Silu: "silu"}


def between(by_name, full_node, acc_node) -> set:
    """Names of the nodes computed from ``full_node`` that ``acc_node`` reads (strictly
    between the two)."""
    below, stack = set(), [full_node]
    while stack:
        n = stack.pop()
        for e in n.outputs:
            d = e.dst_node
            if d.name in by_name and d.name not in below:
                below.add(d.name)
                stack.append(d)
    above, stack = set(), [acc_node]
    while stack:
        n = stack.pop()
        for e in n.inputs:
            s = e.src_node
            if s.name not in above:
                above.add(s.name)
                stack.append(s)
    return (below & above) - {full_node.name, acc_node.name}


def unary_ops(flat_graph, full: str, accs) -> tuple:
    """The unary functions the flat graph applies between the full-extent value and the
    states under it: their holes may use those, and + - * /."""
    classes = _unary_classes()
    by_name = {n.name: n for n in flat_graph.nodes}
    found = set()
    for acc in accs:
        for name in between(by_name, by_name[full], by_name[acc]):
            op = classes.get(type(by_name[name]))
            if op is not None:
                found.add(op)
    return tuple(op for op in search_module.UNARY if op in found)


def own_op(node) -> str:
    """The binary form of ``node``'s own op, what its macro folds a tile into its buffer by
    (``combine`` of its class: ``add`` for a sum or a contraction, ``max`` for a max); ""
    where its class declares none."""
    return getattr(type(node), "combine", None) or ""


# leaf -> (part of the case, whether it is the full-extent value's)
_FULL = (("a", "old", True), ("r", "own", True))
_LOOP = (("a", "old", False), ("r", "tile", False), ("m", "old", True), ("m'", "new", True))


def hole_blocks(cases, full: str, state: str):
    """``(leaves, target, wide, excluded)`` of the hole of ``state``: field blocks over the
    rows of every case (``a``, ``r``, and ``m``, ``m'`` for a state under ``full``), the new
    state, whether it is wide, and per element the residues its test data is computed from a
    division by zero in (``search`` skips those). ``no_test`` where the data tests nothing
    in a residue its target says something in."""
    wide = cases[0].view("old", state).shape[1] > 1
    leaves, excluded = {}, ref.zeros_block(cases, "new", state)
    for leaf, part, of_full in (_FULL if state == full else _LOOP):
        name = full if of_full else state
        leaves[leaf] = ref.block(cases, part, name)
        excluded = excluded | ref.zeros_block(cases, part, name)
    target = ref.block(cases, "new", state)
    live = search_module.live_residues(target, excluded)
    if not ((live & ~excluded) != 0).any():
        raise ref.no_test(full, f"every element of the test data of {state} is zero or "
                          "computed from a division by zero in the field")
    return leaves, target, wide, excluded


def emits(update, own: str, stem: str = "") -> bool:
    """Whether a loop can emit ``update`` in place for a state whose own op is ``own``: the
    op alone on the old value and the tile, or -- for a state that adds its tile -- one
    multiplication by a factor the repair has tile ops for, then the op."""
    if own and accumulates(update, own):
        return True
    factor = factor_of(update) if own == "add" else None
    if factor is None:
        return False
    try:
        check_expression(factor, stem=stem)
    except ValueError:
        return False
    return True


def emittable_updates(hole: Hole, leaves, target, excluded, *, cases: int, budget: int,
                      unary, stem: str = "") -> list:
    """The updates of at most ``budget`` ops a loop can emit for ``hole`` that reproduce
    its test data: both in-place forms, tested as spelled (smallest first)."""
    found = []
    plain = (hole.own, "a", "r")
    if hole.own and search_module.agrees(plain, leaves, target, excluded):
        found.append(plain)
    if hole.own == "add" and "m" in leaves:
        family = search_module.enumerate_updates(
            hole.state, leaves, target, cases=cases, budget=budget, unary=unary,
            excluded=excluded, family="rescale")
        hole.tried.append(family)
        found += [u for u in family.matches if emits(u, hole.own, stem)]
    return sorted(found, key=lambda u: (size(u), show(u)))


def looped_dim(recipe, flat_graph, full: str, loops=()):
    looped = recipe.looped(flat_graph, full, loops)
    if looped is None:
        looped = ref.probe_looped(recipe, full)
    if looped is None:
        raise ref.no_test(full, "the dim it reduces has no symbol: the graph cannot be built "
                          "again on a prefix of it")
    return looped


def run(flat_graph, conflict, recipe, *, key: str = "", max_budget: int = MAX_BUDGET,
        rank_cases=None) -> Derivation:
    """The derivation for one conflict of ``flat_graph``; ``recipe`` builds the graph again
    at other extents (``instantiate.Recipe``)."""
    d = Derivation(key, conflict.full, tuple(conflict.loops))
    t0 = time.perf_counter()
    try:
        _run(d, flat_graph, recipe, max_budget, rank_cases, t0)
    except Refused as e:
        d.refused = str(e)
        d.recipe_key = recipe.key
    except Exception as e:  # noqa: BLE001 - a bug in the engine rejects the tiling and says so
        d.refused, d.bug = bug(e), True
    d.seconds = time.perf_counter() - t0
    return d


def reference_data(flat) -> tuple:
    """``(cases, cases for the full-extent value's own hole)``: the second with a max by its
    laws where the graph has one (``reference``), else the same list."""
    cases = ref.reference_set(flat)
    return cases, (ref.reference_set(flat, ordered=True) if ref.has_ordered(flat) else cases)


def _run(d, flat_graph, recipe, max_budget, rank_cases, t0):
    full, loops = d.full, d.loops
    looped = looped_dim(recipe, flat_graph, full, loops)
    flat = d.flat = ref.Flat(recipe, flat_graph, full, loops, looped, dtype="float32")
    d.offset = flat.offset
    cases, own_cases = reference_data(flat)
    d.references = cases
    d.cases = [c.label for c in cases]
    d.timings["test data"] = time.perf_counter() - t0
    d.unary = unary_ops(flat_graph, full, loops)
    by_name = {n.name: n for n in flat_graph.nodes}

    # ---- one hole per state: the full-extent value, then the states under it, narrowest
    # first; independent of each other
    order = [full] + sorted(loops, key=lambda a: (cases[0].view("old", a).size, a))
    holes = {}
    for state in order:
        data = own_cases if state == full else cases
        leaves, target, wide, excluded = hole_blocks(data, full, state)
        own = own_op(by_name[state])
        binary = search_module.BINARY + ((own,) if own and own not in search_module.BINARY
                                         else ())
        unary = () if state == full else d.unary
        hole = Hole(state, wide, own, tuple(leaves))
        for budget in range(1, max_budget + 1):
            t1 = time.perf_counter()
            found = search_module.enumerate_updates(state, leaves, target, budget=budget,
                                                    unary=unary, binary=binary,
                                                    cases=len(data), excluded=excluded)
            hole.tried.append(found)
            hole.search = found
            hole.matches = list(found.matches)
            d.budget = max(d.budget, budget)
            if found.matches:
                hole.emittable = emittable_updates(hole, leaves, target, excluded,
                                                   cases=len(data), budget=budget,
                                                   unary=unary, stem=full)
            d.timings[f"search {state} @{budget}"] = time.perf_counter() - t1
            if hole.emittable:
                break
        holes[state] = hole
        d.holes.append(hole)
        if not hole.matches:
            raise Refused(NO_RULE.format(state=state, budget=hole.search.budget))
        if not hole.emittable:
            raise Refused(NO_EMIT.format(state=state, budget=hole.search.budget,
                                         count=len(hole.matches), example=show(hole.matches[0])))

    # ---- ranking of the combinations, replayed in floating point in the program's dtype
    t1 = time.perf_counter()
    kernel = d.kernel = ref.Flat(recipe, flat_graph, full, loops, looped, dtype=recipe.dtype)
    if rank_cases is None:
        from ...runtime.inputs import adversarial_cases

        rank_cases = list(RANK_CASES) + [(RANK_N, c) for c in adversarial_cases(kernel.graph(RANK_N))]
    states = (full, *loops)
    d.ranked, rejected = rank_module.rank(kernel, states, {s: holes[s].emittable for s in states},
                                          rank_cases)
    d.rejected = [(r.text, r.rejected) for r in rejected]
    d.timings["ranking"] = time.perf_counter() - t1
    if not d.ranked:
        raise Refused(NO_REPLAY.format(loops=", ".join(states), case=rejected[0].rejected))
    best = d.ranked[0]
    d.chosen = dict(best.rules)
    d.updates = tuple((s, best.rules[s]) for s in states)


# --------------------------------------------------------------------------------- report


def describe(d: Derivation, out=print, *, timings: bool = True) -> None:
    """The whole derivation, for a log; without ``timings`` it is the same text on every
    run (``report``)."""
    if d.from_store:
        for line in d.report_text.splitlines():
            out(line)
        if timings:
            out(f"(read from the update store and tested again, {d.seconds:.2f} s)")
        return
    out(f"loop: full-extent value {d.full}; states under it {list(d.loops)}; key {d.key[:16]}")
    if d.offset is not None:
        out(f"{d.full} is carried with the constant {d.offset.adder} adds to it: it starts at "
            f"{d.offset.value():g}")
    out(f"unary ops read off the flat graph: {list(d.unary)}; binary: + - * / and each "
        "state's own op")
    if d.cases:
        out(f"test data: {len(d.cases)} cases ({', '.join(d.cases)}), in the field of the "
            "first pass's fingerprint")
    for hole in d.holes:
        own = f", own op {hole.own}" if hole.own else ""
        for s in hole.tried:
            what = ("factors F of a * F + r" if s.family == "rescale"
                    else f"updates over {', '.join(hole.leaves)}")
            out(f"\nhole {hole.state} ({'wide' if hole.wide else 'row'}{own}): {what}, at "
                f"most {s.budget} ops")
            out(f"    formed per level {s.formed} (total {s.visited}), distinct values kept "
                f"per level {s.kept}; sampled {s.elements[0]} of {s.elements[1]} elements")
            out(f"    {s.sampled} match the sample, {len(s.matches)} every element:")
            for e in s.matches:
                emit = "emittable" if emits(e, hole.own, d.full) else "not emittable"
                out(f"      {size(e)} ops  {hole.state}' = {show(e)}  {emit}")
    if d.ranked or d.rejected:
        out(f"\nranking of {len(d.ranked) + len(d.rejected)} combination(s) of emittable "
            "updates (grade, cost, size):")
        for text, why in d.rejected:
            out(f"  REJECTED ({why}): {text}")
        for i, r in enumerate(d.ranked):
            out(f"  #{i} grade={r.grade} cost={r.cost} size={r.size}  {r.text}")
            out("       errors: " + ", ".join(f"{c} {v:.2e}" for c, v in r.errors.items()))
    if d.refused:
        out(f"\nREFUSED: {d.refused}")
    else:
        out("\nchosen: " + "; ".join(f"{k}' = {show(v)}" for k, v in d.updates))
    if timings:
        out("timings (s): " + ", ".join(f"{k} {v:.2f}" for k, v in d.timings.items())
            + f"; total {d.seconds:.2f}")


def report(d: Derivation) -> str:
    """``describe`` without timings: equal for equal derivations."""
    lines = []
    describe(d, lines.append, timings=False)
    return "\n".join(lines)
