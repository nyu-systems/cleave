"""The on-disk store of derivations.

One JSON file per loop structure, under ``cache.root() / "update"``, at the digest of

    "update", ENGINE_DIGEST, SETTINGS, the conflict key (``update_rule.conflict_key``)[, recipe key]

(``cache.digest`` mixes in ``SCHEMA`` and ``build_id()``). ``ENGINE_DIGEST`` is a digest of
the engine's own sources (``ir/update_rule.py`` and every module of ``pipeline/update``);
``SETTINGS`` the budget, the test data's steps, draws and sample, the ranking cases and the
field. Content: ``{"key", "recipe", "full", "loops", "updates", "refused", "report"}``;
written atomically.

The loop structure's entry (``recipe`` "") holds a repair; a refusal is stored for the recipe
it was found with (under the conflict key and ``Recipe.key``): another program of the same
loop structure derives its own.

A stored repair is never trusted. On load every update must be one the engine could have
chosen: an expression of the search's ops over its hole's leaves that a loop can emit in
place (``engine.emits``), that reproduces the flat graph at hand on its own test data
(``reference``, as ``search.agrees`` compares them), and whose combination survives the
float replay (``rank``). An update that fails any of these, or makes any of them raise, a
key or recipe that differs from the stored one, or an unreadable file is a miss: the caller
derives and overwrites. A stored refusal is returned as it is (it only rejects tilings).
``BUG`` is never stored.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def engine_sources() -> list:
    """The files the engine's digest is taken over, in a fixed order."""
    return [_HERE.parent.parent / "ir" / "update_rule.py"] + sorted(_HERE.glob("*.py"))


def engine_digest(paths=None) -> str:
    """sha256 over the name and bytes of every engine source."""
    h = hashlib.sha256()
    for p in paths if paths is not None else engine_sources():
        p = Path(p)
        h.update(p.name.encode() + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


ENGINE_DIGEST = engine_digest()


def settings() -> list:
    """Everything outside the sources that a derivation depends on."""
    from . import engine, field, reference, search

    return [engine.MAX_BUDGET, reference.TILE, list(reference.STEPS), list(reference.DRAWS),
            search.ROWS_PER_CASE, search.SAMPLE_COLS, search.PROBE, search.COVER,
            [list(c) for c in engine.RANK_CASES], engine.RANK_N, field.P, field.Q]


def entry_key(record_key: str, recipe_key: str = "") -> str:
    from .. import cache

    parts = [record_key] + ([recipe_key] if recipe_key else [])
    return cache.digest("update", ENGINE_DIGEST, settings(), *parts)


def path_of(record_key: str, recipe_key: str = "") -> Path:
    """The entry of a loop structure (``recipe_key`` ""), or of one recipe's refusal."""
    from .. import cache

    k = entry_key(record_key, recipe_key)
    return cache.root() / "update" / k[:2] / f"{k}.json"


def _tuples(x):
    """An expression read back from JSON: lists become tuples."""
    return tuple(_tuples(y) for y in x) if isinstance(x, list) else x


def save(d) -> Path | None:
    """Write the derivation ``d`` (not a ``BUG``). Returns the path, or None when the store
    cannot be written (the derivation is still served)."""
    from .engine import report

    if d.bug:
        return None
    entry = {"key": d.key, "recipe": d.recipe_key, "full": d.full, "loops": list(d.loops),
             "updates": [[state, update] for state, update in d.updates],
             "refused": d.refused, "report": report(d)}
    try:
        p = path_of(d.key, d.recipe_key)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=p.stem, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(entry, f, sort_keys=True)
        os.replace(tmp, p)
        return p
    except OSError:
        return None


def well_formed(update, leaves, own: str = "") -> bool:
    """Whether ``update`` is an expression of the search's ops (``search.BINARY``, the
    state's own op ``own`` and ``search.UNARY``) over ``leaves`` alone (no constant, no
    other leaf)."""
    from .search import BINARY, UNARY

    if isinstance(update, str):
        return update in leaves
    if not isinstance(update, tuple) or not update:
        return False
    op, *args = update
    arity = 1 if op in UNARY else 2 if op in BINARY or (own and op == own) else None
    return arity == len(args) and all(well_formed(a, leaves, own) for a in args)


def retest(flat_graph, conflict, recipe, updates) -> bool:
    """Whether the stored ``updates`` (``((state, update), ...)``) are ones the engine could
    have chosen for ``flat_graph``: emittable, reproducing its test data, and surviving the
    float replay together."""
    from ...runtime.inputs import adversarial_cases
    from . import engine, rank
    from . import reference as ref
    from .search import agrees

    full, loops = conflict.full, tuple(conflict.loops)
    states = (full, *loops)
    if tuple(state for state, _ in updates) != states:
        return False
    by_name = {n.name: n for n in flat_graph.nodes}
    for state, update in updates:
        own = engine.own_op(by_name[state])
        leaves = ("a", "r") if state == full else ("a", "r", "m", "m'")
        if not well_formed(update, leaves, own) or not engine.emits(update, own, full):
            return False
    looped = engine.looped_dim(recipe, flat_graph, full, loops)
    cases, own_cases = engine.reference_data(ref.Flat(recipe, flat_graph, full, loops, looped))
    for state, update in updates:
        leaves, target, _, excluded = engine.hole_blocks(
            own_cases if state == full else cases, full, state)
        if not agrees(update, leaves, target, excluded):
            return False
    kernel = ref.Flat(recipe, flat_graph, full, loops, looped, dtype=recipe.dtype)
    rank_cases = list(engine.RANK_CASES) + [
        (engine.RANK_N, c) for c in adversarial_cases(kernel.graph(engine.RANK_N))]
    ranked, _ = rank.rank(kernel, states, {s: [u] for s, u in updates}, rank_cases)
    return bool(ranked)


def load(record_key: str, flat_graph, conflict, recipe, recipe_key: str = ""):
    """The stored derivation of ``record_key`` (with ``recipe_key``: that recipe's stored
    refusal), every update tested again on ``flat_graph``; None on a miss."""
    from .engine import Derivation

    try:
        entry = json.loads(path_of(record_key, recipe_key).read_text())
        if (entry["key"] != record_key or entry["recipe"] != recipe_key
                or entry["full"] != conflict.full
                or tuple(entry["loops"]) != tuple(conflict.loops)):
            return None
        updates = tuple((state, _tuples(update)) for state, update in entry["updates"])
        refused, text = str(entry["refused"]), str(entry["report"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    d = Derivation(record_key, conflict.full, tuple(conflict.loops), refused=refused,
                   from_store=True, report_text=text, recipe_key=recipe_key)
    if refused:
        return d
    if recipe_key:  # only refusals are stored for one recipe
        return None
    try:
        if not retest(flat_graph, conflict, recipe, updates):
            return None
    except Exception:  # noqa: BLE001 - a malformed stored update is a miss, not a bug
        return None
    d.updates = updates
    d.chosen = dict(updates)
    return d
