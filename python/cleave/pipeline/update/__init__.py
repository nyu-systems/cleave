"""Search-derived update rules for reduction conflicts, tested in the first pass's field.

``derive`` is called by ``pipeline.plans`` for a conflict a proposed tiling has
(``schedule.conflicts``: a reduction held whole against a loop that walks its dim, read off
the tiling's tile maps, whatever the ops). It

  1. builds the flat graph again at the first pass's test sizes with the looped dim at a few
     elements (``instantiate.Recipe``) and evaluates it on prefixes of that dim in the field
     of the first pass's fingerprint (``reference``, ``field``): the program's own states,
     ``F(H)`` and ``F(H ++ T)``;
  2. enumerates update expressions for every state of the loop -- the reduction with the
     bigger tile and each reduction that steps under it -- and keeps those that reproduce
     ``F(H ++ T)`` exactly on every element, residue by residue, where neither the test data
     nor the update divides by zero in the field (``search``);
  3. replays every combination of the ones a loop can emit in place in floating point and
     ranks them (``rank``), and
  4. returns a ``Derivation`` whose ``record()`` is the ``Repair``
     (``cleave.ir.update_rule``) the tiling carries; ``apply_tiling`` builds the loop from
     it (``schedule.repair``).

Nothing in here names an op of a program: the ops a candidate may use and the test data
are read off the flat graph. A conflict without a repair rejects the tilings that show it,
with one of the reasons of ``texts`` (no test, no update, no update survives the replay);
``derive`` never raises.

A derivation is made once per conflict (``update_rule.conflict_key``), whatever the tiling
that shows it: in a process (``_DERIVED``) and on disk (``store``, every stored update tested
again on load). The key has no extents and no tiles, so two programs can share it; a repair
holds for both. A refusal is kept under the conflict key AND the recipe's key: another
program of the same loop structure derives its own. A repair of the loop structure is
looked up first.
"""

from __future__ import annotations

import time

from ...ir.update_rule import conflict_key

# conflict_key -> Derivation (a repair), and (conflict_key, Recipe.key) -> Derivation (a
# refusal)
_DERIVED: dict = {}


def derive(flat_graph, obstacle, recipe):
    """The ``Derivation`` for one conflict of ``flat_graph`` (``update_rule.Conflict``), made
    at most once per loop structure (a refusal: once per loop structure and recipe);
    ``recipe`` builds the graph again at other extents."""
    from . import store
    from .engine import run
    from .texts import bug

    t0 = time.perf_counter()
    try:
        key = conflict_key(flat_graph, obstacle.full, tuple(obstacle.loops))
        if key in _DERIVED:
            return _DERIVED[key]
        mine = recipe.key
        if (key, mine) in _DERIVED:
            return _DERIVED[(key, mine)]
        found = store.load(key, flat_graph, obstacle, recipe)
        if found is None:
            found = store.load(key, flat_graph, obstacle, recipe, recipe_key=mine)
        if found is None:
            found = run(flat_graph, obstacle, recipe, key=key)
            store.save(found)
            found = found.light()
        else:
            found.seconds = time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001 - never out of the tiling search: no repair
        from .engine import Derivation

        return Derivation("", obstacle.full, tuple(obstacle.loops), refused=bug(e), bug=True,
                          seconds=time.perf_counter() - t0)
    if not found.bug:
        _DERIVED[(key, found.recipe_key) if found.recipe_key else key] = found
    return found
