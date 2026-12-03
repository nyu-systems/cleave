"""The derivation store: one entry per loop structure on disk, every stored update tested
again on load (exactly, on the graph's own test data, and in the float replay), a stored
refusal trusted, the key moving with the engine. CPU only; every test has a cache root of
its own.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

import cleave
import cleave.lang as cl
from cleave.ir.ops import ReduceMax
from cleave.ir.update_rule import conflict_key, rescaled
from cleave.pipeline import cache, plans
from cleave.pipeline import update as update_package
from cleave.pipeline.update import engine, reference, store, texts
from cleave.pipeline.update.instantiate import Recipe

from ._attention import FACTOR
from ._programs import _max, flash_rows, identity, lowered, the_conflict

ROOT = Path(__file__).resolve().parents[2]
# (256 columns: a row that one tile holds is never walked, so no tiling shows a conflict)
SHAPES = dict(R=16, C=256, D=8)
FOLD = ("max", "a", "r")  # a max folds its tile in by its own op


def updates_of(conflict) -> tuple:
    """What the engine chooses for a softmax's loop: the max by its own op, every state under
    it rescaled by ``exp(m - m')`` before it adds its tile."""
    return ((conflict.full, FOLD),) + tuple((acc, rescaled(FACTOR)) for acc in conflict.loops)


def as_json(x):
    """``x`` as it is read back from an entry: tuples are lists."""
    return json.loads(json.dumps(x))


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """An empty store and an empty in-process memo."""
    monkeypatch.setattr(update_package, "_DERIVED", {})
    with cleave.Session(cache_root=tmp_path):
        yield tmp_path


def setting(fn=flash_rows, shapes=SHAPES, cls=None):
    graph = identity(fn, shapes)
    ir = lowered(graph)
    return ir, the_conflict(ir, cls), Recipe.of(graph)


def derive_again(ir, conflict, recipe, monkeypatch):
    monkeypatch.setattr(update_package, "_DERIVED", {})
    return update_package.derive(ir, conflict, recipe)


def no_search(monkeypatch):
    def run(*args, **kwargs):
        raise AssertionError("derived again")

    monkeypatch.setattr(engine, "run", run)


def retests(monkeypatch):
    calls = []
    real = store.retest

    def counted(flat_graph, conflict, recipe, updates):
        calls.append(updates)
        return real(flat_graph, conflict, recipe, updates)

    monkeypatch.setattr(store, "retest", counted)
    return calls


def test_a_derivation_is_stored_and_read_back_with_every_update_tested_again(fresh, monkeypatch):
    ir, conflict, recipe = setting()
    first = update_package.derive(ir, conflict, recipe)
    assert not first.refused and not first.from_store
    assert first.updates == updates_of(conflict)
    path = store.path_of(first.key)
    assert path.is_relative_to(cache.root() / "update") and path.parent.name == path.stem[:2]
    entry = json.loads(path.read_text())
    assert set(entry) == {"key", "recipe", "full", "loops", "updates", "refused", "report"}
    assert entry["key"] == first.key == conflict_key(ir, conflict.full, conflict.loops)
    assert entry["recipe"] == "" == first.recipe_key  # a repair holds for the loop structure
    assert (entry["full"], entry["loops"]) == (conflict.full, list(conflict.loops))
    # every state's update, the full-extent value's first
    assert entry["updates"] == [[state, as_json(update)] for state, update in first.updates]
    assert entry["report"] == engine.report(first)
    assert update_package.derive(ir, conflict, recipe) is first  # the in-process memo

    no_search(monkeypatch)
    calls = retests(monkeypatch)
    again = derive_again(ir, conflict, recipe, monkeypatch)
    assert again.from_store and again.updates == first.updates
    assert again.record() == first.record() and again.chosen == dict(first.updates)
    assert calls == [first.updates]
    assert engine.report(again) == entry["report"]


_CHILD = r"""
import json
import cleave
from cleave.pipeline import update
from cleave.pipeline.update import engine, store
from cleave.pipeline.update.instantiate import Recipe
from tests.update._programs import flash_rows, identity, lowered, the_conflict
from tests.update.test_store import SHAPES

def run(*args, **kwargs):
    raise AssertionError("derived again")

engine.run = run
calls = []
real = store.retest
def counted(*args):
    calls.append(1)
    return real(*args)
store.retest = counted
graph = identity(flash_rows, SHAPES)
ir = lowered(graph)
conflict = the_conflict(ir)
d = update.derive(ir, conflict, Recipe.of(graph))
print("RESULT " + json.dumps({"from_store": d.from_store, "updates": d.updates,
                              "refused": d.refused, "retests": len(calls)}))
"""


def test_a_second_process_derives_nothing(fresh):
    ir, conflict, recipe = setting()
    first = update_package.derive(ir, conflict, recipe)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CLEAVE_CACHE_ROOT=str(fresh),
               PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "python"),
                                           os.environ.get("PYTHONPATH", "")]))
    out = subprocess.run([sys.executable, "-c", _CHILD], cwd=fresh, env=env, capture_output=True,
                         text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    (line,) = [x for x in out.stdout.splitlines() if x.startswith("RESULT ")]
    got = json.loads(line[len("RESULT "):])
    assert got == {"from_store": True, "updates": as_json(first.updates), "refused": "",
                   "retests": 1}


E = ["exp", ["sub", "m", "m'"]]


def _rescaled(factor) -> list:
    """``a * factor + r`` as an entry holds it."""
    return ["add", "r", ["mul", "a", factor]]


@pytest.mark.parametrize("state, update", [
    # a state under the max, rescaled by a factor the engine would not choose
    (1, _rescaled(["exp", ["sub", "m'", "m"]])),  # well formed and emittable, reproduces nothing
    (1, _rescaled(["sub", ["add", "a", E], "a"])),  # reads the accumulator: no factor
    (1, _rescaled(["div", ["exp", "m"], ["exp", "m'"]])),  # reproduces, but overflows: never ranked
    (1, _rescaled(5)),  # malformed: no expression at all
    (1, _rescaled("x")),  # malformed: a leaf the update cannot read
    (1, _rescaled(["sqrt", "m"])),  # an op of the search, but no rule of this graph
    (1, _rescaled(["log", "m"])),  # an op the search never forms
    (1, _rescaled(["exp", ["sub", "m", "m'"], "m"])),  # the wrong arity
    # ... or updated in a form no loop emits in place, though it reproduces the graph
    (1, ["add", "r", ["div", "a", ["exp", ["sub", "m'", "m"]]]]),
    # the full-extent value: by another op than its own, and reading a leaf it does not have
    (0, ["add", "a", "r"]),
    (0, ["max", "a", "m"]),
], ids=["wrong", "reads_a", "unstable", "int", "unknown_leaf", "other_op", "unknown_op",
        "arity", "not_in_place", "full_other_op", "full_unknown_leaf"])
def test_a_stored_update_the_engine_would_not_choose_is_derived_again(fresh, monkeypatch,
                                                                      state, update):
    """An update that reproduces nothing, that no loop emits, that the replay rejects or
    that is not an expression at all is a miss -- derived again and overwritten -- never
    the repair, and never a BUG that rejects the loop structure's tilings."""
    ir, conflict, recipe = setting()
    first = update_package.derive(ir, conflict, recipe)
    path = store.path_of(first.key)
    entry = json.loads(path.read_text())
    assert entry["updates"][state][0] == (conflict.full, *conflict.loops)[state]
    entry["updates"][state][1] = update
    path.write_text(json.dumps(entry))
    assert store.load(first.key, ir, conflict, recipe) is None
    runs = []
    real = engine.run

    def counted(*args, **kwargs):
        runs.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(engine, "run", counted)
    again = derive_again(ir, conflict, recipe, monkeypatch)
    assert not again.bug and not again.refused and not again.from_store and runs == [1]
    assert again.updates == first.updates
    assert json.loads(path.read_text())["updates"] == as_json(first.updates)
    assert derive_again(ir, conflict, recipe, monkeypatch).from_store  # the overwrite is read back


def test_the_stored_update_checks_accept_what_the_engine_chooses(fresh):
    ir, conflict, recipe = setting()
    first = update_package.derive(ir, conflict, recipe)
    by_name = {n.name: n for n in ir.nodes}
    own_leaves, loop_leaves = ("a", "r"), ("a", "r", "m", "m'")
    for state, update in first.updates:
        own = engine.own_op(by_name[state])
        leaves = own_leaves if state == conflict.full else loop_leaves
        assert store.well_formed(update, leaves, own) and engine.emits(update, own, conflict.full)
    assert store.retest(ir, conflict, recipe, first.updates)
    assert not store.retest(ir, conflict, recipe, first.updates[::-1])  # the full-extent first
    assert not store.well_formed(("exp", ("sub", "m", "x")), loop_leaves)
    assert not store.well_formed(rescaled(FACTOR), own_leaves, "max")  # m, m' are not its leaves
    assert store.well_formed(FOLD, own_leaves, "max")
    assert not store.well_formed(FOLD, own_leaves, "add")  # the max of another state's op
    assert not store.well_formed(("const", 1.0), loop_leaves)
    assert not store.well_formed((), loop_leaves)


@pytest.mark.parametrize("damage", ["key", "unreadable", "loops"])
def test_an_entry_that_is_not_this_graphs_is_a_miss(fresh, monkeypatch, damage):
    ir, conflict, recipe = setting()
    first = update_package.derive(ir, conflict, recipe)
    path = store.path_of(first.key)
    entry = json.loads(path.read_text())
    if damage == "unreadable":
        path.write_text(path.read_text()[:-7])
    else:
        entry[damage] = "another" if damage == "key" else list(reversed(entry["loops"]))
        path.write_text(json.dumps(entry))
    again = derive_again(ir, conflict, recipe, monkeypatch)
    assert not again.from_store and again.updates == first.updates
    assert json.loads(path.read_text())["key"] == first.key


def traced_rows(x: cl.Tensor["R", "C"], v: cl.Tensor["C", "D"]):
    """The traced order: the value matmul reads the normalized exp."""
    e = cl.exp(x - _max(x))
    return (e / cl.sum(e, -1, keepdim=True)) @ v


def test_a_stored_refusal_is_returned_without_a_search(fresh, monkeypatch):
    ir, conflict, recipe = setting(traced_rows, cls=ReduceMax)
    first = update_package.derive(ir, conflict, recipe)
    assert first.refused.startswith("no update of ")
    # a refusal is kept for this recipe, not for the loop structure
    assert first.recipe_key == recipe.key and not store.path_of(first.key).exists()
    entry = json.loads(store.path_of(first.key, recipe.key).read_text())
    assert entry["refused"] == first.refused and entry["recipe"] == recipe.key
    assert entry["updates"] == []
    no_search(monkeypatch)
    calls = retests(monkeypatch)
    again = derive_again(ir, conflict, recipe, monkeypatch)
    assert again.from_store and again.refused == first.refused and not again.updates
    assert calls == []


def literal_rows(x: cl.Tensor["R", 256], v: cl.Tensor[256, "D"]):
    """``flash_rows`` with its looped dim written as a literal: the loop structure of
    ``flash_rows`` at C=256 (the conflict key has no extents), but nothing to resize."""
    e = cl.exp(x - _max(x))
    return (e @ v) / cl.sum(e, -1, keepdim=True)


def test_a_refusal_of_one_recipe_is_not_another_programs(fresh, monkeypatch):
    """"No test" is a fact about ``literal_rows``' recipe, not about the loop structure it
    shares with ``flash_rows``: neither the memo nor the store hands it to ``flash_rows``,
    which derives its own updates. That repair is the loop structure's, but it cannot be
    tested again on ``literal_rows``' graph (there is no prefix of a literal dim):
    ``literal_rows`` keeps its refusal."""
    lit_ir, lit_conflict, lit = setting(literal_rows, dict(R=16, D=8))
    ir, conflict, recipe = setting()
    key = conflict_key(ir, conflict.full, conflict.loops)
    assert conflict_key(lit_ir, lit_conflict.full, lit_conflict.loops) == key
    assert lit.key != recipe.key
    refusal = update_package.derive(lit_ir, lit_conflict, lit)
    assert refusal.refused == texts.NO_TEST.format(
        full=conflict.full, why="the dim it reduces has no symbol: the graph cannot be built "
        "again on a prefix of it")
    assert refusal.recipe_key == lit.key
    assert store.path_of(key, lit.key).exists() and not store.path_of(key).exists()

    d = update_package.derive(ir, conflict, recipe)  # one process
    assert not d.refused and not d.from_store and d.updates == updates_of(conflict)

    monkeypatch.setattr(update_package, "_DERIVED", {})  # a second: the repair is looked up first
    again = update_package.derive(lit_ir, lit_conflict, lit)
    assert again.from_store and again.refused == refusal.refused  # ... and cannot be tested


def test_each_loop_structure_has_an_entry_of_its_own(fresh, monkeypatch):
    from ._programs import column_average

    settings = [setting(), setting(column_average, dict(H=2, K=64, N=8))]
    firsts = [update_package.derive(*s) for s in settings]
    assert all(not d.refused for d in firsts) and firsts[0].key != firsts[1].key
    paths = [store.path_of(d.key) for d in firsts]
    assert paths[0] != paths[1] and all(p.exists() for p in paths)
    monkeypatch.setattr(update_package, "_DERIVED", {})
    no_search(monkeypatch)
    for s, d in zip(settings, firsts):
        again = update_package.derive(*s)
        assert again.from_store and again.updates == d.updates


def test_the_key_moves_with_the_engine_sources_the_settings_and_the_build(tmp_path, monkeypatch):
    key = "0" * 64
    here = store.path_of(key)
    copies = []
    for p in store.engine_sources():
        copy = tmp_path / p.parent.name / p.name
        copy.parent.mkdir(exist_ok=True)
        shutil.copy(p, copy)
        copies.append(copy)
    assert store.engine_digest(copies) == store.ENGINE_DIGEST
    assert {p.name for p in copies} == {"update_rule.py", "engine.py", "field.py", "search.py",
                                        "rank.py", "reference.py", "instantiate.py", "store.py",
                                        "texts.py", "__init__.py"}
    assert len(copies) == 10 and {p.parent.name for p in copies} == {"ir", "update"}
    copies[3].write_text(copies[3].read_text() + "\n# one more line\n")
    edited = store.engine_digest(copies)
    assert edited != store.ENGINE_DIGEST
    monkeypatch.setattr(store, "ENGINE_DIGEST", edited)
    assert store.path_of(key) != here
    monkeypatch.undo()

    assert store.path_of(key) == here
    monkeypatch.setattr(cache, "build_id", lambda: "another build")
    assert store.path_of(key) != here
    monkeypatch.undo()

    monkeypatch.setattr(reference, "DRAWS", (1, 2, 3))
    assert store.path_of(key) != here


def test_the_process_keeps_a_light_derivation(fresh):
    """What ``derive`` keeps per loop structure has no instances or test data; the report
    reads none of them."""
    ir, conflict, recipe = setting()
    d = update_package.derive(ir, conflict, recipe)
    assert d.flat is None and d.kernel is None and d.references == []
    assert d.holes and all(h.search is not None and h.tried for h in d.holes)
    full = engine.run(ir, conflict, recipe, key=d.key)
    assert full.flat is not None and engine.report(full) == engine.report(d)


def test_the_second_pass_of_a_tiling_reads_the_store(fresh, monkeypatch):
    """``plans.repair_of``, what the tiling search asks for a conflict: the first time it
    derives, a later one in a fresh process (here: memo) reads the repair back."""
    graph = identity(flash_rows, SHAPES)
    (ir,) = plans.lower(graph)
    conflict = the_conflict(ir)
    record = plans.repair_of(ir, conflict)
    (d,) = ir.derivations
    assert not d.from_store and not d.refused and record == d.record()
    no_search(monkeypatch)
    monkeypatch.setattr(update_package, "_DERIVED", {})
    (again,) = plans.lower(graph)
    assert plans.repair_of(again, conflict) == record
    (d2,) = again.derivations
    assert d2.from_store
