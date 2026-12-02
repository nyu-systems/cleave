"""Every reason a conflict gets no repair, with its text: there is no test (the flat graph
cannot be evaluated on prefixes of the looped dim), no update reproduces the program's own
states, or every one that does fails the float replay; and a bug, which names itself. Each
only rejects the tilings that show the conflict. CPU only.
"""

from collections import Counter

import pytest

pytest.importorskip("torch")

import cleave
import cleave.lang as cl
from cleave.ir.ops import Matmul, ReduceMax, ReduceSum
from cleave.ir.update_rule import Conflict, conflict_key, rescaled
from cleave.pipeline import plans
from cleave.pipeline import update as update_package
from cleave.pipeline.update import engine, field, rank, store, texts
from cleave.pipeline.update import reference as ref
from cleave.pipeline.update.instantiate import Recipe
from cleave.pipeline.update.search import agrees

from ._attention import FACTOR
from ._programs import _max, conflicts, divided_rows, identity, lowered, the_conflict

# (256 columns: a row that one tile holds is never walked, so no tiling shows a conflict)
SHAPES = dict(R=16, C=256, D=8)
FOLD = ("max", "a", "r")  # a max folds its tile in by its own op
CANONICAL = rescaled(FACTOR)


def updates_of(conflict) -> tuple:
    """The repair of a softmax's loop: the max by its own op, every state under it rescaled
    by ``exp(m - m')`` before it adds its tile."""
    return ((conflict.full, FOLD),) + tuple((acc, CANONICAL) for acc in conflict.loops)


def run(graph, ir, conflict, **kw):
    return engine.run(ir, conflict, Recipe.of(graph),
                      key=conflict_key(ir, conflict.full, conflict.loops), **kw)


def refused(fn, shapes=SHAPES, cls=None, **kw):
    """``(flat graph, conflict, derivation)`` of ``fn``'s identity graph."""
    graph = identity(fn, shapes)
    ir = lowered(graph)
    conflict = the_conflict(ir, cls)
    return ir, conflict, run(graph, ir, conflict, **kw)


# ------------------------------------------------------------------------------- programs


def flash_rows_explicit(x: cl.Tensor["R", "C"], v: cl.Tensor["C", "D"]):
    e = cl.exp(x - _max(x))
    return (e @ v) / cl.sum(e, -1, keepdim=True)


def literal_rows(x: cl.Tensor["R", 256], v: cl.Tensor[256, "D"]):
    """The looped dim written as a literal: nothing to build again on a prefix."""
    e = cl.exp(x - _max(x))
    return (e @ v) / cl.sum(e, -1, keepdim=True)


def literal_five(x: cl.Tensor["R", 5], v: cl.Tensor[5, "D"]):
    """A literal looped dim whose extent is the probe's for the first symbol (D: 5)."""
    e = cl.exp(x - _max(x))
    return (e @ v) / cl.sum(e, -1, keepdim=True)


def square_rows(x: cl.Tensor["S", "S"], v: cl.Tensor["S", "D"]):
    """An input that carries the looped dim on two axes: no prefix of the loop is one of it."""
    e = cl.exp(x - _max(x))
    return (e @ v) / cl.sum(e, -1, keepdim=True)


def self_attention(q: cl.Tensor["H", "S", "D"], k: cl.Tensor["H", "S", "D"],
                   v: cl.Tensor["H", "S", "D"]):
    """Queries and keys written with one dim name: the looped symbol also sizes the rows."""
    s = (q @ k.mT) / q.shape[-1] ** 0.5
    e = cl.exp(s - _max(s))
    return (e @ v) / cl.sum(e, -1, keepdim=True)


def traced_rows(x: cl.Tensor["R", "C"], v: cl.Tensor["C", "D"]):
    """The traced order: the value matmul reads the finished row sum."""
    e = cl.exp(x - _max(x))
    return (e / cl.sum(e, -1, keepdim=True)) @ v


def centered_max(x: cl.Tensor["R", "C"], v: cl.Tensor["C", "D"]):
    """``exp(x - max(x - mean(x)))``: the max is taken of a value that depends on the
    prefix through the mean, so it is no running max of the looped dim."""
    e = cl.exp(x - _max(x - cl.mean(x, -1, keepdim=True)))
    return (e @ v) / cl.sum(e, -1, keepdim=True)


def max_of_a_softmax(x: cl.Tensor["R", "C"], v: cl.Tensor["C", "D"]):
    """``g = exp(x - max(exp(x - max(x))))``: ``max(exp(x - max(x)))`` is 1 on every prefix."""
    e = cl.exp(x - _max(x))
    g = cl.exp(x - _max(e))
    return (g @ v) / cl.sum(g, -1, keepdim=True)


def nested_softmax(x: cl.Tensor["R", "C"], v: cl.Tensor["C", "D"]):
    """A softmax of a softmax: what the second one sums changes with the first max."""
    e = cl.exp(x - _max(x))
    f = cl.exp(e - _max(e))
    return (f @ v) / cl.sum(f, -1, keepdim=True)


def column_weighted(v: cl.Tensor["M", "K"], x: cl.Tensor["K", "N"]):
    """``(v @ e) / sum(e, 0)``: the factor of a row of the max lives on the accumulator's
    TRAILING axis."""
    e = cl.exp(x - _max(x, 0))
    return (v @ e) / cl.sum(e, 0, keepdim=True)


def rsqrt_on_the_path(x: cl.Tensor["R", "C"], v: cl.Tensor["C", "D"]):
    p = cl.rsqrt(cl.exp(x - _max(x)))
    return (p @ v) / cl.sum(p, -1, keepdim=True)


def divided_by_an_input(x: cl.Tensor["R", "C"], y: cl.Tensor["R", "C"], v: cl.Tensor["C", "D"]):
    e = cl.exp((x - _max(x)) / y)
    return (e @ v) / cl.sum(e, -1, keepdim=True)


def times_its_max(x: cl.Tensor["R", "C"], v: cl.Tensor["C", "D"]):
    m = _max(x)
    p = cl.exp(x - m) * m
    return (p @ v) / cl.sum(p, -1, keepdim=True)


def max_normalized(x: cl.Tensor["R", "C"], v: cl.Tensor["C", "D"]):
    """``(e @ v) / max(e)``: a max of the scaled value; it cannot be rescaled from zero."""
    e = cl.exp(x - _max(x))
    return (e @ v) / _max(e)


def overflowing(x: cl.Tensor["R", "C"], v: cl.Tensor["C", "D"]):
    """Attention whose output does not fit float16: every rule is non-finite there."""
    e = cl.exp(x - _max(x))
    return (e @ v) / cl.sum(e, -1, keepdim=True) * 60000.0 * 60000.0


# ------------------------------------------------------------------------------- no test


def test_no_test_where_the_looped_dim_has_no_symbol():
    ir, conflict, d = refused(literal_rows, dict(R=16, D=8))
    assert d.refused == texts.NO_TEST.format(
        full=conflict.full, why="the dim it reduces has no symbol: the graph cannot be built "
        "again on a prefix of it")
    assert not d.references and not d.bug and d.recipe_key == Recipe.of(identity(
        literal_rows, dict(R=16, D=8))).key  # the recipe's, not the loop structure's


def test_no_test_where_a_literal_dim_has_a_probes_extent():
    """The probe gives D the extent 5, and the literal looped dim is 5 too: one more
    lowering with another extent for D shows that the dim does not follow it. (Five
    elements have no tiling at all, so none shows the conflict: it is named by hand, the
    max and the two reductions under it.)"""
    from cleave.pipeline.update.reference import probe_looped

    from ._attention import node_of

    graph = identity(literal_five, dict(R=16, D=8))
    ir = lowered(graph)
    conflict = Conflict(node_of(ir, ReduceMax).name,
                        (node_of(ir, Matmul).name, node_of(ir, ReduceSum).name))
    d = run(graph, ir, conflict)
    recipe = Recipe.of(graph)
    assert recipe.looped(ir, conflict.full) is None and probe_looped(recipe, conflict.full) is None
    assert d.refused.startswith(f"{conflict.full} has no test on prefixes") and not d.bug


def test_no_test_where_an_input_carries_the_looped_dim_twice():
    ir, conflict, d = refused(square_rows, dict(S=256, D=8))
    assert d.refused.startswith(
        f"{conflict.full} has no test on prefixes of the dim it reduces: ")
    assert "grows along 2 axes with that dim" in d.refused and not d.bug


def test_no_test_where_the_looped_symbol_also_sizes_the_state():
    """``q, k, v: [H, S, D]``: a prefix of S cuts the queries too, so the state of the loop
    changes shape from one prefix to the next."""
    ir, conflict, d = refused(self_attention, dict(H=4, S=256, D=16))
    assert d.refused.startswith(
        f"{conflict.full} has no test on prefixes of the dim it reduces: ")
    assert "changes shape with the looped dim" in d.refused and not d.bug


def test_no_test_for_an_op_the_field_gives_no_meaning(monkeypatch):
    from cleave.ir.ops import Exp

    field.semantics(next(n for n in lowered(identity(flash_rows_explicit, SHAPES)).nodes))
    monkeypatch.delitem(field._SEMANTICS, Exp)
    ir, conflict, d = refused(flash_rows_explicit)
    assert d.refused.startswith(
        f"{conflict.full} has no test on prefixes of the dim it reduces: ")
    assert "(Exp) has no field semantics" in d.refused and not d.bug


# ------------------------------------------------------------------------------- no rule


@pytest.mark.parametrize("fn, shapes, cls", [
    (traced_rows, SHAPES, ReduceMax),  # the matmul needs the finished row sum
    (column_weighted, dict(M=8, K=256, N=16), None),  # the factor is on another axis
    (divided_by_an_input, SHAPES, None),  # the factor would depend on the input
    (times_its_max, SHAPES, None),  # ... on the max itself, times the exp
    (rsqrt_on_the_path, SHAPES, None),  # ... on half the exponent
    (max_normalized, SHAPES, None),  # a max accumulates under the max
], ids=["traced", "column_weighted", "divided_by_an_input", "times_its_max", "rsqrt", "max_of"])
def test_no_update_reproduces_the_programs_states(fn, shapes, cls):
    ir, conflict, d = refused(fn, shapes, cls)
    assert d.refused.startswith("no update of ") and not d.bug
    state = d.holes[-1].state
    assert state in conflict.loops  # the max has its update; a state under it has none
    assert d.refused == texts.NO_RULE.format(state=state, budget=5)
    assert d.refused == (f"no update of {state} within 5 ops reproduces the flat graph on its "
                         "prefixes")


def _second(fn, shapes):
    """The second conflict of ``fn`` (the max under the first)."""
    graph = identity(fn, shapes)
    ir = lowered(graph)
    conflict = conflicts(ir)[-1]
    assert type(next(n for n in ir.nodes if n.name == conflict.full)) is ReduceMax
    return ir, conflict, run(graph, ir, conflict)


def test_a_rule_is_found_where_one_exists():
    """``exp(x - max(x)) / w``: the factor does not read ``w``."""
    ir, conflict, d = refused(divided_rows)
    assert not d.refused, d.refused
    assert d.updates == updates_of(conflict)


def test_a_max_of_values_the_max_above_it_rescales_has_no_update_of_its_own():
    """``max(exp(x - max(x)))``: what this max is taken over changes with the max above it
    from one prefix to the next, so its value over a prefix and a tile is no function of
    its value over each -- on the test data. (On the reals it is 1 on every prefix; the
    field does not see that, and an update is only taken where it can be tested.) The
    full-extent value's own hole has no match, and the states under it are never asked."""
    ir, conflict, d = _second(max_of_a_softmax, SHAPES)
    assert [h.state for h in d.holes] == [conflict.full] and d.holes[0].matches == []
    assert d.refused == texts.NO_RULE.format(state=conflict.full, budget=5)


# ----------------------------------------------------------------------------- no replay


def _replayed(ir, conflict, d, graph):
    """``rank.rank`` of the softmax repair on ``conflict``, whatever the search said of it:
    ``(ranked, rejected)`` on the engine's own cases."""
    from cleave.runtime.inputs import adversarial_cases

    recipe = Recipe.of(graph)
    kernel = ref.Flat(recipe, ir, conflict.full, conflict.loops, d.flat.looped,
                      dtype=recipe.dtype)
    cases = list(engine.RANK_CASES) + [
        (engine.RANK_N, c) for c in adversarial_cases(kernel.graph(engine.RANK_N))]
    return rank.rank(kernel, (conflict.full, *conflict.loops),
                     {state: [update] for state, update in updates_of(conflict)}, cases)


def test_every_rule_fails_the_replay_where_the_output_does_not_fit():
    ir, conflict, d = refused(overflowing)
    # (the full-extent value is one of the states the text names)
    assert d.refused == texts.NO_REPLAY.format(
        loops=", ".join((conflict.full, *conflict.loops)),
        case="non-finite output on normal@32")


def test_a_max_that_is_no_running_max_has_no_update_and_the_replay_catches_it_too():
    """The field data of the states under it reproduce ``a * exp(m - m')`` (it takes ``m'``
    from the program); the kernel would carry ``max(m, max of the tile)``, which is not the
    program's here. The search says so first: the max is a state like the others, and
    no update over its old value and its value on the tile gives it. The replay, handed
    that carry, still refuses it."""
    ir, conflict, d = _second(centered_max, SHAPES)
    # (the max's own update is searched before anything is replayed)
    assert d.refused == texts.NO_RULE.format(state=conflict.full, budget=5) and not d.bug
    cases, _ = engine.reference_data(d.flat)
    for acc in conflict.loops:
        leaves, target, _, excluded = engine.hole_blocks(cases, conflict.full, acc)
        assert agrees(CANONICAL, leaves, target, excluded)
    ranked, rejected = _replayed(ir, conflict, d, identity(centered_max, SHAPES))
    assert not ranked
    assert [r.rejected for r in rejected] == [
        f"the carried {conflict.full} is not the flat graph's on normal@32"]


def test_the_replay_catches_what_the_field_does_not_see():
    """An exp of an exp reads only the inner exp's residue mod Q, which is 0: in the field
    the second softmax does not depend on the first max, and ``a * exp(m - m')`` reproduces
    it. In floating point it is another value."""
    ir, conflict, d = _second(nested_softmax, SHAPES)
    cases, _ = engine.reference_data(d.flat)
    for acc in conflict.loops:
        leaves, target, _, excluded = engine.hole_blocks(cases, conflict.full, acc)
        assert agrees(CANONICAL, leaves, target, excluded)
    ranked, rejected = _replayed(ir, conflict, d, identity(nested_softmax, SHAPES))
    assert not ranked
    (why,) = [r.rejected for r in rejected]
    assert why.startswith("an output ")
    assert why.endswith(" off the flat graph's, 64x its resolution on normal@32")
    # (the engine does not get as far as the replay: the second max is a state of the
    # loop, and the search finds no update of it)
    assert d.refused == texts.NO_RULE.format(state=conflict.full, budget=5) and not d.bug


# ----------------------------------------------------------------------------------- bug


def test_a_bug_in_the_search_names_itself_and_is_not_kept(monkeypatch, tmp_path):
    def boom(*args, **kwargs):
        raise RuntimeError("boom\nsecond line")

    monkeypatch.setattr(engine.search_module, "enumerate_updates", boom)
    ir, conflict, d = refused(flash_rows_explicit)
    assert d.refused == texts.BUG.format(type="RuntimeError", message="boom")
    assert d.refused == "RuntimeError: boom (a bug in the update search)" and d.bug

    # ... and it never leaves the tiling search: the tilings that show the conflict are
    # rejected, and say why
    monkeypatch.setattr(update_package, "_DERIVED", {})
    graph = identity(flash_rows_explicit, SHAPES)
    with cleave.Session(cache_root=tmp_path):
        (ir,) = plans.lower(graph)
        assert plans.repair_of(ir, conflict) == "RuntimeError: boom (a bug in the update search)"
        reasons = Counter()
        kept = plans._search(ir, 1000, False, None, reasons)
        assert set(reasons) == {
            f"{conflict.full}: RuntimeError: boom (a bug in the update search)"}
        assert all(not cand.conflicts and not cand.repairs for cand in kept)
        key = conflict_key(ir, conflict.full, conflict.loops)
        assert not store.path_of(key).exists()  # never stored
        assert not store.path_of(key, Recipe.of(graph).key).exists()
    assert update_package._DERIVED == {}  # nor kept


def test_a_graph_made_without_a_program_has_no_repair_and_says_why(tmp_path, monkeypatch):
    """A searched graph built by hand, with no program and no symbol map: there is nothing
    to build it again from, and the second pass says so instead of failing."""
    from cleave.pipeline.superopt import SearchedGraph

    graph = identity(flash_rows_explicit, SHAPES)
    bare = SearchedGraph(0, graph.structure, None, False, None)
    monkeypatch.setattr(update_package, "_DERIVED", {})
    with cleave.Session(cache_root=tmp_path):
        (ir,) = plans.lower(bare)
        conflict = the_conflict(ir)
        why = plans.repair_of(ir, conflict)
        assert isinstance(why, str)
        assert why.startswith(f"{conflict.full} has no test on prefixes")
        # kept for this recipe only: the graph with a program (same loop structure) derives
        key, recipe = conflict_key(ir, conflict.full, conflict.loops), Recipe.of(bare)
        assert store.path_of(key, recipe.key).exists() and not store.path_of(key).exists()
        (served,) = plans.lower(graph)
        record = plans.repair_of(served, conflict)
    assert record.updates == updates_of(conflict) and record.key == key
    assert conflict_key(served, conflict.full, conflict.loops) == key
