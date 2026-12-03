"""The engine on MHA prefill and qknorm attention. CPU only.

``test_search_*`` run the superoptimizer first (marked ``search``). The derivations here
are made by ``engine.run`` itself (no in-process memo, no store), so every list below is
what the search, the tests in the field and the ranking produce now.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

from cleave.ir.ops import ReduceMax
from cleave.ir.update_rule import conflict_key, rescaled, show
from cleave.pipeline import plans
from cleave.pipeline.update import engine, rank
from cleave.pipeline.update.instantiate import Recipe

from ._attention import FACTOR
from ._programs import (MHA, attention, conflicts, derivation, lowered, mha_derivation, qknorm,
                        searched, the_conflict)

ROOT = Path(__file__).resolve().parents[2]
QKNORM = tuple(dict(HQ=64, HKV=8, SQ=4096, SKV=4096, D=128).items())
CANONICAL = "(r + (a * exp((m - m'))))"
QUOTIENT = "(r + (a * (exp(m) / exp(m'))))"
FOLD = ("max", "a", "r")  # the max folds its tile in by its own op


def flash(graphs):
    (graph,) = [g for g in graphs if g.summary().endswith("sum>matmul>div")]
    return graph


def traced(graphs):
    (graph,) = [g for g in graphs if g.summary().endswith("sum>div>matmul")]
    return graph


def mha(max_budget=engine.MAX_BUDGET):
    return mha_derivation(max_budget)


def listed(d):
    """Per hole: ``[(update text, emittable)]`` of every match of its last search."""
    return {h.state: [(show(e), e in h.emittable) for e in h.matches] for h in d.holes}


def updates_of(d):
    """The updates a derivation of a softmax's loop must choose: the max by its own op,
    every state under it rescaled by ``exp(m - m')`` before it adds its tile."""
    return ((d.full, FOLD),) + tuple((acc, rescaled(FACTOR)) for acc in d.loops)


def test_search_mha_prefill_has_one_emittable_update_per_hole_at_4_ops():
    d = mha()
    assert not d.refused, d.refused
    assert engine.MAX_BUDGET == 5
    # every size from 1 up, stopping at the first with an update the loop can emit: the max
    # at 1 op, the states under it at 4 (the budget of 5 is never reached)
    assert d.budget == 4 and [h.search.budget for h in d.holes] == [1, 4, 4]
    # the full-extent value first, then the states under it, narrowest first
    assert [h.state for h in d.holes] == [d.full, "reduction_2_8", "mma_9"]
    assert d.full == "reduce_max_2_5" and set(d.loops) == {"reduction_2_8", "mma_9"}
    assert [h.wide for h in d.holes] == [False, False, True]
    assert [h.own for h in d.holes] == ["max", "add", "add"]
    assert [h.leaves for h in d.holes] == [("a", "r")] + [("a", "r", "m", "m'")] * 2
    # (the search is free-form: the same value spelled with a division is a match as
    # well, and no update a loop can emit in place)
    under = [(CANONICAL, True), ("(r + (a / exp((m' - m))))", False)]
    assert listed(d) == {d.full: [("max(a, r)", True)], **{acc: under for acc in d.loops}}
    for hole in d.holes[1:]:  # nothing smaller reproduces the graph
        assert [(s.budget, len(s.matches)) for s in hole.tried if not s.family] == [
            (1, 0), (2, 0), (3, 0), (4, 2)]
    assert len(d.ranked) == 1 and not d.rejected
    (best,) = d.ranked
    # (size 9: the two rescales, 4 ops each, and the update of the max, 1 op)
    assert (best.grade, best.cost, best.size) == (0, 2, 9)
    assert {s: show(u) for s, u in d.chosen.items()} == {
        d.full: "max(a, r)", **{acc: CANONICAL for acc in d.loops}}
    assert list(d.chosen) == [d.full, *d.loops]
    assert d.updates == updates_of(d)
    record = d.record()
    assert record.updates == d.updates and record.key == d.key
    assert (record.full, record.loops) == (d.full, d.loops)
    assert record.factors() == {acc: FACTOR for acc in d.loops}
    # the test data: every step of every draw, at the first pass's own test sizes
    assert d.cases == [f"draw {s} prefix {p}" for s in (1, 2) for p in (0, 4, 8, 12)]
    (full, row, wide) = d.holes
    assert full.search.elements[1] == row.search.elements[1] == 8 * 20 * 28
    assert wide.search.elements[1] == 8 * 20 * 28 * 44
    assert list(best.errors) == ["normal@32", "normal@4", "large_logits@32", "increasing@32",
                                 "decreasing@32", "last_spike@32", "constant@32", "offset@32"]
    assert best.errors["normal@4"] == 0.0


def _rank_cases(d):
    from cleave.runtime.inputs import adversarial_cases

    return list(engine.RANK_CASES) + [
        (engine.RANK_N, c) for c in adversarial_cases(d.kernel.graph(engine.RANK_N))]


def test_search_mha_prefill_lists_at_budget_5_and_the_ranking_rejects_three():
    """At 5 ops a second factor reproduces the flat graph exactly, ``exp(m) / exp(m')``:
    the same field element. Of the four combinations the three that use it are non-finite
    on ``large_logits @ 32`` (``exp(m')`` overflows at the first tile), and the winner is the
    canonical pair. (``engine.run`` stops at 4 ops, where it has an update to emit; this is
    its own listing and its own ranking, asked for 5.)"""
    d = mha()
    cases, own_cases = engine.reference_data(d.flat)
    choices = {}
    for hole in d.holes:
        data = own_cases if hole.state == d.full else cases
        leaves, target, wide, excluded = engine.hole_blocks(data, d.full, hole.state)
        again = engine.Hole(hole.state, wide, hole.own, tuple(leaves))
        choices[hole.state] = engine.emittable_updates(
            again, leaves, target, excluded, cases=len(data), budget=5,
            unary=() if hole.state == d.full else d.unary, stem=d.full)
    assert {s: [show(u) for u in found] for s, found in choices.items()} == {
        d.full: ["max(a, r)"], **{acc: [CANONICAL, QUOTIENT] for acc in d.loops}}
    states = (d.full, *d.loops)
    ranked, rejected = rank.rank(d.kernel, states, choices, _rank_cases(d))
    assert len(rejected) == 3 and len(ranked) == 1
    for r in rejected:
        assert "(exp(m) / exp(m'))" in r.text and r.rejected.startswith("non-finite") \
            and r.rejected.endswith("on large_logits@32")
    (best,) = ranked
    assert best.text == "; ".join(
        f"{s}' = {'max(a, r)' if s == d.full else CANONICAL}" for s in sorted(states))
    assert best.rules == dict(updates_of(d)) == d.chosen


def test_search_no_repair_is_never_a_rule():
    """``a + r`` (the factor 1, ``m / m``) reproduces a row only where its max does not
    move; random field values always move it."""
    from cleave.pipeline.update.search import agrees, evaluate

    ir, conflict, recipe, key = _mha_setting()
    d = engine.run(ir, conflict, recipe, key=key, max_budget=4)
    assert not d.refused and d.updates == updates_of(d)
    cases, _ = engine.reference_data(d.flat)
    for acc in d.loops:
        leaves, target, _, excluded = engine.hole_blocks(cases, d.full, acc)
        no_repair = evaluate(("add", "r", ("mul", "a", ("div", "m", "m"))), leaves)
        assert (no_repair != target).any()
        assert not agrees(("add", "a", "r"), leaves, target, excluded)
        assert agrees(rescaled(FACTOR), leaves, target, excluded)


def _mha_setting():
    _, graphs = searched(attention, MHA, 11)
    graph = flash(graphs)
    ir = lowered(graph)
    conflict = the_conflict(ir)
    return ir, conflict, Recipe.of(graph), conflict_key(ir, conflict.full, conflict.loops)


def test_search_two_derivations_in_one_process_are_equal():
    _, graphs = searched(attention, MHA, 11)
    one, two = mha(), derivation(flash(graphs))
    assert one is not two
    assert one.updates == two.updates and one.chosen == two.chosen
    assert engine.report(one) == engine.report(two)
    assert "timings" not in engine.report(one)


_CHILD = r"""
import json, sys
from cleave.ir.update_rule import conflict_key
from cleave.pipeline.update import engine
from cleave.pipeline.update.instantiate import Recipe
from tests.update._programs import attention, lowered, searched, the_conflict
from tests.update.test_engine import MHA, flash

_, graphs = searched(attention, MHA, 11)
graph = flash(graphs)
ir = lowered(graph)
c = the_conflict(ir)
d = engine.run(ir, c, Recipe.of(graph), key=conflict_key(ir, c.full, c.loops))
print("RESULT " + json.dumps({"updates": d.updates, "report": engine.report(d)}))
"""


def _derive_in_a_process(cache_root) -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CLEAVE_CACHE_ROOT=str(cache_root),
               PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "python"),
                                           os.environ.get("PYTHONPATH", "")]))
    out = subprocess.run([sys.executable, "-c", _CHILD], cwd=cache_root, env=env,
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-3000:]
    (line,) = [x for x in out.stdout.splitlines() if x.startswith("RESULT ")]
    return json.loads(line[len("RESULT "):])


def test_search_two_derivations_in_two_processes_are_equal(tmp_path):
    """Each process searches and derives from scratch (its own cache root)."""
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    a, b = _derive_in_a_process(first), _derive_in_a_process(second)
    assert a == b
    here = mha()
    assert a["report"] == engine.report(here)
    assert json.loads(json.dumps(here.updates)) == a["updates"]


def test_search_qknorm_flash_form_gets_a_repair_and_the_traced_form_its_reasons():
    """The flash form gets the same updates as MHA; in the traced order no conflict gets a
    repair, and each says which state has no update: the value matmul under the max (it
    reads the finished row sum), and under the row sum that sum itself (what it sums changes
    with the max). ``plans.repair_of`` is what the tiling search asks per conflict.

    The conflicts are the softmax's. The sums of squares of the two norms are none: a tiling
    that walks the normed dim in the score matmul holds those sums whole and its tile maps
    agree, so nothing is asked of the second pass for them."""
    _, graphs = searched(qknorm, QKNORM, None)
    (ir,) = plans.lower(flash(graphs))
    (other,) = plans.lower(traced(graphs))
    by_name = {n.name: n for n in ir.nodes}
    # (one conflict, was three: the sums of squares of the norms were listed with it, and
    # refused)
    (conflict,) = conflicts(ir)
    assert type(by_name[conflict.full]) is ReduceMax and len(conflict.loops) == 2
    record = plans.repair_of(ir, conflict)
    assert (record.full, record.loops) == (conflict.full, conflict.loops)
    assert record.updates == ((conflict.full, FOLD),) + tuple(
        (acc, rescaled(FACTOR)) for acc in conflict.loops)
    assert record.factors() == {acc: FACTOR for acc in conflict.loops}
    assert record.key == conflict_key(ir, conflict.full, conflict.loops)
    (d,) = ir.derivations
    assert not d.refused and d.full == conflict.full and d.updates == record.updates
    assert plans.repair_of(ir, conflict) == record and len(ir.derivations) == 1  # asked once

    # (two conflicts, were four, the norms' two with them: the max, and the row sum under it)
    the_max, the_sum = conflicts(other)
    names = {n.name: type(n).__name__ for n in other.nodes}
    assert (names[the_max.full], names[the_sum.full]) == ("ReduceMax", "ReduceSum")
    assert the_sum.full in the_max.loops and the_sum.loops == the_max.loops[1:]
    (reader,) = the_sum.loops
    assert names[reader] == "Matmul"
    rule = "no update of {} within 5 ops reproduces the flat graph on its prefixes"
    assert plans.repair_of(other, the_max) == rule.format(reader)
    assert plans.repair_of(other, the_sum) == rule.format(the_sum.full)
    assert [(d.full, d.refused) for d in other.derivations] == [
        (the_max.full, rule.format(reader)), (the_sum.full, rule.format(the_sum.full))]


def test_search_qknorm_tests_at_the_first_pass_sizes():
    """The rows of the test data are the first pass's own: its query heads are a multiple of
    its kv heads, and a row of every case is a test."""
    _, graphs = searched(qknorm, QKNORM, None)
    d = derivation(flash(graphs), cls=ReduceMax)
    assert not d.refused, d.refused
    assert d.updates == updates_of(d)
    assert all(d.flat.sizes[s] == s for s in d.flat.sizes)
    assert len(d.cases) == 8
