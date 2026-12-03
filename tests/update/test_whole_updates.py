"""Every state of a loop is searched whole (``pipeline.update.search`` / ``engine``).

Nothing about an update is given: the full-extent value's own, over its old value ``a`` and
its value on the tile ``r``, and the update of each state under it, over ``a``, ``r`` and the
full-extent value before and after (``m``, ``m'``). What a loop can emit in place is then
read off what was found. CPU only.
"""

import numpy as np
import pytest
import torch

from cleave.ir.ops import Matmul, ReduceSum
from cleave.ir.update_rule import accumulates, factor_of, rescaled, show, size
from cleave.pipeline.update import engine, field, search
from cleave.pipeline.update import reference as ref
from cleave.pipeline.update.instantiate import Recipe

from ._programs import (derivation, flash_attention, identity, l2_normalized, lowered,
                        mean_shifted, sum_normalized, sum_shifted, the_conflict)

ATTENTION = dict(H=4, SQ=64, SKV=256, D=64)
ROWS = dict(R=64, C=256, D=64)
RESCALE = ("exp", ("sub", "m", "m'"))


def holes(fn, shapes, cls=None) -> dict:
    d = derivation(identity(fn, shapes), cls=cls)
    assert not d.refused, d.refused
    return d, {h.state: h for h in d.holes}


def data(fn, shapes):
    """``(conflict, cases, cases of the full-extent value's own hole)`` of ``fn``."""
    graph = identity(fn, shapes)
    ir = lowered(graph)
    conflict = the_conflict(ir)
    recipe = Recipe.of(graph)
    looped = engine.looped_dim(recipe, ir, conflict.full, conflict.loops)
    flat = ref.Flat(recipe, ir, conflict.full, conflict.loops, looped)
    return (ir, conflict, *engine.reference_data(flat))


# --------------------------------------------------------- the full-extent value's own


def test_a_carried_max_is_found_to_be_the_max_of_its_old_value_and_its_tile():
    d, by_state = holes(flash_attention, ATTENTION)
    hole = by_state[d.full]
    assert (hole.own, hole.leaves) == ("max", ("a", "r"))
    assert hole.search.budget == 1  # one op is enough, and is where the search stops
    assert [show(m) for m in hole.matches] == ["max(a, r)"]
    assert hole.emittable == [("max", "a", "r")] and accumulates(hole.emittable[0], "max")
    assert d.updates[0] == (d.full, ("max", "a", "r"))


@pytest.mark.parametrize("fn", [sum_shifted, sum_normalized, l2_normalized])
def test_a_carried_sum_is_found_to_be_its_old_value_plus_its_tile(fn):
    d, by_state = holes(fn, ROWS)
    hole = by_state[d.full]
    assert hole.own == "add" and [show(m) for m in hole.matches] == ["(a + r)"]
    assert d.updates[0] == (d.full, ("add", "a", "r"))


def test_the_full_extent_values_hole_tells_its_candidates_apart():
    """On the data of that hole the tile alone, the old value alone and their sum are all
    wrong for a max, on a large share of the rows: the max moves in some iterations and
    not in others."""
    ir, conflict, _, own_cases = data(flash_attention, ATTENTION)
    leaves, target, wide, excluded = engine.hole_blocks(own_cases, conflict.full, conflict.full)
    assert not wide and sorted(leaves) == ["a", "r"]
    assert search.agrees(("max", "a", "r"), leaves, target, excluded)
    moved = (target != leaves["a"]).mean()
    assert 0.3 < moved < 0.7
    for wrong in ("a", "r", ("add", "a", "r"), ("max", "r", ("add", "a", "r"))):
        assert not search.agrees(wrong, leaves, target, excluded), show(wrong)


# ------------------------------------------------------------- the states under it


def test_an_accumulator_s_update_is_found_without_its_form_being_given():
    """Over ``a, r, m, m'`` with ``+ - * /`` and the graph's ``exp``, exactly two updates of
    at most four ops reproduce the program: the rescale, and the same value written as a
    division. Nothing smaller does."""
    d, by_state = holes(flash_attention, ATTENTION)
    for name in d.loops:
        hole = by_state[name]
        assert (hole.own, hole.leaves) == ("add", ("a", "r", "m", "m'"))
        free = [s for s in hole.tried if not s.family]
        assert [len(s.matches) for s in free] == [0, 0, 0, 2]  # sizes 1 to 4
        assert [show(m) for m in hole.matches] == [
            "(r + (a * exp((m - m'))))", "(r + (a / exp((m' - m))))"]
        assert hole.emittable == [rescaled(RESCALE)]
        assert d.chosen[name] == rescaled(RESCALE) and factor_of(d.chosen[name]) == RESCALE
    # the wide accumulator (the value matmul) and the narrow one (the row sum) are searched
    # alike; the wide one's old value and tile broadcast against the row values m, m'
    by_cls = {type(n): n.name for n in d.flat.graph(4).nodes}
    assert by_state[by_cls[Matmul]].wide and not by_state[by_cls[ReduceSum]].wide


def test_the_emittable_spelling_is_tested_as_spelled():
    """``(x / sum(x)) @ v``: equal values are kept once, so the update is found as
    ``r + m * (a / m')``, which no loop emits. The spelling a loop does emit, one in-place
    multiplication and then the tile, is tested directly and found."""
    d, by_state = holes(sum_normalized, ROWS)
    (name,) = d.loops
    hole = by_state[name]
    assert [show(m) for m in hole.matches] == ["(r + (m * (a / m')))"]
    assert factor_of(hole.matches[0]) is None
    assert [show(u) for u in hole.emittable] == ["(r + (a * (m / m')))"]
    family = [s for s in hole.tried if s.family == "rescale"]
    assert family and family[-1].matches == hole.emittable


def test_an_update_no_small_expression_gives_is_searched_to_the_last_size():
    """A mean shift: the mean over a prefix is not the mean over the row, and no update of
    five ops over the old state, the tile and the two sums repairs that."""
    d = derivation(identity(mean_shifted, ROWS))
    assert d.refused.startswith("no update of ") and "within 5 ops" in d.refused
    failed = d.holes[-1]
    assert [s.budget for s in failed.tried if not s.family] == [1, 2, 3, 4, 5]
    assert failed.matches == [] and d.updates == ()


# ----------------------------------------------------------------- what counts as equal


def test_an_update_must_stay_tested_where_the_target_says_something():
    """Everything computed from an ``exp`` is 0 mod Q, so that residue says nothing about a
    softmax's sums. An update that divides by zero mod P on every element would be compared
    there alone -- and agree with anything. It is no match; one whose divisor is zero only
    by chance still is."""
    ir, conflict, cases, _ = data(flash_attention, ATTENTION)
    rowsum = next(n.name for n in ir.nodes if type(n) is ReduceSum)
    leaves, target, _, excluded = engine.hole_blocks(cases, conflict.full, rowsum)
    assert search.live_residues(target, excluded) == 1  # P only
    real = rescaled(RESCALE)
    assert search.agrees(real, leaves, target, excluded)
    # a (the old sum of exps) is 0 mod Q, so exp(a) is 1 mod P and the divisor 0 mod P
    excused = ("div", "a", ("sub", "m'", ("mul", "m'", ("exp", "a"))))
    got, bits = search.evaluate_zeros(excused, leaves)
    assert (bits & 1).all()
    assert search.equal(np.broadcast_to(got, target.shape), target, excluded,
                        np.broadcast_to(bits, target.shape)).all()
    assert not search.agrees(excused, leaves, target, excluded)
    # exp(m) / exp(m') divides by a value that is 0 mod Q everywhere: Q says nothing here,
    # and the update is fully compared mod P
    quotient = ("add", "r", ("mul", "a", ("div", ("exp", "m"), ("exp", "m'"))))
    assert search.agrees(quotient, leaves, target, excluded)


def test_the_last_size_is_formed_on_a_probe_first_and_finds_the_same():
    ir, conflict, cases, _ = data(flash_attention, ATTENTION)
    rowsum = next(n.name for n in ir.nodes if type(n) is ReduceSum)
    leaves, target, _, excluded = engine.hole_blocks(cases, conflict.full, rowsum)
    kw = dict(cases=len(cases), unary=("exp",), excluded=excluded)
    four = search.enumerate_updates(rowsum, leaves, target, budget=4, **kw)
    five = search.enumerate_updates(rowsum, leaves, target, budget=5, **kw)
    # size 4 is the last level of the first search (probed) and a kept level of the second
    assert four.matches and four.matches == [m for m in five.matches if size(m) <= 4]
    assert five.formed[:4] == four.formed and five.kept[:3] == four.kept[:3]
    assert four.kept[3] == 0  # the last level is tested, not kept


# ------------------------------------------------------------ a max that can be tested


def test_the_ordered_max_has_the_laws_of_a_max_and_no_others():
    g = torch.Generator().manual_seed(0)
    x, y, z = (torch.randint(0, field.PQ, (4096,), generator=g) for _ in range(3))
    c = torch.randint(1, field.PQ, (4096,), generator=g)
    rows = torch.randint(0, field.PQ, (4096, 12), generator=g)
    mx, red = field.maximum, field.ordered_max
    assert sorted(field.RANK.tolist()) == list(range(field.PQ))  # a total order: no ties
    assert torch.equal(mx(x, y), mx(y, x))
    assert torch.equal(mx(mx(x, y), z), mx(x, mx(y, z)))
    assert torch.equal(mx(x, x), x)
    assert torch.equal(mx(torch.full_like(x, field.BOTTOM), x), x)
    assert torch.equal(red(rows, 1), mx(red(rows[:, :8], 1), red(rows[:, 8:], 1)))
    assert torch.equal(red(rows, 1), red(rows.flip(1), 1))
    # nothing an order on the reals would add: a shift or a scale moves the max freely
    shifted = (red((rows + c[:, None]) % field.PQ, 1) == (red(rows, 1) + c) % field.PQ).sum()
    scaled = (red((rows * c[:, None]) % field.PQ, 1) == (red(rows, 1) * c) % field.PQ).sum()
    assert shifted < 4096 // 4 and scaled < 4096 // 4


def test_the_hash_of_the_first_pass_cannot_test_a_max_growing():
    """Under the first pass's own max (a hash of the slice) the max of a prefix and a tile
    is no function of the two maxes: the hole has no match at all. That data stays what
    the states under the max are tested on, where the two values are independent."""
    ir, conflict, cases, own_cases = data(flash_attention, ATTENTION)
    leaves, target, _, excluded = engine.hole_blocks(cases, conflict.full, conflict.full)
    assert not search.agrees(("max", "a", "r"), leaves, target, excluded)
    found = search.enumerate_updates(conflict.full, leaves, target, cases=len(cases),
                                     budget=2, binary=search.BINARY + ("max",),
                                     excluded=excluded)
    assert found.matches == []
    assert cases is not own_cases
    old, new = (ref.block(cases, part, conflict.full) for part in ("old", "new"))
    assert (old != new).mean() > 0.99  # never the same value twice


def test_a_graph_without_a_max_has_one_set_of_test_data():
    _, _, cases, own_cases = data(sum_shifted, ROWS)
    assert own_cases is cases
