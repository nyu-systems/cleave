"""A sum over a batch axis of a matmul chain is looped in the kernel (CPU).

The outer product mean of AlphaFold-style models is ``((a @ b) @ w).sum(0)``: ``a`` is
``[C, 1, I, S]``, ``b`` is ``[1, J, S, E]``, ``w`` is ``[C, 1, E, Z]``. The sum runs over
``C``, a batch dim of both matmuls. Every tiling of it used to be refused when its kernel
was built ("Expected exactly one launch-axis mapping for iter dim 0"): a batch dim is
launched one per block and has no loop to sum in. The sum is now the loop of the kernel,
one ``c`` per iteration (``ReduceSum`` with ``unit_step``).

When the matmul's own axis ``S`` is stepped below its extent, its loop sits inside the one
over ``c`` (``_nest_loop``), so the slice of ``a[c]`` it reads per step fits in shared
memory at real sizes. In that kernel:

* ``b``, the same for every ``c``, is staged once in front of the loop over ``c`` and the
  loop over ``S`` reads its slices from there, as regions of that buffer;
* the accumulator of the loop over ``c`` is cleared on its first iteration, not in front
  of it (TileLang's warp specialization moves a clear in front of the outer loop into its
  body, and the sum restarted every ``c``);
* the loop over ``c`` is a plain loop, and so is the loop over ``S`` when its matmul reads
  ``A`` transposed (pipelined, both gave wrong numbers on an H200).
"""

import re

import pytest

pytest.importorskip("tilelang")

import cleave.lang as cl
from cleave import pipeline as P
from cleave.frontend import trace
from cleave.pipeline.superopt import GraphSet
from cleave.runtime.compile import _load_main_kernel_from_code, build_candidate_code


def opm(a: cl.Tensor["C", 1, "I", "S"], b: cl.Tensor[1, "J", "S", "E"],
        w: cl.Tensor["C", 1, "E", "Z"]):
    return ((a @ b) @ w).sum(0, keepdim=True)


SHORT = dict(C=8, J=16, I=64, S=64, E=32, Z=64)
LONG = dict(SHORT, S=1024)


def _codes(sizes, topk=8):
    plans = P.schedule(GraphSet.identity(trace(opm, sizes, cl.bf16)), P.ScheduleConfig(topk=topk))
    assert plans, [str(r.error)[:200] for r in plans.refused]
    return [(p.label, build_candidate_code(p.tile)) for p in plans]


def _loops(code):
    return re.findall(r"for i0 in T\.(\w+)\((\d+)", code)


def _macro(code, name):
    start = code.index(f"\ndef {name}(")
    end = code.find("\n@T.", start + 1)
    return code[start:end if end != -1 else len(code)]


@pytest.mark.parametrize("sizes", [SHORT, LONG], ids=["short", "long"])
def test_every_tiling_of_the_outer_product_mean_builds(sizes):
    for label, code in _codes(sizes):
        _load_main_kernel_from_code(code)  # raised ScheduleRejected before
        assert re.search(r"ukernel_reduction_axis0_\w*_unit\d", code), label


def test_the_matmul_axis_is_looped_inside_the_loop_over_c():
    nested = [(label, code) for label, code in _codes(LONG) if len(_loops(code)) == 2]
    assert nested
    for label, code in nested:
        (inner_kind, inner_trip), (outer_kind, outer_trip) = _loops(code)
        assert outer_kind == "serial" and outer_trip == str(LONG["C"]), label
        assert int(inner_trip) * int(re.search(r"rstep=\[(\d+)", label).group(1)) == LONG["S"]


def test_b_is_staged_once_in_front_of_the_loop_over_c():
    for label, code in _codes(LONG):
        if len(_loops(code)) != 2:
            continue
        outer = code[code.rindex("\ndef ", 0, code.index("T.serial(")):code.index("T.serial(")]
        # the whole of b, [S, E], copied into shared memory before the loop over c
        assert re.search(rf"T\.alloc_shared\(\s*\(\s*{LONG['S']},\s*{LONG['E']},\s*\)", outer), label
        # and handed down as regions of that buffer, not as views of their own
        assert not re.search(rf"_S\(\s*\w+\[\s*\d+ \* i0 : \d+ \* i0 \+ \d+, 0 : 0 \+ {LONG['E']}\]",
                             code), label


def test_the_sum_over_c_is_cleared_on_its_first_iteration():
    for label, code in _codes(LONG):
        if len(_loops(code)) != 2:
            continue
        loop = code[code.index("T.serial("):]
        acc = re.search(r"if i0 == 0:\n\s+T\.clear\((\w+)\)", loop)
        assert acc, label
        caller = _macro(code, "main_kernel_iter")
        assert f"T.clear({acc.group(1)})" not in caller, label


def test_search_no_pipelined_inner_loop_reads_a_transposed():
    """The searched graphs compute ``a @ b`` transposed as well (``b^T a^T``)."""
    prog = trace(opm, LONG, cl.bf16)
    so, _, _ = P.resolve_configs(prog, preset=P.get_preset("fast"))
    plans = P.schedule(P.superoptimize(prog, so.replace(max_ops=7)), P.ScheduleConfig(topk=64))
    codes = [(p.label, build_candidate_code(p.tile)) for p in plans]
    transposed = [(label, code) for label, code in codes
                  if len(_loops(code)) == 2 and "_transA" in code]
    assert transposed
    for label, code in transposed:
        for name in re.findall(r"\ndef (\w+)\(", code):
            if "T.Pipelined(" in _macro(code, name) and f"\ndef {name}_iter(" in code:
                assert "_transA" not in _macro(code, f"{name}_iter"), (label, name)
