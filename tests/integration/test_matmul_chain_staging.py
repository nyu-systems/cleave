"""Regression: a matmul whose B operand is another matmul's output must read B from shared memory.

For ``a @ (b @ W)`` (e.g. the AlphaFold3 outer product mean), the inner product is a
register fragment. Codegen fed that fragment straight into the second matmul as its B
operand, and TileLang failed on Hopper with a ``Fragment`` layout error for every
candidate (Hopper WGMMA reads B only from shared memory). ``annotate_tinfo`` now stages
such a B operand through shared memory. A computed A operand read untransposed
(attention's P in P @ V) stays in registers.
"""

import re

import pytest

pytest.importorskip("tilelang")

from cleave.lower import to_ir
from cleave.runtime.compile import build_candidate_code
from cleave.schedule import search_tiling

I, S, E, Z = 64, 64, 32, 64


def _t(guid, dims):
    return {"guid": guid, "num_dims": len(dims), "dim": list(dims), "dtype": "float16"}


def _op(op_type, ins, outs, **extra):
    return {"op_type": op_type, "input_tensors": ins, "output_tensors": outs, **extra}


def _chained_matmul():
    """out = a @ (b @ w): the inner matmul's output is the outer matmul's B operand."""
    a, b, w = _t(1, (I, S)), _t(2, (S, E)), _t(3, (E, Z))
    bw, out = _t(4, (S, Z)), _t(5, (I, Z))
    return [
        _op("kn_input_op", [], [a]),
        _op("kn_input_op", [], [b]),
        _op("kn_input_op", [], [w]),
        _op("kn_matmul_op", [b, w], [bw]),
        _op("kn_matmul_op", [a, bw], [out]),
        _op("kn_output_op", [out], []),
    ]


def _operand_scopes(src):
    """(A scope, B scope) of every ukernel_mma call in a generated kernel."""
    def scope(name):
        m = re.search(rf"\b{name} = T\.alloc_(\w+)\(", src)
        return m.group(1) if m else "input"
    return [(scope(a), scope(b)) for a, b in re.findall(r"ukernel_mma_\w+\((\w+), (\w+), \w+\)", src)]


def test_computed_b_operand_is_staged_in_shared_memory():
    tiles = search_tiling(to_ir(_chained_matmul()), topk=4)
    assert tiles, "expected at least one tiling candidate"
    for tile in tiles:
        scopes = _operand_scopes(build_candidate_code(tile))
        assert scopes, "expected matmul calls in the generated kernel"
        assert all(b != "fragment" for _, b in scopes), scopes
