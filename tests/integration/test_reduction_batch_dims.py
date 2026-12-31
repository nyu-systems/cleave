"""Regression: a reduction keeps the batch dims its input already had.

ColBERT MaxSim is ``(q @ d^T + bias).max(-1).sum(-1)``: q [B, LQ, D], d [B, LD, D]. The max
gives [B, LQ] with B a batch dim. The final sum takes that rank-2 value, and ``ReduceSum``
marked only the dims before the last two as batch, so B lost its batch flag: the sum's
output [B] was not batch. The scheduler then tiled B above 1, put every document in one
block, and the matmul got a batched [B, LQ, LD-step] operand; every candidate was refused
("its tile (8, 32, 32) is stored with 3"). Lowering now passes the producer's batch flags
to the reduction.
"""

import pytest

pytest.importorskip("tilelang")

from cleave.lower import to_ir
from cleave.runtime.compile import build_candidate_code
from cleave.schedule import search_tiling

B, LQ, LD, D = 8, 32, 64, 64


def _t(guid, dims):
    return {"guid": guid, "num_dims": len(dims), "dim": list(dims), "dtype": "float16"}


def _op(op_type, ins, outs, **extra):
    return {"op_type": op_type, "input_tensors": ins, "output_tensors": outs, **extra}


def _maxsim():
    """score[b] = sum_i max_j (q[b, i] . d[b, j] + bias[b, i, j])."""
    q, d, bias = _t(1, (B, LQ, D)), _t(2, (B, LD, D)), _t(3, (B, LQ, LD))
    s, sb, best, score = _t(4, (B, LQ, LD)), _t(5, (B, LQ, LD)), _t(6, (B, LQ, 1)), _t(7, (B, 1, 1))
    return [
        _op("kn_input_op", [], [q]),
        _op("kn_input_op", [], [d]),
        _op("kn_input_op", [], [bias]),
        _op("kn_matmul_op", [q, d], [s], trans_B=True),
        _op("kn_add_op", [s, bias], [sb]),
        _op("kn_reduce_max_2_op", [sb], [best]),
        _op("kn_reduce_sum_1_op", [best], [score]),
        _op("kn_output_op", [score], []),
    ]


def _reductions(ir):
    return {type(n).__name__: n for n in ir.nodes
            if getattr(n, "raxis", None) and type(n).__name__ != "Matmul"}


def test_reduction_keeps_the_batch_dim_of_its_input():
    red = _reductions(to_ir(_maxsim()))
    assert list(red["ReduceMax"].is_batch_dim) == [True, False]
    assert list(red["ReduceSum"].is_batch_dim) == [True]  # was [False]


def test_each_block_takes_one_batch_entry():
    tiles = search_tiling(to_ir(_maxsim()), topk=4)
    assert tiles, "expected at least one tiling candidate"
    for tile in tiles:
        assert list(tile.output_tile) == [1], tile.output_tile
        build_candidate_code(tile)  # refused before the fix
