import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_ROOT_IGNORED = {"__pycache__", ".pytest_cache"}
_ROOT_KEY = pytest.StashKey[set]()

# Node-id prefixes (repo-relative path, optionally "::test_name") that get each marker.
# "gpu" means a CUDA device must be visible (the test compiles or runs kernels). Graph
# building, tiling search and codegen run without one (cleave.core.target offline arch).
_MARKERS = {
    "gpu": (
        "tests/graph/handwritten/test_",
        "tests/schedule/end2end/",
        "tests/reference/test_",
        "tests/perf/",
        "tests/test_runtime_tolerance.py",
        "tests/frontend_dynamic/test_paged_pipeline.py::test_compile_end_to_end",
        "tests/pipeline_api/test_e2e.py",
        "tests/pipeline_api/test_split_attention.py::test_gpu_",
        "tests/pipeline_api/test_exact_split_attention.py::test_gpu_",
        "tests/pipeline_api/test_exact_split_rows.py::test_gpu_",
        "tests/runtime/test_run_candidates.py",
        "tests/runtime/test_inter_outputs.py",
        "tests/runtime/test_stored_layout.py::test_gpu_",
        "tests/runtime/test_thread_stacks.py::test_gpu_",
        "tests/graph/apply_tiling/test_carried_loop_gpu.py::test_gpu_",
        "tests/frontend/test_exact_softmax.py::test_gpu_",
        "tests/lower/test_attention_bwd_gpu.py",
        "tests/update/test_repaired_attention.py::test_gpu_",
        "tests/pipeline_api/test_carried_sum_gpu.py",
    ),
    # Not run on GitHub: they skip there where the GPU part starts. New tests that call
    # assert_candidate_compiles_and_runs, or skip without a GPU, belong here or in "gpu".
    "gpu_part": (
        "tests/graph/apply_tiling/test_batched_matmul_splitk_combine.py",
        "tests/graph/apply_tiling/test_batched_matmul_splitk_partial.py",
        "tests/graph/apply_tiling/test_broadcast_over_input.py::test_gpu_",
        "tests/graph/apply_tiling/test_gqa_bhsd.py",
        "tests/graph/apply_tiling/test_matmul.py",
        "tests/graph/apply_tiling/test_matmul_matmul_small_n.py",
        "tests/graph/apply_tiling/test_matmul_softmax.py::test_gpu_",
        "tests/graph/apply_tiling/test_matmul_splitk_combine.py",
        "tests/graph/apply_tiling/test_matmul_splitk_partial.py",
        "tests/graph/apply_tiling/test_mha_bhsd.py",
        "tests/graph/apply_tiling/test_mha_split_combine.py",
        "tests/graph/apply_tiling/test_mha_split_partial.py::test_apply_tiling_",
        "tests/graph/apply_tiling/test_mla_decode_bhsd.py",
        "tests/graph/apply_tiling/test_mqa_bhsd.py",
        "tests/graph/apply_tiling/test_pipelined_slices.py::test_gpu_",
        "tests/graph/apply_tiling/test_reduction_axes.py::test_unlooped_sum_over_a_front_named_axis_validates",
        "tests/graph/apply_tiling/test_reduction_axes.py::test_unlooped_sum_over_a_loops_accumulator_validates",
        "tests/graph/apply_tiling/test_returned_intermediates.py::test_gpu_",
        "tests/graph/apply_tiling/test_rmsnorm_matmul.py",
        "tests/graph/apply_tiling/test_rmsnorm_matmul_split_combine.py::test_apply_tiling_",
        "tests/graph/apply_tiling/test_rmsnorm_matmul_split_partial.py",
        "tests/graph/apply_tiling/test_split_combine_placement.py::test_a_split_combine_with_a_serial_loop_validates",
        "tests/graph/apply_tiling/test_split_combine_placement.py::test_a_pipelined_loop_over_flat_ranges_of_64_bytes_validates",
        "tests/graph/apply_tiling/test_split_combine_placement.py::test_a_split_combine_validates_wherever_its_sums_are_placed",
        "tests/graph/apply_tiling/test_split_combine_placement.py::test_a_split_combine_named_from_the_end_validates",
        "tests/graph/apply_tiling/test_unit_extents.py::test_a_loop_over_a_single_row_block_validates",
        "tests/graph/apply_tiling/test_unit_extents.py::test_a_block_that_computes_one_element_validates",
        "tests/graph/apply_tiling/test_unrelated_reductions.py::test_gpu_",
        "tests/graph/apply_tiling/test_warp_group_operands.py::test_gpu_",
    ),
    "expected": (
        "tests/graph/handwritten/",
        "tests/graph/apply_paging/test_expected_kernels.py",
        "tests/graph/apply_paging/test_split_decode.py",
        "tests/pipeline/",
    ),
    "search": (
        "tests/schedule/",
        "tests/pipeline/",
        "tests/superoptimizer/python/search/",
        "tests/graph/apply_paging/test_searched_tiling.py",
        "tests/demo/test_demos.py::test_search_",
        "tests/frontend/test_exact_softmax.py::test_search_",
        "tests/frontend/test_exact_softmax.py::test_gpu_",
        "tests/frontend/test_softmax_next_to_exp.py::test_search_",
        "tests/graph/apply_tiling/test_carried_loop_gpu.py::test_gpu_",
        "tests/graph/apply_tiling/test_carried_loop_regressions.py::test_search_",
        "tests/graph/apply_tiling/test_carried_loop_split.py::test_search_",
        "tests/graph/apply_tiling/test_batch_axis_reduce.py::test_search_",
        "tests/runtime/test_explicit_softmax_inputs.py::test_search_",
        "tests/lower/test_broadcast_axis.py::test_search_",
        "tests/pipeline_api/test_bind_inputs.py::test_search_",
        "tests/pipeline_api/test_softmax_lowering.py::test_search_",
        "tests/pipeline_api/test_softmax_split.py::test_search_",
        "tests/pipeline_api/test_split_attention.py::test_search_",
        "tests/pipeline_api/test_split_attention.py::test_gpu_",
        "tests/pipeline_api/test_exact_split_attention.py::test_search_",
        "tests/pipeline_api/test_exact_split_attention.py::test_gpu_",
        "tests/pipeline_api/test_exact_split_rows.py::test_search_",
        "tests/pipeline_api/test_exact_split_rows.py::test_gpu_",
        "tests/update/test_repaired_attention.py::test_search_",
        "tests/update/test_repaired_attention.py::test_gpu_",
        "tests/update/test_state_split.py::test_search_",
        "tests/update/test_engine.py::test_search_",
        "tests/update/test_recipes.py::test_search_",
        "tests/update/test_ablation.py::test_search_",
        "tests/update/test_ranking.py::test_search_",
    ),
    "slow": (
        "tests/schedule/end2end/",
        "tests/perf/",
        "tests/superoptimizer/python/search/",
    ),
}
# CPU-only files and tests matched by a gpu prefix above (node-id prefixes too).
_CPU_ONLY = (
    "tests/graph/handwritten/test_expected_codegen.py",
    "tests/reference/test_graph_executor_refs.py",
    "tests/runtime/test_run_candidates.py::test_a_negative_tolerance_is_rejected",
    "tests/runtime/test_run_candidates.py::test_worker_failures_are_classified",
    "tests/schedule/end2end/test_absorbed_reduction.py::test_the_bound_holds",
)


def pytest_addoption(parser):
    parser.addoption("--update-snapshots", action="store_true",
                     help="rewrite tests/pipeline/snapshots from the current code")
    parser.addoption("--update-expected", action="store_true",
                     help="rewrite tests/graph/handwritten/expected_kernels from the current code")


def _gpu_pool():
    """GPUs the xdist workers round-robin over: none if CUDA_VISIBLE_DEVICES is empty,
    else CLEAVE_GPU_POOL (comma-separated), else every device nvidia-smi reports."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not visible.strip():
        return []
    explicit = os.environ.get("CLEAVE_GPU_POOL")
    if explicit:
        return [g.strip() for g in explicit.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
    except Exception:
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def _assign_gpu_for_xdist_worker():
    """Pin each xdist worker (and the candidate processes it spawns) to one GPU, round-robin."""
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker is None or os.environ.get("CLEAVE_XDIST_PINNED") == worker:
        return
    gpus = _gpu_pool()
    if not gpus:
        return
    index = int(worker[2:]) if worker.startswith("gw") and worker[2:].isdigit() else 0
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[index % len(gpus)]
    os.environ["CLEAVE_XDIST_PINNED"] = worker


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers(config):
    """``-n auto`` = one worker per GPU (CLEAVE_WORKERS_PER_GPU packs more); 0 without GPUs."""
    gpus = _gpu_pool()
    if not gpus:
        return 0
    try:
        per_gpu = max(1, int(os.environ.get("CLEAVE_WORKERS_PER_GPU", "1")))
    except ValueError:
        per_gpu = 1
    return len(gpus) * per_gpu


def pytest_configure(config):
    _assign_gpu_for_xdist_worker()


def pytest_collection_modifyitems(config, items):
    root = config.rootpath
    for item in items:
        try:
            rel = item.path.relative_to(root).as_posix()
        except ValueError:
            continue
        _, sep, tail = item.nodeid.partition("::")
        key = f"{rel}{sep}{tail}"
        for name, prefixes in _MARKERS.items():
            if name == "gpu" and key.startswith(_CPU_ONLY):
                continue
            if key.startswith(prefixes):
                item.add_marker(getattr(pytest.mark, name))


@pytest.fixture(autouse=True)
def _validation_context(request, monkeypatch):
    """Every comparison a test logs (``CLEAVE_VALIDATION_LOG``) is filed under the test's
    node id: ``tests._measure_tolerances`` reads the operator off it. The library takes
    the label it is given and knows nothing of the test runner; candidate workers inherit
    it with the environment."""
    monkeypatch.setenv("CLEAVE_VALIDATION_CONTEXT", request.node.nodeid)


def _root_entries():
    return {p.name for p in ROOT.iterdir()} - _ROOT_IGNORED


def pytest_sessionstart(session):
    session.config.stash[_ROOT_KEY] = _root_entries()


def pytest_sessionfinish(session, exitstatus):
    """Tests and library defaults must not write into the repo root (the usual CWD)."""
    if hasattr(session.config, "workerinput"):  # the xdist controller checks once, after all workers
        return
    new = sorted(_root_entries() - session.config.stash.get(_ROOT_KEY, set()))
    if new:
        tw = session.config.get_terminal_writer()
        tw.line()
        tw.line(f"ERROR: the test session wrote into the repo root: {new}", red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
