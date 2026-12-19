"""Regression tests for object-local benchmark device and dtype settings."""

from __future__ import annotations

import csv
from dataclasses import replace
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from benchmark.datasets import generate_dataset
from benchmark.runner import BenchmarkResult, BenchmarkRunner, BenchmarkSuiteResult

pytestmark = pytest.mark.benchmark


@pytest.mark.parametrize("complex_type", ["alpha", "rips"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_generate_dataset_passes_device_and_dtype(complex_type, dtype):
    data = generate_dataset(
        name="sphere",
        n_points=12,
        complex_type=complex_type,
        max_dim=1,
        num_filtrations=3,
        package="petls-pytorch",
        device="cpu",
        dtype=dtype,
        rips_threshold_quantile=0.25 if complex_type == "rips" else None,
    )

    assert data["complex"].device == torch.device("cpu")
    assert data["complex"].dtype == getattr(torch, dtype)
    for boundary in data["complex"].filtered_boundaries:
        assert boundary.matrix.dtype == getattr(torch, dtype)
        assert boundary.matrix.device.type == "cpu"
    assert data["metadata"]["device"] == "cpu"
    assert data["metadata"]["dtype"] == dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_alpha_benchmark_honors_cuda_device(tmp_path, monkeypatch):
    data = generate_dataset(
        name="sphere",
        n_points=12,
        complex_type="alpha",
        max_dim=1,
        num_filtrations=3,
        package="petls-pytorch",
        device="cuda",
        dtype="float32",
    )

    assert data["complex"].device.type == "cuda"
    assert data["complex"].dtype == torch.float32

    def forbidden(*args, **kwargs):
        raise AssertionError("Partial benchmark must not construct a full Laplacian")

    monkeypatch.setattr(type(data["complex"]), "get_L", forbidden)
    runner = BenchmarkRunner(
        output_dir=str(tmp_path), algorithm="partial", device="cuda", verbose=False
    )
    results = runner.run_trial(
        dataset_name="sphere", n_points=12, max_dim=1, num_filtrations=3, dims=[0, 1]
    )
    assert results and any(row.filtration_a < row.filtration_b for row in results)
    assert all(not row.failed and not row.skipped for row in results)
    assert all(row.device.startswith("cuda") and row.dtype == "float64" for row in results)
    assert any(row.positive_modes for row in results)


def test_benchmark_dtype_validation(tmp_path):
    with pytest.raises(ValueError, match="dtype"):
        BenchmarkRunner(output_dir=str(tmp_path), dtype="float16")
    with pytest.raises(ValueError, match="dtype"):
        generate_dataset(name="sphere", n_points=4, dtype="float16")


def test_reference_petls_reports_native_dtype_for_metadata_and_skipped_rows(
    monkeypatch,
    tmp_path,
):
    class FakeBoundary:
        def index_of_filtration(self, use_domain, scale):
            return 0

    class FakeReferenceComplex:
        top_dim = 1
        filtered_boundaries = [FakeBoundary(), FakeBoundary()]

        def __init__(self, **kwargs):
            pass

        def get_all_filtrations(self):
            return [0.0, 1.0]

        def set_eigs_Algorithm(self, algorithm):
            pass

    fake_petls = SimpleNamespace(Alpha=FakeReferenceComplex, Rips=FakeReferenceComplex)
    monkeypatch.setitem(sys.modules, "petls", fake_petls)

    data = generate_dataset(
        name="sphere",
        n_points=4,
        max_dim=0,
        num_filtrations=2,
        package="petls",
        dtype="float64",
    )
    assert data["metadata"]["dtype"] == "native"

    runner = BenchmarkRunner(
        output_dir=str(tmp_path),
        package="petls",
        dtype="float64",
        max_matrix_rows=0,
        verbose=False,
    )
    results = runner.run_trial(
        dataset_name="sphere",
        n_points=4,
        max_dim=0,
        num_filtrations=2,
        dims=[0],
        include_final_request=False,
    )
    assert len(results) == 1
    assert results[0].skipped
    assert results[0].dtype == "native"


class _FakeComplex:
    top_dim = 0

    def set_eigs_algorithm(self, algorithm):
        self.algorithm = algorithm


def _fake_dataset(complex_obj):
    return {
        "complex": complex_obj,
        "filtrations": [0.0, 1.0],
        "num_unique_filtrations": 2,
    }


def test_benchmark_records_laplacian_failures_and_reports_them(monkeypatch, tmp_path):
    class FailingLaplacian(_FakeComplex):
        def get_L(self, dim, a, b):
            raise RuntimeError("matrix construction failed")

    monkeypatch.setattr(
        "benchmark.datasets.generate_dataset",
        lambda **kwargs: _fake_dataset(FailingLaplacian()),
    )
    runner = BenchmarkRunner(output_dir=str(tmp_path), verbose=False)
    runner._prepare_backend = lambda package: None

    results = runner.run_trial(
        dataset_name="fake",
        n_points=2,
        max_dim=0,
        dims=[0],
        include_final_request=False,
    )

    assert len(results) == 1
    assert results[0].failed
    assert not results[0].skipped
    assert "matrix construction failed" in results[0].failure_reason
    summary = BenchmarkSuiteResult("failed", results).summary()
    assert summary["num_failed"] == 1
    assert summary["num_completed"] == 0
    assert summary["mean_total_ms"] == 0.0
    BenchmarkSuiteResult("failed", results).print_summary()


def test_benchmark_records_eigensolver_failures(monkeypatch, tmp_path):
    class FailingEigensolver(_FakeComplex):
        def get_L(self, dim, a, b):
            return torch.zeros((2, 2))

        def _solve_eigs(self, matrix):
            raise ValueError("eigensolver failed")

    monkeypatch.setattr(
        "benchmark.datasets.generate_dataset",
        lambda **kwargs: _fake_dataset(FailingEigensolver()),
    )
    runner = BenchmarkRunner(output_dir=str(tmp_path), verbose=False)
    runner._prepare_backend = lambda package: None

    results = runner.run_trial(
        dataset_name="fake",
        n_points=2,
        max_dim=0,
        dims=[0],
        include_final_request=False,
    )

    assert len(results) == 1
    assert results[0].failed
    assert results[0].matrix_rows == 2
    assert "eigensolver failed" in results[0].failure_reason


def test_benchmark_summary_excludes_skipped_and_handles_empty_suite():
    common = dict(
        package="fake",
        dataset="fake",
        n_points=2,
        complex_type="alpha",
        max_dim=0,
        dim=0,
        filtration_a=0.0,
        filtration_b=1.0,
    )
    completed = BenchmarkResult(
        matrix_rows=3, total_time_ms=100.0, complex_build_time_ms=200, **common
    )
    next_request = replace(completed, request_index=1, filtration_b=2.0)
    skipped = BenchmarkResult(matrix_rows=99, skipped=True, **common)
    summary = BenchmarkSuiteResult("mixed", [completed, next_request, skipped]).summary()
    assert summary["num_completed"] == 2
    assert summary["complex_build_time_sec"] == pytest.approx(0.2)
    assert summary["num_skipped"] == 1
    assert summary["mean_total_ms"] == 100.0
    assert summary["max_matrix_rows"] == 99
    assert BenchmarkSuiteResult("empty").summary()["num_trials"] == 0
    BenchmarkSuiteResult("empty").print_summary()


def test_comparison_checks_all_modes_and_keeps_failed_attempt_time():
    from benchmark.compare import validate_results

    reference = BenchmarkResult(
        package="petls-pytorch",
        dataset="fixture",
        n_points=4,
        complex_type="alpha",
        max_dim=1,
        dim=1,
        filtration_a=0.0,
        filtration_b=1.0,
        matrix_rows=4,
        positive_eigenvalues=[1.0, 2.0, 3.0],
        spectral_nullity=1,
    )
    partial = replace(
        reference,
        algorithm="partial",
        spectral_nullity=None,
        positive_modes=[{"value": value, "quality": "certified"} for value in [1, 2, 3]],
    )
    assert validate_results([partial], [reference])["passed"] == 1
    for mismatch in (
        replace(partial, filtration_b=2.0),
        replace(partial, betti=2),
        replace(partial, spectral_nullity=2),
    ):
        assert validate_results([mismatch], [reference])["failed"] == 1, mismatch
    wrong_later_mode = replace(partial, positive_eigenvalues=[1, 2, 4])
    assert validate_results([wrong_later_mode], [reference])["failed"] == 1
    unavailable = replace(
        partial, positive_modes=[{"quality": "certified"}, {"quality": "unavailable"}]
    )
    assert validate_results([unavailable], [reference])["failed"] == 1
    assert (
        validate_results([replace(partial, positive_eigenvalues=[1, 2])], [reference])["failed"]
        == 1
    )
    assert validate_results([], [reference])["failed"] == 1
    assert validate_results([partial, partial], [reference])["failed"] == 1
    null_only = replace(reference, positive_eigenvalues=[], spectral_nullity=4)
    assert validate_results([replace(null_only, algorithm="partial")], [null_only])["passed"] == 1
    failed = replace(partial, failed=True, total_time_ms=250.0)
    summary = BenchmarkSuiteResult("failed", [failed]).summary()
    assert summary["total_time_sec"] == 0
    assert summary["attempted_time_sec"] == 0.25


def test_full_and_partial_benchmarks_keep_matched_requests_and_fields(tmp_path):
    from benchmark.compare import validate_results

    options = dict(dataset_name="sphere", n_points=12, max_dim=1, num_filtrations=3)
    suites = []
    for algorithm in ("eigvalsh", "partial"):
        runner = BenchmarkRunner(
            output_dir=str(tmp_path), algorithm=algorithm, dtype="float64", verbose=False
        )
        suites.append(runner.run_trial(**options))
    full, partial = suites
    assert all(not row.failed and not row.skipped for row in full + partial)
    assert all(row.betti_source == "gudhi_persistence" for row in full + partial)
    assert all(row.total_time_ms >= row.build_time_ms + row.eigs_time_ms for row in full + partial)
    assert validate_results(partial, full)["failed"] == 0


def test_preset_cli_forwards_seed_without_changing_presets(tmp_path, monkeypatch):
    from benchmark.__main__ import PRESETS, main

    observed = []
    monkeypatch.setattr(
        BenchmarkRunner, "run_suite", lambda self, name, configs: observed.extend(configs)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--preset", "standard", "--seed", "17", "--output_dir", str(tmp_path)],
    )
    assert main() == 0
    originals = PRESETS["standard"]["configs"]
    assert observed == [dict(cfg, seed=17) for cfg in originals]
    assert all("seed" not in cfg for cfg in originals)


def test_suite_checkpoints_estimated_and_measured_skips(tmp_path, monkeypatch):
    csv_path = tmp_path / "trial.csv"
    summary_path = tmp_path / "trial_summary.json"

    class Oversized(_FakeComplex):
        def _laplacian_rows(self, dim, a):
            return 3 if a == 0 else 1

        def get_L(self, dim, a, b):
            # The first request must already be on disk before the second build.
            assert a == 1
            assert json.loads(summary_path.read_text())["num_skipped"] == 1
            assert len(csv_path.read_text().splitlines()) == 2
            return torch.zeros((4, 4))

    monkeypatch.setattr(
        "benchmark.datasets.generate_dataset", lambda **kwargs: _fake_dataset(Oversized())
    )
    runner = BenchmarkRunner(output_dir=str(tmp_path), max_matrix_rows=2, verbose=False)
    monkeypatch.setattr(runner, "_prepare_backend", lambda package: None)
    suite = runner.run_suite("trial", [dict(dataset_name="fake", n_points=2, dims=[0])])
    assert [r.matrix_rows for r in suite.results] == [3, 4]
    assert all(r.skipped and r.skip_reason == "matrix_rows>2" for r in suite.results)
    assert suite.results[0].total_time_ms == 0
    assert suite.results[1].total_time_ms == suite.results[1].build_time_ms > 0
    assert json.loads(summary_path.read_text()) == suite.summary()
    with csv_path.open() as stream:
        assert [r["request_index"] for r in csv.DictReader(stream)] == ["1", "2"]
    exported = tmp_path / "export.csv"
    suite.to_csv(str(exported))
    assert exported.read_bytes() == csv_path.read_bytes()


def test_presets_keep_tetrahedra_for_cavity_queries():
    from benchmark.__main__ import PRESETS

    for preset in ("standard", "quick", "large"):
        for config in PRESETS[preset]["configs"]:
            if config["complex_type"] == "alpha":
                assert config["max_dim"] > max(config["dims"]) == 2
    ds = generate_dataset("torus", 40, max_dim=3, num_filtrations=1, filtration_mode="final")
    assert ds["filtrations"] == [ds["all_filtrations"][-1]]
    assert ds["complex"].betti_numbers_at(ds["filtrations"][0])[2] == 0


def test_scientific_benchmark_small(tmp_path):
    from benchmark.science import analytic, directed_graph, repeated_paths

    assert analytic("cpu")["weighted_octahedron"] == "passed"
    assert directed_graph(1, 100)["nonzeros"] == 300
    assert repeated_paths("cpu", 1, 8)["matrix_rows"] == 80


def test_plot_includes_setup_and_rejects_partial_runs(tmp_path):
    from benchmark.plot_comparison import measurements

    row = dict(
        failed_requests=0,
        skipped_requests=0,
        validation_failures=0,
        requests_per_repeat=2,
        validated_requests=6,
        repeat_summaries=[dict(attempted_time_sec=t, complex_build_time_sec=1) for t in (1, 4, 3)],
    )
    results = {
        name: row.copy()
        for name in ("partial_cpu", "eigvalsh_cpu", "partial_cuda", "eigvalsh_cuda")
    }
    data = dict(preset="standard", measured_repeats=3, results=results)
    path = tmp_path / "comparison.json"
    path.write_text(json.dumps(data))
    assert measurements(path)[1].tolist() == [[2, 4, 5]] * 4
    results["partial_cuda"]["validated_requests"] -= 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Incomplete comparison"):
        measurements(path)


def test_small_benchmark_checks_order_and_full_multiplicity(monkeypatch):
    from benchmark import small

    queries = [(0, 0, 1), (0, 1, 1)]
    reference = [[0.0, 2.0, 2.0], [0.0, 2.0, 2.0]]
    batches = [("path", {}, queries, reference)]
    rows = [(*q, list(values)) for q, values in zip(queries, reference, strict=True)]
    obj = SimpleNamespace(device=torch.device("cpu"), spectra=lambda request_list: rows)
    monkeypatch.setattr(small, "generate_dataset", lambda **kwargs: {"complex": obj})
    assert small.measure(batches, "cpu") >= 0
    rows.reverse()
    with pytest.raises(ValueError, match="order"):
        small.measure(batches, "cpu")
    rows.reverse()
    rows[0][3].pop()
    with pytest.raises(AssertionError):
        small.measure(batches, "cpu")
