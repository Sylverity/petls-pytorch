"""Scientific regression cases with independently known kernels."""

import numpy as np
import pytest
import torch
from scipy import sparse

from petls_pytorch.core import low_modes
from petls_pytorch import Complex, Rips, dFlag, PersistentSheafLaplacian


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [None, torch.float32, torch.float64])
def test_complete_graph_gap_and_participation(dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    graph = Rips(
        points=[[i, 0] for i in range(6)], max_dim=0, threshold=6, device=device, dtype=dtype
    )
    assert graph.dtype == (dtype or torch.float64)
    for mode in ["full", "partial"]:
        summary = graph.topology_summary([0], 6, 6, spectral_mode=mode)
        assert summary["spectral_nullity"][0] == 1
        assert summary["least_nonzero_eigenvalue"][0] == pytest.approx(6, rel=1e-5)
    h = graph.harmonic_participation(0, 6)
    assert h["participation_complete"]
    assert h["total_participation"] == pytest.approx(1, abs=1e-5)
    np.testing.assert_allclose(
        [p["participation"] for p in h["point_participation"]], 1 / 6, atol=1e-6
    )


def test_sparse_exact_nullity_independent_of_output_cap(tmp_path):
    path = tmp_path / "isolated.flag"
    path.write_text("dim 0\n" + "0 " * 40 + "\n")
    graph = dFlag(str(path), max_matrix_rows=10)
    for count in (3, 10, 15):
        graph.set_eigs_algorithm("sparse", count)
        summary = graph.topology_summary([0], 0, 0)
        assert summary["spectral_nullity"][0] == summary["betti"][0] == 40
        assert summary["least_nonzero_eigenvalue"][0] is None
    sheaf = PersistentSheafLaplacian(
        boundaries=[np.diag([0.0] * 30 + [1.0] * 10)],
        filtrations=[[0.0] * 40] * 2,
        max_matrix_rows=5,
    )
    assert sheaf.topology_summary([0])["betti"][0] == 30


def test_truncated_real_kernel_not_reported_as_betti():
    # 40 components with 2 vertices apiece. No independent homology oracle.
    boundary = sparse.kron(sparse.eye(40), np.array([[-1.0], [1.0]]))
    graph = Complex(boundaries=[boundary], filtrations=[[0] * 80, [0] * 40], max_matrix_rows=5)
    result = graph.topology_summary([0])
    assert result["betti"][0] in (None, 40)
    if result["betti"][0] is None:
        assert result["spectral_nullity"][0] is None
        assert 0 < result["nullity_lower_bound"][0] <= 40


def test_adaptive_nullity():
    boundary = sparse.kron(sparse.eye(5), np.diff(np.eye(70), axis=0).T)
    graph = Complex(boundaries=[boundary], filtrations=[[0] * 350, [0] * 345], max_matrix_rows=5)
    graph.set_eigs_algorithm("sparse", 2)
    result = graph.topology_summary([0])
    assert result["betti"][0] == 5
    assert result["least_nonzero_eigenvalue"][0] == pytest.approx(
        2 - 2 * np.cos(np.pi / 70), rel=1e-5
    )


def test_rips_precision_seeded_torus():
    from benchmark.datasets import generate_point_cloud
    from scipy.spatial.distance import pdist

    points = generate_point_cloud("torus", 60, 42)
    cutoff = np.quantile(pdist(points), 0.12)
    for dtype in [torch.float32, torch.float64]:
        graph = Rips(points=points, threshold=cutoff, max_dim=2, dtype=dtype)
        full = graph.topology_summary([0], cutoff, cutoff, spectral_mode="full")
        assert full["spectral_nullity"][0] == 1
        assert full["least_nonzero_eigenvalue"][0] == pytest.approx(0.1649359404, abs=1e-5)
        assert graph.harmonic_participation(0, cutoff)["total_participation"] == pytest.approx(
            1, abs=1e-5
        )


def test_sparse_setting_cannot_truncate_persistent_summary():
    graph = Complex(boundaries=[np.diag([0.0] * 15 + [1.0] * 5)], filtrations=[[0] * 20, [0] * 20])
    graph.set_eigs_algorithm("sparse", 2)
    result = graph.topology_summary([0], 0, 1)
    assert result["betti"][0] == 15
    assert result["least_nonzero_eigenvalue"][0] == pytest.approx(1)


def test_corrupted_dense_basis_fails_audit(monkeypatch):
    graph = Rips(points=[[0], [1], [2]], max_dim=0)
    monkeypatch.setattr(
        graph,
        "_solve_eigenpairs",
        lambda m: (torch.linalg.eigvalsh(m), torch.eye(3, dtype=m.dtype, device=m.device)),
    )
    summary = graph.topology_summary([0], 1, 1, spectral_mode="full")
    assert summary["spectrum_certified"][0] is False
    assert summary["least_nonzero_eigenvalue"][0] is None


def test_unknown_custom_count_and_explicit_tolerance():
    graph = Complex(
        boundaries=[np.diag([0.0, 1.0, 2.0])],
        filtrations=[[0] * 3] * 2,
        eigs_algorithm=lambda m: m.diagonal()[:1],
        zero_rtol=0,
        dtype=torch.float32,
    )
    assert graph.zero_rtol == 0
    summary = graph.topology_summary([0])
    assert summary["betti"][0] is None
    assert summary["calculation_status"][0] == "incomplete_custom_spectrum"


def test_zero_basis_cannot_certify_boundary_only_count(monkeypatch):
    graph = Complex(boundaries=[np.diag([0.0, 1.0])], filtrations=[[0.0, 0.0]] * 2)
    monkeypatch.setattr(
        graph, "_solve_eigenpairs", lambda m: (torch.linalg.eigvalsh(m), torch.zeros_like(m))
    )
    summary = graph.topology_summary([0])
    assert summary["spectrum_certified"][0] is False
    assert summary["least_nonzero_eigenvalue"][0] is None
    assert summary["betti"][0] is None


def test_empty_signature():
    sig = Complex().multiscale_signature([0, 1])
    np.testing.assert_equal(sig.betti, [[0], [0]])
    assert np.isnan(sig.spectral_gaps).all()


def test_repeated_exact_vector_cannot_certify_two_modes(monkeypatch):
    c = Rips(points=[[0], [1], [2]], max_dim=0, threshold=2, max_matrix_rows=2)
    vector = torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64, device=c.device) / np.sqrt(2)

    def duplicate(*args):
        return (
            vector.new_tensor([3.0, 3.0]),
            torch.stack([vector, vector], 1),
            1,
            0.0,
        )

    monkeypatch.setattr(low_modes, "block_lowest", duplicate)
    result = c.positive_spectrum(0, 2, positive_modes=2)
    assert result["least_nonzero_eigenvalue"] is None
    assert [m["quality"] for m in result["positive_modes"]] == ["unavailable"] * 2


def test_resolve_small_physical_mode_in_float64():
    c = Complex(
        boundaries=[np.diag(np.sqrt([5e-7, 1]))], filtrations=[[0, 0]] * 2, dtype=torch.float64
    )
    assert c.nonzero_spectra(0, 0, 0) == pytest.approx([5e-7, 1], abs=1e-12)
