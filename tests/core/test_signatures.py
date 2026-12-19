"""Multiscale scientific results and bounded construction contracts."""

import csv
import gudhi
import numpy as np
import pytest
import torch
from scipy.sparse import coo_matrix

from petls_pytorch import (
    Alpha,
    Complex,
    LaplacianSizeError,
    MultiscaleSignature,
    PersistentSheafLaplacian,
    Rips,
    dFlag,
    sheaf_simplex_tree,
    trajectory_signatures,
)

SQUARE = [[0, 0], [1, 0], [1, 1], [0, 1]]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mode", ["partial", "full"])
def test_surface_has_correct_persistence_and_exports(tmp_path, device, mode):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    c = Alpha(points=SQUARE, point_labels=list("abcd"), device=device)
    sig = c.multiscale_signature(
        [0, 0.3, 0.4, 0.6],
        dimensions=[1, 0],
        pairing="all",
        positive_modes=4,
        include_participation=True,
        spectral_mode=mode,
    )
    assert isinstance(sig, MultiscaleSignature)
    np.testing.assert_equal(
        sig.surface("betti")[:, :, 0],
        [[0, 0, 0, 0], [np.nan, 1, 1, 0], [np.nan, np.nan, 1, 0], [np.nan, np.nan, np.nan, 0]],
    )
    assert sig.surface("positive_eigenvalues").shape == (4, 4, 2, 4)
    assert sig.betti.shape == (10, 2)
    assert sig.spectral_gaps[4, 0] == pytest.approx(2)
    np.testing.assert_allclose(sig.positive_eigenvalues[4, 0], [2, 2, 4, np.nan], atol=1e-8)
    assert sig.participation[4][1]["total_participation"] == pytest.approx(1)
    assert sig.participation[5][1]["filtration_b"] == 0.4
    assert sig.diagnostics[5][1]["reused_from"] == 4
    tensors = sig.to_torch()
    assert sig.device == c.device
    assert sig.to_torch(device_type="cpu")["betti"].device.type == "cpu"
    assert sig.to_torch(device)["betti"].device == c.device
    assert all(t.device.type == device for t in tensors.values())
    torch.testing.assert_close(
        tensors["positive_eigenvalues"].cpu(),
        torch.from_numpy(sig.positive_eigenvalues),
        equal_nan=True,
    )
    assert sig.to_numpy()["dimensions"].tolist() == [1, 0]
    sig.to_csv(tmp_path / "table.csv")
    with (tmp_path / "table.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 20
    assert float(rows[8]["spectral_gap"]) == pytest.approx(2)
    assert int(rows[8]["dimension"]) == 1
    np.testing.assert_allclose(
        [float(rows[8][f"mode_{i}"]) for i in range(1, 5)], [2, 2, 4, np.nan], atol=1e-8
    )


@pytest.mark.parametrize("pairing", ["ordinary", "successive", "all"])
def test_homology_only_matches_scalar_queries(monkeypatch, pairing):
    c = Alpha(points=SQUARE, weights=[0.1] * 4)
    monkeypatch.setattr(
        c, "positive_spectrum", lambda *a, **k: pytest.fail("Unexpected eigensolve")
    )
    sig = c.multiscale_signature(
        [-0.2, -0.1, 0.2, 0.4, 0.6], dimensions=(0, 1, 2), pairing=pairing, spectral_mode="none"
    )
    assert sig.participation is None
    assert sig.positive_eigenvalues.shape[-1] == 0
    np.testing.assert_equal(
        sig.betti, [[c.persistent_betti(d, a, b) for d in sig.dimensions] for a, b in sig.pairs]
    )


def test_trajectory_streams_weighted_frames():
    consumed = []

    def frames():
        for size in (1, 2, 1):
            consumed.append(size)
            yield np.array(SQUARE) * size

    series = trajectory_signatures(
        frames(),
        iter([0.1, 0.2]),
        dimensions=iter([0, 1]),
        device_type="cpu",
        construction_kwargs={"weights": [0.2] * 4},
    )
    # At 0.1 the loop only exists when the power weights were forwarded.
    first = next(series)
    assert consumed == [1]
    assert first.to_torch()["betti"].device.type == "cpu"
    np.testing.assert_equal(first.betti, [[1, 1], [1, 1]])
    second = next(series)
    assert consumed == [1, 2]
    np.testing.assert_equal(second.betti, [[4, 0], [4, 0]])
    assert np.isnan(second.spectral_gaps).all()
    np.testing.assert_equal(next(series).betti, first.betti)
    with pytest.raises(StopIteration):
        next(series)


def test_trajectory_rejects_competing_device_selections():
    with pytest.raises(TypeError, match="Specify device_type once"):
        next(
            trajectory_signatures(
                [SQUARE], [0], device_type="cpu", construction_kwargs={"device": "auto"}
            )
        )


def test_missing_features_when_persistent_query_exceeds_budget():
    c = Alpha(points=SQUARE, max_matrix_bytes=1, on_oversize="homology_only")
    sig = c.multiscale_signature(
        [0.3, 0.6], dimensions=[1], pairing="all", include_participation=True
    )
    assert np.isnan(sig.spectral_gaps[1, 0])
    assert not sig.participation[1][1]["participation_complete"]
    assert sig.diagnostics[1][1]["calculation_status"] == "homology_only_oversize"


@pytest.mark.parametrize(
    "scales,opts",
    [
        ([], {}),
        ([1, 1], {}),
        ([1, np.nan], {}),
        ([2, 1], {}),
        ([1], {"dimensions": [1, 1]}),
        ([1], {"pairing": "invalid"}),
        ([1], {"positive_modes": 0}),
    ],
)
def test_invalid_signature(scales, opts):
    with pytest.raises(ValueError):
        Alpha(points=SQUARE).multiscale_signature(scales, **opts)


def test_construction_limits_and_sparse_rips():
    with pytest.raises(LaplacianSizeError, match="max_simplices"):
        Rips(points=np.zeros((300, 3)))
    with pytest.raises(LaplacianSizeError, match="max_simplices"):
        Rips(points=SQUARE, threshold=2, max_dim=1, max_simplices=12)
    with pytest.raises(LaplacianSizeError):
        Rips(distances=np.zeros((10, 10)), threshold=2, max_dim=1, max_simplices=12)
    with pytest.raises(ValueError):
        Rips(points=SQUARE, max_simplices=0)
    # The complete bound exceeds the cap, but a graph with a cutoff fits.
    graph = Rips(points=SQUARE, threshold=1, max_dim=2, max_simplices=8)
    assert graph.simplex_count == 8
    assert graph.simplex_count_upper_bound == 15
    assert graph.persistent_betti(1, 1, 1) == 1
    line = Rips(points=[[i, 0] for i in range(100)], threshold=1, max_simplices=200)
    assert line.simplex_count == 199
    full = Rips(points=SQUARE, threshold=2, max_dim=1, max_simplices=None)
    assert full.simplex_count == 14
    assert full.betti_numbers_at(2)[1] == 0


def test_sparse_sheaf_and_flag_construction(tmp_path, monkeypatch):
    t = gudhi.SimplexTree()
    t.insert([0, 1, 2], filtration=0)
    sst = sheaf_simplex_tree(t, {}, lambda *args: 1.0)

    def forbidden(*a, **k):
        pytest.fail("Dense construction")

    monkeypatch.setattr(coo_matrix, "toarray", forbidden)
    c = PersistentSheafLaplacian(sst)
    assert c.filtered_boundaries[2].matrix._nnz() == 3
    path = tmp_path / "path.flag"
    path.write_text(
        "dim 0\n" + "0 " * 10000 + "\ndim 1\n" + "".join(f"{i} {i + 1} 0\n" for i in range(9999))
    )
    graph = dFlag(str(path), max_dim=1)
    assert graph.filtered_boundaries[1].matrix._nnz() == 19998


def test_cache_is_bounded_and_prefixes_reused():
    t = gudhi.SimplexTree()
    for i in range(1, 100):
        t.insert([i - 1, i], filtration=i)
    c = Complex(simplex_tree=t)
    b = c.filtered_boundaries[1]
    coo = b.submatrix_at_filtration(20)
    csr = b.submatrix_at_filtration(20, return_coo=False)
    assert coo.layout == torch.sparse_coo
    assert csr.layout == torch.sparse_csr
    torch.testing.assert_close(coo.to_dense(), csr.to_dense())
    assert b.submatrix_at_filtration(20.25) is coo
    for i in range(1, 99):
        c.get_L_sparse(0, i)
    assert len(b._submatrix_cache) <= 16
    assert 0 < c.cached_submatrix_bytes <= b._cache_limit
    c.clear_cache()
    assert c.cached_submatrix_bytes == 0
    b._cache_limit = 100
    assert b.submatrix_at_filtration(90)._nnz() == 180
    assert c.cached_submatrix_bytes == 0


def test_construction_estimates_and_flag_limit(tmp_path):
    assert Rips.estimate_construction(300)["simplices"] == 19918128985
    assert Rips.estimate_construction(4, 1) == dict(
        simplices=14, boundary_nonzeros=24, boundary_coo_bytes=576
    )
    path = tmp_path / "triangle.flag"
    path.write_text("dim 0\n0 0 0\ndim 1\n0 1 0\n1 2 0\n0 2 0\n")
    with pytest.raises(LaplacianSizeError):
        dFlag(str(path), max_simplices=6)
    with pytest.raises(LaplacianSizeError):
        dFlag(str(path), max_simplices=2)
    graph = dFlag(str(path), max_simplices=7)
    assert graph.simplex_count == 7
    sig = graph.multiscale_signature([0.0, 1.0], dimensions=(0, 1), include_participation=True)
    np.testing.assert_equal(sig.betti, [[1, 0], [1, 0]])
    assert sig.diagnostics[0][0]["betti_source"] == "laplacian_nullity"
    np.testing.assert_allclose(sig.positive_eigenvalues[0, 0, :2], [3, 3])


def test_sparse_expansion_matches_direct_rips():
    points = np.random.default_rng(100).normal(size=(32, 3))
    unguarded = Rips(points=points, max_dim=2, threshold=1.3, max_simplices=None)
    limited = Rips(points=points, max_dim=2, threshold=1.3, max_simplices=unguarded.simplex_count)
    assert limited.simplex_count == unguarded.simplex_count
    assert limited.get_all_filtrations() == unguarded.get_all_filtrations()
    for dim in (0, 1, 2):
        assert limited.spectra(dim, 0.9, 1.3) == pytest.approx(
            unguarded.spectra(dim, 0.9, 1.3), abs=1e-9
        )
