"""Tests for the flipped top-dimension optimization."""

from __future__ import annotations

import gudhi
import numpy as np
import pytest

from petls_pytorch.core.complex import Complex, LaplacianSizeError


ATOL = 1e-4
RTOL = 1e-3


def test_flipped_optimization_preserves_spectrum_when_matrix_is_smaller():
    boundary = np.array([[-1.0, -1.0, 0.0], [1.0, 0.0, 1.0]])
    complex_ = Complex(
        boundaries=[boundary],
        filtrations=[[0.0, 0.0], [0.0, 0.0, 0.0]],
    )

    regular = complex_.spectra(1, 0.0, 0.0)
    assert complex_.get_L_top_dim_flipped(0.0).shape == (2, 2)
    complex_.flipped = True
    flipped = complex_.spectra(1, 0.0, 0.0)

    np.testing.assert_allclose(regular, flipped, atol=ATOL, rtol=RTOL)


def test_flipped_path_guards_actual_size_and_is_used_only_when_smaller():
    boundary = np.ones((10, 1), dtype=np.float64)
    complex_ = Complex(
        boundaries=[boundary],
        filtrations=[[0.0] * 10, [0.0]],
        max_matrix_rows=5,
    )
    complex_.flipped = True

    estimate = complex_.estimate_laplacian(dim=1, a=0.0)
    assert estimate["peak_rows"] == 1
    with pytest.raises(LaplacianSizeError, match="would have 10 rows"):
        complex_.get_L_top_dim_flipped(0.0)

    assert complex_.spectra(1, 0.0, 0.0) == pytest.approx([10.0])
    complex_.max_matrix_rows = 10
    assert complex_.get_L_top_dim_flipped(0.0).shape == (10, 10)


def test_flipped_does_not_affect_lower_dims(monkeypatch):
    # Six vertices, 15 edges, 20 faces. Both boundaries are wide enough
    # to make flipping tempting, but only the top one has no up term.
    tree = gudhi.SimplexTree()
    tree.insert(list(range(6)), filtration=0)
    tree.prune_above_dimension(2)
    c = Complex(simplex_tree=tree)
    regular = [c.spectra(dim, 0, 0) for dim in (0, 1)]
    c.flipped = True

    def forbidden(*args):
        pytest.fail("A lower-dimensional query used the flipped top boundary")

    monkeypatch.setattr(c, "get_L_top_dim_flipped", forbidden)
    for dim, expected in enumerate(regular):
        np.testing.assert_allclose(c.spectra(dim, 0, 0), expected, atol=ATOL, rtol=RTOL)


def test_partial_spectrum_preserves_true_top_laplacian_nullity_when_flipped():
    """Partial spectra must not gain structural zeros from a flipped matrix."""
    boundary = np.array([[-1.0, -1.0, 0.0], [1.0, 0.0, 1.0]])
    complex_ = Complex(
        boundaries=[boundary],
        filtrations=[[0.0, 0.0], [0.0, 0.0, 0.0]],
    )
    complex_.flipped = True
    complex_.set_eigs_algorithm("sparse", num_eigenvalues=1, eigenvalue_order="SM")

    spectrum = complex_.spectra(dim=1, a=0.0, b=1.0)
    expected_nullity = boundary.shape[1] - np.linalg.matrix_rank(boundary)
    nullity, _ = complex_.eigenvalues_summarize(spectrum)

    assert len(spectrum) == 1
    assert nullity == expected_nullity
