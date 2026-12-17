"""
Port of PETLS tests/core/test_base.py to the PyTorch implementation.

Validates that our Laplacian construction (get_down, get_up, get_L) matches
the C++ reference exactly on the small canonical test complex.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.conftest import assert_tensors_close

pytestmark = pytest.mark.parity


# ---------------------------------------------------------------------------
# Construction & data integrity
# ---------------------------------------------------------------------------


def test_get_all_filtrations_matches_reference(small_complex32, ref_small_complex):
    """Vertex births are preserved in addition to higher-dimensional scales."""
    our_filts = small_complex32.get_all_filtrations()
    ref_filts = ref_small_complex.pl.get_all_filtrations()
    assert our_filts == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert set(ref_filts).issubset(our_filts)


# ---------------------------------------------------------------------------
# Laplacian construction — compared against C++ reference
# ---------------------------------------------------------------------------


def test_get_down_matches_reference(small_complex32, ref_small_complex):
    """get_down(1, 5) should match reference exactly."""
    our_down = small_complex32.get_down(1, 5.0).cpu().numpy()
    ref_down = ref_small_complex.pl.get_down(1, 5.0)
    assert_tensors_close(torch.from_numpy(our_down), ref_down, atol=1e-5, rtol=1e-4)


def test_get_up_matches_reference(small_complex32, ref_small_complex):
    """get_up(0, 1, 3) should match reference exactly."""
    our_up = small_complex32.get_up(0, 1.0, 3.0).cpu().numpy()
    ref_up = ref_small_complex.pl.get_up(0, 1.0, 3.0)
    assert_tensors_close(torch.from_numpy(our_up), ref_up, atol=1e-5, rtol=1e-4)


def test_get_L_matches_reference(small_complex32, ref_small_complex):
    """get_L(1, 5, 5) should match reference exactly."""
    our_L = small_complex32.get_L(1, 5.0, 5.0).cpu().numpy()
    ref_L = ref_small_complex.pl.get_L(1, 5.0, 5.0)
    assert_tensors_close(torch.from_numpy(our_L), ref_L, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# Spectra — compared against C++ reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim, a, b", [(0, 1.2, 4.5), (1, 3.0, 4.0)])
def test_spectra_single_query(small_complex32, ref_small_complex, dim, a, b):
    actual = small_complex32.spectra(dim, a, b)
    expected = ref_small_complex.pl.spectra(dim, a, b)
    np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_spectra_allpairs(small_complex32, ref_small_complex):
    # PETLS omits the two nonzero vertex births. Check all shared intervals
    # against PETLS, including nonadjacent scales and the diagonal.
    reference = ref_small_complex.pl.spectra_allpairs()
    actual = {(d, a, b): values for d, a, b, values in small_complex32.spectra(allpairs=True)}
    assert len(reference) == 30
    for dim, a, b, values in reference:
        np.testing.assert_allclose(actual[dim, a, b], values, atol=1e-4)


def test_spectra_request_list(small_complex32, ref_small_complex):
    """spectra(request_list=...) should match reference."""
    req = [[0, 5.0, 6.0], [1, 3.0, 4.0], [2, 5.0, 5.0]]
    our = small_complex32.spectra(request_list=req)
    ref = ref_small_complex.pl.spectra(req)

    assert len(our) == len(ref)
    for o, r in zip(our, ref):
        assert o[0] == r[0]
        assert abs(o[1] - r[1]) < 1e-6
        assert abs(o[2] - r[2]) < 1e-6
        ref_eigs = r[3].tolist() if hasattr(r[3], "tolist") else r[3]
        assert pytest.approx(o[3], abs=1e-4) == ref_eigs


# ---------------------------------------------------------------------------
# Eigenpairs — compared against C++ reference
# ---------------------------------------------------------------------------


def test_eigenpairs_single(small_complex32, ref_small_complex):
    """eigenpairs(0, 5, 6) values should match reference."""
    our_vals, our_vecs = small_complex32.eigenpairs(0, 5.0, 6.0)
    ref_vals, ref_vecs = ref_small_complex.pl.eigenpairs(0, 5.0, 6.0)

    ref_vals_list = ref_vals.tolist() if hasattr(ref_vals, "tolist") else ref_vals
    assert pytest.approx(our_vals, abs=1e-4) == ref_vals_list
    assert our_vecs.shape == tuple(ref_vecs.shape)

    # Verify eigenvector property: L v = lambda v
    L = small_complex32.get_L(0, 5.0, 6.0)
    for i, val in enumerate(our_vals):
        if abs(val) < 1e-4:
            continue  # skip near-zero for numerical stability
        lhs = L @ our_vecs[:, i]
        rhs = val * our_vecs[:, i]
        assert_tensors_close(lhs, rhs, atol=1e-3, rtol=1e-3)


def test_eigenpairs_request_list(small_complex32, ref_small_complex):
    """eigenpairs(request_list=...) should match reference values."""
    req = [[0, 5.0, 6.0], [1, 3.0, 4.0]]
    our = small_complex32.eigenpairs(request_list=req)
    ref = ref_small_complex.pl.eigenpairs(req)

    assert len(our) == len(ref)
    for o, r in zip(our, ref):
        assert o[0] == r[0]
        assert abs(o[1] - r[1]) < 1e-6
        assert abs(o[2] - r[2]) < 1e-6
        ref_eigs = r[3].tolist() if hasattr(r[3], "tolist") else r[3]
        assert pytest.approx(o[3], abs=1e-4) == ref_eigs
        assert o[4].shape == tuple(r[4].shape)


# ---------------------------------------------------------------------------
# Utility methods
# ---------------------------------------------------------------------------


def test_eigenvalues_summarize_matches_reference(small_complex32, ref_small_complex):
    """Against reference on known spectra."""
    ref = ref_small_complex

    test_cases = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 2.0],
        [1.0, 2.0, 3.0],
        [],
    ]
    for eigs in test_cases:
        our_betti, our_lam = small_complex32.eigenvalues_summarize(eigs)
        ref_betti, ref_lam = ref.pl.eigenvalues_summarize(eigs)
        assert our_betti == ref_betti
        assert abs(our_lam - ref_lam) < 1e-6
