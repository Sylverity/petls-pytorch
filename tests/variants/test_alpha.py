"""Alpha parity with the C++ PETLS implementation."""

import numpy as np
import pytest
import torch

from petls_pytorch import Alpha
from tests.variants.helpers import (
    OFF_PATH,
    POINTS_4,
    assert_laplacian_spectra,
    assert_spectra_match,
)

pytestmark = pytest.mark.parity


@pytest.fixture
def alpha_pair(reference_petls):
    return Alpha(points=POINTS_4, max_dim=3), reference_petls.Alpha(points=POINTS_4, max_dim=3)


def test_spectra_points_vs_reference(alpha_pair):
    actual, reference = alpha_pair
    assert actual.get_all_filtrations() == pytest.approx(
        reference.pl.get_all_filtrations(), abs=1e-4
    )
    assert_spectra_match(actual.spectra(), reference.spectra())


def test_spectra_off_vs_reference(reference_petls):
    actual = Alpha(filename=OFF_PATH, max_dim=3)
    reference = reference_petls.Alpha(filename=OFF_PATH, max_dim=3)
    assert_spectra_match(actual.spectra(), reference.spectra())


def test_spectra_allpairs_vs_reference(alpha_pair):
    actual, reference = alpha_pair
    rows = actual.spectra(allpairs=True)
    assert len(rows) == 40
    assert_spectra_match(rows, reference.pl.spectra_allpairs())


def test_eigenpairs_values_match(alpha_pair):
    actual, reference = alpha_pair
    values, _ = actual.eigenpairs(1, 0.25, 0.5)
    expected, _ = reference.eigenpairs(1, 0.25, 0.5)
    np.testing.assert_allclose(values, expected, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("max_dim", [1, 2])
def test_max_dim(reference_petls, max_dim):
    actual = Alpha(points=POINTS_4, max_dim=max_dim)
    reference = reference_petls.Alpha(points=POINTS_4, max_dim=max_dim)
    assert actual.top_dim == reference.pl.top_dim == max_dim
    assert_spectra_match(actual.spectra(), reference.spectra())


@pytest.mark.parametrize("method", ["get_L", "get_up", "get_down"])
def test_laplacian_spectra(alpha_pair, method):
    actual, reference = alpha_pair
    assert_laplacian_spectra(actual, reference, method)
    if method == "get_down":
        vertex_down = actual.get_down(0, 0.0)
        assert vertex_down.shape == (len(POINTS_4), len(POINTS_4))
        assert torch.count_nonzero(vertex_down) == 0
