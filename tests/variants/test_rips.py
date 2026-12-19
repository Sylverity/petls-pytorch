"""Rips parity with the C++ PETLS implementation."""

import pytest
import torch

from petls_pytorch import Rips
from tests.variants.helpers import (
    DISTANCES_RECT,
    POINTS_RECT,
    RECT_PATH,
    assert_laplacian_spectra,
    assert_spectra_match,
)

pytestmark = pytest.mark.parity


@pytest.mark.parametrize("threshold", [None, 4.5])
@pytest.mark.parametrize(
    "source",
    [{"points": POINTS_RECT}, {"distances": DISTANCES_RECT}, {"filename": RECT_PATH}],
    ids=["points", "distances", "file"],
)
def test_spectra_vs_reference(reference_petls, threshold, source):
    actual = Rips(**source, max_dim=3, threshold=threshold)
    reference = reference_petls.Rips(**source, max_dim=3, threshold=threshold)
    assert_spectra_match(actual.spectra(), reference.spectra())


@pytest.mark.parametrize("method", ["get_L", "get_down"])
def test_laplacian_spectra(reference_petls, method):
    actual = Rips(points=POINTS_RECT, max_dim=3)
    reference = reference_petls.Rips(points=POINTS_RECT, max_dim=3, threshold=None)
    assert_laplacian_spectra(actual, reference, method)
    if method == "get_down":
        vertex_down = actual.get_down(0, 0.0)
        assert vertex_down.shape == (len(POINTS_RECT), len(POINTS_RECT))
        assert torch.count_nonzero(vertex_down) == 0
