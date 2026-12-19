"""Directed flag parity with the C++ PETLS implementation."""

from itertools import pairwise

import numpy as np
import pytest

from petls_pytorch import dFlag
from tests.variants.helpers import CYCLE_PATH, MWE_PATH, assert_laplacian_spectra

pytestmark = pytest.mark.parity


@pytest.mark.parametrize("path", [MWE_PATH, CYCLE_PATH], ids=["mwe", "cycle"])
def test_top_dim_matches_reference(reference_petls, path):
    assert dFlag(path, 3).top_dim == reference_petls.dFlag(path, 3).pl.top_dim


@pytest.mark.parametrize(
    "path, method",
    [(MWE_PATH, "get_L"), (CYCLE_PATH, "get_L"), (MWE_PATH, "get_down")],
    ids=["mwe-L", "cycle-L", "mwe-down"],
)
def test_laplacian_spectra(reference_petls, path, method):
    assert_laplacian_spectra(dFlag(path, 3), reference_petls.dFlag(path, 3), method)


def test_spectra_mwe_matches_reference(reference_petls):
    """PETLS dFlag.spectra crashes, so use its Laplacian as the reference."""
    reference = reference_petls.dFlag(MWE_PATH, 3)
    actual = dFlag(MWE_PATH, 3)
    scales = reference.pl.get_all_filtrations()
    for dim in range(reference.pl.top_dim + 1):
        for a, b in pairwise(scales):
            expected = np.linalg.eigvalsh(reference.get_L(dim, a, b))
            np.testing.assert_allclose(actual.spectra(dim, a, b), expected, atol=1e-4, rtol=1e-3)
