"""Shared inputs and spectral comparisons for variant tests."""

from itertools import pairwise
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
OFF_PATH = str(DATA / "alpha/input")
RECT_PATH = str(DATA / "rips/rect.lower_distance_matrix")
MWE_PATH = str(DATA / "flag/d4-mwe.flag")
CYCLE_PATH = str(DATA / "flag/cycle_no_bdy.flag")

POINTS_4 = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
POINTS_RECT = np.array([[0, 0], [0, 3], [4, 0], [4, 3]])
DISTANCES_RECT = np.array(
    [[0, 0, 0, 0], [3, 0, 0, 0], [4, 5, 0, 0], [5, 4, 3, 0]], dtype=np.float64
)


def assert_spectra_match(actual, expected):
    """Compare every interval once, independent of row order."""
    rows = {(d, a, b): values for d, a, b, values in actual}
    reference = {(d, a, b): values for d, a, b, values in expected}
    assert len(actual) == len(rows) == len(reference) == len(expected)
    assert rows.keys() == reference.keys()
    for key, values in rows.items():
        assert np.shape(values) == np.shape(reference[key]), key
        np.testing.assert_allclose(
            values, reference[key], atol=1e-4, rtol=1e-3, err_msg=f"query {key}"
        )


def assert_laplacian_spectra(actual, reference, method):
    """Compare eigenvalues since PETLS may order the same simplices differently."""
    scales = reference.pl.get_all_filtrations()
    top = reference.pl.top_dim
    if method == "get_down":
        dimensions = range(1, top + 1)
        intervals = [(a,) for a in scales]
    else:
        # PETLS crashes on get_up at the top dimension.
        dimensions = range(top if method == "get_up" else top + 1)
        intervals = list(pairwise(scales))
    for dim in dimensions:
        for interval in intervals:
            expected = np.asarray(getattr(reference, method)(dim, *interval), dtype=np.float64)
            matrix = getattr(actual, method)(dim, *interval).cpu().numpy()
            assert matrix.shape == expected.shape, (dim, interval)
            np.testing.assert_allclose(
                np.linalg.eigvalsh(matrix),
                np.linalg.eigvalsh(expected),
                atol=1e-4,
                rtol=1e-3,
                err_msg=f"{method} at dimension {dim}, scales {interval}",
            )
