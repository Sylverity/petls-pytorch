"""PETLS-independent behavior of Alpha, Rips and directed flag complexes."""

from itertools import pairwise

import pytest
import torch

from petls_pytorch import Alpha, Rips, dFlag
from tests.variants.helpers import (
    CYCLE_PATH,
    DISTANCES_RECT,
    MWE_PATH,
    OFF_PATH,
    POINTS_4,
    POINTS_RECT,
    assert_spectra_match,
)

pytestmark = pytest.mark.native


def test_alpha_points_and_off_agree():
    points = Alpha(points=POINTS_4, max_dim=3)
    off = Alpha(filename=OFF_PATH, max_dim=3)
    assert_spectra_match(points.spectra(), off.spectra())


def test_alpha_native_validation_and_request_list():
    with pytest.raises(ValueError, match="requires filename or point set"):
        Alpha()

    requests = [(0, 0.25, 0.5), (1, 0.25, 0.5)]
    result = Alpha(points=POINTS_4, max_dim=3).spectra(request_list=requests)
    assert [(dim, a, b) for dim, a, b, _ in result] == requests


def test_alpha_native_eigenvectors_satisfy_the_laplacian_equation():
    complex_ = Alpha(points=POINTS_4, max_dim=3)
    values, vectors = complex_.eigenpairs(1, 0.25, 0.5)
    assert len(values) == 3
    laplacian = complex_.get_L(1, 0.25, 0.5)
    torch.testing.assert_close(
        laplacian @ vectors, vectors * vectors.new_tensor(values), atol=1e-4, rtol=1e-3
    )


@pytest.mark.parametrize("constructor, points", [(Alpha, POINTS_4), (Rips, POINTS_RECT)])
def test_laplacian_is_up_plus_down(constructor, points):
    complex_ = constructor(points=points, max_dim=3)
    for a, b in pairwise(complex_.get_all_filtrations()):
        for dim in range(complex_.top_dim + 1):
            torch.testing.assert_close(
                complex_.get_L(dim, a, b),
                complex_.get_up(dim, a, b) + complex_.get_down(dim, a),
                atol=1e-4,
                rtol=1e-3,
            )


def test_rips_native_distance_inputs_agree():
    with pytest.raises(ValueError, match="requires filename, point set, or distance matrix"):
        Rips()

    points = Rips(points=POINTS_RECT, max_dim=3)
    distances = Rips(distances=DISTANCES_RECT, max_dim=3)
    assert_spectra_match(points.spectra(), distances.spectra())
    scales = points.get_all_filtrations()
    for a, b in [(scales[0], scales[1]), (scales[-2], scales[-1])]:
        up = points.get_up(points.top_dim, a, b)
        assert up.shape[0] == up.shape[1]
        assert torch.allclose(up, torch.zeros_like(up))


@pytest.mark.parametrize("path", [MWE_PATH, CYCLE_PATH], ids=["mwe", "cycle"])
def test_directed_filtration_and_laplacian_terms(path):
    graph = dFlag(path, max_dim=3)
    scales = sorted({t for values in graph.simplex_filtrations for t in values})
    assert graph.get_all_filtrations() == pytest.approx(scales)
    top = graph.top_dim
    for a, b in [*pairwise(scales), (scales[-1], scales[-1])]:
        for dim in range(top + 1):
            up = graph.get_up(dim, a, b)
            torch.testing.assert_close(
                graph.get_L(dim, a, b), up + graph.get_down(dim, a), atol=1e-4, rtol=1e-3
            )
            if dim == top:
                rows = sum(t <= a for t in graph.simplex_filtrations[top])
                assert up.shape == (rows, rows)
                assert torch.count_nonzero(up) == 0
