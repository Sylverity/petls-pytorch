"""PETLS-independent tests for core Complex behavior."""

from __future__ import annotations

import pytest
import torch

from petls_pytorch.core.complex import Complex

pytestmark = pytest.mark.native


def test_filtration_list_to_spectra_request(small_complex32):
    filtrations = [0.0, 3.0, 5.0]
    dimensions = [0, 1, 2]
    requests = small_complex32.filtration_list_to_spectra_request(filtrations, dimensions)

    expected_len = (len(filtrations) - 1) * len(dimensions) + len(dimensions)
    assert len(requests) == expected_len
    assert requests[0] == (0, 0.0, 3.0)
    assert requests[-1] == (2, 5.0, 5.0)


@pytest.mark.parametrize("dim, a, b", [(0, 0, 3), (1, 5, 5), (2, 5, 5)])
def test_laplacian_decomposition(small_complex32, dim, a, b):
    up = small_complex32.get_up(dim, a, b)
    down = small_complex32.get_down(dim, a)
    torch.testing.assert_close(small_complex32.get_L(dim, a, b), up + down)
    if dim == 0:
        assert torch.count_nonzero(down) == 0
    if dim == small_complex32.top_dim:
        assert torch.count_nonzero(up) == 0


def test_get_L_beyond_top_dim_is_empty(small_complex32):
    assert small_complex32.get_L(10, 0.0, 1.0).shape == (0, 0)


def test_eigenvalues_summarize(small_complex32):

    betti, least = small_complex32.eigenvalues_summarize([0.0, 0.0, 0.0, 0.0])
    assert (betti, least) == (4, 0.0)

    betti, least = small_complex32.eigenvalues_summarize([0.0, 0.0, 1.5])
    assert betti == 2
    assert least == pytest.approx(1.5)

    betti, least = small_complex32.eigenvalues_summarize([1.0, 2.0, 3.0])
    assert betti == 0
    assert least == pytest.approx(1.0)

    assert small_complex32.eigenvalues_summarize([]) == (0, 0.0)


def test_small_example_data(small_complex32):
    assert small_complex32.top_dim == 2
    assert small_complex32.filtered_boundaries[1].shape == (3, 3)
    assert small_complex32.filtered_boundaries[2].shape == (3, 1)
    assert torch.allclose(
        small_complex32.filtered_boundaries[1].domain_filtrations.cpu(),
        torch.tensor([3.0, 4.0, 5.0], dtype=torch.float64),
    )
    assert torch.allclose(
        small_complex32.filtered_boundaries[1].range_filtrations.cpu(),
        torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64),
    )


@pytest.mark.parametrize(
    "kwargs",
    [{"boundaries": []}, {"filtrations": [[0.0]]}],
)
def test_complex_rejects_partial_boundary_data(kwargs):
    with pytest.raises(ValueError, match="provided together"):
        Complex(**kwargs)


def test_spectral_single_query_rejects_missing_filtration_bound(small_complex32):
    with pytest.raises(ValueError, match="provided together"):
        small_complex32.spectra(dim=0, a=0.0)
