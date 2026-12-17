"""Focused API behavior that complements numerical PETLS parity tests."""

from itertools import combinations_with_replacement

import numpy as np
import pytest
import torch

import petls_pytorch


@pytest.fixture
def small_complex(small_boundaries, small_filtrations):
    return petls_pytorch.Complex(small_boundaries, small_filtrations)


@pytest.mark.parametrize("method", ["spectra", "eigenpairs"])
def test_allpairs_covers_every_interval_once(small_complex, method):
    expected = [
        (dim, a, b) for a, b in combinations_with_replacement(range(6), 2) for dim in range(3)
    ]
    rows = getattr(small_complex, method)(allpairs=True)
    assert isinstance(rows, list)
    assert [tuple(row[:3]) for row in rows] == expected
    for dim, a, b, values, *extra in rows:
        assert isinstance(dim, int)
        assert isinstance(values, list)
        np.testing.assert_allclose(values, small_complex.spectra(dim, a, b), atol=1e-10)
        if method == "eigenpairs":
            (vectors,) = extra
            assert isinstance(vectors, torch.Tensor)
            assert vectors.shape == (len(values), len(values))
            matrix = small_complex.get_L(dim, a, b)
            torch.testing.assert_close(matrix @ vectors, vectors * vectors.new_tensor(values))
        else:
            assert not extra


def test_print_boundaries_includes_every_dimension(small_complex, capsys):
    """print_boundaries is exposed and prints boundary information."""
    small_complex.print_boundaries()
    captured = capsys.readouterr()
    assert all(f"d_{dim}" in captured.out for dim in range(3))


def test_profile_wrap_up():
    """Profile.wrap_up records one computation and computes Betti/λ."""
    profile = petls_pytorch.Profile()
    profile.wrap_up(dim=0, a=3.0, b=4.0, L_rows=3, eigs=[0.0, 1.0, 2.0])
    assert profile.dims == [0]
    assert profile.filtration_a == [3.0]
    assert profile.filtration_b == [4.0]
    assert profile.L_rows == [3]
    assert profile.bettis == [1]
    assert profile.lambdas == [1.0]


def test_profile_uses_scale_aware_object_tolerance():
    profile = petls_pytorch.Profile(zero_atol=0.1, zero_rtol=0.0)
    profile.wrap_up(dim=0, a=0.0, b=0.0, L_rows=3, eigs=[0.0, 0.05, 1.0])

    assert profile.bettis == [2]
    assert profile.lambdas == [1.0]

    complex_ = petls_pytorch.Complex(
        boundaries=[],
        filtrations=[[0.0]],
        zero_atol=0.2,
        zero_rtol=0.03,
    )
    assert complex_.profile.zero_atol == pytest.approx(0.2)
    assert complex_.profile.zero_rtol == pytest.approx(0.03)
