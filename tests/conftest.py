"""Shared fixtures and tensor comparisons for native and optional PETLS tests."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import torch


@pytest.fixture(scope="session")
def reference_petls():
    """Skip only when PETLS is absent. A broken installation must fail parity."""
    if importlib.util.find_spec("petls") is None:
        pytest.skip("Install the parity extra to compare against PETLS")
    import petls

    return petls


@pytest.fixture
def small_boundaries():
    """Exact boundary matrices from PETLS tests/core/test_base.py::get_pl()."""
    d1 = np.array([[-1, 0, -1], [1, -1, 0], [0, 1, 1]], dtype=np.float32)
    d2 = np.array([[1], [1], [-1]], dtype=np.float32)
    return [d1, d2]


@pytest.fixture
def small_filtrations():
    """Exact filtrations from PETLS tests/core/test_base.py::get_pl()."""
    return [
        [0.0, 1.0, 2.0],  # dim 0 (vertices)
        [3.0, 4.0, 5.0],  # dim 1 (edges)
        [5.0],  # dim 2 (triangle)
    ]


@pytest.fixture
def small_complex32(small_boundaries, small_filtrations):
    """The canonical triangle in the reference implementation's precision."""
    from petls_pytorch import Complex

    return Complex(boundaries=small_boundaries, filtrations=small_filtrations, dtype=torch.float32)


@pytest.fixture
def ref_small_complex(reference_petls, small_boundaries, small_filtrations):
    """Original PETLS Complex on the small test fixture."""
    return reference_petls.Complex(small_boundaries, small_filtrations)


def assert_tensors_close(
    actual: torch.Tensor,
    expected: torch.Tensor | np.ndarray,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> None:
    """Assert two tensors/arrays are close within tolerance."""
    if isinstance(expected, np.ndarray):
        expected = torch.from_numpy(expected)
    actual = actual.cpu()
    expected = expected.cpu()
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA")
        ),
    ]
)
def tensor_device(request):
    return torch.device(request.param)
