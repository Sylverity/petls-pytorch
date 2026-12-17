"""Storage and profiling on explicitly requested devices."""

import numpy as np
import pytest

from petls_pytorch import Alpha, Complex, Rips


@pytest.mark.parametrize(
    "constructor, kwargs",
    [
        (Complex, dict(boundaries=[np.array([[-1.0], [1.0]])], filtrations=[[0, 0], [1]])),
        (Alpha, dict(points=[[0, 0], [1, 0], [0.5, 1]], max_dim=1)),
        (Rips, dict(distances=[[0, 1], [1, 0]], max_dim=1, threshold=2)),
    ],
    ids=["complex", "alpha", "rips"],
)
def test_explicit_device(constructor, kwargs, tensor_device):
    complex_ = constructor(device=tensor_device, **kwargs)
    assert complex_.device == tensor_device
    assert complex_.profile.device == tensor_device
    assert len(complex_.filtered_boundaries) >= 2
    for boundary in complex_.filtered_boundaries:
        assert boundary.device == tensor_device
        assert boundary.matrix.device == tensor_device
        assert boundary.domain_filtrations.device == tensor_device
        assert boundary.range_filtrations.device == tensor_device
