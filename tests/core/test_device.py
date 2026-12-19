"""Storage and profiling on explicitly requested devices."""

import numpy as np
import pytest
import torch

from petls_pytorch import Alpha, Complex, PersistentSheafLaplacian, Rips, dFlag
from petls_pytorch._config import resolve_device
from tests.variants.helpers import CYCLE_PATH


@pytest.mark.parametrize(
    "constructor, kwargs",
    [
        (Complex, dict(boundaries=[np.array([[-1.0], [1.0]])], filtrations=[[0, 0], [1]])),
        (
            PersistentSheafLaplacian,
            dict(boundaries=[np.array([[-1.0], [1.0]])], filtrations=[[0, 0], [1]]),
        ),
        (
            dFlag,
            dict(filename=CYCLE_PATH),
        ),
        (Alpha, dict(points=[[0, 0], [1, 0], [0.5, 1]], max_dim=1)),
        (Rips, dict(distances=[[0, 1], [1, 0]], max_dim=1, threshold=2)),
    ],
    ids=["complex", "sheaf", "dflag", "alpha", "rips"],
)
def test_explicit_device(constructor, kwargs, tensor_device):
    complex_ = constructor(device_type=str(tensor_device), **kwargs)
    assert complex_.device_type == tensor_device.type
    assert complex_.get_L(0, 1, 1).device == tensor_device
    assert complex_.device == tensor_device
    assert complex_.profile.device == tensor_device
    assert len(complex_.filtered_boundaries) >= 2
    for boundary in complex_.filtered_boundaries:
        assert boundary.device == tensor_device
        assert boundary.matrix.device == tensor_device
        assert boundary.domain_filtrations.device == tensor_device
        assert boundary.range_filtrations.device == tensor_device


def test_auto_follows_availability_and_cpu_selection_is_local():
    points = [[0, 0], [1, 0], [0, 1]]
    target = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    cpu = Alpha(points=points, device_type="cpu")
    automatic = Alpha(points=points)
    assert automatic.device == target == Alpha(points=points, device_type="auto").device
    assert cpu.get_L(0, 1, 1).device.type == "cpu"
    assert automatic.get_L(0, 1, 1).device == target


def test_device_selection_is_unambiguous(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert Complex(device_type="auto").device_type == "cpu"
    with pytest.raises(RuntimeError, match="CUDA requested"):
        Complex(device_type="cuda")
    with pytest.raises(TypeError, match="either device_type or device"):
        Complex(device_type="auto", device="cpu")
    with pytest.raises(ValueError, match="cuda:N"):
        Complex(device_type="invalid")


def test_current_and_indexed_gpu_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert resolve_device(device_type="auto") == torch.device("cuda:1")
    assert resolve_device(device_type="cuda") == torch.device("cuda:1")
    assert resolve_device(device=torch.device("cuda:0")) == torch.device("cuda:0")
    with pytest.raises(ValueError, match="device 2"):
        resolve_device(device_type="cuda:2")
    with pytest.raises(ValueError):
        resolve_device(device_type="cuda:256")


@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta state")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA")
@pytest.mark.parametrize("selection, expected", [("auto", "cpu"), ("cuda", "cuda")])
def test_small_dense_operations_follow_device_selection(monkeypatch, selection, expected):
    # Inspect actual computation because automatic dispatch copies results back to CUDA.
    from petls_pytorch.core import laplacian

    calls = []

    def trace(module, name):
        original = getattr(module, name)

        def record(tensor, *args, **kwargs):
            calls.append((name, tensor.device.type))
            return original(tensor, *args, **kwargs)

        monkeypatch.setattr(module, name, record)

    trace(laplacian, "get_down")
    trace(torch.linalg, "eigvalsh")
    trace(torch.linalg, "eigh")
    c = Alpha(points=[[0, 0], [1, 0], [1, 1], [0, 1]], device_type=selection)
    args = (1, 0.3, 0.3)
    assert c.spectra(*args) == pytest.approx([0, 2, 2, 4])
    _, vectors = c.eigenpairs(*args)
    assert vectors.device == c.device
    assert calls == [
        ("get_down", expected),
        ("eigvalsh", expected),
        ("get_down", expected),
        ("eigh", expected),
    ]
    c.positive_spectrum(*args)
    assert calls[-1] == ("eigh", "cuda")
