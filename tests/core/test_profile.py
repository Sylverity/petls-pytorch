"""Focused tests for device-aware profiling."""

from contextlib import nullcontext

import pytest
import torch

import petls_pytorch
from petls_pytorch.core.profile import CudaTimer, Timer


pytestmark = pytest.mark.native


def test_profile_selects_cpu_timers():
    profile = petls_pytorch.Profile(device_type="cpu")
    assert isinstance(profile._timer_all, Timer)
    assert profile.device == torch.device("cpu")


def test_complex_profile_follows_complex_device(tensor_device):
    complex_ = petls_pytorch.Complex(boundaries=[], filtrations=[[0.0]], device=tensor_device)
    timer = CudaTimer if tensor_device.type == "cuda" else Timer
    assert isinstance(complex_.profile._timer_all, timer)
    assert complex_.profile.device == tensor_device


def test_profile_selects_cuda_event_timers(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    profile = petls_pytorch.Profile(device="cuda")
    assert isinstance(profile._timer_all, CudaTimer)
    assert profile._timer_all.device == torch.device("cuda:1")


def test_profile_rejects_unavailable_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA requested"):
        petls_pytorch.Profile(device="cuda")


def test_cuda_timer_synchronizes_and_reports_seconds(monkeypatch):
    class FakeEvent:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def elapsed_time(self, other):
            return 12.5

    synchronized = []
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: synchronized.append(device))

    timer = CudaTimer("cuda:2")
    timer.start()
    assert timer.stop() == pytest.approx(0.0125)
    assert synchronized == [torch.device("cuda:2")]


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
