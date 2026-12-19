"""Dense and partial symmetric eigenvalue solvers."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import torch

_CUDA_CPU_FALLBACK_ROWS = 512
EIGENVALUE_ORDERS = {"SM", "SA", "LM", "LA", "BE"}


def summarize_eigenvalues(
    values: list[float] | np.ndarray | torch.Tensor, atol: float, rtol: float
) -> tuple[int, float]:
    """Use the same scale-aware zero test for queries and profile exports."""
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    absolute = np.abs(np.asarray(values))
    if not absolute.size:
        return 0, 0.0
    tolerance = atol + rtol * float(absolute.max())
    nonzeros = absolute[absolute > tolerance]
    return int(np.count_nonzero(absolute <= tolerance)), float(
        nonzeros.min()
    ) if nonzeros.size else 0.0


def eigenvalue_indices(values: np.ndarray, count: int, which: str) -> np.ndarray:
    """Return indices selected and ordered using SciPy ``eigsh`` semantics."""
    if which not in EIGENVALUE_ORDERS:
        raise ValueError("which must be one of 'SM', 'SA', 'LM', 'LA', or 'BE'")
    count = min(count, len(values))
    if count < 1:
        return np.empty(0, dtype=np.int64)

    algebraic = np.argsort(values, kind="stable")
    if count == len(values):
        selected = algebraic
    elif which == "SA":
        selected = algebraic[:count]
    elif which == "LA":
        selected = algebraic[-count:]
    elif which == "SM":
        selected = np.argsort(np.abs(values), kind="stable")[:count]
    elif which == "LM":
        selected = np.argsort(np.abs(values), kind="stable")[-count:]
    else:
        lower_count = count // 2
        upper_count = count - lower_count
        selected = np.concatenate((algebraic[:lower_count], algebraic[-upper_count:]))

    selected = selected[np.argsort(values[selected], kind="stable")]
    return selected


def select_eigenpairs(
    values: np.ndarray,
    vectors: np.ndarray | None,
    count: int,
    which: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Select and ascending-sort eigenpairs using SciPy ``eigsh`` semantics."""
    selected = eigenvalue_indices(values, count, which)
    selected_vectors = None if vectors is None else vectors[:, selected]
    return values[selected], selected_vectors


def _full_eigenvalues(matrix: torch.Tensor, auto_device: bool) -> torch.Tensor:
    if matrix.numel() == 0:
        return torch.empty(0, device=matrix.device, dtype=matrix.dtype)
    if matrix.shape[0] == 1:
        return matrix.diagonal().real
    if auto_device and matrix.device.type == "cuda" and matrix.shape[0] <= _CUDA_CPU_FALLBACK_ROWS:
        return cast(
            torch.Tensor,
            torch.linalg.eigvalsh(matrix.cpu()).to(device=matrix.device),
        )
    return cast(torch.Tensor, torch.linalg.eigvalsh(matrix))


def _full_eigenpairs(matrix: torch.Tensor, auto_device: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if matrix.numel() == 0:
        empty = torch.empty(0, device=matrix.device, dtype=matrix.dtype)
        return empty, torch.empty(0, 0, device=matrix.device, dtype=matrix.dtype)
    if matrix.shape[0] == 1:
        values = matrix.diagonal().real
        return values, torch.ones_like(values).unsqueeze(0)
    if auto_device and matrix.device.type == "cuda" and matrix.shape[0] <= _CUDA_CPU_FALLBACK_ROWS:
        values, vectors = torch.linalg.eigh(matrix.cpu())
        return values.to(device=matrix.device), vectors.to(device=matrix.device)
    return cast(tuple[torch.Tensor, torch.Tensor], torch.linalg.eigh(matrix))


def solve_eigenvalues(
    L: torch.Tensor,
    algorithm: str | Callable[[torch.Tensor], torch.Tensor] = "eigvalsh",
    *,
    auto_device: bool = False,
) -> torch.Tensor:
    """
    Compute sorted eigenvalues of a symmetric matrix.

    Parameters
    ----------
    L : torch.Tensor
        Dense symmetric matrix (real).
    algorithm : str or callable
        Solver name or callable that accepts L and returns eigenvalues.

    Returns
    -------
    torch.Tensor
        Sorted real eigenvalues.
    """
    if callable(algorithm):
        return cast(torch.Tensor, algorithm(L))

    if algorithm != "eigvalsh":
        raise ValueError("algorithm must be 'eigvalsh' or a callable")
    return _full_eigenvalues(L, auto_device)


def solve_eigenpairs(
    L: torch.Tensor,
    algorithm: str | Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] = "eigh",
    *,
    auto_device: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute sorted eigenvalues and eigenvectors of a symmetric matrix.

    Returns
    -------
    eigenvalues : torch.Tensor
    eigenvectors : torch.Tensor  (columns are eigenvectors)
    """
    if callable(algorithm):
        return algorithm(L)

    if algorithm != "eigh":
        raise ValueError("algorithm must be 'eigh' or a callable")
    return _full_eigenpairs(L, auto_device)


def solve_sparse_eigenvalues(
    matrix: torch.Tensor,
    num_eigenvalues: int = 10,
    which: str = "SM",
) -> torch.Tensor:
    """Return a partial symmetric spectrum for an already-dense matrix."""
    import scipy.linalg
    import scipy.sparse.linalg

    if num_eigenvalues < 1:
        raise ValueError("num_eigenvalues must be positive")
    if which not in EIGENVALUE_ORDERS:
        raise ValueError("which must be one of 'SM', 'SA', 'LM', 'LA', or 'BE'")
    if matrix.numel() == 0:
        return torch.empty(0, device=matrix.device, dtype=matrix.dtype)

    dense = matrix.detach().cpu().numpy()
    rows = dense.shape[0]
    requested = min(num_eigenvalues, rows)
    complete = rows == 1 or requested == rows
    diagonal = np.count_nonzero(dense - np.diag(np.diag(dense))) == 0
    if complete:
        values = scipy.linalg.eigvalsh(dense)
    elif diagonal:
        values = np.diag(dense).copy()
    else:
        solver_which = "LA" if which == "BE" and requested == 1 else which
        values = scipy.sparse.linalg.eigsh(
            dense,
            k=requested,
            which=solver_which,
            return_eigenvectors=False,
        )
    values, _ = select_eigenpairs(values, None, requested, which)
    return torch.as_tensor(values, dtype=matrix.dtype, device=matrix.device)
