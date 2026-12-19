"""
Laplacian construction: get_up, get_down, get_L.

GPU-native implementations of the persistent Laplacian formulas:
  L_down^{dim}(a)  = B_{dim}^a^T @ B_{dim}^a
  L_up^{dim}(a,b)  = Schur complement on B_{dim+1}
  L^{dim}(a,b)     = L_up + L_down   (using the available boundary terms)

Reference: Memoli, Wan, Wang 2020 (Schur complement algorithm).
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, cast

import torch

from petls_pytorch._config import DEFAULT_DTYPE, resolve_device

if TYPE_CHECKING:
    from petls_pytorch.core.filtered_boundary import FilteredBoundaryMatrix

_CUDA_CPU_BUILD_FALLBACK_ROWS = 256


def _symmetrize_lower(L: torch.Tensor) -> torch.Tensor:
    """
    Copy lower triangle to upper triangle, matching Eigen::selfadjointView<Lower>.
    """
    L_tril = torch.tril(L)
    return L_tril + L_tril.T - torch.diag(L_tril.diagonal())


def _sparse_gram(B: torch.Tensor, transpose_left: bool, dtype: torch.dtype) -> torch.Tensor:
    """Compute a sparse boundary Gram matrix and return a dense tensor."""
    B = B.to(dtype=dtype)
    # Large incidence matrices have only a handful of entries per column.
    # Keep the product sparse on CUDA as well as CPU until the final Gram.
    if B.numel() > 150_000 and B._nnz() <= B.numel() // 8:
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Sparse CSR tensor support is in beta state.*",
                    category=UserWarning,
                )
                left, right = (B.t(), B) if transpose_left else (B, B.t())
                return cast(torch.Tensor, torch.sparse.mm(left, right).to_dense())
        except torch.OutOfMemoryError:
            raise
        except RuntimeError:
            # Some backends lack sparse matrix multiplication.
            pass
    dense = B.to_dense()
    return dense.T @ dense if transpose_left else dense @ dense.T


def _schur_cholesky(block: torch.Tensor) -> torch.Tensor | None:
    """Reject tiny positive pivots from roundoff even when factorization succeeds."""
    factor, info = torch.linalg.cholesky_ex(block)
    floor = torch.finfo(block.dtype).eps * block.shape[0] * block.diagonal().abs().max()
    if int(info.item()) == 0 and bool((factor.diagonal().square() > floor).all()):
        return cast(torch.Tensor, factor)
    return None


def _laplacian_rows(
    dim: int,
    a: float,
    filtered_boundaries: list[FilteredBoundaryMatrix],
    top_dim: int,
) -> int:
    if dim < 0:
        raise ValueError("dim must be non-negative")
    if dim > top_dim or dim >= len(filtered_boundaries):
        return 0
    if dim == 0:
        if len(filtered_boundaries) == 1:
            return filtered_boundaries[0].index_of_filtration(True, a) + 1
        return filtered_boundaries[1].index_of_filtration(False, a) + 1
    return filtered_boundaries[dim].index_of_filtration(True, a) + 1


def get_down(
    fbm: FilteredBoundaryMatrix,
    a: float,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Compute the persistent down-Laplacian L_down^{dim}(a).

    Formula: B^T @ B restricted to filtration a.

    Parameters
    ----------
    fbm : FilteredBoundaryMatrix
        Boundary matrix B_{dim} (maps dim-simplices to (dim-1)-simplices).
    a : float
        Filtration value.
    device : torch.device, optional
        Override target device.

    Returns
    -------
    torch.Tensor
        Dense symmetric matrix of shape (n, n) where n is the number of
        dim-simplices present at filtration a.
    """
    target_device = device if device is not None else fbm.device
    dtype = dtype if dtype is not None else fbm.matrix.dtype
    col_idx = fbm.index_of_filtration(use_domain=True, a=a)
    if col_idx < 0:
        return torch.empty(0, 0, dtype=dtype, device=target_device)

    row_idx = fbm.index_of_filtration(use_domain=False, a=a)
    if row_idx < 0:
        n_cols = col_idx + 1
        return torch.zeros(n_cols, n_cols, dtype=dtype, device=target_device)

    B = fbm.submatrix_at_filtration(a)

    if B.shape[0] == 0 or B.shape[1] == 0:
        # Empty or degenerate boundary → zero Laplacian
        return torch.zeros(
            B.shape[1],
            B.shape[1],
            dtype=dtype,
            device=target_device,
        )

    return _sparse_gram(B, transpose_left=True, dtype=dtype)


def get_up(
    fbm: FilteredBoundaryMatrix,
    a: float,
    b: float,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Compute the persistent up-Laplacian L_up^{dim}(a,b) via Schur complement.

    This is the GPU-native replacement for C++ schur_algorithm().

    Algorithm (Memoli-Wan-Wang):
      1. Extract B_pers = submatrix of B_{dim+1} at filtration b.
      2. Compute L_up^b = B_pers @ B_pers^T.
      3. If no new rows between a and b: return L_up^b.
      4. Partition L_up^b into blocks [A B; C D] at row index a.
      5. Solve D X = C via Cholesky, or a pseudoinverse when D is singular.
      6. L_up = A - B @ X.
      7. Symmetrize from lower triangle.

    Parameters
    ----------
    fbm : FilteredBoundaryMatrix
        Boundary matrix B_{dim+1} (maps (dim+1)-simplices to dim-simplices).
    a, b : float
        Filtration values with b >= a.
    device : torch.device, optional
        Override target device.

    Returns
    -------
    torch.Tensor
        Dense symmetric matrix of shape (n, n) where n is the number of
        dim-simplices present at filtration a.
    """
    a_row = fbm.index_of_filtration(use_domain=False, a=a)
    b_row = fbm.index_of_filtration(use_domain=False, a=b)
    b_col = fbm.index_of_filtration(use_domain=True, a=b)

    target_device = device if device is not None else fbm.device
    dtype = dtype if dtype is not None else fbm.matrix.dtype

    # Edge cases (match C++ exactly)
    if a_row == b_row:
        # No new dim-simplices between a and b → standard up-Laplacian at b
        if b_col < 0:
            return torch.zeros(a_row + 1, a_row + 1, dtype=dtype, device=target_device)
        incidence_L = fbm.incidence_laplacian(b_row, b_col, dtype, target_device)
        if incidence_L is not None:
            return incidence_L
        B_pers = fbm.submatrix_at_filtration(b)
        return _sparse_gram(B_pers, transpose_left=False, dtype=dtype)

    if a_row == -1:
        # No dim-simplices at a
        return torch.empty(0, 0, dtype=dtype, device=target_device)

    if b_col == -1:
        # No (dim+1)-simplices at b → zero matrix sized to dim-simplices at a
        return torch.zeros(a_row + 1, a_row + 1, dtype=dtype, device=target_device)

    B_pers = fbm.submatrix_at_filtration(b)
    L_up_b = _sparse_gram(B_pers, transpose_left=False, dtype=dtype)

    a_rows = a_row + 1
    b_rows = b_row + 1

    A = L_up_b[:a_rows, :a_rows]
    C = L_up_b[a_rows:b_rows, :a_rows]
    D = L_up_b[a_rows:b_rows, a_rows:b_rows]

    # D is positive semidefinite and may be singular, including when future rows
    # have no incident columns. Those zero diagonal rows/columns
    # contribute nothing to the Schur complement, so trim them before solving.
    active = D.diagonal() > 0
    if not bool(torch.all(active)):
        if not bool(torch.any(active)):
            return _symmetrize_lower(A)
        D = D[active][:, active]
        C = C[active]

    factor = _schur_cholesky(D)
    X = (
        torch.cholesky_solve(C, factor)
        if factor is not None
        else torch.linalg.pinv(D, hermitian=True) @ C
    )
    return _symmetrize_lower(A - C.T @ X)


def get_L(
    dim: int,
    a: float,
    b: float,
    filtered_boundaries: list[FilteredBoundaryMatrix],
    top_dim: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    *,
    auto_device: bool = False,
) -> torch.Tensor:
    """
    Compute the persistent Laplacian L^{dim}(a,b) = L_up + L_down.

    The public ``top_dim`` limits which dimensions may be queried, while the
    retained boundary list determines whether each dimension has up and down
    terms. This allows Rips complexes to retain one hidden simplex dimension
    for a correct top-dimensional up-Laplacian.
    """
    target_device = (
        device
        if device is not None
        else (filtered_boundaries[0].device if filtered_boundaries else resolve_device())
    )
    dtype = (
        dtype
        if dtype is not None
        else (filtered_boundaries[0].matrix.dtype if filtered_boundaries else DEFAULT_DTYPE)
    )
    l_rows = _laplacian_rows(dim, a, filtered_boundaries, top_dim)

    if l_rows == 0:
        return torch.empty(0, 0, dtype=dtype, device=target_device)

    if auto_device and target_device.type == "cuda":
        if 0 <= l_rows <= _CUDA_CPU_BUILD_FALLBACK_ROWS:
            cpu_boundaries = [fbm.cpu_mirror for fbm in filtered_boundaries]
            if all(fbm is not None for fbm in cpu_boundaries):
                L_cpu = get_L(
                    dim,
                    a,
                    b,
                    cpu_boundaries,  # type: ignore[arg-type]
                    top_dim,
                    torch.device("cpu"),
                    dtype,
                )
                return L_cpu.to(device=target_device, dtype=dtype)

    if dim == 0 and len(filtered_boundaries) == 1:
        return torch.zeros(l_rows, l_rows, dtype=dtype, device=target_device)

    L_up = (
        get_up(filtered_boundaries[dim + 1], a, b, target_device, dtype)
        if dim + 1 < len(filtered_boundaries)
        else torch.zeros(l_rows, l_rows, dtype=dtype, device=target_device)
    )
    L_down = (
        get_down(filtered_boundaries[dim], a, target_device, dtype)
        if dim > 0
        else torch.zeros(l_rows, l_rows, dtype=dtype, device=target_device)
    )

    if L_up.numel() == 0:
        return L_down
    if L_down.numel() == 0:
        return L_up
    return L_up + L_down
