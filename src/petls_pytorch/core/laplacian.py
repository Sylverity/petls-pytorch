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

import numpy as np
import torch

from petls_pytorch._config import DEFAULT_DTYPE, resolve_device
from petls_pytorch.core.eigenvalues import _CUDA_CPU_FALLBACK_ROWS

if TYPE_CHECKING:
    from petls_pytorch.core.filtered_boundary import FilteredBoundaryMatrix


def _symmetrize_lower(L: torch.Tensor) -> torch.Tensor:
    """
    Copy lower triangle to upper triangle, matching Eigen::selfadjointView<Lower>.
    """
    lower = torch.tril(L)
    return lower.add_(torch.tril(lower, diagonal=-1).T)


def _sparse_gram(B: torch.Tensor, transpose_left: bool, dtype: torch.dtype) -> torch.Tensor:
    """Compute a sparse boundary Gram matrix and return a dense tensor."""
    B = B.to(dtype=dtype)
    # Large incidence matrices have only a handful of entries per column.
    # Keep the product sparse on CUDA as well as CPU until the final Gram.
    # Dense GEMM amortizes a larger boundary on CUDA than on CPU.
    dense_limit = 524_288 if B.is_cuda else 32_768
    if B.numel() > dense_limit and B._nnz() <= B.numel() // 8:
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


def _free_columns(rows, cols, values, ncols):
    """Drop coordinates forced to zero by singleton rows in the future boundary.

    A persistent chain x must satisfy B_future x = 0. A row with just one
    entry forces the corresponding coefficient to zero. Removing that column
    can expose more singletons. Stop early on long chains of eliminations,
    leaving any remaining constraints for the usual Schur solve.
    """
    if not len(rows) or not np.all(np.abs(values) == 1):
        return None
    free = np.ones(ncols, dtype=bool)
    for _ in range(16):
        forced = cols[np.bincount(rows)[rows] == 1]
        if not forced.size:
            break
        free[forced] = False
        keep = free[cols]
        rows, cols = rows[keep], cols[keep]
    return None if free.all() else free


def _persistent_boundary(fbm: FilteredBoundaryMatrix, b: float, retained: int) -> torch.Tensor:
    # Use the same structural indices for CPU and GPU. Keep weighted and
    # differentiable boundaries on the original numerical path.
    if fbm.matrix.requires_grad:
        return fbm.submatrix_at_filtration(b)
    boundary = (fbm.cpu_mirror or fbm).submatrix_at_filtration(b)
    row, col = boundary.indices().numpy()
    start = row.searchsorted(retained)
    if start < len(row):
        free = _free_columns(
            row[start:] - retained,
            col[start:],
            boundary.values()[start:].numpy(),
            boundary.shape[1],
        )
        if free is not None:
            keep = free[col]
            # Compact the future rows too, leaving the retained coordinates intact.
            r, c = row[keep], col[keep]
            split = r.searchsorted(retained)
            future, mapped = np.unique(r[split:], return_inverse=True)
            r[split:] = retained + mapped
            c = free.cumsum()[c] - 1
            boundary = torch.sparse_coo_tensor(
                torch.from_numpy(np.stack((r, c))),
                boundary.values()[torch.from_numpy(keep)],
                (retained + len(future), int(free.sum())),
                device=boundary.device,
                is_coalesced=True,
            )
    return boundary.to(fbm.device)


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
      2. Remove forced-zero columns, then compute B_pers @ B_pers^T.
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

    a_rows = a_row + 1
    B_pers = _persistent_boundary(fbm, b, a_rows)
    b_rows = B_pers.shape[0]
    if not B_pers.shape[1]:
        return torch.zeros(a_rows, a_rows, dtype=dtype, device=target_device)
    L_up_b = _sparse_gram(B_pers, transpose_left=False, dtype=dtype)
    if a_rows == b_rows:
        return L_up_b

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
    return _symmetrize_lower(torch.addmm(A, C.T, X, alpha=-1))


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
        if 0 <= l_rows <= _CUDA_CPU_FALLBACK_ROWS:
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

    if dim == 0:
        if len(filtered_boundaries) == 1:
            return torch.zeros(l_rows, l_rows, dtype=dtype, device=target_device)
        return get_up(filtered_boundaries[1], a, b, target_device, dtype)
    if dim + 1 == len(filtered_boundaries):
        return get_down(filtered_boundaries[dim], a, target_device, dtype)

    # Finish the Schur solve before allocating the down term. Both terms
    # are fresh dense products, so the sum can reuse the up term's storage.
    up = get_up(filtered_boundaries[dim + 1], a, b, target_device, dtype)
    return up.add_(get_down(filtered_boundaries[dim], a, target_device, dtype))
