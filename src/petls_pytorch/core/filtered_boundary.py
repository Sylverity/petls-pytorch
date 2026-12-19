"""
FilteredBoundaryMatrix — PyTorch replacement for C++ FilteredBoundaryMatrix<FBMcoeff>.

Stores a boundary matrix d_n as a torch sparse tensor together with filtration
values for domain (n-simplices) and range ((n-1)-simplices).

Key design decisions:
  - COO and CSR inputs are accepted; internal storage is normalized to COO
    (most flexible for manipulation).
  - All tensors live on the configured device.
  - submatrix_at_filtration filters and reindexes COO entries (O(nnz)).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import cast

import numpy as np
import torch

from petls_pytorch._config import resolve_device


class FilteredBoundaryMatrix:
    """
    Boundary matrix d_n with per-simplex filtration metadata.

    Parameters
    ----------
    matrix : torch.Tensor
        Sparse COO or CSR tensor of shape (m, n) where m = #range simplices,
        n = #domain simplices. CSR inputs are normalized to COO internally.
    domain_filtrations : torch.Tensor
        1-D tensor of shape (n,) with filtration values for n-simplices.
    range_filtrations : torch.Tensor
        1-D tensor of shape (m,) with filtration values for (n-1)-simplices.
    """

    def __init__(
        self,
        matrix: torch.Tensor,
        domain_filtrations: torch.Tensor,
        range_filtrations: torch.Tensor,
        device: torch.device | str | None = None,
        *,
        device_type: torch.device | str | None = None,
    ):
        if matrix.layout not in (torch.sparse_coo, torch.sparse_csr):
            raise ValueError("matrix must be a sparse tensor (COO or CSR)")

        target_device = (
            matrix.device
            if device is None and device_type is None
            else resolve_device(device, device_type=device_type)
        )
        cpu_mirror_source = None
        if target_device.type == "cuda":
            cpu_mirror_source = (
                matrix.cpu(),
                domain_filtrations.cpu(),
                range_filtrations.cpu(),
            )
        self.matrix = matrix.to(device=target_device)
        if self.matrix.layout == torch.sparse_csr:
            # The filtering and incidence paths operate on COO indices. Accept
            # CSR input at the boundary of the API, then normalize storage.
            self.matrix = self.matrix.to_sparse_coo().coalesce()
        self.domain_filtrations = domain_filtrations.to(device=target_device, dtype=torch.float64)
        self.range_filtrations = range_filtrations.to(device=target_device, dtype=torch.float64)

        if target_device.type == "cpu":
            # Zero-copy views for scalar binary searches, including CUDA mirrors.
            self._domain = self.domain_filtrations.detach().numpy()
            self._range = self.range_filtrations.detach().numpy()

        self.num_rows = self.range_filtrations.shape[0]
        self.num_cols = self.domain_filtrations.shape[0]
        self._coalesced_matrix = self.matrix.coalesce()
        self._submatrix_cache: OrderedDict[tuple[int, int, bool], torch.Tensor] = OrderedDict()
        self._cache_bytes = 0
        self._cache_limit = 8 * 1024**2
        self._incidence_data: tuple[torch.Tensor, torch.Tensor] | bool | None = None
        self._cpu_mirror: FilteredBoundaryMatrix | None = None

        # Ensure sorted filtrations (required for index_of_filtration correctness)
        if not torch.all(self.domain_filtrations[:-1] <= self.domain_filtrations[1:]):
            raise ValueError("domain_filtrations must be non-decreasing")
        if not torch.all(self.range_filtrations[:-1] <= self.range_filtrations[1:]):
            raise ValueError("range_filtrations must be non-decreasing")

        if (
            self.device.type == "cpu"
            and self.num_cols > 0
            and self._coalesced_matrix._nnz() == 2 * self.num_cols
        ):
            self._get_incidence_data()

        if cpu_mirror_source is not None:
            cpu_matrix, cpu_domain_filtrations, cpu_range_filtrations = cpu_mirror_source
            self._cpu_mirror = FilteredBoundaryMatrix(
                cpu_matrix,
                cpu_domain_filtrations,
                cpu_range_filtrations,
                device=torch.device("cpu"),
            )

    @property
    def cpu_mirror(self) -> FilteredBoundaryMatrix | None:
        return self._cpu_mirror

    @property
    def shape(self) -> tuple[int, int]:
        return (self.num_rows, self.num_cols)

    @property
    def device(self) -> torch.device:
        return self.matrix.device

    def index_of_filtration(self, use_domain: bool, a: float) -> int:
        """
        Largest index where filtration <= a.

        Returns -1 if no simplices exist at or before a.
        """
        if self._cpu_mirror is not None:
            return self._cpu_mirror.index_of_filtration(use_domain, a)
        filts = self._domain if use_domain else self._range
        return int(filts.searchsorted(a, side="right")) - 1

    @staticmethod
    def _storage_bytes(matrix: torch.Tensor) -> int:
        # COO uses two int64 indices, CSR has a row pointer and a column index.
        if matrix.layout == torch.sparse_csr:
            return (matrix.shape[0] + 1) * 8 + matrix._nnz() * (8 + matrix.element_size())
        return matrix._nnz() * (16 + matrix.element_size())

    def _remember(self, key, matrix: torch.Tensor) -> torch.Tensor:
        size = self._storage_bytes(matrix)
        if size > self._cache_limit:
            return matrix
        while self._submatrix_cache and (
            len(self._submatrix_cache) >= 16 or self._cache_bytes + size > self._cache_limit
        ):
            _, old = self._submatrix_cache.popitem(last=False)
            self._cache_bytes -= self._storage_bytes(old)
        self._submatrix_cache[key] = matrix
        self._cache_bytes += size
        return matrix

    def clear_cache(self) -> None:
        """Release all cached submatrices, including the CPU mirror."""
        self._submatrix_cache.clear()
        self._cache_bytes = 0
        if self._cpu_mirror is not None:
            self._cpu_mirror.clear_cache()

    def submatrix_at_filtration(self, a: float, return_coo: bool = True) -> torch.Tensor:
        """
        Extract top-left submatrix where both row and col indices are <= a.

        Return COO by default or CSR when return_coo is false, on the same device.
        """
        col_idx = self.index_of_filtration(use_domain=True, a=a)
        row_idx = self.index_of_filtration(use_domain=False, a=a)
        cache_key = (row_idx, col_idx, return_coo)
        cached = self._submatrix_cache.get(cache_key)
        if cached is not None:
            self._submatrix_cache.move_to_end(cache_key)
            return cached

        if col_idx < 0 or row_idx < 0:
            # Empty submatrix
            empty = torch.sparse_coo_tensor(
                indices=torch.empty((2, 0), dtype=torch.long, device=self.device),
                values=torch.empty(0, dtype=self.matrix.dtype, device=self.device),
                size=(max(0, row_idx + 1), max(0, col_idx + 1)),
            )
            result = empty if return_coo else empty.to_sparse_csr()
            return self._remember(cache_key, result)

        n_rows = row_idx + 1
        n_cols = col_idx + 1

        coo = self._coalesced_matrix
        indices = coo.indices()  # shape (2, nnz)
        values = coo.values()

        if self._cpu_mirror is not None and n_cols * n_rows <= 524_288:
            # CUDA boolean indexing synchronizes to discover each output size.
            # Both coalesced copies have the same lexicographic coordinate order.
            row, col = self._cpu_mirror._coalesced_matrix.indices().numpy()
            positions = np.flatnonzero(col[: row.searchsorted(n_rows)] < n_cols)
            selected = torch.from_numpy(positions).to(self.device)
            sub_indices = indices.index_select(1, selected)
            sub_values = values.index_select(0, selected)
        else:
            mask = (indices[0] < n_rows) & (indices[1] < n_cols)
            sub_indices = indices[:, mask]
            sub_values = values[mask]

        submatrix = torch.sparse_coo_tensor(
            indices=sub_indices,
            values=sub_values,
            size=(n_rows, n_cols),
            dtype=sub_values.dtype,
            device=self.device,
            is_coalesced=True,
        )

        if not return_coo:
            submatrix = submatrix.to_sparse_csr()

        return self._remember(cache_key, submatrix)

    def incidence_laplacian(
        self,
        max_row: int,
        max_col: int,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
    ) -> torch.Tensor | None:
        """Return ``B @ B.T`` for cached two-entry incidence columns, if applicable."""
        target_device = torch.device(device) if device is not None else self.device
        if max_col < 0:
            n_rows = max_row + 1
            return torch.zeros(n_rows, n_rows, dtype=dtype, device=target_device)

        if self.matrix.requires_grad:
            return None
        incidence_data = (self._cpu_mirror or self)._get_incidence_data()
        if incidence_data is None:
            return None

        row_pairs, value_pairs = incidence_data
        n_rows = max_row + 1
        n_cols = min(max_col + 1, row_pairs.shape[0])
        rows = row_pairs[:n_cols].numpy()
        if rows.size and rows.max() >= n_rows:
            # Unusual raw boundaries can have only one endpoint in the slice.
            return None
        if target_device.type == "cuda":
            if not self.matrix.is_cuda:
                return None
            # Accumulate the four entries of each column's outer product directly.
            device_pairs = self._get_incidence_data()
            if device_pairs is None:
                return None
            pairs, coeffs = device_pairs
            ends = pairs[:n_cols]
            weights = coeffs[:n_cols].to(dtype=dtype)
            entries = ends[:, :, None] * n_rows + ends[:, None, :]
            products = weights[:, :, None] * weights[:, None, :]
            flat = torch.zeros(n_rows * n_rows, dtype=dtype, device=target_device)
            flat.index_add_(0, entries.flatten(), products.flatten())
            return flat.view(n_rows, n_rows)

        values = (
            value_pairs[:n_cols]
            .numpy()
            .astype(np.float64 if dtype == torch.float64 else np.float32, copy=False)
        )
        r0, r1 = rows.T
        v0, v1 = values.T
        matrix = np.zeros((n_rows, n_rows), dtype=values.dtype)
        np.add.at(matrix, (r0, r0), v0 * v0)
        np.add.at(matrix, (r1, r1), v1 * v1)
        offdiag = v0 * v1
        np.add.at(matrix, (r0, r1), offdiag)
        np.add.at(matrix, (r1, r0), offdiag)
        return torch.from_numpy(matrix)

    def _get_incidence_data(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self._incidence_data is False:
            return None
        if self._incidence_data is not None:
            return cast(tuple[torch.Tensor, torch.Tensor], self._incidence_data)

        if self.num_cols == 0:
            empty_rows = torch.empty((0, 2), dtype=torch.long, device=self.device)
            empty_values = torch.empty((0, 2), dtype=self.matrix.dtype, device=self.device)
            self._incidence_data = (empty_rows, empty_values)
            return self._incidence_data

        coo = self._coalesced_matrix
        indices = coo.indices()
        cols = indices[1]
        # A CUDA mirror has already checked the same column counts.
        if self._cpu_mirror is not None:
            two_entries = self._cpu_mirror._get_incidence_data() is not None
        else:
            two_entries = bool(torch.all(torch.bincount(cols, minlength=self.num_cols) == 2))
        if not two_entries:
            self._incidence_data = False
            return None

        order = torch.argsort(cols)
        row_pairs = indices[0].index_select(0, order).reshape(self.num_cols, 2)
        value_pairs = coo.values().index_select(0, order).reshape(self.num_cols, 2)
        self._incidence_data = (row_pairs, value_pairs)
        return self._incidence_data

    def transpose(self) -> FilteredBoundaryMatrix:
        """Return the transposed boundary matrix with swapped filtrations."""
        return FilteredBoundaryMatrix(
            matrix=self.matrix.t(),
            domain_filtrations=self.range_filtrations.clone(),
            range_filtrations=self.domain_filtrations.clone(),
            device=self.device,
        )

    def __repr__(self) -> str:
        return (
            f"FilteredBoundaryMatrix("
            f"shape={self.shape}, "
            f"device={self.device}, "
            f"dtype={self.matrix.dtype}, "
            f"nnz={self.matrix._nnz()}, "
            f"domain_filts={self.num_cols}, "
            f"range_filts={self.num_rows})"
        )
