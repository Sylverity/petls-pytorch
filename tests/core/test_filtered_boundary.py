"""
Tests for FilteredBoundaryMatrix — the foundational data structure.

Validates against the original C++ FilteredBoundaryMatrix behavior
by constructing equivalent objects and comparing submatrix extraction.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from petls_pytorch.core.filtered_boundary import FilteredBoundaryMatrix
from petls_pytorch.core.complex import Complex
from tests.conftest import assert_tensors_close


# ---------------------------------------------------------------------------
# Construction tests
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta state")
@pytest.mark.filterwarnings("ignore:Sparse invariant checks are implicitly disabled")
def test_construction_accepts_csr_input():
    matrix = torch.tensor([[1.0, 0.0], [0.0, 2.0]]).to_sparse_csr()
    fbm = FilteredBoundaryMatrix(
        matrix=matrix,
        domain_filtrations=torch.tensor([0.0, 1.0], dtype=torch.float64),
        range_filtrations=torch.tensor([0.0, 1.0], dtype=torch.float64),
    )

    assert fbm.shape == (2, 2)
    assert torch.equal(fbm.matrix.to_dense(), matrix.to_dense())
    assert fbm.submatrix_at_filtration(1.0).layout == torch.sparse_coo

    complex_ = Complex(boundaries=[matrix], filtrations=[[0.0, 1.0], [0.0, 1.0]])
    assert complex_.filtered_boundaries[1].shape == (2, 2)


@pytest.mark.parametrize("domain, range_", [([2, 1], [0, 1]), ([0, 1], [2, 1])])
def test_filtration_sorting_enforced(domain, range_):
    """Unsorted filtrations should raise ValueError."""
    B = torch.sparse_coo_tensor(
        indices=torch.tensor([[0, 1], [0, 1]]),
        values=torch.tensor([1.0, 1.0]),
        size=(2, 2),
    )
    with pytest.raises(ValueError, match="non-decreasing"):
        FilteredBoundaryMatrix(
            matrix=B,
            domain_filtrations=torch.tensor(domain, dtype=torch.float64),
            range_filtrations=torch.tensor(range_, dtype=torch.float64),
        )


# ---------------------------------------------------------------------------
# index_of_filtration tests
# ---------------------------------------------------------------------------


def test_index_of_filtration_basic():
    """Match C++ behavior: largest index where filtration <= a."""
    B = torch.sparse_coo_tensor(
        indices=torch.empty((2, 0), dtype=torch.long),
        values=torch.empty(0),
        size=(4, 5),
    )
    fbm = FilteredBoundaryMatrix(
        matrix=B,
        domain_filtrations=torch.tensor([0.0, 1.0, 3.0, 5.0, 7.0], dtype=torch.float64),
        range_filtrations=torch.tensor([0.0, 2.0, 4.0, 6.0], dtype=torch.float64),
    )

    # Domain tests
    assert fbm.index_of_filtration(use_domain=True, a=-1.0) == -1
    assert fbm.index_of_filtration(use_domain=True, a=0.0) == 0
    assert fbm.index_of_filtration(use_domain=True, a=1.0) == 1
    assert fbm.index_of_filtration(use_domain=True, a=2.0) == 1  # between 1 and 3
    assert fbm.index_of_filtration(use_domain=True, a=3.0) == 2
    assert fbm.index_of_filtration(use_domain=True, a=7.0) == 4
    assert fbm.index_of_filtration(use_domain=True, a=100.0) == 4

    # Range tests
    assert fbm.index_of_filtration(use_domain=False, a=-1.0) == -1
    assert fbm.index_of_filtration(use_domain=False, a=0.0) == 0
    assert fbm.index_of_filtration(use_domain=False, a=2.0) == 1
    assert fbm.index_of_filtration(use_domain=False, a=6.0) == 3


# ---------------------------------------------------------------------------
# submatrix_at_filtration tests
# ---------------------------------------------------------------------------


def test_submatrix_at_filtration_exact():
    """
    Extract submatrix and verify shape + values against reference logic.

    We construct a boundary matrix where the top-left block at filtration=1.0
    is easy to predict.
    """
    data = np.array([[1, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]], dtype=np.float32)
    B = torch.from_numpy(data).to_sparse_coo()

    fbm = FilteredBoundaryMatrix(
        matrix=B,
        domain_filtrations=torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64),
        range_filtrations=torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64),
    )

    assert fbm.shape == (fbm.num_rows, fbm.num_cols) == (4, 3)
    assert fbm.matrix._nnz() == 4

    # At a=1.0: cols 0..1, rows 0..1 -> submatrix is 2x2
    sub = fbm.submatrix_at_filtration(1.0)
    assert sub.shape == (2, 2)

    dense = sub.to_dense()
    expected = torch.tensor([[1.0, 0.0], [2.0, 0.0]])
    assert_tensors_close(dense, expected)

    # At a=2.0: cols 0..2, rows 0..2 -> submatrix is 3x3
    sub = fbm.submatrix_at_filtration(2.0)
    assert sub.shape == (3, 3)

    dense = sub.to_dense()
    expected = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
        ]
    )
    assert_tensors_close(dense, expected)


def test_submatrix_at_filtration_empty():
    """Submatrix before any filtrations should be empty."""
    B = torch.sparse_coo_tensor(
        indices=torch.tensor([[0, 1], [0, 1]]),
        values=torch.tensor([1.0, 1.0]),
        size=(2, 2),
    )
    fbm = FilteredBoundaryMatrix(
        matrix=B,
        domain_filtrations=torch.tensor([1.0, 2.0], dtype=torch.float64),
        range_filtrations=torch.tensor([1.0, 2.0], dtype=torch.float64),
    )

    sub = fbm.submatrix_at_filtration(0.5)
    assert sub.shape == (0, 0)
    assert sub._nnz() == 0


# ---------------------------------------------------------------------------
# Transpose tests
# ---------------------------------------------------------------------------


def test_transpose_preserves_values_and_device(tensor_device):
    data = torch.tensor([[1.0, -2.0, 0.0], [0.0, 0.0, 3.0]])
    boundary = FilteredBoundaryMatrix(
        matrix=data.to_sparse_coo(),
        domain_filtrations=torch.tensor([1.0, 2.0, 3.0]),
        range_filtrations=torch.tensor([0.0, 1.0]),
        device_type=tensor_device,
    )
    transposed = boundary.transpose()
    assert transposed.shape == (3, 2)
    assert transposed.device == tensor_device
    torch.testing.assert_close(transposed.matrix.to_dense(), data.T.to(tensor_device))
    torch.testing.assert_close(transposed.domain_filtrations, boundary.range_filtrations)
    torch.testing.assert_close(transposed.range_filtrations, boundary.domain_filtrations)
