"""Tests for Complex construction from a Gudhi SimplexTree."""

from __future__ import annotations

import gudhi
import numpy as np

from petls_pytorch.core.complex import Complex


def test_simplex_tree_constructor():
    st = gudhi.SimplexTree()
    st.insert([0, 1])
    st.insert([0, 1, 2], filtration=4.0)

    pl = Complex(simplex_tree=st)
    assert pl.top_dim == 2

    spectra = pl.spectra()
    assert isinstance(spectra, list)
    # The initial edge persists into the filled triangle.
    expected = [
        (0, 0, 4, [0, 3]),
        (1, 0, 4, [2]),
        (2, 0, 4, []),
        (0, 4, 4, [0, 3, 3]),
        (1, 4, 4, [3, 3, 3]),
        (2, 4, 4, [3]),
    ]
    for row, target in zip(spectra, expected, strict=True):
        assert row[:3] == target[:3]
        np.testing.assert_allclose(row[3], target[3], atol=1e-12)


def test_simplex_tree_filtrations():
    st = gudhi.SimplexTree()
    st.insert([0], filtration=0.0)
    st.insert([1], filtration=1.0)
    st.insert([2], filtration=2.0)
    st.insert([0, 1], filtration=3.0)
    st.insert([0, 2], filtration=4.0)
    st.insert([1, 2], filtration=5.0)
    st.insert([0, 1, 2], filtration=6.0)

    pl = Complex(simplex_tree=st)
    filts = pl.get_all_filtrations()
    assert filts == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert pl.get_all_filtrations(include_vertex_filtrations=False) == [3.0, 4.0, 5.0, 6.0]
