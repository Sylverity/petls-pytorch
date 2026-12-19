"""
Rips complex variant — PyTorch-native replacement for petls::Rips.

Constructs a simplicial complex from a point cloud, distance matrix, or
lower-triangular distance matrix file using Gudhi's RipsComplex, extracts
boundary matrices and filtrations, and delegates all persistent-Laplacian
computations to :class:`petls_pytorch.core.complex.Complex`.
"""

from __future__ import annotations

from math import comb

import numpy as np
import torch

from petls_pytorch._config import resolve_dtype
from petls_pytorch.core.complex import Complex, LaplacianSizeError


def _read_lower_distance_matrix(path: str) -> np.ndarray:
    """Parse a lower-triangular distance matrix file.

    Each line *i* contains *i* comma-separated values representing
    distances from vertex *i* to vertices *0, 1, ..., i-1*.

    Example
    -------
    >>> # 4 vertices
    >>> # line 0: empty
    >>> 3,
    >>> 4,5,
    >>> 5,4,3

    Returns a dense symmetric ``(n, n)`` numpy array with zeros on the
    diagonal.
    """
    rows: list[list[float]] = []
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("#"):
                continue
            # Remove trailing comma if present
            if line.endswith(","):
                line = line[:-1]
            if not line:
                # Empty line = vertex with no lower-triangular entries
                rows.append([])
                continue
            vals = [float(v.strip()) for v in line.split(",") if v.strip()]
            rows.append(vals)

    n = len(rows)
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(1, n):
        for j in range(len(rows[i])):
            dist[i, j] = rows[i][j]
            dist[j, i] = rows[i][j]
    return dist


def _check_size(count, limit):
    if limit is not None and count > limit:
        raise LaplacianSizeError(
            f"Rips construction would exceed max_simplices={limit:,} "
            f"(at least {count:,} simplices including support dimension). "
            "Reduce threshold or max_dim, or explicitly increase max_simplices."
        )


def _guard_expansion(tree, build_dim: int, limit: int) -> None:
    """Count cliques only when a cheap complete-graph bound is too large."""
    count = tree.num_simplices()
    _check_size(count, limit)
    if build_dim <= 1:
        return
    forward: dict[int, set[int]] = {}
    for edge, _ in tree.get_skeleton(1):
        if len(edge) == 2:
            forward.setdefault(edge[0], set()).add(edge[1])

    def count_extensions(candidates, dim):
        nonlocal count
        count += len(candidates)
        _check_size(count, limit)
        if dim < build_dim:
            for vertex in candidates:
                if vertex in forward:
                    count_extensions(candidates & forward[vertex], dim + 1)

    for neighbors in forward.values():
        for v in neighbors:
            if v in forward:
                count_extensions(neighbors & forward[v], 2)


class Rips(Complex):
    """Rips complex from a point cloud or distance matrix, using Gudhi's RipsComplex.

    This is a drop-in PyTorch replacement for ``petls.Rips``.

    Parameters
    ----------
    filename : str, optional
        Path to a lower-triangular distance matrix file.
    points : array-like, optional
        List of point coordinates ``[[x1, y1, ...], [x2, y2, ...], ...]``.
    distances : array-like, optional
        Dense symmetric distance matrix.
    max_dim : int, optional
        Highest homology/Laplacian dimension reported by the public API
        (default 3). One additional simplex dimension may be retained
        internally to compute its up-Laplacian.
    threshold : float, optional
        Max edge length. If ``None``, uses infinity.
    max_simplices : int or None
        Construction cap including the hidden support dimension. Pass None
        to disable it independently of the dense matrix limits.
    device_type : str or torch.device, optional
        Choose "cpu", "cuda", "cuda:N" or "auto" (CUDA when available).
        The existing device argument accepts the same choices. Supply only one.

    Raises
    ------
    ValueError
        If none of *filename*, *points*, or *distances* is provided.
    ImportError
        If ``gudhi`` is not installed.
    """

    @staticmethod
    def estimate_construction(n_points: int, max_dim: int = 3, dtype=None) -> dict[str, int]:
        """Upper bounds before construction, exact for a complete Rips graph.

        Includes the extra dimension for the up term. Boundary storage counts
        COO indices and coefficients only, excluding the tree and working memory.
        """
        if n_points < 0 or max_dim < 0:
            raise ValueError("n_points and max_dim must be non-negative")
        counts = [comb(n_points, k) for k in range(1, min(n_points, max_dim + 2) + 1)]
        nonzeros = sum(k * count for k, count in enumerate(counts, 1) if k > 1)
        return {
            "simplices": sum(counts),
            "boundary_nonzeros": nonzeros,
            "boundary_coo_bytes": nonzeros
            * (16 + torch.empty((), dtype=resolve_dtype(dtype)).element_size()),
        }

    def __init__(
        self,
        filename: str | None = None,
        points: list[list[float]] | np.ndarray | None = None,
        distances: list[list[float]] | np.ndarray | None = None,
        max_dim: int = 3,
        threshold: float | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
        zero_atol: float = 1e-8,
        zero_rtol: float | None = None,
        max_matrix_rows: int | None = 12_000,
        max_matrix_bytes: int | None = 4_000_000_000,
        on_oversize: str = "raise",
        eigs_algorithm: str = "eigvalsh",
        max_simplices: int | None = 2_000_000,
        *,
        device_type: torch.device | str | None = None,
    ):
        try:
            import gudhi
        except ImportError as exc:
            raise ImportError(
                "Gudhi is required for Rips complex construction. "
                "Install it with: pip install gudhi"
            ) from exc

        if max_dim < 0:
            raise ValueError("max_dim must be non-negative")

        if filename is not None:
            distances = _read_lower_distance_matrix(filename)
            # Fall through to the distance_matrix branch below
            points = None
        elif points is not None:
            distances = None
        elif distances is not None:
            distances = np.asarray(distances, dtype=np.float64)
            points = None
        else:
            raise ValueError("Rips requires filename, point set, or distance matrix as input")

        max_edge_length = float("inf") if threshold is None else threshold

        if max_simplices is not None and (type(max_simplices) is not int or max_simplices < 1):
            raise ValueError("max_simplices must be positive or None")
        if points is None:
            assert distances is not None
            n = len(distances)
        else:
            n = len(points)
        build_dim = max_dim + 1
        upper = self.estimate_construction(n, max_dim, dtype)["simplices"]
        if np.isnan(max_edge_length):
            raise ValueError("threshold must not be NaN")
        if np.isposinf(max_edge_length):
            _check_size(upper, max_simplices)
        elif max_simplices is not None and n + comb(n, 2) > max_simplices:
            # Avoid building an oversized edge list even for a finite cutoff.
            _check_size(n, max_simplices)
            if points is not None:
                from scipy.spatial import cKDTree

                tree = cKDTree(points)
                edges = (
                    (tree.count_neighbors(tree, max(0, max_edge_length)) - n) // 2
                    if max_edge_length >= 0
                    else 0
                )
            else:
                assert distances is not None
                edges = sum(
                    int(np.count_nonzero(row[:i] <= max_edge_length))
                    for i, row in enumerate(distances)
                )
            _check_size(n + edges, max_simplices)

        if points is not None:
            rips = gudhi.RipsComplex(
                points=np.asarray(points, dtype=np.float64),
                max_edge_length=max_edge_length,
            )
        else:
            rips = gudhi.RipsComplex(
                distance_matrix=distances,
                max_edge_length=max_edge_length,
            )

        # PETLS interprets max_dim as the largest Laplacian dimension to
        # query. Computing L_dim needs boundary d_{dim+1}, so build one
        # simplex dimension higher when it exists.
        if max_simplices is not None and upper > max_simplices:
            simplex_tree = rips.create_simplex_tree(max_dimension=1)
            _guard_expansion(simplex_tree, build_dim, max_simplices)
            if build_dim > 1:
                simplex_tree.expansion(build_dim)
        else:
            simplex_tree = rips.create_simplex_tree(max_dimension=build_dim)
        self.simplex_count = simplex_tree.num_simplices()
        self.simplex_count_upper_bound = upper
        self.max_simplices = max_simplices
        super().__init__(
            _minimum_dimension=max_dim,
            simplex_tree=simplex_tree,
            device=device,
            device_type=device_type,
            dtype=dtype,
            zero_atol=zero_atol,
            zero_rtol=zero_rtol,
            max_matrix_rows=max_matrix_rows,
            max_matrix_bytes=max_matrix_bytes,
            on_oversize=on_oversize,
            eigs_algorithm=eigs_algorithm,
        )
        self.max_dim = max_dim
        self.top_dim = min(max_dim, self._boundary_top_dim)
