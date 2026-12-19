"""Scale-indexed and frame-indexed topological features."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import Any
from collections.abc import Iterator, Iterable
from numbers import Integral

import numpy as np
import torch

from petls_pytorch._config import resolve_device


@dataclass
class MultiscaleSignature:
    """One row per filtration pair, in the requested dimension order.

    Numeric arrays are on CPU. Missing or unreliable values are NaN. Participation
    and diagnostics are indexed by query number, then by actual dimension.
    """

    scales: np.ndarray
    dimensions: tuple[int, ...]
    pairs: np.ndarray
    betti: np.ndarray
    spectral_gaps: np.ndarray
    positive_eigenvalues: np.ndarray
    diagnostics: list[dict[int, dict[str, Any]]]
    participation: list[dict[int, dict[str, Any]]] | None = None
    device: torch.device | None = None

    def to_numpy(self) -> dict[str, np.ndarray]:
        """Return the fixed-shape arrays. Variable-length localization stays separate."""
        return dict(
            scales=self.scales,
            dimensions=np.asarray(self.dimensions, dtype=np.int64),
            pairs=self.pairs,
            betti=self.betti,
            spectral_gaps=self.spectral_gaps,
            positive_eigenvalues=self.positive_eigenvalues,
        )

    def to_torch(
        self,
        device: str | torch.device | None = None,
        *,
        device_type: str | torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Export tensors on the source complex's device unless another is requested."""
        target = self.device
        if target is None or device is not None or device_type is not None:
            target = resolve_device(device, device_type=device_type)
        return {k: torch.as_tensor(v, device=target) for k, v in self.to_numpy().items()}

    def surface(self, field="spectral_gaps") -> np.ndarray:
        """Return (birth, death, dimension[, mode]) with NaN for unsampled cells."""
        if field not in ("spectral_gaps", "betti", "positive_eigenvalues"):
            raise ValueError("Choose betti, spectral_gaps or positive_eigenvalues")
        data = getattr(self, field)
        grid = np.full((len(self.scales), len(self.scales), *data.shape[1:]), np.nan)
        i, j = np.searchsorted(self.scales, self.pairs).T
        grid[i, j] = data
        return grid

    def records(self) -> Iterator[dict[str, Any]]:
        """Yield a tidy table with one row per query and dimension."""
        for q, (a, b) in enumerate(self.pairs):
            for j, dim in enumerate(self.dimensions):
                diag = self.diagnostics[q][dim]
                yield {
                    "a": a,
                    "b": b,
                    "dimension": dim,
                    "betti": self.betti[q, j],
                    "spectral_gap": self.spectral_gaps[q, j],
                    "status": diag["calculation_status"],
                    "solver": diag.get("spectrum_solver"),
                    "betti_source": diag.get("betti_source"),
                    "certified": diag.get("spectrum_certified"),
                    **{f"mode_{k + 1}": v for k, v in enumerate(self.positive_eigenvalues[q, j])},
                }

    def to_csv(self, path) -> None:
        """Write the long-form feature table to a CSV file."""
        with open(path, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(next(self.records())))
            writer.writeheader()
            writer.writerows(self.records())


def _pairs(scales, pairing):
    if pairing == "ordinary":
        return np.column_stack((scales, scales))
    if pairing == "successive":
        return np.column_stack((scales, np.r_[scales[1:], scales[-1]]))
    if pairing == "all":
        i, j = np.triu_indices(len(scales))
        return np.column_stack((scales[i], scales[j]))
    raise ValueError("pairing must be ordinary, successive or all")


def signature(
    complex_,
    scales,
    dimensions,
    pairing,
    positive_modes,
    include_participation,
    spectral_mode,
    solver_options,
) -> MultiscaleSignature:
    grid = np.asarray(list(scales), dtype=np.float64)
    if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError("scales must be finite, nonempty and strictly increasing")
    dims = tuple(range(complex_.top_dim + 1) if dimensions is None else dimensions)
    if (
        not dims
        or len(set(dims)) != len(dims)
        or any(not isinstance(d, Integral) or isinstance(d, bool) or d < 0 for d in dims)
    ):
        raise ValueError("dimensions must be unique non-negative integers")
    if type(positive_modes) is not int or not 1 <= positive_modes <= 128:
        raise ValueError("positive_modes must be between 1 and 128")
    if spectral_mode not in ("partial", "full", "none"):
        raise ValueError("spectral_mode must be partial, full or none")
    if spectral_mode == "none" and (
        complex_.simplex_tree is None or include_participation or solver_options
    ):
        raise ValueError(
            "Homology-only signatures require a simplex tree and no spectral options or participation"
        )
    if include_participation and (
        not complex_.simplices_by_dimension or max(dims) > complex_.top_dim
    ):
        raise ValueError("Participation requires mapped simplices within the complex")
    pairs = _pairs(grid, pairing)
    shape = (len(pairs), len(dims))
    betti = np.full(shape, np.nan)
    gaps = np.full(shape, np.nan)
    modes = np.full((*shape, positive_modes if spectral_mode != "none" else 0), np.nan)
    diagnostics: list[dict[int, dict[str, Any]]] = [{} for _ in pairs]
    localization: list[dict[int, dict[str, Any]]] | None = (
        [{} for _ in pairs] if include_participation else None
    )
    result = MultiscaleSignature(
        grid, dims, pairs, betti, gaps, modes, diagnostics, localization, device=complex_.device
    )
    if spectral_mode == "none":
        for j, d in enumerate(dims):
            interval = complex_.persistence_intervals(d)
            if pairing == "ordinary":
                betti[:, j] = np.searchsorted(
                    np.sort(interval[:, 0]), grid, side="right"
                ) - np.searchsorted(np.sort(interval[:, 1]), grid, side="right")
            else:
                for q, (a, b) in enumerate(pairs):
                    betti[q, j] = np.count_nonzero((interval[:, 0] <= a) & (interval[:, 1] > b))
            for entry in diagnostics:
                entry[d] = {
                    "calculation_status": "homology_only",
                    "betti_source": "gudhi_persistence",
                    "homology_coeff_field": 11,
                }
        return result

    # Equal filtration prefixes define identical domain and codomain complexes.
    # Reuse only within this call, so a sweep never pins operators or eigenvectors.
    columns = [np.searchsorted(f, grid, side="right") for f in complex_.simplex_filtrations]
    prefixes = np.stack(columns, axis=1) if columns else np.empty((len(grid), 0))
    seen: dict[bytes, int] = {}
    for q, (a, b) in enumerate(pairs):
        key = prefixes[np.searchsorted(grid, [a, b])].tobytes()
        if key in seen:
            prev = seen[key]
            betti[q], gaps[q], modes[q] = betti[prev], gaps[prev], modes[prev]
            diagnostics[q] = {
                d: {**info, "reused_from": prev} for d, info in diagnostics[prev].items()
            }
            if localization is not None:
                localization[q] = {
                    d: {**data, "filtration_a": a, "filtration_b": b}
                    for d, data in localization[prev].items()
                }
            continue
        seen[key] = q
        summary = complex_.topology_summary(
            dims,
            float(a),
            float(b),
            spectral_mode=spectral_mode,
            positive_modes=positive_modes,
            **solver_options,
        )
        for j, d in enumerate(dims):
            diag = {
                k: v[d]
                for k, v in summary.items()
                if isinstance(v, dict) and d in v and k not in ("estimates", "smallest_eigenvalues")
            }
            diag.update(
                homology_coeff_field=summary["homology_coeff_field"], spectral_coeff_field="real"
            )
            diagnostics[q][d] = diag
            betti[q, j] = diag.get("betti")
            gap = diag.get("least_nonzero_eigenvalue")
            if gap is not None and gap > 0:
                gaps[q, j] = gap
            for k, mode in enumerate(diag.get("positive_modes", [])[:positive_modes]):
                if mode["quality"] != "unavailable":
                    modes[q, j, k] = mode["value"]
            if localization is not None:
                from petls_pytorch.core.complex import LaplacianSizeError

                try:
                    localization[q][d] = complex_.harmonic_participation(d, float(a), float(b))
                except LaplacianSizeError:
                    if solver_options.get("on_oversize", complex_.on_oversize) != "homology_only":
                        raise
                    localization[q][d] = {
                        "participation_complete": False,
                        "calculation_status": "oversize",
                    }
    return result


def trajectory_signatures(
    frames: Iterable,
    scales: Iterable[float],
    *,
    construction=None,
    construction_kwargs=None,
    device_type: str | torch.device | None = None,
    dimensions=None,
    **options,
) -> Iterator[MultiscaleSignature]:
    """Stream point-cloud frames through a fixed grid, retaining one complex at a time.

    Defaults to Alpha. Supply Rips or another factory accepting points=.
    Pass device_type once to select the same backend for every frame.
    Specify dimensions explicitly for frames with different top dimensions.
    """
    if construction is None:
        from petls_pytorch.variants.alpha import Alpha

        construction = Alpha
    kwargs = dict(construction_kwargs or {})
    if device_type is not None:
        if "device" in kwargs or "device_type" in kwargs:
            raise TypeError("Specify device_type once, directly or in construction_kwargs")
        kwargs["device_type"] = device_type
    grid = tuple(scales)
    dims = None if dimensions is None else tuple(dimensions)
    for frame in frames:
        yield construction(points=frame, **kwargs).multiscale_signature(
            grid, dimensions=dims, **options
        )
