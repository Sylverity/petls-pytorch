"""Validate scientific workloads, application throughput and sparse scaling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from time import perf_counter

import gudhi
import numpy as np
import torch

from petls_pytorch import Alpha, Complex, Rips, dFlag, trajectory_signatures
from .compare import memory_sample, provenance
from .datasets import generate_point_cloud


def measure(operation, device, repeats, *, keep_results=False):
    """One warmup. No validation, file writes or preparation in timed calls."""

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    operation()
    sync()
    durations = []
    outputs = []
    with memory_sample(device) as memory:
        for _ in range(repeats):
            start = perf_counter()
            value = operation()
            sync()
            durations.append(perf_counter() - start)
            if keep_results:
                outputs.append(value)
            elif len(durations) < repeats:
                del value
    return (outputs if keep_results else value), dict(
        seconds=durations, median_s=float(np.median(durations)), **memory
    )


def analytic(device):
    # The complete graph K6 has one constant mode and five eigenvalues of six.
    for dtype in (torch.float32, torch.float64):
        g = Rips(
            points=[[i, 0] for i in range(6)], max_dim=0, threshold=6, device=device, dtype=dtype
        )
        for method in ("full", "partial"):
            s = g.multiscale_signature([6], [0], spectral_mode=method, include_participation=True)
            np.testing.assert_allclose(s.positive_eigenvalues[0, 0, :5], 6, rtol=1e-5)
            np.testing.assert_equal(s.betti, [[1]])
            np.testing.assert_allclose(
                [item["participation"] for item in s.participation[0][0]["point_participation"]],
                1 / 6,
                atol=1e-6,
            )
    # A weighted octahedral shell fills between scales 0 and 0.25.
    a = Alpha(points=np.vstack((np.eye(3), -np.eye(3))), weights=[0.8] * 6, device=device)
    np.testing.assert_equal(a.betti_numbers_at(0.0)[2], 1)
    shell = a.multiscale_signature([0, 0.25], [2], pairing="all", include_participation=True)
    np.testing.assert_equal(shell.betti[:, 0], [1, 0, 0])
    np.testing.assert_allclose(
        [d[2]["total_participation"] for d in shell.participation], [1, 0, 0], atol=1e-8
    )
    return {"complete_graph": "passed", "weighted_octahedron": "passed"}


def repeated_paths(device, repeats, components):
    # A large, very sparse, high-nullity problem with a closed-form spectrum.
    st = gudhi.SimplexTree()
    for i in range(10 * components):
        if i % 10:
            st.insert([i - 1, i], filtration=0)
    graph, build = measure(lambda: Complex(simplex_tree=st, device=device), device, repeats)
    results, timing = measure(
        lambda: graph.positive_spectrum(0, 0), device, repeats, keep_results=True
    )
    expected = 2 - 2 * np.cos(np.pi / 10)
    for result in results:
        modes = result["positive_modes"]
        np.testing.assert_equal(result["betti"], components)
        np.testing.assert_allclose([m["value"] for m in modes], np.full(8, expected), rtol=1e-3)
        if any(m["quality"] == "unavailable" for m in modes):
            raise ValueError("Unusable path spectrum")
    return {
        "matrix_rows": result["matrix_rows"],
        "components": components,
        "gap": result["least_nonzero_eigenvalue"],
        "exact_gap": float(expected),
        "iterations": result["iterations"],
        "solver": result["spectrum_solver"],
        "complex_from_tree": build,
        "warm_query": timing,
    }


def directed_graph(repeats, n):
    # Disjoint directed cycles with known one-dimensional homology.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "cycles.flag"
        path.write_text(
            "dim 0\n"
            + "0 " * n
            + "\ndim 1\n"
            + "".join(f"{i} {i + 1 if i % 10 != 9 else i - 9} 0\n" for i in range(n))
        )
        graph, timing = measure(lambda: dFlag(str(path), max_dim=2, device="cpu"), "cpu", repeats)
        matrix = graph.get_L_sparse(1, 0)
        np.testing.assert_equal(matrix.nnz, 3 * n)
        np.testing.assert_allclose(
            np.linalg.eigvalsh(matrix[:10, :10].toarray()),
            np.sort(2 - 2 * np.cos(2 * np.pi * np.arange(10) / 10)),
            atol=1e-10,
        )
        return {"vertices": n, "edges": n, "nonzeros": matrix.nnz, "parse_and_build": timing}


def sweep(repeats):
    a = Alpha(points=generate_point_cloud("torus", 500, 42), max_dim=3, device="cpu")
    scales = np.linspace(0, 2, 200)

    def sparse_sweep():
        a.clear_cache()
        for scale in scales:
            a.get_L_sparse(2, scale)
        return a.cached_submatrix_bytes

    size, cache = measure(sparse_sweep, "cpu", repeats)
    a.clear_cache()

    # Compare a batch with exactly the same supported scalar queries.
    def scalar():
        return np.array([[a.persistent_betti(d, t, t) for d in range(3)] for t in scales])

    values, loop = measure(scalar, "cpu", repeats)
    curve, batch = measure(
        lambda: a.multiscale_signature(scales, range(3), spectral_mode="none"), "cpu", repeats
    )
    np.testing.assert_equal(curve.betti, values)
    return {
        "scales": len(scales),
        "retained_tensor_bytes": size,
        "sparse_construction": cache,
        "scalar_betti": loop,
        "batched_betti": batch,
    }


def crystal_frames():
    from examples.theobromine_crystal.render_demo import (
        build_supercell,
        molecular_points_and_weights,
    )

    path = Path(__file__).resolve().parents[1] / "examples/theobromine_crystal/7235246.cif"
    molecules = build_supercell(path, repeats=(4, 5, 1))
    xyz, weights = molecular_points_and_weights(molecules)
    rng = np.random.default_rng(42)
    return [xyz, *(xyz + rng.normal(0, 0.03, xyz.shape) for _ in range(3))], weights


def crystal(device, repeats):
    frames, weights = crystal_frames()
    scales = [4.0, 8.0, 11.0, 13.5, 15.0]

    def trajectory():
        return list(
            trajectory_signatures(
                frames,
                scales,
                dimensions=[1, 2],
                construction_kwargs=dict(weights=weights, device=device, max_alpha_square=18),
            )
        )

    runs, timing = measure(trajectory, device, repeats, keep_results=True)
    checked = 0
    for signatures in runs:
        for frame, sig in zip(frames, signatures, strict=True):
            reference = Alpha(
                points=frame, weights=weights, max_dim=3, max_alpha_square=18, device="cpu"
            )
            for q, t in enumerate(scales):
                for j, d in enumerate(sig.dimensions):
                    values = np.array(reference.nonzero_spectra(d, t, t))[:8]
                    actual = sig.positive_eigenvalues[q, j]
                    np.testing.assert_allclose(
                        actual[np.isfinite(actual)], values, rtol=1e-3, atol=1e-7
                    )
                    np.testing.assert_equal(sig.betti[q, j], reference.persistent_betti(d, t, t))
                    checked += 1
    return {
        "frames": len(frames),
        "molecules": len(weights),
        "scales": scales,
        "checked": checked,
        "trajectory": timing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", choices=["cpu", "cuda"], nargs="+", default=["cpu", "cuda"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--paths-only", action="store_true", help="Run only the high-nullity graph benchmark"
    )
    parser.add_argument("--components", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/science.json"))
    args = parser.parse_args()
    if args.components < 8 or args.repeats < 1:
        parser.error("At least 8 components and 1 repeat required")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    report = {"metadata": provenance(), "repeats": args.repeats}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def record(key, work):
        print(key, flush=True)
        report[key] = work
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    if not args.paths_only:
        record("sweep", sweep(args.repeats))
        record("directed_graph", directed_graph(args.repeats, 50000))
    for device in args.devices:
        record("paths_" + device, repeated_paths(device, args.repeats, args.components))
        if not args.paths_only:
            record("analytic_" + device, analytic(device))
            record("crystal_" + device, crystal(device, args.repeats))


if __name__ == "__main__":
    main()
