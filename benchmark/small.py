"""Measure small full spectra through the public batch API against a saved CPU reference."""

from __future__ import annotations

import argparse
from itertools import permutations
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from .compare import provenance
from .datasets import generate_dataset


def workload(directory):
    """Reuse exact requests, including their original order within each dataset."""
    report = json.loads((directory / "comparison.json").read_text())
    reference = json.loads((directory / "eigvalsh_cpu_repeat_1.json").read_text())
    if report["preset"] != "standard" or len(reference) != 78:
        raise ValueError("Expected the complete 78-query standard reference")
    batches = []
    for index, config in enumerate(report["configs"], 1):
        rows = [r for r in reference if r["config_index"] == index and 2 <= r["matrix_rows"] <= 512]
        if not rows:
            continue
        options = {
            k: v
            for k, v in config.items()
            if k not in ("dims", "dataset_name", "include_final_request")
        }
        queries = [(r["dim"], r["filtration_a"], r["filtration_b"]) for r in rows]
        expected = []
        for row in rows:
            if row["failed"] or row["skipped"] or row["spectral_nullity"] is None:
                raise ValueError("Unusable CPU spectrum in the reference")
            values = [0.0] * row["spectral_nullity"] + row["positive_eigenvalues"]
            if len(values) != row["matrix_rows"]:
                raise ValueError("Incomplete CPU spectrum in the reference")
            expected.append(values)
        batches.append((config["dataset_name"], options, queries, expected))
    if sum(len(q) for _, _, q, _ in batches) != 40:
        raise ValueError("Expected 40 small standard requests")
    return batches


def measure(batches, device):
    elapsed = 0.0
    for name, options, queries, reference in batches:
        obj = generate_dataset(name=name, device=device, dtype="float64", **options)["complex"]
        if obj.device.type == "cuda":
            torch.cuda.synchronize(obj.device)
        start = perf_counter()
        results = obj.spectra(request_list=queries)
        if obj.device.type == "cuda":
            torch.cuda.synchronize(obj.device)
        elapsed += perf_counter() - start
        for result, query, expected in zip(results, queries, reference, strict=True):
            if tuple(result[:3]) != query:
                raise ValueError("Batch responses are out of order")
            np.testing.assert_allclose(result[3], expected, rtol=1e-3, atol=1e-7)
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=Path("benchmark-results/standard"))
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/small.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    batches = workload(args.reference_dir)
    devices = ("auto", "cuda", "cpu") if torch.cuda.is_available() else ("cpu",)
    series: dict[str, list[float]] = {device: [] for device in devices}
    for device in devices:
        measure(batches, device)
    # Balance order effects. Keep six runs on CPU-only systems as well.
    orders = list(permutations(devices)) if len(devices) > 1 else [devices] * 6
    for order in orders:
        for device in order:
            series[device].append(measure(batches, device))
    data = {
        "metadata": provenance(),
        "requests_per_run": 40,
        "warmups": 1,
        "orders": orders,
        "seconds": series,
        "median_s": {device: median(times) for device, times in series.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(data["median_s"])


if __name__ == "__main__":
    main()
