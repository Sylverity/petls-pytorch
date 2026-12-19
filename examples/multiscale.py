"""Run a square filtration, a point-cloud trajectory and a directed graph.

From a checkout, run python examples/multiscale.py --output signature.csv
"""

import argparse
from pathlib import Path
import tempfile

import numpy as np
import torch

from petls_pytorch import Alpha, Rips, dFlag, trajectory_signatures


def main(output: Path | None = None, device: str = "auto"):
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    scales = [0.0, 0.3, 0.6]
    square = Alpha(points=points, point_labels=list("ABCD"), device_type=device)
    print("Device", square.device)
    sig = square.multiscale_signature(
        scales, dimensions=[0, 1], pairing="all", positive_modes=3, include_participation=True
    )
    print("Persistent first Betti numbers (rows are birth scales)")
    print(sig.surface("betti")[:, :, 1])
    np.testing.assert_allclose(sig.surface("positive_eigenvalues")[1, 1, 1], [2, 2, 4])
    assert sig.surface("betti")[1, 1, 1] == 1
    assert sig.surface("betti")[1, 2, 1] == 0
    # In lexicographic pair order, query 3 is (0.3, 0.3).
    support = sig.participation[3][1]
    if support["participation_complete"]:
        print("Loop participation", support["point_participation"])
    if output is not None:
        sig.to_csv(output)

    # The same square expands over time. Coordinates keep their vertex IDs.
    frames = (points * size for size in (1.0, 1.25, 1.5))
    series = trajectory_signatures(frames, scales, dimensions=[0, 1], device_type=device)
    counts = torch.stack([s.to_torch()["betti"] for s in series])
    print("First Betti number at scale 0.3 by frame", counts[:, 1, 1].tolist())
    assert counts[:, 1, 1].tolist() == [1, 0, 0]

    # A 4-cycle has one independent loop. Its Laplacian has gap 2.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ring.flag"
        path.write_text("dim 0\n0 0 0 0\ndim 1\n0 1 1\n1 2 1\n2 3 1\n3 0 1\n")
        graph = dFlag(str(path), max_dim=2, device_type=device)
        ring = graph.multiscale_signature([0, 1], dimensions=[0, 1])
        np.testing.assert_equal(ring.betti, [[4, 0], [1, 1]])
        np.testing.assert_allclose(ring.spectral_gaps[1], [2, 2])
        print("Graph Betti numbers", ring.betti.tolist())

    # Check a nontrivial gap independently against the analytic complete graph.
    complete = Rips(points=points, threshold=2, max_dim=0, device_type=device)
    modes = complete.positive_spectrum(0, 2)
    np.testing.assert_allclose([m["value"] for m in modes["positive_modes"]], [4, 4, 4])
    print("All analytic checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    args = parser.parse_args()
    main(args.output, args.device)
