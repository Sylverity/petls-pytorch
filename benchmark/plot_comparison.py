"""Plot validated benchmark.compare reports with a shared time axis."""

import argparse
import json
from pathlib import Path

import numpy as np


def measurements(path):
    report = json.loads(path.read_text())
    data = []
    for name in ("partial_cpu", "eigvalsh_cpu", "partial_cuda", "eigvalsh_cuda"):
        result = report["results"][name]
        times = [
            row["attempted_time_sec"] + row["complex_build_time_sec"]
            for row in result["repeat_summaries"]
        ]
        if (
            result["failed_requests"]
            or result["skipped_requests"]
            or result["validation_failures"]
            or not times
            or len(times) != report["measured_repeats"]
            or result["validated_requests"] != result["requests_per_repeat"] * len(times)
        ):
            raise ValueError(f"Incomplete comparison in {path} for {name}")
        data.append((min(times), np.median(times), max(times)))
    return report["preset"], np.array(data)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = [measurements(path) for path in args.reports]
    colors = ["#087e83", "#496398"]
    ink = "#102943"
    fig, axes = plt.subplots(
        len(runs), 1, figsize=(10, 1.62 * len(runs) + 1.6), squeeze=False, sharex=True
    )
    height = fig.get_figheight()
    fig.subplots_adjust(
        left=0.22, right=0.97, top=1 - 1.1 / height, bottom=0.55 / height, hspace=0.3
    )
    fig.text(
        0.03,
        1 - 0.34 / height,
        "Pipeline time by solver and device",
        fontsize=17,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.03,
        1 - 0.68 / height,
        "Median seconds   /   whiskers show the full range",
        color="#48637a",
        fontsize=11,
    )
    fig.legend(
        handles=[
            Patch(color=c, label=t) for c, t in zip(colors, ["Up to 8 modes", "Full spectrum"])
        ],
        loc="upper right",
        frameon=False,
        labelcolor=ink,
        bbox_to_anchor=(0.98, 1 - 0.07 / height),
        fontsize=11,
    )
    longest = max(data[:, 2].max() for _, data in runs)
    for ax, (preset, data) in zip(axes[:, 0], runs, strict=True):
        low, med, high = data.T
        y = np.array([3.4, 2.4, 1, 0])
        ax.barh(y, med, color=colors * 2, height=0.82)
        ax.errorbar(
            med, y, xerr=[med - low, high - med], fmt="none", ecolor=ink, capsize=3.5, lw=1.5
        )
        for p, m, h in zip(y, med, high, strict=True):
            ax.text(h + 0.013 * longest, p, f"{m:.2f}", va="center", fontsize=10, color=ink)
        ax.set_yticks([2.9, 0.5], ["CPU", "CUDA"], fontsize=10)
        label = "Mixed" if preset == "quick" else preset.title()
        ax.text(
            -0.257,
            0.5,
            label,
            transform=ax.transAxes,
            fontsize=12,
            color=ink,
            weight="bold",
            va="center",
        )
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dae4ec")
        ax.tick_params(length=0, pad=7, colors=ink)
    axes[0, 0].set_xlim(0, longest * 1.12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
