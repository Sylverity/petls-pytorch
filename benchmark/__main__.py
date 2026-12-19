"""
PETLS Benchmark CLI

Usage:
    python -m benchmark --preset standard --package petls-pytorch
    python -m benchmark --dataset torus --n_points 5000 --complex alpha --max_dim 3
    python -m benchmark --preset quick --package petls --algorithm selfadjoint

Presets:
    quick      : Mixed Alpha workload, fewer queries but larger matrices than standard
    standard   : Representative CPU/GPU comparison workload
    persistent : Two persistent 1-Laplacians on a 1,500-point torus
    large      : Final 2-Laplacian on a 900-point torus
    stress     : Large GPU stress test, may take a long time
    intensive  : Very large GPU stress test (~30+ min)
    extreme    : Push hardware to its limits (> 1 hour)
"""

import argparse
import sys
from pathlib import Path

from .runner import BenchmarkRunner
from .datasets import list_datasets


PRESETS = {
    "quick": {
        "name": "quick_smoke",
        "configs": [
            {
                "dataset_name": dataset,
                "n_points": points,
                "complex_type": "alpha",
                "max_dim": 3,
                "dims": [0, 1, 2],
                "num_filtrations": 8,
            }
            for dataset, points in [("torus", 500), ("sphere", 300)]
        ],
    },
    "standard": {
        "name": "representative",
        "configs": [
            {
                "dataset_name": dataset,
                "n_points": points,
                "complex_type": "alpha",
                "max_dim": 3,
                "dims": [0, 1, 2],
                "num_filtrations": 6,
                "include_final_request": False,
            }
            for dataset, points in [
                ("torus", 300),
                ("sphere", 250),
                ("swiss_roll", 300),
                ("klein_bottle", 250),
            ]
        ]
        + [
            {
                "dataset_name": "torus",
                "n_points": 90,
                "complex_type": "rips",
                "max_dim": 2,
                "num_filtrations": 6,
                "rips_threshold_quantile": 0.12,
            },
        ],
    },
    "persistent": {
        "name": "persistent_alpha",
        "configs": [
            {
                "dataset_name": "torus",
                "n_points": 1500,
                "complex_type": "alpha",
                "max_dim": 3,
                "dims": [1],
                "filtration_pairs": [(0.05, 0.0625), (0.25, 0.30)],
            },
        ],
    },
    "large": {
        "name": "large_alpha",
        "configs": [
            {
                "dataset_name": "torus",
                "n_points": 900,
                "complex_type": "alpha",
                "max_dim": 3,
                "dims": [2],
                "filtration_mode": "final",
                "num_filtrations": 1,
            },
        ],
    },
    "stress": {
        "name": "stress",
        "configs": [
            {
                "dataset_name": dataset,
                "n_points": points,
                "complex_type": "alpha",
                "max_dim": 3,
                "num_filtrations": 16,
                "max_matrix_rows": 12000,
            }
            for dataset, points in [("torus", 2000), ("sphere", 1500), ("swiss_roll", 2000)]
        ],
    },
    "intensive": {
        "name": "intensive",
        "configs": [
            {
                "dataset_name": dataset,
                "n_points": points,
                "complex_type": "alpha",
                "max_dim": 3,
                "num_filtrations": 24,
            }
            for dataset, points in [
                ("torus", 5000),
                ("sphere", 5000),
                ("swiss_roll", 5000),
                ("klein_bottle", 3000),
            ]
        ],
    },
    "extreme": {
        "name": "extreme",
        "configs": [
            {
                "dataset_name": dataset,
                "n_points": points,
                "complex_type": "alpha",
                "max_dim": 3,
                "num_filtrations": 32,
                "filtration_mode": "early",
            }
            for dataset, points in [("torus", 8000), ("sphere", 8000), ("swiss_roll", 8000)]
        ]
        + [
            {
                "dataset_name": "torus",
                "n_points": 3000,
                "complex_type": "rips",
                "max_dim": 3,
                "num_filtrations": 20,
                "filtration_mode": "quantile",
            },
        ],
    },
}


def main():
    parser = argparse.ArgumentParser(
        description="Performance comparison against the reference PETLS implementation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available datasets: {", ".join(list_datasets())}
Available presets:  {", ".join(PRESETS.keys())}

Examples:
  # Mixed Alpha workload
  python -m benchmark --preset quick --package petls-pytorch

  # CPU/GPU comparison runs with the same workload
  python -m benchmark --preset standard --package petls --algorithm selfadjoint
  python -m benchmark --preset standard --package petls-pytorch --algorithm eigvalsh --device cuda

  # GPU stress test
  python -m benchmark --preset stress --package petls-pytorch --algorithm eigvalsh --device cuda

  # Single custom run
  python -m benchmark --dataset torus --n_points 5000 --complex alpha --max_dim 3 --package petls-pytorch
""",
    )
    parser.add_argument(
        "--preset", type=str, choices=list(PRESETS.keys()), help="Run a predefined benchmark preset"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=list_datasets(),
        help="Dataset name for a single run without a preset",
    )
    parser.add_argument(
        "--n_points", type=int, default=2000, help="Number of points (default: 2000)"
    )
    parser.add_argument(
        "--complex",
        type=str,
        choices=["alpha", "rips"],
        default="alpha",
        help="Complex type (default: alpha)",
    )
    parser.add_argument(
        "--max_dim", type=int, default=3, help="Maximum simplicial dimension (default: 3)"
    )
    parser.add_argument(
        "--num_filtrations",
        type=int,
        default=20,
        help="Number of sampled filtrations (default: 20)",
    )
    parser.add_argument(
        "--filtration_mode",
        type=str,
        choices=["quantile", "log", "early", "final"],
        default="quantile",
        help="Filtration sampling strategy",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default="eigvalsh",
        help="Eigenvalue algorithm (petls-pytorch: partial, eigvalsh, or sparse)",
    )
    parser.add_argument(
        "--package",
        type=str,
        choices=["petls", "petls-pytorch"],
        default="petls-pytorch",
        help="Backend package to benchmark (default: petls-pytorch)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./benchmark-results/results",
        help="Directory to write results",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch execution device (cpu, cuda or cuda:N)",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float64"],
        default="float32",
        help="PyTorch benchmark dtype (default: float32)",
    )
    parser.add_argument(
        "--max_matrix_rows",
        type=int,
        default=None,
        help="Skip eigensolves whose estimated matrix rows exceed this cap",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--list", action="store_true", help="List available datasets and presets")

    args = parser.parse_args()

    if args.list:
        print("Available datasets:")
        for d in list_datasets():
            print(f"  - {d}")
        print("\nAvailable presets:")
        for p, cfg in PRESETS.items():
            print(f"  - {p}: {len(cfg['configs'])} config(s)")
        return 0

    runner = BenchmarkRunner(
        output_dir=args.output_dir,
        algorithm=args.algorithm,
        device=args.device,
        package=args.package,
        verbose=True,
        max_matrix_rows=args.max_matrix_rows,
        dtype=args.dtype,
    )

    if args.preset:
        preset = PRESETS[args.preset]
        print(f"\n{'#' * 60}")
        print(f"# Running preset: {args.preset}")
        print(f"# Package:        {args.package}")
        print(f"# Algorithm:      {args.algorithm}")
        print(f"# Device:         {args.device if args.package == 'petls-pytorch' else 'cpu'}")
        print(f"# Dtype:          {args.dtype if args.package == 'petls-pytorch' else 'native'}")
        print(f"# Output:         {args.output_dir}")
        print(f"{'#' * 60}\n")
        name = f"{args.package}_{preset['name']}"
        configs = [dict(config, seed=args.seed) for config in preset["configs"]]
    elif args.dataset is not None:
        name = f"{args.package}_{args.dataset}_{args.n_points}_{args.complex}"
        configs = [
            {
                "dataset_name": args.dataset,
                "n_points": args.n_points,
                "complex_type": args.complex,
                "max_dim": args.max_dim,
                "num_filtrations": args.num_filtrations,
                "filtration_mode": args.filtration_mode,
                "seed": args.seed,
                "max_matrix_rows": args.max_matrix_rows,
            }
        ]
    else:
        print("Error: must specify --dataset or --preset")
        parser.print_help()
        return 1

    runner.run_suite(name=name, configs=configs)
    print(f"\nResults written to: {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
