# petls-pytorch

[![PyPI](https://img.shields.io/pypi/v/petls-pytorch.svg)](https://pypi.org/project/petls-pytorch/)
[![CI](https://github.com/Sylverity/petls-pytorch/actions/workflows/ci.yml/badge.svg)](https://github.com/Sylverity/petls-pytorch/actions/workflows/ci.yml)
[![Security](https://github.com/Sylverity/petls-pytorch/actions/workflows/security.yml/badge.svg)](https://github.com/Sylverity/petls-pytorch/actions/workflows/security.yml)
[![Python](https://img.shields.io/pypi/pyversions/petls-pytorch.svg)](https://pypi.org/project/petls-pytorch/)
[![License](https://img.shields.io/pypi/l/petls-pytorch.svg)](https://github.com/Sylverity/petls-pytorch/blob/main/LICENSE)

<p align="center">
  <img src="https://raw.githubusercontent.com/Sylverity/petls-pytorch/main/docs/assets/petls-topology-hero.png" alt="Alpha complex on a torus with two independent cycles highlighted" width="800" />
</p>

<p align="center"><em>One component, two independent tunnels, one enclosed surface: β = (1, 2, 1).</em></p>

**PETLS-PyTorch turns point clouds, graphs, and molecular trajectories into
multiscale topological signatures, with PyTorch-native CPU and CUDA
eigensolvers.** It answers three complementary questions:

- **What persists?** Betti numbers and persistence intervals track components,
  tunnels, and voids across scale.
- **How is it organized?** Persistent-Laplacian spectra distinguish structures
  that have the same hole counts but different geometry or connectivity.
- **Where is it?** Harmonic representatives and basis-invariant participation
  scores map topological structure back to supporting points, simplices, or
  molecules.

The hero is an actual Alpha complex at `α² = 0.30`; the magenta and cyan paths
represent its two independent one-dimensional classes. The
[figure source](https://github.com/Sylverity/petls-pytorch/blob/main/examples/torus_hero/render_hero.py) is fully reproducible.

## Performance

On a **10,900-row** Alpha Laplacian, the default solver returned eight positive
modes in **1.05 s on CUDA** and **1.32 s on CPU**, including complex construction.
The full spectrum took 7.12 s and 13.15 s, respectively. On smaller problems
the full solver was often faster. Choose it when you need every eigenvalue.

| Workload | CPU, up to 8 modes | CUDA, up to 8 modes | CPU, full | CUDA, full |
|---|---:|---:|---:|---:|
| Standard · 78 queries · up to 2,377 rows | 3.58 s | 2.69 s | 3.36 s | 2.11 s |
| Mixed · 48 queries · up to 5,990 rows | 6.25 s | 5.76 s | 11.56 s | 5.40 s |
| Persistent · 2 queries · up to 7,455 rows | 2.26 s | 2.58 s | 7.05 s | 3.48 s |
| Large · 1 ordinary query · 10,900 rows | 1.32 s | 1.05 s | 13.15 s | 7.12 s |

Measured December 17, 2026 with the development checkout, PyTorch 2.15.0,
float64, four CPU threads on an i7-13700K, and one RTX 4070 Ti under WSL2.
Each time is a median of three pipelines after one warmup. Pipelines include
dataset and complex construction, homology, operator construction, solving
and result processing. Full CUDA runs can use the CPU eigensolver for 2–512
rows. All 1,548 measured requests passed, including the CPU reference rows.
The mixed workload's full CUDA pipeline was **35% shorter** than the
pre-change implementation on the same inputs. Full CPU time rose by 3%.

On a separate **one-million-row sparse graph** made of 100,000 disjoint
ten-vertex paths, eight positive modes took **2.94 s on CUDA** and **34.93 s
on CPU** per warm query. This excludes complex construction. All eight
matched the analytic spectrum. Repeated identical components are especially
favorable for the iterative solver.

The Alpha presets retain tetrahedra so that dimension-two classes can die.
The [benchmark report](https://github.com/Sylverity/petls-pytorch/blob/main/docs/benchmarks-2026-12-17.md)
includes a [CPU/CUDA timing chart](https://raw.githubusercontent.com/Sylverity/petls-pytorch/main/docs/assets/benchmarks-2026-12-17.png),
repeat ranges, memory, analytic tests, graph scaling, molecular frames,
and before/after comparisons. Reproduce a comparison from a checkout with

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  uv run --locked --extra benchmark python -m benchmark.compare --preset standard \
  --threads 4 --warmups 1 --repeats 3 --output-dir benchmark-results/standard
```

## Install

Install the published release from PyPI:

```bash
pip install --upgrade petls-pytorch
```

The multiscale API and precision changes require **petls-pytorch 1.3.0** or
later. To use a checkout containing these changes, install from source.

```bash
git clone https://github.com/Sylverity/petls-pytorch.git
cd petls-pytorch
python -m pip install -e .
```

Version 1.3.0 requires CPython 3.11–3.14.
Release 1.2.0 supported Python 3.10; the minimum was raised to use Pillow 13
security fixes throughout the optional analysis, benchmark, and development dependencies.
For GPU execution, install the CUDA-enabled
PyTorch build appropriate for your system using the
[official PyTorch installer](https://pytorch.org/get-started/locally/).

Optional extras add benchmark datasets (`petls-pytorch[benchmark]`) or the CIF
and plotting dependencies used by the crystal demo
(`petls-pytorch[analysis]`).

## Quick start

```python
import torch
import petls_pytorch

alpha = petls_pytorch.Alpha(
    points=[[0, 0], [1, 0], [1, 1], [0, 1]],
    weights=[0.20, 0.18, 0.20, 0.18],
    max_dim=2,
    max_alpha_square=1.0,
    device="cuda" if torch.cuda.is_available() else "cpu",
    dtype=torch.float64,
)

scale = 0.10  # The square's edges have entered; its interior is still unfilled.
summary = alpha.topology_summary(dimensions=(0, 1), a=scale, b=scale)
modes = alpha.positive_spectrum(dim=1, a=scale, positive_modes=8)
# Explicit full spectrum, when needed:
# spectrum = alpha.spectra(dim=1, a=scale, b=scale)
intervals = alpha.persistence_intervals(dim=1)
features = alpha.harmonic_features(dim=1, a=scale)
participation = alpha.harmonic_participation(dim=1, a=scale)

print(summary["betti"])  # {0: 1, 1: 1}
if participation["participation_complete"]:
    point_scores = participation["point_participation"]
```

Here `a == b` describes topology at one scale; `a < b` requests a persistent
Laplacian between scales. Alpha scales are squared-radius/power filtration
values. Up to eight positive modes are requested; this example has only three,
with eigenvalues approximately `2, 2, 4`.

Supported constructions:

| Construction | Class | Typical input |
|---|---|---|
| Weighted or ordinary Alpha | `Alpha` | Point coordinates and optional power weights |
| Vietoris–Rips | `Rips` | Point coordinates or a distance matrix |
| Directed flag | `dFlag` | Weighted directed graphs in `.flag` format |
| Cellular sheaf | `PersistentSheafLaplacian` | Filtered complexes with restriction maps |

All constructions provide `get_L()`, `spectra()`, `eigenpairs()`,
`topology_summary()`, and `estimate_laplacian()`. `persistence_intervals()` and
`positive_spectrum()` require a retained Gudhi simplex tree, as in `Alpha`,
`Rips`, or `Complex(simplex_tree=...)`. Directed-flag and sheaf summaries use the
existing spectral path and infer Betti counts from numerical Laplacian nullity.
Harmonic localization requires simplex mappings: these are retained by `Alpha`,
`Rips`, and `dFlag`, but not by `PersistentSheafLaplacian`.

## Measure an entire filtration

```python
# Continue with the weighted square above.
signature = alpha.multiscale_signature(
    scales=[0.0, 0.1, 0.4], dimensions=[0, 1], pairing="all", positive_modes=3
)
print(signature.surface("betti")[:, :, 1])  # β₁ by start and end scale
features = signature.to_torch()["positive_eigenvalues"]
valid = features.isfinite()
signature.to_csv("square.csv")
```

Use ordinary scales for a curve, successive pairs for adjacent scales, or all
pairs for a persistent surface. For just Betti numbers pass
`spectral_mode="none"`. Missing modes and unknown counts are NaN in exported
arrays. See the [multiscale tutorial](https://github.com/Sylverity/petls-pytorch/blob/main/docs/multiscale.md)
for frame-by-frame trajectories, graph analysis, localization and validation.

**Choosing dimensions matters.** To measure cavities in three-dimensional
point clouds, use `Alpha(max_dim=3, ...)` and query dimension 2. Setting
`max_dim=2` drops tetrahedra, leaving their bounding surfaces unfilled.
Rips retains one extra dimension automatically. For larger Rips inputs
supply a finite distance threshold and check `Rips.estimate_construction(n)`.

## From a crystal to an interpretable signature

![Weighted-Alpha filtration of a 160-molecule theobromine crystal](https://raw.githubusercontent.com/Sylverity/petls-pytorch/main/docs/assets/theobromine-crystal-topology.gif)

This example reduces a public experimental **160-molecule,
1,920-heavy-atom crystal** to a scale-dependent signature:

- **Left:** the violet Alpha scaffold grows through the crystal; the magenta
  cage localizes one selected harmonic 2-cycle to the molecules supporting it.
- **Top right:** `β₀`, `β₁`, and `β₂` count connected regions, tunnels, and
  enclosed voids. The white cursor marks the scale rendered on the left.
- **Bottom right:** the smallest positive 1- and 2-Laplacian eigenvalues reveal
  organization that Betti numbers alone cannot distinguish.

Applied frame-by-frame, the same workflow creates interpretable time series for
assembly transitions, packing changes, persistent scale ranges, and the
molecules driving each change.

The [complete demo](https://github.com/Sylverity/petls-pytorch/blob/main/examples/theobromine_crystal/render_demo.py),
[reproduction guide](https://github.com/Sylverity/petls-pytorch/blob/main/examples/theobromine_crystal/README.md), and
[public experimental CIF](https://github.com/Sylverity/petls-pytorch/blob/main/examples/theobromine_crystal/7235246.cif) are included.
This is a finite-supercell demonstration, not periodic homology or a binding
energetics calculation.

## Numerical behavior

- CPU is the default; select `"cuda"` explicitly or use `"auto"`.
- All constructors now default to `float64`. Explicit `float32` uses a wider
  default zero tolerance. The partial positive-mode solver computes in `float64`.
- When a sparse solve cannot determine the whole kernel, `spectral_nullity`
  is `None`. Without independent homology the Betti number is also unknown.
  Look for `nullity_lower_bound` in the summary before interpreting counts.
- Gudhi persistence is the authoritative homology source for Gudhi-backed
  complexes, while numerical nullity and spectral diagnostics are reported
  separately.
- Gudhi homology uses coefficients modulo 11; the Laplacian uses real coefficients.
  The positive-mode solver selects values from the real operator. Full float32
  summaries flag disagreement with homology and withhold the gap until checked
  at higher precision.
- `harmonic_participation()` localizes the harmonic space using projector-diagonal
  scores, invariant to rotations of a complete harmonic basis. Each simplex's
  score is shared equally among its vertices; the total equals the number of
  recovered harmonic directions. Labels are retained when available. These
  scores localize the harmonic space collectively; individual basis vectors are
  not canonical persistence-interval representatives. For truncated results,
  check `participation_complete` before comparing whole-space scores.
- Gudhi-backed `topology_summary()` defaults to requesting eight leading positive
  modes. `positive_spectrum()` exposes the same solver directly; small problems
  use a complete device eigensolve internally.
- In the partial solver, sparse operator applications, projected eigensolves,
  and residual checks stay on the selected device in float64, with no CPU
  eigensolver fallback. Geometry and boundary indexing can still use CPU.
- Large partial persistent solves apply a Schur correction without materializing
  the full dense Laplacian. The active eliminated block is dense and factored
  on the device; numerically singular blocks use a pseudoinverse. Allocation
  guards still apply.
- Large partial solves work in `range(L)` with a block independent of Betti
  multiplicity. They stop when the requested positive modes meet the configured
  relative residual tolerance, or reach the iteration limit; they do not
  rediscover the harmonic kernel.
- Each partial-solver mode reports its residual and `certified`, `approximate`, or
  `unavailable` quality. Range reconstruction and orthogonality are audited.
  These labels describe numerical checks, not formal eigenvalue enclosures.
  Numerical nullity is `None` for range solves; authoritative homology remains
  available. Small complete solves still compare numerical nullity to homology.
- `spectra()` and `eigenpairs()` retain their configured solver behavior; the
  default `eigvalsh` route computes a complete spectrum. Use
  `spectral_mode="full"` to check the kernel boundary with eigenpairs; boundary-only complexes
  also use that path. Its legacy sparse ordinary solver uses SciPy on CPU.
- Harmonic localization uses a complete solve within the dense limits by default.
  Oversized ordinary localization can use a sparse solve with truncated output;
  persistent localization still requires a dense Laplacian and observes the
  allocation guards.

See [technical notes](https://github.com/Sylverity/petls-pytorch/blob/main/docs/technical-notes.md) for filtration semantics, solver
selection, localization behavior, allocation controls, the `.flag` format, and
the full benchmark command set.

## Project

PETLS-PyTorch is a clean-room, PyTorch-native implementation built on the
foundational persistent-Laplacian work of Ben Jones, Guo-Wei Wei, and the
[PETLS project](https://github.com/bdjones13/PETLS). The reference
[documentation](https://www.benjones-math.com/software/PETLS/) and
[paper](https://arxiv.org/abs/2508.11560) define the shared mathematical context;
parity tests cover common workflows without incorporating original source code.

Issues and pull requests are welcome. See [CONTRIBUTING.md](https://github.com/Sylverity/petls-pytorch/blob/main/CONTRIBUTING.md) for
development setup and checks. Licensed under [Apache-2.0](https://github.com/Sylverity/petls-pytorch/blob/main/LICENSE).

## Citation

If you use `petls-pytorch` in research, cite this software and the original
PETLS paper.

```bibtex
@software{marston2026petlspytorch,
  title     = {petls-pytorch: A PyTorch-native implementation of persistent topological Laplacians},
  author    = {Marston, Sumner K.},
  year      = {2026},
  publisher = {Sylverity Research},
  url       = {https://github.com/Sylverity/petls-pytorch}
}

@misc{jones2025petlspersistenttopologicallaplacian,
  title         = {PETLS: PErsistent Topological Laplacian Software},
  author        = {Benjamin Jones and Guo-Wei Wei},
  year          = {2025},
  eprint        = {2508.11560},
  archivePrefix = {arXiv},
  primaryClass  = {math.AT},
  url           = {https://arxiv.org/abs/2508.11560}
}
```
