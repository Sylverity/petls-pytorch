# petls-pytorch

[![PyPI](https://img.shields.io/pypi/v/petls-pytorch.svg)](https://pypi.org/project/petls-pytorch/)
[![CI](https://github.com/Sylverity/petls-pytorch/actions/workflows/ci.yml/badge.svg)](https://github.com/Sylverity/petls-pytorch/actions/workflows/ci.yml)
[![Security](https://github.com/Sylverity/petls-pytorch/actions/workflows/security.yml/badge.svg)](https://github.com/Sylverity/petls-pytorch/actions/workflows/security.yml)
[![Python](https://img.shields.io/pypi/pyversions/petls-pytorch.svg)](https://pypi.org/project/petls-pytorch/)
[![License](https://img.shields.io/pypi/l/petls-pytorch.svg)](https://github.com/Sylverity/petls-pytorch/blob/main/LICENSE)

<p align="center">
  <img src="https://raw.githubusercontent.com/Sylverity/petls-pytorch/main/docs/assets/petls-topology-hero.png" alt="Alpha complex on a torus with two independent cycles highlighted" width="800" />
</p>

<p align="center"><em>The magenta and cyan loops trace two independent cycles in the torus Alpha complex at α² = 0.30, where β = (1, 2, 1).</em> <a href="https://github.com/Sylverity/petls-pytorch/blob/main/examples/torus_hero/render_hero.py">Figure source</a></p>

**PETLS-PyTorch** computes persistent Laplacian spectra, Betti numbers and
harmonic localization on CPU and CUDA with PyTorch.

- **Topology** — Track components, tunnels and cavities across scales with
  Betti numbers and persistence intervals.
- **Geometry** — Use eigenvalues to distinguish shapes with identical Betti counts.
- **Localization** — Map harmonic representatives and basis-invariant
  participation scores back to points, simplices or molecules.

## Performance

On a **10,900-row Alpha 2-Laplacian**, eight positive modes took **1.29 s
on CUDA** and **1.37 s on CPU**, including complex construction. The full
spectrum took **7.38 s on CUDA** and **13.41 s on CPU**. The eight approximate
CUDA values matched the full CPU reference within `7e-8` relative error.

- **A few modes on a large complex.** Use `positive_spectrum()`. On the
  10,900-row problem, peak CUDA tensor allocation fell from 5,452.7 MiB
  for the full spectrum to 44.5 MiB for eight modes.
- **Every eigenvalue.** Use `spectra()` with the default solver. For
  eigenvector checks near zero, pass `spectral_mode="full"` to
  `topology_summary()`. The timings below exclude those extra checks.
- **Many small matrices.** Pass queries together with `spectra(request_list=...)`.
  For 40 full spectra with 2–512 rows, automatic placement took **95 ms**
  versus 230 ms before optimization. Explicit CPU took 98 ms and explicit
  CUDA took 278 ms. These six-run medians exclude complex setup. CPU
  and automatic placement used up to four concurrent solves.

| Workload | CPU, up to 8 modes | CUDA, up to 8 modes | CPU, full | CUDA, full |
|---|---:|---:|---:|---:|
| Standard · 78 queries · up to 2,377 rows | 2.92 s | 2.47 s | 2.71 s | 1.88 s |
| Mixed · 48 queries · up to 5,990 rows | 5.21 s | 5.48 s | 10.36 s | 5.20 s |
| Persistent · 2 queries · up to 7,455 rows | 2.26 s | 2.74 s | 6.99 s | 3.52 s |
| Large · 1 ordinary query · 10,900 rows | 1.37 s | 1.29 s | 13.41 s | 7.38 s |

These medians cover point generation through result processing, one request
at a time, over three runs after one warmup. All 1,548 measured requests
passed validation. We used PyTorch 2.15.0 in `float64` under WSL2 with four
intra-op threads on an i7-13700K and an RTX 4070 Ti. Explicit CUDA keeps
the dense solves on the GPU.

**One million rows.** A warm query for eight positive modes on 100,000
disjoint ten-vertex paths took **3.00 s on CUDA** and **37.16 s on CPU**,
excluding setup. All eight matched the analytic spectrum. Repeated components
favor fast convergence. A connected graph with tightly spaced eigenvalues
can take many more iterations.

The [December 18 benchmark report](https://github.com/Sylverity/petls-pytorch/blob/main/docs/benchmarks-2026-12-18.md)
includes the [timing chart](https://raw.githubusercontent.com/Sylverity/petls-pytorch/main/docs/assets/benchmarks-2026-12-18.png),
repeat ranges, memory use, accuracy checks and before-and-after measurements.

Run the standard workload, then use its CPU reference to check small batches.

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
uv run --locked --extra benchmark python -m benchmark.compare --preset standard \
  --threads 4 --warmups 1 --repeats 3 --output-dir benchmark-results/standard
uv run --locked --extra benchmark python -m benchmark.small
```

## Install

Use **CPython 3.11–3.14**. The multiscale API requires **petls-pytorch 1.3.0 or later**.
For GPU support, install a [CUDA build of PyTorch](https://pytorch.org/get-started/locally/).

```bash
python -m pip install --upgrade "petls-pytorch>=1.3.0"
```

To install from a source checkout, run the following commands.

```bash
git clone https://github.com/Sylverity/petls-pytorch.git
cd petls-pytorch
python -m pip install -e .
```

Optional extras include `[benchmark]` for benchmark datasets and `[analysis]`
for the crystal demo's CIF reader and plotting tools.

## Quick start

Choose `device_type="cuda"` for the current GPU, `"cuda:1"` for a specific
GPU, or `"cpu"` for CPU execution. Omit `device_type` or use `"auto"` to
select CUDA when available and CPU otherwise. An explicit CUDA request
raises an error if the GPU is unavailable. Existing code can keep using
`device=` with the same choices.

```python
from petls_pytorch import Alpha

alpha = Alpha(
    points=[[0, 0], [1, 0], [1, 1], [0, 1]],
    weights=[0.20, 0.18, 0.20, 0.18],
    device_type="auto",
)
print(alpha.device)  # e.g. cuda:0 or cpu

scale = 0.10  # All four edges are present and the interior is still empty.
summary = alpha.topology_summary(dimensions=(0, 1), a=scale, b=scale)
print(summary["betti"])  # {0: 1, 1: 1}
print([round(m["value"], 6) for m in summary["positive_modes"][1]])  # [2.0, 2.0, 4.0]
```

This square has one loop and three positive modes in dimension 1. Use
`a == b` for a single scale or `a < b` to measure what persists from `a` to `b`.
Alpha uses squared radii for unweighted points and power distance for
weighted points.

```python
intervals = alpha.persistence_intervals(dim=1)
basis = alpha.harmonic_features(dim=1, a=scale)
participation = alpha.harmonic_participation(dim=1, a=scale)
if participation["participation_complete"]:
    point_scores = participation["point_participation"]
    print([round(p["participation"], 3) for p in point_scores])  # [0.25, 0.25, 0.25, 0.25]
```

### Supported constructions

| Construction | Class | Typical input |
|---|---|---|
| Weighted or ordinary Alpha | `Alpha` | Point coordinates and optional power weights |
| Vietoris–Rips | `Rips` | Point coordinates or a distance matrix |
| Directed flag | `dFlag` | Weighted directed graphs in `.flag` format |
| Cellular sheaf | `PersistentSheafLaplacian` | Filtered complexes with restriction maps |

All four classes expose `get_L()`, `spectra()`, `eigenpairs()`,
`topology_summary()` and `estimate_laplacian()`.

- `persistence_intervals()` and `positive_spectrum()` require a Gudhi simplex
  tree. Use `Alpha`, `Rips` or `Complex(simplex_tree=...)`.
- Harmonic localization requires a simplex mapping. `Alpha`, `Rips` and
  `dFlag` keep this mapping. `PersistentSheafLaplacian` lacks it.

## Measure an entire filtration

```python
# Continue with the weighted square above.
signature = alpha.multiscale_signature(
    scales=[0.0, 0.1, 0.4], dimensions=[0, 1], pairing="all", positive_modes=3
)
print(signature.surface("betti")[:, :, 1])  # β₁ by start and end scale
features = signature.to_torch()["positive_eigenvalues"]  # Same device as alpha
valid = features.isfinite()
signature.to_csv("square.csv")
```

The loop exists at 0.1 and fills in before 0.4, so the entry for (0.1, 0.4)
is zero.

Choose `pairing="ordinary"` for a curve, `"successive"` for adjacent scales
plus the final scale, or `"all"` for every pair with `a <= b`. For Betti
counts alone on a Gudhi complex, pass `spectral_mode="none"` without
participation or solver options.

**Measuring cavities in 3D?** Use `Alpha(max_dim=3, ...)` and query dimension 2.
With `max_dim=2`, Alpha drops the tetrahedra that fill cavities. Rips builds
one extra dimension automatically. For large Rips inputs, set a finite
`threshold` and check `Rips.estimate_construction(n)`.

The [multiscale tutorial](https://github.com/Sylverity/petls-pytorch/blob/main/docs/multiscale.md)
covers trajectories, graphs, localization and validation.

## Locating a cavity in a crystal

This example tracks the packing of 160 molecules in a finite 4 × 5 × 1
theobromine co-crystal supercell. It uses molecular centers weighted by
squared radii of gyration and excludes periodic homology and binding energies.

![Weighted-Alpha filtration of a 160-molecule theobromine crystal](https://raw.githubusercontent.com/Sylverity/petls-pytorch/main/docs/assets/theobromine-crystal-topology.gif)

The magenta cage marks the molecules supporting one harmonic 2-cycle.
Follow the white cursor to compare the Betti counts above with the smallest
positive eigenvalues below as the violet Alpha complex grows.

[Reproduction guide](https://github.com/Sylverity/petls-pytorch/blob/main/examples/theobromine_crystal/README.md)
· [Demo code](https://github.com/Sylverity/petls-pytorch/blob/main/examples/theobromine_crystal/render_demo.py)
· [Experimental CIF](https://github.com/Sylverity/petls-pytorch/blob/main/examples/theobromine_crystal/7235246.cif)

## Numerical behavior

### Precision and defaults

Complexes use `torch.float64` unless you choose `dtype=torch.float32`.
Single precision widens the relative zero tolerance unless you set `zero_rtol` yourself.
The partial eigensolver uses `float64` with either input precision.

Gudhi computes Betti numbers modulo 11. The Laplacian uses real coefficients,
so its nullity can differ even in exact arithmetic. If the built-in dense solver
finds a mismatch in a `float32` summary with `spectral_mode="full"`, it sets
`homology_spectral_agreement` to `False` for that dimension and leaves the
gap unset. Recheck in `float64` before interpreting the difference.

### Incomplete and approximate results

| What you see | How to interpret it |
|---|---|
| `spectral_nullity=None` | The kernel dimension is unknown. Only complexes with independent homology still have a Betti count. |
| `nullity_lower_bound` | A sparse solve established a minimum count of zero modes. |
| `certified` | The partial mode passed the solver's strict residual and basis checks. This gives no formal eigenvalue bound. |
| `approximate` | For partial modes, the relative residual met your tolerance. Check the residual before using the value. |
| `unavailable` | Exclude this mode from analysis. |
| `NaN` in a signature | The count, gap or mode is missing, or the surface cell was never sampled. Mask these entries with `isfinite()` before analysis. |
| `participation_complete=False` | Scores describe only the recovered subspace. Compare whole-space scores only when both solves are complete. |

For a complete harmonic basis, participation scores stay fixed under basis
rotation even though individual vectors change. Each simplex splits its score
equally among its vertices. The scores sum to the number of recovered harmonic
directions.

### Solver and memory limits

**Partial spectra.** With a Gudhi tree, `topology_summary()` requests up to
eight positive modes by default. Like `positive_spectrum()`, it keeps the
eigensolve on the selected device. The CPU builds sparse operators and handles
boundary indexing. Small problems use a complete device solve when memory
limits allow. Larger problems iterate in the range of the Laplacian until
the modes meet the residual tolerance or the solver hits its iteration limit.
This skips the kernel, so range solves leave nullity unknown.

**Full spectra.** Explicit CUDA keeps dense construction and built-in dense
solvers on the GPU. With automatic placement on a CUDA system, `get_L()`
builds matrices up to 512 rows on CPU and returns a CUDA tensor. Small
full solves stay on CPU until a device tensor is needed. Geometry, boundary
indexing and Gudhi persistence use CPU.

**Single-scale queries.** Complexes without a simplex tree, including
`dFlag` and sheaf complexes, use the full summary path and infer Betti
counts from nullity. At `a == b`, full summaries and harmonic localization
use the SciPy-based CPU solver if the matrix exceeds the dense limits or
you set `eigs_algorithm="sparse"`. This can truncate the harmonic basis.

**Persistent queries.** Large partial solves apply a Schur complement without
building the full dense Laplacian. The solver stores the active part of the
eliminated block as a dense matrix and uses a pseudoinverse if that block
is numerically singular. Persistent localization and full persistent
summaries require a dense Laplacian. Check `estimate_laplacian()` before raising
`max_matrix_rows` or `max_matrix_bytes`.

See the [technical notes](https://github.com/Sylverity/petls-pytorch/blob/main/docs/technical-notes.md)
for solver selection, allocation limits, filtration conventions and the
`.flag` format.

## Project

PETLS-PyTorch builds on the work of Ben Jones, Guo-Wei Wei and the
[PETLS project](https://github.com/bdjones13/PETLS). Parity tests compare
shared workflows against the original implementation. See the
[PETLS paper](https://arxiv.org/abs/2508.11560) and
[reference documentation](https://www.benjones-math.com/software/PETLS/).

[Contributing](https://github.com/Sylverity/petls-pytorch/blob/main/CONTRIBUTING.md)
· [Apache-2.0 license](https://github.com/Sylverity/petls-pytorch/blob/main/LICENSE)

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
