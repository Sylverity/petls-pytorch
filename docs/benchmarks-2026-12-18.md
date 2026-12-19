# PETLS-PyTorch 1.3.0 benchmarks, December 18, 2026

## Choosing a solver

- **Many small spectra.** Pass the queries together to `spectra(request_list=...)`.
  CPU and automatic placement both finished 40 small spectra in about 0.10 s
  on this machine. Explicit CUDA took 0.28 s.
- **A few low modes on a large complex.** For the 10,900-row Alpha
  2-Laplacian, eight positive modes took 1.291 s on CUDA. All eigenvalues
  took 7.384 s. Peak tensor allocations were 44.5 and 5,452.7 MiB.
  The largest relative error among the eight CUDA modes was 6.41e-08.
- **Every eigenvalue.** The full CUDA solver led the standard workload.
  Full solves also avoid iteration when many eigenvalues lie near zero.
- **Counts only.** Use `spectral_mode="none"` to skip the eigensolves.

## Small full spectra

We selected all 40 requests with 2–512 rows from the standard workload.
For each of the five datasets, we built a fresh complex and timed one public
`spectra(request_list=...)` call. The table shows the sum across the five
calls, excluding complex construction, warmup and validation. Each timing
gives the median and full range in milliseconds.

| Device setting | Before, ms | Optimized, ms | Less time |
|---|---:|---:|---:|
| `cpu` | 144.4 (140.6–145.9) | 98.4 (88.6–107.2) | 31.9% |
| `auto` | 230.0 (222.5–236.8) | 94.8 (87.7–108.8) | 58.8% |
| `cuda` | 369.0 (346.1–386.9) | 277.5 (249.0–285.7) | 24.8% |

After one warmup per setting, six measured runs covered every ordering of
CPU, automatic placement and CUDA. We ran the earlier package first, then
the optimized package, using the same harness. All 1,440 measured spectra
across the two versions matched the CPU reference, including zero modes,
multiplicities and request order. The ranges for CPU and automatic placement
overlap. Their small median difference gives little reason to prefer one.

Automatic placement now keeps small full solves on CPU until a device
tensor is needed. CPU assembly can overlap up to four independent solves
on this host, each with four intra-op threads. This uses more CPU parallelism
than the earlier sequential implementation. Explicit CUDA groups equal-sized
matrices for batched eigensolves and builds graph Laplacians directly from
edge contributions. Both devices can remove forced-zero coefficients before
a persistent solve. See [batching and profiling](technical-notes.md#batching-small-full-spectra).

## Matched pipeline comparisons

![Median pipeline times and ranges for four workloads on CPU and CUDA](assets/benchmarks-2026-12-18.png)

These runs issue one query at a time. Pipeline time covers point generation,
complex setup once per dataset, sampling, operator construction, solving,
homology and result processing. **Full** computes the dense Laplacian and
all eigenvalues. **Up to 8** asks `positive_spectrum()` for the first eight
positive modes. Small partial problems may use a complete eigenpair solve.
Neither measurement includes harmonic localization or the extra eigenvector
checks in `topology_summary(spectral_mode="full")`.

Each row gives the median and three individual pipeline times in seconds.
The previous median comes from commit `ca02208` on this workstation before
the small-matrix changes. Both versions explicitly selected CPU and CUDA.
Positive changes mean slower runs. Memory columns show peaks in MiB.

| Workload | Output | Median | Runs | Previous | Change | RSS | CUDA |
|---|---|---:|---:|---:|---:|---:|---:|
| Standard | Up to 8 CPU | 2.920 | 2.976 / 2.902 / 2.920 | 4.048 | -27.9% | 1,718.7 | — |
| Standard | Up to 8 CUDA | 2.468 | 2.581 / 2.468 / 2.321 | 2.844 | -13.2% | 1,624.1 | 307.8 |
| Standard | Full CPU | 2.712 | 2.710 / 2.712 / 2.736 | 3.704 | -26.8% | 1,793.7 | — |
| Standard | Full CUDA | 1.880 | 1.823 / 1.880 / 1.913 | 2.430 | -22.6% | 1,606.1 | 264.2 |
| Mixed | Up to 8 CPU | 5.209 | 5.180 / 5.209 / 5.223 | 7.082 | -26.4% | 1,778.0 | — |
| Mixed | Up to 8 CUDA | 5.482 | 5.524 / 5.482 / 5.234 | 6.243 | -12.2% | 1,689.8 | 500.6 |
| Mixed | Full CPU | 10.358 | 10.358 / 10.321 / 10.409 | 12.422 | -16.6% | 2,313.9 | — |
| Mixed | Full CUDA | 5.202 | 5.202 / 5.177 / 5.252 | 5.612 | -7.3% | 1,693.9 | 1,653.0 |
| Persistent | Up to 8 CPU | 2.262 | 2.240 / 2.262 / 2.275 | 2.352 | -3.8% | 1,649.9 | — |
| Persistent | Up to 8 CUDA | 2.742 | 2.742 / 2.862 / 2.612 | 2.848 | -3.7% | 1,623.8 | 40.0 |
| Persistent | Full CPU | 6.986 | 6.992 / 6.986 / 6.977 | 7.398 | -5.6% | 3,481.1 | — |
| Persistent | Full CUDA | 3.520 | 3.339 / 3.520 / 3.589 | 3.590 | -2.0% | 1,624.2 | 2,555.8 |
| Large | Up to 8 CPU | 1.373 | 1.386 / 1.323 / 1.373 | 1.357 | +1.2% | 1,508.3 | — |
| Large | Up to 8 CUDA | 1.291 | 1.291 / 1.479 / 1.079 | 1.066 | +21.1% | 1,469.6 | 44.5 |
| Large | Full CPU | 13.413 | 13.776 / 13.413 / 13.315 | 13.866 | -3.3% | 3,282.4 | — |
| Large | Full CUDA | 7.384 | 7.171 / 7.534 / 7.384 | 7.464 | -1.1% | 1,470.2 | 5,452.7 |

The two measurements used the same presets and settings in separate runs.
Three repeats on one machine do not establish a general speedup or a
regression for small changes. The [December 17 report](benchmarks-2026-12-17.md)
used CPU shortcuts for some full CUDA solves and a different development
snapshot. It is a historical reference.

**Large CUDA variation.** The eight-mode CUDA median rose 21.1% in the
table. We repeated just that query in four fresh processes, in the order
previous, optimized, optimized, previous. Each process ran one warmup and
three measured queries, including setup. The six-run medians were 1.044 s
previously (0.992–1.117 s) and 1.069 s optimized (1.052–1.142 s), a 2.4%
increase. Every repeat passed validation. The size of the slowdown varied
substantially, so the table retains the original comparison.

### Workloads

All point clouds use seed 42. Alpha complexes retain tetrahedra so that
two-dimensional cavities can die.

- **Standard** uses Alpha on a 300-point torus, 250-point sphere, 300-point
  Swiss roll and 250-point Klein bottle projection. A 90-point Rips torus uses
  the 12th percentile of pair distances as its cutoff. Six quantile scales
  yield successive pairs for dimensions 0, 1 and 2, plus the last ordinary
  scale for Rips only. There are 75 persistent and 3 ordinary queries with
  at most 2,377 rows.
- **Mixed** (`quick`) uses a 500-point Alpha torus and 300-point Alpha sphere
  with eight quantile scales, dimensions 0 through 2, successive pairs and
  the last ordinary scale. There are 42 persistent and 6 ordinary queries
  with at most 5,990 rows. Its larger matrices make it slower than standard.
- **Persistent** uses a single 1,500-point Alpha torus. The dimension-one
  intervals [0.05, 0.0625] and [0.25, 0.30] have 4,219 and 7,455 rows
  and persistent Betti counts of 106 and 2. Both exercise the Schur correction.
- **Large** uses the ordinary 2-Laplacian at the final filtration on a
  900-point Alpha torus. It has 10,900 rows, zero nullity and a gap near
  0.018423. This isolates a large solve without persistent elimination.

### Validation

All 1,548 measured requests completed without a skip or failure. Each repeat
includes a full CPU reference for every query. We compared request identity,
ordered positive values and multiplicities, Betti counts and their source,
and numerical nullity when available. The maximum relative eigenvalue error
was 2.494e-07 with a denominator floor of 1e-7. The acceptance tolerances
were `rtol=1e-3` and `atol=1e-7`. Of 5,520 partial modes, 4,944 were
certified and 576 approximate. None were unavailable. These labels
describe numerical checks.

We also compared every measured query to the matching pre-optimization CPU
spectrum. All passed the same tolerances. The scientific suite independently
checks a complete graph and a weighted octahedron on both devices, including
the graph's five eigenvalues of six and the disappearance of the cavity.

## Sparse scaling

Each ten-vertex path contributes one zero and a first positive eigenvalue of
`2 - 2 cos(pi/10)`, about 0.0978869674. We checked component counts and all
eight positive modes in every measured run. The setup column starts with a
prebuilt Gudhi tree. Warm queries include operator construction and solving
with the boundary and persistence caches populated.

| Rows | Device | Setup, s | Warm query, s (range) | Iterations | RSS, MiB | CUDA, MiB |
|---:|---|---:|---:|---:|---:|---:|
| 100,000 | CPU | 0.440 | 2.058 (1.997–2.149) | 23 | 1,379.2 | — |
| 100,000 | CUDA | 0.376 | 0.360 (0.353–0.376) | 23 | 1,379.7 | 323.3 |
| 1,000,000 | CPU | 4.401 | 37.159 (37.031–37.274) | 23 | 4,733.5 | — |
| 1,000,000 | CUDA | 4.399 | 3.002 (2.992–3.003) | 23 | 2,099.0 | 3,160.3 |

The warm million-row solve was **12.4× faster on CUDA**. The repeated
spectrum favors block iteration. Connected graphs with tightly spaced
eigenvalues can need many more iterations.

## Multiscale and molecular workloads

- **Betti curves.** On a 500-point Alpha torus, 600 ordinary counts across
  200 scales in [0, 2] and dimensions 0–2 took 1.683 (1.668–1.926) ms in
  a batch and 312.069 (300.707–316.142) ms in scalar calls on CPU.
  Counts matched. Both used cached persistence intervals.
- **Filtered boundaries.** Constructing sparse 2-Laplacians on that grid took
  0.546 (0.538–0.548) s on CPU starting with a cleared slice cache.
  Retained tensor data occupied 8.20 MiB.
- **Directed graph.** Parsing and constructing 5,000 disjoint directed
  ten-cycles took 0.301 (0.299–0.307) s on CPU. We checked the
  150,000 nonzeros and the first block's analytic cycle spectrum.
- **Weighted crystal.** Four weighted Alpha signatures took
  0.562 (0.558–0.567) s on CPU and 0.629 (0.629–0.636) s on CUDA.
  Each frame contains 160 molecular centers from a 4 × 5 × 1 supercell of
  the [theobromine crystal](../examples/theobromine_crystal/README.md),
  weighted by squared radii of gyration. Three frames add Gaussian coordinate
  noise (standard deviation 0.03, seed 42) to the original. We rebuilt each
  complex with a power cutoff of 18, sampling dimensions 1 and 2 at 4, 8,
  11, 13.5 and 15. All 120 queries per device matched the CPU leading
  spectra and Gudhi counts. Timings exclude CIF parsing and validation.

## Method and reproduction

We ran under WSL2 on an Intel Core i7-13700K with 24 visible logical CPUs
and an NVIDIA GeForce RTX 4070 Ti. Python 3.13.13, PyTorch 2.15.0, CUDA 13.2,
NumPy 2.5.5, SciPy 1.18.1, Gudhi 3.13.0 and tadasets 0.2.2. Timed spectra
used float64. We set four PyTorch intra-op threads and one inter-op thread.

Pipeline and scientific timings use synchronized wall time, one warmup and
the median of three measured runs. Pipeline variants rotate order. The
scientific suite runs CPU then CUDA. Timings exclude generic backend preparation,
validation and writing results. Linux process RSS samples every 20 ms can
miss short peaks and include allocations retained from earlier runs. CUDA
memory covers PyTorch tensor allocations, excluding allocator reservations.

The package source SHA-256 starts with `470ffaf643e102fd` for this working
tree and `5f7f722a9d57e347` for the earlier build. We measured the
million-row sparse graph before the final dense assembly memory change
(`bc078dd97cd204c8`). That graph never uses the dense path.
The comparison files include source hashes, configuration, software versions
and repeat summaries.
Use separate output directories to keep runs.

Run from the checkout with CUDA-enabled PyTorch. On CPU-only systems, append
`--devices cpu` to the comparison and science commands and skip the plot.
The small benchmark uses the first standard full CPU repeat as its reference.

```bash
uv sync --locked --extra benchmark --extra analysis
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for preset in standard quick persistent large; do
  .venv/bin/python -m benchmark.compare --preset "$preset" \
    --threads 4 --warmups 1 --repeats 3 --output-dir "benchmark-results/$preset"
done
.venv/bin/python -m benchmark.small
.venv/bin/python -m benchmark.plot_comparison \
  benchmark-results/{standard,quick,persistent,large}/comparison.json \
  --output benchmark-results/comparison.png
.venv/bin/python -m benchmark.science --output benchmark-results/science.json
.venv/bin/python -m benchmark.science --paths-only --components 100000 \
  --output benchmark-results/million.json
```

To reproduce the small-batch baseline with the same harness and CPU reference,
import the previous source from Git history.

```bash
base=$(mktemp -d)
git archive ca02208 src | tar -x -C "$base"
PYTHONPATH="$base/src" .venv/bin/python -m benchmark.small \
  --output benchmark-results/small-before.json
```
