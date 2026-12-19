# PETLS-PyTorch benchmarks, December 17, 2026

## Which solver should I use?

- **A few modes on a large complex.** On a 10,900-row Alpha 2-Laplacian, eight
  positive eigenvalues took 1.049 s on CUDA, including setup. The full spectrum
  took 7.116 s. Peak PyTorch allocations were 44.5 and 5,452.7 MiB, respectively.
  The two APIs return different amounts of information. The eight iterative
  values were approximate, with a maximum relative error below 7e-8 on CUDA.
- **Small and mixed matrices.** The full CUDA solver won both mixed suites.
  For the 48-query workload, the partial CUDA route used 501 MiB versus
  1,653 MiB for the full solve and took about 7% longer.
- **Counts across scales.** Skip eigensolves with `spectral_mode="none"`.
  With persistence already computed, 600 ordinary Betti counts took 1.64 ms
  in a batch versus 283 ms through the scalar API.
- **CPU or GPU.** CPU won the small crystal trajectory and the two-query
  persistent partial comparison. CUDA had the strongest advantage for the
  very sparse repeated-path workload. Measure your matrix sizes and spectrum.

## Matched spectrum comparisons

![Median pipeline times and ranges for all four workloads on CPU and CUDA](assets/benchmarks-2026-12-17.png)

Each row gives one whole pipeline in seconds. The three repeat times are in
execution order. Operator and solve columns are independent medians of the
summed stages across all requests. The pipeline also includes point generation,
complex construction, sampling, homology and result processing. Stage medians
need not add up to the pipeline median. Memory columns show the maximum across
the three runs in MiB.

| Workload | Output and device | Median | Repeats | Operator | Solve | Process RSS | CUDA allocated |
|---|---|---:|---:|---:|---:|---:|---:|
| Standard | 8 CPU | 3.582 | 3.523 / 3.625 / 3.582 | 0.478 | 2.904 | 1,731 | — |
| Standard | 8 CUDA | 2.695 | 2.695 / 2.861 / 2.593 | 0.630 | 1.844 | 1,693 | 316.9 |
| Standard | Full CPU | 3.361 | 3.321 / 3.408 / 3.361 | 1.203 | 1.957 | 1,974 | — |
| Standard | Full CUDA | 2.111 | 1.956 / 2.111 / 2.192 | 0.813 | 1.070 | 1,692 | 361.5 |
| Mixed | 8 CPU | 6.253 | 6.253 / 6.140 / 6.461 | 0.449 | 5.648 | 1,786 | — |
| Mixed | 8 CUDA | 5.765 | 5.734 / 5.765 / 5.813 | 0.483 | 5.139 | 1,653 | 500.6 |
| Mixed | Full CPU | 11.556 | 11.681 / 11.145 / 11.556 | 2.604 | 8.792 | 2,887 | — |
| Mixed | Full CUDA | 5.402 | 5.107 / 5.927 / 5.402 | 0.917 | 4.315 | 1,648 | 1,653.3 |
| Persistent | 8 CPU | 2.257 | 2.257 / 2.192 / 2.293 | 0.023 | 1.978 | 1,651 | — |
| Persistent | 8 CUDA | 2.575 | 2.797 / 2.564 / 2.575 | 0.032 | 2.282 | 1,625 | 39.1 |
| Persistent | Full CPU | 7.046 | 7.345 / 6.998 / 7.046 | 1.155 | 5.641 | 4,283 | — |
| Persistent | Full CUDA | 3.481 | 3.196 / 3.481 / 3.529 | 0.397 | 2.831 | 1,626 | 2,722.7 |
| Large | 8 CPU | 1.319 | 1.338 / 1.319 / 1.267 | 0.009 | 1.124 | 1,504 | — |
| Large | 8 CUDA | 1.049 | 1.049 / 1.210 / 1.041 | 0.010 | 0.893 | 1,468 | 44.5 |
| Large | Full CPU | 13.150 | 13.150 / 13.077 / 13.349 | 0.451 | 12.553 | 4,172 | — |
| Large | Full CUDA | 7.116 | 6.920 / 7.116 / 7.217 | 0.204 | 6.758 | 1,468 | 5,452.7 |

**Full** runs `get_L` and the full eigenvalues-only solver. **8** requests up
to eight positive modes with `positive_spectrum`. Small partial problems can
use a complete eigenpair solve internally. In these measurements, the full CUDA
solver sent 2–512 row matrices to the CPU. That accounted for 120 of 234
standard requests and 60 of 144 mixed requests. The partial eigensolver stays on the
selected device. Both paths use CPU geometry and indexing. These timings
exclude harmonic localization and the additional eigenvector checks in
`topology_summary(spectral_mode="full")`.

### Workloads

All synthetic point clouds use seed 42. Alpha complexes retain tetrahedra
(`max_dim=3`) so a filled shell can die in dimension two. Previous
[October results](benchmarks-2026-10-07.md) measured a different workload.
Do not use them as a speed baseline for these presets.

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

All 1,548 measured requests completed without skips or failures. That includes
387 full CPU reference rows and 1,161 comparisons against the matching reference
in the same repeat. We checked request identity, counts, ordered positive
eigenvalues including multiplicities, Betti source and count, and numerical
nullity where available. The tolerance was `rtol=1e-3, atol=1e-7`. Maximum
relative eigenvalue error was 2.494e-7 (denominator floored at 1e-7).
Of 5,520 returned partial modes, 4,944 were labeled certified and 576 approximate.
No mode was labeled unavailable. The labels describe numerical checks.

A comparison against the same package's full CPU solve can miss shared errors.
The [scientific suite](../benchmark/science.py) also checks closed-form spectra
and topology. On CPU and CUDA, the complete graph on six vertices gave one
zero mode, five positive values of six and uniform participation of 1/6
in float32 and float64. A weighted octahedron had one cavity at scale zero
and none persisting to 0.25. The total harmonic participation tracked that
change. Gudhi counts use coefficients modulo 11. Spectra are real.

## Changes relative to the previous implementation

The baseline is commit `110cd5c`, imported under the updated harness, with the
same corrected presets, float64, machine, thread limits and validation.
All 1,512 baseline requests passed. The last column is the percentage change in
median pipeline time. Negative means faster. The two new large presets have no
historical measurement here.

| Workload | Output and device | Previous s (min–max) | Current s | Change |
|---|---|---:|---:|---:|
| Standard | 8 CPU | 3.904 (3.820–3.935) | 3.582 | -8.2% |
| Standard | 8 CUDA | 2.867 (2.608–2.909) | 2.695 | -6.0% |
| Standard | Full CPU | 3.477 (3.464–3.491) | 3.361 | -3.4% |
| Standard | Full CUDA | 2.682 (2.589–2.721) | 2.111 | -21.3% |
| Mixed | 8 CPU | 6.816 (6.582–7.119) | 6.253 | -8.3% |
| Mixed | 8 CUDA | 6.616 (6.485–6.704) | 5.765 | -12.9% |
| Mixed | Full CPU | 11.196 (11.163–11.251) | 11.556 | +3.2% |
| Mixed | Full CUDA | 8.322 (8.156–8.357) | 5.402 | -35.1% |

Keeping large sparse boundary products sparse until the final Gram matrix
helped full CUDA construction. In mixed, the median full CUDA solve stage
itself was nearly flat (4.308 to 4.315 s). Most of the gain came before the
eigensolve. The partial solver now builds CSR directly, reuses CPU boundary
mirrors and avoids applying a sparse operator to a dense identity. Crossover
experiments on this hardware favored complete solves up to 1,792 CPU rows
and 3,328 CUDA rows for the default request, subject to allocation limits.

There are costs. Mixed partial CUDA peak allocation rose from 362 to 501 MiB.
Mixed full CPU time increased by 3.2% with overlapping run ranges. Baseline
and current runs were separate, and the crossover tuning used these workload
families. Three repeats on one workstation give a useful local comparison with
limited evidence for small differences or performance on other machines.

## Sparse scaling

We used disjoint ten-vertex paths with the ordinary graph Laplacian at zero.
Each component contributes one zero and a first positive eigenvalue of
`2 - 2 cos(pi/10)` (0.0978869674). All eight returned positive eigenvalues and
the 10,000 or 100,000 component count were checked in every measured run.
The reported final solves took 23 iterations. No dense reference was attempted.

| Rows | Device | From tree, s | Warm query, s (min–max) | Query RSS, MiB | CUDA allocated, MiB |
|---:|---|---:|---:|---:|---:|
| 100,000 | CPU | 0.391 | 2.018 (1.983–2.023) | 1,369 | — |
| 100,000 | CUDA | 0.378 | 0.342 (0.337–0.347) | 1,377 | 323.3 |
| 1,000,000 | CPU | 4.287 | 34.926 (34.737–35.191) | 4,727 | — |
| 1,000,000 | CUDA | 4.152 | 2.937 (2.852–2.972) | 2,098 | 3,160.3 |

At a million rows the warm CUDA query was **11.9×** faster than the same
eight-mode CPU query. Construction from a prebuilt Gudhi tree is timed
separately. The query includes operator assembly and solving with warmed
persistence and boundary caches. The initial Python loop building the tree
is excluded. The repeated spectrum is especially favorable to block iteration.
A large connected graph with many distinct, tightly spaced eigenvalues can
require substantially more iterations.

The directed-flag test parsed and constructed a 50,000-vertex, 50,000-edge
file in **0.274 s** on CPU (0.269–0.279 s). The input consists of 5,000
directed ten-cycles. Outside that timing we checked that the 1-Laplacian had
150,000 nonzeros and that the first block matched the analytic cycle spectrum.

## Multiscale and molecular workloads

- **Filtered boundaries.** Across 200 evenly spaced scales in [0, 2] on the
  500-point Alpha torus, constructing sparse 2-Laplacians on CPU took 0.497 s
  (0.494–0.498 s) from a cleared slice cache. After the sweep, cached COO
  indices and coefficients occupied 8.20 MiB versus 74.76 MiB at `110cd5c`,
  an 89% reduction. This counts retained tensor payload only. The baseline
  used the same sweep and summed `nnz * (16 + element_size)` over cached slices.
- **Betti curves.** On the same grid in dimensions 0, 1 and 2 the batch took
  1.64 ms (1.54–1.90 ms) versus 282.87 ms (278.85–284.14 ms) for 600 scalar
  `persistent_betti` calls. All counts matched. The roughly 173× ratio measures
  extracting counts from cached persistence intervals. Neither timing includes
  complex construction, computing persistence for the first time or any spectra.
- **Weighted crystal.** We used the [bundled theobromine CIF](../examples/theobromine_crystal/7235246.cif)
  to construct a 4 × 5 × 1 supercell of 160 molecular centers with squared
  radii of gyration as weights. Three synthetic frames add independent Gaussian
  coordinate noise (standard deviation 0.03, seed 42) to the original structure.
  These are perturbations of one experimental structure. We sampled dimensions
  1 and 2 at 4, 8, 11, 13.5 and 15, with a power cutoff of 18. Rebuilding
  weighted Alpha and producing four signatures took **0.584 s CPU** (0.578–0.602)
  and **0.613 s CUDA** (0.604–0.616). The timers exclude CIF parsing, preparing
  coordinates and validation. All 120 queries per device across three runs
  matched full CPU leading positive spectra and Gudhi counts.

## Method and reproduction

Measured under WSL2 on an Intel Core i7-13700K and one NVIDIA GeForce RTX 4070 Ti.
Python 3.13.13, PyTorch 2.15.0, CUDA 13.2, NumPy 2.5.5, SciPy 1.18.1, Gudhi
3.13.0 and tadasets 0.2.2. Four intra-op threads and one inter-op thread.
We timed synchronized wall time with one warmup and three measured runs per
variant. The comparison rotates variant order. The scientific suite measures
CPU then CUDA. Timings exclude generic backend preparation, validation and
writing benchmark results.

Process RSS is sampled from Linux every 20 ms. It includes the interpreter,
libraries and allocations retained by earlier runs, and may miss short peaks.
CUDA peaks use PyTorch's allocated byte counter. Allocator reservations and
other driver memory are excluded. Do not add the columns together.

The measurements predate the change to explicit GPU selection. The current
comparison command requests CUDA explicitly and keeps small dense solves on
the GPU. To use the earlier small-matrix shortcuts in the library, choose
[automatic placement](technical-notes.md#devices-precision-and-allocation).

Run from the checkout with a CUDA-enabled PyTorch installation. For CPU-only
runs append `--devices cpu` to the comparison and science commands and skip the CPU/CUDA plot.

```bash
uv sync --locked --extra benchmark --extra analysis
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for preset in standard quick persistent large; do
  .venv/bin/python -m benchmark.compare --preset "$preset" \
    --threads 4 --warmups 1 --repeats 3 --output-dir "benchmark-results/$preset"
done
.venv/bin/python -m benchmark.plot_comparison \
  benchmark-results/{standard,quick,persistent,large}/comparison.json \
  --output benchmark-results/comparison.png
.venv/bin/python -m benchmark.science --output benchmark-results/science.json
.venv/bin/python -m benchmark.science --paths-only --components 100000 \
  --output benchmark-results/million.json

# Use the same harness with the previous implementation.
base=$(mktemp -d)
git archive 110cd5c src | tar -x -C "$base"
for preset in standard quick; do
  PYTHONPATH="$base/src" .venv/bin/python -m benchmark.compare --preset "$preset" \
    --threads 4 --warmups 1 --repeats 3 --output-dir "benchmark-results/before-$preset"
done
```

The package still carried version 1.2.0 in the development checkout. The
published wheel predates these changes. For provenance, the first 16 hex
digits of the package source SHA-256 were `d64b6e081bb73611` for the baseline,
`1e23bddb1f4e2bc7` for mixed, `32de1c71c7d38b2e` for standard, large and
science, and `ca36188f67ba8c13` for persistent. Construction guards and
summary checks evolved during the runs. The measured positive-mode and full
eigenvalue solver implementations were unchanged across the final presets.
Each new comparison saves source hashes, configuration, software versions,
per-request CSV and JSON, memory samples and repeat summaries locally.
