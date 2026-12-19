# From a filtration to a feature table

The examples here use the development checkout. Run the
[executable tutorial](../examples/multiscale.py) with the base package installed.

```bash
uv run --locked python examples/multiscale.py --output signature.csv
```

The tutorial selects CUDA when available. Pass `--device cuda` to require a
GPU, `--device cuda:1` for a specific GPU, or `--device cpu` for CPU execution.

## Follow a loop through a filtration

```python
from petls_pytorch import Alpha

points = [[0, 0], [1, 0], [1, 1], [0, 1]]
alpha = Alpha(points=points, point_labels=list("ABCD"), device_type="auto")
sig = alpha.multiscale_signature(
    scales=[0, 0.3, 0.6],
    dimensions=[0, 1],
    pairing="all",
    positive_modes=3,
    include_participation=True,
)
print(sig.surface("betti")[:, :, 1])
```

The four edges enter at squared radius 0.25. Two triangles fill the square at
0.5. The resulting first Betti numbers are

| Start scale / end scale | 0 | 0.3 | 0.6 |
|---|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 0.3 | — | 1 | 0 |
| 0.6 | — | — | 0 |

Read across the second row. One loop exists at 0.3 and none of it survives
to 0.6. At 0.3 the positive eigenvalues are 2, 2, 4. Each vertex receives
one quarter of the harmonic participation. The repeated 2 is meaningful and
is preserved in the export. A change in the gap can reflect connectivity or
discretization even if the Betti number stays the same.

## Choose a sampling plan

Use a finite, strictly increasing grid. Dimensions retain the requested order.

| `pairing` | Pairs for three scales x < y < z | Work for n scales |
|---|---|---:|
| `ordinary` (default) | xx, yy, zz | n |
| `successive` | xy, yz, zz | n |
| `all` | xx, xy, xz, yy, yz, zz | n(n+1)/2 |

Use `spectral_mode="none"` for a fast Betti curve from a Gudhi-backed complex.
It skips eigensolves and does not accept participation. For ordinary curves it
sorts interval endpoints once per dimension and counts births and deaths by
binary search. The default spectral mode requests up to eight real positive
modes. `spectral_mode="full"` uses the full summary route, including its sparse
ordinary fallback. Full summaries check eigenvectors at the kernel boundary.
For just the complete eigenvalue list use `spectra()`.

An all-pairs surface has quadratic output size, even with repeated states.
Use it on a sampled grid. Equivalent filtration prefixes can reuse one result
within a call. Check `reused_from` in the diagnostics before summing timings.
For Alpha, retain at least dimension d+1 when measuring features in dimension d
that higher simplices can fill. For Rips that extra dimension is automatic.

## Export and interpret results

```python
import numpy as np

sig.to_csv("signature.csv")
np.savez("signature.npz", **sig.to_numpy())
x = sig.to_torch()["positive_eigenvalues"]
valid = x.isfinite()
print(sig.pairs[3], sig.diagnostics[3][1])
support = sig.participation[3][1]
if support["participation_complete"]:
    print(support["point_participation"])
```

`sig.to_torch()` places tensors on the device that computed the signature.
Choose another destination with `sig.to_torch(device_type="cpu")` or
`sig.to_torch(device_type="cuda:0")`. NumPy arrays stay on CPU.

For Q pairs, D requested dimensions and K requested modes, `betti` and
`spectral_gaps` have shape (Q, D). `positive_eigenvalues` has shape (Q, D, K),
with K=0 in homology-only mode. Array columns use dimension **positions**.
The diagnostics and optional participation dictionaries use actual dimension
**numbers**. `surface(field)` expands the pair axis to (n, n) with unsampled
entries set to NaN. The CSV and `records()` yield one row per pair and dimension.
Ragged simplex and vertex localization records stay on the signature object.

A missing value is NaN. A known Betti number of zero is 0. Keep a validity mask
for downstream models. Inspect `calculation_status` and the per-mode quality
before comparing gaps. With a truncated kernel and no homology oracle,
`nullity_lower_bound` describes the recovered numerical directions. Check
`participation_complete` before comparing localization. Preprocessing and
solving detach coordinates, so tensor exports do not provide autograd through
the filtration.

## Compare frames at a fixed physical scale

```python
import torch
from petls_pytorch import trajectory_signatures

frames = (np.asarray(points) * s for s in (1.0, 1.25, 1.5))
series = trajectory_signatures(
    frames,
    scales=[0, 0.3, 0.6],
    dimensions=[0, 1],
    device_type="auto",
    construction_kwargs={"point_labels": list("ABCD")},
)
betti = torch.stack([s.to_torch()["betti"] for s in series])
print(betti[:, 1, 1])  # 1, 0, 0
```

The loop disappears at the chosen scale because the square expands. Each frame
gets its own complex. The iterator lets long trajectories stream without
retaining every complex. Choose fixed dimensions to preserve array shapes.
Keep units, weights, vertex identifiers and the grid consistent across frames.
For fixed power weights pass `weights` in `construction_kwargs`. For
frame-specific weights build a weighted Alpha per frame. Use `construction=Rips`
with a finite `threshold` for distance filtrations. This API performs no
periodic wrapping, alignment or matching of individual holes.

The [crystal example](../examples/theobromine_crystal/render_demo.py) uses these
curves for a weighted molecular structure. The [scientific benchmark](../benchmark/science.py)
tests that structure and three synthetic perturbations against full CPU spectra.

## Analyze a directed graph

The tutorial writes four vertices and four edges to a temporary `.flag` file.
At threshold zero the vertices are isolated. At one they form a directed cycle
with one loop. `dFlag(path, max_dim=2).multiscale_signature([0, 1], dimensions=[0, 1])`
reports the two rows [4, 0] and [1, 1]. For a graph with triangles keep the
triangle boundary if you want to detect which loops are filled. Directed
simplices use ordered vertices. The default graph summary infers Betti counts
from real numerical nullity. It has no Gudhi persistence oracle.
