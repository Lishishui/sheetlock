# sheetlock

**Coupled multi-sheet optimal-surface unwrapper and merger/hole repair solver for Herculaneum papyrus scrolls.**

Targets [Vesuvius Challenge 2026 Open Problem #2](https://scrollprize.org/2026_open_problems) (*"Meshes: adding connectivity"*): preventing sheet jumps across compressed mergers and bridging dropouts in `m7` surface predictions without requiring a C++ build of `vc_reader`.

- **Guaranteed zero crossings** via hard inter-surface separation ($d_{\min} \le r_{k+1} - r_k \le d_{\max}$) in an exact Li–Wu–Chen–Sonka (2006) $s$-$t$ min-cut plus exact box-constrained shifted-PAVA sub-voxel refinement.
- **Zero-GT macroscopic scroll detrending** using the 2D polar structure tensor directly on raw CT (immune to `m7` holes).
- **Direct HTTPS streaming** of real Vesuvius Challenge Open Data Zarr v2 volumes (uncompressed and Blosc-zstd) and VC3D-compatible `tifxyz` export.

---

## Real-Scroll Highlights

### 1. Real `m7` Dropout Hole-Bridging (`PHerc. 0139`, 9.362 µm)
Masking out a `64 × 28` voxel prediction dropout across wraps `w026–w029` while keeping raw CT intact:

![PHerc. 0139 Hole-Bridging Comparison](docs/figures/fig2_pherc0139_hole_bridging.png)

- `greedy_ridge` (`m7`-only): collapses into a single layer (`21.75 vx` hole MAE, **39,089 crossings**).
- `independent_optimal` (`m7`-only, uncoupled identical solver): jumps across the air void (`36.68 vx` hole MAE, **39,226 crossings**).
- `sheetlock` (`m7`-only, coupled): bridges smoothly (**`9.49 vx` hole MAE, 0 crossings**).
- `sheetlock` (CT + `m7` fused, coupled): locks onto the physical CT laminae (**`6.56 vx` hole MAE, 0 crossings — 5.6× lower hole error than uncoupled min-cut**).

### 2. Compressed Multi-Wrap Unwrapping (`PHerc. 0139`, `w025–w030`)

![PHerc. 0139 Region 1 Comparison](docs/figures/fig1_pherc0139_xy_comparison.png)

### 3. Cross-Scroll Validation (`PHerc. 0211` First-Letters `crop1711` & `PHerc. 0332` L2)

![PHerc. 0211 First-Letters Unwrap](docs/figures/fig3_pherc0211_firstletters_unwrap.png)

![PHerc. 0332 L2 Auto-Seed Unwrap](docs/figures/fig4_pherc0332_cross_scroll.png)

---

## Quantitative Benchmarks (Real S3 Scroll Data)

All metrics are computed on real subvolumes streamed from `vesuvius-challenge-open-data` (`benchmarks/results.json`). `independent_optimal` runs the **exact same** detrending, energy, min-cut, and sub-voxel refinement code with inter-sheet coupling disabled (`K=1` per sheet), isolating the causal effect of topology locking.

| Benchmark | Method | MAE (vx / µm) | P95 (vx) | Hole MAE (vx) | Sheet Jump % | Crossings | Min Gap (vx) | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PHerc0139_R1`** (compressed, `K=6`, `z=5200..5248`, `d∈[4,26]`, trend corr=`0.997`) | `greedy_ridge` | 4.70 / 44.0 | 18.80 | — | 25.23% | 17,158 | 0.00 | 0.09 s |
| | `independent_optimal` | 15.44 / 144.6 | 57.36 | — | 38.59% | 24,800 | 0.00 | 11.46 s |
| | **`sheetlock`** | **6.12 / 57.3** | **16.75** | — | 36.30% | **0** | **4.00** | 32.64 s |
| **`PHerc0139_R2`** (pinch, `K=6`, `z=2800..2848`, `d∈[8,28]`, trend corr=`0.951`) | `greedy_ridge` | 2.28 / 21.4 | 10.46 | — | 10.02% | 7,028 | 0.00 | 0.10 s |
| | `independent_optimal` | 2.53 / 23.7 | 10.70 | — | 14.99% | 10,784 | 0.00 | 11.60 s |
| | **`sheetlock`** | **3.03 / 28.4** | 15.61 | — | **1.27%** | **0** | **8.01** | 35.62 s |
| **`PHerc0139_R1` Hole-Bridging** (`64×28` masked `m7` over `w026–w029`) | `greedy_ridge` (`m7`-only) | 17.62 / 164.9 | 58.55 | 21.76 | 56.43% | 39,089 | 0.00 | — |
| | `independent_optimal` (`m7`-only) | 28.11 / 263.2 | 74.60 | 36.68 | 56.33% | 39,226 | -0.01 | — |
| | `sheetlock` (`m7`-only) | 6.70 / 62.8 | 17.39 | 9.50 | 38.58% | **0** | **4.00** | — |
| | **`sheetlock` (CT + `m7` fused)** | **6.03 / 56.5** | **16.82** | **6.56** | **34.91%** | **0** | **4.00** | — |
| **`PHerc0211`** (`crop1711` First-Letters, `K=5`, `z=8380..8428`) | `greedy_ridge` | 11.30 / 105.8 | 26.03 | — | — | 9,958 | — | — |
| | `independent_optimal` | 8.65 / 80.9 | 21.70 | — | — | 8,224 | — | — |
| | **`sheetlock`** | 9.60 / 89.9 | **21.65** | — | — | **0** | — | — |
| **`PHerc0332` L2** (auto-seeded, no manual clicks, `K=6`, `~9.6 µm`) | `greedy_ridge` | — | — | — | — | 32,036 | 0.00 | — |
| | `independent_optimal` | — | — | — | — | 43,583 | -0.30 | — |
| | **`sheetlock`** | — | — | — | — | **0** | **7.00** | — |

*Note on `PHerc0332` energy:* `greedy_ridge` (`mean_E = 0.812`) and `independent_optimal` (`0.730`) achieve higher raw energy only by collapsing multiple wraps onto the same bright lamina (`32k–44k` crossings). `sheetlock` enforces distinct non-crossing wraps (`0` crossings, `min_gap = 7.00 vx`, `gap_std = 3.77 vx`).

---

## Method Overview

1. **CT-only polar structure-tensor detrending (`energy.py`)**
   For a bright sheet ridge $I(\theta, r) = f(r - h(\theta))$, the local radial slope satisfies $h'(\theta) = -\sum_r (g_\theta g_r) / (\sum_r g_r^2 + \varepsilon)$. Smoothing and integrating yields `trend_zt`, which flattens crushed-scroll radial drift (correlation `0.951–0.997` on `PHerc0139`) so graph-cut smoothness does not pull surfaces horizontally into empty air.
2. **Confidence-gated CT + surface fusion (`energy.py`)**
   `energy = max(s_norm, w_ct * ct_resp)` preserves sharp `m7` peaks where predictions are confident while seamlessly activating radial CT ridge sheetness (`-∂²I/∂r²` weighted by tangential coherence) inside `m7` dropouts.
3. **Coarse-to-fine coupled $s$-$t$ min-cut (`solver.py`)**
   Stage 1a solves a block-averaged coarse 3D Li–Wu–Chen–Sonka graph with stride-scaled smoothness (`lam_t / ct`, `lam_z / cz`) and hard inter-surface separation bounds $d_{\min} \le r_{k+1} - r_k \le d_{\max}$. Stage 1b refines each `z`-slice in a full-resolution narrow band.
4. **Box-constrained shifted-PAVA sub-voxel refinement (`solver.py`)**
   Stage 2 optimizes continuous sub-voxel coordinates with Nesterov momentum under data gradient, tangential/axial smoothness, and inter-sheet thickness coherence (`lam_coh * |∇(r_{k+1} - r_k)|²`), projecting at every step with shifted Pool Adjacent Violators Algorithm (exact Euclidean projection onto both separation and volume-wall box constraints).

---

## Installation & Usage

```bash
git clone https://github.com/Lishishui/sheetlock.git
cd sheetlock
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
```

(On Windows, use `.venv\Scripts\python.exe`.)

### Run Unit Tests
```bash
pytest -v
```
All 8 tests pass: PAVA optimality & wall-boundary box projection, exact brute-force equivalence of the multi-surface $s$-$t$ min-cut, synthetic merger/dropout locking, CT structure-tensor sign + sloped-scroll detrending, `tifxyz` round-trip, and cylindrical coordinate round-trip.

### Reproduce Real-Scroll Benchmarks & Figures
```bash
PYTHONUNBUFFERED=1 python -u benchmarks/run_real_scroll_benchmarks.py
```
Streams and caches only the required S3 chunks in `data_cache/`, writes `benchmarks/results.json`, exports verified VC3D `tifxyz` meshes to `outputs/`, and regenerates `docs/figures/fig1..fig4`.

### CLI Examples
```bash
# Solve K=6 non-crossing wraps directly from S3 open data and export VC3D tifxyz meshes
sheetlock solve \
  --ct PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0 \
  --surf PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0 \
  --umbilicus path/to/umbilicus.json \
  --z0 5200 --z1 5248 --theta0 1.05 --theta1 1.85 --r0 515 --r1 695 -K 6 \
  --out outputs/my_solve

# Jointly repair an ordered stack of neighboring tifxyz meshes
sheetlock repair --ct ... --surf ... --umbilicus ... --meshes w025.tifxyz w026.tifxyz ... --out outputs/repaired
```

---

## Known Limitations & Honest Notes

- **Single-end seeding slip on `PHerc0139_R1`**: With only `t=0` seeded and `d_min=4, d_max=26`, `sheetlock` kept `0` crossings but allowed the innermost wrap (`w025`) to step down by one wrap around `t=155`, resulting in `36.3%` jump rate (still below `independent_optimal`'s `38.6%` and with `2.5×` lower MAE). Two-sided endpoint anchoring or tighter local spacing priors would eliminate that slip.
- **Per-slice Stage 1b discontinuities**: On noisy scans (`PHerc0211` bottom-right panel, `PHerc0332` flattened strips), occasional 1–2 vx horizontal slice jumps appear because Stage 1b solves narrow-band 2D slices independently (tied only weakly to the coarse 3D surface). Adding inter-slice coupling edges inside Stage 1b is the next priority.
- **Trend amplitude attenuation**: `estimate_macro_trend` captures scroll curvature direction cleanly (`corr = 0.951–0.997`), but underestimates steep peak slopes (`-22.2` vs `-46.2 vx` on `PHerc0139_R1`) due to smoothing attenuation.
- **Cylindrical coordinate assumption**: Requires sheets to be locally star-shaped around the scroll centerline over the solved arc; severely folded regions require a local curvilinear coordinate frame.
- **VC3D export format**: Exported `tifxyz` directories write float32 `x.tif`, `y.tif`, `z.tif` (invalid sentinel `-1.0`) and `meta.json` (`format: "tifxyz"`, `type: "seg"`, `scale`, `bbox`, `area_vx2`, `uuid`), verified with `read_tifxyz`; direct GUI testing inside the C++ VC3D viewer has not yet been performed on this Windows machine.

## License

MIT — see [LICENSE](LICENSE).
