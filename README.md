# sheetlock

**Coupled multi-sheet optimal-surface unwrapper and merger/hole repair solver for Herculaneum papyrus scrolls.**

Targets [Vesuvius Challenge 2026 Open Problem #2](https://scrollprize.org/2026_open_problems) (*"Meshes: adding connectivity"*): preventing sheet jumps across compressed mergers and bridging dropouts in `m7` surface predictions without requiring a C++ build of `vc_reader`.

- **Guaranteed zero crossings** via hard inter-surface separation ($d_{\min} \le r_{k+1} - r_k \le d_{\max}$) in a true 3D coarse-to-fine Li–Wu–Chen–Sonka (2006) $s$-$t$ min-cut with overlapping 3D `z`-slabs and exact box-constrained shifted-PAVA sub-voxel refinement.
- **Unbiased CT-only scroll detrending** via coherence-weighted Total-Least-Squares (TLS) 2D polar structure tensor (immune to `m7` dropouts and isotropic noise dilution).
- **Direct HTTPS streaming** of real Vesuvius Challenge Open Data Zarr v2 volumes (uncompressed and Blosc-zstd) and VC3D-compatible `tifxyz` export.

---

## What's New in v0.2.0

| Improvement | Measured Real-Scroll Impact (`v0.1.0` → `v0.2.0`) |
| :--- | :--- |
| **Unbiased TLS structure-tensor detrending** (`energy.py`) | `PHerc. 0139 R1` CT-only drift error: `24.0 vx` → **`3.6 vx`** (`corr = 0.9982`, tracking a `-75.8 vx` plunge to `-70.9 vx`) |
| **True 3D Stage 1a + overlapping 3D `z`-slab Stage 1b** (`solver.py`) | Eliminates horizontal `z`-slice streaks on `PHerc. 0211` & `PHerc. 0332` flattened renders; `PHerc. 0332` gap std `3.77` → **`2.47 vx`** |
| **Lipschitz-safe Stage 2 step size + ±1.5 vx trust region** | Fixes ringing on corrupted slices (verified in unit tests); `PHerc. 0139 R2` MAE `3.03` → **`1.43 vx`**, P95 `15.61` → **`4.17 vx`**, jump rate `1.27%` → **`0.11%`** |
| **Tightened detrended corridor (`detrend_pad=12`)** | Cuts `PHerc. 0139 R1` `m7` hole MAE from `23.08` → **`12.14 vx`** by excluding unmodeled brighter wraps far below `w025` |
| **Two-sided endpoint bridging (`extra_seeds`)** | Anchors both `t=0` and `t=Nt-1` for repair/bridging workflows (`PHerc. 0139 R1` hole test: `7.47 vx` MAE / `0` crossings vs `11.42 vx` / `27,641` crossings uncoupled) |
| **Faster runtime** | `sheetlock`: `35.6s` → **`28.6s`**; `independent_optimal`: `11.6s` → **`2.1s`** on `48×256×180` |

*Transparency note:* Under `v0.1.0`'s attenuated drift estimate (`-22.2 vx` vs `-46.2 vx`), `PHerc. 0139 R1` hole bridging happened to land lower (`6.56 vx`) by shifting upward away from `w024`. `v0.2.0` uses the physically accurate TLS trend (`-42.6 vx` vs `-46.2 vx`), giving dramatic gains on `R2` (`0.11%` jump, `1.43 vx` MAE), `PHerc. 0211` (`8.73 vx` MAE, streak-free), and `PHerc. 0332` (`gap_std = 2.47 vx`, streak-free), while exposing the true remaining contrast ambiguity inside `R1` where `w026`/`w028` are dimmer than adjacent wraps (`mean_E = 0.19/0.11` vs `0.92` on unmodeled lower wraps).

---

## Real-Scroll Figures (v0.2.0)

### 1. Real `m7` Dropout Hole-Bridging (`PHerc. 0139`, 9.362 µm)
Masking out a `64 × 28` voxel prediction dropout across wraps `w026–w029` while keeping raw CT intact:

![PHerc. 0139 Hole-Bridging Comparison](docs/figures/fig2_pherc0139_hole_bridging.png)

### 2. Compressed Multi-Wrap Unwrapping (`PHerc. 0139`, `w025–w030`)

![PHerc. 0139 Region 1 Comparison](docs/figures/fig1_pherc0139_xy_comparison.png)

### 3. Two-Sided Endpoint Bridging (`PHerc. 0139` R1, `t=0` & `t=255` anchored)

![PHerc. 0139 Two-Sided Bridging](docs/figures/fig5_pherc0139_two_sided_bridge.png)

### 4. Cross-Scroll Validation (`PHerc. 0211` First-Letters `crop1711` & `PHerc. 0332` L2)

![PHerc. 0211 First-Letters Unwrap](docs/figures/fig3_pherc0211_firstletters_unwrap.png)

![PHerc. 0332 L2 Auto-Seed Unwrap](docs/figures/fig4_pherc0332_cross_scroll.png)

---

## Quantitative Benchmarks (Real S3 Scroll Data, v0.2.0)

All metrics are computed on real subvolumes streamed from `vesuvius-challenge-open-data` (`benchmarks/results.json`). `independent_optimal` runs the **exact same** TLS detrending, energy, 3D Stage 1a/1b min-cut, and Stage 2 refinement code with inter-sheet coupling disabled (`K=1` per sheet), isolating the causal effect of topology locking.

| Benchmark | Method | MAE (vx / µm) | P95 (vx) | Hole MAE (vx) | Sheet Jump % | Crossings | Min Gap (vx) | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PHerc0139_R2`** (pinch, `K=6`, `z=2800..2848`, `d∈[8,28]`, trend corr=`0.951`) | `greedy_ridge` | 2.28 / 21.4 | 10.46 | — | 10.02% | 7,028 | 0.00 | 0.09 s |
| | `independent_optimal` | 3.88 / 36.3 | 17.44 | — | 22.79% | 16,291 | -0.00 | 2.21 s |
| | **`sheetlock`** | **1.43 / 13.4** | **4.17** | — | **0.11%** | **0** | **8.00** | 28.55 s |
| **`PHerc0139_R1`** (compressed, `K=6`, `z=5200..5248`, `d∈[4,26]`, trend corr=`0.998`) | `greedy_ridge` | 4.70 / 44.0 | 18.80 | — | 25.23% | 17,158 | 0.00 | 0.09 s |
| | `independent_optimal` | 12.90 / 120.8 | 45.71 | — | 53.02% | 32,205 | 0.00 | 2.08 s |
| | **`sheetlock`** | **7.38 / 69.0** | **17.53** | — | 40.54% | **0** | **4.00** | 28.91 s |
| **`PHerc0139_R1` Hole-Bridging** (`64×28` masked `m7` over `w026–w029`, 1-sided) | `greedy_ridge` (`m7`-only) | 17.62 / 164.9 | 58.55 | 21.76 | 56.43% | 39,089 | 0.00 | — |
| | `independent_optimal` (`m7`-only) | 21.83 / 204.4 | 70.11 | 27.64 | 69.68% | 45,049 | 0.00 | — |
| | `sheetlock` (`m7`-only) | 8.13 / 76.1 | 19.04 | 13.17 | 40.58% | **0** | **4.00** | — |
| | **`sheetlock` (CT + `m7` fused)** | **7.88 / 73.8** | **18.54** | **12.14** | **40.33%** | **0** | **4.00** | — |
| **`PHerc0139_R1` Two-Sided Bridge** (`t=0` & `t=255` anchored) | `independent` (intact) | 4.92 / 46.0 | 17.07 | — | 29.01% | 14,321 | 0.00 | — |
| | `sheetlock` (intact) | 6.97 / 65.3 | 17.68 | — | 38.89% | **0** | **4.00** | — |
| | `independent` (`64×28` hole, CT+`m7`) | 11.42 / 106.9 | 36.12 | 27.66 | 47.86% | 27,641 | 0.00 | — |
| | **`sheetlock` (`64×28` hole, CT+`m7`)** | **7.47 / 70.0** | **18.49** | **12.14** | **38.69%** | **0** | **4.00** | — |
| **`PHerc0211`** (`crop1711` First-Letters, `K=5`, `z=8380..8428`) | `greedy_ridge` | 11.30 / 105.8 | 26.03 | — | — | 9,958 | — | — |
| | `independent_optimal` | 8.60 / 80.5 | 21.70 | — | — | 16,873 | — | — |
| | **`sheetlock`** | **8.73 / 81.8** | 21.79 | — | — | **0** | — | — |
| **`PHerc0332` L2** (auto-seeded, no manual clicks, `K=6`, `~9.6 µm`) | `greedy_ridge` | — | — | — | — | 32,036 | 0.00 | — |
| | `independent_optimal` | — | — | — | — | 44,217 | -0.03 | — |
| | **`sheetlock`** | — | — | — | — | **0** | **7.00** | — |

*Note on `PHerc0332` energy:* `greedy_ridge` (`mean_E = 0.812`) and `independent_optimal` (`0.499`) score higher raw energy only by collapsing multiple wraps onto the same bright lamina (`32k–44k` crossings). `sheetlock` enforces distinct non-crossing wraps (`0` crossings, `min_gap = 7.00 vx`, `gap_std = 2.47 vx`).

---

## Method Overview

1. **Coherence-weighted TLS polar structure-tensor detrending (`energy.py`)**
   Computes all three 2D polar structure tensor components ($J_{\theta\theta}, J_{\theta r}, J_{rr}$), weights radially by local orientation coherence to ignore air voids and isotropic noise, and extracts the minor-eigenvector slope $h'(\theta) = -2 W_{\theta r} / (W_{rr} - W_{\theta\theta} + \sqrt{(W_{rr} - W_{\theta\theta})^2 + 4 W_{\theta r}^2} + \varepsilon)$. Isotropic noise cancels identically in $(W_{rr} - W_{\theta\theta})$ and $W_{\theta r}$, eliminating regression dilution.
2. **Confidence-gated CT + surface fusion (`energy.py`)**
   `energy = max(s_norm, w_ct * ct_resp)` preserves sharp `m7` peaks where predictions are confident while seamlessly activating radial CT ridge sheetness (`-∂²I/∂r²` weighted by tangential coherence) inside `m7` dropouts.
3. **True 3D coarse-to-fine coupled $s$-$t$ min-cut (`solver.py`)**
   Stage 1a solves a single joint 3D Li–Wu–Chen–Sonka graph with automatic radial min-pooling (`cr`), stride-scaled smoothness (`lam_t / ct * cr`, `lam_z / cz * cr`), and hard inter-surface separation $d_{\min} \le r_{k+1} - r_k \le d_{\max}$. Stage 1b refines at full radial resolution using **overlapping 3D `z`-slabs** (`slab_z=4`, `overlap=1`), stitched seamlessly to prevent horizontal slice streaks.
4. **Lipschitz-safe shifted-PAVA sub-voxel refinement (`solver.py`)**
   Stage 2 optimizes continuous sub-voxel coordinates with Nesterov momentum using an exact Lipschitz-safe step size inside a `±1.5 vx` trust region around Stage 1b's globally optimal topology, projecting every step via exact box-constrained shifted PAVA.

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
All **11/11 tests pass**: PAVA optimality & wall-boundary box projection, exact brute-force equivalence of the multi-surface $s$-$t$ min-cut, synthetic merger/dropout locking, CT structure-tensor sign + sloped-scroll detrending, TLS noise-unbiasedness under SNR=4 Gaussian noise, 3D Stage 1b single-slice glitch suppression, two-sided `extra_seeds` bridging, `tifxyz` round-trip, and cylindrical coordinate round-trip.

### Reproduce Real-Scroll Benchmarks & Figures
```bash
PYTHONUNBUFFERED=1 python -u benchmarks/run_real_scroll_benchmarks.py
```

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

## Known Limitations

- **Faint/ambiguous wraps inside `PHerc. 0139 R1`**: Where individual published wraps (`w026`, `w028`) have weak `m7` response (`mean_E = 0.19/0.11`) directly adjacent to strong unmodeled wraps (`mean_E = 0.92`), the global min-cut shifts the innermost wrap down by ~1 layer (`38.7–40.5%` jump rate, `0` crossings). Incorporating explicit multi-point user/auto anchors or a local inter-sheet thickness prior can resolve this.
- **Cylindrical coordinate assumption**: Requires sheets to be locally star-shaped around the scroll centerline over the solved arc; severely folded regions require a local curvilinear coordinate frame.
- **VC3D export format**: Exported `tifxyz` directories write float32 `x.tif`, `y.tif`, `z.tif` (invalid sentinel `-1.0`) and `meta.json`, verified with `read_tifxyz`; direct GUI testing inside the C++ VC3D viewer has not yet been performed on this Windows machine.

## License

MIT — see [LICENSE](LICENSE).
