# sheetlock

**Coupled multi-sheet optimal-surface unwrapper and merger/hole repair solver for Herculaneum papyrus scrolls.**

Targets [Vesuvius Challenge 2026 Open Problem #2](https://scrollprize.org/2026_open_problems) (*"Meshes: adding connectivity"*): preventing sheet jumps across compressed mergers and bridging dropouts in `m7` surface predictions without requiring a C++ build of `vc_reader`.

- **Guaranteed zero crossings** via hard inter-surface separation ($d_{\min} \le r_{k+1} - r_k \le d_{\max}$) in a true 3D coarse-to-fine Li–Wu–Chen–Sonka (2006) $s$-$t$ min-cut with overlapping 3D `z`-slabs and exact box-constrained shifted-PAVA sub-voxel refinement.
- **Unbiased CT-only scroll detrending + blind TLS-trend adherence prior** (`energy.py`, `solver.py`) using coherence-weighted Total-Least-Squares (TLS) 2D polar structure tensor — keeping stacks locked to physical scroll curvature without touching ground-truth centerlines.
- **Direct HTTPS streaming** of real Vesuvius Challenge Open Data Zarr v2 volumes (uncompressed and Blosc-zstd) and VC3D-compatible `tifxyz` export.

---

## What's New in v0.3.0

| Improvement | Measured Real-Scroll Impact (`v0.2.0` → `v0.3.0`) |
| :--- | :--- |
| **100% blind official affine umbilicus** (`io_s3.py`) | Replaced `w025`-mesh-derived centerline on `PHerc. 0139` with official S3 `umbilicus` + `transform.json`. `PHerc. 0139 R1` CT-only TLS drift error improved `3.6` → **`1.1 vx`** (`corr = 0.998`). |
| **Blind CT-only TLS-trend adherence prior** (`trend_anchor_weight=0.02`) | Applied identically to both `sheetlock` and `independent_optimal` (apples-to-apples). On `PHerc. 0139 R1`: MAE `7.38` → **`3.05 vx`** (-59%), sheet-jump rate `40.54%` → **`14.23%`** (-26.3 pts), **0 crossings**. |
| **Dramatically stronger hole bridging & two-sided repair** | `PHerc. 0139 R1` `64×28` masked `m7` hole: 1-sided hole MAE `12.14` → **`8.26 vx`** (jump `40.33%` → **`20.52%`**); 2-sided intact MAE `6.97` → **`3.12 vx`** (jump `38.89%` → **`16.14%`**); 2-sided hole MAE `12.14` → **`9.88 vx`**. |

*Honest note on `PHerc. 0211`:* Under `trend_anchor_weight=0.02`, `PHerc. 0211` `crop1711` MAE moved from `8.73` → `12.81 vx` (`0` crossings, streak-free flattened CT) because auto-seeded outer wrap #3 landed across a `111 vx` void (`seed_r_idx = [8, 24, 52, 163, 177]`) while `d_max=35` pulled the stack upward toward the outer wraps. Pass `trend_anchor_weight=0.0` (the function default) when wide voids exist between outer seeds.

---

## Real-Scroll Figures (v0.3.0)

### 1. Compressed Multi-Wrap Unwrapping (`PHerc. 0139` R1, official affine umbilicus, `w025–w030`)

![PHerc. 0139 Region 1 Comparison](docs/figures/fig1_pherc0139_xy_comparison.png)

### 2. Real `m7` Dropout Hole-Bridging (`PHerc. 0139` R1, `64 × 28` masked dropout)

![PHerc. 0139 Hole-Bridging Comparison](docs/figures/fig2_pherc0139_hole_bridging.png)

### 3. Two-Sided Endpoint Bridging (`PHerc. 0139` R1, `t=0` & `t=255` anchored)

![PHerc. 0139 Two-Sided Bridging](docs/figures/fig5_pherc0139_two_sided_bridge.png)

### 4. Cross-Scroll Validation (`PHerc. 0211` First-Letters `crop1711` & Blind `PHerc. 0332` L2)

![PHerc. 0211 First-Letters Unwrap](docs/figures/fig3_pherc0211_firstletters_unwrap.png)

![PHerc. 0332 L2 Auto-Seed Unwrap](docs/figures/fig4_pherc0332_cross_scroll.png)

---

## Quantitative Benchmarks (Real S3 Scroll Data, v0.3.0)

All metrics are copied verbatim from [`benchmarks/results.json`](benchmarks/results.json). Every scroll uses a **100% blind official umbilicus** (`PHerc. 0139` via official S3 affine `transform.json`, `PHerc. 0211` & `PHerc. 0332` via official published umbilicus). `independent_optimal` runs the **exact same** TLS detrending, energy, `trend_anchor_weight=0.02`, 3D Stage 1a/1b min-cut, and Stage 2 refinement with inter-sheet coupling disabled (`K=1` per sheet).

| Benchmark | Method | MAE (vx / µm) | P95 (vx) | Hole MAE (vx) | Sheet Jump % | Crossings | Min Gap (vx) | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PHerc0139_R1`** (compressed, `K=6`, `z=5200..5248`, `d∈[4,27]`, trend corr=`0.998`, err=`1.1 vx`) | `greedy_ridge` | 4.31 / 40.4 | 17.01 | — | 23.98% | 13,893 | 0.00 | 0.10 s |
| | `independent_optimal` | 3.07 / 28.8 | **9.24** | — | 19.38% | 11,231 | — | 1.99 s |
| | **`sheetlock`** | **3.05 / 28.6** | 9.63 | — | **14.23%** | **0** | **4.00** | 40.29 s |
| **`PHerc0139_R2`** (pinch, `K=6`, `z=2800..2848`, `d∈[7,29]`, trend corr=`0.959`, err=`3.2 vx`) | `greedy_ridge` | 4.17 / 39.0 | 15.35 | — | 25.22% | 16,469 | — | 0.12 s |
| | `independent_optimal` | 3.81 / 35.7 | 14.79 | — | 23.91% | 16,843 | — | 1.87 s |
| | **`sheetlock`** | **2.39 / 22.4** | **10.27** | — | **8.14%** | **0** | **7.00** | 39.08 s |
| **`PHerc0139_R1` Hole-Bridging** (`64×28` masked `m7`, 1-sided) | `greedy_ridge` (`m7`-only) | 12.89 / 120.7 | — | 19.99 | 48.75% | 33,783 | — | — |
| | `independent_optimal` (`m7`-only) | 5.75 / 53.8 | — | 15.62 | 34.47% | 16,448 | — | — |
| | `sheetlock` (`m7`-only) | 4.56 / 42.7 | — | 9.22 | 21.22% | **0** | **4.00** | — |
| | **`sheetlock` (CT + `m7` fused)** | **4.44 / 41.6** | — | **8.26** | **20.52%** | **0** | **4.00** | — |
| **`PHerc0139_R1` Two-Sided Bridge** (`t=0` & `t=255` anchored) | `independent` (intact) | 4.49 / 42.0 | — | — | 27.35% | 11,164 | — | — |
| | **`sheetlock` (intact)** | **3.12 / 29.2** | — | — | **16.14%** | **0** | **4.00** | — |
| | `independent` (`64×28` hole, CT+`m7`) | 5.24 / 49.1 | — | 11.02 | 32.96% | 13,081 | — | — |
| | **`sheetlock` (`64×28` hole, CT+`m7`)** | **4.98 / 46.6** | — | **9.88** | **23.90%** | **0** | **4.00** | — |
| **`PHerc0211`** (`crop1711` First-Letters, `K=5`, `z=8380..8428`) | `greedy_ridge` | 11.30 / 105.8 | 26.03 | — | — | 9,958 | — | — |
| | `independent_optimal` | **8.60 / 80.5** | **21.70** | — | — | 10,075 | — | — |
| | `sheetlock` | 12.81 / 119.9 | 28.14 | — | — | **0** | — | — |
| **`PHerc0332` L2** (auto-seeded, no manual clicks, `K=6`, `~9.6 µm`) | `greedy_ridge` | — | — | — | — | 32,036 | 0.00 | — |
| | `independent_optimal` | — | — | — | — | 44,217 | -0.03 | — |
| | **`sheetlock`** | — | — | — | — | **0** | **7.00** | — |

*`PHerc0332` gap std:* `greedy_ridge` `9.89 vx`, `independent_optimal` `3.22 vx`, **`sheetlock` `2.47 vx`** (`0` crossings, `mean_E = 0.292`; baselines achieve higher raw energy only by collapsing multiple wraps onto the same bright lamina).

---

## Installation & Verification

```bash
git clone https://github.com/Lishishui/sheetlock.git
cd sheetlock
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
pytest -v                                             # 13/13 tests pass
PYTHONUNBUFFERED=1 python -u benchmarks/run_real_scroll_benchmarks.py
```

## Known Limitations

- **Wide voids between auto-seeded outer wraps (`PHerc. 0211`)**: When outer auto-seeds span a `111 vx` void, coupling with tight `d_max` and `trend_anchor_weight > 0` pulls middle wraps toward the outer pair (`12.81 vx` vs `8.60 vx` uncoupled, though still `0` crossings).
- **Local subvolumes & cylindrical frame**: Benchmarks evaluate `48×256×180`–`48×220×180` polar slabs where sheets are locally star-shaped around the scroll centerline.
- **VC3D GUI testing**: Exported `tifxyz` files pass round-trip `read_tifxyz` verification; direct loading inside the C++ VC3D viewer has not yet been tested on this Windows machine.

## License

MIT — see [LICENSE](LICENSE).
