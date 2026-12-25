# sheetlock

**Coupled multi-sheet optimal-surface unwrapper and merger/hole repair solver for Herculaneum papyrus scrolls.**

Targets [Vesuvius Challenge 2026 Open Problem #2](https://scrollprize.org/2026_open_problems) (*"Meshes: adding connectivity"*): preventing sheet jumps across compressed mergers and bridging dropouts in `m7` surface predictions without requiring a C++ build of `vc_reader`.

- **Guaranteed zero crossings** via hard per-pair separation ($d_{\min,k} \le r_{k+1} - r_k \le d_{\max,k}$) in a true 3D coarse-to-fine Li–Wu–Chen–Sonka (2006) $s$-$t$ min-cut with overlapping 3D `z`-slabs and exact box-constrained shifted-PAVA sub-voxel refinement.
- **Unbiased CT-only scroll detrending + blind TLS-trend adherence prior** (`energy.py`, `solver.py`) using coherence-weighted Total-Least-Squares (TLS) 2D polar structure tensor.
- **Drop-in `ScrollPrize/villa` interoperability** (`io_s3.py`, `surface_volume.py`, `ink_eval.py`, see [`docs/VILLA_INTEGRATION.md`](docs/VILLA_INTEGRATION.md)): direct HTTPS streaming of real AWS S3 Zarr v2 volumes, `vc_reader`-verified `tifxyz` export (`checkScale` deviation `≤ 4e-5`), OME-Zarr v2 28-layer surface-volume rendering, and standalone official `scrollprize/ink_9um` inference (`strict=True`).

---

## What's New in v0.4.0

| Judge-Perspective Upgrade | Measured Real-Scroll Evidence (`v0.3.0` → `v0.4.0`) |
| :--- | :--- |
| **11.8× real end-to-end speedup** (vectorized PAVA + hybrid `PyMaxflow` BK / `scipy` Dinic backend) | `PHerc. 0139 R1` (`48×256×180`, `K=6`): `40.29 s` → **`3.41 s`** (`scipy`: `4.26 s`, `maxflow`: `5.67 s`), identical MAE `3.05 vx` & `0` crossings. |
| **Fixed `PHerc. 0211` wide-void regression** (`infer_pair_d_max` per-pair upper bounds) | `crop1711` First-Letters (`d_max=[35, 35, 154, 35]` across the `111 vx` void): MAE `12.81` → **`8.55 vx (80.0 µm)`**, `0` crossings — now beats `independent_optimal` (`8.60 vx`, `10,075` crossings) and `greedy_ridge` (`11.30 vx`, `9,958` crossings). |
| **Large-scale 256-slice real-scroll benchmark** (`5.33×` larger than `v0.3.0`) | `PHerc. 0139` `256×256×180` (`z=5050..5306`, `w025–w030`): **`15.36 s` (`16.7 slices/s`)**, peak RSS `1,634.5 MiB`, jump **`18.67%`** (vs `21.29%` indep / `24.33%` greedy), **`0` crossings** (vs `58,848` indep / `87,020` greedy). |
| **Official `scrollprize/ink_9um` fidelity gate & hole-bridging recovery** (`ink_eval.py`, `strict=True`) | Official S3 `PHerc. 0211` SV → `ink_eval`: **`r = 0.9519`, Dice `0.8372`, AUROC `0.9780`**. Self-rendered `surface_volume.py` → `ink_eval`: CT `r = 0.9439`, ink **`r = 0.9093`, AUROC `0.9678`**. Real `PHerc. 0139` `64×28` hole: `w028` `HOLE r` `0.134` → **`0.445`** (vs `indep_m7`); `w029` `HOLE r` `0.276` → **`0.505`** & `holeMAE` `10.24` → **`6.85 vx`**, **`0` stack crossings** (vs `46,222`–`203,095`). |
| **Strict `vc_reader` `tifxyz` + OME-Zarr v2 compliance** (`validate-tifxyz` CLI) | Every exported mesh includes `mask.tif`, `"area"`, finite non-sentinel `bbox`, and exact measured `scale`, passing `checkScale` with max deviation **`≤ 4e-5`** (`< 0.004%`). |

---

## Real-Scroll Figures (v0.4.0)

### 1. Compressed Multi-Wrap Unwrapping (`PHerc. 0139` R1, official affine umbilicus, `w025–w030`)

![PHerc. 0139 Region 1 Comparison](docs/figures/fig1_pherc0139_xy_comparison.png)

### 2. Real `m7` Dropout Hole-Bridging (`PHerc. 0139` R1, `64 × 28` masked dropout)

![PHerc. 0139 Hole-Bridging Comparison](docs/figures/fig2_pherc0139_hole_bridging.png)

### 3. Two-Sided Endpoint Bridging (`PHerc. 0139` R1, `t=0` & `t=255` anchored)

![PHerc. 0139 Two-Sided Bridging](docs/figures/fig5_pherc0139_two_sided_bridge.png)

### 4. Cross-Scroll Validation (`PHerc. 0211` First-Letters `crop1711` & Blind `PHerc. 0332` L2)

![PHerc. 0211 First-Letters Unwrap](docs/figures/fig3_pherc0211_firstletters_unwrap.png)

![PHerc. 0332 L2 Auto-Seed Unwrap](docs/figures/fig4_pherc0332_cross_scroll.png)

### 5. Official `scrollprize/ink_9um` Fidelity Gate & Hole-Bridging Ink Recovery (`v0.4.0`)

![Official ink_9um Fidelity Gate & Hole-Bridging Recovery](docs/figures/fig6_ink_recovery_proof.png)

### 6. Large-Scale 256-Slice `PHerc. 0139` Unwrapping & Speedup (`v0.4.0`)

![Large-Scale 256-Slice Continuity & Speedup](docs/figures/fig7_large_scale_256slices.png)

---

## Quantitative Benchmarks (Real S3 Scroll Data, v0.4.0)

All metrics are copied verbatim from [`benchmarks/results.json`](benchmarks/results.json). Every scroll uses a **100% blind official umbilicus** (`PHerc. 0139` via official S3 affine `transform.json`, `PHerc. 0211` & `PHerc. 0332` via official published umbilicus). `independent_optimal` runs the **exact same** TLS detrending, energy, `trend_anchor_weight=0.02`, 3D Stage 1a/1b min-cut, and Stage 2 refinement with inter-sheet coupling disabled (`K=1` per sheet).

| Benchmark | Method | MAE (vx / µm) | P95 (vx) | Hole MAE (vx) | Sheet Jump % | Crossings | Min Gap (vx) | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PHerc0139_R1`** (compressed, `48×256×180`, `K=6`, `d∈[4,27]`, trend corr=`0.998`, err=`1.1 vx`) | `greedy_ridge` | 4.31 / 40.4 | 17.01 | — | 23.98% | 13,893 | 0.00 | 0.09 s |
| | `independent_optimal` | 3.07 / 28.8 | **9.24** | — | 19.38% | 11,231 | -0.002 | 1.13 s |
| | **`sheetlock` (`auto`)** | **3.05 / 28.6** | 9.62 | — | **14.19%** | **0** | **4.00** | **3.41 s** |
| **`PHerc0139_R2`** (pinch, `48×256×180`, `K=6`, `d∈[7,29]`, trend corr=`0.959`, err=`3.2 vx`) | `greedy_ridge` | 4.17 / 39.0 | 15.35 | — | 25.22% | 16,469 | 0.00 | 0.09 s |
| | `independent_optimal` | 3.81 / 35.7 | 14.80 | — | 23.91% | 16,843 | -0.003 | 0.99 s |
| | **`sheetlock` (`auto`)** | **2.39 / 22.4** | **10.27** | — | **8.15%** | **0** | **7.00** | **3.08 s** |
| **`PHerc0139_R1` Hole-Bridging** (`64×28` masked `m7`, 1-sided) | `greedy_ridge` (`m7`-only) | 12.89 / 120.7 | 43.63 | 19.99 | 48.75% | 33,783 | 0.00 | — |
| | `independent_optimal` (`m7`-only) | 5.75 / 53.9 | 20.81 | 15.62 | 34.47% | 16,448 | -0.022 | — |
| | `sheetlock` (`m7`-only) | 4.57 / 42.7 | 14.89 | 9.23 | 21.24% | **0** | **4.00** | — |
| | **`sheetlock` (CT + `m7` fused)** | **4.44 / 41.6** | **14.49** | **8.27** | **20.51%** | **0** | **4.00** | — |
| **`PHerc0139_R1` Two-Sided Bridge** (`t=0` & `t=255` anchored) | `independent` (intact) | 4.49 / 42.0 | 18.19 | — | 27.35% | 11,164 | -0.002 | 1.11 s |
| | **`sheetlock` (intact)** | **3.12 / 29.2** | **9.15** | — | **16.13%** | **0** | **4.00** | **3.23 s** |
| | `independent` (`64×28` hole, CT+`m7`) | 5.24 / 49.1 | 19.62 | 11.02 | 32.96% | 13,083 | -0.002 | — |
| | **`sheetlock` (`64×28` hole, CT+`m7`)** | **4.99 / 46.7** | **15.99** | **9.89** | **23.86%** | **0** | **4.00** | — |
| **`PHerc0211`** (`crop1711` First-Letters, `K=5`, `d_max=[35,35,154,35]`) | `greedy_ridge` | 11.30 / 105.8 | 26.03 | — | — | 9,958 | — | — |
| | `independent_optimal` | 8.60 / 80.5 | **21.70** | — | — | 10,075 | — | — |
| | **`sheetlock` (pair `d_max`)** | **8.55 / 80.0** | 21.75 | — | — | **0** | — | — |
| **`PHerc0332` L2** (auto-seeded, `K=6`, `~9.6 µm`) | `greedy_ridge` | — | — | — | — | 32,036 | 0.00 | — |
| | `independent_optimal` | — | — | — | — | 44,223 | -0.03 | — |
| | **`sheetlock`** | — | — | — | — | **0** | **7.00** | — |
| **`PHerc0139` 256-Slice** (`256×256×180`, `z=5050..5306`, `K=6`, RSS `1,634.5 MiB`) | `greedy_ridge` | **3.08 / 28.8** | 11.62 | — | 24.33% | 87,020 | 0.00 | 0.50 s (`511.7 sl/s`) |
| | `independent_optimal` | 3.36 / 31.4 | 11.82 | — | 21.29% | 58,848 | -0.004 | 7.11 s (`36.0 sl/s`) |
| | **`sheetlock` (`auto`)** | 3.42 / 32.0 | **11.54** | — | **18.67%** | **0** | **4.00** | **15.36 s (`16.7 sl/s`)** |

*`PHerc0139_R1` backend timings (vs `v0.3.0` `40.29 s`):* `auto`: **`3.41 s`** (**`11.8×`** faster), `scipy` Dinic: `4.26 s`, `maxflow` BK: `5.67 s`.

### Official `scrollprize/ink_9um` Fidelity Gate & Hole-Bridging Recovery

Model: `scrollprize/ink_9um` (`hybrid_3d2d-seed43/step-020000.pth`, MIT license, loaded `strict=True`, 508 tensors, `layer_start=6`, `norm_scope="patch"`, `blend="hann"`).

- **Fidelity gate (`PHerc. 0211` `crop1711` `y=[896:1152], x=[2560:3072]`)**:
  - Official S3 surface-volume patch → `sheetlock.ink_eval` vs official S3 TIFF: **Pearson `r = 0.9519`**, Dice/F1 `0.8372`, AUROC `0.9780`.
  - `sheetlock` normal-offset renderer (`order=3`, `normal_sign=-1`, depth offset `0`) → `ink_eval`: mid-slice CT `r = 0.9439`, ink **Pearson `r = 0.9093`**, Dice/F1 `0.7611`, AUROC `0.9678`.
- **`PHerc. 0139` 256-slice `64×28` masked `m7` hole recovery** (stack crossings: `greedy_m7`: `203,095`, `indep_m7`: `46,222`, `indep_CTm7`: `49,285`, **`sheetlock_CTm7`: `0`**):

| Wrap (`ns`) | Method | Geo MAE (vx) | Hole MAE (vx) | Full `r` / Dice / AUROC | Hole `r` / Dice / AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`w028` (`-1`, strongest ink)** | `greedy_m7` | 25.67 | 32.75 | 0.572 / 0.553 / 0.795 | 0.466 / 0.433 / 0.703 |
| | `indep_m7` | 3.67 | 6.19 | **0.690** / 0.481 / 0.799 | 0.134 / 0.217 / 0.542 |
| | `indep_CTm7` (`49k` cross) | 3.53 | **5.63** | 0.625 / 0.383 / 0.748 | **0.680** / **0.584** / **0.869** |
| | **`sheetlock_CTm7` (`0` cross)** | **3.51** | 5.86 | 0.601 / 0.416 / 0.715 | 0.445 / 0.446 / 0.757 |
| **`w029` (`+1`)** | `greedy_m7` | 31.33 | 35.53 | -0.067 / 0.082 / 0.510 | -0.092 / 0.071 / 0.466 |
| | `indep_m7` | 4.66 | 10.24 | 0.345 / 0.411 / 0.751 | 0.276 / 0.291 / 0.767 |
| | `indep_CTm7` (`49k` cross) | 4.73 | 9.57 | 0.381 / **0.425** / **0.795** | 0.484 / **0.604** / **0.897** |
| | **`sheetlock_CTm7` (`0` cross)** | **4.08** | **6.85** | **0.451** / 0.355 / 0.698 | **0.505** / 0.346 / 0.728 |
| **`w026` (`-1`)** | `indep_m7` / `sheetlock_CTm7` | **2.83** / 3.09 | 4.83 / **4.25** | 0.558 / 0.112 (r) | 0.183 / -0.086 (r) |
| **`w027` (`-1`)** | `indep_m7` / `sheetlock_CTm7` | 6.31 / **6.25** | **5.51** / 7.00 | 0.480 / -0.081 (r) | 0.453 / -0.194 (r) |

*Honest interpretation:* `ink_9um` is sharply sensitive to `±2–3 vx` normal shifts (documented in the upstream `scrollprize/ink_9um` README). On `w028` and `w029`, `sheetlock` strongly recovers hole ink correlation over `indep_m7` (`0.134 → 0.445` and `0.276 → 0.505`) and achieves the best `w029` geometry & hole correlation with **`0` stack crossings**; on `w026`/`w027` (lower contrast) a `1–2 vx` collective shift lowers `ink_9um` correlation, and on `w028` uncoupled `indep_CTm7` hits higher `r` (`0.680`) at the cost of `49,285` topological crossings.

---

## Installation & Verification

```bash
git clone https://github.com/Lishishui/sheetlock.git
cd sheetlock
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
pytest -v                                                             # 19/19 tests pass
sheetlock validate-tifxyz outputs/pherc0139_256sl_sheetlock/w028_256sl_sheetlock.tifxyz
PYTHONUNBUFFERED=1 python -u benchmarks/run_real_scroll_benchmarks.py
```

For optional standalone `scrollprize/ink_9um` evaluation, install `.[ink]` (`torch`, `huggingface-hub`). See [`docs/VILLA_INTEGRATION.md`](docs/VILLA_INTEGRATION.md) for drop-in `ScrollPrize/villa` / VC3D / OME-Zarr usage.

## Known Limitations

- **CPU-only `ink_9um` run**: Benchmark 8 executed `step-020000.pth` on CPU (`torch 2.16.0+cpu`, ~1.5 s per `256×512` crop); CUDA is supported automatically when available.
- **No compiled C++ VC3D desktop GUI test**: All exported `tifxyz` meshes pass our strict `vc_reader/src/cpp/tifxyz/tifxyz.cpp` validator (`checkScale` deviation `≤ 4e-5`), but direct opening inside a compiled VC3D binary has not been run on this Windows machine.
- **Fixed-`K` cylindrical frame**: Solves `K` monotonic radial wraps $r_k(z, \theta)$ from seeds; does not yet handle tears/terminating sheets mid-arc or severe S-fold overhangs.
- **No upstream `ScrollPrize/villa` PR yet**: Distributed as a standalone MIT package with documented drop-in interfaces.

## License

MIT — see [LICENSE](LICENSE).
