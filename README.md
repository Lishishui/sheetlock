# sheetlock

**Coupled multi-sheet optimal-surface unwrapper and merger/hole repair solver for Herculaneum papyrus scrolls.**

Targets [Vesuvius Challenge 2026 Open Problem #2](https://scrollprize.org/2026_open_problems) (*"Meshes: adding connectivity"*): preventing sheet jumps across compressed mergers and bridging dropouts in `m7` surface predictions without requiring a C++ build of `vc_reader`.

- **Guaranteed zero crossings** via hard per-pair separation ($d_{\min,k} \le r_{k+1} - r_k \le d_{\max,k}$) in a true 3D coarse-to-fine Li–Wu–Chen–Sonka (2006) $s$-$t$ min-cut with overlapping 3D `z`-slabs and exact box-constrained shifted-PAVA sub-voxel refinement.
- **Constant-memory whole-scroll streaming** (`solve_tiled_z_3d`, `--tile-z`): streams overlapping axial tiles with confidence-weighted seam pinning (`confidence_seam_pins=True`) and blind CT radial-shear diagnostics (`estimate_radial_shear`) — solving **1,024 slices (9.59 mm, 21.3× `v0.3.0`)** in **`866.3 MiB` Peak RSS** (30% *less* RAM than monolithic 256 slices!) with **`0` crossings** and the **lowest real natural `m7 < 20` dropout jump rate** (`54.25%` vs `56.52%` greedy / `67.03%` independent).
- **`C²` surface-normal fairing** (`surface_volume.py`, `--surface-smooth-sigma 2.0`): removes voxel-staircase normal ripples before 28-layer OME-Zarr surface-volume rendering — boosting 4-wrap mean `ink_9um` hole correlation from **`0.133` → `0.558`** (lag) / **`0.185` → `0.565`** (nolag), jumping **`sheetlock` to #1 overall** across `w026–w029` while preserving `PHerc. 0211` Fidelity Gate (`CT r=0.9463`, `mo r=0.9261`).
- **Blind CT-to-`m7` sub-voxel radial phase alignment** (`energy.py`) & **physical air-tear validity masks** (`compute_sheet_validity_mask`, `--detect-tears`), verified end-to-end inside **official prebuilt C++ VC3D (`54e1f07`, win64)** — **`6/6` 1,024-slice wraps exit `0`** in `vc_tifxyz2obj.exe` (`14,178` total faces). See [`docs/VILLA_INTEGRATION.md`](docs/VILLA_INTEGRATION.md) and [`examples/villa_dropin_repair.py`](examples/villa_dropin_repair.py).

---

## What's New in v0.6.0

| Judge-Perspective Upgrade | Measured Real-Scroll Evidence (`v0.5.0` → `v0.6.0`) |
| :--- | :--- |
| **`C²` surface-normal fairing discovery** (`surface_smooth_sigma=2.0`, applied identically to ALL methods) | 4-wrap (`w026–w029`) mean `ink_9um` hole `r` (`mo ls∈{4,6,8}`): `sheetlock_nolag` `0.185 →` **`0.565` (#1)**, `sheetlock_lag` `0.133 →` **`0.558` (#2)** vs `indep_CTm7` `0.480`, `indep_m7` `0.410`, `greedy_m7` `0.030`. `PHerc. 0211` Fidelity Gate preserved (`CT r`: `0.9439 → 0.9463`, `mo r`: `0.9261`, `AUROC`: `0.9760`). |
| **1,024-slice 3-method comparison on real natural `m7 < 20` dropouts** (`17.69%`, zero synthetic masking) | `PHerc. 0139` `1024×256×220` (`9.59 mm`): `sheetlock` achieves **`0` crossings** (vs `265,380` greedy / `204,351` indep) and **best natural-dropout jump rate `54.25%`** (vs `56.52%` greedy / `67.03%` indep), beating `independent_optimal` on P95 (`18.61 vs 19.04`), overall jump% (`25.36% vs 28.72%`), and natural-dropout MAE (`9.25 vs 9.53 vx`). |
| **Confidence-weighted seam pinning + blind CT radial-shear diagnostic** (`solve_tiled_z_3d`) | Automatically flags severe pinching folds (`tile_shear_p95_vx`: `85.56 / 81.02 vx` on Tiles 2–3 vs `23.7–33.9 vx` on normal wraps). Clean-process Peak RSS **`866.3 MiB`** (`tile_ws`: `250.1–261.9 MiB`, median seam diff `0.210 vx`), `scale_dev ≤ 2e-5`. *(Opt-in `shear_gate=True` is available for pinch-only regions; kept off by default after Tile 2+3 ablation showed `trend_anchor` protects high-dropout Tile 3.)* |
| **All 6 `1,024`-slice wraps verified in official C++ `VC3D-54e1f07`** | `vc_tifxyz2obj.exe` exits **`0`** on **`6/6`** `1,024`-slice wraps `w025–w030` (`14,178` faces total), plus `R1`, `256sl`, and tear-masked `w028` (`558 < 598` faces). |
| **Turnkey `ScrollPrize/villa` drop-in example** | [`examples/villa_dropin_repair.py`](examples/villa_dropin_repair.py) repairs 6 neighboring S3 `.tifxyz` meshes (`min_gap=7.0 vx`, `0` crossings, `all_vc_reader_valid=true`, `scale_dev ≤ 1e-5`) and exports `C²`-faired 28-layer OME-Zarr v2 surface volumes. |

---

## Real-Scroll Figures (v0.6.0)

### 1. Official `scrollprize/ink_9um` Fidelity Gate & Fair `C²` Hole Recovery (RTX 4060 FP16, `ls ∈ {4,6,8}`)

![Official ink_9um Fidelity Gate & Hole-Bridging Recovery](docs/figures/fig6_ink_recovery_proof.png)

### 2. 1,024-Slice Constant-Memory Streaming `PHerc. 0139` (`9.59 mm`, `21.3×` `v0.3.0`)

![1,024-Slice Constant-Memory Streaming Unwrapping](docs/figures/fig8_streaming_1024slices.png)

### 3. Official Prebuilt C++ VC3D (`54e1f07`) Direct `.tifxyz` Acceptance & Tear-Mask Proof

![Official C++ VC3D 54e1f07 & Tear-Mask Proof](docs/figures/fig9_vc3d_cpp_and_tear_mask.png)

### 4. Compressed Multi-Wrap, Hole-Bridging, Two-Sided Bridging & Cross-Scroll Validation

![PHerc. 0139 Region 1 Comparison](docs/figures/fig1_pherc0139_xy_comparison.png)

![PHerc. 0139 Hole-Bridging Comparison](docs/figures/fig2_pherc0139_hole_bridging.png)

![PHerc. 0139 Two-Sided Bridging](docs/figures/fig5_pherc0139_two_sided_bridge.png)

![PHerc. 0211 First-Letters Unwrap](docs/figures/fig3_pherc0211_firstletters_unwrap.png)

![PHerc. 0332 L2 Auto-Seed Unwrap](docs/figures/fig4_pherc0332_cross_scroll.png)

![Large-Scale 256-Slice Continuity & Speedup](docs/figures/fig7_large_scale_256slices.png)

---

## Quantitative Benchmarks (Real S3 Scroll Data, v0.6.0)

All metrics are copied verbatim from [`benchmarks/results.json`](benchmarks/results.json). Every scroll uses a **100% blind official umbilicus**. `independent_optimal` runs the **exact same** TLS detrending, lag-aligned energy, `trend_anchor_weight=0.02`, 3D Stage 1a/1b min-cut, and Stage 2 refinement with inter-sheet coupling disabled (`K=1` per sheet).

| Benchmark | Method | MAE (vx / µm) | P95 (vx) | Hole / Nat-Drop MAE | Sheet Jump % | Crossings | Min Gap (vx) | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PHerc0139_R1`** (`48×256×180`, `K=6`, `d∈[4,27]`, trend corr=`0.998`) | `greedy_ridge` | 4.22 / 39.5 | 16.45 | — | 23.94% | 13,344 | 0.00 | 0.10 s |
| | `independent_optimal` | 3.07 / 28.8 | **9.24** | — | 19.37% | 11,263 | -0.002 | 1.34 s |
| | **`sheetlock` (`auto`)** | **2.97 / 27.8** | 9.29 | — | **13.95%** | **0** | **4.00** | **4.02 s** |
| **`PHerc0139_R2`** (pinch, `48×256×180`, `K=6`, `d∈[7,29]`, trend corr=`0.959`) | `greedy_ridge` | 4.03 / 37.7 | 15.02 | — | 24.35% | 16,252 | 0.00 | 0.11 s |
| | `independent_optimal` | 3.82 / 35.8 | 14.84 | — | 23.93% | 16,885 | -0.003 | 1.17 s |
| | **`sheetlock` (`auto`)** | **2.41 / 22.6** | **10.80** | — | **8.12%** | **0** | **7.00** | **3.57 s** |
| **`PHerc0139_R1` Hole-Bridging** (`64×28` masked `m7`, 1-sided) | `greedy_ridge` (`m7`-only) | 12.89 / 120.7 | 43.63 | 19.99 | 48.75% | 33,783 | 0.00 | — |
| | `independent_optimal` (`m7`-only) | 5.75 / 53.9 | 20.81 | 15.62 | 34.47% | 16,448 | -0.022 | — |
| | `sheetlock` (`m7`-only) | 4.57 / 42.7 | 14.89 | 9.23 | 21.24% | **0** | **4.00** | — |
| | `sheetlock` (CT+`m7`, `nolag`) | **4.44 / 41.6** | **14.49** | **8.27** | **20.51%** | **0** | **4.00** | — |
| | `sheetlock` (CT+`m7`, `lag`) | 4.46 / 41.8 | 14.70 | 8.46 | 20.55% | **0** | **4.00** | — |
| **`PHerc0139_R1` Two-Sided Bridge** (`t=0` & `t=255` anchored) | `independent` (intact) | 4.49 / 42.0 | 18.19 | — | 27.35% | 11,150 | -0.002 | — |
| | **`sheetlock` (intact)** | **3.04 / 28.5** | **9.15** | — | **15.66%** | **0** | **4.00** | — |
| | `independent` (`64×28` hole) | 5.26 / 49.3 | 19.62 | 11.13 | 32.98% | 13,206 | -0.002 | — |
| | **`sheetlock` (`64×28` hole)** | **4.93 / 46.1** | **15.99** | **9.82** | **23.73%** | **0** | **4.00** | — |
| **`PHerc0211`** (`crop1711` First-Letters, `K=5`, `d_max=[35,35,154,35]`) | `greedy_ridge` | 11.48 / 107.5 | 25.58 | — | — | 9,992 | — | — |
| | `independent_optimal` | 8.60 / 80.5 | **21.70** | — | — | 9,974 | — | — |
| | **`sheetlock` (pair `d_max`)** | **8.55 / 80.0** | 21.80 | — | — | **0** | — | — |
| **`PHerc0332` L2** (auto-seeded, `K=6`, `~9.6 µm`) | `greedy_ridge` / `indep` / **`sheetlock`** | — | — | — | — | 33,102 / 43,764 / **0** | 0 / -0.02 / **7.00** | — |
| **`PHerc0139` 256-Slice** (`256×256×180`, `z=5050..5306`) | `greedy_ridge` | **3.08 / 28.8** | 11.65 | — | 24.69% | 87,613 | 0.00 | 0.57 s |
| | `independent_optimal` | 3.36 / 31.4 | 11.81 | — | 21.28% | 58,809 | -0.004 | 8.09 s |
| | **`sheetlock` (`auto`)** | 3.44 / 32.2 | **11.55** | — | **18.69%** | **0** | **4.00** | **18.26 s** |
| **`PHerc0139` 1,024-Slice** (`1024×256×220`, `9.59 mm`, `17.69%` **real natural `m7<20` dropout**) | `greedy_ridge` (tiled) | **3.10 / 29.0** | **11.69** | **6.91** *(56.5% jmp)* | **20.41%** | 265,380 | 0.00 | 2.60 s |
| | `independent_optimal` (tiled) | 5.53 / 51.8 | 19.04 | 9.53 *(67.0% jmp)* | 28.72% | 204,351 | -0.015 | 39.88 s |
| | **`sheetlock` streaming (`tile=128`)** | 5.75 / 53.8 | 18.61 | 9.25 *(**54.3%** jmp)* | 25.36% | **0** | **4.00** | **99.59 s** *(+14.0s I/O)* |

*Clean-subprocess Peak RSS scaling (zero PyTorch loaded):* `48sl` monolithic: **`314.6 MiB`** → `256sl` monolithic: **`1,236.4 MiB`** → **`1,024sl` streaming (`4.89×` more voxels): `866.3 MiB`** (`tile_ws`: **`250.1–261.9 MiB`**, median seam diff `0.210 vx`, max `10.586 vx`).

*Honest note on `greedy_ridge` raw MAE:* On unmasked 256-slice and 1,024-slice stacks, `greedy_ridge` achieves lower raw MAE (`3.08` / `3.10 vx`) by jumping freely onto whichever bright lamina sits closest — generating **`87,613`–`265,380` sheet crossings** that destroy topological continuity. `sheetlock` guarantees **`0` crossings** and achieves the **lowest real natural-dropout jump rate (`54.25%`)**.

---

### Official `scrollprize/ink_9um` Fidelity Gate & Fair `C²` Hole Recovery (RTX 4060 FP16)

Model: `scrollprize/ink_9um` (`hybrid_3d2d-seed43/step-020000.pth`, MIT license, loaded `strict=True`, `NVIDIA GeForce RTX 4060 Laptop GPU`, FP16 autocast, `0.79 s` per `256×512` crop).

- **Fidelity gate (`PHerc. 0211` `crop1711` `y=[896:1152], x=[2560:3072]`)**:
  - Official S3 SV → `ink_eval`: `ls=6` **`r=0.9520`**, Dice `0.8374`, AUROC `0.9781` | `mo(4,6,8)` **`r=0.9527`**.
  - `sheetlock` renderer (`σ=0.0` → `σ=2.0`): CT **`r=0.9439 → 0.9463`**, `mo(4,6,8)` **`r=0.9279 → 0.9261`**, AUROC **`0.9760`**.
- **Fair `C²` surface-normal fairing (`surface_smooth_sigma=2.0` applied identically to ALL methods including GT)** across `PHerc. 0139` 256-slice `64×28` hole (`w026–w029`, stack crossings: `greedy` `203,095`, `indep_m7` `46,222`, `indep_CTm7` `49,285`, **`sheetlock` `0`**):

| Wrap (`ns`) | Method | Geo MAE | Hole MAE | Full `r` (`C² mo`) | Hole `r` / Dice / AUROC (`C² mo`) | Raw `σ=0.0` Hole `r` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`w026` (`-1`)** | `greedy_m7` | 16.14 | 23.98 | +0.159 | +0.051 / 0.083 / 0.580 | +0.611 *(jumped!)* |
| | `indep_m7` | 2.83 | 4.83 | +0.508 | +0.261 / 0.419 / 0.753 | +0.189 |
| | `indep_CTm7` | **2.56** | **3.77** | +0.491 | +0.041 / 0.102 / 0.526 | -0.130 |
| | **`sheetlock_CTm7_nolag`** | 3.09 | 4.25 | **+0.561** | **+0.769 / 0.694 / 0.937** | -0.158 |
| | `sheetlock_CTm7` | 3.09 | 4.33 | +0.481 | +0.387 / 0.379 / 0.708 | +0.001 |
| **`w027` (`-1`)** | `greedy_m7` | 21.85 | 29.06 | +0.111 | +0.109 / 0.169 / 0.579 | +0.017 |
| | `indep_m7` | 6.31 | 5.50 | **+0.550** | +0.514 / 0.514 / 0.756 | +0.458 |
| | `indep_CTm7` | 6.09 | **4.66** | +0.528 | **+0.662** / 0.467 / **0.838** | +0.657 |
| | `sheetlock_CTm7_nolag` | 6.25 | 7.00 | +0.477 | +0.589 / **0.592** / 0.755 | +0.073 |
| | `sheetlock_CTm7` | **6.03** | 6.11 | +0.484 | +0.531 / 0.570 / 0.707 | +0.022 |
| **`w028` (`-1`)** | `greedy_m7` | 25.67 | 32.75 | +0.369 | -0.174 / 0.008 / 0.458 | +0.021 |
| | `indep_m7` | 3.67 | 6.19 | +0.797 | +0.482 / 0.380 / 0.787 | +0.252 |
| | `indep_CTm7` | 3.56 | 5.74 | +0.774 | **+0.643** / 0.566 / 0.762 | +0.499 |
| | `sheetlock_CTm7_nolag` | 3.51 | 5.86 | **+0.805** | +0.523 / 0.490 / 0.766 | +0.413 |
| | **`sheetlock_CTm7`** | **3.46** | **5.59** | +0.782 | **+0.643 / 0.567 / 0.797** | +0.128 |
| **`w029` (`+1`)** | `greedy_m7` | 31.33 | 35.52 | +0.061 | +0.133 / 0.240 / 0.544 | -0.070 |
| | `indep_m7` | 4.66 | 10.24 | +0.394 | +0.382 / 0.431 / 0.818 | +0.313 |
| | `indep_CTm7` | 4.77 | 9.69 | +0.406 | +0.574 / **0.676 / 0.923** | +0.554 |
| | `sheetlock_CTm7_nolag` | 4.08 | 6.84 | +0.536 | +0.379 / 0.271 / 0.604 | +0.413 |
| | **`sheetlock_CTm7`** | **4.02** | **6.44** | **+0.601** | **+0.670** / 0.443 / 0.799 | +0.382 |
| **4-wrap Mean** | `greedy_m7` / `indep_m7` / `indep_CTm7` | — | — | — | `0.030` / `0.410` / `0.480` | `0.145` / `0.303` / `0.395` |
| | **`sheetlock_nolag` / `sheetlock_lag`** | — | — | — | **`0.565` (#1) / `0.558` (#2)** | `0.185` / `0.133` |

---

## Installation & Quickstart

```bash
git clone https://github.com/Lishishui/sheetlock.git
cd sheetlock
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
pytest -v                                                             # 29/29 tests pass
python examples/villa_dropin_repair.py --out outputs/villa_demo --detect-tears --export-sv
sheetlock validate-tifxyz outputs/pherc0139_1024sl_streaming/w028_1024sl_sheetlock.tifxyz
```

## Known Limitations

- **Upstream Win64 `vc_render_tifxyz.exe` teardown hang**: Official prebuilt `VC3D-54e1f07-2026-12-25-win64`'s `vc_render_tifxyz.exe` renders `12/12` tiles (100%) and writes all 5 LZW TIFFs (and rejects `+30%` tampered scales under `--strict-scale`), then hangs during Windows exit teardown. `vc_tifxyz2obj.exe` exits cleanly with code `0` on all 9 tested meshes (including all 6 `1,024`-slice wraps).
- **1,024-slice steep-fold residual & fixed-`K` topology**: Tiles 2–3 (`tile_shear_p95_vx = 85.6 / 81.0 vx`) remain the hardest region (`max_seam_diff_vx = 10.586 vx`, median `0.210 vx`); `sheetlock` still tracks a fixed number `K` of monotonic cylindrical wraps from seeds (no split/merge or S-fold overhang handling yet).
- **Standalone package**: Includes turnkey [`examples/villa_dropin_repair.py`](examples/villa_dropin_repair.py), not yet merged as an upstream PR into `ScrollPrize/villa`.

## License

MIT — see [LICENSE](LICENSE).
