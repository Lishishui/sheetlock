# sheetlock

**Coupled multi-sheet optimal-surface unwrapper and merger/hole repair solver for Herculaneum papyrus scrolls.**

Targets [Vesuvius Challenge 2026 Open Problem #2](https://scrollprize.org/2026_open_problems) (*"Meshes: adding connectivity"*): preventing sheet jumps across compressed mergers and bridging dropouts in `m7` surface predictions without requiring a C++ build of `vc_reader`.

- **Fused 3D TLS Curvilinear Characteristic-Frame Coupled Min-Cut (`v0.7.0`)**: Computes a normalized, coherence-weighted 3D structure-tensor slope field (`energy + 0.25·CT`, zero-padded radial pooling `mode='constant', cval=0.0`), integrates per-wrap RK2 characteristic guides (`integrate_wrap_characteristics`, supporting single-sided & two-sided bridging), solves Stage 1a at **full radial resolution (`cr=1`)** and Stage 1b with **residual intra-surface smoothness** (`r - guide_int`) while enforcing **exact global inter-surface separation** ($d_{\min,k} \le r_{k+1} - r_k \le d_{\max,k}$) and box-constrained shifted-PAVA sub-voxel refinement.
- **Guaranteed zero crossings & #1 overall accuracy at 1,024 slices (9.59 mm, 21.3× `v0.3.0`)**: Streams overlapping axial tiles in **`1,195.6 MiB` Peak RSS** (`tile_ws`: **`306.4–317.3 MiB`**, **33% less RAM** than monolithic `256sl` `1,776.6 MiB`!), slashing 1,024-slice MAE from **`5.75` → `2.12 vx (19.8 µm)` (`-63.2%`)** — **beating `greedy_ridge` (`3.10 vx`) AND `independent_optimal` (`2.68 vx`) with `0` crossings** (vs `265,380` / `209,953`) and slashing real natural `m7 < 20` dropout jump rate **`54.25%` → `17.30%` (`-68.1%`)**.
- **`C²` surface-normal fairing** (`surface_volume.py`, `--surface-smooth-sigma 2.0`): removes voxel-staircase normal ripples before 28-layer OME-Zarr rendering — lifting `w028` / `w029` full-wrap `ink_9um` correlation to **`+0.861` / `+0.851`** (`sheetlock_CTm7`) and 4-wrap mean hole `r` to **`+0.598`** (`sheetlock_nolag`, **`0` crossings**).
- **Official prebuilt C++ VC3D (`54e1f07`, win64) verified**: **`9/9` tested meshes exit `0`** in `vc_tifxyz2obj.exe` (incl. ALL 6 `1,024`-slice wraps `w025–w030`, `14,178` total faces); `vc_render_tifxyz.exe --strict-scale` renders **`12/12` tiles (100%)** on intact & tear-masked meshes. See [`docs/VILLA_INTEGRATION.md`](docs/VILLA_INTEGRATION.md) and [`examples/villa_dropin_repair.py`](examples/villa_dropin_repair.py).

---

## What's New in v0.7.4 (C++ `vc_object_store` Ingest Verification, UUID Validator & Version Sync)

- **Compiled C++ `vc_object_store` (`ScrollPrize/villa 54e1f07`) verification**: Confirmed **all `6/6` `1,024`-slice streaming wraps** plus freshly exported intact and tear-masked (`mask.tif`) `sheetlock` meshes ingest cleanly via `ObjectStore.ingest_geometry_source("surface", ...)` with **`problems=[]`** (while pre-`v0.7.1` 16-hex legacy UUIDs are rejected by C++ as `invalid UUID`).
- **RFC-4122 UUID validation** (`src/sheetlock/io_s3.py`, `src/sheetlock/cli.py`): `validate_tifxyz_vc_reader(..., require_rfc4122_uuid=False)` now reports `uuid_rfc4122` and `warnings` (preserving compatibility with legacy S3 meshes by default, while failing cleanly when `--require-uuid` is passed on CLI or during `_cmd_solve` self-audits).
- **Synced package version**: Fixed stale `sheetlock.__version__` (`0.7.1` → `0.7.4`, matching `pyproject.toml`), reconciled README RSS note (`1,195.6 MiB` `v0.7.0` vs `1,167.4 MiB` `v0.7.3` re-run), and added regression tests in `tests/test_v074.py`.
- Unit tests: **41/41 passed**.

## What's New in v0.7.3 (Post-Fix Headline Benchmark Re-Verification)

- **Re-verified all headline benchmarks under `v0.7.2` autocorrelation peak selection** (`src/sheetlock/energy.py`):
  - All 6 benchmark ROI spacing outputs (`PHerc0139 R1`, `R2`, `256sl`, `1,024sl` probe, `PHerc0211 crop1711`, `PHerc0332 L2`) are **bit-for-bit identical** before vs after `v0.7.2`.
  - Full end-to-end **`PHerc0139` `1,024`-slice streaming re-run** confirms exact reproduction: **`MAE = 2.116 vx (19.81 µm)`**, `P95 = 6.958 vx`, jump `5.61%`, `natural_dropout MAE = 4.431 vx` / jump `17.30%`, `median seam = 0.138 vx` / `max = 6.503 vx`, **`0` crossings**, `Peak RSS = 1,167.4 MiB` (`tile_ws = 278.9–287.7 MiB`), `vc_reader_audit all_valid = true`.
- Unit tests: **38/38 passed**.

## What's New in v0.7.2 (Autocorrelation Spacing Fix)

- **Fixed `estimate_sheet_spacing` left-boundary bug** (`src/sheetlock/energy.py`): replaced raw `argmax(mean_ac[min_lag:max_lag+1])` with interior strict local-maximum selection (preferring the earliest prominent positive peak ≥ 70% of the strongest peak so fundamental spacing `d` is picked over `2d` harmonics). Eliminates grabbing the decaying central autocorrelation lobe on broad sheets (e.g., `PHerc0211` blind spacing corrected from **`5.0 vx` → `18.0 vx`**).
- Unit tests: **38/38 passed** (including new `tests/test_v072.py` regression tests).

## What's New in v0.7.1 (Official Compliance & Streaming Bugfixes)

- **RFC-4122 UUIDs in `write_tifxyz`** (`io_s3.py`): emits standard 36-char UUIDs matching official `ScrollPrize/villa/spiral-fitting/tifxyz.py` and `vc::objects::util::isUuid()` (`6/6` drop-in meshes load unmodified into official `villa/spiral-fitting/tifxyz.py::load_tifxyz` and pass `vc_tifxyz2obj.exe`).
- **Streaming `--detect-tears` & unseeded wrap tracking** (`solver.py`, `cli.py`): `solve_tiled_z_3d(..., out_valid_mask_kzt=...)` now computes physical tear masks per tile so `sheetlock solve --tile-z > 0 --detect-tears` writes real `mask.tif` tear masks in O(1) memory; unseeded streaming (`seed_r_kz=None`) anchors each tile's curvilinear guide to the previous tile's boundary without pinning future tilted Z-slices flat.
- **No redundant CT-lag pass** (`energy.py`, `solver.py`): `build_sheet_energy(..., return_lag=True)` returns the blind sub-voxel CT-to-surface lag directly, eliminating duplicate `compute_ct_sheetness` + Gaussian smoothing per streaming tile.
- Unit tests: **36/36 passed** (including new `tests/test_v071.py`).

## What's New in v0.7.0 (`v0.6.0` → `v0.7.0`)

| Upgrade | Measured Real-Scroll Impact (`v0.6.0` → `v0.7.0`) |
| :--- | :--- |
| **`PHerc. 0139` 1,024-Slice Streaming (`1024×256×220`, `9.59 mm`, `17.69%` real natural `m7 < 20` dropouts)** | MAE **`5.75 → 2.12 vx` (`-63.2%`)**; P95 **`18.61 → 6.96 vx` (`-62.6%`)**; jump **`25.36% → 5.61%` (`-77.9%`)**; nat-drop MAE **`9.25 → 4.43 vx` (`-52.1%`)**; nat-drop jump **`54.25% → 17.30%` (`-68.1%`)**; median seam **`0.210 → 0.138 vx`**, max seam **`10.586 → 6.503 vx`**, **`0` crossings** (first time beating `greedy_ridge` `3.10 vx`!). |
| **`PHerc. 0139 R1` (`48sl`, compressed)** | MAE **`2.97 → 2.12 vx` (`-28.6%`)**; P95 **`9.29 → 5.34 vx`**; jump **`13.95% → 2.44%` (`-82.5%`)**; runtime **`4.02 s → 2.00 s` (`20.1×` faster than `v0.3.0`!)**. |
| **`PHerc. 0139 R1` Hole-Bridging (`64×28` masked)** | 1-sided HOLE MAE **`8.46 → 3.62 vx`** (`3.35 vx` m7-only, `-57.2%`); 2-sided intact **`3.04 → 2.07 vx` (`2.68%` jump)**; 2-sided hole **`4.93 → 2.33 vx` (HOLE `9.82 → 3.46 vx`, `-64.8%`)**. |
| **`PHerc. 0139` 256-Slice (`256×256×180`)** | MAE **`3.44 → 2.22 vx` (`-35.5%`)**, P95 **`11.55 → 8.08 vx`**, jump **`18.69% → 10.69%`**, runtime **`18.26 s → 13.57 s`**, **`0` crossings** (beats `greedy` `3.08 vx` & `indep` `2.45 vx`). |
| **`PHerc. 0211 crop1711` & `PHerc. 0332 L2`** | `PHerc. 0211` MAE **`8.55 → 7.93 vx`** (`P95 21.80 → 20.52`, `0` crossings); `PHerc. 0332` `gap_std` **`2.25 → 1.84 vx`** (`0` crossings). |
| **CLI & Drop-in Integration** | Curvilinear characteristic frame enabled by default in `solve`, `repair`, `solve_tiled_z_3d`, and [`examples/villa_dropin_repair.py`](examples/villa_dropin_repair.py) (`--no-curvilinear` falls back to 1D TLS trend). |

---

## Real-Scroll Figures (v0.7.0)

### 1. 1,024-Slice Constant-Memory Streaming `PHerc. 0139` (`9.59 mm`, `21.3×` `v0.3.0`)

![1,024-Slice Constant-Memory Streaming Unwrapping](docs/figures/fig8_streaming_1024slices.png)

### 2. Official `scrollprize/ink_9um` Fidelity Gate & Fair `C²` Hole Recovery (RTX 4060 FP16, `ls ∈ {4,6,8}`)

![Official ink_9um Fidelity Gate & Hole-Bridging Recovery](docs/figures/fig6_ink_recovery_proof.png)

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

## Quantitative Benchmarks (Real S3 Scroll Data, v0.7.0 — Re-Verified Under v0.7.2+)

All metrics are copied verbatim from [`benchmarks/results.json`](benchmarks/results.json). Every scroll uses a **100% blind official umbilicus**. `independent_optimal` runs the **exact same** fused 3D TLS curvilinear characteristic frame (`guide_kzt`), lag-aligned energy, residual-smooth 3D Stage 1a/1b min-cut, and Stage 2 refinement with inter-sheet coupling disabled (`K=1` per sheet).

| Benchmark | Method | MAE (vx / µm) | P95 (vx) | Hole / Nat-Drop MAE | Sheet Jump % | Crossings | Min Gap (vx) | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PHerc0139_R1`** (`48×256×180`, `K=6`, `d∈[4,27]`) | `greedy_ridge` | 4.22 / 39.5 | 16.45 | — | 23.94% | 13,344 | 0.00 | 0.11 s |
| | `independent_optimal` | 2.78 / 26.0 | 7.77 | — | 14.18% | 9,653 | -0.002 | 1.09 s |
| | **`sheetlock` (`auto`)** | **2.12 / 19.8** | **5.34** | — | **2.44%** | **0** | **4.00** | **2.00 s** |
| **`PHerc0139_R2`** (pinch, `48×256×180`, `K=6`, `d∈[7,29]`) | `greedy_ridge` | 4.03 / 37.7 | 15.02 | — | 24.35% | 16,252 | 0.00 | 0.10 s |
| | `independent_optimal` | 3.15 / 29.5 | 14.82 | — | 14.75% | 9,907 | -0.003 | 1.01 s |
| | **`sheetlock` (`auto`)** | **2.54 / 23.7** | **12.25** | — | **9.57%** | **0** | **7.00** | **3.31 s** |
| **`PHerc0139_R1` Hole-Bridging** (`64×28` masked `m7`, 1-sided) | `greedy_ridge` (`m7`-only) | 12.89 / 120.7 | 43.63 | 19.99 | 48.75% | 33,783 | 0.00 | — |
| | `independent_optimal` (`m7`-only) | 3.72 / 34.8 | 12.31 | 7.16 | 21.70% | 10,067 | -0.474 | — |
| | **`sheetlock` (`m7`-only)** | 3.19 / 29.9 | 9.53 | **3.35** | **12.52%** | **0** | **4.00** | — |
| | `sheetlock` (CT+`m7`, `nolag`) | 3.10 / 29.0 | **8.89** | 3.48 | 14.09% | **0** | **4.00** | — |
| | `sheetlock` (CT+`m7`, `lag`) | **3.10 / 29.0** | 8.93 | 3.62 | 13.90% | **0** | **4.00** | — |
| **`PHerc0139_R1` Two-Sided Bridge** (`t=0` & `t=255` anchored) | `independent` (intact) | 2.77 / 26.0 | 7.80 | — | 15.50% | 9,711 | -0.168 | 1.01 s |
| | **`sheetlock` (intact)** | **2.07 / 19.4** | **5.13** | — | **2.68%** | **0** | **4.00** | 2.37 s |
| | `independent` (`64×28` hole) | 3.20 / 29.9 | 10.51 | 5.72 | 18.60% | 8,984 | -0.005 | — |
| | **`sheetlock` (`64×28` hole)** | **2.33 / 21.8** | **5.94** | **3.46** | **6.75%** | **0** | **4.00** | — |
| **`PHerc0211`** (`crop1711` First-Letters, `K=5`, `d_max=[35,35,154,35]`) | `greedy_ridge` | 11.48 / 107.5 | 25.58 | — | — | 9,992 | — | — |
| | `independent_optimal` | **7.85 / 73.5** | **20.50** | — | — | 6,359 | — | — |
| | **`sheetlock` (pair `d_max`)** | 7.93 / 74.3 | 20.52 | — | — | **0** | — | — |
| **`PHerc0332` L2** (auto-seeded, `K=6`, `~9.6 µm`) | `greedy_ridge` / `indep` / **`sheetlock`** | — | — | — | — | 33,102 / 9,984 / **0** | 0 / -0.12 / **7.00** *(std **1.84**)* | — |
| **`PHerc0139` 256-Slice** (`256×256×180`, `z=5050..5306`) | `greedy_ridge` | 3.08 / 28.8 | 11.65 | — | 24.69% | 87,613 | 0.00 | 0.58 s |
| | `independent_optimal` | 2.45 / 22.9 | 9.01 | — | 19.50% | 66,788 | — | 6.97 s |
| | **`sheetlock` (`auto`)** | **2.22 / 20.8** | **8.08** | — | **10.69%** | **0** | **4.00** | **13.57 s** |
| **`PHerc0139` 1,024-Slice** (`1024×256×220`, `9.59 mm`, `17.69%` **real natural `m7<20` dropout**) | `greedy_ridge` (tiled) | 3.10 / 29.0 | 11.69 | 6.91 *(56.5% jmp)* | 20.41% | 265,380 | 0.00 | 2.64 s |
| | `independent_optimal` (tiled) | 2.68 / 25.1 | 9.98 | 7.01 *(58.6% jmp)* | 17.32% | 209,953 | -1.717 | 32.44 s |
| | **`sheetlock` streaming (`tile=128`)** | **2.12 / 19.8** | **6.96** | **4.43** *(**17.3%** jmp)* | **5.61%** | **0** | **4.00** | **119.02 s** *(+14.9s I/O)* |

*Clean-subprocess Peak RSS scaling (zero PyTorch loaded):* `48sl` monolithic: **`415.8 MiB`** → `256sl` monolithic: **`1,776.6 MiB`** → **`1,024sl` streaming (`4.89×` more voxels): `1,195.6 MiB`** (`v0.7.0`; **`1,167.4 MiB`** in `v0.7.3` post-fix re-run; `tile_ws`: `278.9–317.3 MiB`, median seam diff **`0.138 vx`**, max **`6.503 vx`**).

*R1 backend timings:* `auto`: `2.00 s` | `maxflow` (Boykov–Kolmogorov): `1.94 s` | `scipy` (Dinic): `3.03 s` (vs `40.29 s` in `v0.3.0`).

---

### Official `scrollprize/ink_9um` Fidelity Gate & Fair `C²` Hole Recovery (RTX 4060 FP16)

Model: `scrollprize/ink_9um` (`hybrid_3d2d-seed43/step-020000.pth`, MIT license, loaded `strict=True`, `NVIDIA GeForce RTX 4060 Laptop GPU`, FP16 autocast, `1.00 s` per `256×512` crop).

- **Fidelity gate (`PHerc. 0211` `crop1711` `y=[896:1152], x=[2560:3072]`)**:
  - Official S3 SV → `ink_eval`: `ls=6` **`r=0.9520`**, Dice `0.8374`, AUROC `0.9781` | `mo(4,6,8)` **`r=0.9527`**.
  - `sheetlock` renderer (`σ=0.0` → `σ=2.0`): CT **`r=0.9439 → 0.9463`**, `mo(4,6,8)` **`r=0.9279 → 0.9261`**, AUROC **`0.9760`**.
- **Fair `C²` surface-normal fairing (`surface_smooth_sigma=2.0` applied identically to ALL methods including GT)** across `PHerc. 0139` 256-slice `64×28` hole (`w026–w029`, stack crossings: `greedy` `203,095`, `indep_m7` `46,786`, `indep_CTm7` `49,043`, **`sheetlock` `0`**):

| Wrap (`ns`) | Method | Geo MAE | Hole MAE | Full `r` (`C² mo`) | Hole `r` / Dice / AUROC (`C² mo`) | Raw `σ=0.0` Hole `r` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`w026` (`-1`)** | `greedy_m7` | 16.14 | 23.98 | +0.159 | +0.051 / 0.083 / 0.580 | +0.611 *(jumped!)* |
| | `indep_m7` | **2.50** | **3.82** | +0.526 | +0.497 / 0.314 / 0.851 | +0.592 |
| | `indep_CTm7` | 2.60 | 4.21 | +0.388 | +0.096 / 0.066 / 0.609 | -0.278 |
| | **`sheetlock_CTm7_nolag`** | 3.06 | 4.75 | **+0.604** | **+0.706 / 0.639 / 0.935** | -0.127 |
| | `sheetlock_CTm7` | 3.17 | 5.16 | +0.217 | -0.061 / 0.000 / 0.628 | -0.255 |
| **`w027` (`-1`)** | `greedy_m7` | 21.85 | 29.06 | +0.111 | +0.109 / 0.169 / 0.579 | +0.017 |
| | `indep_m7` | 5.77 | **4.37** | +0.540 | **+0.591 / 0.656 / 0.872** | +0.575 |
| | `indep_CTm7` | 5.88 | 5.04 | +0.559 | +0.488 / 0.556 / 0.760 | +0.158 |
| | `sheetlock_CTm7_nolag` | 3.79 | 5.23 | +0.351 | +0.159 / 0.357 / 0.727 | +0.096 |
| | **`sheetlock_CTm7`** | **3.74** | 5.47 | **+0.571** | +0.485 / 0.610 / 0.777 | +0.144 |
| **`w028` (`-1`)** | `greedy_m7` | 25.67 | 32.75 | +0.369 | -0.174 / 0.008 / 0.458 | +0.021 |
| | `indep_m7` | 3.12 | 3.28 | +0.552 | +0.713 / 0.544 / **0.925** | +0.406 |
| | `indep_CTm7` | 3.06 | 3.17 | +0.551 | +0.725 / 0.530 / 0.900 | +0.605 |
| | `sheetlock_CTm7_nolag` | **2.43** | **2.61** | +0.805 | +0.724 / 0.542 / 0.915 | -0.037 |
| | **`sheetlock_CTm7`** | 2.58 | 3.06 | **+0.861** | **+0.754 / 0.569** / 0.913 | +0.202 |
| **`w029` (`+1`)** | `greedy_m7` | 31.33 | 35.52 | +0.061 | +0.133 / 0.240 / 0.544 | -0.070 |
| | `indep_m7` | 3.23 | **2.72** | +0.502 | **+0.899 / 0.695 / 0.943** | +0.757 |
| | `indep_CTm7` | 3.28 | 2.92 | +0.504 | +0.875 / 0.644 / 0.904 | +0.857 |
| | `sheetlock_CTm7_nolag` | **2.94** | 2.90 | +0.804 | +0.805 / 0.594 / 0.896 | +0.866 |
| | **`sheetlock_CTm7`** | 2.99 | 3.11 | **+0.851** | **+0.899** / 0.687 / 0.923 | +0.786 |
| **4-wrap Mean** | `greedy_m7` / `indep_m7` / `indep_CTm7` | — | — | — | `0.030` / **`0.675`** / `0.546` *(47–203k cross!)* | `0.145` / `0.582` / `0.336` |
| | **`sheetlock_nolag` / `sheetlock_lag`** | — | — | — | **`0.598` / `0.520` (`0` cross)** | `0.200` / `0.219` |

*Honest note on `indep_m7` hole correlation:* Sharing the `v0.7.0` curvilinear frame lifted `indep_m7` as well (`0.410 → 0.675` mean hole `r`), while `sheetlock` maintains **much higher full-wrap `ink_9um` correlation on `w028` (`+0.861` vs `+0.552`) and `w029` (`+0.851` vs `+0.502`)** and lower geo MAE on `w027–w029` with **`0` crossings** (vs **`46,786` crossings**).

---

## Installation & Quickstart

```bash
git clone https://github.com/Lishishui/sheetlock.git
cd sheetlock
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
pytest -v                                                             # 41/41 tests pass
python examples/villa_dropin_repair.py --out outputs/villa_demo --detect-tears --export-sv
sheetlock validate-tifxyz outputs/pherc0139_1024sl_streaming/w028_1024sl_sheetlock.tifxyz
```

## Known Limitations (Diminishing-Returns Frontier)

- **Fixed-`K` monotonic cylindrical parameterization**: Tracks `K` ordered wraps from seeds (no split/merge or S-fold overhang reparameterization). Pushing substantially beyond `~2.1 vx` MAE (`~20 µm`, ~2 voxel widths on `9.362 µm` CT) requires either end-to-end learned 3D wrap tracking or non-cylindrical S-fold coordinates.
- **Upstream Win64 `vc_render_tifxyz.exe` teardown hang**: Official prebuilt `VC3D-54e1f07-2026-12-25-win64`'s `vc_render_tifxyz.exe` renders `12/12` tiles (100%) and writes all 5 LZW TIFFs (and rejects `+30%` tampered scales under `--strict-scale`), then hangs during Windows exit teardown. `vc_tifxyz2obj.exe` exits cleanly with code `0` on all 9 tested meshes (including all 6 `1,024`-slice wraps).
- **Standalone package**: Includes turnkey [`examples/villa_dropin_repair.py`](examples/villa_dropin_repair.py), not yet merged as an upstream PR into `ScrollPrize/villa`.

## License

MIT — see [LICENSE](LICENSE).
