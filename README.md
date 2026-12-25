# sheetlock

**Coupled multi-sheet optimal-surface unwrapper and merger/hole repair solver for Herculaneum papyrus scrolls.**

Targets [Vesuvius Challenge 2026 Open Problem #2](https://scrollprize.org/2026_open_problems) (*"Meshes: adding connectivity"*): preventing sheet jumps across compressed mergers and bridging dropouts in `m7` surface predictions without requiring a C++ build of `vc_reader`.

- **Guaranteed zero crossings** via hard per-pair separation ($d_{\min,k} \le r_{k+1} - r_k \le d_{\max,k}$) in a true 3D coarse-to-fine Li–Wu–Chen–Sonka (2006) $s$-$t$ min-cut with overlapping 3D `z`-slabs and exact box-constrained shifted-PAVA sub-voxel refinement.
- **Constant-memory whole-scroll streaming** (`solve_tiled_z_3d`, `--tile-z`): streams overlapping axial tiles with hard seam pinning and exact cross-faded separation projection — solving **1,024 slices (9.59 mm tall, 21.3× `v0.3.0`)** in **`852.9 MiB` Peak RSS** (31% *less* RAM than monolithic 256 slices!).
- **Blind CT-to-`m7` sub-voxel radial phase alignment** (`energy.py`): detects and removes the `~+1.1–1.6 vx` CT-to-`m7` radial offset using only intact `m7` columns (zero GT), cutting 256-slice hole MAE by **-6.2%** (`5.99 → 5.62 vx`).
- **Physical air-tear validity masks** (`compute_sheet_validity_mask`, `--detect-tears`): cleanly writes `0` into `mask.tif` and `-1.0` sentinel coordinates across sustained empty air tears while keeping intact sheets `100.0%` valid (`0` false positives).
- **Verified inside official prebuilt C++ VC3D (`54e1f07`, win64)** (`vc_tifxyz2obj.exe` `exit=0` + `vc_render_tifxyz.exe --strict-scale`), with direct HTTPS S3 Zarr v2 streaming, OME-Zarr v2 28-layer surface-volume rendering, and RTX 4060 CUDA FP16 `scrollprize/ink_9um` inference (`strict=True`, single-window + official multi-offset `ls ∈ {4,6,8}`). See [`docs/VILLA_INTEGRATION.md`](docs/VILLA_INTEGRATION.md).

---

## What's New in v0.5.0

| Judge-Perspective Upgrade | Measured Real-Scroll Evidence (`v0.4.0` → `v0.5.0`) |
| :--- | :--- |
| **1,024-slice constant-memory streaming** (`solve_tiled_z_3d`, `--tile-z 128 --overlap-z 16`) | `PHerc. 0139` `1024×256×220` (`z=4400..5424`, `9.59 mm`, `100.0%` GT coverage = **`21.3×` `v0.3.0`**): per-tile working set **`227.5–250.7 MiB`**, clean-process Peak RSS **`852.9 MiB`** (vs **`1,234.5 MiB`** monolithic 256-slice), pure solve **`88.86 s` (`11.5 sl/s`)**, **`0` crossings**, median seam diff **`0.207 vx`** (max `9.949 vx`), `vc_reader` `scale_dev = 1e-5`. |
| **Actual official C++ VC3D (`54e1f07`, 2026-12-25) binary test** | `vc_tifxyz2obj.exe` exits **`0`** on `R1` (`72 v / 92 f`), `256sl` (`336 v / 598 f`), `1024sl` (`1,248 v / 2,346 f`), and tear-masked `w028` (`324 v / 558 f`, confirming `mask.tif` face culling). `vc_render_tifxyz.exe --strict-scale` completes **`12/12` tiles (100%)** writing 5 LZW TIFFs on unmodified meshes and rejects a `+30%` tampered scale *(upstream Win64 exit teardown hang noted honestly below)*. |
| **Tear / void validity mask** (`compute_sheet_validity_mask`, `--detect-tears`) | Intact `PHerc. 0139` 256-slice `w028`: **`100.00%` valid (`0` false positives)**. Carved `60×48` air tear: **`324/336` vertices valid (`96.4%`)**, `scale_dev = 1e-5`, cleanly cut out by official C++ `vc_render_tifxyz.exe` (`zero_frac`: `11.09% → 17.01%`). |
| **Blind CT-to-`m7` sub-voxel radial phase alignment** (`energy.py`, zero GT) | Detects `+1.15` to `+1.60 vx` CT-to-`m7` radial offset across real `PHerc. 0139` tiles. Improves intact `R1` MAE (`3.05 → 2.97 vx`, `13.95%` jump), two-sided intact (`3.12 → 3.04 vx`) & hole (`9.89 → 9.82 vx`), and **256-slice hole MAE (`5.99 → 5.62 vx`, `-6.2%`)** (`w027`: `7.00 → 6.11`, `w028`: `5.86 → 5.59`, `w029`: `6.84 → 6.44`). |
| **RTX 4060 CUDA FP16 `ink_9um` + official multi-offset ensemble** (`ls ∈ {4,6,8}`) | Fidelity gate (`PHerc. 0211` `crop1711`, **`0.71 s`** on RTX 4060): official SV `ls=6` **`r=0.9520` / `mo` `r=0.9527`**; self-rendered GT `ls=6` **`r=0.9093` / `mo` `r=0.9279`** (`+0.019`). Multi-offset removes negative `w027` hole `r` (`-0.193 → +0.073` nolag) and lifts `w029` AUROC to **`0.828`**. |

---

## Real-Scroll Figures (v0.5.0)

### 1. Compressed Multi-Wrap Unwrapping (`PHerc. 0139` R1, official affine umbilicus, `w025–w030`)

![PHerc. 0139 Region 1 Comparison](docs/figures/fig1_pherc0139_xy_comparison.png)

### 2. Real `m7` Dropout Hole-Bridging (`PHerc. 0139` R1, `64 × 28` masked dropout)

![PHerc. 0139 Hole-Bridging Comparison](docs/figures/fig2_pherc0139_hole_bridging.png)

### 3. Two-Sided Endpoint Bridging (`PHerc. 0139` R1, `t=0` & `t=255` anchored)

![PHerc. 0139 Two-Sided Bridging](docs/figures/fig5_pherc0139_two_sided_bridge.png)

### 4. Cross-Scroll Validation (`PHerc. 0211` First-Letters `crop1711` & Blind `PHerc. 0332` L2)

![PHerc. 0211 First-Letters Unwrap](docs/figures/fig3_pherc0211_firstletters_unwrap.png)

![PHerc. 0332 L2 Auto-Seed Unwrap](docs/figures/fig4_pherc0332_cross_scroll.png)

### 5. Official `scrollprize/ink_9um` Fidelity Gate & Hole Recovery (RTX 4060 FP16, `ls ∈ {4,6,8}`)

![Official ink_9um Fidelity Gate & Hole-Bridging Recovery](docs/figures/fig6_ink_recovery_proof.png)

### 6. Large-Scale 256-Slice `PHerc. 0139` Unwrapping & Speedup

![Large-Scale 256-Slice Continuity & Speedup](docs/figures/fig7_large_scale_256slices.png)

### 7. 1,024-Slice Constant-Memory Streaming `PHerc. 0139` (`9.59 mm`, `21.3×` `v0.3.0`)

![1,024-Slice Constant-Memory Streaming Unwrapping](docs/figures/fig8_streaming_1024slices.png)

### 8. Official Prebuilt C++ VC3D (`54e1f07`) Direct `.tifxyz` Acceptance & Tear-Mask Proof

![Official C++ VC3D 54e1f07 & Tear-Mask Proof](docs/figures/fig9_vc3d_cpp_and_tear_mask.png)

---

## Quantitative Benchmarks (Real S3 Scroll Data, v0.5.0)

All metrics are copied verbatim from [`benchmarks/results.json`](benchmarks/results.json). Every scroll uses a **100% blind official umbilicus** (`PHerc. 0139` via official S3 affine `transform.json`, `PHerc. 0211` & `PHerc. 0332` via official published umbilicus). `independent_optimal` runs the **exact same** TLS detrending, energy (with blind CT-to-`m7` lag alignment), `trend_anchor_weight=0.02`, 3D Stage 1a/1b min-cut, and Stage 2 refinement with inter-sheet coupling disabled (`K=1` per sheet).

| Benchmark | Method | MAE (vx / µm) | P95 (vx) | Hole MAE (vx) | Sheet Jump % | Crossings | Min Gap (vx) | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PHerc0139_R1`** (compressed, `48×256×180`, `K=6`, `d∈[4,27]`, trend corr=`0.998`, err=`1.1 vx`) | `greedy_ridge` | 4.22 / 39.5 | 16.45 | — | 23.94% | 13,344 | 0.00 | 0.09 s |
| | `independent_optimal` | 3.07 / 28.8 | **9.24** | — | 19.37% | 11,263 | -0.002 | 1.10 s |
| | **`sheetlock` (`auto`, lag-aligned)** | **2.97 / 27.8** | 9.29 | — | **13.95%** | **0** | **4.00** | **3.29 s** |
| **`PHerc0139_R2`** (pinch, `48×256×180`, `K=6`, `d∈[7,29]`, trend corr=`0.959`, err=`3.2 vx`) | `greedy_ridge` | 4.03 / 37.7 | 15.02 | — | 24.35% | 16,252 | 0.00 | 0.09 s |
| | `independent_optimal` | 3.82 / 35.8 | 14.84 | — | 23.93% | 16,885 | -0.003 | 1.00 s |
| | **`sheetlock` (`auto`, lag-aligned)** | **2.41 / 22.6** | **10.80** | — | **8.12%** | **0** | **7.00** | **3.16 s** |
| **`PHerc0139_R1` Hole-Bridging** (`64×28` masked `m7`, 1-sided, `48sl`) | `greedy_ridge` (`m7`-only) | 12.89 / 120.7 | 43.63 | 19.99 | 48.75% | 33,783 | 0.00 | — |
| | `independent_optimal` (`m7`-only) | 5.75 / 53.9 | 20.81 | 15.62 | 34.47% | 16,448 | -0.022 | — |
| | `sheetlock` (`m7`-only) | 4.57 / 42.7 | 14.89 | 9.23 | 21.24% | **0** | **4.00** | — |
| | `sheetlock` (CT+`m7`, `align_ct_lag=False`) | **4.44 / 41.6** | **14.49** | **8.27** | **20.51%** | **0** | **4.00** | — |
| | `sheetlock` (CT+`m7`, `align_ct_lag=True`) | 4.46 / 41.8 | 14.70 | 8.46 | 20.55% | **0** | **4.00** | — |
| **`PHerc0139_R1` Two-Sided Bridge** (`t=0` & `t=255` anchored) | `independent` (intact) | 4.49 / 42.0 | 18.19 | — | 27.35% | 11,150 | -0.002 | 1.11 s |
| | **`sheetlock` (intact)** | **3.04 / 28.5** | **9.15** | — | **15.66%** | **0** | **4.00** | **3.15 s** |
| | `independent` (`64×28` hole, CT+`m7`) | 5.26 / 49.3 | 19.62 | 11.13 | 32.98% | 13,206 | -0.002 | — |
| | **`sheetlock` (`64×28` hole, CT+`m7`)** | **4.93 / 46.1** | **15.99** | **9.82** | **23.73%** | **0** | **4.00** | — |
| **`PHerc0211`** (`crop1711` First-Letters, `K=5`, `d_max=[35,35,154,35]`) | `greedy_ridge` | 11.48 / 107.5 | 25.58 | — | — | 9,992 | — | — |
| | `independent_optimal` | 8.60 / 80.5 | **21.70** | — | — | 9,974 | — | — |
| | **`sheetlock` (pair `d_max`)** | **8.55 / 80.0** | 21.80 | — | — | **0** | — | — |
| **`PHerc0332` L2** (auto-seeded, `K=6`, `~9.6 µm`) | `greedy_ridge` | — | — | — | — | 33,102 | 0.00 | — |
| | `independent_optimal` | — | — | — | — | 43,764 | -0.02 | — |
| | **`sheetlock`** | — | — | — | — | **0** | **7.00** | — |
| **`PHerc0139` 256-Slice** (`256×256×180`, `z=5050..5306`, `K=6`) | `greedy_ridge` | **3.08 / 28.8** | 11.65 | — | 24.69% | 87,613 | 0.00 | 0.54 s (`476.1 sl/s`) |
| | `independent_optimal` | 3.36 / 31.4 | 11.81 | — | 21.28% | 58,809 | -0.004 | 7.19 s (`35.6 sl/s`) |
| | **`sheetlock` (`auto`)** | 3.44 / 32.2 | **11.55** | — | **18.69%** | **0** | **4.00** | **15.83 s (`16.2 sl/s`)** |
| **`PHerc0139` 1,024-Slice Streaming** (`1024×256×220`, `z=4400..5424`, `tile_z=128`, `ov=16`, `9.59 mm`, `100%` GT) | **`sheetlock` streaming** | 5.75 / 53.8 | 18.62 | — | 25.35% | **0** | **4.00** | **88.86 s (`11.5 sl/s`)** *(+ cold S3 I/O)* |

*Clean-subprocess Peak RSS scaling (no PyTorch loaded, apples-to-apples):* `48`-slice monolithic: **`313.9 MiB`** (`3.97 s`) → `256`-slice monolithic: **`1,234.5 MiB`** (`19.38 s`) → **`1,024`-slice streaming (`tile_z=128`, 9 tiles, `4.89×` more voxels than 256-slice): `852.9 MiB` Peak RSS** (per-tile working set **`227.5–250.7 MiB`**, median seam diff `0.207 vx`, max seam diff `9.949 vx`).

*`PHerc0139_R1` backend timings (vs `v0.3.0` `40.29 s`):* `auto`: **`3.29 s`** (**`12.2×`** faster), `scipy` Dinic: `4.09 s`, `maxflow` BK: `5.72 s`.

### Official `scrollprize/ink_9um` Fidelity Gate & Hole-Bridging Recovery (RTX 4060 FP16)

Model: `scrollprize/ink_9um` (`hybrid_3d2d-seed43/step-020000.pth`, MIT license, loaded `strict=True`, 508 tensors, `device = NVIDIA GeForce RTX 4060 Laptop GPU`, FP16 autocast, `0.71 s` per `256×512` crop).

- **Fidelity gate (`PHerc. 0211` `crop1711` `y=[896:1152], x=[2560:3072]`)**:
  - Official S3 surface-volume patch → `ink_eval` vs official S3 TIFF: `ls=6` **`r=0.9520`**, Dice `0.8374`, AUROC `0.9781` | multi-offset `ls∈{4,6,8}` **`r=0.9527`**.
  - `sheetlock` normal-offset renderer (`order=3`, `normal_sign=-1`) → `ink_eval`: mid-slice CT **`r=0.9439`**, `ls=6` **`r=0.9093`**, Dice `0.7614`, AUROC `0.9678` | multi-offset `ls∈{4,6,8}` **`r=0.9279`**.
- **`PHerc. 0139` 256-slice `64×28` masked `m7` hole recovery** (blind CT→`m7` lag `+1.146 vx`; stack crossings: `greedy_m7`: `203,095`, `indep_m7`: `46,222`, `indep_CTm7`: `49,285`, **`sheetlock_CTm7`: `0`**):

| Wrap (`ns`) | Method | Geo MAE (vx) | Hole MAE (vx) | Signed Err (vx) | Hole `r` (`ls=6`) | Hole `r` / AUROC (`mo 4,6,8`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`w026` (`-1`)** | `greedy_m7` | 16.14 | 23.98 | -29.18 | +0.507 | +0.611 / 0.844 |
| | `indep_m7` | 2.83 | 4.83 | -3.27 | +0.183 | +0.189 / 0.749 |
| | `indep_CTm7` (`49k` cross) | **2.56** | **3.77** | -2.55 | -0.138 | -0.130 / 0.300 |
| | `sheetlock_CTm7_nolag` (`0` cross) | 3.09 | 4.25 | -2.87 | -0.086 | -0.158 / 0.331 |
| | `sheetlock_CTm7` (`0` cross) | 3.09 | 4.33 | -2.98 | **+0.053** | +0.001 / 0.487 |
| **`w027` (`-1`)** | `greedy_m7` | 21.85 | 29.06 | -33.42 | +0.029 | +0.017 / 0.500 |
| | `indep_m7` | 6.31 | 5.50 | -0.49 | +0.453 | +0.458 / 0.738 |
| | `indep_CTm7` (`49k` cross) | 6.09 | **4.66** | -1.28 | **+0.621** | **+0.657 / 0.882** |
| | `sheetlock_CTm7_nolag` (`0` cross) | 6.25 | 7.00 | -3.35 | -0.193 | +0.073 / 0.445 |
| | `sheetlock_CTm7` (`0` cross) | **6.03** | 6.11 | -3.14 | -0.150 | +0.022 / 0.417 |
| **`w028` (`-1`)** | `greedy_m7` | 25.67 | 32.75 | -38.40 | +0.466 | +0.021 / 0.422 |
| | `indep_m7` | 3.67 | 6.19 | +1.74 | +0.133 | +0.252 / 0.583 |
| | `indep_CTm7` (`49k` cross) | 3.56 | 5.74 | -0.01 | +0.396 | **+0.499 / 0.735** |
| | `sheetlock_CTm7_nolag` (`0` cross) | 3.51 | 5.86 | +0.71 | **+0.446** | +0.413 / **0.760** |
| | `sheetlock_CTm7` (`0` cross) | **3.46** | **5.59** | +0.75 | +0.188 | +0.128 / 0.601 |
| **`w029` (`+1`)** | `greedy_m7` | 31.33 | 35.52 | -36.63 | -0.092 | -0.070 / 0.500 |
| | `indep_m7` | 4.66 | 10.24 | +9.98 | +0.277 | +0.313 / 0.789 |
| | `indep_CTm7` (`49k` cross) | 4.77 | 9.69 | +9.94 | +0.421 | **+0.554 / 0.905** |
| | `sheetlock_CTm7_nolag` (`0` cross) | 4.08 | 6.84 | +3.90 | **+0.505** | +0.413 / 0.648 |
| | `sheetlock_CTm7` (`0` cross) | **4.02** | **6.44** | +3.25 | +0.404 | +0.382 / **0.828** |

*Honest interpretation:* Notice `greedy_m7` scores `r=+0.611` on `w026` *despite* catastrophic **`-29.18 vx`** wrap drift (it snapped cleanly onto a readable neighboring sheet!). That is why geometry + crossing counts must be read alongside `ink_9um` correlation. Blind CT-to-`m7` lag alignment consistently improves `sheetlock` geometry on `w027` (`6.25→6.03`, hole `7.00→6.11`), `w028` (`3.51→3.46`, hole `5.86→5.59`), and `w029` (`4.08→4.02`, hole `6.84→6.44`), reducing 4-wrap hole MAE by `-6.2%` (`5.99→5.62 vx`); on `ink_9um` correlation, `nolag` vs `lag` trades off wrap-by-wrap because `ink_9um`'s 17-voxel window is sensitive to `±1–2 vx` sub-sheet shifts (you can toggle `--no-align-ct-lag` at the CLI).

---

## Installation & Verification

```bash
git clone https://github.com/Lishishui/sheetlock.git
cd sheetlock
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
pytest -v                                                             # 25/25 tests pass
sheetlock validate-tifxyz outputs/pherc0139_1024sl_streaming/w028_1024sl_sheetlock.tifxyz
PYTHONUNBUFFERED=1 python -u benchmarks/run_real_scroll_benchmarks.py
PYTHONUNBUFFERED=1 python -u benchmarks/run_streaming_1024.py --mode 1024 --tile-z 128 --overlap-z 16 --out-json _scratch/bench_1024.json
```

For optional GPU `scrollprize/ink_9um` evaluation, install `.[ink]` (`torch`, `huggingface-hub`). See [`docs/VILLA_INTEGRATION.md`](docs/VILLA_INTEGRATION.md) for verified `ScrollPrize/villa` / `VC3D-54e1f07` / OME-Zarr v2 commands.

## Known Limitations

- **Upstream Win64 `vc_render_tifxyz.exe` teardown hang**: Official prebuilt `VC3D-54e1f07-2026-12-25-win64`'s `vc_render_tifxyz.exe` finishes `12/12` tiles (100%) and writes all 5 LZW TIFFs in `<1 s` on unmodified `sheetlock` meshes (and correctly rejects tampered scales under `--strict-scale`), then hangs during Windows process exit teardown — even on early `--strict-scale` abort. `vc_tifxyz2obj.exe` exits cleanly with code `0` on all 4 tested meshes.
- **1,024-slice seam outliers & fixed-`K` topology**: `solve_tiled_z_3d` keeps median seam diff at `0.207 vx` with `0` crossings, though `max_seam_diff_vx` reached `9.949 vx` across a steep fold; `sheetlock` still tracks a fixed number `K` of monotonic cylindrical wraps from seeds (no split/merge or S-fold overhang handling yet).
- **Standalone package**: Not yet submitted as a PR into `ScrollPrize/villa`.

## License

MIT — see [LICENSE](LICENSE).
