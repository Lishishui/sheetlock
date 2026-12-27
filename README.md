# sheetlock

[![CI](https://github.com/Lishishui/sheetlock/actions/workflows/ci.yml/badge.svg)](https://github.com/Lishishui/sheetlock/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.7.6-blue)](https://github.com/Lishishui/sheetlock/releases/tag/v0.7.6)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Coupled multi-sheet optimal-surface unwrapper and merger/hole repair solver for Herculaneum papyrus scrolls.**

Targets [Vesuvius Challenge 2026 Open Problem #2](https://scrollprize.org/2026_open_problems) (*"Meshes: adding connectivity"*): preventing sheet jumps across compressed mergers and bridging dropouts in `m7` surface predictions without requiring a C++ build of `vc_reader`.

- **Fused 3D TLS Curvilinear Characteristic-Frame Coupled Min-Cut (`v0.7.0+`)**: Coherence-weighted 3D structure-tensor slope field + RK2 characteristic guides + full-resolution Stage 1a (`cr=1`) & residual-smooth Stage 1b min-cut enforcing exact global separation ($d_{\min,k} \le r_{k+1} - r_k \le d_{\max,k}$) and shifted-PAVA sub-voxel refinement.
- **Zero-crossing `1,024`-slice (`9.59 mm`) constant-memory streaming**: **`MAE = 2.116 vx (19.81 µm)`**, jump **`5.61%`**, **`0` crossings** at **`1,167.4 MiB` Peak RSS** (`v0.7.3` re-run; `1,195.6 MiB` `v0.7.0`, `tile_ws = 278.9–287.7 MiB`) — beating both `greedy_ridge` (`3.10 vx` / `265,380` crossings) and `independent_optimal` (`2.68 vx` / `209,953` crossings), slashing real natural `m7 < 20` dropout jump rate **`54.25%` → `17.30%` (`-68.1%`)**.
- **`C²` surface-normal fairing + `scrollprize/ink_9um`**: Removes voxel-staircase normal ripples before 28-layer OME-Zarr rendering (`w028` / `w029` full-wrap `r = +0.861 / +0.851`, 4-wrap mean hole `r = +0.598`, **`0` crossings**).
- **Pure real natural `m7 < 20` dropout `ink_9um` recovery (`v0.7.5`, zero synthetic holes)**: Across all 6 `1,024`-slice wraps (`17.69%` real natural dropout), `sheetlock` (`0` crossings) raises 6-wrap mean natural-dropout Pearson `r` **`0.443` / `0.496` → `0.687`** (`w027` `43.4%` dropout: **`+0.787`** vs `+0.580` / `+0.223`; `w029`: **`+0.895`** vs `+0.226` / `+0.300`) and full-wrap mean `r` **`0.699` / `0.777` → `0.849`**.
- **Official C++ `ScrollPrize/villa` (`54e1f07`) verified**: compiled Linux **`vc_object_store`** ingests **`6/6`** `1,024`-slice wraps + intact & tear-masked meshes (`problems=[]`, RFC-4122 UUIDs enforced via `--require-uuid`); prebuilt Win64 **`vc_tifxyz2obj.exe`** passes **`9/9`** meshes exit `0`; **`46/46` unit tests**.

> Full version history (`v0.7.0` → `v0.7.6`) lives in [`CHANGELOG.md`](CHANGELOG.md). Integration guide: [`docs/VILLA_INTEGRATION.md`](docs/VILLA_INTEGRATION.md).

---

## Key Real-Scroll Figures

![1,024-Slice Constant-Memory Streaming Unwrapping](docs/figures/fig8_streaming_1024slices.png)

![1,024-Slice Real Natural m7<20 Dropout Ink Recovery](docs/figures/fig10_pherc0139_natural_dropout_ink_1024.png)

![Official ink_9um Fidelity Gate & Hole-Bridging Recovery](docs/figures/fig6_ink_recovery_proof.png)

![Official C++ VC3D 54e1f07 & Tear-Mask Proof](docs/figures/fig9_vc3d_cpp_and_tear_mask.png)

*Additional figures (`fig1`–`fig5`, `fig7`) are in [`docs/figures/`](docs/figures/).*

---

## Quantitative Benchmarks (Real S3 Scroll Data — Re-Verified Under `v0.7.2+`)

All metrics are copied verbatim from [`benchmarks/results.json`](benchmarks/results.json). Every scroll uses a **100% blind official umbilicus**. `independent_optimal` runs the **exact same** fused 3D TLS curvilinear frame, lag-aligned energy, residual-smooth min-cut, and Stage 2 refinement with inter-sheet coupling disabled (`K=1`).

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
| | `sheetlock` (CT+`m7`, `nolag` / `lag`) | **3.10 / 29.0** | **8.89** / 8.93 | 3.48 / 3.62 | 14.09% / 13.90% | **0** | **4.00** | — |
| **`PHerc0139_R1` Two-Sided Bridge** (`t=0` & `t=255` anchored) | `independent` (intact / `64×28` hole) | 2.77 / 3.20 | 7.80 / 10.51 | — / 5.72 | 15.50% / 18.60% | 9,711 / 8,984 | -0.168 / -0.005 | 1.01 s |
| | **`sheetlock` (intact / `64×28` hole)** | **2.07 / 2.33** | **5.13 / 5.94** | — / **3.46** | **2.68% / 6.75%** | **0** | **4.00** | 2.37 s |
| **`PHerc0211`** (`crop1711`, `K=5`, `d_max=[35,35,154,35]`) | `greedy` / `indep` / **`sheetlock`** | 11.48 / **7.85** / 7.93 | 25.58 / **20.50** / 20.52 | — | — | 9,992 / 6,359 / **0** | — | — |
| **`PHerc0332` L2** (auto-seeded, `K=6`, `~9.6 µm`) | `greedy` / `indep` / **`sheetlock`** | — | — | — | — | 33,102 / 9,984 / **0** | 0 / -0.12 / **7.00** *(std **1.84**)* | — |
| **`PHerc0139` 256-Slice** (`256×256×180`, `z=5050..5306`) | `greedy` / `indep` / **`sheetlock`** | 3.08 / 2.45 / **2.22** | 11.65 / 9.01 / **8.08** | — | 24.69% / 19.50% / **10.69%** | 87,613 / 66,788 / **0** | 0 / — / **4.00** | 0.58 / 6.97 / **13.57 s** |
| **`PHerc0139` 1,024-Slice** (`1024×256×220`, `9.59 mm`, `17.69%` **real `m7<20` dropout**) | `greedy` / `indep` / **`sheetlock`** | 3.10 / 2.68 / **2.12** | 11.69 / 9.98 / **6.96** | 6.91 / 7.01 / **4.43** *(**17.3%** jmp)* | 20.41% / 17.32% / **5.61%** | 265,380 / 209,953 / **0** | 0 / -1.72 / **4.00** | 2.64 / 32.44 / **119.02 s** |

*Peak RSS scaling (zero PyTorch):* `48sl` monolithic: **`415.8 MiB`** → `256sl` monolithic: **`1,776.6 MiB`** → **`1,024sl` streaming (`4.89×` more voxels): `1,167.4 MiB`** (`v0.7.3` re-run; `1,195.6 MiB` `v0.7.0`; `tile_ws`: `278.9–317.3 MiB`, median seam **`0.138 vx`**, max **`6.503 vx`**).

---

## Official `scrollprize/ink_9um` Fidelity Gate & Fair `C²` Hole Recovery (RTX 4060 FP16)

Model: `scrollprize/ink_9um` (`hybrid_3d2d-seed43/step-020000.pth`, MIT, `strict=True`, `ls ∈ {4,6,8}`).

- **Fidelity gate (`PHerc. 0211` `crop1711`)**: Official S3 SV → `mo(4,6,8)` **`r=0.9527`** (`ls=6` `r=0.9520`, Dice `0.8374`, AUROC `0.9781`); `sheetlock` renderer (`σ=0.0 → 2.0`): CT **`r=0.9439 → 0.9463`**, `mo(4,6,8)` **`r=0.9279 → 0.9261`**, AUROC **`0.9760`**.

### Real Natural `m7 < 20` Dropout `ink_9um` Recovery (`1,024` Slices, Zero Synthetic Holes)

Reproduced end-to-end by [`benchmarks/run_natural_dropout_ink_1024.py`](benchmarks/run_natural_dropout_ink_1024.py) ([`results_natural_dropout_ink_1024.json`](benchmarks/results_natural_dropout_ink_1024.json)): `PHerc. 0139` `w025–w030` (`z=4400..5424`, `9.59 mm`, `17.69%` real natural `m7 < 20` dropouts, `C² σ=2.0` + `mo(4,6,8)` applied identically to GT and all solvers).

| Split (6-Wrap Mean) | `greedy_ridge` (`265,380` cross) | `independent_optimal` (`209,953` cross) | **`sheetlock` (`0` cross)** |
| :--- | :---: | :---: | :---: |
| **Full wrap** (`r` / Dice / AUROC) | `0.699` / `0.623` / `0.880` | `0.777` / `0.689` / `0.900` | **`0.849` / `0.747` / `0.938`** |
| **Natural `m7<20` dropout** (`r` / Dice / AUROC) | `0.443` / `0.383` / `0.769` | `0.496` / `0.467` / `0.770` | **`0.687` / `0.595` / `0.868`** |
| **High-jump natural dropout** (`>4 vx`, `r`) | `0.439` | `0.481` | **`0.682`** |

Standout real-dropout wraps: **`w027`** (`43.4%` dropout): `sheetlock` **`r=+0.787`** vs `indep +0.580` / `greedy +0.223`; **`w029`** (`7.6%`): **`+0.895`** vs `+0.226` / `+0.300`; **`w030`** (`12.4%`): **`+0.720`** vs `+0.428` / `+0.531` (`w026`: `+0.271` vs `+0.162` / `+0.213`; `w025`: `+0.839` vs `+0.918`; `w028`: `+0.610` vs `+0.664`).

### Unsegmented `PHerc. 0211` Adjacent-Wrap Case Study (`W6`, `ns=+1`, `z=8448–9120`)

Reproduced by [`benchmarks/run_pherc0211_w6_verify.py`](benchmarks/run_pherc0211_w6_verify.py) ([`results_pherc0211_w6_verify.json`](benchmarks/results_pherc0211_w6_verify.json)); pre-fracture RFC-4122 mesh committed at [`docs/candidates/PHerc0211_W6_extended.tifxyz`](docs/candidates/PHerc0211_W6_extended.tifxyz) (`uuid=041c7d06-6a8c-46e0-9248-1955e0c22511`).

![PHerc. 0211 W6 Extended Axial View](docs/figures/fig12_pherc0211_w6_extended_fov.png)

- **Two-seed cross-check (`ink_9um` `seed43/20k` vs `seed42/50k`, `ls ∈ {4,6,8}`)**: `W6 (ns=+1)` reaches **`r=+0.636`** full / **`+0.611` pre-fracture (`z<9000`, Dice `0.623`, AUROC `0.841`)**, vs `W4 (crop1711 Pass 3)` control **`+0.373`**. Hotspot centroid `(z, y, x) ≈ (8747, 3286, 3607)`, `m7` mean **`254.4/255`** (`0.12% < 20`), `W5 (crop1711 P1)` overlap `MAE=2.59 vx` (`0` crossings).
- **Normal-depth & crosstalk falsification** ([`fig11_pherc0211_w6_crosstalk_ablation.png`](docs/figures/fig11_pherc0211_w6_crosstalk_ablation.png)): 40-layer normal sweep peaks cleanly at **`+2.5 vx`** (consistent with local `CT→m7` lag `~+1.5 vx`); `W6 (ns=+1)` vs adjacent `W7 (ns=-1)` correlation is `M1 r=+0.216`, `M2 r=-0.109` (`-0.001` inside hotspot); `gap_67` inside hotspot has median **`19.6 vx`** (`p10=16.3 vx`, wider than background `16.9 vx`); raw unfaired `σ=0.0` retains `M1↔M2 r=+0.514` (`vs base: M1 +0.789 / M2 +0.877`), and cubic `σ=2.0, order=3` matches baseline at **`r=+0.993 / +0.986`**.
- **Honest caveats**: `9.362 µm` `ink_9um` produces diffuse probability blobs (not confirmed legible Greek letters), and a vertical dark crease/crack borders `arc px ≈ 350–400` near the right edge of the `z≈8760` cluster. Released strictly as a reproducible candidate for `reader-v4` / `argus-v3` and papyrological review.

### Synthetic `64×28` Hole Recovery Ablation (`256` Slices)

| Wrap (`ns`) | Method | Geo MAE | Hole MAE | Full `r` (`C² mo`) | Hole `r` / Dice / AUROC (`C² mo`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`w026` (`-1`)** | `greedy` / `indep_m7` / **`sheetlock_nolag`** | 16.14 / **2.50** / 3.06 | 23.98 / **3.82** / 4.75 | +0.159 / +0.526 / **+0.604** | +0.051 / +0.497 / **+0.706** *(Dice **0.639**, AUROC **0.935**)* |
| **`w027` (`-1`)** | `greedy` / `indep_m7` / **`sheetlock_CTm7`** | 21.85 / 5.77 / **3.74** | 29.06 / **4.37** / 5.47 | +0.111 / +0.540 / **+0.571** | +0.109 / **+0.591** / +0.485 |
| **`w028` (`-1`)** | `greedy` / `indep_m7` / **`sheetlock_CTm7`** | 25.67 / 3.12 / **2.58** | 32.75 / 3.28 / **3.06** | +0.369 / +0.552 / **+0.861** | -0.174 / +0.713 / **+0.754** *(AUROC 0.913)* |
| **`w029` (`+1`)** | `greedy` / `indep_m7` / **`sheetlock_CTm7`** | 31.33 / 3.23 / **2.99** | 35.52 / **2.72** / 3.11 | +0.061 / +0.502 / **+0.851** | +0.133 / **+0.899** / **+0.899** *(AUROC 0.923)* |
| **4-wrap Mean** | `greedy` / `indep_m7` / `indep_CTm7` | — | — | — | `0.030` / **`0.675`** / `0.546` *(47–203k cross!)* |
| | **`sheetlock_nolag` / `sheetlock_lag`** | — | — | — | **`0.598` / `0.520` (`0` cross)** |

*Honest note*: Sharing the `v0.7.0` curvilinear frame lifted `indep_m7` hole correlation too (`0.410 → 0.675`), while `sheetlock` achieves much higher full-wrap correlation on `w028` (`+0.861` vs `+0.552`) and `w029` (`+0.851` vs `+0.502`) and lower geo MAE on `w027–w029` with **`0` crossings** (vs **`46,786` crossings**).

---

## Installation & Quickstart

```bash
git clone https://github.com/Lishishui/sheetlock.git
cd sheetlock
pip install -e ".[dev]"
pytest -v                                                             # 46/46 tests pass
python examples/villa_dropin_repair.py --out outputs/villa_demo --detect-tears --export-sv
sheetlock validate-tifxyz --require-uuid outputs/pherc0139_1024sl_streaming/w028_1024sl_sheetlock.tifxyz
```

## Known Limitations (Diminishing-Returns Frontier)

- **Fixed-`K` monotonic cylindrical parameterization**: Tracks `K` ordered wraps from seeds (no split/merge or S-fold overhang reparameterization). Pushing substantially beyond `~2.1 vx` MAE (`~20 µm`) requires end-to-end learned 3D wrap tracking or non-cylindrical S-fold coordinates.
- **Upstream Win64 `vc_render_tifxyz.exe` teardown hang**: Official prebuilt `VC3D-54e1f07-2026-12-25-win64`'s `vc_render_tifxyz.exe` renders `12/12` tiles and writes all 5 LZW TIFFs (and rejects `+30%` tampered scales under `--strict-scale`), then hangs during Windows exit teardown. `vc_tifxyz2obj.exe` exits cleanly with code `0` on `9/9` tested meshes; Linux C++ `vc_object_store` ingests `6/6` wraps with `problems=[]`.
- **Standalone package**: Includes turnkey [`examples/villa_dropin_repair.py`](examples/villa_dropin_repair.py), not yet merged as an upstream PR into `ScrollPrize/villa`.

## License

MIT — see [LICENSE](LICENSE).
