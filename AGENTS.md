# AGENTS.md — `sheetlock` Project Handoff

> Updated 2026-12-27 (`v0.7.4`). Targets Vesuvius Challenge 2026 Open Problem #2 (*"Meshes: adding connectivity"*).

## Current Status

- **Version**: `0.7.4` (MIT license, GitHub: `https://github.com/Lishishui/sheetlock`).
- **Environment**: `.venv` has **`torch==2.9.1+cu126`** (`NVIDIA GeForce RTX 4060 Laptop GPU`, CUDA FP16 verified), `pymaxflow==1.3.2`, `zarr==2.18.7`.
- **Tests**: `.venv\Scripts\pytest.exe -v` → **41/41 passed**.
- **`v0.7.4` fixes & C++ `vc_object_store` verification**: Fixed stale `sheetlock.__version__` (`0.7.1 → 0.7.4`), added `uuid_rfc4122` / `warnings` + `--require-uuid` flag to `validate_tifxyz_vc_reader` and CLI (`_cmd_solve` enforces `require_rfc4122_uuid=True`), added `tests/test_v074.py`, and verified **`6/6` `1,024`-slice streaming wraps + intact & tear-masked `mask.tif` meshes** ingest cleanly into compiled official C++ `vc_object_store` (`ScrollPrize/villa 54e1f07`, `problems=[]`).
- **`v0.7.3` re-verification**: Verified all 6 headline ROIs produce bit-for-bit identical `(d_est, d_min, d_max)` under `v0.7.2`'s interior-peak `estimate_sheet_spacing`, and re-ran full end-to-end `PHerc0139` `1,024`-slice streaming (`MAE=2.116 vx`, `P95=6.958 vx`, `jump=5.61%`, `nat_drop MAE=4.431 vx`, `0` crossings, `Peak RSS=1,167.4 MiB`).
- **`v0.7.2` bugfix**: `estimate_sheet_spacing` in `src/sheetlock/energy.py` now selects interior strict local maxima (earliest prominent positive peak ≥ 70% of max peak) instead of raw `argmax` over `[min_lag, max_lag]`, fixing the decaying central-lobe trap (`PHerc0211` blind spacing `5.0 vx → 18.0 vx`).
- **`v0.7.1` compliance & bugfixes**: `write_tifxyz` emits RFC-4122 UUIDs (verified unmodified in official `ScrollPrize/villa/spiral-fitting/tifxyz.py::load_tifxyz` + `vc_tifxyz2obj.exe`); `solve_tiled_z_3d` supports `out_valid_mask_kzt` so `--tile-z > 0 --detect-tears` populates `mask.tif` in O(1) memory, eliminates redundant per-tile CT-lag recomputation, and propagates wrap identity in unseeded streaming without flat-pinning tilted Z-slices.
- **Key `v0.7.0` results (curvilinear characteristic-frame coupled min-cut, diminishing-returns frontier)**:
  - **`1,024`-slice streaming** (`PHerc. 0139`, `1024×256×220`, `9.59 mm`, `17.69%` real natural `m7<20` dropouts): **`2.12 vx (19.8 µm)`**, P95 **`6.96 vx`**, jump **`5.61%`**, **`0` crossings** — **beats `greedy_ridge` (`3.10 vx`, `265,380` cross) AND `independent_optimal` (`2.68 vx`, `209,953` cross)**! Real natural-dropout MAE **`4.43 vx`**, jump **`17.30%`** (vs `56.52%` / `58.63%`); Peak RSS **`1,195.6 MiB`** (`tile_ws`: `306.4–317.3 MiB`).
  - **`R1` (`48sl`)**: **`2.12 vx`**, jump **`2.44%`** (down from `13.95%`), `2.00 s`; **`R1` hole-bridging**: `3.10 vx` / HOLE **`3.62 vx`** (`3.35` m7-only); **`R1` 2-sided**: intact **`2.07 vx / 2.68%`**, hole **`2.33 vx / HOLE 3.46 vx`**.
  - **`256sl`**: **`2.22 vx`**, jump **`10.69%`**, `13.57 s`, `0` crossings.
  - **`PHerc. 0211`**: **`7.93 vx`** (`P95 20.52`), `0` crossings; **`PHerc. 0332` L2**: `gap_std=1.84 vx`, `0` crossings.
  - **`ink_9um` (`C² σ=2.0`, `mo 4,6,8`)**: `w028` / `w029` `sheetlock_CTm7` full `r` = **`+0.861` / `+0.851`**; 4-wrap mean hole `r` = `0.598` (`nolag`) / `0.520` (`lag`) with `0` crossings (vs `indep_m7` `0.675`, `46,786` crossings).
  - **Official C++ `VC3D-54e1f07` `vc_tifxyz2obj.exe`**: **`9/9` meshes `exit=0`** (`14,178` total faces across `w025–w030` `1,024sl`).

## Key Files

| Path | Role |
| :--- | :--- |
| `src/sheetlock/solver.py` | 3D coarse-to-fine Li–Wu–Chen–Sonka min-cut (`smooth_ref_kst` curvilinear residual smoothness, `guide_kzt` `cr=1` frame, `auto` hybrid BK+Dinic), `infer_pair_d_max`, vectorized PAVA/Dykstra, `z_pin_slices`/`z_pin_weights_map`, `compute_sheet_validity_mask`, `solve_tiled_z_3d` (`use_curvilinear_guide=True`) |
| `src/sheetlock/energy.py` | Spacing, CT ridge sheetness, `estimate_ct_surface_lag` / `align_ct_to_surface`, TLS detrending, `estimate_radial_shear`, `estimate_slope_field_3d`, `integrate_wrap_characteristics` (RK2 forward/backward + two-sided blend) |
| `src/sheetlock/surface_volume.py` | Normal-offset 28-layer `uint8` surface-volume renderer with default **`C²` fairing (`surface_smooth_sigma=2.0`)** + Zarr v2 OME-Zarr writer |
| `src/sheetlock/ink_eval.py` | Exact `vc_reader` `robust_mad` + standalone `scrollprize/ink_9um` (`strict=True`) + `predict_ink_map_multioffset` |
| `examples/villa_dropin_repair.py` | Turnkey `ScrollPrize/villa` drop-in mesh repair & OME-Zarr export example (curvilinear `v0.7.0`) |
| `benchmarks/run_streaming_1024.py` | Clean-subprocess `48`/`256`/`1024`/`1024_baselines` scaling + real natural `m7<20` dropout benchmark |
| `benchmarks/run_vc3d_and_tear_proof.py` | Official C++ `VC3D-54e1f07` 6-wrap + tear-mask proof + `fig8`–`fig9` |
| `tests/test_v070.py` | Unit tests for `estimate_slope_field_3d`, `integrate_wrap_characteristics`, curvilinear pinching-fold min-cut, and tiled streaming |

## Constraints & Hygiene

- Never commit `data_cache/`, `outputs/`, `_scratch/`, or `*.pth`/`*.whl`/`*.zip`/`*.exe`.
- Git push/tag on this host requires proxy flags: `git -c http.proxy=http://127.0.0.1:7897 -c https.proxy=http://127.0.0.1:7897 push ...`.
- Do NOT raise global `detrend_pad` above `12` or auto-decay `trend_anchor_weight` without verifying on high-dropout Tile 3 (`z=4736..4864`).
