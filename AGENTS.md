# AGENTS.md — `sheetlock` Project Handoff

> Updated 2026-12-25 (`v0.6.0`). Targets Vesuvius Challenge 2026 Open Problem #2 (*"Meshes: adding connectivity"*).

## Current Status

- **Version**: `0.6.0` (MIT license, GitHub: `https://github.com/Lishishui/sheetlock`).
- **Environment**: `.venv` has **`torch==2.9.1+cu126`** (`NVIDIA GeForce RTX 4060 Laptop GPU`, CUDA FP16 verified), `pymaxflow==1.3.2`, `zarr==2.18.7`.
- **Tests**: `.venv\Scripts\pytest.exe -v` → **29/29 passed**.
- **Key `v0.6.0` results**:
  - `C²` surface-normal fairing (`surface_smooth_sigma=2.0`, default) lifts 4-wrap mean `ink_9um` hole `r` (`w026–w029`, `mo 4,6,8`) from `0.185 → 0.565` (nolag, **#1**) and `0.133 → 0.558` (lag, **#2**) vs `indep_CTm7` `0.480`, `indep_m7` `0.410`, `greedy_m7` `0.030`, while keeping `PHerc. 0211` Fidelity Gate at `CT r=0.9463`, `mo r=0.9261`.
  - `1,024`-slice streaming (`PHerc. 0139`, `1024×256×220`, `17.69%` real natural `m7<20` dropouts): `0` crossings (vs `265,380` greedy / `204,351` indep), **best natural-dropout jump rate `54.25%`**, Peak RSS `866.3 MiB` (`tile_ws`: `250.1–261.9 MiB`).
  - Official C++ `VC3D-54e1f07` `vc_tifxyz2obj.exe`: **`9/9` meshes `exit=0`** (incl. ALL 6 `1,024`-slice wraps `w025–w030`, `14,178` faces total).

## Key Files

| Path | Role |
| :--- | :--- |
| `src/sheetlock/solver.py` | 3D coarse-to-fine Li–Wu–Chen–Sonka min-cut (`auto` hybrid `PyMaxflow` BK + `scipy` Dinic), `infer_pair_d_max`, vectorized PAVA/Dykstra, `z_pin_slices`/`z_pin_weights_map`, `compute_sheet_validity_mask`, `solve_tiled_z_3d` (`confidence_seam_pins=True`, opt-in `shear_gate=False`) |
| `src/sheetlock/energy.py` | Spacing, CT ridge sheetness, `estimate_ct_surface_lag` / `align_ct_to_surface`, TLS detrending, `estimate_radial_shear` |
| `src/sheetlock/surface_volume.py` | Normal-offset 28-layer `uint8` surface-volume renderer with default **`C²` fairing (`surface_smooth_sigma=2.0`)** + Zarr v2 OME-Zarr writer |
| `src/sheetlock/ink_eval.py` | Exact `vc_reader` `robust_mad` + standalone `scrollprize/ink_9um` (`strict=True`) + `predict_ink_map_multioffset` |
| `examples/villa_dropin_repair.py` | Turnkey `ScrollPrize/villa` drop-in mesh repair & OME-Zarr export example |
| `benchmarks/run_streaming_1024.py` | Clean-subprocess `48`/`256`/`1024`/`1024_baselines` scaling + real natural `m7<20` dropout benchmark |
| `benchmarks/run_vc3d_and_tear_proof.py` | Official C++ `VC3D-54e1f07` 6-wrap + tear-mask proof + `fig8`–`fig9` |
| `tests/test_v060.py` | Unit tests for `estimate_radial_shear`, `z_pin_weights_map`, `solve_tiled_z_3d` shear gating, and `C²` fairing |

## Constraints & Hygiene

- Never commit `data_cache/`, `outputs/`, `_scratch/`, or `*.pth`/`*.whl`/`*.zip`/`*.exe`.
- Git push/tag on this host requires proxy flags: `git -c http.proxy=http://127.0.0.1:7897 -c https.proxy=http://127.0.0.1:7897 push ...`.
- Do NOT raise global `detrend_pad` above `12` or auto-decay `trend_anchor_weight` without verifying on high-dropout Tile 3 (`z=4736..4864`).
