# AGENTS.md — `sheetlock` Project Handoff

> Updated 2026-12-25 (`v0.5.0`). Targets Vesuvius Challenge 2026 Open Problem #2 (*"Meshes: adding connectivity"*).

## Current Status

- **Version**: `0.5.0` (MIT license, GitHub: `https://github.com/Lishishui/sheetlock`).
- **Environment**: `.venv` has **`torch==2.9.1+cu126`** (`NVIDIA GeForce RTX 4060 Laptop GPU`, CUDA verified, FP16 `batch=4` `ink_9um` fwd = `24.4 ms`), `pymaxflow==1.3.2`, `zarr==2.18.7`.
- **Tests**: `.venv\Scripts\pytest.exe -v` → **25/25 passed**.
- **Benchmarks**: 10 real S3 benchmarks in `benchmarks/results.json` (`PHerc0139 R1/R2`, hole-bridging w/ CT-lag A/B, two-sided bridge, `PHerc0211 crop1711` `8.55 vx`, `PHerc0332 L2`, 256-slice `PHerc0139`, RTX 4060 CUDA `ink_9um` single + multi-offset `ls ∈ {4,6,8}`, **1,024-slice constant-memory streaming `PHerc0139`**, and **official prebuilt C++ `VC3D-54e1f07` + tear-mask proof**).

## Key Files

| Path | Role |
| :--- | :--- |
| `src/sheetlock/solver.py` | 3D coarse-to-fine Li–Wu–Chen–Sonka min-cut (`auto` hybrid `PyMaxflow` BK + `scipy` Dinic), `infer_pair_d_max`, vectorized PAVA/Dykstra, `z_pin_slices`, `compute_sheet_validity_mask`, and **`solve_tiled_z_3d`** |
| `src/sheetlock/energy.py` | Spacing estimation, CT ridge sheetness, **`estimate_ct_surface_lag` / `align_ct_to_surface`** (blind zero-GT sub-voxel alignment), confidence-gated fusion, TLS structure-tensor detrending |
| `src/sheetlock/cylindrical.py` | Polar `(z, θ, r)` frame, `surface_to_tifxyz_grid`, and **`surface_to_tifxyz_grid_masked`** |
| `src/sheetlock/io_s3.py` | HTTPS Zarr v2 streaming reader, official affine umbilicus loader, `write_tifxyz`, `validate_tifxyz_vc_reader` |
| `src/sheetlock/surface_volume.py` | Normal-offset 28-layer `uint8` surface-volume renderer + Zarr v2 OME-Zarr writer |
| `src/sheetlock/ink_eval.py` | Exact `vc_reader` `robust_mad` + standalone `scrollprize/ink_9um` (`strict=True`) + **`predict_ink_map_multioffset`** |
| `src/sheetlock/cli.py` | CLI: `solve`, `repair` (`--tile-z`, `--overlap-z`, `--no-align-ct-lag`, `--detect-tears`, `--transform`, `--adaptive-void-dmax`, `--backend`, `--export-surface-volume`), `validate-tifxyz` |
| `benchmarks/run_real_scroll_benchmarks.py` | Benchmarks 1–8 (RTX 4060 CUDA FP16 + A/B + `fig1`–`fig7`) |
| `benchmarks/run_streaming_1024.py` | Clean-subprocess (no PyTorch) apples-to-apples scaling benchmark (`48`/`256`/`1024` slices) |
| `benchmarks/run_vc3d_and_tear_proof.py` | Official C++ `VC3D-54e1f07` (`vc_tifxyz2obj.exe`, `vc_render_tifxyz.exe --strict-scale`) + tear-mask proof + `fig8`–`fig9` |
| `tests/test_v050.py` | Unit tests for CT-lag alignment, `z_pin_slices`, `solve_tiled_z_3d`, tear `mask.tif`, and multi-offset `ink_eval` |

## Constraints & Hygiene

- Never commit `data_cache/`, `outputs/`, `_scratch/` (holds downloaded `torch` wheel and extracted `VC3D-54e1f07` binaries), or `*.pth` checkpoints.
- Git push/tag on this Windows host requires proxy flags when shell env vars are unset: `git -c http.proxy=http://127.0.0.1:7897 -c https.proxy=http://127.0.0.1:7897 push ...`.
- Always verify exported `tifxyz` directories with `sheetlock validate-tifxyz` and report all evaluated wraps (`w026`–`w029`) + `nolag`/`lag` honestly.
