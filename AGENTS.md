# AGENTS.md — `sheetlock` Project Handoff

> Updated 2026-12-25 (`v0.4.0`). Targets Vesuvius Challenge 2026 Open Problem #2 (*"Meshes: adding connectivity"*).

## Current Status

- **Version**: `0.4.0` (MIT license, GitHub: `https://github.com/Lishishui/sheetlock`).
- **Tests**: `.venv\Scripts\pytest.exe -v` → **19/19 passed**.
- **Benchmarks**: 8 real S3 benchmarks in `benchmarks/results.json` (`PHerc0139 R1/R2`, hole-bridging, two-sided bridge, `PHerc0211 crop1711` fixed `8.55 vx`, `PHerc0332 L2`, **256-slice `PHerc0139`**, and **official `scrollprize/ink_9um` fidelity gate + recovery**).

## Key Files

| Path | Role |
| :--- | :--- |
| `src/sheetlock/solver.py` | 3D coarse-to-fine Li–Wu–Chen–Sonka min-cut (`auto` hybrid `PyMaxflow` BK + `scipy` Dinic), per-pair adaptive bounds (`infer_pair_d_max`), vectorized active-set PAVA/Dykstra refinement (`11.8×` speedup vs `v0.3.0`) |
| `src/sheetlock/energy.py` | Radial autocorrelation spacing, CT radial ridge sheetness, confidence-gated fusion, CT-only TLS structure-tensor detrending |
| `src/sheetlock/cylindrical.py` | Polar `(z, θ, r)` frame & exact-spacing `surface_to_tifxyz_grid` |
| `src/sheetlock/io_s3.py` | HTTPS Zarr v2 streaming reader, official affine umbilicus loader, `write_tifxyz` (`deflate`, `mask.tif`, `"area"`), `validate_tifxyz_vc_reader` |
| `src/sheetlock/surface_volume.py` | Normal-offset 28-layer `uint8` surface-volume renderer + Zarr v2 OME-Zarr writer |
| `src/sheetlock/ink_eval.py` | Exact `vc_reader` `robust_mad` normalization + standalone `scrollprize/ink_9um` (`Local3DStem2DUNet`, `strict=True`) inference & metrics |
| `src/sheetlock/cli.py` | CLI: `solve`, `repair` (with `--transform`, `--adaptive-void-dmax`, `--backend`, `--export-surface-volume`), and `validate-tifxyz` |
| `benchmarks/run_real_scroll_benchmarks.py` | Reproducible 8-benchmark suite + `fig1`–`fig7` generator |
| `docs/VILLA_INTEGRATION.md` | Drop-in `ScrollPrize/villa` / VC3D / OME-Zarr v2 integration guide |
| `tests/test_v040.py` | Unit tests for per-pair `d_max`, BK=scipy exact equivalence, `vc_reader` contract, surface-volume OME-Zarr, and `robust_mad` |

## Constraints & Hygiene

- Never commit `data_cache/`, `outputs/`, `_scratch/`, or `*.pth` checkpoints (all covered by `.gitignore`).
- Always verify exported `tifxyz` directories with `sheetlock validate-tifxyz`.
- When reporting `ink_9um` metrics, include all evaluated wraps (`w026`–`w029`) and the `indep_CTm7` baseline honestly.
