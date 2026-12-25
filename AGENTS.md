# AGENTS.md — `sheetlock` Handoff Guide

> Updated 2026-12-25 (`v0.3.0`).

- **GitHub**: `https://github.com/Lishishui/sheetlock` (MIT, `v0.3.0`).
- **Purpose**: Vesuvius Challenge 2026 Open Problem #2 (*Meshes: adding connectivity*) — true 3D Li–Wu–Chen–Sonka coupled multi-sheet optimal-surface solver with guaranteed zero crossings, TLS CT-only detrending, and blind TLS-trend adherence prior (`trend_anchor_weight`).
- **Key `v0.3.0` changes**:
  - `src/sheetlock/io_s3.py`: added `transform_umbilicus_points` and `load_transformed_umbilicus` (`3×4` official S3 `transform.json`).
  - `src/sheetlock/solver.py` & `baselines.py`: added `trend_anchor_weight` (default `0.0`; benchmark uses `0.02` identically on both `sheetlock` and `independent_optimal`).
  - `benchmarks/run_real_scroll_benchmarks.py`: switched `PHerc. 0139` from `w025` centroid to official S3 affine umbilicus (100% blind across all scrolls).
  - `tests/test_v030.py`: added affine umbilicus & distractor-shift regression tests (**13/13** passing).
- **Commands**:
  - `.venv\Scripts\pytest.exe -v`
  - `$env:PYTHONUNBUFFERED="1"; .venv\Scripts\python.exe -u benchmarks\run_real_scroll_benchmarks.py`
