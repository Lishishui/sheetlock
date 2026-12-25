# AGENTS.md — `sheetlock`

> Updated 2026-12-25 (`v0.2.0`). Handoff guide for humans and AI agents working in `f:\ai\test\sheetlock`.

## What This Project Does
`sheetlock` is an open-source (MIT) coupled multi-sheet optimal-surface unwrapper and merger/hole repair solver for Herculaneum papyrus scrolls (Vesuvius Challenge 2026 Open Problem #2: *"Meshes: adding connectivity"*).

It combines:
1. **Unbiased TLS polar structure-tensor detrending** (`estimate_macro_trend`, `detrend_volume` in `src/sheetlock/energy.py`) to remove macroscopic elliptical scroll curvature without isotropic-noise regression dilution (immune to `m7` dropouts; `corr = 0.951–0.998` on `PHerc. 0139`).
2. **Confidence-gated CT + surface-prediction fusion** (`build_sheet_energy` in `src/sheetlock/energy.py`) preserving sharp `m7` peaks while filling dropouts with radial ridge sheetness.
3. **True 3D coarse-to-fine coupled Li–Wu–Chen–Sonka $s$-$t$ min-cut** (`src/sheetlock/solver.py`) using `scipy.sparse.csgraph.maximum_flow`: automatic radial min-pooling (`cr`) in Stage 1a, overlapping 3D `z`-slabs (`slab_z=4`, `overlap=1`) in Stage 1b, optional `extra_seeds` two-sided bridging, and Lipschitz-safe box-constrained shifted-PAVA sub-voxel refinement in Stage 2 (`±1.5 vx` trust region).
4. **Direct HTTPS S3 Zarr v2 streaming + VC3D `tifxyz` I/O** (`src/sheetlock/io_s3.py`), supporting uncompressed and Blosc-zstd chunks without requiring C++ `vc_reader` compilation.

## Directory Map
| Path | Purpose |
| :--- | :--- |
| `src/sheetlock/` | Core library & CLI (`sheetlock solve`, `sheetlock repair`) |
| `tests/` | Unit tests (`pytest -v`): PAVA + box bounds, brute-force min-cut equivalence, synthetic merger/dropout, trend sign & sloped scroll, `tifxyz`, cylindrical round-trip |
| `benchmarks/run_real_scroll_benchmarks.py` | End-to-end real-scroll evaluation on `PHerc0139`, `PHerc0211`, `PHerc0332` |
| `benchmarks/results.json` | Verified quantitative metrics from the benchmark suite |
| `docs/figures/` | Side-by-side real-data figures (`fig1`–`fig4`) |
| `data_cache/` | Gitignored local S3 chunk & mesh cache |
| `outputs/` | Gitignored exported VC3D `tifxyz` meshes |
| `_scratch/` | Gitignored scratch directory |

## Environment & Commands
```powershell
# Run unit tests
.venv\Scripts\pytest.exe -v

# Re-run full real-scroll benchmark suite (uses cached S3 chunks in data_cache/)
$env:PYTHONUNBUFFERED='1'; .venv\Scripts\python.exe -u benchmarks\run_real_scroll_benchmarks.py

# CLI example
.venv\Scripts\sheetlock.exe --help
```

## Key Technical Notes & Known Limitations
- **Git identity** is configured repo-local (`Lishishui` / `188437942+Lishishui@users.noreply.github.com`).
- **Stage 1b z-coherence**: narrow-band full-resolution min-cut runs per `z`-slice tied weakly to the coarse 3D surface; rare 1–2 vx horizontal slice streaks can appear on noisy scans (e.g., `PHerc0211`). Adding inter-slice arcs in Stage 1b is the top next improvement.
- **Cylindrical assumption**: assumes sheets are star-shaped around the umbilicus across the solved arc; severely folded regions would require a local curvilinear coordinate frame.
- **CT trend amplitude**: `estimate_macro_trend` tracks curvature direction accurately (`corr = 0.95–0.997`) but underestimates peak slope magnitude on steep compressed arcs due to smoothing attenuation.
