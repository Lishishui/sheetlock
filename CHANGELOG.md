# Changelog

All notable changes and verified benchmark milestones for `sheetlock` are documented here.

---

## v0.7.6 (`PHerc. 0211 W6` Unsegmented Adjacent-Wrap Case Study & Verification Bundle)

- **Standalone reproducible `W6` falsification suite** (`benchmarks/run_pherc0211_w6_verify.py`, `benchmarks/results_pherc0211_w6_verify.json`, `docs/figures/fig11_pherc0211_w6_crosstalk_ablation.png`, `docs/figures/fig12_pherc0211_w6_extended_fov.png`):
  - Extended pre-fracture RFC-4122 mesh committed at `docs/candidates/PHerc0211_W6_extended.tifxyz` (`z=[8448, 9120)`, `uuid=041c7d06-6a8c-46e0-9248-1955e0c22511`, `0` crossings, `W5/crop1711 P1` overlap `MAE=2.591 vx`).
  - Independent two-seed agreement (`ink_9um seed43/20k` vs `seed42/50k`): `r=+0.636` full / `+0.611` pre-fracture (`Dice 0.623`, `AUROC 0.841`), hotspot `m7=254.4/255`, depth peak `+2.5 vx`, `W7` crosstalk `M1 +0.216 / M2 -0.109` (`-0.001` inside hotspot), `gap_67` median `19.6 vx` (`p10=16.3 vx`), `σ=0.0` unfaired `M1↔M2 r=+0.514` (`vs base M1 +0.789 / M2 +0.877`), cubic `σ=2.0, order=3` `r=+0.993 / +0.986`.
  - Release attaches standalone `PHerc0211_W6_extended_tifxyz.zip` and full `PHerc0211_W6_review_bundle.zip` for community `reader-v4` / `argus-v3` inspection.
- **Tests**: **46/46 passed** (including `tests/test_v076.py`; relaxed `test_v075.py` version check to `>= (0, 7, 5)`).

---

## v0.7.5 (Real Natural `m7<20` Dropout Ink-Recovery Proof, Tiled `C²` Renderer & GPU `robust_mad`)

- **Real natural `m7 < 20` dropout `ink_9um` benchmark (zero synthetic holes)** (`benchmarks/run_natural_dropout_ink_1024.py`, `benchmarks/results_natural_dropout_ink_1024.json`, `docs/figures/fig10_pherc0139_natural_dropout_ink_1024.png`):
  - Full `1,024`-slice (`9.59 mm`) `PHerc. 0139 w025–w030` evaluation across `17.69%` real natural `m7 < 20` dropouts under identical `C² σ=2.0` and `scrollprize/ink_9um mo(4,6,8)`.
  - 6-wrap mean natural-dropout Pearson `r`: `greedy_ridge` `0.4428` (`265,380` cross) / `independent_optimal` `0.4964` (`209,953` cross) → **`sheetlock` `0.6871` (`0` cross)**; Dice `0.3830 / 0.4665 → 0.5945`; AUROC `0.7689 / 0.7703 → 0.8679`.
  - Full-wrap 6-wrap mean: `r = 0.6993 / 0.7774 → 0.8486`, Dice `0.6230 / 0.6886 → 0.7471`, AUROC `0.8804 / 0.8995 → 0.9375`.
  - Standout wraps: `w027` (`43.4%` dropout) **`+0.787`** vs `+0.580` / `+0.223`; `w029` **`+0.895`** vs `+0.226` / `+0.300`; `w030` **`+0.720`** vs `+0.428` / `+0.531`.
- **Promoted tiled `C²` surface-volume renderers** (`src/sheetlock/surface_volume.py`): added `render_surface_volume_cyl_tiled` (bit-exact match to monolithic `render_surface_volume_cyl`) and `render_surface_volume_cyl_pair_tiled` (shares one CT chunk-read pass for both `normal_sign = ±1.0`).
- **Promoted GPU-vectorized `robust_mad` normalization** (`src/sheetlock/ink_eval.py`): added `_robust_mad_normalize_batch_torch` (using `torch.quantile(..., 0.5)` matching `np.median` on even/odd patch counts within `< 1e-4` on continuous floats, exact on `uint8`) and `gpu_norm=True` fast path in `predict_ink_map` / `predict_ink_map_multioffset` (`~3.7×` faster on RTX 4060).
- Unit tests: **44/44 passed** (including `tests/test_v075.py`).

---

## v0.7.4 (C++ `vc_object_store` Ingest Verification, UUID Validator & Version Sync)

- **Compiled C++ `vc_object_store` (`ScrollPrize/villa 54e1f07`) verification**: Confirmed **all `6/6` `1,024`-slice streaming wraps** plus freshly exported intact and tear-masked (`mask.tif`) `sheetlock` meshes ingest cleanly via `ObjectStore.ingest_geometry_source("surface", ...)` with **`problems=[]`** (while pre-`v0.7.1` 16-hex legacy UUIDs are rejected by C++ as `invalid UUID`).
- **RFC-4122 UUID validation** (`src/sheetlock/io_s3.py`, `src/sheetlock/cli.py`): `validate_tifxyz_vc_reader(..., require_rfc4122_uuid=False)` now reports `uuid_rfc4122` and `warnings` (preserving compatibility with legacy S3 meshes by default, while failing cleanly when `--require-uuid` is passed on CLI or during `_cmd_solve` self-audits).
- **Synced package version**: Fixed stale `sheetlock.__version__` (`0.7.1` → `0.7.4`, matching `pyproject.toml`), reconciled README RSS note (`1,195.6 MiB` `v0.7.0` vs `1,167.4 MiB` `v0.7.3` re-run), and added regression tests in `tests/test_v074.py`.
- Unit tests: **41/41 passed**.

---

## v0.7.3 (Post-Fix Headline Benchmark Re-Verification)

- **Re-verified all headline benchmarks under `v0.7.2` autocorrelation peak selection** (`src/sheetlock/energy.py`):
  - All 6 benchmark ROI spacing outputs (`PHerc0139 R1`, `R2`, `256sl`, `1,024sl` probe, `PHerc0211 crop1711`, `PHerc0332 L2`) are **bit-for-bit identical** before vs after `v0.7.2`.
  - Full end-to-end **`PHerc0139` `1,024`-slice streaming re-run** confirms exact reproduction: **`MAE = 2.116 vx (19.81 µm)`**, `P95 = 6.958 vx`, jump `5.61%`, `natural_dropout MAE = 4.431 vx` / jump `17.30%`, `median seam = 0.138 vx` / `max = 6.503 vx`, **`0` crossings**, `Peak RSS = 1,167.4 MiB` (`tile_ws = 278.9–287.7 MiB`), `vc_reader_audit all_valid = true`.
- Unit tests: **38/38 passed**.

---

## v0.7.2 (Autocorrelation Spacing Fix)

- **Fixed `estimate_sheet_spacing` left-boundary bug** (`src/sheetlock/energy.py`): replaced raw `argmax(mean_ac[min_lag:max_lag+1])` with interior strict local-maximum selection (preferring the earliest prominent positive peak ≥ 70% of the strongest peak so fundamental spacing `d` is picked over `2d` harmonics). Eliminates grabbing the decaying central autocorrelation lobe on broad sheets (e.g., `PHerc0211` blind spacing corrected from **`5.0 vx` → `18.0 vx`**).
- Unit tests: **38/38 passed** (including `tests/test_v072.py`).

---

## v0.7.1 (Official Compliance & Streaming Bugfixes)

- **RFC-4122 UUIDs in `write_tifxyz`** (`io_s3.py`): emits standard 36-char UUIDs matching official `ScrollPrize/villa/spiral-fitting/tifxyz.py` and `vc::objects::util::isUuid()` (`6/6` drop-in meshes load unmodified into official `villa/spiral-fitting/tifxyz.py::load_tifxyz` and pass `vc_tifxyz2obj.exe`).
- **Streaming `--detect-tears` & unseeded wrap tracking** (`solver.py`, `cli.py`): `solve_tiled_z_3d(..., out_valid_mask_kzt=...)` now computes physical tear masks per tile so `sheetlock solve --tile-z > 0 --detect-tears` writes real `mask.tif` tear masks in O(1) memory; unseeded streaming (`seed_r_kz=None`) anchors each tile's curvilinear guide to the previous tile's boundary without pinning future tilted Z-slices flat.
- **No redundant CT-lag pass** (`energy.py`, `solver.py`): `build_sheet_energy(..., return_lag=True)` returns the blind sub-voxel CT-to-surface lag directly, eliminating duplicate `compute_ct_sheetness` + Gaussian smoothing per streaming tile.
- Unit tests: **36/36 passed** (including `tests/test_v071.py`).

---

## v0.7.0 (Fused 3D TLS Curvilinear Characteristic-Frame Coupled Min-Cut)

| Upgrade | Measured Real-Scroll Impact (`v0.6.0` → `v0.7.0`) |
| :--- | :--- |
| **`PHerc. 0139` 1,024-Slice Streaming (`1024×256×220`, `9.59 mm`, `17.69%` real natural `m7 < 20` dropouts)** | MAE **`5.75 → 2.12 vx` (`-63.2%`)**; P95 **`18.61 → 6.96 vx` (`-62.6%`)**; jump **`25.36% → 5.61%` (`-77.9%`)**; nat-drop MAE **`9.25 → 4.43 vx` (`-52.1%`)**; nat-drop jump **`54.25% → 17.30%` (`-68.1%`)**; median seam **`0.210 → 0.138 vx`**, max seam **`10.586 → 6.503 vx`**, **`0` crossings** (first time beating `greedy_ridge` `3.10 vx`!). |
| **`PHerc. 0139 R1` (`48sl`, compressed)** | MAE **`2.97 → 2.12 vx` (`-28.6%`)**; P95 **`9.29 → 5.34 vx`**; jump **`13.95% → 2.44%` (`-82.5%`)**; runtime **`4.02 s → 2.00 s` (`20.1×` faster than `v0.3.0`!)**. |
| **`PHerc. 0139 R1` Hole-Bridging (`64×28` masked)** | 1-sided HOLE MAE **`8.46 → 3.62 vx`** (`3.35 vx` m7-only, `-57.2%`); 2-sided intact **`3.04 → 2.07 vx` (`2.68%` jump)**; 2-sided hole **`4.93 → 2.33 vx` (HOLE `9.82 → 3.46 vx`, `-64.8%`)**. |
| **`PHerc. 0139` 256-Slice (`256×256×180`)** | MAE **`3.44 → 2.22 vx` (`-35.5%`)**, P95 **`11.55 → 8.08 vx`**, jump **`18.69% → 10.69%`**, runtime **`18.26 s → 13.57 s`**, **`0` crossings** (beats `greedy` `3.08 vx` & `indep` `2.45 vx`). |
| **`PHerc. 0211 crop1711` & `PHerc. 0332 L2`** | `PHerc. 0211` MAE **`8.55 → 7.93 vx`** (`P95 21.80 → 20.52`, `0` crossings); `PHerc. 0332` `gap_std` **`2.25 → 1.84 vx`** (`0` crossings). |
| **CLI & Drop-in Integration** | Curvilinear characteristic frame enabled by default in `solve`, `repair`, `solve_tiled_z_3d`, and [`examples/villa_dropin_repair.py`](examples/villa_dropin_repair.py) (`--no-curvilinear` falls back to 1D TLS trend). |
