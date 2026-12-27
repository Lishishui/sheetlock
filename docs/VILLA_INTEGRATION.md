# Integrating `sheetlock` with `ScrollPrize/villa` & VC3D

`sheetlock` is a pure-Python solver (no C++ `vc_reader` build required) designed to drop directly into the `ScrollPrize/villa` / Volume Cartographer 3D (VC3D) ecosystem. See [`examples/villa_dropin_repair.py`](../examples/villa_dropin_repair.py) for a complete runnable script.

## 1. Coordinate & Transform Compatibility

- **Official umbilicus + affine registration**: Pass any published S3 umbilicus JSON and optional `3×4` registration matrix (`transform.json`) via `--umbilicus` and `--transform` (using `sheetlock.io_s3.load_transformed_umbilicus`).
- **Standard `tifxyz` export (`write_tifxyz` + `surface_to_tifxyz_grid` / `surface_to_tifxyz_grid_masked`)**: Matches `ScrollPrize/villa/vc_reader/src/cpp/tifxyz/tifxyz.cpp` (`float32` `deflate` coordinate TIFFs, `uint8` `mask.tif`, `"area"`, finite non-sentinel `bbox`, and exact measured `[scale_x, scale_y]` passing `checkScale()` within `≤ 2e-5` even with tears).
- **Self-audit CLI**:
  ```bash
  sheetlock validate-tifxyz outputs/pherc0139_1024sl_streaming/w028_1024sl_sheetlock.tifxyz
  ```

## 2. Verified Official Prebuilt C++ VC3D Binary (`54e1f07`, win64)

Tested directly against `ScrollPrize/villa` release **`VC3D-54e1f07-2026-12-25-win64.zip`** (`benchmarks/run_vc3d_and_tear_proof.py`):

### `vc_tifxyz2obj.exe` (`9/9` tested meshes `exit=0`, incl. ALL 6 `1,024`-slice wraps)

| Mesh | Exit Code | Vertices | Faces | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `outputs/pherc0139_r1_sheetlock/w028_sheetlock.tifxyz` | **`0`** | `72` | `92` | `0.103 s` |
| `outputs/pherc0139_256sl_sheetlock/w028_256sl_sheetlock.tifxyz` | **`0`** | `336` | `598` | `0.094 s` |
| `outputs/pherc0139_256sl_tear_masked/w028_tear_masked.tifxyz` | **`0`** | **`324`** | **`558`** | `0.093 s`, confirms C++ honors `mask.tif` |
| `outputs/pherc0139_1024sl_streaming/w025_1024sl_sheetlock.tifxyz` | **`0`** | `1,196` | `2,244` | `0.078 s` |
| `outputs/pherc0139_1024sl_streaming/w026_1024sl_sheetlock.tifxyz` | **`0`** | `1,196` | `2,244` | `0.096 s` |
| `outputs/pherc0139_1024sl_streaming/w027_1024sl_sheetlock.tifxyz` | **`0`** | `1,248` | `2,346` | `0.087 s` |
| `outputs/pherc0139_1024sl_streaming/w028_1024sl_sheetlock.tifxyz` | **`0`** | `1,248` | `2,346` | `0.078 s` |
| `outputs/pherc0139_1024sl_streaming/w029_1024sl_sheetlock.tifxyz` | **`0`** | `1,300` | `2,448` | `0.091 s` |
| `outputs/pherc0139_1024sl_streaming/w030_1024sl_sheetlock.tifxyz` | **`0`** | `1,352` | `2,550` | `0.093 s` |

### `vc_render_tifxyz.exe --strict-scale --pyramid 0`

- **Intact `w028_256sl_sheetlock.tifxyz`**: passes `--strict-scale`, renders **`12/12` tiles (100%)**, writes 5 LZW TIFFs (`00.tif`–`04.tif`, `278×493` `uint8`, center `02.tif` `mean=84.25`, `zero_frac=11.15%`).
- **Tear-masked `w028_tear_masked.tifxyz`**: passes `--strict-scale`, renders **`12/12` tiles (100%)**, writes 5 LZW TIFFs (`279×496`, center `02.tif` `mean=79.34`, `zero_frac=16.98%` with crisp cutout).
- **Tamper check (`+30%` column scale)**: `--strict-scale` refuses rendering and writes **`0` TIFFs**.
- **Upstream Win64 quirk**: On this Windows build, `vc_render_tifxyz.exe` hangs during process exit teardown *after* flushing output (even on early `--strict-scale` refusal); pass `--log-path` and enforce a timeout in headless scripts.
- **Compiled Linux C++ `vc_object_store` (`ScrollPrize/villa 54e1f07`)**: Verified in `v0.7.4` — all `6/6` `1,024`-slice streaming wraps plus freshly exported intact and tear-masked (`mask.tif`) `sheetlock` meshes ingest via `ObjectStore.ingest_geometry_source("surface", ...)` with **`problems=[]`**. Pass `--require-uuid` to `sheetlock validate-tifxyz` to enforce strict RFC-4122 UUIDs.

## 3. Constant-Memory Streaming & `C²`-Faired OME-Zarr v2 Surface Volumes

```bash
# Turnkey drop-in repair + tear mask + C2-faired 28-layer OME-Zarr v2 export
python examples/villa_dropin_repair.py --out outputs/villa_demo --detect-tears --export-sv

# Stream 1,024 slices in constant O(1) memory (tile_ws 278.9–287.7 MiB, Peak RSS 1,167.4 MiB in v0.7.3 re-run; 1,195.6 MiB v0.7.0)
sheetlock solve \
  --ct PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0 \
  --surf PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0 \
  --umbilicus PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json \
  --transform PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json \
  --z0 4400 --z1 5424 --theta0 1.14 --theta1 1.86 --ntheta 256 \
  --r0 550 --r1 770 -K 6 --tile-z 128 --overlap-z 16 \
  --trend-anchor-weight 0.02 --adaptive-void-dmax --surface-smooth-sigma 2.0 \
  --out outputs/pherc0139_1024sl
```

`--surface-smooth-sigma 2.0` (default since `v0.6.0`) applies gentle `C²` Gaussian fairing to `r_world` before computing surface normals, eliminating voxel-staircase normal ripples and raising 4-wrap mean `ink_9um` hole correlation from `0.200` → **`0.598`** (`sheetlock_nolag`) / `0.219` → **`0.520`** (`sheetlock_lag`) under the `v0.7.0+` curvilinear frame (full-wrap `w028` / `w029` `r = +0.861 / +0.851`, `0` crossings), while keeping `PHerc. 0211` Fidelity Gate at `CT r=0.9463`, `mo r=0.9261`. On `1,024`-slice real natural `m7 < 20` dropouts (`v0.7.5`, zero synthetic holes, `benchmarks/run_natural_dropout_ink_1024.py`), `sheetlock` (`0` crossings) lifts 6-wrap mean natural-dropout `ink_9um` Pearson `r` from `0.443` / `0.496` → **`0.687`** (full-wrap `r = 0.849`). Use `render_surface_volume_cyl_tiled` / `render_surface_volume_cyl_pair_tiled` for constant-memory tiled rendering of tall wraps.

## 4. What Is Not Yet Done

- Interactive GUI walkthrough inside `VC3D.exe`.
- Upstream PR directly into `ScrollPrize/villa`.
