# Integrating `sheetlock` with `ScrollPrize/villa` & VC3D

`sheetlock` is a pure-Python solver (no C++ `vc_reader` build required) designed to drop directly into the `ScrollPrize/villa` / Volume Cartographer 3D (VC3D) ecosystem.

## 1. Coordinate & Transform Compatibility

- **Official umbilicus + affine registration**: Pass any published S3 umbilicus JSON and optional `3×4` registration matrix (`transform.json`) via `--umbilicus` and `--transform` (using `sheetlock.io_s3.load_transformed_umbilicus`).
- **Standard `tifxyz` export (`write_tifxyz` + `surface_to_tifxyz_grid` / `surface_to_tifxyz_grid_masked`)**: Matches `ScrollPrize/villa/vc_reader/src/cpp/tifxyz/tifxyz.cpp`:
  - Files: `meta.json`, `x.tif`, `y.tif`, `z.tif` (`float32`, `deflate` compression supported natively by `libtiff` and `tifffile`), plus `mask.tif` (`uint8`, `255` valid / `0` invalid).
  - Metadata: `format: "tifxyz"`, `type: "seg"`, `uuid`, non-negative finite `area` (and `area_vx2`), finite non-sentinel `bbox`, and `scale: [scale_x, scale_y]` measured directly from the median column/row world spacing on valid adjacent pairs so `vc_reader`'s `checkScale()` passes within `< 0.01%` even across physical tears (`--detect-tears`).
  - Missing/torn vertices are marked `-1.0` in coordinate TIFFs and `0` in `mask.tif`.
- **Self-audit CLI**:
  ```bash
  sheetlock validate-tifxyz outputs/pherc0139_1024sl_streaming/w028_1024sl_sheetlock.tifxyz
  ```
  Exits `0` with a JSON audit report only when all `vc_reader` C++ schema checks pass.

## 2. Verified Official Prebuilt C++ VC3D Binary (`54e1f07`, win64)

Tested directly against the prebuilt `ScrollPrize/villa` release **`VC3D-54e1f07-2026-12-25-win64.zip`** (`benchmarks/run_vc3d_and_tear_proof.py`):

### `vc_tifxyz2obj.exe` (all `exit=0`)

| Mesh | Exit Code | Vertices | Faces | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `outputs/pherc0139_r1_sheetlock/w028_sheetlock.tifxyz` | **`0`** | `72` | `92` | `0.093 s`, reads `meta.json` scale |
| `outputs/pherc0139_256sl_sheetlock/w028_256sl_sheetlock.tifxyz` | **`0`** | `336` | `598` | `0.078 s`, reads `meta.json` scale |
| `outputs/pherc0139_1024sl_streaming/w028_1024sl_sheetlock.tifxyz` | **`0`** | `1,248` | `2,346` | `0.077 s`, `9.59 mm` streaming mesh |
| `outputs/pherc0139_256sl_tear_masked/w028_tear_masked.tifxyz` | **`0`** | **`324`** | **`558`** | `0.076 s`, confirms C++ honors `mask.tif` tear cutout |

### `vc_render_tifxyz.exe --strict-scale --pyramid 0`

```powershell
vc_render_tifxyz.exe `
  -v _scratch/vc3d_test/pherc0139_256sl_local.zarr `
  --scale 1.0 -g 0 `
  -s outputs/pherc0139_256sl_sheetlock/w028_256sl_sheetlock.tifxyz `
  -n 5 --slice-step 1.0 `
  --affine _scratch/vc3d_test/world_to_local_box.json `
  --voxel-size 9.362 --voxel-unit micrometer `
  --strict-scale --pyramid 0 `
  --tif-output _scratch/vc3d_test/w028_256sl_render_v050
```

- **Intact `w028_256sl_sheetlock.tifxyz`**: passes `--strict-scale`, renders **`12/12` tiles (100%)**, writes all 5 LZW TIFFs (`00.tif`–`04.tif`, `280×494` `uint8`, center `02.tif` `mean=87.08`, `std=46.65`, `zero_frac=11.09%`).
- **Tear-masked `w028_tear_masked.tifxyz`**: passes `--strict-scale`, renders **`12/12` tiles (100%)**, writes all 5 LZW TIFFs (`280×496`, center `02.tif` `mean=81.97`, `zero_frac=17.01%` with crisp black cutout over the masked tear).
- **Tamper check (`+30%` column scale)**: `--strict-scale` prints *"surface scale ... (+30%) ... Not rendering"* and writes **`0` TIFFs**.
- **Upstream Win64 quirk**: On this Windows build, `vc_render_tifxyz.exe` hangs during process exit teardown *after* flushing output (even on early `--strict-scale` refusal), so headless runs pass `--log-path` and enforce a timeout.

## 3. Constant-Memory Streaming & OME-Zarr v2 Surface-Volume Export

```bash
# Stream 1,024 slices in constant O(1) memory (~228-251 MiB per tile, Peak RSS 853 MiB)
sheetlock solve \
  --ct PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0 \
  --surf PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0 \
  --umbilicus PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json \
  --transform PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json \
  --z0 4400 --z1 5424 --theta0 1.14 --theta1 1.86 --ntheta 256 \
  --r0 550 --r1 770 -K 6 --tile-z 128 --overlap-z 16 \
  --trend-anchor-weight 0.02 --adaptive-void-dmax \
  --out outputs/pherc0139_1024sl
```

Passing `--export-surface-volume` writes a standard Zarr v2 28-layer normal-offset `uint8` surface volume directly readable by VC3D, `vesuvius.ink_detection.inference.infer`, and `sheetlock.ink_eval` (CUDA FP16 supported, single-window `ls=6` and multi-offset ensemble `ls ∈ {4, 6, 8}`).

## 4. What Is Not Yet Done

- Interactive GUI walkthrough inside `VC3D.exe` (headless CLI binaries `vc_tifxyz2obj.exe` and `vc_render_tifxyz.exe` were tested directly).
- Submitting a direct PR upstream into `ScrollPrize/villa`.
