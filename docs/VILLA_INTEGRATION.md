# Integrating `sheetlock` with `ScrollPrize/villa` & VC3D

`sheetlock` is a pure-Python solver (no C++ `vc_reader` build required) designed to drop directly into the `ScrollPrize/villa` / Volume Cartographer 3D (VC3D) ecosystem.

## 1. Coordinate & Transform Compatibility

- **Official umbilicus + affine registration**: Pass any published S3 umbilicus JSON and optional `3×4` registration matrix (`transform.json`) via `--umbilicus` and `--transform` (using `sheetlock.io_s3.load_transformed_umbilicus`).
- **Standard `tifxyz` export (`write_tifxyz` + `surface_to_tifxyz_grid`)**: Matches `ScrollPrize/villa/vc_reader/src/cpp/tifxyz/tifxyz.cpp`:
  - Files: `meta.json`, `x.tif`, `y.tif`, `z.tif` (`float32`, `deflate` compression supported natively by `libtiff` and `tifffile`), plus `mask.tif` (`uint8`, `255` valid / `0` invalid).
  - Metadata: `format: "tifxyz"`, `type: "seg"`, `uuid`, non-negative finite `area` (and `area_vx2`), finite non-sentinel `bbox`, and `scale: [scale_x, scale_y]` measured directly from the median column/row world spacing on the output grid so `vc_reader`'s `checkScale()` passes within `< 2%`.
  - Missing vertices are marked `-1.0` in coordinate TIFFs and `0` in `mask.tif`.
- **Self-audit CLI**:
  ```bash
  sheetlock validate-tifxyz outputs/pherc0139_r1_sheetlock/w025_sheetlock.tifxyz
  ```
  Exits `0` with a JSON audit report only when all `vc_reader` C++ schema checks pass (`shape`, `dtype`, `mask.tif`, positive finite `scale`, `checkScale` deviation, non-sentinel `bbox`, non-negative `area`).

## 2. OME-Zarr v2 Surface-Volume Export (`surface_volume.py`)

Passing `--export-surface-volume` to `sheetlock solve` or `sheetlock repair` renders a 28-layer normal-offset `uint8` surface volume in `(D, H, W)` (`ZYX`) order and writes a standard Zarr v2 OME-Zarr directory (`0/.zarray`, `.zgroup`, `.zattrs` with `multiscales`, `num_slices`, `slice_step`, and isotropic micrometer `scale`).

This output is directly readable by:
- **VC3D** surface-volume viewer;
- **`vesuvius.ink_detection.inference.infer`** (flat surface-volume inference pipeline);
- **`sheetlock.ink_eval`** (standalone `scrollprize/ink_9um` evaluator matching `robust_mad` from `vc_reader/src/cpp/transforms/cpu/normalization.hpp`).

Example drop-in workflow:

```bash
# 1. Solve 6 non-crossing wraps directly from public S3 Zarr v2 volumes
sheetlock solve \
  --ct PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0 \
  --surf PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0 \
  --umbilicus PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json \
  --transform PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json \
  --z0 5050 --z1 5306 --theta0 1.14 --theta1 1.86 --ntheta 256 \
  --r0 590 --r1 770 -K 6 --trend-anchor-weight 0.02 --adaptive-void-dmax \
  --export-surface-volume --out outputs/pherc0139_256sl

# 2. Verify strict vc_reader contract compliance
sheetlock validate-tifxyz outputs/pherc0139_256sl/sheet_03.tifxyz

# 3. Feed the exported OME-Zarr surface volume into official villa ink detection
uv run python -m vesuvius.ink_detection.inference.infer \
  outputs/pherc0139_256sl/sheet_03_sv.zarr \
  /path/to/ink_9um/hybrid_3d2d-seed43/step-020000.pth \
  outputs/pherc0139_256sl/sheet_03_ink.tif
```

## 3. Standalone `ink_9um` Verification & Limitations

- `sheetlock.ink_eval` implements `Local3DStem2DUNet` (`BasicBlockD` ResNet-D encoder + `ConvBlock` decoder + 3D depth-fusion stem) matching `scrollprize/ink_9um` (`hybrid_3d2d-seed43/step-020000.pth`, MIT license) with `strict=True` (508 tensors, zero missing/unexpected keys).
- On official S3 `PHerc. 0211` `crop1711-lines123-v9`, our `ink_eval` reproduces the official S3 published `ink9um-hybrid3d2d-s43-20k-tile128-stride64.tif` at **`layer_start=6`** (`[6:23]`), `robust_mad` per-patch normalization, and Hann blending.
- **What is not yet tested**: Direct GUI opening inside a compiled C++ VC3D desktop binary (no C++/Qt VC3D build on this Windows environment) and merging as a direct PR into `ScrollPrize/villa`.
