"""Drop-in ScrollPrize/villa example: repair neighboring tifxyz meshes & export OME-Zarr surface volumes.

Demonstrates how a VC3D / ScrollPrize/villa user can:
  1. Load public (or local) Zarr v2 CT + m7 surface prediction volumes and an official umbilicus/transform.
  2. Jointly repair neighboring `.tifxyz` segments with guaranteed zero crossings (`sheetlock.solver`).
  3. Export strict `vc_reader`-compatible `.tifxyz` meshes (with optional `--detect-tears` `mask.tif`).
  4. Validate every exported mesh via `validate_tifxyz_vc_reader` (mirrors `vc_reader/src/cpp/tifxyz/tifxyz.cpp`).
  5. Export C²-faired 28-layer OME-Zarr v2 surface volumes ready for `vesuvius.ink_detection.inference.infer`.

Example usage (PHerc. 0139 compressed wraps w025..w030):
  python examples/villa_dropin_repair.py \
    --out outputs/villa_dropin_demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sheetlock.cylindrical import CylindricalFrame
from sheetlock.energy import (
    build_sheet_energy,
    estimate_sheet_spacing,
    estimate_slope_field_3d,
    integrate_wrap_characteristics,
)
from sheetlock.io_s3 import (
    S3ZarrVolume,
    download_tifxyz,
    load_transformed_umbilicus,
    read_tifxyz,
    validate_tifxyz_vc_reader,
    write_tifxyz,
)
from sheetlock.solver import compute_sheet_validity_mask, infer_pair_d_max, solve_multilayer_3d
from sheetlock.surface_volume import render_surface_volume_cyl, write_surface_volume_ome_zarr


def main() -> None:
    ap = argparse.ArgumentParser(description="Drop-in ScrollPrize/villa mesh repair & OME-Zarr export demo.")
    ap.add_argument("--ct", default="PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0")
    ap.add_argument("--surf", default="PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0")
    ap.add_argument("--umbilicus", default="PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json")
    ap.add_argument("--transform", default="PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json")
    ap.add_argument("--z0", type=int, default=5200)
    ap.add_argument("--z1", type=int, default=5248)
    ap.add_argument("--theta0", type=float, default=1.14)
    ap.add_argument("--theta1", type=float, default=1.86)
    ap.add_argument("--r0", type=float, default=590.0)
    ap.add_argument("--r1", type=float, default=770.0)
    ap.add_argument("--ntheta", type=int, default=256)
    ap.add_argument("--grid-step", type=float, default=20.0)
    ap.add_argument("--surface-smooth-sigma", type=float, default=2.0)
    ap.add_argument("--detect-tears", action="store_true")
    ap.add_argument("--export-sv", action="store_true", help="Also write 28-layer C2-faired OME-Zarr surface volumes.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    s3_segs = [
        "PHerc0139/segments/20250108000000-w025_2025010863/mesh/20250108000000-on-20250728140407-9.362um.tifxyz",
        "PHerc0139/segments/20250108000001-w026_2025010854/mesh/20250108000001-on-20250728140407-9.362um.tifxyz",
        "PHerc0139/segments/20250108000002-w027_2025010845/mesh/20250108000002-on-20250728140407-9.362um.tifxyz",
        "PHerc0139/segments/20250108000003-w028_2025010836/mesh/20250108000003-on-20250728140407-9.362um.tifxyz",
        "PHerc0139/segments/20250108000004-w029_2025010827/mesh/20250108000004-on-20250728140407-9.362um.tifxyz",
        "PHerc0139/segments/20250108000005-w030_2025010818/mesh/20250108000005-on-20250728140407-9.362um.tifxyz",
    ]
    meshes = [read_tifxyz(download_tifxyz(k)) for k in s3_segs]
    umb = load_transformed_umbilicus(args.umbilicus, args.transform)
    ct_vol = S3ZarrVolume(args.ct)
    surf_vol = S3ZarrVolume(args.surf)

    frame = CylindricalFrame(
        umb.center_xy,
        np.arange(args.z0, args.z1, dtype=np.float64),
        np.linspace(args.theta0, args.theta1, args.ntheta, dtype=np.float64),
        np.arange(args.r0, args.r1, 1.0, dtype=np.float64),
    )
    bz0, bz1, by0, by1, bx0, bx1 = frame.bounding_box_zyx(pad=8)
    ct_box = ct_vol.read_box(bz0, bz1, by0, by1, bx0, bx1)
    ct_cyl = frame.resample_volume(ct_box, (bz0, by0, bx0), order=1)
    m7_cyl = frame.resample_volume(surf_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)

    anchors = np.stack([frame.project_tifxyz_to_r_index(m) for m in meshes], axis=0)
    seed_r = np.nanmedian(anchors[:, :, :1], axis=2)
    _, d_min, d_max_base = estimate_sheet_spacing(ct_cyl, m7_cyl, r_min_lag=5, r_max_lag=28)
    d_max = infer_pair_d_max(seed_r, base_d_max=d_max_base)

    energy = build_sheet_energy(ct_cyl, m7_cyl, w_surf=1.0, w_ct=0.35, align_ct_lag=True)
    slope_3d = estimate_slope_field_3d(ct_cyl, energy_ztr=energy)
    guide_kzt = integrate_wrap_characteristics(slope_3d, seed_r, d_min=d_min, d_max=d_max, seed_t=0)
    r_rep = solve_multilayer_3d(
        energy,
        K=len(meshes),
        d_min=d_min,
        d_max=d_max,
        seed_r_kz=seed_r,
        soft_anchors_kzt=anchors,
        soft_anchor_weight=0.35,
        guide_kzt=guide_kzt,
        backend="auto",
    )

    valid_kzt = (
        compute_sheet_validity_mask(ct_cyl, r_rep, surf_cyl=m7_cyl, energy_ztr=energy)
        if args.detect_tears
        else None
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    audits = []
    for k in range(len(meshes)):
        if valid_kzt is not None:
            x, y, z, vm, scale = frame.surface_to_tifxyz_grid_masked(r_rep[k], valid_kzt[k], grid_step_vx=args.grid_step)
            p = write_tifxyz(out_dir / f"repaired_w{25+k:03d}.tifxyz", x, y, z, valid=vm, scale=scale)
        else:
            x, y, z, scale = frame.surface_to_tifxyz_grid(r_rep[k], grid_step_vx=args.grid_step)
            p = write_tifxyz(out_dir / f"repaired_w{25+k:03d}.tifxyz", x, y, z, scale=scale)
        aud = validate_tifxyz_vc_reader(p, max_scale_dev=0.02)
        assert aud["valid"], f"vc_reader check failed on {p}: {aud['errors']}"
        audits.append(aud)
        if args.export_sv:
            sv = render_surface_volume_cyl(
                ct_box,
                frame,
                r_rep[k],
                origin_zyx=(bz0, by0, bx0),
                num_slices=28,
                slice_step=1.0,
                surface_smooth_sigma=args.surface_smooth_sigma,
            )
            write_surface_volume_ome_zarr(out_dir / f"repaired_w{25+k:03d}_sv.zarr", sv, voxel_um=9.362, slice_step=1.0)

    report = {
        "num_sheets": len(meshes),
        "min_gap_vx": float(np.min(np.diff(r_rep, axis=0))),
        "crossings": int(np.sum(np.diff(r_rep, axis=0) < 0.5)),
        "all_vc_reader_valid": all(a["valid"] for a in audits),
        "audits": audits,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
