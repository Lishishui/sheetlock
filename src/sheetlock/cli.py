"""Command-line interface for sheetlock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sheetlock.cylindrical import CylindricalFrame
from sheetlock.energy import (
    build_sheet_energy,
    estimate_macro_trend,
    estimate_sheet_spacing,
    estimate_slope_field_3d,
    integrate_wrap_characteristics,
)
from sheetlock.io_s3 import (
    S3ZarrVolume,
    load_transformed_umbilicus,
    load_umbilicus,
    read_tifxyz,
    validate_tifxyz_vc_reader,
    write_tifxyz,
)
from sheetlock.render import plot_polar_comparison
from sheetlock.solver import (
    auto_seed_sheets,
    compute_sheet_validity_mask,
    infer_pair_d_max,
    solve_multilayer_3d,
    solve_tiled_z_3d,
)
from sheetlock.surface_volume import render_surface_volume_cyl, write_surface_volume_ome_zarr


def _load_cli_umbilicus(args: argparse.Namespace):
    if getattr(args, "transform", None):
        return load_transformed_umbilicus(args.umbilicus, args.transform)
    return load_umbilicus(args.umbilicus, scale=args.umbilicus_scale)


def _cmd_solve(args: argparse.Namespace) -> None:
    ct_vol = S3ZarrVolume(args.ct)
    surf_vol = S3ZarrVolume(args.surf) if args.surf else None
    umb = _load_cli_umbilicus(args)

    z_coords = np.arange(args.z0, args.z1, dtype=np.float64)
    theta_coords = np.linspace(args.theta0, args.theta1, args.ntheta, dtype=np.float64)
    r_coords = np.arange(args.r0, args.r1, args.dr, dtype=np.float64)
    frame = CylindricalFrame(umb.center_xy, z_coords, theta_coords, r_coords)

    align_lag = not getattr(args, "no_align_ct_lag", False)
    streaming_stats = None
    ct_cyl = None
    surf_cyl = None
    energy = None

    if int(getattr(args, "tile_z", 0)) > 0:
        # Estimate spacing on a small center slab so full Z stack stays streaming
        z_mid = 0.5 * (args.z0 + args.z1)
        z_p0 = max(args.z0, int(round(z_mid)) - 16)
        z_p1 = min(args.z1, z_p0 + 32)
        p_frame = CylindricalFrame(umb.center_xy, np.arange(z_p0, z_p1, dtype=np.float64), theta_coords, r_coords)
        pbz0, pbz1, pby0, pby1, pbx0, pbx1 = p_frame.bounding_box_zyx(pad=4)
        p_ct = p_frame.resample_volume(ct_vol.read_box(pbz0, pbz1, pby0, pby1, pbx0, pbx1), (pbz0, pby0, pbx0), order=1)
        p_sf = (
            p_frame.resample_volume(surf_vol.read_box(pbz0, pbz1, pby0, pby1, pbx0, pbx1), (pbz0, pby0, pbx0), order=1)
            if surf_vol is not None
            else None
        )
        d_sheet, d_min, d_max_base = estimate_sheet_spacing(p_ct, p_sf)
        if args.d_min is not None:
            d_min = args.d_min
        if args.d_max is not None:
            d_max_base = args.d_max
        seed_r = None
        d_max_use = d_max_base
        if args.adaptive_void_dmax:
            p_e = build_sheet_energy(p_ct, p_sf, w_surf=args.w_surf, w_ct=args.w_ct, align_ct_lag=align_lag)
            s_1d = auto_seed_sheets(p_e, K=args.num_sheets, d_min=d_min, d_max=None, seed_t=0)[:, :1]
            seed_r = np.repeat(s_1d, frame.shape[0], axis=1)
            d_max_use = infer_pair_d_max(seed_r, base_d_max=d_max_base)
        del p_ct, p_sf

        valid_mask_kzt = (
            np.ones((args.num_sheets, frame.shape[0], frame.shape[1]), dtype=bool)
            if args.detect_tears
            else None
        )
        r_sol, streaming_stats = solve_tiled_z_3d(
            ct_vol,
            surf_vol,
            frame,
            K=args.num_sheets,
            d_min=d_min,
            d_max=d_max_use,
            tile_z=args.tile_z,
            overlap_z=args.overlap_z,
            seed_r_kz=seed_r,
            w_surf=args.w_surf,
            w_ct=args.w_ct,
            align_ct_lag=align_lag,
            delta_theta=args.delta_theta,
            lam_theta=args.lam_theta,
            lam_z=args.lam_z,
            lam_coh=args.lam_coh,
            trend_anchor_weight=args.trend_anchor_weight,
            use_curvilinear_guide=(not getattr(args, "no_curvilinear", False)),
            backend=args.backend,
            out_valid_mask_kzt=valid_mask_kzt,
        )
    else:
        bz0, bz1, by0, by1, bx0, bx1 = frame.bounding_box_zyx(pad=4)
        ct_box = ct_vol.read_box(bz0, bz1, by0, by1, bx0, bx1)
        ct_cyl = frame.resample_volume(ct_box, (bz0, by0, bx0), order=1)
        if surf_vol is not None:
            s_box = surf_vol.read_box(bz0, bz1, by0, by1, bx0, bx1)
            surf_cyl = frame.resample_volume(s_box, (bz0, by0, bx0), order=1)

        d_sheet, d_min, d_max_base = estimate_sheet_spacing(ct_cyl, surf_cyl)
        if args.d_min is not None:
            d_min = args.d_min
        if args.d_max is not None:
            d_max_base = args.d_max

        energy = build_sheet_energy(ct_cyl, surf_cyl, w_surf=args.w_surf, w_ct=args.w_ct, align_ct_lag=align_lag)
        use_curv = not getattr(args, "no_curvilinear", False)
        seed_r = None
        d_max_use = d_max_base
        if args.adaptive_void_dmax or use_curv:
            seed_r = auto_seed_sheets(energy, K=args.num_sheets, d_min=d_min, d_max=None if args.adaptive_void_dmax else d_max_base, seed_t=0)
            if args.adaptive_void_dmax:
                d_max_use = infer_pair_d_max(seed_r, base_d_max=d_max_base)
        guide_kzt = None
        trend_zt = None
        if use_curv and seed_r is not None:
            slope_3d = estimate_slope_field_3d(ct_cyl, energy_ztr=energy)
            guide_kzt = integrate_wrap_characteristics(slope_3d, seed_r, d_min=d_min, d_max=d_max_use, seed_t=0)
        elif args.trend_anchor_weight > 0.0:
            trend_zt = estimate_macro_trend(ct_cyl)

        r_sol = solve_multilayer_3d(
            energy,
            K=args.num_sheets,
            d_min=d_min,
            d_max=d_max_use,
            seed_r_kz=seed_r,
            delta_theta=args.delta_theta,
            lam_theta=args.lam_theta,
            lam_z=args.lam_z,
            lam_coh=args.lam_coh,
            trend_zt=trend_zt,
            trend_anchor_weight=args.trend_anchor_weight if guide_kzt is None else 0.0,
            guide_kzt=guide_kzt,
            backend=args.backend,
        )

    if int(getattr(args, "tile_z", 0)) == 0:
        valid_mask_kzt = (
            compute_sheet_validity_mask(ct_cyl, r_sol, surf_cyl=surf_cyl, energy_ztr=energy)
            if (args.detect_tears and ct_cyl is not None)
            else None
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    audits = []
    for k in range(args.num_sheets):
        if valid_mask_kzt is not None:
            x, y, z, vm, scale = frame.surface_to_tifxyz_grid_masked(r_sol[k], valid_mask_kzt[k], grid_step_vx=args.grid_step)
            p = write_tifxyz(out_dir / f"sheet_{k:02d}.tifxyz", x, y, z, valid=vm, scale=scale)
        else:
            x, y, z, scale = frame.surface_to_tifxyz_grid(r_sol[k], grid_step_vx=args.grid_step)
            p = write_tifxyz(out_dir / f"sheet_{k:02d}.tifxyz", x, y, z, scale=scale)
        audits.append(validate_tifxyz_vc_reader(p, require_rfc4122_uuid=True))
        if args.export_surface_volume:
            sv = render_surface_volume_cyl(
                ct_vol,
                frame,
                r_sol[k],
                num_slices=28,
                slice_step=1.0,
                surface_smooth_sigma=args.surface_smooth_sigma,
            )
            write_surface_volume_ome_zarr(out_dir / f"sheet_{k:02d}_sv.zarr", sv)

    if ct_cyl is not None:
        mid = r_sol.shape[1] // 2
        plot_polar_comparison(
            ct_cyl[mid],
            surf_cyl[mid] if surf_cyl is not None else None,
            {f"sheetlock (K={args.num_sheets}, d_min={d_min}, d_max={d_max_use})": r_sol[:, mid, :]},
            title=f"sheetlock solved wraps (z={z_coords[mid]:.0f})",
            out_path=out_dir / "cross_section.png",
        )
    meta = {
        "num_sheets": args.num_sheets,
        "d_sheet_est": d_sheet,
        "d_min": d_min,
        "d_max": d_max_use.tolist() if isinstance(d_max_use, np.ndarray) else d_max_use,
        "align_ct_lag": align_lag,
        "detect_tears": bool(args.detect_tears),
        "min_gap_achieved": float(np.min(np.diff(r_sol, axis=0))) if args.num_sheets > 1 else None,
        "tifxyz_all_valid": all(a["valid"] for a in audits),
        "streaming_stats": streaming_stats,
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


def _cmd_repair(args: argparse.Namespace) -> None:
    ct_vol = S3ZarrVolume(args.ct)
    surf_vol = S3ZarrVolume(args.surf) if args.surf else None
    umb = _load_cli_umbilicus(args)
    meshes = [read_tifxyz(p) for p in args.meshes]

    z_coords = np.arange(args.z0, args.z1, dtype=np.float64)
    theta_coords = np.linspace(args.theta0, args.theta1, args.ntheta, dtype=np.float64)
    r_coords = np.arange(args.r0, args.r1, args.dr, dtype=np.float64)
    frame = CylindricalFrame(umb.center_xy, z_coords, theta_coords, r_coords)

    bz0, bz1, by0, by1, bx0, bx1 = frame.bounding_box_zyx(pad=4)
    ct_cyl = frame.resample_volume(ct_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)
    surf_cyl = None
    if surf_vol is not None:
        surf_cyl = frame.resample_volume(surf_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)

    anchors = np.stack([frame.project_tifxyz_to_r_index(m) for m in meshes], axis=0)
    _, d_min, d_max_base = estimate_sheet_spacing(ct_cyl, surf_cyl)
    if args.d_min is not None:
        d_min = args.d_min
    if args.d_max is not None:
        d_max_base = args.d_max

    align_lag = not getattr(args, "no_align_ct_lag", False)
    energy = build_sheet_energy(ct_cyl, surf_cyl, w_surf=args.w_surf, w_ct=args.w_ct, align_ct_lag=align_lag)
    seed_r = np.nanmedian(anchors, axis=2)
    # Fall back smoothly if a sheet misses seed column
    for k in range(seed_r.shape[0]):
        col = seed_r[k]
        if not np.all(np.isfinite(col)):
            med = float(np.nanmedian(col)) if np.any(np.isfinite(col)) else float(args.r0)
            col[~np.isfinite(col)] = med

    d_max_use = infer_pair_d_max(seed_r, base_d_max=d_max_base) if args.adaptive_void_dmax else d_max_base
    use_curv = not getattr(args, "no_curvilinear", False)
    guide_kzt = None
    trend_zt = None
    if use_curv:
        slope_3d = estimate_slope_field_3d(ct_cyl, energy_ztr=energy)
        guide_kzt = integrate_wrap_characteristics(slope_3d, seed_r, d_min=d_min, d_max=d_max_use, seed_t=0)
    elif args.trend_anchor_weight > 0.0:
        trend_zt = estimate_macro_trend(ct_cyl)

    r_rep = solve_multilayer_3d(
        energy,
        K=len(meshes),
        d_min=d_min,
        d_max=d_max_use,
        seed_r_kz=seed_r,
        soft_anchors_kzt=anchors,
        soft_anchor_weight=args.anchor_weight,
        trend_zt=trend_zt,
        trend_anchor_weight=args.trend_anchor_weight if guide_kzt is None else 0.0,
        guide_kzt=guide_kzt,
        backend=args.backend,
    )
    valid_mask_kzt = (
        compute_sheet_validity_mask(ct_cyl, r_rep, surf_cyl=surf_cyl, energy_ztr=energy)
        if args.detect_tears
        else None
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in range(len(meshes)):
        if valid_mask_kzt is not None:
            x, y, z, vm, scale = frame.surface_to_tifxyz_grid_masked(r_rep[k], valid_mask_kzt[k], grid_step_vx=args.grid_step)
            write_tifxyz(out_dir / f"repaired_{k:02d}.tifxyz", x, y, z, valid=vm, scale=scale)
        else:
            x, y, z, scale = frame.surface_to_tifxyz_grid(r_rep[k], grid_step_vx=args.grid_step)
            write_tifxyz(out_dir / f"repaired_{k:02d}.tifxyz", x, y, z, scale=scale)
        if args.export_surface_volume:
            sv = render_surface_volume_cyl(
                ct_vol,
                frame,
                r_rep[k],
                num_slices=28,
                slice_step=1.0,
                surface_smooth_sigma=args.surface_smooth_sigma,
            )
            write_surface_volume_ome_zarr(out_dir / f"repaired_{k:02d}_sv.zarr", sv)
    print(f"Repaired {len(meshes)} meshes -> {out_dir}")


def _cmd_validate_tifxyz(args: argparse.Namespace) -> None:
    report = validate_tifxyz_vc_reader(
        args.dir,
        max_scale_dev=args.max_scale_dev,
        require_rfc4122_uuid=bool(args.require_uuid),
    )
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="sheetlock", description="Coupled multi-sheet optimal-surface unwrapper for Herculaneum scrolls.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_solve = sub.add_parser("solve", help="Extract K non-crossing papyrus wraps in cylindrical coordinates.")
    p_solve.add_argument("--ct", required=True, help="S3 prefix or HTTPS URL to CT Zarr v2 array (e.g. .../0).")
    p_solve.add_argument("--surf", default=None, help="Optional S3 prefix or HTTPS URL to m7 surface prediction Zarr v2 array.")
    p_solve.add_argument("--umbilicus", required=True, help="Path, S3 key, or URL to umbilicus JSON.")
    p_solve.add_argument("--umbilicus-scale", type=float, default=1.0)
    p_solve.add_argument("--transform", default=None, help="Optional official S3/local affine transform.json for umbilicus.")
    p_solve.add_argument("--z0", type=int, required=True)
    p_solve.add_argument("--z1", type=int, required=True)
    p_solve.add_argument("--theta0", type=float, required=True)
    p_solve.add_argument("--theta1", type=float, required=True)
    p_solve.add_argument("--ntheta", type=int, default=256)
    p_solve.add_argument("--r0", type=float, required=True)
    p_solve.add_argument("--r1", type=float, required=True)
    p_solve.add_argument("--dr", type=float, default=1.0)
    p_solve.add_argument("-K", "--num-sheets", type=int, default=6)
    p_solve.add_argument("--d-min", type=int, default=None)
    p_solve.add_argument("--d-max", type=int, default=None)
    p_solve.add_argument("--adaptive-void-dmax", action="store_true", help="Automatically widen per-pair d_max across wide seed voids.")
    p_solve.add_argument("--trend-anchor-weight", type=float, default=0.0, help="Blind CT-only TLS-trend adherence prior weight (when --no-curvilinear is set).")
    p_solve.add_argument("--no-curvilinear", action="store_true", help="Disable fused 3D TLS curvilinear characteristic frame and fall back to 1D trend.")
    p_solve.add_argument("--backend", default="auto", choices=["auto", "maxflow", "scipy"])
    p_solve.add_argument("--tile-z", type=int, default=0, help="Enable constant-memory axial streaming solver with given tile size (e.g. 128).")
    p_solve.add_argument("--overlap-z", type=int, default=16, help="Axial overlap slices between streaming tiles.")
    p_solve.add_argument("--no-align-ct-lag", action="store_true", help="Disable blind CT-to-surface sub-voxel radial phase alignment.")
    p_solve.add_argument("--detect-tears", action="store_true", help="Write physical air-tear/void validity mask into tifxyz mask.tif.")
    p_solve.add_argument("--export-surface-volume", action="store_true", help="Also write 28-layer OME-Zarr surface volumes.")
    p_solve.add_argument("--surface-smooth-sigma", type=float, default=2.0, help="C2 Gaussian fairing sigma for surface-volume rendering.")
    p_solve.add_argument("--w-surf", type=float, default=1.0)
    p_solve.add_argument("--w-ct", type=float, default=0.35)
    p_solve.add_argument("--delta-theta", type=int, default=3)
    p_solve.add_argument("--lam-theta", type=float, default=0.12)
    p_solve.add_argument("--lam-z", type=float, default=0.25)
    p_solve.add_argument("--lam-coh", type=float, default=0.20)
    p_solve.add_argument("--grid-step", type=float, default=20.0)
    p_solve.add_argument("--out", required=True)
    p_solve.set_defaults(func=_cmd_solve)

    p_rep = sub.add_parser("repair", help="Jointly repair a stack of neighboring tifxyz meshes.")
    p_rep.add_argument("--ct", required=True)
    p_rep.add_argument("--surf", default=None)
    p_rep.add_argument("--umbilicus", required=True)
    p_rep.add_argument("--umbilicus-scale", type=float, default=1.0)
    p_rep.add_argument("--transform", default=None, help="Optional official S3/local affine transform.json for umbilicus.")
    p_rep.add_argument("--meshes", nargs="+", required=True, help="Ordered local tifxyz directories.")
    p_rep.add_argument("--z0", type=int, required=True)
    p_rep.add_argument("--z1", type=int, required=True)
    p_rep.add_argument("--theta0", type=float, required=True)
    p_rep.add_argument("--theta1", type=float, required=True)
    p_rep.add_argument("--ntheta", type=int, default=256)
    p_rep.add_argument("--r0", type=float, required=True)
    p_rep.add_argument("--r1", type=float, required=True)
    p_rep.add_argument("--dr", type=float, default=1.0)
    p_rep.add_argument("--d-min", type=int, default=None)
    p_rep.add_argument("--d-max", type=int, default=None)
    p_rep.add_argument("--adaptive-void-dmax", action="store_true")
    p_rep.add_argument("--trend-anchor-weight", type=float, default=0.0)
    p_rep.add_argument("--no-curvilinear", action="store_true")
    p_rep.add_argument("--backend", default="auto", choices=["auto", "maxflow", "scipy"])
    p_rep.add_argument("--no-align-ct-lag", action="store_true")
    p_rep.add_argument("--detect-tears", action="store_true")
    p_rep.add_argument("--export-surface-volume", action="store_true")
    p_rep.add_argument("--surface-smooth-sigma", type=float, default=2.0, help="C2 Gaussian fairing sigma for surface-volume rendering.")
    p_rep.add_argument("--w-surf", type=float, default=1.0)
    p_rep.add_argument("--w-ct", type=float, default=0.35)
    p_rep.add_argument("--anchor-weight", type=float, default=0.5)
    p_rep.add_argument("--grid-step", type=float, default=20.0)
    p_rep.add_argument("--out", required=True)
    p_rep.set_defaults(func=_cmd_repair)

    p_val = sub.add_parser("validate-tifxyz", help="Validate a tifxyz directory against vc_reader C++ rules.")
    p_val.add_argument("dir", help="Path to .tifxyz directory.")
    p_val.add_argument("--max-scale-dev", type=float, default=0.05)
    p_val.add_argument(
        "--require-uuid",
        action="store_true",
        help="Fail validation if meta.json uuid is not canonical RFC-4122 (required by C++ vc_object_store).",
    )
    p_val.set_defaults(func=_cmd_validate_tifxyz)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
