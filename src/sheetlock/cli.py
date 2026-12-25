"""Command-line interface for sheetlock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sheetlock.cylindrical import CylindricalFrame
from sheetlock.energy import build_sheet_energy, estimate_sheet_spacing
from sheetlock.io_s3 import S3ZarrVolume, load_umbilicus, read_tifxyz, write_tifxyz
from sheetlock.render import plot_polar_comparison, render_flattened_surface
from sheetlock.solver import solve_multilayer_3d


def _cmd_solve(args: argparse.Namespace) -> None:
    ct_vol = S3ZarrVolume(args.ct)
    surf_vol = S3ZarrVolume(args.surf) if args.surf else None
    umb = load_umbilicus(args.umbilicus, scale=args.umbilicus_scale)

    z_coords = np.arange(args.z0, args.z1, dtype=np.float64)
    theta_coords = np.linspace(args.theta0, args.theta1, args.ntheta, dtype=np.float64)
    r_coords = np.arange(args.r0, args.r1, args.dr, dtype=np.float64)
    frame = CylindricalFrame(umb.center_xy, z_coords, theta_coords, r_coords)

    bz0, bz1, by0, by1, bx0, bx1 = frame.bounding_box_zyx(pad=4)
    ct_box = ct_vol.read_box(bz0, bz1, by0, by1, bx0, bx1)
    ct_cyl = frame.resample_volume(ct_box, (bz0, by0, bx0), order=1)

    surf_cyl = None
    if surf_vol is not None:
        s_box = surf_vol.read_box(bz0, bz1, by0, by1, bx0, bx1)
        surf_cyl = frame.resample_volume(s_box, (bz0, by0, bx0), order=1)

    d_sheet, d_min, d_max = estimate_sheet_spacing(ct_cyl, surf_cyl)
    if args.d_min is not None:
        d_min = args.d_min
    if args.d_max is not None:
        d_max = args.d_max

    energy = build_sheet_energy(ct_cyl, surf_cyl, w_surf=args.w_surf, w_ct=args.w_ct)
    r_sol = solve_multilayer_3d(
        energy,
        K=args.num_sheets,
        d_min=d_min,
        d_max=d_max,
        delta_theta=args.delta_theta,
        lam_theta=args.lam_theta,
        lam_z=args.lam_z,
        lam_coh=args.lam_coh,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in range(args.num_sheets):
        x, y, z, scale = frame.surface_to_tifxyz_grid(r_sol[k], grid_step_vx=args.grid_step)
        write_tifxyz(out_dir / f"sheet_{k:02d}.tifxyz", x, y, z, scale=scale)

    mid = r_sol.shape[1] // 2
    plot_polar_comparison(
        ct_cyl[mid],
        surf_cyl[mid] if surf_cyl is not None else None,
        {f"sheetlock (K={args.num_sheets}, d_min={d_min}, d_max={d_max})": r_sol[:, mid, :]},
        title=f"sheetlock solved wraps (z={z_coords[mid]:.0f})",
        out_path=out_dir / "cross_section.png",
    )
    meta = {
        "num_sheets": args.num_sheets,
        "d_sheet_est": d_sheet,
        "d_min": d_min,
        "d_max": d_max,
        "min_gap_achieved": float(np.min(np.diff(r_sol, axis=0))) if args.num_sheets > 1 else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


def _cmd_repair(args: argparse.Namespace) -> None:
    ct_vol = S3ZarrVolume(args.ct)
    surf_vol = S3ZarrVolume(args.surf) if args.surf else None
    umb = load_umbilicus(args.umbilicus, scale=args.umbilicus_scale)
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
    _, d_min, d_max = estimate_sheet_spacing(ct_cyl, surf_cyl)
    if args.d_min is not None:
        d_min = args.d_min
    if args.d_max is not None:
        d_max = args.d_max

    energy = build_sheet_energy(ct_cyl, surf_cyl, w_surf=args.w_surf, w_ct=args.w_ct)
    seed_r = np.nanmedian(anchors, axis=2)
    # Fall back smoothly if a sheet misses seed column
    for k in range(seed_r.shape[0]):
        col = seed_r[k]
        if not np.all(np.isfinite(col)):
            med = float(np.nanmedian(col)) if np.any(np.isfinite(col)) else float(args.r0)
            col[~np.isfinite(col)] = med

    r_rep = solve_multilayer_3d(
        energy,
        K=len(meshes),
        d_min=d_min,
        d_max=d_max,
        seed_r_kz=seed_r,
        soft_anchors_kzt=anchors,
        soft_anchor_weight=args.anchor_weight,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in range(len(meshes)):
        x, y, z, scale = frame.surface_to_tifxyz_grid(r_rep[k], grid_step_vx=args.grid_step)
        write_tifxyz(out_dir / f"repaired_{k:02d}.tifxyz", x, y, z, scale=scale)
    print(f"Repaired {len(meshes)} meshes -> {out_dir}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="sheetlock", description="Coupled multi-sheet optimal-surface unwrapper for Herculaneum scrolls.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_solve = sub.add_parser("solve", help="Extract K non-crossing papyrus wraps in cylindrical coordinates.")
    p_solve.add_argument("--ct", required=True, help="S3 prefix or HTTPS URL to CT Zarr v2 array (e.g. .../0).")
    p_solve.add_argument("--surf", default=None, help="Optional S3 prefix or HTTPS URL to m7 surface prediction Zarr v2 array.")
    p_solve.add_argument("--umbilicus", required=True, help="Path, S3 key, or URL to umbilicus JSON.")
    p_solve.add_argument("--umbilicus-scale", type=float, default=1.0)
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
    p_rep.add_argument("--w-surf", type=float, default=1.0)
    p_rep.add_argument("--w-ct", type=float, default=0.35)
    p_rep.add_argument("--anchor-weight", type=float, default=0.5)
    p_rep.add_argument("--grid-step", type=float, default=20.0)
    p_rep.add_argument("--out", required=True)
    p_rep.set_defaults(func=_cmd_repair)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
