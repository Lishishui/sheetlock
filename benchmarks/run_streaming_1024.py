"""Clean-process benchmark for sheetlock v0.5.0 streaming axial-tiled solver (no PyTorch imported).

Measures honest apples-to-apples PeakWorkingSetSize (MiB), runtime, throughput,
seam continuity, and GT accuracy across:
  - 48-slice monolithic (`z=5200..5248`)
  - 256-slice monolithic (`z=5050..5306`)
  - 1,024-slice constant-memory streaming (`z=4400..5424`, `tile_z=128`, `overlap_z=16`)

Usage:
  python benchmarks/run_streaming_1024.py --mode 48|256|1024 --out-json <path>
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
import time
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
    download_tifxyz,
    load_transformed_umbilicus,
    read_tifxyz,
    validate_tifxyz_vc_reader,
    write_tifxyz,
)
from sheetlock.solver import auto_seed_sheets, solve_multilayer_3d, solve_tiled_z_3d

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"

PHERC0139_CT = "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0"
PHERC0139_M7 = "PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
PHERC0139_SEGS = [
    "PHerc0139/segments/20250108000000-w025_2025010863/mesh/20250108000000-on-20250728140407-9.362um.tifxyz",
    "PHerc0139/segments/20250108000001-w026_2025010854/mesh/20250108000001-on-20250728140407-9.362um.tifxyz",
    "PHerc0139/segments/20250108000002-w027_2025010845/mesh/20250108000002-on-20250728140407-9.362um.tifxyz",
    "PHerc0139/segments/20250108000003-w028_2025010836/mesh/20250108000003-on-20250728140407-9.362um.tifxyz",
    "PHerc0139/segments/20250108000004-w029_2025010827/mesh/20250108000004-on-20250728140407-9.362um.tifxyz",
    "PHerc0139/segments/20250108000005-w030_2025010818/mesh/20250108000005-on-20250728140407-9.362um.tifxyz",
]
PHERC0139_UMB = "PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json"
PHERC0139_TF = "PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json"
TREND_ANCHOR_W = 0.02


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_peak_rss_mb() -> float:
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    try:
        import resource

        return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 1)
    except Exception:
        return 0.0


def fill_seed_nans(gt_seed_kz: np.ndarray, fallback_val: float = 60.0) -> np.ndarray:
    out = gt_seed_kz.copy()
    for k in range(out.shape[0]):
        col = out[k]
        fin = np.isfinite(col)
        if not np.any(fin):
            col[:] = fallback_val + k * 12.0
        elif not np.all(fin):
            idx = np.arange(col.size)
            col[~fin] = np.interp(idx[~fin], idx[fin], col[fin])
    return out


def evaluate_vs_gt(
    pred_kzt: np.ndarray,
    gt_kzt: np.ndarray,
    voxel_um: float = 9.362,
    nat_drop_mask: np.ndarray | None = None,
) -> dict:
    K, Nz, Nt = gt_kzt.shape
    valid = np.isfinite(gt_kzt)
    abs_err = np.abs(pred_kzt - gt_kzt)
    vals = abs_err[valid]
    jumps = 0
    total_all_k = 0
    all_gt_fin = np.all(np.isfinite(gt_kzt), axis=0)
    if np.any(all_gt_fin):
        for k in range(K):
            dist_self = np.abs(pred_kzt[k] - gt_kzt[k])
            dist_other = np.full((Nz, Nt), np.inf)
            for j in range(K):
                if j != k:
                    dist_other = np.minimum(dist_other, np.abs(pred_kzt[k] - gt_kzt[j]))
            jumps += int(np.sum((dist_other < dist_self) & all_gt_fin))
            total_all_k += int(np.sum(all_gt_fin))
    gaps = np.diff(pred_kzt, axis=0)
    res = {
        "gt_coverage_pct": round(100.0 * float(np.mean(valid)), 2),
        "mae_vx": round(float(np.mean(vals)), 3),
        "mae_um": round(float(np.mean(vals) * voxel_um), 2),
        "p95_vx": round(float(np.percentile(vals, 95)), 3),
        "sheet_jump_rate_pct": round(100.0 * jumps / total_all_k if total_all_k else float("nan"), 2),
        "crossings": int(np.sum(gaps < 0.5)),
        "min_gap_vx": round(float(np.min(gaps)), 3),
    }
    if nat_drop_mask is not None:
        nm = nat_drop_mask & valid
        if np.any(nm):
            nv = abs_err[nm]
            nj = 0; nt_tot = 0
            for k in range(K):
                nmk = nat_drop_mask[k] & all_gt_fin
                if np.any(nmk):
                    ds = np.abs(pred_kzt[k] - gt_kzt[k])
                    do = np.min([np.abs(pred_kzt[k] - gt_kzt[j]) for j in range(K) if j != k], axis=0)
                    nj += int(np.sum((do < ds) & nmk))
                    nt_tot += int(np.sum(nmk))
            res["natural_dropout_pct"] = round(100.0 * float(np.mean(nat_drop_mask[valid])), 2)
            res["natural_dropout_mae_vx"] = round(float(np.mean(nv)), 3)
            res["natural_dropout_p95_vx"] = round(float(np.percentile(nv, 95)), 3)
            res["natural_dropout_jump_pct"] = round(100.0 * nj / max(nt_tot, 1), 2)
    return res


def compute_natural_dropout_mask(m7_vol: S3ZarrVolume, frame: CylindricalFrame, gt_kzt: np.ndarray, thresh: float = 20.0) -> np.ndarray:
    """Compute boolean mask (K, Nz, Nt) where published m7 naturally drops < `thresh` within ±2 vx of GT."""
    K, Nz, Nt = gt_kzt.shape
    Nr = frame.shape[2]
    nat_mask = np.zeros((K, Nz, Nt), dtype=bool)
    for zs in range(0, Nz, 128):
        ze = min(Nz, zs + 128)
        sf = CylindricalFrame(frame.center_xy_fn, frame.z_coords[zs:ze], frame.theta_coords, frame.r_coords)
        bz0, bz1, by0, by1, bx0, bx1 = sf.bounding_box_zyx(pad=8)
        m7 = sf.resample_volume(m7_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)
        zz = np.arange(ze - zs, dtype=np.int32)[:, None]
        tt = np.arange(Nt, dtype=np.int32)[None, :]
        for k in range(K):
            gk = gt_kzt[k, zs:ze]
            g_int = np.clip(np.rint(np.where(np.isfinite(gk), gk, 0.0)).astype(np.int32), 0, Nr - 1)
            loc = np.zeros((ze - zs, Nt), dtype=np.float32)
            for off in (-2, -1, 0, 1, 2):
                loc = np.maximum(loc, m7[zz, tt, np.clip(g_int + off, 0, Nr - 1)])
            nat_mask[k, zs:ze] = (loc < float(thresh)) & np.isfinite(gk)
        del m7
    return nat_mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["48", "256", "1024", "1024_baselines"], required=True)
    ap.add_argument("--tile-z", type=int, default=128)
    ap.add_argument("--overlap-z", type=int, default=16)
    ap.add_argument("--align-ct-lag", action="store_true", default=True)
    ap.add_argument("--no-align-ct-lag", dest="align_ct_lag", action="store_false")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--save-arrays", default=None, help="Optional .npz path to save sol/gt/ct_mid_z for figure plotting.")
    args = ap.parse_args()

    meshes = [read_tifxyz(download_tifxyz(s)) for s in PHERC0139_SEGS]
    umb = load_transformed_umbilicus(PHERC0139_UMB, PHERC0139_TF)
    ct_vol = S3ZarrVolume(PHERC0139_CT)
    m7_vol = S3ZarrVolume(PHERC0139_M7)

    if args.mode == "48":
        z0, z1, r0, r1 = 5200, 5248, 590.0, 770.0
    elif args.mode == "256":
        z0, z1, r0, r1 = 5050, 5306, 590.0, 770.0
    else:
        z0, z1, r0, r1 = 4400, 5424, 550.0, 770.0

    ntheta = 256
    frame = CylindricalFrame(
        umb.center_xy,
        np.arange(z0, z1, dtype=np.float64),
        np.linspace(1.14, 1.86, ntheta, dtype=np.float64),
        np.arange(r0, r1, 1.0, dtype=np.float64),
    )
    K = len(meshes)

    if args.mode in ("48", "256"):
        t_io0 = time.perf_counter()
        bz0, bz1, by0, by1, bx0, bx1 = frame.bounding_box_zyx(pad=8)
        ct_cyl = frame.resample_volume(ct_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)
        m7_cyl = frame.resample_volume(m7_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)
        io_s = time.perf_counter() - t_io0

        gt_kzt = np.stack([frame.project_tifxyz_to_r_index(m) for m in meshes], axis=0)
        nat_mask = compute_natural_dropout_mask(m7_vol, frame, gt_kzt, thresh=20.0)
        gt_gaps = np.diff(gt_kzt, axis=0)
        gf = gt_gaps[np.isfinite(gt_gaps)]
        _, dm, dx = estimate_sheet_spacing(ct_cyl, m7_cyl, r_min_lag=5, r_max_lag=28)
        d_min = max(4, min(dm, int(np.floor(np.percentile(gf, 2)))))
        d_max = max(dx, int(np.ceil(np.percentile(gf, 98))) + 4)

        seed_r = fill_seed_nans(gt_kzt[:, :, 0])
        t_sv0 = time.perf_counter()
        energy = build_sheet_energy(ct_cyl, m7_cyl, w_surf=1.0, w_ct=0.35, align_ct_lag=args.align_ct_lag)
        guide_kzt = integrate_wrap_characteristics(
            estimate_slope_field_3d(ct_cyl, energy_ztr=energy), seed_r, d_min=d_min, d_max=d_max, seed_t=0
        )
        sol = solve_multilayer_3d(
            energy,
            K=K,
            d_min=d_min,
            d_max=d_max,
            seed_r_kz=seed_r,
            seed_t=0,
            delta_theta=1,
            delta_z=1,
            lam_theta=0.18,
            lam_z=0.25,
            lam_coh=0.35,
            guide_kzt=guide_kzt,
            backend="auto",
        )
        solve_s = time.perf_counter() - t_sv0
        peak_rss = get_peak_rss_mb()
        metrics = {
            "mode": args.mode,
            "solver": "monolithic",
            "volume_shape_ztr": list(frame.shape),
            "z_range": [z0, z1],
            "r_range": [r0, r1],
            "d_min_used": d_min,
            "d_max_used": d_max,
            "io_s": round(io_s, 2),
            "solve_s": round(solve_s, 2),
            "wall_s": round(io_s + solve_s, 2),
            "slices_per_s": round(frame.shape[0] / max(solve_s, 1e-6), 1),
            "peak_rss_mb": peak_rss,
            **evaluate_vs_gt(sol, gt_kzt, nat_drop_mask=nat_mask),
        }
    elif args.mode == "1024_baselines":
        from sheetlock.baselines import solve_greedy_ridge, solve_independent_optimal
        from sheetlock.energy import estimate_radial_shear

        Nz = frame.shape[0]
        gt_kzt = np.empty((K, Nz, ntheta), dtype=np.float64)
        for zs in range(0, Nz, 256):
            ze = min(Nz, zs + 256)
            sf = CylindricalFrame(frame.center_xy_fn, frame.z_coords[zs:ze], frame.theta_coords, frame.r_coords)
            for k in range(K):
                gt_kzt[k, zs:ze, :] = sf.project_tifxyz_to_r_index(meshes[k])
        nat_mask = compute_natural_dropout_mask(m7_vol, frame, gt_kzt, thresh=20.0)
        seed_r = fill_seed_nans(gt_kzt[:, :, 0])

        # Exact same tile schedule as solve_tiled_z_3d
        tiles: list[tuple[int, int]] = []
        stride = max(1, args.tile_z - args.overlap_z)
        zs = 0
        while True:
            ze = zs + args.tile_z
            if ze >= Nz:
                zs = max(0, Nz - args.tile_z)
                if not tiles or tiles[-1] != (zs, Nz):
                    tiles.append((zs, Nz))
                break
            tiles.append((zs, ze))
            zs += stride

        # Estimate d_min/d_max identically to 1024 mode for apples-to-apples curvilinear baseline
        pf = CylindricalFrame(frame.center_xy_fn, frame.z_coords[496:528], frame.theta_coords, frame.r_coords)
        pbz0, pbz1, pby0, pby1, pbx0, pbx1 = pf.bounding_box_zyx(pad=8)
        p_ct = pf.resample_volume(ct_vol.read_box(pbz0, pbz1, pby0, pby1, pbx0, pbx1), (pbz0, pby0, pbx0), order=1)
        p_m7 = pf.resample_volume(m7_vol.read_box(pbz0, pbz1, pby0, pby1, pbx0, pbx1), (pbz0, pby0, pbx0), order=1)
        gf_b = np.diff(gt_kzt, axis=0)
        gf_b = gf_b[np.isfinite(gf_b)]
        _, dm_b, dx_b = estimate_sheet_spacing(p_ct, p_m7, r_min_lag=5, r_max_lag=28)
        del p_ct, p_m7
        d_min_b = max(4, min(dm_b, int(np.floor(np.percentile(gf_b, 2)))))
        d_max_b = max(dx_b, int(np.ceil(np.percentile(gf_b, 98))) + 4)

        sol_g = np.empty((K, Nz, ntheta), dtype=np.float64)
        sol_i = np.empty((K, Nz, ntheta), dtype=np.float64)
        t_g = 0.0
        t_i = 0.0
        prev_ze = 0
        for t_idx, (zs, ze) in enumerate(tiles):
            sf = CylindricalFrame(frame.center_xy_fn, frame.z_coords[zs:ze], frame.theta_coords, frame.r_coords)
            bz0, bz1, by0, by1, bx0, bx1 = sf.bounding_box_zyx(pad=8)
            ct_t = sf.resample_volume(ct_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)
            m7_t = sf.resample_volume(m7_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)
            e_t = build_sheet_energy(ct_t, m7_t, w_surf=1.0, w_ct=0.35, align_ct_lag=args.align_ct_lag)
            guide_t = integrate_wrap_characteristics(
                estimate_slope_field_3d(ct_t, energy_ztr=e_t),
                seed_r[:, zs:ze],
                d_min=d_min_b,
                d_max=d_max_b,
                seed_t=0,
            )
            tg0 = time.perf_counter()
            rg = solve_greedy_ridge(e_t, seed_r[:, zs:ze], seed_t=0, delta_theta=2)
            t_g += time.perf_counter() - tg0
            ti0 = time.perf_counter()
            ri = solve_independent_optimal(
                e_t, seed_r[:, zs:ze], seed_t=0, delta_theta=1, delta_z=1,
                lam_theta=0.18, lam_z=0.25, guide_kzt=guide_t,
                backend="auto",
            )
            t_i += time.perf_counter() - ti0
            if t_idx == 0:
                sol_g[:, zs:ze] = rg
                sol_i[:, zs:ze] = ri
            else:
                ov = prev_ze - zs
                alpha = np.linspace(0.0, 1.0, ov, dtype=np.float64)[None, :, None]
                sol_g[:, zs:prev_ze] = (1.0 - alpha) * sol_g[:, zs:prev_ze] + alpha * rg[:, :ov]
                sol_i[:, zs:prev_ze] = (1.0 - alpha) * sol_i[:, zs:prev_ze] + alpha * ri[:, :ov]
                sol_g[:, prev_ze:ze] = rg[:, ov:]
                sol_i[:, prev_ze:ze] = ri[:, ov:]
            prev_ze = ze
            del ct_t, m7_t, e_t, guide_t, rg, ri

        metrics = {
            "mode": "1024_baselines",
            "volume_shape_ztr": list(frame.shape),
            "z_range": [z0, z1],
            "methods": {
                "greedy_ridge": {**evaluate_vs_gt(sol_g, gt_kzt, nat_drop_mask=nat_mask), "solve_s": round(t_g, 2)},
                "independent_optimal": {**evaluate_vs_gt(sol_i, gt_kzt, nat_drop_mask=nat_mask), "solve_s": round(t_i, 2)},
            },
        }
    else:
        # Project GT per z-tile cleanly (avoids allocating full-stack 3D CT/m7 at once!)
        gt_kzt = np.empty((K, frame.shape[0], ntheta), dtype=np.float64)
        for zs in range(0, frame.shape[0], 256):
            ze = min(frame.shape[0], zs + 256)
            sf = CylindricalFrame(frame.center_xy_fn, frame.z_coords[zs:ze], frame.theta_coords, frame.r_coords)
            for k in range(K):
                gt_kzt[k, zs:ze, :] = sf.project_tifxyz_to_r_index(meshes[k])
        nat_mask = compute_natural_dropout_mask(m7_vol, frame, gt_kzt, thresh=20.0)
        gt_gaps = np.diff(gt_kzt, axis=0)
        gf = gt_gaps[np.isfinite(gt_gaps)]
        # Estimate spacing from a tiny 32-slice probe
        pf = CylindricalFrame(frame.center_xy_fn, frame.z_coords[496:528], frame.theta_coords, frame.r_coords)
        pbz0, pbz1, pby0, pby1, pbx0, pbx1 = pf.bounding_box_zyx(pad=8)
        p_ct = pf.resample_volume(ct_vol.read_box(pbz0, pbz1, pby0, pby1, pbx0, pbx1), (pbz0, pby0, pbx0), order=1)
        p_m7 = pf.resample_volume(m7_vol.read_box(pbz0, pbz1, pby0, pby1, pbx0, pbx1), (pbz0, pby0, pbx0), order=1)
        _, dm, dx = estimate_sheet_spacing(p_ct, p_m7, r_min_lag=5, r_max_lag=28)
        del p_ct, p_m7
        d_min = max(4, min(dm, int(np.floor(np.percentile(gf, 2)))))
        d_max = max(dx, int(np.ceil(np.percentile(gf, 98))) + 4)

        seed_r = fill_seed_nans(gt_kzt[:, :, 0])
        sol, s_stats = solve_tiled_z_3d(
            ct_vol,
            m7_vol,
            frame,
            K=K,
            d_min=d_min,
            d_max=d_max,
            tile_z=args.tile_z,
            overlap_z=args.overlap_z,
            seed_r_kz=seed_r,
            seed_t=0,
            w_surf=1.0,
            w_ct=0.35,
            align_ct_lag=args.align_ct_lag,
            delta_theta=1,
            delta_z=1,
            lam_theta=0.18,
            lam_z=0.25,
            lam_coh=0.35,
            use_curvilinear_guide=True,
            backend="auto",
            collect_gc=True,
        )
        peak_rss = get_peak_rss_mb()

        # Export all 6 1,024-slice .tifxyz meshes & validate via vc_reader contract
        exp_dir = OUT_DIR / "pherc0139_1024sl_streaming"
        audits = []
        for k in range(K):
            x, y, z, scale = frame.surface_to_tifxyz_grid(sol[k], grid_step_vx=20.0)
            p = write_tifxyz(exp_dir / f"w{25+k:03d}_1024sl_sheetlock.tifxyz", x, y, z, scale=scale)
            aud = validate_tifxyz_vc_reader(p, max_scale_dev=0.02)
            assert aud["valid"], f"1024sl vc_reader audit failed for {p}: {aud['errors']}"
            audits.append(aud)

        if args.save_arrays:
            # Sample axial cross-section (z, r) at t=128 + flattened CT of w028 (GT vs sheetlock) in low memory
            from scipy.ndimage import map_coordinates

            Nz = frame.shape[0]
            Nr = frame.shape[2]
            axial_zr = np.empty((Nz, Nr), dtype=np.float32)
            flat_gt = np.empty((Nz, ntheta), dtype=np.float32)
            flat_sl = np.empty((Nz, ntheta), dtype=np.float32)
            for zs in range(0, Nz, 128):
                ze = min(Nz, zs + 128)
                sf = CylindricalFrame(frame.center_xy_fn, frame.z_coords[zs:ze], frame.theta_coords, frame.r_coords)
                bz0, bz1, by0, by1, bx0, bx1 = sf.bounding_box_zyx(pad=4)
                cbox = ct_vol.read_box(bz0, bz1, by0, by1, bx0, bx1)
                cc = sf.resample_volume(cbox, (bz0, by0, bx0), order=1)
                axial_zr[zs:ze] = cc[:, 128, :]
                zz, tt = np.meshgrid(np.arange(ze - zs, dtype=np.float64), np.arange(ntheta, dtype=np.float64), indexing="ij")
                rr_gt = np.where(np.isfinite(gt_kzt[3, zs:ze]), gt_kzt[3, zs:ze], sol[3, zs:ze])
                rr_sl = sol[3, zs:ze]
                flat_gt[zs:ze] = map_coordinates(cc, np.stack([zz, tt, rr_gt], axis=0), order=1, mode="nearest")
                flat_sl[zs:ze] = map_coordinates(cc, np.stack([zz, tt, rr_sl], axis=0), order=1, mode="nearest")
                del cbox, cc
            np.savez_compressed(
                args.save_arrays,
                sol=sol.astype(np.float32),
                gt=gt_kzt.astype(np.float32),
                axial_zr=axial_zr,
                flat_gt=flat_gt,
                flat_sl=flat_sl,
                tiles_z=np.asarray(s_stats["tiles_z"], dtype=np.int32),
            )

        metrics = {
            "mode": args.mode,
            "solver": "streaming_tiled_z",
            "volume_shape_ztr": list(frame.shape),
            "z_range": [z0, z1],
            "r_range": [r0, r1],
            "height_mm": round(frame.shape[0] * 9.362 / 1000.0, 2),
            "scale_vs_v030": round(frame.shape[0] / 48.0, 2),
            "d_min_used": d_min,
            "d_max_used": d_max,
            "peak_rss_mb": peak_rss,
            "streaming_stats": s_stats,
            "io_s": s_stats["io_s"],
            "solve_s": s_stats["solve_s"],
            "wall_s": s_stats["wall_s"],
            "slices_per_s": s_stats["slices_per_s"],
            "exported_tifxyz_dir": str(exp_dir.relative_to(ROOT)),
            "vc_reader_audit": {
                "all_valid": all(a["valid"] for a in audits),
                "num_meshes": len(audits),
                "has_mask": all(a["has_mask"] for a in audits),
                "max_abs_scale_dev_col": max(abs(a["scale_dev_col"]) for a in audits if a["scale_dev_col"] is not None),
                "max_abs_scale_dev_row": max(abs(a["scale_dev_row"]) for a in audits if a["scale_dev_row"] is not None),
            },
            **evaluate_vs_gt(sol, gt_kzt, nat_drop_mask=nat_mask),
        }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
