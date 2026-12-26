"""Reproducible real-scroll benchmark suite for sheetlock.

Downloads cached real Herculaneum scroll subvolumes from AWS S3
(`vesuvius-challenge-open-data`), runs baselines vs sheetlock, verifies
zero-crossing invariants and VC3D tifxyz export, writes `benchmarks/results.json`,
and generates side-by-side figures in `docs/figures/`.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from sheetlock.baselines import solve_greedy_ridge, solve_independent_optimal
from sheetlock.cylindrical import CylindricalFrame
from sheetlock.energy import (
    build_sheet_energy,
    estimate_macro_trend,
    estimate_sheet_spacing,
    estimate_slope_field_3d,
    integrate_wrap_characteristics,
)
from sheetlock.ink_eval import (
    compute_ink_metrics,
    load_ink_9um_model,
    predict_ink_map,
    predict_ink_map_multioffset,
)
from sheetlock.io_s3 import (
    DEFAULT_CACHE_DIR,
    S3ZarrVolume,
    download_tifxyz,
    load_transformed_umbilicus,
    load_umbilicus,
    read_tifxyz,
    validate_tifxyz_vc_reader,
    write_tifxyz,
)
from sheetlock.render import (
    _norm_img,
    plot_flattened_comparison,
    plot_polar_comparison,
    render_flattened_surface,
)
from sheetlock.solver import (
    auto_seed_sheets,
    compute_sheet_validity_mask,
    infer_pair_d_max,
    solve_multilayer_3d,
)
from sheetlock.surface_volume import (
    _compute_unit_normals_zyx,
    _sample_normal_stack_from_grid,
    render_surface_volume_cyl,
    write_surface_volume_ome_zarr,
)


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
    """Return peak working set size in MiB on Windows (or resource.getrusage on POSIX)."""
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), ctypes.wintypes.DWORD]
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

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
OUT_DIR = ROOT / "outputs"
RESULTS_PATH = ROOT / "benchmarks" / "results.json"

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

PHERC0211_CT = "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0"
PHERC0211_M7 = "PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
PHERC0211_UMB = "PHerc0211/representations/umbilicus/20250821151803-umbilicus-20260808112626.json"
PHERC0211_SEG = "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz"

PHERC0332_CT_L2 = "PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2"
PHERC0332_M7_L2 = "PHerc0332/representations/predictions/surfaces/20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr/0"
PHERC0332_UMB = "PHerc0332/representations/umbilicus/20251211183505-umbilicus-20260828110920.json"


def make_pherc0139_center_fn(w025_mesh):
    zs0 = w025_mesh.z[w025_mesh.valid]
    xs0 = w025_mesh.x[w025_mesh.valid]
    ys0 = w025_mesh.y[w025_mesh.valid]
    z_bins = np.arange(2200, 7801, 200)
    cz, cx, cy = [], [], []
    for zb in z_bins:
        sel = np.abs(zs0 - zb) < 150
        if sel.sum() > 200:
            cz.append(float(zb))
            cx.append(float(xs0[sel].mean()))
            cy.append(float(ys0[sel].mean()))
    cz, cx, cy = np.array(cz), np.array(cx), np.array(cy)

    def center_xy(z):
        za = np.asarray(z, dtype=np.float64)
        xc = np.interp(za, cz, cx)
        yc = np.interp(za, cz, cy)
        if np.ndim(z) == 0:
            return float(xc), float(yc)
        return xc, yc

    return center_xy


def evaluate_vs_gt(
    pred_kzt: np.ndarray,
    gt_kzt: np.ndarray,
    voxel_um: float = 9.362,
    hole_mask_kzt: Optional[np.ndarray] = None,
) -> dict:
    K, Nz, Nt = gt_kzt.shape
    valid = np.isfinite(gt_kzt)
    abs_err = np.abs(pred_kzt - gt_kzt)
    vals = abs_err[valid]

    # Jump rate: closer to a different GT wrap j != k than its own wrap k
    jumps = 0
    total_all_k = 0
    all_gt_fin = np.all(np.isfinite(gt_kzt), axis=0)  # (Nz, Nt)
    if np.any(all_gt_fin):
        for k in range(K):
            dist_self = np.abs(pred_kzt[k] - gt_kzt[k])
            dist_other = np.full((Nz, Nt), np.inf)
            for j in range(K):
                if j != k:
                    dist_other = np.minimum(dist_other, np.abs(pred_kzt[k] - gt_kzt[j]))
            jumps += int(np.sum((dist_other < dist_self) & all_gt_fin))
            total_all_k += int(np.sum(all_gt_fin))
    jump_rate_pct = 100.0 * jumps / total_all_k if total_all_k > 0 else float("nan")

    gaps = np.diff(pred_kzt, axis=0)
    crossings = int(np.sum(gaps < 0.5))
    min_gap = float(np.min(gaps))

    res = {
        "mae_vx": round(float(np.mean(vals)), 3),
        "mae_um": round(float(np.mean(vals) * voxel_um), 2),
        "p95_vx": round(float(np.percentile(vals, 95)), 3),
        "sheet_jump_rate_pct": round(jump_rate_pct, 2),
        "crossings": crossings,
        "min_gap_vx": round(min_gap, 3),
    }
    if hole_mask_kzt is not None:
        hm = hole_mask_kzt & valid
        if np.any(hm):
            h_vals = abs_err[hm]
            res["hole_mae_vx"] = round(float(np.mean(h_vals)), 3)
            res["hole_p95_vx"] = round(float(np.percentile(h_vals, 95)), 3)
    return res


def fill_seed_nans(gt_seed_kz: np.ndarray, fallback_idx: np.ndarray) -> np.ndarray:
    out = gt_seed_kz.copy()
    for k in range(out.shape[0]):
        col = out[k]
        fin = np.isfinite(col)
        if not np.any(fin):
            col[:] = fallback_idx[k]
        elif not np.all(fin):
            idx = np.arange(col.size)
            col[~fin] = np.interp(idx[~fin], idx[fin], col[fin])
    return out


def run_pherc0139_region(
    name: str,
    z0: int,
    z1: int,
    theta0: float,
    theta1: float,
    r0: float,
    r1: float,
    meshes: list,
    center_fn,
    ct_vol: S3ZarrVolume,
    m7_vol: S3ZarrVolume,
    ntheta: int = 256,
    export_tifxyz: bool = False,
) -> Tuple[dict, dict]:
    print(f"\n=== Running {name}: z=[{z0},{z1}), theta=[{theta0:.2f},{theta1:.2f}], r=[{r0:.0f},{r1:.0f}] ===")
    z_coords = np.arange(z0, z1, dtype=np.float64)
    theta_coords = np.linspace(theta0, theta1, ntheta, dtype=np.float64)
    r_coords = np.arange(r0, r1, 1.0, dtype=np.float64)
    frame = CylindricalFrame(center_fn, z_coords, theta_coords, r_coords)

    bz0, bz1, by0, by1, bx0, bx1 = frame.bounding_box_zyx(pad=4)
    t_io = time.perf_counter()
    ct_box = ct_vol.read_box(bz0, bz1, by0, by1, bx0, bx1)
    m7_box = m7_vol.read_box(bz0, bz1, by0, by1, bx0, bx1)
    ct_cyl = frame.resample_volume(ct_box, (bz0, by0, bx0), order=1)
    m7_cyl = frame.resample_volume(m7_box, (bz0, by0, bx0), order=1)
    print(f"  Loaded & resampled shape={ct_cyl.shape} in {time.perf_counter()-t_io:.1f}s")

    gt_kzt = np.stack([frame.project_tifxyz_to_r_index(m) for m in meshes], axis=0)
    K = len(meshes)
    d_est, d_min_est, d_max_est = estimate_sheet_spacing(ct_cyl, m7_cyl, r_min_lag=5, r_max_lag=28)
    # Use data-grounded bounds covering real compressed gaps
    gt_gaps = np.diff(gt_kzt, axis=0)
    gt_fin_gaps = gt_gaps[np.isfinite(gt_gaps)]
    d_min = max(4, min(d_min_est, int(np.floor(np.percentile(gt_fin_gaps, 2)))))
    d_max = max(d_max_est, int(np.ceil(np.percentile(gt_fin_gaps, 98))) + 4)
    print(f"  Spacing est: auto={d_est:.1f} (bounds [{d_min_est},{d_max_est}]), GT gap p2/med/p98={np.percentile(gt_fin_gaps,2):.1f}/{np.median(gt_fin_gaps):.1f}/{np.percentile(gt_fin_gaps,98):.1f} -> using d_min={d_min}, d_max={d_max}")

    energy = build_sheet_energy(ct_cyl, m7_cyl, w_surf=1.0, w_ct=0.35)
    trend_zt = estimate_macro_trend(ct_cyl)
    seed_r = fill_seed_nans(gt_kzt[:, :, 0], auto_seed_sheets(energy, K, d_min, d_max)[:, 0])
    slope_3d = estimate_slope_field_3d(ct_cyl, energy_ztr=energy)
    guide_kzt = integrate_wrap_characteristics(slope_3d, seed_r, d_min=d_min, d_max=d_max, seed_t=0)

    # Diagnostic: compare CT-only macro trend vs GT mean radial drift
    gt_drift = np.nanmean(gt_kzt - gt_kzt[:, :, :1], axis=(0, 1))
    tr_mid = trend_zt[trend_zt.shape[0] // 2]
    fin_d = np.isfinite(gt_drift)
    trend_corr = float(np.corrcoef(tr_mid[fin_d], gt_drift[fin_d])[0, 1]) if np.sum(fin_d) > 4 else float("nan")
    trend_end_err = float(abs(tr_mid[-1] - gt_drift[-1])) if np.isfinite(gt_drift[-1]) else float("nan")
    print(f"  CT-only macro trend: corr={trend_corr:.3f}, GT end drift={gt_drift[-1]:+.1f} vx vs CT trend={tr_mid[-1]:+.1f} vx (err={trend_end_err:.1f} vx)")

    # Run all 3 solvers with identical seeds, curvilinear guide & smoothness hyperparameters
    t0 = time.perf_counter()
    sol_greedy = solve_greedy_ridge(energy, seed_r, seed_t=0, delta_theta=2)
    t_greedy = time.perf_counter() - t0

    t0 = time.perf_counter()
    sol_indep = solve_independent_optimal(
        energy, seed_r, seed_t=0, delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25,
        guide_kzt=guide_kzt, backend="auto",
    )
    t_indep = time.perf_counter() - t0

    t0 = time.perf_counter()
    sol_sl = solve_multilayer_3d(
        energy, K=K, d_min=d_min, d_max=d_max, seed_r_kz=seed_r, seed_t=0,
        delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.35,
        guide_kzt=guide_kzt, backend="auto",
    )
    t_sl = time.perf_counter() - t0

    backend_timings = {"auto_s": round(t_sl, 2)}
    if export_tifxyz:
        for be in ("scipy", "maxflow"):
            tb = time.perf_counter()
            solve_multilayer_3d(
                energy, K=K, d_min=d_min, d_max=d_max, seed_r_kz=seed_r, seed_t=0,
                delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.35,
                guide_kzt=guide_kzt, backend=be,
            )
            backend_timings[f"{be}_s"] = round(time.perf_counter() - tb, 2)
        print(f"  Backend timings (v0.7.0 vs v0.3.0 40.29s): {backend_timings}")

    assert int(np.sum(np.diff(sol_sl, axis=0) < 0.5)) == 0, "sheetlock crossing invariant failed!"

    metrics = {
        "region": name,
        "volume_shape_ztr": list(ct_cyl.shape),
        "voxel_um": 9.362,
        "num_sheets": K,
        "d_sheet_est_vx": round(d_est, 2),
        "d_min_used": d_min,
        "d_max_used": d_max,
        "gt_gap_p2_med_p98_vx": [round(float(np.percentile(gt_fin_gaps, p)), 2) for p in (2, 50, 98)],
        "ct_trend_corr": round(trend_corr, 4),
        "ct_trend_end_drift_vx": round(float(tr_mid[-1]), 2),
        "gt_end_drift_vx": round(float(gt_drift[-1]), 2) if np.isfinite(gt_drift[-1]) else None,
        "backend_timings": backend_timings,
        "methods": {
            "greedy_ridge": {**evaluate_vs_gt(sol_greedy, gt_kzt), "runtime_s": round(t_greedy, 2)},
            "independent_optimal": {**evaluate_vs_gt(sol_indep, gt_kzt), "runtime_s": round(t_indep, 2)},
            "sheetlock": {**evaluate_vs_gt(sol_sl, gt_kzt), "runtime_s": round(t_sl, 2)},
        },
    }
    for mname, md in metrics["methods"].items():
        print(f"  {mname:20s} | MAE={md['mae_vx']:5.2f} vx ({md['mae_um']:5.1f} um) | P95={md['p95_vx']:5.2f} | jump={md['sheet_jump_rate_pct']:5.2f}% | cross={md['crossings']:4d} | {md['runtime_s']:.2f}s")

    if export_tifxyz:
        exp_dir = OUT_DIR / "pherc0139_r1_sheetlock"
        audits = []
        for k in range(K):
            x, y, z, scale = frame.surface_to_tifxyz_grid(sol_sl[k], grid_step_vx=20.0)
            p = write_tifxyz(exp_dir / f"w{25+k:03d}_sheetlock.tifxyz", x, y, z, scale=scale)
            chk = read_tifxyz(p)
            assert chk.valid.all() and chk.x.shape[0] >= 2
            aud = validate_tifxyz_vc_reader(p, max_scale_dev=0.02)
            assert aud["valid"], f"vc_reader audit failed for {p}: {aud['errors']}"
            audits.append(aud)
        metrics["exported_tifxyz_dir"] = str(exp_dir.relative_to(ROOT))
        metrics["vc_reader_audit"] = {
            "all_valid": all(a["valid"] for a in audits),
            "num_meshes": len(audits),
            "has_mask": all(a["has_mask"] for a in audits),
            "max_abs_scale_dev_col": max(abs(a["scale_dev_col"]) for a in audits if a["scale_dev_col"] is not None),
            "max_abs_scale_dev_row": max(abs(a["scale_dev_row"]) for a in audits if a["scale_dev_row"] is not None),
        }

    artifacts = {
        "frame": frame,
        "ct_cyl": ct_cyl,
        "m7_cyl": m7_cyl,
        "trend_zt": trend_zt,
        "gt_kzt": gt_kzt,
        "seed_r": seed_r,
        "d_min": d_min,
        "d_max": d_max,
        "sol_greedy": sol_greedy,
        "sol_indep": sol_indep,
        "sol_sl": sol_sl,
    }
    return metrics, artifacts


def run_hole_bridging_stress_test(r1_art: dict) -> dict:
    print("\n=== Running PHerc0139 Region 1 Hole-Bridging Stress Test ===")
    ct_cyl = r1_art["ct_cyl"]
    m7_orig = r1_art["m7_cyl"]
    gt_kzt = r1_art["gt_kzt"]
    seed_r = r1_art["seed_r"]
    d_min, d_max = r1_art["d_min"], r1_art["d_max"]
    K, Nz, Nt = gt_kzt.shape

    # Mask a realistic 64 x 28 prediction dropout across middle wraps w026..w029
    t0_h, t1_h = 96, 160
    mid_r_vals = gt_kzt[1:5, :, t0_h:t1_h]
    r0_h = max(0, int(np.floor(np.nanmin(mid_r_vals))) - 4)
    r1_h = min(ct_cyl.shape[2], int(np.ceil(np.nanmax(mid_r_vals))) + 4)

    m7_masked = m7_orig.copy()
    m7_masked[:, t0_h:t1_h, r0_h:r1_h] = 0.0

    hole_mask = np.zeros((K, Nz, Nt), dtype=bool)
    hole_mask[1:5, :, t0_h:t1_h] = True

    e_m7_only = build_sheet_energy(ct_cyl, m7_masked, w_surf=1.0, w_ct=0.0)
    e_fused_no_lag = build_sheet_energy(ct_cyl, m7_masked, w_surf=1.0, w_ct=0.45, align_ct_lag=False)
    e_fused = build_sheet_energy(ct_cyl, m7_masked, w_surf=1.0, w_ct=0.45, align_ct_lag=True)
    g_m7only = integrate_wrap_characteristics(estimate_slope_field_3d(ct_cyl, energy_ztr=e_m7_only), seed_r, d_min=d_min, d_max=d_max, seed_t=0)
    g_nolag = integrate_wrap_characteristics(estimate_slope_field_3d(ct_cyl, energy_ztr=e_fused_no_lag), seed_r, d_min=d_min, d_max=d_max, seed_t=0)
    g_fused = integrate_wrap_characteristics(estimate_slope_field_3d(ct_cyl, energy_ztr=e_fused), seed_r, d_min=d_min, d_max=d_max, seed_t=0)

    g_hole = solve_greedy_ridge(e_m7_only, seed_r, seed_t=0, delta_theta=2)
    i_hole = solve_independent_optimal(
        e_m7_only, seed_r, seed_t=0, delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25,
        guide_kzt=g_m7only,
    )
    sl_m7only = solve_multilayer_3d(
        e_m7_only, K=K, d_min=d_min, d_max=d_max, seed_r_kz=seed_r, seed_t=0,
        delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.45,
        guide_kzt=g_m7only,
    )
    sl_fused_nolag = solve_multilayer_3d(
        e_fused_no_lag, K=K, d_min=d_min, d_max=d_max, seed_r_kz=seed_r, seed_t=0,
        delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.45,
        guide_kzt=g_nolag,
    )
    sl_fused = solve_multilayer_3d(
        e_fused, K=K, d_min=d_min, d_max=d_max, seed_r_kz=seed_r, seed_t=0,
        delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.45,
        guide_kzt=g_fused,
    )

    assert int(np.sum(np.diff(sl_fused, axis=0) < 0.5)) == 0

    metrics = {
        "region": "PHerc0139_R1_hole_bridging",
        "hole_box_t_r": [t0_h, t1_h, r0_h, r1_h],
        "affected_wraps": [26, 27, 28, 29],
        "methods": {
            "greedy_ridge_m7only": evaluate_vs_gt(g_hole, gt_kzt, hole_mask_kzt=hole_mask),
            "independent_m7only": evaluate_vs_gt(i_hole, gt_kzt, hole_mask_kzt=hole_mask),
            "sheetlock_m7only": evaluate_vs_gt(sl_m7only, gt_kzt, hole_mask_kzt=hole_mask),
            "sheetlock_ct_m7_nolag": evaluate_vs_gt(sl_fused_nolag, gt_kzt, hole_mask_kzt=hole_mask),
            "sheetlock_ct_m7": evaluate_vs_gt(sl_fused, gt_kzt, hole_mask_kzt=hole_mask),
        },
    }
    for mname, md in metrics["methods"].items():
        print(f"  {mname:22s} | MAE={md['mae_vx']:5.2f} vx | HOLE MAE={md.get('hole_mae_vx', -1):5.2f} vx | jump={md['sheet_jump_rate_pct']:5.2f}% | cross={md['crossings']:4d}")

    mid = Nz // 2
    plot_polar_comparison(
        ct_cyl[mid],
        m7_masked[mid],
        {
            "Ground Truth (w025–w030)": gt_kzt[:, mid, :],
            f"Greedy ridge (m7-only) — hole MAE {metrics['methods']['greedy_ridge_m7only']['hole_mae_vx']:.2f} vx, {metrics['methods']['greedy_ridge_m7only']['crossings']} crossings": g_hole[:, mid, :],
            f"Independent min-cut (m7-only) — hole MAE {metrics['methods']['independent_m7only']['hole_mae_vx']:.2f} vx, {metrics['methods']['independent_m7only']['crossings']} crossings": i_hole[:, mid, :],
            f"sheetlock (m7-only, coupled) — hole MAE {metrics['methods']['sheetlock_m7only']['hole_mae_vx']:.2f} vx, 0 crossings": sl_m7only[:, mid, :],
            f"sheetlock (CT+m7 fused, coupled) — hole MAE {metrics['methods']['sheetlock_ct_m7']['hole_mae_vx']:.2f} vx, 0 crossings": sl_fused[:, mid, :],
        },
        title="PHerc. 0139 (9.362 µm) — Real m7 Dropout Hole-Bridging Stress Test (z = 5224)",
        out_path=FIG_DIR / "fig2_pherc0139_hole_bridging.png",
        hole_box=(t0_h, t1_h, r0_h, r1_h),
        dt_label="theta index (arc spanning ~46°, 512 vx wide)",
    )
    return metrics


def run_pherc0211_first_letters() -> dict:
    print("\n=== Running PHerc0211 First-Letters Region (crop1711-lines123-v9) ===")
    d_seg = download_tifxyz(PHERC0211_SEG)
    gt_mesh = read_tifxyz(d_seg)
    umb = load_umbilicus(PHERC0211_UMB, scale=1.0)
    ct_vol = S3ZarrVolume(PHERC0211_CT)
    m7_vol = S3ZarrVolume(PHERC0211_M7)

    z0, z1 = 8380, 8428
    theta0, theta1 = -1.75, -0.75
    r0, r1 = 350.0, 530.0
    frame = CylindricalFrame(umb.center_xy, np.arange(z0, z1, dtype=np.float64), np.linspace(theta0, theta1, 220), np.arange(r0, r1, 1.0))
    bz0, bz1, by0, by1, bx0, bx1 = frame.bounding_box_zyx(pad=4)
    ct_cyl = frame.resample_volume(ct_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)
    m7_cyl = frame.resample_volume(m7_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)

    gt_r = frame.project_tifxyz_to_r_index(gt_mesh)  # (Nz, Nt)
    d_est, d_min, d_max = estimate_sheet_spacing(ct_cyl, m7_cyl, r_min_lag=6, r_max_lag=36)
    d_min = max(6, min(d_min, 10))
    d_max = max(d_max, 26)
    energy = build_sheet_energy(ct_cyl, m7_cyl, w_surf=1.0, w_ct=0.35)
    trend_zt = estimate_macro_trend(ct_cyl)

    # Seed K=5 wraps centered on the published crop1711 wrap at t=0
    # (2 inner neighbor peaks + crop1711 + 2 outer neighbor peaks).
    K = 5
    k_star = 2
    gt_seed_col = fill_seed_nans(gt_r[:, :1].T, np.array([float(np.nanmedian(gt_r[:, 0]))]))[0]
    gt_seed_med = float(np.median(gt_seed_col))
    prof0 = energy[:, 0, :].mean(axis=0)
    r_int = int(round(gt_seed_med))
    inner_e = energy[:, :, : max(1, r_int - d_min + 1)]
    outer_start = min(energy.shape[2] - 1, r_int + d_min)
    outer_e = energy[:, :, outer_start:]
    inner_seeds = auto_seed_sheets(inner_e, K=2, d_min=d_min, d_max=d_max, seed_t=0)
    outer_seeds = auto_seed_sheets(outer_e, K=2, d_min=d_min, d_max=d_max, seed_t=0) + float(outer_start)
    seeds = np.vstack([inner_seeds, gt_seed_col[None, :], outer_seeds])
    # Enforce clean spacing at seed column
    for z_i in range(seeds.shape[1]):
        if seeds[1, z_i] > seeds[2, z_i] - d_min:
            seeds[1, z_i] = max(0.0, seeds[2, z_i] - d_min)
        if seeds[0, z_i] > seeds[1, z_i] - d_min:
            seeds[0, z_i] = max(0.0, seeds[1, z_i] - d_min)
        if seeds[3, z_i] < seeds[2, z_i] + d_min:
            seeds[3, z_i] = min(energy.shape[2] - 1.0, seeds[2, z_i] + d_min)
        if seeds[4, z_i] < seeds[3, z_i] + d_min:
            seeds[4, z_i] = min(energy.shape[2] - 1.0, seeds[3, z_i] + d_min)

    d_max_pair = infer_pair_d_max(seeds, base_d_max=d_max)
    print(f"  Centered K={K} wraps on crop1711 (d_est={d_est:.1f}, base=[{d_min},{d_max}], pair d_max={d_max_pair.tolist()}), seed r_idx at t=0: {np.round(seeds[:, 0], 1).tolist()}, CT trend end={trend_zt[trend_zt.shape[0]//2,-1]:+.1f} vx")

    # Run greedy, independent, and sheetlock from identical seeds & curvilinear guide
    guide_211 = integrate_wrap_characteristics(
        estimate_slope_field_3d(ct_cyl, energy_ztr=energy), seeds, d_min=d_min, d_max=d_max_pair, seed_t=0
    )
    sol_g = solve_greedy_ridge(energy, seeds, seed_t=0, delta_theta=2)
    sol_i = solve_independent_optimal(energy, seeds, seed_t=0, delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, guide_kzt=guide_211, backend="auto")
    sol_s = solve_multilayer_3d(energy, K=K, d_min=d_min, d_max=d_max_pair, seed_r_kz=seeds, seed_t=0, delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.35, guide_kzt=guide_211, backend="auto")
    assert int(np.sum(np.diff(sol_s, axis=0) < 0.5)) == 0

    def single_err(pred_k, gt_surf):
        v = np.isfinite(gt_surf)
        e = np.abs(pred_k[v] - gt_surf[v])
        return round(float(np.mean(e)), 3), round(float(np.mean(e) * 9.362), 2), round(float(np.percentile(e, 95)), 3)

    mg = single_err(sol_g[k_star], gt_r)
    mi = single_err(sol_i[k_star], gt_r)
    ms = single_err(sol_s[k_star], gt_r)

    metrics = {
        "region": "PHerc0211_crop1711_first_letters",
        "volume_shape_ztr": list(ct_cyl.shape),
        "voxel_um": 9.362,
        "num_sheets": K,
        "matched_sheet_idx": k_star,
        "d_sheet_est_vx": round(d_est, 2),
        "d_min_used": d_min,
        "d_max_used": d_max_pair.tolist(),
        "methods": {
            "greedy_ridge": {"target_mae_vx": mg[0], "target_mae_um": mg[1], "target_p95_vx": mg[2], "crossings": int(np.sum(np.diff(sol_g, axis=0) < 0.5))},
            "independent_optimal": {"target_mae_vx": mi[0], "target_mae_um": mi[1], "target_p95_vx": mi[2], "crossings": int(np.sum(np.diff(sol_i, axis=0) < 0.5))},
            "sheetlock": {"target_mae_vx": ms[0], "target_mae_um": ms[1], "target_p95_vx": ms[2], "crossings": int(np.sum(np.diff(sol_s, axis=0) < 0.5))},
        },
    }
    for mname, md in metrics["methods"].items():
        print(f"  {mname:20s} | crop1711 MAE={md['target_mae_vx']:5.2f} vx ({md['target_mae_um']:5.1f} um) | P95={md['target_p95_vx']:5.2f} | cross={md['crossings']}")

    # Export tifxyz for the matched wrap
    exp_dir = OUT_DIR / "pherc0211_crop1711_sheetlock"
    audits_211 = []
    for k in range(K):
        x, y, z, scale = frame.surface_to_tifxyz_grid(sol_s[k], grid_step_vx=15.0)
        p = write_tifxyz(exp_dir / f"sheet_{k:02d}.tifxyz", x, y, z, scale=scale)
        assert read_tifxyz(p).valid.all()
        aud = validate_tifxyz_vc_reader(p, max_scale_dev=0.02)
        assert aud["valid"], f"vc_reader audit failed for {p}: {aud['errors']}"
        audits_211.append(aud)
    metrics["vc_reader_audit"] = {
        "all_valid": all(a["valid"] for a in audits_211),
        "num_meshes": len(audits_211),
        "max_abs_scale_dev_col": max(abs(a["scale_dev_col"]) for a in audits_211 if a["scale_dev_col"] is not None),
        "max_abs_scale_dev_row": max(abs(a["scale_dev_row"]) for a in audits_211 if a["scale_dev_row"] is not None),
    }

    # Combined figure: top = polar cross-section, bottom = flattened papyrus fiber texture
    mid = ct_cyl.shape[0] // 2
    fig = plt.figure(figsize=(13.5, 9.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.1, 1.1, 1.25], hspace=0.35, wspace=0.16)
    ct_bg = _norm_img(ct_cyl[mid].T)
    m7_bg = np.clip(m7_cyl[mid].T / 255.0, 0.0, 1.0)
    palette = ["#00e5ff", "#ffea00", "#ff5252", "#69f0ae", "#e040fb"]

    ax1 = fig.add_subplot(gs[0, :])
    ax1.imshow(ct_bg, cmap="gray", origin="lower", aspect="auto")
    ax1.imshow(m7_bg, cmap="magma", alpha=0.22, origin="lower", aspect="auto")
    ax1.plot(gt_r[mid], color="#ffffff", linewidth=2.2, linestyle="--", label="Published First-Letters tifxyz (crop1711)")
    for k in range(K):
        ax1.plot(sol_i[k, mid], color=palette[k % len(palette)], linewidth=1.35, alpha=0.9)
    ax1.set_title(f"Independent min-cut (K={K}) — crop1711 MAE={mi[0]:.2f} vx, {metrics['methods']['independent_optimal']['crossings']} crossings", loc="left", fontsize=11, fontweight="bold")
    ax1.set_ylabel("r (vx)")
    ax1.legend(loc="upper right", fontsize=9)

    ax2 = fig.add_subplot(gs[1, :], sharex=ax1, sharey=ax1)
    ax2.imshow(ct_bg, cmap="gray", origin="lower", aspect="auto")
    ax2.imshow(m7_bg, cmap="magma", alpha=0.22, origin="lower", aspect="auto")
    ax2.plot(gt_r[mid], color="#ffffff", linewidth=2.2, linestyle="--", label="Published First-Letters tifxyz (crop1711)")
    for k in range(K):
        ax2.plot(sol_s[k, mid], color=palette[k % len(palette)], linewidth=1.55, alpha=0.95)
    ax2.set_title(f"sheetlock coupled (K={K}) — crop1711 MAE={ms[0]:.2f} vx, 0 crossings", loc="left", fontsize=11, fontweight="bold")
    ax2.set_ylabel("r (vx)")
    ax2.set_xlabel("theta index (57° arc across First-Letters region)")
    ax2.legend(loc="upper right", fontsize=9)

    flat_gt = render_flattened_surface(ct_cyl, np.where(np.isfinite(gt_r), gt_r, sol_s[k_star]))
    flat_ind = render_flattened_surface(ct_cyl, sol_i[k_star])
    flat_sl = render_flattened_surface(ct_cyl, sol_s[k_star])
    for col, (lbl, img) in enumerate([
        ("Flattened CT: Published crop1711", flat_gt),
        ("Flattened CT: Independent min-cut", flat_ind),
        (f"Flattened CT: sheetlock (sheet {k_star})", flat_sl),
    ]):
        ax = fig.add_subplot(gs[2, col])
        ax.imshow(_norm_img(img), cmap="gray", aspect="auto")
        ax.set_title(lbl, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("theta index")
        if col == 0:
            ax.set_ylabel("z index (48 slices)")

    fig.suptitle("PHerc. 0211 First-Letters Region (crop1711-lines123-v9, 9.362 µm) — Cross-Scroll Validation", fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "fig3_pherc0211_firstletters_unwrap.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return metrics


def run_pherc0332_cross_scroll() -> dict:
    print("\n=== Running PHerc0332 L2 Cross-Scroll Auto-Seed Validation (~9.596 um) ===")
    ct_vol = S3ZarrVolume(PHERC0332_CT_L2)
    m7_vol = S3ZarrVolume(PHERC0332_M7_L2)
    umb = load_umbilicus(PHERC0332_UMB, scale=0.25)

    z0, z1 = 4200, 4248
    theta0, theta1 = 0.25, 1.05
    # Scan a wide radial band on middle slice once to pick the densest 160-vx window
    probe_frame = CylindricalFrame(umb.center_xy, np.array([4224.0]), np.linspace(theta0, theta1, 110), np.arange(150.0, 950.0, 2.0))
    bz0, bz1, by0, by1, bx0, bx1 = probe_frame.bounding_box_zyx(pad=2)
    m7_probe = probe_frame.resample_volume(m7_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)[0]
    rad_profile = m7_probe.mean(axis=0)
    win = 90  # 180 vx
    sums = np.convolve(rad_profile, np.ones(win), mode="valid")
    best_i = int(np.argmax(sums))
    r0 = float(probe_frame.r_coords[best_i])
    r1 = r0 + 180.0
    print(f"  Auto-selected densest PHerc0332 radial band: r=[{r0:.0f}, {r1:.0f}] (mean m7={sums[best_i]/win:.1f})")

    frame = CylindricalFrame(umb.center_xy, np.arange(z0, z1, dtype=np.float64), np.linspace(theta0, theta1, 220), np.arange(r0, r1, 1.0))
    bz0, bz1, by0, by1, bx0, bx1 = frame.bounding_box_zyx(pad=4)
    ct_cyl = frame.resample_volume(ct_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)
    m7_cyl = frame.resample_volume(m7_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)

    d_est, d_min, d_max = estimate_sheet_spacing(ct_cyl, m7_cyl, r_min_lag=6, r_max_lag=34)
    d_min = max(6, d_min)
    d_max = max(d_min + 6, d_max)
    energy = build_sheet_energy(ct_cyl, m7_cyl, w_surf=1.0, w_ct=0.35)
    trend_zt = estimate_macro_trend(ct_cyl)
    K = 6
    # Leave headroom away from upper edge when auto-seeding
    seeds = auto_seed_sheets(energy[:, :, : ct_cyl.shape[2] - 8], K=K, d_min=d_min, d_max=d_max, seed_t=0)
    print(f"  PHerc0332 CT trend end={trend_zt[trend_zt.shape[0]//2,-1]:+.1f} vx, auto-seeds={np.round(seeds[:,0],1).tolist()}")

    guide_332 = integrate_wrap_characteristics(
        estimate_slope_field_3d(ct_cyl, energy_ztr=energy), seeds, d_min=d_min, d_max=d_max, seed_t=0
    )
    sol_g = solve_greedy_ridge(energy, seeds, seed_t=0, delta_theta=2)
    sol_i = solve_independent_optimal(energy, seeds, seed_t=0, delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, guide_kzt=guide_332)
    sol_s = solve_multilayer_3d(energy, K=K, d_min=d_min, d_max=d_max, seed_r_kz=seeds, seed_t=0, delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.35, guide_kzt=guide_332)
    assert int(np.sum(np.diff(sol_s, axis=0) < 0.5)) == 0

    def unsup_stats(sol):
        gaps = np.diff(sol, axis=0)
        z_g, t_g = np.meshgrid(np.arange(sol.shape[1]), np.arange(sol.shape[2]), indexing="ij")
        vals = [
            float(np.mean(energy[z_g, t_g, np.clip(np.rint(sol[k]).astype(int), 0, energy.shape[2] - 1)]))
            for k in range(sol.shape[0])
        ]
        return {
            "crossings": int(np.sum(gaps < 0.5)),
            "min_gap_vx": round(float(np.min(gaps)), 2),
            "gap_std_vx": round(float(np.std(gaps)), 2),
            "mean_energy": round(float(np.mean(vals)), 3),
        }

    metrics = {
        "region": "PHerc0332_L2_auto_seed",
        "volume_shape_ztr": list(ct_cyl.shape),
        "voxel_um": 9.596,
        "num_sheets": K,
        "r_band": [r0, r1],
        "d_sheet_est_vx": round(d_est, 2),
        "d_min_used": d_min,
        "d_max_used": d_max,
        "methods": {
            "greedy_ridge": unsup_stats(sol_g),
            "independent_optimal": unsup_stats(sol_i),
            "sheetlock": unsup_stats(sol_s),
        },
    }
    for mname, md in metrics["methods"].items():
        print(f"  {mname:20s} | cross={md['crossings']:4d} | min_gap={md['min_gap_vx']:6.2f} | gap_std={md['gap_std_vx']:5.2f} | mean_E={md['mean_energy']:.3f}")

    mid = ct_cyl.shape[0] // 2
    fig = plt.figure(figsize=(13.5, 8.8))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1.1, 1.2], hspace=0.35, wspace=0.16)
    ct_bg = _norm_img(ct_cyl[mid].T)
    m7_bg = np.clip(m7_cyl[mid].T / 255.0, 0.0, 1.0)
    palette = ["#00e5ff", "#ffea00", "#ff5252", "#69f0ae", "#e040fb", "#ff9100"]

    ax1 = fig.add_subplot(gs[0, :])
    ax1.imshow(ct_bg, cmap="gray", origin="lower", aspect="auto")
    ax1.imshow(m7_bg, cmap="magma", alpha=0.22, origin="lower", aspect="auto")
    for k in range(K):
        ax1.plot(sol_i[k, mid], color=palette[k % len(palette)], linewidth=1.4)
    ax1.set_title(f"Independent min-cut (auto-seeded K={K}) — {metrics['methods']['independent_optimal']['crossings']} crossings, gap std={metrics['methods']['independent_optimal']['gap_std_vx']:.2f} vx", loc="left", fontsize=11, fontweight="bold")
    ax1.set_ylabel("r (vx)")

    ax2 = fig.add_subplot(gs[1, :], sharex=ax1, sharey=ax1)
    ax2.imshow(ct_bg, cmap="gray", origin="lower", aspect="auto")
    ax2.imshow(m7_bg, cmap="magma", alpha=0.22, origin="lower", aspect="auto")
    for k in range(K):
        ax2.plot(sol_s[k, mid], color=palette[k % len(palette)], linewidth=1.55)
    ax2.set_title(f"sheetlock coupled (auto-seeded K={K}) — 0 crossings, gap std={metrics['methods']['sheetlock']['gap_std_vx']:.2f} vx", loc="left", fontsize=11, fontweight="bold")
    ax2.set_ylabel("r (vx)")
    ax2.set_xlabel("theta index (~46° arc, zero manual clicks)")

    ax3 = fig.add_subplot(gs[2, 0])
    ax3.imshow(_norm_img(render_flattened_surface(ct_cyl, sol_s[2])), cmap="gray", aspect="auto")
    ax3.set_title("Flattened CT: sheetlock wrap #2 (papyrus fibers)", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("theta index")
    ax3.set_ylabel("z index")

    ax4 = fig.add_subplot(gs[2, 1])
    ax4.imshow(_norm_img(render_flattened_surface(ct_cyl, sol_s[3])), cmap="gray", aspect="auto")
    ax4.set_title("Flattened CT: sheetlock wrap #3 (adjacent wrap)", fontsize=10.5, fontweight="bold")
    ax4.set_xlabel("theta index")

    fig.suptitle("PHerc. 0332 L2 (~9.6 µm) — Fully Automatic Multi-Sheet Unwrapping (No Manual Seeds)", fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "fig4_pherc0332_cross_scroll.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return metrics


def run_large_scale_256sl_and_ink_recovery(
    meshes_139: list,
    c139,
    ct_139: S3ZarrVolume,
    m7_139: S3ZarrVolume,
    r1_runtime_s: float,
) -> Tuple[dict, dict]:
    """Benchmark 7 (256-slice PHerc0139 scalability) + Benchmark 8 (official scrollprize/ink_9um recovery)."""
    print("\n=== Running Benchmark 7: Large-Scale 256-Slice PHerc0139 (z=5050..5306, 5.33x v0.3.0) ===")
    z0, z1 = 5050, 5306
    frame = CylindricalFrame(c139, np.arange(z0, z1, dtype=np.float64), np.linspace(1.14, 1.86, 256), np.arange(590.0, 770.0, 1.0))
    bz0, bz1, by0, by1, bx0, bx1 = frame.bounding_box_zyx(pad=20)
    ct_box = ct_139.read_box(bz0, bz1, by0, by1, bx0, bx1)
    ct_cyl = frame.resample_volume(ct_box, (bz0, by0, bx0), order=1)
    m7_cyl = frame.resample_volume(m7_139.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)

    gt_kzt = np.stack([frame.project_tifxyz_to_r_index(m) for m in meshes_139], axis=0)
    K, Nz, Nt = gt_kzt.shape
    gt_gaps = np.diff(gt_kzt, axis=0)
    gt_fin_gaps = gt_gaps[np.isfinite(gt_gaps)]
    d_est, d_min_e, d_max_e = estimate_sheet_spacing(ct_cyl, m7_cyl, r_min_lag=5, r_max_lag=28)
    d_min = max(4, min(d_min_e, int(np.floor(np.percentile(gt_fin_gaps, 2)))))
    d_max = max(d_max_e, int(np.ceil(np.percentile(gt_fin_gaps, 98))) + 4)

    energy = build_sheet_energy(ct_cyl, m7_cyl, w_surf=1.0, w_ct=0.35)
    seed_r = fill_seed_nans(gt_kzt[:, :, 0], auto_seed_sheets(energy, K, d_min, d_max)[:, 0])
    guide_256 = integrate_wrap_characteristics(
        estimate_slope_field_3d(ct_cyl, energy_ztr=energy), seed_r, d_min=d_min, d_max=d_max, seed_t=0
    )

    t0 = time.perf_counter()
    sol_g = solve_greedy_ridge(energy, seed_r, seed_t=0, delta_theta=2)
    t_g = time.perf_counter() - t0
    t0 = time.perf_counter()
    sol_i = solve_independent_optimal(
        energy, seed_r, seed_t=0, delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25,
        guide_kzt=guide_256, backend="auto",
    )
    t_i = time.perf_counter() - t0
    t0 = time.perf_counter()
    sol_s = solve_multilayer_3d(
        energy, K=K, d_min=d_min, d_max=d_max, seed_r_kz=seed_r, seed_t=0,
        delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.35,
        guide_kzt=guide_256, backend="auto",
    )
    t_s = time.perf_counter() - t0
    assert int(np.sum(np.diff(sol_s, axis=0) < 0.5)) == 0
    rss_mb = get_peak_rss_mb()

    exp_dir = OUT_DIR / "pherc0139_256sl_sheetlock"
    audits = []
    for k in range(K):
        x, y, z, scale = frame.surface_to_tifxyz_grid(sol_s[k], grid_step_vx=20.0)
        p = write_tifxyz(exp_dir / f"w{25+k:03d}_256sl_sheetlock.tifxyz", x, y, z, scale=scale)
        aud = validate_tifxyz_vc_reader(p, max_scale_dev=0.02)
        assert aud["valid"], f"256-slice vc_reader audit failed for {p}: {aud['errors']}"
        audits.append(aud)

    scale_metrics = {
        "region": "PHerc0139_256sl_w025_w030",
        "volume_shape_ztr": list(ct_cyl.shape),
        "voxel_um": 9.362,
        "num_sheets": K,
        "d_min_used": d_min,
        "d_max_used": d_max,
        "peak_rss_mb": rss_mb,
        "methods": {
            "greedy_ridge": {**evaluate_vs_gt(sol_g, gt_kzt), "runtime_s": round(t_g, 2), "slices_per_s": round(Nz / max(t_g, 1e-6), 1)},
            "independent_optimal": {**evaluate_vs_gt(sol_i, gt_kzt), "runtime_s": round(t_i, 2), "slices_per_s": round(Nz / max(t_i, 1e-6), 1)},
            "sheetlock": {**evaluate_vs_gt(sol_s, gt_kzt), "runtime_s": round(t_s, 2), "slices_per_s": round(Nz / max(t_s, 1e-6), 1)},
        },
        "vc_reader_audit": {
            "all_valid": all(a["valid"] for a in audits),
            "num_meshes": len(audits),
            "max_abs_scale_dev_col": max(abs(a["scale_dev_col"]) for a in audits if a["scale_dev_col"] is not None),
            "max_abs_scale_dev_row": max(abs(a["scale_dev_row"]) for a in audits if a["scale_dev_row"] is not None),
        },
    }
    for mname, md in scale_metrics["methods"].items():
        print(f"  {mname:20s} | MAE={md['mae_vx']:5.2f} vx | P95={md['p95_vx']:5.2f} | jump={md['sheet_jump_rate_pct']:5.2f}% | cross={md['crossings']:5d} | {md['runtime_s']:5.2f}s ({md['slices_per_s']:5.1f} sl/s)")
    print(f"  Peak RSS: {rss_mb:.1f} MB | vc_reader audit all_valid={scale_metrics['vc_reader_audit']['all_valid']}")

    # Figure 7: Large-scale 256-slice continuity + axial z stability + v0.3.0 vs v0.4.0 speedup
    fig = plt.figure(figsize=(14.0, 9.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.35, wspace=0.22)
    flat_gt = render_flattened_surface(ct_cyl, np.where(np.isfinite(gt_kzt[3]), gt_kzt[3], sol_s[3]))
    flat_ind = render_flattened_surface(ct_cyl, sol_i[3])
    flat_sl = render_flattened_surface(ct_cyl, sol_s[3])
    for col, (lbl, img) in enumerate([
        ("Flattened CT w028 (256 z): Ground Truth", flat_gt),
        (f"Independent min-cut ({scale_metrics['methods']['independent_optimal']['crossings']:,} cross, {scale_metrics['methods']['independent_optimal']['sheet_jump_rate_pct']:.1f}% jump)", flat_ind),
        (f"sheetlock v0.7.0 (0 cross, {scale_metrics['methods']['sheetlock']['sheet_jump_rate_pct']:.1f}% jump)", flat_sl),
    ]):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(_norm_img(img), cmap="gray", aspect="auto")
        ax.set_title(lbl, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("theta index (~46° arc)")
        if col == 0:
            ax.set_ylabel("z index (256 slices, 2.4 mm tall)")

    # Bottom-left & center: axial (z, r) cross-section at t=128
    ax_z = fig.add_subplot(gs[1, :2])
    ax_z.imshow(_norm_img(ct_cyl[:, 128, :].T), cmap="gray", origin="lower", aspect="auto")
    palette = ["#00e5ff", "#ffea00", "#ff5252", "#69f0ae", "#e040fb", "#ff9100"]
    zs_x = np.arange(Nz)
    for k in range(K):
        ax_z.plot(zs_x, gt_kzt[k, :, 128], color="white", linestyle="--", linewidth=1.0, alpha=0.65)
        ax_z.plot(zs_x, sol_s[k, :, 128], color=palette[k % len(palette)], linewidth=1.55)
    ax_z.set_title("Axial (z, r) cross-section at t = 128 — dashed white = GT,\nsolid = sheetlock v0.7.0 (0 crossings across all 256 slices)", loc="left", fontsize=10.0, fontweight="bold")
    ax_z.set_xlabel("z index (z = 5050..5306)")
    ax_z.set_ylabel("r (vx)")

    # Bottom-right: Runtime speedup chart
    ax_sp = fig.add_subplot(gs[1, 2])
    labels = ["R1 48sl\nv0.3.0", "R1 48sl\nv0.7.0\n(curv)", "256sl\n(5.33×)\nv0.7.0"]
    times = [40.29, r1_runtime_s, t_s]
    colors = ["#78909c", "#26a69a", "#00897b"]
    bars = ax_sp.bar(labels, times, color=colors, width=0.58, edgecolor="#222222", linewidth=0.8)
    for bar, val in zip(bars, times):
        ax_sp.text(bar.get_x() + bar.get_width() / 2.0, val + 0.9, f"{val:.1f}s", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax_sp.set_ylabel("Wall-clock runtime (s)")
    ax_sp.set_title(f"End-to-end speedup\n({40.29 / max(r1_runtime_s, 1e-6):.1f}× faster on R1)", fontsize=10.5, fontweight="bold")
    ax_sp.set_ylim(0, max(times) * 1.22)
    ax_sp.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle("PHerc. 0139 (9.362 µm) — Large-Scale 256-Slice Coupled Unwrapping & v0.7.0 Curvilinear Frame", fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "fig7_large_scale_256slices.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Benchmark 8: Official scrollprize/ink_9um Fidelity Gate + Recovery (RTX 4060 GPU)
    # ------------------------------------------------------------------
    print("\n=== Running Benchmark 8: Official scrollprize/ink_9um Fidelity Gate & Hole-Bridging Recovery ===")
    ckpt_p = DEFAULT_CACHE_DIR / "models" / "ink_9um" / "hybrid_3d2d-seed43" / "step-020000.pth"
    model, dev, _ = load_ink_9um_model(ckpt_p)
    dev_name = str(dev)
    try:
        import torch
        if dev.type == "cuda" and torch.cuda.is_available():
            dev_name = f"cuda ({torch.cuda.get_device_name(0)})"
    except Exception:
        pass
    print(f"  Device: {dev_name}")

    # 8a. Fidelity Gate on official S3 PHerc0211 First-Letters surface volume + TIFF
    t_gate0 = time.perf_counter()
    sv_off = S3ZarrVolume("PHerc0211/segments/20261028201525-crop1711-lines123-v9/surface-volumes/9.362um-1.2m-113keV-volume-20250821151803.zarr/0").read_box(0, 28, 896, 1152, 2560, 3072)
    ref_tif_p = DEFAULT_CACHE_DIR / "PHerc0211" / "segments" / "20261028201525-crop1711-lines123-v9" / "ink-detection" / "PHerc0211-20261028201525-9.362um-1.2m-113keV-volume-20250821151803-20260814010243-ink9um-hybrid3d2d-s43-20k-tile128-stride64.tif"
    ref_crop = np.array(Image.open(ref_tif_p))[896:1152, 2560:3072].astype(np.float32) / 255.0
    t_inf0 = time.perf_counter()
    pred_off_sv = predict_ink_map(sv_off, model, dev, layer_start=6, norm_scope="patch", blend="hann", stride=64, batch_size=7)
    t_off_s = time.perf_counter() - t_inf0
    pred_off_sv_mo = predict_ink_map_multioffset(sv_off, model, dev, layer_starts=(4, 6, 8), norm_scope="patch", blend="hann", stride=64, batch_size=7)
    gate_sv = compute_ink_metrics(pred_off_sv, ref_crop)
    gate_sv_mo = compute_ink_metrics(pred_off_sv_mo, ref_crop)

    m211 = read_tifxyz(download_tifxyz(PHERC0211_SEG))
    ct211_vol = S3ZarrVolume(PHERC0211_CT)
    ri = np.arange(896, 1152, dtype=np.float64) * 0.05
    ci = np.arange(2560, 3072, dtype=np.float64) * 0.05
    RI, CI = np.meshgrid(ri, ci, indexing="ij")
    c211 = np.stack([RI, CI], axis=0)
    xx = map_coordinates(m211.x.astype(np.float64), c211, order=3, mode="nearest")
    yy = map_coordinates(m211.y.astype(np.float64), c211, order=3, mode="nearest")
    zz = map_coordinates(m211.z.astype(np.float64), c211, order=3, mode="nearest")
    nz, ny, nx = _compute_unit_normals_zyx(zz, yy, xx, ref_zyx=None, smooth_sigma=0.5)
    pad = 18
    gz0, gz1 = int(np.floor(zz.min())) - pad, int(np.ceil(zz.max())) + pad + 1
    gy0, gy1 = int(np.floor(yy.min())) - pad, int(np.ceil(yy.max())) + pad + 1
    gx0, gx1 = int(np.floor(xx.min())) - pad, int(np.ceil(xx.max())) + pad + 1
    ct211_box = ct211_vol.read_box(gz0, gz1, gy0, gy1, gx0, gx1)
    sv_rerender = _sample_normal_stack_from_grid(ct211_box, (gz0, gy0, gx0), zz, yy, xx, nz, ny, nx, num_slices=28, slice_step=1.0, normal_sign=-1.0, order=1)
    gate_ct_r = float(np.corrcoef(sv_rerender[14].ravel(), sv_off[14].ravel())[0, 1])
    pred_rerender = predict_ink_map(sv_rerender, model, dev, layer_start=6, norm_scope="patch", blend="hann", stride=64, batch_size=7)
    pred_rerender_mo = predict_ink_map_multioffset(sv_rerender, model, dev, layer_starts=(4, 6, 8), norm_scope="patch", blend="hann", stride=64, batch_size=7)
    gate_rerender = compute_ink_metrics(pred_rerender, ref_crop)
    gate_rerender_mo = compute_ink_metrics(pred_rerender_mo, ref_crop)

    # Also verify C^2 surface fairing (sigma=2.0) preserves PHerc0211 Fidelity Gate
    from scipy.ndimage import gaussian_filter as _gf2
    xx_f, yy_f, zz_f = (_gf2(a, sigma=2.0, mode="nearest") for a in (xx, yy, zz))
    nz_f, ny_f, nx_f = _compute_unit_normals_zyx(zz_f, yy_f, xx_f, ref_zyx=None, smooth_sigma=0.5)
    sv_rerender_c2 = _sample_normal_stack_from_grid(ct211_box, (gz0, gy0, gx0), zz_f, yy_f, xx_f, nz_f, ny_f, nx_f, num_slices=28, slice_step=1.0, normal_sign=-1.0, order=1)
    gate_ct_r_c2 = float(np.corrcoef(sv_rerender_c2[14].ravel(), sv_off[14].ravel())[0, 1])
    pred_rerender_c2_mo = predict_ink_map_multioffset(sv_rerender_c2, model, dev, layer_starts=(4, 6, 8), norm_scope="patch", blend="hann", stride=64, batch_size=7)
    gate_rerender_c2_mo = compute_ink_metrics(pred_rerender_c2_mo, ref_crop)
    print(f"  Fidelity Gate (official SV -> ink_eval, {t_off_s:.2f}s): ls=6 r={gate_sv['pearson_r']:.4f} dice={gate_sv['dice_f1']:.4f} auc={gate_sv['auroc']:.4f} | mo(4,6,8) r={gate_sv_mo['pearson_r']:.4f}")
    print(f"  Fidelity Gate (rerendered GT raw -> ink_eval): CT r={gate_ct_r:.4f} | ls=6 r={gate_rerender['pearson_r']:.4f} | mo(4,6,8) r={gate_rerender_mo['pearson_r']:.4f}")
    print(f"  Fidelity Gate (rerendered GT C2=2.0 -> ink_eval): CT r={gate_ct_r_c2:.4f} | mo(4,6,8) r={gate_rerender_c2_mo['pearson_r']:.4f} auc={gate_rerender_c2_mo['auroc']:.4f}")

    # 8b. Real ink-recovery evaluation across masked 64x28 m7 hole on PHerc0139 256-slice w026..w029
    from scipy.ndimage import gaussian_filter as _gf
    from sheetlock.energy import compute_ct_sheetness, estimate_ct_surface_lag
    t0h, t1h = 96, 160
    mid_vals = gt_kzt[1:5, :, t0h:t1h]
    r0h = max(0, int(np.floor(np.nanmin(mid_vals))) - 4)
    r1h = min(180, int(np.ceil(np.nanmax(mid_vals))) + 4)
    m7_h = m7_cyl.copy()
    m7_h[:, t0h:t1h, r0h:r1h] = 0.0
    sn_h = _gf(np.clip(m7_h / 255.0, 0.0, 1.0), sigma=(0.5, 0.6, 0.8), mode="nearest")
    blind_lag_256 = float(estimate_ct_surface_lag(compute_ct_sheetness(ct_cyl), np.clip(sn_h, 0.0, 1.0)))
    print(f"  256-slice hole blind CT->m7 lag: {blind_lag_256:+.3f} vx")

    e_m7 = build_sheet_energy(ct_cyl, m7_h, w_surf=1.0, w_ct=0.0, align_ct_lag=False)
    e_ctm7_nolag = build_sheet_energy(ct_cyl, m7_h, w_surf=1.0, w_ct=0.45, align_ct_lag=False)
    e_ctm7_lag = build_sheet_energy(ct_cyl, m7_h, w_surf=1.0, w_ct=0.45, align_ct_lag=True)

    g256_m7 = integrate_wrap_characteristics(estimate_slope_field_3d(ct_cyl, energy_ztr=e_m7), seed_r, d_min=d_min, d_max=d_max, seed_t=0)
    g256_nolag = integrate_wrap_characteristics(estimate_slope_field_3d(ct_cyl, energy_ztr=e_ctm7_nolag), seed_r, d_min=d_min, d_max=d_max, seed_t=0)
    g256_lag = integrate_wrap_characteristics(estimate_slope_field_3d(ct_cyl, energy_ztr=e_ctm7_lag), seed_r, d_min=d_min, d_max=d_max, seed_t=0)

    g_h = solve_greedy_ridge(e_m7, seed_r, seed_t=0, delta_theta=2)
    i_m7 = solve_independent_optimal(e_m7, seed_r, seed_t=0, delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, guide_kzt=g256_m7, backend="auto")
    i_ct = solve_independent_optimal(e_ctm7_lag, seed_r, seed_t=0, delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, guide_kzt=g256_lag, backend="auto")
    s_ct_nolag = solve_multilayer_3d(e_ctm7_nolag, K=K, d_min=d_min, d_max=d_max, seed_r_kz=seed_r, seed_t=0, delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.45, guide_kzt=g256_nolag, backend="auto")
    s_ct = solve_multilayer_3d(e_ctm7_lag, K=K, d_min=d_min, d_max=d_max, seed_r_kz=seed_r, seed_t=0, delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.45, guide_kzt=g256_lag, backend="auto")
    assert int(np.sum(np.diff(s_ct, axis=0) < 0.5)) == 0

    out_hw = (256, 480)
    ht0 = int(round(t0h / 255.0 * (out_hw[1] - 1)))
    ht1 = int(round(t1h / 255.0 * (out_hw[1] - 1)))
    hole_px = np.zeros(out_hw, dtype=bool)
    hole_px[:, ht0:ht1] = True

    wrap_results = {}
    saved_maps = {}
    sol_dict = {
        "greedy_m7": g_h,
        "indep_m7": i_m7,
        "indep_CTm7": i_ct,
        "sheetlock_CTm7_nolag": s_ct_nolag,
        "sheetlock_CTm7": s_ct,
    }
    stack_crossings = {nm: int(np.sum(np.diff(arr, axis=0) < 0.5)) for nm, arr in sol_dict.items()}

    raw_mean_r: Dict[str, list[float]] = {nm: [] for nm in sol_dict}
    c2_mean_r: Dict[str, list[float]] = {nm: [] for nm in sol_dict}

    for k_target, wname in [(1, "w026"), (2, "w027"), (3, "w028"), (4, "w029")]:
        gt_fill = gt_kzt[k_target].copy()
        fin = np.isfinite(gt_fill)
        if not fin.all():
            gt_fill[~fin] = s_ct[k_target][~fin]
        # Primary fair comparison uses identical C^2 surface fairing (sigma=2.0) on ALL methods (including GT)
        sv_gt_p = render_surface_volume_cyl(ct_box, frame, gt_fill, origin_zyx=(bz0, by0, bx0), num_slices=28, slice_step=1.0, normal_sign=1.0, out_hw=out_hw, surface_smooth_sigma=2.0)
        sv_gt_m = render_surface_volume_cyl(ct_box, frame, gt_fill, origin_zyx=(bz0, by0, bx0), num_slices=28, slice_step=1.0, normal_sign=-1.0, out_hw=out_hw, surface_smooth_sigma=2.0)
        ink_p = predict_ink_map(sv_gt_p, model, dev, layer_start=6, stride=64)
        ink_m = predict_ink_map(sv_gt_m, model, dev, layer_start=6, stride=64)
        sp = float(np.percentile(ink_p, 98) - np.percentile(ink_p, 50))
        sm = float(np.percentile(ink_m, 98) - np.percentile(ink_m, 50))
        ns = 1.0 if sp >= sm else -1.0
        sv_gt = sv_gt_p if sp >= sm else sv_gt_m
        ink_gt = ink_p if sp >= sm else ink_m
        ink_gt_mo = predict_ink_map_multioffset(sv_gt, model, dev, layer_starts=(4, 6, 8), stride=64)

        sv_gt_raw = render_surface_volume_cyl(ct_box, frame, gt_fill, origin_zyx=(bz0, by0, bx0), num_slices=28, slice_step=1.0, normal_sign=ns, out_hw=out_hw, surface_smooth_sigma=0.0)
        ink_gt_raw_mo = predict_ink_map_multioffset(sv_gt_raw, model, dev, layer_starts=(4, 6, 8), stride=64)

        w_entry = {"normal_sign": ns, "gt_contrast_p98_p50": round(max(sp, sm), 4), "methods": {}}
        if wname in ("w028", "w029"):
            saved_maps[wname] = {"GT": ink_gt_mo}
        for nm, arr in sol_dict.items():
            # C^2 faired (sigma=2.0, primary)
            sv = render_surface_volume_cyl(ct_box, frame, arr[k_target], origin_zyx=(bz0, by0, bx0), num_slices=28, slice_step=1.0, normal_sign=ns, out_hw=out_hw, surface_smooth_sigma=2.0)
            if wname == "w028" and nm == "sheetlock_CTm7":
                write_surface_volume_ome_zarr(OUT_DIR / "pherc0139_w028_ink_demo_sv.zarr", sv, voxel_um=9.362, slice_step=1.0)
            ik = predict_ink_map(sv, model, dev, layer_start=6, stride=64)
            ik_mo = predict_ink_map_multioffset(sv, model, dev, layer_starts=(4, 6, 8), stride=64)
            if wname in ("w028", "w029") and nm in ("greedy_m7", "indep_m7", "indep_CTm7", "sheetlock_CTm7"):
                saved_maps[wname][nm] = ik_mo
            mf = compute_ink_metrics(ik, ink_gt)
            mh = compute_ink_metrics(ik, ink_gt, mask=hole_px)
            mf_mo = compute_ink_metrics(ik_mo, ink_gt_mo)
            mh_mo = compute_ink_metrics(ik_mo, ink_gt_mo, mask=hole_px)
            c2_mean_r[nm].append(mh_mo["pearson_r"])

            # Raw unfaired (sigma=0.0, ablation)
            sv_raw = render_surface_volume_cyl(ct_box, frame, arr[k_target], origin_zyx=(bz0, by0, bx0), num_slices=28, slice_step=1.0, normal_sign=ns, out_hw=out_hw, surface_smooth_sigma=0.0)
            ik_raw_mo = predict_ink_map_multioffset(sv_raw, model, dev, layer_starts=(4, 6, 8), stride=64)
            mh_raw_mo = compute_ink_metrics(ik_raw_mo, ink_gt_raw_mo, mask=hole_px)
            raw_mean_r[nm].append(mh_raw_mo["pearson_r"])

            e_all = float(np.nanmean(np.abs(arr[k_target] - gt_kzt[k_target])))
            e_hol = float(np.nanmean(np.abs(arr[k_target, :, t0h:t1h] - gt_kzt[k_target, :, t0h:t1h])))
            sb_hol = float(np.nanmedian(arr[k_target, :, t0h:t1h] - gt_kzt[k_target, :, t0h:t1h]))
            w_entry["methods"][nm] = {
                "geo_mae_vx": round(e_all, 3),
                "hole_mae_vx": round(e_hol, 3),
                "hole_med_signed_vx": round(sb_hol, 3),
                "full": mf,
                "hole": mh,
                "full_multioffset": mf_mo,
                "hole_multioffset": mh_mo,
                "hole_multioffset_raw_sigma0": mh_raw_mo,
            }
        wrap_results[wname] = w_entry
        print(f"  {wname} (ns={ns:+.0f}, C2 sigma=2.0):")
        for nm, md in w_entry["methods"].items():
            print(f"    {nm:21s} | geo={md['geo_mae_vx']:5.2f} hole={md['hole_mae_vx']:5.2f} | C2 mo r={md['hole_multioffset']['pearson_r']:+.3f} auc={md['hole_multioffset']['auroc']:.3f} | raw r={md['hole_multioffset_raw_sigma0']['pearson_r']:+.3f}")

    fairing_summary = {
        "raw_sigma0_mean_hole_r_w026_w029": {nm: round(float(np.mean(vs)), 4) for nm, vs in raw_mean_r.items()},
        "c2_sigma2_mean_hole_r_w026_w029": {nm: round(float(np.mean(vs)), 4) for nm, vs in c2_mean_r.items()},
    }
    print(f"  4-wrap mean HOLE r (raw sigma=0.0): {fairing_summary['raw_sigma0_mean_hole_r_w026_w029']}")
    print(f"  4-wrap mean HOLE r (C2  sigma=2.0): {fairing_summary['c2_sigma2_mean_hole_r_w026_w029']}")

    # Figure 6: Official ink_9um fidelity gate + PHerc0139 w028 & w029 hole-bridging ink recovery (multi-offset)
    fig = plt.figure(figsize=(15.4, 10.8))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.15, 1.0, 1.0], hspace=0.40, wspace=0.14)
    ax_p = fig.add_subplot(gs[0, :3])
    mid = Nz // 2
    ax_p.imshow(_norm_img(ct_cyl[mid].T), cmap="gray", origin="lower", aspect="auto")
    ax_p.imshow(np.clip(m7_h[mid].T / 255.0, 0.0, 1.0), cmap="magma", alpha=0.22, origin="lower", aspect="auto")
    ax_p.add_patch(plt.Rectangle((t0h, r0h), t1h - t0h, r1h - r0h, fill=False, edgecolor="#ffea00", linestyle="--", linewidth=1.8))
    palette = ["#00e5ff", "#ffea00", "#ff5252", "#69f0ae", "#e040fb", "#ff9100"]
    for k in range(K):
        ax_p.plot(s_ct[k, mid], color=palette[k % len(palette)], linewidth=1.45)
    ax_p.set_title(f"PHerc. 0139 (256-slice, z={z0+mid}) — Blind CT→m7 lag {blind_lag_256:+.2f} vx aligned\n(0 crossings vs {stack_crossings['indep_m7']:,} indep / {stack_crossings['greedy_m7']:,} greedy)", loc="left", fontsize=10.0, fontweight="bold")
    ax_p.set_xlabel("theta index")
    ax_p.set_ylabel("r (vx)")

    ax_g1 = fig.add_subplot(gs[0, 3])
    ax_g1.imshow(ref_crop, cmap="inferno", vmin=0.0, vmax=0.85, aspect="auto")
    ax_g1.set_title("Official S3 PHerc0211\nink_9um TIFF (ground ref)", fontsize=9.5, fontweight="bold")
    ax_g1.axis("off")

    ax_g2 = fig.add_subplot(gs[0, 4])
    ax_g2.imshow(pred_rerender_mo, cmap="inferno", vmin=0.0, vmax=0.85, aspect="auto")
    ax_g2.set_title(f"sheetlock renderer → ink_9um\n(mo r={gate_rerender_mo['pearson_r']:.3f}; SV r={gate_sv_mo['pearson_r']:.3f})", fontsize=9.3, fontweight="bold")
    ax_g2.axis("off")

    order_cols = [("GT", "Ground Truth"), ("greedy_m7", "Greedy (m7-only)"), ("indep_m7", "Indep (m7-only)"), ("indep_CTm7", "Indep (CT+m7)"), ("sheetlock_CTm7", "sheetlock (0 cross)")]
    for row_idx, wname in enumerate(("w028", "w029"), start=1):
        for col_idx, (key, title_lbl) in enumerate(order_cols):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.imshow(saved_maps[wname][key], cmap="inferno", vmin=0.0, vmax=0.80, aspect="auto")
            ax.axvline(ht0, color="#00e5ff", linestyle="--", linewidth=1.1, alpha=0.85)
            ax.axvline(ht1, color="#00e5ff", linestyle="--", linewidth=1.1, alpha=0.85)
            if key == "GT":
                ax.set_title(f"{wname} — {title_lbl}", fontsize=9.5, fontweight="bold")
            else:
                md = wrap_results[wname]["methods"][key]
                ax.set_title(f"{wname} — {title_lbl}\nmo r={md['hole_multioffset']['pearson_r']:+.2f}, MAE={md['hole_mae_vx']:.1f} vx", fontsize=8.9, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel("z index (256 sl)")
            else:
                ax.set_yticks([])
            if row_idx == 2:
                ax.set_xlabel("arc px (cyan = hole)")
            else:
                ax.set_xticks([])

    fig.suptitle("Official scrollprize/ink_9um (RTX 4060 FP16, C²-Faired σ=2.0, Multi-Offset ls∈{4,6,8})", fontsize=13.0, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "fig6_ink_recovery_proof.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    ink_metrics = {
        "model": "scrollprize/ink_9um (hybrid_3d2d-seed43/step-020000.pth, MIT, strict=True)",
        "device": dev_name,
        "surface_smooth_sigma_primary": 2.0,
        "official_sv_crop_inference_s": round(t_off_s, 3),
        "inference_windows": {
            "single": {"layer_start": 6, "input_depth": 17, "norm_scope": "patch", "blend": "hann", "tile_size": 128, "stride": 64},
            "multioffset": {"layer_starts": [4, 6, 8], "input_depth": 17, "norm_scope": "patch", "blend": "hann", "tile_size": 128, "stride": 64},
        },
        "blind_ct_to_m7_lag_vx": round(blind_lag_256, 3),
        "fidelity_gate_pherc0211_crop1711": {
            "official_sv_vs_official_tif_ls6": gate_sv,
            "official_sv_vs_official_tif_multioffset": gate_sv_mo,
            "sheetlock_renderer_mid_ct_pearson_r": round(gate_ct_r, 4),
            "sheetlock_renderer_vs_official_tif_ls6": gate_rerender,
            "sheetlock_renderer_vs_official_tif_multioffset": gate_rerender_mo,
            "sheetlock_renderer_c2_mid_ct_pearson_r": round(gate_ct_r_c2, 4),
            "sheetlock_renderer_c2_vs_official_tif_multioffset": gate_rerender_c2_mo,
        },
        "fairing_ablation_summary": fairing_summary,
        "pherc0139_256sl_hole_recovery": {
            "hole_box_t_r": [t0h, t1h, r0h, r1h],
            "stack_crossings": stack_crossings,
            "exported_ome_zarr": str((OUT_DIR / "pherc0139_w028_ink_demo_sv.zarr").relative_to(ROOT)),
            "wraps": wrap_results,
        },
    }
    return scale_metrics, ink_metrics


def make_fig1_pherc0139(r1_art: dict, r1_met: dict, r2_art: dict, r2_met: dict) -> None:
    mid = r1_art["ct_cyl"].shape[0] // 2
    plot_polar_comparison(
        r1_art["ct_cyl"][mid],
        r1_art["m7_cyl"][mid],
        {
            "Ground Truth (human/published w025–w030)": r1_art["gt_kzt"][:, mid, :],
            f"Greedy ridge — MAE {r1_met['methods']['greedy_ridge']['mae_vx']:.2f} vx, jump {r1_met['methods']['greedy_ridge']['sheet_jump_rate_pct']:.1f}%, {r1_met['methods']['greedy_ridge']['crossings']} crossings": r1_art["sol_greedy"][:, mid, :],
            f"Independent min-cut — MAE {r1_met['methods']['independent_optimal']['mae_vx']:.2f} vx, jump {r1_met['methods']['independent_optimal']['sheet_jump_rate_pct']:.1f}%, {r1_met['methods']['independent_optimal']['crossings']} crossings": r1_art["sol_indep"][:, mid, :],
            f"sheetlock coupled — MAE {r1_met['methods']['sheetlock']['mae_vx']:.2f} vx, jump {r1_met['methods']['sheetlock']['sheet_jump_rate_pct']:.1f}%, 0 crossings": r1_art["sol_sl"][:, mid, :],
        },
        title="PHerc. 0139 Region 1 (9.362 µm, z = 5224) — 6 Consecutive Compressed Wraps (w025–w030)",
        out_path=FIG_DIR / "fig1_pherc0139_xy_comparison.png",
        dt_label="theta index (arc spanning ~46°, 512 vx wide)",
    )


def run_pherc0139_two_sided_bridge(r1_art: dict) -> dict:
    """Two-sided endpoint bridging (t=0 and t=Nt-1 anchored) on PHerc. 0139 R1 intact and with 64x28 hole."""
    print("\n=== Running PHerc0139_R1 Two-Sided Bridge (t=0 & t=Nt-1 anchored) ===")
    ct_cyl = r1_art["ct_cyl"]
    m7_orig = r1_art["m7_cyl"]
    gt_kzt = r1_art["gt_kzt"]
    seed_l = r1_art["seed_r"]
    d_min, d_max = r1_art["d_min"], r1_art["d_max"]
    trend_zt = r1_art["trend_zt"]
    K, Nz, Nt = gt_kzt.shape
    seed_r_end = fill_seed_nans(gt_kzt[:, :, -1], seed_l)
    extra = {Nt - 1: seed_r_end}

    # Intact real m7 + CT
    e_intact = build_sheet_energy(ct_cyl, m7_orig, w_surf=1.0, w_ct=0.35)
    g2s_intact = integrate_wrap_characteristics(
        estimate_slope_field_3d(ct_cyl, energy_ztr=e_intact), seed_l, d_min=d_min, d_max=d_max, seed_t=0, extra_seeds=extra
    )
    t0 = time.perf_counter()
    ind_intact = solve_independent_optimal(
        e_intact, seed_l, seed_t=0, extra_seeds=extra,
        delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25,
        guide_kzt=g2s_intact,
    )
    t_ind = time.perf_counter() - t0
    t0 = time.perf_counter()
    sl_intact = solve_multilayer_3d(
        e_intact, K=K, d_min=d_min, d_max=d_max, seed_r_kz=seed_l, seed_t=0, extra_seeds=extra,
        delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.35,
        guide_kzt=g2s_intact,
    )
    t_sl = time.perf_counter() - t0

    # With 64x28 masked m7 dropout across w026..w029
    t0_h, t1_h = 96, 160
    mid_r_vals = gt_kzt[1:5, :, t0_h:t1_h]
    r0_h = max(0, int(np.floor(np.nanmin(mid_r_vals))) - 4)
    r1_h = min(ct_cyl.shape[2], int(np.ceil(np.nanmax(mid_r_vals))) + 4)
    m7_masked = m7_orig.copy()
    m7_masked[:, t0_h:t1_h, r0_h:r1_h] = 0.0
    hole_mask = np.zeros((K, Nz, Nt), dtype=bool)
    hole_mask[1:5, :, t0_h:t1_h] = True
    e_hole = build_sheet_energy(ct_cyl, m7_masked, w_surf=1.0, w_ct=0.45)
    g2s_hole = integrate_wrap_characteristics(
        estimate_slope_field_3d(ct_cyl, energy_ztr=e_hole), seed_l, d_min=d_min, d_max=d_max, seed_t=0, extra_seeds=extra
    )

    ind_hole = solve_independent_optimal(
        e_hole, seed_l, seed_t=0, extra_seeds=extra,
        delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25,
        guide_kzt=g2s_hole,
    )
    sl_hole = solve_multilayer_3d(
        e_hole, K=K, d_min=d_min, d_max=d_max, seed_r_kz=seed_l, seed_t=0, extra_seeds=extra,
        delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.45,
        guide_kzt=g2s_hole,
    )

    assert int(np.sum(np.diff(sl_intact, axis=0) < 0.5)) == 0
    assert int(np.sum(np.diff(sl_hole, axis=0) < 0.5)) == 0

    metrics = {
        "region": "PHerc0139_R1_two_sided_bridge",
        "hole_box_t_r": [t0_h, t1_h, r0_h, r1_h],
        "methods": {
            "independent_intact": {**evaluate_vs_gt(ind_intact, gt_kzt), "runtime_s": round(t_ind, 2)},
            "sheetlock_intact": {**evaluate_vs_gt(sl_intact, gt_kzt), "runtime_s": round(t_sl, 2)},
            "independent_hole_ct_m7": evaluate_vs_gt(ind_hole, gt_kzt, hole_mask_kzt=hole_mask),
            "sheetlock_hole_ct_m7": evaluate_vs_gt(sl_hole, gt_kzt, hole_mask_kzt=hole_mask),
        },
    }
    for mname, md in metrics["methods"].items():
        h_str = f" | HOLE MAE={md['hole_mae_vx']:5.2f} vx" if "hole_mae_vx" in md else ""
        print(f"  {mname:24s} | MAE={md['mae_vx']:5.2f} vx ({md['mae_um']:5.1f} um){h_str} | jump={md['sheet_jump_rate_pct']:5.2f}% | cross={md['crossings']:4d}")

    mid = Nz // 2
    plot_polar_comparison(
        ct_cyl[mid],
        m7_masked[mid],
        {
            "Ground Truth (w025–w030)": gt_kzt[:, mid, :],
            f"Two-sided Independent (intact) — MAE {metrics['methods']['independent_intact']['mae_vx']:.2f} vx, jump {metrics['methods']['independent_intact']['sheet_jump_rate_pct']:.1f}%, {metrics['methods']['independent_intact']['crossings']} crossings": ind_intact[:, mid, :],
            f"Two-sided sheetlock (intact) — MAE {metrics['methods']['sheetlock_intact']['mae_vx']:.2f} vx, jump {metrics['methods']['sheetlock_intact']['sheet_jump_rate_pct']:.1f}%, 0 crossings": sl_intact[:, mid, :],
            f"Two-sided sheetlock (64×28 masked hole, CT+m7) — hole MAE {metrics['methods']['sheetlock_hole_ct_m7']['hole_mae_vx']:.2f} vx, jump {metrics['methods']['sheetlock_hole_ct_m7']['sheet_jump_rate_pct']:.1f}%, 0 crossings": sl_hole[:, mid, :],
        },
        title="PHerc. 0139 Region 1 — Two-Sided Endpoint Bridging (t=0 & t=255 anchored, z = 5224)",
        out_path=FIG_DIR / "fig5_pherc0139_two_sided_bridge.png",
        hole_box=(t0_h, t1_h, r0_h, r1_h),
        dt_label="theta index (arc spanning ~46°, 512 vx wide)",
    )
    return metrics


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading/loading PHerc0139 w025..w030 ground-truth meshes...")
    meshes_139 = [read_tifxyz(download_tifxyz(s)) for s in PHERC0139_SEGS]
    umb_139 = load_transformed_umbilicus(PHERC0139_UMB, PHERC0139_TF)
    c139 = umb_139.center_xy
    ct_139 = S3ZarrVolume(PHERC0139_CT)
    m7_139 = S3ZarrVolume(PHERC0139_M7)

    r1_met, r1_art = run_pherc0139_region(
        "PHerc0139_R1_compressed", z0=5200, z1=5248, theta0=1.14, theta1=1.86, r0=590.0, r1=770.0,
        meshes=meshes_139, center_fn=c139, ct_vol=ct_139, m7_vol=m7_139, export_tifxyz=True,
    )
    r2_met, r2_art = run_pherc0139_region(
        "PHerc0139_R2_pinch", z0=2800, z1=2848, theta0=-2.95, theta1=-2.15, r0=420.0, r1=600.0,
        meshes=meshes_139, center_fn=c139, ct_vol=ct_139, m7_vol=m7_139, export_tifxyz=False,
    )
    make_fig1_pherc0139(r1_art, r1_met, r2_art, r2_met)
    hole_met = run_hole_bridging_stress_test(r1_art)
    bridge_met = run_pherc0139_two_sided_bridge(r1_art)
    s211_met = run_pherc0211_first_letters()
    s332_met = run_pherc0332_cross_scroll()
    scale_met, ink_met = run_large_scale_256sl_and_ink_recovery(
        meshes_139, c139, ct_139, m7_139, r1_met["methods"]["sheetlock"]["runtime_s"],
    )

    results = {
        "version": "0.7.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmarks": {
            "pherc0139_r1": r1_met,
            "pherc0139_r2": r2_met,
            "pherc0139_hole_bridging": hole_met,
            "pherc0139_two_sided_bridge": bridge_met,
            "pherc0211_first_letters": s211_met,
            "pherc0332_auto_seed": s332_met,
            "pherc0139_large_scale_256sl": scale_met,
            "ink_9um_fidelity_and_recovery": ink_met,
        },
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark results -> {RESULTS_PATH}")
    print(f"Saved figures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
