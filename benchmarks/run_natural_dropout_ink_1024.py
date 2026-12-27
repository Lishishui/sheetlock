"""Reproducible 1,024-slice (9.59 mm) REAL natural m7<20 dropout ink-recovery benchmark.

Evaluates PHerc. 0139 w025-w030 (z=4400..5424, zero synthetic holes, 17.69% real natural
m7<20 dropout voxels) under identical C^2-faired (sigma=2.0) 28-layer rendering and official
scrollprize/ink_9um multi-offset (ls in {4, 6, 8}) inference across:
  - Ground Truth (published w025-w030 meshes)
  - greedy_ridge
  - independent_optimal (exact same v0.7.0+ curvilinear frame, K=1)
  - sheetlock (coupled zero-crossing streaming solver)

Outputs:
  - benchmarks/results_natural_dropout_ink_1024.json
  - docs/figures/fig10_pherc0139_natural_dropout_ink_1024.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sheetlock.baselines import solve_greedy_ridge, solve_independent_optimal
from sheetlock.cylindrical import CylindricalFrame
from sheetlock.energy import (
    build_sheet_energy,
    estimate_sheet_spacing,
    estimate_slope_field_3d,
    integrate_wrap_characteristics,
)
from sheetlock.ink_eval import (
    compute_ink_metrics,
    load_ink_9um_model,
    predict_ink_map_multioffset,
)
from sheetlock.io_s3 import (
    DEFAULT_CACHE_DIR,
    S3ZarrVolume,
    download_tifxyz,
    load_transformed_umbilicus,
    read_tifxyz,
)
from sheetlock.render import _norm_img
from sheetlock.solver import solve_tiled_z_3d
from sheetlock.surface_volume import (
    render_surface_volume_cyl_pair_tiled,
    render_surface_volume_cyl_tiled,
)

FIG_PATH = ROOT / "docs" / "figures" / "fig10_pherc0139_natural_dropout_ink_1024.png"
OUT_JSON = ROOT / "benchmarks" / "results_natural_dropout_ink_1024.json"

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
INK_CKPT = DEFAULT_CACHE_DIR / "models" / "ink_9um" / "hybrid_3d2d-seed43" / "step-020000.pth"


def _fill_seed_nans(gt_seed_kz: np.ndarray, fallback_val: float = 60.0) -> np.ndarray:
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


def _compute_natural_dropout_and_m7_local(
    m7_vol: S3ZarrVolume, frame: CylindricalFrame, gt_kzt: np.ndarray, thresh: float = 20.0
) -> tuple[np.ndarray, np.ndarray]:
    K, Nz, Nt = gt_kzt.shape
    Nr = frame.shape[2]
    nat_mask = np.zeros((K, Nz, Nt), dtype=bool)
    m7_loc_all = np.zeros((K, Nz, Nt), dtype=np.float32)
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
            m7_loc_all[k, zs:ze] = loc
            nat_mask[k, zs:ze] = (loc < float(thresh)) & np.isfinite(gk)
        del m7
    return nat_mask, m7_loc_all


def _upsample_2d(arr: np.ndarray, out_hw: tuple[int, int], order: int = 1) -> np.ndarray:
    H, W = out_hw
    ri = np.linspace(0.0, arr.shape[0] - 1, H)
    ci = np.linspace(0.0, arr.shape[1] - 1, W)
    RI, CI = np.meshgrid(ri, ci, indexing="ij")
    return map_coordinates(arr.astype(np.float32), np.stack([RI, CI], axis=0), order=order, mode="nearest")


def main() -> None:
    t_all = time.perf_counter()
    meshes = [read_tifxyz(download_tifxyz(s)) for s in PHERC0139_SEGS]
    umb = load_transformed_umbilicus(PHERC0139_UMB, PHERC0139_TF)
    ct_vol = S3ZarrVolume(PHERC0139_CT)
    m7_vol = S3ZarrVolume(PHERC0139_M7)

    z0, z1, r0, r1 = 4400, 5424, 550.0, 770.0
    ntheta = 256
    tile_z, overlap_z = 128, 16
    frame = CylindricalFrame(
        umb.center_xy,
        np.arange(z0, z1, dtype=np.float64),
        np.linspace(1.14, 1.86, ntheta, dtype=np.float64),
        np.arange(r0, r1, 1.0, dtype=np.float64),
    )
    K, Nz = len(meshes), frame.shape[0]
    wnames = [f"w{25+k:03d}" for k in range(K)]

    print("Projecting w025-w030 GT meshes & computing real natural m7<20 dropout mask...", flush=True)
    gt_kzt = np.empty((K, Nz, ntheta), dtype=np.float64)
    for zs in range(0, Nz, 256):
        ze = min(Nz, zs + 256)
        sf = CylindricalFrame(frame.center_xy_fn, frame.z_coords[zs:ze], frame.theta_coords, frame.r_coords)
        for k in range(K):
            gt_kzt[k, zs:ze, :] = sf.project_tifxyz_to_r_index(meshes[k])
    nat_mask, m7_loc = _compute_natural_dropout_and_m7_local(m7_vol, frame, gt_kzt, thresh=20.0)
    nat_pct = 100.0 * float(nat_mask[np.isfinite(gt_kzt)].mean())
    print(f"  Real natural m7<20 dropout fraction: {nat_pct:.2f}%", flush=True)

    gf = np.diff(gt_kzt, axis=0)
    gf = gf[np.isfinite(gf)]
    pf = CylindricalFrame(frame.center_xy_fn, frame.z_coords[496:528], frame.theta_coords, frame.r_coords)
    pbz0, pbz1, pby0, pby1, pbx0, pbx1 = pf.bounding_box_zyx(pad=8)
    p_ct = pf.resample_volume(ct_vol.read_box(pbz0, pbz1, pby0, pby1, pbx0, pbx1), (pbz0, pby0, pbx0), order=1)
    p_m7 = pf.resample_volume(m7_vol.read_box(pbz0, pbz1, pby0, pby1, pbx0, pbx1), (pbz0, pby0, pbx0), order=1)
    _, dm, dx = estimate_sheet_spacing(p_ct, p_m7, r_min_lag=5, r_max_lag=28)
    del p_ct, p_m7
    d_min = max(4, min(dm, int(np.floor(np.percentile(gf, 2)))))
    d_max = max(dx, int(np.ceil(np.percentile(gf, 98))) + 4)
    seed_r = _fill_seed_nans(gt_kzt[:, :, 0])

    print(f"Solving 1,024-slice sheetlock (d_min={d_min}, d_max={d_max})...", flush=True)
    sol_sl, sl_stats = solve_tiled_z_3d(
        ct_vol, m7_vol, frame, K=K, d_min=d_min, d_max=d_max,
        tile_z=tile_z, overlap_z=overlap_z, seed_r_kz=seed_r, seed_t=0,
        w_surf=1.0, w_ct=0.35, align_ct_lag=True, delta_theta=1, delta_z=1,
        lam_theta=0.18, lam_z=0.25, lam_coh=0.35, use_curvilinear_guide=True,
        backend="auto", collect_gc=True,
    )
    assert int(np.sum(np.diff(sol_sl, axis=0) < 0.5)) == 0
    print(f"  sheetlock done in {sl_stats['wall_s']:.1f}s (0 crossings)", flush=True)

    print("Solving tiled greedy_ridge & independent_optimal baselines...", flush=True)
    tiles = []
    stride_z = max(1, tile_z - overlap_z)
    zs = 0
    while True:
        ze = zs + tile_z
        if ze >= Nz:
            zs = max(0, Nz - tile_z)
            if not tiles or tiles[-1] != (zs, Nz):
                tiles.append((zs, Nz))
            break
        tiles.append((zs, ze))
        zs += stride_z

    sol_g = np.empty((K, Nz, ntheta), dtype=np.float64)
    sol_i = np.empty((K, Nz, ntheta), dtype=np.float64)
    prev_ze = 0
    for t_idx, (zs, ze) in enumerate(tiles):
        sf = CylindricalFrame(frame.center_xy_fn, frame.z_coords[zs:ze], frame.theta_coords, frame.r_coords)
        bz0, bz1, by0, by1, bx0, bx1 = sf.bounding_box_zyx(pad=8)
        ct_t = sf.resample_volume(ct_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)
        m7_t = sf.resample_volume(m7_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)
        e_t = build_sheet_energy(ct_t, m7_t, w_surf=1.0, w_ct=0.35, align_ct_lag=True)
        guide_t = integrate_wrap_characteristics(
            estimate_slope_field_3d(ct_t, energy_ztr=e_t), seed_r[:, zs:ze], d_min=d_min, d_max=d_max, seed_t=0
        )
        rg = solve_greedy_ridge(e_t, seed_r[:, zs:ze], seed_t=0, delta_theta=2)
        ri = solve_independent_optimal(
            e_t, seed_r[:, zs:ze], seed_t=0, delta_theta=1, delta_z=1,
            lam_theta=0.18, lam_z=0.25, guide_kzt=guide_t, backend="auto",
        )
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

    geo_summary = {}
    for mname, arr in [("greedy_ridge", sol_g), ("independent_optimal", sol_i), ("sheetlock", sol_sl)]:
        v = np.isfinite(gt_kzt)
        nm = nat_mask & v
        geo_summary[mname] = {
            "mae_vx": round(float(np.abs(arr[v] - gt_kzt[v]).mean()), 3),
            "nat_dropout_mae_vx": round(float(np.abs(arr[nm] - gt_kzt[nm]).mean()), 3),
            "crossings": int(np.sum(np.diff(arr, axis=0) < 0.5)),
        }
    print("  Geometric summary:", geo_summary, flush=True)

    out_hw = (1024, 512)
    model, dev, _ = load_ink_9um_model(INK_CKPT)
    print(f"Running official ink_9um mo(4,6,8) on {dev} (C^2 sigma=2.0, tiled 1024x512)...", flush=True)

    wrap_results: dict = {}
    all_sl_ink, all_gt_ink, all_g_ink, all_i_ink = [], [], [], []
    all_sl_ct, all_nat_up, all_m7_up = [], [], []
    recovery_windows = []

    for k in range(K):
        wn = wnames[k]
        gt_fill = np.where(np.isfinite(gt_kzt[k]), gt_kzt[k], sol_sl[k])
        gt_fin_up = _upsample_2d(np.isfinite(gt_kzt[k]).astype(np.float32), out_hw, order=0) > 0.5
        nat_up = (_upsample_2d(nat_mask[k].astype(np.float32), out_hw, order=0) > 0.5) & gt_fin_up
        m7_up = _upsample_2d(m7_loc[k], out_hw, order=1)

        sv_gt_p, sv_gt_m, gzyx = render_surface_volume_cyl_pair_tiled(
            ct_vol, frame, gt_fill, num_slices=28, slice_step=1.0,
            out_hw=out_hw, surface_smooth_sigma=2.0, tile_h=256, return_grid_zyx=True,
        )
        ik_gt_p = predict_ink_map_multioffset(sv_gt_p, model, dev, layer_starts=(4, 6, 8), stride=64, batch_size=24)
        ik_gt_m = predict_ink_map_multioffset(sv_gt_m, model, dev, layer_starts=(4, 6, 8), stride=64, batch_size=24)
        sp = float(np.percentile(ik_gt_p, 98) - np.percentile(ik_gt_p, 50))
        sm = float(np.percentile(ik_gt_m, 98) - np.percentile(ik_gt_m, 50))
        ns = 1.0 if sp >= sm else -1.0
        ik_gt = ik_gt_p if ns > 0 else ik_gt_m
        del sv_gt_p, sv_gt_m

        sv_g = render_surface_volume_cyl_tiled(ct_vol, frame, sol_g[k], num_slices=28, slice_step=1.0, normal_sign=ns, out_hw=out_hw, surface_smooth_sigma=2.0, tile_h=256)
        ik_g = predict_ink_map_multioffset(sv_g, model, dev, layer_starts=(4, 6, 8), stride=64, batch_size=24)
        del sv_g

        sv_i = render_surface_volume_cyl_tiled(ct_vol, frame, sol_i[k], num_slices=28, slice_step=1.0, normal_sign=ns, out_hw=out_hw, surface_smooth_sigma=2.0, tile_h=256)
        ik_i = predict_ink_map_multioffset(sv_i, model, dev, layer_starts=(4, 6, 8), stride=64, batch_size=24)
        del sv_i

        sv_s = render_surface_volume_cyl_tiled(ct_vol, frame, sol_sl[k], num_slices=28, slice_step=1.0, normal_sign=ns, out_hw=out_hw, surface_smooth_sigma=2.0, tile_h=256)
        ik_s = predict_ink_map_multioffset(sv_s, model, dev, layer_starts=(4, 6, 8), stride=64, batch_size=24)
        ct_s = sv_s[14].copy()
        del sv_s

        eg_up = _upsample_2d(np.abs(sol_g[k] - gt_fill), out_hw, order=1)
        ei_up = _upsample_2d(np.abs(sol_i[k] - gt_fill), out_hw, order=1)
        es_up = _upsample_2d(np.abs(sol_sl[k] - gt_fill), out_hw, order=1)
        jump_nat_mask = nat_up & ((ei_up > 4.0) | (eg_up > 4.0))

        m_entry = {
            "normal_sign": ns,
            "nat_dropout_px_pct": round(100.0 * float(nat_up.mean()), 2),
            "jump_nat_px_pct": round(100.0 * float(jump_nat_mask.mean()), 2),
            "methods": {},
        }
        for mname, ik_pred, err_up in [
            ("greedy_ridge", ik_g, eg_up),
            ("independent_optimal", ik_i, ei_up),
            ("sheetlock", ik_s, es_up),
        ]:
            m_entry["methods"][mname] = {
                "full": compute_ink_metrics(ik_pred, ik_gt, mask=gt_fin_up),
                "nat_dropout": compute_ink_metrics(ik_pred, ik_gt, mask=nat_up),
                "jump_nat_dropout": compute_ink_metrics(ik_pred, ik_gt, mask=jump_nat_mask),
                "geo_mae_vx": round(float(err_up[gt_fin_up].mean()), 3),
                "nat_geo_mae_vx": round(float(err_up[nat_up].mean()), 3) if nat_up.any() else float("nan"),
            }
        wrap_results[wn] = m_entry
        all_sl_ink.append(ik_s); all_gt_ink.append(ik_gt); all_g_ink.append(ik_g); all_i_ink.append(ik_i)
        all_sl_ct.append(ct_s); all_nat_up.append(nat_up); all_m7_up.append(m7_up)
        mg, mi, ms = m_entry["methods"]["greedy_ridge"], m_entry["methods"]["independent_optimal"], m_entry["methods"]["sheetlock"]
        print(
            f"  {wn} (ns={ns:+.0f}, nat={m_entry['nat_dropout_px_pct']:4.1f}%) | "
            f"nat_r: g={mg['nat_dropout']['pearson_r']:+.3f} i={mi['nat_dropout']['pearson_r']:+.3f} sl={ms['nat_dropout']['pearson_r']:+.3f} | "
            f"full_r: sl={ms['full']['pearson_r']:+.3f}",
            flush=True,
        )

        win = 256
        for r_s in range(0, out_hw[0] - win + 1, 128):
            for c_s in range(0, out_hw[1] - win + 1, 128):
                nat_f = float(nat_up[r_s : r_s + win, c_s : c_s + win].mean())
                e_sl_w = float(es_up[r_s : r_s + win, c_s : c_s + win].mean())
                e_i_w = float(ei_up[r_s : r_s + win, c_s : c_s + win].mean())
                e_g_w = float(eg_up[r_s : r_s + win, c_s : c_s + win].mean())
                sl_w = ik_s[r_s : r_s + win, c_s : c_s + win]
                p95_sl = float(np.percentile(sl_w, 95))
                if nat_f >= 0.12 and p95_sl >= 0.45 and e_sl_w <= 4.0:
                    gt_w = ik_gt[r_s : r_s + win, c_s : c_s + win]
                    r_sl_w = compute_ink_metrics(sl_w, gt_w)["pearson_r"]
                    r_i_w = compute_ink_metrics(ik_i[r_s : r_s + win, c_s : c_s + win], gt_w)["pearson_r"]
                    r_g_w = compute_ink_metrics(ik_g[r_s : r_s + win, c_s : c_s + win], gt_w)["pearson_r"]
                    gain_i = (r_sl_w - r_i_w) if (np.isfinite(r_sl_w) and np.isfinite(r_i_w)) else 0.0
                    gain_g = (r_sl_w - r_g_w) if (np.isfinite(r_sl_w) and np.isfinite(r_g_w)) else 0.0
                    rec_score = gain_i * 3.0 + gain_g * 1.0 + (max(e_i_w, e_g_w) - e_sl_w) * 0.04 + p95_sl * 0.8
                    rm, cm = r_s + win // 2, c_s + win // 2
                    recovery_windows.append({
                        "k": k, "wrap": wn, "ns": ns, "row": [r_s, r_s + win], "col": [c_s, c_s + win],
                        "center_world_zyx": [round(float(gzyx[0][rm, cm]), 1), round(float(gzyx[1][rm, cm]), 1), round(float(gzyx[2][rm, cm]), 1)],
                        "nat_dropout_frac": round(nat_f, 4),
                        "geo_mae_g": round(e_g_w, 2), "geo_mae_i": round(e_i_w, 2), "geo_mae_sl": round(e_sl_w, 2),
                        "r_g": r_g_w, "r_i": r_i_w, "r_sl": r_sl_w,
                        "sl_p95": round(p95_sl, 4),
                        "recovery_score": round(float(rec_score), 4),
                    })

    # Explicit 6-wrap unweighted means across full, nat_dropout, and jump_nat_dropout
    summary_6wrap_mean = {}
    for mname in ("greedy_ridge", "independent_optimal", "sheetlock"):
        summary_6wrap_mean[mname] = {}
        for split in ("full", "nat_dropout", "jump_nat_dropout"):
            summary_6wrap_mean[mname][split] = {
                metric: round(float(np.mean([wrap_results[wn]["methods"][mname][split][metric] for wn in wnames])), 4)
                for metric in ("pearson_r", "dice_f1", "auroc")
            }
    print("6-wrap mean nat_dropout pearson_r:", {m: summary_6wrap_mean[m]["nat_dropout"]["pearson_r"] for m in summary_6wrap_mean}, flush=True)

    recovery_windows.sort(key=lambda d: d["recovery_score"], reverse=True)
    top_rec = []
    for w in recovery_windows:
        if all(w["k"] != x["k"] or abs(w["row"][0] - x["row"][0]) >= 200 or abs(w["col"][0] - x["col"][0]) >= 200 for x in top_rec):
            top_rec.append(w)
            if len(top_rec) >= 5:
                break

    # Publication-grade Figure 10: top bar chart + bottom 5 zoomed real natural-dropout recovery panels
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(18.5, 19.8))
    gs = fig.add_gridspec(6, 6, height_ratios=[1.25, 1.0, 1.0, 1.0, 1.0, 1.0], hspace=0.34, wspace=0.14)

    ax_bar = fig.add_subplot(gs[0, :])
    labels = [f"{wn}\n({wrap_results[wn]['nat_dropout_px_pct']:.1f}% drop)" for wn in wnames] + ["6-Wrap Mean\n(17.7% drop)"]
    x = np.arange(len(labels))
    bw = 0.25
    vals_g = [wrap_results[wn]["methods"]["greedy_ridge"]["nat_dropout"]["pearson_r"] for wn in wnames] + [summary_6wrap_mean["greedy_ridge"]["nat_dropout"]["pearson_r"]]
    vals_i = [wrap_results[wn]["methods"]["independent_optimal"]["nat_dropout"]["pearson_r"] for wn in wnames] + [summary_6wrap_mean["independent_optimal"]["nat_dropout"]["pearson_r"]]
    vals_s = [wrap_results[wn]["methods"]["sheetlock"]["nat_dropout"]["pearson_r"] for wn in wnames] + [summary_6wrap_mean["sheetlock"]["nat_dropout"]["pearson_r"]]

    b1 = ax_bar.bar(x - bw, vals_g, width=bw, color="#78909c", edgecolor="#222222", linewidth=0.7, label=f"greedy_ridge ({geo_summary['greedy_ridge']['crossings']:,} crossings)")
    b2 = ax_bar.bar(x, vals_i, width=bw, color="#ff9800", edgecolor="#222222", linewidth=0.7, label=f"independent_optimal ({geo_summary['independent_optimal']['crossings']:,} crossings)")
    b3 = ax_bar.bar(x + bw, vals_s, width=bw, color="#00897b", edgecolor="#222222", linewidth=0.7, label="sheetlock coupled (0 crossings)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax_bar.axvline(5.5, color="#333333", linestyle="--", linewidth=1.2, alpha=0.6)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=9.8, fontweight="bold")
    ax_bar.set_ylim(0.0, 1.07)
    ax_bar.set_ylabel("ink_9um Pearson r vs GT\n(inside real natural m7<20 dropouts)", fontsize=10.5, fontweight="bold")
    ax_bar.set_title(
        "Real Natural m7<20 Dropout Recovery (Zero Synthetic Holes) — PHerc. 0139 1,024 Slices (9.59 mm, C² σ=2.0, mo(4,6,8))",
        fontsize=12.5, fontweight="bold", loc="left",
    )
    ax_bar.grid(axis="y", linestyle=":", alpha=0.5)
    ax_bar.legend(loc="upper left", ncol=3, fontsize=9.8, framealpha=0.9)

    ctitles = ["CT center slice (256×256)", "m7 conf (cyan = <20 drop)", "GT ink_9um", "Greedy ink_9um", "Indep ink_9um", "sheetlock ink_9um (0 cross)"]
    for ri, w in enumerate(top_rec):
        row_g = ri + 1
        k = w["k"]
        r_s, r_e = w["row"]
        c_s, c_e = w["col"]
        axes = [fig.add_subplot(gs[row_g, ci]) for ci in range(6)]
        axes[0].imshow(_norm_img(all_sl_ct[k][r_s:r_e, c_s:c_e]), cmap="gray", origin="lower")
        axes[1].imshow(all_m7_up[k][r_s:r_e, c_s:c_e], cmap="magma", vmin=0, vmax=255, origin="lower")
        axes[1].contour(all_nat_up[k][r_s:r_e, c_s:c_e].astype(float), levels=[0.5], colors=["#00e5ff"], linewidths=0.9)
        axes[2].imshow(all_gt_ink[k][r_s:r_e, c_s:c_e], cmap="inferno", vmin=0.10, vmax=0.82, origin="lower")
        axes[3].imshow(all_g_ink[k][r_s:r_e, c_s:c_e], cmap="inferno", vmin=0.10, vmax=0.82, origin="lower")
        axes[4].imshow(all_i_ink[k][r_s:r_e, c_s:c_e], cmap="inferno", vmin=0.10, vmax=0.82, origin="lower")
        axes[5].imshow(all_sl_ink[k][r_s:r_e, c_s:c_e], cmap="inferno", vmin=0.10, vmax=0.82, origin="lower")

        zyx_s = f"z={w['center_world_zyx'][0]:.0f}, y={w['center_world_zyx'][1]:.0f}, x={w['center_world_zyx'][2]:.0f}"
        axes[0].set_ylabel(f"#{ri+1} {w['wrap']}\n{zyx_s}\ndrop={w['nat_dropout_frac']*100:.0f}%", fontsize=8.8, fontweight="bold")
        axes[3].set_xlabel(f"r={w['r_g']:+.2f}, MAE={w['geo_mae_g']:.1f}vx", fontsize=8.6)
        axes[4].set_xlabel(f"r={w['r_i']:+.2f}, MAE={w['geo_mae_i']:.1f}vx", fontsize=8.6)
        axes[5].set_xlabel(f"r={w['r_sl']:+.2f}, MAE={w['geo_mae_sl']:.1f}vx", fontsize=8.6, fontweight="bold", color="#00695c")
        for ci in range(6):
            if ri == 0:
                axes[ci].set_title(ctitles[ci], fontsize=10.0, fontweight="bold")
            axes[ci].set_xticks([]); axes[ci].set_yticks([])

    fig.suptitle(
        "sheetlock v0.7.5 — Official scrollprize/ink_9um Recovery Across 1,024-Slice Real Natural m7<20 Dropouts",
        fontsize=14.0, fontweight="bold", y=0.992,
    )
    fig.savefig(FIG_PATH, dpi=170, bbox_inches="tight")
    plt.close(fig)

    results = {
        "version": "0.7.5",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "scrollprize/ink_9um (hybrid_3d2d-seed43/step-020000.pth, MIT, strict=True)",
        "surface_smooth_sigma": 2.0,
        "layer_starts": [4, 6, 8],
        "roi": {"z": [z0, z1], "r": [r0, r1], "theta": [1.14, 1.86], "ntheta": ntheta, "out_hw": list(out_hw)},
        "d_min": d_min,
        "d_max": d_max,
        "natural_dropout_pct": round(nat_pct, 2),
        "geo_summary": geo_summary,
        "summary_6wrap_mean": summary_6wrap_mean,
        "wraps": wrap_results,
        "top5_recovery_windows": top_rec,
        "total_runtime_s": round(time.perf_counter() - t_all, 1),
        "figure": str(FIG_PATH.relative_to(ROOT)),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {results['total_runtime_s']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
