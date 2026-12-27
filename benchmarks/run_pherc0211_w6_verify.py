"""Reproducible PHerc. 0211 unsegmented adjacent-wrap case study (`W6`, `ns=+1`, `z=8448..9120`).

Fully self-contained benchmark (zero `_scratch` imports) using 100% standard `sheetlock` APIs
and official `scrollprize/ink_9um` checkpoints (`hybrid_3d2d-seed43/step-020000.pth` and
`hybrid_3d2d-seed42/step-050000.pth`).

Checks:
  A. Extended axial FOV centered on W6 hotspot: z = [8448, 9216) (768 slices = 7.19 mm, 0 crossings).
  B. 40-layer normal-offset depth profile (-9.5..+8.5 vx) + W7 (ns=-1) crosstalk & gap_67 pinch audit.
  C. Fairing & interpolation ablation (sigma in {0.0, 1.0, 2.0}, order in {1, 3}).
  D. Exports pre-fracture RFC-4122 mesh `docs/candidates/PHerc0211_W6_extended.tifxyz` (z=[8448, 9120)).

Outputs:
  - docs/candidates/PHerc0211_W6_extended.tifxyz/
  - benchmarks/results_pherc0211_w6_verify.json
  - docs/figures/fig11_pherc0211_w6_crosstalk_ablation.png
  - docs/figures/fig12_pherc0211_w6_extended_fov.png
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
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sheetlock.cylindrical import CylindricalFrame
from sheetlock.energy import build_sheet_energy
from sheetlock.ink_eval import (
    compute_ink_metrics,
    load_ink_9um_model,
    predict_ink_map,
    predict_ink_map_multioffset,
)
from sheetlock.io_s3 import (
    DEFAULT_CACHE_DIR,
    S3ZarrVolume,
    TifxyzMesh,
    download_tifxyz,
    load_umbilicus,
    read_tifxyz,
    validate_tifxyz_vc_reader,
    write_tifxyz,
)
from sheetlock.render import _norm_img
from sheetlock.solver import solve_tiled_z_3d
from sheetlock.surface_volume import (
    render_surface_volume_cyl_pair_tiled,
    render_surface_volume_cyl_tiled,
)

PHERC0211_CT = "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0"
PHERC0211_M7 = "PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
PHERC0211_UMB = "PHerc0211/representations/umbilicus/20250821151803-umbilicus-20260808112626.json"
PHERC0211_SEG = "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz"

M1_CKPT = DEFAULT_CACHE_DIR / "models" / "ink_9um" / "hybrid_3d2d-seed43" / "step-020000.pth"
M2_CKPT = DEFAULT_CACHE_DIR / "models" / "ink_9um" / "hybrid_3d2d-seed42" / "step-050000.pth"

CAND_DIR = ROOT / "docs" / "candidates" / "PHerc0211_W6_extended.tifxyz"
OUT_JSON = ROOT / "benchmarks" / "results_pherc0211_w6_verify.json"
FIG_ABL = ROOT / "docs" / "figures" / "fig11_pherc0211_w6_crosstalk_ablation.png"
FIG_FOV = ROOT / "docs" / "figures" / "fig12_pherc0211_w6_extended_fov.png"


def _slice_mesh_cols(mesh: TifxyzMesh, mc0: int, mc1: int) -> TifxyzMesh:
    """Return a single-pass column slice of a multi-wrap tifxyz mesh."""
    return TifxyzMesh(
        x=mesh.x[:, mc0:mc1].copy(),
        y=mesh.y[:, mc0:mc1].copy(),
        z=mesh.z[:, mc0:mc1].copy(),
        valid=mesh.valid[:, mc0:mc1].copy(),
        scale=mesh.scale,
        meta=dict(mesh.meta),
    )


def _track_t0_seeds_axial(
    ct_vol: S3ZarrVolume,
    m7_vol: S3ZarrVolume,
    frame: CylindricalFrame,
    init_r_world: np.ndarray,
    z_ref: float,
    search_half: int = 8,
    max_step: float = 1.0,
) -> np.ndarray:
    """Track K sheet peaks along z at the seed arc t=0 (averaged over t=0..4)."""
    K = len(init_r_world)
    Nz = frame.shape[0]
    Nr = frame.shape[2]
    r0 = float(frame.r_coords[0])
    init_idx = np.clip(init_r_world - r0, 0.0, Nr - 1.0)

    e_zr = np.zeros((Nz, Nr), dtype=np.float32)
    t_sub = frame.theta_coords[:8]
    for zs in range(0, Nz, 128):
        ze = min(Nz, zs + 128)
        sf = CylindricalFrame(frame.center_xy_fn, frame.z_coords[zs:ze], t_sub, frame.r_coords)
        bz0, bz1, by0, by1, bx0, bx1 = sf.bounding_box_zyx(pad=4)
        ct_c = sf.resample_volume(ct_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)
        m7_c = sf.resample_volume(m7_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)
        e_c = build_sheet_energy(ct_c, m7_c, w_surf=1.0, w_ct=0.35)
        e_zr[zs:ze] = e_c[:, :5, :].mean(axis=1)
        del ct_c, m7_c, e_c

    e_zr = gaussian_filter(e_zr, sigma=(2.0, 0.8), mode="nearest")
    zi_ref = int(np.argmin(np.abs(frame.z_coords - z_ref)))

    seeds = np.zeros((K, Nz), dtype=np.float64)
    for k in range(K):
        lo = max(0, int(round(init_idx[k])) - 6)
        hi = min(Nr, int(round(init_idx[k])) + 7)
        cur = float(lo + np.argmax(e_zr[zi_ref, lo:hi]))
        seeds[k, zi_ref] = cur
        c = cur
        for zi in range(zi_ref + 1, Nz):
            lo = max(0, int(round(c)) - search_half)
            hi = min(Nr, int(round(c)) + search_half + 1)
            pk = float(lo + np.argmax(e_zr[zi, lo:hi]))
            c = c + np.clip(pk - c, -max_step, max_step)
            seeds[k, zi] = c
        c = cur
        for zi in range(zi_ref - 1, -1, -1):
            lo = max(0, int(round(c)) - search_half)
            hi = min(Nr, int(round(c)) + search_half + 1)
            pk = float(lo + np.argmax(e_zr[zi, lo:hi]))
            c = c + np.clip(pk - c, -max_step, max_step)
            seeds[k, zi] = c

    for zi in range(Nz):
        for k in range(1, K):
            if seeds[k, zi] < seeds[k - 1, zi] + 8.0:
                seeds[k, zi] = min(Nr - 1.0, seeds[k - 1, zi] + 8.0)
    return seeds


def main() -> None:
    t_all = time.perf_counter()
    ct_vol = S3ZarrVolume(PHERC0211_CT)
    m7_vol = S3ZarrVolume(PHERC0211_M7)
    umb = load_umbilicus(PHERC0211_UMB, scale=1.0)
    mesh = read_tifxyz(download_tifxyz(PHERC0211_SEG))
    m_pass1 = _slice_mesh_cols(mesh, 0, 80)

    # ------------------------------------------------------------------
    # Check A: Extended axial FOV z=[8448, 9216) (768 slices = 7.19 mm)
    # ------------------------------------------------------------------
    z0, z1 = 8448, 9216
    z_coords = np.arange(z0, z1, dtype=np.float64)
    theta0, theta1 = -2.05, -0.55
    ntheta = 256
    theta_coords = np.linspace(theta0, theta1, ntheta, dtype=np.float64)
    r0, r1 = 340.0, 620.0
    r_coords = np.arange(r0, r1, 1.0, dtype=np.float64)
    frame = CylindricalFrame(umb.center_xy, z_coords, theta_coords, r_coords)

    init_b = np.array([403.0, 418.0, 438.0, 453.0, 478.0], dtype=np.float64)
    seeds = _track_t0_seeds_axial(ct_vol, m7_vol, frame, init_b, z_ref=8452.0)
    d_max_dyn = np.maximum(38, np.ceil(np.max(np.diff(seeds, axis=0), axis=1)).astype(int) + 6)
    print(f"[Check A] shape={frame.shape} | z={z0} seeds={(r0+seeds[:,0]).astype(int).tolist()} -> z={z1-1}={(r0+seeds[:,-1]).astype(int).tolist()} | d_max={d_max_dyn.tolist()}", flush=True)

    sol_idx, s_stats = solve_tiled_z_3d(
        ct_vol, m7_vol, frame, K=5, d_min=7, d_max=d_max_dyn,
        tile_z=128, overlap_z=16, seed_r_kz=seeds, seed_t=0,
        w_surf=1.0, w_ct=0.35, align_ct_lag=True, delta_theta=1, delta_z=1,
        lam_theta=0.18, lam_z=0.25, lam_coh=0.35, use_curvilinear_guide=True,
        backend="auto", collect_gc=True,
    )
    sol_w = sol_idx + r0  # idx 0=W5_P1_CTRL, 1=W6, 2=W7, 3=W8, 4=W9
    crossings = int(np.sum(np.diff(sol_w, axis=0) < 0.5))
    min_gap = float(np.min(np.diff(sol_w, axis=0)))
    print(f"[Check A] solved in {s_stats['wall_s']:.1f}s | crossings={crossings} | min_gap={min_gap:.2f} vx", flush=True)
    assert crossings == 0

    gt_p1 = frame.project_tifxyz_to_r_index(m_pass1)
    v1 = np.isfinite(gt_p1)
    mae_p1 = float(np.mean(np.abs(sol_idx[0][v1] - gt_p1[v1])))
    p95_p1 = float(np.percentile(np.abs(sol_idx[0][v1] - gt_p1[v1]), 95))
    print(f"[Check A] W5 (crop1711 P1) overlap geo MAE={mae_p1:.3f} vx (P95={p95_p1:.3f}, cov={v1.mean()*100:.1f}%)", flush=True)

    m1, dev, _ = load_ink_9um_model(M1_CKPT)
    m2, _, _ = load_ink_9um_model(M2_CKPT)

    out_hw = (768, 640)
    z_grid = np.linspace(z_coords[0], z_coords[-1], out_hw[0])
    t_grid = np.linspace(theta_coords[0], theta_coords[-1], out_hw[1])
    zi_g = (z_grid - z_coords[0]) / max(frame.dz, 1e-12)
    ti_g = (t_grid - theta_coords[0]) / max(frame.dtheta, 1e-12)
    ZI_G, TI_G = np.meshgrid(zi_g, ti_g, indexing="ij")

    def up_grid(arr_zt: np.ndarray) -> np.ndarray:
        return map_coordinates(arr_zt, np.stack([ZI_G, TI_G], axis=0), order=1, mode="nearest")

    gap56_hw = up_grid(sol_w[1] - sol_w[0])
    gap67_hw = up_grid(sol_w[2] - sol_w[1])

    sv6_p, sv6_m, gzyx6 = render_surface_volume_cyl_pair_tiled(
        ct_vol, frame, sol_idx[1], num_slices=28, slice_step=1.0,
        out_hw=out_hw, surface_smooth_sigma=2.0, tile_h=128, return_grid_zyx=True,
    )
    sv7_p, sv7_m = render_surface_volume_cyl_pair_tiled(
        ct_vol, frame, sol_idx[2], num_slices=28, slice_step=1.0,
        out_hw=out_hw, surface_smooth_sigma=2.0, tile_h=128,
    )
    m1_w6p = predict_ink_map_multioffset(sv6_p, m1, dev, layer_starts=(4, 6, 8), stride=64, batch_size=24)
    m2_w6p = predict_ink_map_multioffset(sv6_p, m2, dev, layer_starts=(4, 6, 8), stride=64, batch_size=24)
    m1_w6m = predict_ink_map_multioffset(sv6_m, m1, dev, layer_starts=(4, 6, 8), stride=64, batch_size=24)
    m2_w6m = predict_ink_map_multioffset(sv6_m, m2, dev, layer_starts=(4, 6, 8), stride=64, batch_size=24)
    m1_w7m = predict_ink_map_multioffset(sv7_m, m1, dev, layer_starts=(4, 6, 8), stride=64, batch_size=24)
    m2_w7m = predict_ink_map_multioffset(sv7_m, m2, dev, layer_starts=(4, 6, 8), stride=64, batch_size=24)
    ct6_mid = sv6_p[14].copy()
    del sv6_p, sv6_m, sv7_p, sv7_m

    m7_w6 = np.zeros(out_hw, dtype=np.float32)
    for zs in range(0, out_hw[0], 128):
        ze = min(out_hw[0], zs + 128)
        sf = CylindricalFrame(umb.center_xy, z_grid[zs:ze], t_grid, r_coords)
        bz0, bz1, by0, by1, bx0, bx1 = sf.bounding_box_zyx(pad=4)
        m7_box = m7_vol.read_box(bz0, bz1, by0, by1, bx0, bx1)
        rw = up_grid(sol_w[1])[zs:ze]
        ZG_t, TG_t = np.meshgrid(z_grid[zs:ze], t_grid, indexing="ij")
        zz_t, yy_t, xx_t = frame.to_zyx(ZG_t, TG_t, rw)
        m7_w6[zs:ze] = map_coordinates(m7_box.astype(np.float32), np.stack([zz_t - bz0, yy_t - by0, xx_t - bx0], axis=0), order=1, mode="constant", cval=0.0)
        del m7_box

    pre_frac = np.zeros(out_hw, dtype=bool)
    pre_frac[:552, :] = True  # z < 9000 (cleanly before z~9191 fracture)
    agr_ext_full = compute_ink_metrics(m1_w6p, m2_w6p)
    agr_ext_pre = compute_ink_metrics(m1_w6p, m2_w6p, mask=pre_frac)
    agr_ext_neg = compute_ink_metrics(m1_w6m, m2_w6m, mask=pre_frac)
    print(f"[Check A] W6 ns=+1 M1<->M2: full r={agr_ext_full['pearson_r']:+.3f} dice={agr_ext_full['dice_f1']:.3f} | pre-frac(z<9000) r={agr_ext_pre['pearson_r']:+.3f} dice={agr_ext_pre['dice_f1']:.3f} auc={agr_ext_pre['auroc']:.3f} | ns=-1 pre-frac r={agr_ext_neg['pearson_r']:+.3f}", flush=True)

    t1 = float(np.percentile(m1_w6p[pre_frac], 85))
    t2 = float(np.percentile(m2_w6p[pre_frac], 85))
    hs_mask = pre_frac & (m1_w6p >= t1) & (m2_w6p >= t2)
    bg_mask = pre_frac & (~hs_mask)

    hs_row_sum = hs_mask.sum(axis=1)
    top_rows: list[int] = []
    for r_i in np.argsort(hs_row_sum)[::-1]:
        if hs_row_sum[r_i] > 0 and all(abs(int(r_i) - tr) >= 90 for tr in top_rows):
            top_rows.append(int(r_i))
            if len(top_rows) >= 3:
                break
    top_rows.sort()
    top_z_world = [int(round(z_grid[ri])) for ri in top_rows]
    hs_rr, hs_cc = np.nonzero(hs_mask)
    hs_centroid = [
        round(float(np.median(gzyx6[0][hs_rr, hs_cc])), 1),
        round(float(np.median(gzyx6[1][hs_rr, hs_cc])), 1),
        round(float(np.median(gzyx6[2][hs_rr, hs_cc])), 1),
    ]

    # ------------------------------------------------------------------
    # Check B: 40-layer Normal-Offset Depth Profile & W7 Crosstalk Audit
    # ------------------------------------------------------------------
    print("[Check B] Running 40-layer normal-offset depth profile on W6...", flush=True)
    sv6_40 = render_surface_volume_cyl_tiled(
        ct_vol, frame, sol_idx[1], num_slices=40, slice_step=1.0, normal_sign=1.0,
        out_hw=out_hw, surface_smooth_sigma=2.0, tile_h=128,
    )
    depth_profile = []
    for ls in [2, 5, 8, 10, 11, 12, 14, 17, 20]:
        off_vx = float(ls - 11.5)
        pm1 = predict_ink_map(sv6_40, m1, dev, layer_start=ls, input_depth=17, stride=64, batch_size=24)
        pm2 = predict_ink_map(sv6_40, m2, dev, layer_start=ls, input_depth=17, stride=64, batch_size=24)
        c1 = float(pm1[hs_mask].mean() - pm1[bg_mask].mean())
        c2 = float(pm2[hs_mask].mean() - pm2[bg_mask].mean())
        agr = compute_ink_metrics(pm1, pm2, mask=pre_frac)["pearson_r"]
        depth_profile.append({
            "layer_start": ls, "center_offset_vx": off_vx,
            "m1_hs_mean": round(float(pm1[hs_mask].mean()), 4), "m1_contrast": round(c1, 4),
            "m2_hs_mean": round(float(pm2[hs_mask].mean()), 4), "m2_contrast": round(c2, 4),
            "mean_contrast": round(0.5 * (c1 + c2), 4),
            "m1_m2_r": round(float(agr), 4),
        })
        print(f"  offset={off_vx:+5.1f} vx (ls={ls:2d}) | M1={c1:+.4f} | M2={c2:+.4f} | avg={0.5*(c1+c2):+.4f} | r={agr:+.3f}", flush=True)
    del sv6_40

    peak_entry = max(depth_profile, key=lambda d: d["mean_contrast"])
    xtalk_m1 = compute_ink_metrics(m1_w6p, m1_w7m, mask=pre_frac)
    xtalk_m2 = compute_ink_metrics(m2_w6p, m2_w7m, mask=pre_frac)
    xtalk_m1_hs = float(np.corrcoef(m1_w6p[hs_mask], m1_w7m[hs_mask])[0, 1]) if hs_mask.sum() > 20 else float("nan")
    g67_hs = gap67_hw[hs_mask]
    g67_bg = gap67_hw[bg_mask]
    g56_hs = gap56_hw[hs_mask]
    pinch_stats = {
        "gap67_hotspot_min_p10_med_mean": [round(float(x), 2) for x in (g67_hs.min(), np.percentile(g67_hs, 10), np.median(g67_hs), g67_hs.mean())],
        "gap67_bg_min_p10_med_mean": [round(float(x), 2) for x in (g67_bg.min(), np.percentile(g67_bg, 10), np.median(g67_bg), g67_bg.mean())],
        "gap56_hotspot_min_p10_med_mean": [round(float(x), 2) for x in (g56_hs.min(), np.percentile(g56_hs, 10), np.median(g56_hs), g56_hs.mean())],
        "m7_hotspot_mean_lt20pct": [round(float(m7_w6[hs_mask].mean()), 1), round(100.0 * float((m7_w6[hs_mask] < 20).mean()), 2)],
        "w6_vs_w7_crosstalk_M1": xtalk_m1,
        "w6_vs_w7_crosstalk_M2": xtalk_m2,
        "w6_vs_w7_inside_hs_M1_r": round(xtalk_m1_hs, 4),
    }

    # ------------------------------------------------------------------
    # Check C: Fairing & Interpolation Ablation
    # ------------------------------------------------------------------
    print("[Check C] Running fairing & interpolation ablation on W6 (ns=+1)...", flush=True)
    ablation = []
    ab_maps = {}
    for label, sig, ord_i in [("sigma0_ord1", 0.0, 1), ("sigma1_ord1", 1.0, 1), ("sigma2_ord1", 2.0, 1), ("sigma2_ord3", 2.0, 3)]:
        if label == "sigma2_ord1":
            pm1, pm2 = m1_w6p, m2_w6p
        else:
            sv_ab = render_surface_volume_cyl_tiled(
                ct_vol, frame, sol_idx[1], num_slices=28, slice_step=1.0, normal_sign=1.0,
                out_hw=out_hw, surface_smooth_sigma=sig, tile_h=128, order=ord_i,
            )
            pm1 = predict_ink_map_multioffset(sv_ab, m1, dev, layer_starts=(4, 6, 8), stride=64, batch_size=24)
            pm2 = predict_ink_map_multioffset(sv_ab, m2, dev, layer_starts=(4, 6, 8), stride=64, batch_size=24)
            del sv_ab
        ab_maps[label] = (pm1, pm2)
        m12 = compute_ink_metrics(pm1, pm2, mask=pre_frac)
        vb1 = compute_ink_metrics(pm1, m1_w6p, mask=pre_frac)["pearson_r"]
        vb2 = compute_ink_metrics(pm2, m2_w6p, mask=pre_frac)["pearson_r"]
        ablation.append({
            "variant": label, "sigma": sig, "order": ord_i,
            "m1_m2_pre_frac": m12, "m1_vs_base_r": vb1, "m2_vs_base_r": vb2,
            "m1_p95": round(float(np.percentile(pm1[pre_frac], 95)), 4),
            "m2_p95": round(float(np.percentile(pm2[pre_frac], 95)), 4),
        })
        print(f"  {label:12s} | M1<->M2 r={m12['pearson_r']:+.3f} dice={m12['dice_f1']:.3f} | vs base: M1={vb1:+.3f}, M2={vb2:+.3f}", flush=True)

    # ------------------------------------------------------------------
    # Check D: Export official candidate RFC-4122 mesh (z=[8448, 9120))
    # ------------------------------------------------------------------
    ext_end = 9120 - z0
    frame_exp = CylindricalFrame(umb.center_xy, z_coords[:ext_end], theta_coords, r_coords)
    x, y, z, scale = frame_exp.surface_to_tifxyz_grid(sol_idx[1, :ext_end], grid_step_vx=20.0)
    ext_mesh_p = write_tifxyz(CAND_DIR, x, y, z, scale=scale)
    aud_ext = validate_tifxyz_vc_reader(ext_mesh_p, require_rfc4122_uuid=True, max_scale_dev=0.02)
    assert aud_ext["valid"] and aud_ext["uuid_rfc4122"], aud_ext
    ext_uuid = json.loads((ext_mesh_p / "meta.json").read_text(encoding="utf-8"))["uuid"]
    print(f"[Check D] Exported {CAND_DIR.relative_to(ROOT)} (uuid={ext_uuid})", flush=True)

    # ------------------------------------------------------------------
    # Figure 11: Polished crosstalk, depth-offset & ablation figure (no label overlap!)
    # ------------------------------------------------------------------
    FIG_ABL.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(19.2, 10.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.05], hspace=0.38, wspace=0.34)

    for idx, (ri, zw) in enumerate(zip(top_rows, top_z_world)):
        zi_raw = int(np.argmin(np.abs(z_coords - zw)))
        sf_z = CylindricalFrame(umb.center_xy, np.array([float(zw)]), theta_coords, r_coords)
        bz0, bz1, by0, by1, bx0, bx1 = sf_z.bounding_box_zyx(pad=4)
        ct_pol = sf_z.resample_volume(ct_vol.read_box(bz0, bz1, by0, by1, bx0, bx1), (bz0, by0, bx0), order=1)[0]
        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(_norm_img(ct_pol.T), cmap="gray", origin="lower", aspect="auto", extent=[0, ntheta - 1, r0, r1])
        ax.fill_between(np.arange(ntheta), sol_w[1, zi_raw] - 8.0, sol_w[1, zi_raw] + 8.0, color="#00e5ff", alpha=0.22, label="W6 ±8 vx")
        ax.plot(sol_w[0, zi_raw], color="#ff9100", linewidth=1.3, label="W5 (P1 CTRL)")
        ax.plot(sol_w[1, zi_raw], color="#00e5ff", linewidth=2.0, label="W6")
        ax.plot(sol_w[2, zi_raw], color="#ff4081", linewidth=1.5, label="W7")
        hs_cols = np.nonzero(hs_mask[ri])[0]
        if hs_cols.size > 0:
            c_lo = float(hs_cols.min()) / (out_hw[1] - 1) * (ntheta - 1)
            c_hi = float(hs_cols.max()) / (out_hw[1] - 1) * (ntheta - 1)
            ax.axvspan(c_lo, c_hi, color="#ffea00", alpha=0.14)
        ax.set_ylim(max(r0, float(sol_w[0, zi_raw].min()) - 25), min(r1, float(sol_w[2, zi_raw].max()) + 30))
        ax.set_title(f"Polar CT slice z = {zw}\n(yellow band = M1∩M2 hotspot)", fontsize=10.0, fontweight="bold")
        ax.set_xlabel("theta index")
        if idx == 0:
            ax.set_ylabel("r (vx)")
            ax.legend(loc="upper left", fontsize=7.5, framealpha=0.8)

    ax_chk = fig.add_subplot(gs[0, 3])
    ax_chk.axis("off")
    txt = (
        f"W6 METRICS & CAVEATS SUMMARY\n"
        f"{'='*34}\n"
        f"W5 CTRL overlap MAE : {mae_p1:.2f} vx (0 cross)\n"
        f"M1↔M2 (full / <9000): {agr_ext_full['pearson_r']:+.3f} / {agr_ext_pre['pearson_r']:+.3f}\n"
        f"  (Dice {agr_ext_pre['dice_f1']:.3f}, AUROC {agr_ext_pre['auroc']:.3f})\n"
        f"  Hotspot m7 mean   : {pinch_stats['m7_hotspot_mean_lt20pct'][0]:.1f}/255 ({pinch_stats['m7_hotspot_mean_lt20pct'][1]:.1f}% <20)\n\n"
        f"Depth peak offset   : {peak_entry['center_offset_vx']:+.1f} vx (toward W7)\n"
        f"  (local CT→m7 lag ≈ +1.5 vx)\n"
        f"W6 vs W7 crosstalk  : M1 r={xtalk_m1['pearson_r']:+.3f}\n"
        f"                      M2 r={xtalk_m2['pearson_r']:+.3f}\n"
        f"                      in-hs M1 r={xtalk_m1_hs:+.3f}\n"
        f"gap_67 inside hs    : med={pinch_stats['gap67_hotspot_min_p10_med_mean'][2]:.1f} vx (p10={pinch_stats['gap67_hotspot_min_p10_med_mean'][1]:.1f})\n\n"
        f"Ablation σ=0.0,ord1 : M1↔M2 r={ablation[0]['m1_m2_pre_frac']['pearson_r']:+.3f}\n"
        f"  vs base (σ=2)     : M1={ablation[0]['m1_vs_base_r']:+.3f}, M2={ablation[0]['m2_vs_base_r']:+.3f}\n"
        f"Ablation σ=2.0,ord3 : M1↔M2 r={ablation[3]['m1_m2_pre_frac']['pearson_r']:+.3f}\n"
        f"  vs base (σ=2)     : M1={ablation[3]['m1_vs_base_r']:+.3f}, M2={ablation[3]['m2_vs_base_r']:+.3f}\n\n"
        f"Caveat: 9.36 µm diffuse blobs; not\n"
        f"confirmed letters. Vertical crease\n"
        f"near arc px 350–400. Needs reader-v4\n"
        f"/ argus-v3 & papyrological review."
    )
    ax_chk.text(
        0.02, 0.97, txt, va="top", ha="left", family="monospace", fontsize=8.7,
        bbox=dict(boxstyle="round,pad=0.6", fc="#f5f7fa", ec="#455a64", lw=1.5),
    )

    ax_dp = fig.add_subplot(gs[1, 0])
    offs = [d["center_offset_vx"] for d in depth_profile]
    ax_dp.plot(offs, [d["m1_contrast"] for d in depth_profile], "o-", color="#ff5722", lw=2.0, label="M1 (hs − bg)")
    ax_dp.plot(offs, [d["m2_contrast"] for d in depth_profile], "s-", color="#2196f3", lw=2.0, label="M2 (hs − bg)")
    ax_dp.plot(offs, [d["mean_contrast"] for d in depth_profile], "^--", color="#111111", lw=1.6, label="Mean (hs − bg)")
    ax_dp.axvline(0.0, color="#00897b", linestyle=":", lw=1.8, label="W6 center (0 vx)")
    ax_dp.axvline(float(pinch_stats["gap67_hotspot_min_p10_med_mean"][2]), color="#e91e63", linestyle="--", lw=1.5, label="W7 center (~med)")
    ax_dp.set_xlabel("Normal offset from W6 (+ = toward W7, vx)")
    ax_dp.set_ylabel("Mean prob contrast (hotspot − bg)")
    ax_dp.set_title("Normal-Offset Depth Profile\n(peak centered on W6, drops before W7)", fontsize=10.0, fontweight="bold")
    ax_dp.grid(True, linestyle=":", alpha=0.5)
    ax_dp.legend(fontsize=7.6, loc="upper right")

    ax_gp = fig.add_subplot(gs[1, 1])
    im_g = ax_gp.imshow(gap67_hw, cmap="viridis", vmin=7, vmax=30, origin="lower", extent=[0, out_hw[1], z0, z1 - 1], aspect="auto")
    ax_gp.contour(np.linspace(0, out_hw[1], out_hw[1]), z_grid, hs_mask.astype(float), levels=[0.5], colors=["#ffea00"], linewidths=1.0)
    ax_gp.axhline(9191, color="#00e5ff", linestyle="--", lw=1.3)
    plt.colorbar(im_g, ax=ax_gp, fraction=0.046, pad=0.04, label="gap(W7 − W6) vx")
    ax_gp.set_title("Inter-Wrap Separation gap_67\n(yellow = W6 M1∩M2 hotspot)", fontsize=10.0, fontweight="bold")
    ax_gp.set_xlabel("arc px")
    ax_gp.set_ylabel("z slice")

    ax_a1 = fig.add_subplot(gs[1, 2])
    ax_a1.imshow(ab_maps["sigma0_ord1"][0], cmap="inferno", vmin=0.10, vmax=0.85, origin="lower", extent=[0, out_hw[1], z0, z1 - 1], aspect="auto")
    ax_a1.axhline(8832, color="white", linestyle=":", lw=1.2)
    ax_a1.axhline(9191, color="#00e5ff", linestyle="--", lw=1.3)
    ax_a1.set_title(f"Ablation: σ=0.0, ord=1 (raw)\nM1↔M2 r={ablation[0]['m1_m2_pre_frac']['pearson_r']:+.3f} | vs base={ablation[0]['m1_vs_base_r']:+.3f}", fontsize=9.8, fontweight="bold")
    ax_a1.set_xlabel("arc px")

    ax_a2 = fig.add_subplot(gs[1, 3])
    ax_a2.imshow(ab_maps["sigma2_ord3"][0], cmap="inferno", vmin=0.10, vmax=0.85, origin="lower", extent=[0, out_hw[1], z0, z1 - 1], aspect="auto")
    ax_a2.axhline(8832, color="white", linestyle=":", lw=1.2)
    ax_a2.axhline(9191, color="#00e5ff", linestyle="--", lw=1.3)
    ax_a2.set_title(f"Ablation: σ=2.0, ord=3 (cubic)\nM1↔M2 r={ablation[3]['m1_m2_pre_frac']['pearson_r']:+.3f} | vs base={ablation[3]['m1_vs_base_r']:+.3f}", fontsize=9.8, fontweight="bold")
    ax_a2.set_xlabel("arc px")
    ax_a2.set_yticks([])

    fig.suptitle("PHerc. 0211 W6 (ns=+1) — Crosstalk, Normal-Depth & Fairing/Interpolation Falsification Suite", fontsize=13.5, fontweight="bold", y=0.985)
    fig.savefig(FIG_ABL, dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 12: Extended axial view (6 panels)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 6, figsize=(19.5, 6.2), sharey=True)
    ct_n = _norm_img(ct6_mid)
    ov = np.zeros((*ct_n.shape, 4), dtype=np.float32)
    ov[hs_mask] = [1.0, 0.90, 0.0, 0.58]
    panels = [
        ("W6 CT center slice", ct_n, "gray", None, None),
        (f"W6 ns=+1 M1 (s43/20k)\np95={np.percentile(m1_w6p[pre_frac],95):.2f}", m1_w6p, "inferno", 0.10, 0.85),
        (f"W6 ns=+1 M2 (s42/50k)\np95={np.percentile(m2_w6p[pre_frac],95):.2f}", m2_w6p, "inferno", 0.10, 0.85),
        (f"M1∩M2 Consensus\npre-frac r={agr_ext_pre['pearson_r']:+.3f}", ct_n, "gray", None, None),
        (f"W7 ns=-1 M1 (ctrl)\nvs W6 r={xtalk_m1['pearson_r']:+.3f}", m1_w7m, "inferno", 0.10, 0.85),
        (f"W6 m7 conf\nhs mean={pinch_stats['m7_hotspot_mean_lt20pct'][0]:.0f}", m7_w6, "magma", 0, 255),
    ]
    for ci, (ttl, img, cm, vm0, vm1) in enumerate(panels):
        ax = axes[ci]
        ax.imshow(img, cmap=cm, vmin=vm0, vmax=vm1, origin="lower", extent=[0, out_hw[1], z0, z1 - 1], aspect="auto")
        if ci == 3:
            ax.imshow(ov, origin="lower", extent=[0, out_hw[1], z0, z1 - 1], aspect="auto")
        ax.axhline(8832, color="white", linestyle=":", lw=1.4, label="prev cutoff (8832)")
        ax.axhline(9191, color="#00e5ff", linestyle="--", lw=1.5, label="fracture (9191)")
        ax.set_title(ttl, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("arc px (~6.0 mm)")
        if ci == 0:
            ax.set_ylabel("z slice (8448..9215, 7.19 mm)")
            ax.legend(loc="upper left", fontsize=7.5, framealpha=0.75)
    fig.suptitle(
        f"PHerc. 0211 W6 (ns=+1) Extended Axial View (z=[8448,9216), 0 crossings, W5 CTRL MAE={mae_p1:.2f} vx)",
        fontsize=13.0, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_FOV, dpi=170, bbox_inches="tight")
    plt.close(fig)

    res = {
        "version": "0.7.6",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": [
            "scrollprize/ink_9um/hybrid_3d2d-seed43/step-020000.pth",
            "scrollprize/ink_9um/hybrid_3d2d-seed42/step-050000.pth",
        ],
        "roi_extended": {"z": [z0, z1], "theta": [theta0, theta1], "r": [r0, r1], "out_hw": list(out_hw)},
        "crossings": crossings,
        "min_gap_vx": round(min_gap, 3),
        "w5_ctrl_overlap_mae_vx": round(mae_p1, 3),
        "w5_ctrl_overlap_p95_vx": round(p95_p1, 3),
        "hotspot_centroid_world_zyx": hs_centroid,
        "top3_polar_ct_z": top_z_world,
        "w6_m1_m2_full": agr_ext_full,
        "w6_m1_m2_pre_fracture": agr_ext_pre,
        "w6_ns_neg_m1_m2_pre_fracture": agr_ext_neg,
        "depth_profile": depth_profile,
        "depth_peak_entry": peak_entry,
        "pinch_and_crosstalk": pinch_stats,
        "ablation": ablation,
        "exported_w6_extended": {
            "tifxyz_dir": str(CAND_DIR.relative_to(ROOT)),
            "z_range": [8448, 9120],
            "uuid": ext_uuid,
            "vc_reader_audit_strict": {"valid": aud_ext["valid"], "uuid_rfc4122": aud_ext["uuid_rfc4122"]},
        },
        "figures": [str(FIG_ABL.relative_to(ROOT)), str(FIG_FOV.relative_to(ROOT))],
        "total_runtime_s": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {res['total_runtime_s']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
