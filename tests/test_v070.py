"""Unit tests for sheetlock v0.7.0 curvilinear characteristic-frame coupled min-cut."""

from __future__ import annotations

import numpy as np

from sheetlock.cylindrical import CylindricalFrame
from sheetlock.energy import (
    build_sheet_energy,
    estimate_macro_trend,
    estimate_slope_field_3d,
    integrate_wrap_characteristics,
)
from sheetlock.solver import solve_multilayer_3d, solve_tiled_z_3d


def _make_pinching_fold(Nz: int = 24, Nt: int = 80, Nr: int = 128):
    """Build 4 pinching wraps: inner pair slopes +0.42 vx/col, outer pair slopes -0.42 vx/col."""
    r = np.arange(Nr, dtype=np.float64)[None, None, :]
    t = np.arange(Nt, dtype=np.float64)[None, :]
    gt = np.stack(
        [
            np.broadcast_to(20.0 + 0.42 * t, (Nz, Nt)),
            np.broadcast_to(32.0 + 0.42 * t, (Nz, Nt)),
            np.broadcast_to(96.0 - 0.42 * t, (Nz, Nt)),
            np.broadcast_to(108.0 - 0.42 * t, (Nz, Nt)),
        ],
        axis=0,
    ).astype(np.float64)
    ct = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for k in range(4):
        ct += (1200.0 * np.exp(-0.5 * ((r - gt[k, :, :, None]) / 1.4) ** 2)).astype(np.float32)
    surf = np.clip(ct / 1200.0, 0.0, 1.0)
    return ct, surf, gt


def test_estimate_slope_field_3d_separates_pinch_signs():
    ct, surf, _ = _make_pinching_fold()
    energy = build_sheet_energy(ct, surf, w_surf=1.0, w_ct=0.35, align_ct_lag=False)
    slope = estimate_slope_field_3d(ct, energy_ztr=energy, radial_pool_sigma=18.0)
    assert slope.shape == ct.shape
    s_in = float(np.median(slope[8:16, 15:65, 25:50]))
    s_out = float(np.median(slope[8:16, 15:65, 78:103]))
    assert s_in > 0.25, f"expected positive inner pinch slope, got {s_in}"
    assert s_out < -0.25, f"expected negative outer pinch slope, got {s_out}"


def test_integrate_wrap_characteristics_single_and_two_sided():
    Nz, Nt, Nr, K = 12, 48, 96, 3
    slope = np.full((Nz, Nt, Nr), 0.25, dtype=np.float64)
    slope[:, :, 55:] = -0.15
    s0 = np.repeat(np.array([[20.0], [34.0], [72.0]]), Nz, axis=1)
    s1 = np.repeat(np.array([[31.5], [45.5], [64.8]]), Nz, axis=1)

    g1 = integrate_wrap_characteristics(slope, s0, d_min=8, d_max=[20, 60], seed_t=0)
    assert g1.shape == (K, Nz, Nt)
    assert np.allclose(g1[:, :, 0], s0, atol=1e-6)
    assert float(np.min(np.diff(g1, axis=0))) >= 8.0 - 1e-6
    assert g1[0, 6, -1] > g1[0, 6, 0] + 6.0
    assert g1[2, 6, -1] < g1[2, 6, 0] - 4.0

    g2 = integrate_wrap_characteristics(slope, s0, d_min=8, d_max=[20, 60], seed_t=0, extra_seeds={Nt - 1: s1})
    assert np.allclose(g2[:, :, 0], s0, atol=1e-6)
    assert np.allclose(g2[:, :, -1], s1, atol=1e-6)
    assert float(np.min(np.diff(g2, axis=0))) >= 8.0 - 1e-6


def test_curvilinear_mincut_beats_1d_trend_on_pinching_fold():
    # Steep pinching fold mimicking real Tile 2 (85+ vx radial shear + 30-col surf dropout)
    Nz, Nt, Nr = 24, 96, 144
    r = np.arange(Nr, dtype=np.float64)[None, None, :]
    t = np.arange(Nt, dtype=np.float64)[None, :]
    gt = np.stack(
        [
            np.broadcast_to(16.0 + 0.50 * t, (Nz, Nt)),
            np.broadcast_to(28.0 + 0.50 * t, (Nz, Nt)),
            np.broadcast_to(116.0 - 0.50 * t, (Nz, Nt)),
            np.broadcast_to(128.0 - 0.50 * t, (Nz, Nt)),
        ],
        axis=0,
    ).astype(np.float64)
    ct = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for k in range(4):
        ct += (1200.0 * np.exp(-0.5 * ((r - gt[k, :, :, None]) / 1.4) ** 2)).astype(np.float32)
    surf = np.clip(ct / 1200.0, 0.0, 1.0)
    # Realistic m7 dropout where 1D trend anchor fails badly on diverging wraps
    surf[:, 28:68, :] = 0.0
    energy = build_sheet_energy(ct, surf, w_surf=1.0, w_ct=0.35, align_ct_lag=False)
    seed_r = gt[:, :, 0].copy()
    d_min = 6
    d_max = [24, 110, 24]

    trend_zt = estimate_macro_trend(ct)
    sol_1d = solve_multilayer_3d(
        energy, K=4, d_min=d_min, d_max=d_max, seed_r_kz=seed_r,
        delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.35,
        trend_zt=trend_zt, trend_anchor_weight=0.02, refine_iters=40,
    )

    slope_3d = estimate_slope_field_3d(ct, energy_ztr=energy, radial_pool_sigma=18.0)
    guide = integrate_wrap_characteristics(slope_3d, seed_r, d_min=d_min, d_max=d_max, seed_t=0)
    sol_curv = solve_multilayer_3d(
        energy, K=4, d_min=d_min, d_max=d_max, seed_r_kz=seed_r,
        delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.35,
        guide_kzt=guide, guide_band=18, guide_anchor_weight=0.01, guide_quad_weight=0.0025,
        refine_iters=40,
    )

    mae_1d = float(np.mean(np.abs(sol_1d - gt)))
    mae_curv = float(np.mean(np.abs(sol_curv - gt)))
    assert float(np.min(np.diff(sol_curv, axis=0))) >= d_min - 1e-4
    assert mae_curv < 1.5, f"expected curvilinear MAE < 1.5 vx on strong pinch+dropout, got {mae_curv:.2f}"
    assert mae_curv < mae_1d * 0.5, f"expected curvilinear ({mae_curv:.2f}) << 1D trend ({mae_1d:.2f})"

    # Ensure uncoupled path (couple_inter_sheet=False), soft_anchors_kzt, and z_pin_slices work together
    pin = gt[:, 4, :].copy()
    sol_ind = solve_multilayer_3d(
        energy, K=4, d_min=1, d_max=None, seed_r_kz=seed_r,
        soft_anchors_kzt=gt, soft_anchor_weight=0.05,
        z_pin_slices={4: pin}, z_pin_weight=8.0,
        couple_inter_sheet=False, guide_kzt=guide, refine_iters=20,
    )
    assert float(np.mean(np.abs(sol_ind - gt))) < 1.5


def test_solve_tiled_z_3d_curvilinear_pinch():
    ct, surf, gt = _make_pinching_fold(Nz=40, Nt=64, Nr=128)
    Nz, Nt, Nr = ct.shape
    seed_r = gt[:, :, 0].copy()

    def center_fn(z):
        za = np.asarray(z, dtype=np.float64)
        return np.full_like(za, 500.0), np.full_like(za, 500.0)

    frame = CylindricalFrame(center_fn, np.arange(Nz, dtype=np.float64), np.linspace(0.0, 0.5, Nt), np.arange(100.0, 100.0 + Nr))
    sol, stats = solve_tiled_z_3d(
        ct, surf, frame, K=4, d_min=6, d_max=[24, 90, 24], tile_z=24, overlap_z=8,
        seed_r_kz=seed_r, delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.35,
        use_curvilinear_guide=True, radial_pool_sigma=18.0, refine_iters=30,
    )
    assert sol.shape == gt.shape
    assert stats["curvilinear_guide"] is True
    assert float(np.min(np.diff(sol, axis=0))) >= 6.0 - 1e-4
    assert float(np.mean(np.abs(sol - gt))) < 1.5
    assert stats["max_seam_diff_vx"] < 1.5
