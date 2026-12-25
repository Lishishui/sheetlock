"""Unit tests for sheetlock v0.6.0 upgrades."""

from __future__ import annotations

import numpy as np

from sheetlock.cylindrical import CylindricalFrame
from sheetlock.energy import estimate_radial_shear
from sheetlock.solver import solve_multilayer_3d, solve_tiled_z_3d
from sheetlock.surface_volume import render_surface_volume_cyl


def test_estimate_radial_shear_parallel_vs_pinch():
    Nz, Nt, Nr = 32, 80, 96
    r = np.arange(Nr, dtype=np.float32)[None, None, :]
    t = np.arange(Nt, dtype=np.float32)[None, :, None]

    # Parallel sheets: inner and outer halves share identical slope
    ct_par = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for c in (18.0, 32.0, 60.0, 74.0):
        ct_par += np.exp(-0.5 * ((r - (c + 0.15 * t)) / 1.5) ** 2)
    sh_par = estimate_radial_shear(ct_par)

    # Pinched sheets: inner slopes upward (+0.5), outer slopes downward (-0.5)
    ct_pinch = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for c in (16.0, 28.0):
        ct_pinch += np.exp(-0.5 * ((r - (c + 0.45 * t)) / 1.5) ** 2)
    for c in (66.0, 78.0):
        ct_pinch += np.exp(-0.5 * ((r - (c - 0.45 * t)) / 1.5) ** 2)
    sh_pinch = estimate_radial_shear(ct_pinch)

    assert sh_par < 8.0, f"expected low shear for parallel wraps, got {sh_par}"
    assert sh_pinch > 25.0, f"expected high shear for pinching wraps, got {sh_pinch}"
    assert sh_pinch > 4.0 * max(sh_par, 1.0)


def test_z_pin_weights_map_confidence_relaxation():
    Nz, Nt, Nr, K = 16, 32, 64, 2
    r = np.arange(Nr, dtype=np.float64)[None, None, :]
    energy = (
        np.exp(-0.5 * ((r - 20.0) / 1.5) ** 2) + np.exp(-0.5 * ((r - 40.0) / 1.5) ** 2)
    ).astype(np.float32)
    energy = np.repeat(energy, Nz, axis=0)
    energy = np.repeat(energy, Nt, axis=1)
    seed_r = np.repeat(np.array([[20.0], [40.0]]), Nz, axis=1)
    # Wrong pin at z=0 shifted +8 vx away from true ridge
    bad_pin = np.repeat(np.array([[28.0], [48.0]]), Nt, axis=1)

    sol_strong = solve_multilayer_3d(
        energy, K=K, d_min=8, d_max=28, seed_r_kz=seed_r,
        z_pin_slices={0: bad_pin}, z_pin_weight=8.0,
        z_pin_weights_map={0: np.ones((K, Nt))}, refine_iters=30,
    )
    sol_low = solve_multilayer_3d(
        energy, K=K, d_min=8, d_max=28, seed_r_kz=seed_r,
        z_pin_slices={0: bad_pin}, z_pin_weight=8.0,
        z_pin_weights_map={0: np.full((K, Nt), 0.01)}, refine_iters=30,
    )
    err_strong = float(np.mean(np.abs(sol_strong[:, 0, 8:] - np.array([[20.0], [40.0]]))))
    err_low = float(np.mean(np.abs(sol_low[:, 0, 8:] - np.array([[20.0], [40.0]]))))
    assert err_low < err_strong - 2.0, f"expected low-confidence pin to relax to true ridge ({err_low:.2f} vs {err_strong:.2f})"


def test_solve_tiled_z_3d_shear_gating_and_zero_crossings():
    Nz, Nt, Nr, K = 40, 48, 80, 3
    r = np.arange(Nr, dtype=np.float32)[None, None, :]
    t = np.arange(Nt, dtype=np.float32)[None, :, None]
    centers = [18.0 + 0.1 * t, 32.0 + 0.1 * t, 46.0 + 0.1 * t]
    ct = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for c in centers:
        ct += 1000.0 * np.exp(-0.5 * ((r - c) / 1.4) ** 2)
    surf = np.clip(ct / 1000.0, 0.0, 1.0)

    def center_fn(z):
        za = np.asarray(z, dtype=np.float64)
        return np.full_like(za, 500.0), np.full_like(za, 500.0)

    frame = CylindricalFrame(center_fn, np.arange(Nz, dtype=np.float64), np.linspace(0.0, 0.4, Nt), np.arange(100.0, 100.0 + Nr))
    seed_r = np.repeat(np.array([[18.0], [32.0], [46.0]]), Nz, axis=1)
    sol, stats = solve_tiled_z_3d(
        ct, surf, frame, K=K, d_min=8, d_max=22, tile_z=24, overlap_z=8,
        seed_r_kz=seed_r, trend_anchor_weight=0.02, shear_gate=True,
        confidence_seam_pins=True, refine_iters=25,
    )
    assert sol.shape == (K, Nz, Nt)
    assert float(np.min(np.diff(sol, axis=0))) >= 8.0 - 1e-4
    assert len(stats["tile_shear_p95_vx"]) == stats["num_tiles"]
    assert len(stats["tile_eff_trend_w"]) == stats["num_tiles"]
    assert stats["confidence_seam_pins"] is True


def test_render_surface_volume_c2_fairing_reduces_staircase_ripple():
    Nz, Nt, Nr = 32, 48, 60
    r_grid = np.arange(Nr, dtype=np.float32)[None, None, :]
    ct_cyl = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    # Uniform bright sheet at r=30
    ct_cyl = 200.0 * np.exp(-0.5 * ((r_grid - 30.0) / 2.0) ** 2)

    def center_fn(z):
        za = np.asarray(z, dtype=np.float64)
        return np.full_like(za, 200.0), np.full_like(za, 200.0)

    frame = CylindricalFrame(center_fn, np.arange(Nz, dtype=np.float64), np.linspace(-0.2, 0.2, Nt), np.arange(100.0, 100.0 + Nr))
    # Build synthetic world box matching frame
    bz0, bz1, by0, by1, bx0, bx1 = frame.bounding_box_zyx(pad=8)
    Z, Y, X = np.meshgrid(np.arange(bz0, bz1), np.arange(by0, by1), np.arange(bx0, bx1), indexing="ij")
    rr = np.hypot(X - 200.0, Y - 200.0)
    ct_box = (200.0 * np.exp(-0.5 * ((rr - 130.0) / 2.0) ** 2)).astype(np.float32)

    # Inject ±1.2 vx checkerboard voxel-staircase jitter on surface
    yy, xx = np.meshgrid(np.arange(Nz), np.arange(Nt), indexing="ij")
    jitter = np.where((yy + xx) % 2 == 0, 1.2, -1.2)
    r_noisy = np.full((Nz, Nt), 30.0, dtype=np.float64) + jitter

    sv_raw = render_surface_volume_cyl(ct_box, frame, r_noisy, origin_zyx=(bz0, by0, bx0), num_slices=16, out_hw=(32, 48), surface_smooth_sigma=0.0)
    sv_c2 = render_surface_volume_cyl(ct_box, frame, r_noisy, origin_zyx=(bz0, by0, bx0), num_slices=16, out_hw=(32, 48), surface_smooth_sigma=2.0)

    # Center slice should be much smoother and brighter on true ridge after C^2 fairing
    assert float(np.std(sv_c2[8])) < 0.35 * float(np.std(sv_raw[8]))
    assert float(np.mean(sv_c2[8])) > float(np.mean(sv_raw[8]))
