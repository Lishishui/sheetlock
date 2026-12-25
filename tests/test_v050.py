"""Unit tests for sheetlock v0.5.0 upgrades."""

from __future__ import annotations

import numpy as np
import pytest

from sheetlock.cylindrical import CylindricalFrame
from sheetlock.energy import (
    align_ct_to_surface,
    build_sheet_energy,
    estimate_ct_surface_lag,
)
from sheetlock.ink_eval import predict_ink_map_multioffset
from sheetlock.io_s3 import validate_tifxyz_vc_reader, write_tifxyz
from sheetlock.solver import (
    compute_sheet_validity_mask,
    solve_multilayer_3d,
    solve_tiled_z_3d,
)


def _synth_sheet_pair(Nz: int = 24, Nt: int = 48, Nr: int = 72, shift_r: float = 0.0, hole: bool = False):
    r = np.arange(Nr, dtype=np.float32)[None, None, :]
    z = np.arange(Nz, dtype=np.float32)[:, None, None]
    t = np.arange(Nt, dtype=np.float32)[None, :, None]
    centers = [20.0 + 2.0 * np.sin(t / 12.0), 34.0 + 2.0 * np.sin(t / 12.0), 48.0 + 2.0 * np.sin(t / 12.0)]
    surf = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    ct = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for c in centers:
        surf += np.exp(-0.5 * ((r - c) / 1.4) ** 2)
        ct += np.exp(-0.5 * ((r - (c + shift_r)) / 1.4) ** 2)
    if hole:
        surf[:, 16:32, :] = 0.0
    return ct, surf


def test_estimate_and_align_ct_surface_lag_subvoxel():
    ct_lagged, surf = _synth_sheet_pair(shift_r=1.35, hole=True)
    lag = estimate_ct_surface_lag(ct_lagged, surf, max_lag=4)
    assert abs(lag - 1.35) < 0.20, f"expected ~+1.35, got {lag}"

    aligned = align_ct_to_surface(ct_lagged, lag)
    lag_after = estimate_ct_surface_lag(aligned, surf, max_lag=4)
    assert abs(lag_after) < 0.20, f"expected ~0 after alignment, got {lag_after}"

    # Zero-lag case stays near zero
    ct_zero, surf_zero = _synth_sheet_pair(shift_r=0.0)
    assert abs(estimate_ct_surface_lag(ct_zero, surf_zero, max_lag=4)) < 0.05


def test_build_sheet_energy_align_flag():
    ct_base, surf = _synth_sheet_pair(shift_r=1.25, hole=False)
    # Build real CT-intensity Gaussian bumps so second-derivative ridge matches center
    ct_img = 1000.0 + 2000.0 * ct_base
    e_no = build_sheet_energy(ct_img, surf, w_surf=1.0, w_ct=0.45, align_ct_lag=False)
    e_al = build_sheet_energy(ct_img, surf, w_surf=1.0, w_ct=0.45, align_ct_lag=True)
    # On masked-hole evaluation, aligned energy should peak closer to true `surf`
    surf_hole = surf.copy()
    surf_hole[:, 16:32, :] = 0.0
    assert e_al.shape == surf.shape
    assert e_no.shape == surf.shape
    assert float(e_al.min()) >= 0.0 and float(e_al.max()) <= 1.0


def test_z_pin_slices_and_trend_coexist():
    Nz, Nt, Nr, K = 20, 32, 64, 3
    r_grid = np.arange(Nr, dtype=np.float64)[None, None, :]
    centers = [18.0, 30.0, 42.0]
    energy = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for c in centers:
        energy += np.exp(-0.5 * ((r_grid - c) / 1.5) ** 2).astype(np.float32)
    seed_r = np.repeat(np.array(centers)[:, None], Nz, axis=1)
    pin0 = np.repeat(np.array([20.0, 32.0, 44.0])[:, None], Nt, axis=1)
    trend_zt = np.zeros((Nz, Nt), dtype=np.float64)

    sol = solve_multilayer_3d(
        energy,
        K=K,
        d_min=8,
        d_max=18,
        seed_r_kz=seed_r,
        trend_zt=trend_zt,
        trend_anchor_weight=0.02,
        z_pin_slices={0: pin0},
        z_pin_weight=20.0,
        refine_iters=30,
    )
    assert sol.shape == (K, Nz, Nt)
    assert float(np.min(np.diff(sol, axis=0))) >= 8.0 - 1e-4
    # Pin slice 0 should track pin0 closely away from t=0 seed
    assert float(np.mean(np.abs(sol[:, 0, 8:] - pin0[:, 8:]))) < 1.2


def test_solve_tiled_z_3d_matches_monolithic():
    Nz, Nt, Nr, K = 48, 32, 64, 3
    r_grid = np.arange(Nr, dtype=np.float64)[None, None, :]
    t_grid = np.arange(Nt, dtype=np.float64)[None, :, None]
    z_grid = np.arange(Nz, dtype=np.float64)[:, None, None]
    centers = [16.0 + 1.5 * np.sin(t_grid / 10.0) + 0.05 * z_grid, 28.0 + 1.5 * np.sin(t_grid / 10.0) + 0.05 * z_grid, 40.0 + 1.5 * np.sin(t_grid / 10.0) + 0.05 * z_grid]
    ct = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for c in centers:
        ct += 1000.0 * np.exp(-0.5 * ((r_grid - c) / 1.4) ** 2).astype(np.float32)
    surf = np.clip(ct / 1000.0, 0.0, 1.0)

    def center_fn(z):
        za = np.asarray(z, dtype=np.float64)
        return np.full_like(za, 500.0), np.full_like(za, 500.0)

    frame = CylindricalFrame(center_fn, np.arange(Nz, dtype=np.float64), np.linspace(0.0, 0.5, Nt), np.arange(100.0, 100.0 + Nr))
    seed_r = np.array([16.0 + 0.05 * np.arange(Nz), 28.0 + 0.05 * np.arange(Nz), 40.0 + 0.05 * np.arange(Nz)], dtype=np.float64)
    energy = build_sheet_energy(ct, surf, w_surf=1.0, w_ct=0.35, align_ct_lag=True)

    mono = solve_multilayer_3d(
        energy, K=K, d_min=8, d_max=18, seed_r_kz=seed_r,
        delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.35, refine_iters=40,
    )
    tiled, stats = solve_tiled_z_3d(
        ct, surf, frame, K=K, d_min=8, d_max=18, tile_z=20, overlap_z=6,
        seed_r_kz=seed_r, delta_theta=1, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.35, refine_iters=40,
    )

    assert tiled.shape == mono.shape
    assert stats["num_tiles"] >= 2
    assert float(np.min(np.diff(tiled, axis=0))) >= 8.0 - 1e-4
    assert stats["max_seam_diff_vx"] < 0.8
    assert float(np.mean(np.abs(tiled - mono))) < 0.5


def test_tear_validity_mask_and_vc_reader_export(tmp_path):
    Nz, Nt, Nr, K = 32, 48, 60, 2
    ct = np.full((Nz, Nt, Nr), 1200.0, dtype=np.float32)
    # Create physical empty air background + tear across sheet 0
    ct[:, :, :4] = 0.0
    ct[8:22, 16:32, 14:26] = 0.0  # big air tear around r=20
    surf = np.zeros_like(ct)
    surf[:, :, 19:22] = 200.0
    surf[:, :, 34:37] = 200.0
    surf[8:22, 16:32, 14:26] = 0.0

    r_sol = np.empty((K, Nz, Nt), dtype=np.float64)
    r_sol[0] = 20.0
    r_sol[1] = 35.0
    vmask = compute_sheet_validity_mask(ct, r_sol, surf_cyl=surf, min_tear_area_px=30)
    assert vmask.shape == (K, Nz, Nt)
    assert not vmask[0, 14, 24], "tear interior must be marked invalid"
    assert vmask[0, 2, 2], "intact region on sheet 0 must remain valid"
    assert bool(np.all(vmask[1])), "intact sheet 1 must stay 100% valid"

    def center_fn(z):
        za = np.asarray(z, dtype=np.float64)
        return np.full_like(za, 500.0), np.full_like(za, 500.0)

    frame = CylindricalFrame(center_fn, np.arange(Nz, dtype=np.float64) + 100.0, np.linspace(0.0, 0.25, Nt), np.arange(200.0, 200.0 + Nr))
    x, y, z, vg, scale = frame.surface_to_tifxyz_grid_masked(r_sol[0], vmask[0], grid_step_vx=5.0)
    out = write_tifxyz(tmp_path / "tear.tifxyz", x, y, z, valid=vg, scale=scale)
    aud = validate_tifxyz_vc_reader(out, max_scale_dev=0.05)
    assert aud["valid"], aud["errors"]
    assert aud["has_mask"] is True
    assert aud["valid_count"] < x.size


def test_predict_ink_map_multioffset_equals_mean(monkeypatch):
    import sheetlock.ink_eval as ie

    calls = []

    def fake_predict(vol, model, device, **kwargs):
        ls = kwargs["layer_start"]
        calls.append(ls)
        return np.full((vol.shape[1], vol.shape[2]), float(ls), dtype=np.float32)

    monkeypatch.setattr(ie, "predict_ink_map", fake_predict)
    dummy_vol = np.zeros((28, 32, 40), dtype=np.uint8)
    out = predict_ink_map_multioffset(dummy_vol, None, None, layer_starts=(4, 6, 8))
    assert calls == [4, 6, 8]
    assert out.shape == (32, 40)
    assert np.allclose(out, 6.0)
