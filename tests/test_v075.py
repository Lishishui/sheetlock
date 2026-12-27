"""Regression tests for sheetlock v0.7.5 (tiled C^2 surface-volume renderer & batched GPU robust_mad)."""

from __future__ import annotations

import numpy as np
import pytest

import sheetlock
from sheetlock.cylindrical import CylindricalFrame
from sheetlock.ink_eval import robust_mad_normalize
from sheetlock.surface_volume import (
    render_surface_volume_cyl,
    render_surface_volume_cyl_pair_tiled,
    render_surface_volume_cyl_tiled,
)


def _make_synthetic_scene():
    Nz, Nt, Nr = 40, 48, 64

    def center_fn(z):
        za = np.asarray(z, dtype=np.float64)
        return np.full_like(za, 200.0), np.full_like(za, 200.0)

    frame = CylindricalFrame(
        center_fn,
        np.arange(Nz, dtype=np.float64),
        np.linspace(-0.25, 0.25, Nt),
        np.arange(100.0, 100.0 + Nr),
    )
    bz0, bz1, by0, by1, bx0, bx1 = frame.bounding_box_zyx(pad=16)
    Z, Y, X = np.meshgrid(
        np.arange(bz0, bz1, dtype=np.float32),
        np.arange(by0, by1, dtype=np.float32),
        np.arange(bx0, bx1, dtype=np.float32),
        indexing="ij",
    )
    rr = np.hypot(X - 200.0, Y - 200.0)
    # Asymmetric sheet intensity so normal_sign=+1 and -1 differ cleanly
    ct_box = (
        180.0 * np.exp(-0.5 * ((rr - 130.0) / 2.2) ** 2)
        + 60.0 * np.exp(-0.5 * ((rr - 136.0) / 1.8) ** 2)
        + 25.0 * np.sin(Z * 0.2) * np.cos(Y * 0.15)
    )
    ct_box = np.clip(ct_box, 0.0, 255.0).astype(np.float32)

    yy, xx = np.meshgrid(np.arange(Nz), np.arange(Nt), indexing="ij")
    r_idx = 30.0 + 2.5 * np.sin(yy * 0.15) + 1.8 * np.cos(xx * 0.12)
    return ct_box, (bz0, by0, bx0), frame, r_idx


def test_version_v075():
    parts = tuple(int(x) for x in sheetlock.__version__.split(".")[:3])
    assert parts >= (0, 7, 5)


def test_render_surface_volume_cyl_tiled_matches_monolithic_bit_exact():
    ct_box, orig, frame, r_idx = _make_synthetic_scene()
    out_hw = (50, 60)

    sv_mono_p = render_surface_volume_cyl(
        ct_box, frame, r_idx, origin_zyx=orig, num_slices=20, slice_step=1.0,
        normal_sign=1.0, out_hw=out_hw, surface_smooth_sigma=2.0,
    )
    sv_mono_m = render_surface_volume_cyl(
        ct_box, frame, r_idx, origin_zyx=orig, num_slices=20, slice_step=1.0,
        normal_sign=-1.0, out_hw=out_hw, surface_smooth_sigma=2.0,
    )
    sv_tiled_p = render_surface_volume_cyl_tiled(
        ct_box, frame, r_idx, origin_zyx=orig, num_slices=20, slice_step=1.0,
        normal_sign=1.0, out_hw=out_hw, surface_smooth_sigma=2.0, tile_h=13,
    )
    sv_pair_p, sv_pair_m, gzyx = render_surface_volume_cyl_pair_tiled(
        ct_box, frame, r_idx, origin_zyx=orig, num_slices=20, slice_step=1.0,
        out_hw=out_hw, surface_smooth_sigma=2.0, tile_h=13, return_grid_zyx=True,
    )

    assert np.array_equal(sv_tiled_p, sv_mono_p)
    assert np.array_equal(sv_pair_p, sv_mono_p)
    assert np.array_equal(sv_pair_m, sv_mono_m)
    assert not np.array_equal(sv_pair_p, sv_pair_m)
    assert len(gzyx) == 3 and all(a.shape == out_hw for a in gzyx)


def test_robust_mad_normalize_batch_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    from sheetlock.ink_eval import _robust_mad_normalize_batch_torch

    rng = np.random.default_rng(42)
    patches = np.stack([
        rng.normal(120.0, 35.0, size=(17, 32, 32)).astype(np.float32),
        np.full((17, 32, 32), 88.0, dtype=np.float32),          # constant fallback
        rng.uniform(0.0, 255.0, size=(17, 32, 32)).astype(np.float32),
        np.concatenate([
            np.full((17, 32, 24), 50.0, dtype=np.float32),
            np.full((17, 32, 8), 200.0, dtype=np.float32),
        ], axis=2),                                               # zero-MAD std fallback
    ], axis=0)

    out_torch = _robust_mad_normalize_batch_torch(torch.from_numpy(patches), p_lo=1.0, p_hi=99.0).numpy()
    for i in range(patches.shape[0]):
        out_np = robust_mad_normalize(patches[i], p_lo=1.0, p_hi=99.0)
        assert np.allclose(out_torch[i], out_np, atol=1e-4, rtol=1e-4), (
            f"patch {i} max_abs_diff={np.max(np.abs(out_torch[i] - out_np))}"
        )
