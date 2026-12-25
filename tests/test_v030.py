"""Unit tests for sheetlock v0.3.0: official affine umbilicus and blind TLS-trend prior."""

from __future__ import annotations

import numpy as np
import pytest

from sheetlock.io_s3 import transform_umbilicus_points
from sheetlock.solver import solve_multilayer_3d


def test_transform_umbilicus_points_affine() -> None:
    pts = [
        {"x": 100.0, "y": 200.0, "z": 1000.0},
        {"x": 100.0, "y": 200.0, "z": 200.0},
    ]
    mat = [
        [0.25, 0.0, 0.0, 10.0],
        [0.0, 0.25, 0.0, 20.0],
        [0.0, 0.0, 0.5, 5.0],
    ]
    umb = transform_umbilicus_points(pts, mat)
    assert umb.zs.tolist() == pytest.approx([105.0, 505.0])
    assert umb.center_xy(105.0) == pytest.approx((35.0, 70.0))


def test_trend_anchor_weight_prevents_bright_distractor_shift() -> None:
    """Blind CT-only TLS prior prevents K=2 stack from drifting onto a brighter adjacent wrap."""
    Nz, Nt, Nr = 6, 48, 80
    rs = np.arange(Nr, dtype=np.float64)
    energy = np.zeros((Nz, Nt, Nr), dtype=np.float32)

    # True wraps sit at r=26 and r=38; brighter unmodeled distractor sits at r=50 after t=10
    for z in range(Nz):
        for t in range(Nt):
            energy[z, t] += 0.55 * np.exp(-0.5 * ((rs - 26.0) / 1.5) ** 2)
            energy[z, t] += 0.55 * np.exp(-0.5 * ((rs - 38.0) / 1.5) ** 2)
            if t >= 10:
                energy[z, t] += 0.95 * np.exp(-0.5 * ((rs - 50.0) / 1.5) ** 2)

    seed = np.tile(np.array([[26.0], [38.0]]), (1, Nz))
    trend = np.zeros((Nz, Nt), dtype=np.float64)

    sol_no_prior = solve_multilayer_3d(
        energy, K=2, d_min=8, d_max=18, seed_r_kz=seed, seed_t=0,
        trend_zt=trend, trend_anchor_weight=0.0, refine_iters=20,
    )
    sol_prior = solve_multilayer_3d(
        energy, K=2, d_min=8, d_max=18, seed_r_kz=seed, seed_t=0,
        trend_zt=trend, trend_anchor_weight=0.12, refine_iters=20,
    )

    err_no = float(np.mean(np.abs(sol_no_prior - seed[:, :, None])))
    err_pr = float(np.mean(np.abs(sol_prior - seed[:, :, None])))
    assert err_pr < 1.0, f"Expected TLS prior to keep stack locked, got MAE={err_pr:.2f}"
    assert err_pr < err_no, f"Expected prior ({err_pr:.2f}) < no-prior ({err_no:.2f})"
    assert float(np.min(np.diff(sol_prior, axis=0))) >= 8.0 - 1e-4
