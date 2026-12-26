"""Regression tests for v0.7.2 estimate_sheet_spacing autocorrelation peak selection."""

from __future__ import annotations

import numpy as np

from sheetlock.energy import estimate_sheet_spacing


def test_estimate_sheet_spacing_ignores_decaying_central_lobe():
    """Broad sheets (sigma=4) cause ac[5] > ac[6..12]; must pick true lag=21, not min_lag=5."""
    rng = np.random.default_rng(42)
    Nz, Nt, Nr = 8, 32, 220
    r = np.arange(Nr, dtype=np.float64)
    d_true = 21.0
    sigma = 4.0
    vol = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for iz in range(Nz):
        for it in range(Nt):
            phase = rng.uniform(0.0, d_true)
            centers = np.arange(phase, Nr + d_true, d_true)
            sig = np.zeros(Nr, dtype=np.float64)
            for c in centers:
                sig += np.exp(-0.5 * ((r - c) / sigma) ** 2)
            vol[iz, it] = (sig + 0.03 * rng.standard_normal(Nr)).astype(np.float32)

    d_est, d_min, d_max = estimate_sheet_spacing(vol, r_min_lag=5, r_max_lag=35)
    assert abs(d_est - d_true) <= 1.0, f"Expected spacing ~{d_true}, got {d_est}"
    assert d_min < d_est < d_max


def test_estimate_sheet_spacing_picks_fundamental_over_stronger_second_harmonic():
    """When alternating sheets make lag=2*d slightly stronger than lag=d, pick fundamental d=14."""
    rng = np.random.default_rng(7)
    Nz, Nt, Nr = 8, 24, 200
    r = np.arange(Nr, dtype=np.float64)
    d_true = 14.0
    sigma = 2.0
    vol = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for iz in range(Nz):
        for it in range(Nt):
            phase = rng.uniform(0.0, 2.0 * d_true)
            sig = np.zeros(Nr, dtype=np.float64)
            for k in range(20):
                c = phase + k * d_true - d_true
                amp = 1.0 if (k % 2 == 0) else 0.72
                sig += amp * np.exp(-0.5 * ((r - c) / sigma) ** 2)
            vol[iz, it] = (sig + 0.02 * rng.standard_normal(Nr)).astype(np.float32)

    d_est, _, _ = estimate_sheet_spacing(vol, r_min_lag=5, r_max_lag=35)
    assert abs(d_est - d_true) <= 1.0, f"Expected fundamental ~{d_true}, got {d_est}"
