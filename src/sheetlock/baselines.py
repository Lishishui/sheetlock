"""Baselines isolating the causal effect of coupled multi-sheet topology locking."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from sheetlock.solver import solve_multilayer_3d


def solve_greedy_ridge(
    energy_ztr: np.ndarray,
    seed_r_kz: np.ndarray,
    seed_t: int = 0,
    delta_theta: int = 3,
) -> np.ndarray:
    """Single-sheet greedy crest/ridge tracker starting from exact same `seed_r_kz`.

    Steps outward from `seed_t` in both directions along theta, picking the
    local maximum of energy within `±delta_theta` at each step independently per sheet.
    """
    energy = np.asarray(energy_ztr, dtype=np.float64)
    seed = np.asarray(seed_r_kz, dtype=np.float64)
    K, Nz = seed.shape
    _, Nt, Nr = energy.shape
    out = np.empty((K, Nz, Nt), dtype=np.float64)

    for k in range(K):
        for z in range(Nz):
            r0 = int(np.clip(round(seed[k, z]), 0, Nr - 1))
            out[k, z, seed_t] = float(r0)
            # Forward pass
            cur = r0
            for t in range(seed_t + 1, Nt):
                lo = max(0, cur - delta_theta)
                hi = min(Nr - 1, cur + delta_theta)
                cur = lo + int(np.argmax(energy[z, t, lo : hi + 1]))
                out[k, z, t] = float(cur)
            # Backward pass
            cur = r0
            for t in range(seed_t - 1, -1, -1):
                lo = max(0, cur - delta_theta)
                hi = min(Nr - 1, cur + delta_theta)
                cur = lo + int(np.argmax(energy[z, t, lo : hi + 1]))
                out[k, z, t] = float(cur)
    return out


def solve_independent_optimal(
    energy_ztr: np.ndarray,
    seed_r_kz: np.ndarray,
    seed_t: int = 0,
    seed_weight: float = 10.0,
    delta_theta: int = 3,
    delta_z: int = 3,
    lam_theta: float = 0.12,
    lam_z: float = 0.25,
    coarse_z_step: int = 4,
    coarse_t_step: int = 4,
    narrow_band: int = 4,
    slab_z: int = 4,
    refine_iters: int = 80,
    extra_seeds: Optional[Dict[int, np.ndarray]] = None,
    trend_zt: Optional[np.ndarray] = None,
    trend_anchor_weight: float = 0.0,
    guide_kzt: Optional[np.ndarray] = None,
    guide_band: int = 18,
    guide_anchor_weight: float = 0.01,
    guide_quad_weight: float = 0.0025,
    backend: str = "auto",
) -> np.ndarray:
    """Identical min-cut + sub-voxel solver run independently per sheet (K=1, no coupling)."""
    return solve_multilayer_3d(
        energy_ztr=energy_ztr,
        K=seed_r_kz.shape[0],
        d_min=1,
        d_max=None,
        seed_r_kz=seed_r_kz,
        seed_t=seed_t,
        seed_weight=seed_weight,
        extra_seeds=extra_seeds,
        delta_theta=delta_theta,
        delta_z=delta_z,
        lam_theta=lam_theta,
        lam_z=lam_z,
        lam_coh=0.0,
        coarse_z_step=coarse_z_step,
        coarse_t_step=coarse_t_step,
        narrow_band=narrow_band,
        slab_z=slab_z,
        refine_iters=refine_iters,
        couple_inter_sheet=False,
        trend_zt=trend_zt,
        trend_anchor_weight=trend_anchor_weight,
        guide_kzt=guide_kzt,
        guide_band=guide_band,
        guide_anchor_weight=guide_anchor_weight,
        guide_quad_weight=guide_quad_weight,
        backend=backend,
    )
