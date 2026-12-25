import itertools

import numpy as np

from sheetlock.baselines import solve_greedy_ridge, solve_independent_optimal
from sheetlock.solver import solve_multilayer_3d, solve_multilayer_mincut_2d


def _brute_force_multilayer(cost_knr, d_min, d_max, delta_theta, lam_theta):
    K, Nt, Nr = cost_knr.shape
    best_val = float("inf")
    best_sol = None
    # Enumerate valid per-column tuples first
    col_tuples = []
    for combo in itertools.product(range(Nr), repeat=K):
        ok = True
        for k in range(K - 1):
            gap = combo[k + 1] - combo[k]
            if gap < d_min or (d_max is not None and gap > d_max):
                ok = False
                break
        if ok:
            col_tuples.append(combo)

    def rec(t, prev_col, acc_cost, chosen):
        nonlocal best_val, best_sol
        if t == Nt:
            if acc_cost < best_val:
                best_val = acc_cost
                best_sol = np.array(chosen, dtype=np.int32).T
            return
        for col in col_tuples:
            if prev_col is not None:
                if any(abs(col[k] - prev_col[k]) > delta_theta for k in range(K)):
                    continue
                step_smooth = lam_theta * sum(abs(col[k] - prev_col[k]) for k in range(K))
            else:
                step_smooth = 0.0
            data_c = sum(cost_knr[k, t, col[k]] for k in range(K))
            nc = acc_cost + data_c + step_smooth
            # Lower-bound pruning safe with negative costs: remaining columns can be as low as min_col
            chosen.append(col)
            rec(t + 1, col, nc, chosen)
            chosen.pop()

    rec(0, None, 0.0, [])
    return best_val, best_sol


def test_mincut_matches_bruteforce_exact_global_optimum():
    rng = np.random.default_rng(123)
    K, Nt, Nr = 3, 4, 8
    d_min, d_max = 2, 4
    delta_theta, lam_theta = 1, 0.35
    cost = rng.uniform(-1.0, 1.0, size=(K, Nt, Nr))

    bf_val, bf_sol = _brute_force_multilayer(cost, d_min, d_max, delta_theta, lam_theta)
    assert bf_sol is not None

    mc_sol = solve_multilayer_mincut_2d(
        cost, d_min=d_min, d_max=d_max, delta_theta=delta_theta, lam_theta=lam_theta, cost_scale=1024
    )
    # Compute exact objective of min-cut solution
    mc_val = 0.0
    for t in range(Nt):
        for k in range(K):
            mc_val += cost[k, t, mc_sol[k, t]]
            if t > 0:
                assert abs(int(mc_sol[k, t]) - int(mc_sol[k, t - 1])) <= delta_theta
                mc_val += lam_theta * abs(int(mc_sol[k, t]) - int(mc_sol[k, t - 1]))
        for k in range(K - 1):
            gap = int(mc_sol[k + 1, t]) - int(mc_sol[k, t])
            assert d_min <= gap <= d_max

    assert abs(mc_val - bf_val) < 1e-2, f"mincut={mc_val} vs bruteforce={bf_val}"


def test_synthetic_merger_and_dropout_locked():
    """On a Y-junction merger + dropout, greedy/independent jump while sheetlock stays locked."""
    Nz, Nt, Nr = 8, 64, 48
    ts = np.arange(Nt, dtype=np.float64)
    # True sheets separated by 9 vx
    gt = np.stack([
        np.broadcast_to(10.0 + 1.5 * np.sin(ts / 10.0), (Nz, Nt)),
        np.broadcast_to(19.0 + 1.5 * np.sin(ts / 10.0), (Nz, Nt)),
        np.broadcast_to(28.0 + 1.5 * np.sin(ts / 10.0), (Nz, Nt)),
    ], axis=0)

    rs = np.arange(Nr, dtype=np.float64)[None, None, :]
    energy = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for k in range(3):
        strength = 1.0 if k != 1 else 0.75
        energy += strength * np.exp(-0.5 * ((rs - gt[k, :, :, None]) / 1.2) ** 2)

    # Inject a dropout hole on sheet 1 while boosting sheet 2 right next to it
    energy[:, 20:42, :] *= 1.0
    for t in range(20, 42):
        # Wipe sheet 1 peak completely
        for z in range(Nz):
            lo = max(0, int(gt[1, z, t]) - 3)
            hi = min(Nr, int(gt[1, z, t]) + 4)
            energy[z, t, lo:hi] = 0.0
    # Add misleading diagonal bridge from sheet 1 towards sheet 2 just before hole
    for t in range(16, 22):
        r_bridge = gt[1, 0, t] + (t - 16) * 1.5
        energy[:, t, :] += 1.2 * np.exp(-0.5 * ((rs[0, 0, :] - r_bridge) / 1.0) ** 2)[None, :]

    seed = gt[:, :, 0]
    g_sol = solve_greedy_ridge(energy, seed, delta_theta=3)
    i_sol = solve_independent_optimal(energy, seed, delta_theta=3, lam_theta=0.05, coarse_z_step=4, coarse_t_step=2)
    s_sol = solve_multilayer_3d(
        energy, K=3, d_min=6, d_max=13, seed_r_kz=seed, delta_theta=3, lam_theta=0.05, lam_coh=0.25,
        coarse_z_step=4, coarse_t_step=2
    )

    assert np.all(np.diff(s_sol, axis=0) >= 6.0 - 1e-4)
    g_mae = float(np.mean(np.abs(g_sol[1] - gt[1])))
    s_mae = float(np.mean(np.abs(s_sol[1] - gt[1])))
    assert s_mae < 0.8, f"sheetlock sheet 1 MAE too high: {s_mae}"
    assert s_mae < g_mae, f"Expected sheetlock ({s_mae}) < greedy ({g_mae})"
    # Also ensure independent tracker suffered larger error or crossings
    i_cross = int(np.sum(np.diff(i_sol, axis=0) < 0.5))
    i_mae = float(np.mean(np.abs(i_sol[1] - gt[1])))
    assert (i_cross > 0) or (i_mae > s_mae), f"indep cross={i_cross}, mae={i_mae}, sheetlock mae={s_mae}"


def test_macro_trend_sign_and_detrended_sloped_scroll():
    """Structure-tensor trend recovers negative scroll drift and locks sloped sheets across a hole."""
    from sheetlock.energy import estimate_macro_trend

    Nz, Nt, Nr = 12, 64, 96
    ts = np.arange(Nt, dtype=np.float64)
    drift = -40.0 * (ts / (Nt - 1))  # slopes DOWN by -40 vx across the arc
    gt = np.stack([
        np.broadcast_to(54.0 + drift, (Nz, Nt)),
        np.broadcast_to(66.0 + drift, (Nz, Nt)),
        np.broadcast_to(78.0 + drift, (Nz, Nt)),
    ], axis=0)

    rs = np.arange(Nr, dtype=np.float64)[None, None, :]
    ct = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for k in range(3):
        ct += 100.0 * np.exp(-0.5 * ((rs - gt[k, :, :, None]) / 1.5) ** 2)

    trend = estimate_macro_trend(ct)
    gt_mid = gt[1, Nz // 2] - gt[1, Nz // 2, 0]
    corr = float(np.corrcoef(trend[Nz // 2], gt_mid)[0, 1])
    assert corr > 0.95, f"Expected strong positive correlation with negative slope, got corr={corr}"
    assert trend[Nz // 2, -1] < -20.0, f"Wrong sign or magnitude on trend[-1]={trend[Nz // 2, -1]}"

    # Inject a complete energy dropout hole inside t=22..40 on sheet 1
    energy = (ct / 100.0).copy()
    for t in range(22, 41):
        r_mid = int(round(gt[1, 0, t]))
        energy[:, t, max(0, r_mid - 4) : min(Nr, r_mid + 5)] = 0.0

    sol = solve_multilayer_3d(
        energy,
        K=3,
        d_min=8,
        d_max=16,
        seed_r_kz=gt[:, :, 0],
        delta_theta=1,
        lam_theta=0.18,
        lam_z=0.25,
        lam_coh=0.35,
        coarse_z_step=4,
        coarse_t_step=4,
        trend_zt=trend,
    )
    assert np.all(np.diff(sol, axis=0) >= 8.0 - 1e-4)
    mae = float(np.mean(np.abs(sol - gt)))
    assert mae < 0.7, f"Detrended sheetlock MAE too high on sloped scroll with hole: {mae}"


def test_tls_macro_trend_unbiased_under_noise():
    """TLS structure tensor recovers slope amplitude within 10% under heavy additive noise."""
    from sheetlock.energy import estimate_macro_trend

    rng = np.random.default_rng(99)
    Nz, Nt, Nr = 16, 64, 96
    ts = np.arange(Nt, dtype=np.float64)
    drift = -40.0 * (ts / (Nt - 1))
    gt = np.stack([
        np.broadcast_to(54.0 + drift, (Nz, Nt)),
        np.broadcast_to(66.0 + drift, (Nz, Nt)),
        np.broadcast_to(78.0 + drift, (Nz, Nt)),
    ], axis=0)
    rs = np.arange(Nr, dtype=np.float64)[None, None, :]
    ct = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for k in range(3):
        ct += 80.0 * np.exp(-0.5 * ((rs - gt[k, :, :, None]) / 1.5) ** 2)
    # Add heavy isotropic Gaussian noise (std = 20, SNR = 4)
    ct += rng.normal(0.0, 20.0, size=ct.shape).astype(np.float32)

    trend = estimate_macro_trend(ct)
    mid_end = float(trend[Nz // 2, -1])
    rel_err = abs(mid_end - drift[-1]) / abs(drift[-1])
    assert rel_err < 0.10, f"TLS diluted under noise: got {mid_end:.2f} vs {drift[-1]:.2f} (rel_err={rel_err:.3f})"


def test_3d_stage1b_eliminates_single_slice_glitch():
    """Overlapping 3D z-slabs suppress an isolated corrupted z-slice (no horizontal streak)."""
    Nz, Nt, Nr = 12, 32, 48
    gt = np.stack([
        np.full((Nz, Nt), 12.0),
        np.full((Nz, Nt), 24.0),
        np.full((Nz, Nt), 36.0),
    ], axis=0)
    rs = np.arange(Nr, dtype=np.float64)[None, None, :]
    energy = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for k in range(3):
        energy += np.exp(-0.5 * ((rs - gt[k, :, :, None]) / 1.2) ** 2)

    # Corrupt slice z=5 across the middle arc with misleading shifted ridges (+6 vx)
    energy[5, 8:24, :] = 0.0
    for k in range(3):
        energy[5, 8:24, :] += 1.0 * np.exp(-0.5 * ((rs[0, 0, :] - (gt[k, 5, 0] + 6.0)) / 1.2) ** 2)[None, :]

    sol = solve_multilayer_3d(
        energy, K=3, d_min=8, d_max=16, seed_r_kz=gt[:, :, 0],
        delta_theta=2, delta_z=1, lam_theta=0.18, lam_z=0.35, lam_coh=0.30,
        coarse_z_step=4, coarse_t_step=4, narrow_band=6, slab_z=4,
    )
    assert np.all(np.diff(sol, axis=0) >= 8.0 - 1e-4)
    max_dz = float(np.max(np.abs(np.diff(sol, axis=1))))
    assert max_dz <= 1.5, f"Single corrupted slice caused axial discontinuity max_dz={max_dz:.2f}"


def test_two_sided_bridging_extra_seeds():
    """Anchoring both t=0 and t=Nt-1 via extra_seeds keeps sloped wraps locked across a hole."""
    Nz, Nt, Nr = 8, 48, 48
    ts = np.arange(Nt, dtype=np.float64)
    gt = np.stack([
        np.broadcast_to(10.0 + 3.0 * np.sin(ts / 12.0), (Nz, Nt)),
        np.broadcast_to(22.0 + 3.0 * np.sin(ts / 12.0), (Nz, Nt)),
        np.broadcast_to(34.0 + 3.0 * np.sin(ts / 12.0), (Nz, Nt)),
    ], axis=0)
    rs = np.arange(Nr, dtype=np.float64)[None, None, :]
    energy = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for k in range(3):
        energy += np.exp(-0.5 * ((rs - gt[k, :, :, None]) / 1.2) ** 2)
    # Wipe sheet 1 inside t=16..32
    energy[:, 16:32, 18:30] = 0.0

    sol = solve_multilayer_3d(
        energy, K=3, d_min=8, d_max=16, seed_r_kz=gt[:, :, 0],
        extra_seeds={Nt - 1: gt[:, :, -1]},
        delta_theta=2, delta_z=1, lam_theta=0.18, lam_z=0.25, lam_coh=0.35,
        coarse_z_step=4, coarse_t_step=4, slab_z=4,
    )
    assert np.all(np.diff(sol, axis=0) >= 8.0 - 1e-4)
    mae = float(np.mean(np.abs(sol - gt)))
    assert mae < 0.5, f"Two-sided bridging MAE too high: {mae:.3f}"
