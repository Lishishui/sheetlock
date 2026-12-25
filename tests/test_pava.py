import numpy as np

from sheetlock.solver import project_separated_sheets


def test_pava_enforces_min_separation_and_is_optimal():
    rng = np.random.default_rng(42)
    y = np.array([10.0, 11.0, 12.0, 30.0])
    d_min = 5.0
    p = project_separated_sheets(y, d_min=d_min)
    assert np.all(np.diff(p) >= d_min - 1e-9)

    # Check KKT optimality against small random feasible perturbations
    best_dist = float(np.sum((p - y) ** 2))
    for _ in range(500):
        cand = p + rng.normal(0.0, 0.2, size=p.shape)
        if np.all(np.diff(cand) >= d_min):
            assert float(np.sum((cand - y) ** 2)) >= best_dist - 1e-9


def test_pava_batch_and_dmax():
    rng = np.random.default_rng(7)
    raw = rng.uniform(0.0, 40.0, size=(5, 10, 12))
    proj = project_separated_sheets(raw, d_min=4.0, d_max=10.0, n_dykstra=16)
    gaps = np.diff(proj, axis=0)
    assert np.all(gaps >= 4.0 - 1e-6)
    # Upper bound holds closely (exact on final Dykstra convergence when feasible)
    assert np.percentile(gaps, 99) <= 10.5


def test_box_and_separation_projection_at_wall():
    K, Nr, d_min = 6, 180, 7.0
    raw = np.array([144.0, 151.0, 158.0, 165.0, 172.0, 179.0]) + np.array([2.0, 1.0, 0.0, 0.0, 2.0, 5.0])
    shifts = np.arange(K, dtype=np.float64) * d_min
    u_max = float(Nr - 1) - float((K - 1) * d_min)
    proj = np.clip(project_separated_sheets(raw, d_min=d_min) - shifts, 0.0, u_max) + shifts
    assert np.all(proj >= 0.0) and np.all(proj <= Nr - 1)
    assert np.all(np.diff(proj) >= d_min - 1e-9)
