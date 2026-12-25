"""Coupled multi-sheet optimal-surface solver (Li-Wu-Chen-Sonka s-t min-cut + PAVA refinement)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import map_coordinates, zoom
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow


# ---------------------------------------------------------------------------
# Exact Euclidean projection onto separated sheet ordering (PAVA)
# ---------------------------------------------------------------------------

def _pava_nondecreasing_1d(y: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators Algorithm: argmin_{u_0 <= ... <= u_{K-1}} ||u - y||^2."""
    K = y.shape[0]
    vals = np.empty(K, dtype=np.float64)
    weights = np.empty(K, dtype=np.float64)
    starts = np.empty(K, dtype=np.int64)
    n_blocks = 0
    for i in range(K):
        vals[n_blocks] = float(y[i])
        weights[n_blocks] = 1.0
        starts[n_blocks] = i
        n_blocks += 1
        while n_blocks >= 2 and vals[n_blocks - 2] > vals[n_blocks - 1]:
            w_sum = weights[n_blocks - 2] + weights[n_blocks - 1]
            vals[n_blocks - 2] = (
                vals[n_blocks - 2] * weights[n_blocks - 2]
                + vals[n_blocks - 1] * weights[n_blocks - 1]
            ) / w_sum
            weights[n_blocks - 2] = w_sum
            n_blocks -= 1
    out = np.empty(K, dtype=np.float64)
    for b in range(n_blocks):
        s = starts[b]
        e = starts[b + 1] if b + 1 < n_blocks else K
        out[s:e] = vals[b]
    return out


def project_separated_sheets(
    r_stack: np.ndarray,
    d_min: float,
    d_max: Optional[float] = None,
    n_dykstra: int = 8,
) -> np.ndarray:
    """Exact Euclidean projection onto {r[k+1] - r[k] >= d_min} (and optionally <= d_max).

    Accepts shape `(K, ...)` with sheets along axis 0.
    """
    arr = np.asarray(r_stack, dtype=np.float64)
    orig_shape = arr.shape
    K = orig_shape[0]
    if K <= 1:
        return arr.copy()

    flat = arr.reshape(K, -1)
    N = flat.shape[1]
    shifts_min = np.arange(K, dtype=np.float64)[:, None] * float(d_min)

    if d_max is None:
        out = np.empty_like(flat)
        shifted = flat - shifts_min
        for j in range(N):
            out[:, j] = _pava_nondecreasing_1d(shifted[:, j]) + shifts_min[:, 0]
        return out.reshape(orig_shape)

    # Dykstra's alternating projection between C1={r_{k+1}-r_k >= d_min} and C2={r_{k+1}-r_k <= d_max}
    shifts_max = np.arange(K, dtype=np.float64)[:, None] * float(d_max)
    out = flat.copy()
    for j in range(N):
        x = flat[:, j].copy()
        p = np.zeros(K, dtype=np.float64)
        q = np.zeros(K, dtype=np.float64)
        for _ in range(n_dykstra):
            # Project onto C1: r_k - k*d_min non-decreasing
            y = _pava_nondecreasing_1d((x + p) - shifts_min[:, 0]) + shifts_min[:, 0]
            p = (x + p) - y
            # Project onto C2: r_k - k*d_max non-increasing  <=>  -(r_k - k*d_max) non-decreasing
            x_new = -_pava_nondecreasing_1d(-(y + q - shifts_max[:, 0])) + shifts_max[:, 0]
            q = (y + q) - x_new
            if np.max(np.abs(x_new - x)) < 1e-7:
                x = x_new
                break
            x = x_new
        # Final pass onto C1 to strictly guarantee minimum separation
        out[:, j] = _pava_nondecreasing_1d(x - shifts_min[:, 0]) + shifts_min[:, 0]
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Graph-cut optimal multi-surface solver (Li-Wu-Chen-Sonka 2006)
# ---------------------------------------------------------------------------

def _solve_mincut_graph(
    cost_kstr: np.ndarray,
    d_min: int,
    d_max: Optional[int],
    delta_t: int,
    lam_t: float,
    delta_z: int = 0,
    lam_z: float = 0.0,
    anchor_kst: Optional[np.ndarray] = None,
    cost_scale: int = 256,
) -> np.ndarray:
    """Exact Li-Wu-Chen-Sonka (2006) multi-surface s-t min-cut on a 3D grid (K, Nz, Nt, Nb).

    If `anchor_kst` is provided (shape `(K, Nz, Nt)` of integers), node `(k, z, t, b)`
    corresponds to global radius `r = anchor_kst[k, z, t] + b`.
    When `anchor_kst` is None, node `(k, z, t, b)` corresponds to `r = b`.

    Returns integer global radial indices of shape `(K, Nz, Nt)`.
    """
    K, Nz, Nt, Nb = cost_kstr.shape
    n_vars = K * Nz * Nt * Nb
    if n_vars == 0:
        raise ValueError("Empty cost volume passed to min-cut solver")

    if anchor_kst is None:
        anchor = np.zeros((K, Nz, Nt), dtype=np.int32)
    else:
        anchor = np.asarray(anchor_kst, dtype=np.int32)
        if anchor.shape != (K, Nz, Nt):
            raise ValueError(f"anchor shape {anchor.shape} != {(K, Nz, Nt)}")

    s_node = n_vars
    t_node = n_vars + 1
    n_nodes = n_vars + 2

    # Choose INF safely above max possible sum of finite weights while staying in int32
    max_abs_cost = float(np.max(np.abs(cost_kstr))) if cost_kstr.size else 1.0
    inf_cap = int(min(50_000_000, max(1_000_000, int(cost_scale * max_abs_cost * 4 + 100_000))))

    us_list = []
    vs_list = []
    cs_list = []

    def add_edges(u: np.ndarray, v: np.ndarray, cap: np.ndarray | int) -> None:
        if u.size == 0:
            return
        us_list.append(u.astype(np.int32, copy=False))
        vs_list.append(v.astype(np.int32, copy=False))
        if np.ndim(cap) == 0:
            cs_list.append(np.full(u.size, int(cap), dtype=np.int32))
        else:
            cs_list.append(cap.astype(np.int32, copy=False))

    def node_ids(k_idx, z_idx, t_idx, b_idx) -> np.ndarray:
        return (((k_idx * Nz + z_idx) * Nt + t_idx) * Nb + b_idx).ravel()

    # Precompute full index grid (K, Nz, Nt, Nb)
    kk, zz, tt, bb = np.ogrid[:K, :Nz, :Nt, :Nb]
    base_id = ((kk * Nz + zz) * Nt + tt) * Nb + bb  # broadcastable shape (K, Nz, Nt, Nb)

    # 1. Data term: telescoping weights w(b) = c(b) - c(b-1), with b=0 forced into S
    w = np.empty_like(cost_kstr, dtype=np.int64)
    w[..., 0] = 0
    w[..., 1:] = np.rint(cost_scale * (cost_kstr[..., 1:] - cost_kstr[..., :-1])).astype(np.int64)

    # Base layer b=0 locked into source set S
    b0_nodes = (node_ids(np.arange(K)[:, None, None], np.arange(Nz)[None, :, None], np.arange(Nt)[None, None, :], 0))
    add_edges(np.full(b0_nodes.size, s_node, dtype=np.int32), b0_nodes, inf_cap)

    neg_mask = w < 0
    if np.any(neg_mask):
        neg_nodes = base_id[neg_mask]
        neg_caps = np.minimum(-w[neg_mask], inf_cap // 4).astype(np.int32)
        add_edges(np.full(neg_nodes.size, s_node, dtype=np.int32), neg_nodes, neg_caps)

    pos_mask = w > 0
    if np.any(pos_mask):
        pos_nodes = base_id[pos_mask]
        pos_caps = np.minimum(w[pos_mask], inf_cap // 4).astype(np.int32)
        add_edges(pos_nodes, np.full(pos_nodes.size, t_node, dtype=np.int32), pos_caps)

    # 2. Monotonicity arcs: (..., b) -> (..., b-1) cap INF
    if Nb > 1:
        b_hi = np.arange(1, Nb)
        u_m = np.broadcast_to(base_id[..., 1:], (K, Nz, Nt, Nb - 1)).ravel()
        v_m = np.broadcast_to(base_id[..., :-1], (K, Nz, Nt, Nb - 1)).ravel()
        add_edges(u_m, v_m, inf_cap)

    def add_lower_bound_constraint(
        id_src: np.ndarray,
        id_dst: np.ndarray,
        shift_arr: np.ndarray,
    ) -> None:
        """Enforce h_dst >= h_src + delta  <=>  b_dst >= b_src + shift_arr.

        `id_src`, `id_dst` are base ids at b=0 with shape `S`; `shift_arr` has shape `S`.
        """
        b_vals = np.arange(Nb, dtype=np.int32)
        req = b_vals + shift_arr[..., None]  # (..., Nb)
        # Case A: 0 < req < Nb => arc (src, b) -> (dst, req)
        mid = (req > 0) & (req < Nb)
        if np.any(mid):
            b_idx = np.broadcast_to(b_vals, req.shape)[mid]
            u = np.broadcast_to(id_src[..., None], req.shape)[mid] + b_idx
            v = np.broadcast_to(id_dst[..., None], req.shape)[mid] + req[mid]
            add_edges(u, v, inf_cap)
        # Case B: req >= Nb => src cannot take value >= b => arc (src, b) -> t
        over = req >= Nb
        if np.any(over):
            b_idx = np.broadcast_to(b_vals, req.shape)[over]
            u = np.broadcast_to(id_src[..., None], req.shape)[over] + b_idx
            add_edges(u, np.full(u.size, t_node, dtype=np.int32), inf_cap)

    def add_l1_smoothness(
        id_a: np.ndarray,
        id_b: np.ndarray,
        anc_a: np.ndarray,
        anc_b: np.ndarray,
        lam_val: float,
    ) -> None:
        """Add exact convex L1 smoothness lam * |h_a - h_b| between neighbor columns."""
        cap = int(round(cost_scale * float(lam_val)))
        if cap <= 0:
            return
        b_vals = np.arange(Nb, dtype=np.int32)
        # Direction a -> b at equal global radius: b_b = b_a + (anc_a - anc_b)
        diff_ab = (anc_a - anc_b)[..., None]
        bb_match = b_vals + diff_ab
        mid = (bb_match >= 0) & (bb_match < Nb)
        if np.any(mid):
            ba_idx = np.broadcast_to(b_vals, bb_match.shape)[mid]
            u = np.broadcast_to(id_a[..., None], bb_match.shape)[mid] + ba_idx
            v = np.broadcast_to(id_b[..., None], bb_match.shape)[mid] + bb_match[mid]
            add_edges(u, v, cap)
        below = bb_match < 0
        if np.any(below):
            ba_idx = np.broadcast_to(b_vals, bb_match.shape)[below]
            u = np.broadcast_to(id_a[..., None], bb_match.shape)[below] + ba_idx
            add_edges(np.full(u.size, s_node, dtype=np.int32), u, cap)
        above = bb_match >= Nb
        if np.any(above):
            ba_idx = np.broadcast_to(b_vals, bb_match.shape)[above]
            u = np.broadcast_to(id_a[..., None], bb_match.shape)[above] + ba_idx
            add_edges(u, np.full(u.size, t_node, dtype=np.int32), cap)

        # Reverse direction b -> a
        ba_match = b_vals - diff_ab
        mid_r = (ba_match >= 0) & (ba_match < Nb)
        if np.any(mid_r):
            bb_idx = np.broadcast_to(b_vals, ba_match.shape)[mid_r]
            u = np.broadcast_to(id_b[..., None], ba_match.shape)[mid_r] + bb_idx
            v = np.broadcast_to(id_a[..., None], ba_match.shape)[mid_r] + ba_match[mid_r]
            add_edges(u, v, cap)
        below_r = ba_match < 0
        if np.any(below_r):
            bb_idx = np.broadcast_to(b_vals, ba_match.shape)[below_r]
            u = np.broadcast_to(id_b[..., None], ba_match.shape)[below_r] + bb_idx
            add_edges(np.full(u.size, s_node, dtype=np.int32), u, cap)
        above_r = ba_match >= Nb
        if np.any(above_r):
            bb_idx = np.broadcast_to(b_vals, ba_match.shape)[above_r]
            u = np.broadcast_to(id_b[..., None], ba_match.shape)[above_r] + bb_idx
            add_edges(u, np.full(u.size, t_node, dtype=np.int32), cap)

    col_id0 = (((np.arange(K)[:, None, None] * Nz + np.arange(Nz)[None, :, None]) * Nt + np.arange(Nt)[None, None, :]) * Nb).astype(np.int32)

    # 3. Intra-surface theta neighbors: hard Lipschitz + L1 smoothness
    if Nt > 1:
        id_l = col_id0[:, :, :-1]
        id_r = col_id0[:, :, 1:]
        anc_l = anchor[:, :, :-1]
        anc_r = anchor[:, :, 1:]
        if delta_t is not None and delta_t >= 0:
            # h_r >= h_l - delta_t  and  h_l >= h_r - delta_t
            add_lower_bound_constraint(id_l, id_r, anc_l - anc_r - int(delta_t))
            add_lower_bound_constraint(id_r, id_l, anc_r - anc_l - int(delta_t))
        if lam_t > 0:
            add_l1_smoothness(id_l, id_r, anc_l, anc_r, lam_t)

    # 4. Intra-surface z neighbors: hard Lipschitz + L1 smoothness
    if Nz > 1:
        id_a = col_id0[:, :-1, :]
        id_b = col_id0[:, 1:, :]
        anc_a = anchor[:, :-1, :]
        anc_b = anchor[:, 1:, :]
        if delta_z is not None and delta_z > 0:
            add_lower_bound_constraint(id_a, id_b, anc_a - anc_b - int(delta_z))
            add_lower_bound_constraint(id_b, id_a, anc_b - anc_a - int(delta_z))
        if lam_z > 0:
            add_l1_smoothness(id_a, id_b, anc_a, anc_b, lam_z)

    # 5. Inter-surface separation constraints: d_min <= h_{k+1} - h_k <= d_max
    if K > 1:
        id_lo = col_id0[:-1, :, :]
        id_hi = col_id0[1:, :, :]
        anc_lo = anchor[:-1, :, :]
        anc_hi = anchor[1:, :, :]
        # h_{k+1} >= h_k + d_min
        add_lower_bound_constraint(id_lo, id_hi, anc_lo - anc_hi + int(d_min))
        if d_max is not None:
            # h_k >= h_{k+1} - d_max
            add_lower_bound_constraint(id_hi, id_lo, anc_hi - anc_lo - int(d_max))

    all_u = np.concatenate(us_list)
    all_v = np.concatenate(vs_list)
    all_c = np.concatenate(cs_list)

    cap_mat = csr_matrix((all_c, (all_u, all_v)), shape=(n_nodes, n_nodes), dtype=np.int32)
    cap_mat.sum_duplicates()

    res = maximum_flow(cap_mat, s_node, t_node)
    residual = cap_mat - res.flow
    # Keep strictly positive residual edges for BFS reachability from source
    pos = residual.data > 0
    if not np.any(pos):
        in_s = np.zeros(n_nodes, dtype=bool)
        in_s[s_node] = True
    else:
        r_csr = residual.tocoo()
        pm = r_csr.data > 0
        adj = csr_matrix(
            (np.ones(int(pm.sum()), dtype=np.int8), (r_csr.row[pm], r_csr.col[pm])),
            shape=(n_nodes, n_nodes),
        )
        reachable = breadth_first_order(adj, s_node, directed=True, return_predecessors=False)
        in_s = np.zeros(n_nodes, dtype=bool)
        in_s[reachable] = True

    var_in_s = in_s[:n_vars].reshape(K, Nz, Nt, Nb)
    # Surface index b = count(in_S) - 1 = max {b : (k, z, t, b) in S}
    b_sol = np.sum(var_in_s, axis=-1, dtype=np.int32) - 1
    b_sol = np.clip(b_sol, 0, Nb - 1)
    return anchor + b_sol


def solve_multilayer_mincut_2d(
    cost_knr: np.ndarray,
    d_min: int,
    d_max: Optional[int] = None,
    delta_theta: int = 2,
    lam_theta: float = 0.15,
    seed_r: Optional[np.ndarray] = None,
    seed_t: int = 0,
    seed_weight: float = 50.0,
    anchor_r: Optional[np.ndarray] = None,
    anchor_band: Optional[int] = None,
    cost_scale: int = 256,
) -> np.ndarray:
    """Solve 2D coupled multi-surface optimal surface cut for shape `(K, Nt, Nr)`.

    `cost_knr[k, t, r]` is the cost (LOWER = BETTER) of placing sheet `k` at `(t, r)`.
    Returns integer radial indices of shape `(K, Nt)`.
    """
    cost = np.asarray(cost_knr, dtype=np.float64)
    K, Nt, Nr = cost.shape
    if seed_r is not None:
        sr = np.asarray(seed_r, dtype=np.float64)
        rs = np.arange(Nr, dtype=np.float64)[None, :]
        # Soft quadratic/L1 pinning penalty at seed column
        cost = cost.copy()
        cost[:, seed_t, :] += float(seed_weight) * np.abs(rs - sr[:, None])

    if anchor_r is not None and anchor_band is not None:
        anc = np.asarray(anchor_r, dtype=np.int32)
        B = int(anchor_band)
        Nb = 2 * B + 1
        anc_start = np.clip(anc - B, 0, max(0, Nr - Nb))
        offsets = np.arange(Nb, dtype=np.int32)[None, None, :]
        r_idx = np.clip(anc_start[:, :, None] + offsets, 0, Nr - 1)
        t_idx = np.arange(Nt, dtype=np.int32)[None, :, None]
        k_idx = np.arange(K, dtype=np.int32)[:, None, None]
        sub_cost = cost[k_idx, t_idx, r_idx][:, None, :, :]
        sol = _solve_mincut_graph(
            sub_cost,
            d_min=d_min,
            d_max=d_max,
            delta_t=delta_theta,
            lam_t=lam_theta,
            anchor_kst=anc_start[:, None, :],
            cost_scale=cost_scale,
        )
        return sol[:, 0, :]

    sol = _solve_mincut_graph(
        cost[:, None, :, :],
        d_min=d_min,
        d_max=d_max,
        delta_t=delta_theta,
        lam_t=lam_theta,
        cost_scale=cost_scale,
    )
    return sol[:, 0, :]


# ---------------------------------------------------------------------------
# Automatic multi-sheet seeding (1D DP on best-contrast column)
# ---------------------------------------------------------------------------

def auto_seed_sheets(
    energy_ztr: np.ndarray,
    K: int,
    d_min: int,
    d_max: Optional[int] = None,
    seed_t: int = 0,
) -> np.ndarray:
    """Automatically pick K spaced sheet peaks per z-slice at column `seed_t`.

    Uses exact 1D dynamic programming to maximize total energy subject to
    `d_min <= r[k+1] - r[k] <= d_max`. Returns shape `(K, Nz)`.
    """
    Nz, _, Nr = energy_ztr.shape
    prof = energy_ztr[:, seed_t, :].mean(axis=0).astype(np.float64)
    if d_max is None:
        d_max = Nr

    NEG_INF = -1e18
    dp = np.full((K, Nr), NEG_INF, dtype=np.float64)
    prev = np.full((K, Nr), -1, dtype=np.int32)
    dp[0] = prof
    for k in range(1, K):
        for r in range(Nr):
            lo = max(0, r - d_max)
            hi = r - d_min
            if hi < lo:
                continue
            seg = dp[k - 1, lo : hi + 1]
            best_rel = int(np.argmax(seg))
            if seg[best_rel] > NEG_INF / 2:
                dp[k, r] = seg[best_rel] + prof[r]
                prev[k, r] = lo + best_rel

    end_r = int(np.argmax(dp[K - 1]))
    if dp[K - 1, end_r] <= NEG_INF / 2:
        raise ValueError(f"Cannot fit K={K} sheets with d_min={d_min}, d_max={d_max} into Nr={Nr}")

    seeds = np.empty(K, dtype=np.float64)
    cur = end_r
    for k in range(K - 1, -1, -1):
        seeds[k] = float(cur)
        cur = int(prev[k, cur])

    return np.repeat(seeds[:, None], Nz, axis=1)


# ---------------------------------------------------------------------------
# Stage 2: Sub-voxel continuous coupled refinement with exact PAVA projection
# ---------------------------------------------------------------------------

def refine_subvoxel_coupled(
    energy_ztr: np.ndarray,
    r_init_kzt: np.ndarray,
    d_min: float,
    d_max: Optional[float] = None,
    n_iters: int = 80,
    lr: float = 0.35,
    lam_t: float = 0.12,
    lam_z: float = 0.25,
    lam_coh: float = 0.20,
    seed_r_kz: Optional[np.ndarray] = None,
    seed_t: int = 0,
    seed_weight: float = 1.5,
    couple_inter_sheet: bool = True,
) -> np.ndarray:
    """Continuous sub-voxel refinement of coupled sheets `(K, Nz, Nt)`.

    Minimizes:
      -E_data(z, t, r_k)
      + 0.5 * lam_t * |d_t r_k|^2
      + 0.5 * lam_z * |d_z r_k|^2
      + 0.5 * lam_coh * |grad (r_{k+1} - r_k)|^2   (when couple_inter_sheet=True)
      + 0.5 * seed_weight * (r_k(z, seed_t) - seed_r_kz(k, z))^2
    subject to hard separation `r_{k+1} - r_k >= d_min` (and `<= d_max`) via PAVA.
    """
    K, Nz, Nt = r_init_kzt.shape
    Nr = energy_ztr.shape[2]
    e_grad_r = np.gradient(energy_ztr.astype(np.float64), axis=2)

    z_grid = np.broadcast_to(np.arange(Nz, dtype=np.float64)[None, :, None], (K, Nz, Nt))
    t_grid = np.broadcast_to(np.arange(Nt, dtype=np.float64)[None, None, :], (K, Nz, Nt))

    r = np.asarray(r_init_kzt, dtype=np.float64).copy()
    if couple_inter_sheet and K > 1:
        r = project_separated_sheets(r, d_min=d_min, d_max=d_max)
    r = np.clip(r, 0.0, float(Nr - 1))

    y = r.copy()
    t_mom = 1.0

    for _ in range(n_iters):
        # Sample radial data gradient via bilinear interpolation
        coords = np.stack([z_grid, t_grid, np.clip(y, 0.0, float(Nr - 1))], axis=0)
        g = -map_coordinates(e_grad_r, coords, order=1, mode="nearest")

        # Tangential smoothness gradient: -lam_t * d_tt r
        if Nt > 1 and lam_t > 0:
            lap_t = np.zeros_like(y)
            lap_t[:, :, 1:-1] = y[:, :, :-2] - 2.0 * y[:, :, 1:-1] + y[:, :, 2:]
            lap_t[:, :, 0] = y[:, :, 1] - y[:, :, 0]
            lap_t[:, :, -1] = y[:, :, -2] - y[:, :, -1]
            g -= lam_t * lap_t

        # Axial (z) smoothness gradient: -lam_z * d_zz r
        if Nz > 1 and lam_z > 0:
            lap_z = np.zeros_like(y)
            lap_z[:, 1:-1, :] = y[:, :-2, :] - 2.0 * y[:, 1:-1, :] + y[:, 2:, :]
            lap_z[:, 0, :] = y[:, 1, :] - y[:, 0, :]
            lap_z[:, -1, :] = y[:, -2, :] - y[:, -1, :]
            g -= lam_z * lap_z

        # Inter-sheet thickness coherence: penalize changes in gap (r_{k+1} - r_k)
        if couple_inter_sheet and K > 1 and lam_coh > 0:
            gap = y[1:] - y[:-1]  # (K-1, Nz, Nt)
            lap_gap = np.zeros_like(gap)
            if Nt > 1:
                lap_gap[:, :, 1:-1] += gap[:, :, :-2] - 2.0 * gap[:, :, 1:-1] + gap[:, :, 2:]
                lap_gap[:, :, 0] += gap[:, :, 1] - gap[:, :, 0]
                lap_gap[:, :, -1] += gap[:, :, -2] - gap[:, :, -1]
            if Nz > 1:
                lap_gap[:, 1:-1, :] += gap[:, :-2, :] - 2.0 * gap[:, 1:-1, :] + gap[:, 2:, :]
                lap_gap[:, 0, :] += gap[:, 1, :] - gap[:, 0, :]
                lap_gap[:, -1, :] += gap[:, -2, :] - gap[:, -1, :]
            g[1:] -= lam_coh * lap_gap
            g[:-1] += lam_coh * lap_gap

        # Soft seed anchor
        if seed_r_kz is not None and seed_weight > 0:
            g[:, :, seed_t] += seed_weight * (y[:, :, seed_t] - seed_r_kz)

        # Clip step for stability
        step = np.clip(lr * g, -0.75, 0.75)
        r_next = y - step
        r_next = np.clip(r_next, 0.0, float(Nr - 1))
        if couple_inter_sheet and K > 1:
            r_next = project_separated_sheets(r_next, d_min=d_min, d_max=d_max)
            r_next = np.clip(r_next, 0.0, float(Nr - 1))

        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_mom * t_mom))
        beta = (t_mom - 1.0) / t_next
        y = r_next + beta * (r_next - r)
        r = r_next
        t_mom = t_next

    if couple_inter_sheet and K > 1:
        r = project_separated_sheets(r, d_min=d_min, d_max=None)
    return r


# ---------------------------------------------------------------------------
# Full 3D coarse-to-fine coupled multi-sheet solver
# ---------------------------------------------------------------------------

def solve_multilayer_3d(
    energy_ztr: np.ndarray,
    K: int,
    d_min: int,
    d_max: Optional[int] = None,
    seed_r_kz: Optional[np.ndarray] = None,
    seed_t: int = 0,
    seed_weight: float = 10.0,
    delta_theta: int = 2,
    delta_z: int = 2,
    lam_theta: float = 0.18,
    lam_z: float = 0.25,
    lam_coh: float = 0.35,
    coarse_z_step: int = 4,
    coarse_t_step: int = 4,
    narrow_band: int = 8,
    refine_iters: int = 80,
    soft_anchors_kzt: Optional[np.ndarray] = None,
    soft_anchor_weight: float = 0.0,
    couple_inter_sheet: bool = True,
    trend_zt: Optional[np.ndarray] = None,
    detrend_pad: int = 28,
) -> np.ndarray:
    """Solve full 3D coupled multi-surface unwrapping with guaranteed zero crossings.

    Args:
        energy_ztr: Sheetness energy in `[0, 1]` of shape `(Nz, Nt, Nr)` (higher = on sheet).
        K: Number of consecutive wraps to extract.
        d_min: Hard minimum inter-sheet radial separation (in radial grid indices).
        d_max: Optional hard maximum inter-sheet radial separation.
        seed_r_kz: Optional seed radii of shape `(K, Nz)` at column `seed_t`.
        soft_anchors_kzt: Optional `(K, Nz, Nt)` array (NaN where unanchored) for mesh repair.
        trend_zt: Optional `(Nz, Nt)` macroscopic CT-derived radial drift to detrend before solving.

    Returns:
        Sub-voxel radial indices of shape `(K, Nz, Nt)` with zero crossings.
    """
    from sheetlock.energy import detrend_volume

    energy_raw = np.asarray(energy_ztr, dtype=np.float32)
    Nz, Nt, Nr_raw = energy_raw.shape
    if seed_r_kz is None:
        seed_r_raw = auto_seed_sheets(energy_raw, K=K, d_min=d_min, d_max=d_max, seed_t=seed_t)
    else:
        seed_r_raw = np.asarray(seed_r_kz, dtype=np.float64)
        if seed_r_raw.shape != (K, Nz):
            raise ValueError(f"seed_r_kz shape {seed_r_raw.shape} != {(K, Nz)}")

    # Optional detrending by macroscopic CT structure-tensor scroll curvature
    shift_zt: Optional[np.ndarray] = None
    u_min = 0
    if trend_zt is not None:
        trend_arr = np.asarray(trend_zt, dtype=np.float64)
        if trend_arr.shape != (Nz, Nt):
            raise ValueError(f"trend_zt shape {trend_arr.shape} != {(Nz, Nt)}")
        shift_zt = np.rint(trend_arr).astype(np.int32)
        seed_u = seed_r_raw - shift_zt[None, :, seed_t]
        u_lo = max(-int(shift_zt.max()), int(np.floor(seed_u.min())) - int(detrend_pad))
        u_hi = min(Nr_raw - 1 - int(shift_zt.min()), int(np.ceil(seed_u.max())) + int(detrend_pad))
        if u_hi <= u_lo + max(2, K * d_min):
            u_lo = -int(shift_zt.max())
            u_hi = (Nr_raw - 1) - int(shift_zt.min())
        energy, u_min = detrend_volume(energy_raw, shift_zt, u_min=u_lo, u_max=u_hi, fill_value=-1.0)
        seed_r = seed_u - float(u_min)
        if soft_anchors_kzt is not None:
            soft_anchors_work = soft_anchors_kzt - shift_zt[None, :, :] - float(u_min)
        else:
            soft_anchors_work = None
    else:
        energy = energy_raw
        seed_r = seed_r_raw
        soft_anchors_work = soft_anchors_kzt

    _, _, Nr = energy.shape

    # Build base cost volume (lower = better)
    base_cost = (-energy).astype(np.float64)

    # Stage 1a: Coarse 3D global topology lock via single joint s-t min-cut
    cz = max(1, min(coarse_z_step, Nz))
    ct = max(1, min(coarse_t_step, Nt))
    z_idx_c = np.arange(0, Nz, cz)
    if z_idx_c[-1] != Nz - 1 and Nz > 1:
        z_idx_c = np.append(z_idx_c, Nz - 1)
    t_idx_c = np.arange(0, Nt, ct)
    if t_idx_c[-1] != Nt - 1 and Nt > 1:
        t_idx_c = np.append(t_idx_c, Nt - 1)

    # Block-average base_cost over each coarse (cz, ct) cell (avoid aliasing thin sheets)
    nzc, ntc = z_idx_c.size, t_idx_c.size
    c_coarse = np.empty((nzc, ntc, Nr), dtype=np.float64)
    z_bounds = np.clip(np.rint(0.5 * (np.r_[z_idx_c[0], z_idx_c[:-1]] + z_idx_c)).astype(int), 0, Nz - 1)
    z_ends = np.r_[z_bounds[1:], Nz]
    t_bounds = np.clip(np.rint(0.5 * (np.r_[t_idx_c[0], t_idx_c[:-1]] + t_idx_c)).astype(int), 0, Nt - 1)
    t_ends = np.r_[t_bounds[1:], Nt]
    for j in range(nzc):
        zs, ze = int(z_bounds[j]), max(int(z_bounds[j]) + 1, int(z_ends[j]))
        for i in range(ntc):
            ts, te = int(t_bounds[i]), max(int(t_bounds[i]) + 1, int(t_ends[i]))
            c_coarse[j, i] = base_cost[zs:ze, ts:te].mean(axis=(0, 1))

    cost_kstr_c = np.repeat(c_coarse[None, ...], K, axis=0)
    n_coarse_nodes = K * nzc * ntc * Nr

    seed_t_c = int(np.argmin(np.abs(t_idx_c - seed_t)))
    rs_full = np.arange(Nr, dtype=np.float64)[None, :]
    for j, z_real in enumerate(z_idx_c):
        cost_kstr_c[:, j, seed_t_c, :] += float(seed_weight) * np.abs(rs_full - seed_r[:, z_real, None])

    if soft_anchors_work is not None and soft_anchor_weight > 0:
        for j, z_real in enumerate(z_idx_c):
            for i, t_real in enumerate(t_idx_c):
                for k in range(K):
                    av = soft_anchors_work[k, z_real, t_real]
                    if np.isfinite(av):
                        cost_kstr_c[k, j, i, :] += float(soft_anchor_weight) * np.abs(rs_full[0] - av)

    # Scale smoothness weights inversely by coarse cell stride so discrete penalty
    # matches the full-resolution objective per unit arc length.
    lam_t_c = float(lam_theta) / float(ct)
    lam_z_c = float(lam_z) / float(cz)
    if shift_zt is not None:
        coarse_dt = max(2, ct)
        coarse_dz = max(2, cz)
    else:
        coarse_dt = max(1, int(np.ceil(min(delta_theta, 1.5) * ct)))
        coarse_dz = max(1, int(np.ceil(min(delta_z, 1.5) * cz)))
    if couple_inter_sheet and K > 1 and n_coarse_nodes <= 160_000:
        r_coarse = _solve_mincut_graph(
            cost_kstr_c,
            d_min=d_min,
            d_max=d_max,
            delta_t=coarse_dt,
            lam_t=lam_t_c,
            delta_z=coarse_dz,
            lam_z=lam_z_c,
        )
    elif K == 1 or not couple_inter_sheet:
        # Independent solve per sheet
        r_coarse = np.empty((K, z_idx_c.size, t_idx_c.size), dtype=np.int32)
        for k in range(K):
            r_coarse[k] = _solve_mincut_graph(
                cost_kstr_c[k : k + 1],
                d_min=d_min,
                d_max=None,
                delta_t=coarse_dt,
                lam_t=lam_t_c,
                delta_z=coarse_dz,
                lam_z=lam_z_c,
            )[0]
    else:
        # Slice-by-slice 2D coupled solve with full radial resolution (fast on coarse theta)
        r_coarse = np.empty((K, z_idx_c.size, t_idx_c.size), dtype=np.int32)
        for j in range(z_idx_c.size):
            r_coarse[:, j, :] = _solve_mincut_graph(
                cost_kstr_c[:, j : j + 1, :, :],
                d_min=d_min,
                d_max=d_max,
                delta_t=coarse_dt,
                lam_t=lam_t_c,
            )[:, 0, :]

    # Upsample coarse surface to full (K, Nz, Nt)
    r_up = np.empty((K, Nz, Nt), dtype=np.float64)
    z_norm = np.interp(np.arange(Nz), z_idx_c, np.arange(z_idx_c.size))
    t_norm = np.interp(np.arange(Nt), t_idx_c, np.arange(t_idx_c.size))
    ZG, TG = np.meshgrid(z_norm, t_norm, indexing="ij")
    for k in range(K):
        r_up[k] = map_coordinates(r_coarse[k].astype(np.float64), np.stack([ZG, TG], axis=0), order=1, mode="nearest")

    # Stage 1b: Full-resolution narrow-band coupled 2D min-cut per z-slice
    r_disc = np.empty((K, Nz, Nt), dtype=np.float64)
    B = int(narrow_band)
    Nb = 2 * B + 1
    offsets = np.arange(Nb, dtype=np.int32)[None, None, :]
    t_idx_arr = np.arange(Nt, dtype=np.int32)[None, :, None]

    for zi in range(Nz):
        anc_center = np.rint(r_up[:, zi, :]).astype(np.int32)
        if couple_inter_sheet and K > 1:
            # Ensure anchor centers respect separation so narrow band always has a feasible cut
            anc_center = np.rint(project_separated_sheets(anc_center.astype(np.float64), d_min=d_min)).astype(np.int32)
        anc_start = np.clip(anc_center - B, 0, max(0, Nr - Nb))
        r_idx = np.clip(anc_start[:, :, None] + offsets, 0, Nr - 1)
        sub_cost = base_cost[zi, t_idx_arr, r_idx]  # (K, Nt, Nb)
        # Weakly tie to the 3D coarse surface for z-coherence
        sub_cost = sub_cost + 0.04 * np.abs(r_idx.astype(np.float64) - r_up[:, zi, :, None])
        # Seed pinning at seed_t
        sub_cost[:, seed_t, :] += float(seed_weight) * np.abs(r_idx[:, seed_t, :].astype(np.float64) - seed_r[:, zi, None])
        if soft_anchors_work is not None and soft_anchor_weight > 0:
            for k in range(K):
                av = soft_anchors_work[k, zi, :]
                fin = np.isfinite(av)
                if np.any(fin):
                    sub_cost[k, fin, :] += float(soft_anchor_weight) * np.abs(r_idx[k, fin, :].astype(np.float64) - av[fin, None])

        if couple_inter_sheet and K > 1:
            sol_slice = _solve_mincut_graph(
                sub_cost[:, None, :, :],
                d_min=d_min,
                d_max=d_max,
                delta_t=delta_theta,
                lam_t=lam_theta,
                anchor_kst=anc_start[:, None, :],
            )[:, 0, :]
        else:
            sol_slice = np.empty((K, Nt), dtype=np.int32)
            for k in range(K):
                sol_slice[k] = _solve_mincut_graph(
                    sub_cost[k : k + 1, None, :, :],
                    d_min=d_min,
                    d_max=None,
                    delta_t=delta_theta,
                    lam_t=lam_theta,
                    anchor_kst=anc_start[k : k + 1, None, :],
                )[0, 0, :]
        r_disc[:, zi, :] = sol_slice.astype(np.float64)

    # Stage 2: Continuous sub-voxel coupled refinement with exact PAVA projection
    r_work = refine_subvoxel_coupled(
        energy_ztr=energy,
        r_init_kzt=r_disc,
        d_min=float(d_min),
        d_max=float(d_max) if d_max is not None else None,
        n_iters=refine_iters,
        lam_t=lam_theta,
        lam_z=lam_z,
        lam_coh=lam_coh,
        seed_r_kz=seed_r,
        seed_t=seed_t,
        seed_weight=min(seed_weight, 2.0),
        couple_inter_sheet=couple_inter_sheet,
    )

    if shift_zt is not None:
        r_final = np.clip(r_work + float(u_min) + shift_zt[None, :, :], 0.0, float(Nr_raw - 1))
        if couple_inter_sheet and K > 1:
            # Exact box+separation projection: clip shifted coords u_k = r_k - k*d_min
            # to [0, (Nr_raw - 1) - (K - 1)*d_min], which preserves both bounds and gaps.
            shifts = np.arange(K, dtype=np.float64)[:, None, None] * float(d_min)
            u_max = float(Nr_raw - 1) - float((K - 1) * d_min)
            if u_max >= 0.0:
                proj = project_separated_sheets(r_final, d_min=float(d_min))
                u = np.clip(proj - shifts, 0.0, u_max)
                r_final = u + shifts
    else:
        r_final = r_work

    if couple_inter_sheet and K > 1:
        min_gap = float(np.min(np.diff(r_final, axis=0)))
        if min_gap < float(d_min) - 1e-4:
            raise AssertionError(f"Separation invariant violated: min_gap={min_gap} < d_min={d_min}")
    return r_final
