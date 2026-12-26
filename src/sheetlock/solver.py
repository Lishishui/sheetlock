"""Coupled multi-sheet optimal-surface solver (Li-Wu-Chen-Sonka s-t min-cut + PAVA refinement)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import map_coordinates, zoom
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow


# ---------------------------------------------------------------------------
# Exact Euclidean projection onto separated sheet ordering (PAVA)
# ---------------------------------------------------------------------------

def _pava_nondecreasing_list(y: list[float]) -> list[float]:
    """Allocation-light Pool Adjacent Violators Algorithm on a Python float list."""
    K = len(y)
    vals: list[float] = []
    weights: list[float] = []
    starts: list[int] = []
    for i in range(K):
        vals.append(y[i])
        weights.append(1.0)
        starts.append(i)
        while len(vals) >= 2 and vals[-2] > vals[-1]:
            w_sum = weights[-2] + weights[-1]
            vals[-2] = (vals[-2] * weights[-2] + vals[-1] * weights[-1]) / w_sum
            weights[-2] = w_sum
            vals.pop()
            weights.pop()
            starts.pop()
    out = [0.0] * K
    n_blocks = len(vals)
    for b in range(n_blocks):
        s = starts[b]
        e = starts[b + 1] if b + 1 < n_blocks else K
        v = vals[b]
        for idx in range(s, e):
            out[idx] = v
    return out


def _pava_nondecreasing_1d(y: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators Algorithm: argmin_{u_0 <= ... <= u_{K-1}} ||u - y||^2."""
    return np.asarray(_pava_nondecreasing_list([float(v) for v in y]), dtype=np.float64)


def _normalize_pair_bounds_float(
    K: int,
    d_min: float | Sequence[float] | np.ndarray,
    d_max: Optional[float | Sequence[float] | np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Normalize scalar or length-(K-1) separation bounds to float64 arrays."""
    if K <= 1:
        return np.zeros(0, dtype=np.float64), None
    n_pairs = K - 1
    if np.ndim(d_min) == 0:
        d_min_arr = np.full(n_pairs, float(d_min), dtype=np.float64)
    else:
        d_min_arr = np.asarray(d_min, dtype=np.float64).ravel()
        if d_min_arr.size != n_pairs:
            raise ValueError(f"Expected d_min of length {n_pairs} (K-1), got {d_min_arr.size}")
    if d_max is None:
        return d_min_arr, None
    if np.ndim(d_max) == 0:
        d_max_arr = np.full(n_pairs, float(d_max), dtype=np.float64)
    else:
        d_max_arr = np.asarray(d_max, dtype=np.float64).ravel()
        if d_max_arr.size != n_pairs:
            raise ValueError(f"Expected d_max of length {n_pairs} (K-1), got {d_max_arr.size}")
    if np.any(d_max_arr < d_min_arr):
        raise ValueError(f"d_max < d_min detected: d_min={d_min_arr}, d_max={d_max_arr}")
    return d_min_arr, d_max_arr


def _normalize_pair_bounds_int(
    K: int,
    d_min: int | Sequence[int] | np.ndarray,
    d_max: Optional[int | Sequence[int] | np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Normalize scalar or length-(K-1) integer separation bounds to int32 arrays."""
    d_min_f, d_max_f = _normalize_pair_bounds_float(K, d_min, d_max)
    d_min_i = np.rint(d_min_f).astype(np.int32)
    d_max_i = np.rint(d_max_f).astype(np.int32) if d_max_f is not None else None
    return d_min_i, d_max_i


def infer_pair_d_max(
    seed_r_kz: np.ndarray,
    base_d_max: int,
    void_factor: float = 1.35,
    min_pad: int = 8,
) -> np.ndarray:
    """Compute adaptive per-pair upper separation bounds `d_max[k]` from seed gaps.

    For normal sheet spacing (`median_gap <= base_d_max`), keeps `base_d_max` tight.
    When adjacent seeds span a wide physical air void (`median_gap > base_d_max`),
    widens ONLY that pair's upper bound so coupling does not pull adjacent wraps
    across the void.
    """
    sr = np.asarray(seed_r_kz, dtype=np.float64)
    if sr.ndim != 2:
        raise ValueError(f"Expected seed_r_kz shape (K, Nz), got {sr.shape}")
    K = sr.shape[0]
    if K <= 1:
        return np.zeros(0, dtype=np.int32)
    out = np.full(K - 1, int(base_d_max), dtype=np.int32)
    for k in range(K - 1):
        gaps = sr[k + 1] - sr[k]
        fin = np.isfinite(gaps)
        if np.any(fin):
            med_gap = float(np.median(gaps[fin]))
            if med_gap > float(base_d_max):
                out[k] = max(int(base_d_max), int(np.ceil(med_gap * float(void_factor))) + int(min_pad))
    return out


def project_separated_sheets(
    r_stack: np.ndarray,
    d_min: float | Sequence[float] | np.ndarray,
    d_max: Optional[float | Sequence[float] | np.ndarray] = None,
    n_dykstra: int = 8,
) -> np.ndarray:
    """Exact Euclidean projection onto {d_min[k] <= r[k+1] - r[k] <= d_max[k]}.

    Vectorized feasibility screen skips already-feasible columns in C speed;
    only violating columns run allocation-free Python-list PAVA / Dykstra projection.
    """
    arr = np.asarray(r_stack, dtype=np.float64)
    orig_shape = arr.shape
    K = orig_shape[0]
    if K <= 1:
        return arr.copy()

    d_min_arr, d_max_arr = _normalize_pair_bounds_float(K, d_min, d_max)
    flat = arr.reshape(K, -1)
    gaps = np.diff(flat, axis=0)
    if d_max_arr is None:
        bad_mask = np.any(gaps < (d_min_arr[:, None] - 1e-12), axis=0)
    else:
        bad_mask = np.any(
            (gaps < (d_min_arr[:, None] - 1e-12)) | (gaps > (d_max_arr[:, None] + 1e-12)),
            axis=0,
        )
    if not np.any(bad_mask):
        return arr.copy()

    out = flat.copy()
    bad_idx = np.flatnonzero(bad_mask)
    s_min = [0.0] + np.cumsum(d_min_arr).tolist()

    if d_max_arr is None:
        for j in bad_idx.tolist():
            col = out[:, j]
            shifted = [float(col[k]) - s_min[k] for k in range(K)]
            proj = _pava_nondecreasing_list(shifted)
            for k in range(K):
                col[k] = proj[k] + s_min[k]
        return out.reshape(orig_shape)

    s_max = [0.0] + np.cumsum(d_max_arr).tolist()
    zeros_k = [0.0] * K
    for j in bad_idx.tolist():
        col = out[:, j]
        x = [float(col[k]) for k in range(K)]
        p = zeros_k.copy()
        q = zeros_k.copy()
        for _ in range(n_dykstra):
            in1 = [x[k] + p[k] - s_min[k] for k in range(K)]
            py = _pava_nondecreasing_list(in1)
            y = [py[k] + s_min[k] for k in range(K)]
            for k in range(K):
                p[k] = x[k] + p[k] - y[k]

            in2 = [-(y[k] + q[k] - s_max[k]) for k in range(K)]
            px = _pava_nondecreasing_list(in2)
            x_new = [-px[k] + s_max[k] for k in range(K)]
            max_diff = 0.0
            for k in range(K):
                q[k] = y[k] + q[k] - x_new[k]
                diff = abs(x_new[k] - x[k])
                if diff > max_diff:
                    max_diff = diff
            x = x_new
            if max_diff < 1e-7:
                break
        final_in = [x[k] - s_min[k] for k in range(K)]
        final_p = _pava_nondecreasing_list(final_in)
        for k in range(K):
            col[k] = final_p[k] + s_min[k]
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Graph-cut optimal multi-surface solver (Li-Wu-Chen-Sonka 2006)
# ---------------------------------------------------------------------------

def _run_maxflow_bk(
    n_vars: int,
    s_caps: np.ndarray,
    t_caps: np.ndarray,
    u_edges: np.ndarray,
    v_edges: np.ndarray,
    edge_caps: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Solve directed s-t min-cut using C++ Boykov-Kolmogorov (PyMaxflow).

    Returns `(var_in_s_bool[n_vars], max_flow_value)`.
    """
    import maxflow

    # PyMaxflow Graph[int] uses C `long` (32-bit signed on Windows LLP64);
    # clamp individual capacities safely while keeping order intact.
    g = maxflow.Graph[int](int(n_vars), int(u_edges.size))
    node_ids = g.add_nodes(int(n_vars))

    # Avoid passing duplicate terminal arcs one-by-one; add exact summed arrays.
    s_arr = np.asarray(s_caps, dtype=np.int32)
    t_arr = np.asarray(t_caps, dtype=np.int32)
    # Match PyMaxflow's buffer dtype (intp / long depending on platform build).
    try:
        g.add_grid_tedges(node_ids, s_arr, t_arr)
    except (TypeError, ValueError):
        g.add_grid_tedges(node_ids, s_arr.astype(np.int64), t_arr.astype(np.int64))

    if u_edges.size > 0:
        u_i = np.asarray(u_edges, dtype=np.intp)
        v_i = np.asarray(v_edges, dtype=np.intp)
        c_i = np.asarray(edge_caps, dtype=np.int32)
        z_i = np.zeros(u_i.size, dtype=np.int32)
        try:
            g.add_edges(u_i, v_i, c_i, z_i)
        except (TypeError, ValueError):
            g.add_edges(
                u_i.astype(np.int64),
                v_i.astype(np.int64),
                c_i.astype(np.int64),
                z_i.astype(np.int64),
            )

    flow_val = int(g.maxflow())
    # In PyMaxflow: segment 0 (False) = SOURCE, segment 1 (True) = SINK
    in_s = ~np.asarray(g.get_grid_segments(node_ids), dtype=bool)
    return in_s, flow_val


def _has_maxflow() -> bool:
    try:
        import maxflow  # noqa: F401
        return True
    except ImportError:
        return False


def _solve_mincut_graph(
    cost_kstr: np.ndarray,
    d_min: int | Sequence[int] | np.ndarray,
    d_max: Optional[int | Sequence[int] | np.ndarray],
    delta_t: int,
    lam_t: float,
    delta_z: int = 0,
    lam_z: float = 0.0,
    anchor_kst: Optional[np.ndarray] = None,
    smooth_ref_kst: Optional[np.ndarray] = None,
    cost_scale: int = 256,
    backend: str = "auto",
) -> np.ndarray:
    """Exact Li-Wu-Chen-Sonka (2006) multi-surface s-t min-cut on a 3D grid (K, Nz, Nt, Nb).

    If `anchor_kst` is provided (shape `(K, Nz, Nt)` of integers), node `(k, z, t, b)`
    corresponds to global radius `r = anchor_kst[k, z, t] + b`.
    When `anchor_kst` is None, node `(k, z, t, b)` corresponds to `r = b`.
    When `smooth_ref_kst` is provided (shape `(K, Nz, Nt)` of integers), intra-surface
    Lipschitz & L1 smoothness act on the curvilinear residual `r - smooth_ref_kst`,
    while inter-surface separation (`d_min <= r_{k+1} - r_k <= d_max`) still acts on
    exact global radius `r`.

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

    if smooth_ref_kst is None:
        eff_anc = anchor
    else:
        sref = np.asarray(smooth_ref_kst, dtype=np.int32)
        if sref.shape != (K, Nz, Nt):
            raise ValueError(f"smooth_ref_kst shape {sref.shape} != {(K, Nz, Nt)}")
        eff_anc = anchor - sref

    s_node = n_vars
    t_node = n_vars + 1
    n_nodes = n_vars + 2

    # Choose INF safely above max possible sum of finite weights while staying well inside int32
    # (PyMaxflow on Windows uses 32-bit C `long` for residual capacities).
    max_abs_cost = float(np.max(np.abs(cost_kstr))) if cost_kstr.size else 1.0
    inf_cap = int(min(10_000_000, max(1_000_000, int(cost_scale * max_abs_cost * 4 + 100_000))))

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

    # 3. Intra-surface theta neighbors: hard Lipschitz + L1 smoothness (global or curvilinear residual)
    if Nt > 1:
        id_l = col_id0[:, :, :-1]
        id_r = col_id0[:, :, 1:]
        anc_l = eff_anc[:, :, :-1]
        anc_r = eff_anc[:, :, 1:]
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
        anc_a = eff_anc[:, :-1, :]
        anc_b = eff_anc[:, 1:, :]
        if delta_z is not None and delta_z > 0:
            add_lower_bound_constraint(id_a, id_b, anc_a - anc_b - int(delta_z))
            add_lower_bound_constraint(id_b, id_a, anc_b - anc_a - int(delta_z))
        if lam_z > 0:
            add_l1_smoothness(id_a, id_b, anc_a, anc_b, lam_z)

    # 5. Inter-surface separation constraints: d_min[k] <= h_{k+1} - h_k <= d_max[k]
    if K > 1:
        d_min_arr, d_max_arr = _normalize_pair_bounds_int(K, d_min, d_max)
        id_lo = col_id0[:-1, :, :]
        id_hi = col_id0[1:, :, :]
        anc_lo = anchor[:-1, :, :]
        anc_hi = anchor[1:, :, :]
        # h_{k+1} >= h_k + d_min[k]
        add_lower_bound_constraint(id_lo, id_hi, anc_lo - anc_hi + d_min_arr[:, None, None])
        if d_max_arr is not None:
            # h_k >= h_{k+1} - d_max[k]
            add_lower_bound_constraint(id_hi, id_lo, anc_hi - anc_lo - d_max_arr[:, None, None])

    all_u = np.concatenate(us_list)
    all_v = np.concatenate(vs_list)
    all_c = np.concatenate(cs_list)

    use_backend = backend.lower()
    if use_backend == "auto":
        # Empirical sweet spot: C++ Boykov-Kolmogorov (PyMaxflow) excels on smaller
        # Stage 1b slabs, while scipy Dinic avoids BK path degeneration on large Stage 1a grids.
        use_backend = "maxflow" if (_has_maxflow() and n_vars <= 80_000) else "scipy"

    if use_backend == "maxflow":
        s_mask = all_u == s_node
        t_mask = all_v == t_node
        int_mask = ~(s_mask | t_mask)

        # Accumulate duplicate terminal edges into dense int64 arrays, cap safely in int32
        s_caps = np.zeros(n_vars, dtype=np.int64)
        t_caps = np.zeros(n_vars, dtype=np.int64)
        if np.any(s_mask):
            np.add.at(s_caps, all_v[s_mask], all_c[s_mask].astype(np.int64))
        if np.any(t_mask):
            np.add.at(t_caps, all_u[t_mask], all_c[t_mask].astype(np.int64))
        cap_lim = int(min(100_000_000, inf_cap * 4))
        s_caps = np.minimum(s_caps, cap_lim).astype(np.int32)
        t_caps = np.minimum(t_caps, cap_lim).astype(np.int32)

        in_s_vars, _ = _run_maxflow_bk(
            n_vars,
            s_caps,
            t_caps,
            all_u[int_mask],
            all_v[int_mask],
            all_c[int_mask],
        )
        var_in_s = in_s_vars.reshape(K, Nz, Nt, Nb)
    elif use_backend == "scipy":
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
    else:
        raise ValueError(f"Unknown min-cut backend {backend!r}; expected 'auto', 'maxflow', or 'scipy'")

    # Surface index b = count(in_S) - 1 = max {b : (k, z, t, b) in S}
    b_sol = np.sum(var_in_s, axis=-1, dtype=np.int32) - 1
    b_sol = np.clip(b_sol, 0, Nb - 1)
    return anchor + b_sol


def solve_multilayer_mincut_2d(
    cost_knr: np.ndarray,
    d_min: int | Sequence[int] | np.ndarray,
    d_max: Optional[int | Sequence[int] | np.ndarray] = None,
    delta_theta: int = 2,
    lam_theta: float = 0.15,
    seed_r: Optional[np.ndarray] = None,
    seed_t: int = 0,
    seed_weight: float = 50.0,
    anchor_r: Optional[np.ndarray] = None,
    anchor_band: Optional[int] = None,
    cost_scale: int = 256,
    backend: str = "auto",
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
            backend=backend,
        )
        return sol[:, 0, :]

    sol = _solve_mincut_graph(
        cost[:, None, :, :],
        d_min=d_min,
        d_max=d_max,
        delta_t=delta_theta,
        lam_t=lam_theta,
        cost_scale=cost_scale,
        backend=backend,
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
    d_min: float | Sequence[float] | np.ndarray,
    d_max: Optional[float | Sequence[float] | np.ndarray] = None,
    n_iters: int = 80,
    lr: float = 0.35,
    lam_t: float = 0.12,
    lam_z: float = 0.25,
    lam_coh: float = 0.20,
    seed_r_kz: Optional[np.ndarray] = None,
    seed_t: int = 0,
    seed_weight: float = 1.5,
    extra_seeds: Optional[Dict[int, np.ndarray]] = None,
    z_pin_slices: Optional[Dict[int, np.ndarray]] = None,
    z_pin_weight: float = 0.0,
    z_pin_weights_map: Optional[Dict[int, np.ndarray]] = None,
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
    r_anchor = r.copy()

    # Exact Lipschitz-safe step size so Nesterov never rings on high smoothness/coherence
    coh_eff = lam_coh if (couple_inter_sheet and K > 1) else 0.0
    lip_est = 4.0 * (lam_t + lam_z + 2.0 * coh_eff) + 2.0
    lr_eff = min(float(lr), 0.9 / max(lip_est, 1e-6))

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

        # Soft seed anchor(s)
        if seed_r_kz is not None and seed_weight > 0:
            g[:, :, seed_t] += seed_weight * (y[:, :, seed_t] - seed_r_kz)
        if extra_seeds and seed_weight > 0:
            for t_col, sr_extra in extra_seeds.items():
                if 0 <= int(t_col) < Nt:
                    g[:, :, int(t_col)] += seed_weight * (y[:, :, int(t_col)] - sr_extra)
        if z_pin_slices and z_pin_weight > 0:
            for z_idx, z_arr in z_pin_slices.items():
                zi = int(z_idx)
                if 0 <= zi < Nz:
                    wm = z_pin_weights_map.get(zi) if z_pin_weights_map else None
                    if wm is not None:
                        g[:, zi, :] += (z_pin_weight * wm) * (y[:, zi, :] - z_arr)
                    else:
                        g[:, zi, :] += z_pin_weight * (y[:, zi, :] - z_arr)

        # Lipschitz-safe step + ±1.5 vx sub-voxel trust region around Stage 1b topology
        step = np.clip(lr_eff * g, -0.5, 0.5)
        r_next = np.clip(y - step, r_anchor - 1.5, r_anchor + 1.5)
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

def _min_pool_radial(cost_ztr: np.ndarray, cr: int) -> np.ndarray:
    """Min-pool cost volume along radial axis in blocks of `cr` to preserve thin sheet ridges."""
    if cr <= 1:
        return cost_ztr
    Nz, Nt, Nr = cost_ztr.shape
    Nrc = (Nr + cr - 1) // cr
    out = np.empty((Nz, Nt, Nrc), dtype=cost_ztr.dtype)
    for j in range(Nrc):
        rs = j * cr
        re = min(Nr, rs + cr)
        out[:, :, j] = cost_ztr[:, :, rs:re].min(axis=2)
    return out


def solve_multilayer_3d(
    energy_ztr: np.ndarray,
    K: int,
    d_min: int | Sequence[int] | np.ndarray,
    d_max: Optional[int | Sequence[int] | np.ndarray] = None,
    seed_r_kz: Optional[np.ndarray] = None,
    seed_t: int = 0,
    seed_weight: float = 10.0,
    extra_seeds: Optional[Dict[int, np.ndarray]] = None,
    delta_theta: int = 2,
    delta_z: int = 2,
    lam_theta: float = 0.18,
    lam_z: float = 0.25,
    lam_coh: float = 0.35,
    coarse_z_step: int = 4,
    coarse_t_step: int = 4,
    narrow_band: int = 4,
    slab_z: int = 4,
    refine_iters: int = 80,
    soft_anchors_kzt: Optional[np.ndarray] = None,
    soft_anchor_weight: float = 0.0,
    couple_inter_sheet: bool = True,
    trend_zt: Optional[np.ndarray] = None,
    trend_anchor_weight: float = 0.0,
    detrend_pad: int = 12,
    guide_kzt: Optional[np.ndarray] = None,
    guide_band: int = 18,
    guide_anchor_weight: float = 0.01,
    guide_quad_weight: float = 0.0025,
    z_pin_slices: Optional[Dict[int, np.ndarray]] = None,
    z_pin_weight: float = 12.0,
    z_pin_weights_map: Optional[Dict[int, np.ndarray]] = None,
    max_coarse_nodes: int = 160_000,
    backend: str = "auto",
) -> np.ndarray:
    """Solve full 3D coupled multi-surface unwrapping with guaranteed zero crossings.

    Stage 1a solves a single joint 3D Li-Wu-Chen-Sonka s-t min-cut on a stride-scaled
    coarse grid (with automatic radial min-pooling factor `cr` so the entire 3D graph
    stays tractable without falling back to 2D slices).

    Stage 1b refines at full radial resolution using overlapping 3D z-slabs (`slab_z`,
    overlap=1 slice) stitched seamlessly to preserve axial continuity across noisy scans.

    Stage 2 runs continuous sub-voxel Nesterov refinement with exact box-constrained
    shifted-PAVA separation projection.
    """
    from sheetlock.energy import detrend_volume

    energy_raw = np.asarray(energy_ztr, dtype=np.float32)
    Nz, Nt, Nr_raw = energy_raw.shape
    d_min_arr, d_max_arr = _normalize_pair_bounds_int(K, d_min, d_max)
    if seed_r_kz is None:
        seed_d_min = int(np.min(d_min_arr)) if d_min_arr.size else 1
        seed_d_max = int(np.max(d_max_arr)) if d_max_arr is not None and d_max_arr.size else None
        seed_r_raw = auto_seed_sheets(energy_raw, K=K, d_min=seed_d_min, d_max=seed_d_max, seed_t=seed_t)
    else:
        seed_r_raw = np.asarray(seed_r_kz, dtype=np.float64)
        if seed_r_raw.shape != (K, Nz):
            raise ValueError(f"seed_r_kz shape {seed_r_raw.shape} != {(K, Nz)}")

    extra_raw: Dict[int, np.ndarray] = {}
    if extra_seeds:
        for t_col, arr in extra_seeds.items():
            tc = int(t_col)
            if not (0 <= tc < Nt):
                raise ValueError(f"extra_seeds column {tc} out of range [0, {Nt})")
            a = np.asarray(arr, dtype=np.float64)
            if a.shape != (K, Nz):
                raise ValueError(f"extra_seeds[{tc}] shape {a.shape} != {(K, Nz)}")
            extra_raw[tc] = a

    z_pin_raw: Dict[int, np.ndarray] = {}
    z_pin_wmap: Dict[int, np.ndarray] = {}
    if z_pin_slices:
        for z_i, arr in z_pin_slices.items():
            zi = int(z_i)
            if not (0 <= zi < Nz):
                raise ValueError(f"z_pin_slices index {zi} out of range [0, {Nz})")
            a = np.asarray(arr, dtype=np.float64)
            if a.shape != (K, Nt):
                raise ValueError(f"z_pin_slices[{zi}] shape {a.shape} != {(K, Nt)}")
            z_pin_raw[zi] = a
            if z_pin_weights_map and zi in z_pin_weights_map:
                wm = np.asarray(z_pin_weights_map[zi], dtype=np.float64)
                if wm.shape != (K, Nt):
                    raise ValueError(f"z_pin_weights_map[{zi}] shape {wm.shape} != {(K, Nt)}")
                z_pin_wmap[zi] = np.clip(wm, 0.0, 1.0)

    # Curvilinear characteristic-frame path (v0.7.0): full radial resolution (cr=1)
    # around per-wrap characteristic guides with residual intra-surface smoothness
    # and exact global inter-surface separation constraints.
    if guide_kzt is not None:
        guide_arr = np.asarray(guide_kzt, dtype=np.float64)
        if guide_arr.shape != (K, Nz, Nt):
            raise ValueError(f"guide_kzt shape {guide_arr.shape} != {(K, Nz, Nt)}")
        g_int = np.rint(guide_arr).astype(np.int32)
        base_cost_f32 = (-energy_raw).astype(np.float32, copy=False)
        all_seeds_raw: Dict[int, np.ndarray] = {int(seed_t): seed_r_raw}
        all_seeds_raw.update(extra_raw)

        B_c = max(2, int(guide_band))
        Nb = 2 * B_c + 1
        offs = np.arange(-B_c, B_c + 1, dtype=np.int32)[None, None, None, :]
        r_full = g_int[:, :, :, None] + offs
        valid_r = (r_full >= 0) & (r_full < Nr_raw)
        zz4 = np.arange(Nz, dtype=np.int32)[None, :, None, None]
        tt4 = np.arange(Nt, dtype=np.int32)[None, None, :, None]
        c_warped = np.where(valid_r, base_cost_f32[zz4, tt4, np.clip(r_full, 0, Nr_raw - 1)], np.float32(1.0))

        cz = max(1, min(coarse_z_step, Nz))
        ct = max(1, min(coarse_t_step, Nt))

        def _gidx(length: int, step: int) -> np.ndarray:
            idx = np.arange(0, length, step)
            if length > 1 and idx[-1] != length - 1:
                idx = np.append(idx, length - 1)
            return idx

        z_idx_c = _gidx(Nz, cz)
        t_idx_c = _gidx(Nt, ct)
        while K * z_idx_c.size * t_idx_c.size * Nb > max_coarse_nodes:
            if ct < 8 and Nt > 16:
                ct = min(8, ct * 2)
            elif cz < 8 and Nz > 16:
                cz = min(8, cz * 2)
            else:
                break
            z_idx_c = _gidx(Nz, cz)
            t_idx_c = _gidx(Nt, ct)

        nzc, ntc = z_idx_c.size, t_idx_c.size
        z_bounds = np.clip(np.rint(0.5 * (np.r_[z_idx_c[0], z_idx_c[:-1]] + z_idx_c)).astype(int), 0, Nz - 1)
        z_ends = np.r_[z_bounds[1:], Nz]
        t_bounds = np.clip(np.rint(0.5 * (np.r_[t_idx_c[0], t_idx_c[:-1]] + t_idx_c)).astype(int), 0, Nt - 1)
        t_ends = np.r_[t_bounds[1:], Nt]

        cost_c = np.empty((K, nzc, ntc, Nb), dtype=np.float64)
        g_c = g_int[:, z_idx_c[:, None], t_idx_c[None, :]]
        anc_c = g_c - B_c
        for j in range(nzc):
            zs_b, ze_b = int(z_bounds[j]), max(int(z_bounds[j]) + 1, int(z_ends[j]))
            for i in range(ntc):
                ts_b, te_b = int(t_bounds[i]), max(int(t_bounds[i]) + 1, int(t_ends[i]))
                cost_c[:, j, i, :] = c_warped[:, zs_b:ze_b, ts_b:te_b, :].mean(axis=(1, 2), dtype=np.float64)
        del c_warped, r_full, valid_r

        r_c_vals = anc_c[:, :, :, None] + np.arange(Nb, dtype=np.int32)[None, None, None, :]
        for tc, sr_arr in all_seeds_raw.items():
            ti_c = int(np.argmin(np.abs(t_idx_c - tc)))
            for j, z_real in enumerate(z_idx_c):
                cost_c[:, j, ti_c, :] += float(seed_weight) * np.abs(r_c_vals[:, j, ti_c, :] - sr_arr[:, z_real, None])

        if soft_anchors_kzt is not None and float(soft_anchor_weight) > 0.0:
            sa_c = soft_anchors_kzt[:, z_idx_c[:, None], t_idx_c[None, :]]
            fin_sa = np.isfinite(sa_c)
            if np.any(fin_sa):
                cost_c[fin_sa] += float(soft_anchor_weight) * np.abs(
                    r_c_vals[fin_sa] - sa_c[fin_sa, None]
                )

        if z_pin_raw and float(z_pin_weight) > 0.0:
            for zi, z_arr in z_pin_raw.items():
                j_c = int(np.argmin(np.abs(z_idx_c - zi)))
                wm = z_pin_wmap.get(zi)
                w_col = (
                    float(z_pin_weight) * wm[:, t_idx_c, None]
                    if wm is not None
                    else float(z_pin_weight)
                )
                cost_c[:, j_c, :, :] += w_col * np.abs(r_c_vals[:, j_c, :, :] - z_arr[:, t_idx_c, None])

        diff_g = np.abs(r_c_vals - guide_arr[:, z_idx_c[:, None], t_idx_c[None, :], None])
        if float(guide_anchor_weight) > 0.0:
            cost_c += float(guide_anchor_weight) * diff_g
        if float(guide_quad_weight) > 0.0:
            cost_c += float(guide_quad_weight) * (diff_g * diff_g)

        lam_t_c = float(lam_theta) / float(ct)
        lam_z_c = float(lam_z) / float(cz)
        coarse_dt = max(2, ct)
        coarse_dz = max(2, cz)

        if couple_inter_sheet and K > 1:
            r_coarse = _solve_mincut_graph(
                cost_c,
                d_min=d_min_arr,
                d_max=d_max_arr,
                delta_t=coarse_dt,
                lam_t=lam_t_c,
                delta_z=coarse_dz,
                lam_z=lam_z_c,
                anchor_kst=anc_c,
                smooth_ref_kst=g_c,
                backend=backend,
            ).astype(np.float64)
        else:
            r_coarse = np.empty((K, nzc, ntc), dtype=np.float64)
            for k in range(K):
                r_coarse[k] = _solve_mincut_graph(
                    cost_c[k : k + 1],
                    d_min=1,
                    d_max=None,
                    delta_t=coarse_dt,
                    lam_t=lam_t_c,
                    delta_z=coarse_dz,
                    lam_z=lam_z_c,
                    anchor_kst=anc_c[k : k + 1],
                    smooth_ref_kst=g_c[k : k + 1],
                    backend=backend,
                )[0].astype(np.float64)

        u_coarse = r_coarse - guide_arr[:, z_idx_c[:, None], t_idx_c[None, :]]
        z_norm = np.interp(np.arange(Nz), z_idx_c, np.arange(nzc))
        t_norm = np.interp(np.arange(Nt), t_idx_c, np.arange(ntc))
        ZG, TG = np.meshgrid(z_norm, t_norm, indexing="ij")
        r_up = np.empty((K, Nz, Nt), dtype=np.float64)
        for k in range(K):
            r_up[k] = guide_arr[k] + map_coordinates(u_coarse[k], np.stack([ZG, TG], axis=0), order=1, mode="nearest")
        r_up = np.clip(r_up, 0.0, float(Nr_raw - 1))

        # Stage 1b: Full-resolution overlapping 3D z-slabs with residual smoothness
        base_cost = base_cost_f32.astype(np.float64)
        r_disc = np.empty((K, Nz, Nt), dtype=np.float64)
        B = int(narrow_band)
        Nb1 = 2 * B + 1
        offsets1 = np.arange(Nb1, dtype=np.int32)[None, None, None, :]
        t_idx_4d = np.arange(Nt, dtype=np.int32)[None, None, :, None]

        sz = max(1, min(int(slab_z), Nz))
        if sz > 1:
            while sz > 2 and K * sz * Nt * Nb1 > 75_000:
                sz -= 1
        step_z = max(1, sz - 1) if sz > 1 else 1
        dz_slab = max(1, int(delta_z)) if sz > 1 else 0
        slab_starts = list(range(0, max(1, Nz - 1), step_z)) if Nz > 1 else [0]
        if Nz > 1 and slab_starts[-1] + sz < Nz:
            slab_starts.append(Nz - sz)

        for s_idx, zs in enumerate(slab_starts):
            ze = min(Nz, zs + sz)
            zlen = ze - zs
            anc_center = np.rint(r_up[:, zs:ze, :]).astype(np.int32)
            if couple_inter_sheet and K > 1:
                anc_center = np.rint(
                    project_separated_sheets(anc_center.astype(np.float64), d_min=d_min_arr)
                ).astype(np.int32)
            anc_start = anc_center - B
            r_idx = anc_start[:, :, :, None] + offsets1
            valid_1b = (r_idx >= 0) & (r_idx < Nr_raw)
            z_local = np.arange(zs, ze, dtype=np.int32)[None, :, None, None]
            sub_cost = np.where(valid_1b, base_cost[z_local, t_idx_4d, np.clip(r_idx, 0, Nr_raw - 1)], 1.0)
            sub_cost = sub_cost + 0.04 * np.abs(r_idx.astype(np.float64) - r_up[:, zs:ze, :, None])

            if s_idx > 0:
                prev_slice = r_disc[:, zs, :]
                sub_cost[:, 0, :, :] += float(seed_weight) * np.abs(
                    r_idx[:, 0, :, :].astype(np.float64) - prev_slice[:, :, None]
                )
            for tc, sr_arr in all_seeds_raw.items():
                sub_cost[:, :, tc, :] += float(seed_weight) * np.abs(
                    r_idx[:, :, tc, :].astype(np.float64) - sr_arr[:, zs:ze, None]
                )
            if soft_anchors_kzt is not None and float(soft_anchor_weight) > 0.0:
                sa_s = soft_anchors_kzt[:, zs:ze, :]
                fin_s = np.isfinite(sa_s)
                if np.any(fin_s):
                    sub_cost[fin_s] += float(soft_anchor_weight) * np.abs(
                        r_idx[fin_s].astype(np.float64) - sa_s[fin_s, None]
                    )
            if z_pin_raw and float(z_pin_weight) > 0.0:
                for zi, z_arr in z_pin_raw.items():
                    if zs <= zi < ze:
                        j_loc = zi - zs
                        wm = z_pin_wmap.get(zi)
                        w_col = (
                            float(z_pin_weight) * wm[:, :, None]
                            if wm is not None
                            else float(z_pin_weight)
                        )
                        sub_cost[:, j_loc, :, :] += w_col * np.abs(
                            r_idx[:, j_loc, :, :].astype(np.float64) - z_arr[:, :, None]
                        )

            dg_s = np.abs(r_idx.astype(np.float64) - guide_arr[:, zs:ze, :, None])
            if float(guide_anchor_weight) > 0.0:
                sub_cost += float(guide_anchor_weight) * dg_s
            if float(guide_quad_weight) > 0.0:
                sub_cost += float(guide_quad_weight) * (dg_s * dg_s)

            if couple_inter_sheet and K > 1:
                sol_slab = _solve_mincut_graph(
                    sub_cost,
                    d_min=d_min_arr,
                    d_max=d_max_arr,
                    delta_t=delta_theta,
                    lam_t=lam_theta,
                    delta_z=dz_slab,
                    lam_z=lam_z,
                    anchor_kst=anc_start,
                    smooth_ref_kst=g_int[:, zs:ze, :],
                    backend=backend,
                )
            else:
                sol_slab = np.empty((K, zlen, Nt), dtype=np.int32)
                for k in range(K):
                    sol_slab[k] = _solve_mincut_graph(
                        sub_cost[k : k + 1],
                        d_min=1,
                        d_max=None,
                        delta_t=delta_theta,
                        lam_t=lam_theta,
                        delta_z=dz_slab,
                        lam_z=lam_z,
                        anchor_kst=anc_start[k : k + 1],
                        smooth_ref_kst=g_int[k : k + 1, zs:ze, :],
                        backend=backend,
                    )[0]
            r_disc[:, zs:ze, :] = np.clip(sol_slab.astype(np.float64), 0.0, float(Nr_raw - 1))

        r_final = refine_subvoxel_coupled(
            energy_ztr=energy_raw,
            r_init_kzt=r_disc,
            d_min=d_min_arr.astype(np.float64),
            d_max=d_max_arr.astype(np.float64) if d_max_arr is not None else None,
            n_iters=refine_iters,
            lam_t=lam_theta,
            lam_z=lam_z,
            lam_coh=lam_coh,
            seed_r_kz=seed_r_raw,
            seed_t=seed_t,
            seed_weight=min(seed_weight, 2.0),
            extra_seeds=extra_raw if extra_raw else None,
            z_pin_slices=z_pin_raw if z_pin_raw else None,
            z_pin_weight=min(float(z_pin_weight), 4.0) if z_pin_raw else 0.0,
            z_pin_weights_map=z_pin_wmap if z_pin_wmap else None,
            couple_inter_sheet=couple_inter_sheet,
        )
        if couple_inter_sheet and K > 1:
            gaps = np.diff(r_final, axis=0)
            viol = gaps < d_min_arr[:, None, None] - 1e-4
            if np.any(viol):
                min_gap = float(np.min(gaps - d_min_arr[:, None, None]))
                raise AssertionError(f"Separation invariant violated: worst margin={min_gap:.4f} vx")
        return r_final

    # Optional detrending by macroscopic CT structure-tensor scroll curvature
    shift_zt: Optional[np.ndarray] = None
    u_min = 0
    if trend_zt is not None:
        trend_arr = np.asarray(trend_zt, dtype=np.float64)
        if trend_arr.shape != (Nz, Nt):
            raise ValueError(f"trend_zt shape {trend_arr.shape} != {(Nz, Nt)}")
        shift_zt = np.rint(trend_arr).astype(np.int32)
        seed_u = seed_r_raw - shift_zt[None, :, seed_t]
        u_vals_min = float(seed_u.min())
        u_vals_max = float(seed_u.max())
        extra_u: Dict[int, np.ndarray] = {}
        for tc, arr in extra_raw.items():
            eu = arr - shift_zt[None, :, tc]
            u_vals_min = min(u_vals_min, float(eu.min()))
            u_vals_max = max(u_vals_max, float(eu.max()))
            extra_u[tc] = eu
        z_pin_u: Dict[int, np.ndarray] = {}
        for zi, arr in z_pin_raw.items():
            zu = arr - shift_zt[None, zi, :]
            u_vals_min = min(u_vals_min, float(zu.min()))
            u_vals_max = max(u_vals_max, float(zu.max()))
            z_pin_u[zi] = zu
        u_lo = max(-int(shift_zt.max()), int(np.floor(u_vals_min)) - int(detrend_pad))
        u_hi = min(Nr_raw - 1 - int(shift_zt.min()), int(np.ceil(u_vals_max)) + int(detrend_pad))
        if u_hi <= u_lo + max(2, int(np.sum(d_min_arr))):
            u_lo = -int(shift_zt.max())
            u_hi = (Nr_raw - 1) - int(shift_zt.min())
        energy, u_min = detrend_volume(energy_raw, shift_zt, u_min=u_lo, u_max=u_hi, fill_value=-1.0)
        seed_r = seed_u - float(u_min)
        extra_work: Dict[int, np.ndarray] = {tc: eu - float(u_min) for tc, eu in extra_u.items()}
        z_pin_work: Dict[int, np.ndarray] = {zi: zu - float(u_min) for zi, zu in z_pin_u.items()}
        if soft_anchors_kzt is not None:
            soft_anchors_work = soft_anchors_kzt - shift_zt[None, :, :] - float(u_min)
        elif trend_anchor_weight > 0.0:
            # 100% blind CT-only TLS-trend adherence prior anchored solely at seed column(s)
            seed_map = {int(seed_t): seed_r}
            seed_map.update(extra_work)
            seed_items = sorted(seed_map.items(), key=lambda kv: kv[0])
            if len(seed_items) == 1:
                soft_anchors_work = np.repeat(seed_items[0][1][:, :, None], Nt, axis=2)
            else:
                t_cols = np.array([tc for tc, _ in seed_items], dtype=np.float64)
                u_vals = np.stack([arr for _, arr in seed_items], axis=2)  # (K, Nz, S)
                t_grid = np.arange(Nt, dtype=np.float64)
                soft_anchors_work = np.empty((K, Nz, Nt), dtype=np.float64)
                for k_i in range(K):
                    for z_i in range(Nz):
                        soft_anchors_work[k_i, z_i] = np.interp(t_grid, t_cols, u_vals[k_i, z_i])
            soft_anchor_weight = float(trend_anchor_weight)
        else:
            soft_anchors_work = None
    else:
        energy = energy_raw
        seed_r = seed_r_raw
        extra_work = extra_raw
        z_pin_work = z_pin_raw
        soft_anchors_work = soft_anchors_kzt

    _, _, Nr = energy.shape
    base_cost = (-energy).astype(np.float64)

    # Combine all seed columns for convenient pinning
    all_seeds: Dict[int, np.ndarray] = {int(seed_t): seed_r}
    all_seeds.update(extra_work)

    # Stage 1a: Guaranteed TRUE 3D joint coarse s-t min-cut
    cz = max(1, min(coarse_z_step, Nz))
    ct = max(1, min(coarse_t_step, Nt))
    cr = 1

    def _grid_indices(length: int, step: int) -> np.ndarray:
        idx = np.arange(0, length, step)
        if length > 1 and idx[-1] != length - 1:
            idx = np.append(idx, length - 1)
        return idx

    z_idx_c = _grid_indices(Nz, cz)
    t_idx_c = _grid_indices(Nt, ct)
    nrc = (Nr + cr - 1) // cr
    # Automatically pick radial coarsening cr (then ct, cz) so the full 3D graph fits budget
    while K * z_idx_c.size * t_idx_c.size * nrc > max_coarse_nodes:
        if cr < 2 and Nr >= 24:
            cr = 2
        elif ct < 8 and Nt > 16:
            ct = min(8, ct * 2)
        elif cz < 8 and Nz > 16:
            cz = min(8, cz * 2)
        elif cr < 4 and Nr >= 48 and (int(np.min(d_min_arr)) if d_min_arr.size else 1) // (cr * 2) >= 1:
            cr *= 2
        else:
            break
        z_idx_c = _grid_indices(Nz, cz)
        t_idx_c = _grid_indices(Nt, ct)
        nrc = (Nr + cr - 1) // cr

    # Block-average base_cost over each coarse (cz, ct) cell (avoid aliasing thin sheets)
    nzc, ntc = z_idx_c.size, t_idx_c.size
    c_coarse_fullr = np.empty((nzc, ntc, Nr), dtype=np.float64)
    z_bounds = np.clip(np.rint(0.5 * (np.r_[z_idx_c[0], z_idx_c[:-1]] + z_idx_c)).astype(int), 0, Nz - 1)
    z_ends = np.r_[z_bounds[1:], Nz]
    t_bounds = np.clip(np.rint(0.5 * (np.r_[t_idx_c[0], t_idx_c[:-1]] + t_idx_c)).astype(int), 0, Nt - 1)
    t_ends = np.r_[t_bounds[1:], Nt]
    for j in range(nzc):
        zs, ze = int(z_bounds[j]), max(int(z_bounds[j]) + 1, int(z_ends[j]))
        for i in range(ntc):
            ts, te = int(t_bounds[i]), max(int(t_bounds[i]) + 1, int(t_ends[i]))
            c_coarse_fullr[j, i] = base_cost[zs:ze, ts:te].mean(axis=(0, 1))

    # Min-pool radially when cr > 1 so thin bright papyrus ridges survive coarsening
    c_coarse = _min_pool_radial(c_coarse_fullr, cr)
    nrc = c_coarse.shape[2]
    cost_kstr_c = np.repeat(c_coarse[None, ...], K, axis=0)

    rs_c = np.arange(nrc, dtype=np.float64)[None, :]
    r_offset_c = 0.5 * float(cr - 1)
    for tc, sr_arr in all_seeds.items():
        ti_c = int(np.argmin(np.abs(t_idx_c - tc)))
        for j, z_real in enumerate(z_idx_c):
            sr_c = (sr_arr[:, z_real, None] - r_offset_c) / float(cr)
            cost_kstr_c[:, j, ti_c, :] += (float(seed_weight) * float(cr)) * np.abs(rs_c - sr_c)

    if soft_anchors_work is not None and soft_anchor_weight > 0:
        for j, z_real in enumerate(z_idx_c):
            for i, t_real in enumerate(t_idx_c):
                for k in range(K):
                    av = soft_anchors_work[k, z_real, t_real]
                    if np.isfinite(av):
                        av_c = (av - r_offset_c) / float(cr)
                        cost_kstr_c[k, j, i, :] += (float(soft_anchor_weight) * float(cr)) * np.abs(rs_c[0] - av_c)

    if z_pin_work and float(z_pin_weight) > 0.0:
        for zi, z_arr in z_pin_work.items():
            j_c = int(np.argmin(np.abs(z_idx_c - zi)))
            wm = z_pin_wmap.get(zi)
            for i, t_real in enumerate(t_idx_c):
                sr_c = (z_arr[:, t_real, None] - r_offset_c) / float(cr)
                if wm is not None:
                    w_col = (float(z_pin_weight) * float(cr)) * wm[:, t_real, None]
                else:
                    w_col = float(z_pin_weight) * float(cr)
                cost_kstr_c[:, j_c, i, :] += w_col * np.abs(rs_c - sr_c)

    # Scale smoothness weights for both (ct, cz) stride and radial block factor cr
    lam_t_c = (float(lam_theta) / float(ct)) * float(cr)
    lam_z_c = (float(lam_z) / float(cz)) * float(cr)
    if shift_zt is not None:
        coarse_dt = max(1, int(np.ceil(max(2, ct) / float(cr))))
        coarse_dz = max(1, int(np.ceil(max(2, cz) / float(cr))))
    else:
        coarse_dt = max(1, int(np.ceil(min(delta_theta, 1.5) * ct / float(cr))))
        coarse_dz = max(1, int(np.ceil(min(delta_z, 1.5) * cz / float(cr))))

    d_min_c = np.maximum(1, np.floor(d_min_arr.astype(np.float64) / float(cr)).astype(np.int32))
    d_max_c = (
        np.maximum(d_min_c, np.ceil(d_max_arr.astype(np.float64) / float(cr)).astype(np.int32))
        if d_max_arr is not None
        else None
    )

    if couple_inter_sheet and K > 1:
        r_coarse_idx = _solve_mincut_graph(
            cost_kstr_c,
            d_min=d_min_c,
            d_max=d_max_c,
            delta_t=coarse_dt,
            lam_t=lam_t_c,
            delta_z=coarse_dz,
            lam_z=lam_z_c,
            backend=backend,
        )
    else:
        r_coarse_idx = np.empty((K, nzc, ntc), dtype=np.int32)
        for k in range(K):
            r_coarse_idx[k] = _solve_mincut_graph(
                cost_kstr_c[k : k + 1],
                d_min=1,
                d_max=None,
                delta_t=coarse_dt,
                lam_t=lam_t_c,
                delta_z=coarse_dz,
                lam_z=lam_z_c,
                backend=backend,
            )[0]

    r_coarse = r_coarse_idx.astype(np.float64) * float(cr) + r_offset_c

    # Upsample coarse surface to full (K, Nz, Nt)
    r_up = np.empty((K, Nz, Nt), dtype=np.float64)
    z_norm = np.interp(np.arange(Nz), z_idx_c, np.arange(nzc))
    t_norm = np.interp(np.arange(Nt), t_idx_c, np.arange(ntc))
    ZG, TG = np.meshgrid(z_norm, t_norm, indexing="ij")
    for k in range(K):
        r_up[k] = map_coordinates(r_coarse[k], np.stack([ZG, TG], axis=0), order=1, mode="nearest")

    # Stage 1b: Full-resolution overlapping 3D z-slab narrow-band min-cut
    r_disc = np.empty((K, Nz, Nt), dtype=np.float64)
    B = int(narrow_band)
    Nb = 2 * B + 1
    offsets = np.arange(Nb, dtype=np.int32)[None, None, None, :]
    t_idx_4d = np.arange(Nt, dtype=np.int32)[None, None, :, None]

    sz = max(1, min(int(slab_z), Nz))
    if sz > 1:
        while sz > 2 and K * sz * Nt * Nb > 75_000:
            sz -= 1
    step_z = max(1, sz - 1) if sz > 1 else 1
    dz_slab = max(1, int(delta_z)) if sz > 1 else 0

    slab_starts = list(range(0, max(1, Nz - 1), step_z)) if Nz > 1 else [0]
    if Nz > 1 and slab_starts[-1] + sz < Nz:
        slab_starts.append(Nz - sz)

    for s_idx, zs in enumerate(slab_starts):
        ze = min(Nz, zs + sz)
        zlen = ze - zs
        anc_center = np.rint(r_up[:, zs:ze, :]).astype(np.int32)
        if couple_inter_sheet and K > 1:
            # Ensure anchor centers respect separation so narrow band always has a feasible cut
            anc_center = np.rint(project_separated_sheets(anc_center.astype(np.float64), d_min=d_min_arr)).astype(np.int32)
        anc_start = np.clip(anc_center - B, 0, max(0, Nr - Nb))
        r_idx = np.clip(anc_start[:, :, :, None] + offsets, 0, Nr - 1)  # (K, zlen, Nt, Nb)
        z_local = np.arange(zs, ze, dtype=np.int32)[None, :, None, None]
        sub_cost = base_cost[z_local, t_idx_4d, r_idx]  # (K, zlen, Nt, Nb)

        # Weakly tie to the coarse 3D surface for global z-coherence
        sub_cost = sub_cost + 0.04 * np.abs(r_idx.astype(np.float64) - r_up[:, zs:ze, :, None])

        # Pin overlap slice 0 to previously solved slab for seam-free axial stitching
        if s_idx > 0:
            prev_slice = r_disc[:, zs, :]  # (K, Nt)
            sub_cost[:, 0, :, :] += float(seed_weight) * np.abs(r_idx[:, 0, :, :].astype(np.float64) - prev_slice[:, :, None])

        # Pin all seed columns (including extra_seeds for two-sided bridging)
        for tc, sr_arr in all_seeds.items():
            sub_cost[:, :, tc, :] += float(seed_weight) * np.abs(
                r_idx[:, :, tc, :].astype(np.float64) - sr_arr[:, zs:ze, None]
            )

        if soft_anchors_work is not None and soft_anchor_weight > 0:
            for j in range(zlen):
                zi_abs = zs + j
                for k in range(K):
                    av = soft_anchors_work[k, zi_abs, :]
                    fin = np.isfinite(av)
                    if np.any(fin):
                        sub_cost[k, j, fin, :] += float(soft_anchor_weight) * np.abs(
                            r_idx[k, j, fin, :].astype(np.float64) - av[fin, None]
                        )

        if z_pin_work and float(z_pin_weight) > 0.0:
            for zi, z_arr in z_pin_work.items():
                if zs <= zi < ze:
                    j_loc = zi - zs
                    wm = z_pin_wmap.get(zi)
                    if wm is not None:
                        sub_cost[:, j_loc, :, :] += (float(z_pin_weight) * wm[:, :, None]) * np.abs(
                            r_idx[:, j_loc, :, :].astype(np.float64) - z_arr[:, :, None]
                        )
                    else:
                        sub_cost[:, j_loc, :, :] += float(z_pin_weight) * np.abs(
                            r_idx[:, j_loc, :, :].astype(np.float64) - z_arr[:, :, None]
                        )

        if couple_inter_sheet and K > 1:
            sol_slab = _solve_mincut_graph(
                sub_cost,
                d_min=d_min_arr,
                d_max=d_max_arr,
                delta_t=delta_theta,
                lam_t=lam_theta,
                delta_z=dz_slab,
                lam_z=lam_z,
                anchor_kst=anc_start,
                backend=backend,
            )
        else:
            sol_slab = np.empty((K, zlen, Nt), dtype=np.int32)
            for k in range(K):
                sol_slab[k] = _solve_mincut_graph(
                    sub_cost[k : k + 1],
                    d_min=1,
                    d_max=None,
                    delta_t=delta_theta,
                    lam_t=lam_theta,
                    delta_z=dz_slab,
                    lam_z=lam_z,
                    anchor_kst=anc_start[k : k + 1],
                    backend=backend,
                )[0]
        r_disc[:, zs:ze, :] = sol_slab.astype(np.float64)

    # Stage 2: Continuous sub-voxel coupled refinement with exact PAVA projection
    r_work = refine_subvoxel_coupled(
        energy_ztr=energy,
        r_init_kzt=r_disc,
        d_min=d_min_arr.astype(np.float64),
        d_max=d_max_arr.astype(np.float64) if d_max_arr is not None else None,
        n_iters=refine_iters,
        lam_t=lam_theta,
        lam_z=lam_z,
        lam_coh=lam_coh,
        seed_r_kz=seed_r,
        seed_t=seed_t,
        seed_weight=min(seed_weight, 2.0),
        extra_seeds=extra_work if extra_work else None,
        z_pin_slices=z_pin_work if z_pin_work else None,
        z_pin_weight=min(float(z_pin_weight), 4.0) if z_pin_work else 0.0,
        z_pin_weights_map=z_pin_wmap if z_pin_wmap else None,
        couple_inter_sheet=couple_inter_sheet,
    )

    if shift_zt is not None:
        r_final = np.clip(r_work + float(u_min) + shift_zt[None, :, :], 0.0, float(Nr_raw - 1))
        if couple_inter_sheet and K > 1:
            # Exact box+separation projection: clip shifted coords u_k = r_k - sum_{j<k} d_min[j]
            shifts_1d = np.concatenate([[0.0], np.cumsum(d_min_arr.astype(np.float64))])
            u_max = float(Nr_raw - 1) - float(shifts_1d[-1])
            if u_max >= 0.0:
                proj = project_separated_sheets(r_final, d_min=d_min_arr)
                u = np.clip(proj - shifts_1d[:, None, None], 0.0, u_max)
                r_final = u + shifts_1d[:, None, None]
    else:
        r_final = r_work

    if couple_inter_sheet and K > 1:
        gaps = np.diff(r_final, axis=0)
        viol = gaps < d_min_arr[:, None, None] - 1e-4
        if np.any(viol):
            min_gap = float(np.min(gaps - d_min_arr[:, None, None]))
            raise AssertionError(f"Separation invariant violated: worst margin={min_gap:.4f} vx")
    return r_final


# ---------------------------------------------------------------------------
# Tear / void validity mask & constant-memory axial-tiled streaming solver
# ---------------------------------------------------------------------------

def _get_current_ws_mb() -> float:
    """Return current process working set (MiB) on Windows (or ru_maxrss on POSIX)."""
    try:
        import ctypes
        import ctypes.wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(pmc)
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(_PMC),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0


def compute_sheet_validity_mask(
    ct_cyl: np.ndarray,
    r_sol_kzt: np.ndarray,
    surf_cyl: Optional[np.ndarray] = None,
    energy_ztr: Optional[np.ndarray] = None,
    band_half_width: int = 2,
    air_ct_threshold: Optional[float] = None,
    min_energy: float = 0.08,
    min_tear_area_px: int = 48,
    morph_close_radius: int = 2,
) -> np.ndarray:
    """Detect sustained empty air/tear gaps along solved sheets (K, Nz, Nt).

    Returns boolean mask of shape `(K, Nz, Nt)` where `True` = valid papyrus and
    `False` = physical air tear or sheet termination suitable for `tifxyz` `mask.tif`.
    Tiny isolated pores smaller than `min_tear_area_px` are preserved as valid.
    """
    from scipy.ndimage import binary_closing, label

    ct = np.asarray(ct_cyl, dtype=np.float32)
    r_sol = np.asarray(r_sol_kzt, dtype=np.float64)
    if r_sol.ndim != 3:
        raise ValueError(f"Expected r_sol_kzt shape (K, Nz, Nt), got {r_sol.shape}")
    K, Nz, Nt = r_sol.shape
    _, _, Nr = ct.shape
    hw = int(max(0, band_half_width))

    if energy_ztr is not None:
        e_vol = np.asarray(energy_ztr, dtype=np.float32)
    elif surf_cyl is not None:
        sv = np.asarray(surf_cyl, dtype=np.float32)
        e_vol = np.clip(sv / 255.0, 0.0, 1.0) if float(sv.max()) > 1.5 else np.clip(sv, 0.0, 1.0)
    else:
        e_vol = None

    if air_ct_threshold is None:
        p01, p50 = (float(v) for v in np.percentile(ct, [1.0, 50.0]))
        if p50 > 1e-6 and p01 < 0.25 * p50:
            ct_thresh = p01 + 0.12 * (p50 - p01)
        else:
            # High-contrast papyrus-only crop with no air background
            ct_thresh = p01 - 1.0
    else:
        ct_thresh = float(air_ct_threshold)

    z_idx = np.arange(Nz, dtype=np.int32)[:, None]
    t_idx = np.arange(Nt, dtype=np.int32)[None, :]
    offsets = np.arange(-hw, hw + 1, dtype=np.int32)
    struct = None
    if morph_close_radius > 0:
        r_m = int(morph_close_radius)
        yy, xx = np.ogrid[-r_m : r_m + 1, -r_m : r_m + 1]
        struct = (xx * xx + yy * yy) <= (r_m * r_m)

    valid_out = np.ones((K, Nz, Nt), dtype=bool)
    for k in range(K):
        r_c = np.rint(r_sol[k]).astype(np.int32)
        local_ct = np.full((Nz, Nt), -np.inf, dtype=np.float32)
        local_e = np.zeros((Nz, Nt), dtype=np.float32) if e_vol is not None else None
        for off in offsets:
            rr = np.clip(r_c + int(off), 0, Nr - 1)
            local_ct = np.maximum(local_ct, ct[z_idx, t_idx, rr])
            if e_vol is not None:
                local_e = np.maximum(local_e, e_vol[z_idx, t_idx, rr])

        tear = local_ct <= ct_thresh
        if local_e is not None:
            tear &= local_e < float(min_energy)

        if not np.any(tear):
            continue
        if struct is not None:
            tear = binary_closing(tear, structure=struct)

        if int(min_tear_area_px) > 1:
            labeled, n_cc = label(tear)
            if n_cc > 0:
                sizes = np.bincount(labeled.ravel())
                keep_cc = sizes >= int(min_tear_area_px)
                keep_cc[0] = False
                tear = keep_cc[labeled]

        # Guard: avoid wiping out >95% of a sheet unless the whole sheet is empty air
        if np.any(tear):
            frac_tear = float(np.mean(tear))
            all_air = float(np.max(local_ct)) <= ct_thresh and (local_e is None or float(np.max(local_e)) < float(min_energy))
            if frac_tear <= 0.95 or all_air:
                valid_out[k] = ~tear

    return valid_out


def solve_tiled_z_3d(
    ct_source,
    surf_source,
    frame,
    K: int,
    d_min: int | Sequence[int] | np.ndarray,
    d_max: Optional[int | Sequence[int] | np.ndarray] = None,
    *,
    tile_z: int = 128,
    overlap_z: int = 16,
    seed_r_kz: Optional[np.ndarray] = None,
    seed_t: int = 0,
    extra_seeds: Optional[Dict[int, np.ndarray]] = None,
    w_surf: float = 1.0,
    w_ct: float = 0.35,
    align_ct_lag: bool = True,
    delta_theta: int = 1,
    delta_z: int = 1,
    lam_theta: float = 0.18,
    lam_z: float = 0.25,
    lam_coh: float = 0.35,
    refine_iters: int = 80,
    trend_anchor_weight: float = 0.0,
    z_pin_weight: float = 15.0,
    shear_gate: bool = False,
    shear_gate_lo: float = 35.0,
    shear_gate_hi: float = 60.0,
    confidence_seam_pins: bool = True,
    use_curvilinear_guide: bool = True,
    radial_pool_sigma: float = 24.0,
    guide_band: int = 18,
    guide_anchor_weight: float = 0.01,
    guide_quad_weight: float = 0.0025,
    backend: str = "auto",
    collect_gc: bool = True,
    resample_pad: int = 8,
    out_valid_mask_kzt: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, dict]:
    """Constant-memory axial-tiled streaming solver over arbitrarily tall Z stacks.

    Streams one overlapping `(tile_z, Nt, Nr)` chunk at a time from `ct_source` /
    `surf_source` (which may be `S3ZarrVolume` objects, 3D `(Nz, Nt, Nr)` ndarrays,
    or a callable `ct_source(sub_frame) -> (ct_cyl, surf_cyl)`), pins each tile's
    starting overlap slice to the previously solved tile, cross-fades across the
    overlap window, and projects onto hard non-crossing bounds across seams.

    Returns `(r_full_kzt, stats_dict)`.
    """
    import gc
    import time

    from sheetlock.cylindrical import CylindricalFrame
    from sheetlock.energy import (
        build_sheet_energy,
        estimate_macro_trend,
        estimate_radial_shear,
        estimate_slope_field_3d,
        integrate_wrap_characteristics,
    )

    t_start = time.perf_counter()
    Nz, Nt, Nr = frame.shape
    d_min_arr, d_max_arr = _normalize_pair_bounds_int(K, d_min, d_max)
    tile_z_i = max(2, int(tile_z))
    ov_i = max(2, min(int(overlap_z), tile_z_i // 2))

    # Build tile ranges [zs, ze)
    tiles: list[Tuple[int, int]] = []
    if Nz <= tile_z_i:
        tiles.append((0, Nz))
    else:
        stride = max(1, tile_z_i - ov_i)
        zs = 0
        while True:
            ze = zs + tile_z_i
            if ze >= Nz:
                zs = max(0, Nz - tile_z_i)
                if not tiles or tiles[-1] != (zs, Nz):
                    tiles.append((zs, Nz))
                break
            tiles.append((zs, ze))
            zs += stride

    ct_is_arr = isinstance(ct_source, np.ndarray)
    surf_is_arr = isinstance(surf_source, np.ndarray)

    def _load_tile(sub_frame: CylindricalFrame, zs: int, ze: int):
        if callable(ct_source):
            return ct_source(sub_frame)
        if ct_is_arr:
            c_t = ct_source[zs:ze]
            s_t = surf_source[zs:ze] if surf_is_arr else None
            return c_t, s_t
        bz0, bz1, by0, by1, bx0, bx1 = sub_frame.bounding_box_zyx(pad=int(resample_pad))
        ct_box = ct_source.read_box(bz0, bz1, by0, by1, bx0, bx1)
        c_t = sub_frame.resample_volume(ct_box, (bz0, by0, bx0), order=1)
        del ct_box
        s_t = None
        if surf_source is not None:
            s_box = surf_source.read_box(bz0, bz1, by0, by1, bx0, bx1)
            s_t = sub_frame.resample_volume(s_box, (bz0, by0, bx0), order=1)
            del s_box
        return c_t, s_t

    r_full = np.empty((K, Nz, Nt), dtype=np.float64)
    seam_max_list: list[float] = []
    seam_med_list: list[float] = []
    tile_ws_list: list[float] = []
    tile_io_s = 0.0
    tile_solve_s = 0.0
    tile_lags: list[float] = []
    tile_shears: list[float] = []
    tile_eff_tws: list[float] = []
    prev_ze = 0

    for t_idx, (zs, ze) in enumerate(tiles):
        sub_frame = CylindricalFrame(
            frame.center_xy_fn,
            frame.z_coords[zs:ze],
            frame.theta_coords,
            frame.r_coords,
        )
        t_io0 = time.perf_counter()
        ct_cyl, surf_cyl = _load_tile(sub_frame, zs, ze)
        tile_io_s += time.perf_counter() - t_io0

        t_sv0 = time.perf_counter()
        energy, tile_lag = build_sheet_energy(
            ct_cyl,
            surf_cyl,
            w_surf=w_surf,
            w_ct=w_ct,
            align_ct_lag=align_ct_lag,
            return_lag=True,
        )
        if surf_cyl is not None and align_ct_lag and float(w_ct) > 0.0:
            tile_lags.append(round(float(tile_lag), 3))
        shear_p95 = estimate_radial_shear(ct_cyl)
        if shear_gate and float(shear_gate_hi) > float(shear_gate_lo):
            s_frac = float(np.clip((shear_p95 - float(shear_gate_lo)) / (float(shear_gate_hi) - float(shear_gate_lo)), 0.0, 1.0))
        else:
            s_frac = 0.0
        eff_tw = float(trend_anchor_weight) * (1.0 - s_frac)
        eff_lam_t = float(lam_theta) * (1.0 - s_frac) + min(float(lam_theta), 0.05) * s_frac
        eff_lam_z = float(lam_z) * (1.0 - s_frac) + min(float(lam_z), 0.12) * s_frac
        eff_dt = max(int(delta_theta), 2) if s_frac > 0.25 else int(delta_theta)
        eff_dz = max(int(delta_z), 2) if s_frac > 0.25 else int(delta_z)
        eff_pad = 48 if (shear_gate and s_frac > 0.25) else 12
        tile_shears.append(round(shear_p95, 2))
        tile_eff_tws.append(round(eff_tw, 4))

        s_tile = seed_r_kz[:, zs:ze] if seed_r_kz is not None else None
        ex_tile = {tc: arr[:, zs:ze] for tc, arr in extra_seeds.items()} if extra_seeds else None

        trend_zt = None
        slope_3d = None
        guide_kzt = None
        s_tile_pin = s_tile
        if use_curvilinear_guide:
            if s_tile is None:
                if t_idx > 0:
                    # Anchor curvilinear guide & wrap identity at previous tile's solved boundary
                    # WITHOUT hard-pinning seed_t flat across future tilted z-slices.
                    s_tile_use = np.repeat(r_full[:, zs : zs + 1, seed_t], ze - zs, axis=1)
                else:
                    s_dmin = int(np.min(d_min_arr)) if d_min_arr.size else 1
                    s_dmax = int(np.max(d_max_arr)) if d_max_arr is not None and d_max_arr.size else None
                    s_tile_use = auto_seed_sheets(energy, K=K, d_min=s_dmin, d_max=s_dmax, seed_t=seed_t)
                    s_tile_pin = s_tile_use
            else:
                s_tile_use = s_tile
            slope_3d = estimate_slope_field_3d(ct_cyl, energy_ztr=energy, radial_pool_sigma=radial_pool_sigma)
            guide_kzt = integrate_wrap_characteristics(
                slope_3d,
                s_tile_use,
                d_min=d_min_arr,
                d_max=d_max_arr,
                seed_t=seed_t,
                extra_seeds=ex_tile,
            )
            eff_lam_t = float(lam_theta)
            eff_lam_z = float(lam_z)
            eff_dt = int(delta_theta)
            eff_dz = int(delta_z)
            eff_tw_use = 0.0
        else:
            # Always compute trend_zt when detrending helps (even when eff_tw decays to 0 on pinches)
            trend_zt = estimate_macro_trend(ct_cyl) if (float(trend_anchor_weight) > 0.0 or s_frac > 0.0) else None
            eff_tw_use = eff_tw

        z_pins: Optional[Dict[int, np.ndarray]] = None
        z_pin_wmap: Optional[Dict[int, np.ndarray]] = None
        if t_idx > 0:
            ov_actual = prev_ze - zs
            pin_locs = [0]
            if ov_actual >= 4:
                pin_locs.append(ov_actual // 2)
            z_pins = {pl: r_full[:, zs + pl, :].copy() for pl in pin_locs}
            if confidence_seam_pins:
                z_pin_wmap = {}
                Nr_t = energy.shape[2]
                t_idx_1d = np.arange(Nt, dtype=np.int32)[None, :]
                for pl in pin_locs:
                    r_prev = z_pins[pl]
                    e_loc = np.zeros((K, Nt), dtype=np.float32)
                    for off in (-2, -1, 0, 1, 2):
                        rr = np.clip(np.rint(r_prev).astype(np.int32) + off, 0, Nr_t - 1)
                        e_loc = np.maximum(e_loc, energy[pl, t_idx_1d, rr])
                    z_pin_wmap[pl] = np.clip(e_loc / 0.30, 0.15, 1.0).astype(np.float64)

        r_tile = solve_multilayer_3d(
            energy,
            K=K,
            d_min=d_min_arr,
            d_max=d_max_arr,
            seed_r_kz=s_tile_pin,
            seed_t=seed_t,
            extra_seeds=ex_tile,
            delta_theta=eff_dt,
            delta_z=eff_dz,
            lam_theta=eff_lam_t,
            lam_z=eff_lam_z,
            lam_coh=lam_coh,
            refine_iters=refine_iters,
            trend_zt=trend_zt,
            trend_anchor_weight=eff_tw_use,
            detrend_pad=eff_pad,
            guide_kzt=guide_kzt,
            guide_band=guide_band,
            guide_anchor_weight=guide_anchor_weight,
            guide_quad_weight=guide_quad_weight,
            z_pin_slices=z_pins,
            z_pin_weight=z_pin_weight,
            z_pin_weights_map=z_pin_wmap,
            backend=backend,
        )
        tile_solve_s += time.perf_counter() - t_sv0

        if t_idx == 0:
            r_full[:, zs:ze, :] = r_tile
            if out_valid_mask_kzt is not None:
                out_valid_mask_kzt[:, zs:ze, :] = compute_sheet_validity_mask(
                    ct_cyl, r_tile, surf_cyl=surf_cyl, energy_ztr=energy
                )
        else:
            ov_actual = prev_ze - zs
            if ov_actual > 0:
                diff = np.abs(r_tile[:, :ov_actual, :] - r_full[:, zs:prev_ze, :])
                seam_max_list.append(float(np.max(diff)))
                seam_med_list.append(float(np.median(diff)))
                alpha = np.linspace(0.0, 1.0, ov_actual, dtype=np.float64)[None, :, None]
                blended = (1.0 - alpha) * r_full[:, zs:prev_ze, :] + alpha * r_tile[:, :ov_actual, :]
                if K > 1:
                    blended = project_separated_sheets(blended, d_min=d_min_arr)
                r_full[:, zs:prev_ze, :] = blended
            if ze > prev_ze:
                r_full[:, prev_ze:ze, :] = r_tile[:, ov_actual:, :]
            if out_valid_mask_kzt is not None:
                vm_tile = compute_sheet_validity_mask(
                    ct_cyl, r_tile, surf_cyl=surf_cyl, energy_ztr=energy
                )
                if ov_actual > 0:
                    out_valid_mask_kzt[:, zs:prev_ze, :] &= vm_tile[:, :ov_actual, :]
                if ze > prev_ze:
                    out_valid_mask_kzt[:, prev_ze:ze, :] = vm_tile[:, ov_actual:, :]

        prev_ze = ze
        ws_now = _get_current_ws_mb()
        if ws_now > 0.0:
            tile_ws_list.append(round(ws_now, 1))

        del ct_cyl, surf_cyl, energy, trend_zt, slope_3d, guide_kzt, r_tile
        if collect_gc:
            gc.collect()

    if K > 1:
        gaps = np.diff(r_full, axis=0)
        viol = gaps < d_min_arr[:, None, None] - 1e-4
        if np.any(viol):
            min_gap = float(np.min(gaps - d_min_arr[:, None, None]))
            raise AssertionError(f"Tiled separation invariant violated: worst margin={min_gap:.4f} vx")

    wall_s = time.perf_counter() - t_start
    stats = {
        "num_tiles": len(tiles),
        "tiles_z": [list(t) for t in tiles],
        "tile_z": tile_z_i,
        "overlap_z": ov_i,
        "io_s": round(tile_io_s, 2),
        "solve_s": round(tile_solve_s, 2),
        "wall_s": round(wall_s, 2),
        "slices_per_s": round(Nz / max(tile_solve_s, 1e-6), 1),
        "wall_slices_per_s": round(Nz / max(wall_s, 1e-6), 1),
        "max_seam_diff_vx": round(max(seam_max_list), 3) if seam_max_list else 0.0,
        "median_seam_diff_vx": round(float(np.median(seam_med_list)), 3) if seam_med_list else 0.0,
        "tile_ws_mb": tile_ws_list,
        "min_tile_ws_mb": round(min(tile_ws_list), 1) if tile_ws_list else None,
        "max_tile_ws_mb": round(max(tile_ws_list), 1) if tile_ws_list else None,
        "tile_ct_lags_vx": tile_lags,
        "tile_shear_p95_vx": tile_shears,
        "tile_eff_trend_w": tile_eff_tws,
        "confidence_seam_pins": bool(confidence_seam_pins),
        "curvilinear_guide": bool(use_curvilinear_guide),
    }
    return r_full, stats
