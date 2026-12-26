"""DSP sheet-spacing estimation and CT + surface-prediction energy builder."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates


def estimate_sheet_spacing(
    ct_cyl: np.ndarray,
    surf_cyl: Optional[np.ndarray] = None,
    r_min_lag: int = 5,
    r_max_lag: int = 35,
    dr: float = 1.0,
) -> Tuple[float, int, int]:
    """Estimate dominant inter-sheet radial spacing via windowed radial autocorrelation.

    Returns `(d_sheet_idx, d_min_idx, d_max_idx)` in radial grid index units.
    """
    sig = surf_cyl.astype(np.float64) if surf_cyl is not None else ct_cyl.astype(np.float64)
    # Remove per-ray mean to focus on periodic sheet oscillations
    sig = sig - sig.mean(axis=-1, keepdims=True)
    # Average normalized autocorrelation across (z, theta)
    Nr = sig.shape[-1]
    max_lag = min(r_max_lag, Nr // 2)
    min_lag = max(2, r_min_lag)
    if max_lag <= min_lag + 1:
        d = float(max(min_lag, 8))
        return d, max(2, int(round(0.6 * d))), max(3, int(round(1.5 * d)))

    n_fft = 1 << int(np.ceil(np.log2(2 * Nr)))
    spec = np.fft.rfft(sig, n=n_fft, axis=-1)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=-1)[..., : max_lag + 1]
    mean_ac = ac.mean(axis=(0, 1))
    denom = max(float(mean_ac[0]), 1e-12)
    mean_ac = mean_ac / denom

    search = mean_ac[min_lag : max_lag + 1]
    # Find strict interior local maxima to avoid grabbing the decaying central
    # autocorrelation lobe at the left boundary (e.g., PHerc0211 where lag=5 > lag=6..12
    # before rising to the true inter-sheet peak at lag=21).
    local_peaks: list[int] = []
    for lag in range(min_lag, max_lag):
        if mean_ac[lag] > mean_ac[lag - 1] and mean_ac[lag] >= mean_ac[lag + 1]:
            local_peaks.append(lag)

    if local_peaks:
        pos_peaks = [lag for lag in local_peaks if mean_ac[lag] > 0.0]
        cands = pos_peaks if pos_peaks else local_peaks
        max_val = max(float(mean_ac[lag]) for lag in cands)
        # Prefer the earliest prominent peak (>= 70% of max peak) so the
        # fundamental sheet spacing d is picked instead of the 2*d harmonic.
        if max_val > 0.0:
            prominent = [lag for lag in cands if float(mean_ac[lag]) >= 0.7 * max_val]
            peak_lag = prominent[0]
        else:
            peak_lag = max(cands, key=lambda lag: float(mean_ac[lag]))
    else:
        peak_lag = int(np.argmax(search)) + min_lag

    d_sheet = float(peak_lag)
    d_min = max(2, int(np.floor(0.55 * d_sheet)))
    d_max = max(d_min + 2, int(np.ceil(1.65 * d_sheet)))
    return d_sheet, d_min, d_max


def compute_ct_sheetness(
    ct_cyl: np.ndarray,
    sigma_z: float = 0.8,
    sigma_t: float = 1.2,
    sigma_r: float = 1.1,
) -> np.ndarray:
    """Compute radial ridge sheetness response from CT volume in (Nz, Nt, Nr).

    Enhances bright thin papyrus laminae oriented tangentially (high -d^2I/dr^2
    with low tangential-vs-radial gradient ratio), robust-normalized to [0, 1].
    """
    vol = ct_cyl.astype(np.float32, copy=False)
    # Tangential smoothing suppresses speckle while preserving radial layer peaks
    smooth = gaussian_filter(vol, sigma=(sigma_z, sigma_t, sigma_r), mode="nearest")
    # Negative second derivative along r peaks on bright sheets
    d1_r = np.gradient(smooth, axis=2)
    d2_r = np.gradient(d1_r, axis=2)
    ridge = np.maximum(-d2_r, 0.0)

    # Local tangential coherence: downweight steep non-sheet radial discontinuities
    d1_t = np.gradient(smooth, axis=1)
    coherence = (d1_r * d1_r + 1e-3) / (d1_r * d1_r + 4.0 * d1_t * d1_t + 1e-3)
    resp = ridge * coherence

    # Robust normalize to [0, 1] using positive response percentiles
    hi = float(np.percentile(resp, 99.0))
    if hi > 1e-6:
        resp = np.clip(resp / hi, 0.0, 1.0)
    else:
        resp = np.zeros_like(resp, dtype=np.float32)
    return resp.astype(np.float32)


def estimate_ct_surface_lag(
    ct_resp: np.ndarray,
    surf_norm: np.ndarray,
    max_lag: int = 4,
    min_surf_thresh: float = 0.25,
) -> float:
    """Blindly estimate sub-voxel radial lag between CT ridge response and surface prediction.

    Convention: returns `shift_r` maximizing Pearson correlation between
    `ct_resp[cols, r + shift_r]` and `surf_norm[cols, r]` on intact columns where
    `surf_norm.max(axis=2) >= min_surf_thresh` (zero GT used).
    If `ct_resp` peaks at `r0 + 1.25` while `surf_norm` peaks at `r0`,
    this returns `+1.25`, so `align_ct_to_surface(ct_resp, shift_r)` shifts CT onto `r0`.
    """
    ct = np.asarray(ct_resp, dtype=np.float32)
    sf = np.asarray(surf_norm, dtype=np.float32)
    if ct.shape != sf.shape or ct.ndim != 3:
        raise ValueError(f"Expected matching 3D arrays, got {ct.shape} vs {sf.shape}")
    max_lag_i = int(max(0, max_lag))
    Nr = ct.shape[2]
    if max_lag_i == 0 or Nr <= 2 * max_lag_i + 4:
        return 0.0

    col_mask = sf.max(axis=2) >= float(min_surf_thresh)
    if int(np.count_nonzero(col_mask)) < 32:
        return 0.0

    ct_cols = ct[col_mask].astype(np.float64, copy=False)  # (N, Nr)
    sf_cols = sf[col_mask].astype(np.float64, copy=False)

    r0 = max_lag_i
    r1 = Nr - max_lag_i
    s_ref = sf_cols[:, r0:r1].ravel()
    s_c = s_ref - float(s_ref.mean())
    s_norm = float(np.linalg.norm(s_c))
    if s_norm < 1e-12:
        return 0.0

    lags = list(range(-max_lag_i, max_lag_i + 1))
    corrs = np.empty(len(lags), dtype=np.float64)
    for idx, d in enumerate(lags):
        c_view = ct_cols[:, r0 + d : r1 + d].ravel()
        c_c = c_view - float(c_view.mean())
        c_norm = float(np.linalg.norm(c_c))
        corrs[idx] = float(np.dot(s_c, c_c) / (s_norm * c_norm)) if c_norm >= 1e-12 else 0.0

    best_i = int(np.argmax(corrs))
    zero_i = max_lag_i
    if corrs[best_i] < 0.05 or (corrs[best_i] - corrs[zero_i]) < 1e-4:
        return 0.0

    delta = 0.0
    if 0 < best_i < len(lags) - 1:
        c_l, c_0, c_r = float(corrs[best_i - 1]), float(corrs[best_i]), float(corrs[best_i + 1])
        denom = c_l - 2.0 * c_0 + c_r
        if denom < -1e-9:
            delta = float(np.clip(0.5 * (c_l - c_r) / denom, -0.5, 0.5))

    return float(np.clip(lags[best_i] + delta, -float(max_lag_i), float(max_lag_i)))


def align_ct_to_surface(
    ct_resp: np.ndarray,
    shift_r: float,
) -> np.ndarray:
    """Linearly shift radial ridge volume along axis 2 by `shift_r`: out[..., r] = ct[..., r + shift_r]."""
    arr = np.asarray(ct_resp, dtype=np.float32)
    if abs(float(shift_r)) < 1e-3:
        return arr
    Nr = arr.shape[2]
    r_sample = np.clip(np.arange(Nr, dtype=np.float64) + float(shift_r), 0.0, float(Nr - 1))
    r_lo = np.floor(r_sample).astype(np.int32)
    r_hi = np.minimum(r_lo + 1, Nr - 1)
    frac = (r_sample - r_lo).astype(np.float32)[None, None, :]
    out = (1.0 - frac) * arr[:, :, r_lo] + frac * arr[:, :, r_hi]
    return out.astype(np.float32, copy=False)


def build_sheet_energy(
    ct_cyl: np.ndarray,
    surf_cyl: Optional[np.ndarray] = None,
    w_surf: float = 1.0,
    w_ct: float = 0.35,
    sigma_z: float = 0.8,
    sigma_t: float = 1.2,
    sigma_r: float = 1.1,
    surf_smooth_sigma: Tuple[float, float, float] = (0.5, 0.6, 0.8),
    align_ct_lag: bool = True,
    max_ct_lag: int = 4,
    return_lag: bool = False,
) -> np.ndarray | Tuple[np.ndarray, float]:
    """Build fused sheet-likeness score E(z, theta, r) in [0, 1] (higher = on sheet).

    Where `surf_cyl` (e.g. published m7 prediction) is present, it dominates.
    Where `surf_cyl` drops out (holes), the CT radial ridge sheetness keeps
    surfaces locked to the physical papyrus lamina. When `align_ct_lag=True`,
    blindly aligns CT ridge response to the `surf_cyl` radial phase plane on
    intact columns (zero GT) to remove sub-voxel CT-to-model radial lag.
    """
    ct_resp = compute_ct_sheetness(ct_cyl, sigma_z=sigma_z, sigma_t=sigma_t, sigma_r=sigma_r)
    if surf_cyl is None:
        return (ct_resp, 0.0) if return_lag else ct_resp

    s = surf_cyl.astype(np.float32, copy=False)
    s_max = float(s.max())
    if s_max > 1.5:
        s = s / 255.0
    s = np.clip(s, 0.0, 1.0)
    if any(sig > 0 for sig in surf_smooth_sigma):
        s = gaussian_filter(s, sigma=surf_smooth_sigma, mode="nearest")

    denom = max(float(w_surf), 1e-8)
    s_norm = np.clip(float(w_surf) * s / denom, 0.0, 1.0)
    lag_r = 0.0
    if align_ct_lag and float(w_ct) > 0.0:
        lag_r = float(estimate_ct_surface_lag(ct_resp, s_norm, max_lag=max_ct_lag))
        ct_resp = align_ct_to_surface(ct_resp, lag_r)

    # Confidence-gated fusion: where m7 is strong (s ~ 1), preserve its sharp peak;
    # where m7 drops out (holes, s ~ 0), smoothly fill with CT radial ridge sheetness.
    energy = np.clip(np.maximum(s_norm, float(w_ct) * ct_resp), 0.0, 1.0).astype(np.float32)
    return (energy, lag_r) if return_lag else energy


def estimate_macro_trend(
    ct_cyl: np.ndarray,
    smooth_sigma: Tuple[float, float, float] = (1.5, 1.2, 1.2),
    tensor_sigma: Tuple[float, float, float] = (2.0, 5.0, 3.0),
    slope_smooth_sigma: Tuple[float, float] = (2.0, 5.0),
    slope_clip: float = 1.8,
) -> np.ndarray:
    """Estimate macroscopic radial drift `trend_zt` (Nz, Nt) directly from raw CT.

    Uses a coherence-weighted Total-Least-Squares (TLS) 2D polar structure tensor
    (CT-only, immune to m7 dropouts and unbiased under isotropic noise):
    for a ridge I(t, r) = f(r - h(t)), the minor eigenvector gives
        h'(t) = -2 * W_tr / (W_rr - W_tt + sqrt((W_rr - W_tt)^2 + 4 * W_tr^2) + eps).

    Adding isotropic noise s^2 * I cancels identically in (W_rr - W_tt) and W_tr,
    eliminating regression dilution on steep compressed scroll arcs.
    Integrated from t=0 so `trend_zt[:, 0] == 0.0`.
    """
    sm = gaussian_filter(ct_cyl.astype(np.float64, copy=False), sigma=smooth_sigma, mode="nearest")
    gt = np.gradient(sm, axis=1)
    gr = np.gradient(sm, axis=2)

    j_tt = gaussian_filter(gt * gt, sigma=tensor_sigma, mode="nearest")
    j_tr = gaussian_filter(gt * gr, sigma=tensor_sigma, mode="nearest")
    j_rr = gaussian_filter(gr * gr, sigma=tensor_sigma, mode="nearest")

    # Local orientation coherence suppresses isotropic noise & empty air voids
    diff_j = j_rr - j_tt
    sum_j = j_rr + j_tt
    coh = (diff_j * diff_j + 4.0 * j_tr * j_tr) / (sum_j * sum_j + 1e-6)

    w_tt = np.sum(coh * j_tt, axis=2)
    w_tr = np.sum(coh * j_tr, axis=2)
    w_rr = np.sum(coh * j_rr, axis=2)

    diff = w_rr - w_tt
    denom = diff + np.sqrt(diff * diff + 4.0 * w_tr * w_tr) + 1e-12
    slope_zt = (-2.0 * w_tr) / denom
    slope_zt = np.clip(slope_zt, -float(slope_clip), float(slope_clip))
    slope_zt = gaussian_filter(slope_zt, sigma=slope_smooth_sigma, mode="nearest")
    slope_zt = np.clip(slope_zt, -float(slope_clip), float(slope_clip))

    trend_zt = np.cumsum(slope_zt, axis=1) - slope_zt[:, :1]
    return trend_zt.astype(np.float64)


def estimate_radial_shear(ct_cyl: np.ndarray) -> float:
    """Blindly quantify radial-pinch shear (P95 |trend_inner - trend_outer|) in voxels.

    Splits the CT volume radially into inner and outer halves and measures how
    strongly their macroscopic TLS slopes diverge. Parallel wrapped regions
    typically score 12–34 vx, whereas severe pinching folds exceed 60 vx.
    Zero ground-truth required.
    """
    Nr = ct_cyl.shape[2]
    if Nr < 24:
        return 0.0
    half = Nr // 2
    t_in = estimate_macro_trend(ct_cyl[:, :, :half])
    t_out = estimate_macro_trend(ct_cyl[:, :, half:])
    return float(np.percentile(np.abs(t_in - t_out), 95))


def detrend_volume(
    vol_ztr: np.ndarray,
    trend_zt: np.ndarray,
    u_min: Optional[int] = None,
    u_max: Optional[int] = None,
    fill_value: float = -1.0,
) -> Tuple[np.ndarray, int]:
    """Shift volume (Nz, Nt, Nr) into detrended radial coords u = r - round(trend_zt).

    Returns `(detrended_vol, u_min)` where detrended index `j` corresponds to
    original radius `r = u_min + j + round(trend_zt[z, t])`.
    """
    Nz, Nt, Nr = vol_ztr.shape
    shift = np.rint(trend_zt).astype(np.int32)
    if u_min is None:
        u_min = -int(shift.max())
    if u_max is None:
        u_max = (Nr - 1) - int(shift.min())
    u_min = int(u_min)
    u_max = int(u_max)
    Nu = max(1, u_max - u_min + 1)

    u_vals = np.arange(u_min, u_min + Nu, dtype=np.int32)[None, None, :]  # (1, 1, Nu)
    r_idx = u_vals + shift[:, :, None]  # (Nz, Nt, Nu)
    valid = (r_idx >= 0) & (r_idx < Nr)
    r_clipped = np.clip(r_idx, 0, Nr - 1)

    zz = np.arange(Nz, dtype=np.int32)[:, None, None]
    tt = np.arange(Nt, dtype=np.int32)[None, :, None]
    out = np.full((Nz, Nt, Nu), fill_value, dtype=vol_ztr.dtype)
    sampled = vol_ztr[zz, tt, r_clipped]
    out[valid] = sampled[valid]
    return out, u_min


def estimate_slope_field_3d(
    ct_cyl: np.ndarray,
    energy_ztr: Optional[np.ndarray] = None,
    smooth_sigma: Tuple[float, float, float] = (1.5, 1.2, 1.2),
    tensor_sigma: Tuple[float, float, float] = (2.0, 5.0, 3.0),
    radial_pool_sigma: float = 24.0,
    ct_weight: float = 0.25,
    slope_clip: float = 1.8,
) -> np.ndarray:
    """Estimate spatially varying 3D TLS sheet slope dr/dt (Nz, Nt, Nr).

    Fuses coherence- and energy-normalized 2D polar structure tensors from
    sheet-likeness `energy_ztr` (when provided) and raw CT (`ct_weight`), then
    pools radially with zero-padded Gaussian smoothing (`mode='constant', cval=0.0`)
    so noisy radial boundary pixels do not bias inner or outer wraps.
    """
    def _j_coh(vol: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sm = gaussian_filter(vol.astype(np.float64, copy=False), sigma=smooth_sigma, mode="nearest")
        gt = np.gradient(sm, axis=1)
        gr = np.gradient(sm, axis=2)
        j_tt = gaussian_filter(gt * gt, sigma=tensor_sigma, mode="nearest")
        j_tr = gaussian_filter(gt * gr, sigma=tensor_sigma, mode="nearest")
        j_rr = gaussian_filter(gr * gr, sigma=tensor_sigma, mode="nearest")
        diff_j = j_rr - j_tt
        sum_j = j_rr + j_tt
        coh = (diff_j * diff_j + 4.0 * j_tr * j_tr) / (sum_j * sum_j + 1e-6)
        scale = float(np.percentile(sum_j, 95)) + 1e-12
        return (coh * j_tt) / scale, (coh * j_tr) / scale, (coh * j_rr) / scale

    ct_tt, ct_tr, ct_rr = _j_coh(ct_cyl)
    if energy_ztr is not None:
        e_tt, e_tr, e_rr = _j_coh(energy_ztr)
        f_tt = e_tt + float(ct_weight) * ct_tt
        f_tr = e_tr + float(ct_weight) * ct_tr
        f_rr = e_rr + float(ct_weight) * ct_rr
    else:
        f_tt, f_tr, f_rr = ct_tt, ct_tr, ct_rr

    def _pool(arr: np.ndarray) -> np.ndarray:
        a = gaussian_filter1d(arr, sigma=2.0, axis=0, mode="nearest")
        a = gaussian_filter1d(a, sigma=5.0, axis=1, mode="nearest")
        a = gaussian_filter1d(a, sigma=float(radial_pool_sigma), axis=2, mode="constant", cval=0.0)
        return a

    w_tt = _pool(f_tt)
    w_tr = _pool(f_tr)
    w_rr = _pool(f_rr)

    diff = w_rr - w_tt
    denom = diff + np.sqrt(diff * diff + 4.0 * w_tr * w_tr) + 1e-12
    slope_ztr = (-2.0 * w_tr) / denom
    return np.clip(slope_ztr, -float(slope_clip), float(slope_clip)).astype(np.float64)


def _ode_march_rk2(
    slope_ztr: np.ndarray,
    start_r_kz: np.ndarray,
    t_start: int,
    t_end: int,
    d_min: float | Sequence[float] | np.ndarray,
    d_max: Optional[float | Sequence[float] | np.ndarray] = None,
) -> np.ndarray:
    """Integrate dr_k/dt = slope_ztr(z, t, r_k) from t_start to t_end inclusive via RK2."""
    from sheetlock.solver import project_separated_sheets

    K, Nz = start_r_kz.shape
    _, _, Nr = slope_ztr.shape
    step = 1 if t_end >= t_start else -1
    length = abs(t_end - t_start) + 1
    out = np.empty((K, Nz, length), dtype=np.float64)
    cur = np.clip(np.asarray(start_r_kz, dtype=np.float64).copy(), 0.0, float(Nr - 1))
    if K > 1:
        cur = np.clip(project_separated_sheets(cur, d_min=d_min, d_max=d_max), 0.0, float(Nr - 1))
    out[:, :, 0] = cur
    z_idx = np.broadcast_to(np.arange(Nz, dtype=np.float64)[None, :], (K, Nz))

    for i in range(length - 1):
        t_cur = t_start + i * step
        s1 = map_coordinates(
            slope_ztr,
            np.stack([z_idx, np.full((K, Nz), float(t_cur)), np.clip(cur, 0.0, float(Nr - 1))], axis=0),
            order=1,
            mode="nearest",
        )
        r_mid = np.clip(cur + 0.5 * step * s1, 0.0, float(Nr - 1))
        s2 = map_coordinates(
            slope_ztr,
            np.stack([z_idx, np.full((K, Nz), float(t_cur) + 0.5 * step), r_mid], axis=0),
            order=1,
            mode="nearest",
        )
        cur = np.clip(cur + step * s2, 0.0, float(Nr - 1))
        if K > 1:
            cur = np.clip(project_separated_sheets(cur, d_min=d_min, d_max=d_max), 0.0, float(Nr - 1))
        out[:, :, i + 1] = cur
    return out


def integrate_wrap_characteristics(
    slope_ztr: np.ndarray,
    seed_r_kz: np.ndarray,
    d_min: float | Sequence[float] | np.ndarray,
    d_max: Optional[float | Sequence[float] | np.ndarray] = None,
    seed_t: int = 0,
    extra_seeds: Optional[Dict[int, np.ndarray]] = None,
) -> np.ndarray:
    """Integrate per-wrap RK2 characteristic guides `(K, Nz, Nt)` with hard separation.

    Supports single-sided seeding (`seed_t`) as well as multi-seed / two-sided
    endpoint bridging (`extra_seeds`) by blending forward and backward RK2
    characteristic trajectories linearly across each inter-seed interval.
    """
    from sheetlock.solver import project_separated_sheets

    slope = np.asarray(slope_ztr, dtype=np.float64)
    seed = np.asarray(seed_r_kz, dtype=np.float64)
    K, Nz = seed.shape
    Nz_s, Nt, Nr = slope.shape
    if Nz_s != Nz:
        raise ValueError(f"seed_r_kz Nz={Nz} != slope_ztr Nz={Nz_s}")

    seed_map: Dict[int, np.ndarray] = {int(seed_t): seed}
    if extra_seeds:
        for tc, arr in extra_seeds.items():
            tci = int(tc)
            if not (0 <= tci < Nt):
                raise ValueError(f"extra_seeds column {tci} out of range [0, {Nt})")
            seed_map[tci] = np.asarray(arr, dtype=np.float64)

    items = sorted(seed_map.items(), key=lambda kv: kv[0])
    guide = np.empty((K, Nz, Nt), dtype=np.float64)

    t_first, s_first = items[0]
    if t_first > 0:
        bwd = _ode_march_rk2(slope, s_first, t_first, 0, d_min=d_min, d_max=d_max)
        guide[:, :, : t_first + 1] = bwd[:, :, ::-1]
    else:
        cur0 = np.clip(s_first.copy(), 0.0, float(Nr - 1))
        if K > 1:
            cur0 = np.clip(project_separated_sheets(cur0, d_min=d_min, d_max=d_max), 0.0, float(Nr - 1))
        guide[:, :, 0] = cur0

    for idx in range(len(items) - 1):
        ta, sa = items[idx]
        tb, sb = items[idx + 1]
        if tb == ta:
            continue
        fwd = _ode_march_rk2(slope, sa, ta, tb, d_min=d_min, d_max=d_max)
        bwd = _ode_march_rk2(slope, sb, tb, ta, d_min=d_min, d_max=d_max)[:, :, ::-1]
        alpha = np.linspace(0.0, 1.0, tb - ta + 1, dtype=np.float64)[None, None, :]
        seg = (1.0 - alpha) * fwd + alpha * bwd
        if K > 1:
            seg = np.clip(project_separated_sheets(seg, d_min=d_min, d_max=d_max), 0.0, float(Nr - 1))
        guide[:, :, ta : tb + 1] = seg

    t_last, s_last = items[-1]
    if t_last < Nt - 1:
        fwd = _ode_march_rk2(slope, s_last, t_last, Nt - 1, d_min=d_min, d_max=d_max)
        guide[:, :, t_last:] = fwd

    return guide
