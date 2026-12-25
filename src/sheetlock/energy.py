"""DSP sheet-spacing estimation and CT + surface-prediction energy builder."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter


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
) -> np.ndarray:
    """Build fused sheet-likeness score E(z, theta, r) in [0, 1] (higher = on sheet).

    Where `surf_cyl` (e.g. published m7 prediction) is present, it dominates.
    Where `surf_cyl` drops out (holes), the CT radial ridge sheetness keeps
    surfaces locked to the physical papyrus lamina. When `align_ct_lag=True`,
    blindly aligns CT ridge response to the `surf_cyl` radial phase plane on
    intact columns (zero GT) to remove sub-voxel CT-to-model radial lag.
    """
    ct_resp = compute_ct_sheetness(ct_cyl, sigma_z=sigma_z, sigma_t=sigma_t, sigma_r=sigma_r)
    if surf_cyl is None:
        return ct_resp

    s = surf_cyl.astype(np.float32, copy=False)
    s_max = float(s.max())
    if s_max > 1.5:
        s = s / 255.0
    s = np.clip(s, 0.0, 1.0)
    if any(sig > 0 for sig in surf_smooth_sigma):
        s = gaussian_filter(s, sigma=surf_smooth_sigma, mode="nearest")

    denom = max(float(w_surf), 1e-8)
    s_norm = np.clip(float(w_surf) * s / denom, 0.0, 1.0)
    if align_ct_lag and float(w_ct) > 0.0:
        lag_r = estimate_ct_surface_lag(ct_resp, s_norm, max_lag=max_ct_lag)
        ct_resp = align_ct_to_surface(ct_resp, lag_r)

    # Confidence-gated fusion: where m7 is strong (s ~ 1), preserve its sharp peak;
    # where m7 drops out (holes, s ~ 0), smoothly fill with CT radial ridge sheetness.
    energy = np.maximum(s_norm, float(w_ct) * ct_resp)
    return np.clip(energy, 0.0, 1.0).astype(np.float32)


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
