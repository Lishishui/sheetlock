"""Flattened papyrus surface rendering and real-data side-by-side figure generation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates


def render_flattened_surface(
    ct_cyl: np.ndarray,
    r_surface_zt: np.ndarray,
    offsets: Sequence[float] = (-1.0, 0.0, 1.0),
    mode: str = "mean",
) -> np.ndarray:
    """Sample a cylindrical CT volume along a recovered radial surface `(Nz, Nt)`.

    Returns a 2D float32 image `(Nz, Nt)` showing papyrus fiber texture.
    """
    Nz, Nt, Nr = ct_cyl.shape
    z_grid, t_grid = np.meshgrid(np.arange(Nz, dtype=np.float64), np.arange(Nt, dtype=np.float64), indexing="ij")
    samples = []
    for off in offsets:
        rr = np.clip(r_surface_zt + float(off), 0.0, float(Nr - 1))
        samples.append(map_coordinates(ct_cyl, np.stack([z_grid, t_grid, rr], axis=0), order=1, mode="nearest"))
    stack = np.stack(samples, axis=0)
    if mode == "max":
        return stack.max(axis=0).astype(np.float32)
    return stack.mean(axis=0).astype(np.float32)


def render_flattened_world(
    ct_vol_zyx: np.ndarray,
    origin_zyx: Tuple[int, int, int],
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
) -> np.ndarray:
    """Sample a world-space CT volume `(Z, Y, X)` directly at a tifxyz grid."""
    z0, y0, x0 = origin_zyx
    coords = np.stack([z_grid - z0, y_grid - y0, x_grid - x0], axis=0)
    return map_coordinates(ct_vol_zyx.astype(np.float32, copy=False), coords, order=1, mode="constant", cval=0.0)


def _norm_img(arr: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    lo, hi = np.percentile(a, [lo_pct, hi_pct])
    if hi <= lo + 1e-6:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def plot_polar_comparison(
    ct_slice_tr: np.ndarray,
    surf_slice_tr: Optional[np.ndarray],
    curves: Dict[str, np.ndarray],
    title: str,
    out_path: str | Path,
    hole_box: Optional[Tuple[int, int, int, int]] = None,
    dr_um: float = 9.362,
    dt_label: str = "theta index",
) -> Path:
    """Save side-by-side comparison on one polar (theta, r) cross-section slice.

    `curves` maps method name -> array of shape `(K, Nt)` of radial indices.
    """
    names = list(curves.keys())
    n_panels = len(names)
    fig, axes = plt.subplots(n_panels, 1, figsize=(13, 2.75 * n_panels + 0.9), sharex=True, sharey=True)
    if n_panels == 1:
        axes = [axes]

    ct_bg = _norm_img(ct_slice_tr.T)  # (Nr, Nt)
    palette = ["#00e5ff", "#ffea00", "#ff5252", "#69f0ae", "#e040fb", "#ff9100", "#40c4ff", "#b2ff59"]

    for ax, name in zip(axes, names):
        ax.imshow(ct_bg, cmap="gray", origin="lower", aspect="auto")
        if surf_slice_tr is not None:
            s_bg = np.clip(surf_slice_tr.T / (255.0 if surf_slice_tr.max() > 1.5 else 1.0), 0.0, 1.0)
            ax.imshow(s_bg, cmap="magma", alpha=0.22, origin="lower", aspect="auto", vmin=0.0, vmax=1.0)
        if hole_box is not None:
            t0, t1, r0, r1 = hole_box
            rect = plt.Rectangle((t0, r0), t1 - t0, r1 - r0, fill=False, edgecolor="#ffea00", linestyle="--", linewidth=1.8, label="Masked m7 hole")
            ax.add_patch(rect)
        arr = curves[name]
        xs = np.arange(arr.shape[1])
        for k in range(arr.shape[0]):
            ax.plot(xs, arr[k], color=palette[k % len(palette)], linewidth=1.55, alpha=0.95)
        ax.set_ylabel("r (vx)")
        ax.set_title(name, loc="left", fontsize=11, fontweight="bold", color="#111111")

    axes[-1].set_xlabel(dt_label)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_flattened_comparison(
    panels: Dict[str, np.ndarray],
    title: str,
    out_path: str | Path,
) -> Path:
    """Save side-by-side flattened papyrus fiber images."""
    names = list(panels.keys())
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 4.2), sharex=True, sharey=True)
    if n == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        ax.imshow(_norm_img(panels[name]), cmap="gray", aspect="auto")
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("theta index")
    axes[0].set_ylabel("z index")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out
