"""Official-compatible 28-layer normal-offset surface-volume renderer and OME-Zarr v2 writer.

Produces ZYX uint8 OME-Zarr v2 arrays directly consumable by ScrollPrize/villa
(`vesuvius.ink_detection.inference.infer`), VC3D, and `sheetlock.ink_eval`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from sheetlock.cylindrical import CylindricalFrame
from sheetlock.io_s3 import S3ZarrVolume, TifxyzMesh


def _compute_unit_normals_zyx(
    zz: np.ndarray,
    yy: np.ndarray,
    xx: np.ndarray,
    ref_zyx: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    smooth_sigma: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth 3D unit surface normals (nz, ny, nx) on a (H, W) coordinate grid.

    Oriented to align positively with `ref_zyx` (if provided).
    """
    if smooth_sigma > 0.0:
        zs = gaussian_filter(zz.astype(np.float64), sigma=smooth_sigma, mode="nearest")
        ys = gaussian_filter(yy.astype(np.float64), sigma=smooth_sigma, mode="nearest")
        xs = gaussian_filter(xx.astype(np.float64), sigma=smooth_sigma, mode="nearest")
    else:
        zs = zz.astype(np.float64)
        ys = yy.astype(np.float64)
        xs = xx.astype(np.float64)

    # Tangent along rows (v / z) and columns (u / theta)
    dv_z, dv_y, dv_x = np.gradient(zs, axis=0), np.gradient(ys, axis=0), np.gradient(xs, axis=0)
    du_z, du_y, du_x = np.gradient(zs, axis=1), np.gradient(ys, axis=1), np.gradient(xs, axis=1)

    # Cross product: n = dv x du in (z, y, x) ordering
    nz = dv_y * du_x - dv_x * du_y
    ny = dv_x * du_z - dv_z * du_x
    nx = dv_z * du_y - dv_y * du_z
    norm = np.sqrt(nz * nz + ny * ny + nx * nx) + 1e-12
    nz, ny, nx = nz / norm, ny / norm, nx / norm

    if ref_zyx is not None:
        rz, ry, rx = ref_zyx
        dot = nz * rz + ny * ry + nx * rx
        sign = np.where(dot < 0.0, -1.0, 1.0)
        nz, ny, nx = nz * sign, ny * sign, nx * sign
    return nz, ny, nx


def _sample_normal_stack_from_grid(
    ct_box: np.ndarray,
    origin_zyx: Tuple[int, int, int],
    zz: np.ndarray,
    yy: np.ndarray,
    xx: np.ndarray,
    nz: np.ndarray,
    ny: np.ndarray,
    nx: np.ndarray,
    num_slices: int = 28,
    slice_step: float = 1.0,
    normal_sign: float = 1.0,
    order: int = 1,
) -> np.ndarray:
    """Sample `num_slices` normal-offset layers around (zz, yy, xx) into uint8 (D, H, W)."""
    z0, y0, x0 = origin_zyx
    H, W = zz.shape
    out = np.empty((num_slices, H, W), dtype=np.uint8)
    vol_f = ct_box.astype(np.float32, copy=False)
    half = 0.5 * float(num_slices - 1)
    for k in range(num_slices):
        off = (float(k) - half) * float(slice_step) * float(normal_sign)
        coords = np.stack([
            (zz + off * nz) - float(z0),
            (yy + off * ny) - float(y0),
            (xx + off * nx) - float(x0),
        ], axis=0)
        sl = map_coordinates(vol_f, coords, order=order, mode="constant", cval=0.0)
        out[k] = np.clip(np.rint(sl), 0.0, 255.0).astype(np.uint8)
    return out


def render_surface_volume_cyl(
    ct_vol_or_box: S3ZarrVolume | np.ndarray,
    frame: CylindricalFrame,
    r_idx_zt: np.ndarray,
    *,
    origin_zyx: Optional[Tuple[int, int, int]] = None,
    num_slices: int = 28,
    slice_step: float = 1.0,
    normal_sign: float = 1.0,
    out_hw: Optional[Tuple[int, int]] = None,
    surface_smooth_sigma: float = 2.0,
    normal_smooth_sigma: float = 1.0,
    order: int = 1,
) -> np.ndarray:
    """Render a `uint8` (num_slices, H, W) normal-offset surface volume from a cylindrical surface.

    When `surface_smooth_sigma > 0`, applies gentle C² Gaussian fairing to `r_world`
    before upsampling and normal computation (suppressing voxel-staircase ripples
    that degrade 3D-stem ink detectors while preserving sheet geometry).
    When `out_hw` is None, chooses near-isotropic ~1.0 vx sampling along `z` and arc-length `r * dtheta`.
    Normals are consistently oriented relative to the outward radial unit vector `(0, sin(theta), cos(theta))`
    multiplied by `normal_sign`.
    """
    r_world = frame.r_index_to_world(r_idx_zt).astype(np.float64, copy=False)
    if float(surface_smooth_sigma) > 0.0:
        r_world = gaussian_filter(r_world, sigma=float(surface_smooth_sigma), mode="nearest")
    if out_hw is None:
        mean_r = float(np.nanmedian(r_world))
        z_len = abs(float(frame.z_coords[-1] - frame.z_coords[0]))
        arc_len = mean_r * abs(float(frame.theta_coords[-1] - frame.theta_coords[0]))
        H = max(2, int(round(z_len)) + 1)
        W = max(2, int(round(arc_len)) + 1)
    else:
        H, W = int(out_hw[0]), int(out_hw[1])

    z_grid = np.linspace(frame.z_coords[0], frame.z_coords[-1], H)
    t_grid = np.linspace(frame.theta_coords[0], frame.theta_coords[-1], W)
    zi = (z_grid - frame.z_coords[0]) / max(frame.dz, 1e-12)
    ti = (t_grid - frame.theta_coords[0]) / max(frame.dtheta, 1e-12)
    ZI, TI = np.meshgrid(zi, ti, indexing="ij")
    r_sub = map_coordinates(r_world.astype(np.float64), np.stack([ZI, TI], axis=0), order=1, mode="nearest")
    ZG, TG = np.meshgrid(z_grid, t_grid, indexing="ij")
    zz, yy, xx = frame.to_zyx(ZG, TG, r_sub)

    ref_zyx = (np.zeros_like(TG), np.sin(TG), np.cos(TG))
    nz, ny, nx = _compute_unit_normals_zyx(zz, yy, xx, ref_zyx=ref_zyx, smooth_sigma=normal_smooth_sigma)

    if isinstance(ct_vol_or_box, S3ZarrVolume):
        pad = int(math.ceil(0.5 * num_slices * abs(slice_step))) + 4
        z0 = int(math.floor(zz.min())) - pad
        z1 = int(math.ceil(zz.max())) + pad + 1
        y0 = int(math.floor(yy.min())) - pad
        y1 = int(math.ceil(yy.max())) + pad + 1
        x0 = int(math.floor(xx.min())) - pad
        x1 = int(math.ceil(xx.max())) + pad + 1
        ct_box = ct_vol_or_box.read_box(z0, z1, y0, y1, x0, x1)
        orig = (z0, y0, x0)
    else:
        ct_box = np.asarray(ct_vol_or_box)
        orig = origin_zyx if origin_zyx is not None else (0, 0, 0)

    return _sample_normal_stack_from_grid(
        ct_box, orig, zz, yy, xx, nz, ny, nx,
        num_slices=num_slices, slice_step=slice_step, normal_sign=normal_sign, order=order,
    )


def render_surface_volume_cyl_tiled(
    ct_vol_or_box: S3ZarrVolume | np.ndarray,
    frame: CylindricalFrame,
    r_idx_zt: np.ndarray,
    *,
    origin_zyx: Optional[Tuple[int, int, int]] = None,
    num_slices: int = 28,
    slice_step: float = 1.0,
    normal_sign: float = 1.0,
    out_hw: Optional[Tuple[int, int]] = None,
    surface_smooth_sigma: float = 2.0,
    normal_smooth_sigma: float = 1.0,
    tile_h: int = 128,
    order: int = 1,
    return_grid_zyx: bool = False,
):
    """Memory-safe tiled `C²`-faired normal-offset surface volume renderer.

    Smooths `r_world` and computes unit surface normals `(nz, ny, nx)` ONCE across the
    full `(H, W)` grid so tile boundaries match the monolithic renderer bit-for-bit,
    then streams `ct_vol_or_box` in `tile_h`-row axial strips into a preallocated
    `uint8 (num_slices, H, W)` array.
    """
    r_world = frame.r_index_to_world(r_idx_zt).astype(np.float64, copy=False)
    if float(surface_smooth_sigma) > 0.0:
        r_world = gaussian_filter(r_world, sigma=float(surface_smooth_sigma), mode="nearest")
    if out_hw is None:
        mean_r = float(np.nanmedian(r_world))
        z_len = abs(float(frame.z_coords[-1] - frame.z_coords[0]))
        arc_len = mean_r * abs(float(frame.theta_coords[-1] - frame.theta_coords[0]))
        H = max(2, int(round(z_len)) + 1)
        W = max(2, int(round(arc_len)) + 1)
    else:
        H, W = int(out_hw[0]), int(out_hw[1])

    z_grid = np.linspace(frame.z_coords[0], frame.z_coords[-1], H)
    t_grid = np.linspace(frame.theta_coords[0], frame.theta_coords[-1], W)
    zi = (z_grid - frame.z_coords[0]) / max(frame.dz, 1e-12)
    ti = (t_grid - frame.theta_coords[0]) / max(frame.dtheta, 1e-12)
    ZI, TI = np.meshgrid(zi, ti, indexing="ij")
    r_sub = map_coordinates(r_world.astype(np.float64), np.stack([ZI, TI], axis=0), order=1, mode="nearest")
    ZG, TG = np.meshgrid(z_grid, t_grid, indexing="ij")
    zz, yy, xx = frame.to_zyx(ZG, TG, r_sub)

    ref_zyx = (np.zeros_like(TG), np.sin(TG), np.cos(TG))
    nz, ny, nx = _compute_unit_normals_zyx(zz, yy, xx, ref_zyx=ref_zyx, smooth_sigma=normal_smooth_sigma)

    pad = int(math.ceil(0.5 * num_slices * abs(slice_step))) + 4
    out = np.empty((num_slices, H, W), dtype=np.uint8)
    is_s3 = isinstance(ct_vol_or_box, S3ZarrVolume)
    ct_arr = None if is_s3 else np.asarray(ct_vol_or_box)
    orig_base = origin_zyx if origin_zyx is not None else (0, 0, 0)
    th = max(1, int(tile_h))

    for r0 in range(0, H, th):
        r1 = min(H, r0 + th)
        zz_t, yy_t, xx_t = zz[r0:r1], yy[r0:r1], xx[r0:r1]
        nz_t, ny_t, nx_t = nz[r0:r1], ny[r0:r1], nx[r0:r1]
        if is_s3:
            z0 = int(math.floor(zz_t.min())) - pad
            z1 = int(math.ceil(zz_t.max())) + pad + 1
            y0 = int(math.floor(yy_t.min())) - pad
            y1 = int(math.ceil(yy_t.max())) + pad + 1
            x0 = int(math.floor(xx_t.min())) - pad
            x1 = int(math.ceil(xx_t.max())) + pad + 1
            ct_box = ct_vol_or_box.read_box(z0, z1, y0, y1, x0, x1)
            orig = (z0, y0, x0)
        else:
            ct_box = ct_arr
            orig = orig_base
        out[:, r0:r1, :] = _sample_normal_stack_from_grid(
            ct_box, orig, zz_t, yy_t, xx_t, nz_t, ny_t, nx_t,
            num_slices=num_slices, slice_step=slice_step, normal_sign=normal_sign, order=order,
        )
        if is_s3:
            del ct_box

    if return_grid_zyx:
        return out, (zz, yy, xx)
    return out


def render_surface_volume_cyl_pair_tiled(
    ct_vol_or_box: S3ZarrVolume | np.ndarray,
    frame: CylindricalFrame,
    r_idx_zt: np.ndarray,
    *,
    origin_zyx: Optional[Tuple[int, int, int]] = None,
    num_slices: int = 28,
    slice_step: float = 1.0,
    out_hw: Optional[Tuple[int, int]] = None,
    surface_smooth_sigma: float = 2.0,
    normal_smooth_sigma: float = 1.0,
    tile_h: int = 128,
    order: int = 1,
    return_grid_zyx: bool = False,
):
    """Render BOTH `normal_sign=+1.0` and `-1.0` surface volumes sharing one CT read pass."""
    r_world = frame.r_index_to_world(r_idx_zt).astype(np.float64, copy=False)
    if float(surface_smooth_sigma) > 0.0:
        r_world = gaussian_filter(r_world, sigma=float(surface_smooth_sigma), mode="nearest")
    if out_hw is None:
        mean_r = float(np.nanmedian(r_world))
        z_len = abs(float(frame.z_coords[-1] - frame.z_coords[0]))
        arc_len = mean_r * abs(float(frame.theta_coords[-1] - frame.theta_coords[0]))
        H = max(2, int(round(z_len)) + 1)
        W = max(2, int(round(arc_len)) + 1)
    else:
        H, W = int(out_hw[0]), int(out_hw[1])

    z_grid = np.linspace(frame.z_coords[0], frame.z_coords[-1], H)
    t_grid = np.linspace(frame.theta_coords[0], frame.theta_coords[-1], W)
    zi = (z_grid - frame.z_coords[0]) / max(frame.dz, 1e-12)
    ti = (t_grid - frame.theta_coords[0]) / max(frame.dtheta, 1e-12)
    ZI, TI = np.meshgrid(zi, ti, indexing="ij")
    r_sub = map_coordinates(r_world.astype(np.float64), np.stack([ZI, TI], axis=0), order=1, mode="nearest")
    ZG, TG = np.meshgrid(z_grid, t_grid, indexing="ij")
    zz, yy, xx = frame.to_zyx(ZG, TG, r_sub)

    ref_zyx = (np.zeros_like(TG), np.sin(TG), np.cos(TG))
    nz, ny, nx = _compute_unit_normals_zyx(zz, yy, xx, ref_zyx=ref_zyx, smooth_sigma=normal_smooth_sigma)

    pad = int(math.ceil(0.5 * num_slices * abs(slice_step))) + 4
    out_p = np.empty((num_slices, H, W), dtype=np.uint8)
    out_m = np.empty((num_slices, H, W), dtype=np.uint8)
    is_s3 = isinstance(ct_vol_or_box, S3ZarrVolume)
    ct_arr = None if is_s3 else np.asarray(ct_vol_or_box)
    orig_base = origin_zyx if origin_zyx is not None else (0, 0, 0)
    th = max(1, int(tile_h))

    for r0 in range(0, H, th):
        r1 = min(H, r0 + th)
        zz_t, yy_t, xx_t = zz[r0:r1], yy[r0:r1], xx[r0:r1]
        nz_t, ny_t, nx_t = nz[r0:r1], ny[r0:r1], nx[r0:r1]
        if is_s3:
            z0 = int(math.floor(zz_t.min())) - pad
            z1 = int(math.ceil(zz_t.max())) + pad + 1
            y0 = int(math.floor(yy_t.min())) - pad
            y1 = int(math.ceil(yy_t.max())) + pad + 1
            x0 = int(math.floor(xx_t.min())) - pad
            x1 = int(math.ceil(xx_t.max())) + pad + 1
            ct_box = ct_vol_or_box.read_box(z0, z1, y0, y1, x0, x1)
            orig = (z0, y0, x0)
        else:
            ct_box = ct_arr
            orig = orig_base
        out_p[:, r0:r1, :] = _sample_normal_stack_from_grid(
            ct_box, orig, zz_t, yy_t, xx_t, nz_t, ny_t, nx_t,
            num_slices=num_slices, slice_step=slice_step, normal_sign=1.0, order=order,
        )
        out_m[:, r0:r1, :] = _sample_normal_stack_from_grid(
            ct_box, orig, zz_t, yy_t, xx_t, nz_t, ny_t, nx_t,
            num_slices=num_slices, slice_step=slice_step, normal_sign=-1.0, order=order,
        )
        if is_s3:
            del ct_box

    if return_grid_zyx:
        return out_p, out_m, (zz, yy, xx)
    return out_p, out_m


def render_surface_volume_tifxyz(
    ct_vol: S3ZarrVolume,
    mesh: TifxyzMesh,
    *,
    num_slices: int = 28,
    slice_step: float = 1.0,
    normal_sign: float = 1.0,
    row_slice: Optional[Tuple[int, int]] = None,
    col_slice: Optional[Tuple[int, int]] = None,
    out_hw: Optional[Tuple[int, int]] = None,
    surface_smooth_sigma: float = 0.0,
    normal_smooth_sigma: float = 1.0,
    order: int = 1,
) -> np.ndarray:
    """Render a `uint8` (num_slices, H, W) normal-offset surface volume directly from a tifxyz mesh."""
    x_m, y_m, z_m = mesh.x, mesh.y, mesh.z
    if row_slice is not None:
        r0, r1 = row_slice
        x_m, y_m, z_m = x_m[r0:r1], y_m[r0:r1], z_m[r0:r1]
    if col_slice is not None:
        c0, c1 = col_slice
        x_m, y_m, z_m = x_m[:, c0:c1], y_m[:, c0:c1], z_m[:, c0:c1]

    sy, sx = mesh.scale[1], mesh.scale[0]
    if out_hw is None:
        H = max(2, int(round(x_m.shape[0] / max(sy, 1e-6))))
        W = max(2, int(round(x_m.shape[1] / max(sx, 1e-6))))
    else:
        H, W = int(out_hw[0]), int(out_hw[1])

    ri = np.linspace(0.0, float(x_m.shape[0] - 1), H)
    ci = np.linspace(0.0, float(x_m.shape[1] - 1), W)
    RI, CI = np.meshgrid(ri, ci, indexing="ij")
    coords = np.stack([RI, CI], axis=0)
    xx = map_coordinates(x_m.astype(np.float64), coords, order=1, mode="nearest")
    yy = map_coordinates(y_m.astype(np.float64), coords, order=1, mode="nearest")
    zz = map_coordinates(z_m.astype(np.float64), coords, order=1, mode="nearest")
    if float(surface_smooth_sigma) > 0.0:
        ss = float(surface_smooth_sigma)
        xx = gaussian_filter(xx, sigma=ss, mode="nearest")
        yy = gaussian_filter(yy, sigma=ss, mode="nearest")
        zz = gaussian_filter(zz, sigma=ss, mode="nearest")

    nz, ny, nx = _compute_unit_normals_zyx(zz, yy, xx, ref_zyx=None, smooth_sigma=normal_smooth_sigma)
    pad = int(math.ceil(0.5 * num_slices * abs(slice_step))) + 4
    z0 = int(math.floor(zz.min())) - pad
    z1 = int(math.ceil(zz.max())) + pad + 1
    y0 = int(math.floor(yy.min())) - pad
    y1 = int(math.ceil(yy.max())) + pad + 1
    x0 = int(math.floor(xx.min())) - pad
    x1 = int(math.ceil(xx.max())) + pad + 1
    ct_box = ct_vol.read_box(z0, z1, y0, y1, x0, x1)

    return _sample_normal_stack_from_grid(
        ct_box, (z0, y0, x0), zz, yy, xx, nz, ny, nx,
        num_slices=num_slices, slice_step=slice_step, normal_sign=normal_sign, order=order,
    )


def write_surface_volume_ome_zarr(
    out_dir: str | Path,
    vol_dhw: np.ndarray,
    *,
    voxel_um: float = 9.362,
    slice_step: float = 1.0,
    chunk_hw: int = 128,
) -> Path:
    """Write a Zarr v2 OME-Zarr surface volume directly readable by vesuvius/VC3D."""
    d = Path(out_dir)
    arr_dir = d / "0"
    arr_dir.mkdir(parents=True, exist_ok=True)
    vol = np.asarray(vol_dhw, dtype=np.uint8)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) surface volume, got {vol.shape}")
    D, H, W = vol.shape
    ch = max(1, min(int(chunk_hw), H))
    cw = max(1, min(int(chunk_hw), W))

    (d / ".zgroup").write_text(json.dumps({"zarr_format": 2}, indent=2) + "\n", encoding="utf-8")
    zattrs = {
        "multiscales": [
            {
                "version": "0.4",
                "name": "render",
                "axes": [
                    {"name": "z", "type": "space", "unit": "micrometer"},
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"},
                ],
                "datasets": [
                    {
                        "path": "0",
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [float(voxel_um) * float(slice_step), float(voxel_um), float(voxel_um)]},
                            {"type": "translation", "translation": [0.0, 0.0, 0.0]},
                        ],
                    }
                ],
                "metadata": {"downsampling_method": "mean", "generator": "sheetlock"},
            }
        ],
        "canvas_size": [int(W), int(H)],
        "chunk_size": [int(D), int(ch), int(cw)],
        "note_axes_order": "ZYX (slice, row, col)",
        "num_slices": int(D),
        "slice_step": float(slice_step),
    }
    (d / ".zattrs").write_text(json.dumps(zattrs, indent=2) + "\n", encoding="utf-8")

    zarray = {
        "zarr_format": 2,
        "shape": [int(D), int(H), int(W)],
        "chunks": [int(D), int(ch), int(cw)],
        "dtype": "|u1",
        "compressor": None,
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": "/",
    }
    (arr_dir / ".zarray").write_text(json.dumps(zarray, indent=2) + "\n", encoding="utf-8")

    n_cy = (H + ch - 1) // ch
    n_cx = (W + cw - 1) // cw
    for cy in range(n_cy):
        y0, y1 = cy * ch, min(H, (cy + 1) * ch)
        cdir = arr_dir / "0" / str(cy)
        cdir.mkdir(parents=True, exist_ok=True)
        for cx in range(n_cx):
            x0, x1 = cx * cw, min(W, (cx + 1) * cw)
            buf = np.zeros((D, ch, cw), dtype=np.uint8)
            buf[:, : y1 - y0, : x1 - x0] = vol[:, y0:y1, x0:x1]
            (cdir / str(cx)).write_bytes(buf.tobytes(order="C"))
    return d
