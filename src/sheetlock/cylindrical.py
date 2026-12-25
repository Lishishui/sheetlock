"""Cylindrical (z, theta, r) coordinate frame centered on a scroll umbilicus."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from sheetlock.io_s3 import TifxyzMesh


@dataclass
class CylindricalFrame:
    """Maps between world (z, y, x) and unwrapped cylindrical (z, theta, r) coordinates.

    Angles `theta` are in radians and monotonically increasing along the arc.
    """

    center_xy_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]
    z_coords: np.ndarray      # (Nz,)
    theta_coords: np.ndarray  # (Nt,)
    r_coords: np.ndarray      # (Nr,)

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.z_coords.size, self.theta_coords.size, self.r_coords.size)

    @property
    def dr(self) -> float:
        return float(self.r_coords[1] - self.r_coords[0]) if self.r_coords.size > 1 else 1.0

    @property
    def dz(self) -> float:
        return float(self.z_coords[1] - self.z_coords[0]) if self.z_coords.size > 1 else 1.0

    @property
    def dtheta(self) -> float:
        return float(self.theta_coords[1] - self.theta_coords[0]) if self.theta_coords.size > 1 else 1.0

    @property
    def theta_ref(self) -> float:
        return float(0.5 * (self.theta_coords[0] + self.theta_coords[-1]))

    def to_zyx(
        self,
        z: np.ndarray,
        theta: np.ndarray,
        r: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert cylindrical coordinates (z, theta, r) to world (z, y, x)."""
        z_arr = np.asarray(z, dtype=np.float64)
        t_arr = np.asarray(theta, dtype=np.float64)
        r_arr = np.asarray(r, dtype=np.float64)
        cx, cy = self.center_xy_fn(z_arr)
        x = cx + r_arr * np.cos(t_arr)
        y = cy + r_arr * np.sin(t_arr)
        return z_arr, y, x

    def from_zyx(
        self,
        z: np.ndarray,
        y: np.ndarray,
        x: np.ndarray,
        theta_ref: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert world (z, y, x) to unwrapped cylindrical (z, theta, r)."""
        z_arr = np.asarray(z, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        x_arr = np.asarray(x, dtype=np.float64)
        cx, cy = self.center_xy_fn(z_arr)
        dx = x_arr - cx
        dy = y_arr - cy
        r = np.hypot(dx, dy)
        ref = self.theta_ref if theta_ref is None else float(theta_ref)
        raw = np.arctan2(dy, dx)
        theta = ref + np.arctan2(np.sin(raw - ref), np.cos(raw - ref))
        return z_arr, theta, r

    def bounding_box_zyx(self, pad: int = 4) -> Tuple[int, int, int, int, int, int]:
        """Return integer half-open world box [z0, z1, y0, y1, x0, x1] enclosing the frame."""
        z_grid, t_grid, r_grid = np.meshgrid(
            np.array([self.z_coords[0], self.z_coords[-1]]),
            self.theta_coords,
            np.array([self.r_coords[0], self.r_coords[-1]]),
            indexing="ij",
        )
        zz, yy, xx = self.to_zyx(z_grid, t_grid, r_grid)
        z0 = int(np.floor(zz.min())) - pad
        z1 = int(np.ceil(zz.max())) + pad + 1
        y0 = int(np.floor(yy.min())) - pad
        y1 = int(np.ceil(yy.max())) + pad + 1
        x0 = int(np.floor(xx.min())) - pad
        x1 = int(np.ceil(xx.max())) + pad + 1
        return z0, z1, y0, y1, x0, x1

    def resample_volume(
        self,
        vol_zyx: np.ndarray,
        origin_zyx: Tuple[int, int, int],
        order: int = 1,
        cval: float = 0.0,
    ) -> np.ndarray:
        """Resample a 3D world-space (Z, Y, X) subvolume into (Nz, Nt, Nr)."""
        z0, y0, x0 = origin_zyx
        Z, T, R = np.meshgrid(self.z_coords, self.theta_coords, self.r_coords, indexing="ij")
        zz, yy, xx = self.to_zyx(Z, T, R)
        coords = np.stack([zz - z0, yy - y0, xx - x0], axis=0)
        return map_coordinates(
            vol_zyx.astype(np.float32, copy=False),
            coords,
            order=order,
            mode="constant",
            cval=cval,
        )

    def r_index_to_world(self, r_idx: np.ndarray) -> np.ndarray:
        return self.r_coords[0] + np.asarray(r_idx, dtype=np.float64) * self.dr

    def r_world_to_index(self, r_world: np.ndarray) -> np.ndarray:
        return (np.asarray(r_world, dtype=np.float64) - self.r_coords[0]) / self.dr

    def surface_to_zyx(self, r_idx_zt: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert radial index surface (Nz, Nt) to world (Z, Y, X) arrays of shape (Nz, Nt)."""
        r_world = self.r_index_to_world(r_idx_zt)
        Z, T = np.meshgrid(self.z_coords, self.theta_coords, indexing="ij")
        return self.to_zyx(Z, T, r_world)

    def surface_to_tifxyz_grid(
        self,
        r_idx_zt: np.ndarray,
        grid_step_vx: float = 20.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float]]:
        """Resample a solved (Nz, Nt) radial surface onto a near-isometric tifxyz grid.

        Returns `(x, y, z, scale)` where `scale = (1 / grid_step_vx, 1 / grid_step_vx)`.
        """
        r_world = self.r_index_to_world(r_idx_zt)
        mean_r = float(np.nanmedian(r_world))
        arc_len = mean_r * abs(self.theta_coords[-1] - self.theta_coords[0])
        z_len = abs(self.z_coords[-1] - self.z_coords[0])

        nu = max(2, int(round(arc_len / grid_step_vx)) + 1)
        nv = max(2, int(round(z_len / grid_step_vx)) + 1)

        t_grid = np.linspace(self.theta_coords[0], self.theta_coords[-1], nu)
        z_grid = np.linspace(self.z_coords[0], self.z_coords[-1], nv)
        z_i = (z_grid - self.z_coords[0]) / max(self.dz, 1e-12)
        t_i = (t_grid - self.theta_coords[0]) / max(self.dtheta, 1e-12)

        ZI, TI = np.meshgrid(z_i, t_i, indexing="ij")
        r_sub = map_coordinates(r_world, np.stack([ZI, TI], axis=0), order=1, mode="nearest")
        ZG, TG = np.meshgrid(z_grid, t_grid, indexing="ij")
        zz, yy, xx = self.to_zyx(ZG, TG, r_sub)

        # Measure actual median row (v/z) and column (u/theta) spacing so meta.json
        # scale passes vc_reader's checkScale() with <1% deviation.
        pts = np.stack([xx, yy, zz], axis=-1)
        if pts.shape[0] > 1:
            step_row = float(np.median(np.linalg.norm(np.diff(pts, axis=0), axis=-1)))
        else:
            step_row = float(grid_step_vx)
        if pts.shape[1] > 1:
            step_col = float(np.median(np.linalg.norm(np.diff(pts, axis=1), axis=-1)))
        else:
            step_col = float(grid_step_vx)
        if not np.isfinite(step_row) or step_row <= 1e-6:
            step_row = float(grid_step_vx)
        if not np.isfinite(step_col) or step_col <= 1e-6:
            step_col = float(grid_step_vx)
        # File order in meta.json is [scale_x (cols), scale_y (rows)] per vc_reader tifxyz.cpp
        return xx.astype(np.float32), yy.astype(np.float32), zz.astype(np.float32), (1.0 / step_col, 1.0 / step_row)

    def surface_to_tifxyz_grid_masked(
        self,
        r_idx_zt: np.ndarray,
        valid_zt: np.ndarray,
        grid_step_vx: float = 20.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[float, float]]:
        """Resample a solved (Nz, Nt) surface and boolean validity mask onto a tifxyz grid.

        Measures median row/col spacing exclusively over valid adjacent pairs so
        vc_reader `checkScale()` remains accurate even across large physical tears.
        Returns `(x, y, z, valid_grid, scale_xy)`.
        """
        r_world = self.r_index_to_world(r_idx_zt)
        v_in = np.asarray(valid_zt, dtype=np.float32)
        if v_in.shape != r_world.shape:
            raise ValueError(f"valid_zt shape {v_in.shape} != surface shape {r_world.shape}")
        mean_r = float(np.nanmedian(r_world))
        arc_len = mean_r * abs(self.theta_coords[-1] - self.theta_coords[0])
        z_len = abs(self.z_coords[-1] - self.z_coords[0])

        nu = max(2, int(round(arc_len / grid_step_vx)) + 1)
        nv = max(2, int(round(z_len / grid_step_vx)) + 1)

        t_grid = np.linspace(self.theta_coords[0], self.theta_coords[-1], nu)
        z_grid = np.linspace(self.z_coords[0], self.z_coords[-1], nv)
        z_i = (z_grid - self.z_coords[0]) / max(self.dz, 1e-12)
        t_i = (t_grid - self.theta_coords[0]) / max(self.dtheta, 1e-12)

        ZI, TI = np.meshgrid(z_i, t_i, indexing="ij")
        coords = np.stack([ZI, TI], axis=0)
        r_sub = map_coordinates(r_world, coords, order=1, mode="nearest")
        valid_grid = map_coordinates(v_in, coords, order=1, mode="nearest") >= 0.5
        ZG, TG = np.meshgrid(z_grid, t_grid, indexing="ij")
        zz, yy, xx = self.to_zyx(ZG, TG, r_sub)

        pts = np.stack([xx, yy, zz], axis=-1)
        step_row = float(grid_step_vx)
        if pts.shape[0] > 1:
            vr = valid_grid[:-1, :] & valid_grid[1:, :]
            if np.any(vr):
                cand = float(np.median(np.linalg.norm(np.diff(pts, axis=0), axis=-1)[vr]))
                if np.isfinite(cand) and cand > 1e-6:
                    step_row = cand
            else:
                cand = float(np.median(np.linalg.norm(np.diff(pts, axis=0), axis=-1)))
                if np.isfinite(cand) and cand > 1e-6:
                    step_row = cand

        step_col = float(grid_step_vx)
        if pts.shape[1] > 1:
            vc = valid_grid[:, :-1] & valid_grid[:, 1:]
            if np.any(vc):
                cand = float(np.median(np.linalg.norm(np.diff(pts, axis=1), axis=-1)[vc]))
                if np.isfinite(cand) and cand > 1e-6:
                    step_col = cand
            else:
                cand = float(np.median(np.linalg.norm(np.diff(pts, axis=1), axis=-1)))
                if np.isfinite(cand) and cand > 1e-6:
                    step_col = cand

        return (
            xx.astype(np.float32),
            yy.astype(np.float32),
            zz.astype(np.float32),
            valid_grid,
            (1.0 / step_col, 1.0 / step_row),
        )

    def project_tifxyz_to_r_index(
        self,
        mesh: TifxyzMesh,
        stride: int = 1,
    ) -> np.ndarray:
        """Rasterize/interpolate a world tifxyz mesh onto this frame's (Nz, Nt) radial index grid.

        Returns float64 array of shape (Nz, Nt) with NaN where the mesh does not cover.
        """
        from scipy.interpolate import LinearNDInterpolator

        v = mesh.valid
        xs = mesh.x[v][::stride].astype(np.float64)
        ys = mesh.y[v][::stride].astype(np.float64)
        zs = mesh.z[v][::stride].astype(np.float64)

        z_min, z_max = self.z_coords[0] - 20.0, self.z_coords[-1] + 20.0
        keep = (zs >= z_min) & (zs <= z_max)
        if not np.any(keep):
            return np.full((self.z_coords.size, self.theta_coords.size), np.nan, dtype=np.float64)

        zz, tt, rr = self.from_zyx(zs[keep], ys[keep], xs[keep], theta_ref=self.theta_ref)
        t_pad = 0.05
        keep_t = (tt >= self.theta_coords[0] - t_pad) & (tt <= self.theta_coords[-1] + t_pad)
        keep_r = (rr >= self.r_coords[0] - 10.0) & (rr <= self.r_coords[-1] + 10.0)
        keep2 = keep_t & keep_r
        if np.count_nonzero(keep2) < 4:
            return np.full((self.z_coords.size, self.theta_coords.size), np.nan, dtype=np.float64)

        # Normalize (z, theta) to comparable scale for stable Delaunay triangulation
        z_scale = max(float(self.z_coords[-1] - self.z_coords[0]), 1.0)
        t_scale = max(float(self.theta_coords[-1] - self.theta_coords[0]), 1e-6)
        pts = np.column_stack([(zz[keep2] - self.z_coords[0]) / z_scale, (tt[keep2] - self.theta_coords[0]) / t_scale])
        vals = self.r_world_to_index(rr[keep2])

        interp = LinearNDInterpolator(pts, vals, fill_value=np.nan)
        ZG, TG = np.meshgrid(
            (self.z_coords - self.z_coords[0]) / z_scale,
            (self.theta_coords - self.theta_coords[0]) / t_scale,
            indexing="ij",
        )
        return interp(ZG, TG).astype(np.float64)
