"""Unit tests for sheetlock v0.4.0: per-pair d_max, PyMaxflow BK, vc_reader contract, surface volumes, robust_mad."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from sheetlock.cylindrical import CylindricalFrame
from sheetlock.io_s3 import read_tifxyz, validate_tifxyz_vc_reader, write_tifxyz
from sheetlock.solver import (
    _solve_mincut_graph,
    infer_pair_d_max,
    project_separated_sheets,
    solve_multilayer_3d,
)
from sheetlock.surface_volume import render_surface_volume_cyl, write_surface_volume_ome_zarr


def test_per_pair_dmax_void_preservation() -> None:
    """Adaptive per-pair d_max preserves a wide 90-vx physical void without pulling wraps across it."""
    Nz, Nt, Nr = 8, 64, 160
    rs = np.arange(Nr, dtype=np.float64)
    # 4 wraps with a 90-vx void between wrap 1 (r=30) and wrap 2 (r=120)
    true_r = np.array([15.0, 30.0, 120.0, 136.0])
    energy = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for k, rk in enumerate(true_r):
        energy += 0.9 * np.exp(-0.5 * ((rs[None, None, :] - rk) / 1.5) ** 2)

    seed = np.repeat(true_r[:, None], Nz, axis=1)
    d_max_pair = infer_pair_d_max(seed, base_d_max=25)
    assert d_max_pair.tolist() == [25, 130, 25]

    # Scalar d_max=25 CANNOT keep wrap 1 and wrap 2 separated by 90 vx without shifting them
    sol_scalar = solve_multilayer_3d(
        energy, K=4, d_min=8, d_max=25, seed_r_kz=seed, seed_t=0,
        delta_theta=1, delta_z=1, refine_iters=20,
    )
    sol_pair = solve_multilayer_3d(
        energy, K=4, d_min=8, d_max=d_max_pair, seed_r_kz=seed, seed_t=0,
        delta_theta=1, delta_z=1, refine_iters=20,
    )
    err_scalar = float(np.mean(np.abs(sol_scalar - true_r[:, None, None])))
    err_pair = float(np.mean(np.abs(sol_pair - true_r[:, None, None])))
    assert err_pair < 0.5, f"Expected adaptive pair d_max MAE < 0.5 vx, got {err_pair:.3f}"
    assert err_scalar > 10.0, f"Expected scalar d_max=25 to distort wide void, got {err_scalar:.3f}"
    assert float(np.min(np.diff(sol_pair, axis=0))) >= 8.0 - 1e-4


def test_project_separated_sheets_heterogeneous_bounds() -> None:
    """Exact projection respects heterogeneous per-pair [d_min[k], d_max[k]] intervals."""
    raw = np.array([[[10.0]], [[12.0]], [[110.0]], [[112.0]]])  # (4, 1, 1)
    d_min = np.array([5.0, 50.0, 6.0])
    d_max = np.array([15.0, 90.0, 14.0])
    proj = project_separated_sheets(raw, d_min=d_min, d_max=d_max)
    gaps = np.diff(proj[:, 0, 0])
    assert np.all(gaps >= d_min - 1e-5)
    assert np.all(gaps <= d_max + 1e-5)


def test_maxflow_bk_matches_scipy_exact() -> None:
    """C++ Boykov-Kolmogorov backend returns the exact same minimum-cut objective as scipy."""
    rng = np.random.default_rng(123)
    cost = rng.standard_normal((4, 5, 10, 20))
    cs = 256
    lam_t, lam_z = 0.2, 0.3

    sol_mf = _solve_mincut_graph(
        cost, d_min=[3, 5, 3], d_max=[8, 12, 7],
        delta_t=2, lam_t=lam_t, delta_z=1, lam_z=lam_z, cost_scale=cs, backend="maxflow",
    )
    sol_sc = _solve_mincut_graph(
        cost, d_min=[3, 5, 3], d_max=[8, 12, 7],
        delta_t=2, lam_t=lam_t, delta_z=1, lam_z=lam_z, cost_scale=cs, backend="scipy",
    )

    def _obj(sol: np.ndarray) -> int:
        w = np.rint(cs * (cost[..., 1:] - cost[..., :-1])).astype(np.int64)
        data = 0
        for k in range(sol.shape[0]):
            for z in range(sol.shape[1]):
                for t in range(sol.shape[2]):
                    b = int(sol[k, z, t])
                    if b > 0:
                        data += int(np.sum(w[k, z, t, :b]))
        st = int(round(cs * lam_t)) * int(np.sum(np.abs(np.diff(sol, axis=2))))
        sz = int(round(cs * lam_z)) * int(np.sum(np.abs(np.diff(sol, axis=1))))
        return data + st + sz

    assert _obj(sol_mf) == _obj(sol_sc)
    gaps = np.diff(sol_mf, axis=0)
    assert np.all(gaps >= np.array([3, 5, 3])[:, None, None])
    assert np.all(gaps <= np.array([8, 12, 7])[:, None, None])


def test_vc_reader_tifxyz_contract_and_scale_check(tmp_path: Path) -> None:
    """Exported tifxyz passes strict vc_reader checks (scale dev < 2%, area, mask.tif) and rejects tampering."""
    frame = CylindricalFrame(
        center_xy_fn=lambda z: (np.full_like(z, 200.0), np.full_like(z, 200.0)),
        z_coords=np.arange(100.0, 200.0, 1.0),
        theta_coords=np.linspace(0.2, 0.8, 120),
        r_coords=np.arange(100.0, 140.0, 1.0),
    )
    r_idx = np.full((100, 120), 20.0)
    x, y, z, scale = frame.surface_to_tifxyz_grid(r_idx, grid_step_vx=10.0)
    d = write_tifxyz(tmp_path / "clean.tifxyz", x, y, z, scale=scale, compression="deflate")

    report = validate_tifxyz_vc_reader(d, max_scale_dev=0.02)
    assert report["valid"], f"Expected valid tifxyz, got errors: {report['errors']}"
    assert report["has_mask"] is True
    assert abs(report["scale_dev_col"]) < 0.02
    assert abs(report["scale_dev_row"]) < 0.02
    assert report["area"] > 0.0
    assert read_tifxyz(d).valid.all()

    # Tamper scale by 2x -> validator must fail
    meta_path = d / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["scale"] = [meta["scale"][0] * 2.0, meta["scale"][1]]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    bad = validate_tifxyz_vc_reader(d, max_scale_dev=0.05)
    assert not bad["valid"]
    assert any("checkScale" in e for e in bad["errors"])


def test_surface_volume_renderer_and_ome_zarr(tmp_path: Path) -> None:
    """Normal-offset cylindrical surface volume peaks at middle slice D//2 and writes valid OME-Zarr v2."""
    Z, Y, X = 40, 120, 120
    zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing="ij")
    rr = np.hypot(xx - 60.0, yy - 60.0)
    # Bright synthetic cylindrical papyrus sheet centered at r = 35.0
    vol = np.clip(np.rint(220.0 * np.exp(-0.5 * ((rr - 35.0) / 1.8) ** 2)), 0, 255).astype(np.uint8)

    frame = CylindricalFrame(
        center_xy_fn=lambda z: (np.full_like(z, 60.0), np.full_like(z, 60.0)),
        z_coords=np.arange(8.0, 32.0, 1.0),
        theta_coords=np.linspace(0.0, 0.9, 32),
        r_coords=np.arange(20.0, 50.0, 1.0),
    )
    r_idx = np.full((24, 32), 15.0)  # r = 20 + 15 = 35.0
    sv = render_surface_volume_cyl(vol, frame, r_idx, origin_zyx=(0, 0, 0), num_slices=27, slice_step=1.0)
    assert sv.dtype == np.uint8
    assert sv.shape[0] == 27
    layer_means = sv.mean(axis=(1, 2))
    assert int(np.argmax(layer_means)) == 13, f"Expected peak at middle slice 13, got {np.argmax(layer_means)}"
    assert layer_means[13] > 200.0 and layer_means[0] < 10.0

    zarr_dir = write_surface_volume_ome_zarr(tmp_path / "sv.zarr", sv, voxel_um=9.362, slice_step=1.0)
    grp = zarr.open_group(str(zarr_dir), mode="r")
    assert "0" in grp
    arr = np.asarray(grp["0"])
    assert np.array_equal(arr, sv)
    attrs = json.loads((zarr_dir / ".zattrs").read_text(encoding="utf-8"))
    assert attrs["num_slices"] == 27
    assert attrs["note_axes_order"].startswith("ZYX")


def test_robust_mad_normalization_exact() -> None:
    """robust_mad_normalize matches vc_reader normalization.hpp (clip p1-p99, median center, 1.4826*MAD)."""
    from sheetlock.ink_eval import robust_mad_normalize

    rng = np.random.default_rng(7)
    patch = rng.normal(loc=100.0, scale=15.0, size=(17, 32, 32)).astype(np.float32)
    # Inject extreme outliers clipped at p1/p99
    patch[0, 0, 0] = -500.0
    patch[0, 0, 1] = 1000.0

    got = robust_mad_normalize(patch, p_lo=1.0, p_hi=99.0)
    flat = patch.reshape(-1).astype(np.float64)
    lo, hi = np.percentile(flat, [1.0, 99.0])
    clipped = np.clip(flat, lo, hi)
    med = np.median(clipped)
    mad = np.median(np.abs(clipped - med))
    expected = ((clipped - med) / (1.4826 * mad)).astype(np.float32).reshape(patch.shape)

    assert np.allclose(got, expected, atol=1e-6)
    assert abs(float(np.median(got))) < 1e-5
    # Constant patch must return all zeros safely without NaN/Inf
    const_out = robust_mad_normalize(np.full((4, 8, 8), 42.0, dtype=np.float32))
    assert np.all(const_out == 0.0) and np.all(np.isfinite(const_out))
