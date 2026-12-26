"""v0.7.1 regression tests: RFC-4122 UUID, return_lag, streaming tear mask & unseeded wrap tracking."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from sheetlock.cylindrical import CylindricalFrame
from sheetlock.energy import build_sheet_energy, compute_ct_sheetness, estimate_ct_surface_lag
from sheetlock.io_s3 import validate_tifxyz_vc_reader, write_tifxyz
from sheetlock.solver import solve_tiled_z_3d

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def test_write_tifxyz_emits_rfc4122_uuid(tmp_path: Path):
    yy, xx = np.meshgrid(np.linspace(100.0, 200.0, 6), np.linspace(50.0, 150.0, 6), indexing="ij")
    zz = np.full_like(xx, 42.0)
    d = write_tifxyz(tmp_path / "sample.tifxyz", xx, yy, zz, scale=(0.05, 0.05))
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    assert _UUID_RE.match(meta["uuid"]), f"Expected RFC-4122 UUID, got {meta['uuid']!r}"
    rep = validate_tifxyz_vc_reader(d)
    assert rep["valid"] is True, rep["errors"]


def test_build_sheet_energy_return_lag_matches_estimator():
    rng = np.random.default_rng(7)
    Nz, Nt, Nr = 8, 32, 48
    r = np.arange(Nr, dtype=np.float32)[None, None, :]
    ct = 20.0 + 180.0 * np.exp(-0.5 * ((r - 24.0) / 1.5) ** 2) + rng.normal(0.0, 2.0, (Nz, Nt, Nr)).astype(np.float32)
    sf = np.exp(-0.5 * ((r - 22.5) / 1.5) ** 2).astype(np.float32)
    sf = np.broadcast_to(sf, (Nz, Nt, Nr)).copy()

    e_only = build_sheet_energy(ct, sf, align_ct_lag=True)
    e_ret, lag = build_sheet_energy(ct, sf, align_ct_lag=True, return_lag=True)
    np.testing.assert_array_equal(e_only, e_ret)
    assert lag > 0.5 and lag < 2.5

    _, lag0 = build_sheet_energy(ct, None, return_lag=True)
    assert lag0 == 0.0


def test_solve_tiled_z_streaming_tear_mask_and_unseeded_tracking():
    Nz, Nt, Nr = 40, 48, 64
    r_grid = np.arange(Nr, dtype=np.float64)[None, None, :]
    # Gentle tilted wrap stack (shifts +5 vx across Z)
    z_shift = np.linspace(0.0, 5.0, Nz)[:, None, None]
    centers = (18.0, 32.0, 46.0)
    ct = np.full((Nz, Nt, Nr), 15.0, dtype=np.float32)
    sf = np.zeros((Nz, Nt, Nr), dtype=np.float32)
    for c in centers:
        b = np.exp(-0.5 * ((r_grid - (c + z_shift)) / 1.4) ** 2).astype(np.float32)
        sf = np.maximum(sf, b)
        ct += 160.0 * b

    # Carve a real physical air tear across middle sheet (k=1) in tile 2
    ct[22:32, 16:32, :] = 0.0
    sf[22:32, 16:32, :] = 0.0

    frame = CylindricalFrame(
        center_xy_fn=lambda z: (np.zeros_like(z), np.zeros_like(z)),
        z_coords=np.arange(Nz, dtype=np.float64),
        theta_coords=np.linspace(0.0, 0.4, Nt),
        r_coords=np.arange(Nr, dtype=np.float64),
    )
    vm = np.ones((3, Nz, Nt), dtype=bool)
    r_sol, stats = solve_tiled_z_3d(
        ct, sf, frame, K=3, d_min=8, d_max=22,
        tile_z=16, overlap_z=4, seed_r_kz=None, out_valid_mask_kzt=vm,
    )
    assert stats["num_tiles"] >= 3
    assert np.all(np.diff(r_sol, axis=0) >= 8.0 - 1e-4)
    # Unseeded streaming must stay locked onto the 3 tilted sheets (not jump wraps!)
    assert abs(float(r_sol[0, -1, 0]) - (18.0 + 5.0)) < 2.0
    assert abs(float(r_sol[2, -1, 0]) - (46.0 + 5.0)) < 2.0
    # Streaming tear mask must detect the carved air tear interior in tile 2/3
    tear_region = ~vm[1, 26:30, 18:30]
    assert float(tear_region.mean()) > 0.90, f"Expected tear masked, got frac={tear_region.mean():.2f}"
    # Intact area should stay valid
    assert float(vm[0, 2:10, 2:10].mean()) > 0.95
