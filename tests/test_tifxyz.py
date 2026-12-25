import numpy as np

from sheetlock.io_s3 import read_tifxyz, write_tifxyz


def test_tifxyz_roundtrip(tmp_path):
    x = np.linspace(100.0, 200.0, 20, dtype=np.float32)[None, :].repeat(12, axis=0)
    y = np.linspace(300.0, 400.0, 12, dtype=np.float32)[:, None].repeat(20, axis=1)
    z = np.full((12, 20), 500.0, dtype=np.float32)
    valid = np.ones((12, 20), dtype=bool)
    valid[0, 0] = False
    valid[5, 7] = False

    out = write_tifxyz(tmp_path / "demo.tifxyz", x, y, z, valid=valid, scale=(0.05, 0.05), uuid_str="test-uuid")
    mesh = read_tifxyz(out)

    assert mesh.x.shape == (12, 20)
    assert np.array_equal(mesh.valid, valid)
    assert np.allclose(mesh.x[valid], x[valid])
    assert np.allclose(mesh.y[valid], y[valid])
    assert np.allclose(mesh.z[valid], z[valid])
    assert mesh.x[0, 0] == -1.0
    assert mesh.meta["format"] == "tifxyz"
    assert mesh.meta["uuid"] == "test-uuid"
    assert mesh.meta["area_vx2"] > 0.0
