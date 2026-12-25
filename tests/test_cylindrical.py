import numpy as np

from sheetlock.cylindrical import CylindricalFrame


def test_cylindrical_roundtrip():
    def center(z):
        z = np.asarray(z, dtype=np.float64)
        return 1000.0 + 0.05 * z, 2000.0 - 0.03 * z

    frame = CylindricalFrame(
        center_xy_fn=center,
        z_coords=np.arange(100.0, 116.0),
        theta_coords=np.linspace(2.6, 3.6, 64),  # wraps across pi cleanly
        r_coords=np.arange(300.0, 360.0),
    )
    z = np.array([102.0, 108.5, 114.0])
    t = np.array([2.7, np.pi, 3.5])
    r = np.array([310.2, 333.7, 355.1])

    zz, yy, xx = frame.to_zyx(z, t, r)
    z2, t2, r2 = frame.from_zyx(zz, yy, xx)

    assert np.allclose(z, z2, atol=1e-9)
    assert np.allclose(t, t2, atol=1e-9)
    assert np.allclose(r, r2, atol=1e-9)
