"""Regression tests for sheetlock v0.7.4 (version sync & RFC-4122 UUID validator)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

import sheetlock
from sheetlock.io_s3 import validate_tifxyz_vc_reader, write_tifxyz


def _make_grid(h: int = 16, w: int = 24, step: float = 20.0):
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32) * step + 100.0,
        np.arange(w, dtype=np.float32) * step + 200.0,
        indexing="ij",
    )
    zz = np.full_like(xx, 500.0)
    scale = (1.0 / step, 1.0 / step)
    return xx, yy, zz, scale


def test_version_matches_pyproject():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    assert m is not None
    assert sheetlock.__version__ == m.group(1)


def test_validate_tifxyz_accepts_intact_and_masked_rfc4122(tmp_path: Path):
    xx, yy, zz, scale = _make_grid()
    mask = np.ones(xx.shape, dtype=bool)
    mask[5:8, 10:15] = False

    p_intact = write_tifxyz(tmp_path / "intact.tifxyz", xx, yy, zz, scale=scale)
    p_masked = write_tifxyz(tmp_path / "masked.tifxyz", xx, yy, zz, valid=mask, scale=scale)

    for p in (p_intact, p_masked):
        rep = validate_tifxyz_vc_reader(p, require_rfc4122_uuid=True)
        assert rep["valid"] is True, rep["errors"]
        assert rep["uuid_rfc4122"] is True
        assert rep["warnings"] == []


def test_validate_tifxyz_flags_legacy_16hex_uuid(tmp_path: Path):
    xx, yy, zz, scale = _make_grid()
    p = write_tifxyz(tmp_path / "legacy.tifxyz", xx, yy, zz, scale=scale, uuid_str="ccd3c78d475d42a0")

    # Default mode preserves backward compatibility with legacy S3 meshes, emitting a warning.
    rep_warn = validate_tifxyz_vc_reader(p, require_rfc4122_uuid=False)
    assert rep_warn["valid"] is True
    assert rep_warn["uuid_rfc4122"] is False
    assert len(rep_warn["warnings"]) == 1
    assert "RFC-4122" in rep_warn["warnings"][0]

    # Strict mode rejects non-RFC-4122 UUIDs (matching compiled C++ vc_object_store).
    rep_strict = validate_tifxyz_vc_reader(p, require_rfc4122_uuid=True)
    assert rep_strict["valid"] is False
    assert rep_strict["uuid_rfc4122"] is False
    assert any("RFC-4122" in e for e in rep_strict["errors"])

    # Also ensure meta.json was read faithfully.
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    assert meta["uuid"] == "ccd3c78d475d42a0"
