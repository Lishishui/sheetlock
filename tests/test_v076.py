"""Regression tests for sheetlock v0.7.6 (PHerc. 0211 W6 candidate mesh & verification artifacts)."""

from __future__ import annotations

import json
from pathlib import Path

from sheetlock.io_s3 import validate_tifxyz_vc_reader

ROOT = Path(__file__).resolve().parents[1]


def test_pherc0211_w6_candidate_mesh_valid_rfc4122():
    cand = ROOT / "docs" / "candidates" / "PHerc0211_W6_extended.tifxyz"
    assert cand.is_dir(), f"Missing candidate mesh: {cand}"
    rep = validate_tifxyz_vc_reader(cand, require_rfc4122_uuid=True, max_scale_dev=0.02)
    assert rep["valid"] is True, rep["errors"]
    assert rep["uuid_rfc4122"] is True
    assert rep["warnings"] == []


def test_pherc0211_w6_verify_json_matches_candidate():
    res_p = ROOT / "benchmarks" / "results_pherc0211_w6_verify.json"
    cand = ROOT / "docs" / "candidates" / "PHerc0211_W6_extended.tifxyz"
    data = json.loads(res_p.read_text(encoding="utf-8"))
    meta = json.loads((cand / "meta.json").read_text(encoding="utf-8"))
    assert data["crossings"] == 0
    assert data["exported_w6_extended"]["uuid"] == meta["uuid"]
    assert data["exported_w6_extended"]["vc_reader_audit_strict"]["valid"] is True
    assert data["exported_w6_extended"]["vc_reader_audit_strict"]["uuid_rfc4122"] is True
