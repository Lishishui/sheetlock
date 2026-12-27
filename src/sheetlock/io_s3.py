"""Direct HTTPS chunked S3 Zarr v2 reader, umbilicus loader, and tifxyz I/O."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import uuid as uuid_lib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numcodecs
import numpy as np
import requests
import tifffile
from scipy.interpolate import interp1d

DEFAULT_S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data_cache"


def _build_session() -> requests.Session:
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = _build_session()
        _THREAD_LOCAL.session = sess
    return sess


def fetch_url_bytes(
    url: str,
    cache_path: Optional[Path] = None,
    timeout: float = 30.0,
    retries: int = 4,
    allow_404: bool = False,
) -> Optional[bytes]:
    """Download URL bytes with disk caching and exponential-backoff retries."""
    if cache_path is not None and cache_path.is_file():
        return cache_path.read_bytes()

    if cache_path is not None:
        sentinel = cache_path.with_suffix(cache_path.suffix + ".404")
        if allow_404 and sentinel.is_file():
            return None

    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            resp = _get_session().get(url, timeout=timeout)
            if resp.status_code == 404:
                if allow_404:
                    if cache_path is not None:
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        cache_path.with_suffix(cache_path.suffix + ".404").write_bytes(b"")
                    return None
                raise FileNotFoundError(f"404 Not Found: {url}")
            resp.raise_for_status()
            data = resp.content
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(cache_path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
                tmp.write_bytes(data)
                os.replace(tmp, cache_path)
            return data
        except FileNotFoundError:
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(4.0, 0.5 * (2**attempt)))
    raise RuntimeError(f"Failed to fetch {url} after {retries} retries: {last_err}")


def _key_to_cache_path(key_or_url: str, cache_dir: Path) -> Path:
    if key_or_url.startswith(("http://", "https://")):
        parsed = urlparse(key_or_url)
        rel = parsed.path.lstrip("/")
    else:
        rel = key_or_url.lstrip("/")
    return cache_dir / Path(*rel.split("/"))


class S3ZarrVolume:
    """Read-only chunked Zarr v2 reader over HTTPS with local disk cache.

    Supports uncompressed arrays and Blosc-compressed arrays (e.g. zstd).
    """

    def __init__(
        self,
        prefix_or_url: str,
        cache_dir: Optional[Path] = None,
        max_workers: int = 8,
        timeout: float = 30.0,
    ) -> None:
        if prefix_or_url.startswith(("http://", "https://")):
            self.base_url = prefix_or_url.rstrip("/")
        else:
            self.base_url = f"{DEFAULT_S3_BASE}/{prefix_or_url.strip('/')}"
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self.max_workers = int(max_workers)
        self.timeout = float(timeout)

        meta_url = f"{self.base_url}/.zarray"
        meta_bytes = fetch_url_bytes(meta_url, _key_to_cache_path(meta_url, self.cache_dir), timeout=self.timeout)
        assert meta_bytes is not None
        self.meta = json.loads(meta_bytes.decode("utf-8"))
        if self.meta.get("zarr_format") != 2:
            raise ValueError(f"Only Zarr v2 is supported, got format={self.meta.get('zarr_format')}")
        if self.meta.get("order", "C") != "C":
            raise ValueError(f"Only C-order arrays are supported, got order={self.meta.get('order')}")

        self.shape: Tuple[int, int, int] = tuple(int(v) for v in self.meta["shape"])
        self.chunks: Tuple[int, int, int] = tuple(int(v) for v in self.meta["chunks"])
        self.dtype = np.dtype(self.meta["dtype"])
        self.fill_value = self.meta.get("fill_value", 0)
        self.dim_sep = self.meta.get("dimension_separator", ".")

        comp_cfg = self.meta.get("compressor")
        self.compressor = numcodecs.get_codec(comp_cfg) if comp_cfg is not None else None
        filters_cfg = self.meta.get("filters") or []
        self.filters = [numcodecs.get_codec(fc) for fc in filters_cfg]

    def _chunk_key(self, cz: int, cy: int, cx: int) -> str:
        return self.dim_sep.join((str(cz), str(cy), str(cx)))

    def _read_chunk(self, cz: int, cy: int, cx: int) -> np.ndarray:
        c_shape = self.chunks
        key = self._chunk_key(cz, cy, cx)
        url = f"{self.base_url}/{key}"
        cache_path = _key_to_cache_path(url, self.cache_dir)
        raw = fetch_url_bytes(url, cache_path=cache_path, timeout=self.timeout, allow_404=True)
        if raw is None:
            return np.full(c_shape, self.fill_value, dtype=self.dtype)
        buf = raw
        if self.compressor is not None:
            buf = self.compressor.decode(buf)
        for flt in reversed(self.filters):
            buf = flt.decode(buf)
        arr = np.frombuffer(buf, dtype=self.dtype)
        expected = math.prod(c_shape)
        if arr.size != expected:
            raise ValueError(f"Chunk {url} decoded to {arr.size} elements, expected {expected}")
        return arr.reshape(c_shape)

    def read_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Read half-open box [z0:z1, y0:y1, x0:x1], zero/fill-padding out-of-bounds."""
        Z, Y, X = self.shape
        cz_s, cy_s, cx_s = self.chunks
        out = np.full((z1 - z0, y1 - y0, x1 - x0), self.fill_value, dtype=self.dtype)

        vz0, vz1 = max(0, z0), min(Z, z1)
        vy0, vy1 = max(0, y0), min(Y, y1)
        vx0, vx1 = max(0, x0), min(X, x1)
        if vz0 >= vz1 or vy0 >= vy1 or vx0 >= vx1:
            return out

        coords = [
            (cz, cy, cx)
            for cz in range(vz0 // cz_s, (vz1 - 1) // cz_s + 1)
            for cy in range(vy0 // cy_s, (vy1 - 1) // cy_s + 1)
            for cx in range(vx0 // cx_s, (vx1 - 1) // cx_s + 1)
        ]

        def _fetch(triple: Tuple[int, int, int]):
            cz, cy, cx = triple
            return triple, self._read_chunk(cz, cy, cx)

        if len(coords) <= 1 or self.max_workers <= 1:
            results = [_fetch(c) for c in coords]
        else:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(coords))) as ex:
                results = list(ex.map(_fetch, coords))

        for (cz, cy, cx), chunk in results:
            gz0, gy0, gx0 = cz * cz_s, cy * cy_s, cx * cx_s
            gz1, gy1, gx1 = gz0 + cz_s, gy0 + cy_s, gx0 + cx_s

            iz0, iz1 = max(vz0, gz0), min(vz1, gz1)
            iy0, iy1 = max(vy0, gy0), min(vy1, gy1)
            ix0, ix1 = max(vx0, gx0), min(vx1, gx1)

            out[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = chunk[
                iz0 - gz0 : iz1 - gz0, iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0
            ]
        return out


@dataclass
class Umbilicus:
    """Piecewise-linear scroll centerline interpolator (clamped at endpoints like VC3D)."""

    zs: np.ndarray
    xs: np.ndarray
    ys: np.ndarray

    def center_xy(self, z: np.ndarray | float) -> Tuple[np.ndarray, np.ndarray]:
        z_arr = np.asarray(z, dtype=np.float64)
        z_clamped = np.clip(z_arr, self.zs[0], self.zs[-1])
        if self.zs.size == 1:
            return np.full_like(z_arr, self.xs[0]), np.full_like(z_arr, self.ys[0])
        fx = interp1d(self.zs, self.xs, kind="linear", assume_sorted=True)
        fy = interp1d(self.zs, self.ys, kind="linear", assume_sorted=True)
        cx = fx(z_clamped)
        cy = fy(z_clamped)
        if np.ndim(z) == 0:
            return float(cx), float(cy)
        return cx, cy


def load_umbilicus(
    path_or_url: str | Path,
    scale: float = 1.0,
    cache_dir: Optional[Path] = None,
) -> Umbilicus:
    """Load VC3D umbilicus JSON from local path, S3 key, or HTTPS URL."""
    s = str(path_or_url)
    p = Path(s)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        url = s if s.startswith(("http://", "https://")) else f"{DEFAULT_S3_BASE}/{s.lstrip('/')}"
        cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        raw = fetch_url_bytes(url, _key_to_cache_path(url, cdir))
        assert raw is not None
        data = json.loads(raw.decode("utf-8"))

    pts = data["control_points"]
    pts_sorted = sorted(pts, key=lambda d: float(d["z"]))
    zs = np.array([float(d["z"]) * scale for d in pts_sorted], dtype=np.float64)
    xs = np.array([float(d["x"]) * scale for d in pts_sorted], dtype=np.float64)
    ys = np.array([float(d["y"]) * scale for d in pts_sorted], dtype=np.float64)
    return Umbilicus(zs=zs, xs=xs, ys=ys)


def transform_umbilicus_points(
    control_points,
    transformation_matrix,
) -> Umbilicus:
    """Apply an official 3x4 affine transformation matrix to umbilicus control points."""
    M = np.asarray(transformation_matrix, dtype=np.float64)
    if M.shape != (3, 4):
        raise ValueError(f"Expected 3x4 transformation_matrix, got {M.shape}")
    pts = np.array(
        [[float(p["x"]), float(p["y"]), float(p["z"]), 1.0] for p in control_points],
        dtype=np.float64,
    )
    out = pts @ M.T  # (N, 3): x, y, z
    order = np.argsort(out[:, 2])
    out = out[order]
    return Umbilicus(zs=out[:, 2], xs=out[:, 0], ys=out[:, 1])


def load_transformed_umbilicus(
    umbilicus_key_or_url: str | Path,
    transform_key_or_url: str | Path,
    cache_dir: Optional[Path] = None,
) -> Umbilicus:
    """Load an official S3 umbilicus JSON and map it through an official transform.json."""
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR

    def _read_json(src: str | Path) -> dict:
        s = str(src)
        p = Path(s)
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
        url = s if s.startswith(("http://", "https://")) else f"{DEFAULT_S3_BASE}/{s.lstrip('/')}"
        raw = fetch_url_bytes(url, _key_to_cache_path(url, cdir))
        assert raw is not None
        return json.loads(raw.decode("utf-8"))

    umb_doc = _read_json(umbilicus_key_or_url)
    tf_doc = _read_json(transform_key_or_url)
    return transform_umbilicus_points(umb_doc["control_points"], tf_doc["transformation_matrix"])


@dataclass
class TifxyzMesh:
    """Quad-mesh grid in VC3D tifxyz format."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    valid: np.ndarray
    scale: Tuple[float, float]
    meta: dict


def download_tifxyz(
    prefix_or_url: str,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Download meta.json, x.tif, y.tif, z.tif (and mask.tif if present) into cache."""
    base_url = (
        prefix_or_url.rstrip("/")
        if prefix_or_url.startswith(("http://", "https://"))
        else f"{DEFAULT_S3_BASE}/{prefix_or_url.strip('/')}"
    )
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    out_dir = _key_to_cache_path(base_url, cdir)
    for fname in ("meta.json", "x.tif", "y.tif", "z.tif"):
        url = f"{base_url}/{fname}"
        fetch_url_bytes(url, out_dir / fname)
    # Optional mask.tif
    fetch_url_bytes(f"{base_url}/mask.tif", out_dir / "mask.tif", allow_404=True)
    return out_dir


def read_tifxyz(mesh_dir: str | Path) -> TifxyzMesh:
    """Read a local VC3D tifxyz directory."""
    d = Path(mesh_dir)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    x = tifffile.imread(d / "x.tif").astype(np.float32, copy=False)
    y = tifffile.imread(d / "y.tif").astype(np.float32, copy=False)
    z = tifffile.imread(d / "z.tif").astype(np.float32, copy=False)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x >= 0.0) & (y >= 0.0) & (z >= 0.0)
    mask_path = d / "mask.tif"
    if mask_path.is_file():
        m = tifffile.imread(mask_path)
        if m.shape == valid.shape:
            valid &= m > 0
    # Exclude exact (0, 0, 0) placeholders sometimes used in older meshes
    valid &= ~((x == 0.0) & (y == 0.0) & (z == 0.0))
    scale_raw = meta.get("scale", [0.05, 0.05])
    scale = (float(scale_raw[0]), float(scale_raw[1]))
    return TifxyzMesh(x=x, y=y, z=z, valid=valid, scale=scale, meta=meta)


def write_tifxyz(
    out_dir: str | Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    valid: Optional[np.ndarray] = None,
    scale: Sequence[float] = (0.05, 0.05),
    uuid_str: Optional[str] = None,
    compression: Optional[str] = "deflate",
    write_mask: bool = True,
) -> Path:
    """Write a VC3D/vc_reader-compatible tifxyz directory (float32 x/y/z TIFFs + mask.tif + meta.json)."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    x_arr = np.asarray(x, dtype=np.float32).copy()
    y_arr = np.asarray(y, dtype=np.float32).copy()
    z_arr = np.asarray(z, dtype=np.float32).copy()
    if x_arr.shape != y_arr.shape or x_arr.shape != z_arr.shape or x_arr.ndim != 2:
        raise ValueError(f"Expected matching 2D arrays, got {x_arr.shape}, {y_arr.shape}, {z_arr.shape}")

    if valid is None:
        v = np.isfinite(x_arr) & np.isfinite(y_arr) & np.isfinite(z_arr) & (x_arr >= 0.0) & (y_arr >= 0.0) & (z_arr >= 0.0)
    else:
        v = np.asarray(valid, dtype=bool)
        if v.shape != x_arr.shape:
            raise ValueError(f"valid mask shape {v.shape} does not match grid {x_arr.shape}")

    x_arr[~v] = -1.0
    y_arr[~v] = -1.0
    z_arr[~v] = -1.0

    tifffile.imwrite(d / "x.tif", x_arr, compression=compression)
    tifffile.imwrite(d / "y.tif", y_arr, compression=compression)
    tifffile.imwrite(d / "z.tif", z_arr, compression=compression)
    if write_mask:
        tifffile.imwrite(d / "mask.tif", (v.astype(np.uint8) * 255), compression=compression)

    if np.any(v):
        bbox = [
            [float(x_arr[v].min()), float(y_arr[v].min()), float(z_arr[v].min())],
            [float(x_arr[v].max()), float(y_arr[v].max()), float(z_arr[v].max())],
        ]
        # Approximate quad surface area in vx^2
        du_x = x_arr[:-1, 1:] - x_arr[:-1, :-1]
        du_y = y_arr[:-1, 1:] - y_arr[:-1, :-1]
        du_z = z_arr[:-1, 1:] - z_arr[:-1, :-1]
        dv_x = x_arr[1:, :-1] - x_arr[:-1, :-1]
        dv_y = y_arr[1:, :-1] - y_arr[:-1, :-1]
        dv_z = z_arr[1:, :-1] - z_arr[:-1, :-1]
        cx = du_y * dv_z - du_z * dv_y
        cy = du_z * dv_x - du_x * dv_z
        cz = du_x * dv_y - du_y * dv_x
        cell_valid = v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1] & v[1:, 1:]
        area_vx2 = float(np.sqrt(cx * cx + cy * cy + cz * cz)[cell_valid].sum())
    else:
        bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        area_vx2 = 0.0

    sx, sy = float(scale[0]), float(scale[1])
    if not (math.isfinite(sx) and math.isfinite(sy) and sx > 0.0 and sy > 0.0):
        raise ValueError(f"tifxyz scale must contain two positive finite numbers, got {scale}")

    meta = {
        "area": area_vx2,
        "area_vx2": area_vx2,
        "bbox": bbox,
        "format": "tifxyz",
        "scale": [sx, sy],
        "type": "seg",
        "uuid": uuid_str or str(uuid_lib.uuid4()),
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return d


_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def validate_tifxyz_vc_reader(
    mesh_dir: str | Path,
    max_scale_dev: float = 0.05,
    require_rfc4122_uuid: bool = False,
) -> dict:
    """Validate a tifxyz directory against ScrollPrize/villa vc_reader/src/cpp/tifxyz/tifxyz.cpp rules.

    Checks required files, float32 matching 2D grid shapes, optional mask.tif shape,
    meta.json scale [sx, sy] positive & finite, checkScale deviation < max_scale_dev,
    finite non-sentinel bbox, non-negative area, valid_count > 0, and RFC-4122 UUID
    (warning by default so legacy S3 meshes pass, or error when ``require_rfc4122_uuid=True``).
    """
    d = Path(mesh_dir)
    errors = []
    for fname in ("meta.json", "x.tif", "y.tif", "z.tif"):
        if not (d / fname).is_file():
            errors.append(f"missing required file: {fname}")
    if errors:
        return {"valid": False, "path": str(d), "errors": errors}

    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        errors.append("meta.json must be a JSON object")
        return {"valid": False, "path": str(d), "errors": errors}

    x = tifffile.imread(d / "x.tif")
    y = tifffile.imread(d / "y.tif")
    z = tifffile.imread(d / "z.tif")
    for name, arr in (("x.tif", x), ("y.tif", y), ("z.tif", z)):
        if arr.ndim != 2:
            errors.append(f"{name} must be 2D, got shape {arr.shape}")
        if arr.dtype.kind not in ("f", "u", "i"):
            errors.append(f"{name} dtype {arr.dtype} unsupported by vc_reader")
    if not (x.shape == y.shape == z.shape):
        errors.append(f"shape mismatch: x={x.shape}, y={y.shape}, z={z.shape}")

    xf = x.astype(np.float32, copy=False)
    yf = y.astype(np.float32, copy=False)
    zf = z.astype(np.float32, copy=False)
    valid = (
        np.isfinite(xf) & np.isfinite(yf) & np.isfinite(zf)
        & (xf >= 0.0) & (yf >= 0.0) & (zf >= 0.0)
        & ~((xf == 0.0) & (yf == 0.0) & (zf == 0.0))
    )
    has_mask = False
    mask_path = d / "mask.tif"
    if mask_path.is_file():
        has_mask = True
        m = tifffile.imread(mask_path)
        if m.ndim == 3:
            m = m[0]
        if m.shape != valid.shape:
            errors.append(f"mask.tif shape {m.shape} does not match coordinate grid {valid.shape}")
        else:
            valid &= (m > 0)

    valid_count = int(valid.sum())
    if valid_count == 0:
        errors.append("no valid vertices in surface")

    scale_raw = meta.get("scale")
    scale_x = scale_y = float("nan")
    if (
        not isinstance(scale_raw, list)
        or len(scale_raw) != 2
        or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0.0 for v in scale_raw)
    ):
        errors.append(f"scale must contain two positive finite numbers [scale_x, scale_y], got {scale_raw!r}")
    else:
        scale_x, scale_y = float(scale_raw[0]), float(scale_raw[1])

    # vc_reader checkScale(): measured_spacing * scale - 1 (row -> scale_y, col -> scale_x)
    dev_row = float("nan")
    dev_col = float("nan")
    if xf.ndim == 2 and valid_count > 0 and math.isfinite(scale_x) and math.isfinite(scale_y):
        if xf.shape[0] > 1:
            vr = valid[:-1, :] & valid[1:, :]
            if np.any(vr):
                dr = np.sqrt((xf[1:] - xf[:-1]) ** 2 + (yf[1:] - yf[:-1]) ** 2 + (zf[1:] - zf[:-1]) ** 2)[vr]
                dev_row = float(np.median(dr) * scale_y - 1.0)
                if abs(dev_row) > max_scale_dev:
                    errors.append(f"row checkScale deviation {dev_row:+.4f} exceeds ±{max_scale_dev}")
        if xf.shape[1] > 1:
            vc = valid[:, :-1] & valid[:, 1:]
            if np.any(vc):
                dc = np.sqrt((xf[:, 1:] - xf[:, :-1]) ** 2 + (yf[:, 1:] - yf[:, :-1]) ** 2 + (zf[:, 1:] - zf[:, :-1]) ** 2)[vc]
                dev_col = float(np.median(dc) * scale_x - 1.0)
                if abs(dev_col) > max_scale_dev:
                    errors.append(f"col checkScale deviation {dev_col:+.4f} exceeds ±{max_scale_dev}")

    bbox = meta.get("bbox")
    if (
        not isinstance(bbox, list)
        or len(bbox) != 2
        or not all(isinstance(pt, list) and len(pt) == 3 for pt in bbox)
    ):
        errors.append(f"bbox must be 2x3 list, got {bbox!r}")
    else:
        flat_b = [float(v) for pt in bbox for v in pt]
        if not all(math.isfinite(v) for v in flat_b):
            errors.append(f"bbox contains non-finite value: {bbox!r}")
        if any(v == -1.0 for v in flat_b):
            errors.append(f"bbox contains -1.0 missing sentinel: {bbox!r}")

    area = meta.get("area", meta.get("area_vx2"))
    if area is None or not isinstance(area, (int, float)) or not math.isfinite(float(area)) or float(area) < 0.0:
        errors.append(f"meta.json 'area' must be a non-negative finite number, got {area!r}")

    warnings = []
    raw_uuid = meta.get("uuid")
    uuid_rfc4122 = isinstance(raw_uuid, str) and bool(_UUID_RE.match(raw_uuid))
    if not uuid_rfc4122:
        msg = (
            f"uuid {raw_uuid!r} is not RFC-4122; C++ vc_object_store requires a canonical UUID "
            "(or --derive-uuids at ingest)"
        )
        if require_rfc4122_uuid:
            errors.append(msg)
        else:
            warnings.append(msg)

    return {
        "valid": len(errors) == 0,
        "path": str(d),
        "shape": list(xf.shape),
        "dtype": str(x.dtype),
        "has_mask": has_mask,
        "valid_count": valid_count,
        "scale_xy": [scale_x, scale_y],
        "scale_dev_col": round(dev_col, 5) if math.isfinite(dev_col) else None,
        "scale_dev_row": round(dev_row, 5) if math.isfinite(dev_row) else None,
        "area": float(area) if area is not None and math.isfinite(float(area)) else None,
        "uuid": raw_uuid,
        "uuid_rfc4122": uuid_rfc4122,
        "format": meta.get("format"),
        "type": meta.get("type"),
        "warnings": warnings,
        "errors": errors,
    }
