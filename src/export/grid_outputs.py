"""Exports packed 437x825 uint16 binary grids and Web Mercator (EPSG:3857) PNG overlays."""

from __future__ import annotations

import gzip
import io
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyproj
from PIL import Image

from src.geo_constants import pm25_grid_to_rgba

NODATA_UINT16 = 65535
_TO_WGS84 = pyproj.Transformer.from_crs("EPSG:32647", "EPSG:4326", always_xy=True)
_WGS84_TO_3857 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
_3857_TO_UTM47 = pyproj.Transformer.from_crs("EPSG:3857", "EPSG:32647", always_xy=True)
_3857_TO_WGS84 = pyproj.Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)

SATELLITE_AUX_SPECS: Tuple[Tuple[str, float, float, str], ...] = (
    ("bt_b07", 100.0, 0.0, "K"),
    ("bt_b10", 100.0, 0.0, "K"),
    ("bt_b13", 100.0, 0.0, "K"),
    ("btd_13_07", 100.0, -200.0, "K"),
    ("btd_13_10", 100.0, -200.0, "K"),
    ("btd_13_11", 100.0, -200.0, "K"),
    ("btd_15_13", 100.0, -200.0, "K"),
    ("delta_bt13_rate_per_hour", 100.0, -200.0, "K/h"),
    ("delta_btd15_13_rate_per_hour", 100.0, -200.0, "K/h"),
    ("cloud_occluded_flag", 1.0, 0.0, "flag"),
)

TOPO_AUX_SPECS: Tuple[Tuple[str, float, float, str], ...] = (
    ("elevation_m", 10.0, -100.0, "m"),
    ("tpi_index", 10.0, -1000.0, "m"),
    ("slope_deg", 100.0, 0.0, "deg"),
    ("aspect_sin", 10000.0, -1.0, "ratio"),
    ("aspect_cos", 10000.0, -1.0, "ratio"),
    ("elevation_std", 100.0, 0.0, "m"),
    ("relief_m", 10.0, 0.0, "m"),
    ("dist_coast_km", 10.0, 0.0, "km"),
)


def quantize_to_uint16_raster(
    values: np.ndarray,
    grid_row: np.ndarray,
    grid_col: np.ndarray,
    height: int,
    width: int,
    scale: float = 10.0,
    offset: float = 0.0,
) -> np.ndarray:
    """
    Packs cell vector into a (H, W) uint16 raster where 65535 denotes nodata.
    Supports both non-negative fields (`offset=0.0`) and signed fields (e.g. BTDs/TPI) via
    `q = round((val - offset) * scale)` so frontends decode via `q / scale + offset`.
    """
    raster = np.full((height, width), NODATA_UINT16, dtype=np.uint16)
    vals = np.asarray(values, dtype=np.float32)
    valid = np.isfinite(vals)
    scaled = (vals[valid].astype(np.float64) - float(offset)) * float(scale)
    q = np.clip(np.rint(scaled), 0, NODATA_UINT16 - 1).astype(np.uint16)
    raster[grid_row[valid], grid_col[valid]] = q
    return raster


def _build_specs_from_vectors(
    vectors: Dict[str, np.ndarray],
    spec_table: Sequence[Tuple[str, float, float, str]],
    model_tag: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for name, ch_scale, ch_offset, unit in spec_table:
        vec = vectors.get(name)
        if vec is None:
            continue
        entry: Dict[str, Any] = {
            "name": name,
            "model": model_tag,
            "quantile": None,
            "values": vec,
            "scale": ch_scale,
            "offset": ch_offset,
            "unit": unit,
        }
        if name == "btd_13_07":
            entry["note"] = "raw BT13-BT07 (pre-solar-correction)"
        out.append(entry)
    return out


def build_satellite_aux_channels(sat_vectors: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """Formats Himawari IR bands, BTDs, tendencies, and cloud flag for `pack_grid_channels`."""
    return _build_specs_from_vectors(sat_vectors, SATELLITE_AUX_SPECS, model_tag="satellite")


def _encode_channel_specs(
    ordered_specs: Sequence[Dict[str, Any]],
    grid_row: np.ndarray,
    grid_col: np.ndarray,
    height: int,
    width: int,
) -> Tuple[bytes, List[Dict[str, Any]]]:
    rasters: List[np.ndarray] = []
    channels: List[Dict[str, Any]] = []
    bytes_per_channel = height * width * 2  # uint16

    for idx, spec in enumerate(ordered_specs):
        ch_scale = float(spec["scale"])
        ch_offset = float(spec.get("offset", 0.0))
        rasters.append(
            quantize_to_uint16_raster(
                spec["values"], grid_row, grid_col, height, width, scale=ch_scale, offset=ch_offset
            )
        )
        if "note" in spec:
            entry_note = spec["note"]
        else:
            entry_note = None
        ch_desc = {
            "index": idx,
            "name": spec["name"],
            "model": spec["model"],
            "quantile": spec.get("quantile"),
            "unit": spec.get("unit", "ug/m3"),
            "dtype": "uint16",
            "scale": ch_scale,
            "offset": ch_offset,
            "nodata": NODATA_UINT16,
            "byte_offset": idx * bytes_per_channel,
            "byte_length": bytes_per_channel,
        }
        if entry_note is not None:
            ch_desc["note"] = entry_note
        channels.append(ch_desc)

    stacked = np.stack(rasters, axis=0)  # (C, H, W)
    raw_bytes = np.ascontiguousarray(stacked, dtype="<u2").tobytes()
    return gzip.compress(raw_bytes, compresslevel=6), channels


def pack_static_topo_grid(
    master_grid_df: Any,
    height: int,
    width: int,
) -> Tuple[bytes, List[Dict[str, Any]]]:
    """Packs static 2km DEM/coastline features into `v1/meta/topo_grid_pack.bin.gz` once."""
    grid_row = master_grid_df["grid_row"].to_numpy(dtype=np.int32)
    grid_col = master_grid_df["grid_col"].to_numpy(dtype=np.int32)
    vectors = {
        name: master_grid_df[name].to_numpy(dtype=np.float32)
        for name, _, _, _ in TOPO_AUX_SPECS
        if name in master_grid_df.columns
    }
    specs = _build_specs_from_vectors(vectors, TOPO_AUX_SPECS, model_tag="static_topo")
    return _encode_channel_specs(specs, grid_row, grid_col, height, width)


def pack_grid_channels(
    ensemble_preds: Dict[str, np.ndarray],
    per_model_preds: Dict[str, Dict[str, np.ndarray]],
    grid_row: np.ndarray,
    grid_col: np.ndarray,
    height: int,
    width: int,
    scale: float = 10.0,
    p50_only: bool = False,
    aux_channels: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[bytes, List[Dict[str, Any]]]:
    """
    Packs ensemble + per-model PM2.5 channels (and optional satellite physics channels)
    into one gzipped uint16 binary payload. Returns `(gzip_bytes, channel_descriptors)`.
    """
    ordered_specs: List[Dict[str, Any]] = []

    for q_key in ("p50", "p10", "p90"):
        if p50_only and q_key != "p50":
            continue
        if q_key in ensemble_preds:
            ordered_specs.append({
                "name": f"ensemble_{q_key}",
                "model": "ensemble",
                "quantile": q_key,
                "values": ensemble_preds[q_key],
                "scale": float(scale),
                "offset": 0.0,
                "unit": "ug/m3",
            })

    for model_name, preds in per_model_preds.items():
        for q_key in ("p50", "p10", "p90"):
            if p50_only and q_key != "p50":
                continue
            if q_key in preds:
                ordered_specs.append({
                    "name": f"{model_name}_{q_key}",
                    "model": model_name,
                    "quantile": q_key,
                    "values": preds[q_key],
                    "scale": float(scale),
                    "offset": 0.0,
                    "unit": "ug/m3",
                })

    if not p50_only and aux_channels:
        ordered_specs.extend(aux_channels)

    return _encode_channel_specs(ordered_specs, grid_row, grid_col, height, width)


def render_overlay_png_3857(
    values_p50: np.ndarray,
    grid_row: np.ndarray,
    grid_col: np.ndarray,
    grid_spec: Dict[str, Any],
    out_width: int = 512,
) -> Tuple[bytes, List[List[float]]]:
    """
    Renders `values_p50` from UTM47N onto a Web Mercator (EPSG:3857) transparent RGBA PNG
    for direct MapLibre/Leaflet ImageOverlay display.
    Returns `(png_bytes, [[lat_min, lon_min], [lat_max, lon_max]])`.
    """
    h = int(grid_spec["height"])
    w = int(grid_spec["width"])
    ox = float(grid_spec["origin_x"])
    oy_top = float(grid_spec["origin_y_top"])
    dx = float(grid_spec["dx"])
    dy = float(grid_spec["dy"])  # negative

    # Build float32 UTM47N raster
    utm_raster = np.full((h, w), np.nan, dtype=np.float32)
    utm_raster[grid_row, grid_col] = np.asarray(values_p50, dtype=np.float32)

    # Compute EPSG:3857 bounds covering all 4 corners of the UTM47N domain
    corners_ux = np.array([ox - dx * 0.5, ox + (w - 0.5) * dx, ox - dx * 0.5, ox + (w - 0.5) * dx])
    corners_uy = np.array([oy_top - dy * 0.5, oy_top - dy * 0.5, oy_top + (h - 0.5) * dy, oy_top + (h - 0.5) * dy])
    c_lon, c_lat = _TO_WGS84.transform(corners_ux, corners_uy)
    mx, my = _WGS84_TO_3857.transform(c_lon, c_lat)

    x_min, x_max = float(mx.min()), float(mx.max())
    y_min, y_max = float(my.min()), float(my.max())
    aspect = (y_max - y_min) / max(x_max - x_min, 1.0)
    out_height = max(16, int(round(out_width * aspect)))

    px_step = (x_max - x_min) / float(out_width)
    py_step = (y_max - y_min) / float(out_height)
    px = np.linspace(x_min + 0.5 * px_step, x_max - 0.5 * px_step, out_width, dtype=np.float64)
    py = np.linspace(y_max - 0.5 * py_step, y_min + 0.5 * py_step, out_height, dtype=np.float64)  # top -> bottom
    gx_3857, gy_3857 = np.meshgrid(px, py)
    ux_q, uy_q = _3857_TO_UTM47.transform(gx_3857.ravel(), gy_3857.ravel())

    q_col = np.rint((ux_q - ox) / dx).astype(np.int32)
    q_row = np.rint((uy_q - oy_top) / dy).astype(np.int32)
    in_b = (q_row >= 0) & (q_row < h) & (q_col >= 0) & (q_col < w)

    sampled = np.full(out_height * out_width, np.nan, dtype=np.float32)
    sampled[in_b] = utm_raster[q_row[in_b], q_col[in_b]]
    sampled_2d = sampled.reshape(out_height, out_width)

    rgba = pm25_grid_to_rgba(sampled_2d, ~np.isfinite(sampled_2d))
    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)

    sw_lon, sw_lat = _3857_TO_WGS84.transform(x_min, y_min)
    ne_lon, ne_lat = _3857_TO_WGS84.transform(x_max, y_max)
    bounds = [[round(float(sw_lat), 6), round(float(sw_lon), 6)], [round(float(ne_lat), 6), round(float(ne_lon), 6)]]
    return buf.getvalue(), bounds
