"""Canonical feature schemas, Thailand geography, PCD AQI bands, and UTM47N grid helpers."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pyproj

# ==============================================================================
# FEATURE SCHEMAS (Aligned 100% with dust-prediction-satelite full_ecmwf)
# ==============================================================================

CORE_5_IR_BANDS: Tuple[str, ...] = ("B07", "B10", "B11", "B13", "B15")

SAT_BT_COLUMNS: List[str] = [f"bt_{b.lower()}" for b in CORE_5_IR_BANDS]

SAT_BTD_COLUMNS: List[str] = [
    "btd_15_13",
    "btd_13_07",
    "btd_13_10",
    "btd_13_11",
]

SAT_TEXTURE_COLUMNS: List[str] = [
    "b13_mean_3x3",
    "b13_std_3x3",
    "b13_min_3x3",
    "b13_max_3x3",
    "b15_mean_3x3",
    "b15_std_3x3",
    "btd_15_13_mean_3x3",
    "btd_15_13_std_3x3",
    "b13_mean_rad3",
    "b13_std_rad3",
    "btd_15_13_mean_rad3",
    "btd_15_13_std_rad3",
]

SAT_TEMPORAL_COLUMNS: List[str] = [
    "delta_bt13_rate_per_hour",
    "delta_btd15_13_rate_per_hour",
]

WEATHER_PRESSURE_COLUMNS: List[str] = [
    "p_north",
    "p_south",
    "p_east",
    "p_west",
    "delta_p_ns",
    "delta_p_ew",
    "pressure_grad_mag",
    "pressure_mean_surround",
]

WEATHER_HUMIDITY_COLUMNS: List[str] = [
    "humidity_mean_surround",
    "humidity_std_surround",
    "humidity_grad_mag",
]

TOPO_SOLAR_COLUMNS: List[str] = [
    "elevation_m",
    "tpi_index",
    "slope_deg",
    "aspect_sin",
    "aspect_cos",
    "elevation_std",
    "relief_m",
    "dist_coast_km",
]

AUXILIARY_FEATURE_COLUMNS: List[str] = [
    "temporal_delta_valid",
    "imputed_flag",
    "cloud_occluded_flag",
]

ECMWF_BONUS_FEATURE_COLUMNS: List[str] = [
    "temp_2m_c",
    "dewpoint_2m_c",
    "wind_speed_10m",
    "wind_u10",
    "wind_v10",
    "precip_mm",
    "cloud_cover_pct",
    "blh_m",
]

ECMWF_DERIVED_FEATURE_COLUMNS: List[str] = [
    "dewpoint_depression",
    "bt13_minus_t2m",
]

HOTSPOT_V4_COLUMNS: List[str] = [
    "hotspot_count_100km_24h",
    "hotspot_log_frp_100km_24h",
    "hotspot_upwind_frp_200km_48h",
]

HOTSPOT_V41_COLUMNS: List[str] = [
    "hotspot_upwind_frp_200km_48h",
]

HOTSPOT_V6_COLUMNS: List[str] = [
    "hotspot_upwind_frp_200km_48h",
]

SAT_BTD_ANOM_COLUMNS: List[str] = [
    "btd_15_13_anom_14d",
    "btd_13_11_anom_14d",
]

FULL_ECMWF_COLUMNS: List[str] = (
    SAT_BT_COLUMNS
    + SAT_BTD_COLUMNS
    + SAT_TEXTURE_COLUMNS
    + SAT_TEMPORAL_COLUMNS
    + WEATHER_PRESSURE_COLUMNS
    + WEATHER_HUMIDITY_COLUMNS
    + TOPO_SOLAR_COLUMNS
    + AUXILIARY_FEATURE_COLUMNS
    + ECMWF_BONUS_FEATURE_COLUMNS
    + ECMWF_DERIVED_FEATURE_COLUMNS
    + HOTSPOT_V4_COLUMNS
    + SAT_BTD_ANOM_COLUMNS
)

BINARY_FLAG_COLUMNS: Tuple[str, ...] = tuple(AUXILIARY_FEATURE_COLUMNS)
STATIC_TOPO_COLUMNS: Tuple[str, ...] = tuple(TOPO_SOLAR_COLUMNS)

# ==============================================================================
# PHYSICAL CONSTANTS
# ==============================================================================

PHYSICAL_BT_MIN_K = 150.0
PHYSICAL_BT_MAX_K = 350.0
DEEP_CLOUD_BT_THRESHOLD_K = 220.0
CLOUD_BT_FILL_K = 210.0
CLIMATOLOGY_PRESSURE_HPA = 1013.25
CLIMATOLOGY_HUMIDITY_PCT = 70.0
CLIMATOLOGY_SURFACE_BT_K = 290.0
B07_SOLAR_CORRECTION_SCALE_K = 12.0
DAY_NIGHT_SZA_THRESHOLD_DEG = 85.0

# ==============================================================================
# THAILAND REGIONS & PCD AQI BANDS
# ==============================================================================

THAILAND_REGIONS: Tuple[str, ...] = ("north", "northeast", "central", "east", "south")

REGION_ID_MAP: Dict[str, int] = {
    "north": 1,
    "northeast": 2,
    "central": 3,
    "east": 4,
    "south": 5,
}

REGION_LABELS_TH: Dict[str, str] = {
    "north": "ภาคเหนือ",
    "northeast": "ภาคตะวันออกเฉียงเหนือ",
    "central": "ภาคกลางและตะวันตก",
    "east": "ภาคตะวันออก",
    "south": "ภาคใต้",
}

THAILAND_AQI_THRESHOLDS_PM25: Tuple[float, ...] = (0.0, 15.0, 25.0, 37.5, 75.0, 1000.0)
AQI_CATEGORY_NAMES_EN: Tuple[str, ...] = (
    "Very Good",
    "Good",
    "Moderate",
    "Unhealthy for Sensitive Groups",
    "Hazardous",
)
AQI_CATEGORY_NAMES_TH: Tuple[str, ...] = (
    "ดีมาก",
    "ดี",
    "ปานกลาง",
    "เริ่มมีผลกระทบต่อสุขภาพ",
    "มีผลกระทบต่อสุขภาพ",
)
AQI_COLOR_HEX: Tuple[str, ...] = ("#00b0f0", "#92d050", "#ffff00", "#ff7c00", "#ff0000")


def assign_thailand_region(lat: float, lon: float) -> str:
    """Assigns (lat, lon) deterministically to one of 5 official Thailand regions."""
    if lat < 11.2:
        return "south"
    if 11.2 <= lat < 14.45 and lon >= 100.90:
        return "east"
    if lat >= 14.45 and lon >= 101.35:
        return "northeast"
    if lat >= 17.5 or (lat >= 16.5 and lon < 101.35):
        return "north"
    return "central"


def assign_thailand_region_vectorized(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Vectorized region name array ('north'|'northeast'|'central'|'east'|'south')."""
    lat = np.asarray(lats, dtype=np.float64)
    lon = np.asarray(lons, dtype=np.float64)
    out = np.full(lat.shape, "central", dtype=object)
    is_south = lat < 11.2
    is_east = (~is_south) & (lat < 14.45) & (lon >= 100.90)
    is_ne = (~is_south) & (~is_east) & (lat >= 14.45) & (lon >= 101.35)
    is_north = (~is_south) & (~is_east) & (~is_ne) & ((lat >= 17.5) | ((lat >= 16.5) & (lon < 101.35)))
    out[is_south] = "south"
    out[is_east] = "east"
    out[is_ne] = "northeast"
    out[is_north] = "north"
    return out


def assign_aqi_category(pm25_values: np.ndarray) -> np.ndarray:
    """Maps PM2.5 values (µg/m³) to PCD AQI tier index 0..4."""
    arr = np.maximum(np.asarray(pm25_values, dtype=np.float32), 0.0)
    cats = np.zeros(arr.shape, dtype=np.uint8)
    cats = np.where(arr > 15.0, 1, cats)
    cats = np.where(arr > 25.0, 2, cats)
    cats = np.where(arr > 37.5, 3, cats)
    cats = np.where(arr > 75.0, 4, cats)
    return cats


def pm25_grid_to_rgba(grid_2d: np.ndarray, nodata_mask: np.ndarray) -> np.ndarray:
    """Converts a 2D PM2.5 raster (H, W) into an RGBA uint8 image using continuous color ramps."""
    h, w = grid_2d.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    valid = (~nodata_mask) & np.isfinite(grid_2d)
    if not np.any(valid):
        return rgba

    # Smooth piecewise linear interpolation across PCD breakpoints
    stops = np.array([0.0, 15.0, 25.0, 37.5, 75.0, 150.0], dtype=np.float32)
    colors = np.array(
        [
            [0, 176, 240, 185],
            [146, 208, 80, 190],
            [255, 255, 0, 200],
            [255, 124, 0, 215],
            [255, 0, 0, 230],
            [140, 0, 75, 240],
        ],
        dtype=np.float32,
    )
    vals = np.clip(grid_2d[valid], 0.0, 150.0).astype(np.float32)
    pix = np.empty((vals.size, 4), dtype=np.uint8)
    for c in range(4):
        pix[:, c] = np.clip(np.interp(vals, stops, colors[:, c]), 0, 255).astype(np.uint8)
    rgba[valid] = pix
    return rgba


# ==============================================================================
# UTM47N O(1) GRID COORDINATE MAPPING
# ==============================================================================

_WGS_TO_UTM47 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32647", always_xy=True)


def latlon_to_grid_rc(
    lats: np.ndarray | float,
    lons: np.ndarray | float,
    grid_spec: Dict[str, float | int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Maps WGS84 (lat, lon) to exact (row, col, in_bounds) on the 437x825 UTM47N raster.
    Top-left cell center is (origin_x, origin_y_top) with dx > 0, dy < 0.
    """
    lat_arr = np.atleast_1d(np.asarray(lats, dtype=np.float64))
    lon_arr = np.atleast_1d(np.asarray(lons, dtype=np.float64))
    ux, uy = _WGS_TO_UTM47.transform(lon_arr, lat_arr)

    origin_x = float(grid_spec["origin_x"])
    origin_y_top = float(grid_spec["origin_y_top"])
    dx = float(grid_spec["dx"])
    dy = float(grid_spec["dy"])  # negative (-2000.0)
    width = int(grid_spec["width"])
    height = int(grid_spec["height"])

    col = np.rint((ux - origin_x) / dx).astype(np.int32)
    row = np.rint((uy - origin_y_top) / dy).astype(np.int32)
    in_bounds = (row >= 0) & (row < height) & (col >= 0) & (col < width)
    return row, col, in_bounds
