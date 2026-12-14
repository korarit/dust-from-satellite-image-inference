"""Satellite brightness temperature physics, NOAA solar correction, and temporal tendencies."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.geo_constants import (
    B07_SOLAR_CORRECTION_SCALE_K,
    DAY_NIGHT_SZA_THRESHOLD_DEG,
)


def compute_solar_zenith_angles(
    ts_utc: pd.Timestamp,
    lats: np.ndarray,
    lons: np.ndarray,
) -> np.ndarray:
    """Computes NOAA solar zenith angle (degrees) for every grid cell at `ts_utc`."""
    dt = pd.to_datetime(ts_utc, utc=True)
    doy = dt.dayofyear
    hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    gamma = 2.0 * np.pi / 365.0 * (doy - 1 + (hour - 12.0) / 24.0)

    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.00148 * np.sin(3.0 * gamma)
    )

    lon_arr = np.asarray(lons, dtype=np.float64)
    lat_rad = np.radians(np.asarray(lats, dtype=np.float64))
    tst = hour * 60.0 + eqtime + 4.0 * lon_arr
    ha_rad = np.radians((tst / 4.0) - 180.0)

    cos_sza = np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(ha_rad)
    cos_sza = np.clip(cos_sza, -1.0, 1.0)
    return np.degrees(np.arccos(cos_sza)).astype(np.float32)


def attach_satellite_physics(
    sat_arrays: Dict[str, np.ndarray],
    n_cells: int,
    past_raw_arrays: Optional[Dict[str, np.ndarray]] = None,
    dt_hours: float = 3.0,
) -> Dict[str, np.ndarray]:
    """
    Computes raw BTDs and strictly raw unimputed temporal brightness-temperature rates
    relative to `past_raw_arrays` (prior to imputation & solar correction).
    """
    out = {k: np.asarray(v, dtype=np.float32).copy() for k, v in sat_arrays.items()}

    bt07 = out.get("bt_b07", np.full(n_cells, np.nan, dtype=np.float32))
    bt10 = out.get("bt_b10", np.full(n_cells, np.nan, dtype=np.float32))
    bt11 = out.get("bt_b11", np.full(n_cells, np.nan, dtype=np.float32))
    bt13 = out.get("bt_b13", np.full(n_cells, np.nan, dtype=np.float32))
    bt15 = out.get("bt_b15", np.full(n_cells, np.nan, dtype=np.float32))

    # Preserve raw unimputed bt_b13 and btd_15_13 for future ring-buffer delta calculation
    btd_15_13 = (bt15 - bt13).astype(np.float32)
    out["_raw_bt_b13"] = bt13.copy()
    out["_raw_btd_15_13"] = btd_15_13.copy()

    out["btd_15_13"] = btd_15_13
    out["btd_13_07"] = (bt13 - bt07).astype(np.float32)
    out["btd_13_10"] = (bt13 - bt10).astype(np.float32)
    out["btd_13_11"] = (bt13 - bt11).astype(np.float32)

    # Temporal tendency rates computed strictly on unimputed raw BT13 / BTD_15_13
    if (
        past_raw_arrays is not None
        and "bt_b13" in past_raw_arrays
        and "btd_15_13" in past_raw_arrays
        and dt_hours > 0.05
    ):
        eff_dt = float(dt_hours)
        past_bt13 = np.asarray(past_raw_arrays["bt_b13"], dtype=np.float32)
        past_btd = np.asarray(past_raw_arrays["btd_15_13"], dtype=np.float32)
        d_bt13 = (bt13 - past_bt13) / eff_dt
        d_btd = (btd_15_13 - past_btd) / eff_dt
        valid = np.isfinite(d_bt13) & np.isfinite(d_btd)
        out["delta_bt13_rate_per_hour"] = np.where(valid, d_bt13, np.nan).astype(np.float32)
        out["delta_btd15_13_rate_per_hour"] = np.where(valid, d_btd, np.nan).astype(np.float32)
        out["temporal_delta_valid"] = valid.astype(np.float32)
    else:
        out["delta_bt13_rate_per_hour"] = np.full(n_cells, np.nan, dtype=np.float32)
        out["delta_btd15_13_rate_per_hour"] = np.full(n_cells, np.nan, dtype=np.float32)
        out["temporal_delta_valid"] = np.zeros(n_cells, dtype=np.float32)

    return out


def apply_solar_correction_to_btd13_07(
    features: Dict[str, np.ndarray],
    ts_utc: pd.Timestamp,
    lats: np.ndarray,
    lons: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Applies daytime B07 reflected-solar normalization to `btd_13_07` AFTER imputation
    (matching expand_historical_dataset.py order).
    """
    if "btd_13_07" not in features:
        return features
    sza = compute_solar_zenith_angles(ts_utc, lats, lons).astype(np.float64)
    is_day = (sza < DAY_NIGHT_SZA_THRESHOLD_DEG).astype(np.float64)
    cos_sza = np.cos(np.radians(np.clip(sza, 0.0, 90.0)))
    corr = B07_SOLAR_CORRECTION_SCALE_K * np.maximum(cos_sza, 0.0) * is_day
    features["btd_13_07"] = (features["btd_13_07"].astype(np.float64) + corr).astype(np.float32)
    return features
