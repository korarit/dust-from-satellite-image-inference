"""Open-Meteo ECMWF IFS HRES full-bbox uniform-grid ingestor with R2 3h caching."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from src.storage.r2 import R2Storage

logger = logging.getLogger(__name__)

BOUNDS_PRESSURE_HPA = (850.0, 1050.0)
BOUNDS_HUMIDITY_PCT = (0.0, 100.0)
BOUNDS_TEMP_C = (-10.0, 55.0)
BOUNDS_WIND_MS = (0.0, 80.0)
BOUNDS_BLH_M = (0.0, 6000.0)


def generate_full_bbox_grid(
    bbox: Dict[str, float],
    step_deg: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates a uniform (lat, lon) mesh covering the entire rectangular bbox (land + water)."""
    lats = np.round(
        np.arange(float(bbox["lat_min"]), float(bbox["lat_max"]) + 1e-6, float(step_deg)),
        4,
    )
    lons = np.round(
        np.arange(float(bbox["lon_min"]), float(bbox["lon_max"]) + 1e-6, float(step_deg)),
        4,
    )
    lon_mesh, lat_mesh = np.meshgrid(lons, lats)
    return lat_mesh.ravel(), lon_mesh.ravel()


def _qa_clip(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.where((arr >= lo) & (arr <= hi), arr, np.nan).astype(np.float32)


def _parse_retry_after(resp: requests.Response, default_wait: float) -> float:
    raw = resp.headers.get("Retry-After")
    if raw:
        try:
            return max(1.0, min(120.0, float(raw)))
        except ValueError:
            pass
    return default_wait


def _fetch_openmeteo_batch(
    endpoint: str,
    lats: np.ndarray,
    lons: np.ndarray,
    hourly_vars: List[str],
    model: str,
    past_days: int = 2,
    forecast_days: int = 1,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    timeout_sec: int = 30,
    max_retries: int = 4,
) -> List[Dict[str, Any]]:
    """Queries Open-Meteo in m/s wind units for up to ~900 coordinates via POST with retry."""
    params: Dict[str, Any] = {
        "latitude": ",".join(f"{v:.4f}" for v in lats),
        "longitude": ",".join(f"{v:.4f}" for v in lons),
        "hourly": ",".join(hourly_vars),
        "models": model,
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    if start_date and end_date:
        params["start_date"] = start_date
        params["end_date"] = end_date
    else:
        params["past_days"] = int(past_days)
        params["forecast_days"] = int(forecast_days)

    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(endpoint, data=params, timeout=timeout_sec)
            if resp.status_code == 429:
                wait = _parse_retry_after(resp, min(65.0, 5.0 * (2 ** attempt)))
                logger.warning("Open-Meteo 429 rate limit; sleeping %.1fs", wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            body = resp.json()
            items = body if isinstance(body, list) else [body]
            if len(items) != len(lats):
                raise RuntimeError(
                    f"Open-Meteo batch length mismatch: expected {len(lats)}, got {len(items)}"
                )
            return items
        except Exception as exc:
            if attempt >= max_retries:
                raise
            wait = 2.0 * (2 ** attempt)
            logger.warning("Open-Meteo attempt %d failed (%s); retrying in %.1fs", attempt + 1, exc, wait)
            time.sleep(wait)
    raise RuntimeError("Open-Meteo batch retries exhausted.")


def fetch_ecmwf_full_bbox(
    pipeline_cfg: Dict[str, Any],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Fetches ECMWF IFS HRES across the full rectangular Thailand bbox at `step_deg` resolution
    and returns a compact JSON-serializable payload suitable for R2 caching & frontend use.
    """
    om_cfg = pipeline_cfg["openmeteo"]
    bbox = pipeline_cfg["bbox"]
    step_deg = float(om_cfg.get("step_deg", 0.25))
    max_coords = int(om_cfg.get("max_coords_per_call", 900))
    hourly_vars = list(om_cfg["hourly_variables"])
    model = str(om_cfg.get("model", "ecmwf_ifs"))
    endpoint = str(
        om_cfg["historical_endpoint"]
        if (start_date and end_date)
        else om_cfg["endpoint"]
    )
    delay = float(om_cfg.get("request_delay_sec", 0.5))

    t0 = time.perf_counter()
    lats, lons = generate_full_bbox_grid(bbox, step_deg=step_deg)
    n_pts = len(lats)
    n_batches = (n_pts + max_coords - 1) // max_coords
    logger.info(
        "Fetching Open-Meteo %s full bbox (step=%.2f deg, %d points, %d batch(es) <=%d)",
        model, step_deg, n_pts, n_batches, max_coords,
    )

    all_times: Optional[List[str]] = None
    var_buffers: Dict[str, Optional[np.ndarray]] = {v: None for v in hourly_vars}
    out_lats = lats.astype(np.float32, copy=True)
    out_lons = lons.astype(np.float32, copy=True)

    for b_idx, start in enumerate(range(0, n_pts, max_coords), start=1):
        if start > 0 and delay > 0:
            time.sleep(delay)
        end = min(start + max_coords, n_pts)
        tb = time.perf_counter()
        items = _fetch_openmeteo_batch(
            endpoint=endpoint,
            lats=lats[start:end],
            lons=lons[start:end],
            hourly_vars=hourly_vars,
            model=model,
            past_days=int(om_cfg.get("past_days", 2)),
            forecast_days=int(om_cfg.get("forecast_days", 1)),
            start_date=start_date,
            end_date=end_date,
            timeout_sec=int(om_cfg.get("timeout_sec", 30)),
            max_retries=int(om_cfg.get("max_retries", 4)),
        )
        logger.info("ECMWF batch %d/%d (%d pts) fetched in %.1fs", b_idx, n_batches, end - start, time.perf_counter() - tb)
        for j, obj in enumerate(items):
            idx = start + j
            out_lats[idx] = float(obj.get("latitude", lats[idx]))
            out_lons[idx] = float(obj.get("longitude", lons[idx]))
            hourly = obj.get("hourly") or {}
            t_list = hourly.get("time") or []
            if all_times is None and t_list:
                all_times = [str(t) for t in t_list]
                n_t = len(all_times)
                for v in hourly_vars:
                    var_buffers[v] = np.full((n_pts, n_t), np.nan, dtype=np.float32)
            if all_times is None:
                continue
            n_t = len(all_times)
            for v in hourly_vars:
                arr = hourly.get(v)
                buf = var_buffers[v]
                if buf is not None and arr is not None and len(arr) == n_t:
                    vals = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=np.float32)
                    buf[idx, :] = vals

    if not all_times:
        raise RuntimeError("Open-Meteo returned empty hourly timeline.")
    logger.info("ECMWF full bbox ready: %d pts x %d hours in %.1fs", n_pts, len(all_times), time.perf_counter() - t0)

    rounded_vars: Dict[str, List[List[Optional[float]]]] = {}
    for v, mat in var_buffers.items():
        if mat is None:
            continue
        rounded_vars[v] = [
            [None if not np.isfinite(x) else round(float(x), 2) for x in row]
            for row in mat
        ]

    return {
        "schema_version": "1.0",
        "model": model,
        "wind_speed_unit": "ms",
        "step_deg": step_deg,
        "bbox": bbox,
        "fetched_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "times_utc": all_times,
        "latitudes": [round(float(x), 4) for x in out_lats],
        "longitudes": [round(float(x), 4) for x in out_lons],
        "variables": rounded_vars,
    }


def load_or_refresh_ecmwf(
    pipeline_cfg: Dict[str, Any],
    r2: R2Storage,
    r2_key: str,
    cache_control: str,
    target_dt_utc: pd.Timestamp,
    force_refresh: bool = False,
) -> Tuple[Dict[str, Any], bool]:
    """
    Returns `(ecmwf_payload, was_refreshed)`. Uses R2 cache when age < `cache_ttl_hours`
    and `target_dt_utc` is covered; falls back to stale cache up to 12h old if Open-Meteo fails.
    """
    ttl_hours = float(pipeline_cfg["openmeteo"].get("cache_ttl_hours", 3.0))
    now = pd.Timestamp.now(tz="UTC")
    target_hour = pd.to_datetime(target_dt_utc, utc=True).round("h")

    cached = r2.get_json(r2_key, compressed=True)
    cached_age_hr: Optional[float] = None
    cached_covers_target = False
    if cached and cached.get("fetched_at_utc") and cached.get("times_utc"):
        fetched_at = pd.to_datetime(cached["fetched_at_utc"], utc=True, errors="coerce")
        times = pd.to_datetime(cached["times_utc"], utc=True, errors="coerce")
        if pd.notna(fetched_at) and len(times) > 0:
            cached_age_hr = (now - fetched_at).total_seconds() / 3600.0
            cached_covers_target = bool(times.min() <= target_hour <= times.max())
            if (not force_refresh) and cached_age_hr < ttl_hours and cached_covers_target:
                logger.info("Using cached ECMWF payload from R2 (age=%.2fh < %.1fh)", cached_age_hr, ttl_hours)
                return cached, False

    try:
        payload = fetch_ecmwf_full_bbox(pipeline_cfg)
        r2.put_json(r2_key, payload, cache_control=cache_control, compress=True)
        logger.info("Refreshed ECMWF payload and uploaded to R2 key=%s", r2_key)
        return payload, True
    except Exception as exc:
        if cached is not None and cached_age_hr is not None and cached_age_hr <= 12.0 and cached_covers_target:
            logger.warning(
                "Open-Meteo refresh failed (%s); falling back to stale R2 ECMWF cache (age=%.2fh).",
                exc, cached_age_hr,
            )
            return cached, False
        raise


def extract_ecmwf_hourly_snapshot(
    payload: Dict[str, Any],
    target_dt_utc: pd.Timestamp,
    max_time_diff_hours: float = 2.0,
) -> pd.DataFrame:
    """Extracts a QA-bounded DataFrame of all ECMWF grid nodes near `target_dt_utc`."""
    times = pd.to_datetime(payload.get("times_utc") or [], utc=True)
    if len(times) == 0:
        raise RuntimeError("Open-Meteo ECMWF payload has empty times_utc.")
    target_ts = pd.to_datetime(target_dt_utc, utc=True)
    diffs = np.abs((times - target_ts).total_seconds())
    t_idx = int(np.argmin(diffs))
    min_diff_h = float(diffs[t_idx]) / 3600.0
    if min_diff_h > float(max_time_diff_hours):
        raise RuntimeError(
            f"ECMWF payload lacks hourly coverage near {target_ts.isoformat()} "
            f"(closest={times[t_idx].isoformat()}, diff={min_diff_h:.2f}h > {max_time_diff_hours:.1f}h)"
        )

    lats = np.asarray(payload["latitudes"], dtype=np.float32)
    lons = np.asarray(payload["longitudes"], dtype=np.float32)
    vars_dict = payload.get("variables") or {}

    def _col(name: str) -> np.ndarray:
        mat = vars_dict.get(name)
        if mat is None:
            return np.full(len(lats), np.nan, dtype=np.float32)
        return np.array(
            [np.nan if row[t_idx] is None else float(row[t_idx]) for row in mat],
            dtype=np.float32,
        )

    pressure = _qa_clip(_col("surface_pressure"), *BOUNDS_PRESSURE_HPA)
    humidity = _qa_clip(_col("relative_humidity_2m"), *BOUNDS_HUMIDITY_PCT)
    temp_c = _qa_clip(_col("temperature_2m"), *BOUNDS_TEMP_C)
    dew_c = _qa_clip(_col("dew_point_2m"), *BOUNDS_TEMP_C)
    wspd = _qa_clip(_col("wind_speed_10m"), *BOUNDS_WIND_MS)
    if payload.get("wind_speed_unit") != "ms":
        # Safeguard if reading legacy cached payload written before wind_speed_unit="ms"
        wspd = (wspd / np.float32(3.6)).astype(np.float32)
    wdir = _col("wind_direction_10m")
    wdir_rad = np.radians(wdir)
    wind_u10 = np.where(np.isfinite(wspd) & np.isfinite(wdir_rad), -wspd * np.sin(wdir_rad), np.nan).astype(np.float32)
    wind_v10 = np.where(np.isfinite(wspd) & np.isfinite(wdir_rad), -wspd * np.cos(wdir_rad), np.nan).astype(np.float32)

    wspd100 = _qa_clip(_col("wind_speed_100m"), *BOUNDS_WIND_MS)
    if payload.get("wind_speed_unit") != "ms":
        wspd100 = (wspd100 / np.float32(3.6)).astype(np.float32)
    wdir100 = _col("wind_direction_100m")
    wdir100_rad = np.radians(wdir100)
    wind_u100 = np.where(np.isfinite(wspd100) & np.isfinite(wdir100_rad), -wspd100 * np.sin(wdir100_rad), np.nan).astype(np.float32)
    wind_v100 = np.where(np.isfinite(wspd100) & np.isfinite(wdir100_rad), -wspd100 * np.cos(wdir100_rad), np.nan).astype(np.float32)

    precip = np.maximum(_col("precipitation"), 0.0).astype(np.float32)
    cloud_pct = np.clip(_col("cloud_cover"), 0.0, 100.0).astype(np.float32)
    blh = _qa_clip(_col("boundary_layer_height"), *BOUNDS_BLH_M)

    return pd.DataFrame({
        "station_code": [f"ECMWF_{i:05d}" for i in range(len(lats))],
        "latitude": lats,
        "longitude": lons,
        "timestamp_utc": times[t_idx],
        "surface_pressure": pressure,
        "relative_humidity_2m": humidity,
        "temp_2m_c": temp_c,
        "dewpoint_2m_c": dew_c,
        "wind_speed_10m": wspd,
        "wind_dir_10m_deg": wdir.astype(np.float32),
        "wind_u10": wind_u10,
        "wind_v10": wind_v10,
        "wind_speed_100m": wspd100,
        "wind_dir_100m_deg": wdir100.astype(np.float32),
        "wind_u100": wind_u100,
        "wind_v100": wind_v100,
        "precip_mm": precip,
        "cloud_cover_pct": cloud_pct,
        "blh_m": blh,
    })
