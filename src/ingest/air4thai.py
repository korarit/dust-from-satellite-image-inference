"""Air4Thai live + rolling 7-day history ingestor (PM2.5 & PM10)."""

from __future__ import annotations

import hashlib
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from urllib3.exceptions import InsecureRequestWarning

from src.geo_constants import assign_thailand_region

logger = logging.getLogger(__name__)
_SSL_WARNED = False

PM25_BOUNDS = (0.0, 500.0)
PM10_BOUNDS = (0.0, 1000.0)


def _clean_numeric(val: Any, bounds: Tuple[float, float]) -> float:
    if val in (None, "", "-", "-1", -1):
        return float("nan")
    try:
        num = float(val)
    except (TypeError, ValueError):
        return float("nan")
    if bounds[0] <= num <= bounds[1]:
        return num
    return float("nan")


def _http_get_json(url: str, timeout: int = 20, params: Optional[Dict[str, Any]] = None) -> Any:
    """Fetches JSON with standard TLS first, falling back gracefully on self-signed gov certs."""
    global _SSL_WARNED
    headers = {"User-Agent": "DustPredictionInference/1.0"}
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.SSLError as exc:
        if not _SSL_WARNED:
            logger.warning("Air4Thai TLS verification failed (%s); falling back to verify=False.", exc)
            _SSL_WARNED = True
        requests.packages.urllib3.disable_warnings(category=InsecureRequestWarning)  # type: ignore[attr-defined]
        resp = requests.get(url, params=params, headers=headers, timeout=timeout, verify=False)
        resp.raise_for_status()
        return resp.json()


def parse_live_air4thai_payload(
    payload: Dict[str, Any],
    bbox: Optional[Dict[str, float]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parses Air4Thai `getAQI_JSON.php` into:
      - stations_meta_df: static metadata of all stations inside Thailand bbox
      - live_df: latest hourly PM2.5 / PM10 observations in UTC
    """
    b = bbox or {"lat_min": 5.5, "lat_max": 20.5, "lon_min": 97.0, "lon_max": 106.0}
    meta_rows: List[Dict[str, Any]] = []
    obs_rows: List[Dict[str, Any]] = []

    for st in payload.get("stations", []):
        sid = str(st.get("stationID") or "").strip()
        if not sid:
            continue
        try:
            lat = float(st["lat"])
            lon = float(st["long"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (b["lat_min"] <= lat <= b["lat_max"] and b["lon_min"] <= lon <= b["lon_max"]):
            continue

        region = assign_thailand_region(lat, lon)
        meta_rows.append({
            "station_id": sid,
            "name_th": str(st.get("nameTH") or "").strip(),
            "name_en": str(st.get("nameEN") or "").strip(),
            "area_th": str(st.get("areaTH") or "").strip(),
            "area_en": str(st.get("areaEN") or "").strip(),
            "station_type": str(st.get("stationType") or "").strip(),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "region": region,
        })

        aqi_last = st.get("AQILast") or {}
        d_str = aqi_last.get("date")
        t_str = aqi_last.get("time")
        if not (d_str and t_str):
            continue
        try:
            ts_ict = pd.Timestamp(f"{d_str} {t_str}")
            ts_utc = (ts_ict - pd.Timedelta(hours=7)).tz_localize("UTC")
        except Exception:
            continue

        pm25_obj = aqi_last.get("PM25") or {}
        pm10_obj = aqi_last.get("PM10") or {}
        pm25 = _clean_numeric(pm25_obj.get("value"), PM25_BOUNDS)
        pm10 = _clean_numeric(pm10_obj.get("value"), PM10_BOUNDS)
        if np.isnan(pm25) and np.isnan(pm10):
            continue

        obs_rows.append({
            "station_id": sid,
            "timestamp_utc": ts_utc,
            "pm25": pm25,
            "pm10": pm10,
            "aqi_pm25": _clean_numeric(pm25_obj.get("aqi"), (0.0, 999.0)),
            "color_id": str(pm25_obj.get("color_id") or ""),
        })

    meta_df = pd.DataFrame(meta_rows).drop_duplicates(subset=["station_id"]).reset_index(drop=True)
    obs_df = pd.DataFrame(obs_rows).drop_duplicates(subset=["station_id", "timestamp_utc"]).reset_index(drop=True)
    return meta_df, obs_df


def fetch_station_history(
    station_id: str,
    history_url: str,
    start_date_ict: str,
    end_date_ict: str,
    timeout: int = 20,
    delay_sec: float = 0.0,
) -> pd.DataFrame:
    """Fetches hourly PM2.5/PM10 history for one Air4Thai station across [start_date_ict, end_date_ict]."""
    if delay_sec > 0:
        time.sleep(delay_sec)
    params = {
        "stationID": station_id,
        "param": "PM25,PM10",
        "type": "hr",
        "sdate": start_date_ict,
        "edate": end_date_ict,
        "stime": "00",
        "etime": "23",
    }
    try:
        data = _http_get_json(history_url, timeout=timeout, params=params)
    except Exception as exc:
        logger.debug("Air4Thai history error for %s: %s", station_id, exc)
        return pd.DataFrame()

    stations = data.get("stations") or []
    if not stations:
        return pd.DataFrame()
    raw_rows = stations[0].get("data") or []
    records: List[Dict[str, Any]] = []
    for row in raw_rows:
        dt_str = row.get("DATETIMEDATA")
        if not dt_str:
            continue
        try:
            ts_ict = pd.Timestamp(dt_str)
            ts_utc = (ts_ict - pd.Timedelta(hours=7)).tz_localize("UTC")
        except Exception:
            continue
        pm25 = _clean_numeric(row.get("PM25"), PM25_BOUNDS)
        pm10 = _clean_numeric(row.get("PM10"), PM10_BOUNDS)
        if np.isnan(pm25) and np.isnan(pm10):
            continue
        records.append({
            "station_id": station_id,
            "timestamp_utc": ts_utc,
            "pm25": pm25,
            "pm10": pm10,
        })
    return pd.DataFrame(records)


def history_json_to_dataframe(history_payload: Optional[Dict[str, Any]]) -> pd.DataFrame:
    """Deserializes compact `history_7d.json.gz` payload back into a DataFrame."""
    if not history_payload or not history_payload.get("stations"):
        return pd.DataFrame(columns=["station_id", "timestamp_utc", "pm25", "pm10"])

    rows: List[Dict[str, Any]] = []
    for sid, st_data in history_payload["stations"].items():
        ts_list = st_data.get("ts") or []
        pm25_list = st_data.get("pm25") or []
        pm10_list = st_data.get("pm10") or []
        for idx, ts_val in enumerate(ts_list):
            p25 = pm25_list[idx] if idx < len(pm25_list) else None
            p10 = pm10_list[idx] if idx < len(pm10_list) else None
            rows.append({
                "station_id": sid,
                "timestamp_utc": pd.Timestamp(int(ts_val), unit="s", tz="UTC"),
                "pm25": float(p25) if p25 is not None else float("nan"),
                "pm10": float(p10) if p10 is not None else float("nan"),
            })
    if not rows:
        return pd.DataFrame(columns=["station_id", "timestamp_utc", "pm25", "pm10"])
    df = pd.DataFrame(rows)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df


def _df_content_digest(df: pd.DataFrame) -> str:
    if df.empty:
        return "empty"
    h = hashlib.sha256()
    sorted_df = df.sort_values(["station_id", "timestamp_utc"]).reset_index(drop=True)
    for row in sorted_df.itertuples(index=False):
        p25 = "nan" if row.pm25 is None or not np.isfinite(row.pm25) else f"{float(row.pm25):.1f}"
        p10 = "nan" if row.pm10 is None or not np.isfinite(row.pm10) else f"{float(row.pm10):.1f}"
        h.update(f"{row.station_id}|{int(pd.Timestamp(row.timestamp_utc).timestamp())}|{p25}|{p10};".encode("utf-8"))
    return h.hexdigest()


def sync_air4thai_7d(
    cfg: Dict[str, Any],
    bbox: Dict[str, float],
    existing_history_payload: Optional[Dict[str, Any]] = None,
    now_utc: Optional[pd.Timestamp] = None,
    backfill_days: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """
    Fetches live Air4Thai observations and maintains a rolling 7-day hourly history.

    Returns:
      (meta_df, live_df, history_7d_df, history_changed)
    """
    a4_cfg = cfg["air4thai"]
    now = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.to_datetime(now_utc, utc=True)
    raw_days = backfill_days if backfill_days is not None else a4_cfg.get("history_days", 7)
    retention_days = max(1, min(30, int(raw_days)))
    cutoff_utc = now - pd.Timedelta(days=retention_days)

    live_payload = _http_get_json(a4_cfg["live_url"], timeout=int(a4_cfg.get("timeout_sec", 20)))
    meta_df, live_df = parse_live_air4thai_payload(live_payload, bbox=bbox)
    logger.info("Air4Thai live: %d stations in metadata, %d active readings", len(meta_df), len(live_df))

    existing_df = history_json_to_dataframe(existing_history_payload)
    prev_digest = _df_content_digest(existing_df)

    # Determine which stations need history backfill/repair
    station_ids = meta_df["station_id"].tolist()
    now_ict = now.tz_convert("Asia/Bangkok")
    if existing_df.empty or backfill_days is not None:
        repair_ids = station_ids
        sdate_ict = (now_ict - pd.Timedelta(days=retention_days)).strftime("%Y-%m-%d")
        logger.info("Air4Thai bootstrap/backfill: fetching %d-day history for %d stations", retention_days, len(repair_ids))
    else:
        repair_lookback = int(a4_cfg.get("repair_lookback_hours", 48))
        recent_cutoff = now - pd.Timedelta(hours=repair_lookback)
        recent_counts = (
            existing_df[existing_df["timestamp_utc"] >= recent_cutoff]
            .groupby("station_id")["timestamp_utc"]
            .count()
            .to_dict()
        )
        # Skip persistently offline stations during incremental 30m repair; re-trigger once live resumes
        active_live_ids = set(live_df["station_id"].astype(str)) if not live_df.empty else set()
        expected_min = max(1, int(repair_lookback * 0.7))
        repair_ids = [
            sid for sid in station_ids
            if sid in active_live_ids and recent_counts.get(sid, 0) < expected_min
        ]
        sdate_ict = (now_ict - pd.Timedelta(hours=repair_lookback)).strftime("%Y-%m-%d")
        if repair_ids:
            logger.info("Air4Thai incremental repair: querying history for %d stations with gaps", len(repair_ids))

    edate_ict = now_ict.strftime("%Y-%m-%d")
    fetched_frames: List[pd.DataFrame] = []
    if repair_ids:
        max_workers = max(1, int(a4_cfg.get("history_concurrency", 4)))
        delay_sec = float(a4_cfg.get("request_delay_sec", 0.15))
        timeout = int(a4_cfg.get("timeout_sec", 20))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(
                    fetch_station_history,
                    sid,
                    a4_cfg["history_url"],
                    sdate_ict,
                    edate_ict,
                    timeout,
                    delay_sec,
                )
                for sid in repair_ids
            ]
            for fut in as_completed(futs):
                df_h = fut.result()
                if not df_h.empty:
                    fetched_frames.append(df_h)

    parts = [df for df in [existing_df, live_df[["station_id", "timestamp_utc", "pm25", "pm10"]] if not live_df.empty else pd.DataFrame(), *fetched_frames] if not df.empty]
    if not parts:
        return meta_df, live_df, pd.DataFrame(columns=["station_id", "timestamp_utc", "pm25", "pm10"]), False

    merged = pd.concat(parts, ignore_index=True)
    merged["timestamp_utc"] = pd.to_datetime(merged["timestamp_utc"], utc=True)
    merged = merged[merged["timestamp_utc"] >= cutoff_utc]
    # Keep latest observation per (station_id, timestamp_utc)
    merged = (
        merged.drop_duplicates(subset=["station_id", "timestamp_utc"], keep="last")
        .sort_values(["station_id", "timestamp_utc"])
        .reset_index(drop=True)
    )

    new_digest = _df_content_digest(merged)
    changed = existing_df.empty or (new_digest != prev_digest)
    return meta_df, live_df, merged, bool(changed)
