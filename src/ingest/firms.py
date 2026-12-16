"""NASA FIRMS NRT active-fire ingestion, caching, and causal hotspot dispersion features."""

from __future__ import annotations

import io
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyproj
import requests
from scipy.spatial import cKDTree

from src.config import load_dotenv_file
from src.storage.r2 import R2Storage

logger = logging.getLogger(__name__)

_WGS_TO_UTM47 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32647", always_xy=True)

FIRMS_DEFAULT_BBOX: Tuple[float, float, float, float] = (95.0, 4.5, 108.0, 23.0)
FIRMS_API_BASE = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
FIRMS_DEFAULT_SOURCES: Tuple[str, ...] = ("VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT", "MODIS_NRT")
FIRMS_PUBLIC_SEA_URLS: Dict[str, str] = {
    "VIIRS_NOAA20_NRT": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_SouthEast_Asia_7d.csv",
    "VIIRS_NOAA21_NRT": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_SouthEast_Asia_7d.csv",
    "VIIRS_SNPP_NRT": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/suomi-npp-viirs-c2/csv/SUOMI_VIIRS_C2_SouthEast_Asia_7d.csv",
    "MODIS_NRT": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_SouthEast_Asia_7d.csv",
}
FIRMS_TABLE_COLUMNS: Tuple[str, ...] = ("lat", "lon", "frp", "acq_ts_sec", "ux_km", "uy_km")


def empty_firms_dataframe() -> pd.DataFrame:
    """Returns an empty FIRMS hotspot table with canonical schema."""
    return pd.DataFrame(
        {
            "lat": pd.Series(dtype="float64"),
            "lon": pd.Series(dtype="float64"),
            "frp": pd.Series(dtype="float32"),
            "acq_ts_sec": pd.Series(dtype="int64"),
            "ux_km": pd.Series(dtype="float32"),
            "uy_km": pd.Series(dtype="float32"),
        }
    )


def _to_unix_seconds(ts_series: pd.Series) -> np.ndarray:
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    sec = (ts_series - epoch) // pd.Timedelta("1s")
    return sec.fillna(0).to_numpy(dtype=np.int64)


def parse_firms_csv_text(
    csv_text: str,
    bbox: Tuple[float, float, float, float] = FIRMS_DEFAULT_BBOX,
    drop_low_confidence: bool = True,
    min_ts_sec: Optional[int] = None,
) -> pd.DataFrame:
    """Parses a NASA FIRMS CSV string, filtering by bbox, confidence, and lookback window."""
    if not csv_text or "latitude" not in csv_text[:400].lower():
        return empty_firms_dataframe()

    raw = pd.read_csv(io.StringIO(csv_text), low_memory=False)
    if raw.empty:
        return empty_firms_dataframe()

    cols = {c.lower(): c for c in raw.columns}
    lat_c = cols.get("latitude") or cols.get("lat")
    lon_c = cols.get("longitude") or cols.get("lon")
    frp_c = cols.get("frp")
    date_c = cols.get("acq_date")
    time_c = cols.get("acq_time")
    ts_c = cols.get("acq_ts_utc") or cols.get("timestamp")
    if not lat_c or not lon_c:
        return empty_firms_dataframe()

    west, south, east, north = bbox
    sub = pd.DataFrame({
        "lat": pd.to_numeric(raw[lat_c], errors="coerce"),
        "lon": pd.to_numeric(raw[lon_c], errors="coerce"),
        "frp": pd.to_numeric(raw[frp_c], errors="coerce").fillna(1.0) if frp_c else 1.0,
    })
    sub = sub[
        (sub["lat"] >= south) & (sub["lat"] <= north) & (sub["lon"] >= west) & (sub["lon"] <= east)
    ]
    if sub.empty:
        return empty_firms_dataframe()

    if drop_low_confidence and "confidence" in cols:
        conf = raw.loc[sub.index, cols["confidence"]].astype(str).str.strip().str.lower()
        num_conf = pd.to_numeric(conf, errors="coerce")
        keep = np.where(num_conf.notna(), num_conf >= 30.0, ~conf.isin(["l", "low"]))
        sub = sub[keep]
        if sub.empty:
            return empty_firms_dataframe()

    if ts_c:
        ts_utc = pd.to_datetime(raw.loc[sub.index, ts_c], utc=True, errors="coerce")
    elif date_c and time_c:
        t_str = (
            pd.to_numeric(raw.loc[sub.index, time_c], errors="coerce")
            .fillna(0)
            .astype(int)
            .astype(str)
            .str.zfill(4)
        )
        dt_str = raw.loc[sub.index, date_c].astype(str).str.strip() + " " + t_str.str[:2] + ":" + t_str.str[2:4] + ":00"
        ts_utc = pd.to_datetime(dt_str, format="%Y-%m-%d %H:%M:%S", utc=True, errors="coerce")
    elif date_c:
        ts_utc = pd.to_datetime(raw.loc[sub.index, date_c], utc=True, errors="coerce")
    else:
        return empty_firms_dataframe()

    sub["acq_ts_sec"] = _to_unix_seconds(ts_utc)
    valid = ts_utc.notna() & np.isfinite(sub["lat"]) & np.isfinite(sub["lon"])
    if min_ts_sec is not None:
        valid = valid & (sub["acq_ts_sec"] >= int(min_ts_sec))
    sub = sub[valid].copy()
    if sub.empty:
        return empty_firms_dataframe()

    sub["frp"] = np.maximum(sub["frp"].to_numpy(dtype=np.float32), 0.0)
    return sub[["lat", "lon", "frp", "acq_ts_sec"]].reset_index(drop=True)


def deduplicate_and_project_firms(parts: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Concatenates, deduplicates by rounded coordinates + timestamp, and projects to UTM47N km."""
    non_empty = [p for p in parts if p is not None and not p.empty]
    if not non_empty:
        return empty_firms_dataframe()

    all_df = pd.concat(non_empty, ignore_index=True)
    all_df["_lat_r"] = np.round(all_df["lat"], 3)
    all_df["_lon_r"] = np.round(all_df["lon"], 3)
    all_df = (
        all_df.sort_values("frp", ascending=False)
        .drop_duplicates(subset=["_lat_r", "_lon_r", "acq_ts_sec"])
        .drop(columns=["_lat_r", "_lon_r"])
        .sort_values("acq_ts_sec")
        .reset_index(drop=True)
    )
    if "ux_km" not in all_df.columns or "uy_km" not in all_df.columns or all_df["ux_km"].isna().any():
        ux, uy = _WGS_TO_UTM47.transform(
            all_df["lon"].to_numpy(dtype=np.float64),
            all_df["lat"].to_numpy(dtype=np.float64),
        )
        all_df["ux_km"] = (ux / 1000.0).astype(np.float32)
        all_df["uy_km"] = (uy / 1000.0).astype(np.float32)

    all_df["lat"] = all_df["lat"].astype(np.float64)
    all_df["lon"] = all_df["lon"].astype(np.float64)
    all_df["frp"] = all_df["frp"].astype(np.float32)
    all_df["acq_ts_sec"] = all_df["acq_ts_sec"].astype(np.int64)
    return all_df[list(FIRMS_TABLE_COLUMNS)]


def fetch_firms_hotspots(
    pipeline_cfg: Dict[str, Any],
    now_utc: Optional[pd.Timestamp] = None,
    map_key: Optional[str] = None,
    lookback_days_override: Optional[int] = None,
) -> Tuple[pd.DataFrame, bool]:
    """
    Fetches recent 72h hotspots covering Thailand + upwind neighbors from NASA FIRMS NRT API
    (if `FIRMS_MAP_KEY` is provided) or public SouthEast Asia 7d NRT CSV fallback endpoints.
    Returns `(hotspots_df, any_source_succeeded)`.
    """
    load_dotenv_file()
    f_cfg = pipeline_cfg.get("firms") or {}
    bbox_cfg = f_cfg.get("bbox")
    if isinstance(bbox_cfg, dict):
        bbox = (
            float(bbox_cfg.get("lon_min", FIRMS_DEFAULT_BBOX[0])),
            float(bbox_cfg.get("lat_min", FIRMS_DEFAULT_BBOX[1])),
            float(bbox_cfg.get("lon_max", FIRMS_DEFAULT_BBOX[2])),
            float(bbox_cfg.get("lat_max", FIRMS_DEFAULT_BBOX[3])),
        )
    elif isinstance(bbox_cfg, (list, tuple)) and len(bbox_cfg) == 4:
        bbox = tuple(float(x) for x in bbox_cfg)  # type: ignore[assignment]
    else:
        bbox = FIRMS_DEFAULT_BBOX

    raw_lb = lookback_days_override if lookback_days_override is not None else f_cfg.get("lookback_days", 3)
    lookback_days = max(1, min(int(raw_lb), 5))
    sources = list(f_cfg.get("sources") or FIRMS_DEFAULT_SOURCES)
    timeout_sec = int(f_cfg.get("timeout_sec", 25))
    eff_key = (map_key if map_key is not None else os.environ.get("FIRMS_MAP_KEY", "")).strip()

    ref_now = pd.to_datetime(now_utc, utc=True) if now_utc is not None else pd.Timestamp.now(tz="UTC")
    min_ts_sec = int((ref_now - pd.Timedelta(days=lookback_days)).timestamp())
    bbox_str = f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}"
    headers = {"User-Agent": "ThailandDustPrediction/4.0"}

    parts: List[pd.DataFrame] = []
    n_ok = 0

    for src in sources:
        text: Optional[str] = None
        if eff_key:
            api_url = f"{FIRMS_API_BASE}/{eff_key}/{src}/{bbox_str}/{lookback_days}"
            try:
                resp = requests.get(api_url, headers=headers, timeout=timeout_sec)
                resp.raise_for_status()
                body = resp.text
                if "Invalid MAP_KEY" in body or "Exceeded" in body:
                    raise RuntimeError(f"FIRMS API error for {src}: {body[:160]}")
                text = body
                n_ok += 1
            except Exception as exc:
                logger.warning("FIRMS API request failed for %s (%s); trying public NRT CSV fallback.", src, exc)

        if text is None:
            pub_url = FIRMS_PUBLIC_SEA_URLS.get(src)
            if not pub_url:
                continue
            try:
                resp = requests.get(pub_url, headers=headers, timeout=timeout_sec)
                resp.raise_for_status()
                text = resp.text
                n_ok += 1
            except Exception as exc:
                logger.warning("FIRMS public NRT fallback failed for %s (%s).", src, exc)
                continue

        parsed = parse_firms_csv_text(text, bbox=bbox, drop_low_confidence=True, min_ts_sec=min_ts_sec)
        if not parsed.empty:
            parts.append(parsed)

    if n_ok == 0:
        return empty_firms_dataframe(), False

    df = deduplicate_and_project_firms(parts)
    logger.info("Fetched %d unique NASA FIRMS hotspots across %d/%d sources.", len(df), n_ok, len(sources))
    return df, True


def _payload_to_firms_df(payload: Dict[str, Any]) -> pd.DataFrame:
    rows = payload.get("hotspots") or []
    if not rows:
        return empty_firms_dataframe()
    df = pd.DataFrame(rows)
    for col in FIRMS_TABLE_COLUMNS:
        if col not in df.columns:
            return empty_firms_dataframe()
    return deduplicate_and_project_firms([df])


def load_or_refresh_firms(
    pipeline_cfg: Dict[str, Any],
    r2: Optional[R2Storage] = None,
    r2_key: Optional[str] = None,
    cache_control: str = "public, max-age=180",
    local_cache_path: Optional[Path] = None,
    force_refresh: bool = False,
    now_utc: Optional[pd.Timestamp] = None,
    lookback_days_override: Optional[int] = None,
) -> pd.DataFrame:
    """
    Loads cached 72h FIRMS hotspots (local parquet or R2 `latest_firms`) if within `cache_ttl_hours`;
    otherwise refreshes from NASA FIRMS with graceful degradation to stale cache or empty DataFrame.
    """
    f_cfg = pipeline_cfg.get("firms") or {}
    ttl_hours = float(f_cfg.get("cache_ttl_hours", 3.0))
    ref_now = pd.to_datetime(now_utc, utc=True) if now_utc is not None else pd.Timestamp.now(tz="UTC")
    cfg_lb = int(f_cfg.get("lookback_days", 3))
    needs_wider_window = lookback_days_override is not None and int(lookback_days_override) > cfg_lb

    def _covers_requested_window(df: pd.DataFrame) -> bool:
        if not needs_wider_window:
            return True
        if df.empty or "acq_ts_sec" not in df.columns:
            return False
        span_days = (ref_now.timestamp() - int(df["acq_ts_sec"].min())) / 86400.0
        return span_days >= max(1.0, float(lookback_days_override) - 1.5)  # type: ignore[arg-type]

    stale_df: Optional[pd.DataFrame] = None

    if local_cache_path is not None and local_cache_path.exists():
        try:
            age_h = (ref_now.timestamp() - local_cache_path.stat().st_mtime) / 3600.0
            cached_df = pd.read_parquet(local_cache_path)
            if not force_refresh and age_h < ttl_hours and _covers_requested_window(cached_df):
                logger.info("Using local FIRMS cache %s (age=%.2fh < %.1fh, %d rows).", local_cache_path.name, age_h, ttl_hours, len(cached_df))
                return cached_df
            stale_df = cached_df
        except Exception as exc:
            logger.warning("Failed reading local FIRMS cache %s: %s", local_cache_path, exc)

    if r2 is not None and r2_key:
        cached = r2.get_json(r2_key, compressed=True)
        if cached and cached.get("fetched_at_utc"):
            fetched_at = pd.to_datetime(cached["fetched_at_utc"], utc=True, errors="coerce")
            if pd.notna(fetched_at):
                age_h = (ref_now - fetched_at).total_seconds() / 3600.0
                r2_df = _payload_to_firms_df(cached)
                if (not force_refresh) and age_h < ttl_hours and _covers_requested_window(r2_df):
                    logger.info("Using R2 FIRMS cache %s (age=%.2fh < %.1fh, %d rows).", r2_key, age_h, ttl_hours, len(r2_df))
                    if local_cache_path is not None:
                        local_cache_path.parent.mkdir(parents=True, exist_ok=True)
                        r2_df.to_parquet(local_cache_path, index=False)
                    return r2_df
                if stale_df is None or len(r2_df) > len(stale_df):
                    stale_df = r2_df

    fresh_df, ok = fetch_firms_hotspots(
        pipeline_cfg, now_utc=ref_now, lookback_days_override=lookback_days_override
    )
    if ok:
        if local_cache_path is not None:
            local_cache_path.parent.mkdir(parents=True, exist_ok=True)
            fresh_df.to_parquet(local_cache_path, index=False)
        if r2 is not None and r2_key:
            payload = {
                "schema_version": "1.0",
                "fetched_at_utc": ref_now.isoformat(),
                "n_hotspots": int(len(fresh_df)),
                "hotspots": [
                    {
                        "lat": round(float(r.lat), 5),
                        "lon": round(float(r.lon), 5),
                        "frp": round(float(r.frp), 2),
                        "acq_ts_sec": int(r.acq_ts_sec),
                        "ux_km": round(float(r.ux_km), 3),
                        "uy_km": round(float(r.uy_km), 3),
                    }
                    for r in fresh_df.itertuples(index=False)
                ],
            }
            r2.put_json(r2_key, payload, cache_control=cache_control, compress=True)
        return fresh_df

    if stale_df is not None:
        logger.warning("NASA FIRMS endpoints unavailable; falling back to stale FIRMS cache (%d rows).", len(stale_df))
        return stale_df

    logger.warning("NASA FIRMS endpoints unavailable and no cache exists; hotspot features will default to 0.0.")
    return empty_firms_dataframe()


def compute_causal_hotspot_features(
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    wind_u10: np.ndarray,
    wind_v10: np.ndarray,
    cycle_utc: pd.Timestamp,
    hotspots_df: Optional[pd.DataFrame],
    schema_mode: str = "v4_3feat",
    blh_m: Optional[np.ndarray] = None,
    elevation_m: Optional[np.ndarray] = None,
    master_grid_df: Optional[pd.DataFrame] = None,
    grid_xy_km: Optional[np.ndarray] = None,
    grid_tree: Optional[cKDTree] = None,
    radius_local_km: float = 100.0,
    window_local_hours: float = 24.0,
    radius_upwind_km: float = 200.0,
    window_upwind_hours: float = 48.0,
    fire_chunk_size: int = 256,
) -> Dict[str, np.ndarray]:
    """
    Computes strictly causal (`acq_ts_sec <= cycle_ts_sec`) FIRMS hotspot features for a single
    inference cycle across all grid cells using fire-centric cKDTree accumulation (<1s for 276k cells).

    Supports:
      - `schema_mode="v4_3feat"` (matches `onnx_v4` training):
          `hotspot_count_100km_24h`, `hotspot_log_frp_100km_24h`, `hotspot_upwind_frp_200km_48h`
      - `schema_mode="v41_gaussian_1feat"` (matches `dust-prediction-satelite` commit `2d49b0a`):
          `hotspot_upwind_frp_200km_48h` (Gaussian-plume ventilation-adjusted dispersion)
    """
    mode = (schema_mode or "v4_3feat").strip().lower()
    if mode not in ("v4_3feat", "v41_gaussian_1feat"):
        raise ValueError(f"Unsupported FIRMS schema_mode: {schema_mode!r}")

    n_cells = len(grid_lats)
    if mode == "v4_3feat":
        zeros_out: Dict[str, np.ndarray] = {
            "hotspot_count_100km_24h": np.zeros(n_cells, dtype=np.float32),
            "hotspot_log_frp_100km_24h": np.zeros(n_cells, dtype=np.float32),
            "hotspot_upwind_frp_200km_48h": np.zeros(n_cells, dtype=np.float32),
        }
    else:
        zeros_out = {
            "hotspot_upwind_frp_200km_48h": np.zeros(n_cells, dtype=np.float32),
        }

    if n_cells == 0 or hotspots_df is None or hotspots_df.empty:
        return zeros_out

    cycle_ts_sec = int(pd.to_datetime(cycle_utc, utc=True).timestamp())
    w48_sec = int(round(float(window_upwind_hours) * 3600.0))
    w24_sec = int(round(float(window_local_hours) * 3600.0))

    fire_ts_all = hotspots_df["acq_ts_sec"].to_numpy(dtype=np.int64)
    age_all = cycle_ts_sec - fire_ts_all
    causal_mask = (age_all >= 0) & (age_all <= w48_sec)
    if not np.any(causal_mask):
        return zeros_out

    causal_df = hotspots_df.loc[causal_mask]
    if "ux_km" in causal_df.columns and "uy_km" in causal_df.columns:
        fire_xy = np.column_stack([
            causal_df["ux_km"].to_numpy(dtype=np.float64),
            causal_df["uy_km"].to_numpy(dtype=np.float64),
        ])
    else:
        f_ux, f_uy = _WGS_TO_UTM47.transform(
            causal_df["lon"].to_numpy(dtype=np.float64),
            causal_df["lat"].to_numpy(dtype=np.float64),
        )
        fire_xy = np.column_stack([f_ux / 1000.0, f_uy / 1000.0])

    fire_ts = causal_df["acq_ts_sec"].to_numpy(dtype=np.int64)
    fire_frp = np.maximum(causal_df["frp"].to_numpy(dtype=np.float64), 0.0)

    if grid_xy_km is None:
        g_ux, g_uy = _WGS_TO_UTM47.transform(
            np.asarray(grid_lons, dtype=np.float64),
            np.asarray(grid_lats, dtype=np.float64),
        )
        cell_xy = np.column_stack([g_ux / 1000.0, g_uy / 1000.0])
    else:
        cell_xy = np.asarray(grid_xy_km, dtype=np.float64)

    tree = grid_tree if grid_tree is not None else cKDTree(cell_xy)

    u10 = np.asarray(wind_u10, dtype=np.float64)
    v10 = np.asarray(wind_v10, dtype=np.float64)
    wind_fin = np.isfinite(u10) & np.isfinite(v10)
    spd_all = np.where(wind_fin, np.hypot(np.where(wind_fin, u10, 0.0), np.where(wind_fin, v10, 0.0)), 0.0)

    n_fires = len(fire_xy)
    chunk_sz = max(1, int(fire_chunk_size))

    if mode == "v4_3feat":
        count_arr = np.zeros(n_cells, dtype=np.float32)
        frp_sum_arr = np.zeros(n_cells, dtype=np.float64)
        upwind_score_arr = np.zeros(n_cells, dtype=np.float64)
        r_local_sq = float(radius_local_km) ** 2
        decay_h = 18.0

        for f_start in range(0, n_fires, chunk_sz):
            f_end = min(f_start + chunk_sz, n_fires)
            nbr_lists = tree.query_ball_point(fire_xy[f_start:f_end], r=float(radius_upwind_km))
            for local_i, cells in enumerate(nbr_lists):
                if not cells:
                    continue
                f_idx = f_start + local_i
                c_idx = np.asarray(cells, dtype=np.int64)
                dx = fire_xy[f_idx, 0] - cell_xy[c_idx, 0]
                dy = fire_xy[f_idx, 1] - cell_xy[c_idx, 1]
                d2 = dx * dx + dy * dy
                d = np.sqrt(np.maximum(d2, 1e-6))

                age_s = int(cycle_ts_sec - fire_ts[f_idx])
                frp_raw = float(fire_frp[f_idx])
                if age_s <= w24_sec:
                    loc = d2 <= r_local_sq
                    if np.any(loc):
                        loc_c = c_idx[loc]
                        count_arr[loc_c] += 1.0
                        frp_sum_arr[loc_c] += frp_raw

                w_time = math.exp(-(age_s / 3600.0) / decay_h)
                w_dist = 10.0 / (d + 10.0)
                spd = spd_all[c_idx]
                calm = spd < 0.2
                cos_up = np.where(
                    calm,
                    0.0,
                    (-u10[c_idx] * dx - v10[c_idx] * dy) / np.maximum(spd * d, 1e-12),
                )
                align = np.where(calm, np.where(d <= 50.0, 0.5, 0.25), np.maximum(0.0, cos_up))
                eff_frp = max(frp_raw, 1.0)
                upwind_score_arr[c_idx] += eff_frp * align * w_time * w_dist

        return {
            "hotspot_count_100km_24h": count_arr,
            "hotspot_log_frp_100km_24h": np.log1p(frp_sum_arr).astype(np.float32),
            "hotspot_upwind_frp_200km_48h": np.log1p(upwind_score_arr).astype(np.float32),
        }

    # v41_gaussian_1feat (matches dust-prediction-satelite commit 2d49b0a)
    blh_arr = np.asarray(blh_m, dtype=np.float64) if blh_m is not None else np.full(n_cells, 500.0, dtype=np.float64)
    blh_eff = np.where(np.isfinite(blh_arr) & (blh_arr > 0.0), blh_arr, 500.0)
    blh_denom = np.maximum(blh_eff, 250.0)

    if elevation_m is not None:
        cell_elev = np.asarray(elevation_m, dtype=np.float64)
        has_cell_elev = np.isfinite(cell_elev)
    else:
        cell_elev = np.full(n_cells, np.nan, dtype=np.float64)
        has_cell_elev = np.zeros(n_cells, dtype=bool)

    if "elevation_m" in causal_df.columns:
        fire_elev = pd.to_numeric(causal_df["elevation_m"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    elif master_grid_df is not None and "elevation_m" in master_grid_df.columns and len(master_grid_df) > 0:
        if grid_xy_km is not None and len(master_grid_df) == n_cells:
            _, f_nn = tree.query(fire_xy, k=1)
            m_elev = pd.to_numeric(master_grid_df["elevation_m"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            fire_elev = m_elev[f_nn]
        else:
            if "utm_x" in master_grid_df.columns and "utm_y" in master_grid_df.columns:
                mg_xy = np.column_stack([
                    master_grid_df["utm_x"].to_numpy(dtype=np.float64) / 1000.0,
                    master_grid_df["utm_y"].to_numpy(dtype=np.float64) / 1000.0,
                ])
            else:
                mg_ux, mg_uy = _WGS_TO_UTM47.transform(
                    master_grid_df["centroid_lon"].to_numpy(dtype=np.float64),
                    master_grid_df["centroid_lat"].to_numpy(dtype=np.float64),
                )
                mg_xy = np.column_stack([mg_ux / 1000.0, mg_uy / 1000.0])
            _, f_nn = cKDTree(mg_xy).query(fire_xy, k=1)
            m_elev = pd.to_numeric(master_grid_df["elevation_m"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            fire_elev = m_elev[f_nn]
    elif np.any(has_cell_elev):
        _, f_nn = tree.query(fire_xy, k=1)
        fire_elev = np.where(has_cell_elev[f_nn], cell_elev[f_nn], 0.0)
    else:
        fire_elev = np.zeros(len(causal_df), dtype=np.float64)

    upwind_score_arr = np.zeros(n_cells, dtype=np.float64)
    decay_h = 24.0

    for f_start in range(0, n_fires, chunk_sz):
        f_end = min(f_start + chunk_sz, n_fires)
        nbr_lists = tree.query_ball_point(fire_xy[f_start:f_end], r=float(radius_upwind_km))
        for local_i, cells in enumerate(nbr_lists):
            if not cells:
                continue
            f_idx = f_start + local_i
            c_idx = np.asarray(cells, dtype=np.int64)
            dx = fire_xy[f_idx, 0] - cell_xy[c_idx, 0]
            dy = fire_xy[f_idx, 1] - cell_xy[c_idx, 1]
            d = np.sqrt(np.maximum(dx * dx + dy * dy, 1e-6))

            age_h = (cycle_ts_sec - int(fire_ts[f_idx])) / 3600.0
            eff_frp = max(float(fire_frp[f_idx]), 1.0)
            w_dist = 10.0 / (d + 10.0)

            spd = spd_all[c_idx]
            calm = spd < 0.3

            cos_up = np.where(
                calm,
                0.0,
                np.maximum(0.0, (-u10[c_idx] * dx - v10[c_idx] * dy) / np.maximum(spd * d, 1e-12)),
            )
            align_wind = cos_up * cos_up * cos_up
            v_kmh = np.maximum(spd * 3.6, 2.0)
            t_trav = d / v_kmh
            sigma_t = np.maximum(4.0, 0.4 * t_trav)
            w_adv_wind = np.exp(-0.5 * ((age_h - t_trav) / sigma_t) ** 2) * math.exp(-age_h / decay_h)

            align = np.where(calm, np.where(d <= 30.0, 0.5, 0.05), align_wind)
            w_adv = np.where(calm, math.exp(-age_h / 12.0), w_adv_wind)

            dz = np.where(has_cell_elev[c_idx], np.maximum(0.0, cell_elev[c_idx] - fire_elev[f_idx]), 0.0)
            w_elev = np.where(has_cell_elev[c_idx], np.exp(-dz / blh_denom[c_idx]), 1.0)

            upwind_score_arr[c_idx] += eff_frp * align * w_adv * w_dist * w_elev

    vent = np.maximum(blh_eff / 500.0, 0.25) * (np.maximum(spd_all, 0.5) + 1.0)
    return {
        "hotspot_upwind_frp_200km_48h": np.log1p(upwind_score_arr / vent).astype(np.float32),
    }
