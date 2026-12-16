"""CPU-only Stage-2 Topography-Aware Residual Cross-Attention ONNX Runner."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyproj
from scipy.spatial import cKDTree

from src.inference.ensemble import apply_cqr_to_preds, resolve_cqr_margins
from src.inference.onnx_runner import _build_ort_session, discover_stage2_manifest, resolve_regime
from src.inference.scaler import NumpyFoldScaler

logger = logging.getLogger(__name__)
_WGS_TO_UTM47 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32647", always_xy=True)

STAGE2_QUERY_COLS: Tuple[str, ...] = (
    "prior_log_p50",
    "prior_log_p10",
    "prior_log_p90",
    "prior_log_width",
    "prior_asym_ratio",
    "has_stage1_quantiles",
    "cloud_occluded_flag",
    "imputed_flag",
    "cloud_cover_pct",
    "elevation_m",
    "tpi_index",
    "relief_m",
    "slope_deg",
    "dist_coast_km",
    "blh_m",
    "wind_speed_10m",
    "wind_u10",
    "wind_v10",
    "dewpoint_depression",
    "humidity_mean_surround",
    "hotspot_upwind_frp_200km_48h",
)

STAGE2_NBR_COLS: Tuple[str, ...] = (
    "r_lag0",
    "r_lag3h",
    "r_lag6h",
    "r_trend",
    "age_hours_norm",
    "nbr_log_obs",
    "nbr_log_p50",
    "nbr_log_width",
    "nbr_elev_m",
    "nbr_cloud_flag",
)

STAGE2_EDGE_COLS: Tuple[str, ...] = (
    "dx_norm",
    "dy_norm",
    "dist_norm",
    "log_dist_norm",
    "sin_az",
    "cos_az",
    "delta_elev_km",
    "abs_delta_elev_over_blh",
    "ridge_barrier_km",
    "upwind_alignment",
)


def compute_station_list_hash(
    stations_df: pd.DataFrame,
    n_grid_cells: int = 0,
    elev_checksum: float = 0.0,
) -> str:
    """Computes a deterministic SHA-256 hash over sorted stations + master grid fingerprint."""
    if stations_df.empty:
        return hashlib.sha256(f"empty|{n_grid_cells}|{elev_checksum:.2f}".encode("utf-8")).hexdigest()
    records = sorted(
        (
            str(r.station_id),
            round(float(r.lat), 5),
            round(float(r.lon), 5),
        )
        for r in stations_df.itertuples(index=False)
        if np.isfinite(r.lat) and np.isfinite(r.lon)
    )
    payload = json.dumps(
        {"n_cells": int(n_grid_cells), "elev_sum": round(float(elev_checksum), 2), "stations": records},
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _build_dem_raster_lookup(master_df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Builds an O(1) 2D elevation raster lookup when `grid_row`/`grid_col` lattice exists."""
    if not {"grid_row", "grid_col", "utm_x", "utm_y", "elevation_m"}.issubset(master_df.columns):
        return None
    if len(master_df) < 2:
        return None
    rows = master_df["grid_row"].to_numpy(dtype=np.int32)
    cols = master_df["grid_col"].to_numpy(dtype=np.int32)
    ux_km = master_df["utm_x"].to_numpy(dtype=np.float64) / 1000.0
    uy_km = master_df["utm_y"].to_numpy(dtype=np.float64) / 1000.0
    c_min, c_max = int(cols.min()), int(cols.max())
    r_min, r_max = int(rows.min()), int(rows.max())
    if c_max <= c_min or r_max <= r_min:
        return None

    i_cmin = int(np.argmin(cols))
    i_cmax = int(np.argmax(cols))
    i_rmin = int(np.argmin(rows))
    i_rmax = int(np.argmax(rows))
    dx_km = (ux_km[i_cmax] - ux_km[i_cmin]) / float(c_max - c_min)
    dy_km = (uy_km[i_rmax] - uy_km[i_rmin]) / float(r_max - r_min)
    if abs(dx_km) < 1e-6 or abs(dy_km) < 1e-6:
        return None

    origin_x_km = ux_km[i_cmin] - cols[i_cmin] * dx_km
    origin_y_top_km = uy_km[i_rmin] - rows[i_rmin] * dy_km
    height = r_max + 1
    width = c_max + 1

    elev_raster = np.full((height, width), np.nan, dtype=np.float64)
    elev_vals = pd.to_numeric(master_df["elevation_m"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    elev_raster[rows, cols] = elev_vals
    return {
        "elev_raster": elev_raster,
        "origin_x_km": origin_x_km,
        "origin_y_top_km": origin_y_top_km,
        "dx_km": dx_km,
        "dy_km": dy_km,
        "height": height,
        "width": width,
    }


def compute_ridge_barriers_for_pairs(
    src_xy_km: np.ndarray,
    src_elev_m: np.ndarray,
    dst_xy_km: np.ndarray,
    dst_elev_m: np.ndarray,
    master_tree: Optional[cKDTree],
    master_elev_m: Optional[np.ndarray],
    n_samples: int = 16,
    chunk_size: int = 200_000,
    raster_lookup: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Computes terrain ridge barrier prominence (meters) along the straight line between
    each query cell `src[i]` and neighbor station `dst[i]`:
        h_barrier = max(0, max_{p along path} DEM(p) - max(elev_src, elev_dst))
    Uses O(1) raster lookup on orthogonal 2 km grid cells (falling back to `cKDTree` only
    for off-grid/coastal samples) for >10x speedup with bit-exact parity.
    """
    n_pairs = len(src_xy_km)
    if n_pairs == 0 or (master_tree is None and raster_lookup is None) or master_elev_m is None:
        return np.zeros(n_pairs, dtype=np.float32)

    alphas = np.linspace(0.0, 1.0, int(n_samples) + 2, dtype=np.float64)[1:-1]
    out = np.zeros(n_pairs, dtype=np.float32)
    s_xy = np.asarray(src_xy_km, dtype=np.float64)
    d_xy = np.asarray(dst_xy_km, dtype=np.float64)
    s_el = np.asarray(src_elev_m, dtype=np.float64)
    d_el = np.asarray(dst_elev_m, dtype=np.float64)

    for start in range(0, n_pairs, chunk_size):
        end = min(start + chunk_size, n_pairs)
        m = end - start
        px = s_xy[start:end, None, 0] + alphas[None, :] * (d_xy[start:end, None, 0] - s_xy[start:end, None, 0])
        py = s_xy[start:end, None, 1] + alphas[None, :] * (d_xy[start:end, None, 1] - s_xy[start:end, None, 1])

        if raster_lookup is not None:
            q_col = np.rint((px - raster_lookup["origin_x_km"]) / raster_lookup["dx_km"]).astype(np.int32)
            q_row = np.rint((py - raster_lookup["origin_y_top_km"]) / raster_lookup["dy_km"]).astype(np.int32)
            h, w = raster_lookup["height"], raster_lookup["width"]
            in_b = (q_row >= 0) & (q_row < h) & (q_col >= 0) & (q_col < w)
            r_clip = np.clip(q_row, 0, h - 1)
            c_clip = np.clip(q_col, 0, w - 1)
            path_elev = np.where(in_b, raster_lookup["elev_raster"][r_clip, c_clip], np.nan)
            miss = ~np.isfinite(path_elev)
            if np.any(miss) and master_tree is not None:
                miss_pts = np.column_stack([px[miss], py[miss]])
                _, nn_idx = master_tree.query(miss_pts, k=1)
                path_elev[miss] = master_elev_m[nn_idx]
        else:
            assert master_tree is not None
            pts = np.column_stack([px.ravel(), py.ravel()])
            _, nn_idx = master_tree.query(pts, k=1)
            path_elev = master_elev_m[nn_idx].reshape(m, len(alphas))

        max_path_elev = np.max(path_elev, axis=1)
        endpoint_max = np.maximum(s_el[start:end], d_el[start:end])
        out[start:end] = np.maximum(0.0, max_path_elev - endpoint_max).astype(np.float32)

    return out


def load_or_build_stage2_grid_graph(
    master_df: pd.DataFrame,
    stations_meta_df: pd.DataFrame,
    station_cell_map: Dict[str, int],
    cache_path: Optional[Path] = None,
    k_pool: int = 24,
    max_dist_km: float = 200.0,
) -> Dict[str, Any]:
    """
    Loads cached static grid-to-station graph (`cache/stage2_grid_graph.npz`) if station list
    and master DEM match, or builds it via UTM47N `cKDTree` + 16-point DEM ridge barrier sampling.
    """
    n_cells = len(master_df)
    cell_elev = pd.to_numeric(master_df["elevation_m"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    elev_sum = float(np.sum(cell_elev))

    active_rows = [
        {
            "station_id": str(r.station_id),
            "lat": float(r.lat),
            "lon": float(r.lon),
            "cell_idx": int(station_cell_map[str(r.station_id)]),
        }
        for r in stations_meta_df.itertuples(index=False)
        if str(r.station_id) in station_cell_map and np.isfinite(r.lat) and np.isfinite(r.lon)
    ]
    active_rows.sort(key=lambda x: x["station_id"])
    active_df = pd.DataFrame(active_rows)
    st_hash = compute_station_list_hash(active_df, n_grid_cells=n_cells, elev_checksum=elev_sum)

    if cache_path is not None and cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as z:
                cached_hash = str(z["station_hash"].item()) if "station_hash" in z else ""
                cached_k = int(z["k_pool"].item()) if "k_pool" in z else 0
                if cached_hash == st_hash and cached_k == int(k_pool):
                    logger.info("Loaded cached Stage-2 grid graph (%s, %d stations).", cache_path.name, len(active_df))
                    return {
                        "station_hash": cached_hash,
                        "station_ids": [str(s) for s in z["station_ids"].tolist()],
                        "station_elev_m": z["station_elev_m"].astype(np.float32),
                        "cell_nbr_station_idx": z["cell_nbr_station_idx"].astype(np.int32),
                        "cell_nbr_dist_km": z["cell_nbr_dist_km"].astype(np.float32),
                        "cell_edge_base": z["cell_edge_base"].astype(np.float32),
                    }
        except Exception as exc:
            logger.warning("Failed loading cached Stage-2 graph %s (%s); rebuilding.", cache_path, exc)

    kp = int(k_pool)
    cell_nbr_station_idx = np.full((n_cells, kp), -1, dtype=np.int32)
    cell_nbr_dist_km = np.full((n_cells, kp), np.float32(max_dist_km), dtype=np.float32)
    cell_edge_base = np.zeros((n_cells, kp, 8), dtype=np.float32)

    if active_df.empty or n_cells == 0:
        return {
            "station_hash": st_hash,
            "station_ids": [],
            "station_elev_m": np.zeros(0, dtype=np.float32),
            "cell_nbr_station_idx": cell_nbr_station_idx,
            "cell_nbr_dist_km": cell_nbr_dist_km,
            "cell_edge_base": cell_edge_base,
        }

    cell_x_km = master_df["utm_x"].to_numpy(dtype=np.float64) / 1000.0
    cell_y_km = master_df["utm_y"].to_numpy(dtype=np.float64) / 1000.0
    cell_xy_km = np.column_stack([cell_x_km, cell_y_km])

    stn_ids = active_df["station_id"].tolist()
    stn_cells = active_df["cell_idx"].to_numpy(dtype=np.int64)
    stn_ux, stn_uy = _WGS_TO_UTM47.transform(
        active_df["lon"].to_numpy(dtype=np.float64),
        active_df["lat"].to_numpy(dtype=np.float64),
    )
    stn_xy_km = np.column_stack([stn_ux / 1000.0, stn_uy / 1000.0])
    stn_elev_m = cell_elev[stn_cells].astype(np.float32)
    n_stn = len(stn_ids)

    stn_tree = cKDTree(stn_xy_km)
    q_k = min(n_stn, kp)
    dists, idxs = stn_tree.query(cell_xy_km, k=q_k, distance_upper_bound=float(max_dist_km))
    if q_k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    valid = np.isfinite(dists) & (idxs < n_stn) & (dists <= float(max_dist_km))
    cell_nbr_station_idx[:, :q_k] = np.where(valid, idxs, -1).astype(np.int32)
    cell_nbr_dist_km[:, :q_k] = np.where(valid, dists, float(max_dist_km)).astype(np.float32)

    v_cells, v_slots = np.nonzero(valid)
    if len(v_cells) > 0:
        v_stns = cell_nbr_station_idx[v_cells, v_slots]
        v_dists = np.maximum(cell_nbr_dist_km[v_cells, v_slots].astype(np.float64), 1e-6)
        dx = stn_xy_km[v_stns, 0] - cell_xy_km[v_cells, 0]
        dy = stn_xy_km[v_stns, 1] - cell_xy_km[v_cells, 1]

        dist_scale = max(float(max_dist_km), 1.0)
        log_dist_scale = max(math.log1p(dist_scale), 1e-6)
        sin_az = dx / v_dists
        cos_az = dy / v_dists
        d_el_km = np.clip((cell_elev[v_cells] - stn_elev_m[v_stns].astype(np.float64)) / 1000.0, -3.0, 3.0)

        master_tree = cKDTree(cell_xy_km)
        raster_lookup = _build_dem_raster_lookup(master_df)
        barriers_m = compute_ridge_barriers_for_pairs(
            src_xy_km=cell_xy_km[v_cells],
            src_elev_m=cell_elev[v_cells],
            dst_xy_km=stn_xy_km[v_stns],
            dst_elev_m=stn_elev_m[v_stns],
            master_tree=master_tree,
            master_elev_m=cell_elev,
            n_samples=16,
            raster_lookup=raster_lookup,
        )
        barriers_km = np.clip(barriers_m / 1000.0, 0.0, 3.0).astype(np.float32)

        cell_edge_base[v_cells, v_slots, 0] = (dx / dist_scale).astype(np.float32)
        cell_edge_base[v_cells, v_slots, 1] = (dy / dist_scale).astype(np.float32)
        cell_edge_base[v_cells, v_slots, 2] = (v_dists / dist_scale).astype(np.float32)
        cell_edge_base[v_cells, v_slots, 3] = (np.log1p(v_dists) / log_dist_scale).astype(np.float32)
        cell_edge_base[v_cells, v_slots, 4] = sin_az.astype(np.float32)
        cell_edge_base[v_cells, v_slots, 5] = cos_az.astype(np.float32)
        cell_edge_base[v_cells, v_slots, 6] = d_el_km.astype(np.float32)
        cell_edge_base[v_cells, v_slots, 7] = barriers_km

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp_path,
            station_hash=np.array(st_hash),
            k_pool=np.array(kp, dtype=np.int32),
            station_ids=np.array(stn_ids),
            station_elev_m=stn_elev_m,
            cell_nbr_station_idx=cell_nbr_station_idx,
            cell_nbr_dist_km=cell_nbr_dist_km,
            cell_edge_base=cell_edge_base,
        )
        tmp_path.replace(cache_path)
        logger.info("Built & cached Stage-2 grid graph -> %s (%d cells x %d pool, %d active pairs).",
                    cache_path.name, n_cells, kp, len(v_cells))

    return {
        "station_hash": st_hash,
        "station_ids": stn_ids,
        "station_elev_m": stn_elev_m,
        "cell_nbr_station_idx": cell_nbr_station_idx,
        "cell_nbr_dist_km": cell_nbr_dist_km,
        "cell_edge_base": cell_edge_base,
    }


def _lookup_nearest_in_sorted(
    ts_arr: np.ndarray,
    val_arr: np.ndarray,
    target_ts_sec: int,
    max_tol_sec: int,
    max_ts_sec: Optional[int] = None,
) -> Optional[Tuple[int, float]]:
    """Finds nearest causal (`ts <= max_ts_sec`) sample within `max_tol_sec` of `target_ts_sec`."""
    m = len(ts_arr)
    if m == 0:
        return None
    pos_r = int(np.searchsorted(ts_arr, target_ts_sec, side="left"))
    best_idx = -1
    best_err = max_tol_sec + 1
    for cand in (pos_r - 1, pos_r):
        if 0 <= cand < m:
            t_c = int(ts_arr[cand])
            if max_ts_sec is not None and t_c > max_ts_sec:
                continue
            err = abs(t_c - target_ts_sec)
            if err <= max_tol_sec and err < best_err:
                best_err = err
                best_idx = cand
    if best_idx < 0:
        return None
    return int(ts_arr[best_idx]), float(val_arr[best_idx])


def build_station_residual_table(
    station_ids: Sequence[str],
    station_cell_map: Dict[str, int],
    station_elev_m: np.ndarray,
    cycle_utc: pd.Timestamp,
    history_7d_df: Optional[pd.DataFrame],
    pred_history: Optional[Dict[str, Any]],
    stage1_raw_preds: Dict[str, np.ndarray],
    cloud_occluded_flag: np.ndarray,
    max_lag_hours: float = 6.0,
    lag_tol_sec: int = 2700,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Builds per-station causal residual vectors `(N_stn, 10)` in exact `STAGE2_NBR_COLS` order
    and boolean active mask `(N_stn,)`.

    Uses `obs(t, t-3h, t-6h)` vs `stage1_ensemble(t, t-3h, t-6h)` cleanly without Stage-2 feedback.
    Falls back to `r_lag0` when `t-3h`/`t-6h` prior history is unavailable (cold start).
    """
    n_stn = len(station_ids)
    nbr_raw = np.zeros((n_stn, len(STAGE2_NBR_COLS)), dtype=np.float32)
    nbr_active = np.zeros(n_stn, dtype=bool)
    if n_stn == 0 or history_7d_df is None or history_7d_df.empty:
        return nbr_raw, nbr_active

    cur_ts_sec = int(pd.to_datetime(cycle_utc, utc=True).timestamp())
    max_lag_sec = int(round(float(max_lag_hours) * 3600.0))
    max_lag_h = max(float(max_lag_hours), 1.0)

    # Index valid causal observations <= cur_ts_sec per station
    obs_by_sid: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    df_sub = history_7d_df[["station_id", "timestamp_utc", "pm25"]].copy()
    df_sub["pm25"] = pd.to_numeric(df_sub["pm25"], errors="coerce")
    df_sub = df_sub[df_sub["pm25"].notna() & (df_sub["pm25"] >= 0.0)]
    if not df_sub.empty:
        df_sub["_ts_sec"] = (
            (pd.to_datetime(df_sub["timestamp_utc"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC"))
            // pd.Timedelta("1s")
        ).astype(np.int64)
        df_sub = df_sub[(df_sub["_ts_sec"] <= cur_ts_sec) & (df_sub["_ts_sec"] >= cur_ts_sec - max_lag_sec - lag_tol_sec)]
        for sid, grp in df_sub.groupby("station_id", sort=False):
            g = grp.sort_values("_ts_sec")
            obs_by_sid[str(sid)] = (
                g["_ts_sec"].to_numpy(dtype=np.int64),
                np.clip(g["pm25"].to_numpy(dtype=np.float64), 0.0, 1000.0),
            )

    # Index historical Stage-1 priors (`stage1_ensemble`) per station
    s1_hist_by_sid: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if pred_history:
        for sid, entry in pred_history.items():
            ts_list = entry.get("ts") or []
            s1_vals = (entry.get("models") or {}).get("stage1_ensemble")
            if not ts_list or not s1_vals:
                continue
            pairs = [
                (int(t), float(v))
                for t, v in zip(ts_list, s1_vals)
                if v is not None and np.isfinite(v) and int(t) <= cur_ts_sec + lag_tol_sec
            ]
            if pairs:
                pairs.sort(key=lambda x: x[0])
                s1_hist_by_sid[str(sid)] = (
                    np.array([p[0] for p in pairs], dtype=np.int64),
                    np.clip(np.array([p[1] for p in pairs], dtype=np.float64), 0.0, 1000.0),
                )

    s1_p50_cur_all = np.clip(np.asarray(stage1_raw_preds["p50"], dtype=np.float64), 0.0, 1000.0)
    has_q_cur = "p10" in stage1_raw_preds and "p90" in stage1_raw_preds
    if has_q_cur:
        s1_p10_cur_all = np.clip(np.asarray(stage1_raw_preds["p10"], dtype=np.float64), 0.0, 1000.0)
        s1_p90_cur_all = np.maximum(np.clip(np.asarray(stage1_raw_preds["p90"], dtype=np.float64), 0.0, 1000.0), s1_p50_cur_all)
        s1_p10_cur_all = np.minimum(s1_p10_cur_all, s1_p50_cur_all)
    else:
        s1_p10_cur_all = s1_p50_cur_all
        s1_p90_cur_all = s1_p50_cur_all

    def _resolve_s1_p50(sid: str, c_idx: int, ts_sec: int) -> Optional[float]:
        # Current cycle uses live Stage-1 prior directly
        if abs(ts_sec - cur_ts_sec) <= lag_tol_sec:
            return float(s1_p50_cur_all[c_idx])
        hist_pair = s1_hist_by_sid.get(sid)
        if hist_pair is not None:
            match = _lookup_nearest_in_sorted(hist_pair[0], hist_pair[1], ts_sec, max_tol_sec=lag_tol_sec)
            if match is not None:
                return match[1]
            # Also check hourly-bucket match if Air4Thai obs is on :00 and pred_history was bucketed
            ts_hr = (ts_sec // 3600) * 3600
            match_hr = _lookup_nearest_in_sorted(hist_pair[0], hist_pair[1], ts_hr, max_tol_sec=lag_tol_sec)
            if match_hr is not None:
                return match_hr[1]
        return None

    for s_i, sid in enumerate(station_ids):
        obs_pair = obs_by_sid.get(sid)
        c_idx = station_cell_map.get(sid)
        if obs_pair is None or c_idx is None:
            continue

        o_ts, o_vals = obs_pair
        # Latest causal obs within [t - max_lag_hours, t]
        pos_lat = int(np.searchsorted(o_ts, cur_ts_sec, side="right")) - 1
        if pos_lat < 0:
            continue
        ts_lat = int(o_ts[pos_lat])
        age_sec = cur_ts_sec - ts_lat
        if age_sec < 0 or age_sec > max_lag_sec:
            continue

        obs_lat = float(o_vals[pos_lat])
        s1_lat = _resolve_s1_p50(sid, c_idx, ts_lat)
        if s1_lat is None:
            # Cold-start fallback for latest obs if pred_history hasn't accumulated yet
            s1_lat = float(s1_p50_cur_all[c_idx])

        l_obs_0 = math.log1p(obs_lat)
        l_p50_0 = math.log1p(s1_lat)
        r0 = l_obs_0 - l_p50_0

        # Lag 3h
        r1 = r0
        m3 = _lookup_nearest_in_sorted(o_ts, o_vals, cur_ts_sec - 3 * 3600, max_tol_sec=lag_tol_sec, max_ts_sec=cur_ts_sec)
        if m3 is not None:
            s1_3 = _resolve_s1_p50(sid, c_idx, m3[0])
            if s1_3 is not None:
                r1 = math.log1p(m3[1]) - math.log1p(s1_3)

        # Lag 6h (falls back to r1 -> r0, matching training Stage2ResidualDataset)
        r2 = r1
        m6 = _lookup_nearest_in_sorted(o_ts, o_vals, cur_ts_sec - 6 * 3600, max_tol_sec=lag_tol_sec, max_ts_sec=cur_ts_sec)
        if m6 is not None:
            s1_6 = _resolve_s1_p50(sid, c_idx, m6[0])
            if s1_6 is not None:
                r2 = math.log1p(m6[1]) - math.log1p(s1_6)

        l10_c = math.log1p(float(s1_p10_cur_all[c_idx]))
        l90_c = math.log1p(float(s1_p90_cur_all[c_idx]))
        nbr_width = max(l90_c - l10_c, 0.0)

        nbr_raw[s_i] = [
            r0,
            r1,
            r2,
            r0 - r2,
            (age_sec / 3600.0) / max_lag_h,
            l_obs_0,
            l_p50_0,
            nbr_width,
            float(station_elev_m[s_i]),
            float(cloud_occluded_flag[c_idx]),
        ]
        nbr_active[s_i] = True

    return nbr_raw, nbr_active


def _build_stage2_query_features(
    stage1_raw_preds: Dict[str, np.ndarray],
    latest_dyn: Dict[str, np.ndarray],
    master_df: pd.DataFrame,
    eval_indices: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds `(prior_q_raw, query_raw, blh_vals, u10_vals, v10_vals)` for `eval_indices`."""
    idx = np.asarray(eval_indices, dtype=np.int64)
    n_eval = len(idx)

    p50 = np.clip(np.asarray(stage1_raw_preds["p50"], dtype=np.float32)[idx], 0.0, 1000.0)
    has_q = "p10" in stage1_raw_preds and "p90" in stage1_raw_preds
    if has_q:
        p10 = np.clip(np.asarray(stage1_raw_preds["p10"], dtype=np.float32)[idx], 0.0, 1000.0)
        p90 = np.maximum(np.clip(np.asarray(stage1_raw_preds["p90"], dtype=np.float32)[idx], 0.0, 1000.0), p50)
        p10 = np.minimum(p10, p50)
        has_q_arr = np.ones(n_eval, dtype=np.float32)
    else:
        p10 = p50.copy()
        p90 = p50.copy()
        has_q_arr = np.zeros(n_eval, dtype=np.float32)

    prior_q_raw = np.column_stack([p10, p50, p90]).astype(np.float32)
    l10 = np.log1p(p10)
    l50 = np.log1p(p50)
    l90 = np.log1p(p90)
    lwidth = np.maximum(l90 - l10, 0.0).astype(np.float32)
    lasym = ((l90 - l50) / (lwidth + 0.05)).astype(np.float32)

    def _dyn(col: str, default: float = 0.0) -> np.ndarray:
        arr = latest_dyn.get(col)
        if arr is None:
            return np.full(n_eval, np.float32(default), dtype=np.float32)
        sub = np.asarray(arr, dtype=np.float32)[idx]
        return np.where(np.isfinite(sub), sub, np.float32(default)).astype(np.float32)

    def _stat(col: str, default: float = 0.0) -> np.ndarray:
        if col not in master_df.columns:
            return np.full(n_eval, np.float32(default), dtype=np.float32)
        sub = pd.to_numeric(master_df[col], errors="coerce").to_numpy(dtype=np.float32)[idx]
        return np.where(np.isfinite(sub), sub, np.float32(default)).astype(np.float32)

    blh = np.maximum(_dyn("blh_m", 500.0), 50.0)
    u10 = _dyn("wind_u10", 0.0)
    v10 = _dyn("wind_v10", 0.0)

    query_raw = np.column_stack([
        l50,
        l10,
        l90,
        lwidth,
        lasym,
        has_q_arr,
        _dyn("cloud_occluded_flag", 0.0),
        _dyn("imputed_flag", 0.0),
        _dyn("cloud_cover_pct", 0.0),
        _stat("elevation_m", 0.0),
        _stat("tpi_index", 0.0),
        _stat("relief_m", 0.0),
        _stat("slope_deg", 0.0),
        _stat("dist_coast_km", 0.0),
        blh,
        _dyn("wind_speed_10m", 0.0),
        u10,
        v10,
        _dyn("dewpoint_depression", 5.0),
        _dyn("humidity_mean_surround", 70.0),
        _dyn("hotspot_upwind_frp_200km_48h", 0.0),
    ]).astype(np.float32)

    return prior_q_raw, query_raw, blh, u10, v10


def _run_stage2_inference(
    manifest_path: Path,
    graph: Dict[str, Any],
    nbr_raw_table: np.ndarray,
    nbr_active_mask: np.ndarray,
    stage1_raw_preds: Dict[str, np.ndarray],
    latest_dyn: Dict[str, np.ndarray],
    master_df: pd.DataFrame,
    eval_indices: np.ndarray,
    min_excl_km: float = 0.0,
    query_station_ids: Optional[Sequence[str]] = None,
    k_neighbors: int = 10,
    batch_size: int = 1024,
    intra_op_threads: int = 4,
    inter_op_threads: int = 1,
    cqr_override: Optional[Dict[str, Any]] = None,
    regime: str = "day",
    clip_min: float = 0.0,
    clip_max: float = 1000.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Shared batched Stage-2 ONNX inference engine for full-grid and Strict LOSO evaluation."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    exp_dir = manifest_path.parent
    folds = manifest.get("folds") or []
    if not folds:
        raise ValueError(f"No folds found in Stage-2 manifest: {manifest_path}")

    eval_idx = np.asarray(eval_indices, dtype=np.int64)
    n_eval = len(eval_idx)
    if n_eval == 0:
        empty = np.zeros(0, dtype=np.float32)
        return {"p10": empty, "p50": empty, "p90": empty}, {
            "n_active_stations": int(np.sum(nbr_active_mask)),
            "mean_active_nbrs": 0.0,
        }

    prior_q_raw, query_raw, blh_vals, u10_vals, v10_vals = _build_stage2_query_features(
        stage1_raw_preds=stage1_raw_preds,
        latest_dyn=latest_dyn,
        master_df=master_df,
        eval_indices=eval_idx,
    )

    g_nbr_idx = graph["cell_nbr_station_idx"]
    g_dist_km = graph["cell_nbr_dist_km"]
    g_edge_base = graph["cell_edge_base"]
    stn_ids = graph["station_ids"]
    stn_id_to_idx = {sid: i for i, sid in enumerate(stn_ids)}

    is_full_grid = (n_eval == len(master_df)) and np.array_equal(eval_idx, np.arange(n_eval, dtype=np.int64))
    if query_station_ids is not None:
        if len(query_station_ids) != n_eval:
            raise ValueError("query_station_ids length must match eval_indices length.")
        self_idx_all = np.array([stn_id_to_idx.get(str(sid), -2) for sid in query_station_ids], dtype=np.int32)
    else:
        self_idx_all = None

    k_sel = int(k_neighbors)
    c_nbr = len(STAGE2_NBR_COLS)
    c_edge = len(STAGE2_EDGE_COLS)
    wspd_all = np.hypot(u10_vals, v10_vals)

    # Load all fold ONNX sessions & scalers once, then stream batches to keep peak RAM < ~15 MB
    fold_runtimes = []
    for f_entry in folds:
        onnx_path = exp_dir / Path(f_entry["onnx_file"]).name
        sess = _build_ort_session(onnx_path, intra_op_threads=intra_op_threads, inter_op_threads=inter_op_threads)
        fold_runtimes.append((
            sess,
            sess.get_outputs()[0].name,
            NumpyFoldScaler.from_manifest_dict(f_entry["query_scaler"]),
            np.asarray(f_entry["nbr_center"], dtype=np.float32),
            np.maximum(np.asarray(f_entry["nbr_scale"], dtype=np.float32), 1e-5),
        ))

    n_folds = float(len(fold_runtimes))
    out_sum = np.zeros((n_eval, 3), dtype=np.float64)
    total_active_nbrs = 0.0
    min_excl = float(min_excl_km)

    try:
        for start in range(0, n_eval, int(batch_size)):
            end = min(start + int(batch_size), n_eval)
            m_b = end - start
            b_sel = slice(start, end) if is_full_grid else eval_idx[start:end]

            b_stn_idx = g_nbr_idx[b_sel]
            b_dist_km = g_dist_km[b_sel]
            b_eb = g_edge_base[b_sel]

            cand_valid = (b_stn_idx >= 0) & (b_dist_km >= min_excl)
            if np.any(cand_valid):
                cand_valid = cand_valid & nbr_active_mask[np.maximum(b_stn_idx, 0)]
            if self_idx_all is not None:
                cand_valid = cand_valid & (b_stn_idx != self_idx_all[start:end, None])

            # Vectorized top-K selection preserving distance order
            sel_slots = np.argsort(~cand_valid, axis=1, kind="stable")[:, :k_sel]
            rows_ar = np.arange(m_b, dtype=np.int64)[:, None]
            b_valid = cand_valid[rows_ar, sel_slots].astype(np.float32)
            total_active_nbrs += float(np.sum(b_valid))

            sel_stn = np.where(b_valid > 0.0, b_stn_idx[rows_ar, sel_slots], 0)
            b_raw_nbr = nbr_raw_table[sel_stn] * b_valid[:, :, None]  # (B, K, 10)
            eb = b_eb[rows_ar, sel_slots]                              # (B, K, 8)

            b_blh = np.maximum(blh_vals[start:end], 100.0)[:, None]
            elev_over_blh = np.minimum((np.abs(eb[:, :, 6]) * 1000.0) / b_blh, 5.0).astype(np.float32)
            b_wspd = wspd_all[start:end][:, None]
            calm = b_wspd <= 0.3
            upwind_align = np.where(
                calm,
                0.0,
                (u10_vals[start:end, None] * (-eb[:, :, 4]) + v10_vals[start:end, None] * (-eb[:, :, 5]))
                / np.maximum(b_wspd, 1e-6),
            ).astype(np.float32)

            b_edge_feat = np.zeros((m_b, k_sel, c_edge), dtype=np.float32)
            b_edge_feat[:, :, :7] = eb[:, :, :7]
            b_edge_feat[:, :, 7] = elev_over_blh
            b_edge_feat[:, :, 8] = eb[:, :, 7]
            b_edge_feat[:, :, 9] = upwind_align
            b_edge_feat *= b_valid[:, :, None]

            b_prior = np.ascontiguousarray(prior_q_raw[start:end], dtype=np.float32)
            b_q_raw = query_raw[start:end]
            b_edge_c = np.ascontiguousarray(b_edge_feat, dtype=np.float32)
            b_valid_c = np.ascontiguousarray(b_valid, dtype=np.float32)

            for sess, out_name, q_scaler, nbr_center, nbr_scale in fold_runtimes:
                x_q = np.ascontiguousarray(q_scaler.transform(b_q_raw), dtype=np.float32)
                x_n = np.clip((b_raw_nbr - nbr_center) / nbr_scale, -10.0, 10.0).astype(np.float32)
                x_n *= b_valid_c[:, :, None]
                feed = {
                    "prior_q_raw": b_prior,
                    "x_query": x_q,
                    "x_nbr": np.ascontiguousarray(x_n, dtype=np.float32),
                    "edge_feat": b_edge_c,
                    "nbr_valid": b_valid_c,
                }
                out_sum[start:end] += np.asarray(sess.run([out_name], feed)[0], dtype=np.float64)
    finally:
        fold_runtimes.clear()

    mean_q = out_sum / n_folds
    p10 = np.clip(mean_q[:, 0], clip_min, clip_max)
    p50 = np.clip(mean_q[:, 1], clip_min, clip_max)
    p90 = np.clip(mean_q[:, 2], clip_min, clip_max)
    p10 = np.minimum(p10, p50)
    p90 = np.maximum(p90, p50)

    preds: Dict[str, np.ndarray] = {
        "p10": p10.astype(np.float32),
        "p50": p50.astype(np.float32),
        "p90": p90.astype(np.float32),
    }

    # Resolve Asymmetric CQR margins (YAML override > manifest fallback)
    c_low, c_high = resolve_cqr_margins(cqr_override, regime=regime)
    if c_low == 0.0 and c_high == 0.0:
        man_cqr = (manifest.get("cqr") or {}).get("asymmetric")
        if isinstance(man_cqr, dict):
            c_low = float(man_cqr.get("c_low", 0.0) or 0.0)
            c_high = float(man_cqr.get("c_high", 0.0) or 0.0)

    preds = apply_cqr_to_preds(preds, c_low=c_low, c_high=c_high, clip_min=clip_min, clip_max=clip_max)
    diag = {
        "n_active_stations": int(np.sum(nbr_active_mask)),
        "mean_active_nbrs": round(total_active_nbrs / float(n_eval), 2),
        "cqr": {"c_low": round(c_low, 4), "c_high": round(c_high, 4)},
    }
    return preds, diag


def run_stage2_full_grid(
    cycle_utc: pd.Timestamp,
    models_root: Path,
    p_cfg: Dict[str, Any],
    m_cfg: Dict[str, Any],
    graph: Dict[str, Any],
    nbr_raw_table: np.ndarray,
    nbr_active_mask: np.ndarray,
    stage1_raw_preds: Dict[str, np.ndarray],
    latest_dyn: Dict[str, np.ndarray],
    master_df: pd.DataFrame,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Runs Stage-2 ONNX assimilation across all grid cells (`min_excl_km_grid = 0.0`)."""
    s2_cfg = m_cfg.get("stage2") or {}
    rt_cfg = p_cfg["runtime"]
    regime = resolve_regime(
        cycle_utc,
        routing=str(s2_cfg.get("routing", "day_night")),
        tz=rt_cfg["timezone"],
        day_start_hour=int(rt_cfg["day_start_hour"]),
        day_end_hour=int(rt_cfg["day_end_hour"]),
    )
    manifest_path = discover_stage2_manifest(
        models_root=models_root,
        suite_subdir=str(s2_cfg.get("suite_subdir", "stage2_assimilator")),
        regime=regime,
        pollutant=str(m_cfg.get("pollutant", "pm25")),
        provider=str(m_cfg.get("provider", "Air4Thai")),
        feature_set=str(m_cfg.get("feature_set", "full_ecmwf")),
        resolution=str(m_cfg.get("resolution", "2km")),
    )
    if manifest_path is None:
        raise FileNotFoundError(f"Stage-2 ONNX manifest not found for regime={regime} under {models_root}")

    ens_cfg = m_cfg.get("ensemble", {})
    all_idx = np.arange(len(master_df), dtype=np.int64)
    return _run_stage2_inference(
        manifest_path=manifest_path,
        graph=graph,
        nbr_raw_table=nbr_raw_table,
        nbr_active_mask=nbr_active_mask,
        stage1_raw_preds=stage1_raw_preds,
        latest_dyn=latest_dyn,
        master_df=master_df,
        eval_indices=all_idx,
        min_excl_km=float(s2_cfg.get("min_excl_km_grid", 0.0)),
        query_station_ids=None,
        k_neighbors=int(s2_cfg.get("k_neighbors", 10)),
        batch_size=int(s2_cfg.get("batch_size", 1024)),
        intra_op_threads=int(m_cfg.get("intra_op_threads", 4)),
        inter_op_threads=int(m_cfg.get("inter_op_threads", 1)),
        cqr_override=s2_cfg.get("cqr"),
        regime=regime,
        clip_min=float(ens_cfg.get("clip_min", 0.0)),
        clip_max=float(ens_cfg.get("clip_max", 1000.0)),
    )


def run_stage2_station_loso(
    cycle_utc: pd.Timestamp,
    models_root: Path,
    p_cfg: Dict[str, Any],
    m_cfg: Dict[str, Any],
    graph: Dict[str, Any],
    nbr_raw_table: np.ndarray,
    nbr_active_mask: np.ndarray,
    stage1_raw_preds: Dict[str, np.ndarray],
    latest_dyn: Dict[str, np.ndarray],
    master_df: pd.DataFrame,
    station_cell_map: Dict[str, int],
) -> Tuple[Dict[str, np.ndarray], Dict[str, int], Dict[str, Any]]:
    """
    Runs Strict LOSO Stage-2 ONNX assimilation on matched station cells (`min_excl_km_eval = 3.0`
    + self station excluded) so 7-day station evaluation is 100% leak-free.

    Returns `(station_preds, local_station_cell_map, diagnostics)`.
    """
    s2_cfg = m_cfg.get("stage2") or {}
    rt_cfg = p_cfg["runtime"]
    regime = resolve_regime(
        cycle_utc,
        routing=str(s2_cfg.get("routing", "day_night")),
        tz=rt_cfg["timezone"],
        day_start_hour=int(rt_cfg["day_start_hour"]),
        day_end_hour=int(rt_cfg["day_end_hour"]),
    )
    manifest_path = discover_stage2_manifest(
        models_root=models_root,
        suite_subdir=str(s2_cfg.get("suite_subdir", "stage2_assimilator")),
        regime=regime,
        pollutant=str(m_cfg.get("pollutant", "pm25")),
        provider=str(m_cfg.get("provider", "Air4Thai")),
        feature_set=str(m_cfg.get("feature_set", "full_ecmwf")),
        resolution=str(m_cfg.get("resolution", "2km")),
    )
    if manifest_path is None:
        raise FileNotFoundError(f"Stage-2 ONNX manifest not found for regime={regime} under {models_root}")

    ordered_sids = sorted(station_cell_map.keys())
    eval_cells = np.array([station_cell_map[sid] for sid in ordered_sids], dtype=np.int64)
    local_map = {sid: i for i, sid in enumerate(ordered_sids)}

    ens_cfg = m_cfg.get("ensemble", {})
    preds, diag = _run_stage2_inference(
        manifest_path=manifest_path,
        graph=graph,
        nbr_raw_table=nbr_raw_table,
        nbr_active_mask=nbr_active_mask,
        stage1_raw_preds=stage1_raw_preds,
        latest_dyn=latest_dyn,
        master_df=master_df,
        eval_indices=eval_cells,
        min_excl_km=float(s2_cfg.get("min_excl_km_eval", 3.0)),
        query_station_ids=ordered_sids,
        k_neighbors=int(s2_cfg.get("k_neighbors", 10)),
        batch_size=int(s2_cfg.get("batch_size", 1024)),
        intra_op_threads=int(m_cfg.get("intra_op_threads", 4)),
        inter_op_threads=int(m_cfg.get("inter_op_threads", 1)),
        cqr_override=s2_cfg.get("cqr"),
        regime=regime,
        clip_min=float(ens_cfg.get("clip_min", 0.0)),
        clip_max=float(ens_cfg.get("clip_max", 1000.0)),
    )
    return preds, local_map, diag
