"""Exports Air4Thai station snapshots with matched per-model predictions and 7-day rolling evaluation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.geo_constants import latlon_to_grid_rc


def match_stations_to_grid_cells(
    stations_meta_df: pd.DataFrame,
    master_grid_df: pd.DataFrame,
    grid_spec: Dict[str, Any],
    max_fallback_km: float = 6.0,
) -> Dict[str, int]:
    """Maps each `station_id` to its cell index in `master_grid_df` (O(1) lookup + coastal fallback)."""
    if stations_meta_df.empty:
        return {}

    height = int(grid_spec["height"])
    width = int(grid_spec["width"])
    rc_to_cell = np.full((height, width), -1, dtype=np.int32)
    rows = master_grid_df["grid_row"].to_numpy(dtype=np.int32)
    cols = master_grid_df["grid_col"].to_numpy(dtype=np.int32)
    rc_to_cell[rows, cols] = np.arange(len(master_grid_df), dtype=np.int32)

    st_lats = stations_meta_df["lat"].to_numpy(dtype=np.float64)
    st_lons = stations_meta_df["lon"].to_numpy(dtype=np.float64)
    s_r, s_c, in_b = latlon_to_grid_rc(st_lats, st_lons, grid_spec)

    cell_coords_km = np.column_stack([
        master_grid_df["utm_x"].to_numpy(dtype=np.float64) / 1000.0,
        master_grid_df["utm_y"].to_numpy(dtype=np.float64) / 1000.0,
    ])
    tree = cKDTree(cell_coords_km)

    mapping: Dict[str, int] = {}
    for i, sid in enumerate(stations_meta_df["station_id"].tolist()):
        cell_idx = -1
        if in_b[i]:
            cell_idx = int(rc_to_cell[s_r[i], s_c[i]])
        if cell_idx < 0:
            ox = float(grid_spec["origin_x"])
            oy_top = float(grid_spec["origin_y_top"])
            dx = float(grid_spec["dx"])
            dy = float(grid_spec["dy"])
            ux_approx = (ox + s_c[i] * dx) / 1000.0
            uy_approx = (oy_top + s_r[i] * dy) / 1000.0
            dist, idx_near = tree.query([ux_approx, uy_approx], distance_upper_bound=max_fallback_km)
            if np.isfinite(dist) and idx_near < len(master_grid_df):
                cell_idx = int(idx_near)
        if cell_idx >= 0:
            mapping[sid] = cell_idx
    return mapping


def station_preds_to_sid_map(
    local_cell_map: Dict[str, int],
    preds: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, float]]:
    """Converts `(N_stn,)` station prediction arrays into `{station_id: {q_key: val}}`."""
    return {
        sid: {k: float(v[pos]) for k, v in preds.items()}
        for sid, pos in local_cell_map.items()
    }


def _extract_station_pred_bundle(
    station_id: str,
    cell_idx: Optional[int],
    ensemble_preds: Optional[Dict[str, np.ndarray]],
    per_model_preds: Optional[Dict[str, Dict[str, np.ndarray]]],
    station_ensemble_override: Optional[Dict[str, Dict[str, float]]] = None,
) -> Optional[Dict[str, Any]]:
    override = station_ensemble_override.get(station_id) if station_ensemble_override else None
    if override is not None:
        ens_dict = {k: round(float(v), 2) for k, v in override.items()}
    elif cell_idx is not None and ensemble_preds is not None:
        ens_dict = {k: round(float(v[cell_idx]), 2) for k, v in ensemble_preds.items()}
    else:
        return None

    bundle: Dict[str, Any] = {
        "ensemble": ens_dict,
        "models": {},
    }
    if per_model_preds and cell_idx is not None:
        for m_name, m_preds in per_model_preds.items():
            bundle["models"][m_name] = {k: round(float(v[cell_idx]), 2) for k, v in m_preds.items()}
    return bundle


def build_stations_latest_payload(
    meta_df: pd.DataFrame,
    live_df: pd.DataFrame,
    station_cell_map: Dict[str, int],
    master_grid_df: pd.DataFrame,
    ensemble_preds: Optional[Dict[str, np.ndarray]] = None,
    per_model_preds: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    grid_ts_utc: Optional[pd.Timestamp] = None,
    existing_latest_payload: Optional[Dict[str, Any]] = None,
    station_ensemble_override: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """
    Builds `v1/stations/latest.json.gz`. When grid predictions are absent for this run
    (e.g. air4thai_only or unchanged satellite cycle), preserves previous station predictions.
    """
    live_by_id = (
        live_df.set_index("station_id").to_dict(orient="index")
        if not live_df.empty
        else {}
    )
    prev_preds_by_id: Dict[str, Any] = {}
    if ensemble_preds is None and existing_latest_payload:
        for st in existing_latest_payload.get("stations", []):
            if st.get("predicted") is not None:
                prev_preds_by_id[st["station_id"]] = st["predicted"]

    records: List[Dict[str, Any]] = []
    for row in meta_df.to_dict(orient="records"):
        sid = row["station_id"]
        obs = live_by_id.get(sid)
        c_idx = station_cell_map.get(sid)
        grid_id = str(master_grid_df.iloc[c_idx]["grid_id"]) if c_idx is not None else None

        obs_dict: Optional[Dict[str, Any]] = None
        if obs is not None:
            pm25_v = obs.get("pm25")
            pm10_v = obs.get("pm10")
            aqi_v = obs.get("aqi_pm25")
            obs_dict = {
                "timestamp_utc": pd.to_datetime(obs["timestamp_utc"], utc=True).isoformat(),
                "pm25": None if pm25_v is None or np.isnan(pm25_v) else round(float(pm25_v), 1),
                "pm10": None if pm10_v is None or np.isnan(pm10_v) else round(float(pm10_v), 1),
                "aqi_pm25": None if aqi_v is None or np.isnan(aqi_v) else int(round(float(aqi_v))),
                "color_id": obs.get("color_id") or "",
            }

        pred_bundle = (
            _extract_station_pred_bundle(
                sid, c_idx, ensemble_preds, per_model_preds, station_ensemble_override=station_ensemble_override
            )
            if (ensemble_preds is not None or station_ensemble_override is not None)
            else prev_preds_by_id.get(sid)
        )
        records.append({
            **row,
            "grid_id": grid_id,
            "observed": obs_dict,
            "predicted": pred_bundle,
        })

    max_obs_ts = (
        pd.to_datetime(live_df["timestamp_utc"], utc=True).max().isoformat()
        if not live_df.empty
        else None
    )
    eff_grid_ts = (
        pd.to_datetime(grid_ts_utc, utc=True).isoformat()
        if grid_ts_utc is not None
        else (existing_latest_payload or {}).get("grid_ts_utc")
    )
    return {
        "schema_version": "1.0",
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "latest_station_ts_utc": max_obs_ts,
        "grid_ts_utc": eff_grid_ts,
        "n_stations": len(records),
        "stations": records,
    }


def refresh_stations_latest_predictions(
    existing_latest_payload: Dict[str, Any],
    master_grid_df: pd.DataFrame,
    grid_spec: Dict[str, Any],
    ensemble_preds: Dict[str, np.ndarray],
    per_model_preds: Dict[str, Dict[str, np.ndarray]],
    grid_ts_utc: pd.Timestamp,
    station_ensemble_override: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """
    Updates `predicted` and `grid_ts_utc` inside an existing `stations/latest.json.gz`
    payload when running `--mode grid_only` without hitting Air4Thai endpoints.
    """
    stations = existing_latest_payload.get("stations") or []
    if not stations:
        return existing_latest_payload
    meta_rows = [
        {"station_id": st["station_id"], "lat": st["lat"], "lon": st["lon"]}
        for st in stations
        if "station_id" in st and "lat" in st and "lon" in st
    ]
    cell_map = match_stations_to_grid_cells(pd.DataFrame(meta_rows), master_grid_df, grid_spec)
    updated_stations = []
    for st in stations:
        sid = st.get("station_id")
        c_idx = cell_map.get(sid) if sid else None
        new_bundle = (
            _extract_station_pred_bundle(
                str(sid), c_idx, ensemble_preds, per_model_preds, station_ensemble_override=station_ensemble_override
            )
            if sid
            else None
        )
        updated_st = dict(st)
        if c_idx is not None:
            updated_st["grid_id"] = str(master_grid_df.iloc[c_idx]["grid_id"])
        if new_bundle is not None:
            updated_st["predicted"] = new_bundle
        updated_stations.append(updated_st)

    return {
        **existing_latest_payload,
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "grid_ts_utc": pd.to_datetime(grid_ts_utc, utc=True).isoformat(),
        "stations": updated_stations,
    }


def compute_live_model_eval(
    obs_df: pd.DataFrame,
    pred_history: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Computes rolling 7-day MAE, RMSE, Bias, and R² per model vs Air4Thai ground truth.
    Buckets timestamps strictly by UTC hour floor (`ts_sec // 3600 * 3600`) to avoid
    double-counting 30-min runs or matching future hours.
    """
    if obs_df.empty or not pred_history:
        return {}

    obs_lookup: Dict[Tuple[str, int], float] = {}
    for row in obs_df.itertuples(index=False):
        if row.pm25 is not None and np.isfinite(row.pm25):
            ts_hr = (int(pd.Timestamp(row.timestamp_utc).timestamp()) // 3600) * 3600
            obs_lookup[(str(row.station_id), ts_hr)] = float(row.pm25)

    model_pairs: Dict[str, Tuple[List[float], List[float]]] = {}
    for sid, st_preds in pred_history.items():
        ts_list = st_preds.get("ts") or []
        models_dict = st_preds.get("models") or {}
        seen_hours = set()
        for idx, ts_sec in enumerate(ts_list):
            ts_hr = (int(ts_sec) // 3600) * 3600
            if ts_hr in seen_hours:
                continue
            seen_hours.add(ts_hr)
            y_true = obs_lookup.get((sid, ts_hr))
            if y_true is None:
                continue
            for m_name, vals in models_dict.items():
                if idx < len(vals) and vals[idx] is not None:
                    pair = model_pairs.setdefault(m_name, ([], []))
                    pair[0].append(y_true)
                    pair[1].append(float(vals[idx]))

    eval_out: Dict[str, Any] = {}
    for m_name, (yt_l, yp_l) in model_pairs.items():
        if len(yt_l) < 2:
            continue
        yt = np.asarray(yt_l, dtype=np.float64)
        yp = np.asarray(yp_l, dtype=np.float64)
        err = yp - yt
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-6 else float("nan")
        eval_out[m_name] = {
            "n_pairs": int(len(yt)),
            "mae": round(float(np.mean(np.abs(err))), 3),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "bias": round(float(np.mean(err)), 3),
            "r2": None if not np.isfinite(r2) else round(r2, 4),
        }
    return eval_out


def build_stations_history_7d_payload(
    history_7d_df: pd.DataFrame,
    existing_payload: Optional[Dict[str, Any]] = None,
    station_cell_map: Optional[Dict[str, int]] = None,
    ensemble_preds: Optional[Dict[str, np.ndarray]] = None,
    per_model_preds: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    grid_ts_utc: Optional[pd.Timestamp] = None,
    retention_days: int = 7,
    station_ensemble_override: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """
    Packs all stations' 7-day Air4Thai history + hourly-bucketed per-model predictions
    + live 7d eval into one compact gzipped JSON (`v1/stations/history_7d.json.gz`).
    """
    now = pd.Timestamp.now(tz="UTC")
    cutoff_sec = int((now - pd.Timedelta(days=retention_days)).timestamp())

    stations_dict: Dict[str, Dict[str, List[Any]]] = {}
    if not history_7d_df.empty:
        for sid, grp in history_7d_df.groupby("station_id", sort=True):
            g = grp.sort_values("timestamp_utc")
            ts_secs = [int(ts.timestamp()) for ts in pd.to_datetime(g["timestamp_utc"], utc=True)]
            pm25_vals = [None if np.isnan(v) else round(float(v), 1) for v in g["pm25"].to_numpy()]
            pm10_vals = [None if np.isnan(v) else round(float(v), 1) for v in g["pm10"].to_numpy()]
            stations_dict[str(sid)] = {
                "ts": [int(t) for t in ts_secs],
                "pm25": pm25_vals,
                "pm10": pm10_vals,
            }

    # Normalize & prune existing pred_history by hourly bucket (ts_hr = ts // 3600 * 3600)
    pred_by_sid_hr: Dict[str, Dict[int, Dict[str, float]]] = {}
    prev_preds = (existing_payload or {}).get("pred_history") or {}
    for sid, entry in prev_preds.items():
        old_ts = entry.get("ts") or []
        models_map = entry.get("models") or {}
        st_hrs = pred_by_sid_hr.setdefault(sid, {})
        for i, t_raw in enumerate(old_ts):
            t_hr = (int(t_raw) // 3600) * 3600
            if t_hr < cutoff_sec:
                continue
            slot = st_hrs.setdefault(t_hr, {})
            for m_name, m_vals in models_map.items():
                if i < len(m_vals) and m_vals[i] is not None:
                    slot[m_name] = float(m_vals[i])

    # Upsert current grid cycle into its exact UTC hour bucket
    if grid_ts_utc is not None and station_cell_map and (ensemble_preds is not None or station_ensemble_override is not None):
        g_ts_hr = (int(pd.to_datetime(grid_ts_utc, utc=True).timestamp()) // 3600) * 3600
        model_vecs: Dict[str, np.ndarray] = {}
        if ensemble_preds is not None:
            model_vecs["ensemble"] = ensemble_preds["p50"]
        if per_model_preds:
            for m_name, m_preds in per_model_preds.items():
                model_vecs[m_name] = m_preds["p50"]

        for sid, c_idx in station_cell_map.items():
            st_hrs = pred_by_sid_hr.setdefault(sid, {})
            slot = st_hrs.setdefault(g_ts_hr, {})
            for m_name, vec in model_vecs.items():
                slot[m_name] = round(float(vec[c_idx]), 2)
            if station_ensemble_override and sid in station_ensemble_override and "p50" in station_ensemble_override[sid]:
                slot["ensemble"] = round(float(station_ensemble_override[sid]["p50"]), 2)

    # Serialize back sorted by hour
    pred_history: Dict[str, Dict[str, Any]] = {}
    for sid, hrs_map in sorted(pred_by_sid_hr.items()):
        if not hrs_map:
            continue
        sorted_hrs = sorted(hrs_map.keys())
        all_m = sorted({m for h_dict in hrs_map.values() for m in h_dict.keys()})
        pred_history[sid] = {
            "ts": sorted_hrs,
            "models": {
                m_name: [hrs_map[h].get(m_name) for h in sorted_hrs]
                for m_name in all_m
            },
        }

    eval_7d = compute_live_model_eval(history_7d_df, pred_history)

    return {
        "schema_version": "1.0",
        "retention_days": int(retention_days),
        "generated_at_utc": now.isoformat(),
        "n_stations": len(stations_dict),
        "model_eval_7d": eval_7d,
        "stations": stations_dict,
        "pred_history": pred_history,
    }
