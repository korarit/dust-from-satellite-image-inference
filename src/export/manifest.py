"""Builders for R2 `v1/meta/models_registry.json` and atomic `v1/latest/manifest.json`."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd


def build_models_registry(models_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Creates static/semi-static registry describing all configured Stage-1 and Stage-2 models."""
    items = []
    for m in models_cfg.get("models", []):
        items.append({
            "name": m["name"],
            "suite_subdir": m["suite_subdir"],
            "pipeline_key": m["pipeline_key"],
            "routing": m["routing"],
            "has_quantiles": bool(m.get("has_quantiles", False)),
            "configured_weight": float(m.get("weight", 0.0)),
            "enabled": bool(m.get("enabled", True)),
            "oot_mae_ref_2026_12_16": m.get("oot_mae_ref"),
            "cqr": m.get("cqr"),
        })
    items.append({
        "name": "stage1_ensemble",
        "suite_subdir": "stage1_blend",
        "pipeline_key": "stage1_ensemble",
        "routing": "day_night",
        "has_quantiles": True,
        "configured_weight": 1.0,
        "enabled": True,
        "role": "1-Stage Prod-4 baseline comparison",
    })
    s2_cfg = models_cfg.get("stage2") or {}
    stage2_meta = {
        "enabled": bool(s2_cfg.get("enabled", False)),
        "suite_subdir": s2_cfg.get("suite_subdir", "stage2_assimilator"),
        "routing": s2_cfg.get("routing", "day_night"),
        "k_neighbors": int(s2_cfg.get("k_neighbors", 10)),
        "k_pool": int(s2_cfg.get("k_pool", 24)),
        "max_dist_km": float(s2_cfg.get("max_dist_km", 200.0)),
        "min_excl_km_grid": float(s2_cfg.get("min_excl_km_grid", 0.0)),
        "min_excl_km_eval": float(s2_cfg.get("min_excl_km_eval", 3.0)),
        "oot_mae_ref_2026_12_16": s2_cfg.get("oot_mae_ref"),
        "cqr": s2_cfg.get("cqr"),
    }
    return {
        "schema_version": "1.0",
        "pollutant": models_cfg.get("pollutant", "pm25"),
        "quantiles": [0.10, 0.50, 0.90],
        "models": items,
        "stage2": stage2_meta,
    }


def _merge_history_grid_index(
    prev_entries: List[Dict[str, Any]],
    grid_ts_utc: Optional[pd.Timestamp],
    history_grid_key: Optional[str],
    retention_days: int = 7,
    now_utc: Optional[pd.Timestamp] = None,
) -> List[Dict[str, str]]:
    """
    Maintains a chronological rolling index of R2 history grid packs within `retention_days`
    so frontends can build a 7-day timeline slider without listing S3 prefixes.
    """
    ref_now = pd.to_datetime(now_utc, utc=True) if now_utc is not None else pd.Timestamp.now(tz="UTC")
    cutoff = ref_now - pd.Timedelta(days=max(1, int(retention_days)))

    by_path: Dict[str, pd.Timestamp] = {}
    for item in prev_entries or []:
        if not isinstance(item, dict):
            continue
        path = item.get("path")
        ts_raw = item.get("ts_utc")
        if not path or not ts_raw:
            continue
        ts = pd.to_datetime(ts_raw, utc=True, errors="coerce")
        if pd.isna(ts) or ts < cutoff:
            continue
        by_path[str(path)] = ts

    if grid_ts_utc is not None and history_grid_key:
        g_ts = pd.to_datetime(grid_ts_utc, utc=True)
        if g_ts >= cutoff:
            by_path[str(history_grid_key)] = g_ts

    ordered = sorted(by_path.items(), key=lambda kv: (kv[1], kv[0]))
    return [{"ts_utc": ts.isoformat(), "path": path} for path, ts in ordered]


def build_latest_manifest(
    r2_keys: Dict[str, str],
    grid_ts_utc: Optional[pd.Timestamp],
    station_ts_utc: Optional[str],
    ecmwf_fetched_utc: Optional[str],
    regime_used: Optional[str],
    active_weights: Dict[str, float],
    grid_channels: List[Dict[str, Any]],
    history_channels: List[Dict[str, Any]],
    overlay_bounds: Optional[List[List[float]]],
    national_summary: Optional[Dict[str, Any]],
    history_grid_key: Optional[str],
    existing_manifest: Optional[Dict[str, Any]] = None,
    models_config_sha256: Optional[str] = None,
    retention_days: int = 7,
    now_utc: Optional[pd.Timestamp] = None,
    cqr_info: Optional[Dict[str, Any]] = None,
    stage2_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Builds the atomic `v1/latest/manifest.json` pointer updated last on R2."""
    prev = existing_manifest or {}
    ref_now = pd.to_datetime(now_utc, utc=True) if now_utc is not None else pd.Timestamp.now(tz="UTC")
    history_grid_index = _merge_history_grid_index(
        prev_entries=prev.get("history_grid_index") or [],
        grid_ts_utc=grid_ts_utc,
        history_grid_key=history_grid_key,
        retention_days=retention_days,
        now_utc=ref_now,
    )
    return {
        "schema_version": "1.0",
        "updated_at_utc": ref_now.isoformat(),
        "models_config_sha256": models_config_sha256 or prev.get("models_config_sha256"),
        "grid_ts_utc": (
            pd.to_datetime(grid_ts_utc, utc=True).isoformat()
            if grid_ts_utc is not None
            else prev.get("grid_ts_utc")
        ),
        "station_ts_utc": station_ts_utc or prev.get("station_ts_utc"),
        "ecmwf_fetched_at_utc": ecmwf_fetched_utc or prev.get("ecmwf_fetched_at_utc"),
        "regime_used": regime_used or prev.get("regime_used"),
        "active_model_weights": active_weights or prev.get("active_model_weights", {}),
        "paths": {
            "meta_grid_spec": r2_keys["meta_grid_spec"],
            "meta_models_registry": r2_keys["meta_models_registry"],
            "meta_admin_grid_map": r2_keys["meta_admin_grid_map"],
            "meta_topo_grid_pack": r2_keys.get("meta_topo_grid_pack", "v1/meta/topo_grid_pack.bin.gz"),
            "latest_grid_pack": r2_keys["latest_grid_pack"],
            "latest_overlay_png": r2_keys["latest_overlay_png"],
            "latest_admin_summary": r2_keys["latest_admin_summary"],
            "latest_ecmwf": r2_keys["latest_ecmwf"],
            "latest_firms": r2_keys.get("latest_firms", "v1/latest/firms_72h.json.gz"),
            "stations_latest": r2_keys["stations_latest"],
            "stations_history_7d": r2_keys["stations_history_7d"],
            "latest_history_grid": history_grid_key or (prev.get("paths") or {}).get("latest_history_grid"),
        },
        "grid_pack_channels": grid_channels or prev.get("grid_pack_channels", []),
        "history_pack_channels": history_channels or prev.get("history_pack_channels", []),
        "history_grid_index": history_grid_index,
        "overlay_bounds_wgs84": overlay_bounds or prev.get("overlay_bounds_wgs84"),
        "national_kpis": national_summary or prev.get("national_kpis"),
        "cqr_calibration": cqr_info if cqr_info is not None else prev.get("cqr_calibration"),
        "stage2": stage2_info if stage2_info is not None else prev.get("stage2"),
    }
