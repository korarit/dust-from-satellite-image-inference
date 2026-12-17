"""Shared snapshot feature-assembly helper used by both hourly inference and 48h bootstrap."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.features.clear_sky_btd import ClearSkyBTDBaselineStore
from src.features.imputer import apply_physics_fallback_imputation
from src.features.ring_buffer import LocalRingBuffer
from src.features.sat_physics import apply_solar_correction_to_btd13_07, attach_satellite_physics
from src.features.weather_directional import attach_ecmwf_derived_features, interpolate_ecmwf_to_grid
from src.geo_constants import FULL_ECMWF_COLUMNS, HOTSPOT_V4_COLUMNS, SAT_BTD_ANOM_COLUMNS, TOPO_SOLAR_COLUMNS
from src.ingest.firms import RegionalDEMRaster, compute_causal_hotspot_features

DYN_FEATURE_COLUMNS: List[str] = [c for c in FULL_ECMWF_COLUMNS if c not in set(TOPO_SOLAR_COLUMNS)]


def assemble_and_cache_snapshot(
    cycle_utc: pd.Timestamp,
    sat_raw: Dict[str, np.ndarray],
    ecmwf_snap_df: pd.DataFrame,
    master_df: pd.DataFrame,
    ring: LocalRingBuffer,
    p_cfg: Dict[str, Any],
    hotspots_df: Optional[pd.DataFrame] = None,
    grid_xy_km: Optional[np.ndarray] = None,
    grid_tree: Optional[cKDTree] = None,
    regional_dem: Optional[RegionalDEMRaster] = None,
    btd_store: Optional[ClearSkyBTDBaselineStore] = None,
    persist_btd: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Executes the exact training-aligned feature assembly order for one satellite cycle
    and persists the compact quantized snapshot (including causal FIRMS features) into `ring`.
    """
    grid_lats = master_df["centroid_lat"].to_numpy(dtype=np.float64)
    grid_lons = master_df["centroid_lon"].to_numpy(dtype=np.float64)
    cadence_h = float(p_cfg["sequence"]["cadence_hours"])

    past_delta = ring.find_past_snapshot_for_delta(cycle_utc, target_hours_ago=cadence_h)
    past_arrs, past_dt = past_delta if past_delta is not None else (None, cadence_h)

    sat_phys = attach_satellite_physics(
        sat_raw, n_cells=len(grid_lats), past_raw_arrays=past_arrs, dt_hours=past_dt
    )
    raw_bt13 = sat_phys["_raw_bt_b13"]
    raw_btd_15_13 = sat_phys["_raw_btd_15_13"]

    dir_cfg = p_cfg["openmeteo"]["directional_weather"]
    wx_feats = interpolate_ecmwf_to_grid(
        master_grid_df=master_df,
        ecmwf_snapshot_df=ecmwf_snap_df,
        exclusion_km=float(dir_cfg["exclusion_radius_km"]),
        max_search_km=float(dir_cfg["max_search_radius_km"]),
        idw_power=float(dir_cfg["idw_power"]),
    )

    combined_raw = {**sat_phys, **wx_feats}
    master_static = {c: master_df[c].to_numpy(dtype=np.float32) for c in TOPO_SOLAR_COLUMNS}
    imputed = apply_physics_fallback_imputation(combined_raw, master_static)
    imputed = apply_solar_correction_to_btd13_07(imputed, cycle_utc, grid_lats, grid_lons)
    imputed = attach_ecmwf_derived_features(imputed)

    firms_cfg = p_cfg.get("firms") or {}
    schema_mode = str(firms_cfg.get("schema_mode", "v4_3feat"))
    eff_grid_xy_km = grid_xy_km
    if eff_grid_xy_km is None and "utm_x" in master_df.columns and "utm_y" in master_df.columns:
        eff_grid_xy_km = np.column_stack([
            master_df["utm_x"].to_numpy(dtype=np.float64) / 1000.0,
            master_df["utm_y"].to_numpy(dtype=np.float64) / 1000.0,
        ])
    firms_feats = compute_causal_hotspot_features(
        grid_lats=grid_lats,
        grid_lons=grid_lons,
        wind_u10=imputed["wind_u10"],
        wind_v10=imputed["wind_v10"],
        cycle_utc=cycle_utc,
        hotspots_df=hotspots_df,
        schema_mode=schema_mode,
        blh_m=imputed.get("blh_m"),
        elevation_m=master_static.get("elevation_m"),
        master_grid_df=master_df,
        grid_xy_km=eff_grid_xy_km,
        grid_tree=grid_tree,
        wind_u100=imputed.get("wind_u100"),
        wind_v100=imputed.get("wind_v100"),
        precip_mm=imputed.get("precip_mm"),
        regional_dem=regional_dem,
    )
    imputed.update(firms_feats)
    n_cells = len(grid_lats)
    for col in HOTSPOT_V4_COLUMNS:
        if col not in imputed:
            imputed[col] = np.zeros(n_cells, dtype=np.float32)

    # Strictly causal 14-day clear-sky IR BTD anomaly per pixel (compute BEFORE updating store)
    rt_cfg = p_cfg.get("runtime") or {}
    eff_btd_store = btd_store
    if eff_btd_store is None:
        eff_btd_store = ClearSkyBTDBaselineStore(
            store_path=ring.cache_dir.parent / "clear_sky_btd_14d.npz",
            n_cells=n_cells,
            window_days=14,
            day_start_ict=int(rt_cfg.get("day_start_hour", 6)),
            day_end_ict=int(rt_cfg.get("day_end_hour", 18)),
        )
    btd_anoms = eff_btd_store.compute_anomaly(
        cycle_utc=cycle_utc,
        btd_15_13=imputed["btd_15_13"],
        btd_13_11=imputed["btd_13_11"],
        cloud_occluded_flag=imputed["cloud_occluded_flag"],
    )
    imputed.update(btd_anoms)
    for col in SAT_BTD_ANOM_COLUMNS:
        if col not in imputed:
            imputed[col] = np.zeros(n_cells, dtype=np.float32)
    eff_btd_store.update(
        cycle_utc=cycle_utc,
        bt_b13=imputed["bt_b13"],
        btd_15_13=imputed["btd_15_13"],
        btd_13_11=imputed["btd_13_11"],
        cloud_occluded_flag=imputed["cloud_occluded_flag"],
        cloud_cover_pct=imputed.get("cloud_cover_pct"),
        persist=persist_btd,
    )

    ring.save_snapshot(
        cycle_utc,
        imputed,
        DYN_FEATURE_COLUMNS,
        raw_bt_b13=raw_bt13,
        raw_btd_15_13=raw_btd_15_13,
    )
    # Attach unimputed raw IR bands, BTDs, and tendencies for UI grid pack export
    # (ignored by imputer & ring.assemble_causal_sequence)
    for col in (
        "bt_b07",
        "bt_b10",
        "btd_13_07",
        "btd_13_10",
        "btd_13_11",
        "delta_bt13_rate_per_hour",
        "delta_btd15_13_rate_per_hour",
    ):
        if col in sat_phys:
            imputed[f"_raw_{col}"] = sat_phys[col]
    imputed["_raw_bt_b13"] = raw_bt13
    imputed["_raw_btd_15_13"] = raw_btd_15_13
    return imputed
