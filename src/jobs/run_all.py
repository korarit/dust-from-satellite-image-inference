"""Main hourly orchestration job: Air4Thai 7d + ECMWF + FIRMS + Himawari-9 + 2-Stage ONNX + R2 publish."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ASSETS_DIR, CONFIGS_DIR, R2Credentials, load_all_configs, load_r2_credentials
from src.export.admin_summary import build_admin_summary
from src.export.grid_outputs import (
    build_satellite_aux_channels,
    pack_grid_channels,
    render_overlay_png_3857,
)
from src.export.manifest import build_latest_manifest
from src.export.station_outputs import (
    build_stations_history_7d_payload,
    build_stations_latest_payload,
    match_stations_to_grid_cells,
    refresh_stations_latest_predictions,
    station_preds_to_sid_map,
)
from src.features.pipeline import DYN_FEATURE_COLUMNS, assemble_and_cache_snapshot
from src.features.ring_buffer import LocalRingBuffer
from src.geo_constants import TOPO_SOLAR_COLUMNS
from src.inference.cycle_runner import (
    predict_cycle_from_sequence,
    resolve_active_manifests,
    resolve_stage2_manifest,
)

_resolve_active_manifests = resolve_active_manifests
from src.inference.stage2_runner import (
    build_station_residual_table,
    load_or_build_stage2_grid_graph,
    run_stage2_full_grid,
    run_stage2_station_loso,
)
from src.ingest.air4thai import history_json_to_dataframe, sync_air4thai_7d
from src.ingest.firms import load_or_refresh_firms
from src.ingest.himawari9 import fetch_himawari_snapshot, find_latest_available_cycle
from src.ingest.openmeteo_ecmwf import extract_ecmwf_hourly_snapshot, load_or_refresh_ecmwf
from src.jobs.bootstrap import sync_static_meta
from src.storage.r2 import R2Storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger("RunAll")


def _models_config_hash() -> str:
    path = CONFIGS_DIR / "models.yaml"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else ""


def _load_static_assets() -> Tuple[pd.DataFrame, Dict[str, Any], Optional[Dict[str, np.ndarray]]]:
    grid_path = ASSETS_DIR / "thailand_2km_master_grid.parquet"
    spec_path = ASSETS_DIR / "grid_spec.json"
    graph_path = ASSETS_DIR / "gnn_anchor_graph.npz"
    if not grid_path.exists() or not spec_path.exists():
        raise FileNotFoundError("Missing static assets in assets/. Run scripts/prepare_static_assets.py first.")

    master_df = pd.read_parquet(grid_path)
    grid_spec = json.loads(spec_path.read_text(encoding="utf-8"))
    gnn_graph: Optional[Dict[str, np.ndarray]] = None
    if graph_path.exists():
        with np.load(graph_path, allow_pickle=False) as z:
            gnn_graph = {k: z[k] for k in z.files}
    return master_df, grid_spec, gnn_graph


def run_pipeline(
    mode: str = "all",
    force_ecmwf: bool = False,
    force_grid: bool = False,
    sync_meta: bool = False,
    dry_run_dir: Optional[Path] = None,
) -> None:
    cfgs = load_all_configs()
    p_cfg = cfgs["pipeline"]
    m_cfg = cfgs["models"]
    r2_cfg = cfgs["r2"]
    keys = r2_cfg["keys"]
    cc = r2_cfg["r2"]["cache_control"]
    s2_cfg = m_cfg.get("stage2") or {}
    stage2_enabled = bool(s2_cfg.get("enabled", False))

    creds = R2Credentials("", "", "", "", "") if dry_run_dir is not None else load_r2_credentials(r2_cfg)
    fallback_dir = dry_run_dir or (PROJECT_ROOT / "outputs" / "dry_run_r2" if not creds.is_configured else None)
    r2 = R2Storage(creds, local_fallback_dir=fallback_dir)

    master_df, grid_spec, gnn_graph = _load_static_assets()
    existing_manifest = r2.get_json(keys["latest_manifest"]) or {}
    models_sha = _models_config_hash()
    sync_static_meta(r2, r2_cfg, m_cfg, existing_manifest, models_sha, force=sync_meta)

    need_stations = mode in ("all", "air4thai_only")
    existing_history_7d = (
        r2.get_json(keys["stations_history_7d"], compressed=True)
        if (need_stations or stage2_enabled)
        else None
    )
    existing_latest_cache: Optional[Dict[str, Any]] = None
    station_cell_map: Dict[str, int] = {}

    # 1. Air4Thai Incremental Ingestion
    meta_df = pd.DataFrame()
    live_df = pd.DataFrame()
    history_7d_df = pd.DataFrame()
    air4thai_changed = False
    air4thai_ok = False

    if need_stations:
        try:
            meta_df, live_df, history_7d_df, air4thai_changed = sync_air4thai_7d(
                p_cfg,
                bbox=p_cfg["bbox"],
                existing_history_payload=existing_history_7d,
            )
            station_cell_map = match_stations_to_grid_cells(meta_df, master_df, grid_spec)
            air4thai_ok = True
        except Exception as exc:
            logger.error("Air4Thai sync failed (continuing pipeline): %s", exc)

    if (not air4thai_ok) and stage2_enabled and mode in ("all", "grid_only"):
        existing_latest_cache = r2.get_json(keys["stations_latest"], compressed=True)
        if existing_latest_cache:
            meta_rows = [
                {"station_id": st["station_id"], "lat": st["lat"], "lon": st["lon"]}
                for st in existing_latest_cache.get("stations") or []
                if "station_id" in st and "lat" in st and "lon" in st
            ]
            if meta_rows:
                meta_df = pd.DataFrame(meta_rows)
                station_cell_map = match_stations_to_grid_cells(meta_df, master_df, grid_spec)
        if existing_history_7d:
            history_7d_df = history_json_to_dataframe(existing_history_7d)

    # 2. Grid Inference (Himawari-9 + Open-Meteo ECMWF + NASA FIRMS + 2-Stage ONNX)
    grid_ts_utc: Optional[pd.Timestamp] = None
    ensemble_preds: Optional[Dict[str, np.ndarray]] = None
    station_ensemble_override: Optional[Dict[str, Dict[str, float]]] = None
    per_model_preds: Dict[str, Dict[str, np.ndarray]] = {}
    grid_channels: List[Dict[str, Any]] = []
    history_channels: List[Dict[str, Any]] = []
    overlay_bounds: Optional[List[List[float]]] = None
    national_summary: Optional[Dict[str, Any]] = None
    history_grid_key: Optional[str] = None
    ecmwf_fetched_utc: Optional[str] = None
    regime_summary: Optional[str] = None
    active_weights: Dict[str, float] = {}
    cqr_info: Optional[Dict[str, Any]] = None
    stage2_info: Optional[Dict[str, Any]] = None

    if mode in ("all", "grid_only"):
        h_cfg = p_cfg["himawari"]
        cycle_utc = find_latest_available_cycle(
            bands=tuple(h_cfg["bands"]),
            segments=list(h_cfg["segments"]),
            lookback_cycles=int(h_cfg.get("lookback_search_cycles", 12)),
            min_delay_minutes=int(h_cfg.get("min_delay_minutes", 15)),
            bucket_h9=str(h_cfg.get("bucket_h9", "noaa-himawari9")),
            bucket_h8=str(h_cfg.get("bucket_h8", "noaa-himawari8")),
            region=str(h_cfg.get("region", "us-east-1")),
            prefer_hourly=bool(h_cfg.get("prefer_hourly", False)),
        )
        if cycle_utc is None:
            logger.warning("No complete Himawari cycle found on S3 within lookback window.")
        elif (not force_grid) and existing_manifest.get("grid_ts_utc") == cycle_utc.isoformat():
            logger.info("Himawari cycle %s already processed; skipping duplicate grid inference.", cycle_utc.isoformat())
        else:
            models_root = PROJECT_ROOT / p_cfg["runtime"]["local_models_dir"]
            resolved_models = resolve_active_manifests(cycle_utc, models_root, p_cfg, m_cfg)
            if not resolved_models:
                raise RuntimeError(
                    f"Zero ONNX models found under {models_root}. Place ONNX bundles in models/onnx/ first."
                )
            stage2_manifest = resolve_stage2_manifest(cycle_utc, models_root, p_cfg, m_cfg) if stage2_enabled else None

            grid_ts_utc = cycle_utc
            ecmwf_payload, _ = load_or_refresh_ecmwf(
                pipeline_cfg=p_cfg,
                r2=r2,
                r2_key=keys["latest_ecmwf"],
                cache_control=cc["latest"],
                target_dt_utc=cycle_utc,
                force_refresh=force_ecmwf,
            )
            ecmwf_fetched_utc = ecmwf_payload.get("fetched_at_utc")
            ecmwf_snap_df = extract_ecmwf_hourly_snapshot(ecmwf_payload, cycle_utc)
            del ecmwf_payload

            local_cache_dir = PROJECT_ROOT / p_cfg["runtime"]["local_cache_dir"]
            hotspots_df = load_or_refresh_firms(
                pipeline_cfg=p_cfg,
                r2=r2,
                r2_key=keys.get("latest_firms"),
                cache_control=cc["latest"],
                local_cache_path=local_cache_dir / "firms_72h.parquet",
                now_utc=cycle_utc,
            )

            grid_lats = master_df["centroid_lat"].to_numpy(dtype=np.float64)
            grid_lons = master_df["centroid_lon"].to_numpy(dtype=np.float64)
            sat_raw = fetch_himawari_snapshot(
                cycle_utc=cycle_utc,
                grid_lats=grid_lats,
                grid_lons=grid_lons,
                bands=tuple(h_cfg["bands"]),
                segments=list(h_cfg["segments"]),
                bucket_h9=str(h_cfg.get("bucket_h9", "noaa-himawari9")),
                bucket_h8=str(h_cfg.get("bucket_h8", "noaa-himawari8")),
                region=str(h_cfg.get("region", "us-east-1")),
            )

            ring_dir = local_cache_dir / "ring_buffer"
            seq_cfg = p_cfg["sequence"]
            ring = LocalRingBuffer(
                ring_dir,
                max_age_hours=float(seq_cfg.get("ring_buffer_max_hours", 54)),
                keep_hourly_hours=float(seq_cfg.get("ring_buffer_hourly_hours", 24)),
            )
            imputed = assemble_and_cache_snapshot(
                cycle_utc=cycle_utc,
                sat_raw=sat_raw,
                ecmwf_snap_df=ecmwf_snap_df,
                master_df=master_df,
                ring=ring,
                p_cfg=p_cfg,
                hotspots_df=hotspots_df,
            )
            del sat_raw, ecmwf_snap_df, hotspots_df

            sat_aux_vectors = {
                k: imputed[f"_raw_{k}"]
                for k in (
                    "bt_b07",
                    "bt_b10",
                    "bt_b13",
                    "btd_13_07",
                    "btd_13_10",
                    "btd_13_11",
                    "btd_15_13",
                    "delta_bt13_rate_per_hour",
                    "delta_btd15_13_rate_per_hour",
                )
                if f"_raw_{k}" in imputed
            }
            sat_aux_vectors["cloud_occluded_flag"] = imputed["cloud_occluded_flag"]
            seq_dyn_raw, seq_mask, _ = ring.assemble_causal_sequence(
                current_ts_utc=cycle_utc,
                current_features=imputed,
                dyn_cols=DYN_FEATURE_COLUMNS,
                seq_len=int(seq_cfg["seq_len"]),
                cadence_hours=float(seq_cfg["cadence_hours"]),
                tolerance_hours=float(seq_cfg["tolerance_hours"]),
            )
            latest_dyn = {c: imputed[c] for c in DYN_FEATURE_COLUMNS if c in imputed}
            del imputed
            gc.collect()

            stat_raw_all = np.column_stack(
                [master_df[c].to_numpy(dtype=np.float32) for c in TOPO_SOLAR_COLUMNS]
            ).astype(np.float32)

            stage1_preds, per_model_preds, active_weights, regime_summary, cqr_info = (
                predict_cycle_from_sequence(
                    cycle_utc=cycle_utc,
                    seq_dyn_raw=seq_dyn_raw,
                    seq_mask=seq_mask,
                    stat_raw_all=stat_raw_all,
                    gnn_graph=gnn_graph,
                    resolved_models=resolved_models,
                    p_cfg=p_cfg,
                    m_cfg=m_cfg,
                )
            )
            del seq_dyn_raw, seq_mask, stat_raw_all
            gc.collect()

            # Export 1-Stage Prod-4 comparison alongside 2-Stage primary ensemble
            per_model_preds["stage1_ensemble"] = stage1_preds

            if stage2_manifest is not None:
                s2_graph = load_or_build_stage2_grid_graph(
                    master_df=master_df,
                    stations_meta_df=meta_df,
                    station_cell_map=station_cell_map,
                    cache_path=local_cache_dir / "stage2_grid_graph.npz",
                    k_pool=int(s2_cfg.get("k_pool", 24)),
                    max_dist_km=float(s2_cfg.get("max_dist_km", 200.0)),
                )
                nbr_raw, nbr_active = build_station_residual_table(
                    station_ids=s2_graph["station_ids"],
                    station_cell_map=station_cell_map,
                    station_elev_m=s2_graph["station_elev_m"],
                    cycle_utc=cycle_utc,
                    history_7d_df=history_7d_df,
                    pred_history=(existing_history_7d or {}).get("pred_history"),
                    stage1_raw_preds=stage1_preds,
                    cloud_occluded_flag=latest_dyn["cloud_occluded_flag"],
                    max_lag_hours=float(s2_cfg.get("max_lag_hours", 6.0)),
                )
                ensemble_preds, s2_grid_diag = run_stage2_full_grid(
                    cycle_utc=cycle_utc,
                    models_root=models_root,
                    p_cfg=p_cfg,
                    m_cfg=m_cfg,
                    graph=s2_graph,
                    nbr_raw_table=nbr_raw,
                    nbr_active_mask=nbr_active,
                    stage1_raw_preds=stage1_preds,
                    latest_dyn=latest_dyn,
                    master_df=master_df,
                )
                s2_eval_diag: Dict[str, Any] = {}
                if station_cell_map:
                    stn_preds, local_map, s2_eval_diag = run_stage2_station_loso(
                        cycle_utc=cycle_utc,
                        models_root=models_root,
                        p_cfg=p_cfg,
                        m_cfg=m_cfg,
                        graph=s2_graph,
                        nbr_raw_table=nbr_raw,
                        nbr_active_mask=nbr_active,
                        stage1_raw_preds=stage1_preds,
                        latest_dyn=latest_dyn,
                        master_df=master_df,
                        station_cell_map=station_cell_map,
                    )
                    station_ensemble_override = station_preds_to_sid_map(local_map, stn_preds)

                cqr_info = {
                    **(cqr_info or {}),
                    "enabled": True,
                    "target_coverage": float((s2_cfg.get("cqr") or {}).get("target_coverage", 0.80)),
                    "ensemble": s2_grid_diag["cqr"],
                }
                stage2_info = {
                    "enabled": True,
                    "min_excl_km_grid": float(s2_cfg.get("min_excl_km_grid", 0.0)),
                    "min_excl_km_eval": float(s2_cfg.get("min_excl_km_eval", 3.0)),
                    "cqr": s2_grid_diag["cqr"],
                    "n_active_stations": s2_grid_diag["n_active_stations"],
                    "mean_active_nbrs_grid": s2_grid_diag["mean_active_nbrs"],
                    "mean_active_nbrs_eval": s2_eval_diag.get("mean_active_nbrs"),
                }
                logger.info(
                    "Stage-2 ONNX complete: active_stations=%d, grid_mean_nbrs=%.2f, eval_loso_mean_nbrs=%s",
                    s2_grid_diag["n_active_stations"],
                    s2_grid_diag["mean_active_nbrs"],
                    s2_eval_diag.get("mean_active_nbrs"),
                )
                del s2_graph, nbr_raw, nbr_active
            else:
                ensemble_preds = stage1_preds
                station_ensemble_override = None
                stage2_info = {"enabled": False}

            del latest_dyn
            gc.collect()

            grid_row = master_df["grid_row"].to_numpy(dtype=np.int32)
            grid_col = master_df["grid_col"].to_numpy(dtype=np.int32)
            h, w = int(grid_spec["height"]), int(grid_spec["width"])
            q_scale = float(m_cfg.get("quantize_scale", 10.0))

            aux_sat = build_satellite_aux_channels(sat_aux_vectors)
            pack_gz, grid_channels = pack_grid_channels(
                ensemble_preds,
                per_model_preds,
                grid_row,
                grid_col,
                h,
                w,
                scale=q_scale,
                p50_only=False,
                aux_channels=aux_sat,
            )
            del sat_aux_vectors, aux_sat
            r2.put_bytes(
                keys["latest_grid_pack"],
                pack_gz,
                content_type="application/octet-stream",
                cache_control=cc["latest"],
                content_encoding="gzip",
            )

            hist_gz, history_channels = pack_grid_channels(
                ensemble_preds, per_model_preds, grid_row, grid_col, h, w, scale=q_scale, p50_only=True
            )
            history_grid_key = f"{keys['history_grid_prefix']}/{cycle_utc:%Y-%m-%d}/{cycle_utc:%H%M}_pack.bin.gz"
            r2.put_bytes(
                history_grid_key,
                hist_gz,
                content_type="application/octet-stream",
                cache_control=cc["history"],
                content_encoding="gzip",
            )

            png_bytes, overlay_bounds = render_overlay_png_3857(
                ensemble_preds["p50"], grid_row, grid_col, grid_spec
            )
            r2.put_bytes(
                keys["latest_overlay_png"],
                png_bytes,
                content_type="image/png",
                cache_control=cc["latest"],
            )

            admin_summary = build_admin_summary(master_df, ensemble_preds, per_model_preds, cycle_utc)
            national_summary = admin_summary["models"].get("ensemble", {}).get("national")
            r2.put_json(keys["latest_admin_summary"], admin_summary, cache_control=cc["latest"], compress=True)

    # 3. Publish Stations Outputs (preserving prior grid predictions when grid run was skipped)
    latest_station_ts: Optional[str] = None
    if air4thai_ok:
        existing_latest = (
            r2.get_json(keys["stations_latest"], compressed=True)
            if ensemble_preds is None
            else None
        )
        st_latest = build_stations_latest_payload(
            meta_df=meta_df,
            live_df=live_df,
            station_cell_map=station_cell_map,
            master_grid_df=master_df,
            ensemble_preds=ensemble_preds,
            per_model_preds=per_model_preds,
            grid_ts_utc=grid_ts_utc,
            existing_latest_payload=existing_latest,
            station_ensemble_override=station_ensemble_override,
        )
        latest_station_ts = st_latest.get("latest_station_ts_utc")
        r2.put_json(keys["stations_latest"], st_latest, cache_control=cc["stations"], compress=True)

        if air4thai_changed or grid_ts_utc is not None or existing_history_7d is None:
            hist_payload = build_stations_history_7d_payload(
                history_7d_df=history_7d_df,
                existing_payload=existing_history_7d,
                station_cell_map=station_cell_map,
                ensemble_preds=ensemble_preds,
                per_model_preds=per_model_preds,
                grid_ts_utc=grid_ts_utc,
                retention_days=int(r2_cfg["r2"].get("retention_days", 7)),
                station_ensemble_override=station_ensemble_override,
            )
            r2.put_json(keys["stations_history_7d"], hist_payload, cache_control=cc["stations"], compress=True)
    elif ensemble_preds is not None and grid_ts_utc is not None:
        # In grid_only mode or Air4Thai outage, refresh station predictions without dropping pred_history
        existing_latest = existing_latest_cache or r2.get_json(keys["stations_latest"], compressed=True)
        if existing_latest:
            refreshed = refresh_stations_latest_predictions(
                existing_latest_payload=existing_latest,
                master_grid_df=master_df,
                grid_spec=grid_spec,
                ensemble_preds=ensemble_preds,
                per_model_preds=per_model_preds,
                grid_ts_utc=grid_ts_utc,
                station_ensemble_override=station_ensemble_override,
            )
            r2.put_json(keys["stations_latest"], refreshed, cache_control=cc["stations"], compress=True)
            if not station_cell_map:
                meta_rows = [
                    {"station_id": st["station_id"], "lat": st["lat"], "lon": st["lon"]}
                    for st in existing_latest.get("stations") or []
                    if "station_id" in st and "lat" in st and "lon" in st
                ]
                if meta_rows:
                    station_cell_map = match_stations_to_grid_cells(pd.DataFrame(meta_rows), master_df, grid_spec)
        if station_cell_map:
            existing_hist = existing_history_7d or r2.get_json(keys["stations_history_7d"], compressed=True)
            if existing_hist:
                hist_df_fallback = history_df_from_cache(history_7d_df, existing_hist)
                hist_payload = build_stations_history_7d_payload(
                    history_7d_df=hist_df_fallback,
                    existing_payload=existing_hist,
                    station_cell_map=station_cell_map,
                    ensemble_preds=ensemble_preds,
                    per_model_preds=per_model_preds,
                    grid_ts_utc=grid_ts_utc,
                    retention_days=int(r2_cfg["r2"].get("retention_days", 7)),
                    station_ensemble_override=station_ensemble_override,
                )
                r2.put_json(keys["stations_history_7d"], hist_payload, cache_control=cc["stations"], compress=True)

    # 4. Atomic Commit Pointer Update
    if air4thai_ok or grid_ts_utc is not None:
        manifest = build_latest_manifest(
            r2_keys=keys,
            grid_ts_utc=grid_ts_utc,
            station_ts_utc=latest_station_ts,
            ecmwf_fetched_utc=ecmwf_fetched_utc,
            regime_used=regime_summary,
            active_weights=active_weights,
            grid_channels=grid_channels,
            history_channels=history_channels,
            overlay_bounds=overlay_bounds,
            national_summary=national_summary,
            history_grid_key=history_grid_key,
            existing_manifest=existing_manifest,
            models_config_sha256=models_sha,
            retention_days=int(r2_cfg["r2"].get("retention_days", 7)),
            cqr_info=cqr_info,
            stage2_info=stage2_info,
        )
        r2.put_json(keys["latest_manifest"], manifest, cache_control=cc["latest"], compress=False)
        logger.info("Published atomic manifest -> %s", keys["latest_manifest"])


def history_df_from_cache(history_7d_df: pd.DataFrame, existing_hist: Dict[str, Any]) -> pd.DataFrame:
    return history_7d_df if not history_7d_df.empty else history_json_to_dataframe(existing_hist)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hourly Dust Inference & Air4Thai R2 Pipeline")
    parser.add_argument("--mode", choices=["all", "air4thai_only", "grid_only"], default="all")
    parser.add_argument("--force-ecmwf", action="store_true")
    parser.add_argument("--force-grid", action="store_true")
    parser.add_argument("--sync-meta", action="store_true")
    parser.add_argument("--dry-run-dir", type=Path, default=None)
    args = parser.parse_args()
    run_pipeline(
        mode=args.mode,
        force_ecmwf=args.force_ecmwf,
        force_grid=args.force_grid,
        sync_meta=args.sync_meta,
        dry_run_dir=args.dry_run_dir,
    )


if __name__ == "__main__":
    main()
