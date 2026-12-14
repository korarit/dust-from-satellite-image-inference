"""Main hourly orchestration job: Air4Thai 7d + ECMWF + Himawari-9 + ONNX + R2 publish."""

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
)
from src.features.pipeline import DYN_FEATURE_COLUMNS, assemble_and_cache_snapshot
from src.features.ring_buffer import LocalRingBuffer
from src.geo_constants import TOPO_SOLAR_COLUMNS
from src.inference.ensemble import apply_cqr_to_preds, blend_predictions, resolve_cqr_margins
from src.inference.onnx_runner import (
    discover_model_manifest,
    resolve_regime,
    run_onnx_model_bundle,
)
from src.ingest.air4thai import sync_air4thai_7d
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


def _resolve_active_manifests(
    cycle_utc: pd.Timestamp,
    models_root: Path,
    p_cfg: Dict[str, Any],
    m_cfg: Dict[str, Any],
) -> List[Tuple[str, Dict[str, Any], str, Path]]:
    """Pre-resolves ONNX manifests so missing model bundles fail fast before S3/API ingestion."""
    rt_cfg = p_cfg["runtime"]
    pollutant = m_cfg.get("pollutant", "pm25")
    provider = m_cfg.get("provider", "Air4Thai")
    feature_set = m_cfg.get("feature_set", "full_ecmwf")
    resolution = m_cfg.get("resolution", "2km")

    resolved: List[Tuple[str, Dict[str, Any], str, Path]] = []
    for m_spec in m_cfg.get("models", []):
        if not m_spec.get("enabled", True):
            continue
        m_name = m_spec["name"]
        regime = resolve_regime(
            cycle_utc,
            routing=m_spec["routing"],
            tz=rt_cfg["timezone"],
            day_start_hour=int(rt_cfg["day_start_hour"]),
            day_end_hour=int(rt_cfg["day_end_hour"]),
        )
        manifest_path = discover_model_manifest(
            models_root=models_root,
            suite_subdir=m_spec["suite_subdir"],
            pipeline_key=m_spec["pipeline_key"],
            regime=regime,
            pollutant=pollutant,
            provider=provider,
            feature_set=m_spec.get("feature_set", feature_set),
            resolution=m_spec.get("resolution", resolution),
        )
        if manifest_path is None:
            logger.warning("ONNX bundle not found for model=%s (regime=%s); skipping.", m_name, regime)
            continue
        resolved.append((m_name, m_spec, regime, manifest_path))
    return resolved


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
        if need_stations
        else None
    )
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

    # 2. Grid Inference (Himawari-9 + Open-Meteo ECMWF + ONNX)
    grid_ts_utc: Optional[pd.Timestamp] = None
    ensemble_preds: Optional[Dict[str, np.ndarray]] = None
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
            resolved_models = _resolve_active_manifests(cycle_utc, models_root, p_cfg, m_cfg)
            if not resolved_models:
                raise RuntimeError(
                    f"Zero ONNX models found under {models_root}. Place ONNX bundles in models/onnx/ first."
                )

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

            ring_dir = PROJECT_ROOT / p_cfg["runtime"]["local_cache_dir"] / "ring_buffer"
            seq_cfg = p_cfg["sequence"]
            ring = LocalRingBuffer(ring_dir, max_age_hours=float(seq_cfg.get("ring_buffer_max_hours", 54)))
            imputed = assemble_and_cache_snapshot(
                cycle_utc=cycle_utc,
                sat_raw=sat_raw,
                ecmwf_snap_df=ecmwf_snap_df,
                master_df=master_df,
                ring=ring,
                p_cfg=p_cfg,
            )
            del sat_raw, ecmwf_snap_df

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
            del imputed
            gc.collect()

            stat_raw_all = np.column_stack(
                [master_df[c].to_numpy(dtype=np.float32) for c in TOPO_SOLAR_COLUMNS]
            ).astype(np.float32)

            ens_cfg = m_cfg.get("ensemble", {})
            clip_min = float(ens_cfg.get("clip_min", 0.0))
            clip_max = float(ens_cfg.get("clip_max", 1000.0))

            used_regimes: List[str] = []
            model_cfg_map: Dict[str, Dict[str, Any]] = {}
            cqr_models_used: Dict[str, Dict[str, float]] = {}
            for m_name, m_spec, regime, manifest_path in resolved_models:
                logger.info("Running ONNX model=%s (regime=%s)...", m_name, regime)
                nbr_lags = (m_spec.get("graph") or {}).get("nbr_lag_hours")
                preds = run_onnx_model_bundle(
                    manifest_path=manifest_path,
                    seq_dyn_raw=seq_dyn_raw,
                    seq_mask=seq_mask,
                    dyn_cols_order=DYN_FEATURE_COLUMNS,
                    stat_raw_all=stat_raw_all,
                    stat_cols_order=TOPO_SOLAR_COLUMNS,
                    gnn_graph=gnn_graph,
                    nbr_lag_hours_override=nbr_lags,
                    batch_size=int(m_cfg.get("batch_size", 512)),
                    intra_op_threads=int(m_cfg.get("intra_op_threads", 4)),
                    inter_op_threads=int(m_cfg.get("inter_op_threads", 1)),
                )
                c_low, c_high = resolve_cqr_margins(m_spec.get("cqr"), regime=regime)
                if c_low != 0.0 or c_high != 0.0:
                    preds = apply_cqr_to_preds(preds, c_low=c_low, c_high=c_high, clip_min=clip_min, clip_max=clip_max)
                    cqr_models_used[m_name] = {"c_low": round(c_low, 4), "c_high": round(c_high, 4)}
                per_model_preds[m_name] = preds
                model_cfg_map[m_name] = m_spec
                used_regimes.append(f"{m_name}:{regime}")

            del seq_dyn_raw, seq_mask, stat_raw_all
            gc.collect()

            regime_summary = ",".join(used_regimes)
            rt_cfg = p_cfg["runtime"]
            ens_regime = resolve_regime(
                cycle_utc,
                routing="day_night",
                tz=rt_cfg["timezone"],
                day_start_hour=int(rt_cfg["day_start_hour"]),
                day_end_hour=int(rt_cfg["day_end_hour"]),
            )
            ens_cqr_cfg = ens_cfg.get("cqr")
            ec_low, ec_high = resolve_cqr_margins(ens_cqr_cfg, regime=ens_regime)
            ensemble_preds, active_weights = blend_predictions(
                per_model_preds,
                model_cfg_map,
                quantile_method=str(ens_cfg.get("quantile_method", "center_shifted")),
                clip_min=clip_min,
                clip_max=clip_max,
                ensemble_cqr=ens_cqr_cfg,
                regime=ens_regime,
            )
            cqr_info: Optional[Dict[str, Any]] = {
                "enabled": bool(cqr_models_used or ec_low != 0.0 or ec_high != 0.0),
                "target_coverage": float((ens_cqr_cfg or {}).get("target_coverage", 0.80)),
                "regime": ens_regime,
                "ensemble": {"c_low": round(ec_low, 4), "c_high": round(ec_high, 4)},
                "models": cqr_models_used,
            }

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
            )
            r2.put_json(keys["stations_history_7d"], hist_payload, cache_control=cc["stations"], compress=True)
    elif ensemble_preds is not None and grid_ts_utc is not None:
        # In grid_only mode, refresh station predictions on existing latest payload without calling Air4Thai
        existing_latest = r2.get_json(keys["stations_latest"], compressed=True)
        if existing_latest:
            refreshed = refresh_stations_latest_predictions(
                existing_latest_payload=existing_latest,
                master_grid_df=master_df,
                grid_spec=grid_spec,
                ensemble_preds=ensemble_preds,
                per_model_preds=per_model_preds,
                grid_ts_utc=grid_ts_utc,
            )
            r2.put_json(keys["stations_latest"], refreshed, cache_control=cc["stations"], compress=True)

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
        )
        r2.put_json(keys["latest_manifest"], manifest, cache_control=cc["latest"], compress=False)
        logger.info("Published atomic manifest -> %s", keys["latest_manifest"])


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
