"""
Dedicated Bootstrap Job (`python -m src.jobs.bootstrap`):
  1. Syncs static R2 metadata (`v1/meta/*`)
  2. Backfills Air4Thai hourly history (`backfill_days`, max 30) -> R2 `v1/stations/*`
  3. Populates the 48h Himawari + ECMWF + causal FIRMS local ring buffer (`cache/ring_buffer/`)
  4. Optionally backfills station `pred_history` with 1-Stage (`stage1_ensemble`) + 2-Stage Strict LOSO (`ensemble`)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ASSETS_DIR, CONFIGS_DIR, R2Credentials, load_all_configs, load_r2_credentials
from src.export.manifest import build_latest_manifest, build_models_registry
from src.export.station_outputs import (
    build_stations_history_7d_payload,
    build_stations_latest_payload,
    match_stations_to_grid_cells,
    station_preds_to_sid_map,
)
from src.features.clear_sky_btd import ClearSkyBTDBaselineStore
from src.features.pipeline import DYN_FEATURE_COLUMNS, assemble_and_cache_snapshot
from src.features.ring_buffer import LocalRingBuffer
from src.geo_constants import TOPO_SOLAR_COLUMNS
from src.inference.cycle_runner import (
    predict_cycle_from_sequence,
    resolve_active_manifests,
    resolve_stage2_manifest,
)
from src.inference.stage2_runner import (
    build_station_residual_table,
    load_or_build_stage2_grid_graph,
    run_stage2_station_loso,
)
from src.ingest.air4thai import history_json_to_dataframe, sync_air4thai_7d
from src.ingest.firms import load_or_refresh_firms, load_regional_dem_raster
from src.ingest.himawari9 import fetch_himawari_snapshot, find_latest_available_cycle
from src.ingest.openmeteo_ecmwf import extract_ecmwf_hourly_snapshot, fetch_ecmwf_full_bbox
from src.storage.r2 import R2Storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger("Bootstrap")


def sync_static_meta(
    r2: R2Storage,
    r2_cfg: Dict[str, Any],
    models_cfg: Dict[str, Any],
    existing_manifest: Dict[str, Any],
    models_sha: str,
    force: bool = False,
) -> None:
    keys = r2_cfg["keys"]
    cc_meta = r2_cfg["r2"]["cache_control"]["meta"]

    if force or not r2.exists(keys["meta_grid_spec"]):
        r2.put_bytes(
            keys["meta_grid_spec"],
            (ASSETS_DIR / "grid_spec.json").read_bytes(),
            content_type="application/json",
            cache_control=cc_meta,
        )
    for cfg_key, asset_name in (
        ("meta_admin_grid_map", "admin_grid_map.bin.gz"),
        ("meta_topo_grid_pack", "topo_grid_pack.bin.gz"),
    ):
        r2_key = keys.get(cfg_key)
        asset_path = ASSETS_DIR / asset_name
        if r2_key and asset_path.exists() and (force or not r2.exists(r2_key)):
            r2.put_bytes(
                r2_key,
                asset_path.read_bytes(),
                content_type="application/octet-stream",
                cache_control=cc_meta,
                content_encoding="gzip",
            )
    models_changed = bool(models_sha and existing_manifest.get("models_config_sha256") != models_sha)
    if force or models_changed or not r2.exists(keys["meta_models_registry"]):
        r2.put_json(keys["meta_models_registry"], build_models_registry(models_cfg), cache_control=cc_meta)


def run_bootstrap(
    hours_back: int = 48,
    backfill_days: int = 7,
    backfill_preds_hours: int = 0,
    slot_hours: float = 1.0,
    run_ring_buffer: bool = True,
    run_air4thai: bool = True,
    sync_meta: bool = True,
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

    master_df = pd.read_parquet(ASSETS_DIR / "thailand_2km_master_grid.parquet")
    grid_spec = json.loads((ASSETS_DIR / "grid_spec.json").read_text(encoding="utf-8"))

    existing_manifest = r2.get_json(keys["latest_manifest"]) or {}
    models_path = CONFIGS_DIR / "models.yaml"
    models_sha = hashlib.sha256(models_path.read_bytes()).hexdigest()[:16] if models_path.exists() else ""

    if sync_meta:
        sync_static_meta(r2, r2_cfg, m_cfg, existing_manifest, models_sha, force=True)
        logger.info("Static metadata synced to R2.")

    local_cache_dir = PROJECT_ROOT / p_cfg["runtime"]["local_cache_dir"]

    # 1. Air4Thai Historical Backfill
    latest_station_ts: Optional[str] = None
    cell_map: Dict[str, int] = {}
    meta_df = pd.DataFrame()
    hist_df = pd.DataFrame()
    hist_payload: Optional[Dict[str, Any]] = None
    if run_air4thai:
        existing_hist = r2.get_json(keys["stations_history_7d"], compressed=True)
        existing_latest = r2.get_json(keys["stations_latest"], compressed=True)
        meta_df, live_df, hist_df, _ = sync_air4thai_7d(
            p_cfg,
            bbox=p_cfg["bbox"],
            existing_history_payload=existing_hist,
            backfill_days=backfill_days,
        )
        cell_map = match_stations_to_grid_cells(meta_df, master_df, grid_spec)
        st_latest = build_stations_latest_payload(
            meta_df=meta_df,
            live_df=live_df,
            station_cell_map=cell_map,
            master_grid_df=master_df,
            existing_latest_payload=existing_latest,
        )
        latest_station_ts = st_latest.get("latest_station_ts_utc")
        r2.put_json(keys["stations_latest"], st_latest, cache_control=cc["stations"], compress=True)

        hist_payload = build_stations_history_7d_payload(
            history_7d_df=hist_df,
            existing_payload=existing_hist,
            retention_days=int(r2_cfg["r2"].get("retention_days", 7)),
        )
        r2.put_json(keys["stations_history_7d"], hist_payload, cache_control=cc["stations"], compress=True)
        logger.info("Air4Thai backfill (%d days) published to R2 (%d stations).", backfill_days, len(meta_df))

        manifest = build_latest_manifest(
            r2_keys=keys,
            grid_ts_utc=None,
            station_ts_utc=latest_station_ts,
            ecmwf_fetched_utc=None,
            regime_used=None,
            active_weights={},
            grid_channels=[],
            history_channels=[],
            overlay_bounds=None,
            national_summary=None,
            history_grid_key=None,
            existing_manifest=existing_manifest,
            models_config_sha256=models_sha,
            retention_days=int(r2_cfg["r2"].get("retention_days", 7)),
        )
        r2.put_json(keys["latest_manifest"], manifest, cache_control=cc["latest"], compress=False)
        existing_manifest = manifest

    # 2. 48-hour Himawari + ECMWF + FIRMS Ring Buffer Bootstrap
    if run_ring_buffer:
        h_cfg = p_cfg["himawari"]
        latest_cycle = find_latest_available_cycle(
            bands=tuple(h_cfg["bands"]),
            segments=list(h_cfg["segments"]),
            lookback_cycles=int(h_cfg.get("lookback_search_cycles", 12)),
            min_delay_minutes=int(h_cfg.get("min_delay_minutes", 15)),
            bucket_h9=str(h_cfg.get("bucket_h9", "noaa-himawari9")),
            bucket_h8=str(h_cfg.get("bucket_h8", "noaa-himawari8")),
            region=str(h_cfg.get("region", "us-east-1")),
            prefer_hourly=bool(h_cfg.get("prefer_hourly", False)),
        )
        if latest_cycle is None:
            raise RuntimeError("No recent Himawari cycle available on S3.")

        start_date = (latest_cycle - pd.Timedelta(hours=hours_back + 6)).strftime("%Y-%m-%d")
        end_date = latest_cycle.strftime("%Y-%m-%d")
        ecmwf_payload = fetch_ecmwf_full_bbox(p_cfg, start_date=start_date, end_date=end_date)
        hotspots_df = load_or_refresh_firms(
            pipeline_cfg=p_cfg,
            r2=r2,
            r2_key=keys.get("latest_firms"),
            cache_control=cc["latest"],
            local_cache_path=local_cache_dir / "firms_72h.parquet",
            now_utc=latest_cycle,
            lookback_days_override=5,
        )

        ring_dir = local_cache_dir / "ring_buffer"
        seq_cfg = p_cfg["sequence"]
        slot_h = max(0.5, float(slot_hours))
        eff_max_age = max(float(seq_cfg.get("ring_buffer_max_hours", 54)), float(hours_back) + 6.0)
        keep_hourly_h = max(
            float(seq_cfg.get("ring_buffer_hourly_hours", 24.0)),
            float(backfill_preds_hours),
            float(hours_back) + 6.0 if slot_h <= 1.5 else 0.0,
        )
        ring = LocalRingBuffer(ring_dir, max_age_hours=eff_max_age, keep_hourly_hours=keep_hourly_h)
        existing_snaps = [
            ts for ts, p in ring.list_snapshots()
            if ring.snapshot_has_columns(p, DYN_FEATURE_COLUMNS)
        ]

        grid_lats = master_df["centroid_lat"].to_numpy(dtype=np.float64)
        grid_lons = master_df["centroid_lon"].to_numpy(dtype=np.float64)
        grid_xy_km = np.column_stack([
            master_df["utm_x"].to_numpy(dtype=np.float64) / 1000.0,
            master_df["utm_y"].to_numpy(dtype=np.float64) / 1000.0,
        ])
        grid_tree = cKDTree(grid_xy_km)
        regional_dem = load_regional_dem_raster(master_grid_df=master_df)
        rt_cfg = p_cfg.get("runtime") or {}
        btd_store = ClearSkyBTDBaselineStore(
            store_path=local_cache_dir / "clear_sky_btd_14d.npz",
            n_cells=len(master_df),
            window_days=14,
            day_start_ict=int(rt_cfg.get("day_start_hour", 6)),
            day_end_ict=int(rt_cfg.get("day_end_hour", 18)),
        )

        n_slots = int(round(hours_back / slot_h))
        slots = [latest_cycle - pd.Timedelta(hours=slot_h * k) for k in range(n_slots, -1, -1)]
        if slots:
            logger.info(
                "Bootstrap ring buffer: %d slots every %.1fh (%s -> %s)",
                len(slots), slot_h, slots[0].isoformat(), slots[-1].isoformat(),
            )
        t_rb = time.perf_counter()
        added_cnt, cached_cnt, missing_cnt, failed_cnt = 0, 0, 0, 0
        prefer_hourly = bool(h_cfg.get("prefer_hourly", False))

        for idx, ts in enumerate(slots, start=1):
            if any(abs((ex - ts).total_seconds()) <= 1800.0 for ex in existing_snaps):
                cached_cnt += 1
                logger.info("[%d/%d] Skipping already-cached slot near %s", idx, len(slots), ts.isoformat())
                continue
            if ts == latest_cycle:
                cycle = latest_cycle
            else:
                cycle = find_latest_available_cycle(
                    now_utc=ts + pd.Timedelta(minutes=15),
                    bands=tuple(h_cfg["bands"]),
                    segments=list(h_cfg["segments"]),
                    lookback_cycles=4,
                    min_delay_minutes=0,
                    bucket_h9=str(h_cfg.get("bucket_h9", "noaa-himawari9")),
                    bucket_h8=str(h_cfg.get("bucket_h8", "noaa-himawari8")),
                    region=str(h_cfg.get("region", "us-east-1")),
                    prefer_hourly=prefer_hourly,
                )
            if cycle is None:
                missing_cnt += 1
                logger.warning("[%d/%d] Skipping missing historical Himawari slot near %s", idx, len(slots), ts.isoformat())
                continue

            try:
                sat_raw = fetch_himawari_snapshot(
                    cycle_utc=cycle,
                    grid_lats=grid_lats,
                    grid_lons=grid_lons,
                    bands=tuple(h_cfg["bands"]),
                    segments=list(h_cfg["segments"]),
                    bucket_h9=str(h_cfg.get("bucket_h9", "noaa-himawari9")),
                    bucket_h8=str(h_cfg.get("bucket_h8", "noaa-himawari8")),
                    region=str(h_cfg.get("region", "us-east-1")),
                )
                ecmwf_snap_df = extract_ecmwf_hourly_snapshot(ecmwf_payload, cycle)
                assemble_and_cache_snapshot(
                    cycle,
                    sat_raw,
                    ecmwf_snap_df,
                    master_df,
                    ring,
                    p_cfg,
                    hotspots_df=hotspots_df,
                    grid_xy_km=grid_xy_km,
                    grid_tree=grid_tree,
                    regional_dem=regional_dem,
                    btd_store=btd_store,
                    persist_btd=False,
                )
                existing_snaps.append(cycle)
                added_cnt += 1
                logger.info("[%d/%d] Bootstrapped slot: %s (elapsed %.1fs)", idx, len(slots), cycle.isoformat(), time.perf_counter() - t_rb)
            except Exception as exc:
                failed_cnt += 1
                logger.warning("[%d/%d] Failed bootstrapping slot %s (%s); continuing.", idx, len(slots), cycle.isoformat(), exc)

        if added_cnt > 0:
            btd_store.save()

        logger.info(
            "Bootstrap ring buffer complete: added=%d, cached=%d, missing=%d, failed=%d in %.1fs",
            added_cnt, cached_cnt, missing_cnt, failed_cnt, time.perf_counter() - t_rb,
        )
        if added_cnt == 0 and cached_cnt == 0:
            raise RuntimeError("Ring buffer bootstrap produced zero snapshots.")

    # 3. Historical Station Prediction Backfill (`stage1_ensemble` + Strict LOSO Stage-2 `ensemble`)
    if backfill_preds_hours > 0:
        ring_dir = local_cache_dir / "ring_buffer"
        seq_cfg = p_cfg["sequence"]
        eff_max_age = max(float(seq_cfg.get("ring_buffer_max_hours", 54)), float(hours_back) + 6.0)
        keep_hourly_h = max(
            float(seq_cfg.get("ring_buffer_hourly_hours", 24.0)),
            float(backfill_preds_hours),
        )
        ring = LocalRingBuffer(ring_dir, max_age_hours=eff_max_age, keep_hourly_hours=keep_hourly_h)
        snaps = ring.list_snapshots()
        if not snaps:
            logger.warning("Skipping pred_history backfill: ring buffer has no snapshots.")
            return

        if hist_payload is None:
            hist_payload = r2.get_json(keys["stations_history_7d"], compressed=True) or {}
        if hist_df.empty:
            hist_df = history_json_to_dataframe(hist_payload)
        if not cell_map:
            existing_latest = r2.get_json(keys["stations_latest"], compressed=True) or {}
            meta_rows = [
                {"station_id": st["station_id"], "lat": st["lat"], "lon": st["lon"]}
                for st in existing_latest.get("stations") or []
                if "station_id" in st and "lat" in st and "lon" in st
            ]
            if meta_rows:
                meta_df = pd.DataFrame(meta_rows)
                cell_map = match_stations_to_grid_cells(meta_df, master_df, grid_spec)
        if not cell_map:
            logger.warning("Skipping pred_history backfill: no station metadata available.")
            return

        gnn_graph: Optional[Dict[str, np.ndarray]] = None
        graph_path = ASSETS_DIR / "gnn_anchor_graph.npz"
        if graph_path.exists():
            with np.load(graph_path, allow_pickle=False) as z:
                gnn_graph = {k: z[k] for k in z.files}

        stat_raw_all = np.column_stack(
            [master_df[c].to_numpy(dtype=np.float32) for c in TOPO_SOLAR_COLUMNS]
        ).astype(np.float32)
        unique_station_cells = sorted(set(cell_map.values()))
        target_idx_arr = np.asarray(unique_station_cells, dtype=np.int64)
        cell_to_local_pos = {c: i for i, c in enumerate(unique_station_cells)}
        local_cell_map = {sid: cell_to_local_pos[c] for sid, c in cell_map.items()}

        s2_cfg = m_cfg.get("stage2") or {}
        stage2_enabled = bool(s2_cfg.get("enabled", False))
        s2_graph: Optional[Dict[str, Any]] = None
        if stage2_enabled and not meta_df.empty:
            s2_graph = load_or_build_stage2_grid_graph(
                master_df=master_df,
                stations_meta_df=meta_df,
                station_cell_map=cell_map,
                cache_path=local_cache_dir / "stage2_grid_graph.npz",
                k_pool=int(s2_cfg.get("k_pool", 24)),
                max_dist_km=float(s2_cfg.get("max_dist_km", 200.0)),
            )

        models_root = PROJECT_ROOT / p_cfg["runtime"]["local_models_dir"]
        cutoff_ts = snaps[-1][0] - pd.Timedelta(hours=int(backfill_preds_hours))
        target_snaps = [(ts, p) for ts, p in snaps if ts >= cutoff_ts]

        n_cells_total = len(master_df)
        updated_slots = 0
        for idx, (snap_ts, snap_path) in enumerate(target_snaps, start=1):
            resolved_models = resolve_active_manifests(snap_ts, models_root, p_cfg, m_cfg)
            if not resolved_models:
                logger.warning("No ONNX models resolved for %s; skipping pred_history slot.", snap_ts.isoformat())
                continue
            snap_feats = ring.load_snapshot_dict(snap_path, DYN_FEATURE_COLUMNS)
            seq_dyn_raw, seq_mask, _ = ring.assemble_causal_sequence(
                current_ts_utc=snap_ts,
                current_features=snap_feats,
                dyn_cols=DYN_FEATURE_COLUMNS,
                seq_len=int(seq_cfg["seq_len"]),
                cadence_hours=float(seq_cfg["cadence_hours"]),
                tolerance_hours=float(seq_cfg["tolerance_hours"]),
            )
            stage1_sub, per_model_sub, _, _, _ = predict_cycle_from_sequence(
                cycle_utc=snap_ts,
                seq_dyn_raw=seq_dyn_raw,
                seq_mask=seq_mask,
                stat_raw_all=stat_raw_all,
                gnn_graph=gnn_graph,
                resolved_models=resolved_models,
                p_cfg=p_cfg,
                m_cfg=m_cfg,
                target_cell_indices=target_idx_arr,
            )
            per_model_sub["stage1_ensemble"] = stage1_sub

            station_ensemble_override: Optional[Dict[str, Dict[str, float]]] = None
            s2_manifest = resolve_stage2_manifest(snap_ts, models_root, p_cfg, m_cfg) if stage2_enabled else None
            if s2_manifest is not None and s2_graph is not None:
                stage1_full = {}
                for q_key, arr in stage1_sub.items():
                    buf = np.zeros(n_cells_total, dtype=np.float32)
                    buf[target_idx_arr] = arr
                    stage1_full[q_key] = buf

                nbr_raw, nbr_active = build_station_residual_table(
                    station_ids=s2_graph["station_ids"],
                    station_cell_map=cell_map,
                    station_elev_m=s2_graph["station_elev_m"],
                    cycle_utc=snap_ts,
                    history_7d_df=hist_df,
                    pred_history=(hist_payload or {}).get("pred_history"),
                    stage1_raw_preds=stage1_full,
                    cloud_occluded_flag=snap_feats["cloud_occluded_flag"],
                    max_lag_hours=float(s2_cfg.get("max_lag_hours", 6.0)),
                )
                s2_stn_preds, local_s2_map, _ = run_stage2_station_loso(
                    cycle_utc=snap_ts,
                    models_root=models_root,
                    p_cfg=p_cfg,
                    m_cfg=m_cfg,
                    graph=s2_graph,
                    nbr_raw_table=nbr_raw,
                    nbr_active_mask=nbr_active,
                    stage1_raw_preds=stage1_full,
                    latest_dyn=snap_feats,
                    master_df=master_df,
                    station_cell_map=cell_map,
                )
                station_ensemble_override = station_preds_to_sid_map(local_s2_map, s2_stn_preds)

            hist_payload = build_stations_history_7d_payload(
                history_7d_df=hist_df,
                existing_payload=hist_payload,
                station_cell_map=local_cell_map,
                ensemble_preds=stage1_sub,
                per_model_preds=per_model_sub,
                grid_ts_utc=snap_ts,
                retention_days=int(r2_cfg["r2"].get("retention_days", 7)),
                station_ensemble_override=station_ensemble_override,
            )
            updated_slots += 1
            del snap_feats, seq_dyn_raw, seq_mask, stage1_sub, per_model_sub
            gc.collect()
            logger.info("[%d/%d] Backfilled pred_history for %s", idx, len(target_snaps), snap_ts.isoformat())

        if updated_slots > 0:
            r2.put_json(keys["stations_history_7d"], hist_payload, cache_control=cc["stations"], compress=True)
            logger.info("Published pred_history backfill (%d historical slots) -> %s", updated_slots, keys["stations_history_7d"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Bootstrap: Air4Thai Backfill + 48h Ring Buffer")
    parser.add_argument("--hours-back", type=int, default=48)
    parser.add_argument("--backfill-days", type=int, default=7)
    parser.add_argument("--backfill-preds-hours", type=int, default=0)
    parser.add_argument("--slot-hours", type=float, default=1.0)
    parser.add_argument("--skip-ring-buffer", action="store_true")
    parser.add_argument("--skip-air4thai", action="store_true")
    parser.add_argument("--skip-meta", action="store_true")
    parser.add_argument("--dry-run-dir", type=Path, default=None)
    args = parser.parse_args()
    run_bootstrap(
        hours_back=args.hours_back,
        backfill_days=args.backfill_days,
        backfill_preds_hours=args.backfill_preds_hours,
        slot_hours=args.slot_hours,
        run_ring_buffer=not args.skip_ring_buffer,
        run_air4thai=not args.skip_air4thai,
        sync_meta=not args.skip_meta,
        dry_run_dir=args.dry_run_dir,
    )


if __name__ == "__main__":
    main()
