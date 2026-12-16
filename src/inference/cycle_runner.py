"""Shared ONNX ensemble execution helpers for hourly inference and historical backfill."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.features.pipeline import DYN_FEATURE_COLUMNS
from src.geo_constants import TOPO_SOLAR_COLUMNS
from src.inference.ensemble import apply_cqr_to_preds, blend_predictions, resolve_cqr_margins
from src.inference.onnx_runner import (
    discover_model_manifest,
    discover_stage2_manifest,
    resolve_regime,
    run_onnx_model_bundle,
)

logger = logging.getLogger(__name__)


def resolve_stage2_manifest(
    cycle_utc: pd.Timestamp,
    models_root: Path,
    p_cfg: Dict[str, Any],
    m_cfg: Dict[str, Any],
) -> Optional[Path]:
    """Resolves the Stage-2 ONNX manifest for `cycle_utc` when `stage2.enabled` is true."""
    s2_cfg = m_cfg.get("stage2") or {}
    if not s2_cfg.get("enabled", False):
        return None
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
        logger.warning("Stage-2 ONNX bundle not found for regime=%s under %s; falling back to Stage-1.", regime, models_root)
    return manifest_path


def resolve_active_manifests(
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


def predict_cycle_from_sequence(
    cycle_utc: pd.Timestamp,
    seq_dyn_raw: np.ndarray,
    seq_mask: np.ndarray,
    stat_raw_all: np.ndarray,
    gnn_graph: Optional[Dict[str, np.ndarray]],
    resolved_models: List[Tuple[str, Dict[str, Any], str, Path]],
    p_cfg: Dict[str, Any],
    m_cfg: Dict[str, Any],
    target_cell_indices: Optional[np.ndarray] = None,
) -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, Dict[str, np.ndarray]],
    Dict[str, float],
    str,
    Dict[str, Any],
]:
    """Runs all resolved ONNX models with CQR calibration and blends into ensemble predictions."""
    ens_cfg = m_cfg.get("ensemble", {})
    clip_min = float(ens_cfg.get("clip_min", 0.0))
    clip_max = float(ens_cfg.get("clip_max", 1000.0))

    per_model_preds: Dict[str, Dict[str, np.ndarray]] = {}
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
            target_cell_indices=target_cell_indices,
        )
        c_low, c_high = resolve_cqr_margins(m_spec.get("cqr"), regime=regime)
        if c_low != 0.0 or c_high != 0.0:
            preds = apply_cqr_to_preds(
                preds, c_low=c_low, c_high=c_high, clip_min=clip_min, clip_max=clip_max
            )
            cqr_models_used[m_name] = {"c_low": round(c_low, 4), "c_high": round(c_high, 4)}
        per_model_preds[m_name] = preds
        model_cfg_map[m_name] = m_spec
        used_regimes.append(f"{m_name}:{regime}")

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
    cqr_info: Dict[str, Any] = {
        "enabled": bool(cqr_models_used or ec_low != 0.0 or ec_high != 0.0),
        "target_coverage": float((ens_cqr_cfg or {}).get("target_coverage", 0.80)),
        "regime": ens_regime,
        "ensemble": {"c_low": round(ec_low, 4), "c_high": round(ec_high, 4)},
        "models": cqr_models_used,
    }
    return ensemble_preds, per_model_preds, active_weights, ",".join(used_regimes), cqr_info
