"""Regional and national PM2.5 summary statistics across ensemble and per-model predictions."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from src.geo_constants import (
    AQI_CATEGORY_NAMES_EN,
    REGION_LABELS_TH,
    THAILAND_REGIONS,
    assign_aqi_category,
)


def _summarize_slice(vals: np.ndarray) -> Dict[str, Any]:
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return {"n_cells": 0}
    cats = assign_aqi_category(finite)
    tier_counts = {
        AQI_CATEGORY_NAMES_EN[i]: int(np.sum(cats == i))
        for i in range(len(AQI_CATEGORY_NAMES_EN))
    }
    return {
        "n_cells": int(finite.size),
        "mean": round(float(np.mean(finite)), 2),
        "median": round(float(np.median(finite)), 2),
        "p95": round(float(np.percentile(finite, 95.0)), 2),
        "max": round(float(np.max(finite)), 2),
        "pct_high_risk_gt_37_5": round(float(np.mean(finite > 37.5) * 100.0), 2),
        "aqi_tier_counts": tier_counts,
    }


def build_admin_summary(
    master_grid_df: pd.DataFrame,
    ensemble_preds: Dict[str, np.ndarray],
    per_model_preds: Dict[str, Dict[str, np.ndarray]],
    grid_ts_utc: pd.Timestamp,
) -> Dict[str, Any]:
    """Computes national & 5-region summary stats for ensemble and every individual model."""
    regions_arr = master_grid_df["region"].to_numpy(dtype=str)
    series_map: Dict[str, np.ndarray] = {"ensemble": ensemble_preds["p50"]}
    for m_name, m_preds in per_model_preds.items():
        series_map[m_name] = m_preds["p50"]

    models_summary: Dict[str, Any] = {}
    for name, vec in series_map.items():
        by_region: Dict[str, Any] = {}
        for r in THAILAND_REGIONS:
            mask = regions_arr == r
            summary = _summarize_slice(vec[mask])
            summary["label_th"] = REGION_LABELS_TH[r]
            by_region[r] = summary
        models_summary[name] = {
            "national": _summarize_slice(vec),
            "regions": by_region,
        }

    return {
        "schema_version": "1.0",
        "grid_ts_utc": pd.to_datetime(grid_ts_utc, utc=True).isoformat(),
        "models": models_summary,
    }
