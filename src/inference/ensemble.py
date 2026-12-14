"""Ensemble blender combining point and quantile ONNX model predictions."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


def blend_predictions(
    per_model_preds: Dict[str, Dict[str, np.ndarray]],
    model_configs: Dict[str, Dict[str, Any]],
    quantile_method: str = "center_shifted",
    clip_min: float = 0.0,
    clip_max: float = 1000.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    Combines available per-model outputs into an ensemble dictionary:
      - `p50`: weighted average of all models' point/p50 predictions
      - `p10`, `p90`: `center_shifted` (interval width from pinball models centered on p50_ens)
        or `direct` (weighted average of pinball p10/p90 clamped to p50_ens).
    """
    if not per_model_preds:
        raise ValueError("No model predictions provided to blend.")

    raw_weights = {
        name: max(0.0, float(model_configs.get(name, {}).get("weight", 1.0)))
        for name in per_model_preds
    }
    w_sum = sum(raw_weights.values())
    norm_weights = (
        {name: w / w_sum for name, w in raw_weights.items()}
        if w_sum > 0.0
        else {name: 1.0 / len(per_model_preds) for name in per_model_preds}
    )

    n = len(next(iter(per_model_preds.values()))["p50"])
    p50_ens = np.zeros(n, dtype=np.float64)
    for name, preds in per_model_preds.items():
        p50_ens += norm_weights[name] * np.asarray(preds["p50"], dtype=np.float64)
    p50_ens = np.clip(p50_ens, clip_min, clip_max)

    q_models = [
        (name, preds)
        for name, preds in per_model_preds.items()
        if "p10" in preds and "p90" in preds
    ]
    if not q_models:
        return {"p50": p50_ens.astype(np.float32)}, norm_weights

    qw_sum = sum(norm_weights[name] for name, _ in q_models)
    method = (quantile_method or "center_shifted").strip().lower()

    if method == "direct":
        p10_acc = np.zeros(n, dtype=np.float64)
        p90_acc = np.zeros(n, dtype=np.float64)
        for name, preds in q_models:
            qw = norm_weights[name] / qw_sum if qw_sum > 0.0 else 1.0 / len(q_models)
            p10_acc += qw * np.asarray(preds["p10"], dtype=np.float64)
            p90_acc += qw * np.asarray(preds["p90"], dtype=np.float64)
        p10_ens = np.clip(np.minimum(p10_acc, p50_ens), clip_min, clip_max)
        p90_ens = np.clip(np.maximum(p90_acc, p50_ens), clip_min, clip_max)
    else:
        low_width = np.zeros(n, dtype=np.float64)
        high_width = np.zeros(n, dtype=np.float64)
        for name, preds in q_models:
            qw = norm_weights[name] / qw_sum if qw_sum > 0.0 else 1.0 / len(q_models)
            m_p50 = np.asarray(preds["p50"], dtype=np.float64)
            m_p10 = np.asarray(preds["p10"], dtype=np.float64)
            m_p90 = np.asarray(preds["p90"], dtype=np.float64)
            low_width += qw * np.maximum(m_p50 - m_p10, 0.0)
            high_width += qw * np.maximum(m_p90 - m_p50, 0.0)
        p10_ens = np.clip(p50_ens - low_width, clip_min, clip_max)
        p90_ens = np.clip(p50_ens + high_width, clip_min, clip_max)
        p10_ens = np.minimum(p10_ens, p50_ens)
        p90_ens = np.maximum(p90_ens, p50_ens)

    return {
        "p50": p50_ens.astype(np.float32),
        "p10": p10_ens.astype(np.float32),
        "p90": p90_ens.astype(np.float32),
    }, norm_weights
