"""Ensemble blender combining point and quantile ONNX model predictions."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


def resolve_cqr_margins(
    cqr_cfg: Optional[Dict[str, Any]],
    regime: Optional[str] = None,
) -> Tuple[float, float]:
    """
    Extracts asymmetric `(c_low, c_high)` conformal margins (falling back to symmetric `c`
    or `0.0`) from a model or ensemble `cqr` YAML block for the given `regime`.
    """
    if not cqr_cfg:
        return 0.0, 0.0
    slot = (
        cqr_cfg.get(regime)
        if regime and isinstance(cqr_cfg.get(regime), dict)
        else (cqr_cfg.get("default") if isinstance(cqr_cfg.get("default"), dict) else cqr_cfg)
    )
    if not isinstance(slot, dict):
        return 0.0, 0.0
    sym = float(slot.get("c", 0.0) or 0.0)
    c_low = float(slot["c_low"]) if "c_low" in slot and slot["c_low"] is not None else sym
    c_high = float(slot["c_high"]) if "c_high" in slot and slot["c_high"] is not None else sym
    return c_low, c_high


def apply_cqr_to_preds(
    preds: Dict[str, np.ndarray],
    c_low: float = 0.0,
    c_high: float = 0.0,
    clip_min: float = 0.0,
    clip_max: float = 1000.0,
) -> Dict[str, np.ndarray]:
    """
    Applies Conformalized Quantile Regression (CQR) margin adjustments to `[p10, p90]`
    while preserving strict non-crossing (`p10 <= p50 <= p90`) and domain bounds.
    """
    if "p10" not in preds or "p90" not in preds or (c_low == 0.0 and c_high == 0.0):
        return preds
    p50 = np.clip(np.asarray(preds["p50"], dtype=np.float64), clip_min, clip_max)
    p10 = np.clip(np.asarray(preds["p10"], dtype=np.float64) - float(c_low), clip_min, clip_max)
    p90 = np.clip(np.asarray(preds["p90"], dtype=np.float64) + float(c_high), clip_min, clip_max)
    p10 = np.minimum(p10, p50)
    p90 = np.maximum(p90, p50)
    out = dict(preds)
    out["p50"] = p50.astype(np.float32)
    out["p10"] = p10.astype(np.float32)
    out["p90"] = p90.astype(np.float32)
    return out


def blend_predictions(
    per_model_preds: Dict[str, Dict[str, np.ndarray]],
    model_configs: Dict[str, Dict[str, Any]],
    quantile_method: str = "center_shifted",
    clip_min: float = 0.0,
    clip_max: float = 1000.0,
    ensemble_cqr: Optional[Dict[str, Any]] = None,
    regime: Optional[str] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    Combines available per-model outputs into an ensemble dictionary:
      - `p50`: weighted average of all models' point/p50 predictions
      - `p10`, `p90`: `center_shifted` or `direct` quantile blend, optionally CQR-calibrated.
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

    ens_out = {
        "p50": p50_ens.astype(np.float32),
        "p10": p10_ens.astype(np.float32),
        "p90": p90_ens.astype(np.float32),
    }
    c_low, c_high = resolve_cqr_margins(ensemble_cqr, regime=regime)
    ens_out = apply_cqr_to_preds(ens_out, c_low=c_low, c_high=c_high, clip_min=clip_min, clip_max=clip_max)
    return ens_out, norm_weights
