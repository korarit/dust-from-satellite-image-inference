"""CPU-only ONNX Runtime inference engine supporting sequence, tabular, and GNN models."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import onnxruntime as ort
import pandas as pd

from src.inference.scaler import NumpyFoldScaler

logger = logging.getLogger(__name__)


def resolve_regime(
    ts_utc: pd.Timestamp,
    routing: str,
    tz: str = "Asia/Bangkok",
    day_start_hour: int = 6,
    day_end_hour: int = 18,
) -> str:
    """Returns 'single24h' or ('day' | 'night') based on local Thailand time."""
    if routing.lower() != "day_night":
        return "single24h"
    local_hr = pd.to_datetime(ts_utc, utc=True).tz_convert(tz).hour
    if day_start_hour < day_end_hour:
        return "day" if day_start_hour <= local_hr < day_end_hour else "night"
    return "day" if (local_hr >= day_start_hour or local_hr < day_end_hour) else "night"


def discover_model_manifest(
    models_root: Path,
    suite_subdir: str,
    pipeline_key: str,
    regime: str,
    pollutant: str = "pm25",
    provider: str = "Air4Thai",
    feature_set: str = "full_ecmwf",
    resolution: str = "2km",
) -> Optional[Path]:
    """
    Locates the matching `onnx_manifest.json` under `models_root/<suite>/<pipeline>/exp_*`,
    strictly disambiguating `feature_set` (e.g. `full_ecmwf` vs `full`) and `resolution`.
    """
    pipe_dir = Path(models_root) / suite_subdir / pipeline_key
    if not pipe_dir.exists():
        return None
    prov_low = provider.lower()
    reg_low = regime.lower()
    pol_low = pollutant.lower()
    fs_low = feature_set.lower()
    res_low = resolution.lower()

    exact_prefix = f"exp_{res_low}_{fs_low}_{prov_low}_{reg_low}_{pol_low}"
    fallback_candidates: List[Path] = []
    for exp_dir in sorted(pipe_dir.iterdir()):
        if not exp_dir.is_dir():
            continue
        manifest = exp_dir / "onnx_manifest.json"
        if not manifest.exists():
            continue
        if exp_dir.name.lower() == exact_prefix:
            return manifest
        fallback_candidates.append(manifest)

    for cand in fallback_candidates:
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
            if (
                str(data.get("feature_set", fs_low)).lower() == fs_low
                and str(data.get("resolution", res_low)).lower() == res_low
                and str(data.get("regime", "")).lower() == reg_low
                and str(data.get("pollutant", "")).lower() == pol_low
                and str(data.get("provider", "")).lower() == prov_low
            ):
                return cand
        except Exception:
            continue
    return None


def discover_stage2_manifest(
    models_root: Path,
    suite_subdir: str = "stage2_assimilator",
    regime: str = "day",
    pollutant: str = "pm25",
    provider: str = "Air4Thai",
    feature_set: str = "full_ecmwf",
    resolution: str = "2km",
) -> Optional[Path]:
    """
    Locates Stage-2 assimilator `onnx_manifest.json` under
    `models_root/<suite_subdir>/exp_*/onnx/onnx_manifest.json` (or `exp_*/onnx_manifest.json`).
    """
    suite_dir = Path(models_root) / suite_subdir
    if not suite_dir.exists():
        return None
    prov_low = provider.lower()
    reg_low = regime.lower()
    pol_low = pollutant.lower()
    fs_low = feature_set.lower()
    res_low = resolution.lower()

    exact_prefix = f"exp_{res_low}_{fs_low}_{prov_low}_{reg_low}_{pol_low}"
    fallback_candidates: List[Path] = []
    for exp_dir in sorted(suite_dir.iterdir()):
        if not exp_dir.is_dir():
            continue
        for cand in (exp_dir / "onnx" / "onnx_manifest.json", exp_dir / "onnx_manifest.json"):
            if not cand.exists():
                continue
            if exp_dir.name.lower() == exact_prefix:
                return cand
            fallback_candidates.append(cand)

    for cand in fallback_candidates:
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
            if str(data.get("regime", "")).lower() == reg_low and str(data.get("arch_key", "")).lower() == "stage2_assimilator":
                return cand
        except Exception:
            continue
    return None


def _extract_quantiles(
    raw_out: np.ndarray,
    loss_name: str,
    quantiles: Sequence[float],
) -> Dict[str, np.ndarray]:
    """
    Converts ONNX raw output `(B,)`, `(B, k)`, `(B, Q)`, or `(B, k, Q)` into
    clipped non-negative `p50` (and `p10`/`p90` for pinball models).
    """
    ln = loss_name.lower()
    arr = np.asarray(raw_out, dtype=np.float32)

    if ln == "pinball":
        if arr.ndim == 3:
            # BatchEnsemble quantile head (B, k, Q) -> average over k
            arr = np.mean(arr, axis=1)
        if arr.ndim == 2 and arr.shape[1] >= len(quantiles):
            res: Dict[str, np.ndarray] = {}
            mid_idx = int(np.argmin([abs(float(q) - 0.5) for q in quantiles]))
            for qi, qv in enumerate(quantiles):
                res[f"p{int(round(float(qv) * 100)):02d}"] = np.maximum(arr[:, qi], 0.0).astype(np.float32)
            res["p50"] = np.maximum(arr[:, mid_idx], 0.0).astype(np.float32)
            return res

    # Point mode: (B,) or BatchEnsemble (B, k)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    return {"p50": np.maximum(arr.reshape(-1), 0.0).astype(np.float32)}


def _build_ort_session(
    onnx_path: Path,
    intra_op_threads: int = 4,
    inter_op_threads: int = 1,
) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    n_cpu = os.cpu_count() or 1
    req_intra = int(intra_op_threads)
    opts.intra_op_num_threads = min(req_intra, n_cpu) if req_intra > 0 else n_cpu
    opts.inter_op_num_threads = int(inter_op_threads)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _resolve_col_indices(available_cols: Sequence[str], target_cols: Sequence[str]) -> np.ndarray:
    pos = {c: i for i, c in enumerate(available_cols)}
    missing = [c for c in target_cols if c not in pos]
    if missing:
        raise KeyError(f"Missing required feature columns for ONNX model: {missing}")
    return np.array([pos[c] for c in target_cols], dtype=np.int64)


def run_onnx_model_bundle(
    manifest_path: Path,
    seq_dyn_raw: np.ndarray,
    seq_mask: np.ndarray,
    dyn_cols_order: Sequence[str],
    stat_raw_all: np.ndarray,
    stat_cols_order: Sequence[str],
    gnn_graph: Optional[Dict[str, np.ndarray]] = None,
    nbr_lag_hours_override: Optional[Sequence[float]] = None,
    batch_size: int = 512,
    intra_op_threads: int = 4,
    inter_op_threads: int = 1,
    target_cell_indices: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Runs all folds in `manifest_path` over `seq_dyn_raw` (N, T, C_dyn) on CPU ONNX Runtime,
    scaling inside each batch to minimize RAM footprint. When `target_cell_indices` is set,
    evaluates only those cells (while still reading full `anchor_cells` for GNN models).
    """
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    exp_dir = manifest_path.parent
    input_mode = str(manifest.get("input_mode", "sequence")).lower()
    loss_name = str(manifest.get("loss_name", "tweedie")).lower()
    quantiles = [float(q) for q in manifest.get("quantiles", [0.10, 0.50, 0.90])]
    roles = manifest.get("roles", {})
    seq_len_expected = int(manifest.get("seq_len", seq_dyn_raw.shape[1]))
    cadence_hours = float(manifest.get("cadence_hours", 3.0))

    n_cells = seq_dyn_raw.shape[0]
    if seq_dyn_raw.shape[1] != seq_len_expected and input_mode != "tabular":
        raise ValueError(f"Expected seq_len={seq_len_expected}, got {seq_dyn_raw.shape[1]}")

    eval_idx = (
        np.asarray(target_cell_indices, dtype=np.int64)
        if target_cell_indices is not None
        else np.arange(n_cells, dtype=np.int64)
    )
    n_eval = len(eval_idx)

    folds = manifest.get("folds", [])
    if not folds:
        raise ValueError(f"No folds listed in {manifest_path}")

    model_stat_cols = list(roles.get("static_cols", []))
    stat_idx = _resolve_col_indices(stat_cols_order, model_stat_cols) if model_stat_cols else np.empty(0, dtype=np.int64)
    stat_sub_raw = stat_raw_all[eval_idx][:, stat_idx] if len(stat_idx) > 0 else np.zeros((n_eval, 0), dtype=np.float32)

    model_dyn_cols = list(roles.get("dynamic_cols", []))
    dyn_idx = _resolve_col_indices(dyn_cols_order, model_dyn_cols) if model_dyn_cols else np.empty(0, dtype=np.int64)
    dyn_is_identity = (len(dyn_idx) == len(dyn_cols_order)) and np.array_equal(
        dyn_idx, np.arange(len(dyn_cols_order), dtype=np.int64)
    )
    is_full_grid = target_cell_indices is None

    lag_slots: Optional[np.ndarray] = None
    anchor_cells: Optional[np.ndarray] = None
    cell_nbr_pos: Optional[np.ndarray] = None
    cell_edge_feat: Optional[np.ndarray] = None
    cell_edge_valid: Optional[np.ndarray] = None
    if input_mode == "spatiotemporal_graph":
        if gnn_graph is None:
            raise ValueError("gnn_anchor_graph.npz is required for spatiotemporal_graph model.")
        n_lags = int(manifest.get("n_nbr_lags", 4))
        cfg_lags = list(
            manifest.get("nbr_lag_hours")
            or nbr_lag_hours_override
            or [24.0, 12.0, 6.0, 0.0]
        )[:n_lags]
        lag_slots = np.array(
            [max(0, seq_len_expected - 1 - int(round(float(h) / cadence_hours))) for h in cfg_lags],
            dtype=np.int64,
        )
        anchor_cells = gnn_graph["anchor_cell_indices"].astype(np.int64)
        cell_nbr_pos = gnn_graph["cell_nbr_anchor_pos"].astype(np.int64)
        cell_edge_feat = gnn_graph["cell_edge_feat"].astype(np.float32)
        cell_edge_valid = gnn_graph["cell_edge_valid"].astype(np.float32)

    fold_preds: List[Dict[str, np.ndarray]] = []
    for f_entry in folds:
        onnx_path = exp_dir / Path(f_entry["onnx_file"]).name
        sess = _build_ort_session(onnx_path, intra_op_threads=intra_op_threads, inter_op_threads=inter_op_threads)
        active_inputs = {inp.name for inp in sess.get_inputs()}
        out_name = str(f_entry.get("output_name") or sess.get_outputs()[0].name)
        scalers = f_entry.get("scalers", {})

        if input_mode == "tabular":
            cont_cols = list(roles.get("continuous_cols", []))
            bin_cols = list(roles.get("binary_cols", []))
            cont_scaler = NumpyFoldScaler.from_manifest_dict(scalers["cont_scaler"]) if "cont_scaler" in scalers else None
            latest_dyn = seq_dyn_raw[eval_idx, -1, :]
            all_lookup = {c: latest_dyn[:, i] for i, c in enumerate(dyn_cols_order)}
            for i, c in enumerate(stat_cols_order):
                all_lookup[c] = stat_raw_all[eval_idx, i]
            x_cont_raw = np.column_stack([all_lookup[c] for c in cont_cols]).astype(np.float32) if cont_cols else np.zeros((n_eval, 0), dtype=np.float32)
            x_bin_raw = np.column_stack([all_lookup[c] for c in bin_cols]).astype(np.float32) if bin_cols else np.zeros((n_eval, 0), dtype=np.float32)
            x_cont_all = cont_scaler.transform(x_cont_raw) if cont_scaler is not None else x_cont_raw
            x_bin_all = np.nan_to_num(x_bin_raw, nan=0.0).astype(np.float32)
        else:
            dyn_scaler = NumpyFoldScaler.from_manifest_dict(scalers["dyn_scaler"])
            stat_scaler = (
                NumpyFoldScaler.from_manifest_dict(scalers["stat_scaler"])
                if scalers.get("stat_scaler") and len(model_stat_cols) > 0
                else None
            )
            x_stat_all = stat_scaler.transform(stat_sub_raw) if stat_scaler is not None else np.zeros((n_eval, 0), dtype=np.float32)

            if input_mode == "spatiotemporal_graph":
                assert anchor_cells is not None and lag_slots is not None
                anchor_raw = seq_dyn_raw[anchor_cells][:, lag_slots, :][:, :, dyn_idx]
                anchor_scaled = dyn_scaler.transform(anchor_raw)
                anchor_mask_lags = seq_mask[anchor_cells][:, lag_slots]
                anchor_scaled *= anchor_mask_lags[:, :, None]

        fold_raw_chunks: List[np.ndarray] = []
        for start in range(0, n_eval, batch_size):
            end = min(start + batch_size, n_eval)
            b_idx = None if is_full_grid else eval_idx[start:end]
            feed: Dict[str, np.ndarray] = {}

            if input_mode == "tabular":
                if "x_cont" in active_inputs:
                    feed["x_cont"] = x_cont_all[start:end]
                if "x_bin" in active_inputs:
                    feed["x_bin"] = x_bin_all[start:end]
            else:
                if is_full_grid:
                    b_raw_dyn = seq_dyn_raw[start:end] if dyn_is_identity else seq_dyn_raw[start:end, :, dyn_idx]
                    b_mask = seq_mask[start:end]
                else:
                    b_raw_dyn = seq_dyn_raw[b_idx][:, :, dyn_idx]
                    b_mask = seq_mask[b_idx]
                b_dyn = dyn_scaler.transform(b_raw_dyn)
                b_dyn *= b_mask[:, :, None]
                if "x_dyn" in active_inputs:
                    feed["x_dyn"] = b_dyn
                if "x_stat" in active_inputs:
                    feed["x_stat"] = x_stat_all[start:end]
                if "obs_mask" in active_inputs:
                    feed["obs_mask"] = b_mask

                if input_mode == "spatiotemporal_graph":
                    assert cell_nbr_pos is not None and cell_edge_feat is not None and cell_edge_valid is not None
                    g_sel = slice(start, end) if is_full_grid else b_idx
                    b_nbr_pos = cell_nbr_pos[g_sel]
                    safe_pos = np.maximum(b_nbr_pos, 0)
                    b_valid_edge = cell_edge_valid[g_sel]
                    b_nbr_x = anchor_scaled[safe_pos] * b_valid_edge[:, :, None, None]
                    b_nbr_m = anchor_mask_lags[safe_pos] * b_valid_edge[:, :, None]
                    if "x_nbr" in active_inputs:
                        feed["x_nbr"] = b_nbr_x.astype(np.float32)
                    if "nbr_mask" in active_inputs:
                        feed["nbr_mask"] = b_nbr_m.astype(np.float32)
                    if "edge_feat" in active_inputs:
                        feed["edge_feat"] = cell_edge_feat[g_sel]

            out_arr = sess.run([out_name], feed)[0]
            fold_raw_chunks.append(np.asarray(out_arr, dtype=np.float32))

        fold_raw = np.concatenate(fold_raw_chunks, axis=0)
        fold_preds.append(_extract_quantiles(fold_raw, loss_name=loss_name, quantiles=quantiles))
        del sess

    agg: Dict[str, np.ndarray] = {}
    for k in fold_preds[0].keys():
        stacked = np.stack([fp[k] for fp in fold_preds], axis=0)
        agg[k] = np.mean(stacked, axis=0).astype(np.float32)
    return agg
