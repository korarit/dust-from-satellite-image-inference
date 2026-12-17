"""Chunked, memory-bounded 4-directional pressure/humidity gradients & ECMWF regridding."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import pyproj
from scipy.spatial import cKDTree

from src.geo_constants import (
    ECMWF_BONUS_FEATURE_COLUMNS,
    WEATHER_HUMIDITY_COLUMNS,
    WEATHER_PRESSURE_COLUMNS,
)

_TO_UTM47 = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32647", always_xy=True)


def _compute_4dir_gradients_chunked(
    cell_coords_km: np.ndarray,
    cell_elev_m: np.ndarray,
    wx_coords_km: np.ndarray,
    pressure_vals: np.ndarray,
    humidity_vals: np.ndarray,
    exclusion_km: float = 2.0,
    max_search_km: float = 150.0,
    idw_power: float = 1.0,
    chunk_size: int = 50000,
) -> Dict[str, np.ndarray]:
    """
    Chunked vectorized equivalent of DirectionalWeatherEngine over all 276,317 cells.
    Clips pressure_grad_mag strictly to [0.0, 5.0] hPa/100km (matching spatial_directional.py).
    """
    n = len(cell_coords_km)
    m = len(wx_coords_km)
    out: Dict[str, np.ndarray] = {
        c: np.full(n, np.nan, dtype=np.float32)
        for c in (WEATHER_PRESSURE_COLUMNS + WEATHER_HUMIDITY_COLUMNS)
    }
    if n == 0 or m == 0:
        return out

    tree = cKDTree(wx_coords_km)
    # 0.25 deg grid has ~92 points inside a 150 km disk; k=112 avoids truncation
    k_max = min(m, 112)
    wx_x = wx_coords_km[:, 0].astype(np.float32)
    wx_y = wx_coords_km[:, 1].astype(np.float32)
    p_f32 = pressure_vals.astype(np.float32, copy=False)
    h_f32 = humidity_vals.astype(np.float32, copy=False)
    zero32 = np.float32(0.0)

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        c_xy = cell_coords_km[s:e]
        c_elev = cell_elev_m[s:e]
        cn = e - s

        dists, idxs = tree.query(c_xy, k=k_max, distance_upper_bound=float(max_search_km))
        if k_max == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        dists_f = dists.astype(np.float32)
        in_range = (idxs < m) & np.isfinite(dists_f) & (dists_f >= np.float32(exclusion_km))
        safe_idx = np.where(in_range, idxs, 0)

        dx = wx_x[safe_idx] - c_xy[:, 0:1].astype(np.float32)
        dy = wx_y[safe_idx] - c_xy[:, 1:2].astype(np.float32)
        abs_dx = np.abs(dx)
        abs_dy = np.abs(dy)
        w_base = (1.0 / (np.maximum(dists_f, np.float32(0.1)) ** np.float32(idw_power))).astype(np.float32)

        # --- Pressure ---
        p_mat = p_f32[safe_idx]
        p_valid = in_range & np.isfinite(p_mat)
        p_w = np.where(p_valid, w_base, zero32)
        p_wsum = p_w.sum(axis=1)
        has_p = p_wsum > zero32
        p_mean = np.where(has_p, (p_w * np.where(p_valid, p_mat, zero32)).sum(axis=1) / np.maximum(p_wsum, np.float32(1e-12)), np.nan)

        def _quad(mask: np.ndarray, val_mat: np.ndarray, fallback_mean: np.ndarray):
            wq = np.where(mask, w_base, zero32)
            wqs = wq.sum(axis=1)
            has_q = wqs > zero32
            safe_s = np.maximum(wqs, np.float32(1e-12))
            qv = np.where(has_q, (wq * np.where(mask, val_mat, zero32)).sum(axis=1) / safe_s, fallback_mean)
            qdx = np.where(has_q, (wq * dx).sum(axis=1) / safe_s, zero32)
            qdy = np.where(has_q, (wq * dy).sum(axis=1) / safe_s, zero32)
            return qv, qdx, qdy, has_q

        p_n, dx_n, dy_n, has_n = _quad(p_valid & (dy > zero32) & (abs_dy >= abs_dx), p_mat, p_mean)
        p_s, dx_s, dy_s, has_s = _quad(p_valid & (dy < zero32) & (abs_dy >= abs_dx), p_mat, p_mean)
        p_e, dx_e, dy_e, has_e = _quad(p_valid & (dx > zero32) & (abs_dx > abs_dy), p_mat, p_mean)
        p_w_val, dx_w, dy_w, has_w = _quad(p_valid & (dx < zero32) & (abs_dx > abs_dy), p_mat, p_mean)

        n_quads = has_n.astype(np.int32) + has_s.astype(np.int32) + has_e.astype(np.int32) + has_w.astype(np.int32)

        delta_ns = np.zeros(cn, dtype=np.float32)
        grad_y = np.zeros(cn, dtype=np.float32)
        both_ns = has_n & has_s
        only_n = has_n & (~has_s)
        only_s = (~has_n) & has_s
        delta_ns = np.where(both_ns, p_n - p_s, delta_ns)
        grad_y = np.where(both_ns, (p_n - p_s) / np.maximum(np.abs(dy_n - dy_s), max(2.0 * exclusion_km, 10.0)), grad_y)
        delta_ns = np.where(only_n, p_n - p_mean, delta_ns)
        grad_y = np.where(only_n, (p_n - p_mean) / np.maximum(np.abs(dy_n), max(exclusion_km, 5.0)), grad_y)
        delta_ns = np.where(only_s, p_mean - p_s, delta_ns)
        grad_y = np.where(only_s, (p_mean - p_s) / np.maximum(np.abs(dy_s), max(exclusion_km, 5.0)), grad_y)

        delta_ew = np.zeros(cn, dtype=np.float32)
        grad_x = np.zeros(cn, dtype=np.float32)
        both_ew = has_e & has_w
        only_e = has_e & (~has_w)
        only_w = (~has_e) & has_w
        delta_ew = np.where(both_ew, p_e - p_w_val, delta_ew)
        grad_x = np.where(both_ew, (p_e - p_w_val) / np.maximum(np.abs(dx_e - dx_w), max(2.0 * exclusion_km, 10.0)), grad_x)
        delta_ew = np.where(only_e, p_e - p_mean, delta_ew)
        grad_x = np.where(only_e, (p_e - p_mean) / np.maximum(np.abs(dx_e), max(exclusion_km, 5.0)), grad_x)
        delta_ew = np.where(only_w, p_mean - p_w_val, delta_ew)
        grad_x = np.where(only_w, (p_mean - p_w_val) / np.maximum(np.abs(dx_w), max(exclusion_km, 5.0)), grad_x)

        # Clip multi-quadrant pressure_grad_mag to [0.0, 5.0] matching spatial_directional.py
        grad_mag = np.clip(np.hypot(grad_x, grad_y) * 100.0, 0.0, 5.0).astype(np.float32)

        one_q = n_quads == 1
        if np.any(one_q):
            z_clamped = np.maximum(np.nan_to_num(c_elev, nan=0.0), 0.0)
            f_baro = ((1.0 - (0.0065 * z_clamped) / 288.15) ** 5.25588).astype(np.float32)
            p_ref = np.float32(1013.25) * f_baro
            for q_flag, q_p, q_dx, q_dy, axis_ns, sign in (
                (one_q & has_n, p_n, dx_n, dy_n, True, 1.0),
                (one_q & has_s, p_s, dx_s, dy_s, True, -1.0),
                (one_q & has_e, p_e, dx_e, dy_e, False, 1.0),
                (one_q & has_w, p_w_val, dx_w, dy_w, False, -1.0),
            ):
                if not np.any(q_flag):
                    continue
                eff_d = np.maximum(np.hypot(q_dx, q_dy), max(exclusion_km, 5.0))
                diff = np.where(q_p >= 980.0, (q_p - 1013.25) * f_baro, q_p - p_ref) * np.float32(sign)
                raw_gm = np.clip(np.abs(diff / eff_d) * 100.0, 0.2, 5.0).astype(np.float32)
                grad_mag = np.where(q_flag, raw_gm, grad_mag)
                if axis_ns:
                    delta_ns = np.where(q_flag, diff, delta_ns)
                else:
                    delta_ew = np.where(q_flag, diff, delta_ew)

        out["p_north"][s:e] = np.where(has_p, p_n, np.nan)
        out["p_south"][s:e] = np.where(has_p, p_s, np.nan)
        out["p_east"][s:e] = np.where(has_p, p_e, np.nan)
        out["p_west"][s:e] = np.where(has_p, p_w_val, np.nan)
        out["delta_p_ns"][s:e] = np.where(has_p, delta_ns, 0.0)
        out["delta_p_ew"][s:e] = np.where(has_p, delta_ew, 0.0)
        out["pressure_grad_mag"][s:e] = np.where(has_p, grad_mag, np.nan)
        out["pressure_mean_surround"][s:e] = p_mean

        # --- Humidity ---
        h_mat = h_f32[safe_idx]
        h_valid = in_range & np.isfinite(h_mat)
        h_w = np.where(h_valid, w_base, zero32)
        h_wsum = h_w.sum(axis=1)
        has_h = h_wsum > zero32
        h_mean = np.where(has_h, (h_w * np.where(h_valid, h_mat, zero32)).sum(axis=1) / np.maximum(h_wsum, np.float32(1e-12)), np.nan)

        h_cnt = h_valid.sum(axis=1).astype(np.float32)
        h_std = np.zeros(cn, dtype=np.float32)
        many_h = h_cnt > 1.0
        if np.any(many_h):
            h_sub = h_mat[many_h]
            v_sub = h_valid[many_h]
            c_sub = h_cnt[many_h]
            u_mean = np.where(v_sub, h_sub, zero32).sum(axis=1, keepdims=True) / c_sub[:, None]
            var_h = np.where(v_sub, (h_sub - u_mean) ** 2, zero32).sum(axis=1) / c_sub
            h_std[many_h] = np.sqrt(np.maximum(var_h, zero32)).astype(np.float32)

        hn, _, dyn, h_hn = _quad(h_valid & (dy > zero32) & (abs_dy >= abs_dx), h_mat, h_mean)
        hs, _, dys, h_hs = _quad(h_valid & (dy < zero32) & (abs_dy >= abs_dx), h_mat, h_mean)
        he, dxe, _, h_he = _quad(h_valid & (dx > zero32) & (abs_dx > abs_dy), h_mat, h_mean)
        hw, dxw, _, h_hw = _quad(h_valid & (dx < zero32) & (abs_dx > abs_dy), h_mat, h_mean)
        h_nquads = h_hn.astype(np.int32) + h_hs.astype(np.int32) + h_he.astype(np.int32) + h_hw.astype(np.int32)

        h_gy = np.zeros(cn, dtype=np.float32)
        h_gy = np.where(h_hn & h_hs, (hn - hs) / np.maximum(np.abs(dyn - dys), max(2.0 * exclusion_km, 10.0)), h_gy)
        h_gy = np.where(h_hn & (~h_hs), (hn - h_mean) / np.maximum(np.abs(dyn), max(exclusion_km, 5.0)), h_gy)
        h_gy = np.where((~h_hn) & h_hs, (h_mean - hs) / np.maximum(np.abs(dys), max(exclusion_km, 5.0)), h_gy)

        h_gx = np.zeros(cn, dtype=np.float32)
        h_gx = np.where(h_he & h_hw, (he - hw) / np.maximum(np.abs(dxe - dxw), max(2.0 * exclusion_km, 10.0)), h_gx)
        h_gx = np.where(h_he & (~h_hw), (he - h_mean) / np.maximum(np.abs(dxe), max(exclusion_km, 5.0)), h_gx)
        h_gx = np.where((~h_he) & h_hw, (h_mean - hw) / np.maximum(np.abs(dxw), max(exclusion_km, 5.0)), h_gx)

        h_grad_mag = np.where(h_nquads >= 2, np.hypot(h_gx, h_gy) * 100.0, zero32).astype(np.float32)

        out["humidity_mean_surround"][s:e] = h_mean
        out["humidity_std_surround"][s:e] = np.where(has_h, h_std, np.nan)
        out["humidity_grad_mag"][s:e] = np.where(has_h, h_grad_mag, np.nan)

    return out


def interpolate_ecmwf_to_grid(
    master_grid_df: pd.DataFrame,
    ecmwf_snapshot_df: pd.DataFrame,
    exclusion_km: float = 2.0,
    max_search_km: float = 150.0,
    idw_power: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Regrids ECMWF 0.25-deg variables onto the 276,317-cell 2 km master grid (IDW k=4)
    and computes 4-directional pressure/humidity gradients.
    """
    cell_ux = master_grid_df["utm_x"].to_numpy(dtype=np.float64)
    cell_uy = master_grid_df["utm_y"].to_numpy(dtype=np.float64)
    cell_coords_km = np.column_stack([cell_ux / 1000.0, cell_uy / 1000.0])
    cell_elev = master_grid_df["elevation_m"].to_numpy(dtype=np.float64)

    wx_ux, wx_uy = _TO_UTM47.transform(
        ecmwf_snapshot_df["longitude"].to_numpy(dtype=np.float64),
        ecmwf_snapshot_df["latitude"].to_numpy(dtype=np.float64),
    )
    wx_coords_km = np.column_stack([wx_ux / 1000.0, wx_uy / 1000.0])

    tree = cKDTree(wx_coords_km)
    dists, idxs = tree.query(cell_coords_km, k=min(4, len(wx_coords_km)))
    if dists.ndim == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]
    w_loc = (1.0 / np.maximum(dists, 0.25)).astype(np.float32)

    features: Dict[str, np.ndarray] = {}
    interp_cols = list(ECMWF_BONUS_FEATURE_COLUMNS) + [
        c for c in ("wind_u100", "wind_v100") if c in ecmwf_snapshot_df.columns
    ]
    for col in interp_cols:
        if col not in ecmwf_snapshot_df.columns:
            features[col] = np.full(len(master_grid_df), np.nan, dtype=np.float32)
            continue
        vals = ecmwf_snapshot_df[col].to_numpy(dtype=np.float32)[idxs]
        valid = np.isfinite(vals)
        weights = np.where(valid, w_loc, np.float32(0.0))
        wsum = weights.sum(axis=1)
        features[col] = np.where(
            wsum > 0.0,
            (weights * np.where(valid, vals, np.float32(0.0))).sum(axis=1) / np.maximum(wsum, np.float32(1e-12)),
            np.nan,
        ).astype(np.float32)

    grad_feats = _compute_4dir_gradients_chunked(
        cell_coords_km=cell_coords_km,
        cell_elev_m=cell_elev,
        wx_coords_km=wx_coords_km,
        pressure_vals=ecmwf_snapshot_df["surface_pressure"].to_numpy(dtype=np.float32),
        humidity_vals=ecmwf_snapshot_df["relative_humidity_2m"].to_numpy(dtype=np.float32),
        exclusion_km=exclusion_km,
        max_search_km=max_search_km,
        idw_power=idw_power,
    )
    features.update(grad_feats)
    return features


def attach_ecmwf_derived_features(features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Computes `dewpoint_depression` and `bt13_minus_t2m` AFTER imputation (preserving bonus NaNs)."""
    if "temp_2m_c" in features and "dewpoint_2m_c" in features:
        dd = features["temp_2m_c"] - features["dewpoint_2m_c"]
        features["dewpoint_depression"] = np.where(
            np.isfinite(dd), np.clip(dd, -5.0, 50.0), np.nan
        ).astype(np.float32)
    if "bt_b13" in features and "temp_2m_c" in features:
        inv = (features["bt_b13"] - np.float32(273.15)) - features["temp_2m_c"]
        features["bt13_minus_t2m"] = np.where(
            np.isfinite(inv), np.clip(inv, -90.0, 50.0), np.nan
        ).astype(np.float32)
    return features
