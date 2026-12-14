"""Deterministic PhysicsFallbackImputer aligned 1:1 with dust-prediction-satelite."""

from __future__ import annotations

from typing import Dict

import numpy as np

from src.geo_constants import (
    CLIMATOLOGY_HUMIDITY_PCT,
    CLIMATOLOGY_PRESSURE_HPA,
    CLIMATOLOGY_SURFACE_BT_K,
    CLOUD_BT_FILL_K,
    DEEP_CLOUD_BT_THRESHOLD_K,
    SAT_BT_COLUMNS,
    SAT_BTD_COLUMNS,
    SAT_TEMPORAL_COLUMNS,
    SAT_TEXTURE_COLUMNS,
    TOPO_SOLAR_COLUMNS,
)


def apply_physics_fallback_imputation(
    features: Dict[str, np.ndarray],
    master_static: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """
    Fills missing satellite, texture, tendency, and directional weather values deterministically
    matching PhysicsFallbackImputer.impute_features(). Leaves ECMWF bonus columns untouched for
    train-fold FoldFeatureScaler NaN->median handling without flagging imputed_flag=1.
    """
    out = {k: np.asarray(v, dtype=np.float32).copy() for k, v in features.items() if not k.startswith("_raw_")}
    n = len(next(iter(master_static.values())))
    imputed_mask = np.zeros(n, dtype=bool)

    for col in TOPO_SOLAR_COLUMNS:
        arr = master_static[col].astype(np.float32, copy=True)
        bad = ~np.isfinite(arr)
        if np.any(bad):
            imputed_mask |= bad
            arr[bad] = 0.0
        out[col] = arr

    # 1. Deep Cloud Occlusion Flag: strictly BT13 < 220 K or NaN
    if "bt_b13" in out:
        bt13_raw = out["bt_b13"]
        cloud_mask = (~np.isfinite(bt13_raw)) | (bt13_raw < DEEP_CLOUD_BT_THRESHOLD_K)
    else:
        cloud_mask = np.zeros(n, dtype=bool)
    out["cloud_occluded_flag"] = cloud_mask.astype(np.float32)

    # 2. IR bands: cloud pixels get 210K cold cloud fill, non-cloud missing pixels get 290K clear-sky fill
    for col in SAT_BT_COLUMNS:
        arr = out.get(col)
        if arr is None:
            arr = np.full(n, CLIMATOLOGY_SURFACE_BT_K, dtype=np.float32)
            imputed_mask |= True
        else:
            bad = ~np.isfinite(arr)
            if np.any(bad):
                imputed_mask |= bad
                arr[bad & cloud_mask] = CLOUD_BT_FILL_K
                arr[bad & (~cloud_mask)] = CLIMATOLOGY_SURFACE_BT_K
        out[col] = arr

    # 3. Recompute raw BTDs from imputed BT bands (solar correction happens right after this step)
    bt07, bt10, bt11, bt13, bt15 = (
        out["bt_b07"], out["bt_b10"], out["bt_b11"], out["bt_b13"], out["bt_b15"]
    )
    recomp_btds = {
        "btd_15_13": bt15 - bt13,
        "btd_13_07": bt13 - bt07,
        "btd_13_10": bt13 - bt10,
        "btd_13_11": bt13 - bt11,
    }
    for col in SAT_BTD_COLUMNS:
        arr = recomp_btds[col].astype(np.float32)
        bad = ~np.isfinite(arr)
        if np.any(bad):
            imputed_mask |= bad
            arr[bad] = 0.0
        out[col] = arr

    # 4. Spatial textures (matching feature_matrix_builder.py texture_base_map order)
    texture_base_map = {
        "b13_mean_3x3": "bt_b13",
        "b13_min_3x3": "bt_b13",
        "b13_max_3x3": "bt_b13",
        "b15_mean_3x3": "bt_b15",
        "btd_15_13_mean_3x3": "btd_15_13",
        "b13_mean_rad3": "b13_mean_3x3",
        "b13_std_rad3": "b13_std_3x3",
        "btd_15_13_mean_rad3": "btd_15_13_mean_3x3",
        "btd_15_13_std_rad3": "btd_15_13_std_3x3",
    }
    for col in SAT_TEXTURE_COLUMNS:
        arr = out.get(col)
        if arr is None:
            arr = np.full(n, np.nan, dtype=np.float32)
        bad = ~np.isfinite(arr)
        if np.any(bad):
            imputed_mask |= bad
            base_col = texture_base_map.get(col)
            if base_col is not None and base_col in out:
                arr[bad] = out[base_col][bad]
                still_bad = ~np.isfinite(arr)
                if np.any(still_bad):
                    arr[still_bad] = 0.0 if "std" in col else CLIMATOLOGY_SURFACE_BT_K
            elif "std" in col:
                arr[bad] = 0.0
            else:
                arr[bad] = CLIMATOLOGY_SURFACE_BT_K
        out[col] = arr

    # 5. Temporal tendencies
    temp_valid = out.get("temporal_delta_valid", np.ones(n, dtype=np.float32)).copy()
    for col in SAT_TEMPORAL_COLUMNS:
        arr = out.get(col)
        if arr is None:
            arr = np.zeros(n, dtype=np.float32)
            temp_valid[:] = 0.0
            imputed_mask |= True
        else:
            bad = ~np.isfinite(arr)
            if np.any(bad):
                temp_valid[bad] = 0.0
                imputed_mask |= bad
                arr[bad] = 0.0
        out[col] = arr
    out["temporal_delta_valid"] = np.clip(temp_valid, 0.0, 1.0).astype(np.float32)

    # 6. Pressure & humidity fallbacks
    z_s = np.maximum(out["elevation_m"].astype(np.float64), 0.0)
    p_baro = (CLIMATOLOGY_PRESSURE_HPA * (1.0 - (0.0065 * z_s) / 288.15) ** 5.25588).astype(np.float32)
    for col in ("p_north", "p_south", "p_east", "p_west", "pressure_mean_surround"):
        arr = out.get(col)
        if arr is None:
            arr = p_baro.copy()
            imputed_mask |= True
        else:
            bad = ~np.isfinite(arr)
            if np.any(bad):
                imputed_mask |= bad
                arr[bad] = p_baro[bad]
        out[col] = arr

    for col, default_v in (("delta_p_ns", 0.0), ("delta_p_ew", 0.0), ("pressure_grad_mag", 1.2)):
        arr = out.get(col)
        if arr is None:
            arr = np.full(n, default_v, dtype=np.float32)
            imputed_mask |= True
        else:
            bad = ~np.isfinite(arr)
            if np.any(bad):
                imputed_mask |= bad
                arr[bad] = default_v
        out[col] = arr

    for col, default_v in (
        ("humidity_mean_surround", CLIMATOLOGY_HUMIDITY_PCT),
        ("humidity_std_surround", 0.0),
        ("humidity_grad_mag", 0.0),
    ):
        arr = out.get(col)
        if arr is None:
            arr = np.full(n, default_v, dtype=np.float32)
            imputed_mask |= True
        else:
            bad = ~np.isfinite(arr)
            if np.any(bad):
                imputed_mask |= bad
                arr[bad] = default_v
        out[col] = arr

    out["imputed_flag"] = imputed_mask.astype(np.float32)
    return out
