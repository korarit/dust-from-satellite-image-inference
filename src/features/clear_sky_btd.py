"""
Strictly Causal 14-Day Per-Pixel Clear-Sky IR BTD Rolling Baseline Store.

Aligned 1:1 with `compute_clear_sky_btd_anomaly_14d` in
`dust-prediction-satelite/scripts/enrich_matrix_dem_and_hotspots.py`:
  - Stratifies each 2 km pixel by local ICT Day (`06 <= hour_ict < 18`) vs Night.
  - Clear-sky mask: `(cloud_occluded_flag < 0.5) & (bt_b13 >= 270 K) & (cloud_cover_pct <= 30%)`
    (when `cloud_cover_pct` is missing/NaN, falls back to `bt_b13 >= 275 K`).
  - Persists up to 14 days of daily `(date_ict, is_day)` running means & counts in a compact
    compressed `.npz` (~6-10 MB for 276k cells) stored alongside the local ring buffer.
  - Strict causality: `compute_anomaly(...)` reads ONLY prior observations (`ts < cycle_utc`)
    BEFORE `update(...)` incorporates the current cycle.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("ClearSkyBTDStore")

CLEAR_SKY_BT13_MIN_K = 270.0
CLEAR_SKY_BT13_FALLBACK_MIN_K = 275.0
CLEAR_SKY_CLOUD_COVER_MAX_PCT = 30.0
BTD_ANOM_CLIP_K = 15.0


def _ts_to_ict_day_slot(ts_utc: pd.Timestamp, day_start_ict: int = 6, day_end_ict: int = 18) -> Tuple[int, int, int]:
    """Returns `(ts_sec, ict_day_ord, is_day)` for `ts_utc`."""
    ts = pd.to_datetime(ts_utc, utc=True)
    ts_sec = int(ts.timestamp())
    ict_sec = ts_sec + 7 * 3600
    day_ord = ict_sec // 86400
    hour_ict = (ict_sec // 3600) % 24
    is_day = 1 if (int(day_start_ict) <= hour_ict < int(day_end_ict)) else 0
    return ts_sec, int(day_ord), int(is_day)


class ClearSkyBTDBaselineStore:
    """
    Compact 14-day rolling clear-sky BTD baseline per pixel (`btd_15_13`, `btd_13_11`).

    Internal storage (`cache/clear_sky_btd_14d.npz`):
      - `bucket_keys`: `(M,)` int64 where `key = ict_day_ord * 2 + is_day`
      - `bucket_last_ts`: `(M,)` int64 latest UTC Unix second written to each bucket
      - `mean_b15`: `(M, N)` float16 running clear-sky mean of `btd_15_13`
      - `mean_b11`: `(M, N)` float16 running clear-sky mean of `btd_13_11`
      - `counts`: `(M, N)` uint8 count of clear-sky samples accumulated in each bucket
    """

    def __init__(
        self,
        store_path: Path,
        n_cells: int,
        window_days: int = 14,
        day_start_ict: int = 6,
        day_end_ict: int = 18,
    ) -> None:
        self.store_path = Path(store_path)
        self.n_cells = int(n_cells)
        self.window_days = max(1, int(window_days))
        self.day_start_ict = int(day_start_ict)
        self.day_end_ict = int(day_end_ict)

        self._buckets: Dict[int, Dict[str, np.ndarray | int]] = {}
        self._load()

    def _load(self) -> None:
        if not self.store_path.exists():
            return
        try:
            with np.load(self.store_path, allow_pickle=False) as z:
                keys = z["bucket_keys"].astype(np.int64)
                last_ts = z["bucket_last_ts"].astype(np.int64)
                m15 = z["mean_b15"].astype(np.float32)
                m11 = z["mean_b11"].astype(np.float32)
                cnt = z["counts"].astype(np.uint8)
            if m15.ndim != 2 or m15.shape[1] != self.n_cells:
                logger.warning(
                    "Clear-sky BTD store %s grid size mismatch (%s vs %d); starting fresh.",
                    self.store_path.name, m15.shape, self.n_cells,
                )
                return
            for i, k in enumerate(keys.tolist()):
                self._buckets[int(k)] = {
                    "last_ts": int(last_ts[i]),
                    "mean_b15": m15[i].copy(),
                    "mean_b11": m11[i].copy(),
                    "count": cnt[i].copy(),
                }
        except Exception as exc:
            logger.warning("Failed loading clear-sky BTD store %s (%s); starting fresh.", self.store_path.name, exc)
            self._buckets = {}

    def save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        sorted_keys = sorted(self._buckets.keys())
        if not sorted_keys:
            return
        keys_arr = np.array(sorted_keys, dtype=np.int64)
        last_ts_arr = np.array([int(self._buckets[k]["last_ts"]) for k in sorted_keys], dtype=np.int64)
        m15_arr = np.stack([np.asarray(self._buckets[k]["mean_b15"], dtype=np.float16) for k in sorted_keys], axis=0)
        m11_arr = np.stack([np.asarray(self._buckets[k]["mean_b11"], dtype=np.float16) for k in sorted_keys], axis=0)
        cnt_arr = np.stack([np.asarray(self._buckets[k]["count"], dtype=np.uint8) for k in sorted_keys], axis=0)

        tmp = self.store_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            bucket_keys=keys_arr,
            bucket_last_ts=last_ts_arr,
            mean_b15=m15_arr,
            mean_b11=m11_arr,
            counts=cnt_arr,
        )
        os.replace(tmp, self.store_path)

    def compute_anomaly(
        self,
        cycle_utc: pd.Timestamp,
        btd_15_13: np.ndarray,
        btd_13_11: np.ndarray,
        cloud_occluded_flag: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Computes strictly causal 14-day clear-sky IR BTD anomalies for `cycle_utc` using ONLY
        stored buckets with `same is_day` and timestamps strictly in `[t - 14d, t)`.
        """
        ts_sec, day_ord, is_day = _ts_to_ict_day_slot(cycle_utc, self.day_start_ict, self.day_end_ict)
        min_day_ord = day_ord - self.window_days
        min_ts_sec = ts_sec - self.window_days * 86400

        sum15 = np.zeros(self.n_cells, dtype=np.float64)
        sum11 = np.zeros(self.n_cells, dtype=np.float64)
        tot_cnt = np.zeros(self.n_cells, dtype=np.int64)

        for k, rec in self._buckets.items():
            b_is_day = k & 1
            b_day_ord = k >> 1
            if b_is_day != is_day:
                continue
            if b_day_ord < min_day_ord or b_day_ord > day_ord:
                continue
            b_ts = int(rec["last_ts"])
            if b_ts >= ts_sec or b_ts < min_ts_sec:
                continue
            c = np.asarray(rec["count"], dtype=np.int64)
            pos = c > 0
            if np.any(pos):
                sum15[pos] += np.asarray(rec["mean_b15"], dtype=np.float64)[pos] * c[pos]
                sum11[pos] += np.asarray(rec["mean_b11"], dtype=np.float64)[pos] * c[pos]
                tot_cnt[pos] += c[pos]

        cf = np.asarray(cloud_occluded_flag, dtype=np.float32)
        b15 = np.asarray(btd_15_13, dtype=np.float64)
        b11 = np.asarray(btd_13_11, dtype=np.float64)

        anom15 = np.zeros(self.n_cells, dtype=np.float32)
        anom11 = np.zeros(self.n_cells, dtype=np.float32)

        has_base = (tot_cnt > 0) & (cf < 0.5)
        ok15 = has_base & np.isfinite(b15)
        if np.any(ok15):
            base15 = sum15[ok15] / tot_cnt[ok15]
            anom15[ok15] = np.clip(b15[ok15] - base15, -BTD_ANOM_CLIP_K, BTD_ANOM_CLIP_K).astype(np.float32)

        ok11 = has_base & np.isfinite(b11)
        if np.any(ok11):
            base11 = sum11[ok11] / tot_cnt[ok11]
            anom11[ok11] = np.clip(b11[ok11] - base11, -BTD_ANOM_CLIP_K, BTD_ANOM_CLIP_K).astype(np.float32)

        return {
            "btd_15_13_anom_14d": anom15,
            "btd_13_11_anom_14d": anom11,
        }

    def update(
        self,
        cycle_utc: pd.Timestamp,
        bt_b13: np.ndarray,
        btd_15_13: np.ndarray,
        btd_13_11: np.ndarray,
        cloud_occluded_flag: np.ndarray,
        cloud_cover_pct: Optional[np.ndarray] = None,
        persist: bool = True,
    ) -> int:
        """
        Incorporates clear-sky pixels from `cycle_utc` into its `(date_ict, is_day)` bucket,
        prunes buckets older than `window_days`, and optionally saves atomically.
        Returns the count of clear-sky pixels updated.
        """
        ts_sec, day_ord, is_day = _ts_to_ict_day_slot(cycle_utc, self.day_start_ict, self.day_end_ict)
        key = (day_ord << 1) | is_day

        cf = np.asarray(cloud_occluded_flag, dtype=np.float32)
        bt13 = np.asarray(bt_b13, dtype=np.float32)
        b15 = np.asarray(btd_15_13, dtype=np.float32)
        b11 = np.asarray(btd_13_11, dtype=np.float32)

        if cloud_cover_pct is not None:
            cc = np.asarray(cloud_cover_pct, dtype=np.float32)
            has_cc = np.isfinite(cc)
            is_clear = (cf < 0.5) & np.where(
                has_cc,
                (bt13 >= CLEAR_SKY_BT13_MIN_K) & (cc <= CLEAR_SKY_CLOUD_COVER_MAX_PCT),
                bt13 >= CLEAR_SKY_BT13_FALLBACK_MIN_K,
            )
        else:
            is_clear = (cf < 0.5) & (bt13 >= CLEAR_SKY_BT13_FALLBACK_MIN_K)

        is_clear = is_clear & np.isfinite(b15) & np.isfinite(b11)
        n_clear = int(np.sum(is_clear))

        rec = self._buckets.get(key)
        if rec is None:
            m15 = np.zeros(self.n_cells, dtype=np.float32)
            m11 = np.zeros(self.n_cells, dtype=np.float32)
            cnt = np.zeros(self.n_cells, dtype=np.uint8)
            if n_clear > 0:
                m15[is_clear] = b15[is_clear]
                m11[is_clear] = b11[is_clear]
                cnt[is_clear] = 1
            self._buckets[key] = {
                "last_ts": ts_sec,
                "mean_b15": m15,
                "mean_b11": m11,
                "count": cnt,
            }
        else:
            # Skip duplicate re-ingestion of the exact same cycle timestamp
            if ts_sec > int(rec["last_ts"]) and n_clear > 0:
                m15 = np.asarray(rec["mean_b15"], dtype=np.float32)
                m11 = np.asarray(rec["mean_b11"], dtype=np.float32)
                cnt = np.asarray(rec["count"], dtype=np.uint8)
                old_c = cnt[is_clear].astype(np.float32)
                new_c = np.minimum(old_c + 1.0, 255.0)
                m15[is_clear] = (m15[is_clear] * old_c + b15[is_clear]) / new_c
                m11[is_clear] = (m11[is_clear] * old_c + b11[is_clear]) / new_c
                cnt[is_clear] = new_c.astype(np.uint8)
                rec["mean_b15"] = m15
                rec["mean_b11"] = m11
                rec["count"] = cnt
                rec["last_ts"] = ts_sec

        # Prune buckets older than window_days
        min_keep_day = day_ord - self.window_days - 1
        stale = [k for k in self._buckets if (k >> 1) < min_keep_day]
        for k in stale:
            del self._buckets[k]

        if persist:
            self.save()
        return n_clear
