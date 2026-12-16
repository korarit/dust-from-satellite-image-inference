"""
Compact Quantized 48-hour Causal Sequence Ring Buffer (stored in GitHub actions/cache).

Key properties:
  1. Per-column affine uint16 quantization (65535 = NaN) reduces disk/cache footprint ~3-4x
     to ~100-150 MB total (well under GitHub's 10 GB cache limit).
  2. Preserves raw unimputed `bt_b13` and `btd_15_13` separately from post-imputation `dyn`
     so 3h temporal tendency calculation never gets polluted by 210K cloud fallback fills.
  3. Retains only 3-hour canonical slots across 54h + up to 2 recent sub-3h slots (~20 files max).
  4. Streams snapshots into pre-allocated `(N, T, C_dyn)` without retaining intermediate dict caches.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_Q_MAX = 65534
_Q_NODATA = 65535


def _quantize_columns(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantizes float32 `(N, C)` matrix column-wise into `(uint16, vmin, scale)`."""
    n, c = mat.shape
    q = np.full((n, c), _Q_NODATA, dtype=np.uint16)
    vmin = np.zeros(c, dtype=np.float32)
    scale = np.ones(c, dtype=np.float32)

    for j in range(c):
        col = mat[:, j]
        fin = np.isfinite(col)
        if not np.any(fin):
            continue
        vals = col[fin]
        lo = float(np.min(vals))
        hi = float(np.max(vals))
        span = hi - lo
        sc = span / float(_Q_MAX) if span > 1e-7 else 1.0
        vmin[j] = np.float32(lo)
        scale[j] = np.float32(sc)
        q[fin, j] = np.clip(np.rint((vals - lo) / sc), 0, _Q_MAX).astype(np.uint16)
    return q, vmin, scale


def _dequantize_columns(q: np.ndarray, vmin: np.ndarray, scale: np.ndarray) -> np.ndarray:
    out = q.astype(np.float32) * scale[None, :] + vmin[None, :]
    nodata = q == _Q_NODATA
    if np.any(nodata):
        out[nodata] = np.nan
    return out


class LocalRingBuffer:
    """Manages compact `.npz` snapshots for 48h causal sequence + GNN multi-lag lookup."""

    def __init__(
        self,
        cache_dir: Path,
        max_age_hours: float = 54.0,
        keep_hourly_hours: float = 0.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_age_hours = float(max_age_hours)
        self.keep_hourly_hours = max(0.0, float(keep_hourly_hours))

    @staticmethod
    def _filename_for_ts(ts_utc: pd.Timestamp) -> str:
        ts = pd.to_datetime(ts_utc, utc=True)
        return f"snap_{ts:%Y%m%d_%H%M}.npz"

    @staticmethod
    def _parse_ts_from_path(path: Path) -> Optional[pd.Timestamp]:
        stem = path.stem
        if not stem.startswith("snap_"):
            return None
        try:
            return pd.to_datetime(stem[5:], format="%Y%m%d_%H%M", utc=True)
        except Exception:
            return None

    def list_snapshots(self) -> List[Tuple[pd.Timestamp, Path]]:
        items: List[Tuple[pd.Timestamp, Path]] = []
        for p in sorted(self.cache_dir.glob("snap_*.npz")):
            ts = self._parse_ts_from_path(p)
            if ts is not None:
                items.append((ts, p))
        items.sort(key=lambda x: x[0])
        return items

    @staticmethod
    def snapshot_has_columns(path: Path, required_cols: Sequence[str]) -> bool:
        """Checks whether a cached `.npz` snapshot contains all `required_cols`."""
        try:
            with np.load(path, allow_pickle=False) as z:
                saved = {str(c) for c in z["cols"].tolist()}
            return all(c in saved for c in required_cols)
        except Exception:
            return False

    def save_snapshot(
        self,
        ts_utc: pd.Timestamp,
        features: Dict[str, np.ndarray],
        dyn_cols: Sequence[str],
        raw_bt_b13: Optional[np.ndarray] = None,
        raw_btd_15_13: Optional[np.ndarray] = None,
    ) -> Path:
        """Saves compact quantized dynamic feature matrix + raw BT13/BTD for `ts_utc`."""
        ts = pd.to_datetime(ts_utc, utc=True)
        mat = np.column_stack([np.asarray(features[c], dtype=np.float32) for c in dyn_cols]).astype(np.float32)
        q_dyn, vmin, scale = _quantize_columns(mat)

        r_bt13 = raw_bt_b13 if raw_bt_b13 is not None else features.get("_raw_bt_b13", features["bt_b13"])
        r_btd = raw_btd_15_13 if raw_btd_15_13 is not None else features.get("_raw_btd_15_13", features["btd_15_13"])
        raw_pair = np.column_stack([r_bt13, r_btd]).astype(np.float32)
        q_raw, r_vmin, r_scale = _quantize_columns(raw_pair)

        out_path = self.cache_dir / self._filename_for_ts(ts)
        tmp_path = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp_path,
            q_dyn=q_dyn,
            vmin=vmin,
            scale=scale,
            cols=np.array(list(dyn_cols)),
            q_raw=q_raw,
            r_vmin=r_vmin,
            r_scale=r_scale,
        )
        tmp_path.replace(out_path)
        self.prune_old(ts)
        return out_path

    def prune_old(self, ref_ts_utc: pd.Timestamp) -> int:
        """
        Retains snapshots <= max_age_hours keeping only 1 snapshot per 3h canonical slot
        plus up to 2 recent sub-3h snapshots (<= 3.5h old), bounding cache to <= ~20 files.
        """
        ref = pd.to_datetime(ref_ts_utc, utc=True)
        snaps = self.list_snapshots()
        if snaps and snaps[-1][0] > ref:
            ref = snaps[-1][0]
        cutoff = ref - pd.Timedelta(hours=self.max_age_hours)
        recent_cutoff = ref - pd.Timedelta(hours=3.5)

        keep_paths = set()

        # Keep up to 2 latest recent snapshots (within 3.5h) for accurate 3h BT delta calculation
        recent = [(ts, p) for ts, p in snaps if recent_cutoff <= ts <= ref]
        for _, p in recent[-2:]:
            keep_paths.add(p)

        # Keep closest snapshot to each 3h boundary (00, 03, ..., 21 UTC) over [cutoff, ref]
        start_slot = cutoff.floor("3h")
        end_slot = ref.floor("3h")
        slot = start_slot
        while slot <= end_slot:
            best = None
            for ts, p in snaps:
                if ts < cutoff:
                    continue
                err = abs((ts - slot).total_seconds())
                if err <= 5400.0 and (best is None or err < best[0]):
                    best = (err, p)
            if best is not None:
                keep_paths.add(best[1])
            slot += pd.Timedelta(hours=3)

        # Optionally retain 1h canonical slots over [ref - keep_hourly_hours, ref] for hourly backfill
        if self.keep_hourly_hours > 0.0:
            hourly_cutoff = max(cutoff, ref - pd.Timedelta(hours=self.keep_hourly_hours))
            h_slot = hourly_cutoff.floor("h")
            h_end = ref.floor("h")
            while h_slot <= h_end:
                best = None
                for ts, p in snaps:
                    if ts < cutoff:
                        continue
                    err = abs((ts - h_slot).total_seconds())
                    if err <= 2700.0 and (best is None or err < best[0]):
                        best = (err, p)
                if best is not None:
                    keep_paths.add(best[1])
                h_slot += pd.Timedelta(hours=1)

        removed = 0
        for ts, p in snaps:
            if p not in keep_paths:
                p.unlink(missing_ok=True)
                removed += 1
        return removed

    def find_past_snapshot_for_delta(
        self,
        current_ts_utc: pd.Timestamp,
        target_hours_ago: float = 3.0,
        tolerance_hours: float = 1.6,
    ) -> Optional[Tuple[Dict[str, np.ndarray], float]]:
        """Returns **raw unimputed** past `(bt_b13, btd_15_13)` near `t - 3h`."""
        cur = pd.to_datetime(current_ts_utc, utc=True)
        target = cur - pd.Timedelta(hours=target_hours_ago)
        best: Optional[Tuple[float, pd.Timestamp, Path]] = None

        for ts, p in self.list_snapshots():
            if ts >= cur:
                continue
            err_h = abs((ts - target).total_seconds()) / 3600.0
            if err_h <= tolerance_hours and (best is None or err_h < best[0]):
                best = (err_h, ts, p)

        if best is None:
            return None
        _, past_ts, path = best
        with np.load(path, allow_pickle=False) as z:
            if "q_raw" in z:
                pair = _dequantize_columns(z["q_raw"], z["r_vmin"], z["r_scale"])
                snap = {"bt_b13": pair[:, 0], "btd_15_13": pair[:, 1]}
            else:
                cols = [str(c) for c in z["cols"].tolist()]
                dyn = _dequantize_columns(z["q_dyn"], z["vmin"], z["scale"]) if "q_dyn" in z else z["dyn"]
                snap = {c: dyn[:, cols.index(c)].astype(np.float32) for c in ("bt_b13", "btd_15_13") if c in cols}
        dt_h = (cur - past_ts).total_seconds() / 3600.0
        return snap, dt_h

    def load_snapshot_dict(self, path: Path, dyn_cols: Sequence[str]) -> Dict[str, np.ndarray]:
        """Dequantizes a cached `.npz` snapshot back into a `{col: float32_array}` dict."""
        with np.load(path, allow_pickle=False) as z:
            saved_cols = [str(c) for c in z["cols"].tolist()]
            mat = _dequantize_columns(z["q_dyn"], z["vmin"], z["scale"]) if "q_dyn" in z else z["dyn"].astype(np.float32)
        col_pos = {c: idx for idx, c in enumerate(saved_cols)}
        n_cells = mat.shape[0]
        out: Dict[str, np.ndarray] = {}
        for c in dyn_cols:
            if c in col_pos:
                out[c] = mat[:, col_pos[c]].astype(np.float32, copy=False)
            else:
                out[c] = np.zeros(n_cells, dtype=np.float32)
        return out

    def assemble_causal_sequence(
        self,
        current_ts_utc: pd.Timestamp,
        current_features: Dict[str, np.ndarray],
        dyn_cols: Sequence[str],
        seq_len: int = 17,
        cadence_hours: float = 3.0,
        tolerance_hours: float = 1.47,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Streams past quantized snapshots directly into pre-allocated `(N, T, C_dyn)` float32
        without holding duplicate full-timeline copies in RAM.
        """
        cur = pd.to_datetime(current_ts_utc, utc=True)
        snaps = [(ts, p) for ts, p in self.list_snapshots() if ts < cur]
        n_cells = len(current_features[dyn_cols[0]])
        c_dyn = len(dyn_cols)

        seq_dyn = np.zeros((n_cells, seq_len, c_dyn), dtype=np.float32)
        seq_mask = np.zeros((n_cells, seq_len), dtype=np.float32)

        seq_dyn[:, -1, :] = np.column_stack(
            [np.asarray(current_features[c], dtype=np.float32) for c in dyn_cols]
        )
        seq_mask[:, -1] = 1.0

        col_list = list(dyn_cols)
        # Group slots by chosen file path so each .npz is decompressed at most once
        path_to_slots: Dict[Path, List[int]] = {}
        for k in range(seq_len - 1):
            offset_h = (seq_len - 1 - k) * cadence_hours
            target_t = cur - pd.Timedelta(hours=offset_h)
            best_path: Optional[Path] = None
            best_err = tolerance_hours * 3600.0 + 1.0
            for ts, p in snaps:
                err_s = abs((ts - target_t).total_seconds())
                if err_s <= tolerance_hours * 3600.0 and err_s < best_err:
                    best_err = err_s
                    best_path = p
            if best_path is not None:
                path_to_slots.setdefault(best_path, []).append(k)

        for path, slot_idxs in path_to_slots.items():
            with np.load(path, allow_pickle=False) as z:
                saved_cols = [str(c) for c in z["cols"].tolist()]
                mat = _dequantize_columns(z["q_dyn"], z["vmin"], z["scale"]) if "q_dyn" in z else z["dyn"].astype(np.float32)

            if saved_cols != col_list:
                col_pos = {c: idx for idx, c in enumerate(saved_cols)}
                reordered = np.zeros((n_cells, c_dyn), dtype=np.float32)
                for j, c in enumerate(col_list):
                    if c in col_pos:
                        reordered[:, j] = mat[:, col_pos[c]]
                mat = reordered

            for k in slot_idxs:
                seq_dyn[:, k, :] = mat
                seq_mask[:, k] = 1.0

        return seq_dyn, seq_mask, np.array([cur.isoformat()], dtype=object)
