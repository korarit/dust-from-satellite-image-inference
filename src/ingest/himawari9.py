"""Himawari-8/9 AHI IR ingestor from anonymous NOAA Open Data S3 with vectorized texture extraction."""

from __future__ import annotations

import bz2
import logging
import shutil
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import boto3
import numpy as np
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError
from numpy.lib.stride_tricks import sliding_window_view
from satpy import Scene
from scipy.spatial import cKDTree

from src.geo_constants import CORE_5_IR_BANDS, PHYSICAL_BT_MAX_K, PHYSICAL_BT_MIN_K

logger = logging.getLogger(__name__)

HIMAWARI_CUTOVER_UTC = pd.Timestamp("2022-12-13 05:00:00", tz="UTC")
H8_ANOMALY_START = pd.Timestamp("2025-10-11 15:30:00", tz="UTC")
H8_ANOMALY_END = pd.Timestamp("2025-11-26 04:50:00", tz="UTC")

_ANON_S3: Dict[str, Any] = {}
_PIXEL_INDEX_CACHE: Dict[
    Tuple[str, Tuple[int, ...], int, int, int],
    Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]],
] = {}


def get_anon_s3(region: str = "us-east-1") -> Any:
    if region not in _ANON_S3:
        _ANON_S3[region] = boto3.client(
            "s3",
            region_name=region,
            config=Config(
                signature_version=UNSIGNED,
                max_pool_connections=32,
                connect_timeout=10,
                read_timeout=30,
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )
    return _ANON_S3[region]


def get_bucket_candidates(
    ts_utc: pd.Timestamp,
    bucket_h9: str = "noaa-himawari9",
    bucket_h8: str = "noaa-himawari8",
) -> List[Tuple[str, str]]:
    """Returns ordered (bucket, sat_id) candidates, including H08 backup fallback for H09 anomalies."""
    ts = pd.to_datetime(ts_utc, utc=True)
    if ts < HIMAWARI_CUTOVER_UTC or (H8_ANOMALY_START <= ts < H8_ANOMALY_END):
        return [(bucket_h8, "H08"), (bucket_h9, "H09")]
    return [(bucket_h9, "H09"), (bucket_h8, "H08")]


def floor_to_10m(ts_utc: pd.Timestamp) -> pd.Timestamp:
    ts = pd.to_datetime(ts_utc, utc=True)
    return ts.replace(minute=(ts.minute // 10) * 10, second=0, microsecond=0)


def build_band_keys(
    cycle_utc: pd.Timestamp,
    band: str,
    segments: List[int],
    bucket: str,
    sat_id: str,
) -> List[str]:
    prefix = f"AHI-L1b-FLDK/{cycle_utc:%Y/%m/%d/%H%M}/"
    ymd = cycle_utc.strftime("%Y%m%d")
    hhmm = cycle_utc.strftime("%H%M")
    return [
        f"{prefix}HS_{sat_id}_{ymd}_{hhmm}_{band}_FLDK_R20_S{seg:02d}10.DAT.bz2"
        for seg in segments
    ]


def _key_exists(s3_client: Any, bucket: str, key: str) -> bool:
    try:
        s3_client.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError:
        return False


def find_latest_available_cycle(
    now_utc: Optional[pd.Timestamp] = None,
    bands: Tuple[str, ...] = CORE_5_IR_BANDS,
    segments: Optional[List[int]] = None,
    lookback_cycles: int = 12,
    min_delay_minutes: int = 15,
    bucket_h9: str = "noaa-himawari9",
    bucket_h8: str = "noaa-himawari8",
    region: str = "us-east-1",
    prefer_hourly: bool = False,
) -> Optional[pd.Timestamp]:
    """
    Finds newest 10-min Himawari cycle with all bands & segments complete (trying H09 then H08 fallback).
    When `prefer_hourly=True`, prioritizes the current UTC `:00` scan (if within 40 min of cursor)
    so inference timestamps stay aligned with Air4Thai hourly observations despite runner queue jitter.
    """
    segs = segments or [3, 4, 5]
    now = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.to_datetime(now_utc, utc=True)
    cursor = floor_to_10m(now - pd.Timedelta(minutes=min_delay_minutes))
    s3 = get_anon_s3(region=region)

    candidates = [cursor - pd.Timedelta(minutes=10 * i) for i in range(max(1, lookback_cycles))]
    if prefer_hourly:
        hour_mark = cursor.floor("h")
        if cursor != hour_mark and (cursor - hour_mark) <= pd.Timedelta(minutes=40):
            candidates = [hour_mark] + [ts for ts in candidates if ts != hour_mark]

    with ThreadPoolExecutor(max_workers=8) as pool:
        for scan_ts in candidates:
            for bucket, sat_id in get_bucket_candidates(scan_ts, bucket_h9=bucket_h9, bucket_h8=bucket_h8):
                probe_keys = build_band_keys(scan_ts, "B13", segs, bucket=bucket, sat_id=sat_id)
                if not all(_key_exists(s3, bucket, k) for k in probe_keys):
                    continue
                other_keys = [
                    k
                    for b in bands
                    if b != "B13"
                    for k in build_band_keys(scan_ts, b, segs, bucket=bucket, sat_id=sat_id)
                ]
                if all(pool.map(lambda k: _key_exists(s3, bucket, k), other_keys)):
                    logger.info("Found complete Himawari cycle: %s (%s/%s)", scan_ts.isoformat(), bucket, sat_id)
                    return scan_ts
    return None


def _download_decompress(bucket: str, key: str, dest_dir: Path, region: str = "us-east-1") -> Optional[Path]:
    s3 = get_anon_s3(region=region)
    fname = Path(key).name
    bz2_path = dest_dir / fname
    dat_path = dest_dir / (fname[:-4] if fname.endswith(".bz2") else fname)
    try:
        s3.download_file(bucket, key, str(bz2_path))
        with bz2.open(bz2_path, "rb") as fin, open(dat_path, "wb") as fout:
            fout.write(fin.read())
        bz2_path.unlink(missing_ok=True)
        return dat_path
    except Exception as exc:
        logger.warning("Failed fetching s3://%s/%s: %s", bucket, key, exc)
        bz2_path.unlink(missing_ok=True)
        return None


def _clean_bt(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    oob = (~np.isfinite(out)) | (out < PHYSICAL_BT_MIN_K) | (out > PHYSICAL_BT_MAX_K)
    if np.any(oob):
        out = out.copy()
        out[oob] = np.nan
    return out


def compute_vectorized_textures(
    b13_crop: np.ndarray,
    b15_crop: np.ndarray,
    local_rows: np.ndarray,
    local_cols: np.ndarray,
    chunk_size: int = 100000,
) -> Dict[str, np.ndarray]:
    """
    Computes exact 3x3 (valid >= 5) and 7x7 rad3 (valid >= 10) spatial texture features
    strictly in float32 using chunked sliding windows to keep peak memory small.
    """
    b13_f = np.asarray(b13_crop, dtype=np.float32)
    b15_f = np.asarray(b15_crop, dtype=np.float32)
    btd_f = (b15_f - b13_f).astype(np.float32)
    n = len(local_rows)

    def _window_stats(grid: np.ndarray, radius: int, min_valid: int, need_minmax: bool = False):
        pad = np.pad(grid, radius, mode="constant", constant_values=np.float32(np.nan))
        wins_full = sliding_window_view(pad, (2 * radius + 1, 2 * radius + 1))

        mean_arr = np.full(n, np.nan, dtype=np.float32)
        std_arr = np.full(n, np.nan, dtype=np.float32)
        min_arr = np.full(n, np.nan, dtype=np.float32) if need_minmax else None
        max_arr = np.full(n, np.nan, dtype=np.float32) if need_minmax else None

        zero32 = np.float32(0.0)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            flat = wins_full[local_rows[s:e], local_cols[s:e]].reshape(e - s, -1)
            valid = np.isfinite(flat)
            cnt = valid.sum(axis=1).astype(np.float32)
            has_any = cnt > 0
            has_stat = cnt >= float(min_valid)

            zeroed = np.where(valid, flat, zero32)
            m_chunk = np.full(e - s, np.nan, dtype=np.float32)
            m_chunk[has_any] = zeroed[has_any].sum(axis=1) / cnt[has_any]
            mean_arr[s:e] = m_chunk

            if np.any(has_stat):
                m_sub = m_chunk[has_stat, None]
                diff_sq = np.where(valid[has_stat], (flat[has_stat] - m_sub) ** 2, zero32)
                var = diff_sq.sum(axis=1) / cnt[has_stat]
                std_sub = np.sqrt(np.maximum(var, zero32)).astype(np.float32)
                s_chunk = std_arr[s:e]
                s_chunk[has_stat] = std_sub

            if need_minmax and np.any(has_any):
                assert min_arr is not None and max_arr is not None
                min_sub = np.nanmin(flat[has_any], axis=1).astype(np.float32)
                max_sub = np.nanmax(flat[has_any], axis=1).astype(np.float32)
                min_arr[s:e][has_any] = min_sub
                max_arr[s:e][has_any] = max_sub

        return mean_arr, std_arr, min_arr, max_arr

    b13_m3, b13_s3, b13_min3, b13_max3 = _window_stats(b13_f, 1, 5, need_minmax=True)
    b15_m3, b15_s3, _, _ = _window_stats(b15_f, 1, 5)
    btd_m3, btd_s3, _, _ = _window_stats(btd_f, 1, 5)
    b13_mr3, b13_sr3, _, _ = _window_stats(b13_f, 3, 10)
    btd_mr3, btd_sr3, _, _ = _window_stats(btd_f, 3, 10)

    return {
        "b13_mean_3x3": b13_m3,
        "b13_std_3x3": b13_s3,
        "b13_min_3x3": b13_min3,
        "b13_max_3x3": b13_max3,
        "b15_mean_3x3": b15_m3,
        "b15_std_3x3": b15_s3,
        "btd_15_13_mean_3x3": btd_m3,
        "btd_15_13_std_3x3": btd_s3,
        "b13_mean_rad3": b13_mr3,
        "b13_std_rad3": b13_sr3,
        "btd_15_13_mean_rad3": btd_mr3,
        "btd_15_13_std_rad3": btd_sr3,
    }


def _resolve_pixel_mapping(
    scene: Scene,
    sample_band: str,
    sat_id: str,
    segments: Tuple[int, ...],
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    """Computes or retrieves cached nearest-pixel mapping & tight crop bounds for Thailand."""
    ds = scene[sample_band]
    h, w = ds.shape
    cache_key = (sat_id, segments, h, w, len(grid_lats))
    if cache_key in _PIXEL_INDEX_CACHE:
        return _PIXEL_INDEX_CACHE[cache_key]

    area = ds.attrs["area"]
    lons_sat, lats_sat = area.get_lonlats()
    margin = 0.25
    mask = (
        (lats_sat >= float(grid_lats.min()) - margin)
        & (lats_sat <= float(grid_lats.max()) + margin)
        & (lons_sat >= float(grid_lons.min()) - margin)
        & (lons_sat <= float(grid_lons.max()) + margin)
    )
    rows_valid, cols_valid = np.nonzero(mask)
    r0 = max(0, int(rows_valid.min()) - 4)
    r1 = min(h, int(rows_valid.max()) + 5)
    c0 = max(0, int(cols_valid.min()) - 4)
    c1 = min(w, int(cols_valid.max()) + 5)

    sub_lats = lats_sat[r0:r1, c0:c1]
    sub_lons = lons_sat[r0:r1, c0:c1]
    tree = cKDTree(np.column_stack([sub_lats.ravel(), sub_lons.ravel()]))
    _, flat_idx = tree.query(np.column_stack([grid_lats, grid_lons]), k=1)
    local_rows, local_cols = np.unravel_index(flat_idx, sub_lats.shape)

    _PIXEL_INDEX_CACHE[cache_key] = (
        local_rows.astype(np.int32),
        local_cols.astype(np.int32),
        (r0, r1, c0, c1),
    )
    return _PIXEL_INDEX_CACHE[cache_key]


def fetch_himawari_snapshot(
    cycle_utc: pd.Timestamp,
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    bands: Tuple[str, ...] = CORE_5_IR_BANDS,
    segments: Optional[List[int]] = None,
    bucket_h9: str = "noaa-himawari9",
    bucket_h8: str = "noaa-himawari8",
    region: str = "us-east-1",
) -> Dict[str, np.ndarray]:
    """
    Downloads one complete Himawari-8/9 cycle, calibrates 5 IR bands with Satpy, samples onto
    the 276,317 master grid, and computes vectorized 3x3 + 7x7 spatial textures.
    """
    segs = segments or [3, 4, 5]
    s3 = get_anon_s3(region=region)

    # Resolve which satellite bucket actually holds complete segments for this cycle
    chosen_bucket, chosen_sat = None, None
    for bkt, sat in get_bucket_candidates(cycle_utc, bucket_h9=bucket_h9, bucket_h8=bucket_h8):
        probe = build_band_keys(cycle_utc, "B13", segs, bucket=bkt, sat_id=sat)
        if all(_key_exists(s3, bkt, k) for k in probe):
            chosen_bucket, chosen_sat = bkt, sat
            break
    if chosen_bucket is None or chosen_sat is None:
        raise RuntimeError(f"No Himawari bucket holds segments {segs} for {cycle_utc.isoformat()}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="himawari_"))
    try:
        tasks = [
            (chosen_bucket, k)
            for b in bands
            for k in build_band_keys(cycle_utc, b, segs, bucket=chosen_bucket, sat_id=chosen_sat)
        ]

        t0 = time.perf_counter()
        logger.info(
            "Himawari %s (%s/%s): downloading %d segments (%d bands x %d segs)...",
            cycle_utc.isoformat(), chosen_bucket, chosen_sat, len(tasks), len(bands), len(segs),
        )
        dat_files: List[Path] = []
        failed_dl = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_download_decompress, bucket, key, tmp_dir, region) for bucket, key in tasks]
            for fut in as_completed(futs):
                p = fut.result()
                if p is not None:
                    dat_files.append(p)
                else:
                    failed_dl += 1

        if len(dat_files) != len(tasks):
            raise RuntimeError(
                f"Incomplete Himawari download for {cycle_utc.isoformat()}: "
                f"{len(dat_files)}/{len(tasks)} segments succeeded ({failed_dl} failed)"
            )

        t_dl = time.perf_counter() - t0
        logger.info(
            "Himawari %s: downloaded %d/%d segments in %.1fs; decoding & computing textures...",
            cycle_utc.isoformat(), len(dat_files), len(tasks), t_dl,
        )
        t_dec0 = time.perf_counter()
        out: Dict[str, np.ndarray] = {}
        cropped_bands: Dict[str, np.ndarray] = {}
        with warnings.catch_warnings():
            # Satpy Planck BT calibration evaluates np.log() over low-radiance/space pixels
            # inside Dask tasks before _clean_bt() filters invalid pixels to NaN.
            warnings.filterwarnings(
                "ignore",
                message="invalid value encountered in log",
                category=RuntimeWarning,
            )
            scn = Scene(filenames=[str(p) for p in dat_files], reader="ahi_hsd")
            scn.load(list(bands))

            local_rows, local_cols, (r0, r1, c0, c1) = _resolve_pixel_mapping(
                scn, bands[0], chosen_sat, tuple(segs), grid_lats, grid_lons
            )

            for b in bands:
                crop = _clean_bt(scn[b][r0:r1, c0:c1].values)
                cropped_bands[b] = crop
                out[f"bt_{b.lower()}"] = crop[local_rows, local_cols].astype(np.float32)

        if "B13" in cropped_bands and "B15" in cropped_bands:
            textures = compute_vectorized_textures(
                cropped_bands["B13"], cropped_bands["B15"], local_rows, local_cols
            )
            out.update(textures)

        bt13_ok = float(np.mean(np.isfinite(out["bt_b13"])) * 100.0) if "bt_b13" in out else 0.0
        logger.info(
            "Himawari %s ready: %d cells (%.1f%% valid BT13), decode+texture %.1fs (total %.1fs)",
            cycle_utc.isoformat(), len(grid_lats), bt13_ok, time.perf_counter() - t_dec0, time.perf_counter() - t0,
        )
        return out
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
