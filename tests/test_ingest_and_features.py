"""Tests for ingestion, cross-repo physics parity, directional weather, imputer, and ring buffer."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAT_REPO_ROOT = PROJECT_ROOT.parent / "dust-prediction-satelite"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.imputer import apply_physics_fallback_imputation
from src.features.ring_buffer import LocalRingBuffer
from src.features.sat_physics import apply_solar_correction_to_btd13_07, attach_satellite_physics
from src.features.weather_directional import attach_ecmwf_derived_features, interpolate_ecmwf_to_grid
from src.geo_constants import FULL_ECMWF_COLUMNS, TOPO_SOLAR_COLUMNS
from src.ingest import air4thai, himawari9, openmeteo_ecmwf


def _run_ref_parity_check(payload: dict) -> dict:
    """Runs reference dust-prediction-satelite code in an isolated subprocess to avoid src.* namespace collision."""
    script = (
        "import json, sys, pandas as pd, numpy as np\n"
        "from src.features.feature_matrix_builder import PhysicsFallbackImputer\n"
        "from src.features.spatial_directional import DirectionalWeatherEngine\n"
        "data = json.loads(sys.stdin.read())\n"
        "wx_df = pd.DataFrame(data['wx_df'])\n"
        "dwe = DirectionalWeatherEngine(wx_df, default_exclusion_km=2.0, max_search_radius_km=150.0)\n"
        "p_obs = dict(zip(wx_df['station_code'], wx_df['surface_pressure']))\n"
        "ref_p = dwe.extract_cell_directional_features(data['lat0'], data['lon0'], p_obs, variable='pressure', cell_elevation_m=500.0)\n"
        "ref_df = pd.DataFrame(data['ref_df'])\n"
        "ref_out = PhysicsFallbackImputer().impute_features(ref_df)\n"
        "print(json.dumps({\n"
        "  'ref_p': {k: (None if np.isnan(v) else float(v)) for k, v in ref_p.items()},\n"
        "  'cloud': ref_out['cloud_occluded_flag'].astype(int).tolist(),\n"
        "  'bt_b13': ref_out['bt_b13'].astype(float).tolist(),\n"
        "  'bt_b07': ref_out['bt_b07'].astype(float).tolist(),\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(SAT_REPO_ROOT),
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Ref subprocess failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(proc.stdout)


def test_air4thai_live_history_and_digest_detection():
    payload = {
        "stations": [
            {
                "stationID": "02t",
                "nameTH": "แขวงหิรัญรูจี",
                "nameEN": "Hiranrujee",
                "areaTH": "กทม.",
                "areaEN": "BKK",
                "stationType": "GROUND",
                "lat": "13.73",
                "long": "100.48",
                "AQILast": {
                    "date": "2026-12-14",
                    "time": "22:00",
                    "PM25": {"value": "31.5", "aqi": "54", "color_id": "3"},
                    "PM10": {"value": "-1", "aqi": "-1", "color_id": "0"},
                },
            },
            {
                "stationID": "oob",
                "lat": "1.0",
                "long": "100.0",
                "AQILast": {"date": "2026-12-14", "time": "22:00", "PM25": {"value": "10"}},
            },
        ]
    }
    meta_df, live_df = air4thai.parse_live_air4thai_payload(payload)
    assert len(meta_df) == 1
    assert len(live_df) == 1
    assert live_df.iloc[0]["station_id"] == "02t"
    assert abs(live_df.iloc[0]["pm25"] - 31.5) < 1e-4
    assert np.isnan(live_df.iloc[0]["pm10"])
    assert pd.Timestamp(live_df.iloc[0]["timestamp_utc"]) == pd.Timestamp("2026-12-14 15:00:00+00:00")

    # Verify digest detects repaired middle hours even when total row count is unchanged
    ts0 = int(pd.Timestamp("2026-12-14 10:00:00+00:00").timestamp())
    ts1 = int(pd.Timestamp("2026-12-14 15:00:00+00:00").timestamp())
    df_a = air4thai.history_json_to_dataframe({"stations": {"02t": {"ts": [ts0, ts1], "pm25": [20.0, 31.5], "pm10": [None, None]}}})
    df_b = air4thai.history_json_to_dataframe({"stations": {"02t": {"ts": [ts0, ts1], "pm25": [25.0, 31.5], "pm10": [None, None]}}})
    assert air4thai._df_content_digest(df_a) != air4thai._df_content_digest(df_b)

    # Verify offline-station skipping during incremental repair & live-station repair
    cfg_a4 = {
        "bbox": {"lat_min": 5.5, "lat_max": 20.5, "lon_min": 97.0, "lon_max": 106.0},
        "air4thai": {
            "live_url": "https://air4thai.test/live",
            "history_url": "https://air4thai.test/hist",
            "history_days": 7,
            "repair_lookback_hours": 48,
            "history_concurrency": 1,
            "request_delay_sec": 0.0,
        },
    }
    now_ref = pd.Timestamp("2026-12-14 15:00:00+00:00")
    two_station_live = {
        "stations": [
            {
                "stationID": "02t",
                "lat": "13.73",
                "long": "100.48",
                "AQILast": {"date": "2026-12-14", "time": "22:00", "PM25": {"value": "25.0"}},
            },
            {
                "stationID": "dead99",
                "lat": "14.0",
                "long": "100.5",
                "AQILast": {"date": "2026-12-14", "time": "22:00", "PM25": {"value": "-1"}, "PM10": {"value": "-1"}},
            },
        ]
    }
    seed_hist = {
        "stations": {
            "02t": {"ts": [int((now_ref - pd.Timedelta(hours=2)).timestamp())], "pm25": [22.0], "pm10": [None]},
        }
    }
    with (
        patch("src.ingest.air4thai._http_get_json", return_value=two_station_live),
        patch("src.ingest.air4thai.fetch_station_history", return_value=pd.DataFrame()) as mock_hist,
    ):
        air4thai.sync_air4thai_7d(cfg_a4, cfg_a4["bbox"], existing_history_payload=seed_hist, now_utc=now_ref)
        assert [c.args[0] for c in mock_hist.call_args_list] == ["02t"]

    # Verify _http_get_json caches TLS verify=False after first SSLError & logs failures cleanly
    ok_resp = MagicMock()
    ok_resp.json.return_value = {"stations": []}
    import requests as req_mod
    try:
        air4thai._SSL_WARNED = False
        air4thai._USE_INSECURE_TLS = False
        with patch(
            "src.ingest.air4thai.requests.get",
            side_effect=[req_mod.exceptions.SSLError("bad ca"), ok_resp, ok_resp],
        ) as mock_get:
            air4thai._http_get_json("https://air4thai.test/live")
            air4thai._http_get_json("https://air4thai.test/hist")
            assert [c.kwargs.get("verify", True) for c in mock_get.call_args_list] == [True, False, False]
    finally:
        air4thai._SSL_WARNED = False
        air4thai._USE_INSECURE_TLS = False

    # Verify _fetch_station_history_with_status surfaces exception strings for summary logging
    with patch("src.ingest.air4thai._http_get_json", side_effect=RuntimeError("timeout")):
        sid, df_err, err_str = air4thai._fetch_station_history_with_status("02t", "https://air4thai.test/hist", "2026-12-14", "2026-12-14")
        assert sid == "02t" and df_err.empty and "timeout" in (err_str or "")


def test_openmeteo_wind_unit_ms_retry_and_stale_fallback(tmp_path: Path):
    bbox = {"lat_min": 5.5, "lat_max": 20.5, "lon_min": 97.0, "lon_max": 106.0}
    lats, lons = openmeteo_ecmwf.generate_full_bbox_grid(bbox, step_deg=0.25)
    assert len(lats) == 61 * 37 == 2257

    # Verify _fetch_openmeteo_batch sends wind_speed_unit="ms" & respects 429 Retry-After
    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "1"})
    resp_200 = MagicMock(status_code=200)
    resp_200.json.return_value = [{"latitude": 13.5, "longitude": 100.5, "hourly": {"time": ["2026-12-14T15:00"], "wind_speed_10m": [5.0]}}]

    with patch("src.ingest.openmeteo_ecmwf.requests.post", side_effect=[resp_429, resp_200]) as mock_post, patch("src.ingest.openmeteo_ecmwf.time.sleep"):
        out = openmeteo_ecmwf._fetch_openmeteo_batch(
            endpoint="https://api.open-meteo.com/v1/forecast",
            lats=np.array([13.5]),
            lons=np.array([100.5]),
            hourly_vars=["wind_speed_10m"],
            model="ecmwf_ifs",
        )
        assert len(out) == 1
        sent_data = mock_post.call_args.kwargs["data"]
        assert sent_data["wind_speed_unit"] == "ms"

    # Verify extract handles wind_u10 / wind_v10 in m/s
    payload = {
        "wind_speed_unit": "ms",
        "fetched_at_utc": "2026-12-14T08:00:00+00:00",
        "times_utc": ["2026-12-14T12:00", "2026-12-14T15:00"],
        "latitudes": [13.5, 14.0, 13.5, 14.0],
        "longitudes": [100.0, 100.0, 100.5, 100.5],
        "variables": {
            "surface_pressure": [[1010.0, 1011.0]] * 4,
            "relative_humidity_2m": [[65.0, 70.0]] * 4,
            "temperature_2m": [[28.0, 26.0]] * 4,
            "dew_point_2m": [[20.0, 19.0]] * 4,
            "wind_speed_10m": [[3.0, 4.0]] * 4,
            "wind_direction_10m": [[90.0, 180.0]] * 4,
            "precipitation": [[0.0, 0.2]] * 4,
            "cloud_cover": [[20.0, 30.0]] * 4,
            "boundary_layer_height": [[800.0, 400.0]] * 4,
        },
    }
    snap = openmeteo_ecmwf.extract_ecmwf_hourly_snapshot(payload, pd.Timestamp("2026-12-14 14:40:00+00:00"))
    assert snap["wind_u10"].shape == (4,)
    assert np.allclose(snap["wind_speed_10m"], 4.0)
    assert np.allclose(snap["wind_u10"], 0.0, atol=1e-4)
    assert np.allclose(snap["wind_v10"], 4.0, atol=1e-4)

    with pytest.raises(RuntimeError, match="lacks hourly coverage"):
        openmeteo_ecmwf.extract_ecmwf_hourly_snapshot(
            payload, pd.Timestamp("2026-12-15 12:00:00+00:00"), max_time_diff_hours=2.0
        )

    # Stale cache fallback when Open-Meteo fails
    from src.config import R2Credentials
    from src.storage.r2 import R2Storage

    r2 = R2Storage(R2Credentials("", "", "", "", ""), local_fallback_dir=tmp_path)
    stale_payload = dict(payload)
    stale_payload["fetched_at_utc"] = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=5)).isoformat()
    stale_payload["times_utc"] = [
        (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=1)).isoformat(),
        (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=2)).isoformat(),
    ]
    r2.put_json("ecmwf.json.gz", stale_payload, compress=True)
    p_cfg = {"bbox": bbox, "openmeteo": {"cache_ttl_hours": 3.0, "step_deg": 0.25, "hourly_variables": ["temperature_2m"], "endpoint": "https://x"}}
    with patch("src.ingest.openmeteo_ecmwf.fetch_ecmwf_full_bbox", side_effect=RuntimeError("429")):
        fallback, refreshed = openmeteo_ecmwf.load_or_refresh_ecmwf(
            p_cfg, r2, "ecmwf.json.gz", "public", pd.Timestamp.now(tz="UTC")
        )
        assert not refreshed
        assert fallback["wind_speed_unit"] == "ms"


def test_himawari_incomplete_segments_fail_fast(tmp_path: Path):
    with (
        patch("src.ingest.himawari9._key_exists", return_value=True),
        patch("src.ingest.himawari9._download_decompress", side_effect=[tmp_path / "f1.DAT", None, tmp_path / "f3.DAT"] + [tmp_path / "f.DAT"] * 12),
        pytest.raises(RuntimeError, match="Incomplete Himawari download"),
    ):
        himawari9.fetch_himawari_snapshot(
            pd.Timestamp("2026-12-14 12:00:00+00:00"),
            np.array([13.75]),
            np.array([100.5]),
        )

    # Verify prefer_hourly selects exact HH:00 UTC scan even when runner starts late (e.g. :28 past the hour)
    late_now = pd.Timestamp("2026-12-14 08:28:00+00:00")
    with patch("src.ingest.himawari9._key_exists", return_value=True):
        picked_hourly = himawari9.find_latest_available_cycle(
            now_utc=late_now, min_delay_minutes=15, prefer_hourly=True
        )
        assert picked_hourly == pd.Timestamp("2026-12-14 08:00:00+00:00")

    # Falls back to 08:10 if 08:00 scan is incomplete on S3
    def _missing_0800(s3_client, bucket, key):
        return "/0800/" not in key

    with patch("src.ingest.himawari9._key_exists", side_effect=_missing_0800):
        picked_fallback = himawari9.find_latest_available_cycle(
            now_utc=late_now, min_delay_minutes=15, prefer_hourly=True
        )
        assert picked_fallback == pd.Timestamp("2026-12-14 08:10:00+00:00")


def test_cross_repo_physics_and_ring_buffer_parity(tmp_path: Path):
    """Verifies exact parity against dust-prediction-satelite PhysicsFallbackImputer & DirectionalWeatherEngine."""
    # 1. Verify pressure_grad_mag stays strictly clipped in [0, 5] even under extreme mountain terrain diffs
    import pyproj
    n = 4
    lats = np.array([18.5, 18.6, 18.7, 18.8])
    lons = np.array([98.5, 98.6, 98.7, 98.8])
    ux, uy = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32647", always_xy=True).transform(lons, lats)
    master_df = pd.DataFrame({
        "grid_id": [f"G_{i}" for i in range(n)],
        "centroid_lat": lats,
        "centroid_lon": lons,
        "utm_x": ux,
        "utm_y": uy,
        "elevation_m": np.full(n, 500.0, dtype=np.float32),
        "tpi_index": np.zeros(n, dtype=np.float32),
        "slope_deg": np.zeros(n, dtype=np.float32),
        "aspect_sin": np.zeros(n, dtype=np.float32),
        "aspect_cos": np.ones(n, dtype=np.float32),
        "elevation_std": np.ones(n, dtype=np.float32),
        "relief_m": np.ones(n, dtype=np.float32),
        "dist_coast_km": np.full(n, 300.0, dtype=np.float32),
    })
    # Deliberate huge 90 hPa pressure difference across ~30 km (terrain mountain slope)
    wx_df = pd.DataFrame({
        "station_code": ["W0", "W1", "W2", "W3"],
        "latitude": [18.3, 19.0, 18.65, 18.65],
        "longitude": [98.65, 98.65, 98.2, 99.1],
        "surface_pressure": [1010.0, 920.0, 990.0, 950.0],
        "relative_humidity_2m": [60.0, 75.0, 65.0, 70.0],
        "temp_2m_c": [25.0, 18.0, 22.0, 20.0],
        "dewpoint_2m_c": [15.0, 12.0, 14.0, 13.0],
        "wind_speed_10m": [2.0, 3.0, 2.5, 2.2],
        "wind_u10": [-1.0, -1.5, -1.0, -1.2],
        "wind_v10": [1.5, 2.0, 1.8, 1.6],
        "precip_mm": [0.0, 0.0, 0.0, 0.0],
        "cloud_cover_pct": [10.0, 20.0, 15.0, 15.0],
        "blh_m": [800.0, 700.0, 750.0, 720.0],
    })
    wx_feats = interpolate_ecmwf_to_grid(master_df, wx_df)
    assert np.all((wx_feats["pressure_grad_mag"] >= 0.0) & (wx_feats["pressure_grad_mag"] <= 5.0))

    # 2. Verify cloud threshold (220K), 290K non-cloud fill, bonus NaN preservation, and solar order
    sat_raw = {
        "bt_b07": np.array([292.0, 290.0, np.nan, 288.0], dtype=np.float32),
        "bt_b10": np.array([260.0, 260.0, 260.0, 260.0], dtype=np.float32),
        "bt_b11": np.array([287.0, 287.0, 287.0, 287.0], dtype=np.float32),
        "bt_b13": np.array([np.nan, 240.0, 291.0, 215.0], dtype=np.float32),  # cell 0: NaN cloud, cell 1: 240K clear, cell 2: B07 NaN clear, cell 3: <220K cloud
        "bt_b15": np.array([289.0, 239.0, 290.0, 214.0], dtype=np.float32),
        **{k: np.full(n, 289.0 if "std" not in k else 0.5, dtype=np.float32) for k in [
            "b13_mean_3x3", "b13_std_3x3", "b13_min_3x3", "b13_max_3x3",
            "b15_mean_3x3", "b15_std_3x3", "btd_15_13_mean_3x3", "btd_15_13_std_3x3",
            "b13_mean_rad3", "b13_std_rad3", "btd_15_13_mean_rad3", "btd_15_13_std_rad3",
        ]},
    }
    wx_feats["blh_m"][1] = np.nan  # Bonus NaN should stay NaN and NOT set imputed_flag=1

    ts = pd.Timestamp("2026-12-14 06:00:00+00:00")
    past_valid = {
        "bt_b13": np.array([np.nan, 239.0, 290.0, 214.0], dtype=np.float32),
        "btd_15_13": np.array([np.nan, -1.0, -1.0, -1.0], dtype=np.float32),
    }
    sat_phys = attach_satellite_physics(sat_raw, n_cells=n, past_raw_arrays=past_valid, dt_hours=3.0)
    static_map = {c: master_df[c].to_numpy(dtype=np.float32) for c in TOPO_SOLAR_COLUMNS}
    imputed = apply_physics_fallback_imputation({**sat_phys, **wx_feats}, static_map)
    imputed = apply_solar_correction_to_btd13_07(imputed, ts, lats, lons)
    imputed = attach_ecmwf_derived_features(imputed)

    # Compare cloud_occluded_flag and BT fills against reference PhysicsFallbackImputer
    assert imputed["cloud_occluded_flag"].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert np.isclose(imputed["bt_b13"][0], 210.0)  # cloud fill
    assert np.isclose(imputed["bt_b07"][2], 290.0)  # non-cloud missing BT -> 290K
    assert imputed["imputed_flag"][1] == 0.0        # bonus NaN did NOT flip imputed_flag
    assert np.isnan(imputed["blh_m"][1])            # bonus NaN preserved for FoldFeatureScaler
    assert imputed["btd_13_07"][2] > (291.0 - 290.0)  # solar correction applied AFTER 290K fill

    # Reference cross-repo check via isolated subprocess (runs when sibling repo is present)
    if SAT_REPO_ROOT.exists():
        ref_df_dict = {
            **{k: [None if np.isnan(x) else float(x) for x in v] for k, v in sat_raw.items()},
            **{k: [None if np.isnan(x) else float(x) for x in v] for k, v in wx_feats.items()},
            **{k: [float(x) for x in v] for k, v in static_map.items()},
            "delta_bt13_rate_per_hour": [0.0] * n,
            "delta_btd15_13_rate_per_hour": [0.0] * n,
        }
        ref_res = _run_ref_parity_check({
            "wx_df": wx_df.to_dict(orient="list"),
            "lat0": float(lats[0]),
            "lon0": float(lons[0]),
            "ref_df": ref_df_dict,
        })
        assert np.isclose(wx_feats["pressure_grad_mag"][0], ref_res["ref_p"]["pressure_grad_mag"], atol=1e-3)
        assert np.isclose(wx_feats["p_north"][0], ref_res["ref_p"]["p_north"], atol=1e-2)
        assert np.isclose(wx_feats["pressure_mean_surround"][0], ref_res["ref_p"]["pressure_mean_surround"], atol=1e-2)
        assert imputed["cloud_occluded_flag"].astype(int).tolist() == ref_res["cloud"]
        assert np.allclose(imputed["bt_b13"], ref_res["bt_b13"])
        assert np.allclose(imputed["bt_b07"], ref_res["bt_b07"])

    # 3. Verify RingBuffer preserves raw NaN for BT13 (no 210K delta pollution!) & prunes > 3h
    from src.geo_constants import HOTSPOT_V4_COLUMNS, SAT_BTD_ANOM_COLUMNS
    for hc in HOTSPOT_V4_COLUMNS + SAT_BTD_ANOM_COLUMNS:
        imputed[hc] = np.zeros(n, dtype=np.float32)
    dyn_cols = [c for c in FULL_ECMWF_COLUMNS if c not in set(TOPO_SOLAR_COLUMNS)]
    rb = LocalRingBuffer(tmp_path / "rb", max_age_hours=54.0)
    rb.save_snapshot(
        ts - pd.Timedelta(hours=3),
        imputed,
        dyn_cols,
        raw_bt_b13=sat_phys["_raw_bt_b13"],
        raw_btd_15_13=sat_phys["_raw_btd_15_13"],
    )
    past_snap, dt_h = rb.find_past_snapshot_for_delta(ts, target_hours_ago=3.0)
    assert abs(dt_h - 3.0) < 1e-4
    # Cell 0 had raw NaN BT13 -> must return NaN here (NOT 210K!)
    assert np.isnan(past_snap["bt_b13"][0])
    next_phys = attach_satellite_physics(sat_raw, n_cells=n, past_raw_arrays=past_snap, dt_hours=dt_h)
    assert next_phys["temporal_delta_valid"][0] == 0.0
    assert next_phys["temporal_delta_valid"][1] == 1.0

    # Quantized roundtrip accuracy + 3h prune check
    rb.save_snapshot(ts, imputed, dyn_cols, raw_bt_b13=sat_phys["_raw_bt_b13"], raw_btd_15_13=sat_phys["_raw_btd_15_13"])
    seq_dyn, seq_mask, _ = rb.assemble_causal_sequence(ts, imputed, dyn_cols, seq_len=17, cadence_hours=3.0)
    assert seq_dyn.shape == (n, 17, len(dyn_cols))
    assert np.all(seq_mask[:, -2:] == 1.0)
    p_idx = dyn_cols.index("pressure_mean_surround")
    assert np.allclose(seq_dyn[:, -1, p_idx], seq_dyn[:, -2, p_idx], atol=0.01)


def test_vectorized_textures_corner_and_center():
    rng = np.random.default_rng(7)
    b13 = rng.uniform(280.0, 300.0, size=(12, 12)).astype(np.float32)
    b15 = b13 + rng.uniform(-1.5, 1.5, size=(12, 12)).astype(np.float32)
    b13[3, 4] = np.nan
    rows = np.array([0, 6], dtype=np.int32)
    cols = np.array([0, 6], dtype=np.int32)
    tex = himawari9.compute_vectorized_textures(b13, b15, rows, cols)
    p3 = b13[5:8, 5:8]
    assert np.isclose(tex["b13_mean_3x3"][1], np.nanmean(p3), atol=1e-4)
    assert np.isclose(tex["b13_std_3x3"][1], np.nanstd(p3), atol=1e-4)
    assert np.isnan(tex["b13_std_3x3"][0])


def test_firms_causal_features_and_ring_buffer_backward_compat(tmp_path: Path):
    import pyproj
    from src.features.pipeline import DYN_FEATURE_COLUMNS
    from src.geo_constants import HOTSPOT_V4_COLUMNS
    from src.ingest import firms

    cycle_utc = pd.Timestamp("2026-12-16 06:00:00+00:00")
    cycle_sec = int(cycle_utc.timestamp())

    # Cell 0 at (18.80, 99.00) with wind blowing from west -> east (u=+3.0, v=0.0)
    # Upwind hotspot 10 km west (~98.90 lon) 2h ago, downwind hotspot 10 km east, and 1 FUTURE hotspot (+2h)
    cell_lats = np.array([18.80, 13.75], dtype=np.float64)
    cell_lons = np.array([99.00, 100.50], dtype=np.float64)
    u10 = np.array([3.0, 0.0], dtype=np.float32)
    v10 = np.array([0.0, 0.0], dtype=np.float32)
    blh = np.array([600.0, 300.0], dtype=np.float32)
    elev = np.array([300.0, 10.0], dtype=np.float32)

    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32647", always_xy=True)
    c_ux, c_uy = to_utm.transform(cell_lons, cell_lats)

    # Place upwind fire 10 km west of cell 0, future fire 1 km away (must be ignored!)
    f_x = np.array([c_ux[0] / 1000.0 - 10.0, c_ux[0] / 1000.0 + 10.0, c_ux[0] / 1000.0 - 1.0], dtype=np.float32)
    f_y = np.array([c_uy[0] / 1000.0, c_uy[0] / 1000.0, c_uy[0] / 1000.0], dtype=np.float32)
    f_lon, f_lat = pyproj.Transformer.from_crs("EPSG:32647", "EPSG:4326", always_xy=True).transform(
        f_x * 1000.0, f_y * 1000.0
    )
    hotspots_df = pd.DataFrame({
        "lat": f_lat,
        "lon": f_lon,
        "frp": np.array([25.0, 25.0, 9999.0], dtype=np.float32),
        "acq_ts_sec": np.array([cycle_sec - 7200, cycle_sec - 7200, cycle_sec + 7200], dtype=np.int64),
        "ux_km": f_x,
        "uy_km": f_y,
    })

    # 1. v4_3feat schema mode (strictly causal: future fire excluded -> count == 2, not 3!)
    f3 = firms.compute_causal_hotspot_features(
        cell_lats, cell_lons, u10, v10, cycle_utc, hotspots_df, schema_mode="v4_3feat"
    )
    f3_chunk1 = firms.compute_causal_hotspot_features(
        cell_lats, cell_lons, u10, v10, cycle_utc, hotspots_df, schema_mode="v4_3feat", fire_chunk_size=1
    )
    for k in HOTSPOT_V4_COLUMNS:
        assert np.allclose(f3[k], f3_chunk1[k], atol=1e-6)
    assert set(f3) == set(HOTSPOT_V4_COLUMNS)
    assert f3["hotspot_count_100km_24h"][0] == 2.0
    assert np.isclose(f3["hotspot_log_frp_100km_24h"][0], np.log1p(50.0), atol=1e-4)
    assert f3["hotspot_upwind_frp_200km_48h"][0] > 0.0
    assert f3["hotspot_count_100km_24h"][1] == 0.0

    # Pure upwind vs pure downwind check
    only_downwind = hotspots_df.iloc[[1]].reset_index(drop=True)
    f3_dw = firms.compute_causal_hotspot_features(
        cell_lats, cell_lons, u10, v10, cycle_utc, only_downwind, schema_mode="v4_3feat"
    )
    assert f3_dw["hotspot_upwind_frp_200km_48h"][0] == 0.0

    # 2. v41_gaussian_1feat schema mode
    f1 = firms.compute_causal_hotspot_features(
        cell_lats, cell_lons, u10, v10, cycle_utc, hotspots_df,
        schema_mode="v41_gaussian_1feat", blh_m=blh, elevation_m=elev,
    )
    assert list(f1.keys()) == ["hotspot_upwind_frp_200km_48h"]
    assert f1["hotspot_upwind_frp_200km_48h"][0] > 0.0
    assert f1["hotspot_upwind_frp_200km_48h"][1] == 0.0

    # 3. Empty FIRMS + API outage graceful fallback to 0.0
    f_empty = firms.compute_causal_hotspot_features(
        cell_lats, cell_lons, u10, v10, cycle_utc, firms.empty_firms_dataframe(), schema_mode="v4_3feat"
    )
    assert all(np.all(v == 0.0) for v in f_empty.values())

    p_cfg_firms = {"firms": {"cache_ttl_hours": 3.0, "sources": ["VIIRS_NOAA20_NRT"], "timeout_sec": 2}}
    with patch("src.ingest.firms.requests.get", side_effect=RuntimeError("network down")):
        df_fail = firms.load_or_refresh_firms(p_cfg_firms, local_cache_path=tmp_path / "firms.parquet", now_utc=cycle_utc)
        assert df_fail.empty and list(df_fail.columns) == list(firms.FIRMS_TABLE_COLUMNS)

    # 4. Ring buffer backward compatibility with legacy v3 47-col snapshots (missing 3 FIRMS + 2 BTD anom cols)
    from src.geo_constants import SAT_BTD_ANOM_COLUMNS
    legacy_cols = [c for c in DYN_FEATURE_COLUMNS if c not in set(HOTSPOT_V4_COLUMNS + SAT_BTD_ANOM_COLUMNS)]
    assert len(DYN_FEATURE_COLUMNS) == 52 and len(legacy_cols) == 47
    rb = LocalRingBuffer(tmp_path / "rb_legacy", max_age_hours=54.0)
    legacy_feats = {c: np.full(2, 1.5, dtype=np.float32) for c in legacy_cols}
    legacy_feats["_raw_bt_b13"] = np.full(2, 290.0, dtype=np.float32)
    legacy_feats["_raw_btd_15_13"] = np.full(2, -1.0, dtype=np.float32)
    legacy_path = rb.save_snapshot(cycle_utc - pd.Timedelta(hours=3), legacy_feats, legacy_cols)
    assert rb.snapshot_has_columns(legacy_path, DYN_FEATURE_COLUMNS) is False
    assert rb.snapshot_has_columns(legacy_path, legacy_cols) is True

    loaded_legacy = rb.load_snapshot_dict(legacy_path, DYN_FEATURE_COLUMNS)
    for hc in HOTSPOT_V4_COLUMNS + SAT_BTD_ANOM_COLUMNS:
        assert np.all(loaded_legacy[hc] == 0.0) and loaded_legacy[hc].dtype == np.float32

    cur_feats = {c: np.full(2, 2.0, dtype=np.float32) for c in DYN_FEATURE_COLUMNS}
    seq_dyn, seq_mask, _ = rb.assemble_causal_sequence(cycle_utc, cur_feats, DYN_FEATURE_COLUMNS, seq_len=17, cadence_hours=3.0)
    assert seq_dyn.shape == (2, 17, 52)
    assert seq_mask[:, -2].tolist() == [1.0, 1.0]
    for hc in HOTSPOT_V4_COLUMNS + SAT_BTD_ANOM_COLUMNS:
        idx_h = DYN_FEATURE_COLUMNS.index(hc)
        assert np.all(seq_dyn[:, -2, idx_h] == 0.0)
        assert np.all(np.isfinite(seq_dyn[:, -2, idx_h]))


def test_firms_v6_physics_parity_and_clear_sky_btd_store(tmp_path: Path):
    """Verifies v6_physics_1feat (ridge barrier, nocturnal far-field decoupling, 100m wind, rain washout)
    plus exact numerical parity against dust-prediction-satelite and ClearSkyBTDBaselineStore."""
    import pyproj
    from src.features.clear_sky_btd import ClearSkyBTDBaselineStore
    from src.ingest import firms

    cycle_utc = pd.Timestamp("2026-03-16 09:00:00+00:00")
    cycle_sec = int(cycle_utc.timestamp())

    # Station at (18.80, 99.00); fire 140 km West (~97.67E) 19h ago (matches 2 m/s travel time)
    cell_lats = np.array([18.80], dtype=np.float64)
    cell_lons = np.array([99.00], dtype=np.float64)
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32647", always_xy=True)
    c_ux, c_uy = to_utm.transform(cell_lons, cell_lats)
    f_ux, f_uy = to_utm.transform(np.array([97.67]), np.array([18.80]))

    hotspots_df = pd.DataFrame({
        "lat": [18.80],
        "lon": [97.67],
        "frp": np.array([80.0], dtype=np.float32),
        "acq_ts_sec": np.array([cycle_sec - 19 * 3600], dtype=np.int64),
        "ux_km": np.array([f_ux[0] / 1000.0], dtype=np.float32),
        "uy_km": np.array([f_uy[0] / 1000.0], dtype=np.float32),
        "elevation_m": np.array([300.0], dtype=np.float32),
    })

    # Flat vs 1500m mountain ridge barrier
    flat_r = np.full((100, 200), 300.0, dtype=np.float32)
    ridge_r = flat_r.copy()
    ridge_r[:, 70:110] = 1800.0
    dem_flat = firms.RegionalDEMRaster(flat_r, 18.0, 19.0, 97.0, 99.5, 0.0125)
    dem_ridge = firms.RegionalDEMRaster(ridge_r, 18.0, 19.0, 97.0, 99.5, 0.0125)

    common = dict(
        grid_lats=cell_lats,
        grid_lons=cell_lons,
        wind_u10=np.array([-2.0], dtype=np.float32),   # surface valley wind opposite
        wind_v10=np.array([0.0], dtype=np.float32),
        wind_u100=np.array([2.0], dtype=np.float32),   # 100m transport wind aligned!
        wind_v100=np.array([0.0], dtype=np.float32),
        cycle_utc=cycle_utc,
        hotspots_df=hotspots_df,
        schema_mode="v6_physics_1feat",
        elevation_m=np.array([300.0], dtype=np.float32),
    )

    s_day_flat = firms.compute_causal_hotspot_features(**common, blh_m=np.array([600.0]), regional_dem=dem_flat)["hotspot_upwind_frp_200km_48h"][0]
    s_night_flat = firms.compute_causal_hotspot_features(**common, blh_m=np.array([50.0]), regional_dem=dem_flat)["hotspot_upwind_frp_200km_48h"][0]
    s_day_ridge = firms.compute_causal_hotspot_features(**common, blh_m=np.array([600.0]), regional_dem=dem_ridge)["hotspot_upwind_frp_200km_48h"][0]
    s_day_rain = firms.compute_causal_hotspot_features(**common, blh_m=np.array([600.0]), precip_mm=np.array([4.0]), regional_dem=dem_flat)["hotspot_upwind_frp_200km_48h"][0]

    assert s_day_flat > 0.05
    assert s_day_flat > s_night_flat * 2.0     # Fix 1: nocturnal decoupling for far fires
    assert s_day_flat > s_day_ridge * 3.0      # Fix 2: DEM ridge barrier blocks smoke
    assert s_day_flat > s_day_rain * 2.0       # Fix 3: rain washout attenuates smoke

    # Exact parity against dust-prediction-satelite in isolated subprocess (avoids `src` package collision)
    if SAT_REPO_ROOT.exists():
        import json as _json
        import subprocess as _sp
        import sys as _sys

        code = (
            "import json, sys, numpy as np, pandas as pd; "
            f"sys.path.insert(0, {str(SAT_REPO_ROOT)!r}); "
            "from scripts.enrich_matrix_dem_and_hotspots import RegionalDEMRaster, compute_causal_hotspot_features; "
            "r = np.full((100, 200), 300.0, dtype=np.float32); r[:, 70:110] = 1800.0; "
            "dem = RegionalDEMRaster(r, 18.0, 19.0, 97.0, 99.5, 0.0125); "
            f"hs = pd.DataFrame({hotspots_df.to_dict(orient='list')!r}); "
            f"df = pd.DataFrame([{{'timestamp': pd.Timestamp({cycle_utc.isoformat()!r}), 'lat': 18.80, 'lon': 99.00, "
            "'wind_u10': -2.0, 'wind_v10': 0.0, 'wind_u100': 2.0, 'wind_v100': 0.0, "
            "'blh_m': 600.0, 'elevation_m': 300.0, 'precip_mm': 0.0}]); "
            "val = float(compute_causal_hotspot_features(df, hs, regional_dem=dem).loc[0, 'hotspot_upwind_frp_200km_48h']); "
            "print(json.dumps({'val': val}))"
        )
        proc = _sp.run([_sys.executable, "-c", code], capture_output=True, text=True, check=True)
        sat_val = float(_json.loads(proc.stdout.strip().splitlines()[-1])["val"])
        assert np.isclose(s_day_ridge, sat_val, atol=1e-5)

    # ClearSkyBTDBaselineStore strict causality, persistence & Day/Night separation
    store_p = tmp_path / "clear_sky_btd_14d.npz"
    store = ClearSkyBTDBaselineStore(store_p, n_cells=2, window_days=14)
    t_base = pd.Timestamp("2026-03-01 06:00:00+00:00")  # 13:00 ICT (Day)

    # Day 0: no history -> anomaly == 0.0
    a0 = store.compute_anomaly(t_base, np.array([-1.0, -2.0]), np.array([1.0, 2.0]), np.array([0.0, 0.0]))
    assert np.all(a0["btd_15_13_anom_14d"] == 0.0)
    store.update(t_base, np.array([295.0, 210.0]), np.array([-1.0, -9.0]), np.array([1.0, 9.0]), np.array([0.0, 1.0]), np.array([10.0, 90.0]))

    # Reload from disk on Day 1 (Daytime): cell 0 has baseline -1.0, cell 1 was cloudy (no baseline -> 0.0)
    store2 = ClearSkyBTDBaselineStore(store_p, n_cells=2, window_days=14)
    a1 = store2.compute_anomaly(t_base + pd.Timedelta(days=1), np.array([-4.0, -4.0]), np.array([4.0, 4.0]), np.array([0.0, 0.0]))
    assert np.isclose(a1["btd_15_13_anom_14d"][0], -3.0, atol=1e-2)
    assert np.isclose(a1["btd_13_11_anom_14d"][0], +3.0, atol=1e-2)
    assert a1["btd_15_13_anom_14d"][1] == 0.0

    # Nighttime on Day 1: must NOT use daytime baseline!
    a_night = store2.compute_anomaly(t_base + pd.Timedelta(days=1, hours=12), np.array([-4.0, -4.0]), np.array([4.0, 4.0]), np.array([0.0, 0.0]))
    assert np.all(a_night["btd_15_13_anom_14d"] == 0.0)
