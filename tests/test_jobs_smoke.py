"""End-to-end dry-run smoke tests for src.jobs.run_all, R2Storage, and preserved predictions."""

from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import onnx
import pandas as pd
from botocore.exceptions import ClientError
from onnx import TensorProto, helper

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import R2Credentials
from src.geo_constants import FULL_ECMWF_COLUMNS, TOPO_SOLAR_COLUMNS
from src.ingest.firms import empty_firms_dataframe
from src.jobs import bootstrap, run_all
from src.storage.r2 import R2Storage

DYN_COLS = [c for c in FULL_ECMWF_COLUMNS if c not in set(TOPO_SOLAR_COLUMNS)]
STAT_COLS = list(TOPO_SOLAR_COLUMNS)


def _create_smoke_onnx_bundle(exp_dir: Path, seq_len: int = 17) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    x_dyn = helper.make_tensor_value_info("x_dyn", TensorProto.FLOAT, [None, seq_len, len(DYN_COLS)])
    x_stat = helper.make_tensor_value_info("x_stat", TensorProto.FLOAT, [None, len(STAT_COLS)])
    obs_mask = helper.make_tensor_value_info("obs_mask", TensorProto.FLOAT, [None, seq_len])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, 3])

    q_scale = helper.make_tensor("q_scale", TensorProto.FLOAT, [1, 3], [0.7, 1.0, 1.4])
    q_off = helper.make_tensor("q_off", TensorProto.FLOAT, [1, 3], [5.0, 15.0, 30.0])
    axes_1 = helper.make_tensor("axes_1", TensorProto.INT64, [1], [1])
    nodes = [
        helper.make_node("ReduceMean", inputs=["x_dyn"], outputs=["dm"], axes=[1, 2], keepdims=0),
        helper.make_node("ReduceMean", inputs=["x_stat"], outputs=["sm"], axes=[1], keepdims=0),
        helper.make_node("ReduceMean", inputs=["obs_mask"], outputs=["mm"], axes=[1], keepdims=0),
        helper.make_node("Add", inputs=["dm", "sm"], outputs=["a1"]),
        helper.make_node("Add", inputs=["a1", "mm"], outputs=["a2"]),
        helper.make_node("Abs", inputs=["a2"], outputs=["pos"]),
        helper.make_node("Unsqueeze", inputs=["pos", "axes_1"], outputs=["pos2"]),
        helper.make_node("Mul", inputs=["pos2", "q_scale"], outputs=["sc"]),
        helper.make_node("Add", inputs=["sc", "q_off"], outputs=["output"]),
    ]
    graph = helper.make_graph(
        nodes, "SmokeDustNet", [x_dyn, x_stat, obs_mask], [output], initializer=[q_scale, q_off, axes_1]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(exp_dir / "fold_0.onnx"))

    scalers = {
        "dyn_scaler": {
            "columns": DYN_COLS,
            "binary_mask": [c in ("temporal_delta_valid", "imputed_flag", "cloud_occluded_flag") for c in DYN_COLS],
            "center": [0.0] * len(DYN_COLS),
            "scale": [1.0] * len(DYN_COLS),
            "clip_value": 10.0,
        },
        "stat_scaler": {
            "columns": STAT_COLS,
            "binary_mask": [False] * len(STAT_COLS),
            "center": [0.0] * len(STAT_COLS),
            "scale": [10.0] * len(STAT_COLS),
            "clip_value": 10.0,
        },
    }
    manifest = {
        "input_mode": "sequence",
        "loss_name": "pinball",
        "quantiles": [0.10, 0.50, 0.90],
        "seq_len": seq_len,
        "cadence_hours": 3.0,
        "feature_set": "full_ecmwf",
        "resolution": "2km",
        "roles": {"dynamic_cols": DYN_COLS, "static_cols": STAT_COLS},
        "folds": [{"fold": 0, "onnx_file": "fold_0.onnx", "output_name": "output", "scalers": scalers}],
    }
    (exp_dir / "onnx_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_dotenv_example_and_loader(tmp_path: Path, monkeypatch):
    from src.config import load_dotenv_file

    example_path = PROJECT_ROOT / ".env.example"
    assert example_path.exists()
    text = example_path.read_text(encoding="utf-8")
    for required in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"):
        assert required in text

    env_file = tmp_path / ".env"
    env_file.write_text('R2_BUCKET="my-test-bucket"\n# comment\nR2_ACCOUNT_ID=acc123\n', encoding="utf-8")
    monkeypatch.delenv("R2_BUCKET", raising=False)
    monkeypatch.delenv("R2_ACCOUNT_ID", raising=False)
    load_dotenv_file(env_file)
    assert os.environ["R2_BUCKET"] == "my-test-bucket"
    assert os.environ["R2_ACCOUNT_ID"] == "acc123"


def test_r2_storage_live_boto3_client(tmp_path: Path):
    mock_client = MagicMock()
    mock_client.head_object.side_effect = [
        {"ContentLength": 10},
        ClientError({"Error": {"Code": "404"}}, "HeadObject"),
    ]
    mock_client.get_object.side_effect = ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
    paginator = MagicMock()
    paginator.paginate.return_value = [{"Contents": [{"Key": "internal/models/onnx/a.onnx", "Size": 12}]}]
    mock_client.get_paginator.return_value = paginator

    with patch("src.storage.r2.boto3.client", return_value=mock_client):
        r2 = R2Storage(R2Credentials("acc", "key", "sec", "bkt", "https://r2.test"))
        assert r2.exists("k1") is True
        assert r2.exists("k2") is False
        assert r2.get_bytes("missing") is None
        r2.put_json("v1/test.json.gz", {"ok": True}, compress=True)
        assert mock_client.put_object.called
        r2.sync_prefix_down("internal/models/onnx", tmp_path / "dl")
        assert mock_client.download_file.called


def _build_smoke_assets_and_fakes(tmp_path: Path, times_utc: list[pd.Timestamp]):
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir(exist_ok=True)
    n = 20
    h, w = 5, 4
    grid_row = np.arange(n, dtype=np.int32) // w
    grid_col = np.arange(n, dtype=np.int32) % w
    master_df = pd.DataFrame({
        "grid_id": [f"GRID_{i:06d}" for i in range(n)],
        "centroid_lat": np.linspace(13.6, 14.0, n),
        "centroid_lon": np.linspace(100.2, 100.6, n),
        "utm_x": 620000.0 + grid_col * 2000.0,
        "utm_y": 1550000.0 - grid_row * 2000.0,
        "grid_row": grid_row,
        "grid_col": grid_col,
        "region": ["central"] * n,
        "region_id": np.full(n, 3, dtype=np.uint16),
        "elevation_m": np.full(n, 10.0, dtype=np.float32),
        "tpi_index": np.zeros(n, dtype=np.float32),
        "slope_deg": np.zeros(n, dtype=np.float32),
        "aspect_sin": np.zeros(n, dtype=np.float32),
        "aspect_cos": np.ones(n, dtype=np.float32),
        "elevation_std": np.ones(n, dtype=np.float32),
        "relief_m": np.ones(n, dtype=np.float32),
        "dist_coast_km": np.full(n, 30.0, dtype=np.float32),
    })
    master_df.to_parquet(assets_dir / "thailand_2km_master_grid.parquet", index=False)
    grid_spec = {"width": w, "height": h, "dx": 2000.0, "dy": -2000.0, "origin_x": 620000.0, "origin_y_top": 1550000.0, "n_valid_cells": n}
    (assets_dir / "grid_spec.json").write_text(json.dumps(grid_spec), encoding="utf-8")
    (assets_dir / "admin_grid_map.bin.gz").write_bytes(b"gzstub")
    (assets_dir / "topo_grid_pack.bin.gz").write_bytes(b"topogzstub")

    ts_cycle = times_utc[-1]
    import pyproj
    st_lon, st_lat = pyproj.Transformer.from_crs("EPSG:32647", "EPSG:4326", always_xy=True).transform(622000.0, 1548000.0)
    fake_meta = pd.DataFrame([{"station_id": "02t", "lat": float(st_lat), "lon": float(st_lon), "region": "central"}])
    fake_live = pd.DataFrame([{"station_id": "02t", "timestamp_utc": ts_cycle, "pm25": 28.0, "pm10": 45.0, "aqi_pm25": 45.0, "color_id": "3"}])
    fake_hist = fake_live[["station_id", "timestamp_utc", "pm25", "pm10"]].copy()
    nt = len(times_utc)
    fake_ecmwf = {
        "wind_speed_unit": "ms",
        "fetched_at_utc": ts_cycle.isoformat(),
        "times_utc": [t.isoformat() for t in times_utc],
        "latitudes": [13.5, 14.1, 13.8, 13.8],
        "longitudes": [100.4, 100.4, 100.0, 100.8],
        "variables": {
            var: [[val] * nt for _ in range(4)]
            for var, val in [
                ("surface_pressure", 1012.0), ("relative_humidity_2m", 65.0),
                ("temperature_2m", 27.0), ("dew_point_2m", 21.0),
                ("wind_speed_10m", 2.0), ("wind_direction_10m", 90.0),
                ("precipitation", 0.0), ("cloud_cover", 20.0),
                ("boundary_layer_height", 500.0),
            ]
        },
    }
    bt_b11 = np.full(n, 286.0, dtype=np.float32)
    bt_b13 = np.full(n, 289.0, dtype=np.float32)
    bt_b13[-1] = 205.0  # simulate 1 deep-cloud cell (cloud_occluded_flag=1, negative btd_13_11)
    bt_b11[-1] = 212.0
    fake_sat = {
        "bt_b07": np.full(n, 290.0, dtype=np.float32), "bt_b10": np.full(n, 260.0, dtype=np.float32),
        "bt_b11": bt_b11, "bt_b13": bt_b13,
        "bt_b15": np.full(n, 288.0, dtype=np.float32),
        **{k: np.full(n, 289.0 if "std" not in k else 0.4, dtype=np.float32) for k in [
            "b13_mean_3x3", "b13_std_3x3", "b13_min_3x3", "b13_max_3x3",
            "b15_mean_3x3", "b15_std_3x3", "btd_15_13_mean_3x3", "btd_15_13_std_3x3",
            "b13_mean_rad3", "b13_std_rad3", "btd_15_13_mean_rad3", "btd_15_13_std_rad3",
        ]},
    }
    return assets_dir, fake_meta, fake_live, fake_hist, fake_ecmwf, fake_sat


def test_run_pipeline_end_to_end_and_skip_grid_preserves_preds(tmp_path: Path, monkeypatch):
    # Yesterday 15:00 UTC (22:00 ICT night regime) — stays within 7d retention across any test date
    ts_cycle = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=15)
    assets_dir, fake_meta, fake_live, fake_hist, fake_ecmwf, fake_sat = _build_smoke_assets_and_fakes(
        tmp_path, [ts_cycle]
    )

    models_dir = tmp_path / "models" / "onnx" / "dl_v2" / "ir_pinball" / "exp_2km_full_ecmwf_Air4Thai_night_pm25"
    _create_smoke_onnx_bundle(models_dir, seq_len=17)

    monkeypatch.setattr("src.config.load_dotenv_file", lambda *a, **kw: None)
    monkeypatch.setattr(run_all, "ASSETS_DIR", assets_dir)
    monkeypatch.setattr(run_all, "PROJECT_ROOT", tmp_path)
    for var in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"):
        monkeypatch.delenv(var, raising=False)

    r2_out = tmp_path / "r2_mirror"
    with (
        patch.object(run_all, "sync_air4thai_7d", return_value=(fake_meta, fake_live, fake_hist, True)),
        patch.object(run_all, "find_latest_available_cycle", return_value=ts_cycle),
        patch.object(run_all, "load_or_refresh_ecmwf", return_value=(fake_ecmwf, True)),
        patch.object(run_all, "load_or_refresh_firms", return_value=empty_firms_dataframe()),
        patch.object(run_all, "fetch_himawari_snapshot", return_value=fake_sat),
    ):
        run_all.run_pipeline(mode="all", dry_run_dir=r2_out)

    # Now simulate next 30-min run where satellite cycle hasn't updated (skipped grid) & air4thai updated
    fake_live_2 = pd.DataFrame([{"station_id": "02t", "timestamp_utc": ts_cycle + pd.Timedelta(hours=1), "pm25": 30.0, "pm10": 48.0, "aqi_pm25": 48.0, "color_id": "3"}])
    with (
        patch.object(run_all, "sync_air4thai_7d", return_value=(fake_meta, fake_live_2, fake_hist, True)),
        patch.object(run_all, "find_latest_available_cycle", return_value=ts_cycle),
    ):
        run_all.run_pipeline(mode="all", dry_run_dir=r2_out)

    st_latest = json.loads(gzip.decompress((r2_out / "v1/stations/latest.json.gz").read_bytes()).decode("utf-8"))
    assert st_latest["grid_ts_utc"] == ts_cycle.isoformat()
    assert st_latest["stations"][0]["predicted"] is not None
    assert "ir_pinball" in st_latest["stations"][0]["predicted"]["models"]
    assert "stage1_ensemble" in st_latest["stations"][0]["predicted"]["models"]
    assert st_latest["stations"][0]["observed"]["pm25"] == 30.0

    manifest = json.loads((r2_out / "v1/latest/manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["history_grid_index"]) == 1
    assert manifest["history_grid_index"][0]["ts_utc"] == ts_cycle.isoformat()
    assert manifest["history_grid_index"][0]["path"] == manifest["paths"]["latest_history_grid"]

    ch_map = {c["name"]: c for c in manifest["grid_pack_channels"]}
    assert {
        "bt_b07", "bt_b10", "bt_b13", "btd_13_07", "btd_13_10", "btd_13_11", "btd_15_13",
        "delta_bt13_rate_per_hour", "delta_btd15_13_rate_per_hour", "cloud_occluded_flag",
    }.issubset(ch_map)
    assert manifest["paths"]["meta_topo_grid_pack"] == "v1/meta/topo_grid_pack.bin.gz"
    assert (r2_out / "v1/meta/topo_grid_pack.bin.gz").exists()
    assert all(c["model"] != "satellite" for c in manifest["history_pack_channels"])

    pack_raw = gzip.decompress((r2_out / "v1/latest/grid_pack.bin.gz").read_bytes())
    pack_arr = np.frombuffer(pack_raw, dtype="<u2").reshape(len(manifest["grid_pack_channels"]), 5, 4)
    c_btd1311 = ch_map["btd_13_11"]
    c_btd1307 = ch_map["btd_13_07"]
    c_dt = ch_map["delta_bt13_rate_per_hour"]
    c_clf = ch_map["cloud_occluded_flag"]
    assert abs((pack_arr[c_btd1311["index"], 4, 3] / c_btd1311["scale"] + c_btd1311["offset"]) - (-7.0)) < 0.02
    assert abs((pack_arr[c_btd1307["index"], 0, 0] / c_btd1307["scale"] + c_btd1307["offset"]) - (-1.0)) < 0.02
    # Single-step run has no past 3h snapshot so temporal tendency encodes as NODATA (65535)
    assert pack_arr[c_dt["index"], 0, 0] == 65535
    assert pack_arr[c_clf["index"], 4, 3] == 1
    assert pack_arr[c_clf["index"], 0, 0] == 0

    # Verify grid_only updates existing stations/latest predicted + grid_ts_utc without calling Air4Thai
    ts_later = ts_cycle + pd.Timedelta(hours=3)
    fake_ecmwf_2 = dict(fake_ecmwf, times_utc=[ts_later.isoformat()])
    with (
        patch.object(run_all, "find_latest_available_cycle", return_value=ts_later),
        patch.object(run_all, "load_or_refresh_ecmwf", return_value=(fake_ecmwf_2, False)),
        patch.object(run_all, "load_or_refresh_firms", return_value=empty_firms_dataframe()),
        patch.object(run_all, "fetch_himawari_snapshot", return_value=fake_sat),
    ):
        run_all.run_pipeline(mode="grid_only", dry_run_dir=r2_out)

    st_latest_2 = json.loads(gzip.decompress((r2_out / "v1/stations/latest.json.gz").read_bytes()).decode("utf-8"))
    assert st_latest_2["grid_ts_utc"] == ts_later.isoformat()
    assert st_latest_2["stations"][0]["observed"]["pm25"] == 30.0
    assert st_latest_2["stations"][0]["predicted"] is not None


def test_run_bootstrap_standalone_and_cli_separation(tmp_path: Path, monkeypatch):
    import pytest

    ts_latest = pd.Timestamp("2026-12-14 15:00:00+00:00")
    ts_m3 = ts_latest - pd.Timedelta(hours=3)
    ts_m2 = ts_latest - pd.Timedelta(hours=2)
    ts_m1 = ts_latest - pd.Timedelta(hours=1)
    assets_dir, fake_meta, fake_live, fake_hist, fake_ecmwf, fake_sat = _build_smoke_assets_and_fakes(
        tmp_path, [ts_m3, ts_m2, ts_m1, ts_latest]
    )

    monkeypatch.setattr("src.config.load_dotenv_file", lambda *a, **kw: None)
    monkeypatch.setattr(bootstrap, "ASSETS_DIR", assets_dir)
    monkeypatch.setattr(bootstrap, "PROJECT_ROOT", tmp_path)
    for var in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"):
        monkeypatch.delenv(var, raising=False)

    r2_out = tmp_path / "r2_bootstrap"
    with (
        patch.object(bootstrap, "sync_air4thai_7d", return_value=(fake_meta, fake_live, fake_hist, True)),
        patch.object(bootstrap, "find_latest_available_cycle", side_effect=[ts_latest, ts_m3, ts_m2, ts_m1]),
        patch.object(bootstrap, "fetch_ecmwf_full_bbox", return_value=fake_ecmwf),
        patch.object(bootstrap, "load_or_refresh_firms", return_value=empty_firms_dataframe()),
        patch.object(bootstrap, "fetch_himawari_snapshot", return_value=fake_sat),
    ):
        bootstrap.run_bootstrap(hours_back=3, backfill_days=7, dry_run_dir=r2_out)

    for rel in (
        "v1/meta/grid_spec.json",
        "v1/meta/admin_grid_map.bin.gz",
        "v1/meta/topo_grid_pack.bin.gz",
        "v1/meta/models_registry.json",
        "v1/stations/latest.json.gz",
        "v1/stations/history_7d.json.gz",
        "v1/latest/manifest.json",
    ):
        assert (r2_out / rel).exists(), f"Missing bootstrap R2 output: {rel}"

    snap_files = sorted((tmp_path / "cache" / "ring_buffer").glob("snap_*.npz"))
    assert len(snap_files) == 4

    # Legacy 47-col v3 snapshot at ts_m3 must be rebuilt (not skipped) to include 50-col FIRMS schema
    from src.features.pipeline import DYN_FEATURE_COLUMNS
    from src.features.ring_buffer import LocalRingBuffer
    from src.geo_constants import HOTSPOT_V4_COLUMNS

    rb = LocalRingBuffer(tmp_path / "cache" / "ring_buffer", keep_hourly_hours=6.0)
    legacy_cols = [c for c in DYN_FEATURE_COLUMNS if c not in set(HOTSPOT_V4_COLUMNS)]
    legacy_feats = {c: np.full(20, 1.0, dtype=np.float32) for c in legacy_cols}
    legacy_feats["_raw_bt_b13"] = np.full(20, 289.0, dtype=np.float32)
    legacy_feats["_raw_btd_15_13"] = np.full(20, -1.0, dtype=np.float32)
    rb.save_snapshot(ts_m3, legacy_feats, legacy_cols)
    assert rb.snapshot_has_columns(snap_files[0], DYN_FEATURE_COLUMNS) is False

    with (
        patch.object(bootstrap, "find_latest_available_cycle", side_effect=[ts_latest, ts_m3]),
        patch.object(bootstrap, "fetch_ecmwf_full_bbox", return_value=fake_ecmwf),
        patch.object(bootstrap, "load_or_refresh_firms", return_value=empty_firms_dataframe()),
        patch.object(bootstrap, "fetch_himawari_snapshot", return_value=fake_sat),
    ):
        bootstrap.run_bootstrap(hours_back=3, backfill_days=7, run_air4thai=False, sync_meta=False, dry_run_dir=r2_out)
    assert rb.snapshot_has_columns(snap_files[0], DYN_FEATURE_COLUMNS) is True

    # Backfill pred_history across all 4 cached hourly ring-buffer slots (day + night)
    for reg in ("day", "night"):
        _create_smoke_onnx_bundle(
            tmp_path / "models" / "onnx" / "dl_v2" / "ir_pinball" / f"exp_2km_full_ecmwf_Air4Thai_{reg}_pm25",
            seq_len=17,
        )
    bootstrap.run_bootstrap(
        hours_back=3,
        backfill_days=7,
        backfill_preds_hours=3,
        run_ring_buffer=False,
        run_air4thai=False,
        sync_meta=False,
        dry_run_dir=r2_out,
    )
    hist_after = json.loads(gzip.decompress((r2_out / "v1/stations/history_7d.json.gz").read_bytes()).decode("utf-8"))
    assert len(hist_after["pred_history"]["02t"]["ts"]) == 4

    # Confirm run_all CLI no longer accepts --backfill-days (kept strictly in bootstrap.py)
    monkeypatch.setattr(sys, "argv", ["run_all", "--backfill-days", "7"])
    with pytest.raises(SystemExit) as exc:
        run_all.main()
    assert exc.value.code == 2
