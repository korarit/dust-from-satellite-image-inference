"""End-to-end ONNX inference, manifest disambiguation, quantile, and R2 export tests."""

from __future__ import annotations

import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
from onnx import TensorProto, helper
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.export.admin_summary import build_admin_summary
from src.export.grid_outputs import (
    NODATA_UINT16,
    build_satellite_aux_channels,
    pack_grid_channels,
    render_overlay_png_3857,
)
from src.export.manifest import build_latest_manifest
from src.export.station_outputs import (
    build_stations_history_7d_payload,
    build_stations_latest_payload,
    compute_live_model_eval,
    match_stations_to_grid_cells,
)
from src.geo_constants import FULL_ECMWF_COLUMNS, TOPO_SOLAR_COLUMNS
from src.inference.ensemble import blend_predictions
from src.inference.onnx_runner import _extract_quantiles, discover_model_manifest, run_onnx_model_bundle

DYN_COLS = [c for c in FULL_ECMWF_COLUMNS if c not in set(TOPO_SOLAR_COLUMNS)]
STAT_COLS = list(TOPO_SOLAR_COLUMNS)


def _write_dummy_sequence_onnx(path: Path, n_dyn: int, n_stat: int, seq_len: int, pinball: bool) -> None:
    x_dyn = helper.make_tensor_value_info("x_dyn", TensorProto.FLOAT, [None, seq_len, n_dyn])
    x_stat = helper.make_tensor_value_info("x_stat", TensorProto.FLOAT, [None, n_stat])
    obs_mask = helper.make_tensor_value_info("obs_mask", TensorProto.FLOAT, [None, seq_len])
    out_shape = [None, 3] if pinball else [None]
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, out_shape)

    nodes = [
        helper.make_node("ReduceMean", inputs=["x_dyn"], outputs=["dyn_m"], axes=[1, 2], keepdims=0),
        helper.make_node("ReduceMean", inputs=["x_stat"], outputs=["stat_m"], axes=[1], keepdims=0),
        helper.make_node("ReduceMean", inputs=["obs_mask"], outputs=["mask_m"], axes=[1], keepdims=0),
        helper.make_node("Add", inputs=["dyn_m", "stat_m"], outputs=["s1"]),
        helper.make_node("Add", inputs=["s1", "mask_m"], outputs=["s2"]),
        helper.make_node("Abs", inputs=["s2"], outputs=["pos"]),
    ]
    inits = []
    if pinball:
        scale_t = helper.make_tensor("q_scale", TensorProto.FLOAT, [1, 3], [0.7, 1.0, 1.4])
        off_t = helper.make_tensor("q_off", TensorProto.FLOAT, [1, 3], [5.0, 15.0, 30.0])
        inits.extend([scale_t, off_t, helper.make_tensor("axes_1", TensorProto.INT64, [1], [1])])
        nodes.extend([
            helper.make_node("Unsqueeze", inputs=["pos", "axes_1"], outputs=["pos_2d"]),
            helper.make_node("Mul", inputs=["pos_2d", "q_scale"], outputs=["scaled"]),
            helper.make_node("Add", inputs=["scaled", "q_off"], outputs=["output"]),
        ])
    else:
        inits.append(helper.make_tensor("p_off", TensorProto.FLOAT, [1], [18.0]))
        nodes.append(helper.make_node("Add", inputs=["pos", "p_off"], outputs=["output"]))

    graph = helper.make_graph(nodes, "DummyDustNet", [x_dyn, x_stat, obs_mask], [output], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _write_dummy_gnn_onnx(path: Path, n_dyn: int, n_stat: int, seq_len: int, k: int, l_lags: int) -> None:
    x_dyn = helper.make_tensor_value_info("x_dyn", TensorProto.FLOAT, [None, seq_len, n_dyn])
    x_stat = helper.make_tensor_value_info("x_stat", TensorProto.FLOAT, [None, n_stat])
    obs_mask = helper.make_tensor_value_info("obs_mask", TensorProto.FLOAT, [None, seq_len])
    x_nbr = helper.make_tensor_value_info("x_nbr", TensorProto.FLOAT, [None, k, l_lags, n_dyn])
    nbr_mask = helper.make_tensor_value_info("nbr_mask", TensorProto.FLOAT, [None, k, l_lags])
    edge_feat = helper.make_tensor_value_info("edge_feat", TensorProto.FLOAT, [None, k, 6])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, 3])

    q_scale = helper.make_tensor("q_scale", TensorProto.FLOAT, [1, 3], [0.8, 1.0, 1.3])
    q_off = helper.make_tensor("q_off", TensorProto.FLOAT, [1, 3], [8.0, 20.0, 35.0])
    axes_1 = helper.make_tensor("axes_1", TensorProto.INT64, [1], [1])
    nodes = [
        helper.make_node("ReduceMean", inputs=["x_dyn"], outputs=["dm"], axes=[1, 2], keepdims=0),
        helper.make_node("ReduceMean", inputs=["x_nbr"], outputs=["nm"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("ReduceMean", inputs=["edge_feat"], outputs=["em"], axes=[1, 2], keepdims=0),
        helper.make_node("ReduceMean", inputs=["x_stat"], outputs=["sm"], axes=[1], keepdims=0),
        helper.make_node("ReduceMean", inputs=["obs_mask"], outputs=["om"], axes=[1], keepdims=0),
        helper.make_node("ReduceMean", inputs=["nbr_mask"], outputs=["nmm"], axes=[1, 2], keepdims=0),
        helper.make_node("Add", inputs=["dm", "nm"], outputs=["a1"]),
        helper.make_node("Add", inputs=["em", "sm"], outputs=["a2"]),
        helper.make_node("Add", inputs=["om", "nmm"], outputs=["a3"]),
        helper.make_node("Add", inputs=["a1", "a2"], outputs=["a4"]),
        helper.make_node("Add", inputs=["a4", "a3"], outputs=["a5"]),
        helper.make_node("Abs", inputs=["a5"], outputs=["pos"]),
        helper.make_node("Unsqueeze", inputs=["pos", "axes_1"], outputs=["pos2"]),
        helper.make_node("Mul", inputs=["pos2", "q_scale"], outputs=["sc"]),
        helper.make_node("Add", inputs=["sc", "q_off"], outputs=["output"]),
    ]
    graph = helper.make_graph(
        nodes, "DummyGNN",
        [x_dyn, x_stat, obs_mask, x_nbr, nbr_mask, edge_feat], [output],
        initializer=[q_scale, q_off, axes_1],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _make_manifest(exp_dir: Path, onnx_name: str, input_mode: str, loss_name: str) -> Path:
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
        "input_mode": input_mode,
        "loss_name": loss_name,
        "quantiles": [0.10, 0.50, 0.90],
        "seq_len": 17,
        "cadence_hours": 3.0,
        "n_nbr_lags": 4,
        "feature_set": "full_ecmwf",
        "resolution": "2km",
        "roles": {"dynamic_cols": DYN_COLS, "static_cols": STAT_COLS},
        "folds": [{"fold": 0, "onnx_file": onnx_name, "output_name": "output", "scalers": scalers}],
    }
    m_path = exp_dir / "onnx_manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")
    return m_path


def test_manifest_discovery_and_batchensemble_extract(tmp_path: Path):
    pipe_dir = tmp_path / "dl_v2" / "ir_pinball"
    wrong_fs = pipe_dir / "exp_2km_full_Air4Thai_day_pm25"
    wrong_res = pipe_dir / "exp_1km_full_ecmwf_Air4Thai_day_pm25"
    right_dir = pipe_dir / "exp_2km_full_ecmwf_Air4Thai_day_pm25"
    for d in (wrong_fs, wrong_res, right_dir):
        d.mkdir(parents=True)
        (d / "onnx_manifest.json").write_text("{}", encoding="utf-8")

    found = discover_model_manifest(
        tmp_path, "dl_v2", "ir_pinball", regime="day", pollutant="pm25", provider="Air4Thai",
        feature_set="full_ecmwf", resolution="2km",
    )
    assert found == right_dir / "onnx_manifest.json"

    # TabM 2D (B, k) and 3D (B, k, Q) output heads
    out_2d = _extract_quantiles(np.array([[10.0, 20.0], [30.0, 40.0]]), "tweedie", [0.1, 0.5, 0.9])
    assert out_2d["p50"].tolist() == [15.0, 35.0]
    out_3d = _extract_quantiles(np.array([[[5.0, 15.0, 25.0], [15.0, 25.0, 35.0]]]), "pinball", [0.1, 0.5, 0.9])
    assert out_3d["p10"].tolist() == [10.0]
    assert out_3d["p50"].tolist() == [20.0]
    assert out_3d["p90"].tolist() == [30.0]


def test_onnx_inference_blending_and_r2_export(tmp_path: Path):
    n_cells = 40
    seq_len = 17
    rng = np.random.default_rng(123)
    seq_dyn = rng.normal(0.0, 1.0, size=(n_cells, seq_len, len(DYN_COLS))).astype(np.float32)
    seq_mask = np.ones((n_cells, seq_len), dtype=np.float32)
    stat_raw = rng.uniform(0.0, 100.0, size=(n_cells, len(STAT_COLS))).astype(np.float32)

    gnn_graph = {
        "anchor_cell_indices": np.arange(0, n_cells, 4, dtype=np.int32),
        "cell_nbr_anchor_pos": np.zeros((n_cells, 6), dtype=np.int16),
        "cell_edge_feat": np.ones((n_cells, 6, 6), dtype=np.float32) * 0.2,
        "cell_edge_valid": np.ones((n_cells, 6), dtype=np.float32),
    }

    pin_dir = tmp_path / "ir_pinball"
    hyb_dir = tmp_path / "ir_hybrid"
    gnn_dir = tmp_path / "st_sat_gnn"
    for d in (pin_dir, hyb_dir, gnn_dir):
        d.mkdir()

    _write_dummy_sequence_onnx(pin_dir / "fold_0.onnx", len(DYN_COLS), len(STAT_COLS), seq_len, pinball=True)
    _write_dummy_sequence_onnx(hyb_dir / "fold_0.onnx", len(DYN_COLS), len(STAT_COLS), seq_len, pinball=False)
    _write_dummy_gnn_onnx(gnn_dir / "fold_0.onnx", len(DYN_COLS), len(STAT_COLS), seq_len, k=6, l_lags=4)

    m_pin = _make_manifest(pin_dir, "fold_0.onnx", "sequence", "pinball")
    m_hyb = _make_manifest(hyb_dir, "fold_0.onnx", "sequence", "hybrid")
    m_gnn = _make_manifest(gnn_dir, "fold_0.onnx", "spatiotemporal_graph", "pinball")

    preds_pin = run_onnx_model_bundle(m_pin, seq_dyn, seq_mask, DYN_COLS, stat_raw, STAT_COLS, batch_size=16)
    preds_hyb = run_onnx_model_bundle(m_hyb, seq_dyn, seq_mask, DYN_COLS, stat_raw, STAT_COLS, batch_size=16)
    preds_gnn = run_onnx_model_bundle(m_gnn, seq_dyn, seq_mask, DYN_COLS, stat_raw, STAT_COLS, gnn_graph=gnn_graph, batch_size=16)

    # Verify target_cell_indices produces bit-exact parity for GNN + sequence models
    sub_idx = np.array([2, 17, 35], dtype=np.int64)
    preds_gnn_sub = run_onnx_model_bundle(
        m_gnn, seq_dyn, seq_mask, DYN_COLS, stat_raw, STAT_COLS,
        gnn_graph=gnn_graph, batch_size=2, target_cell_indices=sub_idx,
    )
    assert np.allclose(preds_gnn_sub["p50"], preds_gnn["p50"][sub_idx], atol=1e-5)

    per_model = {"ir_pinball": preds_pin, "ir_hybrid": preds_hyb, "st_sat_gnn": preds_gnn}
    model_cfgs = {"ir_pinball": {"weight": 0.35}, "ir_hybrid": {"weight": 0.30}, "st_sat_gnn": {"weight": 0.35}}
    ens, norm_w = blend_predictions(per_model, model_cfgs)
    assert abs(sum(norm_w.values()) - 1.0) < 1e-6
    assert np.all(ens["p10"] <= ens["p50"])
    assert np.all(ens["p50"] <= ens["p90"])

    h, w = 20, 20
    grid_row = np.arange(n_cells, dtype=np.int32) // w
    grid_col = np.arange(n_cells, dtype=np.int32) % w
    grid_spec = {"width": w, "height": h, "dx": 2000.0, "dy": -2000.0, "origin_x": 600000.0, "origin_y_top": 1560000.0}
    master_df = pd.DataFrame({
        "grid_id": [f"GRID_{i:06d}" for i in range(n_cells)],
        "grid_row": grid_row,
        "grid_col": grid_col,
        "utm_x": 600000.0 + grid_col * 2000.0,
        "utm_y": 1560000.0 - grid_row * 2000.0,
        "region": ["central"] * n_cells,
    })

    sat_aux = build_satellite_aux_channels({
        "bt_b07": np.full(n_cells, 294.50, dtype=np.float32),
        "bt_b10": np.full(n_cells, 258.10, dtype=np.float32),
        "bt_b13": np.array([291.25 if i > 0 else np.nan for i in range(n_cells)], dtype=np.float32),
        "btd_13_07": np.full(n_cells, -3.25, dtype=np.float32),
        "btd_13_10": np.full(n_cells, 33.15, dtype=np.float32),
        "btd_13_11": np.full(n_cells, -8.75, dtype=np.float32),
        "btd_15_13": np.full(n_cells, -2.40, dtype=np.float32),
        "delta_bt13_rate_per_hour": np.full(n_cells, -11.65, dtype=np.float32),
        "delta_btd15_13_rate_per_hour": np.full(n_cells, 2.35, dtype=np.float32),
        "cloud_occluded_flag": np.array([1.0 if i == 0 else 0.0 for i in range(n_cells)], dtype=np.float32),
    })
    pack_gz, channels = pack_grid_channels(
        ens, per_model, grid_row, grid_col, h, w, scale=10.0, aux_channels=sat_aux
    )
    raw = gzip.decompress(pack_gz)
    arr = np.frombuffer(raw, dtype="<u2").reshape(len(channels), h, w)
    assert channels[0]["name"] == "ensemble_p50"
    assert abs((arr[0, grid_row[0], grid_col[0]] / 10.0) - float(ens["p50"][0])) <= 0.06

    ch_map = {c["name"]: c for c in channels}
    expected_sat = {
        "bt_b07": 294.50, "bt_b10": 258.10, "bt_b13": 291.25,
        "btd_13_07": -3.25, "btd_13_10": 33.15, "btd_13_11": -8.75, "btd_15_13": -2.40,
        "delta_bt13_rate_per_hour": -11.65, "delta_btd15_13_rate_per_hour": 2.35,
    }
    assert set(expected_sat).union({"cloud_occluded_flag"}).issubset(ch_map)
    assert arr[ch_map["bt_b13"]["index"], grid_row[0], grid_col[0]] == NODATA_UINT16
    for ch_name, expected_val in expected_sat.items():
        cd = ch_map[ch_name]
        decoded = arr[cd["index"], grid_row[1], grid_col[1]] / cd["scale"] + cd["offset"]
        assert abs(decoded - expected_val) < 0.02
    clf_c = ch_map["cloud_occluded_flag"]
    assert arr[clf_c["index"], grid_row[0], grid_col[0]] == 1
    assert arr[clf_c["index"], grid_row[1], grid_col[1]] == 0

    # History pack (p50_only=True) stays PM2.5-only without aux satellite channels
    _, hist_channels = pack_grid_channels(
        ens, per_model, grid_row, grid_col, h, w, scale=10.0, p50_only=True, aux_channels=sat_aux
    )
    assert all(c["model"] != "satellite" for c in hist_channels)

    png_bytes, bounds = render_overlay_png_3857(ens["p50"], grid_row, grid_col, grid_spec, out_width=64)
    im = Image.open(io.BytesIO(png_bytes))
    assert im.mode == "RGBA" and len(bounds) == 2

    meta_df = pd.DataFrame([{"station_id": "02t", "lat": 14.1, "lon": 100.0, "region": "central"}])
    live_df = pd.DataFrame([
        {"station_id": "02t", "timestamp_utc": pd.Timestamp("2026-12-14 14:00:00+00:00"), "pm25": 20.0, "pm10": 35.0, "aqi_pm25": 30.0, "color_id": "2"},
        {"station_id": "02t", "timestamp_utc": pd.Timestamp("2026-12-14 15:00:00+00:00"), "pm25": 22.0, "pm10": 40.0, "aqi_pm25": 35.0, "color_id": "2"},
    ])
    cell_map = match_stations_to_grid_cells(meta_df, master_df, grid_spec)

    # Verify sub-hourly predictions at 14:20 & 14:50 bucket into ONE 14:00 entry without double-counting or matching 15:00
    ts_1420 = pd.Timestamp("2026-12-14 14:20:00+00:00")
    ts_1450 = pd.Timestamp("2026-12-14 14:50:00+00:00")
    ts_1520 = pd.Timestamp("2026-12-14 15:20:00+00:00")
    hist_df = live_df[["station_id", "timestamp_utc", "pm25", "pm10"]].copy()
    hp = build_stations_history_7d_payload(hist_df, None, cell_map, ens, per_model, ts_1420)
    hp = build_stations_history_7d_payload(hist_df, hp, cell_map, ens, per_model, ts_1450)
    hp = build_stations_history_7d_payload(hist_df, hp, cell_map, ens, per_model, ts_1520)
    assert len(hp["pred_history"]["02t"]["ts"]) == 2  # 14:00 and 15:00 only!
    assert hp["stations"]["02t"]["ts"] == [
        int(pd.Timestamp("2026-12-14 14:00:00+00:00").timestamp()),
        int(pd.Timestamp("2026-12-14 15:00:00+00:00").timestamp()),
    ]
    assert hp["model_eval_7d"]["ensemble"]["n_pairs"] == 2

    st_latest = build_stations_latest_payload(meta_df, live_df.iloc[1:], cell_map, master_df, ens, per_model, ts_1520)
    assert "ir_hybrid" in st_latest["stations"][0]["predicted"]["models"]

    admin_sum = build_admin_summary(master_df, ens, per_model, ts_1520)
    assert "pct_high_risk_gt_37_5" in admin_sum["models"]["ensemble"]["national"]
    r2_keys_map = {k: k for k in (
        "meta_grid_spec", "meta_models_registry", "meta_admin_grid_map", "meta_topo_grid_pack",
        "latest_grid_pack", "latest_overlay_png", "latest_admin_summary",
        "latest_ecmwf", "stations_latest", "stations_history_7d",
    )}
    stale_ts = ts_1520 - pd.Timedelta(days=8)
    ts_1220 = ts_1520 - pd.Timedelta(hours=3)
    prev_manifest = {
        "history_grid_index": [
            {"ts_utc": stale_ts.isoformat(), "path": "v1/history/grid/2026-12-06/1520_pack.bin.gz"},
            {"ts_utc": ts_1220.isoformat(), "path": "v1/history/grid/2026-12-14/1220_pack.bin.gz"},
        ]
    }
    manifest = build_latest_manifest(
        r2_keys=r2_keys_map,
        grid_ts_utc=ts_1520,
        station_ts_utc=ts_1520.isoformat(),
        ecmwf_fetched_utc=ts_1520.isoformat(),
        regime_used="ir_pinball:night",
        active_weights=norm_w,
        grid_channels=channels,
        history_channels=[],
        overlay_bounds=bounds,
        national_summary=admin_sum["models"]["ensemble"]["national"],
        history_grid_key="v1/history/grid/2026-12-14/1520_pack.bin.gz",
        existing_manifest=prev_manifest,
        retention_days=7,
        now_utc=ts_1520 + pd.Timedelta(minutes=10),
    )
    assert manifest["grid_ts_utc"] == ts_1520.isoformat()
    assert [e["path"] for e in manifest["history_grid_index"]] == [
        "v1/history/grid/2026-12-14/1220_pack.bin.gz",
        "v1/history/grid/2026-12-14/1520_pack.bin.gz",
    ]

    # Duplicate path overwrites cleanly and skipped-grid run preserves history_grid_index
    manifest2 = build_latest_manifest(
        r2_keys=r2_keys_map,
        grid_ts_utc=None,
        station_ts_utc=(ts_1520 + pd.Timedelta(minutes=30)).isoformat(),
        ecmwf_fetched_utc=None,
        regime_used=None,
        active_weights={},
        grid_channels=[],
        history_channels=[],
        overlay_bounds=None,
        national_summary=None,
        history_grid_key=None,
        existing_manifest=manifest,
        retention_days=7,
        now_utc=ts_1520 + pd.Timedelta(minutes=35),
    )
    assert manifest2["history_grid_index"] == manifest["history_grid_index"]
    assert manifest2["paths"]["latest_history_grid"] == "v1/history/grid/2026-12-14/1520_pack.bin.gz"


def test_configured_models_resolve_day_and_night():
    from src.config import load_all_configs
    from src.inference.cycle_runner import resolve_stage2_manifest
    from src.jobs.run_all import _resolve_active_manifests
    from src.jobs.sync_models import find_missing_model_manifests

    cfgs = load_all_configs()
    models_root = PROJECT_ROOT / cfgs["pipeline"]["runtime"]["local_models_dir"]
    if not any(models_root.rglob("*.onnx")):
        return

    expected = {"ir_pinball", "ir_hybrid", "temporal_ir_net", "st_sat_gnn"}
    day_ts = pd.Timestamp("2026-12-14 06:00:00+00:00")
    night_ts = pd.Timestamp("2026-12-14 15:00:00+00:00")
    day_res = _resolve_active_manifests(day_ts, models_root, cfgs["pipeline"], cfgs["models"])
    night_res = _resolve_active_manifests(night_ts, models_root, cfgs["pipeline"], cfgs["models"])
    assert {r[0] for r in day_res} == expected
    assert all(r[2] == "day" for r in day_res)
    assert {r[0] for r in night_res} == expected
    assert all(r[2] == "night" for r in night_res)

    assert resolve_stage2_manifest(day_ts, models_root, cfgs["pipeline"], cfgs["models"]) is not None
    assert resolve_stage2_manifest(night_ts, models_root, cfgs["pipeline"], cfgs["models"]) is not None
    assert find_missing_model_manifests(models_root, cfgs["models"]) == []


def test_runtime_cqr_calibration_and_non_crossing():
    import yaml
    from src.export.manifest import build_latest_manifest
    from src.inference.ensemble import apply_cqr_to_preds, blend_predictions, resolve_cqr_margins

    cfg_path = PROJECT_ROOT / "configs" / "models.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["ensemble"]["cqr"]["target_coverage"] == 0.80
    assert resolve_cqr_margins(cfg["ensemble"]["cqr"], "day") == (0.0, 0.0)

    # Verify positive, negative (shrink), and non-crossing clamping + clipping in apply_cqr_to_preds
    raw = {
        "p10": np.array([10.0, 2.0, 50.0], dtype=np.float32),
        "p50": np.array([14.0, 4.0, 52.0], dtype=np.float32),
        "p90": np.array([18.0, 8.0, 999.0], dtype=np.float32),
    }
    expanded = apply_cqr_to_preds(raw, c_low=4.0, c_high=5.0, clip_min=0.0, clip_max=1000.0)
    assert np.allclose(expanded["p10"], [6.0, 0.0, 46.0])
    assert np.allclose(expanded["p90"], [23.0, 13.0, 1000.0])
    assert np.all(expanded["p10"] <= expanded["p50"]) and np.all(expanded["p50"] <= expanded["p90"])

    # Large negative c must clamp at p50 without crossing p10 > p50 or p90 < p50
    shrunk = apply_cqr_to_preds(raw, c_low=-10.0, c_high=-10.0, clip_min=0.0, clip_max=1000.0)
    assert np.allclose(shrunk["p10"], shrunk["p50"])
    assert np.allclose(shrunk["p90"], [14.0, 4.0, 989.0])
    assert np.all(shrunk["p10"] <= shrunk["p50"]) and np.all(shrunk["p50"] <= shrunk["p90"])

    # Verify blend_predictions applies ensemble CQR margins cleanly per regime
    model_cqr_cfg = {"day": {"c_low": 3.0, "c_high": 4.0}, "night": {"c_low": 1.0, "c_high": 2.0}}
    pin_cqr = apply_cqr_to_preds(raw, *resolve_cqr_margins(model_cqr_cfg, "day"))
    ens_cqr_cfg = {"target_coverage": 0.80, "day": {"c_low": 2.0, "c_high": 3.0}, "night": {"c_low": 0.0, "c_high": 0.0}}
    ens_out, weights_used = blend_predictions(
        {"ir_pinball": pin_cqr, "ir_hybrid": {"p50": np.array([14.0, 4.0, 52.0], dtype=np.float32)}},
        {"ir_pinball": {"weight": 0.6}, "ir_hybrid": {"weight": 0.4}},
        ensemble_cqr=ens_cqr_cfg,
        regime="day",
    )
    assert weights_used == {"ir_pinball": 0.6, "ir_hybrid": 0.4}
    assert np.allclose(ens_out["p10"], [5.0, 0.0, 45.0])
    assert np.allclose(ens_out["p90"], [25.0, 15.0, 1000.0])
    assert np.all(ens_out["p10"] <= ens_out["p50"]) and np.all(ens_out["p50"] <= ens_out["p90"])

    manifest = build_latest_manifest(
        r2_keys={
            "meta_grid_spec": "v1/meta/grid_spec.json",
            "meta_models_registry": "v1/meta/models_registry.json",
            "meta_admin_grid_map": "v1/meta/admin_grid_map.json",
            "latest_grid_pack": "v1/latest/grid_pack.bin.gz",
            "latest_overlay_png": "v1/latest/overlay.png",
            "latest_admin_summary": "v1/latest/admin_summary.json",
            "latest_ecmwf": "v1/latest/ecmwf_025deg.json.gz",
            "stations_latest": "v1/stations/latest.json",
            "stations_history_7d": "v1/stations/history_7d.json.gz",
        },
        grid_ts_utc=pd.Timestamp("2026-12-14T12:00:00Z"),
        station_ts_utc="2026-12-14T12:00:00Z",
        ecmwf_fetched_utc="2026-12-14T12:00:00Z",
        regime_used="day",
        active_weights=weights_used,
        grid_channels=[],
        history_channels=[],
        overlay_bounds=None,
        national_summary=None,
        history_grid_key=None,
        cqr_info={"target_coverage": 0.80, "ensemble_applied": {"c_low": 2.0, "c_high": 3.0}},
    )
    assert manifest["cqr_calibration"]["target_coverage"] == 0.80
    assert manifest["cqr_calibration"]["ensemble_applied"]["c_high"] == 3.0
    assert manifest["paths"]["latest_firms"] == "v1/latest/firms_72h.json.gz"


def _write_dummy_stage2_onnx(path: Path, k_neighbors: int = 10) -> None:
    from src.inference.stage2_runner import STAGE2_EDGE_COLS, STAGE2_NBR_COLS, STAGE2_QUERY_COLS

    prior_q = helper.make_tensor_value_info("prior_q_raw", TensorProto.FLOAT, [None, 3])
    x_q = helper.make_tensor_value_info("x_query", TensorProto.FLOAT, [None, len(STAGE2_QUERY_COLS)])
    x_n = helper.make_tensor_value_info("x_nbr", TensorProto.FLOAT, [None, k_neighbors, len(STAGE2_NBR_COLS)])
    edge = helper.make_tensor_value_info("edge_feat", TensorProto.FLOAT, [None, k_neighbors, len(STAGE2_EDGE_COLS)])
    n_val = helper.make_tensor_value_info("nbr_valid", TensorProto.FLOAT, [None, k_neighbors])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, 3])

    # Output = prior_q_raw + [ -0.5, +1.0, +0.5 ] * mean(nbr_valid) (exact Pure-Sink when nbr_valid == 0)
    inits = [
        helper.make_tensor("delta_vec", TensorProto.FLOAT, [1, 3], [-0.5, 1.0, 0.5]),
        helper.make_tensor("zero_w", TensorProto.FLOAT, [1], [0.0]),
        helper.make_tensor("axes_1", TensorProto.INT64, [1], [1]),
    ]
    nodes = [
        helper.make_node("ReduceMean", inputs=["x_query"], outputs=["qm"], axes=[1], keepdims=0),
        helper.make_node("ReduceMean", inputs=["x_nbr"], outputs=["nm"], axes=[1, 2], keepdims=0),
        helper.make_node("ReduceMean", inputs=["edge_feat"], outputs=["em"], axes=[1, 2], keepdims=0),
        helper.make_node("Add", inputs=["qm", "nm"], outputs=["z0"]),
        helper.make_node("Add", inputs=["z0", "em"], outputs=["z1"]),
        helper.make_node("Mul", inputs=["z1", "zero_w"], outputs=["z_zero"]),
        helper.make_node("ReduceSum", inputs=["nbr_valid", "axes_1"], outputs=["n_cnt"], keepdims=0),
        helper.make_node("Add", inputs=["n_cnt", "z_zero"], outputs=["n_cnt_safe"]),
        helper.make_node("Unsqueeze", inputs=["n_cnt_safe", "axes_1"], outputs=["n_cnt_2d"]),
        helper.make_node("Mul", inputs=["n_cnt_2d", "delta_vec"], outputs=["shift"]),
        helper.make_node("Add", inputs=["prior_q_raw", "shift"], outputs=["output"]),
    ]
    graph = helper.make_graph(
        nodes, "DummyStage2Net", [prior_q, x_q, x_n, edge, n_val], [output], initializer=inits
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def test_stage2_runner_loso_puresink_and_dual_export(tmp_path: Path):
    import pyproj
    from src.config import load_all_configs
    from src.export.station_outputs import station_preds_to_sid_map
    from src.inference.stage2_runner import (
        STAGE2_NBR_COLS,
        STAGE2_QUERY_COLS,
        build_station_residual_table,
        load_or_build_stage2_grid_graph,
        run_stage2_full_grid,
        run_stage2_station_loso,
    )

    h, w = 5, 5
    n_cells = h * w
    grid_row = np.arange(n_cells, dtype=np.int32) // w
    grid_col = np.arange(n_cells, dtype=np.int32) % w
    ux = 600000.0 + grid_col * 2000.0
    uy = 1560000.0 - grid_row * 2000.0
    lons, lats = pyproj.Transformer.from_crs("EPSG:32647", "EPSG:4326", always_xy=True).transform(ux, uy)
    elevs = np.where((grid_row == 2) & (grid_col == 2), 900.0, 50.0).astype(np.float32)

    master_df = pd.DataFrame({
        "grid_id": [f"G_{i:04d}" for i in range(n_cells)],
        "centroid_lat": lats,
        "centroid_lon": lons,
        "utm_x": ux,
        "utm_y": uy,
        "grid_row": grid_row,
        "grid_col": grid_col,
        "region": ["central"] * n_cells,
        "elevation_m": elevs,
        "tpi_index": np.zeros(n_cells, dtype=np.float32),
        "relief_m": np.full(n_cells, 10.0, dtype=np.float32),
        "slope_deg": np.ones(n_cells, dtype=np.float32),
        "dist_coast_km": np.full(n_cells, 50.0, dtype=np.float32),
    })

    # S1 @ cell 0, S2 @ cell 1 (2 km from S1 -> excluded in Strict LOSO >=3km), S3 @ cell 24 (~11.3 km away)
    stn_cells = {"S1": 0, "S2": 1, "S3": 24}
    meta_df = pd.DataFrame([
        {"station_id": sid, "lat": float(lats[c]), "lon": float(lons[c]), "region": "central"}
        for sid, c in stn_cells.items()
    ])
    graph_cache = tmp_path / "stage2_grid_graph.npz"
    graph = load_or_build_stage2_grid_graph(master_df, meta_df, stn_cells, cache_path=graph_cache, k_pool=24, max_dist_km=200.0)
    assert graph_cache.exists()
    # Ridge barrier between cell 0 (50m) and cell 24 (50m) crosses cell 12 (900m) -> ~0.85 km
    idx_s3 = graph["station_ids"].index("S3")
    slot_s3 = int(np.flatnonzero(graph["cell_nbr_station_idx"][0] == idx_s3)[0])
    assert graph["cell_edge_base"][0, slot_s3, 7] > 0.5

    # Verify O(1) raster ridge barrier matches pure cKDTree bit-exact
    from scipy.spatial import cKDTree
    from src.inference.stage2_runner import _build_dem_raster_lookup, compute_ridge_barriers_for_pairs
    cell_xy_km = np.column_stack([ux / 1000.0, uy / 1000.0])
    m_tree = cKDTree(cell_xy_km)
    r_lkp = _build_dem_raster_lookup(master_df)
    b_tree = compute_ridge_barriers_for_pairs(cell_xy_km[:5], elevs[:5], cell_xy_km[20:25], elevs[20:25], m_tree, elevs, raster_lookup=None)
    b_fast = compute_ridge_barriers_for_pairs(cell_xy_km[:5], elevs[:5], cell_xy_km[20:25], elevs[20:25], m_tree, elevs, raster_lookup=r_lkp)
    assert np.allclose(b_tree, b_fast, atol=1e-6)

    # Verify real station UTM coords are used (station offset 500m from cell center -> dist > 0.4 km)
    off_lon, off_lat = pyproj.Transformer.from_crs("EPSG:32647", "EPSG:4326", always_xy=True).transform(ux[0] + 500.0, uy[0])
    off_meta = pd.DataFrame([{"station_id": "S_OFF", "lat": float(off_lat), "lon": float(off_lon)}])
    g_off = load_or_build_stage2_grid_graph(master_df, off_meta, {"S_OFF": 0}, k_pool=4, max_dist_km=200.0)
    assert 0.45 <= float(g_off["cell_nbr_dist_km"][0, 0]) <= 0.55
    # Second load hits cache cleanly
    graph_cached = load_or_build_stage2_grid_graph(master_df, meta_df, stn_cells, cache_path=graph_cache, k_pool=24, max_dist_km=200.0)
    assert graph_cached["station_hash"] == graph["station_hash"]

    cycle_utc = pd.Timestamp("2026-12-16 06:00:00+00:00")
    stage1_preds = {
        "p10": np.full(n_cells, 12.0, dtype=np.float32),
        "p50": np.full(n_cells, 20.0, dtype=np.float32),
        "p90": np.full(n_cells, 30.0, dtype=np.float32),
    }
    latest_dyn = {
        "cloud_occluded_flag": np.zeros(n_cells, dtype=np.float32),
        "imputed_flag": np.zeros(n_cells, dtype=np.float32),
        "cloud_cover_pct": np.full(n_cells, 20.0, dtype=np.float32),
        "blh_m": np.full(n_cells, 600.0, dtype=np.float32),
        "wind_speed_10m": np.full(n_cells, 2.5, dtype=np.float32),
        "wind_u10": np.full(n_cells, 2.0, dtype=np.float32),
        "wind_v10": np.full(n_cells, 1.5, dtype=np.float32),
        "dewpoint_depression": np.full(n_cells, 6.0, dtype=np.float32),
        "humidity_mean_surround": np.full(n_cells, 65.0, dtype=np.float32),
        "hotspot_upwind_frp_200km_48h": np.zeros(n_cells, dtype=np.float32),
    }

    hist_df = pd.DataFrame([
        {"station_id": "S1", "timestamp_utc": cycle_utc, "pm25": 35.0, "pm10": 50.0},
        {"station_id": "S2", "timestamp_utc": cycle_utc - pd.Timedelta(hours=3), "pm25": 30.0, "pm10": 45.0},
        {"station_id": "S3", "timestamp_utc": cycle_utc, "pm25": 28.0, "pm10": 42.0},
        {"station_id": "S3", "timestamp_utc": cycle_utc - pd.Timedelta(hours=6), "pm25": 22.0, "pm10": 35.0},
    ])
    pred_hist = {
        "S2": {"ts": [int((cycle_utc - pd.Timedelta(hours=3)).timestamp())], "models": {"stage1_ensemble": [18.0]}},
        "S3": {"ts": [int((cycle_utc - pd.Timedelta(hours=6)).timestamp())], "models": {"stage1_ensemble": [19.0]}},
    }
    nbr_raw, nbr_active = build_station_residual_table(
        graph["station_ids"], stn_cells, graph["station_elev_m"], cycle_utc,
        hist_df, pred_hist, stage1_preds, latest_dyn["cloud_occluded_flag"],
    )
    assert nbr_active.tolist() == [True, True, True]

    # Create mock Stage-2 ONNX bundle
    s2_dir = tmp_path / "models" / "stage2_assimilator" / "exp_2km_full_ecmwf_air4thai_day_pm25" / "onnx"
    s2_dir.mkdir(parents=True)
    _write_dummy_stage2_onnx(s2_dir / "fold_0.onnx", k_neighbors=10)
    s2_manifest = {
        "arch_key": "stage2_assimilator",
        "regime": "day",
        "folds": [{
            "fold": 0,
            "onnx_file": "fold_0.onnx",
            "query_scaler": {
                "columns": list(STAGE2_QUERY_COLS),
                "binary_mask": [c in ("cloud_occluded_flag", "imputed_flag") for c in STAGE2_QUERY_COLS],
                "center": [0.0] * len(STAGE2_QUERY_COLS),
                "scale": [1.0] * len(STAGE2_QUERY_COLS),
                "clip_value": 10.0,
            },
            "nbr_center": [0.0] * len(STAGE2_NBR_COLS),
            "nbr_scale": [1.0] * len(STAGE2_NBR_COLS),
        }],
    }
    (s2_dir / "onnx_manifest.json").write_text(json.dumps(s2_manifest), encoding="utf-8")

    p_cfg = {"runtime": {"timezone": "Asia/Bangkok", "day_start_hour": 6, "day_end_hour": 18}}
    m_cfg = {
        "pollutant": "pm25", "provider": "Air4Thai", "feature_set": "full_ecmwf", "resolution": "2km",
        "ensemble": {"clip_min": 0.0, "clip_max": 1000.0},
        "stage2": {
            "enabled": True, "suite_subdir": "stage2_assimilator", "routing": "day_night",
            "k_neighbors": 10, "k_pool": 24, "max_dist_km": 200.0,
            "min_excl_km_grid": 0.0, "min_excl_km_eval": 3.0, "max_lag_hours": 6.0, "batch_size": 16,
            "cqr": {"target_coverage": 0.80, "day": {"c_low": 0.0, "c_high": 0.0}, "night": {"c_low": 0.0, "c_high": 0.0}},
        },
    }

    # Grid mode (min_excl_km=0.0 -> all 3 stations used -> p50 = 20 + 3 = 23)
    grid_preds, grid_diag = run_stage2_full_grid(
        cycle_utc, tmp_path / "models", p_cfg, m_cfg, graph, nbr_raw, nbr_active, stage1_preds, latest_dyn, master_df
    )
    assert grid_diag["mean_active_nbrs"] == 3.0
    assert np.allclose(grid_preds["p50"], 23.0)

    # Strict LOSO (S1 excludes self + S2 at 2km -> only S3 -> p50 = 21.0; S3 excludes self -> S1 & S2 -> p50 = 22.0)
    loso_preds, local_map, loso_diag = run_stage2_station_loso(
        cycle_utc, tmp_path / "models", p_cfg, m_cfg, graph, nbr_raw, nbr_active, stage1_preds, latest_dyn, master_df, stn_cells
    )
    assert loso_diag["mean_active_nbrs"] < grid_diag["mean_active_nbrs"]
    assert np.isclose(loso_preds["p50"][local_map["S1"]], 21.0)
    assert np.isclose(loso_preds["p50"][local_map["S3"]], 22.0)

    # Pure-Sink fallback (0 active stations -> stage2 p50 == stage1 p50)
    zero_active = np.zeros(len(graph["station_ids"]), dtype=bool)
    sink_preds, sink_diag = run_stage2_full_grid(
        cycle_utc, tmp_path / "models", p_cfg, m_cfg, graph, nbr_raw, zero_active, stage1_preds, latest_dyn, master_df
    )
    assert sink_diag["mean_active_nbrs"] == 0.0
    assert np.allclose(sink_preds["p50"], stage1_preds["p50"])

    # Dual 1-Stage (stage1_ensemble) + 2-Stage (ensemble) output check across grid_pack, admin_summary, stations
    per_model = {"stage1_ensemble": stage1_preds}
    grid_spec = {"width": w, "height": h, "dx": 2000.0, "dy": -2000.0, "origin_x": 600000.0, "origin_y_top": 1560000.0}
    _, chs = pack_grid_channels(grid_preds, per_model, grid_row, grid_col, h, w)
    ch_names = {c["name"] for c in chs}
    assert {"ensemble_p50", "ensemble_p10", "ensemble_p90", "stage1_ensemble_p50", "stage1_ensemble_p10", "stage1_ensemble_p90"}.issubset(ch_names)

    admin = build_admin_summary(master_df, grid_preds, per_model, cycle_utc)
    assert "ensemble" in admin["models"] and "stage1_ensemble" in admin["models"]

    sid_override = station_preds_to_sid_map(local_map, loso_preds)
    st_latest = build_stations_latest_payload(
        meta_df, hist_df.iloc[[0, 2]], stn_cells, master_df, grid_preds, per_model, cycle_utc,
        station_ensemble_override=sid_override,
    )
    s1_rec = [s for s in st_latest["stations"] if s["station_id"] == "S1"][0]
    assert s1_rec["predicted"]["ensemble"]["p50"] == 21.0
    assert s1_rec["predicted"]["models"]["stage1_ensemble"]["p50"] == 20.0

    hist_payload = build_stations_history_7d_payload(
        hist_df, None, stn_cells, grid_preds, per_model, cycle_utc, station_ensemble_override=sid_override,
    )
    assert "ensemble" in hist_payload["model_eval_7d"] and "stage1_ensemble" in hist_payload["model_eval_7d"]

    # Real onnx_v4 Stage-2 parity + Pure-Sink check if models/onnx/stage2_assimilator exists locally
    real_cfgs = load_all_configs()
    real_models_root = PROJECT_ROOT / real_cfgs["pipeline"]["runtime"]["local_models_dir"]
    if (real_models_root / "stage2_assimilator").exists():
        real_preds, _ = run_stage2_full_grid(
            cycle_utc, real_models_root, real_cfgs["pipeline"], real_cfgs["models"],
            graph, nbr_raw, nbr_active, stage1_preds, latest_dyn, master_df,
        )
        assert np.all(np.isfinite(real_preds["p50"]))
        assert np.all(real_preds["p10"] <= real_preds["p50"]) and np.all(real_preds["p50"] <= real_preds["p90"])
        real_sink, _ = run_stage2_full_grid(
            cycle_utc, real_models_root, real_cfgs["pipeline"], real_cfgs["models"],
            graph, nbr_raw, zero_active, stage1_preds, latest_dyn, master_df,
        )
        assert np.allclose(real_sink["p50"], stage1_preds["p50"], atol=1e-4)
