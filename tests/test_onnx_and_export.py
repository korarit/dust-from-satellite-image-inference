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
    from src.jobs.run_all import _resolve_active_manifests

    cfgs = load_all_configs()
    models_root = PROJECT_ROOT / cfgs["pipeline"]["runtime"]["local_models_dir"]
    if not any(models_root.rglob("*.onnx")):
        return

    expected = {"ir_pinball", "ir_hybrid", "temporal_ir_net", "st_sat_gnn"}
    day_res = _resolve_active_manifests(
        pd.Timestamp("2026-12-14 06:00:00+00:00"), models_root, cfgs["pipeline"], cfgs["models"]
    )
    night_res = _resolve_active_manifests(
        pd.Timestamp("2026-12-14 15:00:00+00:00"), models_root, cfgs["pipeline"], cfgs["models"]
    )
    assert {r[0] for r in day_res} == expected
    assert all(r[2] == "day" for r in day_res)
    assert {r[0] for r in night_res} == expected
    assert all(r[2] == "night" for r in night_res)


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
