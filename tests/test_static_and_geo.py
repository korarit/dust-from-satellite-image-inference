"""Tests for static assets, UTM47N O(1) grid mapping, and Thailand region classification."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ASSETS_DIR
from src.geo_constants import assign_aqi_category, assign_thailand_region, latlon_to_grid_rc


def test_static_assets_integrity():
    grid_path = ASSETS_DIR / "thailand_2km_master_grid.parquet"
    spec_path = ASSETS_DIR / "grid_spec.json"
    admin_path = ASSETS_DIR / "admin_grid_map.bin.gz"
    topo_path = ASSETS_DIR / "topo_grid_pack.bin.gz"
    graph_path = ASSETS_DIR / "gnn_anchor_graph.npz"

    assert grid_path.exists()
    assert spec_path.exists()
    assert admin_path.exists()
    assert topo_path.exists()
    assert graph_path.exists()

    df = pd.read_parquet(grid_path)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    assert len(df) == spec["n_valid_cells"] == 276317
    for col in ("tpi_index", "relief_m", "grid_row", "grid_col", "region", "region_id"):
        assert col in df.columns
        assert df[col].notna().all()

    raw_admin = gzip.decompress(admin_path.read_bytes())
    admin_arr = np.frombuffer(raw_admin, dtype=np.uint16).reshape(spec["height"], spec["width"])
    assert admin_arr.shape == (825, 437)
    assert np.count_nonzero(admin_arr) == len(df)

    topo_ch = spec.get("topo_pack_channels") or []
    assert len(topo_ch) == 8
    raw_topo = gzip.decompress(topo_path.read_bytes())
    topo_arr = np.frombuffer(raw_topo, dtype="<u2").reshape(len(topo_ch), spec["height"], spec["width"])
    topo_map = {c["name"]: c for c in topo_ch}
    sample_r, sample_c = int(df.iloc[100000]["grid_row"]), int(df.iloc[100000]["grid_col"])
    for col in ("elevation_m", "tpi_index", "slope_deg", "aspect_sin", "dist_coast_km"):
        c_desc = topo_map[col]
        decoded = topo_arr[c_desc["index"], sample_r, sample_c] / c_desc["scale"] + c_desc["offset"]
        assert abs(decoded - float(df.iloc[100000][col])) < 0.25

    with np.load(graph_path, allow_pickle=False) as z:
        assert z["cell_nbr_anchor_pos"].shape == (len(df), 6)
        assert z["cell_edge_feat"].shape == (len(df), 6, 6)
        assert np.all(np.isfinite(z["cell_edge_feat"]))
        assert float(z["cell_edge_valid"].mean()) > 0.99

    # Cross-repo bit-exact TPI & relief check against dust-prediction-satelite MultiResolutionGridEngine
    sat_repo = PROJECT_ROOT.parent / "dust-prediction-satelite"
    if sat_repo.exists():
        import subprocess
        code = (
            f"import sys; sys.path.insert(0, r'{sat_repo}');"
            "import numpy as np, pandas as pd;"
            "from src.features.grid_engine import MultiResolutionGridEngine;"
            f"src = pd.read_parquet(r'{sat_repo / 'data' / 'geo' / 'thailand_2km_master_grid.parquet'}');"
            "eng = MultiResolutionGridEngine();"
            "rt = src['tpi_index'].to_numpy() if 'tpi_index' in src.columns else eng.compute_tpi_index(src, radius_km=6.0);"
            "rr = src['relief_m'].to_numpy() if 'relief_m' in src.columns else eng.compute_local_relief(src, radius_km=2.0);"
            f"dst = pd.read_parquet(r'{grid_path}');"
            "print(float(np.max(np.abs(rt - dst['tpi_index'].to_numpy()))), float(np.max(np.abs(rr - dst['relief_m'].to_numpy()))))"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        d_tpi, d_rel = [float(x) for x in proc.stdout.strip().split()]
        assert d_tpi == 0.0 and d_rel == 0.0


def test_utm47_o1_lookup_exact_match():
    df = pd.read_parquet(ASSETS_DIR / "thailand_2km_master_grid.parquet")
    spec = json.loads((ASSETS_DIR / "grid_spec.json").read_text(encoding="utf-8"))

    sample = df.iloc[[0, 50000, 135000, 276316]]
    r, c, in_b = latlon_to_grid_rc(
        sample["centroid_lat"].to_numpy(),
        sample["centroid_lon"].to_numpy(),
        spec,
    )
    assert np.all(in_b)
    assert np.array_equal(r, sample["grid_row"].to_numpy())
    assert np.array_equal(c, sample["grid_col"].to_numpy())


def test_regions_and_aqi_categories():
    assert assign_thailand_region(18.79, 98.98) == "north"
    assert assign_thailand_region(16.43, 102.82) == "northeast"
    assert assign_thailand_region(13.75, 100.50) == "central"
    assert assign_thailand_region(12.68, 101.28) == "east"
    assert assign_thailand_region(7.01, 100.47) == "south"

    cats = assign_aqi_category(np.array([10.0, 20.0, 30.0, 50.0, 90.0]))
    assert cats.tolist() == [0, 1, 2, 3, 4]
