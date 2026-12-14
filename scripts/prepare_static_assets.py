"""
One-time Static Asset Builder for dust-predtion-inference.

Reads `thailand_2km_master_grid.parquet` from `dust-prediction-satelite` (or `--src-grid`)
and generates lightweight inference-ready static assets under `assets/`:
  1. thailand_2km_master_grid.parquet  (adds tpi_index, relief_m, grid_row, grid_col, region, region_id)
  2. grid_spec.json                     (exact 437x825 UTM47N raster transform + AQI & region legends)
  3. admin_grid_map.bin.gz              (437x825 uint16 region IDs: 0=nodata, 1..5=regions)
  4. gnn_anchor_graph.npz               (station-spaced anchor nodes & K=6 edge features for st_sat_gnn)

Usage:
  python scripts/prepare_static_assets.py \
      --src-grid ../dust-prediction-satelite/data/geo/thailand_2km_master_grid.parquet
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import pyproj
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ASSETS_DIR
from src.export.grid_outputs import pack_static_topo_grid
from src.geo_constants import (
    AQI_CATEGORY_NAMES_EN,
    AQI_CATEGORY_NAMES_TH,
    AQI_COLOR_HEX,
    REGION_ID_MAP,
    REGION_LABELS_TH,
    THAILAND_AQI_THRESHOLDS_PM25,
    THAILAND_REGIONS,
    assign_thailand_region_vectorized,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PrepareStaticAssets")


def compute_tpi_and_relief(
    lons: np.ndarray,
    lats: np.ndarray,
    elevs: np.ndarray,
    tpi_radius_km: float = 6.0,
    relief_radius_km: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes TPI (r=6 km) and local relief (r=2 km) bit-exact with MultiResolutionGridEngine
    in dust-prediction-satelite (projecting centroid_lon/lat -> EPSG:32647 km).
    """
    n = len(elevs)
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32647", always_xy=True)
    xm, ym = to_utm.transform(np.asarray(lons, dtype=float), np.asarray(lats, dtype=float))
    coords_km = np.column_stack([xm / 1000.0, ym / 1000.0])
    tree = cKDTree(coords_km)
    elev_f = np.asarray(elevs, dtype=float)

    # 1. TPI = elev - mean(elev within 6 km)
    idx_lists = tree.query_ball_point(coords_km, r=tpi_radius_km)
    counts = np.array([len(v) for v in idx_lists], dtype=np.int64)
    if counts.sum() > 0:
        flat = np.concatenate([np.asarray(v, dtype=np.int64) for v in idx_lists if len(v) > 0])
        cell_ids = np.repeat(np.arange(n, dtype=np.int64), counts)
        flat_vals = elev_f[flat]
        valid = np.isfinite(flat_vals)
        sums = np.bincount(cell_ids, weights=np.where(valid, flat_vals, 0.0), minlength=n)
        v_cnt = np.bincount(cell_ids, weights=valid.astype(np.float64), minlength=n)
        mean_surr = np.where(v_cnt > 0, sums / np.maximum(v_cnt, 1.0), elev_f)
        mean_surr = np.where(counts > 1, mean_surr, elev_f)
        tpi = (elev_f - mean_surr).astype(np.float32)
    else:
        tpi = np.zeros(n, dtype=np.float32)

    # 2. Relief = max(elev) - min(elev) within 2 km (vectorized C-level reduction matching GridEngine)
    rel_lists = tree.query_ball_point(coords_km, r=relief_radius_km)
    rel_counts = np.array([len(v) for v in rel_lists], dtype=np.int64)
    relief = np.zeros(n, dtype=np.float32)
    if rel_counts.sum() > 0:
        flat_r = np.concatenate([np.asarray(v, dtype=np.int64) for v in rel_lists if len(v) > 0])
        cell_ids_r = np.repeat(np.arange(n, dtype=np.int64), rel_counts)
        flat_vals_r = elev_f[flat_r]
        valid_r = np.isfinite(flat_vals_r)
        fmax = np.full(n, -np.inf)
        fmin = np.full(n, np.inf)
        np.maximum.at(fmax, cell_ids_r[valid_r], flat_vals_r[valid_r])
        np.minimum.at(fmin, cell_ids_r[valid_r], flat_vals_r[valid_r])
        relief = np.where(rel_counts > 1, (fmax - fmin).astype(np.float32), np.float32(0.0)).astype(np.float32)
        relief[~np.isfinite(relief)] = np.float32(0.0)
    return tpi, relief


def select_anchor_nodes(
    coords_km: np.ndarray,
    spacing_km: float = 65.0,
) -> np.ndarray:
    """
    Selects spatially well-distributed anchor cells across Thailand (~250-320 nodes)
    matching real weather/monitoring station spacing for st_sat_gnn neighbor context.
    """
    grid_bins = np.column_stack([
        np.floor(coords_km[:, 0] / spacing_km).astype(np.int32),
        np.floor(coords_km[:, 1] / spacing_km).astype(np.int32),
    ])
    # Pick cell closest to each spatial bin centroid for determinism
    bin_df = pd.DataFrame({
        "bx": grid_bins[:, 0],
        "by": grid_bins[:, 1],
        "x": coords_km[:, 0],
        "y": coords_km[:, 1],
        "idx": np.arange(len(coords_km), dtype=np.int32),
    })
    bin_means = bin_df.groupby(["bx", "by"], as_index=False)[["x", "y"]].transform("mean")
    bin_df["d2"] = (bin_df["x"] - bin_means["x"]) ** 2 + (bin_df["y"] - bin_means["y"]) ** 2
    chosen = bin_df.sort_values(["bx", "by", "d2", "idx"]).drop_duplicates(["bx", "by"])
    return np.sort(chosen["idx"].to_numpy(dtype=np.int32))


def build_gnn_anchor_graph(
    coords_km: np.ndarray,
    elevs: np.ndarray,
    anchor_indices: np.ndarray,
    k_neighbors: int = 6,
    min_dist_km: float = 15.0,
    max_dist_km: float = 250.0,
) -> Dict[str, np.ndarray]:
    """
    Precomputes K=6 station-spaced anchor neighbors and 6-dim edge geometry
    matching SpatioTemporalGraphIndex for all 276,317 cells.
    """
    n_cells = len(coords_km)
    n_anchors = len(anchor_indices)
    anchor_xy = coords_km[anchor_indices]
    anchor_elev = elevs[anchor_indices]
    tree = cKDTree(anchor_xy)

    q_k = min(n_anchors, k_neighbors + 6)
    dists, idxs = tree.query(coords_km, k=q_k)
    if q_k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    cell_nbr_anchor_pos = np.full((n_cells, k_neighbors), -1, dtype=np.int16)
    cell_edge_feat = np.zeros((n_cells, k_neighbors, 6), dtype=np.float32)
    cell_edge_valid = np.zeros((n_cells, k_neighbors), dtype=np.float32)
    dist_scale = max(float(max_dist_km), 1.0)

    for i in range(n_cells):
        slot = 0
        for d_val, a_pos in zip(dists[i], idxs[i]):
            a_int = int(a_pos)
            if not np.isfinite(d_val) or d_val < min_dist_km or d_val > max_dist_km:
                continue
            dx = float(anchor_xy[a_int, 0] - coords_km[i, 0])
            dy = float(anchor_xy[a_int, 1] - coords_km[i, 1])
            az = math.atan2(dx, dy)
            d_el = float(anchor_elev[a_int] - elevs[i])
            cell_nbr_anchor_pos[i, slot] = a_int
            cell_edge_feat[i, slot] = [
                dx / dist_scale,
                dy / dist_scale,
                float(d_val) / dist_scale,
                math.sin(az),
                math.cos(az),
                float(np.clip(d_el / 1000.0, -3.0, 3.0)),
            ]
            cell_edge_valid[i, slot] = 1.0
            slot += 1
            if slot >= k_neighbors:
                break

    return {
        "anchor_cell_indices": anchor_indices.astype(np.int32),
        "cell_nbr_anchor_pos": cell_nbr_anchor_pos,
        "cell_edge_feat": cell_edge_feat,
        "cell_edge_valid": cell_edge_valid,
    }


def prepare_assets(src_grid_path: Path, out_dir: Path = ASSETS_DIR) -> None:
    """Builds all static assets into `out_dir`."""
    if not src_grid_path.exists():
        raise FileNotFoundError(f"Source master grid not found: {src_grid_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Reading master grid from %s ...", src_grid_path)
    df = pd.read_parquet(src_grid_path).copy()

    # Standardize coordinate columns
    lats = df["centroid_lat"].to_numpy(dtype=np.float64)
    lons = df["centroid_lon"].to_numpy(dtype=np.float64)
    ux = df["utm_x"].to_numpy(dtype=np.float64)
    uy = df["utm_y"].to_numpy(dtype=np.float64)
    elevs = df["elevation_m"].to_numpy(dtype=np.float64)
    coords_km = np.column_stack([ux / 1000.0, uy / 1000.0])

    # Derive exact 2km UTM47N lattice geometry
    ux_sorted = np.sort(np.unique(np.round(ux, 1)))
    uy_sorted = np.sort(np.unique(np.round(uy, 1)))
    dx = float(np.median(np.diff(ux_sorted)))
    dy = float(-np.median(np.diff(uy_sorted)))
    origin_x = float(ux_sorted[0])
    origin_y_top = float(uy_sorted[-1])
    width = int(round((ux_sorted[-1] - origin_x) / dx)) + 1
    height = int(round((origin_y_top - uy_sorted[0]) / abs(dy))) + 1

    grid_col = np.rint((ux - origin_x) / dx).astype(np.int32)
    grid_row = np.rint((uy - origin_y_top) / dy).astype(np.int32)
    assert int(grid_col.min()) == 0 and int(grid_col.max()) == width - 1
    assert int(grid_row.min()) == 0 and int(grid_row.max()) == height - 1

    logger.info("Grid lattice: %dx%d (dx=%.1f, dy=%.1f), %d active cells", width, height, dx, dy, len(df))

    if "tpi_index" not in df.columns or "relief_m" not in df.columns:
        logger.info("Computing tpi_index (6 km) and relief_m (2 km) aligned with GridEngine...")
        tpi, relief = compute_tpi_and_relief(lons, lats, elevs)
        df["tpi_index"] = tpi
        df["relief_m"] = relief

    regions = assign_thailand_region_vectorized(lats, lons)
    region_ids = np.array([REGION_ID_MAP[r] for r in regions], dtype=np.uint16)

    df["grid_row"] = grid_row
    df["grid_col"] = grid_col
    df["region"] = pd.Series(regions, dtype=str)
    df["region_id"] = region_ids
    if "coriolis_param" in df.columns:
        df = df.drop(columns=["coriolis_param"])

    master_out = out_dir / "thailand_2km_master_grid.parquet"
    df.to_parquet(master_out, compression="snappy", index=False)
    logger.info("Saved enriched master grid -> %s", master_out)

    topo_gz, topo_channels = pack_static_topo_grid(df, height, width)

    # Save grid_spec.json (includes static topo_pack_channels descriptor)
    grid_spec = {
        "version": "1.0",
        "crs": "EPSG:32647",
        "width": width,
        "height": height,
        "dx": dx,
        "dy": dy,
        "origin_x": origin_x,
        "origin_y_top": origin_y_top,
        "n_valid_cells": int(len(df)),
        "bbox_wgs84": {
            "lat_min": round(float(lats.min()), 6),
            "lat_max": round(float(lats.max()), 6),
            "lon_min": round(float(lons.min()), 6),
            "lon_max": round(float(lons.max()), 6),
        },
        "regions": {
            str(REGION_ID_MAP[r]): {"key": r, "label_th": REGION_LABELS_TH[r]}
            for r in THAILAND_REGIONS
        },
        "aqi_pm25": {
            "thresholds": list(THAILAND_AQI_THRESHOLDS_PM25),
            "names_en": list(AQI_CATEGORY_NAMES_EN),
            "names_th": list(AQI_CATEGORY_NAMES_TH),
            "colors_hex": list(AQI_COLOR_HEX),
        },
        "topo_pack_channels": topo_channels,
    }
    spec_out = out_dir / "grid_spec.json"
    with open(spec_out, "w", encoding="utf-8") as f:
        json.dump(grid_spec, f, ensure_ascii=False, indent=2)
    logger.info("Saved grid_spec.json -> %s", spec_out)

    # Save admin_grid_map.bin.gz (437x825 uint16: 0=nodata, 1..5=region_id)
    admin_raster = np.zeros((height, width), dtype=np.uint16)
    admin_raster[grid_row, grid_col] = region_ids
    admin_out = out_dir / "admin_grid_map.bin.gz"
    with gzip.open(admin_out, "wb", compresslevel=6) as f:
        f.write(admin_raster.tobytes())
    logger.info("Saved admin_grid_map.bin.gz -> %s (%d bytes)", admin_out, admin_out.stat().st_size)

    # Save static topo_grid_pack.bin.gz (437x825x8 uint16)
    topo_out = out_dir / "topo_grid_pack.bin.gz"
    topo_out.write_bytes(topo_gz)
    logger.info("Saved topo_grid_pack.bin.gz -> %s (%d bytes)", topo_out, topo_out.stat().st_size)

    # Save gnn_anchor_graph.npz
    logger.info("Building station-spaced GNN anchor graph (~65 km spacing)...")
    anchors = select_anchor_nodes(coords_km, spacing_km=65.0)
    graph_data = build_gnn_anchor_graph(coords_km, elevs, anchors, k_neighbors=6, min_dist_km=5.0, max_dist_km=250.0)
    graph_out = out_dir / "gnn_anchor_graph.npz"
    np.savez_compressed(graph_out, **graph_data)
    logger.info(
        "Saved gnn_anchor_graph.npz -> %s (%d anchors, valid edge rate=%.2f%%)",
        graph_out, len(anchors), float(graph_data["cell_edge_valid"].mean() * 100.0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build static assets for dust-predtion-inference")
    parser.add_argument(
        "--src-grid",
        type=Path,
        default=PROJECT_ROOT.parent / "dust-prediction-satelite" / "data" / "geo" / "thailand_2km_master_grid.parquet",
    )
    parser.add_argument("--out-dir", type=Path, default=ASSETS_DIR)
    args = parser.parse_args()
    prepare_assets(args.src_grid, args.out_dir)


if __name__ == "__main__":
    main()
