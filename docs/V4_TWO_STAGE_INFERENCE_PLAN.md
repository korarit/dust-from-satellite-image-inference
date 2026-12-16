# V4 Two-Stage Inference Implementation Plan (`Stage-1 Prod-4` + `Stage-2 ONNX Assimilator`)

> **Target Repo**: `dust-predtion-inference`  
> **Target Model Release**: `onnx_v4` (`2026-12-16`: Stage-1 Prod-4 + Stage-2 Topography-Aware Residual Cross-Attention ONNX)  
> **Core Goal**: Upgrade live hourly 2 km PM2.5 inference from v3 (1-stage) to **v4 2-Stage**, while publishing **both 1-Stage (`stage1_ensemble`) and 2-Stage (`ensemble`)** side-by-side across grid maps, regional summaries, and 7-day station evaluation with **zero Frontend schema breakage**.

---

## 1. Confirmed Design Decisions & Verified Baseline

### Confirmed Decisions
| Topic | Decision |
|---|---|
| **Stage-1 Ensemble** | **Prod-4** (`ir_pinball: 0.30`, `ir_hybrid: 0.25`, `temporal_ir_net: 0.15`, `st_sat_gnn: 0.30`) — fast CPU execution on GitHub Actions |
| **FIRMS Feature Schema** | Support **`v4_3feat`** first (`hotspot_count_100km_24h`, `hotspot_log_frp_100km_24h`, `hotspot_upwind_frp_200km_48h` matching `onnx_v4`), with config switch ready for **`v41_gaussian_1feat`** after next retrain |
| **Dual 1-Stage + 2-Stage Output** | Primary `ensemble` = **2-Stage ONNX + Asymmetric CQR**; Comparison `stage1_ensemble` = **1-Stage Prod-4** inside `per_model_preds` (exported across grid pack, history grid, admin summary, station latest, station 7d history, and `live_model_eval`) |
| **Grid Map `< 3 km` Policy** | `min_excl_km_grid = 0.0` (allows grid pixels directly overlapping an active station to assimilate smoothly) |
| **Station Eval Policy** | `min_excl_km_eval = 3.0` + strict self-exclusion (**Strict LOSO**) for all station-level predictions saved to `stations/latest.json.gz` and `stations/history_7d.json.gz` so 7-day rolling MAE/RMSE/Bias/R² is 100% leak-free |
| **Stage-1 Prior Feed to Stage-2** | Always pass **raw Stage-1 `[p10, p50, p90]` (pre-CQR)** into Stage-2, and apply **Stage-2 Asymmetric CQR** at the final output |

### Verified Benchmark Reference (24h Live Strict LOSO & 2026 OOT)
- **24h Live Evaluation (`2026-12-15 17:00` – `2026-12-16 14:00 UTC`, `N=1,385` paired rows / `178` stations >= 4 pts)**:
  - `Stage-1 v4 Prod-4`: `MAE=9.794`, `RMSE=12.827`, `Bias=-0.511`, `R²=0.1121`, `r=0.3597`, `AQI Acc=38.77%`, Win Rate vs GISTDA `82/178 (46.1%)`
  - `Stage-2 ONNX LOSO (Prod-4)`: `MAE=6.966`, `RMSE=9.648`, `Bias=-1.640`, `R²=0.4977`, `r=0.7224`, `AQI Acc=56.10%`, **Win Rate vs GISTDA `127/178 (71.3%)`**, **CQR Cov80% = `77.5%` (width `20.81`)**
  - `GISTDA` reference: `MAE=9.058`, `RMSE=11.882`, `Bias=+6.348`, `R²=0.2382`, `r=0.7909`, `AQI Acc=47.87%`
- **2026 OOT (`N=157,462` rows, stitched Day+Night)**:
  - Stage-1 Prior → Stage-2: `MAE 5.908 → 4.345`, `RMSE 9.738 → 7.978`, `R² 0.7266 → 0.8165`, `r 0.8627 → 0.9057`, `AQI Acc 61.92% → 72.78%`, `CQR Cov80% = 85.17%`, `sink_only_mae = 5.908` (exact Stage-1 fallback when 0 neighbors).

---

## 2. End-to-End Architecture & Data Flow

```mermaid
flowchart TD
    A["Himawari-9 S3 + Open-Meteo ECMWF + NASA FIRMS (72h)"] --> B["assemble_and_cache_snapshot()\n+ Causal FIRMS Features -> LocalRingBuffer (53 dyn cols)"]
    C["Air4Thai Live + 7d History\n(R2 stations/history_7d.json.gz)"] --> G["Neighbor Causal Residuals (<=6h)\nobs(t,t-3h,t-6h) vs stage1_ensemble(t,t-3h,t-6h)"]
    B --> D["Stage-1 ONNX (Prod-4, Day/Night)\nir_pinball, ir_hybrid, temporal_ir_net, st_sat_gnn"]
    D --> E["stage1_raw_preds [p10, p50, p90]\n(pre-CQR, center_shifted)"]
    E --> G
    E --> F1["Export as per_model_preds['stage1_ensemble']\n(1-Stage Comparison)"]
    E --> S2G["Stage-2 ONNX Full Grid (~128k cells)\nCached Grid-to-Station Graph + DEM Ridge Barrier\nmin_excl_km_grid = 0.0 + Asymmetric CQR"]
    G --> S2G
    E --> S2E["Stage-2 ONNX Station Eval (~183 cells, <0.1s)\nStrict LOSO: min_excl_km_eval = 3.0 + Self Excluded\n+ Asymmetric CQR"]
    G --> S2E
    S2G --> OUT1["grid_pack.bin.gz + history/grid\noverlay_3857.png + admin_summary.json.gz\n(ensemble = 2-Stage, stage1_ensemble = 1-Stage)"]
    S2E --> OUT2["stations/latest.json.gz + stations/history_7d.json.gz\nlive_model_eval: ensemble (2-Stage LOSO) vs stage1_ensemble (1-Stage)"]
    F1 --> OUT1
    F1 --> OUT2
```

### Why `stage1_ensemble` Inside `per_model_preds` Works Cleanly
1. **`grid_pack.bin.gz`**: Automatically emits `ensemble_{p50,p10,p90}` (2-Stage) and `stage1_ensemble_{p50,p10,p90}` (1-Stage) alongside the 4 base models and satellite aux channels.
2. **`history/grid/{date}/{HHMM}_pack.bin.gz`**: Automatically saves `ensemble_p50` (2-Stage) and `stage1_ensemble_p50` (1-Stage) for timeline playback comparison.
3. **`admin_summary.json.gz`**: Automatically computes national and 5-region stats for both `models["ensemble"]` and `models["stage1_ensemble"]`.
4. **`stations/history_7d.json.gz`**: Automatically records `pred_history[sid]["models"]["ensemble"]` (2-Stage Strict LOSO) and `["stage1_ensemble"]` (1-Stage), enabling:
   - Automatic 7-day rolling `live_model_eval` (`MAE`, `RMSE`, `Bias`, `R²`) comparing 1-Stage vs 2-Stage.
   - Zero-recomputation 6h lookback Stage-1 prior archive (`r_lag0`, `r_lag3h`, `r_lag6h`) without feedback loops (never feeding Stage-2 predictions back into residual computation).

---

## 3. Phase-by-Phase Implementation Plan

### Phase 1 — Static Assets & Model Sync (`assets/`, `src/jobs/sync_models.py`)
1. **Replace Master Grid with Repaired DEM**:
   - Copy `e:\water-analysis-project\dust-prediction-satelite\data\geo\thailand_2km_master_grid.parquet` (with 8 repaired DEM/terrain columns) into `assets/thailand_2km_master_grid.parquet`.
   - Re-run `python scripts/prepare_static_assets.py` to regenerate `assets/topo_grid_pack.bin.gz` and `assets/gnn_anchor_graph.npz` from the repaired DEM.
   - Publish updated static metadata via `--sync-meta`.
2. **Stage ONNX v4 Bundles**:
   - Place `onnx_v4` bundles for Prod-4 (`dl_v2/{ir_pinball,ir_hybrid,st_sat_gnn}`, `day_night_dl/temporal_ir_net`) and `stage2_assimilator/exp_2km_full_ecmwf_air4thai_{day,night}_pm25/onnx/` into `models/onnx/` and R2 `internal/models/onnx/`.
3. **Upgrade `src/jobs/sync_models.py`**:
   - Instead of skipping sync whenever `any(local_dir.rglob("*.onnx"))` is true, verify that every enabled Stage-1 model manifest AND the Stage-2 (`day`/`night`) manifests listed in `configs/models.yaml` exist locally before skipping download (add `--force` CLI option).

---

### Phase 2 — NASA FIRMS Ingestion & Ring Buffer (`src/ingest/firms.py`, `src/geo_constants.py`, `src/features/`)
1. **Create `src/ingest/firms.py`**:
   - Fetch recent 72h hotspots covering Thailand + upwind neighbors (`bbox = 95.0, 4.5, 108.0, 23.0`) from NASA FIRMS NRT endpoints (`VIIRS_NOAA20_NRT`, `VIIRS_NOAA21_NRT`, `MODIS_NRT`, with optional `FIRMS_MAP_KEY` from `.env` / GitHub Secrets or public NRT fallback CSV URLs).
   - Cache deduplicated hotspot table (`lat`, `lon`, `frp`, `acq_ts_sec`, `ux_km`, `uy_km`) to R2 (`v1/latest/firms_72h.json.gz` or local `cache/firms_72h.parquet`) with `cache_ttl_hours: 3.0`.
   - Graceful degradation: if FIRMS endpoints fail/timeout and no cache exists, log a warning and return an empty DataFrame (all hotspot features default cleanly to `0.0`).
   - Implement `compute_causal_hotspot_features(grid_lats, grid_lons, wind_u10, wind_v10, cycle_utc, hotspots_df, schema_mode="v4_3feat")`:
     - `v4_3feat` (default for current `onnx_v4`): exact 3-feature causal formula (`hotspot_count_100km_24h`, `hotspot_log_frp_100km_24h`, `hotspot_upwind_frp_200km_48h`) matching training.
     - `v41_gaussian_1feat` (ready for next retrain): single Gaussian-plume feature `hotspot_upwind_frp_200km_48h` (matching `dust-prediction-satelite` commit `2d49b0a`).
2. **Update `src/geo_constants.py` & `src/features/pipeline.py`**:
   - Define `HOTSPOT_V4_COLUMNS = ["hotspot_count_100km_24h", "hotspot_log_frp_100km_24h", "hotspot_upwind_frp_200km_48h"]` and append active FIRMS columns to `FULL_ECMWF_COLUMNS` / `DYN_FEATURE_COLUMNS` (50 → 53 dynamic columns for `v4_3feat`).
   - Compute causal FIRMS features once per cycle inside `assemble_and_cache_snapshot()` using the snapshot's `wind_u10`/`wind_v10` and persist them directly into the quantized `LocalRingBuffer` `.npz` snapshot (avoids recomputing 17 slots × 128k cells on every hourly run).
3. **Backward-Compatible Ring Buffer Read (`src/features/ring_buffer.py`)**:
   - In `load_snapshot_dict()` / `assemble_causal_sequence()`, if a legacy v3 `.npz` snapshot lacks the 3 FIRMS columns, safely fill missing columns with `0.0` (float32) rather than raising `KeyError`.
4. **Update `configs/pipeline.yaml`, `configs/r2.yaml`, `.env.example`**:
   - Add `firms:` config block (`schema_mode: "v4_3feat"`, `bbox`, `lookback_days: 3`, `cache_ttl_hours: 3.0`, `sources`, `timeout_sec: 25`).
   - Add `latest_firms: "v1/latest/firms_72h.json.gz"` to `configs/r2.yaml` and `# FIRMS_MAP_KEY=` to `.env.example`.

---

### Phase 3 — Stage-2 ONNX Runner & Cached Grid-to-Station Graph (`src/inference/stage2_runner.py`)
Create `src/inference/stage2_runner.py` using **pure NumPy + SciPy + PyProj + ONNX Runtime** (zero PyTorch dependency in production):

1. **Manifest Discovery & Fold Scaler**:
   - Discover `models/onnx/stage2_assimilator/exp_2km_full_ecmwf_air4thai_{day,night}_pm25/onnx/onnx_manifest.json`.
   - Reuse `NumpyFoldScaler` logic (supporting `columns`, `binary_mask`, `center`, `scale`, `clip_value`) for each fold's `query_scaler` plus `(nbr_center, nbr_scale)`.
2. **Cached Static Grid-to-Station Graph (`cache/stage2_grid_graph.npz`)**:
   - Compute deterministic SHA-256 hash of sorted `(station_id, round(lat, 5), round(lon, 5))` for all active Air4Thai stations.
   - If cached `.npz` hash matches, load immediately (`< 0.5s`); otherwise build and save:
     - For every cell `i` in `master_df` (~128k cells), query `K_pool = 24` nearest stations within `max_dist_km = 200.0` via `cKDTree` in UTM47N km.
     - Precompute static edge base `(N_cells, 24, 8)`: `[dx/200, dy/200, dist/200, log1p(dist)/log1p(200), sin_az, cos_az, delta_elev_km, ridge_barrier_km]` using 16-point DEM path sampling (`compute_ridge_barriers_for_pairs` formula from training).
     - Also store `cell_nbr_station_idx (N_cells, 24)` and `cell_nbr_dist_km (N_cells, 24)` so runtime can filter `dist >= min_excl_km` (`0.0` for grid, `3.0` + `station_id != self` for Strict LOSO eval) without rebuilding the graph!
3. **Causal Station Residual Table (`t`, `t-3h`, `t-6h`)**:
   - Inputs: `history_7d_df` (Air4Thai hourly obs), `pred_history` (containing past `stage1_ensemble` `p50`), plus current cycle `stage1_raw_preds` (`p10, p50, p90`) and `cloud_occluded_flag` at `station_cells`.
   - For each station `s`:
     - Match latest valid `obs` within `[t - 6h, t]` (`tol <= 1800s` at canonical lags `0h, 3h, 6h`).
     - Compute `r_lag0 = log1p(obs_lag0) - log1p(s1_p50_lag0)`, `r_lag3h`, `r_lag6h`, `r_trend = r_lag0 - r_lag6h`, `age_hours_norm = age_h / 6.0`, `nbr_log_obs`, `nbr_log_p50`, `nbr_log_width`, `nbr_elev_m`, `nbr_cloud_flag`.
     - If `stage1_ensemble` history is missing at `t-3h`/`t-6h` (e.g., cold start), gracefully fall back to `r_lag0` (identical to training's missing-lag fallback in `Stage2ResidualDataset`).
     - If `0` stations have valid obs (`Air4Thai outage`), set `nbr_valid = 0` → Pure-Sink mathematically preserves `stage1_p50` exactly.
4. **Batched ONNX Execution (`batch_size = 1024`)**:
   - Build query features (`21` columns in exact `STAGE2_QUERY_COLS` order from `stage1_raw_preds`, latest snapshot dynamic features, repaired DEM static features, and `hotspot_upwind_frp_200km_48h`).
   - Run all 3 folds (`fold_0.onnx`, `fold_1.onnx`, `fold_2.onnx`) for the resolved `day`/`night` regime, average `[p10, p50, p90]`, enforce `p10 <= p50 <= p90`, and apply Stage-2 Asymmetric CQR margins (`c_low`, `c_high`).
   - Expose two entrypoints:
     - `run_stage2_full_grid(...)` with `min_excl_km = 0.0` → returns `stage2_grid_preds` (`~128k` cells) + diagnostics (`n_active_stations`, `mean_active_nbrs`).
     - `run_stage2_station_loso(...)` with `min_excl_km = 3.0` and strict `nbr_sid != query_sid` on `station_cells` (`~183` cells, `< 0.1s`) → returns `stage2_station_loso_preds` for fair station publishing & `live_model_eval`.

---

### Phase 4 — Configs, Orchestration & Bootstrap (`configs/`, `src/inference/`, `src/jobs/`, `src/export/`)
1. **`configs/models.yaml`**:
   - Keep Prod-4 weights (`ir_pinball: 0.30`, `ir_hybrid: 0.25`, `temporal_ir_net: 0.15`, `st_sat_gnn: 0.30`) and update `oot_mae_ref` to `2026-12-16` v4 values.
   - Set per-model Stage-1 `cqr` margins to `0.0` (remove stale v3 margins so `stage1_raw_preds` feeds Stage-2 cleanly).
   - Add `stage2:` block:
     ```yaml
     stage2:
       enabled: true
       suite_subdir: "stage2_assimilator"
       routing: "day_night"
       k_neighbors: 10
       k_pool: 24
       max_dist_km: 200.0
       min_excl_km_grid: 0.0
       min_excl_km_eval: 3.0
       max_lag_hours: 6.0
       batch_size: 1024
       cqr:
         target_coverage: 0.80
         day: { c_low: 1.3408, c_high: 3.2937 }
         night: { c_low: 1.1315, c_high: 3.2027 }
     ```
2. **`src/inference/cycle_runner.py`**:
   - Return raw pre-CQR `stage1_preds` cleanly (preserving `[p10, p50, p90]` via `center_shifted`) alongside `per_model_preds`.
   - Add `resolve_stage2_manifest(cycle_utc, models_root, p_cfg, m_cfg)` for fail-fast validation before ingestion.
3. **`src/jobs/run_all.py`**:
   - Load `existing_history_7d` from R2 even in `--mode grid_only` when `stage2.enabled` is true (so Stage-2 always has Air4Thai 6h neighbor history).
   - Fetch/load FIRMS 72h and pass into `assemble_and_cache_snapshot()`.
   - Run Stage-1 Prod-4 → `stage1_preds`, `per_model_preds`.
   - Attach `per_model_preds["stage1_ensemble"] = stage1_preds` so **1-Stage** is exported everywhere automatically.
   - If `stage2.enabled` and Stage-2 manifest exists:
     - Run `run_stage2_full_grid(...)` (`min_excl_km = 0.0`) → `ensemble_preds` (used for `grid_pack.bin.gz`, `history/grid`, `overlay_3857.png`, `admin_summary.json.gz`).
     - Run `run_stage2_station_loso(...)` (`min_excl_km = 3.0`, self-excluded) → `station_ensemble_preds` (used for `stations/latest.json.gz` and `stations/history_7d.json.gz` so `live_model_eval` compares `ensemble` 2-Stage LOSO vs `stage1_ensemble` 1-Stage fairly).
   - Else (fallback when Stage-2 disabled/missing): `ensemble_preds = station_ensemble_preds = stage1_preds`.
4. **`src/export/manifest.py`**:
   - Add `stage1_ensemble` entry to `build_models_registry()` and include `stage2` metadata block (`enabled`, `min_excl_km_grid`, `min_excl_km_eval`, `cqr`) in `models_registry.json` and `manifest.json`.
5. **`src/jobs/bootstrap.py`**:
   - Fetch FIRMS 72h during ring buffer bootstrap so all 48h historical snapshots include causal FIRMS features.
   - Update `--backfill-preds-hours` to run sequentially:
     1. Compute & record `stage1_ensemble` (+ 4 base models) across historical slots.
     2. Run `run_stage2_station_loso(...)` chronologically over those slots using the backfilled `stage1_ensemble` priors + Air4Thai `hist_df` → write `ensemble` (2-Stage LOSO) into `pred_history` so 48h comparison charts (1-Stage vs 2-Stage) are immediately populated on Day 1.

---

### Phase 5 — CI/CD & Verification (`workflows/`, `tests/`)
1. **GitHub Actions (`.github/workflows/dust-pipeline.yml` & `bootstrap.yml`)**:
   - Pass `FIRMS_MAP_KEY: ${{ secrets.FIRMS_MAP_KEY }}` in workflow `env`.
   - Cache `cache/stage2_grid_graph.npz` alongside `cache/ring_buffer` (or store inside `cache/ring_buffer/` or a combined `cache` restore/save step) so the ~128k grid DEM ridge barrier graph is reused across hourly runs.
2. **Unit & Integration Tests (`tests/`)**:
   - `tests/test_ingest_and_features.py`: Verify `v4_3feat` and `v41_gaussian_1feat` causal FIRMS calculations (no future hotspots), empty-FIRMS graceful `0.0` fallback, and ring buffer backward compatibility with v3 50-col snapshots.
   - `tests/test_onnx_and_export.py`:
     - Verify `stage2_runner` ONNX parity (real `onnx_v4/stage2_assimilator` bundles if present, plus mock ONNX session for CI).
     - Verify **Pure-Sink fallback** (`0` valid stations → `stage2 p50 == stage1 p50`).
     - Verify **Strict LOSO** (`min_excl_km_eval = 3.0`, `query_sid` never appears in neighbor list) vs **Grid mode** (`min_excl_km_grid = 0.0`).
     - Verify both `ensemble` (2-Stage) and `stage1_ensemble` (1-Stage) appear in `grid_pack` channels, `admin_summary`, `stations/latest`, `stations/history_7d`, and `live_model_eval`.
   - Local end-to-end dry run: `python -m src.jobs.run_all --dry-run-dir outputs/dry_run_v4 --force-grid` verifying total runtime, peak RAM, and R2 payload integrity before pushing.

---

## 4. Rollout Sequence (Zero-Downtime Switch from v3 → v4)

1. Implement Phases 1–5 and pass full `pytest` + local `--dry-run-dir` verification.
2. Upload repaired `assets/` + `onnx_v4` bundles (Prod-4 + Stage-2) to R2 `internal/models/onnx/` and set `FIRMS_MAP_KEY` in GitHub Secrets.
3. Run `bootstrap.yml` once (`hours_back=48`, `backfill_days=7`, `backfill_preds_hours=48`, `sync_meta=true`) to rebuild the 53-col ring buffer, static meta (`topo_grid_pack`, `models_registry`), and 48h `stage1_ensemble` + `ensemble` (2-Stage LOSO) station history.
4. Trigger `dust-pipeline.yml` (`mode=all`, `force_grid=true`, `sync_meta=true`) and verify `v1/latest/manifest.json`, `v1/latest/grid_pack.bin.gz`, and `v1/stations/history_7d.json.gz` (`live_model_eval` showing both `ensemble` and `stage1_ensemble`).
