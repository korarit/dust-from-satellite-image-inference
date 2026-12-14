# Thailand PM2.5 Dust Prediction Inference (`dust-predtion-inference`)

Production CPU-only ONNX inference & Air4Thai aggregation pipeline running on GitHub Actions (Public Repo, triggered hourly via `cron-job.org`) and publishing compact artifacts to Cloudflare R2 (7-day rolling retention).

## 1. Setup Checklist

1. **Place Exported ONNX Models into `models/onnx/`**
   Copy your exported `onnx_manifest.json` + `fold_*.onnx` directories from Drive directly into `models/onnx/` (see [`models/onnx/README.md`](models/onnx/README.md)):
   - `models/onnx/dl_v2/ir_pinball/exp_2km_full_ecmwf_Air4Thai_{day,night}_pm25/`
   - `models/onnx/dl_v2/ir_hybrid/exp_2km_full_ecmwf_Air4Thai_{day,night}_pm25/`
   - `models/onnx/day_night_dl/temporal_ir_net/exp_2km_full_ecmwf_Air4Thai_{day,night}_pm25/`
   - `models/onnx/dl_v2/st_sat_gnn/exp_2km_full_ecmwf_air4thai_{day,night}_pm25/`

2. **Configure Cloudflare R2 Lifecycle Rule (Zero Class A Pruning Cost)**
   In Cloudflare R2 Bucket Settings -> **Object lifecycle rules**, add a rule:
   - Prefix: `v1/history/`
   - Action: Delete objects after **7 days**

3. **Configure Secrets (GitHub Actions & Local `.env`)**
   - For **GitHub Actions** (Repository Secrets): `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET`
   - For **Local Testing**: copy `.env.example` to `.env` and fill in your R2 credentials (`src/config.py` loads `.env` automatically).

4. **First-Time Bootstrap (Separate Workflow)**
   Run the dedicated **Bootstrap History & 48h Ring Buffer** workflow (`.github/workflows/bootstrap.yml`) manually once from GitHub Actions UI (defaults: `hours_back=48`, `backfill_days=7`, `run_ring_buffer=true`, `run_air4thai=true`, `sync_meta=true`), or locally:
   ```bash
   python -m src.jobs.bootstrap --hours-back 48 --backfill-days 7
   ```

5. **Configure `cron-job.org` (Hourly at `:20`)**
   Create an hourly cron job (`20 * * * *`) triggering the main workflow **`.github/workflows/dust-pipeline.yml`** (minute `:20` ensures Himawari `:00 UTC` scan matches Air4Thai hourly observations cleanly):
   - **Method:** `POST`
   - **URL:** `https://api.github.com/repos/<OWNER>/<REPO>/actions/workflows/dust-pipeline.yml/dispatches`
   - **Headers:**
     - `Accept: application/vnd.github+json`
     - `Authorization: Bearer <FINE_GRAINED_PAT_WITH_ACTIONS_WRITE>`
     - `X-GitHub-Api-Version: 2022-11-28`
   - **Body:** `{"ref":"main"}`

## 2. Local Verification

```bash
python scripts/prepare_static_assets.py
python -m pytest -v
```
