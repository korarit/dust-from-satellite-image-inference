"""Syncs ONNX models and manifests from Cloudflare R2 private prefix to local disk."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_all_configs, load_r2_credentials
from src.storage.r2 import R2Storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger("SyncModels")


def main() -> None:
    cfgs = load_all_configs()
    r2_cfg = cfgs["r2"]
    p_cfg = cfgs["pipeline"]
    creds = load_r2_credentials(r2_cfg)
    local_dir = PROJECT_ROOT / p_cfg["runtime"]["local_models_dir"]

    if local_dir.exists() and any(local_dir.rglob("*.onnx")):
        logger.info("Local ONNX models already present under %s; skipping R2 download.", local_dir)
        return

    if not creds.is_configured:
        logger.warning("R2 credentials not configured; skipping model download (using %s if present).", local_dir)
        return

    r2 = R2Storage(creds)
    prefix = r2_cfg["keys"]["private_models_prefix"]
    files = r2.sync_prefix_down(prefix, local_dir)
    logger.info("Synced %d ONNX/manifest file(s) from R2 prefix '%s' -> %s", len(files), prefix, local_dir)


if __name__ == "__main__":
    main()
