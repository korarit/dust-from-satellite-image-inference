"""Syncs ONNX models and manifests from Cloudflare R2 private prefix to local disk."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_all_configs, load_r2_credentials
from src.inference.onnx_runner import discover_model_manifest, discover_stage2_manifest
from src.storage.r2 import R2Storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger("SyncModels")


def _manifest_has_all_folds(manifest_path: Path) -> bool:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    folds = data.get("folds") or []
    if not folds:
        return False
    exp_dir = manifest_path.parent
    return all((exp_dir / Path(f["onnx_file"]).name).exists() for f in folds if f.get("onnx_file"))


def find_missing_model_manifests(local_dir: Path, m_cfg: Dict[str, Any]) -> List[str]:
    """Returns human-readable descriptions of any enabled Stage-1 or Stage-2 manifests missing locally."""
    missing: List[str] = []
    pollutant = str(m_cfg.get("pollutant", "pm25"))
    provider = str(m_cfg.get("provider", "Air4Thai"))
    feature_set = str(m_cfg.get("feature_set", "full_ecmwf"))
    resolution = str(m_cfg.get("resolution", "2km"))

    for m_spec in m_cfg.get("models", []):
        if not m_spec.get("enabled", True):
            continue
        routing = str(m_spec.get("routing", "day_night")).lower()
        regimes = ["day", "night"] if routing == "day_night" else ["single24h"]
        for reg in regimes:
            mp = discover_model_manifest(
                models_root=local_dir,
                suite_subdir=m_spec["suite_subdir"],
                pipeline_key=m_spec["pipeline_key"],
                regime=reg,
                pollutant=pollutant,
                provider=provider,
                feature_set=m_spec.get("feature_set", feature_set),
                resolution=m_spec.get("resolution", resolution),
            )
            if mp is None or not _manifest_has_all_folds(mp):
                missing.append(f"{m_spec['name']}:{reg}")

    s2_cfg = m_cfg.get("stage2") or {}
    if s2_cfg.get("enabled", False):
        s2_routing = str(s2_cfg.get("routing", "day_night")).lower()
        s2_regimes = ["day", "night"] if s2_routing == "day_night" else ["single24h"]
        suite_sub = str(s2_cfg.get("suite_subdir", "stage2_assimilator"))
        for reg in s2_regimes:
            mp = discover_stage2_manifest(
                models_root=local_dir,
                suite_subdir=suite_sub,
                regime=reg,
                pollutant=pollutant,
                provider=provider,
                feature_set=feature_set,
                resolution=resolution,
            )
            if mp is None or not _manifest_has_all_folds(mp):
                missing.append(f"stage2:{reg}")

    return missing


def sync_models(force: bool = False) -> Tuple[bool, List[str]]:
    cfgs = load_all_configs()
    r2_cfg = cfgs["r2"]
    p_cfg = cfgs["pipeline"]
    m_cfg = cfgs["models"]
    creds = load_r2_credentials(r2_cfg)
    local_dir = PROJECT_ROOT / p_cfg["runtime"]["local_models_dir"]

    missing = find_missing_model_manifests(local_dir, m_cfg) if local_dir.exists() else ["all"]
    if not force and not missing:
        logger.info("All enabled Stage-1 & Stage-2 ONNX manifests present under %s; skipping R2 download.", local_dir)
        return True, []

    if missing and not force:
        logger.info("Missing ONNX bundle(s) under %s: %s", local_dir, ", ".join(missing))

    if not creds.is_configured:
        logger.warning("R2 credentials not configured; skipping model download (using %s if present).", local_dir)
        return False, missing

    r2 = R2Storage(creds)
    prefix = r2_cfg["keys"]["private_models_prefix"]
    files = r2.sync_prefix_down(prefix, local_dir)
    logger.info("Synced %d ONNX/manifest file(s) from R2 prefix '%s' -> %s", len(files), prefix, local_dir)
    remaining = find_missing_model_manifests(local_dir, m_cfg)
    return len(remaining) == 0, remaining


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Stage-1 & Stage-2 ONNX models from R2 if missing.")
    parser.add_argument("--force", action="store_true", help="Force re-download from R2 even if local manifests exist.")
    args = parser.parse_args()
    sync_models(force=args.force)


if __name__ == "__main__":
    main()
