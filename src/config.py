"""Configuration loaders for YAML specs, `.env` local files, and environment credentials."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
ASSETS_DIR = PROJECT_ROOT / "assets"


def load_dotenv_file(dotenv_path: Path = PROJECT_ROOT / ".env") -> None:
    """Loads KEY=VALUE pairs from `.env` if present without overriding existing env vars."""
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


def load_yaml(path: Path) -> Dict[str, Any]:
    """Loads a YAML file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass(frozen=True)
class R2Credentials:
    """Cloudflare R2 S3-compatible credentials resolved from environment."""

    account_id: str
    access_key_id: str
    secret_access_key: str
    bucket: str
    endpoint_url: str

    @property
    def is_configured(self) -> bool:
        return bool(
            self.account_id
            and self.access_key_id
            and self.secret_access_key
            and self.bucket
        )


def load_r2_credentials(r2_cfg: Dict[str, Any]) -> R2Credentials:
    """Reads Cloudflare R2 credentials from environment variables (or `.env` locally)."""
    load_dotenv_file()
    account_id = os.environ.get("R2_ACCOUNT_ID", "").strip()
    access_key = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    bucket = os.environ.get("R2_BUCKET", "").strip()
    template = r2_cfg.get("r2", {}).get(
        "endpoint_template", "https://{account_id}.r2.cloudflarestorage.com"
    )
    endpoint = os.environ.get("R2_ENDPOINT_URL", "").strip() or (
        template.format(account_id=account_id) if account_id else ""
    )
    return R2Credentials(
        account_id=account_id,
        access_key_id=access_key,
        secret_access_key=secret_key,
        bucket=bucket,
        endpoint_url=endpoint,
    )


def load_all_configs(configs_dir: Path = CONFIGS_DIR) -> Dict[str, Dict[str, Any]]:
    """Loads pipeline.yaml, models.yaml, and r2.yaml."""
    return {
        "pipeline": load_yaml(configs_dir / "pipeline.yaml"),
        "models": load_yaml(configs_dir / "models.yaml"),
        "r2": load_yaml(configs_dir / "r2.yaml"),
    }
