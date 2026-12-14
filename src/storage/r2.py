"""Cloudflare R2 S3-compatible storage client with optional local dry-run mirror."""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from src.config import R2Credentials

logger = logging.getLogger(__name__)


class R2Storage:
    """
    Minimal S3-compatible object client for Cloudflare R2.
    When credentials are absent and `local_fallback_dir` is provided, writes/reads
    locally so end-to-end smoke tests can run without live R2 secrets.
    """

    def __init__(
        self,
        creds: R2Credentials,
        local_fallback_dir: Optional[Path] = None,
    ) -> None:
        self.creds = creds
        self.local_fallback_dir = Path(local_fallback_dir) if local_fallback_dir else None
        self._client: Optional[Any] = None

        if creds.is_configured:
            self._client = boto3.client(
                "s3",
                endpoint_url=creds.endpoint_url,
                aws_access_key_id=creds.access_key_id,
                aws_secret_access_key=creds.secret_access_key,
                region_name="auto",
                config=Config(retries={"max_attempts": 4, "mode": "standard"}),
            )
        elif self.local_fallback_dir is None:
            raise ValueError("R2 credentials not configured and no local_fallback_dir supplied.")
        else:
            self.local_fallback_dir.mkdir(parents=True, exist_ok=True)
            logger.warning(
                "R2 credentials missing; operating in local dry-run mirror mode at %s",
                self.local_fallback_dir,
            )

    @property
    def is_live(self) -> bool:
        return self._client is not None

    def _local_path(self, key: str) -> Path:
        assert self.local_fallback_dir is not None
        return self.local_fallback_dir / key.lstrip("/")

    def put_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
        cache_control: Optional[str] = None,
        content_encoding: Optional[str] = None,
    ) -> None:
        if self._client is not None:
            kwargs: Dict[str, Any] = {
                "Bucket": self.creds.bucket,
                "Key": key,
                "Body": data,
                "ContentType": content_type,
            }
            if cache_control:
                kwargs["CacheControl"] = cache_control
            if content_encoding:
                kwargs["ContentEncoding"] = content_encoding
            self._client.put_object(**kwargs)
            return

        out = self._local_path(key)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)

    def put_json(
        self,
        key: str,
        payload: Any,
        cache_control: Optional[str] = None,
        compress: bool = False,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if compress:
            gz = gzip.compress(raw, compresslevel=6)
            self.put_bytes(
                key,
                gz,
                content_type="application/json",
                cache_control=cache_control,
                content_encoding="gzip",
            )
        else:
            self.put_bytes(
                key,
                raw,
                content_type="application/json",
                cache_control=cache_control,
            )

    def exists(self, key: str) -> bool:
        """Lightweight existence check (head_object on R2, avoiding full object download)."""
        if self._client is not None:
            try:
                self._client.head_object(Bucket=self.creds.bucket, Key=key)
                return True
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code in ("NoSuchKey", "404", "NotFound"):
                    return False
                raise
        return self._local_path(key).exists()

    def get_bytes(self, key: str) -> Optional[bytes]:
        if self._client is not None:
            try:
                resp = self._client.get_object(Bucket=self.creds.bucket, Key=key)
                return resp["Body"].read()
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code in ("NoSuchKey", "404", "NotFound"):
                    return None
                raise
        p = self._local_path(key)
        return p.read_bytes() if p.exists() else None

    def get_json(self, key: str, compressed: bool = False) -> Optional[Any]:
        raw = self.get_bytes(key)
        if raw is None:
            return None
        if compressed or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8"))

    def sync_prefix_down(self, prefix: str, dest_dir: Path) -> List[Path]:
        """Downloads all objects under `prefix` into `dest_dir` (used once per GHA cache miss for ONNX)."""
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        downloaded: List[Path] = []
        norm_prefix = prefix.rstrip("/") + "/"

        if self._client is not None:
            paginator = self._client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.creds.bucket, Prefix=norm_prefix):
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    rel = key[len(norm_prefix):].lstrip("/")
                    if not rel:
                        continue
                    target = dest_dir / rel
                    if target.exists() and target.stat().st_size == int(obj.get("Size", -1)):
                        downloaded.append(target)
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    self._client.download_file(self.creds.bucket, key, str(target))
                    downloaded.append(target)
            return downloaded

        src_root = self._local_path(norm_prefix)
        if not src_root.exists():
            return downloaded
        for f in src_root.rglob("*"):
            if f.is_file():
                rel = f.relative_to(src_root)
                target = dest_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(f.read_bytes())
                downloaded.append(target)
        return downloaded
