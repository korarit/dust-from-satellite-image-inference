"""Pure NumPy feature scaler reading FoldFeatureScaler state directly from onnx_manifest.json."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


class NumpyFoldScaler:
    """Zero-PyTorch robust scaler matching src.models.dl.common.FoldFeatureScaler."""

    def __init__(
        self,
        columns: List[str],
        binary_mask: List[bool],
        center: np.ndarray,
        scale: np.ndarray,
        clip_value: float = 10.0,
    ) -> None:
        self.columns = list(columns)
        self.binary_mask = np.asarray(binary_mask, dtype=bool)
        self.center = np.asarray(center, dtype=np.float32)
        self.scale = np.where(np.asarray(scale, dtype=np.float32) == 0.0, 1.0, np.asarray(scale, dtype=np.float32))
        self.clip_value = float(clip_value)

    @classmethod
    def from_manifest_dict(cls, state: Dict[str, Any]) -> "NumpyFoldScaler":
        return cls(
            columns=list(state["columns"]),
            binary_mask=list(state["binary_mask"]),
            center=np.asarray(state["center"], dtype=np.float32),
            scale=np.asarray(state["scale"], dtype=np.float32),
            clip_value=float(state.get("clip_value", 10.0)),
        )

    def transform(self, arr: np.ndarray) -> np.ndarray:
        """Scales an array whose last axis equals len(self.columns)."""
        x = np.asarray(arr, dtype=np.float32).copy()
        if x.shape[-1] != len(self.columns):
            raise ValueError(f"Expected last dim {len(self.columns)}, got shape {x.shape}")
        if x.shape[-1] == 0:
            return x

        bin_mask = self.binary_mask
        cont_mask = ~bin_mask

        if np.any(bin_mask):
            xb = x[..., bin_mask]
            bad_b = ~np.isfinite(xb)
            if np.any(bad_b):
                xb[bad_b] = 0.0
            x[..., bin_mask] = np.clip(xb, 0.0, 1.0)

        if np.any(cont_mask):
            xc = x[..., cont_mask]
            c_sub = self.center[cont_mask]
            s_sub = self.scale[cont_mask]
            bad_c = ~np.isfinite(xc)
            if np.any(bad_c):
                # Broadcast center replacement onto bad entries
                c_bcast = np.broadcast_to(c_sub, xc.shape)
                xc[bad_c] = c_bcast[bad_c]
            xc = (xc - c_sub) / s_sub
            x[..., cont_mask] = np.clip(xc, -self.clip_value, self.clip_value)

        return x
