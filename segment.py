from __future__ import annotations
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import torch
from models import build_unet

UNET_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights" / "unet"
INPUT_SIZE = (256, 256)  # (width, height) for cv2.resize
THRESHOLD = 0.5

_CACHED_MODEL: Optional[torch.nn.Module] = None


def _find_checkpoint(weights_dir: Path) -> Optional[Path]:
    if not weights_dir.exists():
        return None
    for pattern in ("*.pt", "*.pth"):
        candidates = sorted(weights_dir.glob(pattern))
        if candidates:
            return candidates[0]
    return None


def _load_segmenter() -> Optional[torch.nn.Module]:
    global _CACHED_MODEL
    if _CACHED_MODEL is not None:
        return _CACHED_MODEL

    ckpt_path = _find_checkpoint(UNET_WEIGHTS_DIR)
    if ckpt_path is None:
        return None

    payload = torch.load(ckpt_path, map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload:
        base_channels = int(payload.get("base_channels", 32))
        model = build_unet(base_channels=base_channels)
        state = {
            k: (v.float() if isinstance(v, torch.Tensor) else v)
            for k, v in payload["state_dict"].items()
        }
        model.load_state_dict(state)
    elif isinstance(payload, dict):
        model = build_unet(base_channels=32)
        state = {
            k: (v.float() if isinstance(v, torch.Tensor) else v)
            for k, v in payload.items()
        }
        model.load_state_dict(state)
    elif isinstance(payload, torch.nn.Module):
        model = payload
    else:
        return None

    model.eval()
    _CACHED_MODEL = model
    return _CACHED_MODEL


def _fallback_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lower = np.array([15, 25, 25], dtype=np.uint8)
    upper = np.array([100, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper) > 0
    if not mask.any():
        return np.ones(rgb.shape[:2], dtype=bool)
    return mask


def segment_leaf(img: np.ndarray) -> np.ndarray:
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Expected an RGB image array with shape (H, W, 3).")

    orig_h, orig_w = img.shape[:2]
    rgb = img if img.dtype == np.uint8 else np.clip(img, 0, 255).astype(np.uint8)

    model = _load_segmenter()
    if model is None:
        return _fallback_mask(rgb)

    resized = cv2.resize(rgb, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()

    mask_small = (probs >= THRESHOLD).astype(np.uint8)
    mask_full = cv2.resize(mask_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return mask_full.astype(bool)