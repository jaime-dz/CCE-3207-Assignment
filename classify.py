from __future__ import annotations
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import torch
from models import build_classifier

CLS_WEIGHTS_ROOT = Path(__file__).resolve().parent / "weights"
INPUT_SIZE = (224, 224)  # (width, height) for cv2.resize
NUM_CLASSES = 14

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

_CACHED_MODEL: Optional[torch.nn.Module] = None


def _find_classifier_checkpoint(weights_root: Path) -> Optional[Path]:
    if not weights_root.exists():
        return None
    for cls_dir in sorted(weights_root.glob("cls_*")):
        if not cls_dir.is_dir():
            continue
        for pattern in ("*.pt", "*.pth"):
            candidates = sorted(cls_dir.glob(pattern))
            if candidates:
                return candidates[0]
    return None


def _load_classifier() -> Optional[torch.nn.Module]:
    global _CACHED_MODEL
    if _CACHED_MODEL is not None:
        return _CACHED_MODEL

    ckpt_path = _find_classifier_checkpoint(CLS_WEIGHTS_ROOT)
    if ckpt_path is None:
        return None

    payload = torch.load(ckpt_path, map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload:
        arch = str(payload.get("arch", "resnet18"))
        num_classes = int(payload.get("num_classes", NUM_CLASSES))
        model = build_classifier(num_classes=num_classes, arch=arch, pretrained=False)
        state = {
            k: (v.float() if isinstance(v, torch.Tensor) else v)
            for k, v in payload["state_dict"].items()
        }
        model.load_state_dict(state)
    elif isinstance(payload, dict):
        arch = "mobilenet_v3_small" if "mobilenet" in ckpt_path.name.lower() else "resnet18"
        model = build_classifier(num_classes=NUM_CLASSES, arch=arch, pretrained=False)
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


def _softmax_numpy(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax returning a float64 probability vector."""
    shifted = logits.astype(np.float64) - np.max(logits)
    exp_vals = np.exp(shifted)
    total = float(np.sum(exp_vals))
    if total <= 0.0 or not np.isfinite(total):
        return np.full(logits.shape, 1.0 / logits.size, dtype=np.float64)
    return exp_vals / total


def classify(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Expected an RGB image array with shape (H, W, 3).")

    h, w = img.shape[:2]
    rgb = img if img.dtype == np.uint8 else np.clip(img, 0, 255).astype(np.uint8)

    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.shape != (h, w):
        mask_arr = (
            cv2.resize(mask_arr.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        )

    masked_rgb = rgb * mask_arr[..., None].astype(rgb.dtype)

    model = _load_classifier()
    if model is None:
        return np.full(NUM_CLASSES, 1.0 / NUM_CLASSES, dtype=np.float64)

    resized = cv2.resize(masked_rgb, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    tensor = (tensor - _IMAGENET_MEAN) / _IMAGENET_STD

    with torch.no_grad():
        logits = model(tensor).squeeze(0).cpu().numpy()

    probs = _softmax_numpy(logits)
    probs = np.clip(probs, 0.0, None)
    probs /= float(np.sum(probs))
    return probs