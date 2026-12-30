from __future__ import annotations
import random
from typing import Optional, Sequence, Tuple
import cv2
import numpy as np

def _random_background(h: int, w: int, rng: random.Random) -> np.ndarray:
    mode = rng.choice(["solid", "gradient", "noise", "blur_patches"])
    if mode == "solid":
        color = np.array([rng.randint(20, 230) for _ in range(3)], dtype=np.uint8)
        return np.full((h, w, 3), color, dtype=np.uint8)

    if mode == "gradient":
        c1 = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
        c2 = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
        if rng.random() < 0.5:
            t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        else:
            t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        grad = c1 * (1.0 - t) + c2 * t
        return np.clip(grad, 0, 255).astype(np.uint8)

    if mode == "noise":
        base = rng.randint(30, 210)
        np_rng = np.random.default_rng(rng.randint(0, 10**9))
        noise = np_rng.normal(base, 35.0, (h, w, 3))
        bg = np.clip(noise, 0, 255).astype(np.uint8)
        return cv2.GaussianBlur(bg, (15, 15), 0)

    np_rng = np.random.default_rng(rng.randint(0, 10**9))
    patch = np_rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    return cv2.resize(patch, (w, h), interpolation=cv2.INTER_LINEAR)


def apply_color_lighting_jitter(img: np.ndarray, rng: random.Random) -> np.ndarray:
    out = img.astype(np.float32)
    alpha = rng.uniform(0.75, 1.25)  # contrast
    beta = rng.uniform(-25.0, 25.0)  # brightness
    out = np.clip(out * alpha + beta, 0, 255).astype(np.uint8)

    if rng.random() < 0.5:
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.7, 1.35), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.75, 1.25), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    if rng.random() < 0.25:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)

    return out


class SegmenterAugment:
    def __init__(
        self,
        bg_paste_prob: float = 0.65,
        bg_pool: Optional[Sequence[np.ndarray]] = None,
        seed: int = 42,
    ) -> None:
        self.bg_paste_prob = bg_paste_prob
        self.bg_pool = list(bg_pool) if bg_pool else []
        self.rng = random.Random(seed)

    def __call__(self, img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w = img.shape[:2]
        mask_bool = np.asarray(mask, dtype=bool)
        if mask_bool.shape != (h, w):
            mask_bool = (
                cv2.resize(mask_bool.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            )

        if self.rng.random() < 0.5:
            img = np.fliplr(img).copy()
            mask_bool = np.fliplr(mask_bool).copy()
        if self.rng.random() < 0.5:
            img = np.flipud(img).copy()
            mask_bool = np.flipud(mask_bool).copy()

        angle = self.rng.choice([0, 90, 180, 270])
        if angle:
            k = angle // 90
            img = np.rot90(img, k).copy()
            mask_bool = np.rot90(mask_bool, k).copy()

        if self.rng.random() < self.bg_paste_prob:
            if self.bg_pool:
                bg_src = self.rng.choice(self.bg_pool)
                bg = cv2.resize(bg_src, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                bg = _random_background(h, w, self.rng)
            bg = apply_color_lighting_jitter(bg, self.rng)
            img = np.where(mask_bool[..., None], img, bg)

        img = apply_color_lighting_jitter(img, self.rng)
        return img, mask_bool


class ClassifierAugment:
    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self.rng.random() < 0.5:
            img = np.fliplr(img).copy()
        if self.rng.random() < 0.5:
            img = np.flipud(img).copy()

        angle = self.rng.uniform(-25.0, 25.0)
        if abs(angle) > 1.0:
            h, w = img.shape[:2]
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            img = cv2.warpAffine(
                img, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
            )

        return apply_color_lighting_jitter(img, self.rng)