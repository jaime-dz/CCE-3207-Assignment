from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict,List,Optional,Sequence,Tuple
import cv2
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

@dataclass
class SampleRecord:
    image_path:Path
    mask_path:Optional[Path]
    label:int
    mask_ok:int
    group:int


def find_dataset_root(base_dir: Optional[Path] = None) -> Path:
    root = Path(__file__).resolve().parent if base_dir is None else Path(base_dir)
    candidates = [
        root / "data" / "CCE3207_plant_disease_data",
        root / "CCE3207_plant_disease_data",
    ]
    for candidate in candidates:
        if (candidate / "classes.csv").exists():
            return candidate
    raise FileNotFoundError(
        "No se encontró CCE3207_plant_disease_data en data/ ni en la raíz del proyecto."
    )


def load_classes(dataset_root: Path) -> List[str]:
    classes_path = dataset_root / "classes.csv"
    rows: List[Tuple[int, str]] = []
    with classes_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((int(row["label"]), row["name"]))
    rows.sort(key=lambda item: item[0])
    return [name for _, name in rows]


def load_records(split_dir: Path, has_masks: bool = True) -> List[SampleRecord]:
    labels_path = split_dir / "labels.csv"
    images_dir = split_dir / "images"
    masks_dir = split_dir / "masks"

    records: List[SampleRecord] = []
    with labels_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = images_dir / row["file"]
            label = int(row["label"])

            mask_path: Optional[Path] = None
            if has_masks and "mask" in row and row["mask"]:
                mask_path = masks_dir / row["mask"]

            mask_ok = int(row["mask_ok"]) if "mask_ok" in row and row["mask_ok"] != "" else 1
            group = int(row["group"]) if "group" in row and row["group"] != "" else -1

            records.append(
                SampleRecord(
                    image_path=img_path,
                    mask_path=mask_path,
                    label=label,
                    mask_ok=mask_ok,
                    group=group,
                )
            )
    return records


def make_grouped_train_val_split(
    records: List[SampleRecord],
    n_splits: int = 5,
    val_fold: int = 0,
) -> Tuple[List[SampleRecord], List[SampleRecord]]:
    indices = np.arange(len(records))
    y = np.array([r.label for r in records])
    groups = np.array([r.group for r in records])

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(indices, y, groups)):
        if fold_idx == val_fold:
            train_records = [records[i] for i in train_idx]
            val_records = [records[i] for i in val_idx]
            train_groups = {r.group for r in train_records}
            val_groups = {r.group for r in val_records}
            assert train_groups.isdisjoint(val_groups), "Data leakage detected between train and val: overlapping groups"
            return train_records, val_records

    raise ValueError(f"val_fold={val_fold} out of range for n_splits={n_splits}.")


def compute_class_weights(records: List[SampleRecord], num_classes: int = 14) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float32)
    for r in records:
        counts[r.label] += 1.0
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def read_rgb(image_path: Path) -> np.ndarray:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_mask(mask_path: Path) -> np.ndarray:
    gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read mask: {mask_path}")
    return gray > 127


class LeafSegmentationDataset(Dataset):
    def __init__(
        self,
        records: List[SampleRecord],
        image_size: Tuple[int, int] = (256, 256),
        only_mask_ok: bool = True,
        transform=None,
    ) -> None:
        if only_mask_ok:
            self.records = [r for r in records if r.mask_ok == 1]
        else:
            self.records = list(records)
        self.image_size = image_size
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        img = read_rgb(rec.image_path)
        mask = (
            read_mask(rec.mask_path)
            if rec.mask_path is not None
            else np.zeros(img.shape[:2], dtype=bool)
        )

        if self.transform is not None:
            img, mask = self.transform(img, mask)

        h, w = self.image_size
        img_resized = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        mask_resized = (
            cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        )

        img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask_resized.astype(np.float32)).unsqueeze(0)

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(rec.label, dtype=torch.long),
            "mask_ok": torch.tensor(rec.mask_ok, dtype=torch.long),
        }


class LeafClassificationDataset(Dataset):
    def __init__(
        self,
        records: List[SampleRecord],
        image_size: Tuple[int, int] = (224, 224),
        use_mask: bool = True,
        override_masks: Optional[Sequence[np.ndarray]] = None,
        transform=None,
    ) -> None:
        self.records = list(records)
        self.image_size = image_size
        self.use_mask = use_mask
        self.override_masks = override_masks
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        img = read_rgb(rec.image_path)

        if self.use_mask:
            if self.override_masks is not None:
                mask = np.asarray(self.override_masks[idx], dtype=bool)
                if mask.shape != img.shape[:2]:
                    mask = (
                        cv2.resize(
                            mask.astype(np.uint8),
                            (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
                        > 0
                    )
                img = img * mask[..., None].astype(img.dtype)
            elif rec.mask_path is not None:
                mask = read_mask(rec.mask_path)
                img = img * mask[..., None].astype(img.dtype)

        if self.transform is not None:
            img = self.transform(img)

        h, w = self.image_size
        img_resized = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

        img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std

        return {
            "image": img_tensor,
            "label": torch.tensor(rec.label, dtype=torch.long),
        }