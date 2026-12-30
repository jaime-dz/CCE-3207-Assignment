from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from augment import SegmenterAugment
from dataset import (
    LeafSegmentationDataset,
    find_dataset_root,
    load_records,
    make_grouped_train_val_split,
)
from models import build_unet


def batch_iou_dice(
    logits: torch.Tensor, targets: torch.Tensor, thresh: float = 0.5
) -> Tuple[float, float]:
    probs = torch.sigmoid(logits)
    preds = (probs >= thresh).float()
    targets = targets.float()

    inter = (preds * targets).sum(dim=(1, 2, 3))
    union = ((preds + targets) > 0).float().sum(dim=(1, 2, 3))
    denom = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))

    ious = torch.where(union == 0, torch.ones_like(inter), inter / union.clamp(min=1e-6))
    dices = torch.where(
        denom == 0, torch.ones_like(inter), 2.0 * inter / denom.clamp(min=1e-6)
    )
    return float(ious.mean().item()), float(dices.mean().item())


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena la U-Net de segmentación de hojas.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument(
        "--half", action="store_true", help="Guarda pesos en FP16 para ahorrar espacio."
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = find_dataset_root()
    train_all = load_records(root / "train", has_masks=True)
    train_rec, val_rec = make_grouped_train_val_split(
        train_all, n_splits=5, val_fold=args.val_fold
    )

    if args.max_train_samples > 0:
        train_rec = train_rec[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_rec = val_rec[: args.max_val_samples]

    aug = None if args.no_aug else SegmenterAugment()
    train_ds = LeafSegmentationDataset(
        train_rec, image_size=(256, 256), only_mask_ok=True, transform=aug
    )
    val_ds = LeafSegmentationDataset(
        val_rec, image_size=(256, 256), only_mask_ok=True, transform=None
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = build_unet(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )

    out_dir = Path(__file__).resolve().parent / "weights" / "unet"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "unet_best.pt"

    best_val_iou = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss = 0.0

        for batch in tqdm(
            train_loader, desc=f"U-Net Epoch {epoch}/{args.epochs}", leave=False
        ):
            imgs = batch["image"].to(device)
            masks = batch["mask"].to(device)

            # Reduce el peso de corn healthy (id 13) para mitigar el sesgo de máscara completa.
            weights = (
                torch.where(batch["label"].to(device) == 13, 0.25, 1.0)
                .view(-1, 1, 1, 1)
            )

            optimizer.zero_grad()
            logits = model(imgs)
            loss_map = nn.functional.binary_cross_entropy_with_logits(
                logits, masks, reduction="none"
            )
            loss = (loss_map * weights).mean()
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * imgs.size(0)

        scheduler.step()
        train_loss /= max(1, len(train_ds))

        model.eval()
        val_ious, val_dices = [], []
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                masks = batch["mask"].to(device)
                logits = model(imgs)
                iou_v, dice_v = batch_iou_dice(logits, masks)
                val_ious.append(iou_v)
                val_dices.append(dice_v)

        val_iou = float(np.mean(val_ious)) if val_ious else 0.0
        val_dice = float(np.mean(val_dices)) if val_dices else 0.0
        elapsed_s = time.perf_counter() - t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_iou": val_iou,
                "val_dice": val_dice,
                "seconds": elapsed_s,
            }
        )
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} "
            f"val_iou={val_iou:.4f} val_dice={val_dice:.4f} time={elapsed_s:.1f}s"
        )

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            state = {
                k: (v.half().cpu() if args.half else v.cpu())
                for k, v in model.state_dict().items()
            }
            torch.save(
                {
                    "arch": "unet",
                    "base_channels": args.base_channels,
                    "half": args.half,
                    "state_dict": state,
                },
                ckpt_path,
            )

    (out_dir / "train_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(f"Best val_iou={best_val_iou:.4f} saved to {ckpt_path}")


if __name__ == "__main__":
    main()