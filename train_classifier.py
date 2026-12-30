from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from augment import ClassifierAugment
from dataset import (
    LeafClassificationDataset,
    compute_class_weights,
    find_dataset_root,
    load_records,
    make_grouped_train_val_split,
)
from models import build_classifier


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the CNN classifier for plant disease recognition."
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="resnet18",
        choices=["resnet18", "mobilenet_v3_small"],
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Use pretrained ImageNet weights (requires internet during training).",
    )
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument(
        "--half",
        action="store_true",
        help="Save weights in FP16 to keep the submission ZIP compact.",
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

    aug = None if args.no_aug else ClassifierAugment()
    train_ds = LeafClassificationDataset(
        train_rec, image_size=(224, 224), use_mask=True, transform=aug
    )
    val_ds = LeafClassificationDataset(
        val_rec, image_size=(224, 224), use_mask=True, transform=None
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = build_classifier(
        num_classes=14, arch=args.arch, pretrained=args.pretrained
    ).to(device)

    if args.no_class_weights:
        criterion = nn.CrossEntropyLoss()
    else:
        weights = compute_class_weights(train_rec, num_classes=14).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )

    out_dir = Path(__file__).resolve().parent / "weights" / f"cls_{args.arch}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{args.arch}_best.pt"

    best_val_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss = 0.0

        for batch in tqdm(
            train_loader, desc=f"CLS Epoch {epoch}/{args.epochs}", leave=False
        ):
            imgs = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * imgs.size(0)

        scheduler.step()
        train_loss /= max(1, len(train_ds))

        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                logits = model(imgs)
                preds = logits.argmax(dim=1).cpu().tolist()
                y_pred.extend(preds)
                y_true.extend(batch["label"].tolist())

        val_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        elapsed_s = time.perf_counter() - t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_macro_f1": val_f1,
                "seconds": elapsed_s,
            }
        )
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} "
            f"val_macro_f1={val_f1:.4f} time={elapsed_s:.1f}s"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            state = {
                k: (v.half().cpu() if args.half else v.cpu())
                for k, v in model.state_dict().items()
            }
            torch.save(
                {
                    "arch": args.arch,
                    "num_classes": 14,
                    "half": args.half,
                    "state_dict": state,
                },
                ckpt_path,
            )

    (out_dir / "train_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(f"Best val_macro_f1={best_val_f1:.4f} saved to {ckpt_path}")


if __name__ == "__main__":
    main()