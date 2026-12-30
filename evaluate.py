from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from typing import List, Tuple
import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from classify import classify
from dataset import (
    SampleRecord,
    find_dataset_root,
    load_classes,
    load_records,
    read_mask,
    read_rgb,
)
from segment import segment_leaf


def iou_dice(pred: np.ndarray, truth: np.ndarray) -> Tuple[float, float]:
    pred_b = np.asarray(pred, dtype=bool)
    truth_b = np.asarray(truth, dtype=bool)

    inter = int(np.logical_and(pred_b, truth_b).sum())
    union = int(np.logical_or(pred_b, truth_b).sum())
    total = int(pred_b.sum() + truth_b.sum())

    iou = 1.0 if union == 0 else inter / union
    dice = 1.0 if total == 0 else (2.0 * inter) / total
    return float(iou), float(dice)


def save_triptychs(
    records: List[SampleRecord],
    out_dir: Path,
    prefix: str,
    limit: int = 10,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, rec in enumerate(records[:limit]):
        img = read_rgb(rec.image_path)
        pred_mask = segment_leaf(img)
        masked = img * pred_mask[..., None].astype(img.dtype)

        fig, axes = plt.subplots(1, 3, figsize=(9, 3))
        axes[0].imshow(img)
        axes[0].set_title("Input")
        axes[1].imshow(pred_mask, cmap="gray")
        axes[1].set_title("Pred mask")
        axes[2].imshow(masked)
        axes[2].set_title("Leaf only")
        for ax in axes:
            ax.axis("off")

        fig.suptitle(f"{prefix}_{idx:02d} | label={rec.label}", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / f"{prefix}_{idx:02d}.png", dpi=120)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate segmenter, classifier, and end-to-end CPU pipeline."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on test samples (0 evaluates the full test split).",
    )
    args = parser.parse_args()

    root = find_dataset_root()
    classes = load_classes(root)
    test_recs = load_records(root / "test", has_masks=True)
    holdout_recs = load_records(root / "holdout_samples", has_masks=False)

    if args.limit > 0:
        test_recs = test_recs[: args.limit]

    out_root = Path(__file__).resolve().parent / "report" / "eval_outputs"
    out_root.mkdir(parents=True, exist_ok=True)

    #Segmentation on test split
    ious_ok, dices_ok, ious_all, dices_all = [], [], [], []
    pred_masks_test: List[np.ndarray] = []
    gt_masks_test: List[np.ndarray] = []
    seg_times: List[float] = []

    for rec in test_recs:
        img = read_rgb(rec.image_path)
        gt = read_mask(rec.mask_path) if rec.mask_path is not None else np.zeros(img.shape[:2], dtype=bool)

        t0 = time.perf_counter()
        pred = segment_leaf(img)
        seg_times.append(time.perf_counter() - t0)

        pred_masks_test.append(pred)
        gt_masks_test.append(gt)

        iou_v, dice_v = iou_dice(pred, gt)
        ious_all.append(iou_v)
        dices_all.append(dice_v)
        if rec.mask_ok == 1:
            ious_ok.append(iou_v)
            dices_ok.append(dice_v)

    #Classification on test split (GT masks vs. predicted masks)
    y_true = [r.label for r in test_recs]
    y_pred_gt: List[int] = []
    y_pred_e2e: List[int] = []
    cls_times: List[float] = []

    for rec, gt_m, pr_m in zip(test_recs, gt_masks_test, pred_masks_test):
        img = read_rgb(rec.image_path)
        probs_gt = classify(img, gt_m)
        y_pred_gt.append(int(np.argmax(probs_gt)))

        t0 = time.perf_counter()
        probs_e2e = classify(img, pr_m)
        cls_times.append(time.perf_counter() - t0)
        y_pred_e2e.append(int(np.argmax(probs_e2e)))

    f1_gt = float(f1_score(y_true, y_pred_gt, average="macro", zero_division=0))
    f1_e2e = float(f1_score(y_true, y_pred_e2e, average="macro", zero_division=0))

    #Holdout samples end-to-end evaluation
    y_h_true: List[int] = []
    y_h_pred: List[int] = []
    for rec in holdout_recs:
        img = read_rgb(rec.image_path)
        m = segment_leaf(img)
        probs = classify(img, m)
        y_h_true.append(rec.label)
        y_h_pred.append(int(np.argmax(probs)))
    f1_holdout = float(f1_score(y_h_true, y_h_pred, average="macro", zero_division=0))

    mean_seg_ms = (float(np.mean(seg_times)) * 1000.0) if seg_times else 0.0
    mean_cls_ms = (float(np.mean(cls_times)) * 1000.0) if cls_times else 0.0

    summary = {
        "test_samples": len(test_recs),
        "test_seg_iou_mask_ok": float(np.mean(ious_ok)) if ious_ok else 0.0,
        "test_seg_dice_mask_ok": float(np.mean(dices_ok)) if dices_ok else 0.0,
        "test_seg_iou_all": float(np.mean(ious_all)) if ious_all else 0.0,
        "test_seg_dice_all": float(np.mean(dices_all)) if dices_all else 0.0,
        "test_cls_macro_f1_gt_masks": f1_gt,
        "test_e2e_macro_f1_pred_masks": f1_e2e,
        "holdout_samples_macro_f1": f1_holdout,
        "mean_segment_ms": mean_seg_ms,
        "mean_classify_ms": mean_cls_ms,
        "mean_e2e_s_per_image": (mean_seg_ms + mean_cls_ms) / 1000.0,
    }
    (out_root / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    cm = confusion_matrix(y_true, y_pred_e2e, labels=list(range(len(classes))))
    np.save(out_root / "cm_test_e2e.npy", cm)

    report_txt = classification_report(
        y_true, y_pred_e2e, target_names=classes, digits=3, zero_division=0
    )
    (out_root / "report_test_e2e.txt").write_text(report_txt, encoding="utf-8")

    save_triptychs(test_recs, out_root / "triptychs_test", "test", limit=10)
    save_triptychs(holdout_recs, out_root / "triptychs_holdout", "holdout", limit=10)


if __name__ == "__main__":
    main()