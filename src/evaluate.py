"""Evaluate accuracy % of a trained posture classifier on a labeled image folder.

Supports two folder layouts automatically:
  1. Subfolder layout:  data/val/<class_name>/*.jpg
  2. Flat test layout:  data/test_images/hf_dog_sitting_00012.jpg  (true label in filename)

Example usage:
    python -m src.evaluate --clf-model models/posture_clf.joblib --data-dir data/test_images
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from .pose_backend import AnimalPoseEstimator
from .predict import predict_posture
from .schema import UNKNOWN_LABEL
from .visual_features import DINOv2Extractor

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_labeled_samples(data_dir: Path, known_classes: list[str]) -> list[tuple[Path, str]]:
    """Return list of (image_path, true_label) from either subfolder or flat filename layout."""
    samples: list[tuple[Path, str]] = []
    subdirs = [p for p in data_dir.iterdir() if p.is_dir()]

    if subdirs:
        for cls_dir in sorted(subdirs):
            true_lbl = cls_dir.name
            for p in sorted(cls_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    samples.append((p, true_lbl))
        return samples

    # Flat folder: infer true label from filename (e.g. hf_dog_sitting_00012.jpg)
    sorted_cls = sorted(known_classes, key=len, reverse=True)
    for p in sorted(data_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        stem_lower = p.stem.lower()
        matched = next((c for c in sorted_cls if c.lower() in stem_lower), None)
        if matched is not None:
            samples.append((p, matched))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure accuracy % of pet posture AI.")
    parser.add_argument("--clf-model", type=Path, default=Path("models/posture_clf.joblib"))
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder of labeled test images")
    parser.add_argument("--rtmlib-mode", choices=["lightweight", "balanced", "performance"], default="balanced")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    bundle = joblib.load(args.clf_model)
    class_names: list[str] = list(bundle["class_names"])

    samples = collect_labeled_samples(args.data_dir, class_names)
    if not samples:
        print(f"[WARN] No labeled images found in {args.data_dir}")
        return

    print(f"[INFO] Evaluating {len(samples)} images using {args.clf_model} (mode={args.rtmlib_mode})...")
    estimator = AnimalPoseEstimator(
        backend="rtmlib",
        device=args.device,
        rtmlib_mode=args.rtmlib_mode,
        detect_species=True,
    )
    visual_extractor = (
        DINOv2Extractor(model_id=bundle.get("visual_model_id", "facebook/dinov2-small"), device=args.device)
        if bundle.get("use_visual", False)
        else None
    )

    y_true: list[str] = []
    y_pred: list[str] = []
    mistakes: list[tuple[str, str, str, float]] = []

    for img_path, true_lbl in samples:
        raw = np.fromfile(str(img_path), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size > 0 else None
        if img is None:
            continue
        detections = estimator.predict(img)
        if not detections:
            pred_lbl, prob = UNKNOWN_LABEL, 0.0
        else:
            best = max(detections, key=lambda d: d.det_conf)
            pred_lbl, prob = predict_posture(
                best.keypoints,
                best.bbox_xyxy,
                bundle,
                img_shape=best.img_shape,
                img_bgr=img,
                visual_extractor=visual_extractor,
            )

        y_true.append(true_lbl)
        y_pred.append(pred_lbl)
        if pred_lbl != true_lbl:
            mistakes.append((img_path.name, true_lbl, pred_lbl, prob))

    total = len(y_true)
    if total == 0:
        print("[WARN] No readable images evaluated.")
        return

    correct_all = sum(t == p for t, p in zip(y_true, y_pred))
    unknown_cnt = sum(p == UNKNOWN_LABEL for p in y_pred)
    answered_pairs = [(t, p) for t, p in zip(y_true, y_pred) if p != UNKNOWN_LABEL]
    correct_answered = sum(t == p for t, p in answered_pairs)

    print("\n================ ACCURACY SUMMARY ================")
    print(f"Total images tested        : {total}")
    print(f"Overall Accuracy           : {100.0 * correct_all / total:.1f}% ({correct_all}/{total})")
    if answered_pairs:
        print(
            f"Accuracy (excluding unknown): "
            f"{100.0 * correct_answered / len(answered_pairs):.1f}% "
            f"({correct_answered}/{len(answered_pairs)})"
        )
    print(f"Marked as 'unknown'        : {100.0 * unknown_cnt / total:.1f}% ({unknown_cnt}/{total})")

    # Per-class accuracy
    print("\n--- Per-Class Accuracy ---")
    per_cls_total = Counter(y_true)
    per_cls_correct = Counter(t for t, p in zip(y_true, y_pred) if t == p)
    for cls in sorted(per_cls_total):
        c, n = per_cls_correct[cls], per_cls_total[cls]
        print(f"  {cls:15s}: {100.0 * c / n:5.1f}% ({c}/{n})")

    labels_all = sorted(set(y_true) | set(y_pred))
    print("\n--- Detailed Report ---")
    print(classification_report(y_true, y_pred, labels=labels_all, zero_division=0, digits=3))
    print("Confusion Matrix (rows=true, cols=pred):")
    print("Labels:", labels_all)
    print(confusion_matrix(y_true, y_pred, labels=labels_all))

    if mistakes:
        print(f"\n--- Sample Mistakes ({min(len(mistakes), 15)} of {len(mistakes)}) ---")
        for fname, t, p, prob in mistakes[:15]:
            print(f"  {fname}: true={t}, pred={p} ({prob:.2f})")


if __name__ == "__main__":
    main()
