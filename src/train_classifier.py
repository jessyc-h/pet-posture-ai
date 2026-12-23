"""Train the posture classifier (Option A Stage 2) on posture-labeled cat/dog images.

Expected folder layout:
    data/posture_images/
        sitting/
        standing/
        lying/
        walking/
        scratching/

Example usage (using pretrained AP-10K rtmlib — no pose training needed):
    python -m src.train_classifier --data-dir data/posture_images

Example usage (using your own trained YOLO-Pose weights):
    python -m src.train_classifier --pose-backend yolo --pose-model runs/pose/train/weights/best.pt --data-dir data/posture_images
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .features import extract_image_features
from .pose_backend import AnimalPoseEstimator

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def build_classifier(model_type: str):
    if model_type == "xgb":
        try:
            from xgboost import XGBClassifier

            return XGBClassifier(
                n_estimators=250,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="mlogloss",
                random_state=42,
            )
        except ImportError:
            print("[INFO] xgboost not installed; falling back to HistGradientBoostingClassifier.")
            model_type = "hgb"

    if model_type == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=250,
            max_depth=6,
            learning_rate=0.05,
            random_state=42,
        )
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        class_weight="balanced",
        random_state=42,
    )


def extract_dataset_features(
    estimator: AnimalPoseEstimator,
    data_dir: Path,
    min_visible_kpts: int = 5,
    conf_thr: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    X: list[np.ndarray] = []
    y: list[int] = []
    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if not class_dirs:
        raise RuntimeError(f"No class subfolders found inside {data_dir}")

    present_classes: list[str] = []
    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        img_paths = [p for p in cls_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
        if not img_paths:
            print(f"[WARN] No images found in {cls_dir} (skipping)")
            continue

        class_idx = len(present_classes)
        present_classes.append(cls_name)
        kept = 0
        for img_path in img_paths:
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue

            detections = estimator.predict(img_bgr)
            if not detections:
                continue

            # Pick the highest-confidence animal in the training image
            best = max(detections, key=lambda d: d.det_conf)
            feat, meta = extract_image_features(best.keypoints, bbox_xyxy=best.bbox_xyxy, conf_thr=conf_thr)
            if meta["visible_count"] < min_visible_kpts:
                continue

            X.append(feat)
            y.append(class_idx)
            kept += 1

        print(f"[INFO] {cls_name}: kept {kept}/{len(img_paths)} images with >= {min_visible_kpts} keypoints")

    if not X:
        raise RuntimeError("No valid training samples extracted. Check your pose backend and image folders.")

    return np.stack(X, axis=0), np.asarray(y, dtype=np.int64), present_classes


def main() -> None:
    parser = argparse.ArgumentParser(description="Train posture classifier from 17 animal keypoints.")
    parser.add_argument("--pose-backend", choices=["rtmlib", "yolo"], default="rtmlib")
    parser.add_argument("--pose-model", type=Path, default=None, help="Required only for --pose-backend yolo")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder with posture class subfolders")
    parser.add_argument("--out-model", type=Path, default=Path("models/posture_clf.joblib"))
    parser.add_argument("--model-type", choices=["xgb", "hgb", "rf"], default="xgb")
    parser.add_argument("--min-visible-kpts", type=int, default=5)
    parser.add_argument("--conf-thr", type=float, default=0.25)
    parser.add_argument("--unknown-prob-thr", type=float, default=0.55)
    args = parser.parse_args()

    estimator = AnimalPoseEstimator(
        backend=args.pose_backend,
        pose_model=args.pose_model,
        device=args.device,
    )

    X, y, present_classes = extract_dataset_features(
        estimator, args.data_dir, min_visible_kpts=args.min_visible_kpts, conf_thr=args.conf_thr
    )

    unique_labels = sorted(set(y.tolist()))
    label_names = [present_classes[i] for i in unique_labels]

    # Remap to contiguous indices 0..K-1 for XGBoost compatibility
    remap = {orig: new for new, orig in enumerate(unique_labels)}
    y_mapped = np.asarray([remap[int(v)] for v in y], dtype=np.int64)

    clf = build_classifier(args.model_type)
    min_per_class = int(np.min(np.bincount(y_mapped)))
    n_splits = min(5, min_per_class)
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        preds = cross_val_predict(clf, X, y_mapped, cv=cv)
        print("\n=== Cross-Validation Report ===")
        print(classification_report(y_mapped, preds, target_names=label_names, digits=3))
        print("Confusion Matrix (rows=true, cols=pred):")
        print(confusion_matrix(y_mapped, preds))
    else:
        print("[WARN] Too few samples per class for cross-validation; fitting directly.")

    clf.fit(X, y_mapped)
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "classifier": clf,
        "class_names": label_names,
        "conf_thr": args.conf_thr,
        "min_visible_kpts": args.min_visible_kpts,
        "unknown_prob_thr": args.unknown_prob_thr,
        "pose_backend": args.pose_backend,
    }
    joblib.dump(bundle, args.out_model)
    print(f"\n[OK] Saved posture classifier bundle to {args.out_model}")


if __name__ == "__main__":
    main()
