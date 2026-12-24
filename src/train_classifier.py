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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import extract_image_features, flip_keypoints_horizontal, is_cropped_closeup
from .pose_backend import AnimalPoseEstimator
from .visual_features import DINOv2Extractor

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VISUAL_SCALE = 5.0  # Balances 384-dim L2-normed DINOv2 (~5.0 norm) against ~71-dim keypoints (~8.4 norm)


def build_classifier(model_type: str, kpt_dim: int, use_visual: bool):
    if model_type == "lr":
        # Standardize only keypoint dims; DINOv2 dims are already L2-normalized and pre-weighted
        if use_visual:
            prep = ColumnTransformer(
                [
                    ("kpt", StandardScaler(), slice(0, kpt_dim)),
                    ("vis", "passthrough", slice(kpt_dim, None)),
                ]
            )
        else:
            prep = StandardScaler()
        return Pipeline(
            [
                ("prep", prep),
                (
                    "clf",
                    LogisticRegression(
                        C=0.5,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )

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


def _imread_unicode(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None


def extract_dataset_features(
    estimator: AnimalPoseEstimator,
    data_dir: Path,
    visual_extractor: DINOv2Extractor | None = None,
    min_visible_kpts: int = 5,
    conf_thr: float = 0.25,
    augment: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    X: list[np.ndarray] = []
    y: list[int] = []
    groups: list[int] = []
    rng = np.random.default_rng(42)

    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if not class_dirs:
        raise RuntimeError(f"No class subfolders found inside {data_dir}")

    present_classes: list[str] = []
    sample_group_id = 0
    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        img_paths = [p for p in cls_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
        if not img_paths:
            print(f"[WARN] No images found in {cls_dir} (skipping)")
            continue

        class_idx = len(present_classes)
        present_classes.append(cls_name)
        kept = 0
        skipped_closeup = 0
        for img_path in img_paths:
            img_bgr = _imread_unicode(img_path)
            if img_bgr is None:
                continue

            detections = estimator.predict(img_bgr)
            if not detections:
                continue

            # Pick the highest-confidence animal in the training image
            best = max(detections, key=lambda d: d.det_conf)
            if is_cropped_closeup(best.keypoints, best.img_shape, conf_thr=max(conf_thr, 0.30)):
                skipped_closeup += 1
                continue

            feat, meta = extract_image_features(best.keypoints, bbox_xyxy=best.bbox_xyxy, conf_thr=conf_thr)
            if meta["visible_count"] < min_visible_kpts:
                continue

            vis_emb = (
                visual_extractor.extract(img_bgr, best.bbox_xyxy, flip=False) * VISUAL_SCALE
                if visual_extractor
                else None
            )
            full_feat = np.concatenate([feat, vis_emb], axis=0) if vis_emb is not None else feat

            gid = sample_group_id
            sample_group_id += 1
            X.append(full_feat)
            y.append(class_idx)
            groups.append(gid)

            if augment:
                img_w = best.img_shape[1] if best.img_shape[1] > 0 else img_bgr.shape[1]
                # 1) Horizontally flipped mirror sample (keeps left/right symmetry)
                fkpts, fbbox = flip_keypoints_horizontal(best.keypoints, best.bbox_xyxy, img_w)
                ff, _ = extract_image_features(fkpts, bbox_xyxy=fbbox, conf_thr=conf_thr)
                fvis = (
                    visual_extractor.extract(img_bgr, best.bbox_xyxy, flip=True) * VISUAL_SCALE
                    if visual_extractor
                    else None
                )
                X.append(np.concatenate([ff, fvis], axis=0) if fvis is not None else ff)
                y.append(class_idx)
                groups.append(gid)

                # 2) Slight keypoint jitter (improves robustness to minor pose noise)
                jitter = best.keypoints.copy()
                noise_std = max(meta["scale"] * 0.02, 1.0)
                jitter[:, :2] += rng.normal(0.0, noise_std, size=(jitter.shape[0], 2)).astype(np.float32)
                jf, _ = extract_image_features(jitter, bbox_xyxy=best.bbox_xyxy, conf_thr=conf_thr)
                X.append(np.concatenate([jf, vis_emb], axis=0) if vis_emb is not None else jf)
                y.append(class_idx)
                groups.append(gid)

            kept += 1

        extra = f" (skipped {skipped_closeup} close-ups)" if skipped_closeup else ""
        print(f"[INFO] {cls_name}: kept {kept}/{len(img_paths)} images{extra}")

    if not X:
        raise RuntimeError("No valid training samples extracted. Check your pose backend and image folders.")

    return (
        np.stack(X, axis=0),
        np.asarray(y, dtype=np.int64),
        np.asarray(groups, dtype=np.int64),
        present_classes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Hybrid (Keypoints + DINOv2) posture classifier.")
    parser.add_argument("--pose-backend", choices=["rtmlib", "yolo"], default="rtmlib")
    parser.add_argument("--rtmlib-mode", choices=["lightweight", "balanced", "performance"], default="balanced")
    parser.add_argument("--pose-model", type=Path, default=None, help="Required only for --pose-backend yolo")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder with posture class subfolders")
    parser.add_argument("--out-model", type=Path, default=Path("models/posture_clf.joblib"))
    parser.add_argument("--model-type", choices=["lr", "xgb", "hgb", "rf"], default="lr")
    parser.add_argument("--visual-model", type=str, default="facebook/dinov2-small")
    parser.add_argument("--no-visual", action="store_true", help="Disable DINOv2 visual features (keypoints only)")
    parser.add_argument("--min-visible-kpts", type=int, default=5)
    parser.add_argument("--conf-thr", type=float, default=0.25)
    parser.add_argument("--unknown-prob-thr", type=float, default=0.45)
    parser.add_argument("--no-augment", action="store_true", help="Disable flip & jitter augmentation")
    args = parser.parse_args()

    estimator = AnimalPoseEstimator(
        backend=args.pose_backend,
        pose_model=args.pose_model,
        device=args.device,
        rtmlib_mode=args.rtmlib_mode,
        detect_species=False,
    )
    visual_extractor = (
        None if args.no_visual else DINOv2Extractor(model_id=args.visual_model, device=args.device)
    )

    X, y, groups, present_classes = extract_dataset_features(
        estimator,
        args.data_dir,
        visual_extractor=visual_extractor,
        min_visible_kpts=args.min_visible_kpts,
        conf_thr=args.conf_thr,
        augment=not args.no_augment,
    )

    unique_labels = sorted(set(y.tolist()))
    label_names = [present_classes[i] for i in unique_labels]

    # Remap to contiguous indices 0..K-1 for XGBoost compatibility
    remap = {orig: new for new, orig in enumerate(unique_labels)}
    y_mapped = np.asarray([remap[int(v)] for v in y], dtype=np.int64)

    use_visual = not args.no_visual
    kpt_dim = X.shape[1] - 384 if use_visual else X.shape[1]
    clf = build_classifier(args.model_type, kpt_dim=kpt_dim, use_visual=use_visual)
    # Count unique original images per class for honest group-stratified CV
    orig_per_class = [len(set(groups[y_mapped == c].tolist())) for c in range(len(label_names))]
    n_splits = min(5, min(orig_per_class))
    if n_splits >= 2:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        preds = cross_val_predict(clf, X, y_mapped, cv=cv, groups=groups)
        # Report metrics on original (first) sample of each image group so numbers aren't inflated
        seen_g: set[int] = set()
        orig_mask = []
        for g in groups.tolist():
            if g not in seen_g:
                seen_g.add(g)
                orig_mask.append(True)
            else:
                orig_mask.append(False)
        orig_mask_arr = np.asarray(orig_mask, dtype=bool)
        print("\n=== Cross-Validation Report (honest, grouped by image) ===")
        print(classification_report(y_mapped[orig_mask_arr], preds[orig_mask_arr], target_names=label_names, digits=3))
        print("Confusion Matrix (rows=true, cols=pred):")
        print(confusion_matrix(y_mapped[orig_mask_arr], preds[orig_mask_arr]))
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
        "rtmlib_mode": args.rtmlib_mode,
        "use_visual": use_visual,
        "visual_model_id": args.visual_model if use_visual else None,
        "visual_scale": VISUAL_SCALE if use_visual else 1.0,
    }
    joblib.dump(bundle, args.out_model)
    print(f"\n[OK] Saved Hybrid posture classifier bundle to {args.out_model}")


if __name__ == "__main__":
    main()
