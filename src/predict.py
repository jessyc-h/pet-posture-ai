"""End-to-end single-image inference: 17-Keypoint Animal Pose -> features -> posture classifier.

Test skeletons immediately (no classifier needed yet):
    python -m src.predict --source "C:/path/to/cat.jpg" --skeleton-only

Full posture prediction (after training models/posture_clf.joblib):
    python -m src.predict --clf-model models/posture_clf.joblib --source "C:/path/to/cat.jpg"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np

from .features import extract_image_features, is_cropped_closeup
from .pose_backend import AnimalPoseEstimator
from .schema import SKELETON_EDGES, UNKNOWN_LABEL
from .visual_features import DINOv2Extractor

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def predict_posture(
    kpts: np.ndarray,
    bbox_xyxy: np.ndarray,
    bundle: dict,
    img_shape: tuple[int, int] = (0, 0),
    img_bgr: np.ndarray | None = None,
    visual_extractor: DINOv2Extractor | None = None,
) -> tuple[str, float]:
    """Predict posture label + confidence, falling back to `unknown` when uncertain or cropped."""
    conf_thr = float(bundle.get("conf_thr", 0.25))
    min_vis = int(bundle.get("min_visible_kpts", 5))
    prob_thr = float(bundle.get("unknown_prob_thr", 0.45))

    if is_cropped_closeup(kpts, img_shape, conf_thr=max(conf_thr, 0.30)):
        return UNKNOWN_LABEL, 0.0

    feat, meta = extract_image_features(kpts, bbox_xyxy=bbox_xyxy, conf_thr=conf_thr)
    if meta["visible_count"] < min_vis:
        return UNKNOWN_LABEL, 0.0

    if bundle.get("use_visual", False):
        if visual_extractor is None or img_bgr is None:
            raise ValueError("Hybrid model requires img_bgr and visual_extractor.")
        vis_scale = float(bundle.get("visual_scale", 1.0))
        vis_emb = visual_extractor.extract(img_bgr, bbox_xyxy, flip=False) * vis_scale
        feat = np.concatenate([feat, vis_emb], axis=0)

    clf = bundle["classifier"]
    class_names: list[str] = bundle["class_names"]
    probs = clf.predict_proba(feat[None, :])[0]
    best_idx = int(np.argmax(probs))
    best_prob = float(probs[best_idx])

    if best_prob < prob_thr:
        return UNKNOWN_LABEL, best_prob
    return class_names[best_idx], best_prob


def draw_prediction(
    image: np.ndarray,
    bbox_xyxy: np.ndarray,
    kpts: np.ndarray,
    label_text: str,
    is_unknown: bool = False,
    conf_thr: float = 0.25,
) -> np.ndarray:
    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    color = (0, 200, 120) if not is_unknown else (0, 140, 255)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    for i, j in SKELETON_EDGES:
        if kpts[i, 2] >= conf_thr and kpts[j, 2] >= conf_thr:
            p1 = (int(kpts[i, 0]), int(kpts[i, 1]))
            p2 = (int(kpts[j, 0]), int(kpts[j, 1]))
            cv2.line(image, p1, p2, (255, 200, 0), 2)
    for x, y, c in kpts:
        if c >= conf_thr:
            cv2.circle(image, (int(x), int(y)), 4, (0, 255, 255), -1)

    cv2.putText(
        image,
        label_text,
        (x1, max(y1 - 8, 22)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict cat/dog posture from 17 keypoints.")
    parser.add_argument("--pose-backend", choices=["rtmlib", "yolo"], default="rtmlib")
    parser.add_argument("--rtmlib-mode", choices=["lightweight", "balanced", "performance"], default=None)
    parser.add_argument("--pose-model", type=Path, default=None, help="Required only for --pose-backend yolo")
    parser.add_argument("--clf-model", type=Path, default=None, help="Path to trained posture_clf.joblib")
    parser.add_argument("--skeleton-only", action="store_true", help="Draw 17 keypoints without posture classifier")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--source", type=Path, required=True, help="Image file or folder")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    if not args.skeleton_only and args.clf_model is None:
        parser.error("Provide --clf-model models/posture_clf.joblib, or pass --skeleton-only to test keypoints.")

    bundle = joblib.load(args.clf_model) if args.clf_model else None
    rtmlib_mode = args.rtmlib_mode or (bundle.get("rtmlib_mode", "balanced") if bundle else "balanced")
    estimator = AnimalPoseEstimator(
        backend=args.pose_backend,
        pose_model=args.pose_model,
        device=args.device,
        rtmlib_mode=rtmlib_mode,
    )
    visual_extractor = (
        DINOv2Extractor(model_id=bundle.get("visual_model_id", "facebook/dinov2-small"), device=args.device)
        if (bundle and bundle.get("use_visual", False))
        else None
    )
    conf_thr = float(bundle.get("conf_thr", 0.25)) if bundle else 0.25

    sources = (
        [args.source]
        if args.source.is_file()
        else [p for p in sorted(args.source.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for img_path in sources:
        raw = np.fromfile(str(img_path), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size > 0 else None
        if img is None:
            continue
        detections = estimator.predict(img)
        if not detections:
            print(f"{img_path.name}: no animal detected -> {UNKNOWN_LABEL}")
            continue

        for det in detections:
            if args.skeleton_only or bundle is None:
                vis_cnt = int(np.sum(det.keypoints[:, 2] >= conf_thr))
                label_text = f"{det.species}: {vis_cnt}/17 kpts"
                print(f"{img_path.name}: detected {vis_cnt}/17 keypoints")
                draw_prediction(img, det.bbox_xyxy, det.keypoints, label_text, is_unknown=False, conf_thr=conf_thr)
            else:
                posture, prob = predict_posture(
                    det.keypoints,
                    det.bbox_xyxy,
                    bundle,
                    img_shape=det.img_shape,
                    img_bgr=img,
                    visual_extractor=visual_extractor,
                )
                label_text = f"{det.species}: {posture} ({prob:.2f})"
                print(f"{img_path.name} [{det.species}]: {posture} (prob={prob:.2f})")
                draw_prediction(
                    img,
                    det.bbox_xyxy,
                    det.keypoints,
                    label_text,
                    is_unknown=(posture == UNKNOWN_LABEL),
                    conf_thr=conf_thr,
                )

        cv2.imwrite(str(args.out_dir / img_path.name), img)

    print(f"[OK] Annotated outputs saved to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
