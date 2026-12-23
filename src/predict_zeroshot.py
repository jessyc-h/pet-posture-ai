"""Zero-dataset single-image tester: YOLO (cat/dog crop) + CLIP (posture classification).

No dataset download or training required. Useful for testing on real cat/dog photos
immediately before training a custom Option A pose + classifier pipeline.

Example usage:
    pip install transformers
    python -m src.predict_zeroshot --source "C:/path/to/pet.jpg"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .schema import UNKNOWN_LABEL

# COCO class IDs in standard pretrained YOLO
COCO_PET_CLASSES = {15: "cat", 16: "dog"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Short, distinct visual captions per class (CLIP responds better to natural captions
# without overlapping words like "upright" across sitting and standing).
POSTURE_PROMPTS: dict[str, list[str]] = {
    "sitting": [
        "a {species} sitting",
        "a photo of a sitting {species}",
        "a {species} sitting neatly with its bottom on the floor",
    ],
    "standing": [
        "a {species} standing on all four legs",
        "a photo of a standing {species} from the side",
        "a {species} standing still on four legs with straight legs",
    ],
    "lying": [
        "a {species} lying down",
        "a sleeping {species} laying on the floor",
        "a {species} resting flat on the ground",
    ],
    "walking": [
        "a {species} walking",
        "a photo of a {species} walking forward",
        "a {species} in motion striding across the ground",
    ],
    "scratching": [
        "a {species} scratching itself",
        "a {species} scratching its ear with its back foot",
        "a {species} itching its neck with a hind paw",
    ],
}


def load_clip(model_id: str, device: str):
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model


def classify_crop_clip(
    crop_rgb: np.ndarray,
    species: str,
    processor,
    model,
    device: str,
    unknown_thr: float = 0.35,
) -> tuple[str, float, dict[str, float]]:
    pil_img = Image.fromarray(crop_rgb)
    classes = list(POSTURE_PROMPTS.keys())

    # Flatten all prompts, then average logits per class
    all_prompts: list[str] = []
    prompt_to_cls: list[int] = []
    for cls_i, cls_name in enumerate(classes):
        for tmpl in POSTURE_PROMPTS[cls_name]:
            all_prompts.append(tmpl.format(species=species))
            prompt_to_cls.append(cls_i)

    inputs = processor(text=all_prompts, images=pil_img, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits_per_image[0].cpu().numpy()

    # Average prompt logits per class, then softmax across the 5 posture classes
    cls_logits = np.zeros(len(classes), dtype=np.float32)
    for cls_i in range(len(classes)):
        idxs = [k for k, c in enumerate(prompt_to_cls) if c == cls_i]
        cls_logits[cls_i] = float(np.mean(logits[idxs]))

    exp_l = np.exp(cls_logits - np.max(cls_logits))
    probs = exp_l / np.sum(exp_l)

    scores = {classes[i]: float(probs[i]) for i in range(len(classes))}
    best_i = int(np.argmax(probs))
    best_prob = float(probs[best_i])
    label = classes[best_i] if best_prob >= unknown_thr else UNKNOWN_LABEL
    return label, best_prob, scores


def crop_with_padding(img: np.ndarray, xyxy: np.ndarray, pad: float = 0.10) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw, bh = x2 - x1, y2 - y1
    px1 = max(int(x1 - bw * pad), 0)
    py1 = max(int(y1 - bh * pad), 0)
    px2 = min(int(x2 + bw * pad), w)
    py2 = min(int(y2 + bh * pad), h)
    return img[py1:py2, px1:px2]


def main() -> None:
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description="Test cat/dog posture detection on images with zero training.")
    parser.add_argument("--source", type=Path, required=True, help="Path to an image file or folder of images")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Where to save annotated images")
    parser.add_argument("--yolo-model", type=str, default="yolo11n.pt", help="Pretrained YOLO detector weights")
    parser.add_argument("--clip-model", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--unknown-thr", type=float, default=0.35, help="Below this probability -> unknown")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Running on {device}. Loading YOLO ({args.yolo_model}) and CLIP ({args.clip_model})...")
    detector = YOLO(args.yolo_model)
    processor, clip_model = load_clip(args.clip_model, device)

    sources = (
        [args.source]
        if args.source.is_file()
        else [p for p in sorted(args.source.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]
    )
    if not sources:
        print(f"[WARN] No images found at {args.source}")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for img_path in sources:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"[WARN] Could not read {img_path}")
            continue

        results = detector.predict(img_bgr, classes=list(COCO_PET_CLASSES.keys()), verbose=False)
        boxes = results[0].boxes if results else None
        if boxes is None or len(boxes) == 0:
            print(f"{img_path.name}: no cat/dog detected -> {UNKNOWN_LABEL}")
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().numpy()
            cls_id = int(boxes.cls[i].item())
            species = COCO_PET_CLASSES.get(cls_id, "pet")

            crop = crop_with_padding(img_rgb, xyxy)
            if crop.size == 0:
                continue

            posture, prob, scores = classify_crop_clip(
                crop, species, processor, clip_model, device, unknown_thr=args.unknown_thr
            )
            score_str = ", ".join(f"{k}={v:.2f}" for k, v in sorted(scores.items(), key=lambda x: -x[1]))
            print(f"{img_path.name} [{species}]: {posture} ({prob:.2f}) | {score_str}")

            x1, y1, x2, y2 = [int(v) for v in xyxy]
            color = (0, 200, 120) if posture != UNKNOWN_LABEL else (0, 140, 255)
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                img_bgr,
                f"{species}: {posture} ({prob:.2f})",
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )

        out_path = args.out_dir / img_path.name
        cv2.imwrite(str(out_path), img_bgr)

    print(f"[OK] Saved annotated image(s) to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
