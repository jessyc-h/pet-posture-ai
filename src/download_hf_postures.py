"""Stream pre-labeled pet posture images directly from Hugging Face (no full download needed).

Sources:
  1. stockeh/dog-pose-cv (20,500+ dogs labeled sitting / standing / lying down)
  2. visual-layer/oxford-iiit-pet-vl-enriched (cats & dogs filtered by caption for cat postures)

Example usage:
    pip install datasets
    python -m src.download_hf_postures --per-class 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def _normalize_label(raw: str) -> str | None:
    s = raw.strip().lower().replace("_", " ").replace("-", " ")
    if "sit" in s:
        return "sitting"
    if "stand" in s:
        return "standing"
    if "ly" in s or "lay" in s or "sleep" in s:
        return "lying"
    if "walk" in s or "run" in s:
        return "walking"
    if "scratch" in s:
        return "scratching"
    return None


def _save_pil(img_obj, dst: Path) -> bool:
    if not isinstance(img_obj, Image.Image):
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    img_obj.convert("RGB").save(dst, format="JPEG", quality=92)
    return True


def fetch_stockeh_dogs(out_dir: Path, per_class: int) -> dict[str, int]:
    from datasets import load_dataset

    print(f"[INFO] Streaming stockeh/dog-pose-cv (up to {per_class} per class: sitting, standing, lying)...")
    ds = load_dataset("stockeh/dog-pose-cv", split="train", streaming=True)
    features = getattr(ds, "features", None)

    counts = {"sitting": 0, "standing": 0, "lying": 0}
    idx = 0
    for row in ds:
        if all(v >= per_class for v in counts.values()):
            break

        # Find image column and label column flexibly
        img_obj = row.get("image") or row.get("img")
        raw_lbl = None
        for key in ("label", "pose", "posture", "class", "category"):
            if key in row and row[key] is not None:
                val = row[key]
                if isinstance(val, int) and features and key in features and hasattr(features[key], "int2str"):
                    raw_lbl = features[key].int2str(val)
                else:
                    raw_lbl = str(val)
                break

        if img_obj is None or raw_lbl is None:
            continue

        cls = _normalize_label(raw_lbl)
        if cls not in counts or counts[cls] >= per_class:
            continue

        dst = out_dir / cls / f"hf_dog_{cls}_{idx:05d}.jpg"
        if _save_pil(img_obj, dst):
            counts[cls] += 1
            idx += 1

    print(f"[OK] stockeh/dog-pose-cv saved: {counts}")
    return counts


def fetch_oxford_cats(out_dir: Path, per_class: int) -> dict[str, int]:
    from datasets import load_dataset

    print(f"[INFO] Streaming visual-layer/oxford-iiit-pet-vl-enriched for cat postures (up to {per_class} each)...")
    ds = load_dataset("visual-layer/oxford-iiit-pet-vl-enriched", split="train", streaming=True)

    counts = {"sitting": 0, "standing": 0, "lying": 0, "walking": 0}
    checked = 0
    idx = 0
    for row in ds:
        if all(v >= per_class for v in counts.values()) or checked >= 3500:
            break
        checked += 1

        # Combine any text/caption fields to look for cat + posture words
        text_parts = []
        for k in ("caption_enriched", "caption", "description", "text", "label_cat_dog"):
            v = row.get(k)
            if isinstance(v, str):
                text_parts.append(v.lower())
        caption = " ".join(text_parts)
        if "cat" not in caption and "kitten" not in caption:
            continue

        matched = []
        if "sitting" in caption:
            matched.append("sitting")
        if "standing" in caption:
            matched.append("standing")
        if "lying" in caption or "laying" in caption or "sleeping" in caption:
            matched.append("lying")
        if "walking" in caption:
            matched.append("walking")

        # Only keep unambiguous captions mentioning exactly one posture
        if len(matched) != 1:
            continue
        cls = matched[0]
        if counts[cls] >= per_class:
            continue

        img_obj = row.get("image")
        dst = out_dir / cls / f"hf_cat_{cls}_{idx:05d}.jpg"
        if _save_pil(img_obj, dst):
            counts[cls] += 1
            idx += 1

    print(f"[OK] oxford-iiit-pet-vl-enriched cat postures saved: {counts}")
    return counts


def main() -> None:
    try:
        import datasets  # noqa: F401
    except ImportError as exc:
        raise ImportError("datasets is not installed. Run: pip install datasets") from exc

    parser = argparse.ArgumentParser(description="Stream pre-labeled pet posture images from Hugging Face.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/posture_images"))
    parser.add_argument("--per-class", type=int, default=40, help="Images per class per source")
    parser.add_argument("--skip-cats", action="store_true", help="Only fetch stockeh/dog-pose-cv")
    args = parser.parse_args()

    fetch_stockeh_dogs(args.out_dir, args.per_class)
    if not args.skip_cats:
        try:
            fetch_oxford_cats(args.out_dir, max(args.per_class // 2, 15))
        except Exception as exc:
            print(f"[WARN] Could not stream oxford cat captions ({exc}); continuing with dog dataset.")

    print("\nFinal image counts in data/posture_images:")
    for cls in ("sitting", "standing", "lying", "walking", "scratching"):
        d = args.out_dir / cls
        d.mkdir(parents=True, exist_ok=True)
        cnt = sum(1 for p in d.iterdir() if p.is_file())
        print(f"  {cls:12s}: {cnt}")

    print("\nNote: Add ~15-20 photos to any low folder (like 'scratching' or 'walking'), then run:")
    print(f"  python -m src.train_classifier --data-dir {args.out_dir}")


if __name__ == "__main__":
    main()
