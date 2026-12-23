"""Stream pre-labeled cat & dog posture images directly from Hugging Face.

Uses `visual-layer/oxford-iiit-pet-vl-enriched` (Parquet streaming, no full download),
filtering unambiguous enriched captions for dogs and/or cats in:
  sitting, standing, lying, walking, scratching.

Example usage:
    python -m src.download_hf_postures --species dog --per-class 40
    python -m src.download_hf_postures --species both --per-class 30
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def _save_pil(img_obj, dst: Path) -> bool:
    if not isinstance(img_obj, Image.Image):
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    img_obj.convert("RGB").save(dst, format="JPEG", quality=92)
    return True


def _detect_posture(caption: str) -> str | None:
    matched: list[str] = []
    if "sitting" in caption:
        matched.append("sitting")
    if "standing" in caption:
        matched.append("standing")
    if "lying" in caption or "laying" in caption or "sleeping" in caption:
        matched.append("lying")
    if "walking" in caption or "running" in caption:
        matched.append("walking")
    if "scratching" in caption:
        matched.append("scratching")
    # Keep only unambiguous captions mentioning a single posture
    return matched[0] if len(matched) == 1 else None


def fetch_oxford_pets(
    out_dir: Path,
    species: str = "dog",
    per_class: int = 40,
    split: str = "train",
    flat: bool = False,
    max_scan: int = 7500,
) -> dict[str, int]:
    from datasets import load_dataset

    print(
        f"[INFO] Streaming visual-layer/oxford-iiit-pet-vl-enriched "
        f"(split={split}, species={species}, up to {per_class} per class)..."
    )
    ds = load_dataset("visual-layer/oxford-iiit-pet-vl-enriched", split=split, streaming=True)

    counts = {"sitting": 0, "standing": 0, "lying": 0, "walking": 0, "scratching": 0}
    scanned = 0
    saved_total = 0

    for row in ds:
        if all(v >= per_class for v in counts.values()) or scanned >= max_scan:
            break
        scanned += 1

        if scanned == 1:
            print(f"[INFO] Dataset columns: {list(row.keys())}")

        text_parts = []
        for k in ("caption_enriched", "caption", "description", "text", "label_cat_dog"):
            v = row.get(k)
            if isinstance(v, str):
                text_parts.append(v.lower())
        caption = " ".join(text_parts)

        is_cat = ("cat" in caption or "kitten" in caption) and "dog" not in caption
        is_dog = ("dog" in caption or "puppy" in caption) and "cat" not in caption
        if species == "dog" and not is_dog:
            continue
        if species == "cat" and not is_cat:
            continue
        if species == "both" and not (is_dog or is_cat):
            continue

        cls = _detect_posture(caption)
        if cls is None or counts[cls] >= per_class:
            continue

        img_obj = row.get("image")
        tag = "dog" if is_dog else "cat"
        filename = f"hf_{tag}_{cls}_{scanned:05d}.jpg"
        dst = (out_dir / filename) if flat else (out_dir / cls / filename)
        if _save_pil(img_obj, dst):
            counts[cls] += 1
            saved_total += 1
            if saved_total % 20 == 0:
                print(f"  ...scanned {scanned} rows | saved: {counts}")

    print(f"[OK] Finished scanning {scanned} rows. Saved: {counts}")
    return counts


def main() -> None:
    try:
        import datasets  # noqa: F401
    except ImportError as exc:
        raise ImportError("datasets is not installed. Run: pip install datasets") from exc

    parser = argparse.ArgumentParser(description="Stream pre-labeled cat/dog posture images from Hugging Face.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/posture_images"))
    parser.add_argument("--species", choices=["dog", "cat", "both"], default="dog")
    parser.add_argument("--split", choices=["train", "test"], default="train", help="Use 'test' for unseen test photos")
    parser.add_argument("--flat", action="store_true", help="Save all images directly into out-dir (good for testing)")
    parser.add_argument("--per-class", type=int, default=40, help="Max images to save per posture")
    args = parser.parse_args()

    fetch_oxford_pets(
        args.out_dir,
        species=args.species,
        per_class=args.per_class,
        split=args.split,
        flat=args.flat,
    )

    if args.flat:
        total = sum(1 for p in args.out_dir.iterdir() if p.is_file()) if args.out_dir.exists() else 0
        print(f"\nSaved {total} unseen test images into {args.out_dir}")
    else:
        print("\nTotal images now in data/posture_images:")
        for cls_dir in sorted(p for p in args.out_dir.iterdir() if p.is_dir()):
            cnt = sum(1 for p in cls_dir.rglob("*") if p.is_file())
            print(f"  {cls_dir.name:15s}: {cnt}")


if __name__ == "__main__":
    main()
