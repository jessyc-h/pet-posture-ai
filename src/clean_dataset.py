"""Remove exact and near-duplicate images within and across posture folders.

- Duplicate inside the SAME class folder: keeps one, deletes the extra copy.
- Duplicate across DIFFERENT class folders: deletes both (contradictory labels hurt training).

Example usage:
    python -m src.clean_dataset --data-dir data/posture_images
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def dhash(img_path: Path, hash_size: int = 8) -> int | None:
    """Compute a 64-bit difference hash (catches exact & resized duplicates)."""
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    resized = cv2.resize(img, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def main() -> None:
    parser = argparse.ArgumentParser(description="Deduplicate posture image folders.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/posture_images"))
    args = parser.parse_args()

    seen: dict[int, tuple[str, Path]] = {}
    same_cls_removed = 0
    cross_cls_removed = 0
    corrupt_removed = 0

    for cls_dir in sorted(p for p in args.data_dir.iterdir() if p.is_dir()):
        cls_name = cls_dir.name
        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            h = dhash(img_path)
            if h is None:
                img_path.unlink(missing_ok=True)
                corrupt_removed += 1
                continue

            if h in seen:
                prev_cls, prev_path = seen[h]
                if prev_cls == cls_name:
                    img_path.unlink(missing_ok=True)
                    same_cls_removed += 1
                else:
                    # Same image appeared in two different classes -> remove both
                    img_path.unlink(missing_ok=True)
                    if prev_path.exists():
                        prev_path.unlink(missing_ok=True)
                        cross_cls_removed += 1
                    cross_cls_removed += 1
            else:
                seen[h] = (cls_name, img_path)

    print(
        f"[OK] Removed {same_cls_removed} same-class duplicates, "
        f"{cross_cls_removed} cross-class conflicts, {corrupt_removed} corrupt files."
    )
    print("\nRemaining images per folder:")
    for cls_dir in sorted(p for p in args.data_dir.iterdir() if p.is_dir()):
        cnt = sum(1 for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        print(f"  {cls_dir.name:12s}: {cnt}")


if __name__ == "__main__":
    main()
