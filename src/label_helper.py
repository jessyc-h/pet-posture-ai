"""Fast 1-key photo sorter to build data/posture_images/{sitting,standing,lying,walking,scratching}.

Point it at any folder of unlabeled cat/dog photos (e.g. your Animal Pose images),
and press a single key to copy each photo into the right posture folder:
    [1] sitting   [2] standing   [3] lying   [4] walking   [5] scratching
    [s] skip      [q] quit

Example usage:
    python -m src.label_helper --source "C:/path/to/unlabeled_pet_photos"
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
KEY_MAP = {
    ord("1"): "sitting",
    ord("2"): "standing",
    ord("3"): "lying",
    ord("4"): "walking",
    ord("5"): "scratching",
    ord("6"): "standing_2legs",
}


def count_existing(out_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for cls in KEY_MAP.values():
        d = out_dir / cls
        d.mkdir(parents=True, exist_ok=True)
        counts[cls] = sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="1-key image sorter for pet posture training.")
    parser.add_argument("--source", type=Path, required=True, help="Folder of unlabeled cat/dog images")
    parser.add_argument("--out-dir", type=Path, default=Path("data/posture_images"))
    args = parser.parse_args()

    counts = count_existing(args.out_dir)
    already_sorted = {
        p.name
        for cls in KEY_MAP.values()
        for p in (args.out_dir / cls).iterdir()
        if p.is_file()
    }

    images = [
        p for p in sorted(args.source.rglob("*"))
        if p.suffix.lower() in IMAGE_EXTS and p.name not in already_sorted
    ]
    if not images:
        print(f"No new images to sort in {args.source}")
        return

    print(f"Found {len(images)} unsorted images. Press 1-6 to sort, 's' to skip, 'q' to quit.")
    win_name = "Pet Posture Sorter (1:sit 2:stand 3:lie 4:walk 5:scratch 6:2legs | s:skip q:quit)"

    for idx, img_path in enumerate(images, start=1):
        raw = np.fromfile(str(img_path), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size > 0 else None
        if img is None:
            continue

        # Resize to fit comfortably on screen
        h, w = img.shape[:2]
        scale = min(900 / max(w, 1), 650 / max(h, 1), 1.0)
        disp = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1.0 else img.copy()

        status = f"[{idx}/{len(images)}] " + " | ".join(f"{k}:{v}" for k, v in counts.items())
        cv2.rectangle(disp, (0, 0), (disp.shape[1], 34), (20, 20, 20), -1)
        cv2.putText(disp, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(win_name, disp)
        key = cv2.waitKey(0) & 0xFF

        if key == ord("q") or key == 27:  # q or Esc
            break
        if key == ord("s"):
            continue
        if key in KEY_MAP:
            cls_name = KEY_MAP[key]
            dst = args.out_dir / cls_name / img_path.name
            shutil.copy2(img_path, dst)
            counts[cls_name] += 1
            print(f"  -> {cls_name}: {img_path.name}")

    cv2.destroyAllWindows()
    print("\nFinal counts:", counts)


if __name__ == "__main__":
    main()
