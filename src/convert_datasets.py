"""Unify Animal Pose (COCO JSON), AP-10K (COCO JSON), and Ultralytics dog-pose (YOLO 24-kpt)
into one clean 17-keypoint YOLO-Pose dataset for cats and dogs.

Example usage:
    python -m src.convert_datasets ^
        --out data/unified_pose ^
        --animal-pose-json "D:/datasets/Animal Pose Dataset/keypoints.json" ^
        --animal-pose-imgs "D:/datasets/Animal Pose Dataset/images" ^
        --dog-pose-dir "D:/datasets/dog-pose" ^
        --ap10k-json "D:/datasets/ap-10k/annotations/ap10k-train-split1.json" ^
        --ap10k-imgs "D:/datasets/ap-10k/data"
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import yaml

from .schema import (
    COCO_KEYPOINT_ALIASES,
    DOG_POSE_24_TO_17,
    FLIP_IDX,
    KPT_IDX,
    NUM_KEYPOINTS,
    SPECIES_CLASSES,
)

SPECIES_ALIASES = {
    "cat": 0,
    "cats": 0,
    "feline": 0,
    "dog": 1,
    "dogs": 1,
    "canine": 1,
}


def _write_yolo_sample(
    src_img: Path,
    lines: list[str],
    out_dir: Path,
    split: str,
    prefix: str,
) -> bool:
    if not src_img.exists() or not lines:
        return False
    img_dir = out_dir / "images" / split
    lbl_dir = out_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{prefix}_{src_img.stem}"
    dst_img = img_dir / f"{stem}{src_img.suffix.lower()}"
    dst_lbl = lbl_dir / f"{stem}.txt"

    if not dst_img.exists():
        shutil.copy2(src_img, dst_img)
    dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def _build_coco_kpt_map(category_kpts: list[str]) -> dict[int, int]:
    """Map unified_idx -> source_coco_kpt_idx by keypoint name."""
    mapping: dict[int, int] = {}
    for src_i, raw_name in enumerate(category_kpts):
        norm = raw_name.strip().lower().replace(" ", "_").replace("-", "_")
        target_name = COCO_KEYPOINT_ALIASES.get(norm)
        if target_name is not None:
            u_idx = KPT_IDX[target_name]
            mapping.setdefault(u_idx, src_i)
    return mapping


def convert_coco_pose(
    json_path: Path,
    img_root: Path,
    out_dir: Path,
    prefix: str,
    val_ratio: float = 0.15,
    rng: random.Random | None = None,
) -> int:
    """Convert a COCO-format animal pose dataset (Animal Pose or AP-10K) to YOLO-Pose."""
    rng = rng or random.Random(42)
    data = json.loads(json_path.read_text(encoding="utf-8"))

    # Category ID -> (species_id, kpt_map)
    cat_info: dict[int, tuple[int, dict[int, int]]] = {}
    for cat in data.get("categories", []):
        name = str(cat.get("name", "")).strip().lower()
        if name in SPECIES_ALIASES:
            kpt_map = _build_coco_kpt_map(cat.get("keypoints", []))
            if kpt_map:
                cat_info[int(cat["id"])] = (SPECIES_ALIASES[name], kpt_map)

    if not cat_info:
        print(f"[WARN] No cat/dog categories with keypoints found in {json_path}")
        return 0

    images = {int(im["id"]): im for im in data.get("images", [])}
    anns_by_img: dict[int, list[dict]] = {}
    for ann in data.get("annotations", []):
        if int(ann.get("category_id", -1)) in cat_info and ann.get("keypoints"):
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    count = 0
    for img_id, anns in anns_by_img.items():
        im = images.get(img_id)
        if not im:
            continue
        w, h = float(im["width"]), float(im["height"])
        if w <= 0 or h <= 0:
            continue

        rel_name = im["file_name"]
        src_img = img_root / rel_name
        if not src_img.exists():
            src_img = img_root / Path(rel_name).name
        if not src_img.exists():
            continue

        lines: list[str] = []
        for ann in anns:
            species_id, kpt_map = cat_info[int(ann["category_id"])]
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            cx = min(max((bx + bw / 2.0) / w, 0.0), 1.0)
            cy = min(max((by + bh / 2.0) / h, 0.0), 1.0)
            nw = min(max(bw / w, 0.0), 1.0)
            nh = min(max(bh / h, 0.0), 1.0)

            src_kpts = ann["keypoints"]
            out_kpts: list[str] = []
            for u_idx in range(NUM_KEYPOINTS):
                s_idx = kpt_map.get(u_idx)
                if s_idx is not None and (3 * s_idx + 2) < len(src_kpts):
                    kx = float(src_kpts[3 * s_idx])
                    ky = float(src_kpts[3 * s_idx + 1])
                    kv = int(src_kpts[3 * s_idx + 2])
                    if kv > 0 and (kx > 0 or ky > 0):
                        nx = min(max(kx / w, 0.0), 1.0)
                        ny = min(max(ky / h, 0.0), 1.0)
                        out_kpts.extend([f"{nx:.6f}", f"{ny:.6f}", str(kv)])
                        continue
                out_kpts.extend(["0.000000", "0.000000", "0"])

            lines.append(f"{species_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f} " + " ".join(out_kpts))

        split = "val" if rng.random() < val_ratio else "train"
        if _write_yolo_sample(src_img, lines, out_dir, split, prefix):
            count += 1

    print(f"[OK] {prefix}: converted {count} images from {json_path.name}")
    return count


def convert_dog_pose_yolo(dog_pose_dir: Path, out_dir: Path, prefix: str = "dogpose") -> int:
    """Convert Ultralytics dog-pose (24 keypoints, single class 0=dog) -> unified 17-kpt (class 1=dog)."""
    count = 0
    for split in ("train", "val"):
        lbl_dir = dog_pose_dir / "labels" / split
        img_dir = dog_pose_dir / "images" / split
        if not lbl_dir.exists() or not img_dir.exists():
            continue

        for lbl_file in lbl_dir.glob("*.txt"):
            # Find matching image (.jpg / .png / .jpeg)
            src_img = None
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                cand = img_dir / f"{lbl_file.stem}{ext}"
                if cand.exists():
                    src_img = cand
                    break
            if src_img is None:
                continue

            out_lines: list[str] = []
            for raw_line in lbl_file.read_text(encoding="utf-8").splitlines():
                parts = raw_line.strip().split()
                if len(parts) < 5 + 24 * 3:
                    continue
                bbox = parts[1:5]
                kpts_24 = parts[5:]
                out_kpts: list[str] = []
                for u_idx in range(NUM_KEYPOINTS):
                    s_idx = DOG_POSE_24_TO_17[u_idx]
                    kx, ky, kv = kpts_24[3 * s_idx : 3 * s_idx + 3]
                    out_kpts.extend([kx, ky, kv])
                # Unified class 1 = dog
                out_lines.append("1 " + " ".join(bbox) + " " + " ".join(out_kpts))

            if _write_yolo_sample(src_img, out_lines, out_dir, split, prefix):
                count += 1

    print(f"[OK] {prefix}: converted {count} images from {dog_pose_dir}")
    return count


def write_dataset_yaml(out_dir: Path) -> Path:
    cfg = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "kpt_shape": [NUM_KEYPOINTS, 3],
        "flip_idx": FLIP_IDX,
        "names": SPECIES_CLASSES,
    }
    yaml_path = out_dir / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"[OK] Wrote YOLO-Pose config to {yaml_path}")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Unify cat/dog pose datasets into 17-kpt YOLO-Pose.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for unified YOLO-Pose dataset")
    parser.add_argument("--animal-pose-json", type=Path, help="Path to Animal Pose COCO keypoints JSON")
    parser.add_argument("--animal-pose-imgs", type=Path, help="Path to Animal Pose images directory")
    parser.add_argument("--ap10k-json", type=Path, help="Path to AP-10K COCO annotations JSON")
    parser.add_argument("--ap10k-imgs", type=Path, help="Path to AP-10K images directory")
    parser.add_argument("--dog-pose-dir", type=Path, help="Path to Ultralytics dog-pose root directory")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio for COCO sets")
    args = parser.parse_args()

    total = 0
    if args.animal_pose_json and args.animal_pose_imgs:
        total += convert_coco_pose(
            args.animal_pose_json, args.animal_pose_imgs, args.out, prefix="animalpose", val_ratio=args.val_ratio
        )
    if args.ap10k_json and args.ap10k_imgs:
        total += convert_coco_pose(
            args.ap10k_json, args.ap10k_imgs, args.out, prefix="ap10k", val_ratio=args.val_ratio
        )
    if args.dog_pose_dir:
        total += convert_dog_pose_yolo(args.dog_pose_dir, args.out, prefix="dogpose")

    if total == 0:
        print("[WARN] No datasets were converted. Pass at least one dataset path.")
    else:
        write_dataset_yaml(args.out)
        print(f"Done! Total unified images: {total}")


if __name__ == "__main__":
    main()
