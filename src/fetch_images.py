"""Download starter cat & dog posture photos into data/posture_images/<class>/ using icrawler.

Uses BingImageCrawler (more reliable than Google Images against rate limits/blocks).
After downloading, quickly skim each folder and delete any bad/cartoon/mislabeled photos
before running `python -m src.train_classifier --data-dir data/posture_images`.

Example usage:
    pip install icrawler
    python -m src.fetch_images --per-query 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

QUERIES: dict[str, list[str]] = {
    "sitting": [
        "cat sitting photo",
        "dog sitting photo",
    ],
    "standing": [
        "cat standing side view photo",
        "dog standing side view photo",
    ],
    "lying": [
        "cat lying down sleeping photo",
        "dog lying down floor photo",
    ],
    "walking": [
        "cat walking photo",
        "dog walking side view photo",
    ],
    "scratching": [
        "cat scratching ear with back paw photo",
        "dog scratching ear with hind leg photo",
    ],
}


def main() -> None:
    try:
        from icrawler.builtin import BingImageCrawler
    except ImportError as exc:
        raise ImportError("icrawler is not installed. Run: pip install icrawler") from exc

    parser = argparse.ArgumentParser(description="Fetch starter cat/dog posture images.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/posture_images"))
    parser.add_argument("--per-query", type=int, default=20, help="Images to fetch per search query")
    args = parser.parse_args()

    for posture, query_list in QUERIES.items():
        cls_dir = args.out_dir / posture
        cls_dir.mkdir(parents=True, exist_ok=True)
        for q in query_list:
            print(f"\n[FETCH] {posture} <- '{q}' (up to {args.per_query} images)")
            crawler = BingImageCrawler(
                downloader_threads=4,
                storage={"root_dir": str(cls_dir)},
            )
            crawler.crawl(keyword=q, max_num=args.per_query, file_idx_offset="auto")

    print(f"\n[OK] Done! Review the folders with: explorer {args.out_dir}")
    print("Delete any cartoons or wrong-posture photos, then run:")
    print(f"  python -m src.train_classifier --data-dir {args.out_dir}")


if __name__ == "__main__":
    main()
