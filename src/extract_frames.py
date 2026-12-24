"""Extract frames from a video file or folder of videos for fast posture labeling.

Example usage:
    python -m src.extract_frames --source "C:/path/to/videos_or_clip.mp4" --fps 1.0
    python -m src.label_helper --source data/video_frames
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def extract_from_video(video_path: Path, out_dir: Path, target_fps: float) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[WARN] Could not open video: {video_path}")
        return 0

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / max(target_fps, 0.1))))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Keep output filenames clean ASCII so tools never choke on special characters
    safe_stem = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in video_path.stem)[:40]
    frame_idx = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            dst = out_dir / f"{safe_stem}_f{frame_idx:06d}.jpg"
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ok_enc:
                buf.tofile(str(dst))
                saved += 1
        frame_idx += 1

    cap.release()
    print(f"[OK] {video_path.name}: saved {saved} frames")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames from pet videos for labeling.")
    parser.add_argument("--source", type=Path, required=True, help="Video file or folder of videos")
    parser.add_argument("--out-dir", type=Path, default=Path("data/video_frames"))
    parser.add_argument("--fps", type=float, default=1.0, help="Frames per second to extract (default: 1.0)")
    args = parser.parse_args()

    videos = (
        [args.source]
        if args.source.is_file()
        else [p for p in sorted(args.source.rglob("*")) if p.suffix.lower() in VIDEO_EXTS]
    )
    if not videos:
        print(f"[WARN] No videos found at {args.source}")
        return

    total = sum(extract_from_video(v, args.out_dir, args.fps) for v in videos)
    print(f"\n[DONE] Extracted {total} total frames to {args.out_dir.resolve()}")
    print(f"Next step: python -m src.label_helper --source {args.out_dir}")


if __name__ == "__main__":
    main()
