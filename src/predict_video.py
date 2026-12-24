"""Video posture inference: Multi-pet tracking + temporal smoothing + motion cues.

Works with your existing `models/posture_clf.joblib` (100% Apache-2.0 / MIT / BSD stack).
Saves an annotated .mp4 video and a timestamped CSV timeline to `outputs/`.

Example usage:
    python -m src.predict_video --clf-model models/posture_clf.joblib --source "C:/path/to/pet.mp4"
    python -m src.predict_video --clf-model models/posture_clf.joblib --source "C:/path/to/pet.mp4" --sample-fps 4
"""

from __future__ import annotations

import argparse
import csv
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import joblib
import numpy as np

from .features import extract_image_features, is_cropped_closeup
from .pose_backend import AnimalPoseEstimator, PoseDetection, _box_iou
from .predict import draw_prediction
from .schema import KPT_IDX, UNKNOWN_LABEL
from .visual_features import DINOv2Extractor

ALL_PAWS = (
    KPT_IDX["left_front_paw"],
    KPT_IDX["right_front_paw"],
    KPT_IDX["left_back_paw"],
    KPT_IDX["right_back_paw"],
)
HIND_PAWS = (KPT_IDX["left_back_paw"], KPT_IDX["right_back_paw"])
HEAD_KPTS = (KPT_IDX["nose"], KPT_IDX["left_eye"], KPT_IDX["right_eye"], KPT_IDX["neck"])


@dataclass
class PetTrack:
    track_id: int
    species: str
    bbox_xyxy: np.ndarray
    keypoints: np.ndarray
    prob_history: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=5))
    center_history: deque[tuple[float, np.ndarray, float]] = field(default_factory=lambda: deque(maxlen=5))
    hind_paw_history: deque[tuple[float, np.ndarray | None, float]] = field(default_factory=lambda: deque(maxlen=5))
    paw_rel_history: deque[tuple[float, np.ndarray, float]] = field(default_factory=lambda: deque(maxlen=5))
    appearance_bank: deque[tuple[np.ndarray, np.ndarray]] = field(default_factory=lambda: deque(maxlen=6))
    species_votes: dict[str, float] = field(default_factory=lambda: {"cat": 0.0, "dog": 0.0})
    last_seen_sec: float = 0.0
    last_label: str = UNKNOWN_LABEL
    last_prob: float = 0.0
    missed_steps: int = 0


def _vote_species(track: PetTrack, det_species: str, det_conf: float) -> None:
    """Smooth cat vs dog species over time using confidence-weighted majority voting."""
    if det_species in track.species_votes:
        track.species_votes[det_species] += max(det_conf, 0.25)
        track.species = max(track.species_votes, key=track.species_votes.get)


def _extract_color_hist(img_bgr: np.ndarray, bbox_xyxy: np.ndarray) -> np.ndarray:
    """Extract an L2-normalized HSV fur-color signature from the inner 60% of the pet bbox."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    # Focus on inner 60% so background walls/floor/flower pots don't dominate
    cx1 = max(int(x1 + bw * 0.20), 0)
    cy1 = max(int(y1 + bh * 0.20), 0)
    cx2 = min(int(x2 - bw * 0.20), w)
    cy2 = min(int(y2 - bh * 0.20), h)
    crop = img_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = img_bgr[max(int(y1), 0) : min(int(y2), h), max(int(x1), 0) : min(int(x2), w)]
    if crop.size == 0:
        return np.zeros(48, dtype=np.float32)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
    vec = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-6 else vec


def _update_appearance(
    track: PetTrack,
    raw_emb: np.ndarray | None,
    color_hist: np.ndarray | None,
) -> None:
    """Store up to 6 diverse (DINOv2, fur-color) signatures per pet for multi-view Re-ID."""
    if raw_emb is None or color_hist is None:
        return
    if not track.appearance_bank or float(np.dot(raw_emb, track.appearance_bank[-1][0])) < 0.94:
        track.appearance_bank.append((raw_emb.copy(), color_hist.copy()))


def _max_appearance_sim(
    raw_emb: np.ndarray,
    color_hist: np.ndarray,
    bank: deque[tuple[np.ndarray, np.ndarray]],
) -> float:
    if not bank:
        return -1.0
    best = -1.0
    for e_dino, e_col in bank:
        dino_s = float(np.dot(raw_emb, e_dino))
        col_s = float(np.dot(color_hist, e_col))
        # Blend 60% semantic DINOv2 + 40% angle-invariant fur color
        sim = 0.60 * dino_s + 0.40 * col_s
        if sim > best:
            best = sim
    return best


def _relative_paw_positions(kpts: np.ndarray, center: np.ndarray, scale: float, conf_thr: float) -> np.ndarray:
    """Return (4, 3) array of paw positions relative to body center (camera-pan invariant)."""
    out = np.zeros((4, 3), dtype=np.float32)
    s = max(scale, 1.0)
    for idx, k_i in enumerate(ALL_PAWS):
        if kpts[k_i, 2] >= conf_thr:
            out[idx, 0] = (kpts[k_i, 0] - center[0]) / s
            out[idx, 1] = (kpts[k_i, 1] - center[1]) / s
            out[idx, 2] = 1.0
    return out


def _bbox_center(bbox: np.ndarray) -> np.ndarray:
    return np.asarray([0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])], dtype=np.float32)


def _predict_probs(
    det: PoseDetection,
    img_bgr: np.ndarray,
    bundle: dict,
    visual_extractor: DINOv2Extractor | None,
) -> tuple[np.ndarray | None, float, np.ndarray | None]:
    """Return (raw class probability vector or None, torso scale, unit DINOv2 embedding or None)."""
    conf_thr = float(bundle.get("conf_thr", 0.25))
    min_vis = int(bundle.get("min_visible_kpts", 5))

    raw_vis_emb = (
        visual_extractor.extract(img_bgr, det.bbox_xyxy, flip=False)
        if visual_extractor is not None
        else None
    )

    if is_cropped_closeup(det.keypoints, det.img_shape, conf_thr=max(conf_thr, 0.30)):
        return None, 1.0, raw_vis_emb

    feat, meta = extract_image_features(det.keypoints, bbox_xyxy=det.bbox_xyxy, conf_thr=conf_thr)
    if meta["visible_count"] < min_vis:
        return None, meta["scale"], raw_vis_emb

    if bundle.get("use_visual", False):
        if raw_vis_emb is None:
            raise ValueError("Hybrid model requires DINOv2Extractor.")
        vis_scale = float(bundle.get("visual_scale", 1.0))
        feat = np.concatenate([feat, raw_vis_emb * vis_scale], axis=0)

    probs = bundle["classifier"].predict_proba(feat[None, :])[0].astype(np.float32)
    return probs, meta["scale"], raw_vis_emb


def _apply_motion_assist(
    track: PetTrack,
    avg_probs: np.ndarray,
    class_names: list[str],
    kpts: np.ndarray,
    conf_thr: float,
) -> np.ndarray:
    """Use multi-frame body speed and hind-paw motion to sharpen `walking` and `scratching`."""
    probs = avg_probs.copy()
    name_to_idx = {name.lower(): i for i, name in enumerate(class_names)}

    # 1. Upright posture (standing/walking) + body OR paw motion -> promote `walking`
    #    (Never triggers on lying/sitting pets, even if the camera pans!)
    if len(track.center_history) >= 2 and "walking" in name_to_idx:
        t0, c0, s0 = track.center_history[0]
        t1, c1, s1 = track.center_history[-1]
        dt = max(t1 - t0, 1e-3)
        avg_scale = max(0.5 * (s0 + s1), 1.0)
        body_speed = float(np.linalg.norm(c1 - c0)) / (avg_scale * dt)  # torso-lengths/sec

        # Relative paw motion (catches walking even when the camera tracks/follows the pet)
        paw_speed = 0.0
        if len(track.paw_rel_history) >= 2:
            tp0, pr0, _ = track.paw_rel_history[-2]
            tp1, pr1, _ = track.paw_rel_history[-1]
            pdt = max(tp1 - tp0, 1e-3)
            both_vis = (pr0[:, 2] > 0.5) & (pr1[:, 2] > 0.5)
            if np.any(both_vis):
                diffs = np.linalg.norm(pr1[both_vis, :2] - pr0[both_vis, :2], axis=1)
                paw_speed = float(np.mean(diffs)) / pdt

        walk_i = name_to_idx["walking"]
        stand_i = name_to_idx.get("standing")
        upright_prob = probs[walk_i] + (probs[stand_i] if stand_i is not None else 0.0)
        top_i = int(np.argmax(probs))
        is_upright_pose = (top_i == walk_i) or (stand_i is not None and top_i == stand_i) or (upright_prob >= 0.40)

        is_moving = (body_speed > 0.20) or (paw_speed > 0.30)
        is_still = (body_speed < 0.06) and (paw_speed < 0.12)

        if is_upright_pose and is_moving:
            # Clearly upright AND moving -> strongly promote walking over standing
            boost = min(0.45, max(body_speed - 0.15, paw_speed - 0.20) * 0.8 + 0.15)
            probs[walk_i] += boost
            if stand_i is not None:
                probs[stand_i] = max(0.0, probs[stand_i] - boost * 0.75)
        elif is_upright_pose and is_still and stand_i is not None:
            # Stationary upright pet -> shift false walking probability back to standing
            shift = probs[walk_i] * 0.45
            probs[walk_i] -= shift
            probs[stand_i] += shift

    # 2. Rapid hind-paw motion near head/neck -> boost `scratching`
    if len(track.hind_paw_history) >= 2 and "scratching" in name_to_idx:
        head_pts = [kpts[i, :2] for i in HEAD_KPTS if kpts[i, 2] >= conf_thr]
        valid_hist = [(t, p, s) for (t, p, s) in track.hind_paw_history if p is not None]
        if head_pts and len(valid_hist) >= 2:
            t_prev, p_prev, s_prev = valid_hist[-2]
            t_curr, p_curr, s_curr = valid_hist[-1]
            dt = max(t_curr - t_prev, 1e-3)
            scale = max(0.5 * (s_prev + s_curr), 1.0)
            paw_speed = float(np.linalg.norm(p_curr - p_prev)) / (scale * dt)
            min_head_dist = min(float(np.linalg.norm(p_curr - h)) / scale for h in head_pts)
            if min_head_dist < 0.80 and paw_speed > 0.35:
                probs[name_to_idx["scratching"]] += 0.35

    total = float(np.sum(probs))
    return probs / total if total > 1e-6 else avg_probs


def _highest_hind_paw(kpts: np.ndarray, conf_thr: float) -> np.ndarray | None:
    """Return the hind paw closest to the top of the frame (lowest y), used for scratching motion."""
    cands = [kpts[i, :2] for i in HIND_PAWS if kpts[i, 2] >= conf_thr]
    if not cands:
        return None
    return min(cands, key=lambda p: float(p[1]))


def update_tracks(
    tracks: list[PetTrack],
    lost_tracks: list[PetTrack],
    detections: list[PoseDetection],
    next_id: int,
    img_bgr: np.ndarray,
    timestamp_sec: float,
    bundle: dict,
    visual_extractor: DINOv2Extractor | None,
    smooth_window: int = 5,
    iou_thr: float = 0.25,
    reid_thr: float = 0.42,
    reid_max_age_sec: float = 60.0,
) -> tuple[list[PetTrack], list[PetTrack], int]:
    """Match detections by IoU first, then re-identify returning pets via DINOv2 appearance."""
    class_names: list[str] = bundle["class_names"]
    conf_thr = float(bundle.get("conf_thr", 0.25))
    prob_thr = float(bundle.get("unknown_prob_thr", 0.45))

    # Drop very old lost tracks
    lost_tracks = [lt for lt in lost_tracks if (timestamp_sec - lt.last_seen_sec) <= reid_max_age_sec]

    matched_track_idxs: set[int] = set()
    matched_det_idxs: set[int] = set()
    orig_track_count = len(tracks)

    # 1. Greedy IoU matching against currently active tracks
    pairs: list[tuple[float, int, int]] = []
    for ti, tr in enumerate(tracks):
        for di, det in enumerate(detections):
            iou = _box_iou(tr.bbox_xyxy, det.bbox_xyxy)
            if iou >= iou_thr:
                pairs.append((iou, ti, di))
    pairs.sort(key=lambda x: -x[0])

    for _, ti, di in pairs:
        if ti in matched_track_idxs or di in matched_det_idxs:
            continue
        matched_track_idxs.add(ti)
        matched_det_idxs.add(di)
        tr = tracks[ti]
        det = detections[di]
        tr.bbox_xyxy = det.bbox_xyxy
        tr.keypoints = det.keypoints
        _vote_species(tr, det.species, det.species_conf)
        tr.missed_steps = 0
        tr.last_seen_sec = timestamp_sec

        probs, scale, raw_emb = _predict_probs(det, img_bgr, bundle, visual_extractor)
        color_hist = _extract_color_hist(img_bgr, det.bbox_xyxy)
        # Only save clean (non-occluded) views into the appearance bank
        if probs is not None:
            _update_appearance(tr, raw_emb, color_hist)
        center = _bbox_center(det.bbox_xyxy)
        tr.center_history.append((timestamp_sec, center, scale))
        tr.paw_rel_history.append((timestamp_sec, _relative_paw_positions(det.keypoints, center, scale, conf_thr), scale))
        tr.hind_paw_history.append((timestamp_sec, _highest_hind_paw(det.keypoints, conf_thr), scale))

        if probs is None:
            tr.last_label, tr.last_prob = UNKNOWN_LABEL, 0.0
        else:
            tr.prob_history.append(probs)
            avg_probs = np.mean(np.stack(list(tr.prob_history), axis=0), axis=0)
            adj_probs = _apply_motion_assist(tr, avg_probs, class_names, det.keypoints, conf_thr)
            best_i = int(np.argmax(adj_probs))
            best_p = float(adj_probs[best_i])
            tr.last_label = class_names[best_i] if best_p >= prob_thr else UNKNOWN_LABEL
            tr.last_prob = best_p

    # 2. For unmatched detections: try Re-ID against both unmatched active tracks (fast jump)
    #    and lost_tracks (pet walked off-screen and came back)
    revived_or_new: list[PetTrack] = []
    for di, det in enumerate(detections):
        if di in matched_det_idxs:
            continue
        probs, scale, raw_emb = _predict_probs(det, img_bgr, bundle, visual_extractor)
        color_hist = _extract_color_hist(img_bgr, det.bbox_xyxy)
        center = _bbox_center(det.bbox_xyxy)

        best_source = ""   # "active" or "lost"
        best_idx = -1
        best_sim = -1.0
        if raw_emb is not None:
            for ti in range(orig_track_count):
                if ti in matched_track_idxs:
                    continue
                at = tracks[ti]
                if not at.appearance_bank:
                    continue
                sim = _max_appearance_sim(raw_emb, color_hist, at.appearance_bank)
                if det.species in ("cat", "dog") and at.species in ("cat", "dog") and det.species != at.species:
                    sim -= 0.10
                if sim > best_sim:
                    best_sim = sim
                    best_source = "active"
                    best_idx = ti

            for li, lt in enumerate(lost_tracks):
                if not lt.appearance_bank:
                    continue
                sim = _max_appearance_sim(raw_emb, color_hist, lt.appearance_bank)
                if det.species in ("cat", "dog") and lt.species in ("cat", "dog") and det.species != lt.species:
                    sim -= 0.10
                if sim > best_sim:
                    best_sim = sim
                    best_source = "lost"
                    best_idx = li

        if best_sim >= reid_thr and best_source == "active":
            matched_track_idxs.add(best_idx)
            tr = tracks[best_idx]
            tr.bbox_xyxy = det.bbox_xyxy
            tr.keypoints = det.keypoints
            _vote_species(tr, det.species, det.species_conf)
            tr.missed_steps = 0
            tr.last_seen_sec = timestamp_sec
            tr.prob_history.clear()
            tr.center_history.clear()
            tr.hind_paw_history.clear()
            tr.paw_rel_history.clear()
            print(f"  [RE-ID] t={timestamp_sec:.1f}s matched active {tr.species} #{tr.track_id} (sim={best_sim:.2f})")
        elif best_sim >= reid_thr and best_source == "lost":
            tr = lost_tracks.pop(best_idx)
            tr.bbox_xyxy = det.bbox_xyxy
            tr.keypoints = det.keypoints
            _vote_species(tr, det.species, det.species_conf)
            tr.missed_steps = 0
            tr.last_seen_sec = timestamp_sec
            tr.prob_history.clear()
            tr.center_history.clear()
            tr.hind_paw_history.clear()
            tr.paw_rel_history.clear()
            revived_or_new.append(tr)
            print(f"  [RE-ID] t={timestamp_sec:.1f}s revived {tr.species} #{tr.track_id} (sim={best_sim:.2f})")
        else:
            tr = PetTrack(
                track_id=next_id,
                species=det.species,
                bbox_xyxy=det.bbox_xyxy,
                keypoints=det.keypoints,
                prob_history=deque(maxlen=smooth_window),
                center_history=deque(maxlen=smooth_window),
                hind_paw_history=deque(maxlen=smooth_window),
                paw_rel_history=deque(maxlen=smooth_window),
                last_seen_sec=timestamp_sec,
            )
            _vote_species(tr, det.species, det.species_conf)
            if best_sim >= 0:
                print(
                    f"  [RE-ID] t={timestamp_sec:.1f}s new {tr.species} #{tr.track_id} "
                    f"(best_sim={best_sim:.2f} < thr={reid_thr:.2f})"
                )
            next_id += 1
            revived_or_new.append(tr)

        if probs is not None:
            _update_appearance(tr, raw_emb, color_hist)
        tr.center_history.append((timestamp_sec, center, scale))
        tr.paw_rel_history.append((timestamp_sec, _relative_paw_positions(det.keypoints, center, scale, conf_thr), scale))
        tr.hind_paw_history.append((timestamp_sec, _highest_hind_paw(det.keypoints, conf_thr), scale))
        if probs is not None:
            tr.prob_history.append(probs)
            best_i = int(np.argmax(probs))
            best_p = float(probs[best_i])
            tr.last_label = class_names[best_i] if best_p >= prob_thr else UNKNOWN_LABEL
            tr.last_prob = best_p
        else:
            tr.last_label, tr.last_prob = UNKNOWN_LABEL, 0.0

    # 3. Move disappeared tracks to lost_tracks (for Re-ID) instead of forgetting them
    active_tracks: list[PetTrack] = []
    for ti in range(orig_track_count):
        tr = tracks[ti]
        if ti not in matched_track_idxs:
            tr.missed_steps += 1
        if tr.missed_steps <= 2:
            active_tracks.append(tr)
        else:
            lost_tracks.append(tr)

    active_tracks.extend(revived_or_new)
    return active_tracks, lost_tracks, next_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cat/dog posture detection on a video file.")
    parser.add_argument("--clf-model", type=Path, default=Path("models/posture_clf.joblib"))
    parser.add_argument("--source", type=str, required=True, help="Path to .mp4/.mov/.avi video (or '0' for webcam)")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--sample-fps", type=float, default=3.0, help="AI inference rate (frames/sec; 3 is CPU-friendly)")
    parser.add_argument("--smooth-window", type=int, default=5, help="Rolling window of sampled frames for smoothing")
    parser.add_argument("--reid-thr", type=float, default=0.42, help="Blended DINOv2+color similarity threshold to revive a lost pet")
    parser.add_argument("--rtmlib-mode", choices=["lightweight", "balanced", "performance"], default="balanced")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--show", action="store_true", help="Display live preview window while processing (q to quit)")
    args = parser.parse_args()

    bundle = joblib.load(args.clf_model)
    conf_thr = float(bundle.get("conf_thr", 0.25))

    print(f"[INFO] Loading pose + species + posture models on {args.device}...")
    estimator = AnimalPoseEstimator(
        backend=bundle.get("pose_backend", "rtmlib"),
        device=args.device,
        rtmlib_mode=args.rtmlib_mode,
        detect_species=True,
    )
    visual_extractor = (
        DINOv2Extractor(model_id=bundle.get("visual_model_id", "facebook/dinov2-small"), device=args.device)
        if bundle.get("use_visual", False)
        else None
    )

    is_webcam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_webcam else args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0
    step = max(1, int(round(video_fps / max(args.sample_fps, 0.5))))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = "webcam" if is_webcam else Path(args.source).stem
    out_video_path = args.out_dir / f"{stem}_annotated.mp4"
    out_csv_path = args.out_dir / f"{stem}_timeline.csv"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, video_fps, (width, height))

    print(
        f"[INFO] Video: {width}x{height} @ {video_fps:.1f} fps "
        f"(running AI every {step} frames ≈ {video_fps / step:.1f} fps)"
    )

    tracks: list[PetTrack] = []
    lost_tracks: list[PetTrack] = []
    next_id = 1
    frame_idx = 0

    with out_csv_path.open("w", newline="", encoding="utf-8") as csv_f:
        csv_writer = csv.writer(csv_f)
        csv_writer.writerow(["timestamp_sec", "frame", "track_id", "species", "posture", "confidence"])

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp_sec = frame_idx / video_fps
            if frame_idx % step == 0:
                detections = estimator.predict(frame)
                tracks, lost_tracks, next_id = update_tracks(
                    tracks,
                    lost_tracks,
                    detections,
                    next_id,
                    frame,
                    timestamp_sec,
                    bundle,
                    visual_extractor,
                    smooth_window=args.smooth_window,
                    reid_thr=args.reid_thr,
                )
                visible_tracks = [tr for tr in tracks if tr.missed_steps == 0]
                for tr in visible_tracks:
                    csv_writer.writerow(
                        [f"{timestamp_sec:.2f}", frame_idx, tr.track_id, tr.species, tr.last_label, f"{tr.last_prob:.3f}"]
                    )
                if total_frames > 0 and (frame_idx // step) % 5 == 0:
                    pct = 100.0 * frame_idx / total_frames
                    summary = ", ".join(f"{t.species}#{t.track_id}:{t.last_label}({t.last_prob:.2f})" for t in visible_tracks)
                    print(f"  [{pct:5.1f}%] t={timestamp_sec:5.1f}s | {summary or 'no pet'}")

            # Draw only currently visible tracks (avoids frozen ghost boxes after a pet leaves)
            annotated = frame.copy()
            for tr in tracks:
                if tr.missed_steps > 0:
                    continue
                label_text = f"{tr.species} #{tr.track_id}: {tr.last_label} ({tr.last_prob:.2f})"
                draw_prediction(
                    annotated,
                    tr.bbox_xyxy,
                    tr.keypoints,
                    label_text,
                    is_unknown=(tr.last_label == UNKNOWN_LABEL),
                    conf_thr=conf_thr,
                )

            writer.write(annotated)
            if args.show:
                cv2.imshow("Pet Posture Video AI (press q to quit)", annotated)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            frame_idx += 1

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    print(f"\n[OK] Annotated video saved to: {out_video_path.resolve()}")
    print(f"[OK] Behavior timeline CSV saved to: {out_csv_path.resolve()}")


if __name__ == "__main__":
    main()
