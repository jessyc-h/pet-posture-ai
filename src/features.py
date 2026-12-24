"""Scale- and facing-invariant geometric feature extraction from 17 quadruped keypoints.

Designed for single-image posture classification (sitting, standing, lying, walking,
scratching, unknown) with a clean extension hook (`extract_window_features`) for
future video sequences.
"""

from __future__ import annotations

import math
import numpy as np

from .schema import FLIP_IDX, KPT_IDX, NUM_KEYPOINTS

EPS = 1e-6

LOWER_BODY_KPTS = [
    KPT_IDX["left_front_paw"],
    KPT_IDX["right_front_paw"],
    KPT_IDX["left_hip"],
    KPT_IDX["right_hip"],
    KPT_IDX["left_knee"],
    KPT_IDX["right_knee"],
    KPT_IDX["left_back_paw"],
    KPT_IDX["right_back_paw"],
]


def is_cropped_closeup(
    kpts: np.ndarray,
    img_shape: tuple[int, int],
    conf_thr: float = 0.30,
) -> bool:
    """Return True if fewer than 2 lower-body/leg joints are genuinely inside the frame."""
    img_h = img_shape[0]
    if img_h <= 0:
        return False
    bottom_border = img_h * 0.95
    in_frame_lower = sum(
        1 for idx in LOWER_BODY_KPTS if kpts[idx, 2] >= conf_thr and kpts[idx, 1] < bottom_border
    )
    return in_frame_lower < 2


def flip_keypoints_horizontal(
    kpts: np.ndarray,
    bbox_xyxy: np.ndarray,
    img_w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror (17, 3) keypoints and bbox horizontally and swap left/right joint indices."""
    flipped = kpts.copy()
    flipped[:, 0] = float(img_w) - flipped[:, 0]
    flipped = flipped[FLIP_IDX]

    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    flipped_bbox = np.asarray([float(img_w) - x2, y1, float(img_w) - x1, y2], dtype=np.float32)
    return flipped, flipped_bbox


def _valid(kpts: np.ndarray, idx: int, conf_thr: float) -> bool:
    return bool(kpts[idx, 2] >= conf_thr and (kpts[idx, 0] > 0 or kpts[idx, 1] > 0))


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:2] - b[:2]))


def _joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle at vertex b (in degrees, 0..180)."""
    ba = a[:2] - b[:2]
    bc = c[:2] - b[:2]
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + EPS
    cos_val = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return math.degrees(math.acos(cos_val))


def _midpoint(kpts: np.ndarray, idxs: list[int], conf_thr: float) -> np.ndarray | None:
    pts = [kpts[i, :2] for i in idxs if _valid(kpts, i, conf_thr)]
    if not pts:
        return None
    return np.mean(pts, axis=0)


def extract_image_features(
    kpts: np.ndarray,
    bbox_xyxy: np.ndarray | list[float] | None = None,
    conf_thr: float = 0.25,
) -> tuple[np.ndarray, dict[str, float]]:
    """Extract a fixed-length feature vector from one animal's (17, 3) keypoints.

    Args:
        kpts: Array of shape (17, 3) with columns (x, y, confidence) in pixel coords.
        bbox_xyxy: Optional [x1, y1, x2, y2] bounding box in pixel coords.
        conf_thr: Minimum keypoint confidence to consider a joint visible.

    Returns:
        features: 1D float32 numpy array (NaNs replaced with 0.0 for tree/MLP models,
                  paired with explicit visibility indicators).
        meta: Diagnostic dictionary (e.g., visible_ratio, scale) used for `unknown` gating.
    """
    kpts = np.asarray(kpts, dtype=np.float32)
    if kpts.shape != (NUM_KEYPOINTS, 3):
        raise ValueError(f"Expected keypoints shape ({NUM_KEYPOINTS}, 3), got {kpts.shape}")

    vis = (kpts[:, 2] >= conf_thr) & ((kpts[:, 0] > 0) | (kpts[:, 1] > 0))
    visible_ratio = float(np.mean(vis))

    # 1. Estimate body center & scale (torso length preferred, bbox diagonal fallback)
    front_anchor = _midpoint(
        kpts, [KPT_IDX["neck"], KPT_IDX["left_shoulder"], KPT_IDX["right_shoulder"]], conf_thr
    )
    rear_anchor = _midpoint(
        kpts, [KPT_IDX["tail_base"], KPT_IDX["left_hip"], KPT_IDX["right_hip"]], conf_thr
    )
    head_anchor = _midpoint(
        kpts, [KPT_IDX["nose"], KPT_IDX["left_eye"], KPT_IDX["right_eye"]], conf_thr
    )

    if front_anchor is not None and rear_anchor is not None:
        center = 0.5 * (front_anchor + rear_anchor)
        torso_len = float(np.linalg.norm(front_anchor - rear_anchor))
    elif np.any(vis):
        center = np.mean(kpts[vis, :2], axis=0)
        torso_len = 0.0
    else:
        center = np.zeros(2, dtype=np.float32)
        torso_len = 0.0

    if bbox_xyxy is not None:
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        bw = max(x2 - x1, 1.0)
        bh = max(y2 - y1, 1.0)
        bbox_diag = math.hypot(bw, bh)
        bbox_aspect = bw / bh
    else:
        if np.sum(vis) >= 2:
            xs, ys = kpts[vis, 0], kpts[vis, 1]
            bw = max(float(xs.max() - xs.min()), 1.0)
            bh = max(float(ys.max() - ys.min()), 1.0)
            bbox_diag = math.hypot(bw, bh)
            bbox_aspect = bw / bh
        else:
            bbox_diag = 1.0
            bbox_aspect = 1.0

    scale = torso_len if torso_len > 0.15 * bbox_diag else max(bbox_diag * 0.5, 1.0)

    # Canonical horizontal direction: flip X so the animal always "faces right"
    facing_sign = 1.0
    if front_anchor is not None and rear_anchor is not None:
        dx = float(front_anchor[0] - rear_anchor[0])
        if abs(dx) > 0.05 * scale:
            facing_sign = 1.0 if dx >= 0 else -1.0
    elif head_anchor is not None and rear_anchor is not None:
        dx = float(head_anchor[0] - rear_anchor[0])
        if abs(dx) > 0.05 * scale:
            facing_sign = 1.0 if dx >= 0 else -1.0

    # 2. Normalized keypoint coordinates (17 * 3 = 51 features: norm_x, norm_y, visible)
    norm_feats: list[float] = []
    for i in range(NUM_KEYPOINTS):
        if vis[i]:
            nx = facing_sign * float(kpts[i, 0] - center[0]) / scale
            ny = float(kpts[i, 1] - center[1]) / scale  # +y is downward in image coords
            norm_feats.extend([nx, ny, 1.0])
        else:
            norm_feats.extend([0.0, 0.0, 0.0])

    # 3. High-signal geometric posture features
    # Torso inclination angle (0 deg = horizontal lying/standing, ~45-80 deg = sitting upright)
    if front_anchor is not None and rear_anchor is not None:
        dx = abs(float(front_anchor[0] - rear_anchor[0]))
        dy = float(rear_anchor[1] - front_anchor[1])  # positive when hips are lower than shoulders
        torso_angle = math.degrees(math.atan2(dy, dx + EPS))
        hip_shoulder_dy = dy / scale
    else:
        torso_angle = 0.0
        hip_shoulder_dy = 0.0

    # Leg joint angles (bent knees/elbows help distinguish sitting & lying from standing)
    limb_triplets = [
        ("left_shoulder", "left_elbow", "left_front_paw"),
        ("right_shoulder", "right_elbow", "right_front_paw"),
        ("left_hip", "left_knee", "left_back_paw"),
        ("right_hip", "right_knee", "right_back_paw"),
    ]
    joint_angles: list[float] = []
    for a_name, b_name, c_name in limb_triplets:
        ia, ib, ic = KPT_IDX[a_name], KPT_IDX[b_name], KPT_IDX[c_name]
        if vis[ia] and vis[ib] and vis[ic]:
            joint_angles.append(_joint_angle_deg(kpts[ia], kpts[ib], kpts[ic]) / 180.0)
        else:
            joint_angles.append(-1.0)

    # Paw vertical heights relative to torso (low = standing/walking, tucked near body = lying)
    front_paws = [i for i in (KPT_IDX["left_front_paw"], KPT_IDX["right_front_paw"]) if vis[i]]
    back_paws = [i for i in (KPT_IDX["left_back_paw"], KPT_IDX["right_back_paw"]) if vis[i]]
    all_paws = front_paws + back_paws

    if all_paws and front_anchor is not None:
        lowest_paw_y = max(float(kpts[i, 1]) for i in all_paws)
        shoulder_height = (lowest_paw_y - float(front_anchor[1])) / scale
    else:
        shoulder_height = 0.0

    if all_paws and rear_anchor is not None:
        lowest_paw_y = max(float(kpts[i, 1]) for i in all_paws)
        hip_height = (lowest_paw_y - float(rear_anchor[1])) / scale
    else:
        hip_height = 0.0

    # Scratching cue: minimum distance from any paw (especially hind paw) to head/neck
    head_pts = [
        kpts[i, :2]
        for i in (KPT_IDX["nose"], KPT_IDX["left_eye"], KPT_IDX["right_eye"], KPT_IDX["neck"])
        if vis[i]
    ]
    min_paw_to_head = 2.0
    min_back_paw_to_head = 2.0
    if head_pts and all_paws:
        min_paw_to_head = min(
            float(np.linalg.norm(kpts[p, :2] - h)) / scale for p in all_paws for h in head_pts
        )
    if head_pts and back_paws:
        min_back_paw_to_head = min(
            float(np.linalg.norm(kpts[p, :2] - h)) / scale for p in back_paws for h in head_pts
        )

    # Walking / gait cues: horizontal spread & vertical lift difference between paired paws
    if len(front_paws) == 2:
        front_paw_dx = abs(float(kpts[front_paws[0], 0] - kpts[front_paws[1], 0])) / scale
        front_paw_dy = abs(float(kpts[front_paws[0], 1] - kpts[front_paws[1], 1])) / scale
    else:
        front_paw_dx, front_paw_dy = 0.0, 0.0

    if len(back_paws) == 2:
        back_paw_dx = abs(float(kpts[back_paws[0], 0] - kpts[back_paws[1], 0])) / scale
        back_paw_dy = abs(float(kpts[back_paws[0], 1] - kpts[back_paws[1], 1])) / scale
    else:
        back_paw_dx, back_paw_dy = 0.0, 0.0

    if front_paws and back_paws:
        front_mean_x = float(np.mean([kpts[i, 0] for i in front_paws]))
        back_mean_x = float(np.mean([kpts[i, 0] for i in back_paws]))
        stance_span_x = abs(front_mean_x - back_mean_x) / scale
        # Bipedal (2-leg standing) cue: positive when front paws are raised well above back paws
        front_mean_y = float(np.mean([kpts[i, 1] for i in front_paws]))
        back_mean_y = float(np.mean([kpts[i, 1] for i in back_paws]))
        front_vs_back_paw_dy = (back_mean_y - front_mean_y) / scale
    else:
        stance_span_x = 0.0
        front_vs_back_paw_dy = 0.0

    if front_paws and rear_anchor is not None:
        front_mean_y = float(np.mean([kpts[i, 1] for i in front_paws]))
        front_paw_above_hip = (float(rear_anchor[1]) - front_mean_y) / scale
    else:
        front_paw_above_hip = 0.0

    if front_anchor is not None and rear_anchor is not None:
        torso_verticality = abs(float(rear_anchor[1] - front_anchor[1])) / (torso_len + EPS)
    else:
        torso_verticality = 0.0

    geo_feats = [
        bbox_aspect,
        visible_ratio,
        torso_angle / 90.0,
        torso_verticality,
        hip_shoulder_dy,
        shoulder_height,
        hip_height,
        shoulder_height - hip_height,
        *joint_angles,
        min_paw_to_head,
        min_back_paw_to_head,
        front_paw_dx,
        front_paw_dy,
        back_paw_dx,
        back_paw_dy,
        stance_span_x,
        front_vs_back_paw_dy,
        front_paw_above_hip,
    ]

    feature_vec = np.asarray(norm_feats + geo_feats, dtype=np.float32)
    feature_vec = np.nan_to_num(feature_vec, nan=0.0, posinf=0.0, neginf=0.0)

    meta = {
        "visible_ratio": visible_ratio,
        "visible_count": float(np.sum(vis)),
        "scale": float(scale),
    }
    return feature_vec, meta


def extract_window_features(
    kpt_sequence: np.ndarray,
    bbox_sequence: np.ndarray | None = None,
    conf_thr: float = 0.25,
) -> np.ndarray:
    """Future video hook: aggregate a (T, 17, 3) tracked keypoint window into one vector.

    Combines mean, std, and mean absolute frame-to-frame velocity of single-frame
    features so the exact same XGBoost/MLP pipeline can classify video clips (making
    `walking` and `scratching` much stronger without changing the pose model).
    """
    seq_feats = []
    for t in range(len(kpt_sequence)):
        bbox = bbox_sequence[t] if bbox_sequence is not None else None
        feat, _ = extract_image_features(kpt_sequence[t], bbox_xyxy=bbox, conf_thr=conf_thr)
        seq_feats.append(feat)
    arr = np.stack(seq_feats, axis=0)  # (T, D)
    mean_f = np.mean(arr, axis=0)
    std_f = np.std(arr, axis=0)
    vel_f = np.mean(np.abs(np.diff(arr, axis=0)), axis=0) if len(arr) > 1 else np.zeros_like(mean_f)
    return np.concatenate([mean_f, std_f, vel_f], axis=0).astype(np.float32)
