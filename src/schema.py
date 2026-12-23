"""Unified 17-keypoint quadruped skeleton (AP-10K compatible) and posture classes."""

from __future__ import annotations

# 17-keypoint unified skeleton (matches AP-10K order 1:1)
KEYPOINT_NAMES: list[str] = [
    "left_eye",         # 0
    "right_eye",        # 1
    "nose",             # 2
    "neck",             # 3  (withers / neck base)
    "tail_base",        # 4  (root of tail)
    "left_shoulder",    # 5  (front-left upper joint)
    "left_elbow",       # 6  (front-left mid joint)
    "left_front_paw",   # 7
    "right_shoulder",   # 8  (front-right upper joint)
    "right_elbow",      # 9  (front-right mid joint)
    "right_front_paw",  # 10
    "left_hip",         # 11 (rear-left upper joint)
    "left_knee",        # 12 (rear-left mid joint)
    "left_back_paw",    # 13
    "right_hip",        # 14 (rear-right upper joint)
    "right_knee",       # 15 (rear-right mid joint)
    "right_back_paw",   # 16
]

NUM_KEYPOINTS = len(KEYPOINT_NAMES)
KPT_IDX = {name: i for i, name in enumerate(KEYPOINT_NAMES)}

# Symmetric left/right pairs for horizontal flip augmentation in YOLO-Pose
FLIP_IDX: list[int] = [
    1, 0, 2, 3, 4,
    8, 9, 10, 5, 6, 7,
    14, 15, 16, 11, 12, 13,
]

# Skeleton edges for visualization
SKELETON_EDGES: list[tuple[int, int]] = [
    (0, 2), (1, 2), (2, 3), (3, 4),
    (3, 5), (5, 6), (6, 7),
    (3, 8), (8, 9), (9, 10),
    (4, 11), (11, 12), (12, 13),
    (4, 14), (14, 15), (15, 16),
]

# Detection classes for the unified YOLO-Pose model
SPECIES_CLASSES: dict[int, str] = {
    0: "cat",
    1: "dog",
}

# Target posture/behavior classes (unknown is assigned via confidence / visibility gating)
POSTURE_CLASSES: list[str] = [
    "sitting",
    "standing",
    "lying",
    "walking",
    "scratching",
]
UNKNOWN_LABEL = "unknown"

# Mapping from Ultralytics dog-pose (24 keypoints, StanfordExtra order) -> 17 unified keypoints.
# Each entry is unified_idx: source_idx.
DOG_POSE_24_TO_17: dict[int, int] = {
    0: 20,   # left_eye
    1: 21,   # right_eye
    2: 16,   # nose
    3: 22,   # neck <- withers
    4: 12,   # tail_base <- tail_start
    5: 2,    # left_shoulder <- front_left_elbow (upper)
    6: 1,    # left_elbow <- front_left_knee (mid)
    7: 0,    # left_front_paw
    8: 8,    # right_shoulder <- front_right_elbow (upper)
    9: 7,    # right_elbow <- front_right_knee (mid)
    10: 6,   # right_front_paw
    11: 5,   # left_hip <- rear_left_elbow (upper)
    12: 4,   # left_knee <- rear_left_knee (mid)
    13: 3,   # left_back_paw
    14: 11,  # right_hip <- rear_right_elbow (upper)
    15: 10,  # right_knee <- rear_right_knee (mid)
    16: 9,   # right_back_paw
}

# Flexible name aliases so COCO JSON datasets (Animal Pose, AP-10K, etc.) map cleanly
# regardless of minor capitalization or naming variations.
COCO_KEYPOINT_ALIASES: dict[str, str] = {
    "l_eye": "left_eye",
    "left_eye": "left_eye",
    "r_eye": "right_eye",
    "right_eye": "right_eye",
    "nose": "nose",
    "neck": "neck",
    "withers": "neck",
    "throat": "neck",
    "tailbase": "tail_base",
    "tail_base": "tail_base",
    "root_of_tail": "tail_base",
    "tail_start": "tail_base",
    "l_f_elbow": "left_shoulder",
    "left_shoulder": "left_shoulder",
    "l_shoulder": "left_shoulder",
    "l_f_knee": "left_elbow",
    "left_elbow": "left_elbow",
    "l_elbow": "left_elbow",
    "l_f_paw": "left_front_paw",
    "left_front_paw": "left_front_paw",
    "l_front_paw": "left_front_paw",
    "r_f_elbow": "right_shoulder",
    "right_shoulder": "right_shoulder",
    "r_shoulder": "right_shoulder",
    "r_f_knee": "right_elbow",
    "right_elbow": "right_elbow",
    "r_elbow": "right_elbow",
    "r_f_paw": "right_front_paw",
    "right_front_paw": "right_front_paw",
    "r_front_paw": "right_front_paw",
    "l_b_elbow": "left_hip",
    "left_hip": "left_hip",
    "l_hip": "left_hip",
    "l_b_knee": "left_knee",
    "left_knee": "left_knee",
    "l_knee": "left_knee",
    "l_b_paw": "left_back_paw",
    "left_back_paw": "left_back_paw",
    "l_back_paw": "left_back_paw",
    "r_b_elbow": "right_hip",
    "right_hip": "right_hip",
    "r_hip": "right_hip",
    "r_b_knee": "right_knee",
    "right_knee": "right_knee",
    "r_knee": "right_knee",
    "r_b_paw": "right_back_paw",
    "right_back_paw": "right_back_paw",
    "r_back_paw": "right_back_paw",
}
