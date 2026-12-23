"""Quick unit tests for Option A feature extraction (scale, flip, and video window)."""

from __future__ import annotations

import numpy as np

from src.features import extract_image_features, extract_window_features
from src.schema import KPT_IDX, NUM_KEYPOINTS


def _make_standing_pet(scale: float = 1.0, flip_x: bool = False) -> np.ndarray:
    """Synthetic side-view standing quadruped keypoints (17, 3)."""
    pts = {
        "nose": (220, 90),
        "left_eye": (210, 82),
        "right_eye": (212, 82),
        "neck": (180, 100),
        "tail_base": (80, 100),
        "left_shoulder": (175, 115),
        "left_elbow": (175, 160),
        "left_front_paw": (175, 200),
        "right_shoulder": (170, 115),
        "right_elbow": (170, 160),
        "right_front_paw": (170, 200),
        "left_hip": (90, 115),
        "left_knee": (88, 160),
        "left_back_paw": (85, 200),
        "right_hip": (95, 115),
        "right_knee": (93, 160),
        "right_back_paw": (90, 200),
    }
    kpts = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
    for name, (x, y) in pts.items():
        if flip_x:
            x = 300 - x
        kpts[KPT_IDX[name]] = [x * scale, y * scale, 0.95]
    return kpts


def test_scale_and_facing_invariance() -> None:
    f1, m1 = extract_image_features(_make_standing_pet(scale=1.0, flip_x=False))
    f2, m2 = extract_image_features(_make_standing_pet(scale=2.5, flip_x=False))
    f3, _ = extract_image_features(_make_standing_pet(scale=1.0, flip_x=True))

    assert m1["visible_count"] == NUM_KEYPOINTS
    assert m2["visible_count"] == NUM_KEYPOINTS
    assert np.allclose(f1, f2, atol=1e-4), "Features should be scale-invariant"
    assert np.allclose(f1, f3, atol=1e-4), "Features should be left/right facing-invariant"


def test_video_window_hook() -> None:
    seq = np.stack([_make_standing_pet(scale=1.0) for _ in range(15)], axis=0)
    win_feat = extract_window_features(seq)
    single_feat, _ = extract_image_features(seq[0])
    assert win_feat.shape == (single_feat.shape[0] * 3,)


if __name__ == "__main__":
    test_scale_and_facing_invariance()
    test_video_window_hook()
    print("All feature tests passed!")
