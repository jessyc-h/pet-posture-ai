"""Unified pose estimation backend returning 17 AP-10K keypoints per detected animal.

Supports:
  - 'rtmlib': Pretrained AP-10K animal pose via ONNXRuntime (fast on CPU, zero pose training).
  - 'yolo':   Custom-trained 17-keypoint YOLO-Pose (.pt) model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .schema import NUM_KEYPOINTS, SPECIES_CLASSES


@dataclass
class PoseDetection:
    bbox_xyxy: np.ndarray   # shape (4,) float32
    keypoints: np.ndarray   # shape (17, 3) float32 -> (x, y, conf)
    species: str            # 'cat', 'dog', or 'animal'
    det_conf: float


class AnimalPoseEstimator:
    """Wrapper around either rtmlib (pretrained AP-10K) or custom YOLO-Pose."""

    def __init__(
        self,
        backend: str = "rtmlib",
        pose_model: Path | str | None = None,
        device: str = "cpu",
        rtmlib_mode: str = "balanced",
    ) -> None:
        self.backend = backend.lower()
        self.device = device

        if self.backend == "rtmlib":
            try:
                from rtmlib import Animal
            except ImportError as exc:
                raise ImportError(
                    "rtmlib is not installed. Run: pip install rtmlib onnxruntime"
                ) from exc
            self.model = Animal(
                mode=rtmlib_mode,
                backend="onnxruntime",
                device=device,
            )
        elif self.backend == "yolo":
            if not pose_model:
                raise ValueError("--pose-model is required when --pose-backend=yolo")
            from ultralytics import YOLO

            self.model = YOLO(str(pose_model))
        else:
            raise ValueError(f"Unsupported pose backend: {backend}")

    def predict(self, img_bgr: np.ndarray) -> list[PoseDetection]:
        if self.backend == "rtmlib":
            return self._predict_rtmlib(img_bgr)
        return self._predict_yolo(img_bgr)

    def _predict_rtmlib(self, img_bgr: np.ndarray) -> list[PoseDetection]:
        keypoints, scores = self.model(img_bgr)
        if keypoints is None or len(keypoints) == 0:
            return []

        detections: list[PoseDetection] = []
        for i in range(len(keypoints)):
            kxy = np.asarray(keypoints[i], dtype=np.float32)
            ksc = np.asarray(scores[i], dtype=np.float32)
            if kxy.shape[0] != NUM_KEYPOINTS:
                continue
            kpts = np.concatenate([kxy, ksc[:, None]], axis=1)

            vis = ksc >= 0.2
            if np.any(vis):
                xs, ys = kxy[vis, 0], kxy[vis, 1]
                bbox = np.asarray([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
            else:
                bbox = np.asarray([0.0, 0.0, float(img_bgr.shape[1]), float(img_bgr.shape[0])], dtype=np.float32)

            detections.append(
                PoseDetection(
                    bbox_xyxy=bbox,
                    keypoints=kpts,
                    species="pet",
                    det_conf=float(np.mean(ksc)),
                )
            )
        return detections

    def _predict_yolo(self, img_bgr: np.ndarray) -> list[PoseDetection]:
        results = self.model.predict(img_bgr, verbose=False)
        if not results or results[0].keypoints is None or len(results[0].boxes) == 0:
            return []

        res = results[0]
        detections: list[PoseDetection] = []
        for i in range(len(res.boxes)):
            bbox = res.boxes.xyxy[i].cpu().numpy().astype(np.float32)
            cls_id = int(res.boxes.cls[i].item())
            det_conf = float(res.boxes.conf[i].item())
            kxy = res.keypoints.xy[i].cpu().numpy().astype(np.float32)
            ksc = res.keypoints.conf[i].cpu().numpy().astype(np.float32)
            kpts = np.concatenate([kxy, ksc[:, None]], axis=1)
            detections.append(
                PoseDetection(
                    bbox_xyxy=bbox,
                    keypoints=kpts,
                    species=SPECIES_CLASSES.get(cls_id, "pet"),
                    det_conf=det_conf,
                )
            )
        return detections
