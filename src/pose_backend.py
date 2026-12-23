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

COCO_PET_CLASSES = {15: "cat", 16: "dog"}


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(area_a + area_b - inter, 1e-6)


@dataclass
class PoseDetection:
    bbox_xyxy: np.ndarray   # shape (4,) float32
    keypoints: np.ndarray   # shape (17, 3) float32 -> (x, y, conf)
    species: str            # 'cat', 'dog', or 'pet'
    det_conf: float
    img_shape: tuple[int, int] = (0, 0)  # (height, width)


class AnimalPoseEstimator:
    """Wrapper around either rtmlib (pretrained AP-10K) or custom YOLO-Pose."""

    def __init__(
        self,
        backend: str = "rtmlib",
        pose_model: Path | str | None = None,
        device: str = "cpu",
        rtmlib_mode: str = "balanced",
        detect_species: bool = True,
    ) -> None:
        self.backend = backend.lower()
        self.device = device
        self.species_detector = None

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
            if detect_species:
                from ultralytics import YOLO

                self.species_detector = YOLO("yolo11n.pt")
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

        # Optional YOLO cat/dog detection to label each skeleton and filter out background junk
        species_boxes: list[tuple[np.ndarray, str]] = []
        if self.species_detector is not None:
            sp_res = self.species_detector.predict(
                img_bgr, classes=list(COCO_PET_CLASSES.keys()), conf=0.25, verbose=False
            )
            if sp_res and sp_res[0].boxes is not None and len(sp_res[0].boxes) > 0:
                for b in sp_res[0].boxes:
                    xyxy = b.xyxy[0].cpu().numpy().astype(np.float32)
                    cls_name = COCO_PET_CLASSES.get(int(b.cls[0].item()), "pet")
                    species_boxes.append((xyxy, cls_name))

        img_h, img_w = img_bgr.shape[:2]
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
                bbox = np.asarray([0.0, 0.0, float(img_w), float(img_h)], dtype=np.float32)

            species = "pet"
            if self.species_detector is not None:
                best_iou = 0.15
                matched = False
                for sp_box, sp_name in species_boxes:
                    iou = _box_iou(bbox, sp_box)
                    if iou > best_iou:
                        best_iou = iou
                        species = sp_name
                        matched = True
                # Drop non-cat/dog background false positives (e.g. car wheels, furniture)
                if not matched:
                    continue

            detections.append(
                PoseDetection(
                    bbox_xyxy=bbox,
                    keypoints=kpts,
                    species=species,
                    det_conf=float(np.mean(ksc)),
                    img_shape=(img_h, img_w),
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
                    img_shape=(img_bgr.shape[0], img_bgr.shape[1]),
                )
            )
        return detections
