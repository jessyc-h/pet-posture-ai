"""Unified pose estimation backend returning 17 AP-10K keypoints per detected cat/dog.

Default runtime stack is 100% Apache-2.0 / MIT / BSD (commercial-friendly, no AGPL):
  - Pose:    rtmlib `Animal` (AP-10K 17-keypoint ONNXRuntime)
  - Species: PekingU/rtdetr_r18vd (Apache-2.0 RT-DETR) to label 'cat' vs 'dog' and
             filter out non-pet background detections.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .schema import NUM_KEYPOINTS, SPECIES_CLASSES

PET_LABELS = {"cat", "dog"}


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


class RTDETRPetDetector:
    """Apache-2.0 cat/dog object detector using PekingU/rtdetr_r18vd."""

    def __init__(self, model_id: str = "PekingU/rtdetr_r18vd", device: str = "cpu") -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.torch = torch
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForObjectDetection.from_pretrained(model_id).to(device)
        self.model.eval()

    def detect_pets(self, img_bgr: np.ndarray, conf_thr: float = 0.35) -> list[tuple[np.ndarray, str, float]]:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)

        with self.torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = self.torch.tensor([[img_bgr.shape[0], img_bgr.shape[1]]], device=self.device)
        results = self.processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=conf_thr
        )[0]

        pets: list[tuple[np.ndarray, str, float]] = []
        id2label = self.model.config.id2label
        for score_t, label_t, box_t in zip(results["scores"], results["labels"], results["boxes"]):
            label = str(id2label[int(label_t.item())]).lower()
            if label in PET_LABELS:
                xyxy = box_t.detach().cpu().numpy().astype(np.float32)
                pets.append((xyxy, label, float(score_t.item())))
        return pets


@dataclass
class PoseDetection:
    bbox_xyxy: np.ndarray   # shape (4,) float32
    keypoints: np.ndarray   # shape (17, 3) float32 -> (x, y, conf)
    species: str            # 'cat', 'dog', or 'pet'
    det_conf: float
    img_shape: tuple[int, int] = (0, 0)  # (height, width)
    species_conf: float = 0.0


class AnimalPoseEstimator:
    """Wrapper around rtmlib (pretrained AP-10K, Apache-2.0) + RT-DETR species filter."""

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
        self.species_detector: RTDETRPetDetector | None = None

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
                self.species_detector = RTDETRPetDetector(device=device)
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

        species_boxes = (
            self.species_detector.detect_pets(img_bgr, conf_thr=0.35)
            if self.species_detector is not None
            else []
        )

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
            species_conf = 0.0
            if self.species_detector is not None:
                best_score = 0.0
                matched = False
                for sp_box, sp_name, sp_conf in species_boxes:
                    iou = _box_iou(bbox, sp_box)
                    if iou > 0.15 and (iou * sp_conf) > best_score:
                        best_score = iou * sp_conf
                        species = sp_name
                        species_conf = sp_conf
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
                    species_conf=species_conf,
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
