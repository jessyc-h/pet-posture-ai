"""Apache-2.0 visual feature extractor using facebook/dinov2-small (~85 MB).

Extracts a 384-dim L2-normalized embedding from a cropped cat/dog image to fuse
with our 17-keypoint geometric features in the Hybrid posture classifier.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def crop_with_padding(img_bgr: np.ndarray, bbox_xyxy: np.ndarray, pad: float = 0.10) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    px1 = max(int(x1 - bw * pad), 0)
    py1 = max(int(y1 - bh * pad), 0)
    px2 = min(int(x2 + bw * pad), w)
    py2 = min(int(y2 + bh * pad), h)
    crop = img_bgr[py1:py2, px1:px2]
    return crop if crop.size > 0 else img_bgr


class DINOv2Extractor:
    """Lightweight Apache-2.0 DINOv2 visual embedding extractor."""

    def __init__(self, model_id: str = "facebook/dinov2-small", device: str = "cpu") -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = device
        self.model_id = model_id
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device)
        self.model.eval()

    def extract(self, img_bgr: np.ndarray, bbox_xyxy: np.ndarray, flip: bool = False) -> np.ndarray:
        crop = crop_with_padding(img_bgr, bbox_xyxy, pad=0.10)
        if flip:
            crop = cv2.flip(crop, 1)
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(crop_rgb)

        inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
            # CLS token captures global posture & 3D body shape
            cls_emb = outputs.last_hidden_state[:, 0, :][0].detach().cpu().numpy().astype(np.float32)

        norm = float(np.linalg.norm(cls_emb))
        if norm > 1e-6:
            cls_emb = cls_emb / norm
        return cls_emb
