# Pet Posture AI (Option A: Pose AI + Geometric Feature Classifier)

Detects **cats and dogs** in single images and classifies their posture/behavior into:
`sitting`, `standing`, `lying`, `walking`, `scratching`, and `unknown`.

Designed so upgrading to **video** later only requires passing tracked keypoint windows into `extract_window_features()` in `src/features.py`.

---

## Project Structure

```text
pet-posture-ai/
├── requirements.txt
├── src/
│   ├── schema.py            # Unified 17-keypoint (AP-10K) skeleton & dataset mappings
│   ├── convert_datasets.py  # Merges Animal Pose + dog-pose + AP-10K -> YOLO-Pose
│   ├── features.py          # Scale- & facing-invariant geometric features (+ video window hook)
│   ├── train_classifier.py  # Trains XGBoost / HistGradientBoosting posture classifier
│   └── predict.py           # End-to-end image inference + `unknown` gating + drawing
└── tests/
    └── test_features.py     # Quick self-test for feature extraction & classifier
```

---

## Step-by-Step Workflow

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Unify Your Pose Datasets (Cat + Dog, 17 Keypoints)
Combine your local **Animal Pose**, **dog-pose**, and (optionally) **AP-10K** into one YOLO-Pose dataset:
```bash
python -m src.convert_datasets \
  --out data/unified_pose \
  --animal-pose-json "PATH/TO/Animal Pose Dataset/keypoints.json" \
  --animal-pose-imgs "PATH/TO/Animal Pose Dataset/images" \
  --dog-pose-dir "PATH/TO/dog-pose" \
  --ap10k-json "PATH/TO/ap10k/annotations/ap10k-train-split1.json" \
  --ap10k-imgs "PATH/TO/ap10k/data"
```

### 3. Train the Unified Cat+Dog Pose Model (YOLO11-Pose)
```bash
yolo pose train model=yolo11s-pose.pt data=data/unified_pose/dataset.yaml epochs=100 imgsz=640
```
*(Or start faster with `yolo11n-pose.pt` if training on a smaller GPU.)*

### 4. Prepare Posture-Labeled Images & Train the Classifier
Put ~100–300+ images per class into folders:
```text
data/posture_images/
├── sitting/
├── standing/
├── lying/
├── walking/
└── scratching/
```
Then train the Stage-2 posture classifier:
```bash
python -m src.train_classifier \
  --pose-model runs/pose/train/weights/best.pt \
  --data-dir data/posture_images \
  --out-model models/posture_clf.joblib
```

### 5. Run Inference on New Images
```bash
python -m src.predict \
  --pose-model runs/pose/train/weights/best.pt \
  --clf-model models/posture_clf.joblib \
  --source test_images/ \
  --out-dir outputs/
```
Predictions with low keypoint visibility (`< 5` visible joints) or low confidence (`< 0.55`) automatically return `unknown`.

---

## Future Video Upgrade
When you move to video:
1. Run `pose_model.track(source="video.mp4", tracker="bytetrack.yaml")` to keep consistent pet IDs across frames.
2. Buffer the last 15–30 frames of `(17, 3)` keypoints per pet ID.
3. Call `extract_window_features(kpt_window)` in `src/features.py` (which adds temporal std + keypoint velocities) and retrain the same classifier on short labeled clips.
