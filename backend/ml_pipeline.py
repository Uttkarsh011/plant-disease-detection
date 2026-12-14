"""Feature extraction, training, and inference for Plant Disease Detection."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_TRAIN_DIR = ROOT_DIR / "image_classification" / "dataset" / "train"
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

FIXED_SIZE = (256, 256)
HIST_BINS = 8
CLASSES = ["diseased", "healthy"]


def segment_leaf(bgr_image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Segment green (healthy) and brown/yellow (diseased) leaf regions."""
    resized = cv2.resize(bgr_image, FIXED_SIZE)
    rgb_img = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    hsv_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)

    lower_green = np.array([25, 0, 20], dtype=np.uint8)
    upper_green = np.array([100, 255, 255], dtype=np.uint8)
    healthy_mask = cv2.inRange(hsv_img, lower_green, upper_green)

    lower_brown = np.array([10, 0, 10], dtype=np.uint8)
    upper_brown = np.array([30, 255, 255], dtype=np.uint8)
    disease_mask = cv2.inRange(hsv_img, lower_brown, upper_brown)

    final_mask = cv2.bitwise_or(healthy_mask, disease_mask)
    segmented_rgb = cv2.bitwise_and(rgb_img, rgb_img, mask=final_mask)
    return segmented_rgb, healthy_mask, disease_mask, final_mask


def _fast_glcm_features(gray: np.ndarray, levels: int = 16) -> np.ndarray:
    """Compute fast rotation-averaged GLCM texture descriptors (pure NumPy)."""
    q = (gray.astype(np.uint16) * levels) >> 8
    q = np.clip(q, 0, levels - 1)

    pairs = [
        (q[:, :-1], q[:, 1:]),   # 0 deg
        (q[:-1, :], q[1:, :]),   # 90 deg
        (q[:-1, :-1], q[1:, 1:]),  # 45 deg
        (q[:-1, 1:], q[1:, :-1]),  # 135 deg
    ]

    i_idx, j_idx = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    diff = i_idx - j_idx
    abs_diff = np.abs(diff)
    sq_diff = diff * diff

    feats = []
    for a, b in pairs:
        flat = a.ravel() * levels + b.ravel()
        glcm = np.bincount(flat, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
        glcm = glcm + glcm.T
        total = glcm.sum()
        if total > 0:
            glcm /= total

        contrast = float(np.sum(glcm * sq_diff))
        dissimilarity = float(np.sum(glcm * abs_diff))
        homogeneity = float(np.sum(glcm / (1.0 + sq_diff)))
        energy = float(np.sum(glcm * glcm))

        mu_i = float(np.sum(i_idx * glcm))
        mu_j = float(np.sum(j_idx * glcm))
        std_i = float(np.sqrt(np.sum(((i_idx - mu_i) ** 2) * glcm)))
        std_j = float(np.sqrt(np.sum(((j_idx - mu_j) ** 2) * glcm)))
        if std_i > 1e-8 and std_j > 1e-8:
            corr = float(np.sum(((i_idx - mu_i) * (j_idx - mu_j)) * glcm) / (std_i * std_j))
        else:
            corr = 0.0

        feats.append([contrast, dissimilarity, homogeneity, energy, corr])

    return np.mean(feats, axis=0)


def extract_features(bgr_image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract color histogram, Hu moments, GLCM texture, and tissue ratios."""
    segmented_rgb, healthy_mask, disease_mask, final_mask = segment_leaf(bgr_image)

    # 1. Color histogram in HSV space (matches notebook descriptor)
    hsv_seg = cv2.cvtColor(segmented_rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist(
        [hsv_seg], [0, 1, 2], None, [HIST_BINS, HIST_BINS, HIST_BINS], [0, 256, 0, 256, 0, 256]
    )
    cv2.normalize(hist, hist)
    fv_histogram = hist.flatten()

    # 2. Hu Moments on grayscale segmented leaf
    gray = cv2.cvtColor(segmented_rgb, cv2.COLOR_RGB2GRAY)
    fv_hu = cv2.HuMoments(cv2.moments(gray)).flatten()

    # 3. Fast GLCM texture features
    fv_texture = _fast_glcm_features(gray)

    # 4. Healthy vs affected tissue ratio
    leaf_pixels = int(np.count_nonzero(final_mask))
    healthy_pixels = int(np.count_nonzero(healthy_mask))
    # Pixels in disease_mask that are not purely green
    affected_only = cv2.bitwise_and(disease_mask, cv2.bitwise_not(healthy_mask))
    affected_pixels = int(np.count_nonzero(affected_only))

    if leaf_pixels > 0:
        healthy_pct = round((healthy_pixels / leaf_pixels) * 100.0, 1)
        affected_pct = round((affected_pixels / leaf_pixels) * 100.0, 1)
    else:
        healthy_pct = 0.0
        affected_pct = 0.0

    fv_ratios = np.array([healthy_pct / 100.0, affected_pct / 100.0], dtype=np.float64)
    feature_vector = np.hstack([fv_histogram, fv_texture, fv_hu, fv_ratios])

    analysis = {
        "healthy_tissue_pct": healthy_pct,
        "affected_tissue_pct": affected_pct,
        "segmented_rgb": segmented_rgb,
    }
    return feature_vector, analysis


def train_and_save_model(dataset_dir: Path = DATASET_TRAIN_DIR, model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Train Random Forest classifier on dataset/train and persist to disk."""
    features: list[np.ndarray] = []
    labels: list[int] = []

    for label_idx, class_name in enumerate(CLASSES):
        class_dir = dataset_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Training folder not found: {class_dir}")

        image_paths = sorted(
            [p for p in class_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )
        for img_path in image_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            fv, _ = extract_features(img)
            features.append(fv)
            labels.append(label_idx)

    X = np.array(features, dtype=np.float64)
    y = np.array(labels, dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=9, stratify=y
    )

    eval_pipe = Pipeline(
        [
            ("scaler", MinMaxScaler(feature_range=(0, 1))),
            ("rf", RandomForestClassifier(n_estimators=150, random_state=9, n_jobs=-1)),
        ]
    )
    eval_pipe.fit(X_train, y_train)
    test_acc = float(accuracy_score(y_test, eval_pipe.predict(X_test)))

    # Fit final pipeline on full dataset for production inference
    final_pipe = Pipeline(
        [
            ("scaler", MinMaxScaler(feature_range=(0, 1))),
            ("rf", RandomForestClassifier(n_estimators=150, random_state=9, n_jobs=-1)),
        ]
    )
    final_pipe.fit(X, y)

    bundle = {
        "pipeline": final_pipe,
        "classes": CLASSES,
        "test_accuracy": round(test_acc * 100, 2),
        "total_samples": int(len(y)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "feature_count": int(X.shape[1]),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle


def load_or_train_model() -> dict[str, Any]:
    """Load persisted model bundle or train from dataset if missing."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return train_and_save_model()


def _encode_rgb_to_data_url(rgb_img: np.ndarray) -> str:
    pil_img = Image.fromarray(rgb_img)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def predict_from_bytes(image_bytes: bytes, bundle: dict[str, Any]) -> dict[str, Any]:
    """Run leaf segmentation, feature extraction, and Random Forest prediction."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr_img is None:
        raise ValueError("Could not decode image. Please upload a valid JPG, PNG, or WebP file.")

    fv, analysis = extract_features(bgr_img)
    pipeline: Pipeline = bundle["pipeline"]
    classes: list[str] = bundle["classes"]

    probs = pipeline.predict_proba(fv.reshape(1, -1))[0]
    pred_idx = int(np.argmax(probs))
    predicted_label = classes[pred_idx]
    confidence = round(float(probs[pred_idx]) * 100.0, 1)

    segmented_url = _encode_rgb_to_data_url(analysis["segmented_rgb"])

    return {
        "prediction": predicted_label,
        "is_healthy": predicted_label == "healthy",
        "confidence": confidence,
        "probabilities": {
            cls: round(float(prob) * 100.0, 1) for cls, prob in zip(classes, probs)
        },
        "leaf_analysis": {
            "healthy_tissue_pct": analysis["healthy_tissue_pct"],
            "affected_tissue_pct": analysis["affected_tissue_pct"],
            "segmented_image": segmented_url,
        },
    }


if __name__ == "__main__":
    result = train_and_save_model()
    print(
        f"Trained Random Forest on {result['total_samples']} images "
        f"({result['feature_count']} features). Test accuracy: {result['test_accuracy']}%"
    )
