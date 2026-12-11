import os
import numpy as np
import torch
import torch.nn as nn

from dsp.features import extract_mel_features
from utils.helpers import compute_file_sha256


class AudioDeepfakeClassifier(nn.Module):
    """
    Neural Network Audio Deepfake Classifier.

    Input:
        384-dimensional log-mel summary features
        (128 mels x 3 statistics: mean, std, max)

    Output:
        Binary probability score
        1.0 = Deepfake / Synthetic
        0.0 = Real / Bonafide
    """

    def __init__(self):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(384, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.classifier(x)


def resolve_weights_path(weights_path: str | None = None) -> str:
    """Resolve the active classifier checkpoint path or raise FileNotFoundError."""
    if weights_path is not None:
        if os.path.exists(weights_path):
            return weights_path
        raise FileNotFoundError(f"Requested model checkpoint not found: {weights_path}")

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(project_root, "models", "deepfake_classifier_clean.pt"),
        os.path.join(project_root, "models", "deepfake_classifier.pt"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    raise FileNotFoundError(
        "No trained model checkpoint found in 'models/' "
        "(expected 'deepfake_classifier_clean.pt' or 'deepfake_classifier.pt')."
    )


def load_classifier(weights_path: str | None = None) -> tuple[AudioDeepfakeClassifier, str, str]:
    """
    Instantiate AudioDeepfakeClassifier, load verified weights onto CPU,
    and return (model, resolved_weights_path, checkpoint_sha256).
    """
    resolved_path = resolve_weights_path(weights_path)
    model = AudioDeepfakeClassifier()
    state_dict = torch.load(resolved_path, map_location="cpu")
    model.classifier.load_state_dict(state_dict)
    model.eval()
    sha256 = compute_file_sha256(resolved_path)
    return model, resolved_path, sha256


def extract_features(audio_path: str) -> np.ndarray:
    """
    Use the unified DSP feature extraction pipeline.
    Returns shape: (1, 384). Raises RuntimeError on decode/feature failures.
    """
    try:
        features = extract_mel_features(audio_path)
    except Exception as exc:
        raise RuntimeError(
            f"Feature extraction failed for '{os.path.basename(audio_path)}': {exc}"
        ) from exc

    if features.shape != (384,):
        raise ValueError(f"Expected 384-D feature vector, got shape {features.shape}.")

    return np.expand_dims(features, axis=0).astype(np.float32)


def predict_from_features(features_384: np.ndarray, model: AudioDeepfakeClassifier) -> float:
    """
    Run CPU inference directly on a precomputed 384-D feature vector
    (or (1, 384) batch) using an already-loaded model.
    """
    arr = np.asarray(features_384, dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape != (384,):
            raise ValueError(f"Expected shape (384,), got {arr.shape}.")
        arr = np.expand_dims(arr, axis=0)
    elif arr.ndim == 2:
        if arr.shape[1] != 384:
            raise ValueError(f"Expected shape (N, 384), got {arr.shape}.")
    else:
        raise ValueError(f"Unsupported feature tensor rank: {arr.ndim}.")

    if not np.all(np.isfinite(arr)):
        raise ValueError("Feature vector contains non-finite values.")

    model.eval()
    with torch.no_grad():
        inputs = torch.from_numpy(arr)
        prob = model(inputs).squeeze().item()

    return float(prob)


def predict_deepfake_probability(audio_path: str, weights_path: str | None = None) -> float:
    """
    Predict deepfake probability for an audio file.

    Returns:
        float between 0.0 and 1.0 (0.0 = Real / Bonafide, 1.0 = Deepfake / Synthetic)
    """
    model, _, _ = load_classifier(weights_path=weights_path)
    features = extract_features(audio_path)
    return predict_from_features(features, model)


def predict(audio_path: str) -> float:
    return predict_deepfake_probability(audio_path)
