import numpy as np
import librosa
import torch
import torch.nn as nn


ENRICHED_DIM = 560  # 384 (Log-Mel mean/std/max) + 128 (Delta Log-Mel std) + 40 (20 MFCC mean/std) + 8 (spectral mean/std)


def extract_enriched_features_from_waveform(y: np.ndarray, sr: int = 16000, n_mels: int = 128) -> np.ndarray:
    """
    Extract 560-D enriched acoustic representation from a 16 kHz mono waveform (<= 10 s):
      - 384-D Log-Mel [mean, std, max]
      - 128-D Temporal Delta Log-Mel std (captures vocoder frame-transition smoothness)
      -  40-D 20-MFCC [mean, std] (cepstral envelope & variance)
      -   8-D Spectral Centroid, Flatness, 85% Rolloff, ZCR [mean, std]
    """
    if len(y) == 0:
        raise ValueError("Decoded audio contains zero samples.")

    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)

    mel_mean = np.mean(log_mel, axis=1)
    mel_std = np.std(log_mel, axis=1)
    mel_max = np.max(log_mel, axis=1)

    delta_width = min(9, log_mel.shape[1]) if log_mel.shape[1] >= 3 else 3
    if delta_width % 2 == 0:
        delta_width -= 1
    if log_mel.shape[1] >= 3:
        delta_mel = librosa.feature.delta(log_mel, width=max(3, delta_width))
        delta_std = np.std(delta_mel, axis=1)
    else:
        delta_std = np.zeros(n_mels, dtype=np.float32)

    mfccs = librosa.feature.mfcc(S=log_mel, sr=sr, n_mfcc=20)
    mfcc_mean = np.mean(mfccs, axis=1)
    mfcc_std = np.std(mfccs, axis=1)

    stft_mag = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    cent = librosa.feature.spectral_centroid(S=stft_mag, sr=sr)[0]
    flat = librosa.feature.spectral_flatness(S=stft_mag)[0]
    roll = librosa.feature.spectral_rolloff(S=stft_mag, sr=sr, roll_percent=0.85)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]

    spec_stats = np.array(
        [
            np.mean(cent),
            np.std(cent),
            np.mean(flat),
            np.std(flat),
            np.mean(roll),
            np.std(roll),
            np.mean(zcr),
            np.std(zcr),
        ],
        dtype=np.float32,
    )

    vec = np.concatenate(
        [mel_mean, mel_std, mel_max, delta_std, mfcc_mean, mfcc_std, spec_stats]
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_enriched_features(audio_path: str, sr: int = 16000) -> np.ndarray:
    y, loaded_sr = librosa.load(audio_path, sr=sr, duration=10.0)
    if len(y) == 0:
        raise ValueError("Decoded audio contains zero samples.")
    return extract_enriched_features_from_waveform(y, sr=loaded_sr)


class EnrichedAudioDeepfakeClassifier(nn.Module):
    """
    Regularized MLP classifier over standardized 560-D acoustic features.
    Outputs raw logits (use torch.sigmoid(logits / temperature) for calibrated probabilities).
    """

    def __init__(self, input_dim: int = ENRICHED_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(192, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_enriched_classifier(weights_path: str | None = None) -> tuple[EnrichedAudioDeepfakeClassifier, dict, str, str]:
    """Load EnrichedAudioDeepfakeClassifier checkpoint, scaler/temperature metadata, path, and sha256."""
    import os
    from utils.helpers import compute_file_sha256

    if weights_path is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        weights_path = os.path.join(project_root, "models", "candidates", "robust_enriched_comb_560d.pt")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Enriched checkpoint not found: {weights_path}")

    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    model = EnrichedAudioDeepfakeClassifier(input_dim=ENRICHED_DIM)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = {
        "mean": np.asarray(ckpt["feat_mean"], dtype=np.float32),
        "std": np.asarray(ckpt["feat_std"], dtype=np.float32),
        "temperature": float(ckpt.get("temperature", 1.0)),
    }
    return model, meta, weights_path, compute_file_sha256(weights_path)


def predict_enriched_audio(
    audio_path: str,
    model: EnrichedAudioDeepfakeClassifier,
    meta: dict,
    sr: int = 16000,
    window_sec: float = 10.0,
    hop_sec: float = 5.0,
) -> float:
    """Run calibrated CPU inference on an audio file, aggregating overlapping 10s windows via top-2 mean."""
    y, loaded_sr = librosa.load(audio_path, sr=sr, mono=True)
    if len(y) == 0:
        raise ValueError("Decoded audio contains zero samples.")

    win_samples = int(window_sec * loaded_sr)
    hop_samples = int(hop_sec * loaded_sr)
    if len(y) <= win_samples:
        windows = [y]
    else:
        windows = [y[start : start + win_samples] for start in range(0, len(y) - win_samples + 1, hop_samples)]
        if (len(y) - win_samples) % hop_samples != 0:
            windows.append(y[-win_samples:])

    feats = np.stack([extract_enriched_features_from_waveform(w, sr=loaded_sr) for w in windows], axis=0)
    x_norm = (feats - meta["mean"]) / (meta["std"] + 1e-8)
    x_norm = np.nan_to_num(x_norm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x_norm)).squeeze(-1)
        probs = torch.sigmoid(logits / max(meta["temperature"], 1e-4)).cpu().numpy()

    probs_sorted = np.sort(probs)[::-1]
    k = min(2, len(probs_sorted))
    return float(np.mean(probs_sorted[:k]))
