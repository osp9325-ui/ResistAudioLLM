import json
import os
import sys

import librosa
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dsp.features import _compute_log_mel_and_384
from model_training.evaluate_robust import load_candidate_predictor, load_manifest
from models.enriched_classifier import extract_enriched_features_from_waveform


def slice_overlapping_windows(
    y: np.ndarray,
    sr: int = 16000,
    window_sec: float = 10.0,
    hop_sec: float = 5.0,
) -> list[tuple[float, float, np.ndarray]]:
    """
    Slice waveform into overlapping windows (default: 10.0 s window, 5.0 s hop).
    For recordings <= window_sec, returns a single [0.0, duration] window.
    Always includes a final tail window if remaining audio > 1.0 s beyond last hop.
    """
    win_samples = int(window_sec * sr)
    hop_samples = int(hop_sec * sr)
    n = len(y)
    if n == 0:
        return []
    if n <= win_samples:
        return [(0.0, round(n / sr, 3), y)]

    windows = []
    start = 0
    while start + win_samples <= n:
        end = start + win_samples
        windows.append((round(start / sr, 3), round(end / sr, 3), y[start:end]))
        start += hop_samples

    # Cover trailing segment if >= 1.0 s remains uncovered at the end
    last_end = int(windows[-1][1] * sr) if windows else 0
    if n - last_end >= sr:
        tail_start = max(0, n - win_samples)
        windows.append((round(tail_start / sr, 3), round(n / sr, 3), y[tail_start:n]))

    return windows


def aggregate_window_scores(probs: np.ndarray, method: str = "top2_mean") -> float:
    if len(probs) == 0:
        return 0.5
    if method == "first":
        return float(probs[0])
    if method == "mean":
        return float(np.mean(probs))
    if method == "max":
        return float(np.max(probs))
    if method == "top2_mean":
        k = min(2, len(probs))
        return float(np.mean(np.sort(probs)[-k:]))
    raise ValueError(f"Unknown aggregation method: {method}")


def build_validation_long_recordings(val_records: list[dict], seed: int = 42) -> list[tuple[np.ndarray, int, str]]:
    """
    Construct 60 synthetic long validation recordings (22-30 s each) strictly from val_combined:
      - 20 pure real recordings
      - 20 pure fake recordings
      - 20 partial/spliced recordings (12 s real -> 8 s fake -> 8 s real) to test late deepfakes > 10 s
    """
    rng = np.random.default_rng(seed)
    reals = [r for r in val_records if r["label"] == 0]
    fakes = [r for r in val_records if r["label"] == 1]

    def load_concat(recs: list[dict], target_sec: float) -> np.ndarray:
        chunks = []
        total = 0
        pause = np.zeros(int(0.4 * 16000), dtype=np.float32)
        while total < int(target_sec * 16000):
            r = recs[int(rng.integers(0, len(recs)))]
            wav, _ = librosa.load(os.path.join(PROJECT_ROOT, r["rel_path"]), sr=16000)
            chunks.append(wav)
            chunks.append(pause)
            total += len(wav) + len(pause)
        return np.concatenate(chunks)[: int(target_sec * 16000)].astype(np.float32)

    long_suite = []
    for _ in range(20):
        long_suite.append((load_concat(reals, 25.0), 0, "pure_real"))
    for _ in range(20):
        long_suite.append((load_concat(fakes, 25.0), 1, "pure_fake"))
    for _ in range(20):
        part1 = load_concat(reals, 12.0)
        part2 = load_concat(fakes, 8.0)
        part3 = load_concat(reals, 8.0)
        long_suite.append((np.concatenate([part1, part2, part3]), 1, "late_splice_fake"))
    return long_suite


def validate_aggregation(spec: dict) -> dict:
    val_records = load_manifest("val_combined")
    long_suite = build_validation_long_recordings(val_records, seed=42)
    pred_fn, _ = load_candidate_predictor(spec)

    per_clip_probs = []
    y_true = []
    types = []

    for wav, label, kind in long_suite:
        wins = slice_overlapping_windows(wav, sr=16000, window_sec=10.0, hop_sec=5.0)
        X384, X560 = [], []
        for _, _, seg in wins:
            _, f384 = _compute_log_mel_and_384(seg, sr=16000, n_mels=128)
            f560 = extract_enriched_features_from_waveform(seg, sr=16000)
            X384.append(f384)
            X560.append(f560)
        probs, _ = pred_fn(np.asarray(X384, dtype=np.float32), np.asarray(X560, dtype=np.float32))
        per_clip_probs.append(probs)
        y_true.append(label)
        types.append(kind)

    y_arr = np.asarray(y_true, dtype=np.int64)
    summary = {}
    for method in ["first", "mean", "max", "top2_mean"]:
        agg_scores = np.array([aggregate_window_scores(p, method) for p in per_clip_probs])
        preds = (agg_scores >= 0.5).astype(np.int64)
        splice_mask = np.array([t == "late_splice_fake" for t in types])
        fpr, tpr, _ = roc_curve(y_arr, agg_scores)
        fnr = 1.0 - tpr
        eer = float((fpr[np.nanargmin(np.abs(fnr - fpr))] + fnr[np.nanargmin(np.abs(fnr - fpr))]) / 2.0)
        summary[method] = {
            "accuracy": round(float(accuracy_score(y_arr, preds)), 4),
            "f1_score": round(float(f1_score(y_arr, preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_arr, agg_scores)), 4),
            "eer": round(eer, 4),
            "late_splice_recall": round(float(np.mean(preds[splice_mask] == 1)), 4),
        }
    return summary


if __name__ == "__main__":
    # Can run standalone on any saved candidate or original model
    target = {
        "id": "original",
        "kind": "384d",
        "path": os.path.join(PROJECT_ROOT, "models", "deepfake_classifier_clean.pt"),
        "temperature": 1.0,
    }
    print(json.dumps(validate_aggregation(target), indent=2))
