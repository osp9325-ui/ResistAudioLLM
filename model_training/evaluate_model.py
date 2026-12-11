import argparse
import glob
import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone

import numpy as np
import soundfile as sf
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dsp.features import extract_mel_features
from models.encoder import AudioDeepfakeClassifier


def compute_sha256(file_path: str) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def count_parameters(model: torch.nn.Module) -> int:
    """Count total parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters())


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[float, float]:
    """Compute Equal Error Rate (EER) and its operating threshold."""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_thresh = float(thresholds[eer_idx])
    return eer, eer_thresh


def load_local_folder_features(real_dir: str, fake_dir: str) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Extract 384-D features from local real/ and fake/ directories and check overlap with data/."""
    real_files = sorted(
        p for ext in ("*.wav", "*.mp3", "*.flac") for p in glob.glob(os.path.join(real_dir, ext))
    )
    fake_files = sorted(
        p for ext in ("*.wav", "*.mp3", "*.flac") for p in glob.glob(os.path.join(fake_dir, ext))
    )

    if not real_files and not fake_files:
        raise FileNotFoundError(f"No audio files found in '{real_dir}' or '{fake_dir}'.")

    features = []
    labels = []
    t0 = time.perf_counter()

    for path in real_files:
        features.append(extract_mel_features(path))
        labels.append(0)
    for path in fake_files:
        features.append(extract_mel_features(path))
        labels.append(1)

    dsp_total_sec = time.perf_counter() - t0
    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)

    # Check SHA-256 overlap against data/real and data/fake if present
    overlap_info = {"checked": False, "real_overlap": 0, "fake_overlap": 0}
    train_real_dir = os.path.join(PROJECT_ROOT, "data", "real")
    train_fake_dir = os.path.join(PROJECT_ROOT, "data", "fake")
    if os.path.isdir(train_real_dir) and os.path.isdir(train_fake_dir):
        train_real_hashes = {compute_sha256(p) for p in glob.glob(os.path.join(train_real_dir, "*.wav"))}
        train_fake_hashes = {compute_sha256(p) for p in glob.glob(os.path.join(train_fake_dir, "*.wav"))}
        test_real_hashes = {compute_sha256(p) for p in real_files}
        test_fake_hashes = {compute_sha256(p) for p in fake_files}
        overlap_info = {
            "checked": True,
            "real_test_unique_hashes": len(test_real_hashes),
            "real_overlap_with_data_real": len(test_real_hashes & train_real_hashes),
            "fake_test_unique_hashes": len(test_fake_hashes),
            "fake_overlap_with_data_fake": len(test_fake_hashes & train_fake_hashes),
        }

    return X, y, dsp_total_sec, overlap_info


def load_hf_split_features(dataset_name: str = "garystafford/deepfake-audio-detection", test_size: float = 0.2, seed: int = 42):
    """Load stratified test split from HuggingFace dataset (uses local cache if offline)."""
    import io
    from datasets import Audio, load_dataset

    ds = load_dataset(dataset_name)["train"]
    split = ds.train_test_split(test_size=test_size, seed=seed, stratify_by_column="label")
    test_ds = split["test"].cast_column("audio", Audio(decode=False))

    features = []
    labels = []
    t0 = time.perf_counter()

    for sample in test_ds:
        audio_info = sample["audio"]
        raw_bytes = audio_info.get("bytes")
        if raw_bytes is not None:
            data_arr, sample_rate = sf.read(io.BytesIO(raw_bytes))
        else:
            data_arr, sample_rate = sf.read(audio_info["path"])

        fd, temp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            sf.write(temp_path, data_arr, sample_rate)
            features.append(extract_mel_features(temp_path))
            labels.append(int(sample["label"]))
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    dsp_total_sec = time.perf_counter() - t0
    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    return X, y, dsp_total_sec, {"checked": False}


def evaluate_checkpoint(
    weights_path: str,
    X: np.ndarray,
    y: np.ndarray,
    dsp_total_sec: float,
    threshold: float = 0.5,
) -> dict:
    """Evaluate a saved PyTorch classifier state_dict on pre-extracted features."""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

    model = AudioDeepfakeClassifier()
    state_dict = torch.load(weights_path, map_location="cpu")
    model.classifier.load_state_dict(state_dict)
    model.eval()

    inputs = torch.from_numpy(X)

    # Measure single-sample CPU MLP latency (warmup + loop) and batch latency
    with torch.no_grad():
        _ = model(inputs[:1])
        t_batch = time.perf_counter()
        probs = model(inputs).squeeze(-1).numpy()
        batch_mlp_sec = time.perf_counter() - t_batch

        t_single = time.perf_counter()
        for idx in range(len(X)):
            _ = model(inputs[idx : idx + 1])
        single_mlp_sec = time.perf_counter() - t_single

    preds = (probs >= threshold).astype(np.int64)

    acc = float(accuracy_score(y, preds))
    prec = float(precision_score(y, preds, zero_division=0))
    rec = float(recall_score(y, preds, zero_division=0))
    f1 = float(f1_score(y, preds, zero_division=0))
    roc_auc = float(roc_auc_score(y, probs))
    eer, eer_thresh = compute_eer(y, probs)
    cm = confusion_matrix(y, preds).tolist()

    n_samples = len(y)
    avg_dsp_ms = (dsp_total_sec / n_samples) * 1000.0
    avg_mlp_ms = (single_mlp_sec / n_samples) * 1000.0

    rel_path = os.path.relpath(weights_path, PROJECT_ROOT)
    return {
        "checkpoint_path": rel_path,
        "checkpoint_sha256": compute_sha256(weights_path),
        "checkpoint_size_bytes": os.path.getsize(weights_path),
        "checkpoint_mtime_utc": datetime.fromtimestamp(
            os.path.getmtime(weights_path), tz=timezone.utc
        ).isoformat(),
        "parameter_count": count_parameters(model),
        "threshold": threshold,
        "metrics": {
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1_score": round(f1, 6),
            "roc_auc": round(roc_auc, 6),
            "eer": round(eer, 6),
            "eer_threshold": round(eer_thresh, 6),
            "confusion_matrix": cm,
        },
        "latency_ms": {
            "avg_dsp_per_clip_ms": round(avg_dsp_ms, 3),
            "avg_mlp_single_clip_ms": round(avg_mlp_ms, 3),
            "avg_total_per_clip_ms": round(avg_dsp_ms + avg_mlp_ms, 3),
            "batch_mlp_total_ms": round(batch_mlp_sec * 1000.0, 3),
        },
        "score_summary": {
            "real_mean_prob": round(float(np.mean(probs[y == 0])), 6),
            "fake_mean_prob": round(float(np.mean(probs[y == 1])), 6),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate ResistAudio-LLM deepfake classifier checkpoints.")
    parser.add_argument(
        "--source",
        choices=["local", "hf"],
        default="local",
        help="Evaluate on local data/test/{real,fake} or HuggingFace 20%% stratified split.",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(PROJECT_ROOT, "models", "eval_metrics.json"),
        help="Output JSON file path for verified evaluation metrics.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification decision threshold.",
    )
    args = parser.parse_args()

    if args.source == "local":
        real_dir = os.path.join(PROJECT_ROOT, "data", "test", "real")
        fake_dir = os.path.join(PROJECT_ROOT, "data", "test", "fake")
        X, y, dsp_total_sec, overlap_info = load_local_folder_features(real_dir, fake_dir)
        dataset_desc = "local data/test/{real,fake} (derived from garystafford/deepfake-audio-detection)"
        split_desc = "20% test folder (374 clips: 187 real, 187 fake)"
    else:
        X, y, dsp_total_sec, overlap_info = load_hf_split_features()
        dataset_desc = "garystafford/deepfake-audio-detection"
        split_desc = "20% stratified split (seed=42)"

    deployed_ckpt = os.path.join(PROJECT_ROOT, "models", "deepfake_classifier_clean.pt")
    alt_ckpt = os.path.join(PROJECT_ROOT, "models", "deepfake_classifier_eval.pt")

    deployed_result = evaluate_checkpoint(deployed_ckpt, X, y, dsp_total_sec, threshold=args.threshold)
    alternatives = {}
    if os.path.exists(alt_ckpt):
        alternatives["deepfake_classifier_eval.pt"] = evaluate_checkpoint(
            alt_ckpt, X, y, dsp_total_sec, threshold=args.threshold
        )

    leakage_note = (
        "All unique audio hashes in data/test/{real,fake} also appear in data/{real,fake}. "
        "Because training provenance of pre-existing checkpoints cannot be independently verified from weights alone, "
        "treat these scores as local test-split benchmark metrics pending a strict non-overlapping/cross-corpus split in Phase 2."
    )

    payload = {
        "schema_version": "1.0",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_source": args.source,
        "dataset": dataset_desc,
        "split": split_desc,
        "sample_counts": {
            "total": int(len(y)),
            "real_bonafide": int(np.sum(y == 0)),
            "fake_synthetic": int(np.sum(y == 1)),
        },
        "overlap_audit": overlap_info,
        "leakage_warning": leakage_note,
        "deployed_checkpoint": deployed_result,
        "alternative_checkpoints": alternatives,
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    m = deployed_result["metrics"]
    print("\n===== VERIFIED DEPLOYED CHECKPOINT RESULTS =====")
    print(f"Checkpoint : {deployed_result['checkpoint_path']}")
    print(f"SHA-256    : {deployed_result['checkpoint_sha256']}")
    print(f"Samples    : {len(y)} (Real={int(np.sum(y == 0))}, Fake={int(np.sum(y == 1))})")
    print(f"Accuracy   : {m['accuracy'] * 100:.2f}%")
    print(f"Precision  : {m['precision'] * 100:.2f}%")
    print(f"Recall     : {m['recall'] * 100:.2f}%")
    print(f"F1 Score   : {m['f1_score'] * 100:.2f}%")
    print(f"ROC-AUC    : {m['roc_auc']:.4f}")
    print(f"EER        : {m['eer'] * 100:.2f}% (threshold={m['eer_threshold']:.4f})")
    print(f"Confusion Matrix: {m['confusion_matrix']}")
    print(f"Avg Latency/Clip: {deployed_result['latency_ms']['avg_total_per_clip_ms']:.2f} ms")

    for name, alt in alternatives.items():
        am = alt["metrics"]
        print(f"\n===== ALTERNATIVE CHECKPOINT: {name} =====")
        print(f"SHA-256    : {alt['checkpoint_sha256']}")
        print(
            f"Accuracy={am['accuracy']*100:.2f}% | Prec={am['precision']*100:.2f}% | "
            f"Rec={am['recall']*100:.2f}% | F1={am['f1_score']*100:.2f}% | "
            f"AUC={am['roc_auc']:.4f} | EER={am['eer']*100:.2f}%"
        )
        print(f"Confusion Matrix: {am['confusion_matrix']}")

    print(f"\nSaved metrics to {args.output}")


if __name__ == "__main__":
    main()
