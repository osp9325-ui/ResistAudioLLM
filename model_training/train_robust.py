import json
import os
import sys
import time
from collections import Counter

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dsp.features import _compute_log_mel_and_384, extract_mel_features
from model_training.augmentations import augment_waveform
from models.encoder import AudioDeepfakeClassifier
from models.enriched_classifier import (
    ENRICHED_DIM,
    EnrichedAudioDeepfakeClassifier,
    extract_enriched_features_from_waveform,
)

MANIFEST_DIR = os.path.join(PROJECT_ROOT, "data", "manifests")
CANDIDATE_DIR = os.path.join(PROJECT_ROOT, "models", "candidates")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_manifest(name: str) -> list[dict]:
    path = os.path.join(MANIFEST_DIR, f"{name}.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_eer(y_true: np.ndarray, y_probs: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation logits only (minimizing NLL)."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss()

    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.5, 4.0, 71):
        with torch.no_grad():
            nll = float(criterion(logits_t / float(t), labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def extract_feature_matrix(
    records: list[dict],
    mode: str = "384d",
    augment_copies: int = 0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract feature matrix (X), binary labels (y), and source-dataset tags
    for clean samples plus optional augmented training copies.
    """
    rng = np.random.default_rng(seed)
    X_list, y_list, ds_list = [], [], []

    for rec in records:
        abs_path = os.path.join(PROJECT_ROOT, rec["rel_path"])
        y_wav, sr = librosa.load(abs_path, sr=16000, duration=10.0)
        if len(y_wav) == 0:
            continue

        if mode == "384d":
            _, feat = _compute_log_mel_and_384(y_wav, sr=sr, n_mels=128)
        else:
            feat = extract_enriched_features_from_waveform(y_wav, sr=sr)

        X_list.append(feat)
        y_list.append(float(rec["label"]))
        ds_list.append(f"{rec['dataset']}_{rec['label']}")

        for _ in range(augment_copies):
            y_aug = augment_waveform(y_wav, sr=sr, rng=rng)
            if mode == "384d":
                _, feat_aug = _compute_log_mel_and_384(y_aug, sr=sr, n_mels=128)
            else:
                feat_aug = extract_enriched_features_from_waveform(y_aug, sr=sr)
            X_list.append(feat_aug)
            y_list.append(float(rec["label"]))
            ds_list.append(f"{rec['dataset']}_{rec['label']}")

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        np.asarray(ds_list),
    )


def _make_balanced_loader(X: np.ndarray, y: np.ndarray, groups: np.ndarray, batch_size: int = 64) -> DataLoader:
    counts = Counter(groups.tolist())
    weights = np.array([1.0 / counts[g] for g in groups], dtype=np.float64)
    sampler = WeightedRandomSampler(weights, num_samples=len(y), replacement=True)
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).unsqueeze(1))
    return DataLoader(ds, batch_size=batch_size, sampler=sampler)


def _extract_384d_logits(model: AudioDeepfakeClassifier, X_t: torch.Tensor) -> np.ndarray:
    """Compute pre-sigmoid logits of AudioDeepfakeClassifier cleanly."""
    with torch.no_grad():
        h = model.classifier[0](X_t)
        h = model.classifier[1](h)
        logits = model.classifier[3](h).squeeze(-1).numpy()
    return logits


def train_384d_candidate(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    g_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    model = AudioDeepfakeClassifier()
    loader = _make_balanced_loader(X_train, y_train, g_train, batch_size=64)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val).unsqueeze(1)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(by)
        tr_loss /= len(y_train)

        model.eval()
        with torch.no_grad():
            val_probs = model(X_val_t)
            val_loss = float(criterion(val_probs, y_val_t).item())
            val_auc = float(roc_auc_score(y_val, val_probs.squeeze(-1).numpy()))

        scheduler.step(val_loss)
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.classifier.state_dict().items()}
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.classifier.load_state_dict(best_state)
    model.eval()
    val_logits = _extract_384d_logits(model, X_val_t)
    temp = fit_temperature_scaling(val_logits, y_val)
    cal_probs = 1.0 / (1.0 + np.exp(-val_logits / temp))

    os.makedirs(CANDIDATE_DIR, exist_ok=True)
    ckpt_path = os.path.join(CANDIDATE_DIR, f"{name}.pt")
    torch.save(best_state, ckpt_path)

    meta = {
        "name": name,
        "arch": "384d_mlp",
        "checkpoint_path": os.path.relpath(ckpt_path, PROJECT_ROOT),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "val_auc": round(float(roc_auc_score(y_val, cal_probs)), 6),
        "val_eer": round(compute_eer(y_val, cal_probs), 6),
        "val_brier_uncal": round(float(brier_score_loss(y_val, 1.0 / (1.0 + np.exp(-val_logits)))), 6),
        "val_brier_cal": round(float(brier_score_loss(y_val, cal_probs)), 6),
        "temperature": temp,
        "weight_decay": weight_decay,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    with open(os.path.join(CANDIDATE_DIR, f"{name}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[{name}] best_epoch={best_epoch}, val_loss={best_val_loss:.4f}, val_auc={meta['val_auc']:.4f}, val_eer={meta['val_eer']*100:.2f}%, T={temp}")
    return meta


def train_enriched_candidate(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    g_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 60,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 10,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    # Fit feature standardization strictly on training data
    feat_mean = np.mean(X_train, axis=0).astype(np.float32)
    feat_std = np.maximum(np.std(X_train, axis=0), 1e-6).astype(np.float32)

    X_tr_n = ((X_train - feat_mean) / feat_std).astype(np.float32)
    X_va_n = ((X_val - feat_mean) / feat_std).astype(np.float32)

    model = EnrichedAudioDeepfakeClassifier(input_dim=X_train.shape[1])
    loader = _make_balanced_loader(X_tr_n, y_train, g_train, batch_size=64)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    X_val_t = torch.from_numpy(X_va_n)
    y_val_t = torch.from_numpy(y_val).unsqueeze(1)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits_t = model(X_val_t)
            val_loss = float(criterion(val_logits_t, y_val_t).item())

        scheduler.step(val_loss)
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_t).squeeze(-1).numpy()

    temp = fit_temperature_scaling(val_logits, y_val)
    cal_probs = 1.0 / (1.0 + np.exp(-val_logits / temp))

    os.makedirs(CANDIDATE_DIR, exist_ok=True)
    ckpt_path = os.path.join(CANDIDATE_DIR, f"{name}.pt")
    torch.save(
        {
            "state_dict": best_state,
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "temperature": temp,
            "input_dim": int(X_train.shape[1]),
        },
        ckpt_path,
    )

    meta = {
        "name": name,
        "arch": "enriched_560d_mlp",
        "checkpoint_path": os.path.relpath(ckpt_path, PROJECT_ROOT),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "val_auc": round(float(roc_auc_score(y_val, cal_probs)), 6),
        "val_eer": round(compute_eer(y_val, cal_probs), 6),
        "val_brier_uncal": round(float(brier_score_loss(y_val, 1.0 / (1.0 + np.exp(-val_logits)))), 6),
        "val_brier_cal": round(float(brier_score_loss(y_val, cal_probs)), 6),
        "temperature": temp,
        "weight_decay": weight_decay,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    with open(os.path.join(CANDIDATE_DIR, f"{name}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[{name}] best_epoch={best_epoch}, val_loss={best_val_loss:.4f}, val_auc={meta['val_auc']:.4f}, val_eer={meta['val_eer']*100:.2f}%, T={temp}")
    return meta


def main():
    t0 = time.perf_counter()

    # Load leakage-free splits
    tr_local = load_manifest("train_local_dedup")
    va_local = load_manifest("val_local_dedup")

    tr_ext = load_manifest("train_external_clean")
    va_ext = load_manifest("val_external_clean")

    tr_comb = load_manifest("train_combined")
    va_comb = load_manifest("val_combined")

    results = []

    # 1. Clean Leakage-Free Baseline (384-D MLP on deduplicated local dataset only)
    print("\n--- Extracting 384-D features for local_dedup baseline ---")
    X_tr_l, y_tr_l, g_tr_l = extract_feature_matrix(tr_local, mode="384d", augment_copies=0)
    X_va_l, y_va_l, _ = extract_feature_matrix(va_local, mode="384d", augment_copies=0)
    results.append(
        train_384d_candidate("baseline_local_dedup_384d", X_tr_l, y_tr_l, g_tr_l, X_va_l, y_va_l, weight_decay=0.0)
    )

    # 2. Clean 384-D Baseline on External Speech Only (ASVspoof 2019 LA + WaveFake, zero SR confound)
    print("\n--- Extracting 384-D features for external_clean baseline ---")
    X_tr_e, y_tr_e, g_tr_e = extract_feature_matrix(tr_ext, mode="384d", augment_copies=0)
    X_va_e, y_va_e, _ = extract_feature_matrix(va_ext, mode="384d", augment_copies=0)
    results.append(
        train_384d_candidate("baseline_external_clean_384d", X_tr_e, y_tr_e, g_tr_e, X_va_e, y_va_e, weight_decay=1e-4)
    )

    # 3. Robust Augmented 384-D MLP (External + Combined + Augmentations + Regularization)
    print("\n--- Extracting 384-D features + augmentations for robust_aug_384d ---")
    X_tr_ca, y_tr_ca, g_tr_ca = extract_feature_matrix(tr_comb, mode="384d", augment_copies=2, seed=42)
    X_va_c, y_va_c, _ = extract_feature_matrix(va_comb, mode="384d", augment_copies=0)
    results.append(
        train_384d_candidate("robust_aug_384d", X_tr_ca, y_tr_ca, g_tr_ca, X_va_c, y_va_c, weight_decay=5e-4)
    )

    # 4. Robust Augmented Enriched 560-D MLP (External clean + augmentations, zero SR-confounded local data)
    print("\n--- Extracting 560-D enriched features + augmentations (external clean) ---")
    X_tr_ea560, y_tr_ea560, g_tr_ea560 = extract_feature_matrix(tr_ext, mode="560d", augment_copies=2, seed=77)
    X_va_e560, y_va_e560, _ = extract_feature_matrix(va_ext, mode="560d", augment_copies=0)
    results.append(
        train_enriched_candidate("robust_enriched_ext_560d", X_tr_ea560, y_tr_ea560, g_tr_ea560, X_va_e560, y_va_e560)
    )

    # 5. Robust Augmented Enriched 560-D MLP (Combined + augmentations)
    print("\n--- Extracting 560-D enriched features + augmentations (combined) ---")
    X_tr_ca560, y_tr_ca560, g_tr_ca560 = extract_feature_matrix(tr_comb, mode="560d", augment_copies=2, seed=99)
    X_va_c560, y_va_c560, _ = extract_feature_matrix(va_comb, mode="560d", augment_copies=0)
    results.append(
        train_enriched_candidate("robust_enriched_comb_560d", X_tr_ca560, y_tr_ca560, g_tr_ca560, X_va_c560, y_va_c560)
    )

    with open(os.path.join(CANDIDATE_DIR, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nCompleted all candidate trainings in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
