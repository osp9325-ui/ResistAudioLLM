import json
import os
import sys
import time
from collections import defaultdict

import librosa
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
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

from dsp.features import _compute_log_mel_and_384
from models.encoder import AudioDeepfakeClassifier
from models.enriched_classifier import (
    EnrichedAudioDeepfakeClassifier,
    extract_enriched_features_from_waveform,
)
from utils.helpers import compute_file_sha256

MANIFEST_DIR = os.path.join(PROJECT_ROOT, "data", "manifests")
CANDIDATE_DIR = os.path.join(PROJECT_ROOT, "models", "candidates")


def load_manifest(name: str) -> list[dict]:
    with open(os.path.join(MANIFEST_DIR, f"{name}.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def compute_eer(y_true: np.ndarray, y_probs: np.ndarray) -> tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0), float(thresholds[idx])


def compute_ece(y_true: np.ndarray, y_probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across n_bins probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (y_probs >= lo) & (y_probs <= hi)
        else:
            mask = (y_probs >= lo) & (y_probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc_b = float(np.mean(y_true[mask]))
            conf_b = float(np.mean(y_probs[mask]))
            ece += (cnt / n) * abs(acc_b - conf_b)
    return float(ece)


def score_metrics(y_true: np.ndarray, y_probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (y_probs >= threshold).astype(np.int64)
    has_both = len(np.unique(y_true)) == 2
    auc = float(roc_auc_score(y_true, y_probs)) if has_both else None
    eer, eer_thr = compute_eer(y_true, y_probs) if has_both else (None, None)
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "eer": round(eer, 4) if eer is not None else None,
        "eer_threshold": round(eer_thr, 4) if eer_thr is not None else None,
        "brier_score": round(float(brier_score_loss(y_true, y_probs)), 4),
        "ece": round(compute_ece(y_true, y_probs), 4),
        "confusion_matrix": confusion_matrix(y_true, preds, labels=[0, 1]).tolist(),
    }


def _degrade_waveform(y: np.ndarray, sr: int, mode: str, rng: np.random.Generator) -> np.ndarray:
    if mode == "clean":
        return y
    if mode == "noise_15db":
        sig_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-8
        noise = rng.normal(0.0, 1.0, size=len(y)).astype(np.float32)
        noise_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-8
        return (y + noise * (sig_rms / (10.0 ** (15.0 / 20.0)) / noise_rms)).astype(np.float32)
    if mode == "resample_8k":
        down = librosa.resample(y, orig_sr=sr, target_sr=8000)
        return librosa.resample(down, orig_sr=8000, target_sr=sr).astype(np.float32)
    if mode == "mulaw_comp":
        mu = 255.0
        c = np.clip(y, -1.0, 1.0)
        q = np.round((np.sign(c) * np.log1p(mu * np.abs(c)) / np.log1p(mu)) * 127.0) / 127.0
        return (np.sign(q) * (1.0 / mu) * ((1.0 + mu) ** np.abs(q) - 1.0)).astype(np.float32)
    raise ValueError(f"Unknown stress mode: {mode}")


def load_candidate_predictor(spec: dict):
    """Return a callable predict_batch(X_384, X_560) -> (probs, avg_single_ms) and metadata."""
    kind = spec["kind"]
    ckpt_path = spec["path"]
    if kind == "384d":
        model = AudioDeepfakeClassifier()
        model.classifier.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        model.eval()
        temp = float(spec.get("temperature", 1.0))

        def predict_fn(X384: np.ndarray, X560: np.ndarray) -> tuple[np.ndarray, float]:
            X_t = torch.from_numpy(X384)
            with torch.no_grad():
                t0 = time.perf_counter()
                h = model.classifier[1](model.classifier[0](X_t))
                logits = model.classifier[3](h).squeeze(-1).numpy()
                dt_ms = (time.perf_counter() - t0) * 1000.0
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits / temp, -60.0, 60.0)))
            return probs.astype(np.float32), dt_ms / max(1, len(X384))

        return predict_fn, sum(p.numel() for p in model.parameters())

    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = EnrichedAudioDeepfakeClassifier(input_dim=bundle["input_dim"])
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    feat_mean = bundle["feat_mean"]
    feat_std = bundle["feat_std"]
    temp = float(bundle.get("temperature", 1.0))

    def predict_fn(X384: np.ndarray, X560: np.ndarray) -> tuple[np.ndarray, float]:
        Xn = ((X560 - feat_mean) / feat_std).astype(np.float32)
        X_t = torch.from_numpy(Xn)
        with torch.no_grad():
            t0 = time.perf_counter()
            logits = model(X_t).squeeze(-1).numpy()
            dt_ms = (time.perf_counter() - t0) * 1000.0
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits / temp, -60.0, 60.0)))
        return probs.astype(np.float32), dt_ms / max(1, len(X560))

    return predict_fn, sum(p.numel() for p in model.parameters())


def extract_eval_features_for_records(records: list[dict], stress_mode: str = "clean", seed: int = 123):
    rng = np.random.default_rng(seed)
    X384, X560, y = [], [], []
    t0 = time.perf_counter()
    for rec in records:
        abs_path = os.path.join(PROJECT_ROOT, rec["rel_path"])
        wav, sr = librosa.load(abs_path, sr=16000, duration=10.0)
        wav = _degrade_waveform(wav, sr, stress_mode, rng)
        _, f384 = _compute_log_mel_and_384(wav, sr=sr, n_mels=128)
        f560 = extract_enriched_features_from_waveform(wav, sr=sr)
        X384.append(f384)
        X560.append(f560)
        y.append(int(rec["label"]))
    dsp_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(y))
    return (
        np.asarray(X384, dtype=np.float32),
        np.asarray(X560, dtype=np.float32),
        np.asarray(y, dtype=np.int64),
        dsp_ms,
    )


def main():
    candidates = [
        {
            "id": "original_baseline_clean_pt",
            "label": "Original Checkpoint (deepfake_classifier_clean.pt)",
            "kind": "384d",
            "path": os.path.join(PROJECT_ROOT, "models", "deepfake_classifier_clean.pt"),
            "temperature": 1.0,
        }
    ]

    summary_path = os.path.join(CANDIDATE_DIR, "training_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            for item in json.load(f):
                candidates.append(
                    {
                        "id": item["name"],
                        "label": item["name"],
                        "kind": "384d" if item["arch"] == "384d_mlp" else "560d",
                        "path": os.path.join(PROJECT_ROOT, item["checkpoint_path"]),
                        "temperature": item.get("temperature", 1.0),
                    }
                )

    eval_splits = {
        "in_domain_garystafford": load_manifest("test_in_domain_garystafford"),
        "asvspoof2019_unseen_speaker": load_manifest("test_asvspoof2019_unseen_speaker"),
        "wavefake_unseen_generator": load_manifest("test_wavefake_unseen_generator"),
        "eval_in_the_wild": load_manifest("eval_in_the_wild"),
        "eval_asvspoof2021_df": load_manifest("eval_asvspoof2021_df"),
    }

    print("Pre-extracting features across all independent test sets...")
    split_cache = {}
    for sname, recs in eval_splits.items():
        if not recs:
            continue
        X384, X560, y, dsp_ms = extract_eval_features_for_records(recs, stress_mode="clean")
        split_cache[sname] = (recs, X384, X560, y, dsp_ms)
        print(f"  {sname}: n={len(y)} (real={(y==0).sum()}, fake={(y==1).sum()}), dsp={dsp_ms:.2f} ms/clip")

    # Noise & compression stress test sets on In-the-Wild (subset of 400 balanced clips)
    itw_recs = eval_splits["eval_in_the_wild"]
    itw_real = [r for r in itw_recs if r["label"] == 0][:200]
    itw_fake = [r for r in itw_recs if r["label"] == 1][:200]
    stress_recs = itw_real + itw_fake
    stress_cache = {}
    if stress_recs:
        for mode in ["noise_15db", "resample_8k", "mulaw_comp"]:
            X384, X560, y, _ = extract_eval_features_for_records(stress_recs, stress_mode=mode)
            stress_cache[mode] = (X384, X560, y)

    report = {"models": {}}

    for spec in candidates:
        if not os.path.exists(spec["path"]):
            continue
        pred_fn, param_count = load_candidate_predictor(spec)
        m_res = {
            "label": spec["label"],
            "kind": spec["kind"],
            "checkpoint_path": os.path.relpath(spec["path"], PROJECT_ROOT),
            "checkpoint_sha256": compute_file_sha256(spec["path"]),
            "parameter_count": param_count,
            "temperature": spec["temperature"],
            "benchmarks": {},
            "asvspoof2021_by_codec": {},
            "stress_in_the_wild": {},
        }

        for sname, (recs, X384, X560, y, dsp_ms) in split_cache.items():
            probs, mlp_ms = pred_fn(X384, X560)
            metrics = score_metrics(y, probs)
            metrics["dsp_latency_ms_per_clip"] = round(dsp_ms, 3)
            metrics["mlp_latency_ms_per_clip"] = round(mlp_ms, 4)
            metrics["total_latency_ms_per_clip"] = round(dsp_ms + mlp_ms, 3)
            m_res["benchmarks"][sname] = metrics

            if sname == "eval_asvspoof2021_df":
                by_codec = defaultdict(list)
                for idx, rec in enumerate(recs):
                    by_codec[rec.get("codec", "unknown")].append(idx)
                for codec, idxs in sorted(by_codec.items()):
                    if len(idxs) >= 20:
                        m_res["asvspoof2021_by_codec"][codec] = score_metrics(y[idxs], probs[idxs])

        for mode, (X384, X560, y) in stress_cache.items():
            probs, _ = pred_fn(X384, X560)
            m_res["stress_in_the_wild"][mode] = score_metrics(y, probs)

        # Compute macro average across the two primary independent external benchmarks (ITW + ASV2021_DF)
        itw_auc = m_res["benchmarks"].get("eval_in_the_wild", {}).get("roc_auc") or 0.0
        df_auc = m_res["benchmarks"].get("eval_asvspoof2021_df", {}).get("roc_auc") or 0.0
        itw_acc = m_res["benchmarks"].get("eval_in_the_wild", {}).get("accuracy") or 0.0
        df_acc = m_res["benchmarks"].get("eval_asvspoof2021_df", {}).get("accuracy") or 0.0
        m_res["external_macro_summary"] = {
            "mean_external_roc_auc": round((itw_auc + df_auc) / 2.0, 4),
            "mean_external_accuracy": round((itw_acc + df_acc) / 2.0, 4),
        }

        report["models"][spec["id"]] = m_res

    out_path = os.path.join(PROJECT_ROOT, "models", "robust_comparison_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n===== INDEPENDENT BENCHMARK COMPARISON =====")
    for mid, mdata in report["models"].items():
        ext = mdata["external_macro_summary"]
        itw = mdata["benchmarks"].get("eval_in_the_wild", {})
        df21 = mdata["benchmarks"].get("eval_asvspoof2021_df", {})
        a19 = mdata["benchmarks"].get("asvspoof2019_unseen_speaker", {})
        wf = mdata["benchmarks"].get("wavefake_unseen_generator", {})
        print(
            f"{mid:30s} | ExtAUC={ext['mean_external_roc_auc']:.4f} | "
            f"ITW(Acc={itw.get('accuracy',0)*100:5.1f}%, AUC={itw.get('roc_auc',0):.3f}, EER={itw.get('eer',0)*100:4.1f}%) | "
            f"ASV21(Acc={df21.get('accuracy',0)*100:5.1f}%, AUC={df21.get('roc_auc',0):.3f}, EER={df21.get('eer',0)*100:4.1f}%) | "
            f"ASV19_Spk(AUC={a19.get('roc_auc',0):.3f}) | WF_Gen(AUC={wf.get('roc_auc',0):.3f})"
        )
    print(f"\nSaved full comparison report to {out_path}")


if __name__ == "__main__":
    main()
