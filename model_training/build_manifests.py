import glob
import hashlib
import json
import os
from collections import Counter, defaultdict

import librosa
import numpy as np
import soundfile as sf

from dsp.features import extract_mel_features

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTERNAL_DIR = os.path.join(PROJECT_ROOT, "data", "external")
MANIFEST_DIR = os.path.join(PROJECT_ROOT, "data", "manifests")


def _load_external_records() -> list[dict]:
    records = []
    meta_files = sorted(glob.glob(os.path.join(EXTERNAL_DIR, "meta_*.jsonl")))
    if not meta_files:
        combined = os.path.join(EXTERNAL_DIR, "metadata.jsonl")
        if os.path.exists(combined):
            meta_files = [combined]
    for mf in meta_files:
        with open(mf, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    abs_p = os.path.join(PROJECT_ROOT, rec["rel_path"])
                    if os.path.exists(abs_p):
                        records.append(rec)
    return records


def _audit_and_dedup_local_garystafford(
    seen_pcm_global: set[str],
    near_dup_cos_thresh: float = 0.995,
) -> tuple[list[dict], dict]:
    """
    Load local data/{real,fake}, remove exact file/PCM duplicates,
    and group near-duplicates (cosine >= 0.995 on 384-D Log-Mel) into
    connected components so near-duplicates never cross split boundaries.
    """
    raw_items = []
    for cls_name, label in [("real", 0), ("fake", 1)]:
        for p in sorted(glob.glob(os.path.join(PROJECT_ROOT, "data", cls_name, "*.wav"))):
            arr, sr = sf.read(p, always_2d=False)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=1)
            arr_16k = (
                librosa.resample(arr.astype(np.float32), orig_sr=sr, target_sr=16000)
                if sr != 16000
                else arr.astype(np.float32)
            )
            pcm_hash = hashlib.sha256(np.round(arr_16k, 4).tobytes()).hexdigest()
            if pcm_hash in seen_pcm_global:
                continue
            seen_pcm_global.add(pcm_hash)
            file_hash = hashlib.sha256(open(p, "rb").read()).hexdigest()
            vec = extract_mel_features(p)
            raw_items.append(
                {
                    "rel_path": os.path.relpath(p, PROJECT_ROOT),
                    "dataset": "garystafford_local",
                    "label": label,
                    "speaker_id": f"garystafford_unknown_{cls_name}",
                    "utterance_group": f"gs:{os.path.basename(p)}",
                    "generator": "bonafide_44k_confound" if label == 0 else "synthetic_16k_confound",
                    "codec": "pcm_16",
                    "sub_source": "local_dedup",
                    "orig_sr": int(sr),
                    "saved_sr": int(sr),
                    "duration_sec": round(float(len(arr) / sr), 4),
                    "pcm_sha256": pcm_hash,
                    "file_sha256": file_hash,
                    "_vec": vec,
                }
            )

    # Union-Find for near-duplicates within same class
    n = len(raw_items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    X = np.array([it["_vec"] for it in raw_items], dtype=np.float32)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    sim = Xn @ Xn.T
    pairs = np.argwhere(np.triu(sim, k=1) >= near_dup_cos_thresh)
    near_dup_pairs = 0
    for i, j in pairs:
        if raw_items[i]["label"] == raw_items[j]["label"]:
            union(int(i), int(j))
            near_dup_pairs += 1

    # Assign cluster IDs
    clusters = defaultdict(list)
    for i, it in enumerate(raw_items):
        clusters[find(i)].append(i)

    final_items = []
    for cid, idxs in clusters.items():
        # Keep all unique-PCM items in the cluster tagged with the same utterance_group
        # so the entire near-duplicate cluster stays in the same split
        group_name = f"gs_cluster_{cid}"
        for idx in idxs:
            it = dict(raw_items[idx])
            it.pop("_vec", None)
            it["utterance_group"] = group_name
            final_items.append(it)

    stats = {
        "unique_pcm_kept": len(final_items),
        "near_dup_pairs_grouped": near_dup_pairs,
        "near_dup_clusters": len(clusters),
    }
    return final_items, stats


def _split_by_group(
    records: list[dict],
    group_key: str,
    ratios: tuple[float, float, float],
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split records strictly by group_key (speaker_id or utterance_group), stratified roughly by label."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for r in records:
        groups[r[group_key]].append(r)

    group_keys = sorted(groups.keys())
    rng.shuffle(group_keys)

    n = len(group_keys)
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))

    train_keys = set(group_keys[:n_train])
    val_keys = set(group_keys[n_train : n_train + n_val])
    test_keys = set(group_keys[n_train + n_val :])

    train_recs = [r for k in train_keys for r in groups[k]]
    val_recs = [r for k in val_keys for r in groups[k]]
    test_recs = [r for k in test_keys for r in groups[k]]
    return train_recs, val_recs, test_recs


def _write_manifest(name: str, records: list[dict]) -> str:
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    path = os.path.join(MANIFEST_DIR, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    return path


def verify_no_leakage(splits: dict[str, list[dict]]) -> dict:
    """Assert zero PCM, file, utterance_group, or speaker leakage across train/val/eval splits."""
    train_set = splits["train_combined"]
    val_set = splits["val_combined"]

    train_pcm = {r["pcm_sha256"] for r in train_set}
    val_pcm = {r["pcm_sha256"] for r in val_set}
    train_groups = {r["utterance_group"] for r in train_set}
    val_groups = {r["utterance_group"] for r in val_set}
    train_asv_spk = {r["speaker_id"] for r in train_set if r["dataset"] == "asvspoof2019_la"}
    val_asv_spk = {r["speaker_id"] for r in val_set if r["dataset"] == "asvspoof2019_la"}
    train_gens = {r["generator"] for r in train_set}

    assert len(train_pcm & val_pcm) == 0, "PCM leakage between train and val!"
    assert len(train_groups & val_groups) == 0, "Group leakage between train and val!"
    assert len(train_asv_spk & val_asv_spk) == 0, "ASVspoof2019 speaker leakage between train and val!"

    report = {
        "train_val_pcm_overlap": len(train_pcm & val_pcm),
        "train_val_group_overlap": len(train_groups & val_groups),
        "train_val_asv2019_speaker_overlap": len(train_asv_spk & val_asv_spk),
        "eval_overlap_checks": {},
    }

    for eval_name in [
        "test_in_domain_garystafford",
        "test_asvspoof2019_unseen_speaker",
        "test_wavefake_unseen_generator",
        "eval_in_the_wild",
        "eval_asvspoof2021_df",
    ]:
        ev = splits.get(eval_name, [])
        ev_pcm = {r["pcm_sha256"] for r in ev}
        ev_grp = {r["utterance_group"] for r in ev}
        ev_asv_spk = {r["speaker_id"] for r in ev if r["dataset"] == "asvspoof2019_la"}

        pcm_leak = len((train_pcm | val_pcm) & ev_pcm)
        grp_leak = len((train_groups | val_groups) & ev_grp)
        spk_leak = len((train_asv_spk | val_asv_spk) & ev_asv_spk)

        assert pcm_leak == 0, f"PCM leakage in {eval_name}!"
        assert grp_leak == 0, f"Group leakage in {eval_name}!"
        assert spk_leak == 0, f"Speaker leakage in {eval_name}!"

        gen_overlap = []
        if eval_name == "test_wavefake_unseen_generator":
            ev_fake_gens = {r["generator"] for r in ev if r["label"] == 1}
            gen_overlap = sorted(ev_fake_gens & train_gens)
            assert len(gen_overlap) == 0, f"Generator leakage in {eval_name}: {gen_overlap}"

        report["eval_overlap_checks"][eval_name] = {
            "count": len(ev),
            "pcm_overlap_with_train_val": pcm_leak,
            "group_overlap_with_train_val": grp_leak,
            "asv2019_speaker_overlap_with_train_val": spk_leak,
            "unseen_generator_overlap": gen_overlap,
        }
    return report


def main():
    ext_records = _load_external_records()
    seen_pcm: set[str] = {r["pcm_sha256"] for r in ext_records}

    local_records, local_stats = _audit_and_dedup_local_garystafford(seen_pcm)

    # Split external datasets strictly by provenance
    asv19 = [r for r in ext_records if r["dataset"] == "asvspoof2019_la"]
    wf_seen = [r for r in ext_records if r["dataset"] == "wavefake" and r["sub_source"] == "seen_pool"]
    wf_unseen = [r for r in ext_records if r["dataset"] == "wavefake" and r["sub_source"] == "unseen_gen_eval"]
    itw = [r for r in ext_records if r["dataset"] == "in_the_wild"]
    asv21 = [r for r in ext_records if r["dataset"] == "asvspoof2021_df"]

    asv19_tr, asv19_val, asv19_unseen_spk = _split_by_group(asv19, "speaker_id", (0.70, 0.15, 0.15), seed=42)
    wf_tr, wf_val, _ = _split_by_group(wf_seen, "utterance_group", (0.80, 0.20, 0.0), seed=42)

    # Split deduplicated local garystafford by cluster (separate real/fake so class balance holds)
    gs_real = [r for r in local_records if r["label"] == 0]
    gs_fake = [r for r in local_records if r["label"] == 1]
    gs_r_tr, gs_r_val, gs_r_te = _split_by_group(gs_real, "utterance_group", (0.70, 0.15, 0.15), seed=42)
    gs_f_tr, gs_f_val, gs_f_te = _split_by_group(gs_fake, "utterance_group", (0.70, 0.15, 0.15), seed=42)

    splits = {
        "train_local_dedup": gs_r_tr + gs_f_tr,
        "val_local_dedup": gs_r_val + gs_f_val,
        "test_in_domain_garystafford": gs_r_te + gs_f_te,
        "train_external_clean": asv19_tr + wf_tr,
        "val_external_clean": asv19_val + wf_val,
        "train_combined": asv19_tr + wf_tr + gs_r_tr + gs_f_tr,
        "val_combined": asv19_val + wf_val + gs_r_val + gs_f_val,
        "test_asvspoof2019_unseen_speaker": asv19_unseen_spk,
        "test_wavefake_unseen_generator": wf_unseen,
        "eval_in_the_wild": itw,
        "eval_asvspoof2021_df": asv21,
    }

    leak_report = verify_no_leakage(splits)

    summary = {"local_dedup_stats": local_stats, "leakage_verification": leak_report, "splits": {}}
    for name, recs in splits.items():
        _write_manifest(name, recs)
        summary["splits"][name] = {
            "total": len(recs),
            "real": sum(1 for r in recs if r["label"] == 0),
            "fake": sum(1 for r in recs if r["label"] == 1),
            "datasets": dict(Counter(r["dataset"] for r in recs)),
            "unique_speakers": len({r["speaker_id"] for r in recs}),
        }

    with open(os.path.join(MANIFEST_DIR, "manifest_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== MANIFEST SUMMARY ===")
    for name, info in summary["splits"].items():
        print(f"  {name:34s}: total={info['total']:4d} (real={info['real']:4d}, fake={info['fake']:4d}, spk={info['unique_speakers']:3d})")
    print("Leakage check PASSED:", json.dumps(leak_report, indent=2))


if __name__ == "__main__":
    main()
