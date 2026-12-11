import argparse
import hashlib
import io
import json
import os
import shutil
import tempfile
import time
from collections import Counter, defaultdict

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTERNAL_DIR = os.path.join(PROJECT_ROOT, "data", "external")
MAX_EXTERNAL_BYTES = 800 * 1024 * 1024  # 800 MB strict budget


def check_disk_budget(min_free_gb: float = 1.2) -> None:
    """Ensure sufficient free disk space and stay under the 800 MB external data cap."""
    usage = shutil.disk_usage(PROJECT_ROOT)
    free_gb = usage.free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(f"Low disk space ({free_gb:.2f} GiB free < {min_free_gb:.2f} GiB minimum).")

    if os.path.isdir(EXTERNAL_DIR):
        ext_bytes = sum(
            os.path.getsize(os.path.join(r, fn))
            for r, _, files in os.walk(EXTERNAL_DIR)
            for fn in files
        )
        if ext_bytes >= MAX_EXTERNAL_BYTES:
            raise RuntimeError(
                f"External dataset folder ({ext_bytes / (1024**2):.1f} MB) reached 800 MB cap."
            )


def _download_with_retry(repo_id: str, filename: str, local_dir: str, retries: int = 3) -> str:
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            return hf_hub_download(
                repo_id, filename, repo_type="dataset", local_dir=local_dir
            )
        except Exception as exc:
            last_exc = exc
            print(f"  [retry {attempt}/{retries}] {filename} failed: {type(exc).__name__}: {exc}")
            time.sleep(3 * attempt)
    raise RuntimeError(f"Failed downloading {repo_id}/{filename} after {retries} retries: {last_exc}") from last_exc


def _decode_and_save_flac(raw_bytes: bytes, out_path: str, target_sr: int = 16000) -> dict | None:
    """Decode audio bytes, convert to 16 kHz mono float32, save as compact FLAC, and return audio metadata."""
    try:
        arr, sr = sf.read(io.BytesIO(raw_bytes), always_2d=False)
    except Exception:
        return None

    if arr is None or len(arr) == 0:
        return None
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    arr = arr.astype(np.float32)

    if sr != target_sr:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr).astype(np.float32)

    if len(arr) < int(0.5 * target_sr):
        return None

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sf.write(out_path, arr, target_sr, format="FLAC", subtype="PCM_16")

    pcm_hash = hashlib.sha256(np.round(arr, 4).tobytes()).hexdigest()
    file_hash = hashlib.sha256(open(out_path, "rb").read()).hexdigest()
    return {
        "orig_sr": int(sr),
        "saved_sr": int(target_sr),
        "duration_sec": round(float(len(arr) / target_sr), 4),
        "pcm_sha256": pcm_hash,
        "file_sha256": file_hash,
    }


def _save_dataset_meta(dataset_key: str, records: list[dict]) -> str:
    meta_file = os.path.join(EXTERNAL_DIR, f"meta_{dataset_key}.jsonl")
    with open(meta_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return meta_file


def _load_dataset_meta(dataset_key: str) -> list[dict] | None:
    meta_file = os.path.join(EXTERNAL_DIR, f"meta_{dataset_key}.jsonl")
    if not os.path.exists(meta_file):
        return None
    records = []
    with open(meta_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records if records else None


def ingest_speech_benchmark_repo(
    repo_id: str,
    dataset_key: str,
    shard_indices: list[int],
    target_real: int,
    target_fake: int,
    seed: int = 42,
    force: bool = False,
) -> list[dict]:
    """Download selected parquet shards one-at-a-time into temp dir, extract balanced 16 kHz FLACs."""
    if not force:
        cached = _load_dataset_meta(dataset_key)
        if cached is not None:
            print(f"[{dataset_key}] Loaded {len(cached)} existing records from meta_{dataset_key}.jsonl")
            return cached

    api = HfApi()
    shards = sorted(
        f
        for f in api.list_repo_files(repo_id, repo_type="dataset")
        if f.endswith(".parquet") and "labels" not in f
    )

    out_dir = os.path.join(EXTERNAL_DIR, dataset_key)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    records: list[dict] = []
    seen_pcm: set[str] = set()
    real_count = 0
    fake_count = 0
    rng = np.random.default_rng(seed)

    for idx in shard_indices:
        if real_count >= target_real and fake_count >= target_fake:
            break
        if idx >= len(shards):
            continue

        check_disk_budget()
        shard_name = shards[idx]
        print(f"[{dataset_key}] Downloading shard {shard_name}...")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                shard_path = _download_with_retry(repo_id, shard_name, local_dir=tmp)
                df = pd.read_parquet(shard_path)

                order = rng.permutation(len(df))
                for row_idx in order:
                    if real_count >= target_real and fake_count >= target_fake:
                        break
                    row = df.iloc[int(row_idx)]
                    label = int(row["label"])
                    if label == 0 and real_count >= target_real:
                        continue
                    if label == 1 and fake_count >= target_fake:
                        continue

                    notes = {}
                    if "notes" in df.columns and isinstance(row["notes"], str):
                        try:
                            notes = json.loads(row["notes"])
                        except json.JSONDecodeError:
                            notes = {}

                    audio_obj = row["audio"]
                    raw_bytes = audio_obj["bytes"] if isinstance(audio_obj, dict) else None
                    if not raw_bytes:
                        continue

                    utt_id = str(
                        notes.get("utterance_id")
                        or os.path.splitext(str(row.get("path", f"{idx}_{row_idx}")))[0]
                    )
                    speaker_id = str(
                        notes.get("speaker_id") or notes.get("speaker") or f"{dataset_key}_unk_{row_idx}"
                    )
                    generator = str(
                        notes.get("attack_id")
                        or notes.get("vocoder")
                        or ("bonafide" if label == 0 else dataset_key)
                    )
                    codec = str(notes.get("codec") or "unknown")
                    sub_source = str(notes.get("source") or dataset_key)

                    cls_name = "real" if label == 0 else "fake"
                    rel_path = os.path.join("data", "external", dataset_key, cls_name, f"{utt_id}.flac")
                    abs_path = os.path.join(PROJECT_ROOT, rel_path)

                    meta = _decode_and_save_flac(raw_bytes, abs_path, target_sr=16000)
                    if meta is None:
                        continue

                    if meta["pcm_sha256"] in seen_pcm:
                        os.remove(abs_path)
                        continue
                    seen_pcm.add(meta["pcm_sha256"])

                    if label == 0:
                        real_count += 1
                    else:
                        fake_count += 1

                    records.append(
                        {
                            "rel_path": rel_path,
                            "dataset": dataset_key,
                            "label": label,
                            "speaker_id": f"{dataset_key}:{speaker_id}",
                            "utterance_group": f"{dataset_key}:{utt_id}",
                            "generator": generator,
                            "codec": codec,
                            "sub_source": sub_source,
                            **meta,
                        }
                    )
        except Exception as exc:
            print(f"[{dataset_key}] Warning: skipping shard {shard_name} due to error: {exc}")
            continue

        print(f"[{dataset_key}] Progress -> real={real_count}/{target_real}, fake={fake_count}/{target_fake}")

    _save_dataset_meta(dataset_key, records)
    return records


def ingest_wavefake_subset(
    partition_indices: list[int],
    seed: int = 42,
    force: bool = False,
) -> list[dict]:
    """Extract balanced WaveFake subset preserving audio_id and WF1..WF7 generator tags."""
    dataset_key = "wavefake"
    if not force:
        cached = _load_dataset_meta(dataset_key)
        if cached is not None:
            print(f"[wavefake] Loaded {len(cached)} existing records from meta_wavefake.jsonl")
            return cached

    repo_id = "ajaykarthick/wavefake-audio"
    api = HfApi()
    shards = sorted(
        f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet")
    )
    out_dir = os.path.join(EXTERNAL_DIR, dataset_key)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(seed)
    records: list[dict] = []
    seen_pcm: set[str] = set()

    for part_num in partition_indices:
        target_shard = f"data/partition{part_num}-00000-of-00001.parquet"
        if target_shard not in shards:
            continue
        check_disk_budget()
        print(f"[wavefake] Downloading {target_shard}...")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                shard_path = _download_with_retry(repo_id, target_shard, local_dir=tmp)
                df = pd.read_parquet(shard_path)

                audio_ids = sorted(df["audio_id"].unique().tolist())
                rng.shuffle(audio_ids)
                unseen_cutoff = max(1, int(0.2 * len(audio_ids)))
                unseen_ids = set(audio_ids[:unseen_cutoff])
                seen_gens = ["WF1", "WF2", "WF3", "WF4", "WF5"]

                by_aid = defaultdict(dict)
                for _, row in df.iterrows():
                    by_aid[str(row["audio_id"])][str(row["real_or_fake"])] = row["audio"]["bytes"]

                for aid_idx, aid in enumerate(audio_ids):
                    items = by_aid[aid]
                    if "R" not in items:
                        continue

                    if aid in unseen_ids:
                        chosen = [("R", 0), ("WF6", 1), ("WF7", 1)]
                        split_hint = "unseen_gen_eval"
                    else:
                        gen_pick = seen_gens[aid_idx % len(seen_gens)]
                        chosen = [("R", 0), (gen_pick, 1)]
                        split_hint = "seen_pool"

                    for gen_tag, label in chosen:
                        if gen_tag not in items:
                            continue
                        cls_name = "real" if label == 0 else "fake"
                        rel_path = os.path.join("data", "external", "wavefake", cls_name, f"{aid}_{gen_tag}.flac")
                        abs_path = os.path.join(PROJECT_ROOT, rel_path)
                        meta = _decode_and_save_flac(items[gen_tag], abs_path, target_sr=16000)
                        if meta is None:
                            continue
                        if meta["pcm_sha256"] in seen_pcm:
                            os.remove(abs_path)
                            continue
                        seen_pcm.add(meta["pcm_sha256"])

                        records.append(
                            {
                                "rel_path": rel_path,
                                "dataset": "wavefake",
                                "label": label,
                                "speaker_id": "wavefake:LJSpeech",
                                "utterance_group": f"wavefake:{aid}",
                                "generator": "LJSpeech_real" if label == 0 else f"WaveFake_{gen_tag}",
                                "codec": "nocodec",
                                "sub_source": split_hint,
                                **meta,
                            }
                        )
        except Exception as exc:
            print(f"[wavefake] Warning: skipping {target_shard} due to error: {exc}")
            continue

        print(f"[wavefake] Total extracted so far: {len(records)} clips")

    _save_dataset_meta(dataset_key, records)
    return records


def main():
    parser = argparse.ArgumentParser(description="Ingest balanced external audio subsets within disk budget.")
    parser.add_argument("--force", action="store_true", help="Re-run all dataset ingestions.")
    args = parser.parse_args()

    os.makedirs(EXTERNAL_DIR, exist_ok=True)
    all_records: list[dict] = []

    all_records.extend(
        ingest_speech_benchmark_repo(
            repo_id="SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA",
            dataset_key="asvspoof2019_la",
            shard_indices=[0],
            target_real=850,
            target_fake=850,
            seed=42,
            force=args.force,
        )
    )

    all_records.extend(
        ingest_wavefake_subset(
            partition_indices=[0, 1, 2, 3],
            seed=42,
            force=args.force,
        )
    )

    all_records.extend(
        ingest_speech_benchmark_repo(
            repo_id="SpeechAntiSpoofingBenchmarks/InTheWild",
            dataset_key="in_the_wild",
            shard_indices=[0],
            target_real=600,
            target_fake=600,
            seed=101,
            force=args.force,
        )
    )

    all_records.extend(
        ingest_speech_benchmark_repo(
            repo_id="SpeechAntiSpoofingBenchmarks/ASVspoof2021_DF",
            dataset_key="asvspoof2021_df",
            shard_indices=[0, 1],
            target_real=550,
            target_fake=550,
            seed=202,
            force=args.force,
        )
    )

    meta_path = os.path.join(EXTERNAL_DIR, "metadata.jsonl")
    with open(meta_path, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec) + "\n")

    ext_bytes = sum(
        os.path.getsize(os.path.join(r, fn))
        for r, _, files in os.walk(EXTERNAL_DIR)
        for fn in files
    )
    print(f"\nSaved {len(all_records)} external records to {meta_path}")
    print(f"Total data/external/ footprint: {ext_bytes / (1024**2):.2f} MB (budget: 800 MB)")
    by_ds = Counter((r["dataset"], r["label"]) for r in all_records)
    print("Dataset label counts:", dict(by_ds))


if __name__ == "__main__":
    main()
