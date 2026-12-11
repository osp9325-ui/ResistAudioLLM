import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from typing import Any, Iterator

ALLOWED_EXTENSIONS = {"wav", "mp3", "flac"}
MAX_AUDIO_BYTES = 50 * 1024 * 1024  # 50 MB limit


def validate_audio_upload(filename: str, raw_bytes: bytes, max_bytes: int = MAX_AUDIO_BYTES) -> str:
    """
    Validate uploaded/recorded audio filename extension and byte payload.

    Returns normalized lowercase extension with leading dot (e.g. '.wav').
    Raises ValueError on invalid format, empty data, or size limit violation.
    """
    if not filename or "." not in filename:
        raise ValueError("Missing file extension. Supported formats: .wav, .mp3, .flac.")

    ext = filename.rsplit(".", 1)[-1].strip().lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '.{ext}'. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    if not raw_bytes:
        raise ValueError("Uploaded audio file is empty (0 bytes).")

    if len(raw_bytes) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        actual_mb = len(raw_bytes) / (1024 * 1024)
        raise ValueError(
            f"Audio file ({actual_mb:.1f} MB) exceeds the {max_mb:.0f} MB local processing limit."
        )

    return f".{ext}"


def compute_bytes_sha256(raw_bytes: bytes) -> str:
    """Compute SHA-256 hex digest for an in-memory byte buffer."""
    return hashlib.sha256(raw_bytes).hexdigest()


def compute_file_sha256(file_path: str) -> str:
    """Compute SHA-256 hex digest for a file on disk."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def ephemeral_temp_file(
    raw_bytes: bytes,
    suffix: str = ".wav",
    purge_status: dict[str, Any] | None = None,
) -> Iterator[str]:
    """
    Context manager creating an OS temporary audio file and guaranteeing
    best-effort zero-fill (up to 4,096 leading bytes) + unlink() on exit.
    """
    fd, temp_path = tempfile.mkstemp(prefix="resistaudio_", suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as tmp_f:
            tmp_f.write(raw_bytes)
            tmp_f.flush()

        if purge_status is not None:
            purge_status.update(
                {
                    "temp_path_created": True,
                    "purged": False,
                    "zero_filled_bytes": 0,
                }
            )

        yield temp_path
    finally:
        zero_filled = 0
        if os.path.exists(temp_path):
            try:
                file_size = os.path.getsize(temp_path)
                zero_len = min(file_size, 4096)
                if zero_len > 0:
                    with open(temp_path, "r+b") as f:
                        f.write(b"\x00" * zero_len)
                        f.flush()
                    zero_filled = zero_len
            except OSError:
                pass
            finally:
                try:
                    os.unlink(temp_path)
                except FileNotFoundError:
                    pass

        if purge_status is not None:
            purge_status.update(
                {
                    "purged": not os.path.exists(temp_path),
                    "zero_filled_bytes": zero_filled,
                }
            )


def load_eval_metrics(metrics_path: str) -> dict[str, Any] | None:
    """Load persisted evaluation metrics JSON if present and valid."""
    if not os.path.exists(metrics_path):
        return None
    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None
