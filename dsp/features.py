import numpy as np
import librosa


def _compute_log_mel_and_384(y: np.ndarray, sr: int = 16000, n_mels: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Compute 128-band dB Log-Mel spectrogram and its 384-D [mean, std, max] summary vector."""
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)

    mean_feat = np.mean(log_mel, axis=1)
    std_feat = np.std(log_mel, axis=1)
    max_feat = np.max(log_mel, axis=1)

    features = np.concatenate([mean_feat, std_feat, max_feat])
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return log_mel, features


def extract_mel_features(audio_path: str, sr: int = 16000, n_mels: int = 128) -> np.ndarray:
    """
    Extract log-mel spectrogram summary features (mean, std, max) from an audio file.
    Output vector dimension: n_mels * 3 (384 for n_mels=128).
    """
    y, sr = librosa.load(audio_path, sr=sr, duration=10.0)
    if len(y) == 0:
        raise ValueError("Decoded audio contains zero samples.")

    _, features = _compute_log_mel_and_384(y, sr=sr, n_mels=n_mels)
    return features


def extract_forensic_bundle(
    audio_path: str,
    sr: int = 16000,
    n_mels: int = 128,
    n_mfcc: int = 13,
) -> dict:
    """
    Single-pass DSP extraction producing:
      - 384-D classifier input vector (identical to extract_mel_features)
      - Waveform array & sample rate (up to 10.0 s at 16 kHz mono)
      - 128-band Log-Mel spectrogram (dB)
      - 13-coefficient MFCC matrix
      - Measured acoustic descriptors (centroid, flatness, ZCR, 85% rolloff, RMS, peak, SNR est.)
    """
    try:
        y, loaded_sr = librosa.load(audio_path, sr=sr, duration=10.0)
    except Exception as exc:
        raise ValueError(f"Unable to decode audio file: {exc}") from exc

    if y is None or len(y) == 0:
        raise ValueError("Decoded audio contains zero samples.")

    if not np.all(np.isfinite(y)):
        raise ValueError("Decoded audio contains non-finite (NaN/Inf) samples.")

    log_mel, features_384 = _compute_log_mel_and_384(y, sr=loaded_sr, n_mels=n_mels)
    mfccs = librosa.feature.mfcc(S=log_mel, sr=loaded_sr, n_mfcc=n_mfcc)

    stft_mag = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(S=stft_mag, sr=loaded_sr)))
    spectral_flatness = float(np.mean(librosa.feature.spectral_flatness(S=stft_mag)))
    spectral_rolloff = float(
        np.mean(librosa.feature.spectral_rolloff(S=stft_mag, sr=loaded_sr, roll_percent=0.85))
    )
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))

    frame_rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    rms_energy = float(np.sqrt(np.mean(np.square(y))))
    peak_amp = float(np.max(np.abs(y)))
    clipping_ratio = float(np.mean(np.abs(y) >= 0.99))
    silence_ratio = float(np.mean(frame_rms < 0.01)) if len(frame_rms) > 0 else 0.0

    # Estimated dynamic range / noise-floor SNR across frames (95th vs 10th percentile RMS)
    if len(frame_rms) >= 5:
        signal_floor = float(np.percentile(frame_rms, 95))
        noise_floor = max(float(np.percentile(frame_rms, 10)), 1e-7)
        est_snr_db = float(20.0 * np.log10(max(signal_floor, 1e-7) / noise_floor))
    else:
        est_snr_db = 0.0

    return {
        "waveform": y.astype(np.float32),
        "sample_rate": int(loaded_sr),
        "duration_sec": float(len(y) / loaded_sr),
        "log_mel": log_mel,
        "mfccs": mfccs,
        "features_384": features_384,
        "acoustic_metrics": {
            "duration_sec": round(float(len(y) / loaded_sr), 3),
            "sample_rate_hz": int(loaded_sr),
            "spectral_centroid_hz": round(spectral_centroid, 2),
            "spectral_flatness": round(spectral_flatness, 5),
            "spectral_rolloff_85_hz": round(spectral_rolloff, 2),
            "zero_crossing_rate": round(zcr, 5),
            "rms_energy": round(rms_energy, 5),
            "peak_amplitude": round(peak_amp, 5),
            "clipping_ratio_pct": round(clipping_ratio * 100.0, 2),
            "silence_ratio_pct": round(silence_ratio * 100.0, 2),
            "estimated_snr_db": round(est_snr_db, 2),
        },
    }
