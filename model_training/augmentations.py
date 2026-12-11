import numpy as np
import librosa
from scipy.signal import fftconvolve


def augment_waveform(y: np.ndarray, sr: int = 16000, rng: np.random.Generator | None = None) -> np.ndarray:
    """
    Apply randomized, realistic speech degradations for training-time robustness:
      1. Random gain scaling (0.35x to 1.15x)
      2. Resampling / bandwidth bottleneck (8 kHz or 11.025 kHz / 12 kHz -> 16 kHz)
      3. Additive white/pink-colored noise at 12-28 dB SNR
      4. Mild synthetic room reverberation (exponential decay RIR)
      5. Lossy mu-law-like companding / quantization distortion
    """
    if rng is None:
        rng = np.random.default_rng()

    out = y.astype(np.float32, copy=True)
    if len(out) == 0:
        return out

    # 1. Random gain
    if rng.random() < 0.7:
        gain = float(rng.uniform(0.35, 1.15))
        out = np.clip(out * gain, -1.0, 1.0)

    # 2. Bandwidth / resampling distortion (simulates telephony & low-rate codecs)
    if rng.random() < 0.45:
        low_sr = int(rng.choice([8000, 11025, 12000]))
        down = librosa.resample(out, orig_sr=sr, target_sr=low_sr)
        out = librosa.resample(down, orig_sr=low_sr, target_sr=sr).astype(np.float32)

    # 3. Synthetic room reverberation
    if rng.random() < 0.35:
        rt60 = float(rng.uniform(0.08, 0.30))
        rir_len = max(64, int(rt60 * sr))
        t = np.arange(rir_len, dtype=np.float32) / float(sr)
        decay = np.exp(-6.91 * t / rt60)
        rir = rng.normal(0.0, 1.0, size=rir_len).astype(np.float32) * decay
        rir[0] = 1.0
        rir /= np.sqrt(np.sum(rir ** 2)) + 1e-8
        wet = fftconvolve(out, rir, mode="full")[: len(out)].astype(np.float32)
        mix = float(rng.uniform(0.15, 0.45))
        out = (1.0 - mix) * out + mix * wet

    # 4. Additive noise (white or simple 1/f-filtered)
    if rng.random() < 0.55:
        snr_db = float(rng.uniform(12.0, 28.0))
        sig_rms = float(np.sqrt(np.mean(out ** 2))) + 1e-8
        noise = rng.normal(0.0, 1.0, size=len(out)).astype(np.float32)
        if rng.random() < 0.5:
            # Simple low-pass / pink-ish tilt via moving average
            noise = np.convolve(noise, np.ones(4, dtype=np.float32) / 4.0, mode="same")
        noise_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-8
        target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        out = out + noise * (target_noise_rms / noise_rms)

    # 5. Companding / codec quantization simulation (8-bit mu-law roundtrip)
    if rng.random() < 0.35:
        mu = 255.0
        clipped = np.clip(out, -1.0, 1.0)
        comp = np.sign(clipped) * np.log1p(mu * np.abs(clipped)) / np.log1p(mu)
        quant = np.round(comp * 127.0) / 127.0
        out = (np.sign(quant) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quant) - 1.0)).astype(np.float32)

    peak = float(np.max(np.abs(out)))
    if peak > 1.0:
        out = out / peak
    return out.astype(np.float32)
