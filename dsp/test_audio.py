import librosa
import numpy as np

print("✅ Librosa loaded successfully!")

sample_rate = 16000
duration = 3
dummy_audio = np.random.uniform(-1, 1, sample_rate * duration)

mfccs = librosa.feature.mfcc(y=dummy_audio, sr=sample_rate, n_mfcc=13)
print(f"✅ Generated dummy audio shape: {dummy_audio.shape}")
print(f"✅ Extracted MFCC feature shape: {mfccs.shape}")
