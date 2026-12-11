import glob
import os
import sys
import unittest

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dsp.features import extract_forensic_bundle, extract_mel_features
from models.encoder import (
    AudioDeepfakeClassifier,
    load_classifier,
    predict_deepfake_probability,
    predict_from_features,
)
from utils.helpers import (
    MAX_AUDIO_BYTES,
    compute_bytes_sha256,
    ephemeral_temp_file,
    load_eval_metrics,
    validate_audio_upload,
)


class TestPrivacyAndValidation(unittest.TestCase):
    def test_validate_audio_upload_accepts_supported_formats(self):
        self.assertEqual(validate_audio_upload("clip.wav", b"RIFF1234"), ".wav")
        self.assertEqual(validate_audio_upload("VOICE.MP3", b"ID3abc"), ".mp3")
        self.assertEqual(validate_audio_upload("sample.flac", b"fLaC123"), ".flac")

    def test_validate_audio_upload_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            validate_audio_upload("no_extension", b"1234")
        with self.assertRaises(ValueError):
            validate_audio_upload("script.exe", b"MZ123")
        with self.assertRaises(ValueError):
            validate_audio_upload("empty.wav", b"")
        with self.assertRaises(ValueError):
            validate_audio_upload("huge.wav", b"x" * 16, max_bytes=8)

    def test_ephemeral_temp_file_cleans_up_on_success_and_error(self):
        payload = b"RIFF" + b"\xab" * 2048
        purge_ok = {}
        seen_path = None
        with ephemeral_temp_file(payload, suffix=".wav", purge_status=purge_ok) as tmp_path:
            seen_path = tmp_path
            self.assertTrue(os.path.exists(tmp_path))
            with open(tmp_path, "rb") as f:
                self.assertEqual(f.read(), payload)

        self.assertFalse(os.path.exists(seen_path))
        self.assertTrue(purge_ok["purged"])
        self.assertEqual(purge_ok["zero_filled_bytes"], len(payload))

        purge_err = {}
        errored_path = None
        with self.assertRaises(RuntimeError):
            with ephemeral_temp_file(payload, suffix=".wav", purge_status=purge_err) as tmp_path:
                errored_path = tmp_path
                self.assertTrue(os.path.exists(tmp_path))
                raise RuntimeError("Simulated mid-pipeline crash")

        self.assertFalse(os.path.exists(errored_path))
        self.assertTrue(purge_err["purged"])
        self.assertEqual(purge_err["zero_filled_bytes"], len(payload))


class TestDSPAndClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.weights_path, cls.sha256 = load_classifier()

    def test_parameter_count_preserved(self):
        param_count = sum(p.numel() for p in self.model.parameters())
        self.assertEqual(param_count, 49409)
        self.assertIsInstance(self.model, AudioDeepfakeClassifier)

    def test_single_pass_bundle_matches_extract_mel_features(self):
        real_files = sorted(glob.glob(os.path.join(PROJECT_ROOT, "data", "test", "real", "*.wav")))
        self.assertTrue(len(real_files) > 0, "Expected at least one local real test clip.")
        sample = real_files[0]

        vec_ref = extract_mel_features(sample)
        bundle = extract_forensic_bundle(sample)

        self.assertEqual(vec_ref.shape, (384,))
        self.assertTrue(np.allclose(vec_ref, bundle["features_384"], atol=1e-6))
        self.assertEqual(bundle["log_mel"].shape[0], 128)
        self.assertEqual(bundle["mfccs"].shape[0], 13)
        self.assertGreater(bundle["duration_sec"], 0.0)

    def test_corrupted_audio_raises_error_instead_of_silent_fallback(self):
        corrupt_bytes = b"not-a-valid-wav-file-header-0000"
        with ephemeral_temp_file(corrupt_bytes, suffix=".wav") as tmp_path:
            with self.assertRaises(ValueError):
                extract_forensic_bundle(tmp_path)
            with self.assertRaises(RuntimeError):
                predict_deepfake_probability(tmp_path, weights_path=self.weights_path)

    def test_real_and_synthetic_test_samples(self):
        real_sample = sorted(glob.glob(os.path.join(PROJECT_ROOT, "data", "test", "real", "*.wav")))[0]
        fake_sample = sorted(glob.glob(os.path.join(PROJECT_ROOT, "data", "test", "fake", "*.wav")))[0]

        real_bundle = extract_forensic_bundle(real_sample)
        fake_bundle = extract_forensic_bundle(fake_sample)

        p_real_clip = predict_from_features(real_bundle["features_384"], self.model)
        p_fake_clip = predict_from_features(fake_bundle["features_384"], self.model)

        self.assertGreaterEqual(p_real_clip, 0.0)
        self.assertLessEqual(p_real_clip, 1.0)
        self.assertGreaterEqual(p_fake_clip, 0.0)
        self.assertLessEqual(p_fake_clip, 1.0)
        self.assertLess(p_real_clip, 0.5)
        self.assertGreaterEqual(p_fake_clip, 0.5)

    def test_eval_metrics_json_matches_deployed_checkpoint(self):
        metrics_path = os.path.join(PROJECT_ROOT, "models", "eval_metrics.json")
        data = load_eval_metrics(metrics_path)
        self.assertIsNotNone(data)
        self.assertEqual(data["deployed_checkpoint"]["checkpoint_sha256"], self.sha256)
        self.assertEqual(data["deployed_checkpoint"]["parameter_count"], 49409)


if __name__ == "__main__":
    unittest.main(verbosity=2)
