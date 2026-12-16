from __future__ import annotations

import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

from python.analytics.audio_inference import (
    _detect_model_kind,
    _resolve_audio_model,
    _run_audio_inference_one,
)
from python.ml.audio.pann import predict_frozen_from_bundle


class _DummyScaler:
    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float32)


class _DummyClassifier:
    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.array([1], dtype=np.int64)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.array([[0.25, 0.75]], dtype=np.float64)


class _DummyPannBackend:
    sample_rate = 32000

    def extract_embedding_np(self, batch: np.ndarray) -> np.ndarray:
        return np.ones((batch.shape[0], 4), dtype=np.float32)


class AudioServingTest(unittest.TestCase):
    def test_resolve_registry_model_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "registry.json"
            model_path = Path(tmp) / "model.pt"
            model_path.write_bytes(b"placeholder")
            reg_path.write_text(
                json.dumps(
                    {
                        "models": {
                            "pann-demo": {
                                "model_path": str(model_path),
                                "model_kind": "pretrained_embedding_multitask",
                                "version": "v2",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"ANALYTICS_AUDIO_MODEL_REGISTRY": str(reg_path)}):
                resolved = _resolve_audio_model({"model_id": "pann-demo"})
            self.assertEqual(resolved["path"], model_path)
            self.assertEqual(resolved["model_kind"], "pretrained_embedding_multitask")
            self.assertEqual(resolved["version"], "v2")

    def test_detect_model_kind_from_joblib_contents(self) -> None:
        import joblib

        with tempfile.TemporaryDirectory() as tmp:
            pca_path = Path(tmp) / "pca.joblib"
            joblib.dump({"pca": object(), "svm": object()}, pca_path)
            self.assertEqual(_detect_model_kind(pca_path), "pca_svm")
            frozen_path = Path(tmp) / "frozen.joblib"
            joblib.dump({"scaler": object(), "classifier": object(), "backend": "panns"}, frozen_path)
            self.assertEqual(_detect_model_kind(frozen_path), "pretrained_embedding_frozen_head")

    def test_frozen_head_prediction_with_loaded_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "clip.wav"
            sr = 32000
            t = np.arange(sr // 10) / sr
            pcm16 = (np.zeros_like(t) * 32767).astype(np.int16)
            with wave.open(str(wav), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(pcm16.tobytes())
            bundle = {
                "scaler": _DummyScaler(),
                "classifier": _DummyClassifier(),
                "backend": "panns",
                "sample_rate": sr,
                "target_seconds": 0.1,
                "task": "binary",
                "target_col": "ropumprun_label",
                "y_meta": {"classes": ["off", "on"]},
            }
            out = predict_frozen_from_bundle(bundle=bundle, backend=_DummyPannBackend(), wav_path=wav)
            self.assertEqual(out["prediction_label"], "on")
            self.assertEqual(out["prediction_index"], 1)
            self.assertAlmostEqual(out["probabilities"]["on"], 0.75)
            self.assertEqual(out["task"], "binary")

    def test_unknown_model_kind_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _run_audio_inference_one(model_path=Path("x"), model_kind="unknown", wav_path=Path("a.wav"))


if __name__ == "__main__":
    unittest.main()
