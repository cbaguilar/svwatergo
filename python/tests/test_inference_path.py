from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from sklearn.decomposition import PCA
from sklearn.svm import SVC

from python.analytics.audio_inference import (
    _extract_embedding,
    _resolve_audio_model_path,
    _run_audio_inference_one,
)
from python.analytics.inference_service import _reconstruct_naive_linear
from python.ml.train.audio_pca_svm import predict_audio_pca_svm_from_bundle


class InferencePathTest(unittest.TestCase):
    def test_resolve_model_path_explicit_and_registry(self) -> None:
        explicit = _resolve_audio_model_path({"model_path": " /tmp/model.joblib "})
        self.assertEqual(explicit, Path("/tmp/model.joblib"))

        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "registry.json"
            reg_path.write_text(
                '{"models": {"demo": {"model_path": "/tmp/demo.joblib", "model_kind": "pca_svm"}}}',
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"ANALYTICS_AUDIO_MODEL_REGISTRY": str(reg_path)}):
                resolved = _resolve_audio_model_path({"model_id": "demo"})
                self.assertEqual(resolved, Path("/tmp/demo.joblib"))
                with self.assertRaises(ValueError):
                    _resolve_audio_model_path({"model_id": "missing"})

    def test_predict_audio_pca_svm_from_bundle_npz(self) -> None:
        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 12)).astype(np.float32)
        y = (X[:, 0] > 0).astype(int)
        pca = PCA(n_components=2, random_state=0).fit(X)
        svm = SVC(probability=True, random_state=0).fit(pca.transform(X), y)
        bundle = {
            "pca": pca,
            "svm": svm,
            "mel_shape": {"n_mels": 3, "n_frames": 4},
            "task": "binary",
            "y_meta": {"positive_label": "on"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "mel.npz"
            np.savez(npz_path, mel=rng.normal(size=(1, 3, 4)).astype(np.float32))
            out = predict_audio_pca_svm_from_bundle(bundle=bundle, mel_npz_path=npz_path)
        self.assertIn(out["predicted_index"], (0, 1))
        self.assertEqual(len(out["pca_projection"]), 2)
        self.assertIn("score_positive", out)
        self.assertEqual(out["mel_shape_used"], [3, 4])

    def test_extract_embedding_and_model_kind_errors(self) -> None:
        self.assertEqual(
            _extract_embedding({"pca_projection": [0.5, -0.25]}),
            {"dim": 2, "vector": [0.5, -0.25]},
        )
        self.assertEqual(_extract_embedding({}), {"dim": 0, "vector": []})
        with self.assertRaises(ValueError):
            _run_audio_inference_one(model_path=Path("x"), model_kind="unknown", wav_path=Path("a.wav"))

    def test_naive_linear_gap_reconstruction(self) -> None:
        points = [
            {"ts": 0, "value": 0.0},
            {"ts": 10, "value": None},
            {"ts": 20, "value": 10.0},
        ]
        out = _reconstruct_naive_linear(points, max_gap_seconds=30.0)
        self.assertEqual(out["n_reconstructed"], 1)
        self.assertAlmostEqual(out["points"][1]["value"], 5.0)
        self.assertTrue(out["points"][1]["reconstructed"])

        out2 = _reconstruct_naive_linear(points, max_gap_seconds=5.0)
        self.assertEqual(out2["n_reconstructed"], 0)


if __name__ == "__main__":
    unittest.main()
