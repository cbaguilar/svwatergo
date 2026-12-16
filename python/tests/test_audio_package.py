from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from python.ml.audio.dataset import (
    attach_split_labels,
    coerce_audio_path_column,
    load_mels_from_manifest_rows,
)
from python.ml.audio.metrics import (
    apply_binary_threshold,
    binary_prf,
    classification_metrics,
    metrics_multilabel,
    predict_from_scores,
    tune_binary_threshold,
)
from python.ml.audio.pca_svm import (
    fit_audio_pca_svm,
    load_audio_pca_svm_bundle,
    predict_audio_pca_svm_from_bundle,
)
from python.ml.audio.preprocessing import cmvn_per_clip_per_freq, global_mel_norm, resize_mel_nearest
from python.ml.audio.targets import coerce_multilabel_target, coerce_target


class AudioMetricsTest(unittest.TestCase):
    def test_binary_prf_and_thresholding(self) -> None:
        y_true = np.array([0, 0, 1, 1, 1])
        scores = np.array([0.1, 0.4, 0.35, 0.8, 0.9])
        self.assertEqual(apply_binary_threshold(scores, 0.5).tolist(), [0, 0, 0, 1, 1])
        prf = binary_prf(y_true, apply_binary_threshold(scores, 0.5))
        self.assertAlmostEqual(prf["precision"], 1.0)
        self.assertAlmostEqual(prf["recall"], 2 / 3)
        tuned = tune_binary_threshold(y_true, scores, n_steps=51)
        self.assertGreaterEqual(tuned["f1"], 0.8)
        self.assertEqual(tuned["status"], "tuned")
        self.assertEqual(predict_from_scores(task="binary", y_score=scores, thresholds=[0.5]).tolist(), [0, 0, 0, 1, 1])

    def test_classification_and_multilabel_metrics(self) -> None:
        y_true = np.array([0, 1, 1, 0])
        y_pred = np.array([0, 1, 0, 0])
        metrics = classification_metrics(y_true, y_pred, np.array([0.1, 0.9, 0.7, 0.2]), task="binary")
        self.assertEqual(metrics["confusion_matrix"], [[2, 0], [1, 1]])
        self.assertIn("roc_auc", metrics)
        ml = metrics_multilabel(
            y_true=np.array([[1, 0], [0, 1]]),
            y_pred=np.array([[1, 0], [1, 1]]),
            y_score=np.array([[0.9, 0.1], [0.6, 0.8]]),
            class_names=["a", "b"],
        )
        self.assertAlmostEqual(ml["exact_match_accuracy"], 0.5)
        self.assertIn("a", ml["per_label"])


class AudioPreprocessingTest(unittest.TestCase):
    def test_resize_and_normalization(self) -> None:
        x = np.arange(12, dtype=np.float32).reshape(3, 4)
        resized = resize_mel_nearest(x, (5, 8))
        self.assertEqual(resized.shape, (5, 8))
        self.assertEqual(resized.dtype, np.float32)
        mel = np.random.default_rng(0).normal(size=(2, 3, 4)).astype(np.float32)
        cmvn = cmvn_per_clip_per_freq(mel)
        self.assertEqual(cmvn.shape, mel.shape)
        self.assertAlmostEqual(float(cmvn.mean(axis=2).max()), 0.0, places=4)
        g = global_mel_norm(mel, mean=1.0, std=2.0)
        self.assertEqual(g.shape, mel.shape)


class AudioDatasetAndTrainTest(unittest.TestCase):
    def test_dataset_helpers_split_and_targets(self) -> None:
        df = pd.DataFrame({"sample_id": ["a", "b"], "segment_path": ["x.wav", "y.wav"], "label": ["on", "off"]})
        out, split, source = attach_split_labels(
            df,
            split_manifest_df=pd.DataFrame({"sample_id": ["a", "b"], "split": ["train", "test"]}),
            split_col="split",
            dataset_id_col="sample_id",
            split_manifest_id_col="sample_id",
        )
        self.assertEqual(source, "manifest")
        self.assertEqual(out["__split"].tolist(), ["train", "test"])
        self.assertEqual(coerce_audio_path_column(df, "segment_path").tolist(), ["x.wav", "y.wav"])
        _, y, meta = coerce_target(df, target_col="label", task="binary", positive_label="on")
        self.assertEqual(y.tolist(), [1, 0])
        self.assertEqual(meta["positive_label"], "on")
        ml_df = pd.DataFrame({"a": [0.2, 1.0], "b": [0.4, 0.0]})
        _, yml, _ = coerce_multilabel_target(ml_df, target_cols=["a", "b"], positive_threshold=0.5)
        self.assertEqual(yml.shape, (2, 2))

    def test_manifest_load_and_pca_svm_fit_inference(self) -> None:
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "mels.npz"
            mels = rng.normal(size=(24, 3, 4)).astype(np.float32)
            np.savez(shard, mel=mels)
            labels = [0] * 12 + [1] * 12
            df = pd.DataFrame(
                {
                    "sample_id": [f"s{i}" for i in range(24)],
                    "mel_shard_path": [str(shard)] * 24,
                    "mel_shard_local_index": list(range(24)),
                    "label": labels,
                    "split": ["train"] * 14 + ["val"] * 4 + ["test"] * 6,
                }
            )
            loaded = load_mels_from_manifest_rows(df)
            self.assertEqual(loaded.shape, (24, 3, 4))
            result = fit_audio_pca_svm(
                df,
                root / "model",
                target_col="label",
                task="binary",
                n_components=2,
                drop_state_unknown_train=False,
            )
            self.assertTrue(result.model_path.exists())
            self.assertTrue(result.metrics_path.exists())
            self.assertTrue(result.projection_path.exists())
            bundle = load_audio_pca_svm_bundle(result.model_path)
            npz = root / "one.npz"
            np.savez(npz, mel=mels[:1])
            pred = predict_audio_pca_svm_from_bundle(bundle=bundle, mel_npz_path=npz)
            self.assertIn(pred["predicted_index"], (0, 1))
            self.assertEqual(len(pred["pca_projection"]), 2)
            self.assertEqual(pred["mel_shape_used"], [3, 4])


if __name__ == "__main__":
    unittest.main()
