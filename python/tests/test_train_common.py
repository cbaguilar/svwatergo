from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from python.ml.train.common import (
    attach_split_labels,
    build_stratify_labels,
    coerce_audio_path_column,
    coerce_target,
    load_mels_from_manifest_rows,
    normalize_primary_class_alias,
    oversample_train_indices,
    resolve_state_unknown_col,
    sample_rows,
)


class TrainCommonTest(unittest.TestCase):
    def test_load_mels_from_manifest_rows_groups_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_a = root / "a.npz"
            shard_b = root / "b.npz"
            np.savez(shard_a, mel=np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3))
            np.savez(shard_b, alt_mel=np.ones((2, 2, 3), dtype=np.float32))
            df = pd.DataFrame(
                {
                    "mel_shard_path": [str(shard_a), str(shard_b), str(shard_a)],
                    "mel_shard_local_index": [2, 1, 0],
                }
            )
            X = load_mels_from_manifest_rows(df)
            self.assertEqual(X.shape, (3, 2, 3))
            # Rows are concatenated by shard group (shard_a rows idx [2, 0], then shard_b idx [1]).
            self.assertEqual(float(X[0, 0, 0]), float(2 * 6))
            self.assertEqual(float(X[1, 0, 0]), 0.0)
            self.assertEqual(float(X[2, 0, 0]), 1.0)

    def test_coerce_audio_path_column_modes(self) -> None:
        df = pd.DataFrame({"segment_path": ["a.wav", ""]})
        with self.assertRaises(ValueError):
            coerce_audio_path_column(df, "segment_path")
        partial = coerce_audio_path_column(df, "segment_path", require_all=False)
        self.assertEqual(partial.tolist(), ["a.wav", ""])

    def test_resolve_state_unknown_col_case_insensitive(self) -> None:
        cols = ["State__Unknown", "other"]
        self.assertEqual(resolve_state_unknown_col(cols, ""), "State__Unknown")
        self.assertIsNone(resolve_state_unknown_col(["other"], ""))

    def test_coerce_target_binary_and_multiclass(self) -> None:
        df = pd.DataFrame({"label": ["on", "off", "on", None]})
        out, y, meta = coerce_target(df, target_col="label", task="binary", positive_label="on")
        self.assertEqual(len(out), 3)
        self.assertEqual(y.tolist(), [1, 0, 1])
        self.assertEqual(meta["positive_label"], "on")

        df_mc = pd.DataFrame({"label": ["b", "a", "c"]})
        out_mc, y_mc, meta_mc = coerce_target(df_mc, target_col="label", task="multiclass", positive_label="on")
        self.assertEqual(len(out_mc), 3)
        self.assertEqual(y_mc.tolist(), [1, 0, 2])
        self.assertEqual(meta_mc["classes"], ["a", "b", "c"])

    def test_attach_split_labels_manifest_join(self) -> None:
        df = pd.DataFrame({"sample_id": ["s1", "s2"], "x": [1, 2]})
        manifest = pd.DataFrame({"sample_id": ["s1", "s2"], "split": ["train", "test"]})
        out, split_ser, source = attach_split_labels(
            df,
            split_manifest_df=manifest,
            split_col="split",
            dataset_id_col="sample_id",
            split_manifest_id_col="sample_id",
        )
        self.assertEqual(source, "manifest")
        self.assertEqual(out["__split"].tolist(), ["train", "test"])
        self.assertIsNotNone(split_ser)

    def test_stratify_and_oversample_helpers(self) -> None:
        df = pd.DataFrame(
            {
                "primary_class": ["producing", "producing", "quiet", "quiet", "quiet"],
                "split": ["train", "train", "test", "test", "test"],
            }
        )
        y = np.array([0, 0, 1, 1, 1])
        self.assertIsNone(build_stratify_labels(df=df, y=y, split_stratify_col="", task="multilabel"))
        labels = build_stratify_labels(df=df, y=y, split_stratify_col="", task="binary")
        self.assertIsNotNone(labels)

        idx, meta = oversample_train_indices(
            df=df,
            idx_train=np.array([0, 1, 2, 3]),
            oversample_class_col="primary_class",
            oversample_classes=[normalize_primary_class_alias(" quiet ")],
            oversample_multiplier=2,
            random_state=7,
        )
        self.assertTrue(meta["enabled"])
        self.assertEqual(meta["n_added"], 2)
        self.assertEqual(len(idx), 6)

    def test_sample_rows(self) -> None:
        df = pd.DataFrame({"x": range(10)})
        self.assertEqual(len(sample_rows(df, 0, "head")), 10)
        self.assertEqual(len(sample_rows(df, 3, "head")), 3)
        self.assertEqual(len(sample_rows(df, 3, "random")), 3)


if __name__ == "__main__":
    unittest.main()
