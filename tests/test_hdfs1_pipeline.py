"""Data-contract tests: leakage, ordering, multi-block lines, labels and splits."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

from util.hdfs1_pipeline import (
    SEED, TRAIN_SIZE, export_sequences, fit_drain, iter_logs, load_labels,
    make_split_assignments, normalize, parse_events,
)


class HDFSPreparationTests(unittest.TestCase):
    def test_hash_contract(self):
        # Compare directly with the user's snippet, including a non-default index.
        raw = pd.DataFrame({"BlockId": [f"blk_{i}" for i in range(11)],
                            "Label": ["Normal"] * 8 + ["Anomaly"] * 3},
                           index=[27, 4, 99, 3, 41, 12, 8, 6, 57, 31, 14])
        mask = pd.util.hash_pandas_object(raw['BlockId'] + f'|{SEED}').groupby(
            raw['Label']).rank(method='first', pct=True) <= TRAIN_SIZE
        labels = raw.rename(columns={"BlockId": "block_id", "Label": "original_label"})
        labels["label"] = labels.original_label.map({"Normal": 0, "Anomaly": 1})
        result = make_split_assignments(labels)
        self.assertEqual(list(result.loc[result.split.eq("train"), "block_id"]),
                         list(raw.loc[mask, "BlockId"]))
        self.assertEqual(list(result.loc[result.split.eq("test"), "block_id"]),
                         list(raw.loc[~mask, "BlockId"]))
        pd.testing.assert_series_equal(result.split_hash,
            pd.util.hash_pandas_object(raw.BlockId + f"|{SEED}"), check_names=False)
        self.assertEqual(result.loc[result.split.eq("train")].groupby("label").size().to_dict(),
                         {0: 6, 1: 2})
        # Retaining index during reordering must retain membership (no tied hashes).
        reordered = make_split_assignments(labels.iloc[::-1])
        self.assertEqual(result.set_index("block_id").split.to_dict(),
                         reordered.set_index("block_id").split.to_dict())
        self.assertEqual(list(result.label_row_index), list(raw.index))

    def test_hash_ties_use_original_order(self):
        labels = pd.DataFrame({"block_id": [f"blk_{i}" for i in range(5)],
                               "original_label": ["Normal"] * 5, "label": [0] * 5})
        with patch("util.hdfs1_pipeline.pd.util.hash_pandas_object",
                   return_value=pd.Series([17] * 5, dtype="uint64")):
            result = make_split_assignments(labels)
        self.assertEqual(result.split.tolist(), ["train"] * 4 + ["test"])

    def test_full_fixture(self):
        raw_labels = pd.DataFrame({"BlockId": [f"blk_{i}" for i in range(9, -1, -1)],
                                   "Label": ["Normal", "Anomaly"] * 5})
        initial_labels = raw_labels.rename(columns={"BlockId": "block_id", "Label": "original_label"})
        initial_labels["label"] = initial_labels.original_label.map({"Normal": 0, "Anomaly": 1})
        initial_splits = make_split_assignments(initial_labels)
        train_block = initial_splits.loc[initial_splits.split.eq("train") & initial_splits.label.eq(0), "block_id"].iloc[0]
        test_block = initial_splits.loc[initial_splits.split.eq("test") & initial_splits.label.eq(1), "block_id"].iloc[0]
        header = "081109 203518 143 INFO dfs.DataNode: "
        messages = [
            f"Received {train_block} from 10.1.1.1:50010",
            f"Received {test_block} from 10.1.1.2:50010",
            f"OnlyTestNewType {test_block}",
            f"Received {train_block} from 10.1.1.1:50010",
            f"Related {train_block} {test_block} {train_block}",
            "No block message",
        ]
        messages.extend(f"Received {b} from 10.1.1.3:50010" for b in raw_labels.BlockId
                        if b not in {train_block, test_block})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "HDFS.log"
            log.write_text("\n".join(header + x for x in messages) + "\n", encoding="utf-8")
            # Reverse label order: joining by row position would assign wrong labels.
            label_path = root / "labels.csv"
            raw_labels.to_csv(label_path, index=False)
            labels = load_labels(label_path)
            assignments = make_split_assignments(labels)
            splits = assignments.set_index("block_id").split.to_dict()
            miner, templates, _ = fit_drain(log, splits)
            self.assertFalse(templates.event_template.str.contains("OnlyTest|Related").any())
            before = [(c.cluster_id, c.get_template(), c.size) for c in miner.drain.clusters]
            seq, vocab, counts = parse_events(log, miner, templates, labels, root)
            after = [(c.cluster_id, c.get_template(), c.size) for c in miner.drain.clusters]
            self.assertEqual(before, after, "Parsing test must not mutate Drain")
            self.assertEqual(counts["source_lines"], 14)
            self.assertEqual(counts["event_block_rows"], 15)
            self.assertEqual(counts["lines_without_block"], 1)
            self.assertEqual(counts["multi_block_lines"], 1)
            train_seq = [vocab[x] for x in seq[train_block]]
            test_seq = [vocab[x] for x in seq[test_block]]
            self.assertEqual(train_seq[0], train_seq[1], "Duplicate log lines must be retained")
            self.assertEqual(train_seq[-1], "UNK")
            self.assertEqual(test_seq[1:], ["UNK", "UNK"])
            export_sequences(seq, vocab, labels, assignments, root)
            rows = pd.read_parquet(root / "sequences.parquet").set_index("block_id")
            self.assertEqual(rows.loc[train_block, "label"], 0)
            self.assertEqual(rows.loc[test_block, "label"], 1)
            self.assertEqual(list(rows.loc[train_block, "event_ids"]), train_seq)
            self.assertEqual(list(rows.loc[test_block, "event_ids"]), test_seq)
            saved_assignments = pd.read_parquet(root / "split_assignments.parquet")
            pd.testing.assert_frame_equal(saved_assignments, assignments)
            self.assertEqual(rows.loc[train_block, "split_hash"],
                             assignments.set_index("block_id").loc[train_block, "split_hash"])

    def test_bad_labels_and_header_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "bad.csv"
            p.write_text("BlockId,Label\nblk_1,Other\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_labels(p)
            p.write_text("broken header\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                list(iter_logs(p))

    def test_normalization_retains_block_sign_before_masking(self):
        self.assertEqual(normalize("Received blk_-123 from 10.1.2.3:50010 size 42"),
                         "Received <*> from <*> size <*>")


if __name__ == "__main__":
    unittest.main()
