"""Data-contract tests: leakage, ordering, multi-block lines, labels and splits."""
import tempfile
from pathlib import Path
import unittest

import pandas as pd

from util.hdfs1_pipeline import (
    export_sequences, fit_drain, hash_bucket, iter_logs, load_labels,
    normalize, parse_events, split_for,
)


class HDFSPreparationTests(unittest.TestCase):
    def test_hash_contract(self):
        # Fixed test vectors: catches digest truncation, byte order or modulus changes.
        for block, expected in [("blk_0", 2319), ("blk_1", 7057), ("blk_-1", 9813),
                                ("blk_38865049064139660", 6225)]:
            self.assertEqual(hash_bucket(block), expected)
        with self.assertRaises(ValueError):
            hash_bucket(" blk_1")

    def test_full_fixture(self):
        train_block = next(f"blk_{i}" for i in range(100) if split_for(f"blk_{i}") == "train")
        test_block = next(f"blk_{i}" for i in range(100) if split_for(f"blk_{i}") == "test")
        header = "081109 203518 143 INFO dfs.DataNode: "
        messages = [
            f"Received {train_block} from 10.1.1.1:50010",
            f"Received {test_block} from 10.1.1.2:50010",
            f"OnlyTestNewType {test_block}",
            f"Received {train_block} from 10.1.1.1:50010",
            f"Related {train_block} {test_block} {train_block}",
            "No block message",
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "HDFS.log"
            log.write_text("\n".join(header + x for x in messages) + "\n", encoding="utf-8")
            # Reverse label order: joining by row position would assign wrong labels.
            label_path = root / "labels.csv"
            pd.DataFrame({"BlockId": [test_block, train_block],
                          "Label": ["Anomaly", "Normal"]}).to_csv(label_path, index=False)
            labels = load_labels(label_path)
            splits = {b: split_for(b) for b in labels.block_id}
            miner, templates, _ = fit_drain(log, splits)
            self.assertFalse(templates.event_template.str.contains("OnlyTest|Related").any())
            before = [(c.cluster_id, c.get_template(), c.size) for c in miner.drain.clusters]
            seq, vocab, counts = parse_events(log, miner, templates, labels, root)
            after = [(c.cluster_id, c.get_template(), c.size) for c in miner.drain.clusters]
            self.assertEqual(before, after, "Parsing test must not mutate Drain")
            self.assertEqual(counts["source_lines"], 6)
            self.assertEqual(counts["event_block_rows"], 7)
            self.assertEqual(counts["lines_without_block"], 1)
            self.assertEqual(counts["multi_block_lines"], 1)
            train_seq = [vocab[x] for x in seq[train_block]]
            test_seq = [vocab[x] for x in seq[test_block]]
            self.assertEqual(train_seq[0], train_seq[1], "Duplicate log lines must be retained")
            self.assertEqual(train_seq[-1], "UNK")
            self.assertEqual(test_seq[1:], ["UNK", "UNK"])
            export_sequences(seq, vocab, labels, splits, root)
            rows = pd.read_parquet(root / "sequences.parquet").set_index("block_id")
            self.assertEqual(rows.loc[train_block, "label"], 0)
            self.assertEqual(rows.loc[test_block, "label"], 1)
            self.assertEqual(list(rows.loc[train_block, "event_ids"]), train_seq)
            self.assertEqual(list(rows.loc[test_block, "event_ids"]), test_seq)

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
