"""Reproducible HDFS_v1 preparation; large tables are streamed to Parquet."""
from __future__ import annotations

from array import array
from collections import Counter
from functools import lru_cache
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

SOURCE_URL = "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1"
SOURCE_MD5 = "76a24b4d9a6164d543fb275f89773260"
SEED = 42
TRAIN_SIZE = 0.8
SPLIT_SPEC = {
    "status": "provided_by_user",
    "algorithm": "pd.util.hash_pandas_object(BlockId + f'|{SEED}')",
    "seed": SEED,
    "train_size": TRAIN_SIZE,
    "hash_index": True,
    "rank": "groupby(Label).rank(method='first', pct=True)",
    "train": "split_rank <= TRAIN_SIZE",
    "test": "split_rank > TRAIN_SIZE",
    "input_order": "original anomaly_label.csv row order and RangeIndex; no reset, shuffle or sort",
    "reproducibility": "same full label table, index, tie order, seed and pandas version",
}
BLOCK = re.compile(r"blk_-?\d+")
HEADER = re.compile(r"^(\d{6})\s+(\d{6})\s+\d+\s+\w+\s+[^:]+:\s?(.*)$")
IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
NUMBER = re.compile(r"(?<![A-Za-z0-9])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9])")
PARSER_SPEC = {
    "implementation": "drain3==0.9.11 (Drain algorithm)",
    "depth": 4, "sim_th": 0.5, "max_children": 100,
    "masking_order": [BLOCK.pattern, IP.pattern, NUMBER.pattern],
    "mask_replacement": "<*>",
    "fit": "distinct normalized training messages in first-occurrence file order",
    "multi_block_fit": "only if every referenced block belongs to train",
    "inference": "frozen perfect template match; full_search_strategy=always; UNK otherwise",
    "event_id": "E_ + first 16 hex characters of SHA-256(final template UTF-8)",
    "sequence_order": "original line_id ascending; retain repeated log lines",
}


def digest_file(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_split_assignments(labels):
    """Apply the team's exact pandas hash + within-class percentile rank contract.

    hash_pandas_object includes the Series index by default. Keep the original
    index and row order: ranks with method='first' also use row order on ties.
    Singleton classes go entirely to test at TRAIN_SIZE=0.8, as in the supplied code.
    """
    if not labels.index.is_unique or labels.block_id.duplicated().any():
        raise ValueError("Split requires unique label index and block ids")
    if labels[["block_id", "original_label"]].isna().any().any():
        raise ValueError("Split requires complete block ids and labels")
    split_hash = pd.util.hash_pandas_object(labels["block_id"] + f"|{SEED}")
    split_rank = split_hash.groupby(labels["original_label"]).rank(method="first", pct=True)
    train_mask = split_rank <= TRAIN_SIZE
    result = labels.assign(label_row_index=labels.index, split_hash=split_hash, split_rank=split_rank)
    result["split"] = "test"
    result.loc[train_mask, "split"] = "train"
    return result


def ensure_source(root: Path):
    raw = Path(root) / "data/hdfs1/raw"
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "HDFS_v1.zip"
    if not archive.exists():
        partial = archive.with_suffix(".part")
        with requests.get(SOURCE_URL, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            with partial.open("wb") as f:
                for chunk in response.iter_content(2**20):
                    f.write(chunk)
        if digest_file(partial, "md5") != SOURCE_MD5:
            raise ValueError("Downloaded archive MD5 differs from Zenodo record 8196385")
        partial.replace(archive)
    if digest_file(archive, "md5") != SOURCE_MD5:
        raise ValueError("Archive MD5 mismatch; remove corrupt archive and retry")
    # Copy only named members, never extract arbitrary archive paths.
    with zipfile.ZipFile(archive) as z:
        for member, target in [("HDFS.log", raw / "HDFS.log"),
                               ("preprocessed/anomaly_label.csv", raw / "anomaly_label.csv")]:
            expected = z.getinfo(member).file_size
            if not target.exists() or target.stat().st_size != expected:
                partial = target.with_suffix(".part")
                with z.open(member) as src, partial.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
                partial.replace(target)
            # Compare content CRC with the verified archive, including cached extractions.
            import zlib
            crc = 0
            with target.open("rb") as f:
                for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                    crc = zlib.crc32(chunk, crc)
            if crc != z.getinfo(member).CRC:
                raise ValueError(f"Extracted file CRC mismatch: {target}")
    result = {"url": SOURCE_URL, "archive_md5": SOURCE_MD5,
              "archive_sha256": digest_file(archive),
              "log_sha256": digest_file(raw / "HDFS.log"),
              "labels_sha256": digest_file(raw / "anomaly_label.csv")}
    print("Verified HDFS_v1 archive and extracted HDFS.log + anomaly_label.csv", flush=True)
    return raw, result


def load_labels(path):
    labels = pd.read_csv(path, dtype="string")
    if list(labels.columns) != ["BlockId", "Label"]:
        raise ValueError("Unexpected label schema")
    if labels.isna().any().any() or labels.BlockId.duplicated().any():
        raise ValueError("Missing or duplicate labels")
    if not labels.Label.isin(["Normal", "Anomaly"]).all():
        raise ValueError("Unknown label value")
    if not labels.BlockId.str.fullmatch(BLOCK.pattern).all():
        raise ValueError("Invalid block id in labels")
    labels = labels.rename(columns={"BlockId": "block_id", "Label": "original_label"})
    labels["label"] = labels.original_label.map({"Normal": 0, "Anomaly": 1}).astype("int8")
    return labels


def iter_logs(path):
    with Path(path).open(encoding="utf-8", errors="strict") as f:
        for line_id, line in enumerate(f, 1):
            text = line.rstrip("\r\n")
            match = HEADER.fullmatch(text)
            if not match:
                raise ValueError(f"Malformed HDFS header at line {line_id}: {text[:120]!r}")
            # Multiple mentions of the same block in a line are one association.
            blocks = tuple(dict.fromkeys(BLOCK.findall(match[3])))
            yield line_id, text, match[3], blocks


@lru_cache(maxsize=100_000)
def normalize(content):
    return NUMBER.sub("<*>", IP.sub("<*>", BLOCK.sub("<*>", content)))


def fit_drain(log_path, split_map):
    config = TemplateMinerConfig()
    config.drain_depth = 4
    config.drain_sim_th = 0.5
    config.drain_max_children = 100
    miner = TemplateMiner(config=config)
    seen = set()
    n_train = 0
    for line_id, _, content, blocks in iter_logs(log_path):
        if blocks and all(split_map.get(b) == "train" for b in blocks):
            n_train += 1
            message = normalize(content)
            if message not in seen:
                miner.add_log_message(message)
                seen.add(message)
        if line_id % 2_000_000 == 0:
            print(f"Fit: {line_id:,} source lines; {len(seen):,} distinct train messages", flush=True)
    templates = pd.DataFrame([
        {"event_id": "E_" + hashlib.sha256(c.get_template().encode()).hexdigest()[:16],
         "event_template": c.get_template(), "cluster_id": c.cluster_id}
        for c in miner.drain.clusters
    ])
    # Two distinct clusters can converge to the same template; merge event identity.
    if templates.groupby("event_id").event_template.nunique().max() > 1:
        raise ValueError("Truncated SHA-256 event id collision")
    print(f"Drain fitted: {n_train:,} train lines, {len(seen):,} distinct inputs, "
          f"{templates.event_id.nunique():,} templates", flush=True)
    return miner, templates, {"fit_train_lines": n_train, "fit_distinct_messages": len(seen)}


EVENT_SCHEMA = pa.schema([("line_id", pa.int64()), ("event_id", pa.string()),
                          ("text", pa.string()), ("block_id", pa.string())])
SEQ_SCHEMA = pa.schema([("block_id", pa.string()), ("event_ids", pa.list_(pa.string())),
                        ("n_events", pa.int32()), ("label", pa.int8()),
                        ("split_hash", pa.uint64()), ("split_rank", pa.float64()),
                        ("split", pa.string())])


def parse_events(log_path, miner, templates, labels, output):
    """Keep every source line, and build compact in-memory block sequences."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    id_by_cluster = templates.set_index("cluster_id").event_id.to_dict()
    vocab = ["UNK"] + sorted(set(id_by_cluster.values()))
    token_by_id = {event: i for i, event in enumerate(vocab)}
    known_blocks = set(labels.block_id)
    sequences = {}
    counts = Counter()
    event_counts = Counter()
    buffer = []

    @lru_cache(maxsize=100_000)
    def match_event(message):
        cluster = miner.match(message, full_search_strategy="always")
        return id_by_cluster[cluster.cluster_id] if cluster else "UNK"

    with pq.ParquetWriter(output / "events.parquet", EVENT_SCHEMA, compression="zstd") as writer:
        for line_id, text, content, blocks in iter_logs(log_path):
            counts["source_lines"] += 1
            if any(b not in known_blocks for b in blocks):
                raise ValueError(f"Block without official label at line {line_id}")
            event = match_event(normalize(content))
            event_counts[event] += 1
            counts["unknown_lines"] += event == "UNK"
            counts["lines_without_block"] += not blocks
            counts["multi_block_lines"] += len(blocks) > 1
            for block in blocks:
                if block not in sequences:
                    sequences[block] = array("I")
                sequences[block].append(token_by_id[event])
            for block in blocks or (None,):
                buffer.append({"line_id": line_id, "event_id": event, "text": text, "block_id": block})
            if len(buffer) >= 50_000:
                writer.write_table(pa.Table.from_pylist(buffer, schema=EVENT_SCHEMA))
                counts["event_block_rows"] += len(buffer)
                buffer.clear()
            if line_id % 2_000_000 == 0:
                print(f"Parse: {line_id:,} lines; {len(sequences):,} blocks", flush=True)
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=EVENT_SCHEMA))
            counts["event_block_rows"] += len(buffer)
    if set(sequences) != known_blocks:
        raise ValueError(f"Label/log block mismatch: {len(known_blocks - set(sequences))} labels without events")
    templates = templates.drop_duplicates("event_id").copy()
    templates["source_line_occurrences"] = templates.event_id.map(event_counts).fillna(0).astype("int64")
    templates.to_parquet(output / "event_templates.parquet", index=False)
    counts["n_blocks"] = len(sequences)
    counts["n_templates"] = len(templates)
    counts["sequence_events"] = sum(map(len, sequences.values()))
    assert counts["sequence_events"] == counts["event_block_rows"] - counts["lines_without_block"]
    assert counts["source_lines"] == sum(event_counts.values())
    print(dict(counts), flush=True)
    return sequences, vocab, dict(counts)


def export_sequences(sequences, vocab, labels, split_assignments, output):
    """Attach official labels by block key; write all/train/test without truncation."""
    output = Path(output)
    assignments = split_assignments.set_index("block_id")
    if not assignments.index.is_unique or set(assignments.index) != set(labels.block_id):
        raise ValueError("Split assignments must cover every labeled block exactly once")
    # Look up by block key without recomputing hashes from a reordered index.
    split_info = assignments[["split_hash", "split_rank", "split"]].to_dict(orient="index")
    summary = Counter()
    unk_counts = Counter()
    event_counts = Counter()
    paths = {name: output / f"{name}.parquet" for name in ["sequences", "train", "test"]}
    writers = {name: pq.ParquetWriter(path, SEQ_SCHEMA, compression="zstd") for name, path in paths.items()}
    buffers = {name: [] for name in paths}
    try:
        for block, label in labels[["block_id", "label"]].itertuples(index=False, name=None):
            events = [vocab[i] for i in sequences[block]]
            info = split_info[block]
            split = info["split"]
            row = {"block_id": block, "event_ids": events, "n_events": len(events),
                   "label": int(label), "split_hash": int(info["split_hash"]),
                   "split_rank": info["split_rank"], "split": split}
            summary[(split, int(label))] += 1
            unk_counts[split] += events.count("UNK")
            event_counts[split] += len(events)
            for name in ["sequences", split]:
                buffers[name].append(row)
                if len(buffers[name]) >= 10_000:
                    writers[name].write_table(pa.Table.from_pylist(buffers[name], schema=SEQ_SCHEMA))
                    buffers[name].clear()
        for name, rows in buffers.items():
            if rows:
                writers[name].write_table(pa.Table.from_pylist(rows, schema=SEQ_SCHEMA))
    finally:
        for writer in writers.values():
            writer.close()
    result = []
    for split in ["train", "test"]:
        normal, anomaly = summary[(split, 0)], summary[(split, 1)]
        result.append({"split": split, "blocks": normal + anomaly, "normal": normal,
                       "anomaly": anomaly, "anomaly_rate": anomaly / (normal + anomaly),
                       "events": event_counts[split], "unknown_events": unk_counts[split],
                       "unknown_rate": unk_counts[split] / event_counts[split]})
    stats = pd.DataFrame(result)
    stats.to_csv(output / "split_summary.csv", index=False)
    split_assignments.to_parquet(output / "split_assignments.parquet", index=False)
    return stats


def write_manifest(output, source, counts, fit_stats, summary):
    output = Path(output)
    manifest = {"dataset": "HDFS_v1", "source": source, "split_spec": SPLIT_SPEC,
                "parser_spec": PARSER_SPEC, "counts": counts, "fit": fit_stats,
                "python": sys.version,
                "pipeline_sha256": digest_file(Path(__file__)),
                "split_summary": summary.to_dict(orient="records"),
                "versions": {p: importlib.metadata.version(p) for p in ["drain3", "pandas", "pyarrow"]},
                "artifacts": {p.name: {"bytes": p.stat().st_size, "sha256": digest_file(p)}
                              for p in sorted(output.glob("*.parquet"))}}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
