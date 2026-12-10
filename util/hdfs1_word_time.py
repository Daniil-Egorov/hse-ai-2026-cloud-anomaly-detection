"""Block-level word counts and timing features for the two HDFS_v1 notebooks."""
from array import array
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import confusion_matrix, fbeta_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from util.hdfs1_pipeline import SEED, SOURCE_MD5, ensure_source, load_labels, make_split_assignments

BLOCK = re.compile(rb"blk_-?\d+")
# Remove paths, IPs and alphanumeric IDs before counting whole alphabetic words.
PATH = re.compile(rb"/[^\s,;]+")
ADDRESS = re.compile(rb"\b(?:\d+\.){3}\d+(?::\d+)?")
WORDS = re.compile(rb"\b[a-zA-Z]{2,}\b")
TIME_NAMES = ["duration_s", "median_gap_s", "max_gap_s"]


@lru_cache(maxsize=200_000)
def seconds(date, clock):
    return int((datetime.strptime((date + clock).decode(), "%y%m%d%H%M%S")
                - datetime(2000, 1, 1)).total_seconds())


def time_features(rows, timestamps, size):
    # Sort timestamps within each block. Simultaneous events have a zero gap.
    order = np.lexsort((timestamps, rows))
    blocks = rows[order]
    times = timestamps[order]
    counts = np.bincount(blocks, minlength=size)
    if np.any(counts == 0):
        raise ValueError("Some labeled blocks have no log messages")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    duration = times[starts + counts - 1] - times[starts]
    gaps = np.diff(times)
    same = blocks[:-1] == blocks[1:]
    gap_frame = pd.DataFrame({"block": blocks[1:][same], "gap": gaps[same]})
    agg = gap_frame.groupby("block", sort=False).gap.agg(["median", "max"])
    agg = agg.reindex(np.arange(size), fill_value=0)
    return np.column_stack([duration, agg["median"], agg["max"]])


def build_features(root):
    raw, _ = ensure_source(root)
    labels = make_split_assignments(load_labels(raw / "anomaly_label.csv"))
    train = labels.loc[labels.split.eq("train")]
    hashes = pd.util.hash_pandas_object(train.block_id + f"|validation|{SEED}")
    ranks = hashes.groupby(train.original_label).rank(method="first", pct=True)
    role = np.full(len(labels), "test", dtype="U10")
    role[train.index] = np.where(ranks <= 0.8, "fit", "validation")
    lookup = {b.encode(): i for i, b in enumerate(labels.block_id)}
    fit = role == "fit"
    patterns = {}
    fit_patterns = set()
    samples = {}
    blocks, times, events = array("i"), array("i"), array("i")
    warns = np.zeros(len(labels), dtype=np.int32)
    with (raw / "HDFS.log").open("rb") as lines:
        for line in lines:
            date, clock, _, level, rest = line.split(None, 4)
            component, message = rest.split(b":", 1)
            ids = tuple(dict.fromkeys(BLOCK.findall(message)))
            if not ids:
                continue
            indices = [lookup[b] for b in ids]
            clean = PATH.sub(b" ", ADDRESS.sub(b" ", BLOCK.sub(b" ", message)))
            words = b" ".join(WORDS.findall(clean.lower())).decode("ascii")
            key = patterns.setdefault(words, len(patterns))
            if all(fit[i] for i in indices):
                fit_patterns.add(key)
                samples.setdefault(key, (component + b":" + message).strip().decode()[:300])
            stamp = seconds(date, clock)
            for i in indices:
                blocks.append(i)
                times.append(stamp)
                events.append(key)
                if level == b"WARN":
                    warns[i] += 1
    docs = list(patterns)
    vectorizer = CountVectorizer()
    vectorizer.fit(docs[i] for i in sorted(fit_patterns))
    dictionary = vectorizer.transform(docs)
    blocks = np.asarray(blocks)
    count = np.bincount(blocks, minlength=len(labels))
    occurrences = sparse.coo_matrix(
        (np.ones(len(blocks), dtype=np.int32), (blocks, np.asarray(events))),
        shape=(len(labels), len(docs))).tocsr()
    word_counts = occurrences @ dictionary
    word_counts.sort_indices()
    examples = {}
    for key in sorted(samples):
        for token in docs[key].split():
            examples.setdefault(token, samples[key])
    return dict(words=sparse.hstack([word_counts, count[:, None], warns[:, None]], format="csr"),
                timing=time_features(blocks, np.asarray(times), len(labels)),
                names=[*vectorizer.get_feature_names_out(), "row_count", "warn_count"],
                labels=labels.label.to_numpy(), role=role, examples=examples)


def features(root):
    # Each revision of this extractor and its upstream preparation gets a separate cache.
    here = Path(__file__)
    version = sha256(here.read_bytes() + here.with_name("hdfs1_pipeline.py").read_bytes()
                     + SOURCE_MD5.encode()).hexdigest()[:16]
    folder = Path(root) / "data/hdfs1/word_time"
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / f"blocks-{version}.joblib"
    if cache.is_file():
        return joblib.load(cache)
    data = build_features(root)
    with NamedTemporaryFile(dir=folder, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        joblib.dump(data, temporary, compress=3)
        temporary.replace(cache)
    finally:
        temporary.unlink(missing_ok=True)
    return data


def matrices(data, with_time=False):
    x = data["words"]
    if with_time:
        x = sparse.hstack([x, np.log1p(data["timing"])], format="csr")
    fit, val = (data["role"] == role for role in ("fit", "validation"))
    scaler = StandardScaler(with_mean=False)
    return (scaler.fit_transform(x[fit]), scaler.transform(x[val]),
            data["labels"][fit], data["labels"][val])


def metrics(y, predicted):
    tn, fp, fn, tp = map(int, confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    return dict(fbeta=float(fbeta_score(y, predicted, beta=2)),
                precision=float(precision_score(y, predicted, zero_division=0)),
                recall=float(recall_score(y, predicted, zero_division=0)),
                tn=tn, fp=fp, fn=fn, tp=tp)


def save_run(root, model, feature_set, scores, params, n_fit, notebook):
    import json
    key = f"rom_dem_{model}_{feature_set}_validation_v1"
    probability = model == "logreg"
    author = "dmakger" if model == "linear_svm" else "RoMaIlIka / Дэм"
    record = dict(run_id=key, author=author, dataset="HDFS_v1", model=model,
                  feature_set=feature_set, beta=2, protocol_id="rom_dem_word_holdout_v1",
                  evaluation_scope="holdout_validation", stage="validation", status="current",
                  score_origin="computed", n_fit=n_fit, n_eval=sum(scores[k] for k in ("tn","fp","fn","tp")),
                  threshold=0.5 if probability else 0.0,
                  threshold_policy="fixed_0.5" if probability else "fixed_zero_margin",
                  fbeta_at_0_5=scores["fbeta"] if probability else None,
                  threshold_prediction_rule="estimator.predict", parameters=params,
                  notebook_path=notebook, **scores)
    dest = Path(root) / "data/hdfs1/word_time" / f"{key}.json"
    dest.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
