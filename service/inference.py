import hashlib
import json
from pathlib import Path
import re
from typing import Any
import joblib
import numpy as np
from numpy.typing import NDArray
from .schemas import Block

HEADER = re.compile(r"^(\d{6})\s+(\d{6})\s+\d+\s+\w+\s+[^:]+:\s?(.*)$")
BLOCK = re.compile(r"blk_-?\d+")
IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
NUMBER = re.compile(r"(?<![A-Za-z0-9])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9])")


class Predictor:
    def __init__(self, path: Path):
        self.manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        model_path = path / "model.joblib"
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != self.manifest["sha256"]:
            raise ValueError("Model checksum mismatch")
        self.bundle: Any = joblib.load(model_path)
        self.version: str = self.manifest["version"]
        self.threshold: float = self.bundle["threshold"]

    def events(self, block: Block) -> list[str]:
        events = []
        for line in block.logs:
            header = HEADER.fullmatch(line)
            if header is None:
                raise ValueError("Malformed HDFS log header")
            content = header[3]
            if block.block_id not in BLOCK.findall(content):
                raise ValueError("Log line does not belong to requested block")
            content = NUMBER.sub("<*>", IP.sub("<*>", BLOCK.sub("<*>", content)))
            cluster = self.bundle["miner"].match(content, full_search_strategy="always")
            events.append(self.bundle["ids"][cluster.cluster_id] if cluster else "UNK")
        return events

    def score(self, blocks: list[Block]) -> tuple[list[float], list[int]]:
        events = [self.events(block) for block in blocks]
        x = self.bundle["counter"].transform([" ".join(items) for items in events]).astype(float)
        lengths = np.asarray(x.sum(axis=1)).ravel()
        rows: NDArray[np.intp] = np.repeat(np.arange(x.shape[0]), np.diff(x.indptr))
        norm = self.bundle["k1"] * (
            1 - self.bundle["b"] + self.bundle["b"] * lengths / max(self.bundle["avg_length"], 1e-12)
        )
        x.data = self.bundle["idf"][x.indices] * x.data * (self.bundle["k1"] + 1) / (x.data + norm[rows])
        scores = self.bundle["model"].predict_proba(x)[:, 1]
        return list(map(float, scores)), [items.count("UNK") for items in events]
