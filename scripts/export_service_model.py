"""Export the trained pipeline plus the exact frozen outer-train Drain."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hashlib
import json
import joblib
import pandas as pd
from util.hdfs1_pipeline import fit_drain
root = Path(__file__).resolve().parents[1]
out = root / 'artifacts/hdfs1-v1'
out.mkdir(parents=True, exist_ok=True)
source = root / 'data/hdfs1/experiments/final'
pipeline = joblib.load(source / 'pipeline.joblib')
assignments = pd.read_parquet(root / 'data/hdfs1/processed/split_assignments.parquet')
miner, templates, _ = fit_drain(root / 'data/hdfs1/raw/HDFS.log', assignments.set_index('block_id').split.to_dict())
expected = pd.read_parquet(source / 'event_templates.parquet')
assert set(templates.event_template) == set(expected.event_template)
features = pipeline['features']
bm25 = features.named_steps['bm25']
joblib.dump(dict(miner=miner, ids=templates.set_index('cluster_id').event_id.to_dict(),
    counter=features.named_steps['counts'], idf=bm25.idf_, avg_length=bm25.avg_length_,
    k1=bm25.k1, b=bm25.b, model=pipeline['model'], threshold=pipeline['threshold']), out/'model.joblib')
manifest = dict(version='hdfs1-lightgbm-bm25-v1', model='LightGBM + BM25 по Drain',
    sha256=hashlib.sha256((out/'model.joblib').read_bytes()).hexdigest(),
    threshold=pipeline['threshold'], test_metrics=json.loads((source/'test_metrics.json').read_text()))
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('Exported',out)
