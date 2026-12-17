"""Reproduce the full-split QShield experiment without using cached weights."""
from hashlib import sha256
import json
from pathlib import Path

import joblib
import pandas as pd

import services
from prepare_unsw import prepare
from qshield_engine import SEED, _measure, _read, train


def run(folder):
    folder = Path(folder)
    paths = [folder / f"UNSW_NB15_{part}-set.csv" for part in ("training", "testing")]
    prepare(folder)
    out = folder.parent / "models"
    out.mkdir(parents=True, exist_ok=True)
    inputs = services.FEATURES
    hashes = [sha256(p.read_bytes()).hexdigest() for p in paths]
    engine = train(paths, inputs, progress=print)
    training, _ = _read(paths[0], inputs)
    novel = ~pd.MultiIndex.from_arrays(engine.test.T).isin(pd.MultiIndex.from_arrays(training.T))
    report = dict(dataset="UNSW-NB15", seed=SEED, threshold=0.5,
                  features=list(inputs), sha256=hashes,
                  train_size=engine.train_size, test_size=len(engine.y),
                  loss=engine.loss, novel_rows=int(novel.sum()),
                  novel_definition="Exact four-feature tuple missing from training, not a new attack family.",
                  metrics=[], novel_metrics=[])
    for name, row, scores in zip(services.MODELS, engine.metrics, engine.scores):
        report["metrics"].append(dict(model=name, **row))
        report["novel_metrics"].append(dict(model=name, **_measure(engine.y[novel], scores[novel])))
        print(f"{name}: accuracy={row['accuracy']:.2%}, F1={row['f1']:.2%}, FPR={row['false_positive_rate']:.2%}")
    weights = dict(weights=engine.weights, loss=engine.loss, sha256=hashes,
                   features=list(inputs), version=1)
    # For local archival only. The dashboard does not deserialize pickle files.
    joblib.dump((engine.scaler, *engine.classical), out / "classical.joblib", compress=3)
    for name, obj in [("benchmark.json", report), ("vqc.json", weights)]:
        dest = out / name
        temp = dest.with_suffix(".json.tmp")
        temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(dest)
    print(f"Artifacts in {out}. Restart the dashboard to reload.")


if __name__ == "__main__":
    run(services.DATA)
