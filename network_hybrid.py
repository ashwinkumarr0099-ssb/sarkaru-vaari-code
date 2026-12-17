"""Portable inference for the eight-input quantum + boosting network model."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
POLICIES = {"hybrid": 95, "hybrid_recall": 96}


def hybrid_features(x, checkpoint):
    import qshield_reupload as qr
    model = qr.restore(checkpoint)
    _, probabilities = qr.evaluate(model, qr.encode(x, checkpoint["knots"]))
    return np.column_stack((x, np.round(probabilities.astype(float), 6)))


def tree_scores(x, model):
    """Evaluate numeric trees, with no pickle or dependency on sklearn internals."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != model["columns"] or not np.isfinite(x).all():
        raise ValueError("Invalid hybrid feature matrix")
    total = np.full(len(x), model["intercept"], dtype=float)
    if len(x) == 1:
        for tree in model["trees"]:
            node = tree[0]
            while isinstance(node, list):
                feature, threshold, left, right = node
                node = tree[left if x[0, feature] <= threshold else right]
            total[0] += node
    else:
        rows = np.arange(len(x))
        for tree in model["trees"]:
            pending = [(0, rows)]
            while pending:
                i, ids = pending.pop()
                node = tree[i]
                if isinstance(node, list):
                    feature, threshold, left, right = node
                    mask = x[ids, feature] <= threshold
                    pending.extend(((left, ids[mask]), (right, ids[~mask])))
                else:
                    total[ids] += node
    return expit(total)


def report():
    return json.loads((ROOT / "network_results.json").read_bytes())


def predict(values, checkpoint, digest, policy):
    summary = report()
    if digest != summary["circuit_sha256"] or checkpoint["features"] != summary["features"]:
        raise ValueError("Hybrid results require the original eight-input circuit.")
    blob = (ROOT / "network_hybrid.json").read_bytes()
    if sha256(blob).hexdigest() != summary["trees_sha256"]:
        raise ValueError("Hybrid trees and results do not match.")
    features = hybrid_features(np.array([values], dtype=float), checkpoint)
    score = float(tree_scores(features, json.loads(blob))[0])
    return score, summary["models"]["Hybrid"][policy]["threshold"]
