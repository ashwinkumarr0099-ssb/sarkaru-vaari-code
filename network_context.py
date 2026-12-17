"""Traffic context and normal-only distance model. No fitting at request time."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from network_hybrid import hybrid_features, tree_scores
from network_scoring import EXTENDED_FEATURES, CONTEXT_FEATURES

ROOT = Path(__file__).resolve().parent


def context_matrix(x, checkpoint):
    # Only the original eight fields enter the simulated four-qubit circuit.
    x = np.asarray(x, dtype=float)
    probs = hybrid_features(x[:, :8], checkpoint)[:, 8:]
    return np.column_stack((x, probs))


def normal_profile(x):
    """Quantized support of normal traffic in standardized log space."""
    logged = np.log1p(x)
    scale = np.maximum(logged.std(axis=0), .1)
    cells = np.unique(np.rint(logged / scale * 10).astype(int), axis=0)
    return dict(scale=scale.tolist(), cells=cells.tolist())


def distance_model(profile):
    scale = np.asarray(profile["scale"])
    cells = np.asarray(profile["cells"]) / 10
    tree = cKDTree(cells)

    def distance(x):
        normalized = np.log1p(x) / scale
        distances, ids = tree.query(normalized)
        return distances, np.abs(normalized - cells[ids])
    return distance


def report():
    from prepare_unsw import PARTS
    summary = json.loads((ROOT / "context_results.json").read_bytes())
    if (summary["features"] != list(CONTEXT_FEATURES) or
            summary["sha256"] != [part[-1] for part in PARTS]):
        raise ValueError("Unexpected traffic context configuration.")
    return summary


def _artifact(name, summary):
    blob = (ROOT / name).read_bytes()
    if sha256(blob).hexdigest() != summary["artifacts"][name]:
        raise ValueError(f"Context report mismatch for {name}.")
    return json.loads(blob)


def review_report():
    summary = report()
    saved = json.loads((ROOT / "review_results.json").read_bytes())
    if (any(saved[k] != summary[k] for k in ("features", "seed", "sha256"))
            or saved["hybrid_sha256"] != summary["artifacts"]["context_trees.json"]):
        raise ValueError("Review thresholds do not match the context benchmark.")
    for model, strict in saved["models"].items():
        if not summary["models"][model]["hybrid_quiet"]["threshold"] < strict["threshold"] <= 1:
            raise ValueError("Invalid review thresholds.")
    return saved


def classical_predictor(saved):
    trees = _artifact("classical_trees.json",
                      {"artifacts": {"classical_trees.json": saved["classical_sha256"]}})
    return lambda x: tree_scores(x, trees)


def predictor(checkpoint, digest, policy):
    summary = report()
    if digest != summary["artifacts"]["extended_vqc.json"]:
        raise ValueError("Unexpected eight-field circuit.")
    model = _artifact("context_trees.json", summary)
    threshold = (review_report()["models"]["Context hybrid"]["threshold"] if policy == "hybrid_strict"
                 else summary["models"]["Context hybrid"][policy]["threshold"])
    return lambda x: tree_scores(context_matrix(x, checkpoint), model), threshold


def novelty(rows):
    summary = report()
    profile = _artifact("normal_profile.json", summary)
    threshold = summary["normal_only"]["threshold"]
    d, gaps = distance_model(profile)(np.asarray(rows, dtype=float)[:, :8])
    return [dict(distance=float(score), threshold=threshold, unusual=bool(score >= threshold),
                 advisory_only=True, largest_differences=[
                     EXTENDED_FEATURES[i] for i in np.argsort(-gap)[:3] if gap[i] > 0])
            for score, gap in zip(d, gaps)]
