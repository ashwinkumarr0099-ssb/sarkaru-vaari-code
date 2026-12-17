"""Export a portable classical control and validation-only review cutoffs for the demo."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    def _offline_guard(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.sendmsg"}:
            raise PermissionError("Local files only")
    sys.addaudithook(_offline_guard)

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

import services as api
from evaluate_context import load, encode, PARTS, FIELDS
from network_hybrid import tree_scores
from run_experiments import fit_boost, metrics, SEED
from train_network_hybrid import export_boost

KEYS = ("tp", "tn", "fp", "fn")


def strict_cutoff(labels, scores):
    """Exclude the first tied rank beyond one percent of validation normals."""
    normal = np.sort(scores[labels == 0])[::-1]
    if not len(normal) or not np.isfinite(scores).all():
        raise ValueError("Invalid calibration sample")
    return float(np.nextafter(normal[len(normal) // 100], np.inf))


def run(output):
    baseline = api.get_context_benchmark()
    training = load(PARTS[0])
    fit, validation = train_test_split(training, stratify=training.label, test_size=.2, random_state=SEED)
    x, v = [df[list(FIELDS)].to_numpy(float) for df in (fit, validation)]
    w = validation.label.to_numpy(int)
    control = fit_boost(x, fit.label.to_numpy(int))
    blob = encode(export_boost(control))
    trees = json.loads(blob)
    _, _, predict_hybrid = api._network_predictor(FIELDS, "hybrid_quiet")

    def scores(a):
        classical = tree_scores(a, trees)
        np.testing.assert_allclose(classical, control.predict_proba(a)[:, 1], atol=1e-12, rtol=0)
        return {"Context boosting": classical, "Context hybrid": predict_hybrid(a)}

    report = dict(features=list(FIELDS), seed=SEED, sha256=baseline["sha256"],
                  classical_sha256=sha256(blob).hexdigest(), hybrid_sha256=baseline["artifacts"]["context_trees.json"],
                  validation_normal_budget=.01, models={})
    for name, p in scores(v).items():
        quiet = baseline["models"][name]["hybrid_quiet"]
        c = strict_cutoff(w, p)
        if not quiet["threshold"] < c <= 1.:
            raise ValueError("Cannot separate the two review levels.")
        report["models"][name] = dict(threshold=c, validation=metrics(w, p, c))

    test = load(PARTS[1])
    z, y = test[list(FIELDS)].to_numpy(float), test.label.to_numpy(int)
    results = scores(z)
    for name, p in results.items():
        row = report["models"][name]
        for policy in baseline["models"][name].values():
            replay = metrics(y, p, policy["threshold"])
            if any(replay[key] != policy["test"][key] for key in KEYS):
                raise ValueError("Stored benchmark and replay disagree")
        row["test"] = metrics(y, p, row["threshold"])
        old = baseline["models"][name]["hybrid_quiet"]["test"]
        row["review_band"] = dict(attacks=old["tp"]-row["test"]["tp"],
                                  normal=old["fp"]-row["test"]["fp"])
        print(name, row, flush=True)
    # A handful of explicitly selected failure and success cases for offline replay.
    hybrid, classic = results["Context hybrid"], results["Context boosting"]
    quiet = baseline["models"]["Context hybrid"]["hybrid_quiet"]["threshold"]
    urgent = report["models"]["Context hybrid"]["threshold"]
    flagged = hybrid >= quiet
    other = classic >= baseline["models"]["Context boosting"]["hybrid_quiet"]["threshold"]
    cases = {
        "confirmed": (y == 1) & (hybrid >= urgent) & (test.attack_cat.to_numpy() == "Exploits"),
        "normal": (y == 0) & ~flagged & ~other,
        "false_alarm": (y == 0) & flagged & (hybrid < urgent),
        "miss": (y == 1) & ~flagged,
        "disagreement": (y == 1) & flagged & ~other,
    }
    report["examples"] = {}
    for key, mask in cases.items():
        i = int(np.flatnonzero(mask)[0])
        report["examples"][key] = dict(test_row=i+1, family=str(test.attack_cat.iloc[i]),
            label=int(y[i]), record=dict(zip(FIELDS, z[i].tolist())))
    output.mkdir(exist_ok=True, parents=True)
    (output / "classical_trees.json").write_bytes(blob)
    (output / "review_results.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=api.ROOT)
    with threadpool_limits(limits=2):
        run(parser.parse_args().output)
