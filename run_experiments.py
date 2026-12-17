"""Reproduce QShield's controlled comparisons on the checked UNSW partitions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from prepare_unsw import PARTS, verify
from qshield_engine import _measure, SEED
import qshield_reupload as qr
from services import DATA, FEATURES


def load(folder, part, withheld):
    path = folder / f"UNSW_NB15_{part[0]}-set.csv"
    verify(path, part)
    df = pd.read_csv(path, usecols=[*FEATURES, "label", "attack_cat"])
    if withheld:
        if part[0] == "training":
            df = df[df.attack_cat != withheld]
        else:
            df = df[df.attack_cat.isin(["Normal", withheld])]
    return df[list(FEATURES)].to_numpy(float), df.label.to_numpy(int)


def choose_threshold(y, scores):
    """Maximize balanced accuracy on validation; break exact ties near 0.5."""
    fp, tp, cut = roc_curve(y, scores, drop_intermediate=False)
    best = np.flatnonzero((tp - fp) == (tp - fp).max())
    best = best[np.isfinite(cut[best])]
    return float(cut[best[np.argmin(np.abs(cut[best] - .5))]]) if len(best) else .5


def metrics(y, p, threshold):
    if not np.isfinite(p).all():
        raise ValueError("Invalid scores")
    result = _measure(y, (p >= threshold).astype(float))
    result["balanced_accuracy"] = (result["recall"] + 1 - result["false_positive_rate"]) / 2
    return result


def split(folder, withheld=None):
    x, y = load(folder, PARTS[0], withheld)
    return train_test_split(x, y, test_size=.2, random_state=SEED, stratify=y)


def fit_boost(inputs, labels):
    return HistGradientBoostingClassifier(max_iter=120, early_stopping=False,
                                          random_state=SEED).fit(inputs, labels)


def experiment(folder, withheld=None):
    print("Starting", withheld or "standard", flush=True)
    a, v, c, w = split(folder, withheld)
    xa, xv = qr.features(a), qr.features(v)
    knots = qr.fit_map(xa)
    ta, tv = qr.encode(xa, knots), qr.encode(xv, knots)
    report = dict(withheld=withheld, fit=len(a), validation=len(v), models={})
    candidates = {}
    checkpoints = {}

    def register(name, val_scores, predict):
        cutoff = choose_threshold(w, val_scores)
        row = dict(threshold=cutoff, validation=metrics(w, val_scores, cutoff))
        report["models"][name] = row
        candidates[name] = predict
        print(name, "validation", round(row["validation"]["balanced_accuracy"], 4), flush=True)

    for entangled in [False, True]:
        model, history = qr.fit(ta, c, entangled)
        name = "VQC ring" if entangled else "VQC independent"
        val, _ = qr.evaluate(model, tv)
        if entangled:
            ring_model = model
        register(name, val, lambda z, m=model: qr.evaluate(m, qr.encode(z, knots))[0])
        checkpoints[name] = dict(entangled=entangled, knots=knots, loss=history,
                                 state={k: t.tolist() for k, t in model.state_dict().items()},
                                 threshold=report["models"][name]["threshold"])

    report["selected_circuit"] = max(checkpoints, key=lambda n:
        report["models"][n]["validation"]["balanced_accuracy"])
    # Paired classical controls. Fit only on the fit rows, with no test-time tuning.
    rf = RandomForestClassifier(n_estimators=80, random_state=SEED).fit(a, c)
    register("Random Forest", rf.predict_proba(v)[:, 1], lambda z: rf.predict_proba(z[:, :4])[:, 1])
    train_q = qr.evaluate(ring_model, ta)[1]
    for use_q in [False, True]:
        clf = fit_boost(np.column_stack((xa, train_q)) if use_q else xa, c)
        def predict(z, boost=clf, augment=use_q):
            if augment:
                z = np.column_stack((z, qr.evaluate(ring_model, qr.encode(z, knots))[1]))
            return boost.predict_proba(z)[:, 1]
        register("Hybrid ring + boosting" if use_q else "Boosting", predict(xv), predict)

    # Only now read the test partition. All configurations and thresholds are fixed.
    b, e = load(folder, PARTS[1], withheld)
    xb = qr.features(b)
    known = pd.MultiIndex.from_arrays(np.vstack((a, v)).T)
    novel = ~pd.MultiIndex.from_arrays(b.T).isin(known)
    report.update(test=len(e), test_attacks=int(e.sum()), novel=int(novel.sum()))
    for name, predict in candidates.items():
        row = report["models"][name]
        p = predict(xb)
        row["test"] = metrics(e, p, row["threshold"])
        row["at_half"] = metrics(e, p, .5)
        row["novel"] = metrics(e[novel], p[novel], row["threshold"])
        print(name, "accuracy, recall, FPR", [round(row["test"][key], 4)
              for key in ("accuracy", "recall", "false_positive_rate")], flush=True)
    return report, checkpoints[report["selected_circuit"]]


def run(folder, output):
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(seed=SEED, features=list(FEATURES), sha256=[p[-1] for p in PARTS],
                  selection="Maximize validation balanced accuracy per model; split before fitting.")
    with threadpool_limits(limits=2):
        report["standard"], checkpoint = experiment(folder)
        checkpoint.update(features=list(FEATURES), sha256=report["sha256"])
        (output / "reupload.json").write_text(json.dumps(checkpoint, allow_nan=False))
        report["family_holdout"], _ = experiment(folder, "Exploits")
    (output / "experiments.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=DATA, type=Path)
    parser.add_argument("--output", default=Path(__file__).resolve().parent, type=Path)
    args = parser.parse_args()
    run(args.data_dir, args.output)
