"""Additional eight-input UNSW-NB15 experiment. Leaves the demo checkpoints untouched."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch

from prepare_unsw import PARTS, verify
from qshield_engine import SEED
import qshield_reupload as qr
from run_experiments import choose_threshold, fit_boost, metrics
from services import DATA, EXTENDED_FEATURES

ROOT = Path(__file__).resolve().parent


def read_frame(folder, part):
    path = folder / f"UNSW_NB15_{part[0]}-set.csv"
    verify(path, part)
    return pd.read_csv(path, usecols=[*EXTENDED_FEATURES, "label", "attack_cat"])


def partitions(training, testing, family):
    if family is not None:
        training = training[training.attack_cat != family]
        testing = testing[testing.attack_cat.isin(["Normal", family])]
    fit, validation = train_test_split(training, test_size=.2, random_state=SEED,
                                       stratify=training.label)
    return fit, validation, testing


def conservative_cutoff(labels, scores):
    """Lowest cutoff limiting false positives to at most 1 in 20 validation normals."""
    normal = np.sort(np.asarray(scores, dtype=float)[labels == 0])[::-1]
    if not len(normal) or not np.isfinite(normal).all():
        raise ValueError("Need finite scores for validation normals")
    # Predictions use >=, so exclude the entire tie at the first disallowed rank.
    return float(np.nextafter(normal[len(normal) // 20], np.inf))


def novel_mask(fit, validation, test):
    known = pd.MultiIndex.from_arrays(np.vstack((fit, validation)).T)
    return ~pd.MultiIndex.from_arrays(test.T).isin(known)


def experiment(training, testing, family):
    print("Starting", family or "standard", flush=True)
    fit, valid, test = partitions(training, testing, family)
    x, v, z = [df[list(EXTENDED_FEATURES)].to_numpy(float) for df in (fit, valid, test)]
    y, w, t = [df.label.to_numpy(int) for df in (fit, valid, test)]
    knots = qr.fit_map(x)
    ring, loss = qr.fit(qr.encode(x, knots), y, True)
    boost = fit_boost(x, y)
    def quantum(a):
        return qr.evaluate(ring, qr.encode(a, knots))[0].astype(float)
    def classical(a):
        return boost.predict_proba(a)[:, 1]
    novel = novel_mask(x, v, z)
    report = dict(withheld=family, fit=len(y), validation=len(w), test=len(t),
                  attacks=int(t.sum()), novel=int(novel.sum()), novel_attacks=int(t[novel].sum()),
                  models={})
    for name, predict in [("VQC ring", quantum), ("Boosting", classical)]:
        val = predict(v)
        cuts = {"balanced": choose_threshold(w, val), "conservative": conservative_cutoff(w, val)}
        scores = predict(z)
        rows = report["models"][name] = {}
        for policy, cut in cuts.items():
            result = rows[policy] = dict(threshold=cut, validation=metrics(w, val, cut),
                                         test=metrics(t, scores, cut),
                                         novel=metrics(t[novel], scores[novel], cut))
            m = result["test"]
            print(name, policy, "accuracy/recall/FPR", *(f"{m[k]:.2%}" for k in
                  ("accuracy", "recall", "false_positive_rate")), flush=True)
    return report, dict(knots=knots, entangled=True, loss=loss,
                        state={k: a.tolist() for k, a in ring.state_dict().items()})


def run(folder, output):
    torch.set_num_threads(2)
    output.mkdir(exist_ok=True, parents=True)
    training, testing = [read_frame(folder, part) for part in PARTS]
    families = sorted(set(training.attack_cat) - {"Normal"})
    if set(families) != set(testing.attack_cat) - {"Normal"}:
        raise ValueError("Unexpected family labels")
    report = dict(features=list(EXTENDED_FEATURES), seed=SEED, sha256=[p[-1] for p in PARTS],
                  holdouts={})
    with threadpool_limits(limits=2):
        standard, checkpoint = experiment(training, testing, None)
        report["standard"] = standard
        checkpoint.update(features=report["features"], sha256=report["sha256"])
        weights = json.dumps(checkpoint, allow_nan=False).encode()
        report["checkpoint_sha256"] = sha256(weights).hexdigest()
        for family in families:
            report["holdouts"][family], _ = experiment(training, testing, family)
    (output / "extended_vqc.json").write_bytes(weights)
    (output / "extended_results.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                                   encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.data_dir, args.output)
