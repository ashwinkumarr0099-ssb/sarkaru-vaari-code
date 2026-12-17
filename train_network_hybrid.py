"""Lower false alarms at specified validation recall targets. No changes to the VQC."""
from hashlib import sha256
import json

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch

import services as api
import qshield_reupload as qr
from network_hybrid import ROOT, POLICIES, hybrid_features, tree_scores
from run_extended import read_frame, novel_mask, PARTS
from run_experiments import fit_boost, metrics, SEED


def recall_cutoff(y, scores, percent):
    """Highest observed cutoff including at least the requested share of positives."""
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if (not 0 < percent <= 100 or scores.shape != y.shape or y.ndim != 1
            or not np.isfinite(scores).all() or not np.any(y == 1)):
        raise ValueError("Need positive validation rows and a valid recall target")
    positive = np.sort(scores[y == 1])
    needed = (len(positive) * percent + 99) // 100
    return float(positive[-needed])


def export_boost(estimator):
    """Export the fitted numeric binary trees from the pinned sklearn version."""
    trees = []
    for predictors in estimator._predictors:
        tree, = predictors
        if tree.nodes["is_categorical"].any():
            raise ValueError("Categorical trees are unsupported")
        trees.append([float(n["value"]) if n["is_leaf"] else
                      [int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"])]
                      for n in tree.nodes])
    return dict(columns=int(estimator.n_features_in_),
                intercept=float(estimator._baseline_prediction.item()), trees=trees)


def compare(y, categories, known_mask, baseline, predicted):
    changed = baseline != predicted
    return dict(
        false_alerts_removed=int((changed & baseline & (y == 0)).sum()),
        new_false_alerts=int((changed & predicted & (y == 0)).sum()),
        newly_caught=int((changed & predicted & (y == 1)).sum()),
        newly_missed=int((changed & baseline & (y == 1)).sum()),
        families={name: dict(attacks=int(mask.sum()), baseline=int(baseline[mask].sum()),
                             caught=int(predicted[mask].sum()),
                             novel_attacks=int((mask & ~known_mask).sum()),
                             novel_caught=int((mask & ~known_mask & predicted).sum()))
                  for name in sorted(set(categories[y == 1]))
                  for mask in [categories == name]})


def run():
    torch.set_num_threads(2)
    original = api.get_extended_results()
    weights = (ROOT / "extended_vqc.json").read_bytes()
    if sha256(weights).hexdigest() != original["checkpoint_sha256"]:
        raise ValueError("Wrong circuit checkpoint")
    ck = json.loads(weights)
    fields = list(api.EXTENDED_FEATURES)
    training = read_frame(api.DATA, PARTS[0])
    fit, valid = train_test_split(training, test_size=.2, random_state=SEED, stratify=training.label)
    x, v = (df[fields].to_numpy(float) for df in (fit, valid))
    y, w = (df.label.to_numpy(int) for df in (fit, valid))
    if qr.fit_map(x) != ck["knots"]:
        raise ValueError("Training split does not match circuit feature map")
    ring = qr.restore(ck)
    print("Fitting classical control and hybrid", flush=True)
    control = fit_boost(x, y)
    hybrid = fit_boost(hybrid_features(x, ck), y)
    exported = export_boost(hybrid)
    blob = json.dumps(exported, separators=(",", ":"), allow_nan=False).encode()
    portable = json.loads(blob)
    def score(rows):
        hx = hybrid_features(rows, ck)
        scores = tree_scores(hx, portable)
        np.testing.assert_allclose(scores, hybrid.predict_proba(hx)[:, 1], rtol=0, atol=1e-12)
        return {"VQC ring": qr.evaluate(ring, qr.encode(rows, ck["knots"]))[0].astype(float),
                "Boosting": control.predict_proba(rows)[:, 1], "Hybrid": scores}

    report = dict(seed=SEED, features=fields, fit=len(x), validation=len(v),
                  validation_targets=POLICIES, models={}, sha256=original["sha256"],
                  circuit_sha256=original["checkpoint_sha256"], trees_sha256=sha256(blob).hexdigest())
    for name, p in score(v).items():
        rows = report["models"][name] = {}
        for key, percent in POLICIES.items():
            cut = recall_cutoff(w, p, percent)
            rows[key] = dict(threshold=cut, validation=metrics(w, p, cut))
        if name != "Hybrid":
            rows["balanced"] = dict(threshold=original["standard"]["models"][name]["balanced"]["threshold"])
        print(name, "cutoffs", [row["threshold"] for row in rows.values()], flush=True)

    # Only read test outcomes after training and cutoff selection.
    test = read_frame(api.DATA, PARTS[1])
    z, t = test[fields].to_numpy(float), test.label.to_numpy(int)
    novel = novel_mask(x, v, z)
    report.update(test=len(z), attacks=int(t.sum()), novel=int(novel.sum()))
    candidates = score(z)
    baseline = candidates["VQC ring"] >= report["models"]["VQC ring"]["balanced"]["threshold"]
    for name, p in candidates.items():
        for policy, row in report["models"][name].items():
            cut = row["threshold"]
            r = row["test"] = metrics(t, p, cut)
            row["novel"] = metrics(t[novel], p[novel], cut)
            if policy == "balanced":
                saved = original["standard"]["models"][name][policy]["test"]
                if any(saved[k] != r[k] for k in ("tp", "tn", "fp", "fn")):
                    raise ValueError("Original test counts changed")
            if name == "Hybrid":
                row["changes"] = compare(t, test.attack_cat.to_numpy(), ~novel, baseline, p >= cut)
            print(name, policy, "accuracy/recall/FPR/FP/FN",
                  *(round(r[k], 5) for k in ("accuracy","recall","false_positive_rate","fp","fn")),
                  flush=True)
    (ROOT / "network_hybrid.json").write_bytes(blob)
    (ROOT / "network_results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
