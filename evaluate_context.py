"""Offline UNSW-NB15 comparison. Reuse the frozen VQC, fit only the new classical trees."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"

    def offline(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.sendmsg"}:
            raise PermissionError("Offline evaluation")
    sys.addaudithook(offline)

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

import services as api
from network_context import CONTEXT_FEATURES as FIELDS, normal_profile, distance_model, context_matrix
from network_hybrid import tree_scores
from prepare_unsw import verify, PARTS
from run_extended import conservative_cutoff, novel_mask
from run_experiments import SEED, fit_boost, choose_threshold, metrics
from train_network_hybrid import export_boost, recall_cutoff
import qshield_reupload as qr


def load(part):
    path = api.DATA / f"UNSW_NB15_{part[0]}-set.csv"
    verify(path, part)
    return pd.read_csv(path, usecols=[*FIELDS, "attack_cat", "label"])


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def evaluate(labels, families, scores, threshold):
    by_family = {}
    for family in sorted(set(families[labels == 1])):
        mask = families == family
        by_family[family] = dict(attacks=int(mask.sum()), caught=int((scores[mask] >= threshold).sum()))
    return dict(test=metrics(labels, scores, threshold), families=by_family)


def run(output):
    base = api.get_hybrid_benchmark()
    weights = (api.ROOT / "extended_vqc.json").read_bytes()
    if sha256(weights).hexdigest() != base["circuit_sha256"]:
        raise ValueError("Unexpected circuit checkpoint")
    ck = json.loads(weights)
    training = load(PARTS[0])
    fit, val = train_test_split(training, test_size=.2, stratify=training.label, random_state=SEED)
    x, v = (df[list(FIELDS)].to_numpy(float) for df in (fit, val))
    y, w = (df.label.to_numpy(int) for df in (fit, val))
    if qr.fit_map(x[:, :8]) != ck["knots"]:
        raise ValueError("Unexpected circuit training split")
    # No attack examples or scores enter the novelty model or its calibration.
    profile = normal_profile(x[y == 0, :8])
    distance = distance_model(profile)
    normal_val = distance(v[w == 0, :8])[0]
    dcut = float(np.nextafter(np.sort(normal_val)[::-1][len(normal_val)//100], np.inf))
    print("Fitting classical and augmented controls", flush=True)
    classical = fit_boost(x, y)
    hybrid = fit_boost(context_matrix(x, ck), y)
    trees = export_boost(hybrid)
    _, prev_cut, previous = api._network_predictor(api.EXTENDED_FEATURES, "hybrid_recall")

    def scores(rows):
        augmented = context_matrix(rows, ck)
        p = tree_scores(augmented, trees)
        np.testing.assert_allclose(p, hybrid.predict_proba(augmented)[:, 1], atol=1e-12, rtol=0)
        return {"Context hybrid": p, "Context boosting": classical.predict_proba(rows)[:, 1],
                "Original hybrid": previous(rows[:, :8])}

    report = dict(seed=SEED, features=list(FIELDS), sha256=base["sha256"], fit=len(x), validation=len(v),
                  models={}, artifacts={"extended_vqc.json": base["circuit_sha256"],
                                        "network_hybrid.json": base["trees_sha256"]})
    for name, p in scores(v).items():
        cuts = {"hybrid_quiet": conservative_cutoff(w, p), "hybrid_recall": recall_cutoff(w, p, 96)}
        if name != "Original hybrid":
            cuts["balanced"] = choose_threshold(w, p)
        elif cuts["hybrid_recall"] != prev_cut:
            raise ValueError("Unexpected high-recall operating point")
        report["models"][name] = {k: dict(threshold=c, validation=metrics(w, p, c)) for k, c in cuts.items()}

    # Evaluate only after all choices are frozen.
    test = load(PARTS[1])
    z, t, families = test[list(FIELDS)].to_numpy(float), test.label.to_numpy(int), test.attack_cat.to_numpy()
    report.update(test=len(z), attacks=int(t.sum()))
    unseen = novel_mask(x, v, z)
    report["new_context_rows"] = int(unseen.sum())
    candidates = scores(z)
    for name, p in candidates.items():
        for policy, record in report["models"][name].items():
            cut = record["threshold"]
            record.update(evaluate(t, families, p, cut), new_context=metrics(t[unseen], p[unseen], cut))
            r = record["test"]
            print(name, policy, "TP FN FP recall FPR accuracy", *(round(r[k], 5) for k in
                  ("tp", "fn", "fp", "recall", "false_positive_rate", "accuracy")),
                  "Fuzzers", record["families"]["Fuzzers"]["caught"])
    d = distance(z[:, :8])[0]
    advisory = d >= dcut
    normal = report["normal_only"] = dict(threshold=dcut, fit=int((y == 0).sum()), cells=len(profile["cells"]),
        validation=len(normal_val), validation_fp=int((normal_val >= dcut).sum()),
        **evaluate(t, families, d, dcut), extra_reviews={})
    for name in ("Original hybrid", "Context hybrid"):
        clear = candidates[name] < report["models"][name]["hybrid_recall"]["threshold"]
        normal["extra_reviews"][name] = dict(attacks=int((advisory & clear & (t == 1)).sum()),
                                              normals=int((advisory & clear & (t == 0)).sum()))
    blobs = {"context_trees.json": encode(trees), "normal_profile.json": encode(profile)}
    output.mkdir(exist_ok=True, parents=True)
    for name, blob in blobs.items():
        report["artifacts"][name] = sha256(blob).hexdigest()
        (output / name).write_bytes(blob)
    (output / "context_results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=api.ROOT)
    with threadpool_limits(limits=2):
        run(parser.parse_args().output)
