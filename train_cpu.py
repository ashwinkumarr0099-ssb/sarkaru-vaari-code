"""Fit CPU models on four series, select on two and report on two held-out series."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from activity_models import CPU_POINTS, ROOT, cpu_features, get_activity_benchmark
from cpu_detector import cpu_matrix, TARGET, FILTERS, filter_scores
from prepare_activity import FOLDER, SERIES, WINDOWS, CPU_EXTRA, check
import qshield_reupload as qr
from run_experiments import fit_boost, metrics
from train_activity import split_keys

LIMITS = {"standard": .10, "quiet": .02}


def series_data(frame, intervals):
    """Restart history after gaps and retain original event IDs for alert counting."""
    time = pd.to_datetime(frame.timestamp)
    if not time.is_monotonic_increasing or time.duplicated().any():
        raise ValueError("Expected ordered unique timestamps.")
    events = np.zeros(len(time), dtype=int)
    for i, (start, end) in enumerate(intervals, 1):
        events[time.between(pd.Timestamp(start), pd.Timestamp(end)).to_numpy()] = i
    parts = []
    gaps = np.flatnonzero(time.diff().ne(pd.Timedelta(minutes=5)).to_numpy())
    for start, end in zip(gaps, [*gaps[1:], len(frame)]):
        if end - start < CPU_POINTS:
            continue
        a = frame.value.to_numpy(float)[start:end]
        parts.append(dict(local=cpu_matrix(a, "local"), history=cpu_matrix(a, "history"),
                          original=cpu_features(np.lib.stride_tricks.sliding_window_view(a, CPU_POINTS)),
                          event=events[start+CPU_POINTS-1:end],
                          index=np.arange(start+CPU_POINTS-1, end)))
    if not parts:
        raise ValueError("No complete windows in CPU series.")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def load(names):
    intervals = json.loads((FOLDER / WINDOWS).read_bytes())
    return {name: series_data(pd.read_csv(FOLDER / name), intervals["realAWSCloudwatch/" + name])
            for name in names}


def flatten(series, key):
    return np.concatenate([rows[key] for rows in series.values()])


def cutoff(y, scores, limit):
    """Maximum recall under the validation FP budget. Exclude ties at the boundary."""
    normal = np.sort(np.asarray(scores, dtype=float)[y == 0])[::-1]
    if not 0 <= limit < 1 or not len(normal) or not np.isfinite(scores).all():
        raise ValueError("Missing validation normals, invalid budget or invalid scores.")
    return float(np.nextafter(normal[int(limit * len(normal))], np.inf))


def evaluate(series, scores, cut, *, adaptive=False):
    truth = flatten(series, "event") > 0
    result = metrics(truth, scores, cut)
    # The two warm-up states use different score scales. Only compare binary
    # decisions for adaptive policies, never rank mixed scales for AP.
    if not adaptive:
        result["average_precision"] = float(average_precision_score(truth, scores))
    details = result["series"] = {}
    offset = 0
    for name, rows in series.items():
        event = rows["event"]
        flags = scores[offset:offset+len(event)] >= cut
        offset += len(event)
        false = flags & (event == 0)
        # Adjacent false readings count as one burst, split at any gap or clear reading.
        starts = false & np.r_[True, (~false[:-1]) | (np.diff(rows["index"]) != 1)]
        details[name] = dict(n=len(event), tp=int(sum(flags & (event > 0))), fp=int(false.sum()),
                             positives=int((event > 0).sum()), false_bursts=int(starts.sum()),
                             windows=len(set(event) - {0}), hit=len(set(event[flags]) - {0}))
    return result


def quantum(model, knots, x):
    return qr.evaluate(model, qr.encode(x, knots))[0].astype(float)


def fit_candidates(train, validation):
    y = (flatten(train, "event") > 0).astype(int)
    w = (flatten(validation, "event") > 0).astype(int)
    candidates, records = {}, {}
    for mode in ("local", "history"):
        x = flatten(train, mode)
        knots = qr.fit_map(x)
        model, loss = qr.fit(qr.encode(x, knots), y, True)
        p = quantum(model, knots, flatten(validation, mode))
        cut = cutoff(w, p, LIMITS["standard"])
        records[mode] = metrics(w, p, cut)
        candidates[mode] = (model, knots, loss)
        print("Validation", mode, records[mode], flush=True)
    selected = max(records, key=lambda m: records[m]["balanced_accuracy"])
    return selected, candidates[selected], records


def adaptive_scores(data, raw, mode):
    segments = np.split(raw, np.cumsum([len(row["index"]) for row in data.values()])[:-1])
    return np.concatenate([filter_scores(p, rows["index"], mode)
                           for p, rows in zip(segments, data.values())])


def adaptive_policies(report, val, old_predict):
    raw = old_predict(val)
    y = flatten(val, "event") > 0
    for mode in FILTERS:
        ranked = adaptive_scores(val, raw, mode)
        ready = np.isfinite(ranked)
        policies = report["models"][mode] = {}
        for policy, limit in LIMITS.items():
            # Keep original-model decisions where too little rank history exists.
            base = report["models"]["Original VQC"][policy]["threshold"]
            fallback = raw[~ready] >= base
            budget = int((~y).sum() * limit) - int((fallback & ~y[~ready]).sum())
            negatives = np.sort(ranked[ready & ~y])[::-1]
            if not 0 <= budget < len(negatives):
                raise ValueError("Infeasible false-positive budget")
            cut = float(np.nextafter(negatives[budget], np.inf))
            combined = np.where(ready, ranked, (raw >= base).astype(float))
            policies[policy] = dict(threshold=cut, fallback_threshold=base,
                                    validation=evaluate(val, combined, cut, adaptive=True))
    report["adaptive"] = max(FILTERS, key=lambda m:
        report["models"][m]["standard"]["validation"]["balanced_accuracy"])


def assess_adaptive(report, data, old_predict):
    raw = old_predict(data)
    for mode in FILTERS:
        ranked = adaptive_scores(data, raw, mode)
        for policy, row in report["models"][mode].items():
            scores = np.where(np.isfinite(ranked), ranked, (raw >= row["fallback_threshold"]).astype(float))
            r = row["test"] = evaluate(data, scores, row["threshold"], adaptive=True)
            print(mode, policy, r, flush=True)


def external_check(report, old_predict):
    """Three additional series evaluated after model and threshold selection."""
    labels = json.loads((FOLDER / WINDOWS).read_bytes())
    extra = {}
    for key in CPU_EXTRA:
        path = FOLDER / Path(key).name
        check(key, path.read_bytes())
        extra[path.name] = series_data(pd.read_csv(path), labels[key])
    raw = old_predict(extra)
    mode = report["adaptive"]
    ranked = adaptive_scores(extra, raw, mode)
    old_cut = report["models"]["Original VQC"]["original"]["threshold"]
    results = report["external"] = {"original": evaluate(extra, raw, old_cut)}
    for policy, row in report["models"][mode].items():
        scores = np.where(np.isfinite(ranked), ranked, (raw >= row["fallback_threshold"]).astype(float))
        results[policy] = evaluate(extra, scores, row["threshold"], adaptive=True)
    report["external_hashes"] = CPU_EXTRA


def run():
    torch.set_num_threads(2)
    for name in [WINDOWS, *SERIES]:
        check(name, (FOLDER / name).read_bytes())
    digest = sha256((ROOT / "activity_vqc.json").read_bytes()).hexdigest()
    if digest != get_activity_benchmark()["checkpoint_sha256"]:
        raise ValueError("Original activity model and benchmark do not match")
    fit_names, val_names, test_names = split_keys(SERIES, (4, 2, 2))
    train, val = load(fit_names), load(val_names)
    mode, (model, knots, loss), candidates = fit_candidates(train, val)
    checkpoint = dict(mode=mode, entangled=True, knots=knots, loss=loss,
                      state={k: v.tolist() for k, v in model.state_dict().items()})
    blob = json.dumps(checkpoint, allow_nan=False).encode()
    boost = fit_boost(flatten(train, mode), (flatten(train, "event") > 0).astype(int))
    original = json.loads((ROOT / "activity_vqc.json").read_bytes())["cpu"]
    old_model = qr.restore(original)
    functions = {
        "VQC ring": lambda s: quantum(model, knots, flatten(s, mode)),
        "Boosting": lambda s: boost.predict_proba(flatten(s, mode))[:, 1],
        "Original VQC": lambda s: quantum(old_model, original["knots"], flatten(s, "original"))
    }
    report = dict(selected=mode, target=TARGET, limits=LIMITS, candidates=candidates,
                  fit=fit_names, validation=val_names, test=test_names, models={},
                  checkpoint_sha256=sha256(blob).hexdigest())
    for name, fn in functions.items():
        scores = fn(val)
        policies = report["models"][name] = {}
        for policy, limit in LIMITS.items():
            cut = cutoff(flatten(val, "event") > 0, scores, limit)
            policies[policy] = dict(threshold=cut, validation=evaluate(val, scores, cut))
    baseline = get_activity_benchmark()["cpu"]["models"]["VQC ring"]
    report["models"]["Original VQC"]["original"] = dict(threshold=baseline["threshold"])
    adaptive_policies(report, val, functions["Original VQC"])
    print("Selected", mode, report["adaptive"], flush=True)
    test = load(test_names)
    for name, fn in functions.items():
        scores = fn(test)
        for policy, row in report["models"][name].items():
            r = row["test"] = evaluate(test, scores, row["threshold"])
            print(name, policy, *(round(r[k], 4) for k in
                  ("balanced_accuracy", "recall", "false_positive_rate", "fp", "tp")), flush=True)
    assess_adaptive(report, test, functions["Original VQC"])
    old = report["models"]["Original VQC"]["original"]["test"]
    if any(old[k] != baseline["test"][k] for k in ("tn", "tp", "fn", "fp")):
        raise ValueError("Prior CPU test counts changed")
    external_check(report, functions["Original VQC"])
    report["original_sha256"] = digest
    (ROOT / "cpu_vqc.json").write_bytes(blob)
    (ROOT / "cpu_results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
