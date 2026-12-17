"""Train the two offline activity benchmarks using disjoint participants or CPU series."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch

from activity_models import typing_features, cpu_features, CPU_POINTS, REFERENCE, ROOT
from prepare_activity import CMU, WINDOWS, SERIES, HASHES, FOLDER, check
from qshield_engine import SEED
import qshield_reupload as qr
from run_experiments import choose_threshold, metrics, fit_boost


def split_keys(keys, sizes):
    order = np.random.default_rng(SEED).permutation(sorted(keys))
    if len(order) != sum(sizes):
        raise ValueError("Unexpected number of groups")
    return [part.tolist() for part in np.split(order, np.cumsum(sizes)[:-1])]


def typing_data():
    frame = pd.read_csv(FOLDER / CMU).sort_values(["subject", "sessionIndex", "rep"])
    if (frame.shape != (20400, 34) or frame.duplicated(["subject", "sessionIndex", "rep"]).any()
            or not frame.groupby(["subject", "sessionIndex"]).size().eq(50).all()):
        raise ValueError("Unexpected timing records")
    people = {name: group.iloc[:, 3:].to_numpy(float) for name, group in frame.groupby("subject")}
    parts = []
    for keys in split_keys(people, (31, 10, 10)):
        rows, labels = [], []
        for i, key in enumerate(keys):
            reference, own = np.split(people[key], [REFERENCE])
            # Rotate the mismatched participant across trials within this split only.
            other = np.stack([people[keys[(i + 1 + j % (len(keys)-1)) % len(keys)]][REFERENCE+j]
                              for j in range(len(own))])
            rows.append(typing_features(reference, np.vstack((own, other))))
            labels.extend([0] * len(own) + [1] * len(other))
        parts.append((np.vstack(rows), np.array(labels), len(keys)))
    return parts


def cpu_windows(frame, intervals):
    t = pd.to_datetime(frame.timestamp)
    if not t.is_monotonic_increasing or t.duplicated().any():
        raise ValueError("Expected ordered unique timestamps")
    windows = np.lib.stride_tricks.sliding_window_view(frame.value.to_numpy(float), CPU_POINTS)
    # Only use histories with no missing five-minute readings.
    ok = t.diff().eq(pd.Timedelta(minutes=5)).rolling(CPU_POINTS-1).sum().eq(CPU_POINTS-1)
    y = np.zeros(len(frame), dtype=int)
    for start, end in intervals:
        y[t.between(pd.Timestamp(start), pd.Timestamp(end)).to_numpy()] = 1
    return cpu_features(windows[ok.to_numpy()[CPU_POINTS-1:]]), y[ok.to_numpy()]


def cpu_data():
    labels = json.loads((FOLDER / WINDOWS).read_bytes())
    parts = []
    for files in split_keys(SERIES, (4, 2, 2)):
        rows = [cpu_windows(pd.read_csv(FOLDER / f), labels["realAWSCloudwatch/" + f]) for f in files]
        x, y = zip(*rows)
        parts.append((np.vstack(x), np.concatenate(y), files))
    return parts


def train(parts, target):
    (x, y, _), (v, w, _), (z, t, _) = parts
    result = dict(target=target, models={})
    for name, (_, labels, groups) in zip(("fit", "validation", "test"), parts):
        if set(np.unique(labels)) != {0, 1}:
            raise ValueError("Every split needs both classes.")
        result[name] = dict(groups=groups, n=len(labels), positives=int(labels.sum()))
    knots = qr.fit_map(x)
    model, loss = qr.fit(qr.encode(x, knots), y, True)
    boost = fit_boost(x, y)
    def quantum(a):
        return qr.evaluate(model, qr.encode(a, knots))[0].astype(float)
    def classical(a):
        return boost.predict_proba(a)[:, 1]
    for name, fn in [("VQC ring", quantum), ("Boosting", classical)]:
        val = fn(v)
        cut = choose_threshold(w, val)
        scores = fn(z)
        row = result["models"][name] = dict(threshold=cut, validation=metrics(w, val, cut),
            test=metrics(t, scores, cut), average_precision=float(average_precision_score(t, scores)))
        print(name, row["test"], flush=True)
    return result, dict(knots=knots, entangled=True, loss=loss,
                        state={k: a.tolist() for k, a in model.state_dict().items()})


def run():
    torch.set_num_threads(2)
    for name in HASHES:
        check(name, (FOLDER / name).read_bytes())
    report = dict(seed=SEED, sources=HASHES)
    checkpoints = {}
    with threadpool_limits(limits=2):
        for kind, loader, target in [
                ("typing", typing_data, "Different participant from reference profile"),
                ("cpu", cpu_data, "Inside an annotated CPU anomaly window")]:
            print(kind, flush=True)
            report[kind], checkpoints[kind] = train(loader(), target)
    blob = json.dumps(checkpoints, allow_nan=False).encode()
    report["checkpoint_sha256"] = sha256(blob).hexdigest()
    (ROOT / "activity_vqc.json").write_bytes(blob)
    (ROOT / "activity_results.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                                 encoding="utf-8")


if __name__ == "__main__":
    run()
