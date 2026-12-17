"""Offline activity scores. No collection, identity storage or account actions."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
KINDS = ("typing", "cpu")
CPU_POINTS = 73
TIMINGS = 31
REFERENCE = 200


def _numbers(values, columns):
    raw = np.asarray(values)
    if raw.dtype.kind not in "ufi" or raw.ndim != 2 or raw.shape[1] != columns:
        raise ValueError(f"Expected rows of {columns} numeric values")
    a = raw.astype(float)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError("Expected finite observations")
    return a


def typing_features(reference, attempts):
    """Return aggregate timing deviations. Rows follow the CMU 31-column timing order."""
    ref = _numbers(reference, TIMINGS)
    x = _numbers(attempts, TIMINGS)
    if len(ref) != REFERENCE or np.abs(ref).max() > 3600 or np.abs(x).max() > 3600:
        raise ValueError("Supply 200 reference rows and timing intervals in seconds")
    center = np.median(ref, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(ref - center), axis=0), .005)
    z = np.abs(x - center) / scale
    # H, DD and UD timing columns repeat, ending with a final key hold.
    hold, down, gap = (z[:, i::3] for i in range(3))
    return np.column_stack((hold.mean(1), down.mean(1), gap.mean(1), np.median(z, axis=1),
                            hold.max(1), down.max(1), gap.max(1), (z > 3).mean(1)))


def cpu_features(windows):
    """73 consecutive five-minute CPU percentages ending at the observation."""
    x = _numbers(windows, CPU_POINTS)
    if x.min() < 0 or x.max() > 100:
        raise ValueError("Expected CPU percentages in [0, 100]")
    old, now = x[:, :-1], x[:, -1]
    center = np.median(old, axis=1)
    scale = np.maximum(np.median(np.abs(old - center[:, None]), axis=1) * 1.4826, .01)
    short = x[:, -6:]
    return np.column_stack((now, np.abs(now - center) / scale, np.abs(now - old[:, -1]) / scale,
                            np.abs(short.mean(1) - center) / scale, short.std(1) / scale,
                            np.ptp(short, axis=1) / scale, (old < now[:, None]).mean(1),
                            np.abs(x[:, -12:].mean(1) - center) / scale))


def get_activity_benchmark():
    return json.loads((ROOT / "activity_results.json").read_bytes())


def analyze_behavior(kind, values, reference=None):
    """One offline prediction. Accept numeric summaries only and return no raw observations."""
    if kind == "typing" and reference is not None:
        features = typing_features(reference, [values])
    elif kind == "cpu" and reference is None:
        from cpu_detector import predict_cpu
        return predict_cpu(values)
    else:
        raise ValueError("Use typing with reference timings or cpu without a reference.")
    report = get_activity_benchmark()
    blob = (ROOT / "activity_vqc.json").read_bytes()
    if sha256(blob).hexdigest() != report["checkpoint_sha256"]:
        raise ValueError("Activity checkpoint and results do not match.")
    import qshield_reupload as qr
    ck = json.loads(blob)[kind]
    cutoff = report[kind]["models"]["VQC ring"]["threshold"]
    score = float(qr.evaluate(qr.restore(ck), qr.encode(features, ck["knots"]))[0][0])
    if not np.isfinite(score):
        raise RuntimeError("Invalid activity model score")
    return dict(kind=kind, model="VQC ring", score=score, threshold=cutoff,
                flagged=score >= cutoff, target=report[kind]["target"])
