"""Causal CPU features for five-minute series. No measurements are retained."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from activity_models import CPU_POINTS, ROOT, cpu_features

MAX_POINTS = 865  # three days plus the current reading
TARGET = "Inside an annotated CPU anomaly window"


def cpu_matrix(values, mode):
    """One row for every complete 73-reading history, oldest first, without padding."""
    if mode not in ("local", "history"):
        raise ValueError("Unknown CPU feature set.")
    raw = np.asarray(values)
    if raw.ndim != 1 or len(raw) < CPU_POINTS or raw.dtype.kind not in "ufi":
        raise ValueError("Supply at least 73 consecutive five-minute CPU percentages.")
    a = raw.astype(float)
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 100:
        raise ValueError("CPU percentages must be finite and in [0, 100].")
    # Compare the latest three hours with an earlier, disjoint baseline.
    # Both versions can start after 73 points. Only history keeps older readings.
    recent = 36
    length = (MAX_POINTS if mode == "history" else CPU_POINTS) - recent
    s = pd.Series(a)
    pre = s.shift(recent).rolling(length, min_periods=CPU_POINTS - recent)
    tail = s.rolling(recent)
    level = pre.median()
    scale = (pre.quantile(.75) - pre.quantile(.25)).clip(lower=.01)
    high, low = pre.max(), pre.min()
    spread = (high - low).clip(lower=.01)
    amplitude = tail.max() - tail.min()
    excursion = np.maximum(tail.max() - high, low - tail.min()).clip(lower=0)
    delta = s.diff().abs()
    prev_delta = delta.shift(recent).rolling(length - 1, min_periods=CPU_POINTS - recent - 1)
    # No absolute load, series identifier, timestamps or labels enter the model.
    return np.column_stack([
        (tail.median() - level).abs() / scale,
        (tail.mean() - level).abs() / scale,
        np.maximum(tail.max() - level, level - tail.min()) / scale,
        excursion / spread,
        amplitude / spread,
        delta.rolling(recent - 1).max() / prev_delta.max().clip(lower=.01),
        (s.rolling(6).mean() - level).abs() / scale,
        (tail.std(ddof=0) / pre.std(ddof=0).clip(lower=.01)),
    ])[CPU_POINTS-1:]


# A caller supplies a single contiguous history. Keep two days of past
# summaries plus enough raw readings to reconstruct the earliest summary.
RANK_POINTS = 577
WARMUP = 72
FILTERS = {"sustained": (36, "mean"), "peak": (72, "max")}


def ranked_scores(scores, mode):
    """Percentile of the current summary in the series' own trailing distribution."""
    width, statistic = FILTERS[mode]
    window = pd.Series(scores).rolling(width, min_periods=1)
    smoothed = window.mean() if statistic == "mean" else window.max()
    # Round away last-bit floating point differences when comparing ties.
    return smoothed.round(6).rolling(RANK_POINTS, min_periods=WARMUP).rank(pct=True).to_numpy()


def filter_scores(scores, indices, mode):
    """Never carry alert state across a break in sampling."""
    blocks = np.split(scores, np.flatnonzero(np.diff(indices) != 1) + 1)
    return np.concatenate([ranked_scores(block, mode) for block in blocks])


def cpu_report():
    return json.loads((ROOT / "cpu_results.json").read_bytes())


def _config(policy):
    if policy not in ("standard", "quiet"):
        raise ValueError("Choose standard or quiet.")
    import qshield_reupload as qr
    from activity_models import get_activity_benchmark
    report = cpu_report()
    blob = (ROOT / "activity_vqc.json").read_bytes()
    digest = sha256(blob).hexdigest()
    if digest != report["original_sha256"] or digest != get_activity_benchmark()["checkpoint_sha256"]:
        raise ValueError("Run train_cpu.py to match the current activity checkpoint.")
    ck = json.loads(blob)["cpu"]
    mode = report["adaptive"]
    return qr.restore(ck), ck["knots"], mode, report["models"][mode][policy]


def _score_run(values, config):
    """Score one contiguous series and preserve the scale used for each decision."""
    import qshield_reupload as qr
    model, knots, mode, row = config
    x = np.lib.stride_tricks.sliding_window_view(values, CPU_POINTS)
    raw = qr.evaluate(model, qr.encode(cpu_features(x), knots))[0].astype(float)
    if not np.isfinite(raw).all():
        raise ValueError("Invalid CPU model score.")
    ranked = ranked_scores(raw, mode)
    warmup = np.isnan(ranked)
    scores = np.where(warmup, raw, ranked)
    cuts = np.where(warmup, row["fallback_threshold"], row["threshold"])
    return raw, scores, cuts, warmup


def _reading(result, policy, values):
    raw, scores, cuts, warmup = result
    # Descriptive context only. Compare the most recent hour with the previous five.
    recent = float(np.median(values[-12:]))
    previous = float(np.median(values[-72:-12]))
    return dict(kind="cpu", model="VQC ring", target=TARGET, policy=policy,
                score=float(scores[-1]), threshold=float(cuts[-1]),
                raw_score=float(raw[-1]), flagged=bool(scores[-1] >= cuts[-1]),
                score_type="vqc" if warmup[-1] else "rolling_percentile",
                load_context=dict(recent_hour_median=recent, previous_five_hours_median=previous,
                                  change_percentage_points=recent-previous),
                advisory=True)


def _values(values):
    if isinstance(values, (list, tuple)) and any(isinstance(v, (bool, np.bool_)) for v in values):
        raise ValueError("Boolean CPU value.")
    a = np.asarray(values)
    if a.ndim != 1 or not CPU_POINTS <= len(a) <= 50000 or a.dtype.kind not in "ufi":
        raise ValueError("Supply 73 to 50,000 consecutive five-minute CPU percentages.")
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 100:
        raise ValueError("Expected CPU percentages in [0, 100].")
    return a.astype(float)


def predict_cpu(values, policy="standard"):
    """Latest advisory score. Input must be consecutive, oldest first."""
    a = _values(values)
    config = _config(policy)
    width = FILTERS[config[2]][0]
    needed = RANK_POINTS + width + CPU_POINTS - 2
    return _reading(_score_run(a[-needed:], config), policy, a)


def analyze_cpu_series(readings, policy="standard"):
    """Single host. Reset after gaps and group adjacent flagged readings into alerts."""
    if not isinstance(readings, (list, tuple)) or not CPU_POINTS <= len(readings) <= 50000:
        raise ValueError("Supply 73 to 50,000 timestamped readings for one host.")
    times, values, breaks = [], [], [0]
    step = timedelta(minutes=5)
    for i, row in enumerate(readings):
        if not isinstance(row, dict) or set(row) != {"timestamp", "value"}:
            raise ValueError("Expected timestamp and value for each reading.")
        try:
            t = datetime.fromisoformat(row["timestamp"])
            if t.utcoffset() is None:
                raise ValueError
            t = t.astimezone(timezone.utc)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Use an ISO timestamp with a timezone.") from None
        if times:
            delta = t - times[-1]
            if delta < step or delta % step:
                raise ValueError("Expected ordered, unique five-minute timestamps.")
            if delta > step:
                breaks.append(i)
        times.append(t)
        values.append(row["value"])
    a = _values(values)
    config = _config(policy)
    alerts, episodes = [], []
    scored = flagged = 0
    latest = None
    for start, end in zip(breaks, breaks[1:] + [len(a)]):
        latest = None
        if end - start < CPU_POINTS:
            continue
        result = _score_run(a[start:end], config)
        latest = _reading(result, policy, a[start:end])
        mask = result[1] >= result[2]
        flagged += int(mask.sum())
        scored += len(mask)
        changes = np.diff(np.r_[0, mask, 0])
        previous_stop = None
        for first, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            base = start + CPU_POINTS - 1
            alerts.append(dict(start=times[base + first].isoformat(),
                               last=times[base + stop - 1].isoformat(), readings=int(stop-first)))
            # A maximum of six observed clear readings may separate bursts.
            # Missing samples always start a separate episode.
            if previous_stop is None or first - previous_stop > 6:
                episodes.append(dict(start=alerts[-1]["start"], flagged_readings=0, alert_indices=[]))
            episode = episodes[-1]
            episode["last"] = alerts[-1]["last"]
            episode["flagged_readings"] += int(stop-first)
            episode["alert_indices"].append(len(alerts)-1)
            previous_stop = stop
    return dict(policy=policy, advisory=True, readings=len(a), scored=scored, flagged=flagged,
                gaps=len(breaks)-1, unscored=len(a)-scored, latest=latest, alerts=alerts,
                episodes=episodes)
