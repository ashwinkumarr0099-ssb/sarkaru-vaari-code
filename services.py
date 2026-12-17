"""QShield v1. Public functions return JSON-compatible values. No UI imports."""
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from threading import RLock
from math import isfinite
import os
import json
import hashlib
from activity import analyze_activity, analyze_activity_csv, get_activity_demo

FEATURES = ("dur", "spkts", "sbytes", "rate")
EXTENDED_FEATURES = FEATURES + ("dpkts", "dbytes", "sttl", "ct_dst_sport_ltm")
MODELS = ("Quantum VQC", "Logistic Regression", "Random Forest")
ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("QSHIELD_DATA", ROOT / "data"))
if "QSHIELD_DATA" not in os.environ and not any(DATA.glob("*.csv")) and os.name == "nt":
    workspace = Path("C:/workspace/QShield/data")
    if workspace.is_dir():
        DATA = workspace
_lock = RLock()


def _files():
    files = {}
    for p in DATA.glob("*.csv"):
        key = p.name.lower().replace("-", "_")
        if key in files and key.startswith("unsw_nb15_"):
            raise ValueError(f"Duplicate partition in {DATA}: {key}")
        files[key] = p
    paths = [files.get(f"unsw_nb15_{part}_set.csv") for part in ("training", "testing")]
    if (any(paths) or os.environ.get("QSHIELD_DATA")) and not all(paths):
        raise ValueError(f"Provide both UNSW-NB15 training and testing CSVs in {DATA}.")
    return tuple(p for p in paths if p)


def get_status():
    """Cheap check. Model fitting starts only with the first data request."""
    demo = not _files()
    return dict(demo=demo, dataset="Synthetic demo" if demo else "UNSW-NB15",
                features=list(FEATURES), models=list(MODELS), qubits=4, layers=2)


def _validate(record):
    if not isinstance(record, dict) or set(record) != set(FEATURES):
        raise ValueError("Provide exactly dur, spkts, sbytes and rate.")
    values = []
    for key in FEATURES:
        try:
            value = float(record[key])
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Invalid number for {key}.") from None
        if isinstance(record[key], bool) or not isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative.")
        if key in ("spkts", "sbytes") and not value.is_integer():
            raise ValueError(f"{key} must be a whole number.")
        values.append(value)
    return values


@lru_cache(maxsize=1)
def _fit(signature):
    from qshield_engine import train
    paths = [item[0] for item in signature]
    checkpoint = None
    if paths:
        hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
        from prepare_unsw import PARTS
        if hashes == [part[-1] for part in reversed(PARTS)]:
            raise ValueError("UNSW-NB15 partitions are reversed. Training requires 175,341 rows.")
        for file in (DATA.parent / "models" / "vqc.json", ROOT / "vqc_unsw.json"):
            if file.is_file():
                candidate = json.loads(file.read_text(encoding="utf-8"))
                if (candidate.get("version") == 1 and candidate.get("sha256") == hashes
                        and candidate.get("features") == list(FEATURES)):
                    checkpoint = candidate
                    break
    return train(paths, FEATURES, checkpoint=checkpoint)


def _engine():
    paths = _files()
    return _fit(tuple((p, p.stat().st_mtime_ns, p.stat().st_size) for p in paths))


def _label(v):
    return "Attack" if v >= 0.5 else "Normal"


def analyze_record(record):
    """Scores indicate attack tendency, not calibrated confidence."""
    values = _validate(record)
    with _lock:
        engine = _engine()
        x = engine.transform([values])
        predictions = []
        for name, model in zip(MODELS, engine.models):
            start = perf_counter()
            score = float(model(x)[0])
            ms = (perf_counter() - start) * 1000
            if not isfinite(score):
                raise RuntimeError("Model produced a nonfinite score.")
            score = max(0.0, min(1.0, score))
            predictions.append(dict(model=name, prediction=_label(score),
                                    score=score, inference_ms=ms))
        disagree = len({p["prediction"] for p in predictions}) > 1
        return dict(predictions=predictions, disagreement=disagree,
                    observations=engine.observations(values))


def get_benchmark():
    """Test metrics are fractions. No timing from the training run is reused."""
    from copy import deepcopy
    with _lock:
        engine = _engine()
        return dict(train_size=engine.train_size, test_size=len(engine.y),
                    metrics=[dict(model=name, **{k: row[k] for k in (
                        "accuracy", "precision", "recall", "f1", "false_positive_rate")})
                             for name, row in zip(MODELS, engine.metrics)],
                    loss=deepcopy(engine.loss))


def get_replay(limit=10):
    """Return labelled holdout rows. Never read or capture live traffic."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer from 1 to 100.")
    with _lock:
        engine = _engine()
        # Source CSVs may be ordered by class. Keep the replay stable across requests.
        import random
        ids = random.Random(42).sample(range(len(engine.y)), min(100, len(engine.y)))
        return [dict(record=dict(zip(FEATURES, engine.test[i].tolist())),
                     actual=_label(engine.y[i])) for i in ids[:limit]]


def get_experiments():
    """Offline UNSW-NB15 comparison, independent of live replay/demo mode."""
    return json.loads((ROOT / "experiments.json").read_text(encoding="utf-8"))


def get_activity_benchmark():
    """Results for typing mismatches and annotated CPU windows."""
    from activity_models import get_activity_benchmark as benchmark
    return benchmark()


def get_cpu_benchmark():
    """CPU history policies, original model, and independent series results."""
    from cpu_detector import cpu_report
    return cpu_report()


def analyze_cpu_series(readings, policy="standard"):
    """Timestamped CPU series for a single host. No collection or persistence."""
    from cpu_detector import analyze_cpu_series as analyze
    return analyze(readings, policy)


def analyze_behavior(kind, values, reference=None):
    """Score supplied numeric timings or CPU history, without collecting telemetry."""
    from activity_models import analyze_behavior as predict
    return predict(kind, values, reference)


def review_incident(flow, activity_csv=None, observations=(), *, network_policy="balanced"):
    """One recorded flow plus optional pseudonymous, time-aligned evidence."""
    from correlation import correlate
    if (not isinstance(flow, dict) or not {"observed_at", "record"} <= set(flow)
            or set(flow) - {"observed_at", "record", "host", "user"}):
        raise ValueError("Provide observed_at and record with optional host and user.")
    record = flow["record"]
    if isinstance(record, dict) and set(record) == set(EXTENDED_FEATURES):
        network = analyze_extended(record, policy=network_policy)
    else:
        if network_policy != "balanced":
            raise ValueError("Only extended eight-field records support another cutoff.")
        network = analyze_reupload(record)
    return correlate(flow, network, activity_csv, observations)


def get_incident_demo():
    """The flow and its association with both activity windows are synthetic."""
    demo = get_activity_demo()
    flow = dict(observed_at="2026-01-01T06:22:00Z", host="demo-host", user="demo-user",
                record=dict(dur=.25, spkts=10, sbytes=840, rate=76.))
    return dict(demo=True, source="Synthetic correlation walkthrough",
                incident=review_incident(flow, demo["csv"]))


def get_extended_results():
    """Recorded eight-field benchmarks. Each holdout uses separately fitted models."""
    from prepare_unsw import PARTS
    report = json.loads((ROOT / "extended_results.json").read_text(encoding="utf-8"))
    if report["features"] != list(EXTENDED_FEATURES) or report["sha256"] != [p[-1] for p in PARTS]:
        raise ValueError("Extended benchmark data or feature order mismatch")
    return report


def get_hybrid_benchmark():
    """Eight-field network comparison using common validation recall targets."""
    from network_hybrid import report
    summary = report()
    base = get_extended_results()
    if (summary["circuit_sha256"] != base["checkpoint_sha256"]
            or summary["features"] != base["features"] or summary["sha256"] != base["sha256"]):
        raise ValueError("Hybrid report does not match the extended network model.")
    return summary


def _extended_values(record):
    if not isinstance(record, dict) or set(record) != set(EXTENDED_FEATURES):
        raise ValueError("Provide exactly " + ", ".join(EXTENDED_FEATURES) + ".")
    values = _validate({k: record[k] for k in FEATURES})
    for key in EXTENDED_FEATURES[len(FEATURES):]:
        try:
            value = float(record[key])
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Invalid number for {key}.") from None
        if isinstance(record[key], bool) or not value.is_integer() or value < 0:
            raise ValueError(f"{key} must be a nonnegative whole number.")
        if key == "sttl" and value > 255:
            raise ValueError("sttl must be between 0 and 255.")
        values.append(value)
    return values


def analyze_extended(record, policy="balanced"):
    """Score eight fields with the original VQC or an explicit hybrid policy."""
    from network_hybrid import POLICIES
    if policy not in ("balanced", "conservative", *POLICIES):
        raise ValueError("Choose balanced, conservative, hybrid or hybrid_recall.")
    values = _extended_values(record)
    report = get_extended_results()
    weights = (ROOT / "extended_vqc.json").read_bytes()
    if hashlib.sha256(weights).hexdigest() != report["checkpoint_sha256"]:
        raise ValueError("Extended checkpoint does not match the benchmark.")
    checkpoint = json.loads(weights)
    if (checkpoint["features"] != report["features"] or checkpoint["sha256"] != report["sha256"]
            or not checkpoint["entangled"]):
        raise ValueError("Unexpected extended checkpoint configuration.")
    if policy in POLICIES:
        from network_hybrid import predict
        start = perf_counter()
        score, cutoff = predict(values, checkpoint, report["checkpoint_sha256"], policy)
        return dict(_result("Hybrid VQC ring + boosting", score, cutoff, start), policy=policy)
    import numpy as np
    import qshield_reupload as qr
    cutoff = report["standard"]["models"]["VQC ring"][policy]["threshold"]
    start = perf_counter()
    encoded = qr.encode(np.array([values]), checkpoint["knots"])
    score = float(qr.evaluate(qr.restore(checkpoint), encoded)[0][0])
    return dict(_result("Extended VQC ring", score, cutoff, start), policy=policy)


def _checkpoint():
    checkpoint = json.loads((ROOT / "reupload.json").read_text(encoding="utf-8"))
    report = get_experiments()
    if checkpoint["features"] != list(FEATURES) or checkpoint["sha256"] != report["sha256"]:
        raise ValueError("Feature order or data mismatch in reupload.json")
    return checkpoint


def _result(name, score, threshold, start):
    if not isfinite(score):
        raise RuntimeError("Invalid experimental score")
    return dict(model=name, score=float(score), prediction="Attack" if score >= threshold else "Normal",
                threshold=threshold, inference_ms=(perf_counter() - start) * 1000, dataset="UNSW-NB15")


def analyze_reupload(record):
    """Lightweight checkpoint prediction. No dataset files needed."""
    values = _validate(record)
    from qshield_reupload import predict_checkpoint
    checkpoint = _checkpoint()
    start = perf_counter()
    score = predict_checkpoint([values], checkpoint)[0]
    name = "VQC ring" if checkpoint["entangled"] else "VQC independent"
    return _result(name, score, checkpoint["threshold"], start)


def explain_record(record, reference=None):
    """Exact single-reference Shapley values on the re-upload circuit score."""
    from math import comb
    from qshield_reupload import predict_checkpoint
    values = _validate(record)
    # Normal training row nearest to the four marginal median ranks.
    source = "UNSW-NB15 normal training row 3206" if reference is None else "User reference"
    if reference is None:
        reference = dict(dur=0.032206, spkts=12, sbytes=1064, rate=776.252899)
    base = _validate(reference)
    checkpoint = _checkpoint()
    n = len(FEATURES)
    # Recompute all derived fields after replacing each subset of raw inputs.
    rows = [[values[i] if mask & (1 << i) else base[i] for i in range(n)]
            for mask in range(1 << n)]
    scores = predict_checkpoint(rows, checkpoint).tolist()
    if not all(isfinite(x) for x in scores):
        raise RuntimeError("Invalid coalition scores")
    effects = []
    for i, feature in enumerate(FEATURES):
        bit = 1 << i
        delta = sum((scores[mask | bit] - scores[mask]) /
                    (n * comb(n - 1, mask.bit_count()))
                    for mask in range(1 << n) if not mask & bit)
        effects.append(dict(feature=feature, value=values[i], reference=base[i],
                            contribution=delta))
    effects.sort(key=lambda item: -abs(item["contribution"]))
    threshold = checkpoint["threshold"]
    return dict(model="VQC ring" if checkpoint["entangled"] else "VQC independent",
                reference_source=source, reference_score=scores[0], score=scores[-1],
                threshold=threshold, prediction="Attack" if scores[-1] >= threshold else "Normal",
                contributions=effects)


def investigation_html(record, activity_csv=None):
    """Return standalone HTML. Omitted activity input uses the labelled demo."""
    from investigation import render
    demo = activity_csv is None
    results = get_activity_demo()["results"] if demo else analyze_activity_csv(activity_csv)
    return render(explain_record(record), results, demo)


@lru_cache(maxsize=1)
def _boosters(signature):
    import numpy as np
    import qshield_reupload as qr
    from run_experiments import split, fit_boost
    from threadpoolctl import threadpool_limits
    checkpoint = _checkpoint()
    if not checkpoint["entangled"]:
        raise ValueError("Live hybrid comparison requires the ring checkpoint.")
    folder = signature[0][0].parent
    # Recreate both heads on the same verified training subset. No test labels loaded.
    a, _, c, _ = split(folder)
    x = qr.features(a)
    model = qr.restore(checkpoint)
    with threadpool_limits(limits=2):
        _, probs = qr.evaluate(model, qr.encode(x, checkpoint["knots"]))
        return model, checkpoint["knots"], fit_boost(x, c), fit_boost(np.column_stack((x, probs)), c)


def compare_record(record):
    """Compare ring and paired classical/hybrid models. Requires the UNSW files."""
    values = _validate(record)
    import numpy as np
    import qshield_reupload as qr
    from threadpoolctl import threadpool_limits
    with _lock:
        paths = _files()
        if not paths:
            raise ValueError("Run prepare_unsw.py before using the hybrid comparison.")
        signature = tuple((p, p.stat().st_mtime_ns, p.stat().st_size) for p in
                          (*paths, ROOT / "reupload.json", ROOT / "experiments.json"))
        model, knots, plain, hybrid = _boosters(signature)
        metrics = get_experiments()["standard"]["models"]
        x = qr.features([values])
        with threadpool_limits(limits=2):
            start = perf_counter()
            base = _result("Boosting", plain.predict_proba(x)[0, 1],
                           metrics["Boosting"]["threshold"], start)
            start = perf_counter()
            scores, probs = qr.evaluate(model, qr.encode(x, knots))
            ring = _result("VQC ring", scores[0], metrics["VQC ring"]["threshold"], start)
            name = "Hybrid ring + boosting"
            combined = _result(name, hybrid.predict_proba(np.column_stack((x, probs)))[0, 1],
                               metrics[name]["threshold"], start)
        predictions = [ring, base, combined]
        return dict(predictions=predictions,
                    disagreement=len({p["prediction"] for p in predictions}) > 1)
