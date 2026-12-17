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

from network_scoring import (FEATURES, EXTENDED_FEATURES, CONTEXT_FEATURES, attribution, get_network_options,
                             resolve, validate)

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
    return validate(record, FEATURES)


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


def review_incident(flow, activity_csv=None, observations=(), *, network_policy="balanced",
                    explain=False, reference=None):
    """One recorded flow plus optional pseudonymous, time-aligned evidence."""
    from correlation import correlate
    if (not isinstance(flow, dict) or not {"observed_at", "record"} <= set(flow)
            or set(flow) - {"observed_at", "record", "host", "user"}):
        raise ValueError("Provide observed_at and record with optional host and user.")
    network = predict_network(flow["record"], network_policy, explain=explain, reference=reference)
    return correlate(flow, network, activity_csv, observations)


def get_incident_demo(*, extended=False):
    """The flow and its association with both activity windows are synthetic."""
    demo = get_activity_demo()
    flow = dict(observed_at="2026-01-01T06:22:00Z", host="demo-host", user="demo-user",
                record=dict(dur=.25, spkts=10, sbytes=840, rate=76.))
    if extended:
        flow["record"].update(dpkts=8, dbytes=960, sttl=62, ct_dst_sport_ltm=1)
    incident = review_incident(flow, demo["csv"], network_policy="auto", explain=extended)
    incident["source"] = "synthetic"
    return dict(demo=True, source="Synthetic correlation walkthrough", incident=incident)


def review_flows(flows, activity_csv=None, *, network_policy="balanced", include_novelty=False):
    """One upload of time-stamped flows and optional user/system windows."""
    from correlation import flow_context, group_reviews
    if not isinstance(flows, list) or not 1 <= len(flows) <= 10000:
        raise ValueError("Supply 1 to 10,000 time-stamped flows.")
    contexts = [flow_context(flow) for flow in flows]
    fields, policy = resolve(flows[0]["record"], network_policy)
    if type(include_novelty) is not bool or (include_novelty and fields == FEATURES):
        raise ValueError("Use a boolean novelty flag. Novelty requires eight or twelve fields.")
    values = [validate(flow["record"], fields) for flow in flows]
    windows = [] if activity_csv is None else analyze_activity_csv(activity_csv)
    advisories = None
    if include_novelty:
        from network_context import novelty
        advisories = novelty(values)
    return group_reviews(contexts, _score_batch(fields, policy, values), windows, advisories)


def incident_json(incident, *, include_identifiers=False):
    """Export a completed review without running models again. Omit pseudonyms by default."""
    from copy import deepcopy
    from correlation import assess
    if not isinstance(incident, dict) or incident.get("schema_version") != 1:
        raise ValueError("Supply a completed review_incident result.")
    if type(include_identifiers) is not bool:
        raise ValueError("include_identifiers must be boolean.")
    report = deepcopy(incident)
    network = report["network"]
    if network["prediction"] != ("Attack" if network["score"] >= network["threshold"] else "Normal"):
        raise ValueError("Network score and prediction disagree. Re-run the investigation.")
    expected = assess(report["network"], report["activity"], report["model_evidence"])
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("Review priority or evidence has changed. Re-run the investigation.")
    report["identifiers_included"] = include_identifiers
    if not include_identifiers:
        report.pop("entities", None)
        for row in report["activity"]:
            row.pop("entity", None)
    return json.dumps(report, indent=2, allow_nan=False)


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


def get_robustness_benchmark():
    """Separate known-family errors from genuine family exclusion experiments."""
    from robustness import audit
    return audit(get_extended_results(), get_hybrid_benchmark())


def get_context_benchmark():
    from network_context import report
    context = report()
    original = get_hybrid_benchmark()
    if (context["artifacts"]["extended_vqc.json"] != original["circuit_sha256"]
            or context["artifacts"]["network_hybrid.json"] != original["trees_sha256"]):
        raise ValueError("Context results do not match the original models.")
    return context


def get_review_benchmark():
    """Additional validation cutoff and selected labelled examples for offline comparison."""
    from network_context import review_report
    return review_report()


def compare_context(record, *, explain=False):
    """Compare the saved classical and hybrid models on the same twelve measurements."""
    from network_context import classical_predictor
    import numpy as np
    import qshield_reupload as qr

    values = validate(record, CONTEXT_FEATURES)
    saved, baseline = get_review_benchmark(), get_context_benchmark()
    hybrid = predict_network(record, "hybrid_quiet", explain=explain)
    classical = float(classical_predictor(saved)([values])[0])
    if not isfinite(classical):
        raise RuntimeError("Invalid classical score.")
    predictions = {}
    for name, score in (("Context hybrid", hybrid["score"]), ("Context boosting", classical)):
        cuts = {k: baseline["models"][name][k]["threshold"]
                for k in ("hybrid_recall", "hybrid_quiet")}
        cuts["hybrid_strict"] = saved["models"][name]["threshold"]
        predictions[name] = dict(score=score, decisions={
            policy: dict(threshold=cut, prediction="Attack" if score >= cut else "Normal")
            for policy, cut in cuts.items()})

    # Recompute and verify the feature map. The VQC readout and tree score are distinct.
    blob = (ROOT / "extended_vqc.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != baseline["artifacts"]["extended_vqc.json"]:
        raise ValueError("Circuit mismatch.")
    ck = json.loads(blob)
    ring = qr.restore(ck)
    encoded = qr.encode(np.array([values[:8]]), ck["knots"])
    angles = (ring.scales * encoded[0] + ring.offsets).detach().tolist()
    vqc, probs = qr.evaluate(ring, encoded)
    circuit = dict(simulated=True, qubits=4, input_fields=list(EXTENDED_FEATURES),
                   ry_radians=angles, cnot_ring=[[0, 1], [1, 2], [2, 3], [3, 0]],
                   basis_probabilities=probs[0].astype(float).round(6).tolist(),
                   standalone_vqc_score=float(vqc[0]))
    result = dict(models=predictions, circuit=circuit, novelty=review_novelty(record),
                  training_dataset="UNSW-NB15", scores_calibrated=False)
    if explain:
        result["hybrid_explanation"] = hybrid["explanation"]
    return result


def review_novelty(record):
    """Advisory only. Distances are computed on the eight original measurements."""
    from network_context import novelty
    fields, _ = resolve(record, "auto")
    if fields == FEATURES:
        raise ValueError("The novelty detector requires eight or twelve fields.")
    return novelty([validate(record, fields)])[0]


def _network_predictor(fields, policy):
    """Return one verified model, threshold and row scorer for the entire request."""
    import numpy as np
    import qshield_reupload as qr
    from network_hybrid import POLICIES, load_predictor
    if fields == FEATURES:
        checkpoint = _checkpoint()
        name = "VQC ring" if checkpoint["entangled"] else "VQC independent"
        return name, checkpoint["threshold"], lambda rows: qr.predict_checkpoint(rows, checkpoint)

    report = get_extended_results()
    weights = (ROOT / "extended_vqc.json").read_bytes()
    if hashlib.sha256(weights).hexdigest() != report["checkpoint_sha256"]:
        raise ValueError("Extended checkpoint does not match the benchmark.")
    checkpoint = json.loads(weights)
    if (checkpoint["features"] != report["features"] or checkpoint["sha256"] != report["sha256"]
            or not checkpoint["entangled"]):
        raise ValueError("Unexpected extended checkpoint configuration.")
    if fields == CONTEXT_FEATURES:
        from network_context import predictor
        predict_rows, cutoff = predictor(checkpoint, report["checkpoint_sha256"], policy)
        return "Context hybrid VQC ring + boosting", cutoff, predict_rows
    if policy in POLICIES or policy == "hybrid_quiet":
        key = "hybrid_recall" if policy == "hybrid_quiet" else policy
        predict_rows, cutoff = load_predictor(checkpoint, report["checkpoint_sha256"], key)
        if policy == "hybrid_quiet":
            cutoff = get_context_benchmark()["models"]["Original hybrid"][policy]["threshold"]
        return "Hybrid VQC ring + boosting", cutoff, predict_rows
    cutoff = report["standard"]["models"]["VQC ring"][policy]["threshold"]
    model = qr.restore(checkpoint)

    def predict_rows(rows):
        encoded = qr.encode(np.asarray(rows, dtype=float), checkpoint["knots"])
        return qr.evaluate(model, encoded)[0]
    return "Extended VQC ring", cutoff, predict_rows


def predict_network(record, policy="balanced", *, explain=False, reference=None):
    """Select a compatible saved model, with optional exact feature contributions."""
    if type(explain) is not bool or (reference is not None and not explain):
        raise ValueError("Use a boolean explain flag and supply a reference only with explain=True.")
    fields, policy = resolve(record, policy)
    values = validate(record, fields)
    name, cutoff, predict_rows = _network_predictor(fields, policy)
    if not isfinite(cutoff) or not 0 <= cutoff <= 1:
        raise ValueError("Invalid network decision threshold.")
    start = perf_counter()
    score = float(predict_rows([values])[0])
    result = dict(_result(name, score, cutoff, start), policy=policy)
    if explain:
        result["explanation"] = attribution(fields, values, reference, predict_rows, score)
    return result


def analyze_network_csv(content, policy="balanced"):
    """Score one validated upload. Never open a supplied path."""
    from network_csv import parse_flows
    fields, policy, values = parse_flows(content, policy)
    return _score_batch(fields, policy, values)


def _score_batch(fields, policy, values):
    name, cutoff, predict = _network_predictor(fields, policy)
    if not isfinite(cutoff) or not 0 <= cutoff <= 1:
        raise ValueError("Invalid network decision threshold.")
    scores = predict(values)
    if len(scores) != len(values) or not all(isfinite(s) for s in scores):
        raise RuntimeError("Invalid network batch scores.")
    results = []
    for i, score in enumerate(scores):
        # Single-record VQC inference can round differently near a cutoff.
        if abs(float(score) - cutoff) < 1e-5:
            score = predict([values[i]])[0]
        if not isfinite(score):
            raise RuntimeError("Invalid network score.")
        results.append(dict(row=i + 2, score=float(score),
                            prediction="Attack" if score >= cutoff else "Normal"))
    flagged = sum(r["prediction"] == "Attack" for r in results)
    return dict(model=name, policy=policy, threshold=cutoff, training_dataset="UNSW-NB15",
                source="supplied", total=len(results), flagged=flagged, results=results)


def analyze_extended(record, policy="balanced"):
    """Compatibility entry point for eight-field records only."""
    if not isinstance(record, dict) or set(record) not in (set(EXTENDED_FEATURES), set(CONTEXT_FEATURES)):
        raise ValueError("Provide an eight- or twelve-field network record.")
    return predict_network(record, policy)


def _checkpoint():
    checkpoint = json.loads((ROOT / "reupload.json").read_text(encoding="utf-8"))
    report = get_experiments()
    if checkpoint["features"] != list(FEATURES) or checkpoint["sha256"] != report["sha256"]:
        raise ValueError("Feature order or data mismatch in reupload.json")
    name = "VQC ring" if checkpoint["entangled"] else "VQC independent"
    standard = report["standard"]
    if (name != standard["selected_circuit"] or
            checkpoint["threshold"] != standard["models"][name]["threshold"]):
        raise ValueError("Circuit or threshold mismatch in reupload.json")
    return checkpoint


def _result(name, score, threshold, start):
    if not isfinite(score):
        raise RuntimeError("Invalid experimental score")
    return dict(model=name, score=float(score), prediction="Attack" if score >= threshold else "Normal",
                threshold=threshold, inference_ms=(perf_counter() - start) * 1000, dataset="UNSW-NB15")


def analyze_reupload(record):
    """Compatibility entry point for four-field network predictions."""
    if not isinstance(record, dict) or set(record) != set(FEATURES):
        raise ValueError("Provide exactly " + ", ".join(FEATURES) + ".")
    result = predict_network(record)
    result.pop("policy")
    return result


def explain_record(record, reference=None, *, policy="balanced"):
    """Return the original flat explanation layout for either input schema."""
    prediction = predict_network(record, policy, explain=True, reference=reference)
    fields = ("model", "score", "threshold", "prediction")
    result = {key: prediction[key] for key in fields}
    if len(record) != len(FEATURES):
        result["policy"] = prediction["policy"]
    return {**result, **prediction["explanation"]}


def investigation_html(record, activity_csv=None, *, policy="balanced"):
    """Return standalone HTML. Omitted activity input uses the labelled demo."""
    from investigation import render
    demo = activity_csv is None
    results = get_activity_demo()["results"] if demo else analyze_activity_csv(activity_csv)
    return render(explain_record(record, policy=policy), results, demo)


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
