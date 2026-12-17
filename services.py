"""QShield v1. Public functions return JSON-compatible values. No UI imports."""
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from threading import RLock
from math import isfinite

FEATURES = ("dur", "spkts", "sbytes", "rate")
MODELS = ("Quantum VQC", "Logistic Regression", "Random Forest")
DATA = Path(__file__).resolve().parent / "data"
_lock = RLock()


def _files():
    files = {p.name.lower().replace("-", "_"): p for p in DATA.glob("*.csv")}
    paths = [files.get(f"unsw_nb15_{part}_set.csv") for part in ("training", "testing")]
    if any(paths) and not all(paths):
        raise ValueError("Provide both UNSW-NB15 training and testing CSVs in data/.")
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
    return train([item[0] for item in signature], FEATURES)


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
                    metrics=[dict(model=name, **row) for name, row in zip(MODELS, engine.metrics)],
                    loss=deepcopy(engine.loss))


def get_replay(limit=10):
    """Return labelled holdout rows. Never read or capture live traffic."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer from 1 to 100.")
    with _lock:
        engine = _engine()
        return [dict(record=dict(zip(FEATURES, row.tolist())), actual=_label(label))
                for row, label in zip(engine.test[:limit], engine.y[:limit])]
