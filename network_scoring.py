"""Offline network model contracts and single-reference Shapley decomposition."""
from math import comb, isfinite

FEATURES = ("dur", "spkts", "sbytes", "rate")
EXTENDED_FEATURES = FEATURES + ("dpkts", "dbytes", "sttl", "ct_dst_sport_ltm")
CONTEXT_FEATURES = EXTENDED_FEATURES + ("dttl", "tcprtt", "ct_dst_src_ltm", "ct_srv_dst")
# UNSW-NB15 normal training record 3206, in CONTEXT_FEATURES order.
REFERENCE = (.032206, 12, 1064, 776.252899, 14, 2364, 31, 1, 29, .000699, 1, 5)


def get_network_options():
    """No fitting, file access or generated inputs. The legacy default is balanced."""
    from network_hybrid import POLICIES
    return dict(default="balanced", schemas=[
        dict(features=list(FEATURES), policies=["balanced"], auto="balanced"),
        dict(features=list(EXTENDED_FEATURES), policies=["balanced", "conservative", *POLICIES, "hybrid_quiet"],
             auto="hybrid_recall"),
        dict(features=list(CONTEXT_FEATURES), policies=["balanced", "hybrid_quiet", "hybrid_recall", "hybrid_strict"],
             auto="hybrid_recall"),
    ])


def resolve(record, policy):
    if isinstance(record, dict):
        for schema in get_network_options()["schemas"]:
            if set(record) == set(schema["features"]):
                if policy == "auto":
                    policy = schema["auto"]
                if policy not in schema["policies"]:
                    raise ValueError("Choose a policy compatible with these fields. Options include "
                                     + ", ".join(schema["policies"]))
                return tuple(schema["features"]), policy
    raise ValueError("Supply exactly the four, eight or twelve fields from get_network_options().")


def validate(record, fields):
    if not isinstance(record, dict) or set(record) != set(fields):
        raise ValueError("Provide exactly " + ", ".join(fields) + ".")
    values = []
    for key in fields:
        try:
            value = float(record[key])
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Invalid number for {key}.") from None
        if isinstance(record[key], bool) or not isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative.")
        if key not in ("dur", "rate", "tcprtt") and not value.is_integer():
            raise ValueError(f"{key} must be a whole number.")
        if key in ("sttl", "dttl") and value > 255:
            raise ValueError(f"{key} must be between 0 and 255.")
        values.append(value)
    return values


def attribution(fields, values, reference, predict, score):
    """Explain the selected model. Derived and quantum inputs are recomputed per subset."""
    n = len(fields)
    base = REFERENCE[:n] if reference is None else validate(reference, fields)
    rows = [[values[i] if mask & (1 << i) else base[i] for i in range(n)]
            for mask in range(1 << n)]
    scores = predict(rows).tolist()
    # Use single-record endpoints so batched floating-point differences never
    # change the reported prediction or the total difference being explained.
    scores[0] = float(predict([base])[0])
    scores[-1] = score
    if not all(isfinite(x) for x in scores):
        raise RuntimeError("Invalid coalition scores")
    # All masks representing the same endpoint must have the same score.
    changed = sum(1 << i for i in range(n) if base[i] != values[i])
    for mask in range(len(scores)):
        if mask & changed == 0:
            scores[mask] = scores[0]
        elif mask & changed == changed:
            scores[mask] = score
    effects = []
    for i, feature in enumerate(fields):
        bit = 1 << i
        delta = sum((scores[mask | bit] - scores[mask]) /
                    (n * comb(n - 1, mask.bit_count()))
                    for mask in range(1 << n) if not mask & bit)
        effects.append(dict(feature=feature, value=values[i], reference=base[i], contribution=delta))
    effects.sort(key=lambda item: -abs(item["contribution"]))
    source = "UNSW-NB15 normal training row 3206" if reference is None else "User reference"
    return dict(reference_source=source, reference_score=scores[0], contributions=effects)
