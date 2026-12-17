"""Retrospective, per-connection correlation. Input identities come from the caller."""
from datetime import datetime, timedelta, timezone

from activity import analyze_activity_csv
from activity_models import analyze_behavior

PRIORITIES = ("No flags", "Review", "High", "Critical")


def assess(network, matches, evidence):
    """One vote per domain. Missing and advisory-only data cannot clear a domain."""
    reasons = {"network": [], "user": [], "system": []}
    states = {"network": "clear", "user": "unavailable", "system": "unavailable"}
    if network["prediction"] == "Attack":
        reasons["network"].append("score_at_or_above_threshold")
    for row in matches:
        domain = row["kind"]
        states[domain] = "insufficient_history" if row["score"] is None else "clear"
        if row["score"]:
            reasons[domain].extend(signal["feature"] for signal in row["signals"])
    for item in evidence:
        if not item["eligible"]:
            if states["system"] == "unavailable":
                states["system"] = "advisory_only"
            continue
        states["user"] = "clear"
        if item["flagged"]:
            reasons["user"].append("typing_mismatch")
    for domain, signals in reasons.items():
        if signals:
            states[domain] = "flagged"
            reasons[domain] = sorted(set(signals))
    flagged = sorted(k for k, state in states.items() if state == "flagged")
    return dict(flagged_sources=flagged, priority=PRIORITIES[len(flagged)],
                source_status=states, reasons=reasons, flagged_count=len(flagged))


def _utc(value):
    try:
        stamp = datetime.fromisoformat(value)
        if stamp.tzinfo is None:
            raise ValueError
        return stamp.astimezone(timezone.utc)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Use an ISO timestamp with an explicit time zone.") from None


def _id(value):
    if (not isinstance(value, str) or not value.strip() or not value.isprintable()
            or len(value) > 100):
        raise ValueError("Use a short pseudonymous identifier.")
    return value.strip()


def flow_context(flow):
    if (not isinstance(flow, dict) or not {"observed_at", "record"} <= set(flow)
            or set(flow) - {"observed_at", "record", "host", "user"}):
        raise ValueError("Provide observed_at and record with optional host and user.")
    stamp = _utc(flow["observed_at"])
    start = stamp.replace(minute=stamp.minute // 15 * 15, second=0, microsecond=0)
    end = start + timedelta(minutes=15)
    entities = {kind: _id(flow[key]) for kind, key in (("user", "user"), ("system", "host"))
                if key in flow}
    return stamp, start, end, entities


def group_reviews(contexts, batch, windows, advisories):
    """Group repeated flags only within the same user, host, interval and evidence."""
    lookup = {(r["kind"], r["entity"], r["start"]): r for r in windows}
    groups, rows = {}, []
    for i, ((stamp, start, _, entities), network) in enumerate(
            zip(contexts, batch["results"], strict=True), 1):
        when = start.isoformat()
        matches = [lookup[key] for kind, entity in entities.items()
                   if (key := (kind, entity, when)) in lookup]
        status = assess(network, matches, [])
        row = dict(index=i, observed_at=stamp.isoformat(), score=network["score"],
                   prediction=network["prediction"], **status)
        if advisories is not None:
            row["novelty"] = advisories[i-1]
        rows.append(row)
        if not status["flagged_count"]:
            continue
        # With no complete entity pair we cannot establish that flows are related.
        key = (when, entities.get("user"), entities.get("system"),
               tuple(status["flagged_sources"]), i if len(entities) < 2 else None)
        group = groups.setdefault(key, dict(start=when, priority=status["priority"],
                                            reasons=status["reasons"], indices=[], peak_score=0.))
        group["indices"].append(i)
        group["peak_score"] = max(group["peak_score"], row["score"])
    alerts = sorted(groups.values(), key=lambda g: (-PRIORITIES.index(g["priority"]), g["start"]))
    count = sum(len(g["indices"]) for g in alerts)
    return dict(model=batch["model"], policy=batch["policy"], threshold=batch["threshold"],
                total=len(rows), flagged_flows=count, grouped_alerts=len(alerts),
                identifiers_included=False, alerts=alerts, results=rows)


def correlate(flow, network, activity_csv, observations):
    """After the interval closes, associate same-entity evidence with one flow."""
    stamp, start, end, entities = flow_context(flow)
    windows = [] if activity_csv is None else analyze_activity_csv(activity_csv)
    matches = [row for row in windows if entities.get(row["kind"]) == row["entity"]
               and _utc(row["start"]) == start]

    if not isinstance(observations, (tuple, list)) or len(observations) > 100:
        raise ValueError("Supply at most 100 optional model observations.")
    evidence = []
    for item in observations:
        if not isinstance(item, dict) or item.get("kind") not in ("typing", "cpu"):
            raise ValueError("Unknown activity observation.")
        kind = item["kind"]
        required = {"kind", "entity", "observed_at", "values"}
        if kind == "typing":
            required.add("reference")
        if set(item) != required:
            raise ValueError(f"Unexpected fields for {kind}.")
        domain = "user" if kind == "typing" else "system"
        when = _utc(item["observed_at"])
        if _id(item["entity"]) != entities.get(domain) or not start <= when < end:
            continue
        result = analyze_behavior(kind, item["values"], item.get("reference"))
        # CPU generalization is weak. Keep the score visible but advisory only.
        eligible = kind == "typing"
        evidence.append(dict(result, observed_at=when.isoformat(), eligible=eligible))

    return dict(**assess(network, matches, evidence),
                schema_version=1, source="supplied", start=start.isoformat(), end_exclusive=end.isoformat(),
                observed_at=stamp.isoformat(), entities=entities, network=network,
                activity=matches, model_evidence=evidence, linked=bool(matches or evidence),
                unlinked_windows=len(windows) - len(matches),
                unlinked_observations=len(observations) - len(evidence),
                note="Retrospective review priority only. Shared identifiers and time do not prove an attack.")
