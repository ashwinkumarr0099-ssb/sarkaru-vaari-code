"""Retrospective, per-connection correlation. Input identities come from the caller."""
from datetime import datetime, timedelta, timezone

from activity import analyze_activity_csv
from activity_models import analyze_behavior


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


def correlate(flow, network, activity_csv, observations):
    """After the interval closes, associate same-entity evidence with one flow."""
    stamp = _utc(flow["observed_at"])
    start = stamp.replace(minute=stamp.minute // 15 * 15, second=0, microsecond=0)
    end = start + timedelta(minutes=15)
    entities = {kind: _id(flow[key]) for kind, key in (("user", "user"), ("system", "host"))
                if key in flow}
    windows = [] if activity_csv is None else analyze_activity_csv(activity_csv)
    matches = [row for row in windows if entities.get(row["kind"]) == row["entity"]
               and _utc(row["start"]) == start]
    flagged = {"network"} if network["prediction"] == "Attack" else set()
    for row in matches:
        if row["score"] and row["score"] > 0:
            flagged.add(row["kind"])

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
        if eligible and result["flagged"]:
            flagged.add(domain)
        evidence.append(dict(result, observed_at=when.isoformat(), eligible=eligible))

    priority = ("No flags", "Review", "High", "Critical")[len(flagged)]
    return dict(start=start.isoformat(), end_exclusive=end.isoformat(),
                observed_at=stamp.isoformat(), entities=entities, network=network,
                activity=matches, model_evidence=evidence, flagged_sources=sorted(flagged),
                priority=priority, linked=bool(matches or evidence),
                unlinked_windows=len(windows) - len(matches),
                unlinked_observations=len(observations) - len(evidence),
                note="Retrospective review priority only. Shared identifiers and time do not prove an attack.")
