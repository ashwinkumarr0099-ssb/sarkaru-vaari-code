"""Local, offline triage of per-entity 15-minute windows. No log collection."""
import csv
import io
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from math import isfinite
from statistics import median

# Minimum scale in native units. Prevent zero MAD from amplifying tiny changes.
SCALES = {
    "user": {"failed_logins": 1, "successful_logins": 2, "resources_accessed": 5},
    "system": {"cpu_pct": 5, "memory_pct": 5, "process_starts": 4, "outbound_mb": 10},
}
MIN_HISTORY = 20
LOOKBACK = 96
COMMON = ("kind", "entity", "start")
FIELDS = (*COMMON, *SCALES["user"], *SCALES["system"])


def _window(row):
    if not isinstance(row, dict) or not isinstance(row.get("kind"), str) or row["kind"] not in SCALES:
        raise ValueError("kind must be user or system")
    kind = row["kind"]
    if set(row) != set(COMMON).union(SCALES[kind]):
        raise ValueError(f"Expected {COMMON} and {tuple(SCALES[kind])}")
    entity = row["entity"]
    if not isinstance(entity, str) or not entity.strip() or len(entity) > 100 or not entity.isprintable():
        raise ValueError("Use a short, nonempty pseudonymous entity identifier")
    try:
        t = datetime.fromisoformat(row["start"])
        if t.utcoffset() is None:
            raise ValueError
        t = t.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("start must be an ISO 8601 timestamp with a timezone") from None
    if t.minute % 15 or t.second or t.microsecond:
        raise ValueError("Use aligned 15-minute windows, e.g. 12:00 or 12:15 UTC")
    out = dict(kind=kind, entity=entity.strip(), start=t)
    for field in SCALES[kind]:
        try:
            v = float(row[field])
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Invalid {field}") from None
        if isinstance(row[field], bool) or not isfinite(v) or not 0 <= v <= 1e12:
            raise ValueError(f"Invalid {field}")
        if field.endswith("_pct") and v > 100:
            raise ValueError(f"{field} must be between 0 and 100")
        if field not in ("cpu_pct", "memory_pct", "outbound_mb") and not v.is_integer():
            raise ValueError(f"{field} must be a whole number")
        out[field] = v
    return out


def _score(event, previous):
    recent = previous[-LOOKBACK:]
    out = dict(kind=event["kind"], entity=event["entity"], start=event["start"].isoformat(),
               history_size=len(recent), signals=[], score=None, severity="Insufficient history")
    if len(recent) < MIN_HISTORY:
        return out
    points = 0
    for field, floor in SCALES[event["kind"]].items():
        values = [r[field] for r in recent]
        mid = median(values)
        mad = median(abs(v - mid) for v in values)
        scale = max(floor, mad * 1.4826)
        rise = (event[field] - mid) / scale
        if rise < 3:
            continue
        weight = 35 if rise >= 6 else 20
        points += weight
        out["signals"].append(dict(feature=field, value=event[field], baseline=mid,
                                   trigger=round(mid + 3 * scale, 4),
                                   deviation=round(rise, 2), points=weight))
    out["signals"].sort(key=lambda s: -s["deviation"])
    out["score"] = min(100, points)
    out["severity"] = ("Critical" if points >= 80 else "High" if points >= 50
                       else "Medium" if points >= 20 else "Low")
    return out


def analyze_activity(event, history):
    """Single user or host. Only earlier windows for this exact entity are valid."""
    current = _window(event)
    rows = [_window(r) for r in history]
    if any((r["kind"], r["entity"]) != (current["kind"], current["entity"])
           or r["start"] >= current["start"] for r in rows):
        raise ValueError("History must be earlier and for the same kind and entity")
    if len({r["start"] for r in rows}) != len(rows):
        raise ValueError("Duplicate history window")
    return _score(current, sorted(rows, key=lambda r: r["start"]))


def analyze_activity_csv(content):
    """Read uploaded UTF-8 text or bytes, never an arbitrary local path."""
    if not isinstance(content, (str, bytes)) or len(content) > 5_000_000:
        raise ValueError("Provide CSV text or bytes up to 5 MB")
    if isinstance(content, bytes):
        content = content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")), strict=True)
    if sorted(reader.fieldnames or []) != sorted(FIELDS):
        raise ValueError("CSV must have these headers exactly once: " + ",".join(FIELDS))
    grouped = defaultdict(list)
    seen = set()
    for i, row in enumerate(reader, 2):
        if i > 10001:
            raise ValueError("At most 10,000 rows per upload")
        if None in row or None in row.values():
            raise ValueError(f"Wrong column count at row {i}")
        try:
            item = _window({k: v.strip() for k, v in row.items() if v.strip()})
        except ValueError as exc:
            raise ValueError(f"Row {i}: {exc}") from exc
        key = (item["kind"], item["entity"])
        if (key, item["start"]) in seen:
            raise ValueError(f"Duplicate window at row {i}")
        seen.add((key, item["start"]))
        grouped[key].append(item)
    if not seen:
        raise ValueError("CSV contains no windows")
    results = []
    for group in grouped.values():
        group.sort(key=lambda r: r["start"])
        for i, item in enumerate(group):
            results.append(_score(item, group[max(0, i-LOOKBACK):i]))
    results.sort(key=lambda r: (r["start"], r["kind"], r["entity"]))
    return results


def get_activity_demo():
    """Deterministic example windows. Never represent these as observed telemetry."""
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(26):
        stamp = (start + timedelta(minutes=15*i)).isoformat()
        rows.append(dict(kind="user", entity="demo-user", start=stamp,
                         failed_logins=12 if i == 25 else i % 2,
                         successful_logins=1, resources_accessed=48 if i == 25 else 4+i%4))
        rows.append(dict(kind="system", entity="demo-host", start=stamp,
                         cpu_pct=96 if i == 25 else 24+i%5, memory_pct=47+i%3,
                         process_starts=60 if i == 25 else 3+i%3,
                         outbound_mb=390 if i == 25 else 12+i%7))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return {"source": "Synthetic activity demonstration", "demo": True,
            "csv": stream.getvalue(), "results": analyze_activity_csv(stream.getvalue())}
