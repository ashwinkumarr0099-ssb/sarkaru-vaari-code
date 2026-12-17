"""Read a verified sample for the SOC. Map positions are assigned only in the UI."""
from functools import lru_cache
import csv
from hashlib import sha256
import io

import services
from prepare_unsw import PARTS
from round1 import pick_row, walkthrough

# The five case studies are retained even when the local partition is absent.
SAMPLE = (399, 9, 248, 2, 255, 1205, 5124, 9999, 16322, 24177, 30331,
          42197, 51134, 60323, 70447, 81222)


def lookup(number):
    """Score on demand, even when the sample is cached. No caller-supplied path."""
    return pick_row(number)


def _rows(path):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != PARTS[1][-1]:
        raise ValueError("UNSW test file checksum mismatch")
    rows = {}
    with io.TextIOWrapper(io.BytesIO(blob), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        for number, cells in enumerate(reader, 1):
            if number not in SAMPLE:
                continue
            row = dict(zip(header, cells, strict=True))
            if int(row["id"]) != number:
                raise ValueError("Unexpected test row")
            rows[number] = dict(
                test_row=number, family=row["attack_cat"], label=int(row["label"]),
                record={key: float(row[key]) for key in services.CONTEXT_FEATURES},
                protocol=row["proto"], service=row["service"],
            )
    if len(rows) != len(SAMPLE):
        raise ValueError("Incomplete sample")
    return rows


@lru_cache(maxsize=1)
def _snapshot(path, stamp):
    rows = _rows(path) if stamp else None
    report = walkthrough()
    examples = report.pop("examples")
    sample = []
    for row in (rows[n] for n in SAMPLE) if rows else (
            examples[k] for k in ("disagreement", "normal", "confirmed", "false_alarm", "miss")):
        case = {k: row[k] for k in ("test_row", "record", "family", "label", "protocol", "service")
                if k in row}
        # Only numeric traffic measurements enter the model.
        case.update(services.compare_context(case["record"], explain=True))
        sample.append(case)
    return dict(**report, sample=sample, verified=bool(rows),
                test_sha256=PARTS[1][-1] if rows else None)


def replay():
    path = services.DATA / "UNSW_NB15_testing-set.csv"
    stamp = (path.stat().st_mtime_ns, path.stat().st_size) if path.is_file() else None
    return _snapshot(path, stamp)
