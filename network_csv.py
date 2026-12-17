"""Strict in-memory network imports. Reject the entire batch on a malformed row."""
import csv
import io

from network_scoring import resolve, validate

MAX_BYTES = 5_000_000
MAX_ROWS = 10_000


def parse_flows(content, policy):
    if not isinstance(content, (bytes, str)) or len(content) > MAX_BYTES:
        raise ValueError("Provide UTF-8 CSV content up to 5 MB.")
    if isinstance(content, str):
        content = content.encode("utf-8")
    if len(content) > MAX_BYTES:
        raise ValueError("CSV exceeds 5 MB.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("CSV must be UTF-8.") from None
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        headers = next(reader, [])
        if len(set(headers)) != len(headers):
            raise ValueError("Duplicate network columns.")
        fields, selected = resolve(dict.fromkeys(headers), policy)
        values = []
        for i, row in enumerate(reader, 2):
            if i > MAX_ROWS + 1:
                raise ValueError("At most 10,000 network records per upload.")
            if len(row) != len(headers):
                raise ValueError(f"Row {i} has the wrong column count.")
            try:
                values.append(validate(dict(zip(headers, row)), fields))
            except ValueError as exc:
                raise ValueError(f"Row {i}: {exc}") from exc
    except csv.Error:
        raise ValueError(f"Malformed CSV near line {reader.line_num}.") from None
    if not values:
        raise ValueError("Include at least one network record.")
    return fields, selected, values
