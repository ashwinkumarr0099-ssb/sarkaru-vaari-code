"""Fetch the two UNSW-NB15 tabular partitions. Does not download packet captures."""
import csv
from hashlib import sha256
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

SOURCE = "https://raw.githubusercontent.com/tichill/UNSW_DATA/master/"
# Mirror filenames are reversed relative to the university's published split.
# Local role, mirror role, rows, normal rows, SHA-256 of the verified mirror file.
PARTS = (
    ("training", "testing", 175341, 56000,
     "0ebd9eb06d53ae223fbe7948737985e851e00e9c20140508d653de4b1655fdd6"),
    ("testing", "training", 82332, 37000,
     "7ec02e7e44d72bd265716b33fda0c7f2188b658e3a4ae1aa2c4b306134cd818c"),
)


def verify(path, part):
    role, _, count, normals, expected = part
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path} does not match the expected {role} partition. Check its source.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        label = header.index("label")
        counts = {"0": 0, "1": 0}
        for row in reader:
            counts[row[label]] += 1
    if counts != {"0": normals, "1": count - normals}:
        raise ValueError(f"Unexpected class counts in {path}")


def prepare(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        role, mirror, count, _, _ = part
        path = folder / f"UNSW_NB15_{role}-set.csv"
        if path.exists():
            verify(path, part)
        else:
            print(f"Downloading {role} partition...", flush=True)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                candidate = Path(tmp) / path.name
                with urlopen(SOURCE + f"UNSW_NB15_{mirror}-set.csv", timeout=120) as response:
                    with candidate.open("wb") as out:
                        shutil.copyfileobj(response, out)
                verify(candidate, part)
                if path.exists():
                    raise FileExistsError(path)
                candidate.rename(path)
        print(f"Verified {path}: {count:,} rows")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    prepare(parser.parse_args().data_dir)
