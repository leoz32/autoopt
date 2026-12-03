"""Read live JSON checkpoints and the corresponding compressed release records."""

import gzip
import json
from pathlib import Path


def paths(folder):
    folder = Path(folder)
    plain = sorted(folder.glob("*.json"))
    packed = sorted(folder.glob("*.json.gz"))
    if set(plain).intersection(p.with_suffix("") for p in packed):
        raise ValueError("duplicate live and archived device record")
    return sorted(plain + packed)


def read(path):
    path = Path(path)
    if path.suffix == ".json" and not path.exists():
        path = path.with_suffix(".json.gz")
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())
