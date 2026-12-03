"""Export the explicitly selected platform records and verify their content.

Use AUTOOPT_PRIVACY_POLICY for local site-specific literal checks. The private
policy lives outside the published checkout. Only completed study exports
should be used for a release.
"""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from pack_studies_v6 import json_bytes
from release_check import CREDENTIAL, FORBIDDEN, scan

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "autoopt/runs/paper-exp10-platforms"
INDEX = "platform-index.json"
SIM = (
    "protocol",
    "common-parent-protocol",
    "glm-recovery-protocol",
    "glm-comparator-protocol",
    "summary",
    "trials",
    "edits",
    "example",
    "positive-control",
)
SECRET_FIELD = re.compile(
    r'"(?:api_key|authorization|password|access_token|private_key|ssh_target|identity_files|raw_response|reasoning_content|chain_of_thought)"\s*:',
    re.I,
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def records(source):
    yield source / "provider-flagship-health.json"
    for name in SIM:
        yield source / "sim" / (name + ".json")
    for folder in ("cuda", "eda", "cluster"):
        for path in sorted((source / folder).rglob("*.json")):
            if not any(s.startswith(".") for s in path.relative_to(source).parts):
                yield path


def checked(data, name):
    value = json.loads(data)
    text = json.dumps(value, ensure_ascii=False)
    if SECRET_FIELD.search(text) or CREDENTIAL.search(text.encode()):
        raise ValueError("private field in " + name)
    # Never allow string escaping to disguise a name, path, or credential.
    for term in FORBIDDEN:
        if not term.isdigit() and term.lower() in text.lower().encode():
            raise ValueError("private literal in " + name)
    if re.search(r"(?:/Users/|/home/[^/ ]+/|(?:\d{1,3}\.){3}\d{1,3}:\d+)", text):
        raise ValueError("local connection or path in " + name)
    return value


def compress(data, name):
    for level in range(9, 0, -1):
        packed = gzip.compress(data, compresslevel=level, mtime=0)
        try:
            scan(packed, name)
        except ValueError:
            continue
        return packed
    raise ValueError("no clean gzip representation for " + name)


def pack(source):
    content = {}
    index = {}
    for path in records(source):
        name = path.relative_to(source).as_posix()
        if path.is_symlink() or not path.resolve().is_relative_to(source.resolve()):
            raise ValueError("external record")
        original = checked(path.read_bytes(), name)
        data = json_bytes(original)
        if name.startswith(("cuda/traces/", "cuda/transfer/")):
            if json.dumps(json.loads(data), sort_keys=True) != json.dumps(original, sort_keys=True):
                raise ValueError("encoding changed a sealed record in " + name)
        scan(data, name)
        if name in ("sim/edits.json", "sim/trials.json") or name.startswith(("cuda/traces/", "cuda/transfer/")):
            name += ".gz"
            data = compress(data, name)
        scan(data, name)
        content[name] = data
        index[name] = {"sha256": sha(data), "bytes": len(data)}
    content[INDEX] = json_bytes(index)
    DEST.mkdir(exist_ok=True, parents=True)
    for name, data in content.items():
        target = DEST / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, target)
    return verify()


def verify():
    index = json.loads((DEST / INDEX).read_bytes())
    actual = {p.relative_to(DEST).as_posix() for p in DEST.rglob("*") if p.is_file()}
    if actual != set(index) | {INDEX}:
        raise ValueError("missing or unindexed platform records")
    for name, row in index.items():
        path = DEST / name
        if not path.resolve().is_relative_to(DEST.resolve()) or path.is_symlink():
            raise ValueError("external record")
        data = path.read_bytes()
        if row != {"sha256": sha(data), "bytes": len(data)}:
            raise ValueError("changed platform evidence " + name)
        scan(data, name)
        if name.endswith(".gz"):
            data = gzip.decompress(data)
            scan(data, name)
        checked(data, name)
    return len(index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    print(pack(args.source) if args.source else verify(), "verified platform records")
