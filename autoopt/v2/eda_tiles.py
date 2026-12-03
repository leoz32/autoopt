"""Run one private CPU-only routing experiment from already validated source edits."""

import argparse
import fcntl
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(case, level, label):
    if (
        not case.isalnum()
        or level not in ("L0", "L1", "L2", "L3")
        or not label.replace("-", "").replace("_", "").isalnum()
    ):
        raise ValueError("invalid evaluation label")
    group = Path("tiles")
    binary = group / case / "engine"
    source = binary.with_name("candidate_search.h")
    out = group / "trials" / label
    if (out / "result.json").is_file():
        return json.loads((out / "result.json").read_bytes())
    out.mkdir(exist_ok=True, parents=True)
    with Path("cpu-timing.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.exists():
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O3",
                    "-DNDEBUG",
                    "-I",
                    str(binary.parent),
                    "-I",
                    str(group),
                    str(group / "replay.cpp"),
                    "-o",
                    binary,
                ],
                check=True,
                timeout=60,
                capture_output=True,
            )
        names = json.loads((group / "split.json").read_bytes())[level]
        paths = [group / "data" / n for n in names]
        roles = ["A", "B"] if level in ("L0", "L1") else ["A", "B", "B", "A"]
        records = []
        for i, role in enumerate(roles):
            mode = "oracle" if role == "A" else "candidate"
            trace = out / f"{i}.trace"
            cmd = [binary, mode, "1", trace, *paths]
            t = time.monotonic()
            p = subprocess.run(
                cmd, check=True, capture_output=True, text=True, timeout=35
            )
            wall = (time.monotonic() - t) * 1000
            pure, total = map(float, p.stdout.strip().split())
            records.append(
                {
                    "role": role,
                    "process_ms": wall,
                    "query_ms": pure,
                    "inclusive_ms": total,
                    "trace_sha256": sha(trace),
                    "requests": len(trace.read_text().splitlines()),
                }
            )
    correct = (
        len({r["trace_sha256"] for r in records}) == 1 and records[0]["requests"] > 0
    )
    pairs = [(records[0], records[1])]
    if len(records) == 4:
        pairs.append((records[3], records[2]))
    ratios = [a["process_ms"] / b["process_ms"] for a, b in pairs] if correct else []
    report = {
        "level": level,
        "tiles": len(paths),
        "requests": records[0]["requests"],
        "samples": records,
        "correct": correct,
        "source_sha256": sha(source),
        "binary_sha256": sha(binary),
        "paired_speedups": ratios,
        "speedup": statistics.geometric_mean(ratios) if ratios else None,
        "query_ratio": statistics.geometric_mean(
            a["query_ms"] / b["query_ms"] for a, b in pairs
        )
        if correct
        else None,
    }
    (out / "result.json").write_text(json.dumps(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("case", "level", "label"):
        parser.add_argument(key)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.case, args.level, args.label)))
