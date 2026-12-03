#!/usr/bin/env python3
"""Shared local experiment queue for the built-in case studies."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import re
import socket
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
HOST = "host-" + hashlib.sha256(socket.gethostname().encode()).hexdigest()[:16]
LOCK = RUNS / ".locks" / (HOST + ".lock")
CONTRACT = ROOT / "constraints.json"


def name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", value):
        raise ValueError(f"invalid identifier {value!r}")
    return value


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


@contextmanager
def resource(action):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        info = {"host": HOST, "pid": os.getpid(), "action": action, "start": now()}
        save(LOCK.with_suffix(".json"), info)
        try:
            yield
        finally:
            LOCK.with_suffix(".json").unlink(missing_ok=True)


def owner():
    if not LOCK.exists():
        return None
    with LOCK.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                return read(LOCK.with_suffix(".json"))
            except FileNotFoundError:
                return {"host": HOST, "action": "claiming/releasing"}
    return None


def candidate(spec):
    name(spec["id"])
    if not spec.get("hypothesis") or "changes" not in spec:
        raise ValueError("candidate requires hypothesis and changes")
    for parent in spec.get("parents", []):
        name(parent)
    return spec


def manifest(adapter, target, folder):
    seeds = [candidate(x) for x in adapter.candidates()]
    if len({x["id"] for x in seeds}) != len(seeds) or "baseline" not in {x["id"] for x in seeds}:
        raise ValueError("seed ids must be unique and include baseline")
    rules = read(CONTRACT)[target]
    inputs = {"target": target, "adapter": adapter.provenance(), "contract": rules,
              "adapter_sha256": hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest(),
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "host": [HOST, platform.machine(), platform.platform(), platform.python_version()],
              "seeds": seeds}
    # Normalize tuples and paths before comparing with the persisted JSON.
    inputs = json.loads(json.dumps(inputs, allow_nan=False))
    path = folder / "manifest.json"
    if path.exists() and read(path) != inputs:
        raise ValueError("protocol, inputs, host or code changed; choose a fresh --study for this comparison")
    if not path.exists():
        save(path, inputs)
    return {s["id"]: s for s in seeds}


def proposals(folder):
    path = folder / "proposals.json"
    return read(path) if path.exists() else {}


def register(adapter, folder, pool, params, origin):
    if not hasattr(adapter, "propose"):
        raise ValueError("adapter has no additional parameter domain")
    spec = candidate(adapter.propose(params))
    ident = spec["id"]
    if ident in pool:
        if pool[ident] != spec:
            raise ValueError(f"candidate id collision: {ident}")
        return ident
    more = proposals(folder)
    more[ident] = {"spec": spec, "params": params, "origin": origin, "time": now()}
    save(folder / "proposals.json", more)
    pool[ident] = spec
    return ident


def results(folder):
    return {path.stem: read(path) for path in sorted((folder / "results").glob("*.json"))}


def measure(adapter, spec, work):
    work.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    record = {"candidate": spec, "started": now(), "artifact_dir": str(work.relative_to(ROOT))}
    try:
        obs = adapter.evaluate(spec, work)
        metric = obs["metric"]
        if type(obs["correct"]) is not bool or not obs["scope"] or not obs["unit"] or "details" not in obs:
            raise ValueError("invalid adapter evidence")
        if obs["correct"] and (type(metric) not in (float, int) or not math.isfinite(metric) or metric <= 0):
            raise ValueError("passing result needs a positive, finite metric")
        json.dumps(obs, allow_nan=False)
        record.update(state="pass" if obs["correct"] else "rejected", observation=obs)
    except Exception as e:
        record.update(state="error", error=f"{type(e).__name__}: {e}")
    record["elapsed_s"] = round(time.monotonic() - start, 3)
    save(work / "observation.json", record)
    return record


def comparable(row, base):
    if not base or row["state"] != "pass" or base["state"] != "pass":
        return False
    a, b = row["observation"], base["observation"]
    return (a["scope"], a["unit"]) == (b["scope"], b["unit"])


def speed(row, base):
    if comparable(row, base):
        return base["observation"]["metric"] / row["observation"]["metric"]
    return None


def best(rows):
    valid = [i for i in rows if comparable(rows[i], rows.get("baseline"))]
    return min(valid, key=lambda i: (rows[i]["observation"]["metric"], i != "baseline", i)) if valid else None


def choose(pool, rows, allowed, attempted, retry):
    pending = [k for k in pool if k in allowed and k not in attempted and
               (k not in rows or (retry and rows[k]["state"] == "error"))]
    if "baseline" in pending:
        return "baseline"
    if not pending:
        return None
    if rows.get("baseline", {}).get("state") != "pass":
        raise ValueError("baseline did not pass; inspect the board and evidence before comparing")
    # Explore single changes before combinations. Measured parents break ties.
    def priority(k):
        parents = pool[k].get("parents", [])
        measured = [speed(rows[p], rows["baseline"]) or 0 for p in parents if p in rows]
        return (sum(p not in rows for p in parents), len(parents), -sum(measured))
    return min(pending, key=priority)


def run(args, adapter, folder, seeds, pool):
    rows = results(folder)
    allowed = set(args.only or pool)
    if allowed - pool.keys():
        raise ValueError(f"unknown candidates: {sorted(allowed - pool.keys())}")
    allowed.add("baseline")
    ident = choose(pool, rows, allowed, args.attempted, args.retry_errors)
    if ident is None and not args.only and not (folder / "feedback.json").exists() and hasattr(adapter, "followups"):
        winner = best(rows)
        if winner and all(k in rows for k in seeds):
            evidence = {i: r["observation"] for i, r in rows.items() if r["state"] != "error"}
            ids = [register(adapter, folder, pool, p, f"measured winner: {winner}")
                   for p in adapter.followups(pool[winner], evidence)]
            save(folder / "feedback.json", {"time": now(), "winner": winner, "proposals": ids,
                 "measurements": {k: r.get("observation", {}).get("metric") for k, r in rows.items()}})
            ident = choose(pool, rows, set(pool), args.attempted, args.retry_errors)
    if ident is None:
        return None
    args.attempted.add(ident)
    save(LOCK.with_suffix(".json"), {"host": HOST, "pid": os.getpid(), "start": now(),
         "action": f"{args.study}/{args.target} run {ident}"})
    trial = folder / "trials" / ident / str(time.time_ns())
    print(f"measuring {ident}", flush=True)
    row = measure(adapter, pool[ident], trial)
    save(folder / "results" / (ident + ".json"), row)
    print(line(ident, row, row if ident == "baseline" else rows.get("baseline")), flush=True)
    return row


def confirm(args, adapter, folder, pool):
    rows = results(folder)
    ident = args.candidate or best(rows)
    if ident in (None, "baseline") or ident not in rows or not comparable(rows[ident], rows.get("baseline")):
        raise ValueError("confirm needs a passing, comparable non-baseline candidate")
    path = folder / "confirmations" / (ident + "-" + str(time.time_ns()))
    pairs = []
    for idx in range(args.pairs):
        order = ["baseline", ident] if idx % 2 == 0 else [ident, "baseline"]
        pair = {}
        for key in order:
            print(f"pair {idx + 1}: {key}", flush=True)
            pair[key] = measure(adapter, pool[key], path / f"pair-{idx + 1}" / key)
        ratio = speed(pair[ident], pair["baseline"])
        if not all(comparable(r, rows["baseline"]) for r in pair.values()):
            ratio = None
        pairs.append({"order": order, "speedup": ratio, "records": pair})
    ratios = [p["speedup"] for p in pairs]
    verified = all(r is not None and r > 1 for r in ratios)
    report = {"candidate": ident, "time": now(), "pairs": pairs, "faster_each_pair": verified,
              "median_paired_speedup": statistics.median(ratios) if None not in ratios else None}
    save(path / "summary.json", report)
    print(f"{path.relative_to(ROOT)} | ratios={ratios} | faster_each_pair={verified}")
    return 0 if verified else 1


def line(ident, row, base):
    ob = row.get("observation", {})
    gain = speed(row, base)
    ratio = f"{gain:.4f}x" if gain is not None else "—"
    return (f"{ident:22} {row['state']:9} {str(ob.get('metric', '—')):>13} {ob.get('unit', '')}"
            f"  {ratio:>10}  {row['elapsed_s']:>7}s  {row.get('error', '')}")


def board(args):
    if args.study and args.target:
        paths = [RUNS / args.study / args.target / "manifest.json"]
    else:
        paths = sorted(RUNS.glob(f"{args.study or '*'}/{args.target or '*'}/manifest.json"))
    active = owner()
    data = []
    for path in paths:
        if not path.is_file():
            continue
        folder = path.parent
        rows = results(folder)
        checks = [{k: v for k, v in read(p).items() if k != "pairs"} for p in sorted(folder.glob("confirmations/*/summary.json"))]
        data.append({"study": folder.parent.name, "target": folder.name, "results": rows,
                     "proposals": proposals(folder), "best": best(rows), "confirmations": checks})
    if args.json:
        print(json.dumps({"resource": active, "studies": data}, ensure_ascii=False, indent=2))
        return
    print("host benchmark resource:", active or "free")
    for d in data:
        print(f"\n{d['study']} / {d['target']}   best by scope: {d['best']}")
        rows = d["results"]
        for ident in sorted(rows, key=lambda k: (k != "baseline", k)):
            print(line(ident, rows[ident], rows.get("baseline")))
        for check in d["confirmations"]:
            print("confirmation:", check["candidate"], "median paired speedup", check["median_paired_speedup"],
                  "faster each pair", check["faster_each_pair"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for cmd in ("run", "propose", "confirm", "board"):
        s = subs.add_parser(cmd)
        s.add_argument("target", choices=sorted(read(CONTRACT)), nargs="?" if cmd == "board" else None)
        s.add_argument("--study", type=name, default=None if cmd == "board" else "pilot")
        if cmd == "run":
            s.add_argument("--budget", type=int, help="max new evaluations in this invocation")
            s.add_argument("--only", nargs="+", type=name, help="allowlist ids plus baseline")
            s.add_argument("--retry-errors", action="store_true")
        if cmd == "propose":
            s.add_argument("params", help="JSON object within the adapter domain")
            s.add_argument("--reason", required=True, help="measured evidence motivating this proposal")
        if cmd == "confirm":
            s.add_argument("--candidate", type=name)
            s.add_argument("--pairs", type=int, default=2)
        if cmd == "board":
            s.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.action == "board":
        board(args)
        return 0
    if getattr(args, "budget", None) is not None and args.budget < 1:
        parser.error("--budget must be positive")
    if args.action == "confirm" and args.pairs < 2:
        parser.error("--pairs must be at least two to exercise both orders")
    adapter = importlib.import_module(f"{args.target}.adapter")
    folder = RUNS / args.study / args.target
    args.attempted = set()
    inputs = None
    failed = False
    while True:
        with resource(f"{args.study}/{args.target} {args.action}"):
            if inputs is None:
                inputs = manifest(adapter, args.target, folder)
            pool = {**inputs, **{k: v["spec"] for k, v in proposals(folder).items()}}
            if args.action == "propose":
                print(register(adapter, folder, pool, json.loads(args.params), args.reason))
                return 0
            if args.action == "confirm":
                return confirm(args, adapter, folder, pool)
            row = run(args, adapter, folder, inputs, pool)
            if row is None:
                return int(failed or any(r["state"] == "error" for k, r in results(folder).items()
                                        if not args.only or k in {*args.only, "baseline"}))
            failed |= row["state"] == "error"
        if args.budget and len(args.attempted) >= args.budget:
            return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(str(exc))
