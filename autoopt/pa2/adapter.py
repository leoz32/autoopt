"""Profile-guided single-threaded maze search on 28 exported OpenROAD worker snapshots."""

from __future__ import annotations

import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import tarfile
import lzma
import gzip
import tempfile

if __package__ == "pa2":  # python autoopt/flow.py
    from paths import course_root
else:
    from ..paths import course_root

HERE = Path(__file__).resolve().parent
PROJECT = course_root() / "pa2_gpu_drt"
BUNDLED = HERE.parents[1] / "fixtures/pa2_drt"
HEADERS = ("bench_fixture.h", "maze.h")


def resolve_fixtures():
    """Select a complete bundle so the frozen replay and its headers stay together."""
    override = os.environ.get("AUTOOPT_PA2_FIXTURES")
    roots = [Path(override).expanduser().resolve()] if override else []
    roots.append(BUNDLED)
    locations = [(root / name, root) for root in roots for name in ("epoch_tiles.tar.xz", "epoch_tiles.tgz")]
    locations.append((PROJECT / "results/epoch_worker/epoch_tiles.tgz", PROJECT / "cuda/maze"))
    for archive, headers in locations:
        if archive.is_file() and all((headers / name).is_file() for name in HEADERS):
            return archive, headers
    # The CLI can still show help or browse archived results with no routing data.
    return locations[0]


ARCHIVE, MAZE = resolve_fixtures()
# Stable upstream dataset ID for historical trial keys. Each physical archive has its own digest in provenance.
ARCHIVE_SHA = "f0f1863951b648a04ed21db8ce2ba5485f5c6eae6be42b117f2fe10af2a8f2e2"
REPETITIONS = 5
FLAGS = ["-std=c++17", "-O3", "-DNDEBUG"]
SCOPE = "PA2 CPU replay / 28 DRT tile snapshots / 119 sequential requests"
UNIT = "ms"
PARAMETERS = {"queue", "arity", "reuse"}


def propose(params: dict) -> dict:
    """Build a candidate from a whitelisted frontier and allocation policy."""
    if not isinstance(params, dict) or set(params) - PARAMETERS:
        raise ValueError("expected queue, optional arity and optional reuse")
    kind = params.get("queue")
    reuse = params.get("reuse", False)
    if type(reuse) is not bool:
        raise ValueError("reuse must be boolean")
    if kind == "binary" and not reuse and "arity" not in params:
        return {"id": "baseline", "hypothesis": "Use single-threaded binary-heap Dijkstra as the reference.",
                "changes": {"queue": "binary"}, "parents": []}
    if kind == "dary":
        arity = params.get("arity", 4)
        if type(arity) is not int or arity not in (2, 4, 8, 16):
            raise ValueError("arity must be 2, 4, 8 or 16")
        change = {"queue": kind, "arity": arity}
        stem = f"dary{arity}"
        hypothesis = f"Use a {arity}-ary heap to trade queue depth against comparisons per pop."
        parent = "dary4" if arity != 4 else "baseline"
    elif kind == "radix" and "arity" not in params:
        stem = "radix"
        change = {"queue": kind}
        hypothesis = "Positive integer weights yield monotone extracted distances. Bucket by the highest differing bit to reduce comparisons."
        parent = "baseline"
    else:
        raise ValueError("unsupported queue, arity or reuse combination")
    if reuse:
        change["reuse"] = True
        parent = stem
        hypothesis += " Reuse queue capacity across requests on the same tile to reduce allocations."
    return {"id": stem + ("-reuse" if reuse else ""), "changes": change,
            "hypothesis": hypothesis, "parents": [parent]}


def candidates() -> list[dict]:
    return [propose({"queue": k}) for k in ("binary", "dary", "radix")]


def followups(winner: dict, results: dict) -> list[dict]:
    """Select one new frontier experiment using round-one measurements."""
    if winner["id"] == "baseline":
        options = [c for c in candidates() if c["id"] != "baseline"
                   and results.get(c["id"], {}).get("correct")]
        if not options:
            return []
        winner = min(options, key=lambda c: results[c["id"]]["metric"])
    params = winner["changes"]
    if params["queue"] == "radix":
        next_params = {"queue": "radix", "reuse": True}
    else:
        next_params = {"queue": "dary", "arity": 8}
    return [] if propose(next_params)["id"] in results else [next_params]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compiler() -> str:
    value = os.environ.get("CXX") or "c++"
    found = shutil.which(value)
    if not found:
        raise RuntimeError(f"C++17 compiler unavailable: {value}")
    return found


@lru_cache(maxsize=16)
def _verify_archive(path: Path, stat_key: tuple) -> None:
    opener = lzma.open if path.suffix == ".xz" else gzip.open
    digest = hashlib.sha256()
    with opener(path, "rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20), b""):
            digest.update(chunk)
    if digest.hexdigest() != "4df699d8256b7b79d5c709ca9c44e51a316a328d416fcd71b9c0ad53477facf6":
        raise ValueError("Routing tiles differ from the pinned reference export")


def require_fixtures() -> None:
    missing = [p.name for p in (ARCHIVE, *(MAZE / name for name in HEADERS)) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing routing replay inputs (" + ", ".join(missing) +
                                "). Restore fixtures/pa2_drt or set AUTOOPT_PA2_FIXTURES "
                                "to the directory containing epoch_tiles.tar.xz (or epoch_tiles.tgz), bench_fixture.h and maze.h.")
    st = ARCHIVE.stat()
    _verify_archive(ARCHIVE, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))


def provenance() -> dict:
    require_fixtures()
    paths = [ARCHIVE, MAZE / "bench_fixture.h", MAZE / "maze.h",
             HERE / "replay.cpp", HERE / "queues.h", HERE / "adapter.py"]
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                      text=True).strip()
    return {
        "sha256": {f.name: sha(f) for f in paths},
        "host": {"system": platform.system(), "release": platform.release(),
                 "architecture": platform.machine(), "cpu": cpu},
        "compiler": compiler(),
        "compiler_version": subprocess.check_output([compiler(), "--version"], text=True).strip(),
        "flags": FLAGS, "threads": 1, "measured_repetitions": REPETITIONS,
    }


def extract_tiles(directory: Path) -> list[Path]:
    require_fixtures()
    files = []
    with tarfile.open(ARCHIVE, "r:*") as archive:
        for member in archive:
            if not re.fullmatch(r"tiles/stage06(?:-\d+-x\d+-y\d+)?\.maze", member.name):
                continue
            path = directory / Path(member.name).name
            if not member.isfile() or path.exists():
                raise ValueError(f"unexpected input entry: {member.name}")
            with archive.extractfile(member) as source, path.open("xb") as output:
                shutil.copyfileobj(source, output)
            files.append(path)
    if len(files) != 28:
        raise ValueError(f"expected 28 exported snapshots, found {len(files)}")
    return sorted(files)


def search_code(changes: dict) -> str:
    # The baseline translation unit includes the original search unchanged.
    # Emit the same relaxation, ownership and parent-tie logic for each candidate.
    source = (MAZE / "bench_fixture.h").read_text()
    begin = source.index("struct Cpu {")
    end = source.index("\n};", begin) + len("\n};")
    source = source[begin:end].replace("struct Cpu {", "struct CandidateCpu {")
    source = source.replace("explicit Cpu(int nv)", "explicit CandidateCpu(int nv)")
    queue_type = ("RadixQueue" if changes["queue"] == "radix"
                  else f"DaryQueue<{changes.get('arity', 2)}>")
    old = "std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;"
    if source.count(old) != 1:
        raise RuntimeError("upstream CPU queue declaration changed")
    if changes.get("reuse"):
        source = source.replace("struct CandidateCpu {",
                                f"struct CandidateCpu {{\n  {queue_type} queue;")
        return source.replace(old, "queue.clear();")
    return source.replace(old, f"{queue_type} queue;")


def evaluate(candidate: dict, workdir: Path) -> dict:
    expected = propose(candidate["changes"])
    if candidate["id"] != expected["id"]:
        raise ValueError("candidate ID disagrees with the queue parameters")
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="maze-", dir=workdir) as scratch:
        tmp = Path(scratch)
        tiles = extract_tiles(tmp)
        (tmp / "candidate_search.h").write_text(search_code(expected["changes"]))
        executable = tmp / "replay"
        build = subprocess.run([compiler(), *FLAGS, "-I", str(MAZE), "-I", str(tmp),
                                str(HERE / "replay.cpp"), "-o", str(executable)],
                               text=True, capture_output=True, timeout=90)
        if build.returncode:
            raise RuntimeError(f"C++ compilation failed:\n{build.stderr}")
        baseline = expected["id"] == "baseline"
        trace = workdir / "reference-paths.txt"
        command = [str(executable), str(REPETITIONS), str(int(baseline)), str(trace),
                   *map(str, tiles)]
        run = subprocess.run(command, text=True, capture_output=True, timeout=180)
        (workdir / "timing.log").write_text(run.stdout + run.stderr)
        if run.returncode:
            if "ordered paths, costs or status disagree" in run.stderr:
                return {"correct": False, "metric": None, "unit": UNIT, "scope": SCOPE,
                        "details": {"reason": run.stderr.strip()}}
            raise RuntimeError(f"replay failed:\n{run.stderr}")
    samples = {"reference": [], "candidate": []}
    loads = {"reference": [], "candidate": []}
    for row in run.stdout.splitlines():
        rep, which, total_ms, load_ms = row.split()
        if int(rep) != len(samples[which]):
            raise ValueError("incomplete timing output")
        samples[which].append(float(total_ms))
        loads[which].append(float(load_ms))
    measured = "reference" if baseline else "candidate"
    if len(samples[measured]) != REPETITIONS or len(samples["reference"]) != REPETITIONS:
        raise ValueError("missing timing repetitions")
    paths = [line.split() for line in trace.read_text().splitlines()]
    if len(paths) != 119:
        raise ValueError(f"expected 119 requests, found {len(paths)}")
    paired = [a / b for a, b in zip(samples["reference"], samples[measured])]
    details = {
        "tiles": 28, "queries": len(paths), "routed": sum(p[2] == "0" for p in paths),
        "committed_arcs": sum(len(p) - 4 for p in paths), "exact_paths": True,
        "reference_path_sha256": sha(trace), "repetitions": REPETITIONS,
        "timing_ms": samples[measured], "paired_reference_ms": samples["reference"],
        "read_build_ms": loads[measured], "paired_speedup": paired,
        "median_paired_speedup": statistics.median(paired),
        "timer_includes": ["file read (warm OS cache)", "CSR construction and validation",
                           "solver allocation", "search", "result materialization", "owner updates"],
        "timer_excludes": ["archive extraction", "compilation", "correctness comparison",
                           "OpenROAD graph export and chip-level stages"],
        "guardrails": {"RTL_or_flow_configuration_changes": False, "worker_replayed": False,
                       "full_flow": False, "DRV": None, "WNS": None, "TNS": None,
                       "DRC": None, "LVS": None},
    }
    return {"correct": True, "metric": statistics.median(samples[measured]), "unit": UNIT,
            "scope": SCOPE, "details": details}
