"""Build a CPU-only Tcl worker extension and replay one captured OpenROAD worker."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

CPU_MARKERS = "8b1528a7fdefc0bfa4185da5646b97d75ad71a585a121f168df80ab1bab4c802"
CASE = "workerx193200_y193200"
FILES = (
    "dr/FlexGridGraph_maze.cpp",
    "dr/FlexDR_maze.cpp",
    "dr/FlexDR.cpp",
    "TritonRoute.cpp",
)
ROOT = Path.cwd().resolve()
SRC = ROOT / "source"
DRT = SRC / "src/drt/src"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def build(out, override=None):
    out.mkdir(parents=True, exist_ok=True)
    dirs = [
        ROOT / "generated",
        SRC / "include",
        DRT,
        *sorted((SRC / "src").glob("*/include")),
        SRC / "src",
        ROOT / "headers/include",
        ROOT / "headers/include/eigen3",
        Path("/usr/include/tcl"),
    ]
    flags = [
        "c++",
        "-std=c++17",
        "-fopenmp",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-ffunction-sections",
        "-fdata-sections",
        "-DSPDLOG_FMT_EXTERNAL",
        "-DFMT_HEADER_ONLY",
        "-DFMT_DEPRECATED_OSTREAM",
        "-include",
        "fmt/ostream.h",
        *["-I" + str(d) for d in dirs],
    ]
    objects = []
    for source in [*(DRT / f for f in FILES), ROOT / "pa2_tcl.cpp"]:
        local = source.name == "FlexGridGraph_maze.cpp"
        obj = (out if local else ROOT / "objects") / (source.stem + ".o")
        obj.parent.mkdir(exist_ok=True)
        if not obj.exists():
            if local and override:
                source = override
            with (obj.with_suffix(".log")).open("wb") as log:
                subprocess.run(
                    [*flags, "-c", source, "-o", obj.with_suffix(".tmp")],
                    stdout=log,
                    stderr=log,
                    check=True,
                    timeout=220,
                )
            obj.with_suffix(".tmp").replace(obj)
        objects.append(obj)
    visibility = out / "exports.map"
    visibility.write_text("{ global: Pa2drt_Init; local: *; };\n")
    target = out / "cpu.so"
    subprocess.run(
        [
            "c++",
            "-shared",
            "-fopenmp",
            "-Wl,-Bsymbolic-functions",
            "-Wl,--gc-sections",
            "-Wl,--version-script," + str(visibility),
            *objects,
            "-o",
            target,
        ],
        check=True,
        timeout=40,
    )
    return target


def geometry(report):
    chunks = re.split(r"^[ \t]*violation type:[ \t]*", report.read_text(), flags=re.M)
    if chunks[0].strip() or len(chunks) < 2:
        raise ValueError("missing worker report")
    rows = []
    for chunk in chunks[1:]:
        fields = [s.strip() for s in chunk.splitlines() if s.strip()]
        if (
            len(fields) != 3
            or not fields[1].startswith("srcs:")
            or not fields[2].startswith("bbox =")
        ):
            raise ValueError("unexpected marker record")
        rows.append((fields[0], sorted(fields[1][5:].split()), fields[2]))
    encoded = json.dumps(
        sorted(rows), ensure_ascii=False, separators=(",", ":")
    ).encode()
    return (
        len(rows),
        hashlib.sha256(encoded).hexdigest(),
        dict(Counter(x[0] for x in rows)),
    )


def measure(bundle, plugin, out, tcache=None, jemalloc=None):
    out.mkdir(parents=True, exist_ok=False)
    case = bundle / "case"
    tcl = out / "worker.tcl"
    tcl.write_text(
        "set_thread_count 2\nset_debug_level DRT autotuner 1\nload $::env(AO_PLUGIN) Pa2drt\nset start [clock microseconds]\n"
        "::pa2drt::run_worker $::env(AO_CASE) "
        + CASE
        + ' worker.drc.rpt\nputs "WORKER_COMMAND_US [expr {[clock microseconds]-$start}]"\n'
    )
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PA2_DRT_GPU="0",
        OMP_NUM_THREADS="2",
        AO_PLUGIN=str(plugin.resolve()),
        AO_CASE=str(case.resolve()),
    )
    env.pop("GLIBC_TUNABLES", None)
    env.pop("LD_PRELOAD", None)
    if jemalloc:
        env["LD_PRELOAD"] = str(jemalloc.resolve(strict=True))
    if tcache is not None:
        env["GLIBC_TUNABLES"] = "glibc.malloc.tcache_count=" + str(tcache)
    with (out / "worker.log").open("wb") as fp:
        begin = time.monotonic()
        p = subprocess.run(
            [
                (bundle / "bin/openroad-native").resolve(),
                "-exit",
                "-no_init",
                tcl.resolve(),
            ],
            cwd=out,
            env=env,
            stdout=fp,
            stderr=fp,
            timeout=100,
        )
        wall = time.monotonic() - begin
    text = (out / "worker.log").read_text()
    times = re.findall(r"^WORKER_COMMAND_US (\d+)$", text, re.M)
    end = re.findall(r"End number of markers\s+(\d+)\.\s+Updated=(\S+)", text)
    if p.returncode or len(times) != 1 or not end:
        raise RuntimeError("worker failed or incomplete")
    n, geometry_sha, types = geometry(out / "worker.drc.rpt")
    row = {
        "returncode": p.returncode,
        "process_s": wall,
        "worker_s": int(times[0]) / 1e6,
        "markers": n,
        "markers_by_type": types,
        "geometry_sha256": geometry_sha,
        "worker_updated": end[-1][1].lower() == "true",
        "extension_sha256": sha(plugin),
        "tcache": tcache,
    }
    row.update(
        allocator_sha256=sha(jemalloc) if jemalloc else None,
        report_sha256=sha(out / "worker.drc.rpt"),
        probe_visits=sum(map(int, re.findall(r"^AO_VISITS (\d+)$", text, re.M))),
    )
    row["correct"] = (
        "cannot be preloaded" not in text
        and row["worker_updated"]
        and int(end[-1][0]) == n == 107
        and geometry_sha == CPU_MARKERS
    )
    (out / "result.json").write_text(json.dumps(row, sort_keys=True))
    return row


if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", TMPDIR=str(ROOT), HOME=str(ROOT))
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "measure"])
    ap.add_argument("directory", type=Path)
    ap.add_argument("--override", type=Path)
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--plugin", type=Path)
    ap.add_argument("--tcache", type=int)
    ap.add_argument("--jemalloc", type=Path)
    args = ap.parse_args()
    if args.action == "build":
        print(sha(build(args.directory, args.override)))
    else:
        print(
            json.dumps(
                measure(
                    args.bundle, args.plugin, args.directory, args.tcache, args.jemalloc
                )
            )
        )
