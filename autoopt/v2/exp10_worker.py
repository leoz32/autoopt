"""Fresh CPU OpenROAD replay, distinct from the Codex routing snapshot experiment."""

import argparse
import json
import os
from pathlib import Path
from statistics import geometric_mean

from .eda_worker import CPU_MARKERS
from .exp10_eda import OUT, RUNS, persist, run, summarize, upload

HERE = OUT / "worker"
# The bundle is an input to deployment. Keep the path out of published evidence.
BUNDLE = os.environ.get("AUTOOPT_EDA_BUNDLE")
SOURCES = ["baseline", "retain", "early", "indexed", "retain-early"]
JEM = "allocator/usr/lib/x86_64-linux-gnu/libjemalloc.so.2"
SCREEN = [(s, "default") for s in SOURCES] + [
    ("baseline", "tcache256"),
    ("baseline", "jemalloc"),
]
EXPECTED = "a4117c23c5c8acf6c9678a6cb086f000b79476369da7efe8a78a70826956ad3d"


def remote_json(script, timeout=120):
    return json.loads(
        run(
            [
                "python3",
                "-B",
                "-c",
                "from eda_worker import *\nbundle=Path("
                + repr(BUNDLE)
                + ")\n"
                + script,
            ],
            timeout,
        )
    )


def prepare():
    persist(
        HERE / "protocol.json",
        {
            "scope": "One previously captured CPU worker; fresh processes, same input for screening and confirmation. No whole design, independent chip, or GPU run.",
            "screen": SCREEN,
            "report": "all 107 sorted type, source multiset and bounding-box triples, preserving duplicates",
            "geometry_sha256": CPU_MARKERS,
            "selection": "Fastest correct non-reference queue/edge variant and fastest correct allocator variant by single process wall time. Confirm both and their combination without reselection.",
            "confirmation": "For each sealed variant, A/B/B/A vs default baseline, then B/A/A/B. Report all ratios, geometric mean and number over 1.00 and 1.02. Correctness required in every position. No further rounds based on outcomes.",
            "diagnostic": "Separate instrumented copy counts calls through the selected maze-search function. Excluded from confirmation.",
            "allocator_source": "https://deb.debian.org/debian/pool/main/j/jemalloc/libjemalloc2_5.3.0-1_amd64.deb",
            "allocator_package_sha256": EXPECTED,
            "resources": "x86-64 CPU, OMP_NUM_THREADS=2, same unmodified capture, hidden CUDA. One local benchmark lock shared with the snapshot experiment. Other tenants and OS load are uncontrolled.",
        },
    )
    record = remote_json(
        """import platform
case=bundle/'case'
assert sha(Path('allocator.deb'))=="""
        + repr(EXPECTED)
        + """
print(json.dumps(dict(machine=platform.machine(),compiler=subprocess.check_output(['c++','-dumpfullversion'],text=True).strip(),
 openroad=sha(bundle/'bin/openroad-native'),case={p.name:sha(p) for p in case.iterdir() if p.is_file()},
 sources={f:sha(DRT/f) for f in FILES},tcl=sha(Path('pa2_tcl.cpp')),
 transformed={v:sha(Path(v)/'maze.cpp') for v in ['retain','early','indexed','retain-early']})))"""
    )
    persist(HERE / "inputs.json", record)


def block(label, design):
    path = HERE / (label + ".json")
    if path.is_file():
        return json.loads(path.read_bytes())
    rows = remote_json(
        """import fcntl
results=[]
with open('cpu-timing.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 for i,(source,alloc) in enumerate("""
        + repr(design)
        + """):
  out=Path("native-trials")/("""
        + repr(label)
        + """+'-'+str(i))
  saved=out/'result.json'
  if saved.is_file():r=json.loads(saved.read_text())
  else:r=measure(bundle,Path(source)/'cpu.so',out,256 if alloc=='tcache256' else None,Path("""
        + repr(JEM)
        + """) if alloc=='jemalloc' else None)
  assert r['extension_sha256']==sha(Path(source)/'cpu.so') and bool(r.get('allocator_sha256'))==(alloc=='jemalloc') and r['tcache']==(256 if alloc=='tcache256' else None)
  results.append(dict(r,source=source,allocator=alloc))
print(json.dumps(results))""",
        200,
    )
    persist(path, rows)
    print(label, [(round(r["process_s"], 3), r["correct"]) for r in rows], flush=True)
    return rows


def probe(source):
    # Count only the selected implementation in a separate build, never in the paired timing.
    remote_json(
        """source=Path("""
        + repr(source)
        + """)/'maze.cpp'
out=Path('probe')
out.mkdir(exist_ok=True)
s=source.read_text()
anchor='  // init wavefront'
assert s.count(anchor)==1
snippet='  struct Visits { unsigned n=0; ~Visits(){ std::cerr << "AO_VISITS " << n << std::endl; } }; static thread_local Visits visits; ++visits.n;'
p=out/'maze.cpp'
p.write_text(s.replace(anchor,snippet+'\\n'+anchor))
print(json.dumps(sha(build(out,p))))""",
        170,
    )
    row = block("probe", [("probe", "default")])[0]
    return dict(
        source=source,
        correct=row["correct"],
        visits=row["probe_visits"],
        instrumented=True,
    )


def study():
    prepare()
    screens = [block("screen-" + str(i), [c])[0] for i, c in enumerate(SCREEN)]
    assert screens[0]["correct"]
    choose = lambda pool: min(
        (x for x in pool if x["correct"]), key=lambda r: r["process_s"]
    )
    source = choose(screens[1 : len(SOURCES)])["source"]
    allocator = choose(screens[len(SOURCES) :])["allocator"]
    arms = {
        "source": (source, "default"),
        "allocator": ("baseline", allocator),
        "joint": (source, allocator),
    }
    persist(HERE / "seal.json", arms)
    baseline = ("baseline", "default")
    rows = {k: [] for k in arms}
    for order in ("ABBA", "BAAB"):
        for k in list(arms) if order == "ABBA" else list(reversed(arms)):
            records = block(
                k + "-" + order, [baseline if r == "A" else arms[k] for r in order]
            )
            for i in (0, 2):
                a, b = records[i : i + 2]
                if order[i] == "B":
                    a, b = b, a
                rows[k].append(
                    dict(
                        order=order[i : i + 2],
                        reference=a,
                        candidate=b,
                        correct=a["correct"] and b["correct"],
                        process_speedup=a["process_s"] / b["process_s"],
                        worker_speedup=a["worker_s"] / b["worker_s"],
                    )
                )
    results = {}
    for k, records in rows.items():
        ratios = [r["process_speedup"] for r in records]
        correct = all(r["correct"] for r in records)
        results[k] = dict(
            source=arms[k][0],
            allocator=arms[k][1],
            correct=correct,
            paired_speedups=ratios,
            speedup=geometric_mean(ratios) if correct else None,
            worker_speedup=geometric_mean(r["worker_speedup"] for r in records)
            if correct
            else None,
            over_1=sum(v > 1 for v in ratios),
            over_1_02=sum(v > 1.02 for v in ratios),
            pairs=records,
        )
    probe_record = probe(source)
    old = json.loads((RUNS / "paper-exp7-h20-live/paper-metrics.json").read_bytes())[
        "PA2"
    ]["policies"]
    history = [
        {
            k: r[k]
            for k in (
                "policy",
                "candidate",
                "paired_speedups",
                "exact_cpu_geometry",
                "confirmed_gain",
            )
        }
        for r in old
    ]
    summary = dict(
        scope="CPU-only native OpenROAD, one replayed worker and two independent order blocks on that same capture. Manual extensions and allocator controls. The tile-code search is separate.",
        geometry_sha256=CPU_MARKERS,
        markers=107,
        screen=screens,
        probe=probe_record,
        arms=results,
        archived_gpu_exp7=history,
    )
    persist(HERE / "summary.json", summary)


def runtime():
    info = remote_json("""import platform,sys
binary=bundle/'bin/openroad'
assert binary.read_bytes()[:4]==b'\\x7fELF'
print(json.dumps(dict(openroad_elf_sha256=sha(binary),launcher_sha256=sha(bundle/'bin/openroad-native'),
 libc=platform.libc_ver(),python=platform.python_version(),kernel=platform.system(),architecture=platform.machine(),
 bundled_library_sha256=sorted(sha(p) for p in (bundle/'lib').iterdir() if p.is_file() and not p.is_symlink()))))""")
    persist(HERE / "runtime.json", info)


def export():
    runtime()
    upload(Path(__file__).with_name("eda_artifacts.py"), "eda_artifacts.py")
    raw = json.loads(run(["python3", "-B", "eda_artifacts.py", BUNDLE]))
    persist(HERE / "artifacts.json", raw)
    summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    if not BUNDLE:
        parser.error(
            "Set AUTOOPT_EDA_BUNDLE to the captured worker bundle on the execution host"
        )
    try:
        if not args.export_only:
            study()
        export()
    except Exception as exc:
        raise SystemExit("Worker interrupted: " + type(exc).__name__) from None
