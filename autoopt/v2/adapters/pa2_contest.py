"""The same C++ source candidate, tracked from one tile to process-level replay."""
from __future__ import annotations

import hashlib
import fcntl
import json
import os
from pathlib import Path
import statistics
import re
import subprocess
import sys
import tempfile
import time

from ...pa2 import adapter as legacy
from ..schemas import ROOT, RUNS, Observation

TASK = "pa2-contest"
STUDY = "paper-exp2-pa2-fidelity"
BINARY = "std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;"
SOURCE = "candidate_search.h"
F = 3389 / 18298  # Queue CPU samples, not a verified fraction of stage wall time.
BASE = "baseline"
SLICE = {"L0": "smallest-tile", "L1": "tile_snapshot", "L2": "snapshot-process", "L3": "stage06_and_fullflow_gate"}


ACTIVE_TILE_RANGES = {}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def spec(ident, tag, transforms, claim, layer="backend_algo", counter="pure_search_ms"):
    return {"id": ident, "layer": layer, "mechanism_tag": tag,
            "hypothesis": {"bottleneck": "DRT maze wavefront priority queue; 3389 of 18298 historical CPU samples",
                           "f": F, "local_speedup": 1 if ident == BASE else 1.25,
                           "expected_counter": counter,
                           "falsification_rule": claim},
            "payload": {"region_replace": [{"path": SOURCE, "old": a, "new": b} for a,b in transforms]}}


def candidates():
    result = [spec(BASE, "binary-reference", [], "Check the original search against an independent CPU implementation.")]
    for arity in (2, 4, 8):
        result.append(spec(f"dary{arity}",f"dary-{arity}",
                           [(BINARY, f"DaryQueue<{arity}> queue;")],
                           f"Reject the queue depth hypothesis if the {arity}-ary heap fails to reduce search time."))
    radix = [(BINARY, "RadixQueue queue;")]
    result.append(spec("radix","integer-frontier",radix,"Reject the integer bucket hypothesis if search time does not improve."))
    result.append(spec("radix-reuse","frontier-capacity-lifetime",[
        ("struct Candidate {","struct Candidate {\n  RadixQueue retained;"),
        (BINARY,"auto& queue = retained; queue.clear();")],
        "Retaining bucket capacity must reduce total batch time."))
    result.append(spec("radix-generation","visited-generation",radix + [
        ("std::vector<int> parent, touched, reverse;","std::vector<int> parent, reverse;\n  std::vector<unsigned> stamp; unsigned generation = 0;"),
        ("parent(nv, -1)","parent(nv, -1), stamp(nv, 0)"),
        ("for (int v : touched) distance[v] = LLONG_MAX;\n    touched.clear();",
         "if (++generation == 0) { std::fill(stamp.begin(), stamp.end(), 0); generation = 1; }"),
        ("touched.push_back(start);","stamp[start] = generation;"),
        ("if (value == distance[next]) {","const auto previous = stamp[next] == generation ? distance[next] : LLONG_MAX;\n        if (value == previous) {"),
        ("else if (value < distance[next])","else if (value < previous)"),
        ("if (distance[next] == LLONG_MAX) touched.push_back(next);","stamp[next] = generation;")],
        "Extra stamp accesses may offset savings from avoiding clears. Check search time."))
    result.append(spec("radix-packed","packed-adjacency",radix + [
        ("void prepare(const Fixture&) {}",
         "struct Arc { int to, cost, resource; };\n  std::vector<Arc> edges;\n  void prepare(const Fixture& f) {\n    edges.reserve(f.na);\n    for (int a=0; a<f.na; ++a) edges.push_back({f.to[a],f.cost[a],f.resource[a]});\n  }"),
        ("owners[f.resource[a]], next = f.to[a]","owners[edges[a].resource], next = edges[a].to"),
        ("const Distance value = d + f.cost[a];","const Distance value = d + edges[a].cost;")],
        "Charge edge reordering to preparation and lower the rank if that cost outweighs local savings.", "io_or_host_device"))
    return result


def prepare(study):
    """Persist base source once under the study. Old archives are read-only."""
    legacy.require_fixtures()
    directory = RUNS / study / "pa2-input"
    directory.mkdir(parents=True, exist_ok=True)
    header = directory / SOURCE
    tiles_dir = directory / "tiles"
    with (directory/".prepare.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        identity = {"archive_sha256": legacy.ARCHIVE_SHA,
                    "headers_sha256": {name: legacy.sha(legacy.MAZE / name) for name in legacy.HEADERS}}
        manifest = directory / "fixture-identity.json"
        if manifest.is_file() and json.loads(manifest.read_text()) != identity:
            raise ValueError("Routing fixture headers changed; select a fresh study")
        upstream = (legacy.MAZE / "bench_fixture.h").read_text()
        begin = upstream.index("struct Cpu {")
        end = upstream.index("\n};", begin) + len("\n};")
        source = upstream[begin:end].replace("struct Cpu {", "struct Candidate {\n  void prepare(const Fixture&) {}")
        source = source.replace("explicit Cpu(int nv)", "explicit Candidate(int nv)") + "\n"
        if not header.exists():
            staged=header.with_suffix(".part")
            staged.write_text(source)
            staged.replace(header)
        elif header.read_text() != source:
            raise ValueError("Routing base source changed; select a new study for these fixture headers")
        if not tiles_dir.exists():
            with tempfile.TemporaryDirectory(dir=directory) as t:
                unpacked = Path(t) / "tiles"; unpacked.mkdir()
                legacy.extract_tiles(unpacked)
                unpacked.rename(tiles_dir)
        if not manifest.is_file():
            part = manifest.with_suffix(".part")
            write(part, identity)
            part.replace(manifest)
    src = {SOURCE: header, "replay.cpp": Path(__file__).with_name("pa2_replay.cpp"),
           "pa2/queues.h": legacy.HERE / "queues.h"}
    return directory, src, sorted(tiles_dir.glob("*.maze"))


def build(study, candidate):
    from ..sandbox import materialize
    directory, src, tiles = prepare(study)
    card = json.loads((ROOT / "tasks/pa2-contest.json").read_text())
    sandbox = materialize(study,candidate,src,card)
    code = sandbox / SOURCE
    h = hashlib.sha256()
    for file in (sandbox/"replay.cpp",code,sandbox/"pa2/queues.h",legacy.MAZE/"bench_fixture.h",legacy.MAZE/"maze.h"):
        h.update(file.read_bytes())
    compiler = legacy.compiler()
    h.update(subprocess.check_output([compiler,"--version"])); h.update(str(legacy.FLAGS).encode())
    fingerprint = h.hexdigest()
    cache_root = Path(os.environ.get("AUTOOPT_CACHE_DIR", "/tmp/course-autoopt-cache")).expanduser()
    cache = cache_root / "pa2-v2" / fingerprint
    cache.mkdir(parents=True,exist_ok=True)
    executable = cache / "replay"
    with (cache/"build.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if not executable.exists():
            target = cache / f"replay-{os.getpid()}"
            cmd = [compiler,*legacy.FLAGS,"-I",str(legacy.MAZE),"-I",str(sandbox),"-I",str(sandbox/"pa2"),
                   str(sandbox/"replay.cpp"),"-o",str(target)]
            proc = subprocess.run(cmd,text=True,capture_output=True,timeout=14)
            if proc.returncode: raise RuntimeError(proc.stderr[-3000:])
            target.replace(executable)
    return executable, tiles, fingerprint


def timed(executable, tiles, mode, reps, trace, timeout):
    start = time.perf_counter()
    run = subprocess.run([str(executable),mode,str(reps),str(trace),*map(str,tiles)],
                         capture_output=True,text=True,timeout=timeout)
    wall_ms = (time.perf_counter()-start)*1000
    if run.returncode: raise RuntimeError(run.stderr[-1200:])
    rows = [tuple(map(float,row.split())) for row in run.stdout.splitlines()]
    if len(rows)!=reps: raise ValueError("incomplete timing records")
    return {"pure_ms": [r[0] for r in rows], "total_ms": [r[1] for r in rows],
            "process_ms": wall_ms}


def observe(study, candidate, fidelity, workdir=None):
    if fidelity == "L3":
        pack = ROOT / "h20_server_pack"
        if not (pack / "run.py").is_file():
            return Observation(False, None, "s", "PA2 H20 Stage 06 / interface only", {}, {
                "measured": False, "native_worker_wired": False, "interface_dry_run_ok": False,
                "outstanding": "Stage 06 requires the separately provisioned OpenROAD worker and H20 server pack."
            }).data()
        # Use a distinct ID: the packed-v3 CUDA integration and these CPU queue patches
        # do not share a binary, even if the user wants to promote the latter.
        command = [sys.executable,str(pack/"run.py"),"pa2","--level","all","--candidate-id","packed-v3-server"]
        plan = json.loads(subprocess.check_output(command,text=True,timeout=10))
        if plan.get("mode") != "dry-run" or not plan.get("stage_pairs"):
            raise ValueError("H20 plan lacks stage pairs")
        return Observation(False,None,"s","PA2 H20 Stage 06 / interface only",{},{
            "measured":False,"interface_dry_run_ok":True,"h20_plan":plan,
            "candidate_id_requested":candidate["id"],"native_worker_wired":False,
            "outstanding":"port the CPU queue patch to the live worker and demonstrate invocation before benchmarking it as the same candidate",
            "launcher":"h20_server_pack/run.py"}).data()
    if fidelity not in ("L0","L1","L2"): raise ValueError(fidelity)
    work = Path(workdir or RUNS / study / "raw" / candidate["id"] / fidelity)
    work.mkdir(parents=True,exist_ok=True)
    executable, all_tiles, fingerprint = build(study,candidate)
    tiles = [min(all_tiles,key=lambda f:f.stat().st_size)] if fidelity=="L0" else all_tiles
    directory = RUNS / study / "pa2-input"
    if fidelity in ACTIVE_TILE_RANGES:
        first,end=ACTIVE_TILE_RANGES[fidelity]
        tiles=all_tiles[first:end]
        oracle=directory/f"oracle-tiles-{first}-{end}.txt"
    else:
        oracle = directory / ("oracle-small.txt" if fidelity == "L0" else "oracle-all.txt")
    with oracle.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not oracle.is_file():
            # A partially written trace must never become the independent reference.
            baseline_exe = executable if candidate["id"] == BASE else build(study, candidates()[0])[0]
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                complete = Path(tmp) / "oracle.txt"
                timed(baseline_exe, tiles, "oracle", 1, complete, 15)
                complete.replace(oracle)
    expected = oracle.read_bytes()
    kinds, observations = [], []
    if fidelity=="L2":
        # Fresh processes/time.perf_counter through exit, including state allocation/reset and trace output.
        kinds = (["oracle"] if candidate["id"] == BASE else ["oracle","candidate","candidate","oracle"])
    else: kinds = ["candidate"]
    correct = True
    for i,kind in enumerate(kinds):
        trace = work / f"{i}-{kind}.txt"
        obs=timed(executable,tiles,kind,3 if fidelity=="L1" else 1,trace,15)
        observations.append(dict(kind=kind,**obs))
        correct &= trace.read_bytes()==expected
    measured = [o for o in observations if o["kind"]=="candidate"] or observations
    pure = statistics.median(x for o in measured for x in o["pure_ms"])
    total = statistics.median(x for o in measured for x in o["total_ms"])
    process = statistics.mean(o["process_ms"] for o in measured)
    meta = {"source_sha256":fingerprint,"tile_count":len(tiles),"requests":len(expected.splitlines()),
            "trace_sha256":hashlib.sha256(expected).hexdigest(),"ordered_path_cost_status_match":correct,
            "samples":observations,"native_worker_wired":False,
            "test_context":"fixed DRT graph snapshots; CPU; no realtime native-net rip-up or live writeback"}
    if fidelity=="L2" and candidate["id"] != BASE:
        ratios=[observations[0]["process_ms"]/observations[1]["process_ms"],
                observations[3]["process_ms"]/observations[2]["process_ms"]]
        meta.update(paired_speedup=ratios, confirmed_faster=all(v>1 for v in ratios))
    stats={"pure_kernel_search_ms":pure,"total_with_prep_ms":total,"prepare_and_commit_ms":total-pure,
           "process_ms":process}
    obs=Observation(correct,process if fidelity=="L2" else total,"ms",SLICE[fidelity],stats,meta).data()
    write(work/"observation.json",obs)
    return obs


def docker_ready():
    from ...openroad import replay as worker
    context=os.environ.get("AUTOOPT_DOCKER_CONTEXT","colima")
    started=time.monotonic()
    data={"context":context}
    try:
        for key,cmd in (("contexts",["docker","context","ls","--format","{{.Name}}"]),
                        ("image",["docker","--context",context,"image","inspect","--format={{.Id}}",worker.IMAGE])):
            p=subprocess.run(cmd,text=True,capture_output=True,timeout=max(.1,19-(time.monotonic()-started)))
            data[key]=p.stdout.strip() if not p.returncode else p.stderr.strip()
            if p.returncode: break
        data["ready"]=data.get("image")==worker.IMAGE_ID
    except (OSError,subprocess.TimeoutExpired) as error: data.update(ready=False,error=str(error))
    data["elapsed_s"]=time.monotonic()-started
    return data


def historical_worker():
    """Read counter/quality pairs for the same archived CPU and packed-H20 campaigns."""
    from ...openroad import replay as worker
    data_dir = worker.DRT / "results/packed_worker"
    runs = {}
    for mode in ("cpuA","cpuB","packedA","packedB"):
        path, = (data_dir/mode).glob("replay-*/summary.json")
        summary = json.loads(path.read_text())
        row={"source":str(path.relative_to(worker.DRT)), "wall_s":summary["elapsed_s"],
             "drc_markers":summary["drc"]["violations"],
             "marker_multiset_sha256":summary["drc"]["marker_multiset_sha256"]}
        if mode.startswith("packed"):
            log=path.with_name("replay.log").read_text()
            for tag in ("PA2_DRT","PA2_EPOCH"):
                line = next(l for l in reversed(log.splitlines()) if l.startswith(tag+" "))
                row.update({k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)})
        runs[mode]=row
    b=runs["packedA"]
    return {"scope":"archived H20 OpenROAD process, one real worker; distinct v3 CUDA candidate",
            "runs":runs,"proposed":b["proposed"],"adopted":b["accepted"],
            "rejected_realtime_cost":b["reject_cost"],"rejected_edge":b["reject_edge"],
            "cpu_astar_fallback":b["cpu_searches"],"adoption_proxy":b["accepted"]/b["proposed"],
            "cpu_mean_s":statistics.mean(runs[k]["wall_s"] for k in ("cpuA","cpuB")),
            "packed_mean_s":statistics.mean(runs[k]["wall_s"] for k in ("packedA","packedB")),
            "new_cpp_candidates_integrated":False}


def native_check(study):
    from ...openroad import replay as worker
    out=RUNS/study/"worker-control"
    if (out/"worker-pairs.json").exists(): return json.loads((out/"worker-pairs.json").read_text())
    ready=docker_ready()
    rows=[]
    if ready["ready"]:
        for i,count in enumerate((None,32,32,None)):
            directory=out/f"{i}-{count or 'default'}"
            obs=worker.run_worker(directory,count,ready["context"])
            rows.append({"position":i,"tcache_count":count,**obs})
            if not obs["correct"]: break
    result={"scope":"native 148-net OpenROAD worker, tcache ABI control separate from the tile queue patches",
            "readiness":ready,"pairs":rows,"all_correct":all(r["correct"] for r in rows) if rows else None,
            "queue_patches_wired":False}
    if len(rows)==4: result["speedup"]=[rows[0]["metric"]/rows[1]["metric"],rows[3]["metric"]/rows[2]["metric"]]
    write(out/"worker-pairs.json",result)
    return result


def native_plugin_plan(candidate_id, build_dir, deps, library, openroad, capture, output):
    """Build and run the pinned DRT Tcl plugin with CPU/GPU modes on one Linux host.

    'build_dir' is the candidate's configured b16 OpenROAD checkout; it owns
    all source modifications. Build and input provenance are retained in the plan.
    """
    from ...openroad import replay as worker
    output=Path(output).resolve()
    builder=worker.DRT / "integration/extension/build_plugin.py"
    binary=output/"plugin/libpa2drt_stage.so"
    compile_cmd=[sys.executable,str(builder),str(build_dir),str(deps),str(output/"plugin"),
                 "--library",str(library),"--stage"]
    calls=[]
    for index,mode in enumerate(("cpu","gpu","gpu","cpu")):
        path=output/f"{index}-{mode}"
        calls.append({"environment":{"PA2_DRT_GPU":str(int(mode=="gpu"))},"mode":mode,
                      "command":[sys.executable,str(worker.DRIVER),"--worker",str(capture),
                       "--openroad",str(openroad),"--plugin",str(binary),"--out",str(path)],
                      "output":str(path)})
    return {"candidate_id":candidate_id,"build":compile_cmd,"plugin":str(binary),
            "library":str(library),"openroad":str(openroad),"build_dir":str(build_dir),
            "replay_calls":calls,"output":str(output)}


def run_native_plugin(plan):
    from ...openroad import replay as worker
    """Linux host with the matching reference build, dependencies and CUDA library."""
    directory=Path(plan["output"])
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("native plugin evidence directory must be fresh")
    directory.mkdir(parents=True,exist_ok=True)
    native_version=subprocess.check_output([plan["openroad"],"-version"],text=True).strip()
    if native_version!=worker.OPENROAD:
        raise ValueError("OpenROAD does not match pinned b16 build")
    write(directory/"plan.json",plan)
    with (directory/"build.log").open("w") as logfile:
        subprocess.run(plan["build"],check=True,stdout=logfile,stderr=subprocess.STDOUT)
    fingerprint={k:hashlib.sha256(Path(plan[k]).read_bytes()).hexdigest()
                 for k in ("openroad","library","plugin")}
    results=[]
    for call in plan["replay_calls"]:
        env=dict(os.environ,**call["environment"])
        with (directory/(Path(call["output"]).name+".log")).open("w") as logfile:
            subprocess.run(call["command"],env=env,check=True,stdout=logfile,stderr=subprocess.STDOUT)
        summary,=Path(call["output"]).glob("replay-*/summary.json")
        report=json.loads(summary.read_text())
        log=summary.with_name("replay.log").read_text()
        line=next((l for l in reversed(log.splitlines()) if l.startswith("PA2_DRT ")),"")
        counters={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)}
        drc=report.get("drc") or {}
        valid=(report.get("rc")==0 and report.get("worker_updated")=="true" and
               report.get("returned") and drc.get("violations",108)<=107 and
               (drc.get("marker_multiset_sha256")==worker.SHA if call["mode"]=="cpu"
                else counters.get("accepted",0)>0 and counters.get("api_errors")==0))
        results.append({"mode":call["mode"],"wall_s":report["elapsed_s"],"correct":valid,
                        "counters":counters,"drc":drc,"source":str(summary)})
        write(directory/"worker-results.json",{"candidate_id":plan["candidate_id"],
               "binaries_sha256":fingerprint,"runs":results,"scope":"one native DRT worker"})
        if not valid: break
    return results


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Prepare or run a candidate native OpenROAD worker plugin")
    for arg in ("candidate-id","build-dir","deps","library","openroad","capture","output"):
        parser.add_argument("--"+arg,required=True,type=str if arg=="candidate-id" else Path)
    parser.add_argument("--execute",action="store_true")
    args=vars(parser.parse_args())
    execute=args.pop("execute")
    native_plan=native_plugin_plan(**args)
    print(json.dumps(run_native_plugin(native_plan) if execute else native_plan,indent=2))
