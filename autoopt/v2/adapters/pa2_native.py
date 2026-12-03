"""Disjoint DRT snapshot selection and a matched native OpenROAD worker experiment."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

STUDY = "paper-exp6-h20-closed-loop"
CPU = {"id":"cpu","gpu":0,"bundle":0,"trust":2.0,"strict":0}
NATIVE_VARIANTS = [
    {"id":"packed-v3","gpu":1,"bundle":1,"trust":2.0,"strict":0},
    {"id":"packed-tight","gpu":1,"bundle":1,"trust":1.25,"strict":0},
    {"id":"packed-loose","gpu":1,"bundle":1,"trust":3.0,"strict":0},
    {"id":"packed-strict","gpu":1,"bundle":1,"trust":1.0,"strict":1},
]
ORDER=("reference","candidate","candidate","reference")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def obj_hash(value):
    return sha(json.dumps(value,sort_keys=True,separators=(",",":")).encode())


def read(p):
    return json.loads(p.read_text())


def write(p,data):
    if __package__:
        from ..privacy import clean
        data=clean(data)
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=p.parent,delete=False) as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")
    os.replace(f.name,p)


def frozen(p,obj):
    if p.exists():
        if read(p)!=obj:raise ValueError("sealed specification differs: "+p.name)
    else:write(p,obj)


def algorithm_pool():
    from . import pa2_contest as a
    from ..exp2b import VARIANTS
    upstream=(a.legacy.MAZE/"bench_fixture.h").read_text()
    start=upstream.index("struct Cpu {")
    original=upstream[start:upstream.index("\n};",start)+3].replace("struct Cpu {","struct Candidate {\n  void prepare(const Fixture&) {}").replace("explicit Cpu(int nv)","explicit Candidate(int nv)")
    pool={}
    for candidate in a.candidates():
        source=original
        for change in candidate["payload"]["region_replace"]:
            old=change["old"]
            if source.count(old)!=1:raise ValueError("nonunique source change")
            source=source.replace(old,change["new"])
        pool[candidate["id"]]=source+"\n"
    for ident,(filename,_,_) in VARIANTS.items():
        pool[ident]=(Path(__file__).parent/filename).read_text()
    return pool


def build_all(tmp,pool):
    from . import pa2_contest as a
    harness=Path(__file__).with_name("pa2_replay.cpp")
    exe={}
    for ident,source in pool.items():
        folder=tmp/ident
        folder.mkdir()
        (folder/a.SOURCE).write_text(source)
        exe[ident]=folder/"replay"
        subprocess.run([a.legacy.compiler(),*a.legacy.FLAGS,"-I",str(folder),"-I",str(a.legacy.HERE),
                        "-I",str(a.legacy.MAZE),str(harness),"-o",str(exe[ident])],timeout=20,check=True,capture_output=True)
    return exe


def snapshots(study,tmp):
    from . import pa2_contest as a
    tile_dir=tmp/"tiles";tile_dir.mkdir()
    files=a.legacy.extract_tiles(tile_dir)
    files.sort(key=lambda p:sha(("autoopt-14x14-v1/"+p.name).encode()))
    groups={"search":files[:14],"holdout":files[14:]}
    metadata={g:[{"tile":p.name,"sha256":sha(p.read_bytes())} for p in ps] for g,ps in groups.items()}
    if len(groups["holdout"])!=14 or len({x["sha256"] for rows in metadata.values() for x in rows})!=28:
        raise ValueError("need 28 distinct snapshots")
    return groups,metadata


def local_row(out,phase,ident,exe,tiles):
    from .pa2_contest import timed
    p=out/"local"/phase/ident
    if (p/"measurement.json").exists():return read(p/"measurement.json")
    p.mkdir(parents=True,exist_ok=True)
    samples=[];expected=None
    for i,role in enumerate(ORDER):
        trace=p/f"{i+1}-{role}.trace"
        data=timed(exe,tiles,"oracle" if role=="reference" else "candidate",1,trace,25)
        trace_hash=sha(trace.read_bytes())
        if expected is None:expected=trace_hash
        samples.append({"role":role,"pure_search_ms":data["pure_ms"][0],"with_prep_ms":data["total_ms"][0],
                        "process_ms":data["process_ms"],"trace":str(trace.relative_to(out)),
                        "trace_sha256":trace_hash,"matches_reference":trace_hash==expected})
    middle=samples[1:3]
    ratios=[samples[0]["process_ms"]/samples[1]["process_ms"],samples[3]["process_ms"]/samples[2]["process_ms"]]
    result={"candidate":ident,"phase":phase,"correct":all(r["matches_reference"] for r in samples),
            "n_requests":len(trace.read_bytes().splitlines()),"tiles":len(tiles),"samples":samples,
            "paired_speedups":ratios,"mean_paired_speedup":statistics.mean(ratios),
            "scope":"one fresh CPU replay process per observation; original binary heap oracle and candidate share the compiled executable",
            "evidence":str((p/"measurement.json").relative_to(out))}
    for field in ("pure_search_ms","with_prep_ms","process_ms"):
        result[field]=statistics.mean(r[field] for r in middle)
    result["accepted"]=result["correct"] and all(x>1.02 for x in ratios)
    write(p/"measurement.json",result)
    return result


def ranked(rows):
    for name in ("pure_search_ms","with_prep_ms","process_ms"):
        eligible=sorted((r for r in rows if r["correct"]),key=lambda r:r[name])
        for i,r in enumerate(eligible,1):r[name+"_rank"]=i
    return rows


def choices(screen,search):
    from ..budget_policies import allocate,expected_return
    from . import pa2_contest as a
    base=next(x for x in search if x["candidate"]=="baseline")
    low={r["candidate"]:r for r in screen}
    rows=[]
    for r in search:
        if r["candidate"]=="baseline" or not r["correct"] or not low[r["candidate"]]["correct"]:continue
        bp=base["pure_search_ms"];bt=base["with_prep_ms"];gross=a.F*(1-r["pure_search_ms"]/bp)
        row={"id":r["candidate"],"pure_ms":r["pure_search_ms"],"total_ms":r["with_prep_ms"],
             "base_total_ms":bt,"base_pure_ms":bp,"screen_ms":low[r["candidate"]]["with_prep_ms"],"f":a.F,
             "risk":max(0,gross)*(1-16/119),"next_cost":2*(r["with_prep_ms"]+bt)/1000}
        row["expected_return"]=expected_return(row);rows.append(row)
    return {"strategies":{s:allocate(rows,1,s,seed=26,audit_fraction=0) for s in ("greedy","halving","autoopt")},
            "one_seat_per_strategy":True,"inputs":["screen.json","search.json"],"rows":rows}


def local(out):
    from . import pa2_contest as a
    from ..boards import lease
    if (out/"holdout.json").exists():return read(out/"holdout.json")
    with tempfile.TemporaryDirectory(prefix="autoopt-split-") as t:
        tmp=Path(t);groups,metadata=snapshots(out,tmp);pool=algorithm_pool()
        protocol={"scope":"retrospective repartition of one captured epoch; all candidate mechanisms existed before this study and the same 28 tiles had been used in earlier studies",
             "split":"sort by SHA256 of UTF-8 autoopt-14x14-v1/<filename>, first 14 search and last 14 holdout, no duplicate content",
             "groups":metadata,"archive_sha256":a.legacy.ARCHIVE_SHA,"screen":"first 2 of 14 search tiles",
             "pool_order":list(pool),"candidate_source_sha256":{i:sha(s.encode()) for i,s in pool.items()},
             "harness_sha256":sha(Path(__file__).with_name("pa2_replay.cpp").read_bytes()),
             "support_sha256":{p.name:sha(p.read_bytes()) for p in (a.legacy.HERE/"queues.h",a.legacy.MAZE/"bench_fixture.h",a.legacy.MAZE/"maze.h")},
             "compiler":subprocess.check_output([a.legacy.compiler(),"--version"],text=True).splitlines()[0],"flags":a.legacy.FLAGS,
             "threads":1,"pair_order":ORDER,"physical_pairs":2,"accept":"ordered status, cost and edge paths equal, both individual process speedups >1.02",
             "promotion":"one seat per strategy. Greedy uses L1 pure; halving screens on train-only L0 inclusive then L1 inclusive; autoopt uses the v2 integration-cost model and historical 16/119 adoption prior. Freeze the union before opening holdout.",
             "native_scope":"single captured worker; separate native GPU scheduler configs frozen before snapshot scoring, snapshot CPU source patches are not linked into the native binary",
             "native_configurations":[CPU,*NATIVE_VARIANTS],"native_pair_order":ORDER}
        # JSON round trip normalizes immutable tuples before equality checks.
        frozen(out/"protocol.json",json.loads(json.dumps(protocol)))
        with lease("host_wall_timer","pa2-14x14","Routing paired snapshot timings"):
            exe=build_all(tmp,pool)
            def measure(phase,ids,tiles):
                rows=ranked([local_row(out,phase,k,exe[k],tiles) for k in ids])
                if not rows[0]["correct"]:raise ValueError("binary reference failed")
                d={"rows":rows,"tile_names":[p.name for p in tiles],"ranking_denominator":len(ids)}
                if phase!="holdout": write(out/(phase+".json"),d)
                return d
            screen=measure("screen",list(pool),groups["search"][:2])
            search=measure("search",list(pool),groups["search"])
            decision=choices(screen["rows"],search["rows"])
            frozen(out/"promotion.json",decision)
            promoted=sorted({k for ids in decision["strategies"].values() for k in ids})
            hold=measure("holdout",["baseline",*promoted],groups["holdout"])
            hold["unobserved"]=sorted(set(pool)-{"baseline",*promoted})
            hold["strategies"]={}
            for strategy,ids in decision["strategies"].items():
                chosen=next(r for r in hold["rows"] if r["candidate"]==ids[0])
                hold["strategies"][strategy]={"candidate":chosen["candidate"],"correct":chosen["correct"],
                    "accepted":chosen["accepted"],"paired_speedups":chosen["paired_speedups"],
                    "delivered_speedup":chosen["mean_paired_speedup"] if chosen["accepted"] else 1.0}
            write(out/"holdout.json",hold)
            return hold

MARKER_HASHES={"cpu":"8b1528a7fdefc0bfa4185da5646b97d75ad71a585a121f168df80ab1bab4c802",
               "packed-v3":"d3c6a66aa80480e9bc2c1c001cbb983f09a5a0ddc4fb56ec357e4a81dd63c012"}
CASE_NAME="workerx193200_y193200"
CAPTURE=("init_globals.bin","design.odb",*[CASE_NAME+"/"+name for name in ("updates.bin","worker.bin","viadata.bin","worker_globals.bin")])


def geometry(rpt):
    text=rpt.read_text()
    blocks=re.split(r"^[ \t]*violation type:[ \t]*",text,flags=re.M)
    if blocks[0].strip() or len(blocks)<2:raise ValueError("missing expected native geometry records")
    rows=[]
    for b in blocks[1:]:
        parts=[l.strip() for l in b.splitlines() if l.strip()]
        if len(parts)!=3 or not parts[1].startswith("srcs:") or not parts[2].startswith("bbox ="):
            raise ValueError("unparsed native marker geometry")
        rows.append((parts[0],sorted(parts[1][5:].split()),parts[2]))
    ordered=sorted(rows)
    return ordered,sha(json.dumps(ordered,ensure_ascii=False,separators=(",",":")).encode())


def group(log,key):
    matches=re.findall(r"^"+key+r" (.*)$",log,re.M)
    if len(matches)>1:raise ValueError("ambiguous native counter group")
    return {k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",matches[0])} if matches else {}


def worker_sample(summary,settings):
    raw=read(summary);rows,mhash=geometry(summary.parent/"worker.drc.rpt")
    log=(summary.parent/"replay.log").read_text(errors="strict")
    drt=group(log,"PA2_DRT");epoch=group(log,"PA2_EPOCH");bundle=group(log,"PA2_BUNDLE")
    if not (raw.get("rc")==0 and raw.get("returned") and str(raw.get("worker_updated")).lower()=="true" and
            raw["reported_final_markers"]==raw["drc"]["violations"]==len(rows) and raw["drc"]["marker_multiset_sha256"]==mhash):
        raise ValueError("worker did not complete with a cross-checked DRC report")
    wall=raw["elapsed_s"]*1000; worker=raw["worker_command_s"]*1000
    if not 0<worker<=wall:raise ValueError("invalid worker/process time")
    if settings["gpu"]:
        # Zero accepted paths can be a legitimate negative for strict admission.
        # Verify the GPU executed independently of how many proposals were adopted.
        ok=(drt.get("queries",0)>0 and drt.get("api_errors")==0 and bundle.get("groups",0)>0
            and bundle.get("failures")==0 and drt["queries"]>=drt["proposed"]>=drt["consumed"]>=drt["accepted"]>=0
            and all(k in epoch for k in ("reject_cost","reject_edge","reject_ap","solve_us")))
    else:
        ok=drt.get("queries",0)==0 and drt.get("proposed",0)==0 and bundle.get("groups",0)==0
    if not ok:raise ValueError("observed worker mechanism does not meet the requested mode")
    count=drt.get("proposed",0)
    return {"config":settings["id"],"process_ms":wall,"worker_ms":worker,"marker_count":len(rows),
            "marker_sha256":mhash,"marker_multiset":rows,"marker_types":dict(collections.Counter(m[0] for m in rows)),
            "raw_report_sha256":sha((summary.parent/"worker.drc.rpt").read_bytes()),"mechanism_verified":ok,
            "drt":drt,"epoch":epoch,"bundle":bundle,"adoption_fraction":drt["accepted"]/count if count else None,
            "compilers_at_start":raw["compilers_at_start"],"compilers_at_end":raw["compilers_at_end"]}


def summarize_native(settings,samples,inputs,implementation):
    refs=[samples[i] for i in (0,3)];cand=samples[1:3]
    refhash=refs[0]["marker_sha256"];h=cand[0]["marker_sha256"]
    repeatable=refhash==refs[1]["marker_sha256"] and h==cand[1]["marker_sha256"]
    ref_ok=refhash==MARKER_HASHES["cpu"]
    style=MARKER_HASHES.get(settings["id"])
    exact_style=(h==style) if style else None
    match_cpu=h==refhash
    ratios=[refs[0]["process_ms"]/cand[0]["process_ms"],refs[1]["process_ms"]/cand[1]["process_ms"]]
    quiet=all(s["compilers_at_start"]==s["compilers_at_end"]==0 for s in samples)
    return {"id":settings["id"],"config":settings,"source_or_config_sha256":obj_hash({"config":settings,"implementation":implementation}),
            "implementation_sha256":implementation,"inputs_sha256":inputs,"samples":samples,"process_ms":statistics.mean(s["process_ms"] for s in cand),
            "worker_ms":statistics.mean(s["worker_ms"] for s in cand),"paired_process_speedups":ratios,"paired_mean_speedup":statistics.mean(ratios),
            "geometry_repeatable":repeatable,"geometry_exact_cpu":match_cpu,"geometry_exact_reference_style":exact_style,
            "geometry_exact_archived_packed":h==MARKER_HASHES["packed-v3"],"correct":repeatable and ref_ok and match_cpu and all(s["mechanism_verified"] for s in samples),
            "reference_matches_archived_cpu":ref_ok,"all_four_compiler_probes_quiet":quiet,
            "count_no_worse_than_cpu":all(s["marker_count"]<=r["marker_count"] for s,r in zip(cand,refs)),
            "confirmed_cpu_equivalent_speedup":bool(quiet and ref_ok and repeatable and match_cpu and all(r>1.02 for r in ratios))}


def server_worker(bundle,dest,ident):
    """On a leased GPU, execute only the single 148-net worker in this package."""
    variant=next(v for v in NATIVE_VARIANTS if v["id"]==ident)
    bundle=Path(bundle).resolve();dest=Path(dest).resolve()
    if dest==bundle or bundle in dest.parents:raise ValueError("output must be isolated from the release package")
    dest.mkdir(parents=True,exist_ok=True)
    files={"openroad":bundle/"bin/openroad","runner":bundle/"bin/replay_worker.py",
           "native_wrapper":bundle/"bin/openroad-native","maze":bundle/"lib/libpa2maze.so"}
    implementation={k:sha(v.read_bytes()) for k,v in files.items()}
    manifest={p.lstrip("./"):h for h,p in (line.split(None,1) for line in (bundle/"SHA256SUMS").read_text().splitlines())}
    for path in [*files.values(),*(bundle/"case"/name for name in CAPTURE)]:
        key=str(path.relative_to(bundle))
        if key in manifest and sha(path.read_bytes())!=manifest[key]:raise ValueError("package checksum mismatch")
    required=("bin/openroad","lib/libpa2maze.so")
    if not all(n in manifest for n in required):raise ValueError("native implementation is absent from release manifest")
    capture={k:sha((bundle/"case"/k).read_bytes()) for k in CAPTURE}
    result=dest/"public.json"
    if result.exists():
        previous=read(result)
        if previous["implementation_sha256"]!=implementation or previous["inputs_sha256"]!=capture or previous["config"]!=variant:
            raise ValueError("native result belongs to different binary, inputs, or scheduler")
        return previous
    with tempfile.TemporaryDirectory(dir=dest,prefix="worker-private-") as t:
        working=Path(t);case=working/"case";samples=[]
        for i,role in enumerate(ORDER):
            # Restore an independent input copy before every observation; copy time is outside the process boundary.
            for n in CAPTURE:
                cp=case/n;cp.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(bundle/"case"/n,cp)
            settings=CPU if role=="reference" else variant
            env={k:v for k,v in os.environ.items() if not k.startswith("PA2_")}
            env.update(PA2_DRT_GPU=str(settings["gpu"]),PA2_DRT_BUNDLE=str(settings["bundle"]),
                       PA2_DRT_TRUST_RATIO=str(settings["trust"]),PA2_DRT_STRICT=str(settings["strict"]),OMP_NUM_THREADS="2")
            path=working/str(i)
            proc=subprocess.Popen([sys.executable,str(files["runner"]),"--worker",str(case/CASE_NAME),
                                "--openroad",str(files["native_wrapper"]),"--out",str(path)],env=env,
                                cwd=working,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
            try:
                proc.wait(timeout=35)
            except subprocess.TimeoutExpired:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                proc.wait(timeout=3)
                raise TimeoutError("native worker exceeded its per-process limit") from None
            if proc.returncode:raise RuntimeError("native worker process failed; no performance claim")
            summaries=list(path.glob("replay-*/summary.json"))
            if len(summaries)!=1:raise ValueError("missing unique worker result")
            samples.append(dict(role=role,**worker_sample(summaries[0],settings)))
        if capture!={k:sha((bundle/"case"/k).read_bytes()) for k in CAPTURE}:raise ValueError("release capture changed")
        observed=summarize_native(variant,samples,capture,implementation)
        write(result,observed);return observed


def archive_checks():
    from ..schemas import ROOT
    base=ROOT.parent/"pa2_gpu_drt"/"results"
    results={}
    for ident,path,settings in (("cpuA","packed_worker/cpuA",CPU),("cpuB","packed_worker/cpuB",CPU),
                               ("packedA","packed_worker/packedA",NATIVE_VARIANTS[0]),
                               ("packedB","packed_worker/packedB",NATIVE_VARIANTS[0]),
                               ("release_native_smoke","build/package_native",NATIVE_VARIANTS[0])):
        old=worker_sample(next((base/path).glob("replay-*/summary.json")),settings)
        if old["marker_sha256"]!=MARKER_HASHES[settings["id"]]:raise ValueError("archived geometry differs")
        results[ident]={k:v for k,v in old.items() if k!="marker_multiset"}
    return {"origin":"historical packed-worker comparison with the reference executable and plugin; release_native_smoke is a separate archived standalone executable test",
            "current_trial_count":0,"rows":results}


def native_summary(status,variants=(),reason=None):
    return {"status":status,"scope":"one original iteration-0 148-guide-net worker, DRT geometry and two-thread process time",
            "reason":reason,"node_label":"h20-node-0","planned":NATIVE_VARIANTS,"variants":list(variants),
            "fresh_pairs":2*len(variants),"full_chip_measured":False,"snapshot_patch_in_worker":False,
            "adoption":"accepted/proposed; CPU searches and rejections are counts, not measured time. A GPU trial with zero accepts is an observable negative if GPU execution is verified.",
            "timing":"Process includes worker. graph_us, device_init_us, refresh_us, solve_us, verify_us, batch_cpu_us are instrumentation counters with nesting and possible overlap, not an additive process breakdown. CPU fallback time and rejected-path timing unavailable.",
            "geometry_gate":"recompute sorted multiset (rule, sorted sources, bbox/layer), compare candidate repeats and each CPU reference. Candidate results permit a speedup claim only with exact paired CPU geometry, stable CPU marker fingerprint and >2% improvement in both pairs. Different valid marker multisets remain a tradeoff.",
            "historical_evidence":"archived-native.json","driver":"v2/adapters/pa2_native.py --remote; each candidate has its own four-process ABBA block against CPU"}


def merge(out):
    hold=read(out/"holdout.json");native=read(out/"native.json")
    data={"study":STUDY,"task":"pa2-contest","search_tiles":14,"holdout_tiles":14,
          "search_requests":read(out/"search.json")["rows"][0]["n_requests"],"holdout_requests":hold["rows"][0]["n_requests"],
          "promotions":hold["strategies"],"eligible_candidates":9,"observed_holdout_nonbaseline":len(hold["rows"])-1,
          "native_worker_status":native["status"],"native_fresh_pairs":native["fresh_pairs"],
          "evidence":{s:s+".json" for s in ("protocol","screen","search","promotion","holdout","native","archived-native")}}
    write(out/"summary.json",data)
    return data


def remote(out,gpu):
    import shlex
    from .. import remote_h20 as bridge
    q=shlex.quote
    # Private transport endpoints are loaded only by remote_h20; public JSON contains no remote paths.
    work=bridge.WORK+"/pa2-native-exp6"
    cmdroot=q(work)
    pkg='"$HOME"/pa2_gpu_drt/build-src/release-smoke/pa2-drt-h20'
    prog=Path(__file__).resolve()
    previous=read(out/"native.json") if (out/"native.json").exists() else {}
    if previous.get("status")=="measured":return merge(out)
    measured=previous.get("variants",[])
    try:
        info=bridge.status()
        if not info["available"]:raise RuntimeError(info.get("reason","remote unavailable"))
        if not any(str(g["index"])==str(gpu) and "H20" in g["name"] for g in info["gpus"]):
            raise RuntimeError("requested H20 device not present")
        with bridge.lease(gpu,"pa2-native-exp6"):
            bridge.run("mkdir -p "+cmdroot+" && test -x "+pkg+"/bin/openroad-native",timeout=20)
            bridge.push(prog,work+"/driver.py",timeout=25)
            for conf in NATIVE_VARIANTS:
                ident=conf["id"]
                if any(r["id"]==ident for r in measured):continue
                cmd=("cd "+cmdroot+" && CUDA_VISIBLE_DEVICES="+q(str(gpu))+" python3 driver.py --server-worker "+
                     q(ident)+" --bundle "+pkg+" --out "+q("private/"+ident))
                bridge.run(cmd,timeout=178)
                dest=out/"native-samples"/(ident+".json");dest.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.TemporaryDirectory() as t:
                    downloaded=Path(t)/"observed.json"
                    bridge.pull(work+"/private/"+ident+"/public.json",downloaded,timeout=30)
                    d=read(downloaded)
                if d.get("config")!=conf or len(d.get("samples",[]))!=4:raise ValueError("native observation schema mismatch")
                write(dest,d)
                measured.append({k:v for k,v in d.items() if k!="samples"}|{"evidence":str(dest.relative_to(out))})
                write(out/"native.json",native_summary("in_progress",measured))
    except Exception as exc:
        msg=str(exc).lower()
        reason=("noninteractive_ssh_authentication_denied" if "permission denied" in msg or "authentication" in msg
                else "transport_or_native_validation_failure")
        write(out/"native.json",native_summary("partial" if measured else "blocked",measured,reason))
        return merge(out)
    write(out/"native.json",native_summary("measured",measured))
    return merge(out)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server-worker",choices=[v["id"] for v in NATIVE_VARIANTS])
    ap.add_argument("--bundle",type=Path);ap.add_argument("--out",type=Path)
    ap.add_argument("--remote",action="store_true");ap.add_argument("--gpu",default="0")
    ap.add_argument("--hot-source",choices=("deploy","run","memory-check"),help="compile isolated source changes for the native CUDA plugin and evaluate restored workers")
    ap.add_argument("--authentication-denied",action="store_true",help="record a separately observed SSH BatchMode authentication denial")
    args=ap.parse_args()
    if args.hot_source:
        if not __package__:ap.error("use python3 -m autoopt.v2.adapters.pa2_native --hot-source deploy|run")
        if args.hot_source=="memory-check":
            from . import pa2_memory_check
            result=pa2_memory_check.execute("run",int(args.gpu))
        else:
            from . import pa2_hot
            result=pa2_hot.local(args.hot_source,int(args.gpu))
        print(json.dumps(result,indent=2))
        return
    if args.server_worker:
        if not args.bundle or not args.out:ap.error("--bundle and --out are required")
        server_worker(args.bundle,args.out,args.server_worker)
        return
    from ..schemas import RUNS
    out=RUNS/STUDY/"pa2"
    local(out);write(out/"archived-native.json",archive_checks())
    if args.remote:result=remote(out,args.gpu)
    else:
        if not (out/"native.json").exists():
            state="blocked" if args.authentication_denied else "not_run"
            write(out/"native.json",native_summary(state,reason="noninteractive_ssh_authentication_denied" if args.authentication_denied else None))
        result=merge(out)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
