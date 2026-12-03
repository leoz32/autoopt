"""Compile isolated native DRT plugin interventions, then promote by blinded worker observations."""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile

if __package__:
    from . import pa2_native as native
else:
    import pa2_native as native

CANDIDATES={
    "packed-ref":(0,256,False,2.0),"admit-8":(8,256,False,2.0),"admit-16":(16,256,False,2.0),
    "wave-128":(0,128,False,2.0),"sparse-return":(0,256,True,2.0),"admit-wave":(8,128,False,1.25),
}
SOURCES=("maze.cu","maze.h","maze_update.h","maze_potential.inc","packed_tiles.h","packed_tiles.inc")
CHECKPOINT_SHA="dc0e15ad7ebcd467c8ec470e2b213be218b28e011c469c8b132352b1ac0a12cd"
REFERENCE_SHA="6d379d38e2c8babd254bdc02d0f236b3ab25dc3b2ace277b58ab270463c4b9e0"
PROTOCOL={"candidates":CANDIDATES,"hot_file":"packed_tiles.inc","build":"nvcc -O3 -std=c++17 -arch=sm_90 -Xcompiler=-fPIC -shared maze.cu",
    "frozen":"release-v3 OpenROAD, graph, coordinates, worker checks, CPU fallback and TCL entry",
    "preparation":"common CUDA events around packed search kernel with per-call admitted/skipped counters, serialized only at existing return sync",
    "gating_scope":"host library excludes small packed query batches before launch. Bundle creation and singleton path remain in process time.",
    "search":"one identical restored worker per candidate (including packed-ref); one fresh CPU reference; deterministic one L2 seat for each strategy",
    "higher_fidelity":"restore worker for every CPU/candidate/candidate/CPU run, shared physical ABBA for identical promoted IDs; no full chip",
    "greedy":"minimize packed search cudaEvent milliseconds per admitted query; require at least one timed device query",
    "halving":"keep fastest ceiling(n/2) from pure ranking, then minimize measured process ms",
    "autoopt":"rank all by observed expected net savings: alpha*(T_cpu-T_worker)+ alpha*(T_worker-T_candidate)-rho; normalized compute estimates and reject proxy are diagnostic",
    "autoopt_equation":"alpha * (cpu.process_ms - candidate.process_ms) - (1-alpha) * ((refresh_us + solve_us) / 1000) - verify_us/1000",
    "rejection_scope":"rho is an aggregate modeled overhead, not per-request measured rejected latency; observed real-time rejects are separate counters",
    "quality":"measured CPU geometry multiset must equal archived CPU and be stable in both A arms; both B arms exact CPU; both process ratios >1.02 to confirm gain",
    "worker_timeout_s":120,"checkpoint":"5_grt.odb provenance plus its official serialized single-worker local design; replay uses case/design.odb"}


def replace(text,anchor,after):
    if text.count(anchor)!=1:raise ValueError("native source differs from locked edit anchor")
    return text.replace(anchor,after)


def changes(original,variant):
    gate,threads,short,_=CANDIDATES[variant]
    source=replace(original,"  for (int t = 0; t < nt; ++t) {\n    GpuMaze* g = b->tiles[t];",
        f'''  if (n <= {gate}) {{
    std::fill(status, status+n, GPU_MAZE_UNREACHABLE);
    std::fill(lengths, lengths+n, 0);
    std::fprintf(stderr,"AUTOOPT_PACK skipped=%d admitted=0 search_ms=0\\n",n);
    return 0;
  }}
  for (int t = 0; t < nt; ++t) {{
    GpuMaze* g = b->tiles[t];''')
    source=replace(source,"  auto st = b->stream;",'''  auto st = b->stream;
  cudaEvent_t begin, end;
  CHECK_CUDA(cudaEventCreate(&begin));
  CHECK_CUDA(cudaEventCreate(&end));''')
    source=replace(source,"    search_tiles<<<n, threads, 0, st>>>(b->device_tiles, b->jobs);",
        f'''    CHECK_CUDA(cudaEventRecord(begin,st));
    search_tiles<<<n, {threads}, 0, st>>>(b->device_tiles, b->jobs);
    CHECK_CUDA(cudaEventRecord(end,st));''')
    source=replace(source,"  if (e || end)\n    return int(e ? e : end);",'''  if (e || synced) {
    cudaEventDestroy(begin); cudaEventDestroy(end);
    return int(e ? e : synced);
  }
  float ms=0; CHECK_CUDA(cudaEventElapsedTime(&ms,begin,end));
  CHECK_CUDA(cudaEventDestroy(begin)); CHECK_CUDA(cudaEventDestroy(end));
  std::fprintf(stderr,"AUTOOPT_PACK skipped=0 admitted=%d search_ms=%.8f\\n",n,double(ms));''')
    source=replace(source,"  auto end = cudaStreamSynchronize(st);","  auto synced = cudaStreamSynchronize(st);")
    if short:
        source=replace(source,"  std::memcpy(arcs, b->host_output + size_t(n) * 2, bytes * b->stride);",
        '''  for (int q=0; q<n; ++q) {
    if (status[q]!=GPU_MAZE_ROUTED || lengths[q]<=0 || lengths[q]>b->stride) continue;
    const size_t offset=size_t(q)*b->stride;
    std::memcpy(arcs+offset,b->host_output+size_t(n)*2+offset,size_t(lengths[q])*sizeof(int));
  }''')
    return source


def stage(work,ident):
    src=work/"source";release=work/"pa2-drt-h20";variant=work/"variants"/ident
    code=changes((src/"packed_tiles.inc").read_text(),ident)
    key=native.obj_hash({n:native.sha((src/n).read_bytes()) for n in SOURCES}|{"patch":native.sha(code.encode()),"id":ident})
    if (variant/"built.json").is_file():
        prior=native.read(variant/"built.json")
        if prior["source_digest"]!=key or native.sha((variant/"bundle/lib/libpa2maze.so").read_bytes())!=prior["library_sha256"]:raise ValueError("compiled candidate identity drift")
        return prior
    variant.mkdir(parents=True,exist_ok=True);kit=variant/"source";kit.mkdir(exist_ok=True)
    for f in SOURCES:shutil.copyfile(src/f,kit/f)
    (kit/"packed_tiles.inc").write_text(code)
    bundle=variant/"bundle"
    if not bundle.exists():shutil.copytree(release,bundle,copy_function=os.link)
    binfile=bundle/"lib/libpa2maze.so"
    nvcc=shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    flags=["-O3","-std=c++17","-arch=sm_90","-Xcompiler=-fPIC","-shared","maze.cu","-o",str(binfile.with_suffix(".new"))]
    subprocess.run([nvcc,*flags],cwd=kit,check=True,timeout=120,capture_output=True)
    os.replace(binfile.with_suffix(".new"),binfile)
    env={**os.environ,"LD_LIBRARY_PATH":str(bundle/"lib")+":/usr/local/cuda/lib64:"+os.environ.get("LD_LIBRARY_PATH","")}
    binding=subprocess.run(["ldd",bundle/"bin/openroad"],capture_output=True,text=True,env=env,check=True).stdout
    if str(binfile) not in binding or "not found" in binding:raise ValueError("native OpenROAD does not resolve the candidate library and dependencies")
    obs={"id":ident,"source_digest":key,"library_sha256":native.sha(binfile.read_bytes()),"frozen_openroad_sha256":native.sha((bundle/"bin/openroad").read_bytes()),
         "runtime_library_binding_verified":True,"compiled":True}
    native.write(variant/"built.json",obs);return obs


def sample(work,ident,is_cpu,label):
    out=work/"samples"/label
    out.mkdir(parents=True,exist_ok=True)
    done=out/"sample.json"
    compiled=stage(work,ident)
    if done.is_file():
        prior=native.read(done)
        if (prior["library_sha256"],prior["cpu"])!=(compiled["library_sha256"],is_cpu):raise ValueError("trial identity drift")
        return prior
    bundle=work/"variants"/ident/"bundle"
    inhash={n:native.sha((bundle/"case"/n).read_bytes()) for n in native.CAPTURE}
    with tempfile.TemporaryDirectory(prefix="restore-",dir=out) as tmp:
        restored=Path(tmp)/"case";shutil.copytree(bundle/"case",restored)
        settings={**native.CPU,"id":ident,"gpu":int(not is_cpu),"bundle":int(not is_cpu),"trust":CANDIDATES[ident][3]}
        env={k:v for k,v in os.environ.items() if not k.startswith("PA2_")}
        env.update(PA2_DRT_GPU=str(settings["gpu"]),PA2_DRT_BUNDLE=str(settings["bundle"]),PA2_DRT_TRUST_RATIO=str(settings["trust"]),PA2_DRT_STRICT="0",OMP_NUM_THREADS="2")
        argv=[sys.executable,bundle/"bin/replay_worker.py","--worker",restored/native.CASE_NAME,"--openroad",bundle/"bin/openroad-native","--out",Path(tmp)/"results"]
        p=subprocess.Popen(argv,env=env,cwd=tmp,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        try:p.wait(120)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait();raise
        if p.returncode:raise ValueError("single native worker failed")
        summaries=list((Path(tmp)/"results").glob("*/summary.json"))
        if len(summaries)!=1:raise ValueError("worker result missing")
        record=native.worker_sample(summaries[0],settings)
        log=(summaries[0].parent/"replay.log").read_text()
        calls=[(int(a),int(b),float(ms)) for a,b,ms in re.findall(r"AUTOOPT_PACK skipped=(\d+) admitted=(\d+) search_ms=([\d.]+)",log)]
        if not is_cpu and not calls:raise ValueError("no evidence the candidate shared library executed in the native worker")
        record.update(compiled,case_sha256=inhash,cpu=is_cpu,packed_skipped=sum(c[0] for c in calls),packed_admitted=sum(c[1] for c in calls),
                      packed_cuda_search_ms=sum(c[2] for c in calls),role="reference" if is_cpu else "candidate")
    native.write(done,record);return record


def rank(cpu,rows):
    import math
    value={}
    for k,r in rows.items():
        if k=="packed-ref":continue
        alpha=r["adoption_fraction"] or 0;ep=r["epoch"]
        rho=(1-alpha)*(ep["refresh_us"]+ep["solve_us"])/1000+ep["verify_us"]/1000
        value[k]={"pure":r["packed_cuda_search_ms"]/r["packed_admitted"] if r["packed_admitted"] else None,
                  "process_ms":r["process_ms"],"alpha":alpha,"modeled_rho_ms":rho,"adjusted_ms":alpha*(cpu["process_ms"]-r["process_ms"])-rho}
    pure=sorted(value,key=lambda k:(value[k]["pure"] is None,value[k]["pure"] or 0,k))
    scored=[k for k in pure if value[k]["pure"] is not None]
    if not scored:raise ValueError("no admissible packed GPU search observations")
    return {"greedy":scored[0],"halving":min(pure[:math.ceil(len(pure)/2)],key=lambda k:value[k]["process_ms"]),
            "autoopt":max(value,key=lambda k:value[k]["adjusted_ms"])},value


def discount_diagnostic(cpu, ranking):
    # The fixed-budget experiment always seats a candidate. Also expose the
    # zero-clipped alternative when declining a physical verification is allowed.
    unit=cpu["process_ms"]
    return {"scope":"post-selection arithmetic on frozen search records; no change to the promoted IDs",
            "denominator":"screen CPU wall ms; equal validation seats; shared fixed cost cannot change signs",
            "covered_fraction":1,"rho_prep":"incorporated in the measured process window",
            "candidate_terms":{ident:{"local_speedup_whole_window":unit/r["process_ms"],"adoption_fraction":r["alpha"],
                "rho_modeled":r["modeled_rho_ms"]/unit,"signed_normalized_value":r["adjusted_ms"]/unit,
                "zero_clipped_gain":max(0,r["adjusted_ms"]/unit)} for ident,r in ranking.items()},
            "would_stop_without_forced_seat":all(r["adjusted_ms"]<=0 for r in ranking.values())}


def checkpoint_receipt(course, observed):
    pinned=native.read(Path(__file__).resolve().parents[2]/"h20_server_pack/pa2-worker-capture.json")
    if pinned["stage5_sha256"]!=CHECKPOINT_SHA:raise ValueError("worker parent checkpoint ID drift")
    expected=pinned["worker_sha256"]
    source=course/"pa2_gpu_drt/results/worker/capture.json"
    if source.is_file():
        capture=native.read(source)
        source_hashes={n:v["sha256"] for n,v in capture["source_files"].items()}
        source_hashes.update({native.CASE_NAME+"/"+n:v["sha256"] for n,v in capture["worker_files"].items()})
        if source_hashes!=expected:raise ValueError("course capture manifest differs from the locked published receipt")
    if expected!=observed:raise ValueError("restored native worker differs from archived capture")
    return {"stage5_sha256":CHECKPOINT_SHA,"identity":"verified non-FENCE stage-five parent recorded at capture",
            "restored_snapshot_sha256":observed,"matching_capture_hashes":{n:True for n in expected},
            "full_stage_rerun":False,"case_is_serialized_worker":True}


def local(action,gpu):
    from .. import remote_h20 as bridge
    from ..schemas import folder
    from ...paths import course_root
    course=course_root()
    study=folder(os.environ.get("AUTOOPT_H20_STUDY") or "paper-exp7-h20-live")
    root=study/"PA2";work=bridge.WORK+"/pa2_drt_sandbox/"+("exp7" if study.name=="paper-exp7-h20-live" else study.name)
    q=shlex.quote;native.frozen(root/"protocol.json",json.loads(json.dumps(PROTOCOL)))
    if action=="deploy":
        bridge.run("mkdir -p "+q(work+"/source"),20)
        ckpt=Path(os.environ.get("AUTOOPT_PA2_CHECKPOINT") or Path.home()/"NutShellGPUbackend_official/baseline_student/work/5_grt.odb")
        if not ckpt.is_file() or native.sha(ckpt.read_bytes())!=CHECKPOINT_SHA:
            raise ValueError("set AUTOOPT_PA2_CHECKPOINT to the working study's pinned stage-five checkpoint")
        bundle=Path(os.environ.get("AUTOOPT_PA2_NATIVE_BUNDLE") or course/"pa2_gpu_drt/results/build/pa2-drt-h20-v3.tar.gz")
        packaged=Path(__file__).resolve().parents[3]/"fixtures/pa2_drt/native"
        maze=Path(os.environ.get("AUTOOPT_PA2_MAZE_SOURCE") or (packaged if packaged.is_dir() else course/"pa2_gpu_drt/cuda/maze"))
        if not bundle.is_file() or not all((maze/n).is_file() for n in SOURCES):
            raise ValueError("set AUTOOPT_PA2_NATIVE_BUNDLE to the locked v3 tar.gz and AUTOOPT_PA2_MAZE_SOURCE to its CUDA source directory")
        files={"release.tar.gz":bundle,
               "5_grt.odb":ckpt,
               "driver.py":Path(__file__),"pa2_native.py":Path(native.__file__)}
        for f in SOURCES:files["source/"+f]=maze/f
        receipts={}
        for name,src in files.items():
            sha=native.sha(src.read_bytes());target=work+"/"+name
            if name=="release.tar.gz" and sha!=REFERENCE_SHA:raise ValueError("published worker archive content mismatch")
            if bridge.run("if test -f "+q(target)+"; then sha256sum "+q(target)+" | cut -d' ' -f1; fi",20).strip()!=sha:bridge.push(src,target,250)
            if bridge.run("sha256sum "+q(target),20).split()[0]!=sha:raise ValueError("transfer checksum mismatch")
            receipts[name]={"bytes":src.stat().st_size,"sha256":sha}
        bridge.run("cd "+q(work)+" && if ! test -f pa2-drt-h20/SHA256SUMS; then tar xzf release.tar.gz; fi && cd pa2-drt-h20 && sha256sum -c SHA256SUMS >/dev/null",90)
        native.write(root/"deployment.json",receipts)
        native.write(root/"build-inventory.json",{"native_openroad":"bin/openroad from the locked v3 release","compiled_units":list(SOURCES),"edited_unit":"packed_tiles.inc","captured_worker":native.CASE_NAME})
        for key in CANDIDATES:
            text=(maze/"packed_tiles.inc").read_text()
            diff="\n".join(difflib.unified_diff(text.splitlines(),changes(text,key).splitlines(),fromfile="packed_tiles.inc",tofile="packed_tiles.inc",lineterm=""))
            native.write(root/"patches"/(key+".json"),{"id":key,"unified_diff":diff,"parameters":CANDIDATES[key]})
        return {"verified_release":True,"assets":len(receipts)}
    def run(ident,cpu,tag):
        cached=root/"samples"/(tag+".json")
        if cached.exists():return native.read(cached)
        cm="cd "+q(work)+" && CUDA_VISIBLE_DEVICES="+str(gpu)+" python3 driver.py server --id "+q(ident)+" --label "+q(tag)+(" --cpu" if cpu else "")
        record=json.loads(bridge.run(cm,timeout=256))
        native.write(cached,record);return record
    with bridge.lease(gpu,"exp7-native-pa2",ttl=10800):
        cpu=run("packed-ref",True,"search-cpu")
        native.write(root/"checkpoint.json",checkpoint_receipt(course,cpu["case_sha256"]))
        rows={k:run(k,False,"search-"+k) for k in CANDIDATES}
        promotions,ranking=rank(cpu,rows)
        native.frozen(root/"promotion.json",{"choices":promotions,"ranking":ranking})
        native.write(root/"discount-diagnostic.json",discount_diagnostic(cpu,ranking))
        confirmations={}
        for ident in sorted(set(promotions.values())):
            observations=[run(ident,role=="A","sealed-"+ident+"-"+str(i)) for i,role in enumerate("ABBA")]
            settings={**native.CPU,"id":ident,"gpu":1,"bundle":1,"trust":CANDIDATES[ident][3]}
            obs=native.summarize_native(settings,observations,observations[0]["case_sha256"],observations[0]["library_sha256"])
            confirmations[ident]={k:v for k,v in obs.items() if k!="samples"}
        result={"measured":True,"scope":"native worker; 120 seconds per process","policy_promotions":promotions,
                "ranking":ranking,"paired_validation":confirmations,"unique_ABBA_blocks":len(confirmations)}
        native.write(root/"summary.json",result);return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["deploy","run","server"]);p.add_argument("--id",choices=CANDIDATES)
    p.add_argument("--gpu",type=int,default=0);p.add_argument("--label");p.add_argument("--cpu",action="store_true");a=p.parse_args()
    if a.action=="server":print(json.dumps(sample(Path.cwd(),a.id,a.cpu,a.label)))
    else:print(json.dumps(local(a.action,a.gpu))[:500])
