"""Execute one bounded H1 or H2 arm inside the isolated CUDA work directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import math
import os

import run as pack

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def cmd(argv,limit=145):
    p=subprocess.run(list(map(str,argv)),capture_output=True,text=True,timeout=limit)
    if p.returncode:
        # Show compiler errors for model repair without journaling command/environment details.
        msg=p.stderr[-1600:].replace(str(ROOT),"isolated-workspace").replace(str(Path.home()),"isolated-home")
        raise ValueError(msg or f"process exit {p.returncode}")
    return p.stdout


def check_h1_score(dst,warm,reps,fast):
    data=json.loads((dst/"summary.json").read_text())
    cfg=data["config"]
    import csv
    with (dst/"times.csv").open() as f:values=[float(r["ms"]) for r in csv.DictReader(f)]
    score=statistics.mean(sorted(values)[:fast])
    correct=(len(values)==reps and cfg["valid"]=="yes" and cfg["accuracy"]=="9805/10000" and
             int(cfg["requests_with_wrong_predictions"])==0 and pack.sha(dst/"predictions.u8")==pack.PREDICTIONS and
             all(cfg[k+"_sha256"]==v for k,v in pack.LOCKED.items()))
    if (not correct or [int(cfg[k]) for k in ("warmup_requests","timed_requests","fastest_k")]!=[warm,reps,fast] or
        not all(math.isfinite(t) and t>0 for t in values) or
        not math.isclose(data["stats"]["score_ms_per_10k_fastest_mean"],score,rel_tol=0,abs_tol=0.00000051)):
        raise ValueError("official full-request correctness or accounting failed")
    return {"metric":score,"unit":"ms/10k-images","correct":True,"warmup":warm,"repeats":reps,"fastest":fast,
            "accuracy":.9805,"timings_ms":values,"prediction_sha":pack.PREDICTIONS}


H1_V6 = {"L0":(1,2,1), "L1":(20,500,100), "L2":(20,500,100), "L3":(100,10000,1000)}
H2_V6 = {"L0":(33,65,7), "L1":(2048,1025,13), "L2":(4096,1537,29), "L3":(8192,2049,71)}


def bound_device(visible):
    import ctypes as ct
    library=ct.CDLL("libcuda.so.1")
    def checked(rc):
        if rc!=0: raise RuntimeError(f"CUDA device identification failed ({rc})")
    checked(library.cuInit(0))
    count=ct.c_int();checked(library.cuDeviceGetCount(ct.byref(count)))
    if count.value!=1:raise ValueError("one leased CUDA ordinal is required")
    dev=ct.c_int();checked(library.cuDeviceGet(ct.byref(dev),0))
    name=ct.create_string_buffer(128);checked(library.cuDeviceGetName(name,128,dev))
    model=name.value.decode()
    if "H20" not in model:raise ValueError("leased device does not match H20")
    uuid=(ct.c_ubyte*16)();checked(library.cuDeviceGetUuid(ct.byref(uuid),dev))
    version=ct.c_int();checked(library.cuDriverGetVersion(ct.byref(version)))
    size=ct.c_size_t();checked(library.cuDeviceTotalMem_v2(ct.byref(size),dev))
    return {"model":model,"driver_version":version.value,"visible_mib":size.value//(1024*1024),
            "instance_sha256":hashlib.sha256(bytes(uuid)).hexdigest(),"leased_ordinal":visible}


def arm(workload,spec,level,trial):
    spec_hash=hashlib.sha256(json.dumps(spec,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    parent_files=([ROOT/"pa1/part1_cuda/src"/f for f in ("guide_bench.cu","e2e.cuh","fused.cuh","fused_h2.cuh","fused_h2_u8.cuh","sha256.h")] if workload=="H1" else [HERE/"host_pipeline.cu",HERE/"rmsnorm_candidate.cuh"])
    # nvidia-smi numeric IDs are physical IDs even when CUDA_VISIBLE_DEVICES remaps CUDA ordinal zero.
    visible=os.environ.get("CUDA_VISIBLE_DEVICES","")
    if not visible or "," in visible:raise ValueError("expected exactly one leased physical H20 device")
    device=bound_device(visible)
    v6=os.environ.get("AUTOOPT_HARDWARE_PROTOCOL")=="exp7"
    flags=["-O3","-arch=sm_90","-std=c++17"]+(["-lineinfo",'-DGUIDE_BUILD_INFO="nvcc -O3 -arch=sm_90 -std=c++17 -lineinfo"'] if workload=="H1" else [])
    digest=hashlib.sha256(json.dumps([spec,workload,v6,flags,pack.sha(Path(__file__)),{p.name:pack.sha(p) for p in parent_files},cmd(["nvcc","--version"])],sort_keys=True).encode()).hexdigest()
    report_path=trial/"result.json"
    if trial.exists():
        if report_path.is_file():
            existing=json.loads(report_path.read_text())
            if (existing.get("source_digest")==digest and existing.get("spec_sha256")==spec_hash and
                existing.get("workload")==workload and existing.get("level")==level and existing.get("device")==device and existing.get("correct") is True):
                return existing
        raise ValueError("existing trial has no matching completed observation; refusing to repeat the sealed score")
    trial.mkdir(parents=True)
    cache=ROOT/"objects"/digest
    cache.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (cache/"build.lock").open("a") as gate:
        fcntl.flock(gate,fcntl.LOCK_EX)
        source=HERE/("guide_bench.cu" if workload=="H1" else "rmsnorm_candidate.cuh")
        if workload=="H1":source=ROOT/"pa1/part1_cuda/src/guide_bench.cu"
        originals={source.name:source}
        if workload=="H1":
            for f in ("e2e.cuh","fused.cuh","fused_h2.cuh","fused_h2_u8.cuh","sha256.h"):
                originals[f]=source.parent/f
        texts={f:p.read_text() for f,p in originals.items()}
        for edit in spec.get("edits",[]):
            file=edit.get("path",source.name)
            if file not in texts or not edit["old"] or texts[file].count(edit["old"])!=1:
                raise ValueError("source anchor must occur exactly once in the named unit")
            texts[file]=texts[file].replace(edit["old"],edit["new"],1)
        binary=cache/"bench"
        if not binary.is_file():
            for f,code in texts.items():(cache/f).write_text(code)
            patched=cache/source.name
            if workload=="H1":
                argv=["nvcc",*flags,"-I",source.parent,patched,"-o",binary.with_suffix(".part")]
            else:
                shutil.copyfile(HERE/"host_pipeline.cu",cache/"host_pipeline.cu")
                argv=["nvcc",*flags,cache/"host_pipeline.cu","-o",binary.with_suffix(".part")]
            cmd(argv,90);binary.with_suffix(".part").replace(binary)
    knobs=spec["knobs"]
    if workload=="H2":
        rows,width,seed=(H2_V6 if v6 else {"L0":(33,65,7),"L1":(512,513,13),"L2":(2048,769,29),"L3":(3072,1025,71)})[level]
        raw=cmd([binary,rows,width,knobs["streams"],knobs["threads"],int(knobs["pinned"]),seed,3])
        samples=[json.loads(s) for s in raw.splitlines() if s]
        if len(samples)!=3 or not all(r["elements_checked"]==rows*width and "H20" in r["gpu"] and
            all(math.isfinite(r[k]) and r[k]>=0 for k in ("request_ms","sum_kernel_event_ms","max_abs_error"))
            and r["request_ms"]>0 for r in samples):raise ValueError("incomplete or invalid H2 request trace")
        report={"metric":statistics.median(r["request_ms"] for r in samples),"unit":"ms/request","samples":samples,
              "rows":rows,"width":width,"seed":seed,"correct":True,"kernel_event_ms":statistics.median(r["sum_kernel_event_ms"] for r in samples)}
    else:
        warm,reps,fast=(H1_V6 if v6 else {"L0":(1,2,1),"L1":(10,1000,100),"L2":(10,1000,100),"L3":(100,10000,1000)})[level]
        files=pack.input_paths(ROOT/"pa1");pack.check_files(files)
        dst=trial/"requests"
        cmd([binary,"--images",files["images"],"--labels",files["labels"],"--weights",files["weights"],
             "--variant","overlap","--sizes",knobs["chunks"],"--chunks",len(knobs["chunks"].split(",")),
             "--read","pread","--read-threads",knobs["read_threads"],"--hostbuf",knobs["hostbuf"],"--wake",knobs["wake"],
             "--warmup",warm,"--repeats",reps,"--fastest",fast,"--expect-gpu","H20","--expect-pred-sha",pack.PREDICTIONS,"--output",dst],170)
        report=check_h1_score(dst,warm,reps,fast)
    report.update(workload=workload,level=level,source_digest=digest,spec_sha256=spec_hash,binary_sha256=pack.sha(binary),device=device)
    temp=trial/"result.part";temp.write_text(json.dumps(report,allow_nan=False));os.replace(temp,report_path)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("workload",choices=["H1","H2"])
    parser.add_argument("spec",type=Path)
    parser.add_argument("level",choices=["L0","L1","L2","L3"])
    parser.add_argument("trial",type=Path)
    args=parser.parse_args()
    result=arm(args.workload,json.loads(args.spec.read_text()),args.level,args.trial)
    print(json.dumps(result))

