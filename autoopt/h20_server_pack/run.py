#!/usr/bin/env python3
"""Prepare or execute bounded H20 PA1 / PA2 paired runs on the current host."""
from __future__ import annotations
import argparse
import array
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import tempfile

if __package__:
    from . import canonical_c2
else:
    import canonical_c2

HERE=Path(__file__).resolve().parent
LOCKED={"images":"0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7",
        "labels":"ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2",
        "weights":"bdd03223eb1ce4739ba3c05461e8758f5873c246eb65713c6612c83054fbd999"}
PREDICTIONS="a79126620d62c08e2ecc99eb9d7c610820b502ee3204ff5cd1784901b901a717"

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")

def input_paths(pa1):
    data=pa1/"data/processed"
    return dict(images=data/"t10k-images-idx3-ubyte",labels=data/"t10k-labels-idx1-ubyte",
                weights=pa1/"models/artifacts/mnist_c2.f32")

def check_files(files):
    for key,path in files.items():
        if sha(path)!=LOCKED[key]:
            raise ValueError(f"{key}: input does not match the locked H20 experiment ({path})")

def run_cmd(args,log,env=None):
    with log.open("w") as f:
        subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,env=env,check=True)

def basic(args,out):
    files=input_paths(args.pa1)
    src=args.pa1/"part1_cuda/src/guide_bench.cu"
    files_src={"A":src,"B":args.candidate_guide or src}
    threads={"A":2,"B":args.candidate_read_threads}
    builds={}
    runs=[]
    for label in ("A","B"):
        srcfile=files_src[label]
        builds[label]=["nvcc","-O3","-std=c++17","-arch=sm_90","-lineinfo",'-DGUIDE_BUILD_INFO="nvcc -O3 -std=c++17 -arch=sm_90 -lineinfo"',
                       "-I",str(srcfile.parent),"-I",str(src.parent),str(srcfile),"-o",str(out/("guide-"+label))]
    for i,label in enumerate("ABBA" if args.pairs==2 else "AB"):
        dst=out/f"{i+1}-{label}"
        runs.append([str(out/("guide-"+label)),"--images",str(files["images"]),"--labels",str(files["labels"]),
                     "--weights",str(files["weights"]),"--variant","overlap","--sizes","1680,1680,1680,1680,1680,1600",
                     "--chunks","6","--read","pread","--read-threads",str(threads[label]),"--hostbuf","thp","--wake","spin",
                     "--warmup","100","--repeats","10000","--fastest","1000","--expect-gpu","H20",
                     "--expect-pred-sha",PREDICTIONS,"--output",str(dst)])
    result=dict(task="pa1",candidate_id=args.candidate_id,mode="execute" if args.execute else "dry-run",
                build=builds,runs=runs,weights_sha256=LOCKED["weights"],timing_scope="full request; fastest-1000 mean in ms")
    if not args.execute:
        return result
    check_files(files)
    run_cmd(["nvidia-smi","-q"],out/"gpu.log")
    result["source_sha256"]={name:sha(p) for name,p in files_src.items()}
    dump(out/"plan.json",result)
    for name,cmd in builds.items():
        run_cmd(cmd,out/f"build-{name}.log")
    by_arm={"A":[],"B":[]}
    for cmd in runs:
        dst=Path(cmd[-1]); label=dst.name[-1]
        run_cmd(cmd,out/f"{dst.name}.log")
        j=json.loads((dst/"summary.json").read_text())
        cfg=j["config"]
        if (cfg["valid"]!="yes" or cfg["weights_sha256"]!=LOCKED["weights"] or cfg["images_sha256"]!=LOCKED["images"]
                or cfg["labels_sha256"]!=LOCKED["labels"] or sha(dst/"predictions.u8")!=PREDICTIONS
                or cfg["accuracy"]!="9805/10000" or int(cfg["requests_with_wrong_predictions"])!=0):
            raise ValueError(f"invalid run {dst}")
        with (dst/"times.csv").open() as f:
            values=[float(r["ms"]) for r in csv.DictReader(f)]
        if len(values)!=10000 or [int(cfg[k]) for k in ("warmup_requests","timed_requests","fastest_k")]!=[100,10000,1000]:
            raise ValueError(f"nonstandard scoring protocol {dst}")
        score=statistics.mean(sorted(values)[:1000])
        if abs(score-j["stats"]["score_ms_per_10k_fastest_mean"])>0.00000051:
            raise ValueError(f"score inconsistent {dst}")
        by_arm[label].append(score)
    result["scores_ms"]=by_arm
    result["paired_speedups_A_over_B"]=[a/b for a,b in zip(by_arm["A"],by_arm["B"])]
    return result

def unified(args,out):
    files=input_paths(args.pa1)
    build=out/"build"; work=out/"model"; images=out/"test-images.f32"
    n=args.train_count
    train=[str(build/"train"),str(args.train_images),str(args.train_labels),str(n),"1","28","28","10",str(work)]
    infer=[str(build/"infer"),str(images),"10000","1","28","28","10"]
    source=out/canonical_c2.ID if args.canonical_c2 else args.unified_source
    expected=LOCKED["weights"] if args.canonical_c2 else args.expected_weights_sha
    if args.canonical_c2 and args.expected_weights_sha not in (None,expected):
        raise ValueError("the canonical candidate fixes the expected weights")
    configure=["cmake","-S",str(source),"-B",str(build),"-DCMAKE_CUDA_ARCHITECTURES=90","-DCMAKE_BUILD_TYPE=Release"]
    compile_cmd=["cmake","--build",str(build),"--target","train","infer","-j2"]
    result=dict(task="pa1-unified",mode="execute" if args.execute else "dry-run",
                configure=configure,compile=compile_cmd,train=train,infer=infer,
                expected_weight_sha256=expected,scope="separate train/infer contract; no guide timing comparison")
    if args.canonical_c2:
        result["candidate_id"]=canonical_c2.ID
        guide_headers=args.pa1/"part1_cuda/src"
        verifier=out/"canonical-logits"
        result["logit_build"]=["nvcc","-std=c++17","-O3","-arch=sm_90","-I",str(guide_headers),
                               str(HERE/"canonical_logits.cu"),"-o",str(verifier)]
        result["logit_validation"]=[str(verifier),str(files["images"]),str(images),str(work/"model.f32")]
    if not args.execute:
        return result
    if args.canonical_c2:
        result["materialized"]=canonical_c2.create(args.unified_source,args.pa1,source)
    check_files({k:files[k] for k in ("images","labels")})
    if n<=0 or args.train_images.stat().st_size!=n*784*4 or args.train_labels.stat().st_size!=n*4:
        raise ValueError("training input sizes do not match NCHW float32 / labels int32")
    with files["images"].open("rb") as src, images.open("wb") as dst:
        if struct.unpack(">4I",src.read(16))!=(2051,10000,28,28):
            raise ValueError("wrong IDX dimensions")
        lut=[i/255.0 for i in range(256)]
        for block in iter(lambda:src.read(784*256),b""):
            data=array.array("f",(lut[b] for b in block))
            if sys.byteorder!="little":
                data.byteswap()
            data.tofile(dst)
    dump(out/"plan.json",result)
    run_cmd(configure,out/"configure.log")
    run_cmd(compile_cmd,out/"build.log")
    run_cmd(train,out/"train.log")
    actual=sha(work/"model.f32")
    if expected and actual!=expected:
        raise ValueError(f"unified train produced unexpected model {actual}")
    with (out/"predictions.txt").open("w") as output,(out/"infer.log").open("w") as log:
        subprocess.run(infer,env={**os.environ,"COURSE_MODEL_DIR":str(work)},stdout=output,stderr=log,check=True)
    predictions=[int(v) for v in (out/"predictions.txt").read_text().split()]
    if len(predictions)!=10000 or any(not 0<=v<10 for v in predictions):
        raise ValueError("infer stdout must contain 10000 ordered class numbers")
    labels=files["labels"].read_bytes()[8:]
    correct=sum(x==y for x,y in zip(predictions,labels))
    result.update(correct_images=correct,accuracy=correct/10000,gate=correct>=9600,
                  weights_sha256=actual,same_weights_as_guide=actual==LOCKED["weights"])
    if args.canonical_c2:
        result["prediction_sha256"]=hashlib.sha256(bytes(predictions)).hexdigest()
        run_cmd(result["logit_build"],out/"logit-build.log")
        log=out/"logit-check.log"
        with log.open("w") as output:
            check=subprocess.run(result["logit_validation"],stdout=output,stderr=subprocess.PIPE,text=True)
        (out/"logit-check.stderr").write_text(check.stderr)
        result["logit_check"]=json.loads(log.read_text()) if log.read_text().strip() else {"returncode":check.returncode}
        result["gate"]=result["gate"] and result["prediction_sha256"]==PREDICTIONS and check.returncode==0
    return result

def route(args,out):
    helper=HERE/"run06.py"; qor=HERE/"compare_qor.py"
    phases={"06":["06"],"full":["full"],"all":["06","full"]}[args.level]
    pairs={}
    for phase in phases:
        commands=[]
        for mode in ("cpu","gpu"):
            dest=out/phase/mode
            cmd=[sys.executable,str(helper),"--repo",str(args.repo),"--odb",str(args.odb),"--openroad",str(args.openroad),
                 "--mode",mode,"--out",str(dest),"--gpu-variant",args.gpu_variant,
                 "--trust-ratio",str(args.trust_ratio)]
            if args.plugin:
                cmd+=["--plugin",str(args.plugin)]
            if phase=="full":
                cmd.append("--full")
            commands.append(cmd)
        pairs[phase]=commands
    result=dict(task="pa2",candidate_id=args.candidate_id,mode="execute" if args.execute else "dry-run",
                stage_pairs=pairs,requested_gpu_variant=args.gpu_variant,trust_ratio=args.trust_ratio,scope="same OpenROAD build, CPU and GPU flags; stage06/full reported independently",
                guard="require CPU path isolation, GPU adoption without API errors, matching bundle execution, routed ODB/DEF, final DRV; full QoR checks foundry DRC, LVS, WNS/TNS, cells, area")
    if not args.execute:
        return result
    run_cmd(["nvidia-smi","-q"],out/"gpu.log")
    if "full" in phases:
        cfg=(args.repo/"flow/env.config").read_text()
        if f"FLOW_DIR={args.repo}/flow" not in cfg.splitlines():
            raise ValueError("full flow needs the staged repo at the FLOW_DIR declared by its env.config (normally /work)")
        if "BASELINE_DIR_EXT" not in (args.repo/"flow/collect_metrics.sh").read_text():
            raise ValueError("full flow needs the course's BASELINE_DIR_EXT collect_metrics fix in its isolated checkout")
    result["provenance"]={"openroad":sha(args.openroad),"stage06":sha(args.repo/"flow/06_detail_route.tcl"),
                          "flow_config":sha(args.repo/"flow/env.config"),"frozen_constraints":sha(args.repo/"flow/constraints.sdc"),
                          "plugin":sha(args.plugin) if args.plugin else None}
    native=args.openroad.parent/"openroad"
    if args.openroad.name=="openroad-native" and native.is_file():
        result["provenance"]["openroad_native_binary"]=sha(native)
    # The packaged OpenROAD launcher loads the actual CUDA implementation from lib/.
    # Preserve this code's identity alongside the wrapper and native ELF.
    packaged_maze=args.openroad.parent.parent/"lib/libpa2maze.so"
    if packaged_maze.is_file():
        result["provenance"]["libpa2maze"]=sha(packaged_maze)
    if "06" in phases:
        result["provenance"]["input_odb"]=sha(args.odb)
    dump(out/"plan.json",result)
    observations={}
    for phase,commands in pairs.items():
        obs={}
        for mode,cmd in zip(("cpu","gpu"),commands):
            run_cmd(cmd,out/f"{phase}-{mode}.log")
            roots=list((out/phase/mode).glob(f"{mode}-*/result.json"))
            if len(roots)!=1:
                raise ValueError(f"expected one fresh {phase}/{mode} result")
            row=json.loads(roots[0].read_text())
            if not row["route_outputs_present_and_zero_drv"] or not row["mechanism_valid"]:
                raise ValueError(f"route failed for {mode}/{phase}")
            snap=roots[0].parent/"work/5_grt.odb"
            obs[mode]={"stage_input_sha256":sha(snap),"directory":str(roots[0].parent),"wall_s":row["wall_s"],"final_drv":row["final_drv"],"counters":row["counters"],
                       "bundles":row["bundles"],"runtime_flags":row["runtime_flags"]}
        if obs["cpu"]["stage_input_sha256"]!=obs["gpu"]["stage_input_sha256"]:
            raise ValueError("CPU and GPU stage06 inputs differ; timing comparison withheld")
        if phase=="06" and obs["cpu"]["stage_input_sha256"]!=result["provenance"]["input_odb"]:
            raise ValueError("stage input differs from the planned checkpoint")
        obs["speedup_cpu_over_gpu"]=obs["cpu"]["wall_s"]/obs["gpu"]["wall_s"]
        if phase=="full":
            a=Path(obs["cpu"]["directory"]); b=Path(obs["gpu"]["directory"])
            for run in (a,b):
                gds=run/"gds/NutShellGPUbackend_annotated.gds"
                if not gds.is_file() or gds.stat().st_size==0:
                    raise ValueError(f"missing final GDS: {gds}")
            cmd=[sys.executable,str(qor),str(a/"baseline_result.csv"),str(b/"baseline_result.csv"),
                 "--baseline-drc",str(a/"rpt/drc_klayout.lyrdb"),"--baseline-lvs-log",str(a/"logs/10_lvs.log"),
                 "--candidate-drc",str(b/"rpt/drc_klayout.lyrdb"),"--candidate-lvs-log",str(b/"logs/10_lvs.log")]
            proc=subprocess.run(cmd,text=True,capture_output=True)
            (out/"quality.json").write_text(proc.stdout)
            if not proc.stdout:
                raise RuntimeError(proc.stderr)
            obs["chip_qor_gate"]=json.loads(proc.stdout)["chip_qor_gate"]
            result["gate"]=proc.returncode==0
        observations[phase]=obs
        result["observations"]=observations
        dump(out/"result.json",result)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=["pa1","pa1-unified","pa2"])
    parser.add_argument("--execute",action="store_true",help="run on this host; default prints commands only")
    parser.add_argument("--out",type=Path,default=Path("h20-results"))
    parser.add_argument("--candidate-id",default="local-candidate")
    parser.add_argument("--pa1",type=Path,default=Path("/work/gpu_course/pa1"))
    parser.add_argument("--candidate-guide",type=Path)
    parser.add_argument("--candidate-read-threads",type=int,choices=(1,2),default=1)
    parser.add_argument("--pairs",type=int,choices=(1,2),default=2)
    parser.add_argument("--unified-source",type=Path,default=Path("/work/unified"))
    parser.add_argument("--train-images",type=Path,default=Path("/train/images.f32"))
    parser.add_argument("--train-labels",type=Path,default=Path("/train/labels.i32"))
    parser.add_argument("--train-count",type=int,default=60000)
    parser.add_argument("--expected-weights-sha")
    parser.add_argument("--canonical-c2",action="store_true",help="assemble the separate canonical unified candidate and validate GPU logits")
    parser.add_argument("--gpu-variant",choices=("packed","serial"),default="packed")
    parser.add_argument("--trust-ratio",type=float,default=2.0)
    parser.add_argument("--level",choices=("06","full","all"),default="06")
    parser.add_argument("--repo",type=Path,default=Path("/work"))
    parser.add_argument("--openroad",type=Path,default=Path("/root/pa2-drt-h20/bin/openroad-native"))
    parser.add_argument("--plugin",type=Path)
    parser.add_argument("--odb",type=Path,default=Path("/root/pa2_gpu_drt/input/5_grt.odb"))
    args=parser.parse_args()
    out=args.out.resolve()/"DRY-RUN"
    if args.execute:
        args.out.mkdir(parents=True,exist_ok=True)
        out=Path(tempfile.mkdtemp(prefix=args.task+"-",dir=args.out.resolve()))
        print(out,file=sys.stderr)
    result={"pa1":basic,"pa1-unified":unified,"pa2":route}[args.task](args,out)
    if args.execute:
        dump(out/"result.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 1 if result.get("gate") is False else 0

if __name__=="__main__":
    raise SystemExit(main())
