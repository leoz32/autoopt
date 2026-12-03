#!/usr/bin/env python3
"""Time the course's unchanged stage 06 or full flow in a fresh output directory."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from pa2_checks import route_mechanism

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--repo", type=Path, default=Path("/work"))
ap.add_argument("--odb", type=Path, default=Path("/root/pa2_gpu_drt/input/5_grt.odb"))
ap.add_argument("--openroad", type=Path, required=True, help="candidate OpenROAD executable (CPU/GPU same build)")
ap.add_argument("--plugin", type=Path, help="optional exact-version Tcl extension with the full stage entrypoint")
ap.add_argument("--mode", choices=["cpu", "gpu"], required=True)
ap.add_argument("--out", type=Path, default=Path("results"))
ap.add_argument("--gpu-variant", choices=["packed", "serial"], default="packed")
ap.add_argument("--trust-ratio", type=float, default=2.0)
ap.add_argument("--reference-csv", type=Path, help="matching CPU result from which to report WNS/TNS deltas")
ap.add_argument("--full", action="store_true", help="start from RTL, run through foundry checks")
args = ap.parse_args()
if not math.isfinite(args.trust_ratio) or args.trust_ratio <= 0:
    ap.error("--trust-ratio must be positive and finite")
binary = args.openroad.resolve(strict=True)
repo = args.repo.resolve(strict=True)
flow = repo / "flow"
args.out.mkdir(exist_ok=True, parents=True)
dst = Path(tempfile.mkdtemp(dir=str(args.out.resolve()), prefix=args.mode+"-"))
print(dst, flush=True)
env = os.environ.copy()
for name in list(env):
    if name.endswith("_EXT") or name.startswith(("PA2_DRT_", "PA2_MAZE_")) or name in {"ONLY", "DRT_END_ITER", "FENCE", "SKIP_VALIDATE", "PA2_MAZE_DUMP_DIR", "PA2_MAZE_TIMING"}:
        env.pop(name)
for line in (flow/"env.config").read_text().splitlines():
    if line and not line.startswith("#") and "=" in line:
        k,v = line.split("=",1)
        env[k] = v
env.update(CORE_UTIL="30", RTL_NUM_LANES="4", RTL_SIMT_STACK_DEPTH="8", KEEP_HIER="1",
           BASELINE_DIR=str(dst), WORK_DIR=str(dst/"work"), FLOW_DIR=str(flow), CONT_REPO=str(repo),
           OMP_NUM_THREADS=env["FLOW_THREADS"], PA2_DRT_GPU=str(int(args.mode=="gpu")), RESUME="0", SMOKE="0")
env.update(PA2_DRT_BUNDLE=str(int(args.mode=="gpu" and args.gpu_variant=="packed")),
           PA2_DRT_TRUST_RATIO=str(args.trust_ratio), PA2_DRT_STRICT="0")
for k in ("CORE_UTIL","RTL_NUM_LANES","RTL_SIMT_STACK_DEPTH","KEEP_HIER","BASELINE_DIR","WORK_DIR"):
    env[k+"_EXT"] = env[k]
env["SKIP_VALIDATE_EXT"] = "0"
stage = flow/"06_detail_route.tcl"
timer = time.monotonic()
tcl=dst/"stage.tcl"
prologue=""
if args.plugin:
    env["PA2_STAGE_PLUGIN"]=str(args.plugin.resolve(strict=True))
    prologue=('load $::env(PA2_STAGE_PLUGIN) Pa2drt\n'
              'if {![llength [info commands ::pa2drt::detailed_route]]} { error "extension lacks stage entrypoint" }\n'
              'rename ::detailed_route ::pa2_original_detailed_route\n'
              'interp alias {} ::detailed_route {} ::pa2drt::detailed_route\n')
tcl.write_text(prologue+'source $::env(FLOW_DIR)/06_detail_route.tcl\nputs "PA2_FINAL_DRV [detailed_route_num_drvs]"\n')
if args.full:
    # The reference script resolves openroad via PATH; select only the target stage.
    official = os.environ.get("PA2_OFFICIAL_OPENROAD") or shutil.which("openroad")
    if not official:
        official = str(next(Path("/nix/store").glob("*-openroad/bin/openroad")))
    bindir=dst/"bin"
    bindir.mkdir()
    wrap=bindir/"openroad"
    wrap.write_text('#!/bin/sh\nif [ "${STAGE-}" = 06_detail_route ]; then exec "$PA2_SELECTED_OPENROAD" -exit -no_init "$PA2_STAGE_TCL"; fi\nexec "$PA2_ORIGINAL_OPENROAD" "$@"\n')
    wrap.chmod(0o755)
    # This is the reference image closure, unpacked on the H20 pod.
    # Prefer its matched EDA/Python executables for the non-DRT stages.
    image_bins=[]
    for pattern in ("*-yosys","*-opensta","*-openroad","*-klayout","*-netgen",
                    "*-magic-vlsi","*-python3-*-env","*-gawk*"):
        image_bins.extend(str(p/"bin") for p in sorted(Path("/nix/store").glob(pattern)) if (p/"bin").is_dir())
    env.update(PA2_STAGE_TCL=str(tcl), PA2_ORIGINAL_OPENROAD=str(official), PA2_SELECTED_OPENROAD=str(binary),
               PATH=os.pathsep.join([str(bindir),*image_bins,env["PATH"]]))
    # Older course collect_metrics.sh re-sources env.config and loses BASELINE_DIR_EXT.
    # Use the synchronized course fix on an isolated server checkout (see README).

    cmd=["bash",str(flow/"run_all.sh")]
else:
    (dst/"work").mkdir()
    # Include the checkpoint copy and all subsequent GPU initialization/transfers in this wall clock.
    shutil.copyfile(args.odb,dst/"work/5_grt.odb")
    cmd=[str(binary),"-exit","-no_init",str(tcl)]
with (dst/"process.log").open("w") as f:
    rc=subprocess.run(cmd,env=env,cwd=dst,stdout=f,stderr=subprocess.STDOUT).returncode
wall=time.monotonic()-timer
logfile=dst/("logs/06_detail_route.log" if args.full else "process.log")
log=logfile.read_text(errors="replace") if logfile.exists() else ""
nums=re.findall(r'^PA2_FINAL_DRV (\d+)\s*$', log, re.MULTILINE)
counters,bundles,mechanism_valid=route_mechanism(log,args.mode,args.gpu_variant)
files={k:(dst/k).stat().st_size if (dst/k).is_file() else 0 for k in ("work/6_route.odb","def/route.def")}
result=dict(mode=args.mode,full=args.full,openroad=str(binary),returncode=rc,wall_s=wall,
            final_drv=int(nums[-1]) if nums else None,files=files,counters=counters,
            bundles=bundles,mechanism_valid=mechanism_valid,variant=args.gpu_variant,
            runtime_flags={name:env[name] for name in ("PA2_DRT_GPU","PA2_DRT_BUNDLE","PA2_DRT_TRUST_RATIO","PA2_DRT_STRICT")})
if (dst/"baseline_result.csv").is_file():
    with (dst/"baseline_result.csv").open() as f: result["metrics"]=next(csv.DictReader(f),None)
result["route_outputs_present_and_zero_drv"] = (rc==0 and all(files.values()) and result["final_drv"]==0)
def timing(metrics):
    try:
        values={k:float(metrics[k]) for k in ("WNS","TNS")}
        return values if all(math.isfinite(v) for v in values.values()) else None
    except (KeyError,ValueError,TypeError): return None
result["sta"]=timing(result.get("metrics"))
if args.reference_csv and result["sta"]:
    with args.reference_csv.open() as f: ref=timing(next(csv.DictReader(f),{}))
    if ref:
        result["delta_vs_reference"]={k:result["sta"][k]-ref[k] for k in ref}
result["candidate_paths_observed"] = counters.get("accepted",0)>0
(dst/"result.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
raise SystemExit(0 if result["route_outputs_present_and_zero_drv"] and (not args.full or result["sta"] is not None) and result["mechanism_valid"] else 1)
