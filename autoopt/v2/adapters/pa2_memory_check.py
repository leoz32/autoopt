"""Isolate the GPU global-memory component of native packed-worker launch metadata."""
import argparse
import difflib
import json
import os
from pathlib import Path
import shlex

if __package__:
    from . import pa2_hot as h
else:
    import driver as h

CANDIDATE="shared-job-metadata"
OLD="""  const TileJob job = jobs[blockIdx.x];
  const auto tile = tiles[job.tile];
  search(tile.graph, tile.work, tile.pending, job.query, state);"""
NEW="""  __shared__ TileJob job;
  __shared__ int* pending;
  if (threadIdx.x == 0) {
    job = jobs[blockIdx.x];
    pending = tiles[job.tile].pending;
  }
  __syncthreads();
  const TileLaunch& tile = tiles[job.tile];
  search(tile.graph, tile.work, pending, job.query, state);"""
PROTOCOL={"purpose":"post-selection GPU memory-access mechanism check, separate from the five-way native selection pool",
 "change":"one lane loads the tile/job mapping and pending-owner pointer from global memory into per-CTA shared memory; add one CTA barrier",
 "arms":["packed-ref",CANDIDATE,CANDIDATE,"packed-ref"],"worker_timeout_s":120,
 "endpoints":["restored worker process_ms","worker_ms","packed search cudaEvent ms","exact marker multiset and counters"],
 "candidate_gate":"retain the same fully restored input and stable geometry as the original packed GPU plugin; both paired ratios must exceed 1.02 for a whole-worker gain",
 "limitation":"published CPU marker geometry remains a separate gate; no access-count or bandwidth profiler claim"}


def install():
    # This diagnostic runs in its own process. The published candidate pool stays frozen.
    original=h.changes
    h.CANDIDATES={**h.CANDIDATES,CANDIDATE:h.CANDIDATES["packed-ref"]}
    def change(text,ident):
        if ident==CANDIDATE:return h.replace(original(text,"packed-ref"),OLD,NEW)
        return original(text,ident)
    h.changes=change


def execute(action,gpu):
    from ..exp7_hardware import OUT
    from .. import remote_h20 as bridge
    from ..schemas import save
    dest=OUT/"PA2/shared-memory-control";h.native.frozen(dest/"protocol.json",PROTOCOL)
    save(dest/"patch.json",{"id":CANDIDATE,"region_replace":[{"path":"packed_tiles.inc","old":OLD,"new":NEW}]})
    if action=="register":return PROTOCOL
    root=bridge.WORK+"/pa2_drt_sandbox/"+("exp7" if OUT.name=="paper-exp7-h20-live" else OUT.name)
    bridge.push(Path(__file__),root+"/memory-driver.py",40)
    with bridge.lease(gpu,"exp7-pa2-memory-check",ttl=1200):
        rows=[]
        for i,ident in enumerate(PROTOCOL["arms"]):
            target=dest/("arm-"+str(i)+".json")
            if target.is_file():row=h.native.read(target)
            else:
                cmd="cd "+shlex.quote(root)+" && CUDA_VISIBLE_DEVICES="+str(gpu)+" python3 memory-driver.py server --id "+shlex.quote(ident)+" --arm "+str(i)
                row=json.loads(bridge.run(cmd,250));save(target,row)
            rows.append(row)
    a,b,c,d=rows
    ratios=[a["process_ms"]/b["process_ms"],d["process_ms"]/c["process_ms"]]
    same=len({r["marker_sha256"] for r in rows})==1
    quality=same and all(r["mechanism_verified"] and r["compilers_at_start"]==r["compilers_at_end"]==0 for r in rows)
    result={"measured":True,"scope":"packed GPU plugin versus packed GPU plugin","order":"ABBA","paired_process_speedups":ratios,
          "process_ms":[r["process_ms"] for r in rows],"worker_ms":[r["worker_ms"] for r in rows],
          "packed_search_event_ms":[r["packed_cuda_search_ms"] for r in rows],"exact_packed_geometry":same,
          "geometry_matches_cpu":all(r["marker_sha256"]==h.native.MARKER_HASHES["cpu"] for r in rows),
          "confirmed_packed_gain":quality and all(v>1.02 for v in ratios),"marker_counts":[r["marker_count"] for r in rows]}
    save(dest/"summary.json",result);return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["register","run","server"]);p.add_argument("--id",choices=["packed-ref",CANDIDATE])
    p.add_argument("--gpu",type=int,default=0);p.add_argument("--arm",type=int,choices=range(4));args=p.parse_args()
    if args.action=="server":
        install();print(json.dumps(h.sample(Path.cwd(),args.id,False,"memory-control-"+str(args.arm))))
    else:print(json.dumps(execute(args.action,args.gpu))[:550])
