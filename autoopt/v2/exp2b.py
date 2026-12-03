"""Preregistered promotion study for shortest paths with per-tile preprocessing.

Run from the course directory: python3 -m autoopt.v2.exp2b
"""
from __future__ import annotations

import json
from pathlib import Path
import platform
import random
import struct
import time

from . import exp2
from .adapters import pa2_contest as a
from .budget_policies import allocate
from .schemas import ROOT, RUNS, digest, save

STUDY="paper-exp2b-pa2-trap-aware"
SLOTS=1
SEED=26
VARIANTS={
    "source-tree":("pa2_source_tree.h","unrestricted-source-tree",
                   "Full source trees eliminate repeated exploration for paths still legal under the live ownership array; preprocessing can exceed on-demand search."),
    "reverse-potential":("pa2_reverse_potential.h","reverse-target-potentials",
                         "Reverse distances to the requested targets reduce A* expansions; computing and storing all target potentials can cost more than the reduced searches."),
}


def design():
    parent,pool=exp2.design(STUDY)
    original=(RUNS/STUDY/"pa2-input"/a.SOURCE).read_text().rstrip()
    for ident,(filename,tag,hypothesis) in VARIANTS.items():
        algorithm=(Path(a.__file__).parent/filename).read_text().rstrip()
        pool[ident]=a.spec(ident,tag,[(original,algorithm)],hypothesis,
                          counter="pure_kernel_search_ms")
    return parent,pool


def preregister(parent,pool):
    base=RUNS/STUDY
    order=[k for k in pool if k!="baseline"]
    random.Random(SEED).shuffle(order)
    protocol={
        "study":STUDY,"pool":list(pool),"candidate_patch_sha256":{k:digest(s["payload"]) for k,s in pool.items()},
        "parent_sha":parent,"L0_and_L1_order":["baseline",*order],"seed":SEED,
        "data":"same 28 captured iteration-0 DRT tile/epoch snapshots, 119 requests, sequential resource ownership; selection and confirmation use this same suite",
        "L0":"one smallest-tile exact status, distance and ordered arc replay",
        "L1":"three full 28-tile passes; median per timing scope, frozen binary-heap oracle",
        "L2":"one-seat union, evaluated once per candidate; separate fresh processes reference/candidate/candidate/reference; 2% minimum gain per pair",
        "L2_candidates":SLOTS,"common_reference_outside_seats":True,"audit_fraction":0,
        "audit_rule":"No audit at a single L2 seat. A separate audit reserve would require more slots.",
        "greedy":"rank qualifying L1 candidates by pure search time",
        "halving":"keep ceil(n/2) by L0 inclusive time; rank survivors by L1 inclusive time",
        "autoopt":"existing v2 expected_return formula: historical queue fraction (3389/18298) times L1 search reduction, discounted by historical 16/119 proposal adoption, minus incremental L1 preparation cost fraction; divide by estimated two-pair cost",
        "coverage_limit":"Historical GPU adoption counts are a planning prior and do not measure the coverage of the CPU patches in a native worker.",
        "acceptance":"correct for every request, both AB/BA process speedups >1.02; baseline fallback (1x) if the chosen candidate fails",
        "scope":"L2 is a fresh process replay of static captured graphs. Native worker, chip, GPU and unseen worker generalization are unmeasured.",
        "host":platform.machine(),"max_seconds_between_dispatches":540,
        "all_metrics_measured_afresh":True,
        "variant_algorithms":{k:v[2] for k,v in VARIANTS.items()}}
    p=base/"preregistration.json"
    if p.exists():
        old=json.loads(p.read_text())
        if old["protocol"]!=protocol: raise RuntimeError("preregistered protocol or patch pool changed")
    else:
        if (base/"ledger.jsonl").exists(): raise RuntimeError("study has measurements without preregistration")
        save(p,{"registered_unix":time.time(),"protocol_sha256":digest(protocol),"protocol":protocol})
    return protocol


def plan(low,one,history):
    # Replay the same exp2 cost model; override only the prespecified one-seat
    # promotion budget and audit rule. The cost model uses zero L2 labels.
    full=exp2.plan(STUDY,low,one,history)
    rows=full["rows"]
    return {**full,"common_high_slots":SLOTS,"audit_target_fraction":0,
            "strategy_selections":{p:allocate(rows,SLOTS,p,seed=SEED,audit_fraction=0)
                                   for p in ("greedy","halving","autoopt")}}



def describe_preparation(study):
    """Count tables implied by the captured queries, outside every performance timer."""
    _,_,tiles=a.prepare(study)
    rows=[]
    for tile in tiles:
        with tile.open("rb") as source:
            if source.read(8)!=b"P2MAZE01": raise ValueError(f"invalid tile {tile.name}")
            nv,na,_,nq,_=struct.unpack("<5i",source.read(20))
            source.seek(4*(nv+1+3*na),1)
            starts=struct.unpack(f"<{nq}i",source.read(4*nq))
            targets=struct.unpack(f"<{nq}i",source.read(4*nq))
        sources=len(set(starts)); destinations=len(set(targets))
        rows.append({"tile":tile.name,"vertices":nv,"arcs":na,"queries":nq,
                     "source_tables":sources,"target_tables":destinations,
                     "source_tree_payload_bytes":12*nv*sources,"target_distance_payload_bytes":8*nv*destinations,
                     "reverse_builder_int_array_bytes":4*(2*(nv+1)+na)})
    sums={k:sum(r[k] for r in rows) for k in ("queries","source_tables","target_tables",
            "source_tree_payload_bytes","target_distance_payload_bytes","reverse_builder_int_array_bytes")}
    return {"basis":"input metadata and C++ array element counts; cumulative payload across tiles, excludes container overhead and transient queue capacity; not a measured peak RSS",
            "tiles":rows,"totals":sums}


def run():
    base=RUNS/STUDY
    summary=base/"summary.json"
    if summary.is_file(): return json.loads(summary.read_text())
    parent,pool=design()
    protocol=preregister(parent,pool)
    prior=exp2.get_layers(STUDY)
    started=time.monotonic()
    def once(key,rung,reference=None):
        if key in prior[rung]: return prior[rung][key]
        if time.monotonic()-started>protocol["max_seconds_between_dispatches"]:
            raise TimeoutError("study wall budget exhausted before next dispatch")
        row=exp2.timestep(STUDY,pool[key],rung,parent,reference)
        print(rung,key,row["outcome_class"],flush=True)
        return row
    low,one,high={},{},{}
    for key in protocol["L0_and_L1_order"]:
        low[key]=once(key,"L0",low.get("baseline"))
        if key=="baseline" and not low[key]["observation"]["correct"]: raise RuntimeError("baseline L0 failed")
    for key in protocol["L0_and_L1_order"]:
        if low[key]["observation"]["correct"]:
            one[key]=once(key,"L1",one.get("baseline"))
    if not one["baseline"]["observation"]["correct"]: raise RuntimeError("baseline L1 failed")
    path=base/"promotion-plan.json"
    if path.exists():
        planned=json.loads(path.read_text())
    else:
        planned=plan(low,one,a.historical_worker())
        save(path,planned)
    ids=list(dict.fromkeys(k for picks in planned["strategy_selections"].values() for k in picks))
    print("Selections frozen before L2",planned["strategy_selections"],flush=True)
    for key in ["baseline",*ids]:
        high[key]=once(key,"L2",high.get("baseline"))
    rows=exp2.compare(planned,high)
    for row in rows:
        row["audit"]=None
        chosen=row["promoted"][0]
        row["paired_process_speedups"]=high[chosen]["observation"]["details"].get("paired_speedup",[])
    ranks=[]
    for key,trial in one.items():
        obs=trial["observation"]
        if not obs["correct"]: continue
        m=obs["counters"]
        r=high.get(key)
        ranks.append({"candidate":key, "heavy_preparation": key in VARIANTS,
                      "pure_search_ms":m["pure_kernel_search_ms"],"with_prep_ms":m["total_with_prep_ms"],
                      "other_ms":m["total_with_prep_ms"]-m["pure_kernel_search_ms"],
                      "L0_evidence":low[key]["artifact"],"L1_evidence":trial["artifact"],
                      "L2_process_ms":r["observation"]["metric"] if r else None,
                      "L2_evidence":r["artifact"] if r else None})
    for axis in ("pure_search_ms","with_prep_ms"):
        for idx,row in enumerate(sorted(ranks,key=lambda r:r[axis]),1): row[axis+"_rank"]=idx
    result={"study":STUDY,"preregistration":"preregistration.json","promotion_plan":"promotion-plan.json",
            "source_candidates":len(pool),"nonbaseline_candidates":len(pool)-1,"L2_union":ids,
            "traps":list(VARIANTS),"scope":protocol["scope"],"budget":{"seats":SLOTS,"reserved_audit":0},
            "host_wall_s":time.monotonic()-started,
            "physical_evaluation_s":sum(r["wall_cost_s"] for level in (low,one,high) for r in level.values()),
            "docker_ready":None,"stage06_measured":False,
            "quality":"reference status, distance and ordered edges checked on every full pass",
            "untested_L2":sorted(set(planned["candidate_pool"])-set(ids)),
            "rankings":ranks,"policies":rows,"board_rows":ranks+rows}
    save(base/"preprocessing-work.json",describe_preparation(STUDY))
    result["preprocessing_work"]="preprocessing-work.json"
    save(summary,result)
    return result

if __name__=="__main__": run()
