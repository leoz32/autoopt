"""Equal-budget promotion decisions on the fixed PA2 CPU snapshot candidate pool."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import time

from .adapters import pa2_contest as a
from .boards import lease
from .ledger import Ledger
from .orchestrator import trial
from .schemas import RUNS, digest, save

STUDY = a.STUDY
SESSION = "pa2-fidelity"
SLOTS = 2
SEED = 26
EPS = .02  # Each independent AB/BA process pair must clear 2%, fixed before L2.


def design(study):
    directory, src, tiles = a.prepare(study)
    parent = digest({"inputs": a.legacy.ARCHIVE_SHA,
                     "source":{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in src.items()},
                     "upstream_headers":{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (a.legacy.MAZE/"bench_fixture.h",a.legacy.MAZE/"maze.h")}})
    return parent, {p["id"]:p for p in a.candidates()}


def timestep(study, candidate, fidelity, parent, baseline=None):
    return trial(study,a.TASK,candidate,fidelity,a.SLICE[fidelity],"single-thread/fixed-csr",
                 parent,lambda: a.observe(study,candidate,fidelity),baseline=baseline,
                 session=SESSION,conditions={"working_set_desc":"real iteration-0 DRT worker exports; 1 thread; reset ownership for each input snapshot"})


def screen(study):
    parent, pool=design(study)
    low, one={},{}
    for ident, candidate in pool.items():
        low[ident]=timestep(study,candidate,"L0",parent,low.get("baseline"))
        print("L0",ident,low[ident]["outcome_class"],flush=True)
        if not low[ident]["observation"]["correct"] and ident=="baseline":
            raise RuntimeError(str(low[ident]["observation"]))
    for ident,candidate in pool.items():
        if not low[ident]["observation"]["correct"]: continue
        one[ident]=timestep(study,candidate,"L1",parent,one.get("baseline"))
        print("L1",ident,one[ident]["outcome_class"],flush=True)
    return low,one


def get_layers(study):
    layers = {"L0": {}, "L1": {}, "L2": {}}
    for r in Ledger(study).records():
        if r["fidelity"] in layers:
            layers[r["fidelity"]][r["candidate_id"]] = r
    return layers


def plan(study, low, one, history):
    from .budget_policies import allocate, expected_return
    baseline=one["baseline"]["observation"]["counters"]
    rows=[]
    for ident,r in one.items():
        if ident=="baseline" or not r["observation"]["correct"]: continue
        m=r["observation"]["counters"]
        pure=m["pure_kernel_search_ms"]
        total=m["total_with_prep_ms"]
        base=baseline["total_with_prep_ms"]; bp=baseline["pure_kernel_search_ms"]
        # Historical path count is a prior for transfer risk, not measured wall-time coverage.
        gross=a.F*(1-pure/bp)
        row={"id":ident, "pure_ms":pure,"total_ms":total,"base_pure_ms":bp,"base_total_ms":base,
             "screen_ms":low[ident]["observation"]["metric"], "f":a.F,
             "risk":max(0.0,gross)*(1-history["adoption_proxy"]),
             "next_cost":2*(total+base)/1000}
        row["expected_return_score"]=expected_return(row)
        rows.append(row)
    result={"seed":SEED,"common_high_slots":SLOTS,"audit_target_fraction":.125,
            "strategy_selections":{p:allocate(rows,SLOTS,p,seed=SEED,audit_fraction=.125)
                                   for p in ("greedy","halving","autoopt")},
            "candidate_pool":[r["id"] for r in rows],"rows":rows,
            "acceptance_rule":"two same-candidate independent fresh-process A/B and B/A ratios each > 1.02 and all paths equal",
            "risk_model":"18.52% historical queue CPU samples, discounted by 16/119 archived GPU count adoption only as a transfer-risk heuristic. Neither is a measured current time coverage. Identical assumptions for every candidate.",
            "next_cost":"2*(L1 median candidate+reference inclusive time), s; estimated cost of two pairs",
            "policy_protocol":"shared fixed pool; L0 ranks the first halving cut, L1 with preparation ranks survivors. All L1 values acquired once for comparative replay. No equal-wall-time or L1-cost advantage claimed."}
    return result


def compare(planned, high):
    pool=set(planned["candidate_pool"])
    passed={k for k,r in high.items() if r["observation"]["correct"] and
            all(x>1+EPS for x in r["observation"]["details"].get("paired_speedup",[]))
            and len(r["observation"]["details"].get("paired_speedup",[]))==2}
    observed=set(high)&pool
    unknown=pool-observed
    rows=[]
    for method,chosen in planned["strategy_selections"].items():
        pick=set(chosen); missed=passed-pick; fp=pick-passed
        # The observed subset is the selection-dependent union of all arms, not a random census.
        observed_fnr=len(missed)/len(passed) if passed else None
        if passed:
            bounds=[observed_fnr,(len(missed)+len(unknown))/(len(passed)+len(unknown))]
        else:
            bounds=[1.,1.] if unknown else None
        paired={k:statistics.median(high[k]["observation"]["details"]["paired_speedup"])
                for k in chosen if k in passed}
        winner=max(paired,key=paired.get) if paired else "baseline"
        rows.append({"strategy":method,"promoted":chosen,"seats":len(chosen),
                     "audit":chosen[-1] if method=="autoopt" else None,
                     "false_promotions":len(fp), "false_promotion_rate":len(fp)/len(pick),
                     "false_promotion_definition":"nonpassing / promoted",
                     "known_missed_winners":sorted(missed), "known_winner_denominator":len(passed),
                     "unassessed":sorted(unknown),"observed_false_rejection_rate":observed_fnr,
                     "population_false_rejection_rate_bounds":bounds,
                     "FNR_definition":"missed true gains / all true gains; endpoints assume all unassessed fail or all pass",
                     "best_passing":winner,"best_paired_process_speedup":paired.get(winner,1.0),
                     "net_process_wall_reduction_fraction":1-1/paired.get(winner,1.0),
                     "evaluation_wall_s":sum(high[k]["wall_cost_s"] for k in chosen),
                     "selected_paths":[high[k]["artifact"] for k in chosen]})
    return rows


def run(study=STUDY):
    out=RUNS/study
    if (out/"summary.json").is_file():
        return json.loads((out/"summary.json").read_text())
    parent,pool=design(study)
    stages=get_layers(study)
    if not all(ident in stages["L0"] for ident in pool) or len(stages["L1"])<sum(
            r["observation"]["correct"] for r in stages["L0"].values()):
        low,one=screen(study)
    else:
        low,one=stages["L0"],stages["L1"]
    if not one["baseline"]["observation"]["correct"]: raise ValueError("baseline invalid")
    history=a.historical_worker(); save(out/"packed-worker-archive.json",history)
    selection_path=out/"promotion-plan.json"
    if selection_path.exists():
        planned=json.loads(selection_path.read_text())
    else:
        planned=plan(study,low,one,history)
        save(selection_path,planned)  # Freeze the three choices before any L2 label can be observed.
    high={}
    ids=list(dict.fromkeys(k for v in planned["strategy_selections"].values() for k in v))
    print("L2 policy picks:",planned["strategy_selections"],flush=True)
    for ident in ["baseline",*ids]:
        high[ident]=timestep(study,pool[ident],"L2",parent,high.get("baseline"))
        print("L2",ident,high[ident]["outcome_class"],flush=True)
    policy=compare(planned,high)
    rankings=[]
    for ident,r in one.items():
        if not r["observation"]["correct"]: continue
        counters=r["observation"]["counters"]
        rankings.append({"candidate":ident,"pure_search_ms":counters["pure_kernel_search_ms"],
                         "with_prep_ms":counters["total_with_prep_ms"],"L1_evidence":r["artifact"],
                         "L2_process_ms":high.get(ident,{}).get("observation",{}).get("metric"),
                         "L2_evidence":high.get(ident,{}).get("artifact")})
    for metric in ("pure_search_ms","with_prep_ms"):
        for i,row in enumerate(sorted(rankings,key=lambda r:r[metric]),1): row[metric+"_rank"]=i
    with lease("host_wall_timer",SESSION,"native worker readiness and conditional 2 pairs"):
        native=a.native_check(study)
    audit=planned["strategy_selections"]["autoopt"][-1]
    cost=sum(r["wall_cost_s"] for level in (low,one) for r in level.values())+sum(
        high[k]["wall_cost_s"] for k in planned["strategy_selections"]["autoopt"]+["baseline"])
    result={"study":study,"metric_scope":"L2 is paired CPU process replay of frozen snapshot state. No current native worker runtime for these source patches.",
            "source_candidates":len(pool),"nonbaseline_candidates":len(pool)-1,"screening_reps":3,
            "promotion_plan":"promotion-plan.json","archive":"packed-worker-archive.json",
            "worker_control":"worker-control/worker-pairs.json", "docker_ready":native["readiness"]["ready"],
            "L0_baseline":low["baseline"]["artifact"],"paired_pass_threshold":1+EPS,
            "L2_union":ids,"audit":{"candidate":audit,"passed":all(x>1+EPS for x in high[audit]["observation"]["details"]["paired_speedup"]),
                                "high_seat_fraction":1/SLOTS,"contender_fraction":1/(len(pool)-1),
                                "autoopt_observed_wall_fraction":high[audit]["wall_cost_s"]/cost,
                                "target_fraction":.125,"actual_wall_fraction_definition":"L2 audit wall cost / all shared L0+L1 trials, one common L2 reference and AutoOpt's two selected L2 trials"},
            "rankings":rankings,"policies":policy,"board_rows":rankings+policy,
            "native_local_qor":None if not native["readiness"]["ready"] else native["all_correct"],
            "stage06_measured":False, "L3_dry_run":"stage06-interface.json", "L3_delivery":"h20_server_pack (reference and server checks, separate source integration required for Mac queue patches)"}
    winner = policy[0]["best_passing"]
    save(out/"stage06-interface.json",a.observe(study,pool[winner],"L3"))
    save(out/"summary.json",result)
    return result

if __name__=="__main__": run()
