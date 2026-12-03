"""Public, scoped projections of completed open-search measurements and live hardware status."""
import math
import hashlib
import difflib
from collections import Counter, defaultdict
from itertools import product
import re

from ..v2.privacy import clean
from ..v2.schemas import RUNS, name, digest

SESSION=re.compile(r"([a-zA-Z0-9_]+)-([a-zA-Z0-9_]+)-([a-zA-Z0-9_]+)-s(\d+)")

def remote():
    """Compatibility view for clients that expect one target."""
    from . import platforms

    targets = platforms.registry()["targets"]
    local = next((t["id"] for t in targets if t["mode"] == "local"), None)
    if local is None:
        return {"node": "local", "available": False, "gpus": [], "leases": [],
                "reason": "No local target configured", "time": None, "cache_ttl_s": 10}
    data = platforms.clusters(local)
    node = data["nodes"][0]
    leases = [{"gpu": card["index"], "session_id": session}
              for card in node["gpus"] for session in card["sessions"]]
    return dict(node, leases=leases, cache_ttl_s=data["cache_ttl_s"],
                reason="" if node["available"] else "Local GPU telemetry unavailable")


def number(v):
    return v if type(v) in (int,float) and math.isfinite(v) else None


def select_reason(prediction,plan):
    # Both inputs are generated from the model's public final JSON response.
    for obj,role in ((prediction,"coder"),(plan,"planner")):
        h=obj.get("hypothesis")
        if isinstance(h,dict):h=h.get("bottleneck")
        if isinstance(h,str) and h.strip():return clean(h.strip())[:400],role
    return None,None


INTERLEAVED="paper-exp8-multimodel-interleaved"
STUDIES={"paper-exp5-live-open-evolution":"formal","paper-exp5-transport-v1":"transport_v1","paper-exp5-open":"pilot","paper-exp5-codex-policy-controls":"codex_supplement",INTERLEAVED:"interleaved_v6"}


def study_root(query):
    possible=[p for n in STUDIES if (p:=RUNS/n).is_dir() and not p.is_symlink()]
    requested=query.get("study",[None])[0]
    if requested is None:return (possible[0] if possible else None),possible
    if name(requested) not in {p.name for p in possible}:raise ValueError("unknown open-search archive")
    return RUNS/requested,possible


def patch(read,query):
    root,_=study_root(query);session=query["session"][0];slot=int(query["slot"][0])
    if root is None or not SESSION.fullmatch(session) or not 1<=slot<=6:raise ValueError("unknown session or slot")
    path=root/"sessions"/session/("slot-"+str(slot))
    if path.parent.parent.is_symlink() or path.parent.is_symlink() or path.is_symlink():raise ValueError("untrusted trial path")
    r=read(path/"result.json",{})
    base,child=r.get("parent_sha"),r.get("state_sha")
    if not r or not base or not child:return {"available":False}
    snapshots=[]
    if (root/"patches").is_symlink():raise ValueError("untrusted snapshot path")
    for key in (base,child):
        if not re.fullmatch(r"[0-9a-f]{64}",str(key)):raise ValueError("invalid state digest")
        state=read(root/"patches"/(key+".json"),None)
        if not isinstance(state,dict):return {"available":False}
        public = (root.name == INTERLEAVED and (root/"release-index.json").is_file()
                  and not (root/"release-index.json").is_symlink() and "source" not in state
                  and re.fullmatch(r"[0-9a-f]{64}",str(state.get("source_fingerprint",{}).get("sha256",""))))
        if not public and digest(state)!=key:raise ValueError("source-state snapshot does not match this slot")
        snapshots.append(state)
    before,after=snapshots
    visibility="full"
    if isinstance(before.get("source"),str) and isinstance(after.get("source"),str):
        same_source=before["source"]==after["source"]
        parent_hash=hashlib.sha256(before["source"].encode()).hexdigest()
        child_hash=hashlib.sha256(after["source"].encode()).hexdigest()
        diff="\n".join(difflib.unified_diff(before["source"].splitlines(),after["source"].splitlines(),fromfile="parent/kernel.ntcu",tofile="candidate/kernel.ntcu",lineterm=""))
    else:
        parent_hash=before.get("source_fingerprint",{}).get("sha256")
        child_hash=after.get("source_fingerprint",{}).get("sha256")
        same_source=bool(parent_hash and child_hash and parent_hash==child_hash)
        d=after.get("source_delta",{})
        visibility="fingerprint";diff=""
        if (d and after.get("parent_candidate")==base and d.get("parent_source_sha256")==parent_hash
                and d.get("result_source_sha256")==child_hash and d.get("changes")):
            visibility="delta"
            lines=[]
            for h in d["changes"]:
                a,b=h["old_range"]
                lines.append(f"@@ original lines {a+1}..{b} ({b-a} replaced; original SHA-256 {h['old_sha256']}) @@"
                             if b>a else f"@@ insert before original line {a+1} @@")
                lines.extend("+"+x.rstrip("\r\n") for x in h["new_lines"])
            diff="\n".join(lines)
    return clean({"available":True,"study":root.name,"session":session,"slot":slot,"parent_sha":base,"candidate_sha":child,
                  "source_diff":diff,"source_visibility":visibility,"same_source":same_source,"parent_source_sha256":parent_hash,"source_sha256":child_hash,"configuration_changes":{k:{"before":before[k],"after":after[k]} for k in ("knobs","block") if before[k]!=after[k]}})


def evolution(read,query):
    root,possible=study_root(query)
    if not root:return {"study":None,"studies":[],"workloads":[],"providers":[],"policies":[],"sessions":[]}
    if root.name==INTERLEAVED:return interleaved(read,root,possible,query)
    protocol=read(root/"protocol.json",{})
    aggregate=read(root/"summary.json",{}).get("aggregate",{})
    supplement=None
    if STUDIES[root.name]=="codex_supplement":
        contract=read(root/"supplemental-protocol.json",{})
        supplement={k:contract.get(k) for k in ("registered_new_sessions","slots","policies","paired_full_study")}
        supplement["previously_sealed_full_sessions"]=len(contract.get("previously_sealed_full",{}))
    probe=[{k:r.get(k) for k in ("provider","status","success")} for r in read(root/"transport-health.json",[]) if isinstance(r,dict)]
    dimensions=[query.get(k,[None])[0] for k in ("workload","provider","policy")]
    sessions=[];workloads=set(protocol.get("workloads",[]));providers=set();policies=set()
    if (root/"sessions").is_symlink():raise ValueError("untrusted session directory")
    for path in sorted((root/"sessions").glob("*")):
        m=SESSION.fullmatch(path.name)
        if not m or path.is_symlink() or not path.is_dir():continue
        provider,workload,policy,sid=m.groups();workloads.add(workload);providers.add(provider);policies.add(policy)
        if any(v and v!=actual for v,actual in zip(dimensions,(workload,provider,policy))):continue
        result=read(path/"result.json",{})
        points=[];wall=0;has_l1=False
        slots=sorted((x for x in path.glob("slot-*") if x.is_dir() and not x.is_symlink() and x.name[5:].isdigit()),key=lambda x:int(x.name[5:]))
        for folder in slots:
            r=read(folder/"result.json",{})
            if not r:continue
            wall+=number(r.get("elapsed_s")) or 0
            pred=r.get("prediction",{});plan=read(folder/"plan.json",{})
            reason,source=select_reason(pred,plan)
            calls={}
            for role in ("planner","coder"):
                meta=read(folder/(role+".json"),{})
                if meta:calls[role]={k:meta[k] for k in ("provider","requested_alias","actual_model","ok","error_class","inference_s") if k in meta}
            obs=[{k:o[k] for k in ("correct","cycles","compiled","level","artifact","counters") if k in o}
                 for o in r.get("observations",[]) if isinstance(o,dict)]
            has_l1|=bool(r.get("state_sha") and any(o.get("level")=="L1" and o.get("correct") is True for o in obs))
            best=number(r.get("running_best_L1_speedup")) if supplement is None or has_l1 else None
            points.append({"slot":r["slot"],"status":r["status"],"elapsed_s":wall,"eval_s":number(r.get("cumulative_eval_s")),
                           "best_l1_speedup":best,"model_s":number(r.get("inference_s")),
                           "reasoning_summary":reason,"summary_source":source,"calls":calls,"observations":obs,
                           "prediction":{"counter":pred.get("counter") or plan.get("expected_counter"),"direction":pred.get("direction") or plan.get("direction")},"direction_correct":r.get("direction_correct"),
                           "layer":plan.get("layer"),"candidate_sha":r.get("state_sha"),"parent_sha":r.get("parent_sha"),
                           "artifact":str((folder/"result.json").relative_to(root))})
        group=aggregate.get(provider,{}).get(policy,{})
        has_patch=any(p["candidate_sha"] for p in points)
        estimable=has_patch and group.get("strategy_effect_estimable",True)
        failures=Counter(m["error_class"] for p in points for m in p["calls"].values() if m.get("error_class"))
        if not estimable:
            for p in points:p["best_l1_speedup"]=None
        sessions.append({"id":path.name,"workload":workload,"provider":provider,"policy":policy,"session":int(sid),"points":points,
                         "estimable":estimable,"error_counts":dict(failures),"finished":bool(result),
                         "holdout_speedup":number(result.get("holdout_speedup")) if estimable else None,
                         "session_wall_s":number(result.get("end_to_end_s")),"winner_sha":result.get("winner") if estimable else None,
                         "holdout_evidence":result.get("holdout_winner",{}).get("artifact") if estimable else None,
                         "holdout_ref":result.get("holdout_base",{}).get("artifact")})
    return clean({"study":root.name,"phase":STUDIES[root.name],"studies":[p.name for p in possible],"workloads":sorted(workloads),"providers":sorted(providers),"postrun_transport_probes":probe,"supplement":supplement,
                  "policies":sorted(policies),"planned_slots":protocol.get("slots_per_session"),
                  "shapes":protocol.get("shapes",{}),"sessions":sessions})

def session_key(row):
    return tuple(row[k] for k in ("provider","workload","policy","session"))


def interleaved(read,root,possible,query):
    protocol=read(root/"protocol.json",{})
    summary=read(root/"summary.json",{})
    curves=defaultdict(list)
    for row in read(root/"curves.json",[]):
        if row.get("fidelity")=="L1":
            curves[session_key(row)].append(row)
    final={session_key(r):r for r in read(root/"sessions.json",[])}
    families=list(protocol.get("families",{}))
    workloads=protocol.get("workloads",[])
    policies=protocol.get("policies",[])
    wanted={k:q[0] for k,q in query.items() if k in ("provider","workload","policy","session") and q}
    sessions=[]
    for key in product(families,workloads,policies,range(len(protocol.get("session_seeds",[])))):
        provider,workload,policy,sid=key
        tag=f"{provider}-{workload}-{policy}-s{sid}"
        labels=dict(provider=provider,workload=workload,policy=policy,session=sid)
        if any(str(labels[k])!=str(v) for k,v in wanted.items()):continue
        if not SESSION.fullmatch(tag):raise ValueError("invalid registered session")
        path=root/"sessions"/tag
        if path.is_symlink() or path.parent.is_symlink():raise ValueError("untrusted session path")
        points=[]
        for curve in sorted(curves[key],key=lambda c:c["slot"]):
            slot=curve["slot"]
            if type(slot) is not int or not 1<=slot<=protocol["slots_per_session"]:raise ValueError("invalid slot")
            folder=path/f"slot-{slot}"
            if folder.is_symlink():raise ValueError("untrusted slot path")
            r=read(folder/"result.json",{})
            pred=r.get("prediction",{});plan=read(folder/"plan.json",{})
            reason,source=select_reason(pred,plan)
            calls={}
            for role in ("planner","coder"):
                meta=read(folder/(role+".json"),{})
                if meta:calls[role]={k:meta[k] for k in ("provider","requested_model","actual_model","ok","error_class","inference_s") if k in meta}
            points.append({"slot":slot,"status":curve["status"],"origin":curve.get("origin"),
                "elapsed_s":number(curve.get("active_wall_s")),"eval_s":number(curve.get("logical_eval_s")),
                "best_l1_speedup":number(curve.get("best_speedup")),"model_s":number(r.get("inference_s")),
                "calls":calls,"reasoning_summary":reason,"summary_source":source,
                "observations":[{k:o[k] for k in ("correct","cycles","compiled","level","artifact","counters") if k in o} for o in r.get("observations",[])],
                "prediction":{"counter":pred.get("counter") or plan.get("expected_counter"),"direction":pred.get("direction") or plan.get("direction")},
                "direction_correct":r.get("direction_correct"),"layer":r.get("changed_layer") or r.get("planned_layer") or plan.get("layer"),
                "composition":{k:r[k] for k in ("axis_parents","source_slots","projected_axes","both_projections_positive") if k in r},
                "candidate_sha":r.get("state_sha"),"parent_sha":r.get("parent_sha"),"artifact":f"sessions/{tag}/slot-{slot}/result.json"})
        result=final.get(key,{})
        seal=read(path/"holdout-seal.json",{})
        valid=any(p["status"]=="valid" and p["origin"]=="open_model" for p in points)
        sessions.append({**labels,"id":tag,"points":points,"estimable":result.get("eligible_model_session",valid),
            "finished":bool(result),"sealed":bool(seal),"seal_artifact":f"sessions/{tag}/holdout-seal.json" if seal else None,
            "error_counts":dict(Counter(m["error_class"] for p in points for m in p["calls"].values() if m.get("error_class"))),
            "winner_sha":seal.get("winner"),"holdout_speedup":number(result.get("L3_speedup")),
            "holdout_evidence":result.get("L3_winner"),"holdout_ref":result.get("L3_baseline"),"session_wall_s":number(result.get("slot_work_s"))})
    return clean({"study":root.name,"phase":STUDIES[root.name],"studies":[p.name for p in possible],
        "providers":families,"workloads":workloads,"policies":policies,"planned_slots":protocol.get("slots_per_session"),
        "sessions":sessions,"shapes":{},"supplement":None,"postrun_transport_probes":[],
        "coverage":{k:summary.get(k) for k in ("planned_sessions","planned_slots","completed_slots","closed_sessions")}})
