"""Reconstruct interleaving, compile-key reuse, model errors and automatic factorials without new calls."""
from collections import Counter, defaultdict
import json

from . import exp8
from .exp8_native import OUT, read
from .schemas import save


def audit():
    protocol=read(OUT/"protocol.json")
    schedule=read(OUT/"schedule.json")
    registered={exp8.tag(*v):v for v in exp8.sched(1)}
    windows=defaultdict(list)
    observed_keys=defaultdict(list)
    calls=Counter()
    call_costs=defaultdict(list)
    round_calls=defaultdict(list)
    completed_times=[]
    missing_valid=defaultdict(Counter)
    study_errors=[]
    automatic=[]
    opportunities=Counter()
    complete_full_axis_status=defaultdict(Counter)
    planning=Counter()
    by_input={}
    for p in (OUT/"measurements").glob("*.json"):
        d=read(p)
        by_input[d["workload"],d["input_layout"],d["level"],d["state_sha"]]=d["artifact"]
        if d.get("execution_key"):
            observed_keys[d["execution_key"]].append(d)
    for name,(model,w,policy,sid) in registered.items():
        session=OUT/"sessions"/name
        results=exp8.result_rows(session)
        if policy=="autoopt_full" and results and results[0].get("parent_sha"):
            base=exp8.native.state(results[0]["parent_sha"])
            for i,item in enumerate(results):
                expected=bool(exp8.select_pair(base,results[:i]))
                opportunities["evaluated_full_slots"]+=1
                opportunities["eligible_before_slot"]+=expected
                if expected!=(item["origin"]=="automatic_composition") and item["status"]!="interrupted_after_dispatch":
                    study_errors.append(name+": scheduled composition differed from visible historical evidence")
            if len(results)==6:
                opportunities["complete_full_sessions"]+=1
                pending=bool(exp8.select_pair(base,results))
                opportunities["sessions_with_unseen_eligible_pair_after_final_slot"]+=pending
                positive={r["changed_layer"] for r in results if r["status"]=="valid" and r.get("changed_layer") in ("architecture","program")
                          and r["parent_cycles"]>r["observations"][-1]["cycles"]}
                classification="no_positive_single_axis" if not positive else (
                    "only_"+next(iter(positive)) if len(positive)==1 else
                    "unseen_positive_pair_after_six" if pending else "both_axes_all_combinations_already_observed_or_checked")
                complete_full_axis_status[model][classification]+=1
        for row in results:
            n=row["slot"];folder=session/f"slot-{n}"
            pf=folder/"ranked-plans.json"
            if pf.is_file():
                plans=read(pf);a=plans["alternatives"];available=[v for v in a if not v["eliminated"]]
                unexplored=[v for v in available if v["layer"] in plans["unexamined_axes"]]
                exact=all(abs(v["score"] - v["f"]*(1-1/v["local_speedup"])/v["charged_cost_s"])<1e-10 for v in a)
                winner=max(unexplored or available,key=lambda v:v["score"])
                planning["ranked"]+=1;planning["formula_and_choice_match"]+=int(exact and winner==plans["selected"])
                planning["exploration_priority_applicable"]+=bool(unexplored)
                if not exact or winner!=plans["selected"]:
                    study_errors.append(name+": ranking reconstruction mismatch")
            if row["origin"]=="automatic_composition":
                sw,hw=row["axis_validations"]
                verified=all(len(a)==2 and a[-1]["correct"] and a[-1]["cycles"]<row["parent_cycles"] for a in (sw,hw))
                if verified != row["both_projections_positive"]:
                    study_errors.append(name+": projected-axis result mismatch")
                cs={"00":row["parent_cycles"],"10":sw[-1].get("cycles") if len(sw)==2 and sw[-1]["correct"] else None,
                    "01":hw[-1].get("cycles") if len(hw)==2 and hw[-1]["correct"] else None,
                    "11":row["observations"][-1].get("cycles") if row["status"]=="valid" else None}
                if (row["observations"] and not verified) or (folder/"planner.json").exists() or (folder/"coder.json").exists():
                    study_errors.append(name+": invalid automatic slot charge")
                evidence={"00":by_input.get((w,exp8.native.layout(w,sid),"L1",row["parent_sha"])),"10":sw[-1]["artifact"] if len(sw)==2 else None,
                          "01":hw[-1]["artifact"] if len(hw)==2 else None,
                          "11":row["observations"][-1]["artifact"] if row["status"]=="valid" else None}
                interaction=None if any(x is None for x in cs.values()) else cs["10"]+cs["01"]-cs["00"]-cs["11"]
                automatic.append({"session":name,"workload":w,"provider":model,"policy":policy,"slot":n,"fidelity":"L1",
                                  "different_original_parents":len(set(row["axis_parents"]))>1,"source_slots":row["source_slots"],
                                  "both_positive_on_common_baseline":verified,"status":row["status"],"cells_cycles":cs,
                                  "interaction_savings_cycles":interaction,"joint_speedup":cs["00"]/cs["11"] if cs["11"] else None,
                                  "evidence":evidence,"slot_artifact":"sessions/"+name+f"/slot-{n}/result.json"})
            for role in ("planner","coder"):
                f=folder/(role+".json")
                if not f.is_file():
                    continue
                one=read(f);calls[(model,role,"ok" if one["ok"] else str(one.get("http_status") or one.get("error_class")))]+=1
                round_calls[n,model,role].append(one)
                call_costs[model].append((one["inference_s"],one["ok"],one["limit_s"]))
                windows[n,model,policy].append((one["start"],one["start"]+one["inference_s"]))
        closed=session/"result.json"
        if not closed.is_file():
            continue
        rs=read(closed);sf=session/"holdout-seal.json";seal=read(sf)
        for group in ((model,policy),(model,"all_policies"),("all_providers","all_policies")):
            missing_valid[group]["closed_sessions"]+=1
            missing_valid[group]["no_valid_L1_intervention"]+=not any(r["status"]=="valid" for r in results)
            missing_valid[group]["no_valid_model_L1_intervention"]+=not any(r["status"]=="valid" and r["origin"]=="open_model" for r in results)
        span=rs["closed"]-rs["first_dispatch"]
        completed_times.append({"session":name,"provider":model,"policy":policy,"workload":w,
                                "first_dispatch":rs["first_dispatch"],"closed":rs["closed"],"active_model_s":rs["model_s"],
                                "including_validation_and_round_barriers_s":span,"excluding_active_model_s":span-rs["model_s"]})
        valid={k:read(OUT/artifact) for k,artifact in rs["L2_by_candidate"].items()}
        correct=[k for k,o in valid.items() if o["correct"]]
        best=min(correct,key=lambda k:(valid[k]["cycles"],k!=rs["baseline"],k))
        if best!=seal["winner"] or best!=rs["winner"] or len(seal["selection_L2_seats"])>2:
            study_errors.append(name+": L2 winner or seat mismatch")
        hold=read(OUT/rs["L3_winner"]);base=read(OUT/rs["L3_baseline"])
        speed=base["cycles"]/hold["cycles"] if base["correct"] and hold["correct"] else None
        if speed!=rs["L3_speedup"] or hold["state_sha"]!=best:
            study_errors.append(name+": held-out comparison mismatch")
        if sf.stat().st_mtime>closed.stat().st_mtime or len(results)!=6:
            study_errors.append(name+": unexpected publication or budget order")
    for path in (OUT/"patches").glob("*.json"):
        if exp8.digest(read(path))!=path.stem:
            study_errors.append("snapshot differs from source key: "+path.stem)
    for key,obs in observed_keys.items():
        if sum(not d.get("cache_hit",False) for d in obs)>1:
            study_errors.append("multiple native executions for compiled key: "+key)
        if len({(o["correct"],o.get("cycles"),o.get("output_sha")) for o in obs})>1:
            study_errors.append("inconsistent native observations for "+key)
    full=Counter()
    for one in automatic:
        full[one["session"]]+=1
    round_health=[]
    all_cells=[(n,f,role) for n in range(1,7) for f in exp8.FAMILIES for role in ("planner","coder")]
    for n,f,role in all_cells:
        items=round_calls[n,f,role]
        round_health.append({"slot":n,"provider":f,"role":role,"attempted":len(items),"returned":sum(bool(x["ok"]) for x in items),
                             "first_unix":min((x["start"] for x in items),default=None),"last_unix":max((x["start"]+x["inference_s"] for x in items),default=None),
                             "failure_classes":dict(Counter(x["error_class"] for x in items if not x["ok"])),
                             "recorded_http_errors":dict(Counter(str(x["http_status"]) for x in items if x.get("http_status") is not None))})
    intervals=[{"slot":n,"provider":f,"policy":p,"first_start_unix":min(a for a,b in v),"last_finish_unix":max(b for a,b in v),"model_calls":len(v)}
               for (n,f,p),v in sorted(windows.items())]
    report={"registered_schedule_rows":len(schedule),"all_nine_model_policy_arms_in_each_seed_workload_block":all(
            len({(registered[x["session"]][0],registered[x["session"]][2]) for x in schedule[i:i+9]})==9 for i in range(0,len(schedule),9)),
            "open_slots_saved":sum(1 for _ in (OUT/"sessions").glob("*/slot-*/result.json")),"sealed_sessions":sum(1 for _ in (OUT/"sessions").glob("*/result.json")),
            "model_windows":intervals,"round_transport_health":"round-health.json",
            "separate_service_probes":[p for p in ("provider-health-v6.json","cli-health.json","incident-health.json") if (OUT/p).is_file()],
            "probe_accounting":"Stand-alone health probes are excluded from round-health, candidate slots and policy outcomes. The original per-call records preserve error classes and HTTP status only when emitted by the transport.",
            "sessions_without_legal_intervention":[{"provider":k[0],"policy":k[1],**v} for k,v in sorted(missing_valid.items())],"provider_deadlines":{f:{"max_observed_role_s":max(t for t,ok,limit in ds),
              "over_outer_limit":sum(t>limit for t,ok,limit in ds),"success_accepted_above_outer_limit":sum(ok and t>limit for t,ok,limit in ds)}
              for f,ds in call_costs.items()},"session_spans":"session-spans.json",
            "first_dispatch_to_last_closed_s":max(s["closed"] for s in completed_times)-min(s["first_dispatch"] for s in completed_times) if completed_times else None,
            "status_by_role":[{"provider":f,"role":r,"status":s,"n":v} for (f,r,s),v in sorted(calls.items())],
            "compiled_key_count":len(observed_keys),"source_observations_with_compiled_keys":sum(map(len,observed_keys.values())),
            "same_key_sources_more_than_once":sum(len(v)>1 for v in observed_keys.values()),
            "new_native_executions":sum(sum(not d.get("cache_hit",False) for d in ds) for ds in observed_keys.values()),
            "binary_equality_or_seal_violations":study_errors,"trigger_sessions":len(full),"automatic_slots":len(automatic),
            "composition_opportunities":dict(opportunities),"final_full_session_single_axes":{k:dict(v) for k,v in complete_full_axis_status.items()},
            "planning_score_reconstruction":dict(planning),"automatic_L1_factorials":"auto-factorials-L1.json","model_results_scheduled":protocol["planned_sessions"]}
    save(OUT/"round-health.json",round_health);save(OUT/"session-spans.json",completed_times);save(OUT/"auto-factorials-L1.json",automatic);save(OUT/"audit.json",report)
    return report


if __name__=="__main__":
    audited=audit()
    print(json.dumps({k:audited[k] for k in ("open_slots_saved","sealed_sessions","automatic_slots","binary_equality_or_seal_violations")}))
