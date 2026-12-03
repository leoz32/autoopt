"""Preregistered, round-robin, three-family open policy comparison on real CycleSim."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

from . import exp5 as previous
from . import exp8_native as native
from . import providers
from .adapters import sim_suite as sim
from .schemas import digest, save

OUT = native.OUT
FAMILIES = ("opencode_glm", "opencode_deepseek", "codex_cli")
POLICIES = ("vanilla_reactive", "single_layer", "autoopt_full")
SEEDS = (104729, 130363, 155921)
SLOTS = 6
CONCURRENCY = 4
TIMEOUT = 90


def sched(round_no):
    # Rotate policies and family order within each shared workload/seed block.
    pairs = [(w,s) for s in range(len(SEEDS)) for w in sim.WORKLOADS]
    random.Random(90317 + round_no).shuffle(pairs)
    for i,(w,s) in enumerate(pairs):
        for j in range(3):
            for k in range(3):
                yield FAMILIES[(i+j+k+round_no)%3], w, POLICIES[(j+i+round_no)%3], s


def tag(family, w, policy, sid):
    return f"{family}-{w}-{policy}-s{sid}"


def registered(path, value):
    canonical = json.loads(json.dumps(value))
    if path.is_file() and native.read(path) != canonical:
        raise ValueError("registered design drift: " + path.name)
    if not path.is_file():
        save(path, value)


def protocol():
    native.install_shapes()
    pf = {k:providers.config(k)["model"] or os.getenv("AUTOOPT_CODEX_MODEL","gpt-6.2-sol") for k in FAMILIES}
    plan = {"study":native.STUDY,"version":1,"families":pf,"roles":"same family for planner and coder",
            "policies":POLICIES,"workloads":sim.WORKLOADS,"session_seeds":SEEDS,"planned_sessions":108,"planned_slots":648,
            "slots_per_session":6,"within_family_concurrency":CONCURRENCY,"shape":native.shapes(),"architecture":sim.DOMAIN,
            "resource":"fixed 16 SM, 64 KiB combined per-SM shared memory + L1; unchanged timing pipeline",
            "start":"Independent sessions; c2 cold, packed, cold by seed index; identical start by model and policy within each seed. Other workloads start at the same FP32 controls. The public search seed identifies independent requests; provider sampling need not be deterministic.",
            "allocation":"All providers and policies rotate within the same workload/seed block. Each family has its own equally sized executor. Global per-slot barrier: no session begins slot n+1 until all sessions have completed n.",
            "budget":"One fresh planner and at most one coder per candidate slot; provider may repair JSON within its original deadline. Any dispatch failure, unchanged edit, invalid proposal or wrong output consumes the seat. No outcome-based retries.",
            "deadline_s":TIMEOUT,"current_context":"Same complete parent source, real counters, launch and hardware in all arms. Reactive history shows scores/status/errors. Single-layer freezes architecture. Full retains conditional counter feedback.",
            "full_policy":"At least two costed falsifiable open hypotheses per planner request. Rank expected savings f*(1-1/s) per clamped reported L1 cost. Initially seek one working proposal per single layer: if the survivor set includes an unexamined single axis, select the best such alternative until both axes have an actual valid trial. Subsequently rank all admissible layers. No concrete code/knob options beyond valid architecture domains are provided.",
            "automatic_composition":"Only this session's accepted L1 observations. A program-only or architecture-only edit must improve on its actual parent. At the next available slot, form the closest-to-best as-yet-untested pair ordered by the product of observed gains, with stable hashes breaking ties. Project each full axis state independently onto the initial common baseline, even when its original parent was joint or different. Both projections must independently pass L0/L1 and improve common-baseline L1 cycles. Only then physically test the joint in the same slot. Validation failures consume the slot. Never add an unseen candidate after slot six. Mandatory positive composition has one of two selection seats.",
            "costs":"Cross-parent verification is a fixed allowance of up to two auxiliary L0/L1 projections in an automatic slot, outside candidate seats; these costs and all validation costs are reported separately. No extra model inference in that slot. Physical evidence reused via binary/ABI+oracle/input+runtime+launch+knob key. Reused decisions still consume logical slots.",
            "selection":"Baseline and at most two unique valid L1 states promoted to enlarged L2, plus non-selecting four-cell L2 attribution for a joint winner/automatic proposal if possible. Freeze lowest correct L2, breaking ties in favor of baseline, before opening distinct L3. A failed holdout is reported, never reselected.",
            "stats":"Mean, median, min/max, geometric mean over correctly evaluated holdouts; valid baseline retention is 1, arms with no valid proposals marked unestimable; direction denominator is valid measured named-counter prediction (unchanged is a miss); conditional compile and per-slot rates both retained.",
            "trusted_native_runtime":native.cache.runtime(),"inputs":{w:{str(n):{l:native.cache.inputs(w,n,l) for l in native.shapes()[w]}
                 for n in (range(2) if w=="c2_cnn" else range(1))} for w in sim.WORKLOADS},
            "source_sha":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(native.__file__),Path(previous.__file__),Path(native.cache.__file__)]}}
    registered(OUT/"protocol.json",plan)
    registered(OUT/"schedule.json",[{"slot":r,"ordinal":i,"session":tag(*a)} for r in range(1,SLOTS+1) for i,a in enumerate(sched(r))])
    return plan


def call(family, request, path):
    if path.exists():
        raise RuntimeError("a dispatched model call cannot be repeated")
    start = time.monotonic()
    record={"provider":family,"requested_model":providers.config(family)["model"] or os.getenv("AUTOOPT_CODEX_MODEL","gpt-6.2-sol"),
            "request_sha":digest(request),"start":time.time(),"limit_s":TIMEOUT}
    try:
        answer, meta = providers.invoke(family,request,TIMEOUT-0.5)
        if time.monotonic()-start > TIMEOUT:
            raise TimeoutError("model exceeded wall deadline")
        record.update(ok=True,actual_model=meta.get("model"),format_repair=meta.get("format_retry",0))
        save(path.with_name(path.stem+"-reply.json"),previous.public_reply(answer))
    except Exception as exc:
        answer=None
        record.update(ok=False,error_class=type(exc).__name__,http_status=getattr(exc,"code",None))
    record["inference_s"]=time.monotonic()-start
    save(path,record)
    return answer,record


def observations(w,sid,state,levels):
    rows = []
    for level in levels:
        obs = native.measure(w,sid,level,state)
        rows.append(obs)
        if not obs["correct"]:
            break
    return rows


def history_view(row,policy):
    desc=previous.describe(row,policy)
    if policy!="vanilla_reactive" and row.get("changed_layer"):
        desc["changed_layer"]=row["changed_layer"]
    return desc


def select_pair(base, history):
    evidence = {"program":{}, "architecture":{}}
    tested_pairs=set()
    seen={digest(base)}
    for row in history:
        if row.get("pair_id"):
            tested_pairs.add(row["pair_id"])
        if row.get("state_sha"):
            seen.add(row["state_sha"])
        axis=row.get("changed_layer")
        if row["status"]!="valid" or axis not in evidence or row["parent_cycles"]<=row["observations"][-1]["cycles"]:
            continue
        state=native.state(row["state_sha"])
        projection={**state,"knobs":base["knobs"]} if axis=="program" else {**base,"knobs":state["knobs"]}
        if projection==base:
            continue
        projected=digest(projection)
        gain=row["parent_cycles"]/row["observations"][-1]["cycles"]
        item={"state":projection,"source":row["state_sha"],"parent":row["parent_sha"],"gain":gain,"slot":row["slot"]}
        if projected not in evidence[axis] or evidence[axis][projected]["gain"]<gain:
            evidence[axis][projected]=item
    options=[]
    for sk,sw in evidence["program"].items():
        for ak,hw in evidence["architecture"].items():
            key=digest([sk,ak]);joint={**sw["state"],"knobs":hw["state"]["knobs"]}
            if key not in tested_pairs and digest(joint) not in seen:
                options.append((-(sw["gain"]*hw["gain"]),key,sw,hw,joint))
    return min(options,key=lambda x:(x[0],x[1])) if options else None


def result_rows(path):
    return [native.read(p) for p in sorted(path.glob("slot-*/result.json"))]


def status_failure(row,message):
    row["error"]=sim.clean(str(message))


def slot(args, number):
    family,w,policy,sid=args
    path=OUT/"sessions"/tag(*args)
    loc=path/f"slot-{number}"; loc.mkdir(parents=True,exist_ok=True)
    with (loc/"lock").open("a") as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if (loc/"result.json").exists():
            return native.read(loc/"result.json")
        hist=result_rows(path)
        if (loc/"dispatch.json").exists():
            start=native.read(loc/"dispatch.json")["time"]
            cached=[native.read(p) for p in (loc/"planner.json",loc/"coder.json") if p.is_file()]
            row={"slot":number,"status":"interrupted_after_dispatch","origin":"open_model","start":start,
                 "inference_s":sum(c["inference_s"] for c in cached),"observations":[],"axis_validations":[],
                 "charged_eval_s":0,"axis_audit_charged_eval_s":0,"elapsed_s":sum(c["inference_s"] for c in cached),
                 "running_best_L1_speedup":hist[-1]["running_best_L1_speedup"] if hist else 1.0,
                 "error":"prior dispatch incomplete, seat retained without another model request"}
            save(loc/"result.json",row)
            return row
        if len(hist)!=number-1:
            raise ValueError("slot sequence is incomplete")
        base=native.seed(w,sid);bk=native.snapshot(base)
        baseline=native.measure(w,sid,"L1",base)
        if not baseline["correct"]:
            raise ValueError("invalid baseline "+w)
        ranked=[(baseline["cycles"],bk,baseline)]
        for r in hist:
            if r["status"]=="valid":
                ob=r["observations"][-1];ranked.append((ob["cycles"],r["state_sha"],ob))
        parent_cycles,pk,prior=min(ranked,key=lambda v:(v[0],v[1]!=bk,v[1]))
        parent=native.state(pk)
        row={"slot":number,"origin":"open_model","status":"planner_failed","parent_sha":pk,"parent_cycles":parent_cycles,
             "inference_s":0,"observations":[],"axis_validations":[],"start":time.time(),"charged_eval_s":0,"measured_eval_wall_s":0}
        save(loc/"dispatch.json",{"time":row["start"],"slot":number,"session":tag(*args)})
        t=time.monotonic()
        auto=select_pair(base,hist) if policy=="autoopt_full" else None
        candidate=None; plan={}
        if auto:
            _,pair,sw,hw,joined=auto
            row.update(origin="automatic_composition",pair_id=pair,axis_parents=[sw["parent"],hw["parent"]],
                       source_arms=[sw["source"],hw["source"]],projected_axes=[digest(sw["state"]),digest(hw["state"])],
                       source_slots=[sw["slot"],hw["slot"]],parent_sha=bk,parent_cycles=baseline["cycles"],status="axis_revalidation_failed")
            trial_start=time.monotonic()
            for axis in (sw,hw):
                row["axis_validations"].append(observations(w,sid,axis["state"],("L0","L1")))
            row["measured_eval_wall_s"]+=time.monotonic()-trial_start
            passed=all(len(g)==2 and g[-1]["correct"] and g[-1]["cycles"]<baseline["cycles"] for g in row["axis_validations"])
            if passed:
                parent,prior=base,baseline;candidate=joined
                plan={"layer":"joint","mechanism":"verified_positive_axes","hypothesis":"independently verified axes reduce cycles together",
                      "expected_counter":"cycles","direction":"down"}
            row["both_projections_positive"]=passed
        else:
            public={"workload":w,"operation":sim.SPECS[w],"session_seed":SEEDS[sid],"slot":number,"max_slots":SLOTS,
                    "learning_rule":previous.RULES,"current_source":parent["source"],"parent_knobs":parent["knobs"],"parent_block":parent["block"],
                    "parent_cycles":parent_cycles,"current_counters":prior["counters"],"shape_L1":sim.SHAPES[w]["L1"],
                    "observed_parent_evaluator_s":prior["eval_s"],"history":[history_view(r,policy) for r in hist],
                    "allowed_layers":["program"] if policy=="single_layer" else ["program","architecture","joint"],
                    "registered_counters":previous.COUNTERS}
            if policy!="single_layer":
                public["legal_architecture_values"]=sim.DOMAIN
            fields={"layer":"one allowed layer","mechanism":"short name","hypothesis":"testable prediction","expected_counter":"one registered counter","direction":"up or down"}
            if policy=="autoopt_full":
                fields.update(f="fraction of current time 0 < f <= 1",local_speedup="number >1",cost_s="estimated positive evaluation seconds",falsification="measurable predicate")
                target={"alternatives":[fields]}
                instruction="Give 2 to 4 concrete, independent program/architecture or joint plans, including both single layers when reasonable. The controller costs and selects the proposal, giving an initial exploration opportunity to untested layers."
            else:
                target=fields;instruction="Choose a single plausible open intervention from the allowed layers using the current source and counters."
            draft,meta=call(family,{**public,"instruction":instruction+" Return JSON with a brief public rationale only.","required_json":target},loc/"planner.json")
            row["inference_s"]+=meta["inference_s"]
            if draft is not None:
                try:
                    if policy=="autoopt_full":
                        plan,audit=previous.rank_plans(draft,prior,pk,hist)
                        tried={r.get("changed_layer") for r in hist if r["status"]=="valid"}
                        unused=[a for a in audit["alternatives"] if not a["eliminated"] and a["layer"] in ({"program","architecture"}-tried)]
                        if unused:
                            plan=max(unused,key=lambda v:v["score"])
                        audit.update(selected=plan,unexamined_axes=sorted({"program","architecture"}-tried))
                        save(loc/"ranked-plans.json",audit)
                    else:
                        plan={k:str(draft.get(k,"")) for k in fields}
                        if policy=="single_layer":
                            plan["layer"]="program"
                    save(loc/"plan.json",plan)
                    row.update(status="coder_failed",mechanism=plan["mechanism"],planned_layer=plan["layer"])
                    req={**public,"plan":plan,"instruction":"Implement the plan as an NTCC source edit, launch change and/or architecture change allowed by this arm. Do not rewrite host code. Only include applicable fields; omit empty/unchanged fields. Return JSON only.",
                         "allowed_output":{"edits":[{"old":"exact source substring","new":"replacement"}],"source":"optional complete replacement instead of edits","block":"optional [x,y]","knobs":"optional changed knobs object","hypothesis":"short","expected_counter":"one registered name","direction":"up or down"}}
                    answer,meta=call(family,req,loc/"coder.json");row["inference_s"]+=meta["inference_s"]
                    if answer is not None:
                        row["first_static_pass"]=False;row["status"]="static_rejection"
                        candidate=sim.patch(parent,answer,w,policy)
                        if policy=="autoopt_full" and previous.axis_name(parent,candidate)!=plan["layer"]:
                            candidate=None;raise ValueError("generated patch disagrees with selected layer")
                        if policy!="autoopt_full":
                            for field in ("expected_counter","direction"):
                                if answer.get(field):
                                    plan[field]=answer[field]
                except (TypeError,ValueError,KeyError) as error:
                    if row["status"]=="planner_failed":
                        row["status"]="planner_contract_rejection"
                    status_failure(row,error)
        if candidate is not None:
            key=native.snapshot(candidate)
            row.update(first_static_pass=True,state_sha=key,changed_layer=previous.axis_name(parent,candidate),
                       prediction={"counter":plan.get("expected_counter"),"direction":plan.get("direction")},mechanism=plan.get("mechanism"))
            if key==bk or any(r.get("state_sha")==key for r in hist):
                row["status"]="logical_duplicate"
            else:
                trial_start=time.monotonic()
                group=observations(w,sid,candidate,("L0","L1"))
                row["measured_eval_wall_s"]+=time.monotonic()-trial_start
                row.update(observations=group,first_compile_pass=group[0].get("compiled"))
                last=group[-1]
                if len(group)!=2 or not last["correct"]:
                    row["status"]="measurement_failed";row["error"]=last.get("error","measurement failed")
                else:
                    row["status"]="valid"
                    name=plan.get("expected_counter");direction=str(plan.get("direction")).lower()
                    if name in prior["counters"] and direction in ("up","down","increase","decrease","lower","higher"):
                        before,after=prior["counters"][name],last["counters"][name]
                        hit=after>before if direction in ("up","increase","higher") else after<before
                        row.update(direction_correct=hit,counter_falsified=not hit,feedback={"before":before,"after":after,"counter":name,"direction_correct":hit})
                    ranked.append((last["cycles"],key,last))
        row["charged_eval_s"]=sum(o["eval_s"] for o in row["observations"])
        row["axis_audit_charged_eval_s"]=sum(o["eval_s"] for g in row["axis_validations"] for o in g)
        row["elapsed_s"]=time.monotonic()-t;row["running_best_L1_speedup"]=baseline["cycles"]/min(v[0] for v in ranked)
        save(loc/"result.json",row)
        return row


def finalize(args):
    family,w,policy,sid=args
    path=OUT/"sessions"/tag(*args)
    file=path/"result.json"
    if file.is_file():
        return native.read(file)
    rows=result_rows(path)
    if [r["slot"] for r in rows]!=list(range(1,SLOTS+1)):
        raise ValueError("six complete decisions are required before opening validation")
    base=native.seed(w,sid);bk=native.snapshot(base);baseline=native.measure(w,sid,"L1",base)
    passed={r["state_sha"]:r for r in rows if r["status"]=="valid"}
    shortlist=sorted(passed,key=lambda k:(passed[k]["observations"][-1]["cycles"],k))
    automatic=[k for k in shortlist if passed[k]["origin"]=="automatic_composition" and passed[k]["observations"][-1]["cycles"]<baseline["cycles"]]
    order=automatic[:1]+[k for k in shortlist if k not in automatic[:1]]
    nominated=order[:2]
    joined=next((k for k in automatic if previous.axis_name(base,native.state(k))=="joint"),None)
    if joined is None:
        joined=next((k for k in order if previous.axis_name(base,native.state(k))=="joint"),None)
    labels={}
    if joined:
        state=native.state(joined)
        labels={"00":base,"10":{**state,"knobs":base["knobs"]},"01":{**base,"knobs":state["knobs"]},"11":state}
    else:
        sw=next((native.state(k) for k in order if previous.axis_name(base,native.state(k))=="program"),None)
        hw=next((native.state(k) for k in order if previous.axis_name(base,native.state(k))=="architecture"),None)
        if sw is not None and hw is not None:
            labels={"00":base,"10":sw,"01":hw,"11":{**sw,"knobs":hw["knobs"]}}
    cells={k:native.measure(w,sid,"L2",st) for k,st in labels.items()}
    good=bool(cells) and all(o["correct"] for o in cells.values())
    factorial={"available":bool(cells),"correct":good,"cells":{k:{"cycles":o.get("cycles"),"artifact":o["artifact"],"correct":o["correct"]} for k,o in cells.items()},
               "automatic":bool(joined and joined in automatic),"selection_eligible":bool(joined and joined in nominated),
               "interaction_savings_cycles":cells["10"]["cycles"]+cells["01"]["cycles"]-cells["00"]["cycles"]-cells["11"]["cycles"] if good else None}
    save(path/"preseal-factorial.json",factorial)
    valid={k:native.measure(w,sid,"L2",native.state(k)) for k in [bk,*nominated]}
    good_keys=[k for k,o in valid.items() if o["correct"]]
    if bk not in good_keys:
        raise ValueError("registered native baseline failed L2: "+w)
    win=min(good_keys,key=lambda k:(valid[k]["cycles"],k!=bk,k))
    seal={"baseline":bk,"winner":win,"selection_L2_seats":nominated,"selected_by":"lowest correct L2 cycles; baseline ties first",
          "evidence":{k:v["artifact"] for k,v in valid.items()},"holdout_shape":sim.SHAPES[w]["L3"]}
    registered(path/"holdout-seal.json",seal)
    original=native.measure(w,sid,"L3",base)
    held=original if win==bk else native.measure(w,sid,"L3",native.state(win))
    ratio=original["cycles"]/held["cycles"] if (held["correct"] and original["correct"]) else None
    result={"provider":family,"workload":w,"policy":policy,"session":sid,"session_seed":SEEDS[sid],"slots":len(rows),"baseline":bk,"winner":win,
            "eligible_model_session":any(r["status"]=="valid" and r["origin"]=="open_model" for r in rows),"L3_speedup":ratio,
            "L2_by_candidate":{k:v["artifact"] for k,v in valid.items()},"L3_baseline":original["artifact"],"L3_winner":held["artifact"],
            "L3_baseline_cycles":original.get("cycles"),"L3_winner_cycles":held.get("cycles"),"factorial":factorial,
            "model_s":sum(r["inference_s"] for r in rows),"slot_work_s":sum(r["elapsed_s"] for r in rows),
            "screening_charged_s":sum(r["charged_eval_s"] for r in rows),"projection_charged_s":sum(r["axis_audit_charged_eval_s"] for r in rows),
            "distinct_validation_charged_s":sum(o["eval_s"] for o in {o["physical_key"]:o for o in [*cells.values(),*valid.values(),original,held]}.values()),
            "closed":time.time(),"first_dispatch":rows[0]["start"]}
    save(file,result)
    return result


def execute_slot(args,r):
    with providers.conversation("exp8-"+tag(*args)):
        return slot(args,r)


def run():
    protocol()
    native.install_shapes()
    with (OUT/"campaign.lock").open("a") as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ExitStack() as stack:
            pools={f:stack.enter_context(ThreadPoolExecutor(max_workers=CONCURRENCY)) for f in FAMILIES}
            for r in range(1,SLOTS+1):
                if all((OUT/"sessions"/tag(*args)/f"slot-{r}"/"result.json").exists() for args in sched(r)):
                    continue
                futures={pools[args[0]].submit(execute_slot,args,r):args for args in sched(r)}
                for i,f in enumerate(as_completed(futures),1):
                    f.result()
                    if i%12==0:
                        print("slot round",r,"completed",i,"of",len(futures),flush=True)
                save(OUT/f"round-{r}.json",{"slot":r,"finished":time.time(),"sessions":len(futures)})
        with ThreadPoolExecutor(max_workers=7) as pool:
            list(pool.map(finalize,sched(SLOTS)))
        return summarize()


def summarize():
    sessions=[]; curves=[]; all_rows=[]; factors=[]
    for args in sched(1):
        family,w,policy,sid=args
        root=OUT/"sessions"/tag(*args)
        labels={"provider":family,"workload":w,"policy":policy,"session":sid}
        history=result_rows(root);tc=tp=tm=tw=0
        for row in history:
            tm+=row["inference_s"]; tc+=row["charged_eval_s"];tp+=row["axis_audit_charged_eval_s"];tw+=row["elapsed_s"]
            all_rows.append({**labels,**row})
            curves.append({**labels,"slot":row["slot"],"fidelity":"L1","status":row["status"],"origin":row["origin"],
                           "best_speedup":row["running_best_L1_speedup"],"inference_s":tm,"logical_eval_s":tc+tp,"projection_eval_s":tp,"active_wall_s":tw})
        if not (root/"result.json").is_file():
            continue
        rs=native.read(root/"result.json")
        compact={k:v for k,v in rs.items() if k!="factorial"}
        compact["artifact"]="sessions/"+tag(*args)+"/result.json"
        sessions.append(compact)
        if rs["factorial"]["available"]:
            factors.append({**labels,**rs["factorial"]})
        curves.append({**labels,"slot":None,"fidelity":"L3","sealed_speedup":rs["L3_speedup"],"cycles":rs["L3_winner_cycles"]})
    def group(xs,rows):
        v=[s["L3_speedup"] for s in xs if s["L3_speedup"] is not None]
        called=[r for r in rows if r["origin"]=="open_model"];real=[r for r in called if r.get("direction_correct") is not None]
        ratios={k:(f(v) if v else None) for k,f in [("mean",statistics.mean),("median",statistics.median),("min",min),("max",max),("geomean",statistics.geometric_mean)]}
        effective=sum(s["eligible_model_session"] for s in xs)
        return {"sessions":len(xs),"evaluable_sessions":effective,"unestimable":bool(xs and not effective),
                "completed_holdouts":len(v),"failed_holdouts":len(xs)-len(v),"holdout_speedup":ratios,
                "slots":len(rows),"status":dict(Counter(r["status"] for r in rows)),
                "model_first_compile_pass":sum(r.get("first_compile_pass") is True for r in called),"model_first_compile_tested":sum(r.get("first_compile_pass") is not None for r in called),
                "model_first_static_pass":sum(r.get("first_static_pass") is True for r in called),"model_slots":len(called),
                "model_direction_hits":sum(r["direction_correct"] for r in real),"model_direction_tested":len(real),
                "model_direction_unchanged":sum(r["feedback"]["before"]==r["feedback"]["after"] for r in real),
                "automatic_triggered":sum(r["origin"]=="automatic_composition" for r in rows),
                "automatic_joint_measured":sum(r["origin"]=="automatic_composition" and bool(r["observations"]) for r in rows),
                "different_parent_triggers":sum(r["origin"]=="automatic_composition" and len(set(r["axis_parents"]))>1 for r in rows),
                "closed_session_model_s":sum(s["model_s"] for s in xs),"closed_session_active_wall_s":sum(s["slot_work_s"] for s in xs),
                "closed_session_wall_excluding_model_s":sum(s["slot_work_s"]-s["model_s"] for s in xs),
                "projection_eval_s":sum(r["axis_audit_charged_eval_s"] for r in rows)}
    by=[]
    for f in FAMILIES:
        for p in POLICIES:
            for w in (*sim.WORKLOADS,None):
                def matches(r):
                    return r["provider"]==f and r["policy"]==p and (w is None or r["workload"]==w)
                by.append({"provider":f,"policy":p,"workload":w,**group(list(filter(matches,sessions)),list(filter(matches,all_rows)))})
    calls=[native.read(x) for role in ("planner","coder") for x in (OUT/"sessions").glob(f"*/slot-*/{role}.json")]
    stats={f:{"attempts":len(ys),"returned":sum(x["ok"] for x in ys),"http_failures":dict(Counter(str(x["http_status"]) for x in ys if x.get("http_status"))),
              "error_classes":dict(Counter(x["error_class"] for x in ys if not x["ok"])),"actual_models":dict(Counter(x.get("actual_model") for x in ys if x["ok"]))}
           for f in FAMILIES if (ys:=[c for c in calls if c["provider"]==f])}
    snapshot={"study":native.STUDY,"planned_sessions":108,"planned_slots":648,"closed_sessions":len(sessions),"completed_slots":len(all_rows),"group_statistics":by,
              "provider_calls":stats,"automatic_factorials":sum(r["automatic"] for r in factors),"factorials":"factorials.json",
              "curves":"curves.json","sessions":"sessions.json","protocol":"protocol.json","schedule":"schedule.json"}
    save(OUT/"curves.json",curves);save(OUT/"factorials.json",factors);save(OUT/"sessions.json",sessions)
    save(OUT/"summary.json",snapshot)
    return snapshot


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--register",action="store_true")
    parser.add_argument("--summarize",action="store_true")
    args=parser.parse_args()
    if args.register:
        print(json.dumps({"planned_slots":protocol()["planned_slots"]}))
    elif args.summarize:
        r=summarize();print(r["closed_sessions"],r["completed_slots"])
    else:
        r=run();print(r["closed_sessions"],r["completed_slots"])
