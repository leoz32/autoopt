"""Run and resume exp7 on a single leased H20, with separate model and physical receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import hashlib
from pathlib import Path
import shlex
import statistics

from . import remote_h20 as remote
from .adapters import h20_suite as h
from .adapters.pa2_native import frozen
from .schemas import digest, folder, save

STUDY=os.environ.get("AUTOOPT_H20_STUDY") or "paper-exp7-h20-live"
OUT=folder(STUDY)
BASE=remote.WORK+("" if STUDY=="paper-exp7-h20-live" else "/replicas/"+OUT.name)+"/suite-exp7"
FAMILIES=("opencode_glm","opencode_deepseek")
PROTOCOL={"version":1,"workloads":["H1","H2","PA2"],"model_families":list(FAMILIES),"logical_slots":6,
          "model_call_limit_per_campaign":12,"policies_H1":["autoopt_full"],"policies_H2":list(h.POLICIES),
          "resource":"one exclusive lease per physical experiment; run serially if only one logical GPU is visible",
          "H1":{"search":[20,500,100],"official":[100,10000,1000],"validation":"top two available L1 candidates per campaign; L2 ABBA, both paired ratios above one",
                "final":"single preregistered standard ABBA block for globally sealed best vs default; no repeat scoring",
                "oracle":"100000 finite bitwise float32 logits on canonical submission, exact 10000 guide predictions"},
          "H2":{"L0":[33,65,7],"L1":[2048,1025,13],"L2":[4096,1537,29],"L3":[8192,2049,71],
                "metric":"median full request in milliseconds; GPU event sum separately; all elements independently checked",
                "final":"same L3 ABBA and seeds per policy, includes preparation, H2D, compute, D2H, final synchronization"},
          "PA2":{"worker_timeout_s":120,"official_scope":"one restored native detail router worker, geometry multiset versus CPU",
                 "selection":"equal one promotion per strategy, before sealed validation; process and worker clocks, proposal, cost reject, accept and fallback counters kept separate"},
          "null_policy":"Missing inputs, failed proposal, unavailable device or failed correctness is never a positive score."}


def read(path):
    return json.loads(path.read_text())


def deploy_h2():
    names=["hardware_suite.py","host_pipeline.cu","rmsnorm_candidate.cuh","run.py","pa2_checks.py","canonical_c2.py"]
    remote.run("mkdir -p "+shlex.quote(BASE+"/kit"),20)
    for filename in names:
        src=h.PACK/filename
        target=BASE+"/kit/"+filename
        key=hashlib.sha256(src.read_bytes()).hexdigest()
        if remote.run("if test -f "+shlex.quote(target)+"; then sha256sum "+shlex.quote(target)+" | cut -d' ' -f1; fi",20).strip()!=key:
            remote.push(src,target,40)
        if remote.run("sha256sum "+shlex.quote(target),20).split()[0]!=key:raise ValueError("H2 deployment hash mismatch")
    return {f:hashlib.sha256((h.PACK/f).read_bytes()).hexdigest() for f in names}


def checked(w,gpu):
    h.OUT=OUT
    dest=OUT/w
    b={"knobs":h.DEFAULT[w],"edits":[]}
    arm=h.measure(w,b,"L0",gpu,BASE,ticket="exp7-smoke-"+w)
    save(dest/"smoke.json",arm)
    reference=h.measure(w,b,"L1",gpu,BASE,ticket="exp7-search-reference-"+w)
    save(dest/"reference.json",reference)
    return {"smoke":arm["metric"],"reference":reference["metric"],"unit":arm["unit"]}


def canonical(gpu,kit_sha):
    path=OUT/"H1/canonical.json"
    if path.is_file():
        prior=read(path)
        if prior.get("logits_matched") and prior["kit_sha256"]==kit_sha:return prior
        raise ValueError("saved canonical-c2 result requires review")
    cmd=["python3","kit/run.py","pa1-unified","--canonical-c2","--execute","--pa1",BASE+"/pa1","--unified-source",BASE+"/unified",
         "--train-images",BASE+"/pa1/data/processed/train_images.f32","--train-labels",BASE+"/pa1/data/processed/train_labels.i32","--out",BASE+"/canonical"]
    invocation="cd "+shlex.quote(BASE)+" && PATH=/usr/local/cuda/bin:$PATH CUDA_VISIBLE_DEVICES="+str(gpu)+" timeout 220s "+shlex.join(cmd)
    # The underlying runner writes its checklist and CLI result separately.
    # Only its completed, uniquely named artifact is authoritative.
    fetch="""import glob,json
fs=glob.glob('canonical/*/result.json')
assert len(fs)==1,len(fs)
v=json.load(open(fs[0]))
print(json.dumps({k:v.get(k) for k in ('gate','logit_check','candidate_id','accuracy','correct_images','weights_sha256','prediction_sha256','same_weights_as_guide')}))
"""
    count=int(remote.run("cd "+shlex.quote(BASE)+" && find canonical -name result.json 2>/dev/null | wc -l",20).strip())
    if not count:remote.run(invocation+" >canonical-stdout.log 2>canonical-stderr.log",235)
    raw=json.loads(remote.run("cd "+shlex.quote(BASE)+" && python3 -c "+shlex.quote(fetch),20))
    result=h.canonical_summary(raw);result["kit_sha256"]=kit_sha
    save(path,result)
    if not result["logits_matched"]:raise ValueError("canonical float32 logit/prediction check failed")
    return result


def campaigns(w,gpu,providers,finalize=True):
    h.OUT=OUT
    choices=[(model,policy) for policy in PROTOCOL["policies_"+w] for model in providers]
    def evaluate(choice):
        model,policy=choice
        from .providers import conversation
        # Model planning can overlap. The host's single logical H20 is protected
        # by the outer remote lease and by the indivisible per-ABBA queue.
        with conversation(f"exp7-{w}-{model}-{policy}-1"):
            return h.campaign(w,policy,model,1,gpu,BASE)
    with ThreadPoolExecutor(max_workers=min(3,len(choices))) as pool:
        results=list(pool.map(evaluate,choices))
    if not finalize or {r["provider"] for r in results}!=set(FAMILIES):return [{"provider":r["provider"],"policy":r["policy"],"observed_slots":r["attempted_slots"]} for r in results]
    if w=="H1":
        validated=[{**r,"search_origin":"primary_six_slots"} for r in results if r["seal"]["slot"] is not None]
        if (OUT/"H1/final-selection-amendment.json").is_file():
            typed=OUT/"H1/schema-repair"
            if not (typed/"summary.json").is_file(): raise ValueError("finish the preregistered typed H1 screening before sealing an official score")
            for observation in read(typed/"summary.json")["observations"]:
                if not observation.get("eligible"):continue
                model=observation["model"];slot=1 if observation["layer"]=="io_or_host_device" else 2
                patch=read(typed/model/f"slot-{slot}.json")["candidate"]
                validated.append({"provider":model,"search_origin":"registered_typed_supplement","seal":{"spec":patch,
                    "slot":slot,"paired_validation_speedup":statistics.mean(observation["validation_speedups"])}})
        chosen=max(validated,key=lambda r:r["seal"]["paired_validation_speedup"],default=None)
        spec=chosen["seal"]["spec"] if chosen else {"knobs":h.DEFAULT["H1"],"edits":[]}
        final={"spec":spec,"sha256":digest(spec),"selected_provider":chosen["provider"] if chosen else None,
               "selection":"maximum eligible paired L2 speedup across both enrolled model families; identity if none",
               "search_origin":chosen["search_origin"] if chosen else None,"selected_slot":chosen["seal"]["slot"] if chosen else None}
        frozen(OUT/"H1/final-seal.json",final)
        path=OUT/"H1/official-abba.json"
        if not path.is_file():save(path,h.abba("H1",spec,"L3",gpu,BASE,block_id=["v6-official",final["sha256"]]))
        raw=read(path)
        if any((a["warmup"],a["repeats"],a["fastest"])!=(100,10000,1000) for a in raw["records"]):raise ValueError("official H1 scoring contract drift")
        save(OUT/"H1/summary.json",{"canonical":read(OUT/"H1/canonical.json"),"policy_results":results,"final":final,"official_order":"ABBA",
             "reference_ms":[raw["records"][i]["metric"] for i in (0,3)],"winner_ms":[raw["records"][i]["metric"] for i in (1,2)],
             "distinct_winner":spec!={"knobs":h.DEFAULT["H1"],"edits":[]},"official_paired_speedups":raw["paired_speedups"]})
    else:
        summaries=[]
        for r in results:
            records=r["holdout"]["records"]
            summaries.append({"provider":r["provider"],"policy":r["policy"],"winner":r["seal"],"returned_model_calls":r["returned_model_calls"],
                              "attempted_model_calls":r["attempted_model_calls"],"paired_end_to_end_speedups":r["holdout"]["paired_speedups"],
                              "median_end_to_end_ms":[x["metric"] for x in records],"sum_kernel_events_ms":[x["kernel_event_ms"] for x in records],
                              "device":records[0]["device"]})
        save(OUT/"H2/summary.json",{"scope":PROTOCOL["H2"],"campaigns":summaries})
    return len(results)


def device_memory(gpu):
    if any(not (OUT/task/"summary.json").is_file() for task in ("H1","H2","PA2")):
        raise ValueError("finish the three measurement suites before recording the idle memory probe")
    commands="""import ctypes as c,json,hashlib
rt=c.CDLL('/usr/local/cuda/lib64/libcudart.so')
drv=c.CDLL('libcuda.so.1')
def check(rc):
    if rc:raise RuntimeError('CUDA status '+str(rc))
check(rt.cudaSetDevice(0));check(rt.cudaFree(None))
free,total=c.c_size_t(),c.c_size_t()
check(rt.cudaMemGetInfo(c.byref(free),c.byref(total)))
check(drv.cuInit(0));dev=c.c_int()
check(drv.cuDeviceGet(c.byref(dev),0))
name=c.create_string_buffer(128);check(drv.cuDeviceGetName(name,128,dev))
uuid=(c.c_ubyte*16)();check(drv.cuDeviceGetUuid(c.byref(uuid),dev))
print(json.dumps(dict(model=name.value.decode(),logical_free_bytes=free.value,logical_total_bytes=total.value,
    logical_used_bytes=total.value-free.value,instance_sha256=hashlib.sha256(bytes(uuid)).hexdigest())))
"""
    result=json.loads(remote.run("CUDA_VISIBLE_DEVICES="+str(gpu)+" python3 -c "+shlex.quote(commands),20))
    if "H20" not in result["model"] or not 0<result["logical_free_bytes"]<=result["logical_total_bytes"]:raise ValueError("invalid device memory probe")
    from datetime import datetime,timezone
    result.update(checked_utc=datetime.now(timezone.utc).isoformat(),method="cudaMemGetInfo after cudaFree(0) created a context",
                  scope="free/used/total of the visible CUDA logical allocation; includes this probe context",
                  physical_card_capacity_bytes=None,probe_after_campaigns=True,logical_device=gpu)
    save(OUT/"device-memory.json",result)
    return result


def paper_metrics():
    def source(rel):
        path=OUT/rel
        return read(path) if path.is_file() else None
    h1ref=source("H1/reference.json") or {};h2ref=source("H2/reference.json") or {}
    h1={"canonical":source("H1/canonical.json"),"search_reference_ms":h1ref.get("metric"),"official":None}
    from .ledger import lines
    h1["primary_sessions"]=[]
    for path in sorted((OUT/"open/H1").glob("*/*/*/trace.jsonl")):
        history=lines(path);calls=[m for r in history for m in r.get("model_calls",[])]
        h1["primary_sessions"].append({"provider":path.parent.parent.parent.name,"logical_slots":len(history),
            "returned_model_calls":sum(bool(m.get("returned")) for m in calls),"requested_model_calls":len(calls),
            "source_patches_measured":sum(r.get("score") is not None for r in history),
            "invalid_plans":sum(r.get("error")=="insufficient admissible Amdahl alternatives" for r in history),
            "transport_timeouts":sum(any(m.get("error_class") in ("TimeoutExpired","TimeoutError") for m in r.get("model_calls",[])) for r in history)})
    h1["typed_supplement"]=source("H1/schema-repair/summary.json")
    h1["final_selection_amendment"]=source("H1/final-selection-amendment.json")
    h2={"search_reference_ms":h2ref.get("metric"),"search_kernel_event_ms":h2ref.get("kernel_event_ms"),"policies":[],
        "budget_unit":"six logical slots per workload, family and policy; maximum two role invocations per ordinary slot",
        "target_scope":"held-out 8192 rows x 2049 features, seed 71; full CPU-generated inputs, host-device transfers, affine RMSNorm, sync; three full request observations per process",
        "kernel_time_scope":"sum of per-stream kernel cudaEvent durations; simultaneous streams may overlap"}
    final=source("H1/summary.json")
    if final:
        raw=source("H1/official-abba.json")["records"]
        h1["official"]={"candidate":final["final"]["sha256"],"distinct_winner":final["distinct_winner"],"order":"ABBA",
                        "optimization_gain_estimable":final["distinct_winner"],
                        "baseline_ms":final["reference_ms"],"candidate_ms":final["winner_ms"],"paired_speedups":final["official_paired_speedups"],
                        "all_gates_pass":bool(h1["canonical"] and h1["canonical"]["logits_matched"] and all(a.get("correct") for a in raw))}
    for path in sorted((OUT/"open/H2").glob("*/*/*/summary.json")):
        arm=read(path); data=arm["holdout"];rows=data["records"]
        history=lines(path.parent/"trace.jsonl")
        starting={"knobs":h.DEFAULT["H2"],"edits":[]}
        valid={}
        for step in history:
            spec=step.get("spec")
            if not spec or spec==starting or not step.get("evidence"):continue
            obs=read(path.parent/step["evidence"]).get("records",[])
            if len(obs)==4 and all(r.get("correct") is True and r["metric"]>0 for r in obs):
                valid[digest(spec)]=spec
        successful=len(valid)
        sealed_baseline=arm["seal"]["spec"]==starting
        attribution=("unestimable_no_evaluated_intervention" if not successful else
                     "baseline_retained_after_measured_candidates" if sealed_baseline else "distinct_winner_paired_holdout")
        factorial=arm.get("diagnostic_factorial")
        origin=None
        if factorial and factorial.get("available"):
            joint=next(r for r in history if r["slot"]==factorial["joint_slot"])
            origin="controller_composition" if joint.get("parents") else "model_authored_joint"
        h2["policies"].append({"provider":arm["provider"],"policy":arm["policy"],"request_ms":[v["metric"] for v in rows],
                               "kernel_event_ms":[v["kernel_event_ms"] for v in rows],"paired_speedups":data["paired_speedups"],
                               "winner":arm["seal"]["spec_sha256"],"initial_baseline_sha256":digest(starting),"sealed_baseline":sealed_baseline,
                               "distinct_winner":not sealed_baseline,"attribution":attribution,
                               "attributable_paired_speedups":data["paired_speedups"] if successful and not sealed_baseline else None,
                               "knobs":arm["seal"]["spec"]["knobs"],"source_edits":len(arm["seal"]["spec"]["edits"]),
                               "mechanism":h.actual_layer("H2",arm["seal"]["spec"]),
                               "controller_compositions":sum(bool(r.get("parents") and r.get("score")) for r in history),
                               "diagnostic_factorial":factorial,"joint_origin":origin,
                               "valid_measured_candidates":successful,"logical_slots":len(history),
                               "valid_source_edit_candidates":sum(bool(s["edits"]) for s in valid.values()),
                               "valid_knob_only_candidates":sum(not s["edits"] for s in valid.values()),
                               "valid_state_digests":list(valid),
                               "attempted_model_calls":arm["attempted_model_calls"],"returned_model_calls":arm["returned_model_calls"],
                               "accepted_L1_proposals":successful,"policy_effect_estimable":successful>0,
                               "all_outputs_checked":all(ob["correct"] and all(s["elements_checked"]==8192*2049 for s in ob["samples"]) for ob in rows),
                               "max_abs_error":max(s["max_abs_error"] for ob in rows for s in ob["samples"]),
                               "format_retries_reported":sum(m.get("format_retry",0) for r in history for m in r.get("model_calls",[])),
                               "delivered_speedup":data["speedup"] if successful and not sealed_baseline else (1.0 if successful else None)})
    native={"scope":"single restored 148-net native worker; matched marker geometry; no stage or chip extrapolation","policies":[],
            "zero_clipped_diagnostic":source("PA2/discount-diagnostic.json"),
            "search_sources_compiled":len(list((OUT/"PA2/builds").glob("*.json")))}
    decision=source("PA2/promotion.json") or {}
    for policy,candidate in decision.get("choices",{}).items():
        observations=[source(f"PA2/samples/sealed-{candidate}-{i}.json") for i in range(4)]
        if not all(observations):continue
        a,b,c,d=observations
        ratios=[a["process_ms"]/b["process_ms"],d["process_ms"]/c["process_ms"]]
        from .adapters.pa2_native import MARKER_HASHES
        exact=all(ob["marker_sha256"]==MARKER_HASHES["cpu"] for ob in observations)
        native["policies"].append({"policy":policy,"candidate":candidate,"order":"ABBA","process_ms":[ob["process_ms"] for ob in observations],
            "worker_ms":[ob["worker_ms"] for ob in observations],"paired_speedups":ratios,"counts":[
                {"proposed":o["drt"].get("proposed",0),"accepted":o["drt"].get("accepted",0),"reject_cost":o["epoch"].get("reject_cost",0),
                 "cpu_searches":o["drt"].get("cpu_searches"),"packed_skipped":o["packed_skipped"],"packed_admitted":o["packed_admitted"]} for o in observations],
            "geometry_sha256":[ob["marker_sha256"] for ob in observations],"marker_count":[ob["marker_count"] for ob in observations],
            "exact_cpu_geometry":exact,"confirmed_gain":exact and all(x>1.02 for x in ratios) and all(
            o["compilers_at_start"]==o["compilers_at_end"]==0 and o["mechanism_verified"] for o in observations)})
    native["shared_memory_control"]=source("PA2/shared-memory-control/summary.json")
    result={"H1":h1,"H2":h2,"PA2":native,"device":h2ref.get("device"),"device_memory":source("device-memory.json"),"status":"complete" if h1["official"] and len(h2["policies"])==6 and len(native["policies"])==3 else "partial"}
    save(OUT/"paper-metrics.json",result)
    if result["status"]=="complete":
        save(OUT/"summary.json",{"study":OUT.name,"complete":True,"scope":"H1 canonical+official, H2 steady-state pipeline, native PA2 single-worker",
             "paper_metrics":"paper-metrics.json","device":result["device"],
             "board_rows":[{"task":"H1","official_pairs":h1["official"]["paired_speedups"],"distinct":h1["official"]["distinct_winner"]},
                           *[{"task":"H2","provider":r["provider"],"policy":r["policy"],"delivered_speedup":r["delivered_speedup"],
                              "estimable":r["policy_effect_estimable"]} for r in h2["policies"]],
                           *[{"task":"PA2","policy":r["policy"],"candidate":r["candidate"],"confirmed_gain":r["confirmed_gain"],
                              "exact_cpu_geometry":r["exact_cpu_geometry"]} for r in native["policies"]]]})
    return result


def audit():
    """Verify the completed search and its separate memory diagnostic from source receipts."""
    result = paper_metrics()
    official = read(OUT / "H1/official-abba.json")["records"]
    canonical = result["H1"]["canonical"]
    arms = result["H2"]["policies"]
    worker_dir = OUT / "PA2"
    workers = [read(path) for path in sorted((worker_dir / "samples").glob("*.json"))]
    builds = [read(path) for path in (worker_dir / "builds").glob("*.json")]
    promoted = {row["candidate"] for row in result["PA2"]["policies"]}
    memory_arms = [read(path) for path in sorted((worker_dir / "shared-memory-control").glob("arm-*.json"))]
    mem = result.get("device_memory") or {}
    checks = {
        "canonical_all_100000_logits_and_predictions": canonical["logit_check"] == {
            "logits":100000, "different_f32_bits":0, "nonfinite":0, "predictions_equal":True},
        "four_official_H1_arms_same_scoring_contract": len(official) == 4 and all(
            (arm["warmup"], arm["repeats"], arm["fastest"]) == (100, 10000, 1000) and arm["correct"]
            and arm["prediction_sha"] == canonical["prediction_sha256"] for arm in official),
        "H2_two_families_three_policies_six_attempted_slots": len(arms) == 6
            and {(arm["provider"], arm["policy"]) for arm in arms} == {(model,policy) for model in FAMILIES for policy in h.POLICIES}
            and all(arm["logical_slots"] == 6 for arm in arms),
        "H2_holdout_all_requests_and_oracle": len(arms) == 6 and all(
            arm["all_outputs_checked"] and len(arm["request_ms"]) == len(arm["kernel_event_ms"]) == 4 for arm in arms),
        "H2_identity_separated_from_policy_effect": all(
            (arm["attributable_paired_speedups"] is None) == arm["sealed_baseline"]
            and (arm["delivered_speedup"] is None) == (arm["valid_measured_candidates"] == 0)
            and (not arm["sealed_baseline"] or arm["delivered_speedup"] in (None, 1.0)) for arm in arms),
        "native_six_separately_compiled_libraries": len(builds) == len({b["library_sha256"] for b in builds}) == 6
            and all(b["compiled"] and b["runtime_library_binding_verified"] for b in builds),
        "native_equal_seats_and_physical_worker_count": len(workers) == 1 + len(builds) + 4 * len(promoted) and len(result["PA2"]["policies"]) == 3
            and all(len(policy["process_ms"]) == 4 for policy in result["PA2"]["policies"]),
        "native_four_supplemental_gpu_workers": len(memory_arms) == 4 and all(not row["cpu"] for row in memory_arms),
        "native_common_case_and_compiler_free_timed_windows": bool(workers) and len({digest(row["case_sha256"]) for row in workers + memory_arms}) == 1
            and all(0 < row["process_ms"] <= 120000 and row["mechanism_verified"] and
                    row["compilers_at_start"] == row["compilers_at_end"] == 0 for row in workers + memory_arms),
        "post_campaign_logical_memory_accounting": bool(mem) and 0 < mem["logical_free_bytes"] <= mem["logical_total_bytes"]
            and mem["logical_free_bytes"] + mem["logical_used_bytes"] == mem["logical_total_bytes"] and mem["probe_after_campaigns"],
    }
    evidence = {"pass":all(checks.values()),"checks":checks,"main_native_worker_processes":len(workers),
                "supplemental_native_worker_processes":len(memory_arms),"H2_sealed_sessions":len(arms),
                "H2_timed_holdout_processes":sum(len(a["request_ms"]) for a in arms)}
    save(OUT/"acceptance.json", evidence)
    if not evidence["pass"]:
        raise ValueError("exp7 audit failed: " + ", ".join(k for k,v in checks.items() if not v))
    return evidence


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["protocol","deploy-h2","deploy-h1","smoke","canonical","campaigns","primary","metrics","memory-probe","audit"])
    parser.add_argument("--workload",choices=["H1","H2"]);parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--provider",choices=FAMILIES,action="append")
    args=parser.parse_args();frozen(OUT/"protocol.json",PROTOCOL)
    if args.action=="metrics":result=paper_metrics()
    elif args.action=="audit":result=audit()
    elif args.action=="protocol":result=PROTOCOL
    elif args.action=="deploy-h2":
        result=deploy_h2();save(OUT/"H2/deployment.json",result)
    elif args.action=="deploy-h1":
        result={"package_sha256":h.deploy(BASE)};save(OUT/"H1/deployment.json",result)
    else:
        if args.action not in ("canonical","memory-probe") and not args.workload:parser.error("--workload required")
        with remote.lease(args.gpu,"exp7-"+(args.workload or "H1")+"-"+args.action,ttl=28800) as gpu:
            if args.action=="memory-probe":result=device_memory(gpu)
            elif args.action=="canonical":result=canonical(gpu,read(OUT/"H1/deployment.json")["package_sha256"])
            elif args.action=="smoke":result=checked(args.workload,gpu)
            else:result=campaigns(args.workload,gpu,args.provider or FAMILIES,finalize=args.action!="primary")
    if args.action not in ("protocol","metrics","audit"):paper_metrics()
    print(json.dumps(result,ensure_ascii=False)[:700])


if __name__=="__main__":main()
