"""Separate two-slot H1 feasibility check with typed public predictions and paired quick scoring."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path

from . import h20_suite as h
from .pa2_native import frozen
from .. import providers,remote_h20
from ..exp7_hardware import BASE,OUT,FAMILIES
from ..schemas import digest,save
from ..privacy import clean

DEST=OUT/"H1/schema-repair"
ORDER=("io_or_host_device","program_kernel")
REGISTRATION={"profile":"H1 source feasibility after initial schema/time failures","registered_before_any_valid_primary_candidate":True,
  "models":list(FAMILIES),"slots_per_model":2,"max_logical_model_calls_per_slot":2,
  "slot_order":list(ORDER),"parent":"same frozen quick H1 reference, each proposal independent",
  "scope":"no standard scoring; separate from primary six-slot model campaigns",
  "evaluation":"same locked H20 with 20 warmup/500 repeats/fastest100 each; isolated ABBA per distinct fully validated patch",
  "gate":"both CPU-to-candidate request ratios exceed one and exact guide prediction hashes; record both raw ratios",
  "changes":"planner and coder use explicit field schemas; only the relevant layer source is in context"}


def read(p):return json.loads(p.read_text())


def prepare(model):
    path=DEST/model
    inputs=h.sources("H1")
    ref=read(OUT/"H1/reference.json")
    for slot,layer in enumerate(ORDER,1):
        item=path/f"slot-{slot}.json";sent=path/f"dispatch-{slot}.json"
        if item.is_file():continue
        if sent.exists():
            save(item,{"slot":slot,"layer":layer,"error":"previously dispatched slot interrupted","calls":[]});continue
        frozen(sent,{"slot":slot,"layer":layer,"model":model})
        row={"slot":slot,"layer":layer,"calls":[],"candidate":None}
        def ask(role,req):
            meta={"role":role,"returned":False};row["calls"].append(meta)
            value,raw=providers.invoke(model,req,80)
            meta.update(clean(raw),returned=True)
            return value
        try:
            domain=({"read_threads":[1,2,4,8],"chunks":"1..32 positive comma-separated integers summing to 10000","hostbuf":["thp","hostalloc","wc"],"wake":["spin","cv"]}
                    if slot==1 else {"fused_h2_u8.cuh":inputs["fused_h2_u8.cuh"]})
            task={"workload":"H1","model_family":model,"unit":ref["unit"],"baseline_ms":ref["metric"],"fixed":h.DEFAULT["H1"],
                  "layer":layer,"editable":domain,"single_measured_counter":"request_ms","preserve":"all 10000 predictions, weights, clock boundaries, existing ABI; no extra includes"}
            with providers.conversation("exp7-h1-typed-"+model):
                plan=ask("planner",{**task,"instruction":"Choose one concrete change for this layer. Return JSON with exactly three string fields: hypothesis, mechanism, falsification. No source edit yet."})
                if not all(isinstance(plan.get(k),str) and plan[k] for k in ("hypothesis","mechanism","falsification")):raise ValueError("invalid typed public plan")
                row["plan"]={k:plan[k] for k in ("hypothesis","mechanism","falsification")}
                candidate=ask("coder",{**task,"public_plan":row["plan"],"instruction":("Return exactly one JSON object {knobs: object of changed legal keys, edits: []}. Change at least one knob. Use the smallest meaningful change for the hypothesis."
                    if slot==1 else "Return exactly one JSON object {knobs: {}, edits: [{path: 'fused_h2_u8.cuh', old: exact unique source text, new: replacement}]}. Change only the fused_h2u8 kernel function body. Preserve arithmetic correctness and every output.")})
            spec=h.validate("H1",{"layer":layer,"knobs":candidate["knobs"],"edits":candidate["edits"]},"autoopt_full")
            if h.actual_layer("H1",spec)!=layer:raise ValueError("no change in registered layer")
            row.update(candidate=spec,patch_sha256=digest(spec))
        except Exception as e:row["error"]=type(e).__name__+": "+clean(str(e))[:250]
        save(item,row)


def run_measure(gpu):
    rows=[]
    include_validation=(OUT/"H1/final-selection-amendment.json").is_file()
    if include_validation:
        frozen(DEST/"validation-protocol.json",{"eligibility":"both L1 quick pairs >1","L2":"fresh 20/500/100 ABBA for each eligible patch",
               "official":"hand off eligible L2 patches to the amended global selection; no official scoring here"})
    with remote_h20.lease(gpu,"exp7-h1-typed-check",ttl=1800):
        for layer,slot in zip(ORDER,(1,2)):
            for model in FAMILIES:
                entry=read(DEST/model/f"slot-{slot}.json")
                path=DEST/model/f"abba-{slot}.json"
                summary={"model":model,"layer":layer,"candidate_sha256":entry.get("patch_sha256"),"error":entry.get("error"),"paired_speedups":None}
                if entry.get("candidate"):
                    try:
                        if not path.is_file():save(path,h.abba("H1",entry["candidate"],"L1",gpu,BASE,["exp7-typed-check",model,slot]))
                        data=read(path);ratios=data["paired_speedups"];summary.update(paired_speedups=ratios,both_pairs_improve=all(r>1 for r in ratios))
                        if include_validation and summary["both_pairs_improve"]:
                            val=DEST/model/f"validation-{slot}.json"
                            if not val.is_file():save(val,h.abba("H1",entry["candidate"],"L2",gpu,BASE,["exp7-typed-validation",model,slot]))
                            v=read(val);summary.update(validation_speedups=v["paired_speedups"],eligible=all(x>1 for x in v["paired_speedups"]))
                    except Exception as e:summary["error"]=type(e).__name__+": "+clean(str(e))[:250]
                rows.append(summary)
    save(DEST/"summary.json",{"scope":"supplemental quick scores only","observations":rows});return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["prepare","measure"]);p.add_argument("--gpu",type=int,default=0);a=p.parse_args()
    registration=dict(REGISTRATION)
    if OUT.name!="paper-exp7-h20-live":
        registration.pop("registered_before_any_valid_primary_candidate")
        registration["scope"]="prespecified replication with separately counted primary and typed quick screens"
        amendment=OUT/"H1/final-selection-amendment.json"
        if a.action=="prepare" and not amendment.exists():
            if (OUT/"H1/final-seal.json").exists():raise ValueError("register both quick screens before the final seal")
            frozen(amendment,{"scope":"fresh-run preregistration of primary plus typed-source feasibility screen",
                "primary_slots_per_family":6,"supplemental_slots_per_family":2,
                "selection":"both L1 pairs improve for typed candidate; fresh L2 ABBA must also improve in both pairs; select best eligible mean L2 across both screens before the one standard ABBA"})
    frozen(DEST/"protocol.json",registration)
    if a.action=="prepare":
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(prepare,FAMILIES))
    else:print(json.dumps(run_measure(a.gpu))[:800])
