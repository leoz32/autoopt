"""Preregistered C2 ledger-recovery positive control, isolated from exp8 policy outcomes."""
import json

from . import exp8
from . import exp8_native as native
from .schemas import RUNS, digest, folder, save

STUDY="paper-exp8-c2-ledger-recovery"
OUT=folder(STUDY)
ARCHIVES=("paper-exp5-open","paper-exp5-live-open-evolution","paper-exp5-transport-v1","paper-exp5-codex-policy-controls")
W="c2_cnn"


def historic_axes(base):
    groups={a:{} for a in ("none","program","architecture")}
    runtime=native.cache.runtime()
    for old in ARCHIVES:
        directory=folder(old);registered=native.read(directory/"protocol.json")["trusted_source_sha"]
        if (registered["adapter"],registered["compiler"],registered["sim_binary"])!=(runtime["oracle_launcher"],runtime["ntcc"],runtime["simulator"]):
            raise ValueError("the historical native runtime differs: "+old)
        for path in sorted((directory/"measurements").glob("*.json")):
            obs=native.read(path)
            if obs.get("workload")!=W or obs.get("level")!="L1" or not obs.get("correct"):
                continue
            sha=obs["state_sha"]
            if "input_layout" in obs:
                if obs["input_layout"]!=0:
                    continue
            elif obs["physical_key"]!=digest(["native-suite-v1",W,0,"L1",sha,native.shapes()[W]["L1"]]):
                continue
            st=native.read(directory/"patches"/(sha+".json"))
            if digest(st)!=sha:
                raise ValueError("invalid source snapshot")
            axis=exp8.previous.axis_name(base,st)
            if axis not in groups:
                continue
            if list(obs.get("shape",[]))!=list(native.shapes()[W]["L1"]):
                raise ValueError("historical L1 shape differs")
            key,code=native.cache.identity(W,0,"L1",st)
            if code["bytecode_sha"]!=obs["executable_sha"] or code["registers"]!=obs["counters"]["registers"] or obs.get("execution_key",key)!=key:
                raise ValueError("historical compile identity mismatch")
            item=(obs["cycles"],sha,old,path.name,st,obs,key)
            prior=groups[axis].get(sha)
            if prior and (prior[0],prior[5]["output_sha"])!=(item[0],item[5]["output_sha"]):
                raise ValueError("historical state disagrees across archives")
            if prior is None:
                groups[axis][sha]=item
    baseline=groups["none"][digest(base)]
    selected=[baseline]
    for axis in ("program","architecture"):
        passing=[x for x in groups[axis].values() if x[0]<baseline[0]]
        if not passing:
            raise RuntimeError("registered alternate harness required for missing positive axis: "+axis)
        selected.append(min(passing,key=lambda x:(x[0],x[1])))
    return selected


def run():
    if (OUT/"summary.json").is_file():
        return native.read(OUT/"summary.json")
    if not (OUT/"protocol.json").is_file():
        raise RuntimeError("register recovery before selecting historical observations")
    native.OUT=exp8.OUT=OUT
    native.STUDY=STUDY
    native.install_shapes()
    base=native.seed(W,0)
    bk=native.snapshot(base)
    selected=historic_axes(base)
    entries={}
    layers=("baseline","program","architecture")
    states={layer:item[4] for layer,item in zip(layers,selected)}
    states["joint"]={**states["program"],"knobs":states["architecture"]["knobs"]}
    for layer,item in zip(layers,selected):
        _,sha,old,name,st,obs,key=item
        entries[layer]={"study":old,"measurement":"measurements/"+name,"snapshot":"patches/"+sha+".json","state_sha":sha,
                        "cycles":obs["cycles"],"bytecode_sha":obs["executable_sha"],"execution_key":key}
    seal={"study":STUDY,"L1_historical_origins":entries,"four_states":{k:digest(s) for k,s in states.items()},
          "frozen_L2_input":native.cache.inputs(W,0,"L2"),"L2_shape":native.shapes()[W]["L2"],
          "L1_input":native.cache.inputs(W,0,"L1"),"selection_rule":"fastest independently positive pure axes, shared cold C2 L1 baseline"}
    exp8.registered(OUT/"choice-seal.json",seal)
    for item in selected:
        _,sha,old,name,st,obs,key=item
        old_entry,_=native.cache.run_once(key,lambda data=obs:data,origin={"study":old,"artifact":"measurements/"+name})
        older=old_entry["observation"]
        if (older["correct"],older.get("cycles"),older.get("output_sha"))!=(obs["correct"],obs["cycles"],obs["output_sha"]):
            raise ValueError("imported physical cache disagrees")
        native.snapshot(st)
    base_l1=native.measure(W,0,"L1",base)
    args=("ledger_recovery",W,"autoopt_full",0)
    directory=OUT/"sessions"/exp8.tag(*args)
    for i,axis in enumerate(layers[1:],1):
        st=states[axis];obs=native.measure(W,0,"L1",st)
        if obs["execution_key"]!=entries[axis]["execution_key"] or obs["cycles"]!=entries[axis]["cycles"]:
            raise ValueError("restored L1 evidence differs")
        row={"slot":i,"origin":"recovered_native_observation","status":"valid","parent_sha":bk,"parent_cycles":base_l1["cycles"],
             "state_sha":digest(st),"changed_layer":axis,"observations":[obs],"historical_origin":entries[axis]}
        exp8.registered(directory/f"slot-{i}"/"result.json",row)
    history=exp8.result_rows(directory)
    if len(history)==2:
        pending=exp8.select_pair(base,history)
        if pending is None or digest(pending[-1])!=seal["four_states"]["joint"]:
            raise ValueError("history did not reconstruct the sealed joint")
    auto=exp8.slot(args,3)
    if auto["origin"]!="automatic_composition" or auto.get("state_sha")!=seal["four_states"]["joint"]:
        raise ValueError("automatic slot did not reconstruct the intended state")
    if any(directory.glob("slot-*/*r.json")):
        raise ValueError("recovery unexpectedly called a model")
    labels={"00":"baseline","10":"program","01":"architecture","11":"joint"}
    table={}
    for level in ("L1","L2"):
        cells={}
        for label,axis in labels.items():
            obs=native.measure(W,0,level,states[axis])
            cells[label]={k:obs.get(k) for k in ("correct","cycles","state_sha","executable_sha","execution_key","artifact","output_sha","error")}
        valid=all(v["correct"] for v in cells.values())
        c={k:v["cycles"] for k,v in cells.items()}
        table[level]={"shape":native.shapes()[W][level],"correct":valid,"cells":cells,
                      "baseline_to_joint":c["00"]/c["11"] if valid else None,
                      "fastest_single_to_joint":min(c["10"],c["01"])/c["11"] if valid else None,
                      "interaction_savings_cycles":c["10"]+c["01"]-c["00"]-c["11"] if valid else None}
    obs=[native.read(q) for q in (OUT/"measurements").glob("*.json")]
    summary={"study":STUDY,"scenario":"restored historical evidence; separate engineering positive control",
             "protocol":"protocol.json","choice_seal":"choice-seal.json","recovered_slots":[1,2],"automatic_slot":3,"new_model_calls":0,
             "next_slot_artifact":"sessions/"+exp8.tag(*args)+"/slot-3/result.json","four_cells":table,
             "physical_source_records":len(obs),"new_native_executions":sum(not o["cache_hit"] for o in obs),
             "global_reused_executions":sum(o["cache_hit"] for o in obs),"compiled_execution_keys":len({o.get("execution_key") for o in obs}),
             "included_in_open_108_sessions":False}
    save(OUT/"summary.json",summary)
    return summary


if __name__=="__main__":
    r=run()
    print(json.dumps({k:{f:v[f] for f in ("baseline_to_joint","fastest_single_to_joint","interaction_savings_cycles")} for k,v in r["four_cells"].items()}))
