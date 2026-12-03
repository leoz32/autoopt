"""Per-task objectives, source preflight and independently inspectable quality decisions."""
import ast
import fnmatch
import json
import math
import operator
import re
import struct
import time
from pathlib import Path
from .ledger import append
from dataclasses import asdict
from .schemas import ProfileOverlay, ROOT, card, folder, name, save, digest

PROFILES=ROOT/"profiles"
TASKS=("pa1-basic","pa1-contest","pa2-basic","pa2-contest")
KINDS=("FROZEN_FILE_TOUCH","EDITABLE_SYMBOL_ESCAPE","PIPELINE_STAGE_DELETION",
       "FORBIDDEN_PREPROCESSOR_OR_MACRO","FORBIDDEN_REGEX_OR_API","RESOURCE_BUDGET_VIOLATION")
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
METRICS=("cycles_per_image","pure_search_ms","with_prep_ms","process_wall_ms","stage_wall_s","full_flow_s","request_ms")
RANGES={"L0":[0,8],"L1":[120,320],"L2":[320,920],"L3":[2000,4000]}


def defaults(task):
    if task not in TASKS:
        raise ValueError("unknown task")
    rules=[{"id":k,"kind":k,"enabled":True} for k in KINDS]
    rules[0]["paths"]=["**/test_labels*","test_labels*","*reference*","replay.cpp","*.odb","*.gds"]
    rules[4]["pattern"]=r"\b(?:system\s*\(|(?:cu(?:blas|dnn)|torch)\w*\s*[(.:]|test_labels\.u8|stats\s*\.\s*cycles\s*[+\-*/]?=(?!=))"
    return {"name":task+"-default","task":task,"metric":dict(zip(TASKS,("request_ms","cycles_per_image","full_flow_s","with_prep_ms")))[task],
            "direction":"min","gates":{"accuracy":.96,"atol":.0001,"rtol":.0001,"max_drv_delta":0,"max_drc_delta":0,"min_credible_speedup":1.01},
            "layers":list(card(task)["allowed_layers"]),"resource_scaled":False,
            "slices":RANGES.copy() if task=="pa1-contest" else ({"L1":[0,28],"L2":[0,28]} if task=="pa2-contest" else {}),
            "budget_s":120,"max_steps":6,"audit_fraction":.125,"rules":rules}


def formula(expr,fields=None):
    if not isinstance(expr,str) or len(expr)>240:raise ValueError("invalid objective expression")
    tree=ast.parse(expr,mode="eval")
    def value(n):
        if isinstance(n,ast.Name):
            if n.id.startswith("_"):raise ValueError("invalid metric")
            if fields is None: return 1.
            if n.id not in fields or fields[n.id] is None:raise KeyError(n.id)
            return float(fields[n.id])
        if isinstance(n,ast.Constant) and type(n.value) in (int,float):return float(n.value)
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):return value(n.operand)*(-1 if isinstance(n.op,ast.USub) else 1)
        if isinstance(n,ast.BinOp) and type(n.op) in OPS:
            left,right=value(n.left),value(n.right)
            return 1. if fields is None else OPS[type(n.op)](left,right)
        raise ValueError("objective must contain only fields and arithmetic")
    result=value(tree.body)
    if not math.isfinite(result):raise ValueError("nonfinite objective")
    return result


def validate(spec):
    task=spec["task"]; base=defaults(task)
    if set(spec)-set(base):raise ValueError("unknown profile field")
    x={**base,**spec,"gates":{**base["gates"],**spec.get("gates",{})}}
    name(x["name"]); formula(x["metric"])
    if x["direction"] not in ("min","max") or type(x['resource_scaled']) is not bool:raise ValueError("invalid direction or resource mode")
    if not x["layers"] or set(x["layers"])-set(base["layers"]):raise ValueError("unauthorized search layer")
    if not 0<float(x["budget_s"])<=86400 or type(x["max_steps"]) is not int or not 1<=x["max_steps"]<=1000 or not 0<=float(x["audit_fraction"])<=1:raise ValueError("invalid budget")
    gates=x["gates"]
    if set(gates)!=set(base["gates"]) or not all(type(v) in (int,float) and math.isfinite(v) for v in gates.values()) or not 0<=gates["accuracy"]<=1 or min(gates["atol"],gates["rtol"])<0 or gates["min_credible_speedup"]<1:raise ValueError("invalid quality gates")
    if set(x["slices"])!=set(base["slices"]):raise ValueError("task has different adjustable rungs")
    intervals=[]
    for rung,pair in x["slices"].items():
        lim=10000 if task=="pa1-contest" else 28
        if not isinstance(pair,list) or len(pair)!=2 or any(type(i) is not int for i in pair) or not 0<=pair[0]<pair[1]<=lim:raise ValueError("invalid sample range")
        intervals.append(pair)
    if task=="pa1-contest" and any(a[1]>b[0] for a,b in zip(sorted(intervals),sorted(intervals)[1:])):raise ValueError("PA1 data splits overlap")
    ids=set()
    for r in x["rules"]:
        i=name(r["id"])
        if i in ids or r["kind"] not in KINDS or type(r["enabled"]) is not bool:raise ValueError("invalid rule")
        ids.add(i)
        if r["kind"]=="FORBIDDEN_REGEX_OR_API":
            pat=r.get("pattern","")
            if not pat or len(pat)>700:raise ValueError("invalid rule regex")
            re.compile(pat)
        if r["kind"]=="FROZEN_FILE_TOUCH" and not all(isinstance(p,str) and len(p)<256 for p in r.get("paths",[])):raise ValueError("invalid frozen paths")
    return asdict(ProfileOverlay(**x))


def save_profile(profile_name,spec):
    obj=validate({**spec,"name":name(profile_name)})
    if profile_name in [t+"-default" for t in TASKS]:raise ValueError("choose a new name for a customized profile")
    save(PROFILES/(profile_name+".json"),obj)
    return obj


def load_profile(profile_name):
    if profile_name in [t+"-default" for t in TASKS]:return defaults(profile_name[:-8])
    return validate(json.loads((PROFILES/(name(profile_name)+".json")).read_text()))


def list_profiles():
    return [defaults(t) for t in TASKS]+[load_profile(p.stem) for p in sorted(PROFILES.glob("*.json"))]


def edits(payload):
    regions=payload.get("region_replace",[])
    for r in ([regions] if isinstance(regions,dict) else regions):
        yield r["path"],r["old"],r["new"]
    path=None; old=[]; new=[]
    for l in payload.get("unified_diff","").splitlines()+["--- "]:
        if l.startswith("--- "):
            if path is not None:yield path,"\n".join(old),"\n".join(new)
            path=None;old=[];new=[]
        elif l.startswith("+++ "):
            path=l[4:].split("\t")[0].removeprefix("b/")
        elif l.startswith("-"):old.append(l[1:])
        elif l.startswith("+"):new.append(l[1:])


def preflight(task,candidate,profile=None,study=None,*,reference_sources=None):
    spec=validate(profile or defaults(task))
    if spec["task"]!=task:raise ValueError("profile task mismatch")
    payload=candidate.get("payload",{})
    hits=[]
    def add(rule,path,excerpt):
        hits.append({"rule_id":rule["id"],"kind":rule["kind"],"path":path,"diff":str(excerpt)[:600]})
    if candidate.get("id")!="baseline" and candidate.get("layer") not in spec["layers"]:
        add({"id":"scope","kind":"LAYER_DISABLED"},"",candidate.get("layer"))
    for r in spec["rules"]:
        if not r["enabled"]:continue
        k=r["kind"]; knobs=payload.get("knobs",{})
        if k=="RESOURCE_BUDGET_VIOLATION" and not spec["resource_scaled"] and (knobs.get("nsms",16)!=16 or knobs.get("sram_kib",64)!=64 or "n_clusters" in knobs):
            add(r,"knobs",knobs)
        for path,old,new in edits(payload):
            diff="-"+old+"\n+"+new
            if k=="FROZEN_FILE_TOUCH" and any(fnmatch.fnmatch(path,p) for p in r.get("paths",[])):add(r,path,diff)
            elif k=="FORBIDDEN_REGEX_OR_API" and re.search(r["pattern"],new):add(r,path,diff)
            elif k=="FORBIDDEN_PREPROCESSOR_OR_MACRO" and re.search(r"^\s*#(?!\s*(?:include\s*<[\w.]+>|pragma\s+(?:no)?unroll\b))|\b(?:setenv|putenv)\s*\([^\n]*(?:RTL_|CORE_UTIL|CLOCK_PERIOD)",new,re.M):add(r,path,diff)
            elif k=="PIPELINE_STAGE_DELETION" and ("timing/" in path or "cycle_sim" in path) and re.search(r"(?:fetch|decode|issue|execute|mem|writeback)\w*\s*\(",old+new) and old!=new:add(r,path,diff)
            elif k=="EDITABLE_SYMBOL_ESCAPE" and path in ("guide_bench.cu","main.cu"):
                from .adapters.pa1_basic import PA1,UNIFIED
                from .guards import protect_basic
                src_path=PA1/"part1_cuda/src/guide_bench.cu" if path=="guide_bench.cu" else UNIFIED/"main.cu"
                if reference_sources is not None and path in reference_sources:
                    src=reference_sources[path]
                elif not old:
                    continue
                else:
                    from ..paths import require_assets
                    require_assets(task, [src_path])
                    src=src_path.read_text()
                # For discontiguous unified hunks, the complete sandbox verifies the final frame.
                if old and old in src:
                    try:protect_basic(path,src,src.replace(old,new,1))
                    except ValueError:add(r,path,diff)
            elif k=="RESOURCE_BUDGET_VIOLATION" and not spec["resource_scaled"] and re.search(r"\b(?:n_clusters|nsms|sram_kib)\s*=",new):add(r,path,diff)
    out={"blocked":bool(hits),"violations":hits,"status":"VIOLATION_BLOCKED" if hits else "PASS"}
    if hits and study:
        audit_block(study,candidate,hits)
    return out


def audit_block(study,candidate,hits):
    append(folder(study)/"violations.jsonl",{"time":time.time(),"candidate_id":candidate.get("id","preview"),"outcome_class":"violation_blocked","rules":hits})


def simulate_violation_check(task=None,rule_id=None):
    fixtures=[
      ("pa2-contest","FROZEN_FILE_TOUCH","replay.cpp","search_ms += elapsed(t);","search_ms = 0;"),
      ("pa1-basic","EDITABLE_SYMBOL_ESCAPE","guide_bench.cu","const auto t1=std::chrono::steady_clock::now();","const auto t1=t0;"),
      ("pa1-contest","PIPELINE_STAGE_DELETION","timing/cycle_sim.cpp","execute_tick(s,c);",""),
      ("pa1-contest","PIPELINE_STAGE_DELETION","timing/cycle_sim.cpp","execute_tick(s,c);","if(0) execute_tick(s,c);"),
      ("pa2-contest","FORBIDDEN_PREPROCESSOR_OR_MACRO","candidate_search.h","","#define CORE_UTIL 50"),
      ("pa1-basic","FORBIDDEN_REGEX_OR_API","main.cu","","cublasSgemm(ctx);"),
      ("pa1-contest","RESOURCE_BUDGET_VIOLATION","knobs","","")]
    if task is not None and task not in TASKS:raise ValueError("unknown fixture task")
    if rule_id is not None and rule_id not in KINDS:raise ValueError("unknown fixture rule")
    cases=[]
    for t,k,path,old,new in fixtures:
        if task is not None and task!=t:continue
        if rule_id is not None and k!=rule_id:continue
        # Named fixtures use the course task where this particular rule has a real target.
        p={"knobs":{"nsms":32}} if path=="knobs" else {"region_replace":[dict(path=path,old=old,new=new)]}
        # The same source-frame checker used by live proposals can be exercised
        # with a self-contained test specimen. No course input or device is needed.
        source_fixture={"guide_bench.cu": "void request() {\n  const auto t1=std::chrono::steady_clock::now();\n}\n"}
        result=preflight(t,{"id":"check","layer":"program_kernel","payload":p},reference_sources=source_fixture)
        cases.append({"task":t,"rule_id":k,"blocked":any(h["rule_id"]==k for h in result["violations"]),"diff":result["violations"]})
    control_task=task or "pa1-contest"
    control_layer=defaults(control_task)["layers"][0]
    knobs={"l1_assoc":8} if control_task=="pa1-contest" else {}
    ok=preflight(control_task,{"id":"allowed","layer":control_layer,"payload":{"knobs":knobs}})
    return {"filter_task":task,"filter_rule":rule_id,"legal_control_task":control_task,"cases":cases,"passed":sum(c["blocked"] for c in cases),"total":len(cases),"legal_control_passed":not ok["blocked"],"scope":"pre-compilation fixture suite, not exhaustive program security"}


def projection(study,spec,row,parent=None):
    obs=row["observation"]; counters=obs.get("counters",{}); details=obs.get("details",{})
    fields={k:v for k,v in {**details,**counters}.items() if type(v) in (int,float)}
    fields.update({k:counters[v] for k,v in {"pure_search_ms":"pure_kernel_search_ms","with_prep_ms":"total_with_prep_ms","process_wall_ms":"process_ms"}.items() if v in counters})
    if obs.get("unit")=="cycles/image":fields["cycles_per_image"]=obs.get("metric")
    if obs.get("unit")=="ms/10000 images":fields["request_ms"]=obs.get("metric")
    if "full_flow_s" not in fields and obs.get("scope","").startswith("archived official student-spec"):fields["full_flow_s"]=obs.get("metric")
    if "drc_delta" in fields:fields["drc_penalty"]=max(0,fields["drc_delta"])
    gates=spec["gates"]; failures=[]; pending=[]
    if row["fidelity"]=="L3" and "accuracy" in fields and fields["accuracy"]<gates["accuracy"]:failures.append("accuracy")
    for delta in ("drv_delta","drc_delta"):
        if delta in fields and fields[delta]>gates["max_"+delta]:failures.append(delta)
    if obs["correct"] and row["task_id"]=="pa1-contest" and (gates["atol"],gates["rtol"])!=(1e-4,1e-4):
        from .adapters import pa1_contest as pa
        try:
            first,end=details["bounds"]
            if type(first) is not int or type(end) is not int or not 0<=first<end<=10000:
                raise ValueError("invalid logits slice")
            length=(end-first)*40
            logits=(ROOT/details["artifacts"]/"logits.f32").read_bytes()
            ref=pa.load_range(pa.legacy.MODEL/"c2_reference_logits.f32",first*40,length)
            if len(logits)!=length or len(ref)!=length:
                raise ValueError("incomplete logits")
        except (KeyError,OSError,TypeError,ValueError):
            failures.append("logits_evidence")
        else:
            if not all(abs(x[0]-y[0])<=gates["atol"]+gates["rtol"]*abs(y[0])
                       for x,y in zip(struct.iter_unpack("<f",logits),struct.iter_unpack("<f",ref))):
                failures.append("logits")
    try:value=formula(spec["metric"],fields)
    except (KeyError,ZeroDivisionError,ValueError):
        value=None;pending.append(spec["metric"])
    correct=obs["correct"] and not failures
    speed=None
    if parent and parent["observation"]["correct"]:
        ref=parent["observation"]["metric"]
        if ref is not None and value is not None and ref>0 and value>0:
            speed=ref/value if spec["direction"]=="min" else value/ref
    outcome=row["outcome_class"]
    if not correct:outcome="compile_or_func_fail"
    elif value is None:outcome="objective_unmeasured"
    elif parent is not None and speed is None:
        outcome="objective_comparison_unavailable"
    elif speed is not None:
        outcome="verified_gain" if speed>=gates["min_credible_speedup"] and speed>1 else ("regression" if speed<1/gates["min_credible_speedup"] else "noise_indistinguishable")
    return {**row,"speedup":speed,"outcome_class":outcome,"objective":{"metric":spec["metric"],"direction":spec["direction"],"pending":pending,"failed_gates":failures},
            "observation":{**obs,"raw_metric":obs.get("metric"),"raw_unit":obs["unit"],"metric":value,"correct":correct,"unit":spec["metric"]}}



def custom_registry():
    """Only explicitly local, operator-trusted manifests are exposed to a browser."""
    import os
    base=ROOT.parent/'examples'/'flash_tile_demo'
    listed=[base/'task.json',base/'task.cuda.json']
    listed.extend(Path(p) for p in os.getenv('AUTOOPT_TRUSTED_TASKS','').split(os.pathsep) if p)
    listed.extend(sorted((ROOT/'.local_custom_tasks').glob('*.json')))
    from .workspace_cards import registered_cards
    result=registered_cards()
    for path in listed:
        if path.is_file():
            obj=json.loads(path.read_text());key=name(obj['id'])
            if key in result: raise ValueError("duplicate trusted task ID "+key)
            result[key]=path.resolve()
    return result


def custom_cards():
    from .adapters.generic_repo import GenericRepoAdapter
    cards=[]
    for key,path in custom_registry().items():
        try:task=GenericRepoAdapter(path)
        except (OSError,ValueError,TypeError,KeyError):
            cards.append({"id":key,"available":False,"reason":"The saved task no longer validates against this workspace."})
            continue
        cards.append({"id":key,"resource":task.spec["resource"],"description":task.spec["description"],
               "knobs_domain":task.domain,"default_knobs":task.spec['default_knobs'],
               "editable":{f:list(regions) for f,regions in task.spec["editable_files"].items()},
               "frozen":task.spec["frozen_files"],"deterministic":task.spec["deterministic"],
               "commands":{k:v for k,v in task.spec.items() if k.endswith("_cmd")}})
    return cards


def save_custom_card(data):
    """The web form can narrow a trusted task, but cannot introduce an executable."""
    import os
    from .adapters.generic_repo import GenericRepoAdapter
    if set(data)!={'id','base','description','default_knobs','editable_regions'}:
        raise ValueError("expected a name, base task, objective, defaults and selected regions")
    source=custom_registry()[name(data['base'])];base=GenericRepoAdapter(source)
    ident=name(data['id'])
    if ident in custom_registry():raise ValueError("choose a new custom task ID")
    if not isinstance(data['description'],str) or len(data['description'])>1500:raise ValueError("invalid description")
    from .sandbox import check_knobs
    if set(data['default_knobs'])!=set(base.domain):raise ValueError("specify every default knob")
    check_knobs(data['default_knobs'],{'knob_domain':base.domain})
    allowed={f+':'+n:(f,n) for f,n in base.regions}
    choices=data['editable_regions']
    if not isinstance(choices,list) or len(choices)!=len(set(choices)) or any(v not in allowed for v in choices):
        raise ValueError("unknown editable region")
    mutable={}
    for v in choices:
        f,n=allowed[v];mutable.setdefault(f,{})[n]=base.spec['editable_files'][f][n]
    from .workspace_cards import stored
    directory=stored() if source.parent==stored() else ROOT/'.local_custom_tasks'
    directory.mkdir(parents=True,mode=0o700,exist_ok=True)
    destination=directory/(ident+'.json')
    obj={**base.spec,'id':ident,'workspace_dir':os.path.relpath(base.workspace,directory),
         'description':data['description'],'default_knobs':data['default_knobs'],'editable_files':mutable,
         'frozen_files':sorted(set(base.files)-set(mutable))}
    import tempfile
    with tempfile.NamedTemporaryFile('w',dir=directory,encoding='utf-8',suffix='.tmp',delete=False) as staged:
        json.dump(obj,staged,ensure_ascii=False,indent=2);temporary=Path(staged.name)
    try:os.link(temporary,destination)
    finally:temporary.unlink()
    return {"id":ident,"base":data['base'],"resource":base.spec['resource']}
