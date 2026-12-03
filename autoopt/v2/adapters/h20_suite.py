"""Deploy pinned CNN inputs and run H20 experiments. Start via python -m autoopt.v2.adapters.h20_suite."""
import argparse
import json
import array
import hashlib
import math
from pathlib import Path
import re
import shlex
import subprocess
import shutil
import statistics
import tempfile
import time
import threading
import uuid

from .. import remote_h20 as remote, providers
from ..guards import protect_basic,stable_frame
from ..ledger import append,lines
from ..privacy import clean
from ..schemas import ROOT, digest, save, folder
from .pa1_basic import PA1, UNIFIED

OUT=folder("paper-exp6-h20-closed-loop")
PACK=ROOT/"h20_server_pack"
H1_SRC=PA1/"part1_cuda/src"
DEFAULT={"H1":{"read_threads":2,"chunks":"1680,1680,1680,1680,1680,1600","hostbuf":"thp","wake":"spin"},
         "H2":{"streams":1,"threads":128,"pinned":False}}
POLICIES=("vanilla_reactive","forgekernel_like_single_layer","autoopt_full")
ORACLE={"H1":"locked 10000 predictions, labels, weights and correct count; fastest tenth of full requests",
        "H2":"all float outputs against double oracle, affine row RMSNorm, absolute+relative tolerance 1e-4"}
Q=shlex.quote
EXP7_MEASURE_LOCK=threading.Lock()


def manifest():
    pin=json.loads((PACK/"canonical-source.json").read_text())
    for sourceset,directory in (("base",UNIFIED),("guide",H1_SRC)):
        for filename,pinned_hash in pin[sourceset].items():
            if hashlib.sha256((directory/filename).read_bytes()).hexdigest()!=pinned_hash:
                raise ValueError("canonical source drift: "+filename)
    result={"kit/"+f:PACK/f for f in ("hardware_suite.py","rmsnorm_candidate.cuh","host_pipeline.cu","run.py","canonical_c2.py","canonical_logits.cu","canonical-source.json","pa2_checks.py")}
    result.update({"unified/"+f:UNIFIED/f for f in pin["base"]})
    result.update({"pa1/part1_cuda/src/"+f:H1_SRC/f for f in [*pin["guide"],"sha256.h"]})
    for f in ("data/processed/t10k-images-idx3-ubyte","data/processed/t10k-labels-idx1-ubyte","models/artifacts/mnist_c2.f32",
              "data/processed/train_images.f32","data/processed/train_labels.u8"):
        result["pa1/"+f]=PA1/f
    return result


def deploy(base):
    files=manifest()
    missing=[k for k,p in files.items() if not p.is_file()]
    if missing:raise ValueError("missing locked inputs: "+", ".join(missing))
    remote.run("mkdir -p "+" ".join(Q(base+"/"+str(Path(k).parent)) for k in sorted(files)))
    # Reuse matching remote assets after digest comparison, without writing to the source directories.
    transferred={}
    for rel,src in files.items():
        with src.open("rb") as source_file:
            sha=hashlib.file_digest(source_file,"sha256").hexdigest()
        transferred[rel]=sha
        target=base+"/"+rel
        refs=([target]+[r+"/"+rel[4:] for r in ("/root/gpu_course/pa1","/work/gpu_course/pa1")] if rel.startswith("pa1/") else [target])
        script="for f in "+" ".join(Q(x) for x in refs)+"; do if test -f \"$f\" && test \"$(sha256sum \"$f\" | cut -d' ' -f1)\" = "+sha+"; then test \"$f\" = "+Q(target)+" || cp \"$f\" "+Q(target)+"; echo hit; break; fi; done"
        if remote.run(script,25).strip()!="hit":
            if src.stat().st_size > 2_000_000:
                import gzip
                with tempfile.TemporaryDirectory() as temp:
                    packed=Path(temp)/"asset.gz"
                    with src.open("rb") as source, gzip.open(packed,"wb",compresslevel=1) as zipped:
                        shutil.copyfileobj(source,zipped)
                    remote.push(packed,target+".gz",155)
                    remote.run("gzip -dc "+Q(target+".gz")+" > "+Q(target+".part")+" && mv "+Q(target+".part")+" "+Q(target)+" && rm "+Q(target+".gz"),80)
            else:
                remote.push(src,target,155)
        if remote.run("sha256sum "+Q(target),22).split()[0]!=sha:raise ValueError("transfer identity mismatch: "+rel)
    # bytes passed directly to array("i", ...) are packed words, not individual labels.
    labels=files["pa1/data/processed/train_labels.u8"].read_bytes()
    words=array.array("i",(int(v) for v in labels))
    if len(labels)!=60000 or max(labels)>9 or words.itemsize!=4:
        raise ValueError("canonical labels must be 60000 uint8 class IDs")
    import sys
    if sys.byteorder!="little":words.byteswap()
    raw=words.tobytes()
    with tempfile.TemporaryDirectory() as t:
        f=Path(t)/"train_labels.i32";f.write_bytes(raw)
        target=base+"/pa1/data/processed/train_labels.i32"
        remote.push(f,target,45)
        if remote.run("sha256sum "+Q(target),22).split()[0]!=hashlib.sha256(raw).hexdigest():
            raise ValueError("canonical int32 label digest mismatch")
    transferred["pa1/data/processed/train_labels.i32"]=hashlib.sha256(raw).hexdigest()
    return digest(transferred)



def sources(w):
    if w=="H2":return {"rmsnorm_candidate.cuh":(PACK/"rmsnorm_candidate.cuh").read_text()}
    return {p:(H1_SRC/p).read_text() for p in ("guide_bench.cu","fused_h2_u8.cuh")}


def validate(w,c,policy):
    layer=c["layer"]
    if layer not in ("program_kernel","io_or_host_device","joint_2x2"):raise ValueError("unknown layer")
    if policy=="forgekernel_like_single_layer" and layer!="program_kernel":raise ValueError("single-layer scope")
    knobs=c.get("knobs",{}); edits=c.get("edits",[])
    if set(knobs)-set(DEFAULT[w]):raise ValueError("unknown knob")
    if (layer=="program_kernel" and any(k not in ("threads",) for k in knobs)) or (layer=="io_or_host_device" and w=="H2" and edits):raise ValueError("intervention exceeds selected layer")
    params={**DEFAULT[w],**knobs}
    if w=="H2":
        if type(params["threads"]) is not int or type(params["streams"]) is not int or params["threads"] not in (32,64,128,256,512) or params["streams"] not in (1,2,4,8) or type(params["pinned"]) is not bool:raise ValueError("invalid H2 geometry")
    else:
        sizes=list(map(int,params["chunks"].split(",")))
        if not sizes or len(sizes)>32 or min(sizes)<=0 or sum(sizes)!=10000 or type(params["read_threads"]) is not int or params["read_threads"] not in (1,2,4,8) or params["hostbuf"] not in ("thp","hostalloc","wc") or params["wake"] not in ("spin","cv"):raise ValueError("invalid H1 request parameters")
    orig=sources(w); text=dict(orig)
    if not isinstance(edits,list) or len(edits)>10:raise ValueError("invalid edit sequence")
    for edit in edits:
        f=edit["path"];old=edit["old"];new=edit["new"]
        if f not in text or not old or text[f].count(old)!=1:raise ValueError("missing unique source anchor")
        if re.search(r"(?:#\s*(?:define|undef|include)|\b(?:system|fopen|exit|execve|cudaDeviceReset)\s*\(|test_labels|times\.csv)",new):raise ValueError("protected harness or API")
        if layer=="program_kernel" and f=="guide_bench.cu" or layer=="io_or_host_device" and f=="fused_h2_u8.cuh":raise ValueError("edit and layer disagree")
        text[f]=text[f].replace(old,new)
    if w=="H1" and text["guide_bench.cu"]!=orig["guide_bench.cu"]:protect_basic("guide_bench.cu",orig["guide_bench.cu"],text["guide_bench.cu"])
    for filename,pattern in (("rmsnorm_candidate.cuh",r"\baffine_rms\s*\([^{};]*\)\s*\{"),("fused_h2_u8.cuh",r"\bfused_h2u8\s*\([^{};]*\)\s*\{")):
        if filename in text and stable_frame(orig[filename],[pattern])!=stable_frame(text[filename],[pattern]):
            raise ValueError("candidate changed the fixed CUDA declaration or surrounding host code")
    if w=="H2" and layer=="io_or_host_device" and params["threads"]!=DEFAULT[w]["threads"]:
        raise ValueError("CPU staging controls cannot alter the GPU reduction block")
    return {"knobs":params,"edits":edits}


def queued_arms(w,specs,stage,device,base,tickets):
    """Execute successive arms over one SSH request while retaining individual clocks and tickets."""
    request={"workload":w,"level":stage,"arms":[{"spec":s,"ticket":t} for s,t in zip(specs,tickets)]}
    worker="""import json,sys,time
from pathlib import Path
from hardware_suite import arm
request=json.loads(sys.argv[1]); rows=[]
for item in request["arms"]:
    started=time.monotonic()
    result=arm(request["workload"],item["spec"],request["level"],Path("../trials").resolve()/item["ticket"])
    rows.append(dict(result,host_wall_s=time.monotonic()-started))
print(json.dumps(rows,allow_nan=False))
"""
    limit=180*len(specs)
    cmd=("cd "+Q(base+"/kit")+" && PATH=/usr/local/cuda/bin:$PATH AUTOOPT_HARDWARE_PROTOCOL=exp7 CUDA_VISIBLE_DEVICES="+str(device)+
         " timeout "+str(limit)+"s python3 -c "+Q(worker)+" "+Q(json.dumps(request,allow_nan=False)))
    with EXP7_MEASURE_LOCK:
        start=time.monotonic();rows=json.loads(remote.run(cmd,timeout=limit+9));dispatch=time.monotonic()-start
    if len(rows)!=len(specs):raise ValueError("incomplete hardware arm block")
    for spec,row in zip(specs,rows):
        if not(row.get("correct") is True and row.get("workload")==w and row.get("level")==stage and row.get("spec_sha256")==digest(spec)
               and re.fullmatch(r"[0-9a-f]{64}",str(row.get("binary_sha256",""))) and math.isfinite(row["metric"]) and row["metric"]>0):
            raise ValueError("hardware arm does not match its fixture, candidate or oracle")
        row["dispatch_wall_s_for_block"]=dispatch
    return rows


def measure(w,spec,stage,device,base,ticket=None):
    ticket=ticket or uuid.uuid4().hex
    if base.endswith("/suite-exp7"):return queued_arms(w,[spec],stage,device,base,[ticket])[0]
    dst=base+"/trials/"+ticket
    remote.run("mkdir -p "+Q(base+"/specs")+" "+Q(base+"/trials"))
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"spec.json";save(p,spec)
        remote.push(p,base+"/specs/"+ticket+".json")
    cmd=["python3",base+"/kit/hardware_suite.py",w,base+"/specs/"+ticket+".json",stage,dst]
    start=time.monotonic()
    protocol="AUTOOPT_HARDWARE_PROTOCOL=exp7 " if base.endswith("/suite-exp7") else ""
    raw=remote.run("PATH=/usr/local/cuda/bin:$PATH "+protocol+"CUDA_VISIBLE_DEVICES="+str(device)+" timeout 177s "+shlex.join(cmd),180)
    report=json.loads(raw)
    if (report.get("workload")!=w or report.get("level")!=stage or report.get("correct") is not True or
        report.get("spec_sha256")!=digest(spec) or not isinstance(report.get("metric"),(float,int)) or
        not re.fullmatch(r"[0-9a-f]{64}",str(report.get("binary_sha256",""))) or not math.isfinite(report["metric"]) or report["metric"]<=0):
        raise ValueError("remote measurement does not match the submitted spec, rung and quality contract")
    report["host_wall_s"]=time.monotonic()-start
    return report


def abba(w,spec,level,gpu,base,block_id=None):
    baseline={"edits":[],"knobs":DEFAULT[w]}
    specs=[baseline if label=="A" else spec for label in "ABBA"]
    tickets=["block-"+digest([block_id,w,spec,level,i])[:44] if block_id is not None else uuid.uuid4().hex for i in range(4)]
    if base.endswith("/suite-exp7"):
        records=queued_arms(w,specs,level,gpu,base,tickets)
    else:
        records=[measure(w,s,level,gpu,base,ticket=t) for s,t in zip(specs,tickets)]
    for arm in ((0,3),(1,2)):
        if any(records[arm[0]].get(k)!=records[arm[1]].get(k) or not records[arm[0]].get(k) for k in ("binary_sha256","source_digest","spec_sha256","device")):
            raise ValueError("binary or source identity changed inside ABBA block")
    ratios=[records[0]["metric"]/records[1]["metric"],records[3]["metric"]/records[2]["metric"]]
    return {"order":"ABBA","records":records,"paired_speedups":ratios,"speedup":statistics.mean(ratios)}


def actual_layer(w,spec):
    changed={k for k,v in spec["knobs"].items() if v!=DEFAULT[w][k]}
    paths={e["path"] for e in spec["edits"]}
    if w=="H2":
        kernel=bool(paths or "threads" in changed);host=bool(changed-{"threads"})
    else:
        kernel="fused_h2_u8.cuh" in paths;host=bool(changed or "guide_bench.cu" in paths)
    return "joint_2x2" if host and kernel else "io_or_host_device" if host else "program_kernel" if kernel else "none"


def signals(obs):
    out={"request_ms":obs["metric"]}
    if isinstance(obs.get("kernel_event_ms"),(int,float)):out["kernel_event_ms"]=obs["kernel_event_ms"]
    return out


def rank_interventions(raw,reference,history,parent_sha):
    alternatives=raw.get("alternatives")
    if not isinstance(alternatives,list) or not 2<=len(alternatives)<=8:raise ValueError("full planner needs 2–8 open interventions")
    actual=signals(reference);seen=set();ranked=[]
    # A future arm comprises four fresh requests/processes and includes build/transport.
    observed=max(1e-6,4*float(reference["host_wall_s"]))
    for proposal in alternatives:
        try:
            layer=proposal["layer"];mech=proposal["mechanism"].strip().lower();k=proposal["expected_counter"]
            d=proposal["direction"];f,sp,t=(float(proposal[v]) for v in ("f","local_speedup","cost_s"))
            if (layer not in ("io_or_host_device","program_kernel","joint_2x2") or not mech or (layer,mech) in seen or
                k not in actual or d not in ("up","down") or not 0<f<=1 or not 1<sp<=1000 or not math.isfinite(t) or t<=0):
                continue
            hypothesis=proposal["hypothesis"].strip();falsify=proposal["falsification"].strip()
            if not hypothesis or not falsify:continue
            seen.add((layer,mech));reason=None;cost=min(max(t,.5*observed),4*observed)
            if d=="down" and actual[k]==0:reason="already zero"
            if any(r.get("parent_sha")==parent_sha and r.get("counter_falsified") and r.get("selected_plan",{}).get("mechanism")==mech and
                   r["selected_plan"].get("expected_counter")==k and r["selected_plan"].get("direction")==d for r in history):
                reason="falsified under identical parent and counter"
            gain=f*(1-1/sp)
            ranked.append(dict(layer=layer,mechanism=mech,hypothesis=hypothesis,expected_counter=k,direction=d,
                falsification=falsify,f=f,local_speedup=sp,predicted_cost_s=t,charged_cost_s=cost,predicted_fraction_saved=gain,
                score=gain/cost,eliminated=reason))
        except (TypeError,KeyError,ValueError,AttributeError,OverflowError):continue
    eligible=[r for r in ranked if not r["eliminated"]]
    if len(ranked)<2 or not eligible:raise ValueError("insufficient admissible Amdahl alternatives")
    return max(eligible,key=lambda r:r["score"]),ranked


def mechanism_result(obs,plan):
    if not plan:return {}
    k=plan.get("expected_counter");records=[signals(s) for s in obs["records"]]
    if any(k not in r for r in records):return {}
    delta=[records[1][k]-records[0][k],records[2][k]-records[3][k]]
    sign=1 if plan.get("direction")=="up" else -1
    return {"counter_delta_pairs":delta,"counter_confirmed":all(sign*x>0 for x in delta),
            "counter_falsified":all(sign*x<=0 for x in delta)}


def get_proposal(w,policy,provider,history,start_obs,session,metas,decision=None):
    decision={} if decision is None else decision
    if provider in providers.OPENCODE or provider in providers.CODEX:
        planner=coder=provider
    elif provider=="codex":
        planner=coder="codex_cli"
    elif provider=="deepseek":
        planner,coder="deepseek_r1","deepseek"
    else:
        raise ValueError("unregistered H20 provider")
    src=sources(w)
    visible=[{k:r.get(k) for k in (("slot","score") if policy=="vanilla_reactive" else ("slot","score","proposal","error","signals","selected_plan","parent_sha","counter_delta_pairs","counter_falsified"))} for r in history]
    req={"workload":w,"policy":policy,"session":session,"slot":len(history)+1,"editable_sources":src,"defaults":DEFAULT[w],"oracle":ORACLE[w],
         "available_layers":["program_kernel"] if policy=="forgekernel_like_single_layer" else ["program_kernel","io_or_host_device"],
         "baseline":{k:start_obs.get(k) for k in ("metric","unit","kernel_event_ms")},"history":visible}
    req["legal_changes"]=({"read_threads":[1,2,4,8],"chunks":"comma-separated 1–32 positive sizes totaling 10000",
                          "hostbuf":["thp","hostalloc","wc"],"wake":["spin","cv"],
                          "io_sources":"registered pread_full, copy_nt256/copy_nt512, or pool.job read loop",
                          "kernel_sources":"fused_h2u8 body in fused_h2_u8.cuh only"}
                         if w=="H1" else {"streams":[1,2,4,8],"threads":[32,64,128,256,512],
                          "pinned":[False,True],"kernel_sources":"affine_rms body, no header or launch edits",
                          "host_sources":"streams and pinned knobs only","unseen_width":"need correct arbitrary odd widths"})
    if w=="H2" and provider in providers.OPENCODE:
        req["output_schema"]={
            "planner":{"alternatives_only_for_autoopt_full":{
                "root":{"alternatives":"array of 2 to 8 objects"},
                "item":{"layer":"exact allowed_layers member","mechanism":"short unique name","hypothesis":"text",
                        "expected_counter":"request_ms or kernel_event_ms (exact field, no units/prose)",
                        "direction":"down or up","f":"number in (0,1]","local_speedup":"number >1",
                        "cost_s":"estimated seconds >0","falsification":"text"}},
                "other_policies":"one object with layer, rationale, expected_counter and direction"},
            "coder":{"layer":"copy selected plan layer exactly","rationale":"text","expected_counter":"exact measured field",
                     "direction":"down or up","knobs":"object of changed keys/values only","edits":"array, [] when changing only knobs"}}
    def invoke(role,ident,request,timeout):
        receipt={"role":role,"provider":ident,"timeout_s":timeout,"returned":False}
        metas.append(receipt)
        started=time.monotonic()
        try:
            value,meta=providers.invoke(ident,request,timeout)
            receipt.update(clean(meta),returned=True)
            return value
        except Exception as exc:
            receipt["error_class"]=type(exc).__name__
            raise
        finally:receipt["elapsed_s"]=time.monotonic()-started
    if policy=="vanilla_reactive":req["baseline"]={k:start_obs.get(k) for k in ("metric","unit")}
    req["counter_definitions"]={"request_ms":"full H1 fastest-tenth or H2 end-to-end request median"} if policy!="vanilla_reactive" else {}
    if w=="H2" and policy!="vanilla_reactive":req["counter_definitions"]["kernel_event_ms"]="sum of per-stream kernel event durations; overlap may occur"
    if policy=="autoopt_full":
        req.update(available_layers=["program_kernel","io_or_host_device","joint_2x2"],reference_counters=signals(start_obs))
        prompt="Return JSON alternatives with 2–8 distinct actionable mechanisms; each has layer, mechanism, hypothesis, expected_counter, direction (up/down), falsification, f (estimated covered request fraction), local_speedup, cost_s for a four-process ABBA. Fixed hardware and this one unchanged parent. Values are planning estimates. No patch menu."
        raw=invoke("planner",planner,{**req,"instruction":prompt},90)
        if w=="H2" and provider in providers.OPENCODE:
            fields=("layer","mechanism","hypothesis","expected_counter","direction","falsification","f","local_speedup","cost_s")
            alternatives=raw.get("alternatives")
            decision["public_planner_alternatives"]=[{k:item[k] for k in fields if k in item}
                for item in alternatives[:8] if isinstance(item,dict)] if isinstance(alternatives,list) else []
        plan,decision["ranked_alternatives"]=rank_interventions(raw,start_obs,history,decision["parent_sha"])
    else:
        prompt="Return JSON with layer, rationale, expected_counter and direction only. Plan one legal change."
        plan=invoke("planner",planner,{**req,"instruction":prompt},90)
    decision["selected_plan"]=plan
    candidate=invoke("coder",coder,{**req,"plan":plan,"instruction":"Return JSON with layer, rationale, expected_counter, direction, knobs (changed values only), edits (list of {path,old,new} unique source regions). Propose one concrete open-source or host pipeline intervention. Preserve reference and full timing. No shell or data access."},90 if provider=="codex" else 45)
    if plan and candidate.get("layer")!=plan.get("layer"):raise ValueError("planner/coder layer mismatch")
    return candidate


def campaign(w,policy,provider,session,gpu,base):
    session_key=[w,policy,provider,session]
    dest=OUT/"open"/w/provider/policy/str(session)
    protocol={"version":2,"workload":w,"policy":policy,"provider":provider,"session":session,"slots":6,
              "fixture_sha256":digest([sources(w),DEFAULT[w],hashlib.sha256((PACK/"hardware_suite.py").read_bytes()).hexdigest(),
                                       hashlib.sha256((PACK/"host_pipeline.cu").read_bytes()).hexdigest()])}
    lock=dest/"campaign-contract.json"
    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError("sealed H20 campaign contract has changed")
    if not lock.exists():
        if (dest/"trace.jsonl").exists():raise ValueError("existing trace has no matching campaign contract")
        save(lock,protocol)
    if (dest/"summary.json").exists():return json.loads((dest/"summary.json").read_text())
    baseline={"knobs":DEFAULT[w],"edits":[]}
    refpath=dest/"reference.json"
    if not refpath.exists():save(refpath,measure(w,baseline,"L1",gpu,base))
    reference=json.loads(refpath.read_text())
    parent_sha=digest([w,reference.get("device"),reference.get("source_digest"),reference.get("spec_sha256"),"L1",DEFAULT[w]])
    history=lines(dest/"trace.jsonl")
    for slot in range(len(history)+1,7):
        row={"slot":slot,"workload":w,"policy":policy,"session":session,"provider":provider,"score":None,"model_calls":[],"parent_sha":parent_sha}
        dispatched=dest/("dispatch-"+str(slot)+".json")
        prepared=dest/("prepared-"+str(slot)+".json")
        if dispatched.exists() and not prepared.exists():
            row["error"]="previously dispatched slot interrupted before a full proposal was saved; proposal credit consumed"
            append(dest/"trace.jsonl",row);history.append(row);continue
        if not dispatched.exists():save(dispatched,{"slot":slot,"session":session})
        try:
            link=history[-1].get("joint_pending_with") if history else None
            if link:
                a=next(v for v in history if v["slot"]==link);b=history[-1]
            if prepared.exists():
                row=json.loads(prepared.read_text());candidate=row["proposal"];spec=row["spec"]
            else:
                if link:
                    knobs={}
                    for arm in (a,b):
                        for k,v in arm["spec"]["knobs"].items():
                            if v!=DEFAULT[w][k]:
                                if k in knobs and knobs[k]!=v:raise ValueError("incompatible joint knobs")
                                knobs[k]=v
                    candidate={"layer":"joint_2x2","knobs":knobs,"edits":a["spec"]["edits"]+b["spec"]["edits"],"rationale":"controller-composed independent program and host changes"}
                    row["parents"]=[a["slot"],b["slot"]]
                else:
                    candidate=get_proposal(w,policy,provider,history,reference,session,row["model_calls"],row)
                row["proposal"]=candidate
                spec=validate(w,candidate,policy)
                if spec==baseline or any(s.get("spec")==spec for s in history):raise ValueError("duplicate proposal")
                if actual_layer(w,spec)!=candidate["layer"]:raise ValueError("effective edits and selected layer differ")
                row["spec"]=spec;save(prepared,row)
            path=dest/("slot-"+str(slot)+".json")
            obs=json.loads(path.read_text()) if path.is_file() else abba(w,spec,"L1",gpu,base,block_id=[session_key,"slot",slot])
            row.update(mechanism_result(obs,row.get("selected_plan")))
            row["both_pairs_improve"]=all(r>1 for r in obs["paired_speedups"])
            row.update(spec=spec,score=obs["speedup"],signals={"mean_request_ms":statistics.mean(r["metric"] for r in obs["records"][1:3])},evidence="slot-"+str(slot)+".json")
            save(dest/row["evidence"],obs)
            if link:
                cells={"P":reference["metric"],"P+A":a["signals"]["mean_request_ms"],"P+B":b["signals"]["mean_request_ms"],"P+A+B":row["signals"]["mean_request_ms"]}
                row["factorial"]={"cells_ms":cells,"interaction_ms":cells["P+A"]+cells["P+B"]-cells["P"]-cells["P+A+B"]}
            # Joint test consumes the next slot, with no additional model credit.
            if policy=="autoopt_full" and slot<6 and row["both_pairs_improve"] and not any(r.get("parents") for r in [*history,row]):
                partner=next((s for s in history if s.get("both_pairs_improve") and {s.get("proposal",{}).get("layer"),candidate["layer"]}=={"program_kernel","io_or_host_device"}),None)
                if partner: row["joint_pending_with"]=partner["slot"]
        except Exception as exc:row["error"]=clean(str(exc))[:400]
        append(dest/"trace.jsonl",row);history.append(row)
    winners=sorted((r for r in history if r.get("score")),key=lambda r:r["score"],reverse=True)[:2]
    validfile=dest/"validation.json"
    results=json.loads(validfile.read_text()) if validfile.exists() else {}
    for r in winners:
        k=str(r["slot"])
        if k not in results:
            results[k]=abba(w,r["spec"],"L2",gpu,base,block_id=[session_key,"L2",k]);save(validfile,results)
    passing=[r for r in winners if all(v>1 for v in results[str(r["slot"])]["paired_speedups"])]
    winner=max(passing,key=lambda r:results[str(r["slot"])]["speedup"],default=None)
    spec=winner["spec"] if winner else baseline
    seal={"spec":spec,"spec_sha256":digest(spec),"slot":winner["slot"] if winner else None,
          "paired_validation_speedup":results[str(winner["slot"])]["speedup"] if winner else 1.0,
          "selection":"both L2 pair ratios improve; maximize their mean; otherwise retain baseline"}
    sealed=dest/"seal.json"
    if sealed.exists() and json.loads(sealed.read_text())!=seal:raise ValueError("campaign seal drift")
    save(sealed,seal)
    final=abba(w,spec,"L3",gpu,base,block_id=[session_key,"sealed-L3"]) if w=="H2" else None
    audit=factorial_audit(w,history,results,dest,gpu,base,session_key) if policy=="autoopt_full" else None
    result={"workload":w,"policy":policy,"provider":provider,"session":session,"seal":seal,"holdout":final,"diagnostic_factorial":audit,
            "reference":str(refpath.relative_to(OUT)),"trace":str((dest/"trace.jsonl").relative_to(OUT)),
            "attempted_slots":len(history),"model_call_limit":12,"returned_model_calls":sum(sum(bool(m.get("returned")) for m in r.get("model_calls",[])) for r in history),
            "attempted_model_calls":sum(len(r.get("model_calls",[])) for r in history),
            "validation_results":{k:{"speedup":v["speedup"],"paired_speedups":v["paired_speedups"]} for k,v in results.items()}}
    save(dest/"summary.json",result);return result


def factorial_audit(w,history,results,dest,gpu,base,key):
    joint_rows=[r for r in history if r.get("score") and actual_layer(w,r["spec"])=="joint_2x2"]
    if not joint_rows:return {"available":False,"reason":"no measured joint candidate in the six decision slots"}
    joint=max(joint_rows,key=lambda r:(bool(r.get("parents")),r["score"]))
    spec=joint["spec"];parts={}
    for label,host in (("P+A",False),("P+B",True)):
        knobs={k:v for k,v in spec["knobs"].items() if ((w=="H1" or k in ("pinned","streams"))==host)}
        edits=[e for e in spec["edits"] if (e["path"]=="guide_bench.cu")==host]
        parts[label]=validate(w,{"layer":"io_or_host_device" if host else "program_kernel","edits":edits,"knobs":knobs},"autoopt_full")
    parts["P+A+B"]=spec
    rows={digest(r["spec"]):results[str(r["slot"])] for r in history if r.get("spec") and str(r["slot"]) in results}
    values={};references=[];extra=0;paths={}
    for label,cell in parts.items():
        if digest(cell) in rows:data=rows[digest(cell)]
        else:
            f=dest/("audit-"+digest(cell)[:14]+".json")
            if f.exists():data=json.loads(f.read_text())
            else:
                data=abba(w,cell,"L2",gpu,base,block_id=[key,"audit",label]);save(f,data)
            extra+=1;paths[label]=f.name
        values[label]=statistics.mean(r["metric"] for r in data["records"][1:3])
        references.extend(data["records"][i]["metric"] for i in (0,3))
    values["P"]=statistics.mean(references)
    return {"available":True,"level":"L2","unit":"ms","joint_slot":joint["slot"],"cells":values,
            "interaction_savings_ms":values["P+A"]+values["P+B"]-values["P"]-values["P+A+B"],
            "extra_ABBA_blocks":extra,"extra_evidence":paths,"scope":"post-seal diagnostic; no eligibility or winner changes"}

def canonical_summary(check):
    logit=check.get("logit_check") or {}
    passed=(check.get("gate") is True and logit.get("logits")==100000 and logit.get("different_f32_bits")==0 and
            logit.get("nonfinite")==0 and logit.get("predictions_equal") is True and check.get("same_weights_as_guide") is True)
    return {"logits_matched":passed,"logit_check":{k:v for k,v in logit.items() if isinstance(v,(int,float,bool))},
            **{k:check.get(k) for k in ("candidate_id","accuracy","correct_images","weights_sha256","prediction_sha256","same_weights_as_guide")}}



def run(execute=False):
    from ..remote_h20 import status
    ssh=status()
    report={"ssh":ssh,"workloads":{w:{"measured":False,"paired_speedups":None,"oracle":oracle} for w,oracle in ORACLE.items()},
            "scope":"current H20 only; no substitution of historical or CPU results",
            "design":{"sessions_per_policy":2,"slots":6,"policies":list(POLICIES),"H1_final":"100/10000/1000 once across the sealed H1 campaign winners, selected using L2 only","H2_oracle":"all elements; unseen shape/seed; steady-state allocated buffers"}}
    report["workloads"]["H1"]["logits_matched"]=None
    previous=OUT/"h20-summary.json"
    if not execute or not ssh["available"]:
        if previous.exists():
            old=json.loads(previous.read_text())
            if any(v.get("measured") for v in old.get("workloads",{}).values()):return old
        save(previous,report);return report
    devices=ssh.get("idle",[])
    if not devices:raise RuntimeError("no idle H20 device")
    base=remote.WORK+"/suite-v4";package_sha=deploy(base)
    with remote.lease(devices[0],"h20-open-search",ttl=48*3600) as gpu:
        canonical_path=OUT/"canonical.json"
        active=next(v for v in ssh["gpus"] if int(v["index"])==gpu)
        canonical_identity=digest([package_sha,active.get("uuid")])
        prior=json.loads(canonical_path.read_text()) if canonical_path.is_file() else {}
        if prior.get("logits_matched") is True and prior.get("input_device_sha256")==canonical_identity:
            canon=prior
        else:
            check=json.loads(remote.run("cd "+Q(base)+ " && CUDA_VISIBLE_DEVICES="+str(gpu)+" timeout 174s python3 kit/run.py pa1-unified --canonical-c2 --execute --pa1 "+Q(base+"/pa1")+" --unified-source "+Q(base+"/unified")+" --train-images "+Q(base+"/pa1/data/processed/train_images.f32")+" --train-labels "+Q(base+"/pa1/data/processed/train_labels.i32")+" --out "+Q(base+"/canonical"),180))
            canon=canonical_summary(check)
            canon["input_device_sha256"]=canonical_identity
            save(canonical_path,canon)
        if not canon["logits_matched"]:raise ValueError("canonical-c2 100000-bitwise-logit gate failed")
        report["workloads"]["H1"]["logits_matched"]=True
        report["workloads"]["H1"]["logit_scope"]="fixed canonical unified model versus guide; candidate H1 request scoring separately gates every prediction"
        for w in ORACLE:
            demos=[]
            for provider in ("deepseek","codex"):
                for policy in (POLICIES if provider=="deepseek" else ("autoopt_full",)):
                    for session in (1,2):demos.append(campaign(w,policy,provider,session,gpu,base))
            ratios=[d["holdout"]["paired_speedups"] for d in demos if d.get("holdout") and d["holdout"].get("paired_speedups")]
            if w=="H1":
                chosen=max(demos,key=lambda d:d["seal"]["paired_validation_speedup"])
                choice={"spec":chosen["seal"]["spec"],"basis":"maximum paired L2 speedup; no H1 L3 data used",
                        "policy":chosen["policy"],"provider":chosen["provider"],"session":chosen["session"]}
                path=OUT/"h1-final-seal.json"
                if path.exists() and json.loads(path.read_text())!=choice:raise ValueError("global H1 seal drift")
                save(path,choice)
                finalfile=OUT/"h1-final.json"
                if not finalfile.exists():
                    save(finalfile,measure(w,choice["spec"],"L3",gpu,base,ticket="sealed-h1-"+digest(choice)[:32]))
                final=json.loads(finalfile.read_text())
                report["workloads"][w].update(official_metric_ms=final["metric"],official_evidence=finalfile.name,
                    final_spec_sha256=final["spec_sha256"],standard_timed_runs=1)
                chosen_val=chosen["validation_results"].get(str(chosen["seal"]["slot"]),{})
                ratios=chosen_val.get("paired_speedups")
            report["workloads"][w].update(measured=True,campaigns=demos,paired_speedups=ratios or None,
                paired_speedup_scope="selected quick L2 ABBA; official H1 score measured once" if w=="H1" else "held-out H2 shape/seed per campaign")
            save(OUT/"h20-summary.json",report)
    return report


def host_check():
    """Run a host-only regression on the real shared double-precision oracle."""
    files=manifest()
    if not all(p.is_file() for p in files.values()):raise ValueError("incomplete deployment manifest")
    compiler=shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if not compiler:raise RuntimeError("host C++ compiler unavailable")
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/"oracle"
        subprocess.run([compiler,"-O2","-std=c++17","-x","c++","-DAUTOOPT_HOST_ORACLE_SMOKE",
                        str(PACK/"host_pipeline.cu"),"-o",str(exe)],check=True,timeout=45)
        obs=json.loads(subprocess.check_output([str(exe)],text=True,timeout=10))
    if obs.get("scope")!="CPU oracle smoke" or obs.get("elements_checked")!=7119 or obs.get("corruption_controls")!=5 or obs.get("gpu_metric") is not None:
        raise ValueError("host oracle or corruption controls failed")
    obs.update(cuda_execution=False,remote_execution=False,manifest_entries=len(files),
               shared_harness_sha256=hashlib.sha256((PACK/"host_pipeline.cu").read_bytes()).hexdigest(),candidate_sha256=hashlib.sha256((PACK/"rmsnorm_candidate.cuh").read_bytes()).hexdigest())
    from .h20_controller_check import check
    save(OUT/"h20-contract-audit.json",check())
    save(OUT/"h2-host-check.json",obs)
    return obs


if __name__=="__main__":
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group()
    group.add_argument("--execute",action="store_true")
    group.add_argument("--host-check",action="store_true",help="CPU oracle and manifest only; no remote connection")
    opt=p.parse_args()
    result=host_check() if opt.host_check else run(opt.execute)
    print(json.dumps(result,ensure_ascii=False))
