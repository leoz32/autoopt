"""Loopback-only HTTP console for the local AutoOpt experiments."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from . import evolution, platforms
from ..paths import DISPLAY_NAMES, availability, require_assets
from ..packed_evidence import read_json
from ..v2.privacy import clean as public_clean
from ..v2 import providers
from ..v2.boards import registry, lease, component_reports
from ..v2.ledger import lines
from ..v2.schemas import ROOT, RUNS, name, save

STATIC = Path(__file__).parent / "static"
LOCAL_HOST = socket.gethostname()
TASKS = ("pa1-contest","pa2-contest","pa1-basic","pa2-basic")
POLICIES = ("autoopt_full","forgekernel_like_single_layer","vanilla_reactive")
JOBS = {}
JOBS_LOCK = threading.Lock()
SECRET_FIELDS = {"api_key","authorization","access_token","refresh_token","reasoning_content","chain_of_thought","thinking"}
TOKEN_PATTERN = re.compile(r"(?i)\b(?:oc_s[k]_[A-Za-z0-9_-]+|s[k][-](?:proj-)?[\w.-]{12,}|A[I]za[\w-]{20,}|Bearer\s+[^\s,;]+|(?:[A-Z_]+_API_KEY)\s*=\s*\S+)")


def clean(value):
    if isinstance(value,dict): return {k:clean(v) for k,v in value.items() if k.lower() not in SECRET_FIELDS}
    if isinstance(value,list): return [clean(v) for v in value]
    if isinstance(value,str): return TOKEN_PATTERN.sub("[redacted]",value.replace(LOCAL_HOST,"local-dev-host"))
    return value


def read(p, default=None):
    return read_json(p, default)


def study_path(ident):
    target=RUNS/name(ident)
    if target.is_symlink(): raise ValueError("study link is outside the experiment inventory")
    return target


def studies():
    result=[]
    for p in sorted(RUNS.glob("*"),key=lambda x:x.name):
        if p.name.startswith(".") or not p.is_dir() or p.is_symlink(): continue
        has_ledger=(p/"ledger.jsonl").is_file()
        has_report=(p/"summary.json").is_file()
        result.append({"id":p.name,"ledger":has_ledger,"summary":has_report,
                       "sealed":p.name.startswith("paper-") or (p/"holdout-seal.json").is_file(),
                       "modified":p.stat().st_mtime})
    return result


def study(ident):
    path=study_path(ident)
    if not path.is_dir(): raise ValueError("study does not exist")
    records=lines(path/"ledger.jsonl")
    objectives={r["physical_key"]:r for r in lines(path/"objectives.jsonl")}
    records=[objectives.get(r.get("physical_key"),r) for r in records]
    recorded={r.get("physical_key") for r in records}
    records.extend(r for key,r in objectives.items() if key not in recorded)
    if not records:
        # Legacy runs keep one observation per target, with a different layout.
        for target in sorted(path.glob("*/results/*.json")):
            old=read(target); obs=old.get("observation",{})
            records.append({"candidate_id":old["candidate"]["id"],"task_id":target.parent.parent.name,
                            "fidelity":"legacy","observation":obs,"outcome_class":old.get("state"),
                            "applicable_conditions":{"slice_id":obs.get("scope","archive")},"hypothesis":old["candidate"].get("hypothesis"),
                            "artifact":str(target.relative_to(path))})
    summary=read(path/"summary.json",{})
    matrix=read(path/"matrix.json",{})
    if not matrix and ident=="paper-exp4-pa1-coldstart":
        cells={"P":"baseline_unopt","P+A":"partial_fc","P+B":"split48","P+A+B":"partial_fc_split48"}
        validation={k:{"id":cid,"cycles_per_image":r["observation"]["metric"],"artifact":r["artifact"]}
                    for k,cid in cells.items() for r in records if r["fidelity"]=="L2" and r["candidate_id"]==cid}
        if len(validation)==4:matrix={"A":"partial_fc","B":"split48","validation":validation}
    decisions=lines(path/"decisions.jsonl")[-150:]
    proposed=read(path/"proposal.json",{})
    if proposed.get("id"):
        for event in decisions:
            if event.get("step") in ("plan","code","assess") and event.get("rationale"):
                event.setdefault("candidate_id",proposed["id"])
    return {"id":ident,"records":records,"summary":summary,
            "archive_reports":component_reports(ident),"matrix":matrix,"decisions":decisions,"guard_suite":read(path/"self-test.json",{}),
            "violations":lines(path/"violations.jsonl")[-100:],"sealed":ident.startswith("paper-") or (path/"holdout-seal.json").exists()}


def patch(ident, candidate):
    path=study_path(ident)/"sandboxes"/name(candidate)
    if path.parent.is_symlink() or path.is_symlink(): raise ValueError("invalid candidate directory")
    payload=read(path/"patch.json",{})
    return {"candidate":candidate,"payload":payload}


def resource_status():
    gpus=[]
    driver=shutil.which("nvidia-smi")
    if driver:
        try:
            p=subprocess.run([driver,"--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
                              "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=2)
            if p.returncode==0:
                for r in csv.reader(p.stdout.splitlines(),skipinitialspace=True):
                    if len(r)==6:gpus.append(dict(zip(("index","uuid","name","capacity_mib","used_mib","sm_utilization"),r)))
        except (OSError,subprocess.TimeoutExpired): pass
    docker_state="unavailable"
    if shutil.which("docker"):
        try:
            p=subprocess.run(["docker","--context",os.getenv("AUTOOPT_DOCKER_CONTEXT","colima"),"info","--format","{{.ServerVersion}}"],
                             capture_output=True,text=True,timeout=1.5)
            docker_state=p.stdout.strip() if p.returncode==0 else "offline"
        except (OSError,subprocess.TimeoutExpired): docker_state="offline"
    with registry() as active: leases=[dict(r,remaining_s=max(0,int(r.get("renewed_at",r["acquired_at"])+r["ttl_s"]-time.time()))) for r in active]
    files=("run.py","run06.py","pa2_checks.py","compare_qor.py","README.md")
    for row in leases:row["host"]="local-dev-host" if row["host"]==LOCAL_HOST else "peer-host"
    return {"host":"local-dev-host","gpus":gpus,"leases":leases,"cyclesim_slots":max(1,int(os.getenv("AUTOOPT_SIM_JOBS","2"))),
            "docker":docker_state,"h20_pack_ready":all((ROOT/"h20_server_pack"/f).is_file() for f in files)}


def selected(value, options):
    if value not in options: raise ValueError("unrecognized option")
    return value


def log_tail(path):
    if not path.is_file(): return []
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-20000))
        return f.read().decode(errors="replace").splitlines()[-100:]


def sessions():
    result=[]
    for p in sorted(RUNS.glob("*/web-session.json"),key=lambda p:p.stat().st_mtime,reverse=True):
        if p.parent.is_symlink(): continue
        item=read(p)
        if item:
            with JOBS_LOCK: owned=p.parent.name in JOBS
            if item.get("status") in ("queued","running") and not owned:
                item={**item,"status":"detached"}
            result.append(item)
    return result


def run_session(body):
    from ..v2 import policy_studio as studio
    if not isinstance(body.get("task"),str):raise ValueError("expected a task ID")
    custom=body["task"].startswith("custom:")
    if custom:
        task=body["task"]
        path_to_task=studio.custom_registry().get(name(task.removeprefix("custom:")))
        if not path_to_task: raise ValueError("unknown registered custom task")
        executable_task="custom:"+str(path_to_task)
    else:
        task=selected(body["task"],TASKS);executable_task=task
    ident=name(body["study"]);path=study_path(ident)
    if ident.startswith("paper-") or ident.startswith("c2-screen") or ident=="maze-dec02":
        raise ValueError("choose a new study; published measurements are sealed")
    if not custom:require_assets(task)
    policy=selected(body.get("policy","autoopt_full"),POLICIES)
    profile=body.get("profile") or ""
    if profile and studio.load_profile(name(profile)).get("task")!=task: raise ValueError("profile task mismatch")
    budget=float(body.get("budget_s",60)); steps=int(body.get("max_steps",3))
    if not (0<budget<=86400 and 1<=steps<=1000): raise ValueError("invalid budget or step count")
    gpu=body.get("gpu") or ""
    if gpu and not any(i["uuid"]==gpu for i in resource_status()["gpus"]): raise ValueError("unknown GPU")
    args=[sys.executable,"-B","-m","autoopt.cli","optimize","--task",executable_task,"--study",ident,"--policy",policy,
          "--budget-s",str(budget),"--max-steps",str(steps),"--session",ident]
    if profile: args+=["--profile",profile]
    for role in ("planner","coder"):
        provider=body.get(role)
        if provider: args+=["--"+role+"-provider",selected(provider,(*providers.DEFAULTS,"synthesis"))]
    with JOBS_LOCK:
        if path.exists() or ident in JOBS: raise ValueError("study exists; choose a new name to preserve its history")
        path.mkdir(parents=True)
        state={"study":ident,"task":task,"policy":policy,"profile":profile,"gpu":gpu,"created":time.time(),
               "budget_s":budget,"max_steps":steps,"status":"queued","pid":None}
        save(path/"web-session.json",state)
        stop=threading.Event()
        JOBS[ident]={"stop":stop,"process":None}
    def execute():
        from contextlib import nullcontext
        lock=lease("gpu:"+gpu,ident,"web optimization GPU binding",cancel_event=stop) if gpu else nullcontext()
        try:
            with lock:
                if stop.is_set(): raise InterruptedError("cancelled before execution")
                env=dict(os.environ,PYTHONUNBUFFERED="1",PYTHONDONTWRITEBYTECODE="1")
                if gpu: env["CUDA_VISIBLE_DEVICES"]=gpu
                with (path/"web.log").open("w",buffering=1) as output:
                    proc=subprocess.Popen(args,cwd=ROOT.parent,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                          text=True,errors="replace",env=env,start_new_session=True)
                    with JOBS_LOCK:
                        JOBS[ident]["process"]=proc
                        if stop.is_set(): os.killpg(proc.pid,signal.SIGTERM)
                    state.update(status="running",pid=proc.pid)
                    save(path/"web-session.json",state)
                    for line in proc.stdout: output.write(clean(line))
                    rc=proc.wait()
                    state.update(returncode=rc,status="cancelled" if stop.is_set() else ("completed" if rc==0 else "failed"))
        except Exception as exc: state.update(status="cancelled" if stop.is_set() else "failed",error=clean(str(exc)))
        finally:
            state["ended"]=time.time()
            save(path/"web-session.json",state)
            with JOBS_LOCK:JOBS.pop(ident,None)
    worker=threading.Thread(target=execute,daemon=True)
    with JOBS_LOCK: JOBS[ident]["thread"]=worker
    worker.start()
    return state


def stop_session(ident):
    with JOBS_LOCK:
        job=JOBS.get(ident)
        if not job: raise ValueError("no live web session with this name")
        job["stop"].set()
        p=job["process"]
        if p and p.poll() is None:
            try: os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError: pass
    return {"requested":ident}


def release(token):
    # A live benchmark must stop using its hardware before the OS lease is
    # made available to another session. Stale entries are pruned by registry.
    if not token:
        with registry() as rows: return {"active":len(rows),"pruned":True}
    with registry() as rows:
        row=next((r for r in rows if r["token"]==token),None)
    if not row: return {"released":True,"already_inactive":True}
    with JOBS_LOCK: owned=row["session_id"] in JOBS
    if owned: return stop_session(row["session_id"])
    raise ValueError("An external process still owns the resource. End your session before releasing it.")


def endpoints(method,path,q,data):
    from ..v2 import policy_studio as studio
    if method=="GET":
        if path=="/api/custom-tasks":
            from ..v2.workspace_cards import workspaces
            return {"tasks":studio.custom_cards(),"workspaces":sorted(workspaces())}
        if path=="/api/studies": return {"studies":studies(),"tasks":TASKS}
        if path=="/api/study": return study(q["id"][0])
        if path=="/api/patch": return patch(q["study"][0],q["candidate"][0])
        if path=="/api/resources": return resource_status()
        if path=="/api/gpu-targets": return platforms.registry()
        if path=="/api/clusters": return platforms.clusters(q.get("target",[None])[0])
        if path=="/api/platforms": return platforms.overview(read)
        if path=="/api/platforms/detail": return platforms.detail(read,q)
        if path=="/api/platforms/transfer": return platforms.transfer_detail(read,q)
        if path=="/api/remote": return evolution.remote()
        if path=="/api/evolution": return evolution.evolution(read,q)
        if path=="/api/evolution/patch": return evolution.patch(read,q)
        if path=="/api/providers":
            public=providers.public()
            public["bindings"]={**public["roles"],**providers.read_config().get("roles",{})}
            return public
        if path=="/api/policies":
            task=selected(q.get("task",["pa1-contest"])[0],TASKS)
            return {"defaults":studio.defaults(task),"profiles":studio.list_profiles(),"policies":POLICIES}
        if path=="/api/profile": return studio.load_profile(name(q["name"][0]))
        if path=="/api/violations/self-test":
            task=selected(q["task"][0],TASKS) if "task" in q else None
            return studio.simulate_violation_check(task,q.get("rule_id",[None])[0])
        if path=="/api/profiles": return {"profiles":studio.list_profiles()}
        if path=="/api/audit": return {"violations":lines(study_path(q["study"][0])/"violations.jsonl")[-100:]}
        if path=="/api/sessions": return {"sessions":sessions()}
        if path=="/api/log": return {"lines":log_tail(study_path(q["study"][0])/"web.log")}
    if method=="POST":
        if path in ("/api/custom-tasks/preview","/api/custom-tasks/create","/api/custom-tasks/l0"):
            from ..v2.workspace_cards import prepare, baseline_l0
            if path.endswith("/l0"):return baseline_l0(data)
            return prepare(data,write=path.endswith("/create"))
        if path=="/api/custom-tasks":return studio.save_custom_card(data)
        if path=="/api/providers/config":
            providers.update(data["id"],data["values"]);return providers.status(data["id"])
        if path=="/api/providers/roles":
            providers.update(roles=data["roles"]);return {"bindings":data["roles"],"active":providers.public()["roles"]}
        if path=="/api/providers/test": return providers.test_provider(data["id"])
        if path=="/api/profiles":
            studio.save_profile(name(data["name"]),data["spec"])
            return {"saved":data["name"]}
        if path=="/api/violations/preflight":
            task=selected(data["task"],TASKS)
            profile=data.get("profile") or studio.defaults(task)
            return studio.preflight(task,data["candidate"],profile,study=None)
        if path=="/api/resources/release": return release(data.get("token"))
        if path=="/api/sessions": return run_session(data)
        if path=="/api/sessions/stop": return stop_session(name(data["study"]))
    raise KeyError("unknown endpoint")


class Handler(BaseHTTPRequestHandler):
    server_version="AutoOpt"
    def log_message(self,format,*args): pass
    def send_bytes(self,status,content,mime):
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        self.send_header("Content-Length",str(len(content))); self.end_headers()
        self.wfile.write(content)
    def json(self,status,result):
        self.send_bytes(status,json.dumps(public_clean(clean(result)),ensure_ascii=False,allow_nan=False).encode(),"application/json; charset=utf-8")
    def route(self,method):
        try:
            host=self.headers.get("Host","")
            port=self.server.server_address[1]
            if host not in {f"localhost:{port}",f"127.0.0.1:{port}"}: return self.json(403,{"error":"invalid loopback host"})
            url=urlsplit(self.path)
            data={}
            if method=="POST":
                if (self.headers.get("Origin")!="http://"+host or
                    not secrets.compare_digest(self.headers.get("X-AutoOpt-CSRF",""),self.server.token)):
                    return self.json(403,{"error":"same-origin request and CSRF token required"})
                if self.headers.get_content_type()!="application/json": return self.json(415,{"error":"JSON required"})
                size=int(self.headers.get("Content-Length","0"))
                if not 0<size<=262144: return self.json(413,{"error":"invalid payload size"})
                data=json.loads(self.rfile.read(size))
                if not isinstance(data,dict): raise ValueError("JSON object required")
            if method=="GET" and url.path=="/api/bootstrap":
                return self.json(200,{"csrf":self.server.token,"tasks":TASKS,"task_aliases":DISPLAY_NAMES,"policies":POLICIES,"task_inputs":{t:availability(t) for t in TASKS}})
            if url.path.startswith("/api/"):
                return self.json(200,endpoints(method,url.path,parse_qs(url.query),data))
            match=re.fullmatch(r"/figures/f([1-9][0-9]?)\.svg",url.path)
            if method=="GET" and match and int(match[1]) in platforms.FIGURE_IDS:
                file=platforms.figure(int(match[1]))
                if not file.is_file() or file.is_symlink():return self.json(404,{"error":"figure unavailable"})
                return self.send_bytes(200,file.read_bytes(),"image/svg+xml")
            static={"/platforms.js":("platforms.js","text/javascript"),"/":("index.html","text/html"),"/app.js":("app.js","text/javascript"),
                    "/styles.css":("styles.css","text/css"),"/favicon.svg":("favicon.svg","image/svg+xml")}
            if method=="GET" and url.path in static:
                file,mime=static[url.path]
                return self.send_bytes(200,(STATIC/file).read_bytes(),mime+"; charset=utf-8")
            self.json(404,{"error":"not found"})
        except (KeyError,ValueError,TypeError,FileNotFoundError) as exc: self.json(400,{"error":str(exc)[:500]})
        except (ConnectionResetError,BrokenPipeError): return
        except Exception as exc: self.json(500,{"error":"Request failed. "+type(exc).__name__})
    def do_GET(self): self.route("GET")
    def do_POST(self): self.route("POST")


def serve(port=8765):
    with ThreadingHTTPServer(("127.0.0.1",port),Handler) as server:
        server.token=secrets.token_urlsafe(32)
        print(f"AutoOpt · http://127.0.0.1:{server.server_port}",flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
        finally:
            with JOBS_LOCK: running=list(JOBS.items())
            for ident,job in running:
                try: stop_session(ident)
                except ValueError: pass
            deadline=time.monotonic()+3
            for _,job in running:
                worker=job.get("thread")
                if worker:worker.join(max(0,deadline-time.monotonic()))
                proc=job.get("process")
                if proc and proc.poll() is None:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    if worker:worker.join(1)

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8765)
    serve(parser.parse_args().port)
