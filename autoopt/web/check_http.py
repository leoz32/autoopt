"""Check archived-evidence HTTP requests and the seven guards using only Python."""
import json
import signal
import socket
import subprocess
import sys
from contextlib import contextmanager
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

from ..v2.schemas import ROOT

SUPPLEMENT="paper-exp5-codex-policy-controls"


def no_listener(port):
    with socket.socket() as sock:return sock.connect_ex(("127.0.0.1",port))!=0


def stop(proc,signum):
    if proc.poll() is None:
        proc.send_signal(signum)
        try:proc.wait(timeout=7)
        except subprocess.TimeoutExpired:
            proc.kill();proc.wait(timeout=3)


def pick_point(data,get,policy=None,source_diff=False):
    for session in data["sessions"]:
        if policy and session["policy"]!=policy:continue
        for point in session["points"]:
            if not (point["status"]=="valid" and point["reasoning_summary"] and point["prediction"].get("direction") and
                    point["candidate_sha"] and point["best_l1_speedup"] is not None):continue
            query=urlencode({"study":data["study"],"session":session["id"],"slot":point["slot"]})
            patch=get("/api/evolution/patch?"+query,label="/api/evolution/patch ("+data["phase"]+(("/"+policy) if policy else "")+")")
            assert patch["available"] and patch["parent_sha"]==point["parent_sha"] and patch["candidate_sha"]==point["candidate_sha"]
            if not patch["source_diff"] and (source_diff or not patch["configuration_changes"]):continue
            return {"id":session["id"],"slot":point["slot"],"sha":point["candidate_sha"],"workload":session["workload"],
                    "session":session["session"],"policy":session["policy"],"direction":point["prediction"]["direction"]}
    raise ValueError("no qualifying L1 point for "+data["study"]+"/"+str(policy))


@contextmanager
def live_server():
    server=subprocess.Popen([sys.executable,"-B","-m","autoopt.cli","serve","--port","0"],cwd=ROOT.parent,
                            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    port=None
    try:
        greeting=server.stdout.readline().strip()
        if not greeting:
            raise RuntimeError("Local Web server failed to start: "+server.stderr.read()[-1600:])
        base=greeting.split()[-1]
        origin=urlsplit(base)
        if origin.hostname!="127.0.0.1" or not origin.port:
            raise RuntimeError("Local server did not announce a loopback address")
        port=origin.port
        yield base
    finally:
        stop(server,signal.SIGINT)
        server.stdout.close()
        server.stderr.close()
    if server.returncode!=0 or not no_listener(port):
        raise RuntimeError("Local Web server did not shut down cleanly")


def check(base):
    status={}
    def get(path,raw=False,label=None):
        with urlopen(base+path,timeout=24) as response:
            status[label or path]=response.status
            body=response.read()
        return body if raw else json.loads(body)
    page=get("/",True).decode()
    assert 'lang="en"' in page and "Cross-Layer GPU Optimization Studio" in page
    for path in ("/app.js","/styles.css","/favicon.svg","/platforms.js"):get(path,True)
    catalog=get("/api/gpu-targets")
    assert "local" in {t["id"] for t in catalog["targets"]}
    assert {"sm_70","sm_75","sm_80","sm_86","sm_89","sm_90","sm_90a","sm_100","sm_120"} <= {
        arch for row in catalog["architectures"] for arch in row["architectures"]
    }
    for path in ("/api/bootstrap","/api/studies","/api/resources","/api/providers","/api/policies","/api/profiles","/api/sessions",
                 "/api/profile?name=pa1-contest-default","/api/audit?study=paper-exp1-pa1-layers",
                 "/api/log?study=paper-exp1-pa1-layers"):get(path)
    archived_patch=get("/api/patch?study=paper-exp2b-pa2-trap-aware&candidate=radix")
    assert archived_patch["payload"]["region_replace"]
    layered=get("/api/study?id=paper-exp1-pa1-layers")
    assert set(layered["matrix"]["validation"])=={"P","P+A","P+B","P+A+B"}
    assert layered["records"]
    suite=get("/api/violations/self-test")
    assert suite["passed"]==suite["total"]==7 and suite["legal_control_passed"]
    remote=get("/api/remote"); strict=get("/api/evolution")
    ds=[s for s in strict["sessions"] if s["provider"]=="deepseek_pair"]
    cx=[s for s in strict["sessions"] if s["provider"]=="codex_pair"]
    assert strict["phase"]=="formal" and len(ds)==24 and len(cx)==8 and len(strict["sessions"])==32
    assert all(s["estimable"] for s in cx)
    assert all(s["finished"] and not s["estimable"] and s["holdout_speedup"] is None and
               all(p["best_l1_speedup"] is None for p in s["points"]) for s in ds)
    assert sum(s["error_counts"].get("HTTPError",0) for s in ds)==144
    assert [r["status"] for r in strict["postrun_transport_probes"]]==[402,402]
    invalid=get("/api/evolution/patch?"+urlencode({"study":strict["study"],"session":ds[0]["id"],"slot":1}),label="/api/evolution/patch (strict failure)")
    assert invalid=={"available":False}
    sens=get("/api/evolution?study=paper-exp5-transport-v1");assert sens["phase"]=="transport_v1" and len(sens["sessions"])==24
    picked=pick_point(sens,get,source_diff=True)
    pilot=get("/api/evolution?study=paper-exp5-open");assert pilot["phase"]=="pilot" and len(pilot["sessions"])==32
    supplement=get("/api/evolution?study="+SUPPLEMENT)
    assert supplement["phase"]=="codex_supplement" and set(supplement["policies"])=={"single_layer","vanilla_reactive"}
    assert supplement["supplement"]["registered_new_sessions"]==len(supplement["sessions"])==16
    assert supplement["supplement"]["slots"]==96 and supplement["supplement"]["previously_sealed_full_sessions"]==8
    assert supplement["supplement"]["paired_full_study"]==strict["study"] and all(r["policy"]!="autoopt_full" for r in supplement["sessions"])
    controls=[pick_point(supplement,get,p) for p in supplement["policies"]]
    assert len(status)==28 and all(code==200 for code in status.values())
    return status,remote,supplement,picked,controls


def main():
    with live_server() as base:
        results=check(base)
    print(json.dumps({"read_only_http":results[0],"count":len(results[0]),"guard_cases_passed":7,
                      "guard_cases_total":7,"legal_control_passed":True,"server_closed":True},indent=2))


if __name__=="__main__":
    main()
