"""Create a first task card by HTTP, then explicitly run its offline C++ baseline."""
import argparse
import json
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import secrets
import tempfile
import threading
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .server import Handler
from ..v2 import boards, policy_studio, workspace_cards
from ..v2.adapters import generic_repo


def browser_check(address,body,profile):
    import shutil, signal, subprocess, time
    from .check_http import stop
    choices=[os.getenv("CHROME_EXECUTABLE"),shutil.which("chromium"),shutil.which("google-chrome"),
             "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    chrome=next((c for c in choices if c and Path(c).is_file()),None)
    if not chrome or not shutil.which("node"):raise RuntimeError("Chrome and Node are required for --browser")
    proc=subprocess.Popen([chrome,"--headless","--disable-gpu","--no-first-run","--disable-extensions","--remote-debugging-port=0",
                           "--user-data-dir="+str(profile),"about:blank"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        active=profile/"DevToolsActivePort";end=time.monotonic()+15
        while not active.is_file() and time.monotonic()<end:time.sleep(.1)
        port=int(active.read_text().splitlines()[0])
        env=dict(os.environ,QA_BASE_URL=address,QA_CHROME_URL=f"http://127.0.0.1:{port}",QA_PROJECT_CARD=json.dumps(body) if body else "",QA_PLATFORM_CHECK="1" if body is None else "")
        subprocess.run(["node",str(Path(__file__).with_name("check_browser.mjs"))],env=env,check=True,timeout=60)
    finally:stop(proc,signal.SIGTERM)


def check(browser=False):
    with tempfile.TemporaryDirectory(prefix="autoopt-web-project-") as tmp:
        root=Path(tmp).resolve();project=root/"unregistered-card-project";project.mkdir()
        source="int square(int x) {\n    return x * x;\n}\n"
        kernel=project/"square.cpp";kernel.write_text(source)
        (project/"oracle.cpp").write_text('#include <cstdio>\nint square(int);\nint main(){std::printf("{\\"correct\\":%s,\\"metric\\":7,\\"counters\\":{}}",square(9)==81?"true":"false");}\n')
        body={"workspace":"algebra","id":"squared-int","description":"Optimize squared integer arithmetic.",
              "functions":[{"file":"square.cpp","function":"square","first":2,"last":2}],"frozen_files":["oracle.cpp"],
              "knobs_domain":{"tile":[1,2]},"default_knobs":{"tile":1},"deterministic":True,"resource":"cpu","timeout_s":25,
              "build_cmd":["c++","-std=c++17","square.cpp","oracle.cpp","-o","unit-test"],
              **{k:["./unit-test"] for k in generic_repo.LEVELS.values()},
              "result":{"format":"json","direction":"min","unit":"steps","correct":"correct","metric":"metric"}}
        assert not (project/"task.json").exists()
        with (patch.dict(os.environ,{"AUTOOPT_TRUSTED_WORKSPACES":json.dumps({"algebra":str(project)}),"AUTOOPT_TRUSTED_TASKS":""}),
              patch.object(workspace_cards,"ROOT",root),patch.object(policy_studio,"ROOT",root),
              patch.object(generic_repo,"RUNS",root/"runs"),patch.object(boards,"RUNS",root/"runs"),
              ThreadingHTTPServer(("127.0.0.1",0),Handler) as server):
            server.token=secrets.token_urlsafe(24)
            server.daemon_threads=True
            worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
            address="http://127.0.0.1:"+str(server.server_port)
            def request(endpoint,data=None):
                req=Request(address+"/api/custom-tasks"+endpoint,
                    data=json.dumps(data).encode() if data is not None else None,
                    headers={"Content-Type":"application/json","Origin":address,"X-AutoOpt-CSRF":server.token})
                with urlopen(req,timeout=45) as r:return json.load(r)
            def rejected(endpoint,data):
                try:request(endpoint,data)
                except HTTPError as e:assert e.code==400;return
                raise AssertionError("expected validation failure")
            try:
                initial=request("");assert initial["workspaces"]==["algebra"] and not initial["tasks"]
                rejected("/preview",{**body,"workspace":"other"})
                rejected("/preview",{**body,"frozen_files":["../oracle.cpp"]})
                rejected("/preview",{**body,"default_knobs":{"tile":3}})
                preview=request("/preview",body);assert not preview["saved"] and preview["manifest"]["workspace_dir"]=="."
                assert preview["editable_previews"][0]["source"].strip()=="return x * x;"
                assert not request("")["tasks"] and not (root/"runs").exists()
                kernel.write_text(source.replace("x * x","(x * x)"));rejected("/create",{**body,"preview_sha256":preview["preview_sha256"]})
                kernel.write_text(source)
                created=request("/create",{**body,"preview_sha256":preview["preview_sha256"]});assert created["saved"]
                assert [t["id"] for t in request("")["tasks"]]==[body["id"]] and not (root/"runs").exists()
                rejected("/l0",{"id":body["id"],"command":["ignored"]})
                o=request("/l0",{"id":body["id"]})["observation"]
                assert o["correct"] and o["metric"]==7 and o["unit"]=="steps" and o["fidelity"]=="L0"
                assert sorted(p.name for p in project.iterdir())==["oracle.cpp","square.cpp"]
                derived=request("",{"id":"squared-derived","base":body["id"],"description":"Keep the same bounded square function.",
                                   "default_knobs":{"tile":2},"editable_regions":["square.cpp:square"]})
                assert derived["base"]==body["id"] and len(request("")["tasks"])==2
                kernel.write_text("// shifted function boundary\n"+source)
                assert all(t["available"] is False for t in request("")["tasks"])
                rejected("/l0",{"id":body["id"]})
                kernel.write_text(source)
                if browser:browser_check(address,{**body,"id":"squared-in-browser"},root/"browser")
                with patch.dict(os.environ,{"AUTOOPT_TRUSTED_WORKSPACES":"{}"}):
                    assert not request("")["tasks"]
                    rejected("/l0",{"id":body["id"]})
                return {"started_without_manifest":True,"validated_before_saving":True,"changed_source_rejected":True,
                        "derived_card_compatible":True,"stale_edit_boundary_rejected":True,"workspace_revocation_checked":True,"browser_flow_verified":browser,"no_model_calls":True,"L0":{k:o[k] for k in ("fidelity","correct","metric","unit")}}
            finally:server.shutdown();worker.join()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--browser",action="store_true")
    print(json.dumps(check(ap.parse_args().browser)))
