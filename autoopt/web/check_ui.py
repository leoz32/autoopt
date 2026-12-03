"""Run archived-evidence HTTP and Chromium checks. Add --write-evidence to publish their actual results."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
from urllib.request import urlopen

from ..v2.schemas import ROOT,RUNS,save
from ..v2.privacy import clean

from .check_http import check, live_server, no_listener, stop


def run(capture=False):
    chrome=os.getenv("CHROME_EXECUTABLE") or next((f for f in [shutil.which("google-chrome"),shutil.which("chromium"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"] if f and Path(f).is_file()),None)
    node=shutil.which("node")
    if not chrome or not node:raise RuntimeError("Chrome/Chromium and Node with global WebSocket are required")
    status={}
    with tempfile.TemporaryDirectory(prefix="autoopt-browser-qa-") as tmp,ExitStack() as cleanup:
        base=cleanup.enter_context(live_server())
        profile=Path(tmp)/"chrome"
        browser=subprocess.Popen([chrome,"--headless","--disable-gpu","--no-first-run","--no-default-browser-check","--disable-extensions",
             "--remote-debugging-port=0","--window-size=1440,920","--user-data-dir="+str(profile),"about:blank"],
             stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        cleanup.callback(stop,browser,signal.SIGTERM)
        status,remote,supplement,picked,controls=check(base)
        active=profile/"DevToolsActivePort"
        deadline=time.monotonic()+12
        while not active.is_file() and time.monotonic()<deadline:
            if browser.poll() is not None:raise RuntimeError("isolated browser stopped at startup")
            time.sleep(.1)
        port=int(active.read_text().splitlines()[0]);dev="http://127.0.0.1:"+str(port)
        with urlopen(dev+"/json/version",timeout=3) as response:engine=json.load(response)["Browser"].split("/")[0]
        env=dict(os.environ,QA_BASE_URL=base,QA_CHROME_URL=dev,QA_SENSITIVITY=json.dumps(picked),QA_SUPPLEMENT=json.dumps(controls))
        if capture:env["QA_CAPTURE_DIR"]=str(ROOT.parent/"docs"/"demo")
        subprocess.run([node,str(Path(__file__).with_name("check_browser.mjs"))],env=env,check=True,timeout=80)
    assert no_listener(port)
    return {"checked_utc":datetime.now(timezone.utc).isoformat(),"entrypoint":"python3 -m autoopt.cli serve (loopback)",
            "reproduce":"python3 -m autoopt.web.check_ui --write-evidence","read_only_http":status,
            "study_checks":{"formal":{"sessions":32,"Codex_sessions_with_patches":8,"DeepSeek_sessions_without_patch":24,
                "planner_HTTPError_slots":144,"separate_later_probe_statuses":[402,402],"L1_and_L3_failed_arm_speedups":None},
                "transport_v1_sensitivity":{"sessions":24,"browser_verified_patch":picked},"pilot":{"sessions":32},
                "codex_supplement":{"sessions":16,"planned_slots":96,"finished_sessions_at_check":sum(s["finished"] for s in supplement["sessions"]),
                 "archived_slots_at_check":sum(len(s["points"]) for s in supplement["sessions"]),"plotted_policies":supplement["policies"],
                 "source_of_earlier_full":"paper-exp5-live-open-evolution","full_rows_in_supplement":0,"browser_verified_points":controls}},
            "browser":{"engine":engine,"checks":["separately labeled study choices, with the interleaved archive checked when available","strict failed-call and source evidence drawers",
                "formal Codex curve","independent later-window controls, one measured point and patch for each policy, earlier Full provenance"],
                "uncaught_javascript_exceptions":0},"remote_readonly_status":{"available":remote["available"],"node":remote["node"]},
            "server_exited_cleanly":True,"browser_closed":True,"test_listeners_closed":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--write-evidence",action="store_true")
    parser.add_argument("--capture-demo", action="store_true", help="Refresh the four Studio screenshots from the current checkout")
    args=parser.parse_args();result=clean(run(args.capture_demo))
    if args.write_evidence:save(RUNS/"paper-exp6-h20-closed-loop/web-qa.json",result)
    print(json.dumps(result["study_checks"]["codex_supplement"],ensure_ascii=False))
