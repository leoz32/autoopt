"""Public v4 and v6 open-evolution modes; each simulation campaign has its own process."""
import argparse
from contextlib import ExitStack, redirect_stdout
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from .schemas import digest, folder, name, save

INTERLEAVED = "history-positive-2x2"
FROZEN = "frozen-exp5"
REGISTERED = "paper-exp8-multimodel-interleaved"


def archived(study):
    return study.startswith("paper-exp5-")


def check_controller():
    """Exercise the production next-slot branch with known counters, in a temporary ledger."""
    from . import exp8
    from . import exp8_native as native

    args = ("fixture", "gemm_tiled", "autoopt_full", 0)
    base = {"source": "program-0", "knobs": {"cache": 0}, "block": [8, 4]}
    p = {**base, "source": "program-a"}
    other = {**base, "source": "program-b", "knobs": {"cache": 1}}
    h = {**other, "knobs": {"cache": 2}}
    probe = {**base, "knobs": h["knobs"]}
    joined = {**p, "knobs": h["knobs"]}
    outcomes=[]
    for projection_score in (80,105):
        cycles={digest(st):v for st,v in [(base,100),(p,90),(other,85),(h,75),(probe,projection_score),(joined,65)]}
        def recorded_observation(workload, sid, level, state):
            key=digest(state);value=cycles[key]
            return {"correct":True,"compiled":True,"cycles":value,"level":level,"counters":{"cycles":value},
                    "eval_s":.01,"state_sha":key,"artifact":"synthetic:"+key}
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            out=Path(tmp)
            stack.enter_context(patch.object(exp8,"OUT",out))
            stack.enter_context(patch.object(native,"OUT",out))
            stack.enter_context(patch.object(native,"seed",return_value=base))
            stack.enter_context(patch.object(native,"measure",side_effect=recorded_observation))
            invocations=stack.enter_context(patch.object(exp8,"call",side_effect=AssertionError("an automatic slot called a model")))
            path=out/"sessions"/exp8.tag(*args)
            parents=[base,p,other]
            sources=[p,other,h]
            for slot,(parent,st,layer) in enumerate(zip(parents,sources,("program","joint","architecture")),1):
                for snapshot in (parent,st):
                    native.snapshot(snapshot)
                row={"slot":slot,"status":"valid","parent_cycles":cycles[digest(parent)],"parent_sha":digest(parent),
                     "state_sha":digest(st),"changed_layer":layer,"origin":"open_model",
                     "observations":[recorded_observation(args[1],0,"L1",st)]}
                save(path/f"slot-{slot}"/"result.json",row)
            row=exp8.slot(args,4)
            if row["origin"]!="automatic_composition" or row["source_slots"]!=[1,3] or len(set(row["axis_parents"]))!=2:
                raise ValueError("failed to compose historical single-axis improvements from different parents")
            if not (path/"slot-4"/"result.json").is_file() or invocations.call_count:
                raise ValueError("automatic decision or model budget mismatch")
            passed=projection_score<100
            if row["both_projections_positive"]!=passed or bool(row["observations"])!=passed:
                raise ValueError("incorrect common-baseline verification")
            if passed and row.get("state_sha")!=digest(joined):
                raise ValueError("unexpected composition")
            outcomes.append({"slot":row["slot"],"source_slots":row["source_slots"],"different_original_parents":True,
                             "common_baseline_cycles":100,"program_projection_cycles":90,"arch_projection_cycles":projection_score,
                             "joint_cycles":row["observations"][-1]["cycles"] if passed else None,
                             "status":row["status"],"model_calls":invocations.call_count})
    return {"check":"production next-slot controller","scope":"synthetic observation regression test","native_simulations":0,
            "provider_calls":0,"cases":outcomes}


def dispatch(study, controller, action):
    study=name(study)
    out=folder(study)
    summary=out/"summary.json"
    if action=="check":
        if controller!=INTERLEAVED:
            raise ValueError("the controller check applies to history-positive-2x2")
        return check_controller()
    if controller==FROZEN:
        compatible={"paper-exp5-open","paper-exp5-live-open-evolution","paper-exp5-harddeadline-deepseek",
                    "paper-exp5-transport-v1","paper-exp5-codex-policy-controls"}
        if study not in compatible:
            raise ValueError("select a paper-exp5-* study for the frozen-exp5 mode")
        if summary.is_file():
            return json.loads(summary.read_text())
        if action=="report":
            raise FileNotFoundError("archived study summary unavailable")
        os.environ["AUTOOPT_EXP5_STUDY"]=study
        from . import exp5
        return exp5.run()
    if controller!=INTERLEAVED or archived(study):
        raise ValueError("select a fresh study name for history-positive-2x2; archived v4 studies stay sealed")
    if summary.is_file():
        report=json.loads(summary.read_text())
        if report.get("study")!=study or report.get("planned_sessions")!=108 or "completed_slots" not in report:
            raise ValueError("the selected workspace belongs to a different experiment")
        if action=="report" or (report.get("closed_sessions")==108 and report["completed_slots"]==648):
            return report
    if action=="report":
        raise FileNotFoundError("study has no recorded summary")
    from ..paths import require_assets
    require_assets("pa1-contest")
    os.environ.setdefault("AUTOOPT_CODEX_MODEL","gpt-6.2-sol")
    os.environ.setdefault("AUTOOPT_CLI_REASONING","low")
    os.environ.setdefault("AUTOOPT_CODEX_ISOLATED","1")
    from . import exp8,exp8_native
    # This module is a dedicated child process so the geometry, scoped source index
    # and local study directory never leak into another caller or archived v4 replay.
    exp8_native.STUDY=study
    exp8_native.OUT=exp8.OUT=out
    try:
        results=exp8.run()
    except BlockingIOError:
        return {"study":study,"status":"in_progress","summary":"summary.json" if summary.is_file() else None}
    from . import exp8_audit
    exp8_audit.audit()
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",required=True)
    p.add_argument("--controller",choices=(FROZEN,INTERLEAVED),required=True)
    p.add_argument("--action",choices=("run","report","check"),default="run")
    args=p.parse_args()
    with redirect_stdout(sys.stderr):
        result=dispatch(args.study,args.controller,args.action)
    print(json.dumps(result,ensure_ascii=False))
