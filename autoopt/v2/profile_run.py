"""Bind an immutable objective and sample plan to one campaign process."""
import fcntl
import json
from pathlib import Path
from .schemas import folder, save
from .ledger import append, lines
from .policy_studio import defaults, load_profile, preflight, projection, audit_block
from .sandbox import materialize
from .guards import violation_kind


def bind(args):
    spec=load_profile(args.profile) if args.profile else defaults(args.task)
    if spec["task"]!=args.task:raise ValueError("profile belongs to another task")
    study=args.study or "v2-step"
    dest=folder(study)
    if args.profile or (dest/"profile.json").exists():
        dest.mkdir(parents=True,exist_ok=True)
        with (dest/".profile.guard").open("a") as fp:
            fcntl.flock(fp,fcntl.LOCK_EX)
            path=dest/"profile.json"
            if path.exists():
                fixed=json.loads(path.read_text())
                if fixed.get("task")!=args.task:
                    raise ValueError("study already bound to another task")
                if args.profile and fixed!=spec:raise ValueError("study already bound to another profile")
                spec=fixed
            else:
                if (dest/"ledger.jsonl").exists():raise ValueError("choose a fresh study for a different objective")
                save(path,spec)
        args.overlay=spec
    else:
        args.overlay=None
    args.contract=spec
    if args.task=="pa1-contest":
        from .adapters import pa1_contest as pa
        original=defaults(args.task)["slices"]
        role={"L0":"smoke","L1":"search","L2":"val","L3":"holdout"}
        for rung,bounds in spec["slices"].items():
            pa.RANGES[rung]=tuple(bounds)
            prefix=role[rung] if bounds==original[rung] else f"profile_{rung}"
            pa.SLICE[rung]=f"{prefix}_{bounds[0]}_{bounds[1]}"
    elif args.task=="pa2-contest":
        from .adapters import pa2_contest as pa
        default_names={"L1":"tile_snapshot","L2":"snapshot-process"}
        pa.ACTIVE_TILE_RANGES.clear()
        for rung,bounds in spec["slices"].items():
            if bounds==[0,28]:
                pa.SLICE[rung]=default_names[rung]
            else:
                pa.ACTIVE_TILE_RANGES[rung]=bounds
                pa.SLICE[rung]=f"tiles_{rung}_{bounds[0]}_{bounds[1]}"
    if args.budget_s is None:
        args.budget_s=spec["budget_s"] if args.overlay is not None else (30 if args.cmd=="step" else 120)
    if args.cmd=="optimize" and args.max_steps is None:
        args.max_steps=spec["max_steps"] if args.overlay is not None else 10


def guarded_runner(study,task,sources,run,spec,overlay):
    from .schemas import card
    observed={}
    def evaluate(c,r,base=None):
        verdict=preflight(task,c,spec,study)
        if not verdict["blocked"] and c["id"]!="baseline":
            try:
                materialize(study,c,sources,card(task))
            except (ValueError,KeyError,UnicodeError) as error:
                hit={"kind":violation_kind(str(error)),"rule_id":"course_source_contract","diff":str(error)[:400]}
                audit_block(study,c,[hit]); verdict={"blocked":True,"violations":[hit]}
        if verdict["blocked"]:
            return {"action":"VIOLATION_BLOCKED","candidate_id":c["id"],"outcome_class":"violation_blocked",
                    "observation":{"correct":False,"metric":None,"counters":{}},**verdict}
        raw=run(c,r,observed.get(base["physical_key"],base) if base else None)
        observed[raw["physical_key"]]=raw
        if overlay is None:return raw
        result=projection(study,spec,raw,base)
        dest=folder(study)/"objectives.jsonl"
        with dest.with_suffix(".guard").open("a") as fp:
            fcntl.flock(fp,fcntl.LOCK_EX)
            if not any(q["physical_key"]==raw["physical_key"] for q in lines(dest)):
                append(dest,result)
        return result
    return evaluate

