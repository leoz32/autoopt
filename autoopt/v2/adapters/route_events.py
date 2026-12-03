"""Join OpenROAD routing events emitted as JSONL, including events in separate streams.

A request is identified by (worker, epoch, query_id) within one experiment.
Pass additional --key columns when IDs are local to a tile, run or routing
attempt. Each input JSON object carries the key columns and an event:
proposed, adopted, rejected_realtime_cost, rejected_edge, rejected_ap or
cpu_astar_fallback. For general rejections use event="rejected", reason="...".
The fallback may be a native search with no GPU proposal. Supply one record
per event and unique request/attempt. No chronology is inferred across files.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

KEY = ("worker", "epoch", "query_id")
ALIASES = {"gpu_proposed":"proposed", "accepted":"adopted", "reject_cost":"rejected_realtime_cost",
           "reject_edge":"rejected_edge", "reject_ap":"rejected_ap", "cpu_search":"cpu_astar_fallback"}
TERMINAL = {"adopted", "rejected"}
KINDS = TERMINAL | {"proposed", "cpu_astar_fallback"}


def normalize(row):
    event = row.get("event")
    if not isinstance(event,str):
        raise ValueError("missing event name")
    event = ALIASES.get(event,event)
    reason = row.get("reason")
    if event.startswith("rejected_"):
        reason = event[len("rejected_"):]
        event = "rejected"
    if event not in KINDS or (event=="rejected" and (not isinstance(reason,str) or not reason)):
        raise ValueError("unknown event or missing rejection reason")
    return event, reason if event=="rejected" else None


def load_rows(paths):
    """Yield source line and content, distinguishing raw and aggregated captures."""
    for item in paths:
        path=Path(item)
        if path.suffix==".json":
            obj=json.loads(path.read_text())
            if isinstance(obj,dict) and "runs" in obj and "proposed" in obj:
                yield str(path), None, "aggregate"
                continue
            sequence = obj if isinstance(obj,list) else [obj]
            for i,row in enumerate(sequence):
                yield f"{path}#{i}",row,"event"
            continue
        with path.open() as f:
            for i,line in enumerate(f,1):
                line=line.strip()
                if not line: continue
                src=f"{path}:{i}"
                if line.startswith("{"):
                    yield src,json.loads(line),"event"
                elif line.startswith(("PA2_DRT ","PA2_EPOCH ","PA2_BUNDLE ")):
                    yield src,None,"aggregate"
                elif path.suffix==".jsonl":
                    raise ValueError(f"{src}: invalid JSONL object")


def join(paths, keys=KEY):
    if not set(KEY).issubset(keys) or len(set(keys))!=len(keys):
        raise ValueError("join keys must include unique worker, epoch and query_id columns")
    requests={}
    issues=[]
    aggregates=[]
    for source,row,kind in load_rows(paths):
        if kind=="aggregate":
            aggregates.append(source)
            continue
        try:
            if not isinstance(row,dict): raise ValueError("event is not an object")
            absent=[k for k in keys if type(row.get(k)) not in (int,str) or row[k]==""]
            if absent: raise ValueError("missing or invalid join key: "+", ".join(absent))
            key=tuple(row[k] for k in keys)
            event,reason=normalize(row)
        except ValueError as exc:
            issues.append({"source":source,"problem":str(exc)})
            continue
        obs=requests.setdefault(key,{"key":dict(zip(keys,key)), "events":{}, "issues":[]})
        if event in obs["events"] or (event in TERMINAL and TERMINAL.intersection(obs["events"])):
            obs["issues"].append({"source":source,"problem":"duplicate or contradictory event; use a run/tile/attempt key if IDs repeat"})
            continue
        obs["events"][event]={"source":source,**({"reason":reason} if reason else {})}

    counts=Counter()
    reasons=Counter()
    for item in requests.values():
        events=item["events"]
        if item["issues"]:
            item["status"]="ambiguous"
        elif "proposed" not in events and set(events)=={"cpu_astar_fallback"}:
            item["status"]="fallback_without_observed_proposal"
        elif "proposed" not in events or not TERMINAL.intersection(events):
            item["status"]="incomplete"
        else:
            item["status"]="joined"
        counts[item["status"]]+=1
        if item["status"]=="joined" and "rejected" in events:
            reasons[events["rejected"]["reason"]]+=1
    if not requests and aggregates and not issues: status="aggregate_only"
    elif not requests: status="unattributable"
    elif issues or counts["ambiguous"] or counts["incomplete"]: status="partial"
    else: status="keyed_events"
    return {"status":status, "key_columns":list(keys),"by_status":dict(counts),
            "request_rows":list(requests.values()),"unkeyed_or_invalid_events":issues,
            "valid_joined_rejection_reasons":dict(reasons),"aggregate_sources":aggregates,
            "limits":"Counts describe input events only. Aggregate logs and missing keys cannot reconstruct per-request histories. A fallback without observed proposal has unknown GPU causality."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",nargs="+",type=Path)
    p.add_argument("--key",nargs="+",default=KEY,help="additional scope columns may extend worker epoch query_id")
    args=p.parse_args()
    print(json.dumps(join(args.inputs,args.key),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
