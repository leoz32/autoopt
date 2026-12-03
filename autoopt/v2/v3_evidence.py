"""Refresh only the v3 evidence narrative from completed study artifacts."""
import json
from .schemas import ROOT

MARKER="## Search controls and model decisions"


def read(path):
    return json.loads((ROOT/path).read_text())


def section():
    a="runs/paper-exp4-pa1-coldstart"
    b="runs/paper-exp2b-pa2-trap-aware"
    live="runs/paper-exp4-live-llm"
    x=read(a+"/summary.json"); y=read(b+"/summary.json")
    trace=read(live+"/summary.json")
    guard=read("runs/paper-v3-guards/self-test.json")
    s=[MARKER,"","### CycleSim sensitivity to the initial program","",
       "Start from an earlier c2 program with 16 simulated SMs and a 32/32 KiB partition of 64 KiB per SM. Each policy receives three search slots and two validation slots. Seal the winner before opening the reused holdout."
       +f" [Protocol]({a}/protocol.json) · [Decisions]({a}/decisions.json) · [Selection]({a}/holdout-seal.json)","",
       "| Policy | Candidate | L1 ratio | L2 ratio | L3 ratio | L3 cycles per image | L3 accuracy | Evidence |",
       "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    ref=x["baselines"]["L3"]
    s.append(f"| Early reference | baseline_unopt | 1 | 1 | 1 | {ref['cycles_per_image']:.3f} | {ref['accuracy']:.2%} | [L3]({a}/{ref['trial']}) |")
    for policy,row in x["policies"].items():
        levels=row["levels"]; hold=levels["L3"]
        links=" · ".join(f"[{k}]({a}/{v['trial']})" for k,v in levels.items())
        s.append(f"| {policy} | {row['winner']} | {levels['L1']['speedup']:.4f} | {levels['L2']['speedup']:.4f} | {hold['speedup']:.4f} | {hold['cycles_per_image']:.3f} | {hold['accuracy']:.2%} | {links} |")
    s+=["","The cross-layer combination gave the best holdout gain on this menu and reused earlier implementation knowledge. The near-saturated starting point retained its reference on the same holdout.","",
        "### Routing with expensive preprocessing","",f"Each policy promotes one candidate. Reverse potentials and per-source trees pay preparation costs on each snapshot. L2 covers three of nine alternatives. [Registration]({b}/preregistration.json) · [Selections]({b}/promotion-plan.json)","",
        "| Policy | Candidate | Search rank | Inclusive rank | L2 process ms | Paired speedup | Evidence |","| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for row in y["policies"]:
        trial=next(r for r in y["rankings"] if r["candidate"]==row["best_passing"])
        s.append(f"| {row['strategy']} | {trial['candidate']} | {trial['pure_search_ms_rank']} | {trial['with_prep_ms_rank']} | {trial['L2_process_ms']:.3f} | {row['best_paired_process_speedup']:.3f}× | [L1]({b}/{trial['L1_evidence']}) · [L2]({b}/{trial['L2_evidence']}) |")
    s+=["",f"All three passed correctness and speed checks on matched CPU replay. This single-promotion study disables audits and uses a different pool from the earlier two-promotion study. [Coverage]({b}/summary.json)","",
        "### Model proposals and static checks","",
        f"The archive records {trace['successful_model_calls']} successful calls. The proposed coordinate shift reused an equivalent measured edit. Dynamic divisions fell from 23,400 to 18,200, contradicting the prediction that all divisions came from that site. [Decisions]({live}/summary.json) · [Edit]({live}/proposal.json) · [Counters]({live}/ledger.jsonl)","",
        f"The guards blocked {guard['passed']} of {guard['total']} registered violations and accepted the equal-resource control. [Checks](runs/paper-v3-guards/self-test.json)"]
    return "\n".join(s)+"\n"


def refresh():
    dest=ROOT/"study-report.md"
    text=dest.read_text().split(MARKER,1)[0].rstrip()
    dest.write_text(text+"\n\n"+section())
    from . import v4_evidence
    formal = v4_evidence.OPEN / "summary.json"
    if formal.is_file():
        coverage = v4_evidence.read(formal)["coverage"]
        if coverage["finished"] == coverage["planned_sessions"]:
            v4_evidence.refresh()


if __name__=="__main__":
    refresh()

