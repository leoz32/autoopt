"""Render the paper tables from completed experiments. No adapter or measurement is invoked."""
import csv
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ("paper-exp1-pa1-layers", "paper-exp2-pa2-fidelity", "paper-exp3-4tasks-audit")

def read(path):
    return json.loads(path.read_text())

def link(path, title="Raw record"):
    return f"[{title}]({path.relative_to(ROOT).as_posix()})"

def shown(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Pass" if value else "Fail"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value).replace("|", "\\|")

class Tables:
    """Store full-precision CSV rows while rendering rounded values for the paper."""
    def __init__(self, folder):
        self.folder=folder
        self.lines=[]
        self.csv=[]

    def note(self, text):
        self.lines.extend([text,""])

    def table(self, title, scope, columns, rows):
        self.lines.extend([f"### {title}","",scope,"",
                           "| "+" | ".join([*columns,"Evidence"])+" |",
                           "| "+" | ".join(["---"]*(len(columns)+1))+" |"])
        for ident,values,paths in rows:
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(path)
            rendered=[shown(v) for v in values]
            refs=" · ".join(link(path, str(i+1)) for i,path in enumerate(paths))
            self.lines.append("| "+" | ".join([*rendered,refs])+" |")
            for field,val in zip(columns,values):
                self.csv.append([title,ident,scope,field,val," | ".join(p.relative_to(ROOT).as_posix() for p in paths)])
        self.lines.append("")

    def csv_text(self):
        data=io.StringIO(newline="")
        w=csv.writer(data,lineterminator="\n")
        w.writerow(["panel","row","scope","field","value","source_relative_to_autoopt"])
        w.writerows(self.csv)
        return data.getvalue()

def pa1(t,s):
    p=t.folder
    policies=read(p/s["policy_ablation"])
    names={"vanilla_reactive":"Reactive","forgekernel_like_single_layer":"Single layer","autoopt_full":"Cross-layer search with conditional history"}
    rows=[]
    for ident,record in policies["policies"].items():
        r=record
        rows.append((ident,[names[ident],r["selected_slots"],r["budget_slots"],r["hard_duplicate_slots"],
                         r["best_cycles_per_image"],r["verified_gain_per_unique_patch"]*100,r["directional_hits"],
                         r["selected_slots"]-r["hard_duplicate_slots"],100*r["directional_hits_per_unique_patch"],
                         100*r["directional_hits_per_slot"],r["cold_s_to_shared_best"]],
                     [p/s["policy_ablation"]]))
    t.table("CycleSim search policies","Each policy gets three proposals in each of three sessions on the same c2 menu. Duplicates and unused slots consume budget. Cold cost replays first L0 and L1 measurements, excluding baseline and planning. A blank means the shared optimum was never reached.",
            ["Policy","Used slots","Allocated slots","Duplicate slots","Best L1 cycles per image","Improved unique edits (%)","Mechanism hits","Distinct edits","Hits per distinct edit (%)","Hits per allocated slot (%)","Cold cost to shared best (s)"],rows)
    t.note("Reactive and cross-layer search reached the same L1 minimum. Cross-layer search arrived earlier and avoided duplicates. Improvement requires a valid cycle reduction. A mechanism hit additionally requires the predicted counter direction. Each policy recorded two hits in nine slots on this fixed menu.")
    trials={"baseline":s["screen_baseline"],**s["screen"]}
    rows=[]
    for name,path in trials.items():
        q=read(p/path);obs=q["observation"];counts=obs["counters"]
        rows.append((name,[name,q["layer"],q["outcome_class"],obs["metric"],counts["issued_idiv"],counts["l1_miss_sectors"]],[p/path]))
    t.table("CycleSim screening","All rows use the same deterministic 200-image slice. Dynamic IDIV instructions and L1 sector misses are batch totals.",["Candidate","Layer","Outcome","Cycles per image","Dynamic IDIV","L1 miss sectors"],rows)
    stalls=[]
    for name in ("baseline","reorder_load","reverse_rr"):
        path=p/trials[name]
        record=read(path)
        obs=record["observation"]
        stalls.append((name,[name,obs["metric"],obs["counters"]["sb_wait"]],[path]))
    t.table("Testing the scoreboard explanation","Both edits reduced cycles while scoreboard waits increased. The measured direction contradicts the proposed explanation.",
            ["Candidate","Cycles per image","Batch scoreboard waits"],stalls)
    scaled=s.get("resource_scaled_smoke")
    if scaled:
        path=p/scaled["artifact"]
        obs=read(path)["observation"]
        t.table("Additional resource control","This smoke test checks execution and correctness on a small slice. The fixed-budget comparison excludes the expanded hardware configuration.",
                ["Resource budget","Level","Samples","Correct"],
                [("scaled", [scaled["resource_budget"],scaled["rung"],scaled["count"],obs["correct"]],[path])])
    matrix=s["matrix"]; ref=matrix["validation"]["P"]["cycles_per_image"]
    rows=[]
    for cell,r in matrix["validation"].items():
        rows.append((cell,[cell,r["id"],r["cycles_per_image"],ref-r["cycles_per_image"]],[p/r["artifact"]]))
    t.table("Joint program and architecture validation","All arms use 600 validation images. Savings equal reference cycles minus candidate cycles. Negative savings indicate a slowdown.",["Combination","Implementation","Cycles per image","Cycles saved per image"],rows)
    hold=s["holdout"];o=read(p/hold["candidate"])["observation"];details=o["details"]
    interaction=matrix["interaction_savings_cycles_per_image"]
    t.note(f"Interaction savings were {shown(interaction)} cycles per image. The combination trailed the reference. We sealed {hold['winner']} by validation cycles. Compare within slices because launch costs and image counts differ. {link(p/'matrix.json','Interaction')} · {link(p/s['seal'],'Selection')}")
    t.table("CycleSim holdout","Images [2000,4000) form the 2,000-image holdout. Selection retained the reference, so one deterministic simulation supplied the result.",
            ["Implementation","Cycles per image","Correct predictions","Images","Accuracy (%)","Prediction agreement","Logit tolerance"],
            [(hold["winner"],[hold["winner"],o["metric"],details["correct_labels"],details["count"],100*details["accuracy"],
                              details["checks"]["exact_reference_predictions"],details["checks"]["reference_logits"]],
              [p/hold["candidate"]])])

def pa2(t,s):
    p=t.folder
    t.note("Routing uses 28 snapshots and 119 ordered requests. L1 checks paths, costs and status. L2 reloads each C++ candidate in fresh CPU processes. Native worker, stage and chip timings require separate validation.")
    rows=[]
    for r in s["rankings"]:
        paths=[p/r["L1_evidence"]]+([p/r["L2_evidence"]] if r["L2_evidence"] else [])
        rows.append((r["candidate"],[r["candidate"],r["pure_search_ms"],r["with_prep_ms"],r["pure_search_ms_rank"],
                                     r["with_prep_ms_rank"],r["L2_process_ms"]],paths))
    t.table("Routing snapshots and process confirmation","L1 uses three repetitions per candidate. L2 evaluates the union of promoted candidates and the shared reference. Blanks indicate missing observations.",
            ["Candidate","Search (ms)","Including preparation (ms)","Search rank","Inclusive rank","L2 process time (ms)"],rows)
    rows=[]
    names={"greedy":"Greedy search time","halving":"Successive halving","autoopt":"Benefit per cost with audit"}
    for r in s["policies"]:
        lo,hi=r["population_false_rejection_rate_bounds"]
        rows.append((r["strategy"],[names[r["strategy"]],", ".join(r["promoted"]),r["false_promotions"],r["seats"],
                r["false_promotion_rate"]*100,r["observed_false_rejection_rate"]*100,lo*100,hi*100,
                r["best_paired_process_speedup"],r["net_process_wall_reduction_fraction"]*100,r["evaluation_wall_s"]],
                [p/"summary.json",*[p/f for f in r["selected_paths"]]]))
    t.table("Routing promotion policies","Each policy promotes two candidates. Success requires matching paths and ratios above 1.02 in both process pairs. False selections use the two promotions as denominator. Known misses use all verified winners across policies. Bounds assume every unmeasured candidate fails or passes. Cost covers promoted evaluations.",
            ["Policy","Promoted candidates","False selections","Promotions","False selections (%)","Known misses (%)","Lower bound (%)","Upper bound (%)","Best paired speedup","Best reduction in process time (%)","Validation cost (s)"],rows)
    audit=s["audit"]
    t.note(f"All policies found the same best process. Both greedy promotions passed. The audit of {audit['candidate']} failed, covering {100*audit['contender_fraction']:.1f}% of alternatives at {100*audit['autoopt_observed_wall_fraction']:.1f}% of charged time against a {100*audit['target_fraction']:.1f}% target. {link(p/s['promotion_plan'],'Registered choices')} · {link(p/'summary.json','Budget and results')}")
    archive=read(p/s["archive"])
    t.table("Transfer to a native routing worker","The archived GPU worker ran twice per mode with a separate implementation. Only adopted proposals among the 119 requests can displace native search.",
            ["Mean CPU time (s)","Mean GPU time (s)","Proposed","Accepted","Live cost rejections","Edge rejections","Remaining CPU A* searches"],
            [("H20 v3",[archive["cpu_mean_s"],archive["packed_mean_s"],archive["proposed"],archive["adopted"],
                         archive["rejected_realtime_cost"],archive["rejected_edge"],archive["cpu_astar_fallback"]],[p/s["archive"]])])
    t.note(f"The dry run checks arguments and evidence paths for paired worker execution. {link(p/s['L3_dry_run'],'L3 dry run')} · {link(ROOT/'h20_server_pack/README.md','Worker instructions')}")

def general(t,s):
    p=t.folder
    rows=[]
    for r in s["board_rows"]:
        task=r["task"]; h=s["handoffs"][task]; obs=read(p/h["smoke_path"])
        rows.append((task,[task,obs["metric"],obs["unit"],obs["correct"],h["decision"],h["scope"]],
                     [p/h["smoke_path"],p/h["handoff_path"]]))
    t.table("Task intake and stopping decisions","Each task has its own acceptance scope and units. Linked records identify historical and local observations.",["Task","Measurement","Unit","Intake check","Decision","Scope"],rows)
    a=read(p/"pa1-basic/host-interface.json")
    t.note(f"The host round trip produced checkpoint `{a['produced_weights_sha256'][:12]}`. The timed reference used `{a['guide_weights_sha256'][:12]}`. Align weights before comparing entry points. The archived request lacks stage timings. {link(p/'pa1-basic/host-interface.json','Interface audit')} · {link(p/'pa1-basic/smoke.json','Request audit')}")
    followup=p/"pa1-basic/canonical-host.json"
    if followup.is_file():
        c=read(followup)
        t.table("CNN checkpoint alignment","Preserve the archived REPAIR_OR_REJECT decision. A separate candidate replaces the embedded checkpoint with the reference 2,930 float32 weights. Host checks passed. GPU logits, accuracy and timing require device validation.",
                ["Candidate","Source digest","Weight match","Measured GPU logits","GPU time (ms)"],
                [(c["candidate_id"],[c["candidate_id"],c["candidate_sha256"][:12],c["host"]["matches_guide_weights"],
                                     "Pending" if not c["measured_logits"] else "Measured",c["measured_runtime_ms"]],[followup])])
    row=read(p/s["handoffs"]["pa2-basic"]["smoke_path"]);d=row["details"];v=d["validation"]
    t.note(f"After collector recovery the reference took {row['metric']:.2f} s excluding signoff. Later checks found {v['foundry_drc_items']} DRC items and reported LVS {v['lvs']}. STOP_COMPLETE covers reproduction. {link(p/s['handoffs']['pa2-basic']['smoke_path'],'Layout acceptance details')}")

def render():
    texts=["# Study results","",
           "Each measurement links to its supporting record. CSV files retain unrounded values.",""]
    data=[]
    for name,build in zip(STUDIES,(pa1,pa2,general)):
        folder=ROOT/"runs"/name
        table=Tables(folder)
        build(table,read(folder/"summary.json"))
        path=folder/"paper-table.csv"
        texts.extend([f"## {name}","",*table.lines,f"{link(folder/'summary.json','Summary')} · {link(path,'Long-form CSV')}",""])
        data.append((path,table.csv_text()))
    out=ROOT/"study-report.md"
    for path,contents in data:
        path.write_bytes(contents.encode())
    out.write_text("\n".join(texts))
    if (ROOT/"runs/paper-exp4-live-llm/summary.json").exists() and (ROOT/"runs/paper-exp4-pa1-coldstart/summary.json").exists():
        from .v3_evidence import refresh
        refresh()
    return out

if __name__=="__main__":
    print(render())
