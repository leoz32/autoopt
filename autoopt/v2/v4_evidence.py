"""Generate the public slot ledger and study notes from the sealed v4 studies."""
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..packed_evidence import read_json
from .privacy import clean
from .schemas import ROOT

MARKER = "## Open search and holdouts"
OPEN = ROOT / "runs/paper-exp5-live-open-evolution"
GPU = ROOT / "runs/paper-exp6-h20-closed-loop"
ARMS = {"vanilla_reactive": "Reactive", "single_layer": "Single-Layer", "autoopt_full": "AutoOpt Full"}


def read(path):
    return json.loads(path.read_text())


def optional(path):
    return read_json(path, {})


def slot_ledger(study=OPEN):
    """One public decision for each dispatched slot, joined to its source files."""
    rows = []
    for result in sorted((study / "sessions").glob("*/result.json")):
        session = read(result)
        for step in session["slots"]:
            folder = result.parent / f"slot-{step['slot']}"
            plan = optional(folder / "plan.json")
            ranks = optional(folder / "ranked-plans.json")
            meta = optional(folder / "planner.json")
            summary = (meta.get("reasoning_summary") or plan.get("hypothesis")
                       or step.get("prediction", {}).get("hypothesis"))
            row = {field: session[field] for field in ("provider", "policy", "workload", "session")}
            row.update(slot=step["slot"], status=step["status"], origin=step.get("origin"),
                       requested_planner=meta.get("requested_alias"), returned_planner=meta.get("actual_model"),
                       parent=step.get("parent_sha"), candidate=step.get("state_sha"),
                       reasoning_summary=str(summary or "")[:400], summary_source="public final hypothesis",
                       plan=plan, alternatives=ranks.get("alternatives", []), observation=step.get("feedback"),
                       error=step.get("error"), model_s=step["inference_s"],
                       slot_evidence=str(folder.relative_to(study)))
            rows.append(clean(row))
    return rows


def public_ledger(rows, study=OPEN):
    # Rendering a report must preserve the original exported decisions.
    if (study / "decisions.jsonl").exists():
        return
    with NamedTemporaryFile("w", dir=study, delete=False, encoding="utf8") as fp:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=fp)
        path = Path(fp.name)
    os.replace(path, study / "decisions.jsonl")


def section():
    report = read(OPEN / "summary.json")
    cov = report["coverage"]
    if cov["finished"] != cov["planned_sessions"] or cov["finished_slots"] != cov["planned_slots"]:
        raise ValueError("The formal study has unsealed sessions.")
    slots = slot_ledger()
    assert len(slots) == cov["finished_slots"]
    public_ledger(slots)
    study = OPEN.relative_to(ROOT)
    gpu = GPU.relative_to(ROOT)
    note = [MARKER, "", "### Four simulator workloads", "",
            f"{cov['finished']} sessions used{len(slots)} charged slots. Registration assigned three policies to DeepSeek and Full to Codex. "
            "The two c2 sessions start from early and near-saturated implementations. Other workloads share a common starting program. "
            "Each promotion checks correctness on distinct inputs. Denominators include failures and retained references.",
            f"[Protocol]({study}/protocol.json) · [Results]({study}/summary.json) · "
            f"[Decisions]({study}/decisions.jsonl) · [Curves]({study}/curves.json)", "",
            "| Workload | Model | Policy | Mean L3 | Range over two sessions | Passed L3 |",
            "| --- | --- | --- | ---: | ---: | ---: |"]
    for workload, providers in report["by_workload"].items():
        for provider, policies in providers.items():
            for policy, row in policies.items():
                n = row["sessions"]
                if provider == "deepseek_pair" and not report["provider_calls"].get("deepseek", {}).get("success"):
                    note.append(f"| {workload} | {provider} | {ARMS[policy]} | No evaluable edit | — | Reference retained {n}/{n} |")
                    continue
                span = f"{row['min']:.3f}–{row['max']:.3f}×" if row["L3_n"] else "Unavailable"
                mean = f"{row['mean']:.3f}×" if row["L3_n"] else "Unavailable"
                note.append(f"| {workload} | {provider} | {ARMS[policy]} | {mean} | {span} | "
                            f"{row['validations_passed']}/{n} |")
    note += ["", "### Proposals, predictions and verification cost", "",
             "| Model and policy | Geometric mean L3 | First slot static / build | Successful / attempted builds | Correct / comparable directions | "
             "Summed session time with / without inference (s) |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for provider, policies in report["aggregate"].items():
        for policy, row in policies.items():
            if provider == "deepseek_pair" and not report["provider_calls"].get("deepseek", {}).get("success"):
                note.append(f"| {provider} × {ARMS[policy]} | No evaluable edit | — | 0/0 | 0/0 | "
                            f"{row['total_session_wall_s']:.1f} / {row['wall_s_excluding_active_inference']:.1f} |")
                continue
            note.append(f"| {provider} × {ARMS[policy]} | {row['fallback_adjusted_geomean']:.3f}× | "
                        f"{row['first_slot_static_success_rate']:.1%} / {row['first_slot_compile_success_rate']:.1%} | "
                        f"{row['compiled_n']}/{row['compile_tested_n']} | {row['direction_hits']}/{row['direction_tested']} | "
                        f"{row['total_session_wall_s']:.1f} / {row['wall_s_excluding_active_inference']:.1f} |")
    calls = []
    for provider, item in report["provider_calls"].items():
        models = ", ".join(str(k) for k in item["actual_models"])
        returned = f" ({models})" if models else ""
        calls.append(f"{provider} returned {item['success']}/{item['attempts']}{returned}")
    statuses = Counter(row["status"] for row in slots)
    auto = sum(row["origin"] == "automatic_composition" for row in slots)
    cells = [f for f in report["factorials"] if f.get("correct")]
    note += ["", ". ".join(calls) + ". Both DeepSeek endpoints previously reported the same serving model. Identifiers come from responses or CLI settings. "
             "Summed concurrent session times include overlapping waits. First-slot rates include every session. Direction counts require comparable measurements.",
             "", f"Automatic composition used {auto} proposal slots.{len(cells)} sessions completed all four L2 cells with passing oracles. "
             "The latter includes retrospective decomposition of joint proposals. "
             "Interaction savings equal C_A + C_B − C_0 − C_AB. Positive values indicate additional cycles saved.",
             "", "Slot outcomes include " + ", ".join(f"{s} {v}" for s, v in sorted(statuses.items())) + ". ",
             f"[Provider checks]({study}/provider-health.json) · [Session costs]({study}/session-costs.json) · "
             f"[Pilot](runs/paper-exp5-open/summary.json)", ""]
    control_dir = ROOT / "runs/paper-exp5-codex-policy-controls"
    comp = optional(control_dir / "summary.json")
    if comp.get("coverage", {}).get("closed_new_sessions") == 16:
        public_ledger(slot_ledger(control_dir), control_dir)
        note += ["### Matched Codex controls", "",
                 "After observing eight Full sessions, we registered two more groups of eight sessions with six slots each. "
                 "We matched the model, reasoning effort, initial programs, holdouts and validation budgets across different start times. "
                 "Full reuses the first eight sessions. Each first-slot check has a denominator of eight.",
                 "", "| Policy | Holdout geometric mean | Eight-session range | First slot static / build | Direction hits | Summed time with / without inference (s) |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for policy, row in comp["aggregate"].items():
            note.append(f"| {ARMS[policy]} | {row['fallback_adjusted_geomean']:.3f}× | "
                        f"{row['min']:.3f}–{row['max']:.3f}× | "
                        f"{row['first_slot_static_pass']}/{row['first_slot_denominator']} · "
                        f"{row['first_slot_compile_pass']}/{row['first_slot_denominator']} | "
                        f"{row['direction_hits']}/{row['direction_tested']} | "
                        f"{row['sum_session_wall_s']:.1f} / {row['wall_excluding_active_inference_s']:.1f} |")
        note += ["", "[Registration](runs/paper-exp5-codex-policy-controls/supplemental-protocol.json) · "
                 "[Workloads and policies](runs/paper-exp5-codex-policy-controls/summary.json) · "
                 "[Decisions](runs/paper-exp5-codex-policy-controls/decisions.jsonl)", ""]
    alternate = ROOT / "runs/paper-exp5-transport-v1"
    exploratory = read(alternate / "summary.json")
    public_ledger(slot_ledger(alternate), alternate)
    note += ["### DeepSeek source edits", "",
             "The first transport used an idle socket timeout. Across 24 sessions, 11 accepted a total of 15 planner replies after 90 seconds. "
             "With a strict deadline, all 144 planning attempts returned HTTP errors, so the coder received no requests. "
             "Both endpoints subsequently returned HTTP 402. The first transport gives a sensitivity check on policy comparisons.",
             "", "| Policy | L3 geometric mean over eight sessions | Reference retained | Direction hits |", "| --- | ---: | ---: | ---: |"]
    for policy, row in exploratory["aggregate"]["deepseek_pair"].items():
        note.append(f"| {ARMS[policy]} | {row['fallback_adjusted_geomean']:.3f}× | "
                    f"{row['baseline_retained']}/{row['sessions']} | {row['direction_hits']}/{row['direction_tested']} |")
    note += ["", "[Results](runs/paper-exp5-transport-v1/summary.json) · "
             "[Decisions](runs/paper-exp5-transport-v1/decisions.jsonl) · "
             "[Transport status](runs/paper-exp5-harddeadline-deepseek/transport-health.json)", "",
             "### Shared-memory GEMM control", ""]
    tile_dir = ROOT / "runs/paper-exp5-gemm-shared-control"
    tile = read(tile_dir / "summary.json")["levels"]["L3"]
    counters = [read(tile_dir / f"L3-{k}.json")["counters"]["smem_accesses"] for k in ("00","10")]
    note += [f"A hand-written 4×4 CTA loads 128 bytes of A and B per round, synchronizes and zero pads boundaries. All 16 cells across four input levels matched the numerical reference. "
             f"L3 cycles changed from {tile['cycles']['00']:,} to {tile['cycles']['10']:,} and shared accesses from {counters[0]:,} to {counters[1]:,}. "
             "The 32/32 and 48/16 KiB partitions show zero interaction on these shapes. This hand-written control has a separate budget."
             " [Factorial results](runs/paper-exp5-gemm-shared-control/summary.json)", ""]
    paths = read(GPU / "pa2/summary.json")
    note += ["### Routing holdout and native checks", "",
             f"28 snapshots split by hash into {paths['search_tiles']} search tiles ({paths['search_requests']} requests)and "
             f"{paths['holdout_tiles']} holdout tiles ({paths['holdout_requests']} requests). All came from one worker. "
             "The mechanisms predate the split. Each policy promotes one candidate for paired ABBA process timings on one CPU host.",
             "", "| Policy | Candidate | Paired holdout ratios | Delivered speedup |",
             "| --- | --- | ---: | ---: |"]
    for strategy, row in paths["promotions"].items():
        pairs = " / ".join(f"{v:.3f}×" for v in row["paired_speedups"])
        note.append(f"| {strategy} | {row['candidate']} | {pairs} | {row['delivered_speedup']:.3f}× |")
    hardware = read(GPU / "h20-summary.json")
    native = read(GPU / "pa2/native.json")
    h1, h2 = (hardware["workloads"][key] for key in ("H1", "H2"))
    if not (h1["measured"] or h2["measured"] or native["fresh_pairs"]):
        note += ["", "The remote host declined the connection in this study. Full CNN requests, the 100,000-logit check, "
                 "host staging and the native worker lack fresh device timings in this cohort. Earlier measurements have separate records."]
    note += ["", f"[Split]({gpu}/pa2/protocol.json) · [Selection]({gpu}/pa2/promotion.json) · "
             f"[Holdout samples]({gpu}/pa2/holdout.json) · [Device status]({gpu}/h20-summary.json) · "
             f"[Native worker]({gpu}/pa2/native.json) · [Earlier worker]({gpu}/pa2/archived-native.json)"]
    return "\n".join(note) + "\n"


def refresh():
    evidence = ROOT / "study-report.md"
    prefix = evidence.read_text().split(MARKER, 1)[0].rstrip()
    evidence.write_text(prefix + "\n\n" + section())


if __name__ == "__main__":
    refresh()
