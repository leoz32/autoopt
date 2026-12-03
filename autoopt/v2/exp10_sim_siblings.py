"""Independent sibling-axis diagnostic. Keep it separate from the greedy-parent campaign."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import time
from unittest.mock import patch

from . import exp5, exp8, exp8_native as native, providers
from .adapters import sim_suite as sim
from .schemas import RUNS
from .exp10_sim import runtime_context, LUNA, OUT
from .schemas import save


def args_for(w):
    return LUNA, w, "autoopt_full", 0


def target_axis(history):
    positive = {r["changed_layer"] for r in history
                if r["status"] == "valid" and r["observations"][-1]["cycles"] < r["parent_cycles"]}
    if len(positive) == 1:
        return "program" if "architecture" in positive else "architecture"
    return "architecture" if len(history) % 2 else "program"


def branch(w, number, history, directory):
    loc = directory / f"slot-{number}"
    if (loc / "dispatch.json").exists():
        # The frozen engine recovers an interrupted dispatch as a consumed slot.
        return exp8.slot(args_for(w), number)
    base = native.seed(w, 0)
    key = native.snapshot(base)
    prior = native.measure(w, 0, "L1", base)
    axis = target_axis(history)
    start = time.time()
    save(loc / "dispatch.json", {"time": start, "slot": number, "session": directory.name})
    row = {"slot": number, "start": start, "origin": "open_model", "status": "planner_failed",
           "parent_sha": key, "parent_cycles": prior["cycles"], "planned_layer": axis,
           "observations": [], "axis_validations": [], "inference_s": 0, "axis_audit_charged_eval_s": 0}
    context = {"workload": w, "operation": sim.SPECS[w], "slot": number, "max_slots": 6,
               "session_seed": exp8.SEEDS[0], "shape_L1": sim.SHAPES[w]["L1"], "rules": exp5.RULES,
               "parent_block": base["block"], "parent_knobs": base["knobs"], "current_counters": prior["counters"],
               "observed_parent_evaluator_s": prior["eval_s"], "layer": axis,
               "history": [exp8.history_view(r, "autoopt_full") for r in history]}
    if axis == "program":
        context["current_source"] = base["source"]
        context["scope"] = "Edit kernel and/or block. Keep all hardware fixed."
    else:
        context["legal_knobs"] = sim.DOMAIN
        context["scope"] = ("Edit only hardware knobs. Same 64 KiB combined SRAM. Consider sector granularity "
                            "as well as line size, capacity, associativity and issue order. Smaller or larger sectors "
                            "can change transaction counts as well as bytes. Minimize cycles.")
    fields = {"layer": axis, "mechanism": "short distinct name", "hypothesis": "concrete change",
              "expected_counter": "one current counter", "direction": "up/down", "falsification": "predicate",
              "f": "fraction (0,1]", "local_speedup": ">1", "cost_s": "positive evaluation time"}
    prompt = {**context, "instruction": "Give 2-4 distinct plans from the common baseline. Avoid repeating tested changes. JSON only.",
              "required_json": {"alternatives": [fields]}}
    draft, meta = exp8.call(LUNA, prompt, loc / "planner.json")
    row["inference_s"] += meta["inference_s"]
    try:
        if draft is not None:
            row["status"] = "planner_contract_rejection"
            options = [a for a in draft.get("alternatives", []) if isinstance(a, dict) and a.get("layer") == axis]
            plan, audit = exp5.rank_plans({"alternatives": options}, prior, key, history)
            save(loc / "ranked-plans.json", audit)
            save(loc / "plan.json", plan)
            row.update(status="coder_failed", mechanism=plan["mechanism"],
                       prediction={"counter": plan["expected_counter"], "direction": plan["direction"]})
            output = ({"edits": [{"old": "exact unique substring", "new": "replacement"}],
                       "source": "optional replacement instead of edits", "block": "optional [x,y]"}
                      if axis == "program" else {"knobs": "object containing only changed knobs"})
            answer, meta = exp8.call(LUNA, {**context, "plan": plan, "allowed_output": output,
                                             "instruction": "Implement this plan. Return JSON with only changed fields."},
                                     loc / "coder.json")
            row["inference_s"] += meta["inference_s"]
            if answer is not None:
                row.update(status="static_rejection", first_static_pass=False)
                candidate = sim.patch(base, answer, w, "single_layer" if axis == "program" else "autoopt_full")
                if exp5.axis_name(base, candidate) != axis:
                    raise ValueError("wrong intervention axis")
                candidate_key = native.snapshot(candidate)
                row.update(status="logical_duplicate", first_static_pass=True, changed_layer=axis, state_sha=candidate_key)
                if all(r.get("state_sha") != candidate_key for r in history):
                    observations = exp8.observations(w, 0, candidate, ("L0", "L1"))
                    row.update(observations=observations, first_compile_pass=observations[0].get("compiled"))
                    last = observations[-1]
                    if len(observations) == 2 and last["correct"]:
                        counter = plan["expected_counter"]
                        before, after = prior["counters"][counter], last["counters"][counter]
                        hit = after < before if plan["direction"] == "down" else after > before
                        row.update(status="valid", direction_correct=hit, counter_falsified=not hit,
                                   feedback={"before": before, "after": after, "counter": counter, "direction_correct": hit})
                    else:
                        row.update(status="measurement_failed", error=last.get("error"))
    except (ValueError, TypeError, AttributeError, KeyError) as exc:
        exp8.status_failure(row, exc)
    best = min([prior["cycles"], *(r["observations"][-1]["cycles"] for r in [*history, row] if r["status"] == "valid")])
    row.update(elapsed_s=time.time() - start, charged_eval_s=sum(o["eval_s"] for o in row["observations"]),
               running_best_L1_speedup=prior["cycles"] / best)
    save(loc / "result.json", row)
    return row


def run_one(w):
    args = args_for(w)
    directory = OUT / "sessions" / exp8.tag(*args)
    with providers.conversation("exp10-" + directory.name):
        for number in range(1, 7):
            history = exp8.result_rows(directory)
            if len(history) >= number:
                continue
            if any(r["origin"] == "automatic_composition" for r in history) or exp8.select_pair(native.seed(w, 0), history):
                row = exp8.slot(args, number)
            else:
                row = branch(w, number, history, directory)
            print(w, number, row["origin"], row["status"], flush=True)
        exp8.finalize(args)


def main():
    native.install_shapes()
    exp8.registered(OUT / "common-parent-protocol.json", {
        "workloads": sim.WORKLOADS, "provider": LUNA, "seed": exp8.SEEDS[0], "slots": 6,
        "purpose": "Follow-up opportunity control designed after observing early primary sessions. Excluded from primary comparisons.",
        "rule": "Start with program. Alternate single-axis proposals at the original parent until one improves L1, then target the missing axis. Architecture prompts show legal knobs and note the ambiguity of sector counts, omitting kernel source. Program prompts show source. Use cost-ranked plans. When both axes improve, use the next seat for ordinary automatic revalidation and composition. Thereafter resume ordinary greedy full search. Same gated measurements, budget, L2 seats and sealed L3.",
    })
    with (OUT / "common-parent.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with patch.multiple(native, STUDY=OUT.relative_to(RUNS).as_posix(), OUT=OUT), patch.object(exp8, "OUT", OUT):
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(run_one, sim.WORKLOADS))


if __name__ == "__main__":
    with runtime_context():
        main()
