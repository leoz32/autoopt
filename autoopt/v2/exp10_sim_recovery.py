"""Small, separately reported GLM deadline sensitivity check after primary timeouts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import threading
from unittest.mock import patch

from . import exp8, exp8_native as native, providers
from .schemas import RUNS
from .exp10_sim import runtime_context, OUT, REPRESENTATIVES, Arm, request_for

PROVIDER = "opencode_glm5"
TIMEOUT = 210
CONFIG, CALL = providers.config, exp8.call
SUSPEND = threading.Event()


def args_for(w, policy="autoopt_full"):
    return "glm_deadline_control", w, policy, 0


def comparators():
    return [(w, policy) for policy in ("vanilla_reactive", "single_layer") for w in REPRESENTATIVES]


def config(ident):
    cfg = CONFIG(ident)
    return {**cfg, "timeout_s": TIMEOUT} if ident == PROVIDER else cfg


def compact_call(family, request, path):
    if SUSPEND.is_set():
        raise RuntimeError("recovery transport suspended")
    req = request_for(Arm(PROVIDER, PROVIDER, request["workload"], "autoopt_full"), request)
    req.pop("registered_counters")
    structured = "alternatives" in req.get("required_json", {})
    if path.stem == "planner" and not structured:
        req["instruction"] = ("Quick JSON only. Choose one allowed intervention. No code. Keep each text field "
                              "under 8 words. Choose one current counter and up/down. Optimize cycles.")
    elif path.stem == "planner":
        req["instruction"] = ("Quick JSON only. Exactly two short plans: one program (source or block), "
                              "one architecture (knobs). No code. Keep each text field under 8 words. "
                              "Choose one current counter and up/down. Optimize cycles.")
        req["required_json"] = {"alternatives": [{"layer": "program or architecture", "mechanism": "name",
            "hypothesis": "edit", "expected_counter": "name", "direction": "up or down", "f": "number in (0,1]",
            "local_speedup": "number >1", "cost_s": "positive number", "falsification": "test"}]}
    else:
        layer = req["plan"]["layer"]
        req["instruction"] = "Implement only the plan. JSON changed fields only. Prefer a minimal edit."
        fields = {"architecture": ("knobs",), "program": ("edits", "source", "block")}.get(
            layer, ("edits", "source", "block", "knobs"))
        req["allowed_output"] = {k: req["allowed_output"][k] for k in fields}
        req.pop("history")
    answer, meta = CALL(PROVIDER, req, path)
    if meta.get("http_status") in (401, 402, 403, 429):
        SUSPEND.set()
        raise RuntimeError("recovery suspended after service refusal")
    return answer, meta


def run_one(w, policy="autoopt_full"):
    args = args_for(w, policy)
    directory = OUT / "sessions" / exp8.tag(*args)
    with providers.conversation("exp10-" + directory.name):
        for number in range(1, 7):
            row = exp8.slot(args, number)
            print(w, number, row["status"], flush=True)
            if 2 <= number < exp8.SLOTS:
                recent = exp8.result_rows(directory)[number-2:number]
                if all(r["status"] in ("planner_failed", "coder_failed") for r in recent):
                    print(w, policy, "stopped after two consecutive failed recovery slots", flush=True)
                    return
        exp8.finalize(args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparators", action="store_true")
    options = parser.parse_args()
    native.install_shapes()
    exp8.registered(OUT / "glm-recovery-protocol.json", {
        "workloads": REPRESENTATIVES, "provider": PROVIDER, "seed": exp8.SEEDS[0], "slots": 6,
        "purpose": "Exploratory sensitivity check after primary Full planner timeouts. Original failures retained.",
        "changes": "210-second request limit. Exactly two brief single-axis alternatives. Coder sees selected plan and current parent without older history. Two sessions maximum. First actual GEMM planner must produce a rankable pair before continuing. Stop an arm after two consecutive failed transport/format slots. No repeated dispatches.",
    })
    if options.comparators:
        exp8.registered(OUT / "glm-comparator-protocol.json", {
            "conditions": comparators(), "provider": PROVIDER, "seed": exp8.SEEDS[0], "slots": 6,
            "purpose": "Added after the first compact Full plan succeeded and primary comparators timed out. Separate sensitivity cohort.",
            "changes": "Same 210-second deadline, concise single-plan planner, coder without older history, identical stop rule. Four additional sessions maximum.",
        })
    lock_name = "glm-comparator.lock" if options.comparators else "glm-recovery.lock"
    with (OUT / lock_name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with patch.multiple(native, STUDY=OUT.relative_to(RUNS).as_posix(), OUT=OUT), \
                patch.multiple(exp8, OUT=OUT, TIMEOUT=TIMEOUT, call=compact_call), patch.object(providers, "config", config):
            first = args_for(REPRESENTATIVES[0])
            if not options.comparators:
                with providers.conversation("exp10-" + exp8.tag(*first)):
                    exp8.slot(first, 1)
            path = OUT / "sessions" / exp8.tag(*first) / "slot-1"
            if not (path / "ranked-plans.json").is_file():
                raise RuntimeError("first live recovery plan unavailable, no further requests")
            print("initial plan passed", flush=True)
            with ThreadPoolExecutor(max_workers=2) as pool:
                conditions = comparators() if options.comparators else [(w, "autoopt_full") for w in REPRESENTATIVES]
                jobs = [pool.submit(run_one, w, policy) for w, policy in conditions]
                for job in jobs:
                    job.result()


if __name__ == "__main__":
    with runtime_context():
        main()
