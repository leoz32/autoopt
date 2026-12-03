"""Preselected stencil mechanism test. Replay each distinct cell afresh once."""
import fcntl
import time
from unittest.mock import patch

from . import exp8, exp8_native as native
from .exp10_sim import ARCHIVE, OUT, PUBLISHED, runtime_context
from .schemas import digest, save

ROOT = OUT / "positive-control"
WORKLOAD = "stencil_conv2d"
ORIGIN = "codex_cli-stencil_conv2d-autoopt_full-s0"
ARGS = ("preselected", WORKLOAD, "autoopt_full", 0)


def fresh(w, sid, level, state):
    """No cross-study reuse in this diagnostic. Deduplicate within this replay only."""
    key = native.snapshot(state)
    artifact = f"measurements/{level}-{key}.json"
    path = ROOT / artifact
    if path.exists():
        return {**native.read(path), "cache_hit": True}
    execution, compiled = native.cache.identity(w, sid, level, state)
    started = time.time()
    obs = native.execute(w, sid, level, state)
    if not obs["correct"] or obs["executable_sha"] != compiled["bytecode_sha"]:
        raise ValueError("independent replay failed")
    record = {**obs, "state_sha": key, "execution_key": execution, "artifact": artifact, "level": level,
              "cache_hit": False, "started": started, "finished": time.time()}
    save(path, record)
    return record


def table(level, states):
    cells = {label: fresh(WORKLOAD, 0, level, state) for label, state in states.items()}
    a, b, c, d = [cells[k]["cycles"] for k in ("00", "10", "01", "11")]
    return {"cells": cells, "baseline_to_joint": a / d, "fastest_single_to_joint": min(b, c) / d,
            "interaction_savings_cycles": b + c - a - d}


def run():
    native.install_shapes()
    base = native.seed(WORKLOAD, 0)
    history = exp8.result_rows(ARCHIVE / "sessions" / ORIGIN)
    if history:
        program, hardware = history[1:3]
        sw = native.read(ARCHIVE / "patches" / (program["state_sha"] + ".json"))
        after_hw = native.read(ARCHIVE / "patches" / (hardware["state_sha"] + ".json"))
        if program["parent_sha"] != digest(base) or hardware["parent_sha"] != digest(sw):
            raise ValueError("historical parent mismatch")
    else:
        archived = native.read(PUBLISHED / "positive-control.json")
        if archived["source_session"] != ORIGIN or archived["states"]["00"] != base:
            raise ValueError("different published control")
        sw, after_hw = [archived["states"][k] for k in ("10", "11")]
    hw = {**base, "knobs": after_hw["knobs"]}
    if sw["knobs"] != base["knobs"] or after_hw != {**sw, "knobs": {**base["knobs"], "sector_bytes": 64}}:
        raise ValueError("historical axis mismatch")
    states = {"00": base, "10": sw, "01": hw, "11": after_hw}
    protocol = {
        "task": "sim_stencil_conv2d", "platform": "cyclesim-16nsm", "source_session": ORIGIN,
        "source_study": ARCHIVE.name, "source_slots": [2, 3], "preselected": True, "included_in_primary": False,
        "scope": "Mechanism check after seeing historical results, including the original holdout. No fresh generalization or spontaneous-trigger estimate.",
        "trigger": "Replay hoisted row bounds and 64-byte sectors independently from the original parent. Call the ordinary positive-axis gate at step 3. No model or cross-study measurement cache.",
        "selection": "Validate all four cells at L2, freeze the fastest correct cell with baseline first on ties, then measure all L3 cells for attribution.",
        "states": states, "runtime": native.cache.runtime(), "shape": native.shapes()[WORKLOAD],
        "inputs": {level: native.cache.inputs(WORKLOAD, 0, level) for level in native.shapes()[WORKLOAD]},
    }
    exp8.registered(ROOT / "protocol.json", protocol)
    directory = ROOT / "sessions" / exp8.tag(*ARGS)
    start = exp8.observations(WORKLOAD, 0, base, ("L0", "L1"))
    best = baseline = start[-1]["cycles"]
    for number, (axis, state) in enumerate((("program", sw), ("architecture", hw)), 1):
        path = directory / f"slot-{number}" / "result.json"
        if path.exists():
            best = min(best, native.read(path)["observations"][-1]["cycles"])
            continue
        group = exp8.observations(WORKLOAD, 0, state, ("L0", "L1"))
        best = min(best, group[-1]["cycles"])
        save(path, {"slot": number, "origin": "preselected_replay", "status": "valid",
                    "parent_sha": digest(base), "parent_cycles": baseline, "state_sha": digest(state),
                    "changed_layer": axis, "observations": group, "inference_s": 0,
                    "running_best_L1_speedup": baseline / best})
    if not (directory / "slot-3/result.json").exists() and not exp8.select_pair(base, exp8.result_rows(directory)):
        raise ValueError("the ordinary gate found no eligible pair")
    auto = exp8.slot(ARGS, 3)
    if (auto["origin"] != "automatic_composition" or auto["status"] != "valid"
            or auto["state_sha"] != digest(after_hw) or auto["inference_s"] != 0):
        raise ValueError("joint replay mismatch")
    levels = {level: table(level, states) for level in ("L1", "L2")}
    cycles = {k: v["cycles"] for k, v in levels["L2"]["cells"].items()}
    winner = min(cycles, key=lambda k: (cycles[k], k))
    seal_path = ROOT / "holdout-seal.json"
    if not seal_path.exists():
        save(seal_path, {"winner": winner, "L2_cycles": cycles, "sealed": time.time()})
    seal = native.read(seal_path)
    if seal["winner"] != winner or seal["L2_cycles"] != cycles:
        raise ValueError("holdout seal drift")
    levels["L3"] = table("L3", states)
    held = levels["L3"]["cells"]
    if any(v["started"] < seal["sealed"] for v in held.values()):
        raise ValueError("premature L3 access")
    result = {**protocol, "automatic_slot": 3, "new_model_calls": 0, "baseline_screen": start,
              "trajectory": exp8.result_rows(directory), "four_cells": levels, "seal": seal,
              "L3_speedup": held["00"]["cycles"] / held[winner]["cycles"]}
    save(OUT / "positive-control.json", result)
    print(winner, result["L3_speedup"])


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with patch.multiple(native, OUT=ROOT, measure=fresh), patch.object(exp8, "OUT", ROOT):
            run()


if __name__ == "__main__":
    with runtime_context():
        main()
