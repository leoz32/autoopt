"""Export and independently rescore the matched CycleSim evidence without model calls."""
import argparse
from collections import Counter
import math
import os
import difflib
import gzip
import hashlib
import json
import statistics

from .schemas import RUNS, digest, save

PUBLISHED = RUNS / "paper-exp10-platforms" / "sim"
OUT = PUBLISHED.with_name("sim-replay") if os.getenv("AUTOOPT_SIM_REPLAY") == "1" else PUBLISHED


def read(path):
    if not path.exists() and path.with_suffix(".json.gz").exists():
        return json.loads(gzip.decompress(path.with_suffix(".json.gz").read_bytes()))
    return json.loads(path.read_bytes())


def require(test, reason):
    if not test:
        raise ValueError(reason)


def source_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def delta(base, state):
    """Store only changed lines. C2 requires the separately supplied parent."""
    before, after = (s["source"].splitlines(keepends=True) for s in (base, state))
    changes = [[i, j, after[k:l]] for op, i, j, k, l in
               difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes() if op != "equal"]
    return {"baseline": digest(base), "parent_source_sha256": source_sha(base["source"]),
            "source_sha256": source_sha(state["source"]), "changes": changes,
            "block": state["block"], "knobs": state["knobs"]}


def restore(base, edit):
    require(digest(base) == edit["baseline"] and source_sha(base["source"]) == edit["parent_source_sha256"],
            "different starting program")
    lines = base["source"].splitlines(keepends=True)
    for i, j, replacement in reversed(edit["changes"]):
        lines[i:j] = replacement
    source = "".join(lines)
    require(source_sha(source) == edit["source_sha256"], "delta failed source verification")
    return {"source": source, "block": edit["block"], "knobs": edit["knobs"]}


def inputs():
    from . import exp8
    from .exp10_sim import ARCHIVE, SOL, design, sim
    for family, provider in (("codex_cli", SOL), ("opencode_glm", "opencode_glm")):
        for workload in sim.WORKLOADS:
            for policy in exp8.POLICIES:
                yield ARCHIVE, exp8.tag(family, workload, policy, 0), provider, provider, workload, policy
    from .exp10_sim_siblings import args_for
    for workload in sim.WORKLOADS:
        yield OUT, exp8.tag(*args_for(workload)), "codex_luna", "codex_luna", workload, "common_parent"
    from .exp10_sim_recovery import args_for as recovery_args, PROVIDER, REPRESENTATIVES, comparators
    for workload, policy in [*((w, "autoopt_full") for w in REPRESENTATIVES), *comparators()]:
        name = exp8.tag(*recovery_args(workload, policy))
        if (OUT / "sessions" / name / "result.json").exists():
            yield OUT, name, PROVIDER, PROVIDER, workload, policy
    for arm in design():
        yield OUT, exp8.tag(*arm.args()), arm.planner, arm.coder, arm.workload, arm.policy


def export(protocol):
    records, edits, pending, public_bases = {}, {}, [], {}
    packed = None
    for root, name, planner, coder, w, policy in inputs():
        directory = root / "sessions" / name
        if root != OUT and not (directory / "slot-1/result.json").is_file():
            # The release already carries the exact matched seed's records and
            # source deltas. Import only the historical controls, never live scores.
            if packed is None:
                packed = read(PUBLISHED / "trials.json")
                public_bases.update(packed["public_bases"])
                published_edits = read(PUBLISHED / "edits.json")
            item = packed["records"][name]
            require(item["source"] == "v6_archive", "unexpected packed control")
            records[name] = item
            keys = {o["state_sha"] for o in item["validation"].values()}
            keys.update(r["state_sha"] for r in item["slots"] if "state_sha" in r)
            keys.update(o["state_sha"] for r in item["slots"] for group in r["axis_validations"] for o in group)
            edits.update({k: published_edits[k] for k in keys})
            continue
        if not (directory / "result.json").exists():
            pending.append(name)
            continue
        result = read(directory / "result.json")
        baseline = result["baseline"]
        base = read(root / "patches" / (baseline + ".json"))
        if w != "c2_cnn":
            public_bases[baseline] = base
        key = digest(["exp8-source", protocol["runtime"], w, 0, "L1",
                      protocol["shape"][w]["L1"], protocol["inputs"][w]["L1"], baseline])
        artifacts = {"measurements/" + key + ".json", result["L3_baseline"], result["L3_winner"],
                     *result["L2_by_candidate"].values(),
                     *(o["artifact"] for o in result["factorial"]["cells"].values())}
        trials = []
        for slot in range(1, 7):
            path = directory / f"slot-{slot}"
            row = read(path / "result.json")
            row["calls"] = {role: read(path / f"{role}.json") for role in ("planner", "coder")
                            if (path / f"{role}.json").exists()}
            for field in ("plan", "ranked-plans", "planner-reply"):
                if (path / f"{field}.json").exists():
                    row[field] = read(path / f"{field}.json")
            if (path / "coder-reply.json").exists():
                reply = read(path / "coder-reply.json")
                # The inherited CNN source is supplied separately. Publish its
                # candidate deltas and reply fingerprint without source anchors.
                row["coder-reply"] = ({"response_sha": reply["response_sha"]} if w == "c2_cnn" else reply)
            trials.append(row)
        validation = {a: read(root / a) for a in sorted(artifacts)}
        keys = {o["state_sha"] for o in validation.values()}
        for row in trials:
            if row.get("state_sha"):
                keys.add(row["state_sha"])
            for axis in row["axis_validations"]:
                keys.update(o["state_sha"] for o in axis)
        for state_key in keys - edits.keys():
            state = read(root / "patches" / (state_key + ".json"))
            edit = delta(base, state)
            require(digest(restore(base, edit)) == state_key, "candidate identity mismatch")
            edits[state_key] = edit
        records[name] = {"planner": planner, "coder": coder, "task": "sim_" + w, "policy": policy,
                         "source": "v7_live" if root == OUT else "v6_archive", "slots": trials,
                         "seal": read(directory / "holdout-seal.json"), "result": result,
                         "baseline_L1": "measurements/" + key + ".json", "validation": validation}
    recovery_attempts = {}
    for directory in sorted((OUT / "sessions").glob("glm_deadline_control-*")):
        attempts = []
        for path in sorted(directory.glob("slot-*")):
            attempt = {key: read(path / (key + ".json")) for key in
                       ("planner", "coder", "planner-reply", "coder-reply", "plan", "ranked-plans", "result")
                       if (path / (key + ".json")).exists()}
            attempts.append(attempt)
            row = attempt.get("result", {})
            if row.get("state_sha") and row["state_sha"] not in edits:
                initial_key = attempts[0]["result"]["parent_sha"]
                base = public_bases[initial_key]
                state = read(OUT / "patches" / (row["state_sha"] + ".json"))
                edit = delta(base, state)
                require(digest(restore(base, edit)) == row["state_sha"], "recovery candidate identity mismatch")
                edits[row["state_sha"]] = edit
        recovery_attempts[directory.name] = attempts
    return {"records": records, "pending": pending, "public_bases": public_bases,
            "recovery_attempts": recovery_attempts}, edits


def rescore(name, item, protocol, edits):
    result, rows, seal = item["result"], item["slots"], item["seal"]
    observations = item["validation"]
    baseline = result["baseline"]
    b = observations[item["baseline_L1"]]
    require([r["slot"] for r in rows] == list(range(1, 7)), "slot count")
    require(result["session_seed"] == protocol["seed"], "seed")
    require(b["correct"] and b["level"] == "L1" and b["state_sha"] == baseline, "starting state")
    workload = item["task"].removeprefix("sim_")
    for obs in observations.values():
        require(obs["state_sha"] in edits and obs["shape"] == protocol["shape"][workload][obs["level"]],
                "shape or candidate identity")
    model, automatic, valid, curve, screening = [], [], {}, [], []
    models = {**protocol["models"], "opencode_glm": "glm-5.3-flash"}
    for row in rows:
        for role, call in row["calls"].items():
            expected = models[item[role]]
            require(call["requested_model"] == expected, "wrong requested model")
            if call["ok"]:
                require(call["actual_model"] == expected, "wrong returned model")
        if "ranked-plans" in row:
            audit = row["ranked-plans"]
            for plan in audit["alternatives"]:
                score = plan["predicted_fraction_saved"]
                if item["policy"] != "no_cost_aware":
                    score /= plan["charged_cost_s"]
                require(math.isclose(score, plan["score"]), "ranking score differs")
                if item["policy"] == "no_counter_falsification":
                    require(not plan["eliminated"], "falsification veto in ablated arm")
                if item["policy"] == "no_cross_layer":
                    require(plan["layer"] == "program", "non-program alternative")
        if row["origin"] == "open_model":
            model.append(row)
        else:
            require(row["origin"] == "automatic_composition" and not row["calls"] and row["inference_s"] == 0,
                    "unaccounted automatic inference")
            require(all(i < row["slot"] for i in row["source_slots"]), "future axis evidence")
            automatic.append(row)
        screened = [*row["observations"], *(o for axis in row["axis_validations"] for o in axis)]
        screening.extend(screened)
        require(all(o["level"] in ("L0", "L1") for o in screened), "search accessed validation")
        if row["status"] == "valid":
            require([o["level"] for o in row["observations"]] == ["L0", "L1"] and
                    all(o["correct"] and o["state_sha"] == row["state_sha"] for o in row["observations"]),
                    "gate failed")
            if item["policy"] in ("no_cross_layer", "single_layer"):
                require(edits[row["state_sha"]]["knobs"] == edits[baseline]["knobs"], "hardware changed")
            valid[row["state_sha"]] = row
        best = min([b["cycles"], *(r["observations"][-1]["cycles"] for r in valid.values())])
        curve.append(b["cycles"] / best)
        require(curve[-1] == row["running_best_L1_speedup"], "L1 trajectory")
    ranked = sorted(valid, key=lambda k: (valid[k]["observations"][-1]["cycles"], k))
    reserved = [k for k in ranked if valid[k]["origin"] == "automatic_composition" and
                valid[k]["observations"][-1]["cycles"] < b["cycles"]][:1]
    nominees = (reserved + [k for k in ranked if k not in reserved])[:2]
    require(seal["selection_L2_seats"] == nominees and set(seal["evidence"]) == {baseline, *nominees}, "promotion")
    candidates = {k: observations[path] for k, path in seal["evidence"].items()}
    require(all(o["level"] == "L2" and o["state_sha"] == k for k, o in candidates.items()), "L2 evidence")
    winner = min((k for k in candidates if candidates[k]["correct"]),
                 key=lambda k: (candidates[k]["cycles"], k != baseline, k))
    require(winner == seal["winner"] == result["winner"], "sealed winner")
    a, z = (observations[result["L3_" + k]] for k in ("baseline", "winner"))
    require(a["level"] == z["level"] == "L3" and a["state_sha"] == baseline and z["state_sha"] == winner, "L3")
    ratio = a["cycles"] / z["cycles"] if a["correct"] and z["correct"] else None
    require(ratio == result["L3_speedup"], "L3 ratio")
    factorial = result["factorial"]
    for cell in factorial["cells"].values():
        obs = observations[cell["artifact"]]
        require(obs["level"] == "L2" and obs["correct"] == cell["correct"] and obs.get("cycles") == cell["cycles"],
                "factorial cell")
    composites = []
    for row in automatic:
        if row["status"] != "valid":
            continue
        sw, hw = [group[-1]["cycles"] for group in row["axis_validations"]]
        joint = row["observations"][-1]["cycles"]
        require(max(sw, hw) < b["cycles"], "nonpositive axis")
        composites.append({"slot": row["slot"], "source_slots": row["source_slots"],
                           "cycles": {"00": b["cycles"], "10": sw, "01": hw, "11": joint},
                           "gain_over_best_axis": min(sw, hw) / joint, "winner": row["state_sha"] == winner})
    return {**{k: item[k] for k in ("task", "planner", "coder", "policy", "source")},
            "platform": "cyclesim-16nsm", "session": name, "seed": result["session_seed"],
            "slots": len(rows), "eligible": any(r["status"] == "valid" for r in model),
            "speedup": ratio, "baseline_cycles": a.get("cycles"), "winner_cycles": z.get("cycles"),
            "baseline": baseline, "winner": winner, "curve": curve, "factorial": factorial,
            "model_slots": len(model), "compile_pass": sum(r.get("first_compile_pass") is True for r in model),
            "compile_tested": sum(r.get("first_compile_pass") is not None for r in model),
            "auto_triggered": len(automatic), "auto_valid": len(composites), "auto_L1": composites,
            "screening_requests": len(screening), "screening_cache_hits": sum(bool(o.get("cache_hit")) for o in screening),
            "calls": {role: dict(Counter("ok" if r["calls"][role]["ok"] else r["calls"][role].get("error_class", "failure")
                                         for r in rows if role in r["calls"])) for role in ("planner", "coder")},
            "status_counts": dict(Counter(r["status"] for r in rows))}


def aggregate(rows):
    values = [s["speedup"] for s in rows if s["speedup"] is not None]
    return {"sessions": len(rows), "eligible": sum(s["eligible"] for s in rows), "holdouts": len(values),
            "geomean": statistics.geometric_mean(values) if values else None,
            **{k: sum(s[k] for s in rows) for k in ("model_slots", "compile_pass", "compile_tested", "auto_triggered",
                                                    "auto_valid", "screening_requests", "screening_cache_hits")}}


def check_design(rows, protocol):
    expected = {(a["planner"], a["coder"], "sim_" + a["workload"], a["policy"], "v7_live")
                for a in protocol["live"]}
    expected.update((p, p, "sim_" + w, policy, "v6_archive")
                    for p in ("codex_sol", "opencode_glm") for w in protocol["shape"]
                    for policy in ("vanilla_reactive", "single_layer", "autoopt_full"))
    actual = [(r["planner"], r["coder"], r["task"], r["policy"], r["source"]) for r in rows]
    require(len(set(actual)) == len(rows) and set(actual) <= expected, "unexpected or repeated condition")
    for task in {r["task"] for r in rows}:
        controls = {(r["baseline"], r["baseline_cycles"]) for r in rows if r["task"] == task}
        require(len(controls) == 1, "unmatched baseline")


def operations(records):
    """Use session spans for concurrency and per-session sets for physical reuse."""
    events, counts = [], Counter()
    requests = slots = 0
    for item in records:
        result = item["result"]
        events.extend([(result["first_dispatch"], 1), (result["closed"], -1)])
        keys = []
        for row in item["slots"]:
            observations = [*row["observations"], *(o for group in row["axis_validations"] for o in group)]
            keys.extend(o["execution_key"] for o in observations if o.get("execution_key"))
            slots += 1
        requests += len(keys)
        counts.update(set(keys))
    if not events:
        return {}
    active = peak = 0
    for _, increment in sorted(events):
        active += increment
        peak = max(active, peak)
    first, last = min(events)[0], max(events)[0]
    elapsed = last - first
    shared = sum(n > 1 for n in counts.values())
    pairs = sum(counts.values())
    return {"scope": "Closed live primary sessions. Spans include provider and evaluator waits. Physical keys cover screened candidates and automatic axis checks at L0/L1 only. Shared means present in at least two distinct sessions.",
            "first_dispatch": first, "last_closed": last, "elapsed_s": elapsed,
            "sessions": len(records), "slots": slots, "peak_open_sessions": peak,
            "sessions_per_hour": len(records) * 3600 / elapsed, "slots_per_minute": slots * 60 / elapsed,
            "screening_requests_with_key": requests, "distinct_execution_keys": len(counts),
            "shared_execution_keys": shared, "shared_key_fraction": shared / len(counts) if counts else None,
            "distinct_session_key_pairs": pairs, "cross_session_excess_fraction": 1 - len(counts) / pairs if pairs else None}


def winner_diff(row, public_bases, edits):
    baseline, winner = row["baseline"], row["winner"]
    if baseline == winner:
        return ""
    before, after = edits[baseline], edits[winner]
    changes = []
    if baseline in public_bases:
        original = public_bases[baseline]
        selected = restore(original, after)
        changes.extend(difflib.unified_diff(original["source"].splitlines(keepends=True),
                                           selected["source"].splitlines(keepends=True),
                                           fromfile="baseline.ntcu", tofile="winner.ntcu", n=0))
    else:
        for i, j, added in after["changes"]:
            changes.append(f"@@ line {i+1}, {j-i} original lines withheld @@\n")
            changes.extend("+" + line for line in added)
    for field, old, new in [("block", before["block"], after["block"]),
                            *((k, before["knobs"][k], v) for k, v in sorted(after["knobs"].items()))]:
        if old != new:
            changes.append(f"-{field} = {old}\n+{field} = {new}\n")
    return "".join(changes)


def recovery_status(data):
    status = []
    for name, attempts in sorted(data["recovery_attempts"].items()):
        workload = next(w for w in ("gemm_tiled", "stencil_conv2d") if w in name)
        policy = name.removeprefix(f"glm_deadline_control-{workload}-").removesuffix("-s0")
        closed = name in data["records"]
        rows = [a["result"] for a in attempts if "result" in a]
        stopped = len(rows) >= 2 and all(r["status"] in ("planner_failed", "coder_failed") for r in rows[-2:])
        status.append({"session": name, "task": "sim_" + workload, "policy": policy, "closed": closed,
                       "stopped_after_failures": stopped and not closed, "completed_slots": len(rows),
                       "status_counts": dict(Counter(r["status"] for r in rows)),
                       "compile_tested": sum(r.get("first_compile_pass") is not None for r in rows),
                       "compile_pass": sum(r.get("first_compile_pass") is True for r in rows)})
    return status


def summarize(data, protocol, edits):
    scored = [rescore(k, v, protocol, edits) for k, v in sorted(data["records"].items())]
    for row in scored:
        row["diff"] = winner_diff(row, data["public_bases"], edits)
    siblings = [s for s in scored if s["policy"] == "common_parent"]
    recovery = [s for s in scored if s["session"].startswith("glm_deadline_control-")]
    rows = [s for s in scored if s not in siblings and s not in recovery]
    live = [data["records"][s["session"]] for s in rows if s["source"] == "v7_live"]
    check_design(rows, protocol)
    groups = []
    for planner, coder, policy in sorted({(s["planner"], s["coder"], s["policy"]) for s in rows}):
        subset = [s for s in rows if (s["planner"], s["coder"], s["policy"]) == (planner, coder, policy)]
        groups.append({"planner": planner, "coder": coder, "policy": policy, **aggregate(subset)})
    matched = [s for s in rows if s["task"] in ("sim_gemm_tiled", "sim_stencil_conv2d") and
               s["planner"] == s["coder"] and s["planner"] in ("opencode_glm", "opencode_glm5")]
    return {"platform": "cyclesim-16nsm", "sessions": rows, "groups": groups, "pending": sorted(data["pending"]),
            "common_parent": siblings, "operations": operations(live), "glm_recovery": recovery,
            "glm_recovery_status": recovery_status(data),
            "glm_recovery_calls": {name: {role: dict(Counter(
                "ok" if r[role]["ok"] else r[role].get("error_class", "failure")
                for r in attempts if role in r)) for role in ("planner", "coder")}
                for name, attempts in data["recovery_attempts"].items()},
            "matched_glm": {p: aggregate([s for s in matched if s["planner"] == p])
                            for p in ("opencode_glm", "opencode_glm5")},
            "notes": "One matched seed. L3 ratios include baseline retention. Eligibility requires a valid model edit. Compile denominators exclude automatic slots. Conditional compile uses compile_tested. Per-seat yield uses model_slots. L2 attribution may be diagnostic. Online automatic L1 combinations are listed separately."}


def example(data, edits):
    from .adapters.sim_suite import STENCIL, DEFAULT
    name = "codex_cli-stencil_conv2d-autoopt_full-s0"
    item = data["records"][name]
    baseline = {"source": STENCIL, "block": [8, 4], "knobs": DEFAULT}
    result = item["result"]
    winner = restore(baseline, edits[result["winner"]])
    initial = item["validation"][item["baseline_L1"]]
    steps = []
    for row in item["slots"]:
        if row["status"] != "valid":
            continue
        state = restore(baseline, edits[row["state_sha"]])
        steps.append({"slot": row["slot"], "mechanism": row["mechanism"], "layer": row["changed_layer"],
                      "block": state["block"], "knobs": state["knobs"], "feedback": row["feedback"],
                      "counters": row["observations"][-1]["counters"], "winner": row["state_sha"] == result["winner"]})
    diff = difflib.unified_diff(baseline["source"].splitlines(True), winner["source"].splitlines(True),
                                fromfile="baseline.ntcu", tofile="winner.ntcu")
    return {"session": name, "source": item["source"], "task": item["task"], "planner": item["planner"],
            "coder": item["coder"], "policy": item["policy"], "level": "L1", "shape": initial["shape"],
            "baseline": {**baseline, "counters": initial["counters"]}, "steps": steps, "winner": winner,
            "diff": "".join(diff), "L3_speedup": result["L3_speedup"],
            "L3_baseline_cycles": result["L3_baseline_cycles"], "L3_winner_cycles": result["L3_winner_cycles"]}


def check_positive(test, data, edits):
    require(test["preselected"] and not test["included_in_primary"] and test["new_model_calls"] == 0, "control scope")
    baseline = test["states"]["00"]
    sw, hw, joint = [test["states"][k] for k in ("10", "01", "11")]
    original = data["records"][test["source_session"]]
    historical = [restore(baseline, edits[original["slots"][n-1]["state_sha"]]) for n in test["source_slots"]]
    require(historical == [sw, joint] and hw == {**baseline, "knobs": joint["knobs"]}
            and joint == {**sw, "knobs": hw["knobs"]}, "preselected states")
    auto = test["trajectory"][2]
    require(auto["origin"] == "automatic_composition" and auto["source_slots"] == [1, 2]
            and auto["both_projections_positive"] and auto["inference_s"] == 0, "automatic gate")
    for stage, label in zip(test["trajectory"], ("10", "01", "11")):
        require(stage["state_sha"] == digest(test["states"][label]) and
                [o["level"] for o in stage["observations"]] == ["L0", "L1"] and
                all(o["correct"] for o in stage["observations"]), "screening trace")
    seal = test["seal"]
    for level, table in test["four_cells"].items():
        for label, cell in table["cells"].items():
            require(cell["correct"] and cell["state_sha"] == digest(test["states"][label])
                    and cell["level"] == level and cell["shape"] == test["shape"][level], "control evidence")
            if level == "L2":
                require(cell["finished"] <= seal["sealed"] and cell["cycles"] == seal["L2_cycles"][label], "late L2")
            if level == "L3":
                require(cell["started"] >= seal["sealed"], "early L3")
        a, b, c, d = [table["cells"][k]["cycles"] for k in ("00", "10", "01", "11")]
        require(table["baseline_to_joint"] == a / d and table["fastest_single_to_joint"] == min(b, c) / d
                and table["interaction_savings_cycles"] == b + c - a - d, "control contrast")
    winner = min(seal["L2_cycles"], key=lambda k: (seal["L2_cycles"][k], k))
    held = test["four_cells"]["L3"]["cells"]
    require(winner == seal["winner"] and test["L3_speedup"] == held["00"]["cycles"] / held[winner]["cycles"],
            "control selection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Recompute from compact trials without native dependencies")
    args = parser.parse_args()
    if not args.verify and OUT == PUBLISHED and (OUT / "trials.json.gz").exists():
        parser.error("Use --verify for published scores or AUTOOPT_SIM_REPLAY=1 for a fresh campaign")
    protocol = read(OUT / "protocol.json")
    if args.verify:
        data, edits = read(OUT / "trials.json"), read(OUT / "edits.json")
    else:
        data, edits = export(protocol)
    summary = summarize(data, protocol, edits)
    if args.verify:
        require(not data["pending"] and len(summary["sessions"]) == len(protocol["live"]) + 24, "unfinished campaign")
        recovery_plan = read(OUT / "glm-recovery-protocol.json")
        recovery_conditions = [(w, "autoopt_full") for w in recovery_plan["workloads"]]
        recovery_conditions.extend(read(OUT / "glm-comparator-protocol.json")["conditions"])
        closed = {r["session"] for r in summary["glm_recovery"]}
        for workload, policy in recovery_conditions:
            name = f"glm_deadline_control-{workload}-{policy}-s0"
            attempts = data["recovery_attempts"].get(name, [])
            if name not in closed:
                require(len(attempts) >= 2 and all(x["result"]["status"] in ("planner_failed", "coder_failed")
                        for x in attempts[-2:]), "recovery stopped without its registered failure condition")
        controls = read(OUT / "common-parent-protocol.json")
        require(sorted(s["task"] for s in summary["common_parent"]) ==
                sorted("sim_" + w for w in controls["workloads"]), "missing sibling control")
        require(summary == read(OUT / "summary.json"), "scores differ")
        check_positive(read(OUT / "positive-control.json"), data, edits)
        published = read(OUT / "example.json")
        item = data["records"][published["session"]]
        base = {k: published["baseline"][k] for k in ("source", "knobs", "block")}
        require(restore(base, edits[item["result"]["winner"]]) == published["winner"], "example source differs")
        for step in published["steps"]:
            row = item["slots"][step["slot"] - 1]
            require(row["observations"][-1]["counters"] == step["counters"], "example counters differ")
    else:
        save(OUT / "trials.json", data)
        save(OUT / "edits.json", edits)
        save(OUT / "summary.json", summary)
        save(OUT / "example.json", example(data, edits))
    print(len(summary["sessions"]), "main,", len(summary["common_parent"]), "controls,", len(summary["glm_recovery"]), "recovery,", len(summary["pending"]), "pending")


if __name__ == "__main__":
    main()
