"""Verify the portable A100 comparison against its archived source bytes and raw observations."""

import json
import math
import re
from hashlib import sha256
from statistics import geometric_mean, mean, median

WORKLOADS = ("open_gemm_silu", "open_spmv_csr", "open_sdpa")
SPLITS = ("replay", "transfer")
ORDERS = ("ABBA", "BAAB")
SEEDS = (101, 202, 303)
NEW_METHODS = ("transfer_evolve", "cooperative_evolve")
CONTROLS = ("naive_ai", "kernel_only", "fixed", "gated", "opentuner", "vendor")
METHODS = (*CONTROLS, *NEW_METHODS)
OLD_ROUTERS = tuple(
    sorted(("naive_ai", "kernel_only", "autoopt_evolve_fixed", "autoopt_evolve"))
)
ROUTERS = (*OLD_ROUTERS, "transfer_evolve", "serial_gpu")
SERIAL = {
    "mode": "serial",
    "bundle_chunk": 1,
    "threads": 256,
    "shared_compact": False,
    "heuristic": False,
    "fast_paths": True,
    "batch_limit": 16,
}
SHAPES = {
    "replay": {
        "open_gemm_silu": [1024, 1024, 1024, 101],
        "open_spmv_csr": [49157, 131071, 24, 101],
        "open_sdpa": [32, 256, 64, 101],
    },
    "transfer": {
        "open_gemm_silu": [1153, 897, 1025, 81173],
        "open_spmv_csr": [57577, 112997, 24, 81173],
        "open_sdpa": [28, 289, 64, 81173],
    },
}
# Canonical commitments to the frozen controls. Each new selection is linked to its own training checkpoints.
CUDA_CONTROL_HASH = "0ca4372b085b6e4418d1d70aadd3e912e7ee06d59ee671df647e15b85015b449"
ROUTING_CONTROL_HASH = (
    "cfcbd34ca7bb6be9f1ddea639cfb4ff881415e4bfe6effe4ea9c0e955c646ce3"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(value, expected, label):
    require(
        isinstance(value, dict) and set(value) == set(expected),
        f"Wrong {label} membership",
    )


def sequence(value, count, label):
    require(isinstance(value, list) and len(value) == count, f"Wrong number of {label}")
    return value


def number(value, label, *, zero=False):
    require(
        type(value) in (float, int)
        and math.isfinite(value)
        and (value >= 0 if zero else value > 0),
        f"Invalid {label}",
    )
    return value


def equal(actual, expected, label):
    require(
        type(actual) in (float, int)
        and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12),
        f"Incorrect {label}",
    )


def canonical(value):
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()
    return sha256(payload).hexdigest()


def paired(records, field):
    a = [number(row[field], field) for row in records if row["role"] == "A"]
    b = [number(row[field], field) for row in records if row["role"] == "B"]
    return mean(x / y for x, y in zip(a, b)), mean(a), mean(b)


def ordered(rows, roles):
    sequence(rows, len(roles), "measurement arms")
    require([r["role"] for r in rows] == list(roles), "Incorrect measurement arm order")
    return rows


def source_hashes(archive):
    keys(archive["sources"], WORKLOADS, "source workloads")
    result = {}
    for wl, records in archive["sources"].items():
        keys(records, ("baseline", *METHODS), "sources")
        result[wl] = {}
        for method, source in records.items():
            require(
                isinstance(source, str)
                and source.count("// === FROZEN_DRIVER ===") == 1,
                "Incomplete CUDA source",
            )
            result[wl][method] = sha256(source.encode()).hexdigest()
    controls = {
        wl: {m: record[m] for m in ("baseline", *CONTROLS)}
        for wl, record in result.items()
    }
    require(
        canonical(controls) == CUDA_CONTROL_HASH,
        "Previously frozen CUDA controls changed",
    )
    return result


def verify_trace(row, activity):
    samples = sequence(row["samples"], 7, "oracle samples")
    for s in samples:
        require(s["fresh_inputs_ok"] is True, "Changed-input oracle failed")
        number(s["max_err"], "oracle error", zero=True)
        number(s["wall_ms"], "oracle wall time")
        if activity:
            require(
                type(s["kernel_count"]) is int and s["kernel_count"] > 0,
                "Missing CUPTI kernel records",
            )
            number(s["activity_ms"], "kernel interval union")
        else:
            require(
                s["activity_ms"] == -1 and s["kernel_count"] == 0,
                "Unexpected probe in untraced mutation audit",
            )
    if activity:
        equal(
            row["kernel_ms"],
            median(s["activity_ms"] for s in samples),
            "median kernel interval union",
        )


def verify_cuda(summary, raw, hashes):
    require(
        summary["model"] == "codex_luna"
        and summary["search_slots"] == 12
        and summary["shapes"] == SHAPES,
        "CUDA registration differs",
    )
    keys(summary["cuda"], SPLITS, "CUDA summary splits")
    keys(raw["cuda"], SPLITS, "CUDA evidence splits")
    for split in SPLITS:
        keys(summary["cuda"][split], METHODS, "reported CUDA methods")
        keys(raw["cuda"][split], METHODS, "measured CUDA methods")
        for method in METHODS:
            group = summary["cuda"][split][method]
            keys(group["tasks"], WORKLOADS, "CUDA summary workloads")
            keys(group["gm"], ORDERS, "CUDA aggregate orders")
            records = raw["cuda"][split][method]
            keys(records, WORKLOADS, "CUDA raw workloads")
            rates = {order: [] for order in ORDERS}
            for wl, cell in records.items():
                shape = SHAPES[split][wl]
                require(
                    cell["shape"] == shape[:3]
                    and cell["input_seed"] == shape[3]
                    and cell["host"] == "a100"
                    and cell["argv"] == [*map(str, shape[:3]), "7", str(shape[3])],
                    "Wrong CUDA input shape, input seed, device route or repetitions",
                )
                base = hashes[wl]["baseline"]
                cand = hashes[wl][method]
                require(
                    cell["candidate_sha256"] == cand
                    and cell["baseline_sha256"] == base
                    and cell["compiled_source_sha256"] == {"A": base, "B": cand},
                    "CUDA source hash differs",
                )
                task = group["tasks"][wl]
                require(
                    cell["same_source"] is (base == cand)
                    and task["same_source"] is (base == cand),
                    "Wrong same-source label",
                )
                keys(cell["request"], ORDERS, "request orders")
                if method in NEW_METHODS:
                    keys(cell["activity"], ORDERS, "activity orders")
                    for arm in ordered(cell["fresh"], "AB"):
                        verify_trace(arm, False)
                else:
                    require(
                        "fresh" not in cell and "activity" not in cell,
                        "Unregistered audit",
                    )
                for order in ORDERS:
                    rows = ordered(cell["request"][order], order)
                    for arm in rows:
                        require(
                            arm["ok"] is True, "Failed request in accepted measurement"
                        )
                        number(arm["max_err"], "request oracle error", zero=True)
                    rate, a, b = paired(rows, "request_ms")
                    metrics = task[order]
                    equal(metrics["req_speedup"], rate, "request speedup")
                    equal(metrics["base_req_ms"], a, "baseline request latency")
                    equal(metrics["cand_req_ms"], b, "candidate request latency")
                    rates[order].append(rate)
                    kr, _, kc = paired(rows, "kernel_ms")
                    equal(metrics["kern_speedup"], kr, "event kernel speedup")
                    equal(metrics["cand_kern_ms"], kc, "event kernel latency")
                    if method in NEW_METHODS:
                        activity = ordered(cell["activity"][order], order)
                        for arm in activity:
                            verify_trace(arm, True)
                        kr, _, kc = paired(activity, "kernel_ms")
                        equal(metrics["cupti_speedup"], kr, "CUPTI speedup")
                        equal(metrics["cupti_ms"], kc, "CUPTI kernel latency")
                    else:
                        require(
                            "cupti_speedup" not in metrics
                            and "cupti_ms" not in metrics,
                            "Unregistered kernel trace",
                        )
            for order in ORDERS:
                equal(
                    group["gm"][order],
                    geometric_mean(rates[order]),
                    "three-workload geometric mean",
                )


def valid_spec(spec):
    keys(spec, SERIAL, "routing policy")
    require(spec["mode"] in ("serial", "packed"), "Invalid routing policy mode")
    for key, domain in (
        ("bundle_chunk", (1, 2, 4, 8, 12)),
        ("threads", (64, 128, 256, 512)),
        ("batch_limit", (16, 32, 64)),
    ):
        require(
            type(spec[key]) is int and spec[key] in domain,
            "Routing policy outside its search domain",
        )
    for key in ("fast_paths", "heuristic", "shared_compact"):
        require(type(spec[key]) is bool, "Incorrect routing switch")


def verify_training(rows, hashes):
    expected = {(w, m, 101) for w in WORKLOADS for m in NEW_METHODS}
    expected.update(("pa2_gpu", "transfer_evolve", s) for s in SEEDS)
    sequence(rows, len(expected), "training searches")
    seen = set()
    routing = {}
    for d in rows:
        wl, method, seed = d["workload"], d["method"], d["seed"]
        key = (wl, method, seed)
        require(key in expected - seen, "Missing, unknown or duplicated search budget")
        seen.add(key)
        trials = sequence(d["trials"], 12, "charged decisions")
        require(
            [t["slot"] for t in trials] == list(range(1, 13))
            and all(type(t["slot"]) is int and type(t["ok"]) is bool for t in trials),
            "Malformed slot sequence",
        )
        if wl == "pa2_gpu":
            valid_spec(d["sealed_spec"])
            for t in trials:
                require(
                    type(t["model_decisions"]) is int
                    and t["model_decisions"] in (0, 1),
                    "Invalid routing decision charge",
                )
                if "spec" in t:
                    valid_spec(t["spec"])
                if t["ok"]:
                    require(
                        "spec" in t and t["metrics"]["exact_match"] is True,
                        "Accepted search trial lacks its routing oracle",
                    )
                    number(t["metrics"]["wall_ms"], "routing training time")
            require(
                type(d["l2_passed"]) is bool
                and (d["l2_passed"] or d["sealed_spec"] == SERIAL),
                "Unrecorded routing fallback",
            )
            require(
                d["sealed_spec"] == SERIAL
                or any(t["ok"] and t["spec"] == d["sealed_spec"] for t in trials),
                "Unmeasured routing selection",
            )
            routing[str(seed)] = d["sealed_spec"]
            continue
        base = hashes[wl]["baseline"][:16]
        for t in trials:
            require(
                type(t["automatic"]) is bool, "Invalid CUDA automatic-slot indicator"
            )
            if t.get("cid") is not None:
                require(
                    isinstance(t["cid"], str)
                    and re.fullmatch(r"[0-9a-f]{16}", t["cid"]),
                    "Invalid trial CID",
                )
            if t["ok"]:
                require(t.get("cid"), "Accepted CUDA trial lacks its source ID")
                number(t["metrics"]["request_ms"], "CUDA training request time")
                number(t["metrics"]["kernel_ms"], "CUDA training event time")
        if method == "cooperative_evolve":
            require(
                sum(t["automatic"] for t in trials) == 5,
                "Wrong cooperative automatic-slot budget",
            )
        selected = base
        floor = 1
        for gen, cp in enumerate(
            sequence(d["checkpoints"], 3, "training generations"), 1
        ):
            tested = cp["tested"]
            ratios = cp["ratios"]
            eligible = {base, *[t["cid"] for t in trials[: 4 * gen] if t["ok"]]}
            require(
                cp["generation"] == gen
                and (tested is None or tested in eligible)
                and isinstance(ratios, list)
                and len(ratios) in (0, 2),
                "L2 checkpoint uses an unavailable training candidate or invalid paired records",
            )
            for value in ratios:
                number(value, "paired validation speedup")
            passed = bool(ratios) and min(ratios) >= 1.015
            require(
                cp["passed"] is passed and (not ratios or tested in eligible - {base}),
                "L2 pass gate differs",
            )
            if passed and min(ratios) > floor:
                selected, floor = tested, min(ratios)
            require(
                cp["selected"] == selected,
                "L2 selection does not follow the frozen retention rule",
            )
        require(
            selected == hashes[wl][method][:16],
            "Final CUDA source differs from B12 selection",
        )
    require(seen == expected, "Incomplete training cohort")
    return routing


def verify_routing(summary, raw, routing):
    directions = ("canonical", "permuted")
    keys(summary["routing"], directions, "routing summary splits")
    keys(raw["routing"], directions, "routing evidence splits")
    old = {}
    for split in directions:
        group = summary["routing"][split]
        blocks = raw["routing"][split]
        keys(group, ROUTERS, "routing methods")
        keys(blocks, map(str, SEEDS), "routing seeds")
        for seed_index, seed in enumerate(SEEDS):
            sid = str(seed)
            block = blocks[sid]
            reference_old = old.setdefault(sid, {})
            sequence_order = list(ROUTERS[seed_index:] + ROUTERS[:seed_index])
            require(
                block["schedule"] == [sequence_order, list(reversed(sequence_order))],
                "Incorrect mirrored routing schedule",
            )
            keys(block["arms"], ROUTERS, "routing arm methods")
            observed = {}
            for method, series in block["arms"].items():
                specs = []
                times = {"cpu": [], "wall": []}
                for i, arm in enumerate(
                    sequence(series, 2, "mirrored routing observations")
                ):
                    require(
                        type(arm["round"]) is int
                        and type(arm["position"]) is int
                        and arm["round"] == i + 1
                        and arm["position"] == block["schedule"][i].index(method) + 1,
                        "Wrong routing arm position",
                    )
                    spec = arm["spec"]
                    valid_spec(spec)
                    specs.append(spec)
                    m = arm["metrics"]
                    require(
                        m["ok"] is True
                        and m["exact_match"] is True
                        and m["tiles"] == 12
                        and m["queries"] == 59
                        and m["bundle_chunk"] == spec["bundle_chunk"]
                        and m["mode"] == spec["mode"],
                        "Invalid routing query or configuration receipt",
                    )
                    for name in ("cpu", "wall", "solve"):
                        values = sequence(m[name + "_samples_ms"], 7, "routing samples")
                        for v in values:
                            number(v, "routing sample time")
                        reported = number(m[name + "_ms"], "published arm median")
                        require(
                            abs(median(values) - reported) <= 0.00005002,
                            "Routing median differs from raw samples",
                        )
                        if name in times:
                            times[name].append(reported)
                    require(
                        all(
                            s <= w + 1e-8
                            for s, w in zip(m["solve_samples_ms"], m["wall_samples_ms"])
                        ),
                        "Solve interval exceeds wall time",
                    )
                require(
                    specs[0] == specs[1], "Changed routing policy between repeated arms"
                )
                if method in OLD_ROUTERS:
                    previous = reference_old.setdefault(method, specs[0])
                    require(
                        previous == specs[0], "Routing control changed between splits"
                    )
                else:
                    require(
                        specs[0]
                        == (SERIAL if method == "serial_gpu" else routing[sid]),
                        "Different sealed routing candidate",
                    )
                observed[method] = {k: mean(v) for k, v in times.items()}
            serial = observed["serial_gpu"]["wall"]
            for method, t in observed.items():
                stats = group[method]["seeds"]
                keys(stats, map(str, SEEDS), "routing summary seeds")
                s = stats[sid]
                require(s["exact_match"] is True, "Incorrect routing correctness claim")
                equal(s["cpu_ms"], t["cpu"], "CPU reference time")
                equal(s["wall_ms"], t["wall"], "GPU wall time")
                equal(
                    s["speedup_vs_cpu"],
                    t["cpu"] / t["wall"],
                    "CPU-normalized routing speedup",
                )
                equal(
                    s["speedup_vs_serial_gpu"],
                    serial / t["wall"],
                    "serial-GPU-normalized routing speedup",
                )
        for result in group.values():
            x = [result["seeds"][str(s)]["speedup_vs_cpu"] for s in SEEDS]
            equal(result["median"], median(x), "routing three-seed median")
            equal(result["gm"], geometric_mean(x), "routing three-seed geometric mean")
    require(
        canonical(old) == ROUTING_CONTROL_HASH,
        "Previously frozen routing controls changed",
    )


def verify_cost(summary, raw, selected):
    roles = {
        "factorial": ("base", "kernel", "host", "both"),
        "common_registration": ("baseline", selected, "opentuner", "vendor"),
    }
    fields = (
        "request_ms",
        "first_ms",
        "registration_release_ms",
        "kernel_ms",
        "h2d_ms",
        "d2h_ms",
    )
    keys(raw["cost"], roles, "cost studies")
    for study, seq in roles.items():
        keys(raw["cost"][study], WORKLOADS, "raw diagnostic workloads")
        keys(summary[study], WORKLOADS, "summarized diagnostic workloads")
        for wl, series in raw["cost"][study].items():
            ordered(series, seq + seq[::-1])
            table = summary[study][wl]
            keys(table["means"], seq, "diagnostic means")
            means = {}
            for role in seq:
                rows = [r for r in series if r["role"] == role]
                require(
                    all(r["ok"] is True for r in rows), "Failed diagnostic observation"
                )
                means[role] = {}
                for f in fields:
                    v = mean(
                        number(
                            r[f],
                            f,
                            zero=f in ("h2d_ms", "d2h_ms", "registration_release_ms"),
                        )
                        for r in rows
                    )
                    means[role][f] = v
                    equal(table["means"][role][f], v, "diagnostic arithmetic mean")
            if study == "common_registration":
                keys(
                    table["relative_to_selected"],
                    seq,
                    "common-registration comparisons",
                )
                for role in seq:
                    equal(
                        table["relative_to_selected"][role],
                        means[role]["request_ms"] / means[selected]["request_ms"],
                        "common-registration ratio",
                    )
                continue
            keys(
                table["cost"],
                ("host", "both", "host_after_kernel"),
                "setup diagnostics",
            )
            for key, old, new in (
                ("host", "base", "host"),
                ("both", "base", "both"),
                ("host_after_kernel", "kernel", "both"),
            ):
                a, b = means[old], means[new]
                gain = a["request_ms"] - b["request_ms"]
                setup = (
                    b["first_ms"]
                    + b["registration_release_ms"]
                    - a["first_ms"]
                    - a["registration_release_ms"]
                )
                cp = table["cost"][key]
                equal(cp["warm_gain_ms"], gain, "warm request saving")
                equal(
                    cp["extra_first_and_release_ms"], setup, "initialization difference"
                )
                want = 1 + math.ceil(max(0, setup) / gain) if gain > 0 else None
                actual = cp["break_even_requests"]
                require(
                    actual is None
                    if want is None
                    else type(actual) is int and actual == want,
                    "Wrong break-even horizon",
                )
            interaction = (
                means["base"]["request_ms"]
                + means["both"]["request_ms"]
                - means["kernel"]["request_ms"]
                - means["host"]["request_ms"]
            )
            equal(table["interaction_ms"], interaction, "factorial interaction")


def verify_matched(summary, archive):
    """Verify both matched_a100 members and return counts and the independently derived joint decisions."""
    try:
        s = summary["matched_a100"]
        raw = archive["matched_a100"]
        hashes = source_hashes(raw)
        verify_cuda(s, raw, hashes)
        policy = verify_training(raw["training"], hashes)
        verify_routing(s, raw, policy)
        verify_cost(s, raw, "transfer_evolve")
        require(
            s["cooperative_diagnostic"]["post_hoc"] is True, "Post hoc diagnostic label"
        )
        verify_cost(
            s["cooperative_diagnostic"],
            raw["cooperative_diagnostic"],
            "cooperative_evolve",
        )
        routing = s["routing"]["canonical"]
        pa2_met = all(
            routing["transfer_evolve"][stat] / routing[c][stat] >= 1.10
            for stat in ("median", "gm")
            for c in ("naive_ai", "kernel_only")
        )
        replay = s["cuda"]["replay"]
        verdict = {
            m: pa2_met
            and all(
                geometric_mean(
                    replay[m]["tasks"][wl]["ABBA"]["req_speedup"]
                    / replay[ctrl]["tasks"][wl]["ABBA"]["req_speedup"]
                    for wl in WORKLOADS
                )
                >= limit
                for ctrl, limit in (
                    ("naive_ai", 1.10),
                    ("kernel_only", 1.0),
                    ("opentuner", 1.0),
                )
            )
            for m in NEW_METHODS
        }
        return {
            "cuda_cells": 48,
            "request_arms": 384,
            "fresh_arms": 24,
            "cupti_arms": 96,
            "cupti_samples": 672,
            "routing_arms": 72,
            "cost_arms": 96,
            "training_slots": 108,
            "joint_targets_met": verdict,
        }
    except (KeyError, IndexError, TypeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("Incomplete or invalid matched A100 evidence") from exc
