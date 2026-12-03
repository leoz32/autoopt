"""Recompute device scores, promotion, sealed choices and transfer joins offline."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from . import exp10_cuda as study
from . import exp10_spmv as csr
from .adapters import cuda_suite as suite
from .gpu_records import paths, read


def require(ok, message):
    if not ok:
        raise ValueError(message)


def observation(row, node, uuid, task, level, spec):
    shape = suite.workload(task, level)
    require(
        row["correct"]
        and not row["host_only"]
        and row["spec"] == spec
        and row["platform"] == node
        and row["task"] == task
        and row["level"] == level
        and row["workload"] == shape,
        "incorrect workload or oracle",
    )
    require(
        row["build"]["source_sha256"]
        == hashlib.sha256(suite.source(task, spec)).hexdigest(),
        "source identity mismatch",
    )
    for key in ("admission_before", "admission_after"):
        card = row[key]
        require(
            card["uuid"] == uuid
            and card["state"] == "idle"
            and card["graphics_processes"] >= 0
            and card["compute_processes"] == 0
            and 0
            <= card["used_mib"]
            < card.get("max_idle_mib", 500 if node == "hopper-h20" else 300)
            and card["sm_utilization"] == 0,
            "device or admission mismatch",
        )
    samples = row["samples"]
    require(
        len(samples) == shape["reps"]
        and all(
            s["elements_checked"] == shape["expected_elements"]
            and math.isfinite(s["max_abs_error"])
            for s in samples
        ),
        "incomplete numerical check",
    )
    for key in study.TIMER_KEYS:
        values = [s[key] for s in samples]
        require(
            all(math.isfinite(x) and x >= 0 for x in values)
            and median(values) == row[key],
            "timer disagrees with samples",
        )
    require(row["metric"] == row["request_ms"] > 0, "invalid primary metric")


def block(data, identity, level, spec, order="ABBA", base=None):
    base = base or suite.baseline(identity[2])
    require(
        data["order"] == order
        and data["correct"]
        and len(data["records"]) == 4
        and data["distinct"] == (base != spec),
        "incomplete paired block",
    )
    rows = data["records"]
    for arm, row in zip(order, rows):
        observation(row, *identity, level, base if arm == "A" else spec)
    pairs = [(0, 1), (3, 2)] if order == "ABBA" else [(1, 0), (2, 3)]
    for key, prefix in (("metric", ""), ("kernel_event_ms", "kernel_")):
        ratios = [
            rows[a][key] / rows[b][key] if rows[b][key] else None for a, b in pairs
        ]
        score = mean(ratios) if None not in ratios else None
        require(
            data[prefix + "paired_speedups"] == ratios
            and data[prefix + "speedup"] == score,
            "incorrect ordered ratios",
        )
    return data["speedup"] if base != spec else 1.0


def trace(t):
    ident = t["platform"], t["device_uuid"], t["task"]
    change = t.get("device_change")
    require("holdout" in t, "missing primary holdout")
    study.validate_transition(t, t["holdout"]["records"][0]["admission_before"])
    target = t["platform"], t.get("execution_uuid", t["device_uuid"]), t["task"]
    require(change or target == ident, "undocumented device transition")

    def device(slot, key):
        return ident if not change or slot in change[key + "_slots"] else target

    base = suite.baseline(t["task"])
    require(
        t["protocol"] == study.protocol_id(t["task"], t["foreign"], t["device_arch"])
        and t["planner"] == t["coder"],
        "protocol or provider mismatch",
    )
    history = t["history"]
    require(
        t["baseline"] == base
        and t["complete"]
        and t["seal"] == study.decision_digest(t)
        and [r["slot"] for r in history] == list(range(1, 7)),
        "invalid six-decision seal",
    )
    observation(t["probe"], *ident, "L0", base)
    block(t["reference"], ident, "L1", base)
    require(
        study.serial_profile(t["reference"]) == t["profile"], "serial profile mismatch"
    )
    score = "utility" if t["policy"] == study.FULL else "l1"
    promoted = sorted(
        (r for r in history if r.get("l1", 0) > 1), key=lambda r: -r[score]
    )[:2]
    curve = []
    for r in history:
        if "provider" in r:
            meta = r["provider"]
            expected = study.providers.FLAGSHIPS[t["planner"]][1]
            require(
                meta["provider"] == t["planner"]
                and meta["requested_model"] == expected
                and meta["model"] == expected,
                "unexpected provider or model",
            )
            if t["planner"] in study.providers.OPENCODE:
                require(t["task"] in study.REPRESENTATIVE, "Go task outside panel")
            require(
                meta.get("timeout_retries", 0)
                in ((0, 1) if expected == "glm-5.3" else (0,)),
                "unexpected timeout retry",
            )
        if "spec" in r:
            require(
                r["diff"] == suite.patch(t["task"], r["spec"]), "proposal diff mismatch"
            )
        if "l1" in r:
            observation(r["probe"], *device(r["slot"], "probe"), "L0", r["spec"])
            cost = r["probe"]["prebuild"]["compile_wall_s"] + sum(
                v["host_wall_s"] + v["build"]["compile_wall_s"]
                for v in [r["probe"], *r["screen"]["records"]]
            )
            require(
                cost > 0 and math.isclose(cost, r["cost_s"]), "evaluation cost mismatch"
            )
            require(
                r["l1"]
                == block(r["screen"], device(r["slot"], "screen"), "L1", r["spec"]),
                "screen mismatch",
            )
            require(
                math.isclose(r["utility"], max(0, 1 - 1 / r["l1"]) / r["cost_s"]),
                "cost mismatch",
            )
        curve.append(max(1, curve[-1] if curve else 1, r.get("l1", 0)))
        if "validation" in r:
            require(r in promoted, "unpromoted validation")
            block(r["validation"], device(r["slot"], "validation"), "L2", r["spec"])
        elif r in promoted:
            require("validation_failure" in r, "missing L2")
    passed = [
        r
        for r in promoted
        if "validation" in r and min(r["validation"]["paired_speedups"]) >= 1.02
    ]
    winner = (
        max(passed, key=lambda r: r["validation"]["speedup"])["spec"]
        if passed
        else base
    )
    require(
        winner == t["winner"]
        and curve == t["curve"]
        and t["diff"] == suite.patch(t["task"], winner),
        "winner, curve or diff mismatch",
    )
    valid = sum("l1" in r for r in history)
    require(valid == t["measured_candidates"], "screen count mismatch")
    for name, field, order in (
        ("holdout", "speedup", "ABBA"),
        ("holdout_baab", "baab_speedup", "BAAB"),
    ):
        require(name in t, f"missing {order} holdout for {t['platform']} {t['task']}")
        ratio = block(t[name], target, "L3", winner, order)
        require(t[field] == (ratio if valid else None), "holdout mismatch")


def verify_transfer(r, by_key):
    a, b, task = r["origin"], r["platform"], r["task"]
    raw = read(study.ROOT / "transfer" / f"{b}-{a}-{task}.json")
    require(
        r["complete"]
        and r
        == {
            k: v
            for k, v in raw.items()
            if k
            not in (
                "blind",
                "blind_baab",
                "matched_cold",
                "matched_cold_baab",
                "replacement_checkpoint",
            )
        },
        "transfer summary mismatch",
    )
    donor, cold, cond = (
        by_key[n, task, "codex_luna", study.FULL, o]
        for n, o in ((a, None), (b, None), (b, a))
    )
    if "replacement_checkpoint" in raw:
        study.validate_replacement(raw, cond)
        old = raw["replacement_checkpoint"]["trace"]
        for key, order in (("holdout", "ABBA"), ("holdout_baab", "BAAB")):
            if key in old:
                require(old["winner"] == cond["winner"], "selection changed after L3")
                block(
                    old[key],
                    (b, r["previous_device_uuid"], task),
                    "L3",
                    old["winner"],
                    order,
                )
    else:
        require("previous_device_uuid" not in r, "missing original transfer receipts")
    target = b, r["device_uuid"], task
    require(
        r["device_uuid"] == cond.get("execution_uuid", cond["device_uuid"]),
        "unmatched conditioned target",
    )
    if r.get("cold_retimed"):
        require(
            r["cold_search_device_uuid"] == cold["device_uuid"],
            "cold provenance mismatch",
        )
        require(
            study.matching_sku(
                cold, raw["matched_cold"]["records"][0]["admission_before"]
            ),
            "replacement SKU differs",
        )
        for name, field, order in (
            ("matched_cold", "cold", "ABBA"),
            ("matched_cold_baab", "cold_baab", "BAAB"),
        ):
            require(
                block(raw[name], target, "L3", cold["winner"], order) == r[field],
                "retimed cold mismatch",
            )
    else:
        require(
            r["device_uuid"] == cold.get("execution_uuid", cold["device_uuid"]),
            "unmatched cold target",
        )
    require(
        cond["foreign"]
        == dict(
            platform=a,
            device_arch=donor["device_arch"],
            screen=donor["profile"],
            choice=donor["winner"],
            observations=[study.visible(x, study.FULL) for x in donor["history"]],
        ),
        "foreign evidence differs from donor screening record",
    )
    for label, t in (("source", donor), ("cold", cold), ("conditioned", cond)):
        require(r[label + "_seal"] == t["seal"], "transfer seal mismatch")
        if label != "source":
            require(r[label + "_curve"] == t["curve"], "transfer curve mismatch")
            if label == "cold" and r.get("cold_retimed"):
                continue
            require(
                (r[label], r[label + "_baab"]) == (t["speedup"], t["baab_speedup"]),
                "transfer score mismatch",
            )
    for name, field, order in (
        ("blind", "blind_speedup", "ABBA"),
        ("blind_baab", "blind_baab_speedup", "BAAB"),
    ):
        ratio = block(
            raw[name], (b, r["device_uuid"], task), "L3", donor["winner"], order
        )
        require(
            r[field] == (ratio if donor["measured_candidates"] else None),
            "blind score mismatch",
        )


def verify(*, published=True):
    summary = read(study.ROOT / "summary.json")
    nodes = {r["platform"] for r in summary["sessions"]}
    require(nodes, "empty target set")
    if published:
        require(
            nodes == set(study.cluster.ARCHIVE_NODES.values()),
            "missing reference tiers",
        )
    for node in nodes:
        path = study.ROOT / ("spmv-" + node + ".json")
        if published or path.exists() or path.with_suffix(".json.gz").exists():
            csr.verify(read(path))
    by_key = {}
    for path in paths(study.ROOT / "traces"):
        t = read(path)
        require(
            path.name.removesuffix(".gz")
            == study.campaign_id(
                t["platform"], t["task"], t["planner"], t["policy"], t["foreign"]
            )
            + ".json",
            "trace filename mismatch",
        )
        trace(t)
        origin = (t["foreign"] or {}).get("platform")
        key = t["platform"], t["task"], t["planner"], t["policy"], origin
        require(key not in by_key, "duplicate trace")
        by_key[key] = t
    expected = {(n, *job, None) for n in nodes for job in study.matrix()}
    moves = {(a, b, t) for a in nodes for b in nodes if a != b for t in suite.TASKS}
    require(
        set(by_key)
        == expected | {(b, t, "codex_luna", study.FULL, a) for a, b, t in moves},
        "incomplete or unexpected study matrix",
    )
    seen = set()
    for row in summary["sessions"]:
        key = row["platform"], row["task"], row["planner"], row["policy"], None
        t = by_key[key]
        require(
            key not in seen
            and row["seal"] == t["seal"]
            and row["speedup"] == t["speedup"]
            and row["baab_speedup"] == t["baab_speedup"]
            and row
            == {
                k: v
                for k, v in t.items()
                if k
                not in (
                    "history",
                    "reference",
                    "holdout",
                    "holdout_baab",
                    "probe",
                    "device_change_checkpoint",
                )
            },
            "session summary mismatch",
        )
        seen.add(key)
    require(seen == expected, "missing session summaries")
    require(
        len(paths(study.ROOT / "transfer")) == len(moves),
        "unexpected transfer inventory",
    )
    for r in summary["transfers"]:
        moves.remove((r["origin"], r["platform"], r["task"]))
        verify_transfer(r, by_key)
    require(not moves, "missing directed comparisons")
    return dict(
        platforms=sorted(nodes),
        sessions=len(seen),
        transfers=len(summary["transfers"]),
        scored=sum(r["speedup"] is not None for r in summary["sessions"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="verify a complete custom CUDA study directory"
    )
    args = parser.parse_args()
    if args.output:
        study.ROOT = args.output.resolve()
    print(json.dumps(verify(published=args.output is None), indent=2))
