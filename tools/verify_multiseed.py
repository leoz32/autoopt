"""Recompute the complete multiseed comparison offline using only the standard library.

The archive stores the request timer as emitted by the driver (one median per
arm), individual fresh and activity samples, and all sealed source texts.
Each source key is its first 16 SHA-256 digits. The audit variant is indexed by
the same key, with its own full digest on the corresponding observations.
Legacy controls retain trial IDs and metrics where intermediate code was lost.
"""

from __future__ import annotations

import json
import lzma
import math
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import geometric_mean as gm
from statistics import mean, median

DIRECTORY = Path(__file__).resolve().parents[1] / "autoopt/runs/paper-v13-multiseed"
WORKLOADS = ("open_gemm_silu", "open_spmv_csr", "open_sdpa")
SEEDS = (101, 202, 303)
ORDERS = ("ABBA", "BAAB")
NEW, OLD, OT = "stream_evolve", "cooperative_evolve", "opentuner"
METHODS = ("naive_ai", "kernel_only", OLD, OT, NEW)
SPLITS = ("replay", "transfer", "extra")
MATCHES = (
    ("replay", WORKLOADS[0], "baseline"),
    ("transfer", WORKLOADS[0], OT),
    ("transfer", WORKLOADS[1], OT),
)
AUTO = {NEW: (1, 2, 3, 4, 5, 6, 9, 10), OLD: (1, 2, 3, 5, 6)}
RAW_SHA256 = "df9384b22ec3959160bc9e7fe54ae2438a5f6cbd4b029abd4c9b53a331ae6c8f"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, label):
    """Permit only floating point roundoff from cross-platform reductions."""
    if isinstance(expected, dict):
        check(isinstance(actual, dict) and actual.keys() == expected.keys(), label)
        for k, v in expected.items():
            compare(actual[k], v, f"{label}/{k}")
    elif isinstance(expected, list):
        check(isinstance(actual, list) and len(actual) == len(expected), label)
        for i, v in enumerate(expected):
            compare(actual[i], v, f"{label}/{i}")
    elif type(expected) is float:
        check(
            type(actual) in (int, float)
            and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=2e-13),
            label,
        )
    else:
        check(type(actual) is type(expected) and actual == expected, label)


def digest(text):
    return sha256(text.encode()).hexdigest()


def key(d):
    return d["workload"], d["method"], d["seed"]


def selections(raw):
    entries = {key(row): row["cid"] for row in raw["selected"]}
    expected = {(w, m, s) for w in WORKLOADS for m in METHODS for s in SEEDS}
    expected.update((w, m, None) for w in WORKLOADS for m in ("baseline", "vendor"))
    check(
        set(entries) == expected and len(entries) == len(raw["selected"]),
        "Invalid cohort",
    )
    check(
        set(entries.values()) == set(raw["audited_sources"]),
        "Missing audited translation unit",
    )
    for cid, source in raw["sources"].items():
        check(digest(source)[:16] == cid, "Source identity changed")
    return entries


def origins(raw):
    """Attribute to the first valid winning slot. A later duplicate earns no credit."""
    roster = selections(raw)
    rows = []
    for session in raw["training"]:
        w, m, s = key(session)
        if m not in AUTO:
            continue
        cid = roster[w, m, s]
        trials = session["trials"]
        ok = [t for t in trials if t["ok"]]
        winner = next(t for t in ok if t["cid"] == cid)

        def kernel(t):
            return (
                raw["sources"][t["cid"]]
                .split("// === AXIS_KERNEL ===\n", 1)[1]
                .split("\n// === AXIS_HOST ===", 1)[0]
            )

        first = next(t for t in ok if kernel(t) == kernel(winner))
        rows.append(
            {
                "workload": w,
                "method": m,
                "seed": s,
                "cid": cid,
                "slot": winner["slot"],
                "automatic": winner["automatic"],
                "axis": winner["axis"],
                "first_kernel_slot": first["slot"],
                "first_kernel_automatic": first["automatic"],
                "duplicate_slots": [
                    t["slot"]
                    for t in trials
                    if t.get("cid") == cid and t.get("stage") == "duplicate"
                ],
            }
        )
    new = [r for r in rows if r["method"] == NEW]
    return {
        "rows": rows,
        "stream_automatic": sum(r["automatic"] for r in new),
        "stream_model": sum(not r["automatic"] for r in new),
        "stream_distinct": len({r["cid"] for r in new}),
    }


def accounting(raw):
    """Pair the serial ledger. Missing receipts do not count as successful answers."""
    ledger = raw["ledger"]
    frozen = datetime.fromisoformat(raw["frozen_utc"]).timestamp()
    check(
        datetime.fromisoformat(raw["confirmations"]["utc"]).timestamp() <= frozen,
        "Late registration",
    )
    pending = None
    missing = []
    errors = Counter()
    per_stage = {}
    model = {m: Counter() for m in METHODS if m != OT}
    for i, e in enumerate(ledger):
        stage, kind = e["stage"], e["event"]
        check(
            stage in ("search", "replay", "confirm")
            and (e["utc"] <= frozen if stage == "search" else e["utc"] >= frozen),
            "Selection after holdout",
        )
        check(i == 0 or e["utc"] >= ledger[i - 1]["utc"], "Non-monotonic ledger")
        if kind.startswith("model_"):
            check(
                stage == "search" and pending is None,
                "Model call inside lease or evaluation",
            )
            model[e["method"]][kind] += 1
            if kind == "model_call":
                if ledger[i + 1]["event"] not in ("model_answer", "model_error"):
                    missing.append(
                        {
                            "line": i + 1,
                            "method": e["method"],
                            "workload": e["workload"],
                            "seed": e["seed"],
                        }
                    )
            else:
                check(
                    kind in ("model_answer", "model_error")
                    and i > 0
                    and ledger[i - 1]["event"] == "model_call"
                    and key(ledger[i - 1]) == key(e),
                    "Unpaired model receipt",
                )
                if kind == "model_error":
                    errors[e["kind"]] += 1
        elif kind == "lease_request":
            check(pending is None, "Concurrent leases")
            pending = e
        else:
            check(
                pending is not None
                and key(pending) == key(e)
                and stage == pending["stage"],
                "Unpaired return",
            )
            if kind == "runtime_init_discard":
                continue
            check(
                kind == "lease_return" and 0 <= e["completed_arms"] <= pending["arms"],
                "Invalid lease outcome",
            )
            if e["error"] == "no_idle_gpu":
                check(
                    not e["ok"] and not e["completed_arms"] and e["device"] is None,
                    "Unexpected occupied GPU",
                )
            else:
                check("A100" in e["device"], "Unexpected device")
            if e["ok"]:
                check(
                    e["completed_arms"] == pending["arms"],
                    "Incomplete successful lease",
                )
            pending = None
            count = per_stage.setdefault(stage, Counter())
            count["leases"] += 1
            count["successes"] += int(e["ok"])
            count["no_idle_gpu"] += int(e["error"] == "no_idle_gpu")
    check(pending is None and len(missing) == 1, "Unresolved ledger")
    totals = Counter(e["event"] for e in ledger)
    check(
        totals
        == {
            "lease_request": 1268,
            "lease_return": 1268,
            "model_call": 228,
            "model_answer": 222,
            "model_error": 5,
            "runtime_init_discard": 12,
        },
        "Invalid event counts",
    )
    check(
        errors == {"ResponseFormatError": 4, "RuntimeError": 1},
        "Unexpected model errors",
    )
    return {
        "events": dict(totals),
        "model": {m: dict(c) for m, c in model.items()},
        "missing_receipts": missing,
        "errors": dict(errors),
        "stages": {k: dict(v) for k, v in per_stage.items()},
    }


def measurement(t):
    check(
        t["ok"] is True
        and math.isfinite(t["max_err"])
        and all(math.isfinite(t[k]) and t[k] > 0 for k in ("request_ms", "kernel_ms")),
        "Invalid oracle or timer",
    )


def ratios(records, order, field):
    check("".join(t["role"] for t in records) == order, "Incorrect arm sequence")
    a, b = ([r[field] for r in records if r["role"] == role] for role in "AB")
    return [x / y for x, y in zip(a, b, strict=True)], mean(a), mean(b)


def training(raw, roster):
    expected = {(w, m, s) for w in WORKLOADS for m in METHODS for s in SEEDS}
    for d in raw["training"]:
        w, m, s = key(d)
        check((w, m, s) in expected, "Duplicated or unknown session")
        expected.remove((w, m, s))
        base = roster[w, "baseline", None]
        field = "kernel_ms" if m == "kernel_only" else "request_ms"
        measurement(d["baseline"])
        baseline = d["baseline"][field]
        best, champion = baseline, base
        selected, floor = base, 1
        seen, tried = {base}, set()
        trials = d["trials"]
        check(
            [t["slot"] for t in trials] == list(range(1, 13)), "Invalid search budget"
        )
        check(
            len(d["checkpoints"]) == (1 if m == OT else 3), "Invalid checkpoint budget"
        )
        if m != OT:
            check(
                d["model"] == "codex_luna"
                and tuple(t["slot"] for t in trials if t["automatic"])
                == AUTO.get(m, ()),
                "Wrong slot mix",
            )
        for t in trials:
            slot, cid = t["slot"], t.get("cid")
            if m != OT:
                check(
                    t.get("parent", t.get("parent_cid")) == champion,
                    "L1 parent changed",
                )
            if m in AUTO or m == OT:
                check(
                    (cid is None and t.get("stage") == "invalid_edit")
                    or cid in raw["sources"],
                    "Missing candidate",
                )
            if m in AUTO:
                check(
                    (cid in seen) == (t.get("stage") == "duplicate"),
                    "Duplicate accounting",
                )
                if cid is not None:
                    seen.add(cid)
            if t["ok"]:
                measurement(t["metrics"])
                promote = t["metrics"][field] < best
                if m != OT:
                    check(
                        t.get("promoted", t.get("promoted_champion", False)) == promote,
                        "Incorrect L1 promotion",
                    )
                if promote:
                    best, champion = t["metrics"][field], cid
            else:
                check(
                    t.get("stage") and "metrics" not in t, "Unexplained failed proposal"
                )
            if slot % 4 or (m == OT and slot < 12):
                continue
            cp = d["checkpoints"][0 if m == OT else slot // 4 - 1]
            arms = cp["records"]
            for arm in arms:
                measurement(arm)
            values = (
                [round(x, 4) for x in ratios(arms, "ABBA", field)[0]] if arms else []
            )
            check(values == cp["ratios"], "Changed L2 pair")
            passed = len(values) == 2 and min(values) >= 1.015
            if m in AUTO:
                eligible = [
                    x
                    for x in trials[:slot]
                    if x["ok"]
                    and x["cid"] not in tried
                    and x["metrics"][field] < baseline
                ]
                candidate = (
                    min(eligible, key=lambda x: x["metrics"][field])["cid"]
                    if eligible
                    else None
                )
                check(
                    cp["generation"] == slot // 4
                    and cp["tested"] == candidate
                    and bool(arms) == bool(candidate)
                    and cp["passed"] == passed,
                    "Wrong L2 challenger or gate",
                )
                tried.add(candidate)
                if passed and min(values) > floor:
                    selected, floor = candidate, min(values)
                check(cp["selected"] == selected, "Invalid L2 survivor")
            else:
                selected = champion if passed else base
                check(
                    cp["slots"] == slot
                    and cp["l2_passed"] == passed
                    and cp["cid"] == selected
                    and bool(arms) == (champion != base),
                    "Invalid control gate",
                )
        check(roster[w, m, s] == selected, "Selected code differs from B12")
    check(not expected, "Incomplete search matrix")


def fresh_errors(arms, order, activity=False):
    check("".join(arm["role"] for arm in arms) == order, "Invalid audit order")
    errors = []
    for arm in arms:
        samples = arm["samples"]
        check(len(samples) == 7, "Incomplete audit")
        for sample in samples:
            check(
                sample["fresh_inputs_ok"] is True
                and math.isfinite(sample["max_err"])
                and sample["wall_ms"] > 0
                and sample["reported_kernel_ms"] > 0,
                "Failed oracle",
            )
            errors.append(sample["max_err"])
            if activity:
                check(
                    sample["kernel_count"] > 0 and sample["activity_ms"] > 0,
                    "Missing activity",
                )
        if activity:
            check(
                arm["kernel_ms"] == median(x["activity_ms"] for x in samples),
                "Wrong activity median",
            )
    return max(errors)


def phase(raw, data, shape, a, b, kind):
    audit = kind != "request"
    sources = raw["audited_sources"] if audit else raw["sources"]
    hashes = {"A": digest(sources[a]), "B": digest(sources[b])}
    args = [*map(str, shape[:3]), "7", str(shape[3])]
    if kind == "activity":
        args.append("fixed-input")
    mode = {
        "request": "frozen_driver",
        "fresh": "post_warmup_mutation",
        "activity": "fixed_input",
    }
    check(
        data["ok"] is True
        and data["argv"] == args
        and data["input_mode"] == mode[kind]
        and data["order"] == ("AB" if kind == "fresh" else "".join(ORDERS))
        and data["compiled_source_sha256"] == hashes
        and data["reps_per_arm"] == 7,
        "Wrong executable, arguments or input mode",
    )
    if kind == "fresh":
        return fresh_errors(data["records"], "AB")
    check(
        data["kernel_timer"]
        == ("cupti_active_interval_union" if audit else "cuda_events"),
        "Invalid timer",
    )
    for order in ORDERS:
        arms = data[order]
        if audit:
            fresh_errors(arms, order, True)
        else:
            for arm in arms:
                measurement(arm)
            check("".join(t["role"] for t in arms) == order, "Wrong request order")


def replays(raw, roster):
    rows, invalid, used = [], [], set()
    for sp in SPLITS:
        for w in WORKLOADS:
            shape = raw["shapes"][sp][w]
            a = roster[w, "baseline", None]
            for m in (*methods(sp), "vendor"):
                for s in [None] if m == "vendor" else SEEDS:
                    label = f"{sp}/{w}/{m}" + (f"_s{s}" if s else "")
                    cell = raw["cells"][label]
                    used.add(label)
                    b = roster[w, m, s]
                    check(
                        cell["shape_and_input"] == shape
                        and cell["same_source"] == (a == b)
                        and cell["baseline_sha256"] == digest(raw["sources"][a])
                        and cell["candidate_sha256"] == digest(raw["sources"][b]),
                        "Invalid replay identity",
                    )
                    phase(raw, cell["request"], shape, a, b, "request")
                    if m == "vendor" and w == WORKLOADS[1]:
                        fail = cell["failure"]
                        detail = fail["detail"]
                        check(
                            cell["status"] == "invalid"
                            and "fresh" not in cell
                            and "activity" not in cell
                            and fail["phase"] == "fresh"
                            and fail["status"] == "executable_or_oracle_failed"
                            and detail["ok"] is False
                            and detail["returncode"] == 5
                            and detail["stderr"].startswith("MISMATCH row="),
                            "Missing vendor failure evidence",
                        )
                        fresh_errors(
                            [{"role": "A", "samples": fail["completed_A"]}], "A"
                        )
                        invalid.append(
                            {
                                "cell": label,
                                "failure": {
                                    k: fail[k] for k in ("detail", "phase", "status")
                                },
                            }
                        )
                        continue
                    check(
                        cell["status"] == "complete"
                        and "failure" not in cell
                        and ("activity" in cell) == (m in AUTO),
                        "Unexpected phase coverage",
                    )
                    error = phase(raw, cell["fresh"], shape, a, b, "fresh")
                    if m in AUTO:
                        phase(raw, cell["activity"], shape, a, b, "activity")
                    for order in ORDERS:
                        arms = cell["request"][order]
                        values, base_ms, cand_ms = ratios(arms, order, "request_ms")
                        speedup = cupti_ms = None
                        if m in AUTO:
                            samples, _, cupti_ms = ratios(
                                cell["activity"][order], order, "kernel_ms"
                            )
                            speedup = mean(samples)
                        rows.append(
                            {
                                "split": sp,
                                "workload": w,
                                "method": m,
                                "seed": s,
                                "order": order,
                                "cid": b,
                                "same_source": a == b,
                                "base_ms": base_ms,
                                "cand_ms": cand_ms,
                                "speedup": mean(values),
                                "cupti_ms": cupti_ms,
                                "cupti_speedup": speedup,
                                "fresh_max_err": error,
                                **{
                                    k: mean(t[k] for t in arms if t["role"] == "B")
                                    for k in (
                                        "h2d_ms",
                                        "kernel_ms",
                                        "d2h_ms",
                                        "prep_ms",
                                    )
                                },
                            }
                        )
    check(
        set(raw["cells"]) == used and len(used) == 117 and len(rows) == 228,
        "Replay coverage",
    )
    return rows, invalid


def methods(sp):
    return (OT, NEW) if sp == "extra" else METHODS


def summarize(rows):
    output = {}
    for sp in SPLITS:
        output[sp] = {}
        for m in (*methods(sp), "vendor"):
            output[sp][m] = {}
            for order in ORDERS:
                tasks = {}
                for w in WORKLOADS:
                    data = [
                        r
                        for r in rows
                        if (r["split"], r["workload"], r["method"], r["order"])
                        == (sp, w, m, order)
                    ]
                    if not data:
                        tasks[w] = None
                        continue
                    check(
                        [r["seed"] for r in data]
                        == ([None] if m == "vendor" else list(SEEDS)),
                        "Incomplete seeds",
                    )
                    tasks[w] = {
                        "n": len(data),
                        "ms": gm(r["cand_ms"] for r in data),
                        "speedup": gm(r["speedup"] for r in data),
                        "same_source": sum(r["same_source"] for r in data),
                        "cupti": gm(r["cupti_speedup"] for r in data)
                        if m in AUTO
                        else None,
                    }
                overall = (
                    gm(t["speedup"] for t in tasks.values())
                    if all(tasks.values())
                    else None
                )
                output[sp][m][order] = {"tasks": tasks, "gm": overall}
    return output


def paired(raw, roster):
    rows, contrasts = [], []
    reg = raw["confirmations"]
    check(
        reg["controls"] == list(map(list, MATCHES))
        and reg["blocks"] == 3
        and reg["target"] == NEW
        and reg["seeds"] == list(SEEDS)
        and len(raw["paired"]) == 27,
        "Direct comparison coverage",
    )
    for sp, w, ref in MATCHES:
        group = []
        for seed in SEEDS:
            a = roster[w, ref, None if ref == "baseline" else seed]
            b = roster[w, NEW, seed]
            for block in range(1, 4):
                name = f"{sp}/{w}/{ref}_s{seed}_block{block}"
                data = raw["paired"][name]
                phase(raw, data, raw["shapes"][sp][w], a, b, "request")
                for order in ORDERS:
                    values, am, bm = ratios(data[order], order, "request_ms")
                    group.append(
                        {
                            "split": sp,
                            "workload": w,
                            "reference": ref,
                            "seed": seed,
                            "block": block,
                            "order": order,
                            "ratio": mean(values),
                            "a_ms": am,
                            "b_ms": bm,
                        }
                    )
        rows.extend(group)
        contrasts.append(
            {
                "split": sp,
                "workload": w,
                "reference": ref,
                "n": len(group),
                "wins": sum(r["ratio"] > 1 for r in group),
                "both": gm(r["ratio"] for r in group),
                "by_seed": {
                    str(s): gm(r["ratio"] for r in group if r["seed"] == s)
                    for s in SEEDS
                },
                **{o: gm(r["ratio"] for r in group if r["order"] == o) for o in ORDERS},
            }
        )
    return rows, contrasts


def ordered(rows):
    return sorted(
        rows,
        key=lambda r: (
            r["split"],
            r["workload"],
            r.get("method", r.get("reference")),
            r["seed"],
            r.get("block", 0),
            r["order"],
        ),
    )


def validate(summary, raw):
    roster = selections(raw)
    training(raw, roster)
    check(
        raw["shapes"] == {**raw["policy"]["shapes"], "extra": raw["policy"]["extra"]},
        "Shape drift",
    )
    rows, invalid = replays(raw, roster)
    direct, contrasts = paired(raw, roster)
    counts = accounting(raw)
    expected = {
        "plan": raw["plan"],
        "shapes": raw["shapes"],
        "policy": raw["policy"],
        "coverage": len(rows) // 2,
        "rows": ordered(rows),
        "invalid": invalid,
        "splits": summarize(rows),
        "confirmations": {"rows": ordered(direct), "contrasts": contrasts},
        "events": counts["events"],
        "accounting": counts,
        "origins": origins(raw),
    }
    actual = {
        **summary,
        "rows": ordered(summary["rows"]),
        "confirmations": {
            **summary["confirmations"],
            "rows": ordered(summary["confirmations"]["rows"]),
        },
    }
    compare(actual, expected, "v13_summary")
    return {
        "searches": len(raw["training"]),
        "slots": sum(len(t["trials"]) for t in raw["training"]),
        "selected_sources": len(raw["audited_sources"]),
        "sources": len(raw["sources"]),
        "cells": len(raw["cells"]),
        "valid_cells": len(rows) // 2,
        "invalid_cells": len(invalid),
        "direct_cells": len(direct) // 2,
        "ledger_events": len(raw["ledger"]),
    }


def verify_multiseed():
    summary = json.loads((DIRECTORY / "v13_summary.json").read_bytes())
    payload = lzma.decompress((DIRECTORY / "v13_sessions.json.xz").read_bytes())
    info = validate(summary, json.loads(payload))
    check(
        sha256(payload).hexdigest() == RAW_SHA256,
        "Multiseed archive differs from the frozen export",
    )
    return info


if __name__ == "__main__":
    print(json.dumps(verify_multiseed(), indent=2))
