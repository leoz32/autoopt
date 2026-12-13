"""Recompute the matched-slot comparison and the separate CSR intervention offline."""

import itertools
import json
import lzma
import re
import runpy
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import geometric_mean, mean

TOOLS = Path(__file__).resolve().parent
V13 = runpy.run_path(str(TOOLS / "verify_multiseed.py"))
verify_search = runpy.run_path(str(TOOLS / "verify_template.py"))["verify_search"]
ROOT = V13["DIRECTORY"].parent / "paper-v14-ablation"
SPLITS, WORKLOADS, SEEDS, ORDERS = (
    V13[k] for k in ("SPLITS", "WORKLOADS", "SEEDS", "ORDERS")
)
SPARSE = "open_spmv_csr"
digest, check = V13["digest"], V13["check"]
RAW_SHA256 = "6f405d60de39d9a8f15e79afea71d54acf14493eac2d3749de520e952c807b85"


def prior():
    archive = lzma.decompress((V13["DIRECTORY"] / "v13_sessions.json.xz").read_bytes())
    check(sha256(archive).hexdigest() == V13["RAW_SHA256"], "Prior archive changed")
    old = json.loads(archive)
    return old, V13["selections"](old)


def identity(obs, a, b):
    check(
        obs["parents"] == {"A": a, "B": b}
        and "A100" in obs["gpu"]
        and obs["start"] < obs["end"],
        "Inconsistent block identity",
    )


def measure(raw, obs, shape, a, b):
    identity(obs, a, b)
    V13["phase"](raw, obs, shape, a, b, "request")
    out = {}
    for order in ORDERS:
        ratios, ta, tb = V13["ratios"](obs[order], order, "request_ms")
        out[order.lower()] = mean(ratios)
        out[order.lower() + "_ms"] = [ta, tb]
    return out


def check_sparse(raw, old, roster):
    cfg = raw["csr_protocol"]
    a, b, c = (cfg[k] for k in ("source_a", "original", "corrected"))
    check(cfg["reps"] == 7 and cfg["cohort"] == old["plan"], "Wrong CSR cohort")
    for method, key in (("baseline", a), ("vendor", b)):
        cid = roster[SPARSE, method, None]
        check(
            raw["sources"][key] == old["sources"][cid]
            and raw["audited_sources"][key] == old["audited_sources"][cid],
            "Changed original CSR",
        )
    check(
        set(raw["csr"]) == set(SPLITS) and set(raw["values_only_sources"]) == {a, b},
        "Unexpected sparse experiment",
    )
    source = raw["sources"][b]
    create = source[
        source.index("        check_sparse(cusparseCreateCsr(&a,") : source.index(
            "        check_sparse(cusparseCreateDnVec(&x,"
        )
    ]
    marker = "    static SparseState state(p);"

    def refresh(src):
        src = src.replace(
            "    ~SparseState() {",
            "    void refresh(const SpmvProblem& p) {\n        check_sparse(cusparseDestroySpMat(a));\n"
            + create
            + "    }\n    ~SparseState() {",
        )
        return src.replace(marker, marker + "\n    state.refresh(p);")

    for field in ("sources", "audited_sources"):
        check(
            raw[field][c] == refresh(raw[field][b]),
            "Unexpected change to the CSR intervention",
        )
    for key in (a, b):
        full = raw["audited_sources"][key]
        i = full.index("\n    // Reverse row degrees")
        j = full.index("    for (int j=0; j<nnz; ++j)", i)
        ctrl = (full[:i] + full[j:]).replace(
            "        col_idx[j] = (col_idx[j] + 31) % K;\n", ""
        )
        check(
            ctrl == raw["values_only_sources"][key] and cfg["values_only"] in ctrl,
            "Incorrect values-only intervention",
        )
    out = {}
    ctrl_raw = {"audited_sources": raw["values_only_sources"]}
    for split in SPLITS:
        records = raw["csr"][split]
        shape = cfg["shapes"][split]
        check(old["shapes"][split][SPARSE] == shape, "Changed CSR input")
        failure = records["original"]
        identity(failure, a, b)
        expected = old["cells"][f"{split}/{SPARSE}/vendor"]["failure"]["detail"]
        check(
            failure["ok"] is False
            and failure["status"] == "executable_or_oracle_failed"
            and failure["order"] == "AB"
            and failure["argv"] == [*map(str, shape[:3]), "7", str(shape[3])]
            and failure["compiled_source_sha256"]
            == {
                "A": digest(raw["audited_sources"][a]),
                "B": digest(raw["audited_sources"][b]),
            }
            and failure["detail"] == expected
            and expected["returncode"] == 5,
            "Changed failure",
        )
        V13["fresh_errors"](failure["records"], "A")
        row = int(re.search(r"MISMATCH row=(\d+)", expected["stderr"])[1])
        for mode, archive, src in (("values_only", ctrl_raw, b), ("refresh", raw, c)):
            obs = records[mode]
            identity(obs, a, src)
            V13["phase"](archive, obs, shape, a, src, "fresh")
        check(
            cfg["registered"]
            < failure["start"]
            < failure["end"]
            <= records["values_only"]["start"]
            < records["values_only"]["end"]
            <= records["refresh"]["start"]
            < records["refresh"]["end"]
            <= records["request"]["start"],
            "CSR order",
        )
        out[split] = {"row": row, **measure(raw, records["request"], shape, a, c)}
    return out


def train_and_match(raw, old, roster):
    protocol = raw["protocol"]
    key = digest(json.dumps(protocol, sort_keys=True, indent=2) + "\n")
    seal = raw["roster"]
    check(
        key == raw["dispatch"]["protocol"] == seal["protocol"]
        and protocol["model"] is None
        and protocol["method"] == "template_only"
        and protocol["old_roster"] == old["plan"]
        and protocol["shapes"] == old["shapes"]
        and protocol["registered_utc"]
        < raw["dispatch"]["registered_utc"]
        < seal["frozen_utc"],
        "Study protocol drift",
    )
    expected = {(w, s) for w in WORKLOADS for s in SEEDS}
    files = {f"template_only/s{s}/open_cuda/seals/{w}.json" for w, s in expected}
    check(set(seal["files"]) == files, "Unexpected roster")
    pairs = {}
    for doc in raw["training"]:
        w, s = doc["workload"], doc["seed"]
        check(
            (w, s) in expected and doc["protocol_id"] == key,
            "Unexpected or duplicate training record",
        )
        expected.remove((w, s))
        a = verify_search(doc, raw["sources"])
        cid = roster[w, "stream_evolve", s]
        b = digest(old["sources"][cid])
        check(
            raw["sources"][b] == old["sources"][cid]
            and raw["audited_sources"][b] == old["audited_sources"][cid],
            "V13 source identity",
        )
        pairs[w, s] = a, b
    check(not expected, "Incomplete training matrix")
    return pairs


def accounting(raw):
    pending = None
    totals = Counter()
    stages = Counter()
    success = Counter()
    failures = Counter()
    previous = 0
    timestamp = lambda iso: datetime.fromisoformat(iso).timestamp()
    for event in raw["ledger"]:
        t = event["utc"]
        check(t >= previous, "Nonmonotone ledger")
        previous = t
        kind, stage = event["event"], event["stage"]
        totals[kind] += 1
        if stage == "search":
            check(
                timestamp(raw["protocol"]["registered_utc"])
                <= t
                <= timestamp(raw["roster"]["frozen_utc"]),
                "Late training",
            )
        elif stage == "direct":
            check(t >= timestamp(raw["roster"]["frozen_utc"]), "Unsealed timing")
        else:
            check(
                stage == "csr" and t >= timestamp(raw["csr_protocol"]["registered"]),
                "Unexpected experiment",
            )
        if kind == "lease_request":
            check(pending is None, "Overlapping requests")
            pending = event
            stages[stage] += 1
        else:
            check(
                pending is not None
                and all(
                    event[k] == pending[k]
                    for k in ("stage", "method", "workload", "seed")
                ),
                "Unmatched receipt",
            )
            if kind == "runtime_init_discard":
                continue
            check(
                kind == "lease_return"
                and 0 <= event["completed_arms"] <= pending["arms"],
                "Invalid return or model event",
            )
            if event["ok"]:
                check(
                    event["completed_arms"] == pending["arms"]
                    and "A100" in event["device"],
                    "Partial or wrong-device measurement",
                )
                success[stage, pending["arms"]] += 1
            else:
                failures[stage] += 1
            pending = None
    check(
        pending is None
        and success["direct", 2] == 27
        and success["direct", 8] == 45
        and success["csr", 2] == 6
        and success["csr", 8] == 3
        and failures["csr"] >= 3,
        "Incomplete execution ledger",
    )
    return {
        "events": dict(totals),
        "leases": dict(stages),
        "failed_leases": dict(failures),
        "model_calls": 0,
    }


def aggregate(rows):
    if not rows:
        return None
    orders = [r[order.lower()] for r in rows for order in ORDERS]
    return {
        "abba": geometric_mean(r["abba"] for r in rows),
        "baab": geometric_mean(r["baab"] for r in rows),
        "both": geometric_mean(orders),
        "wins": sum(x > 1 for x in orders),
        "n": len(orders),
    }


def summarize(raw):
    old, roster = prior()
    for key, src in raw["sources"].items():
        check(key == digest(src), "Source digest mismatch")
    pairs = train_and_match(raw, old, roster)
    csr = check_sparse(raw, old, roster)
    results = {}
    by_seed = []
    seen = set()
    blocks = []
    for split in SPLITS:
        rows = []
        for (w, s), (a, b) in pairs.items():
            name = f"{split}/{w}/s{s}"
            shape = old["shapes"][split][w]
            seen.add(name)
            cell = raw["direct"][name]
            fresh = cell["fresh"]
            identity(fresh, a, b)
            V13["phase"](raw, fresh, shape, a, b, "fresh")
            check(
                fresh["start"] > raw["roster"]["frozen_utc"]
                and len(cell["blocks"]) == (3 if split == "replay" else 1),
                "Incomplete timing cell",
            )
            blocks.append((fresh["start"], fresh["end"]))
            previous = fresh["end"]
            cell_rows = []
            for obs in cell["blocks"]:
                check(obs["start"] >= previous, "Reordered measurements")
                blocks.append((obs["start"], obs["end"]))
                previous = obs["end"]
                cell_rows.append(
                    {
                        "workload": w,
                        "seed": s,
                        "same": a == b,
                        **measure(raw, obs, shape, a, b),
                    }
                )
            rows.extend(cell_rows)
            by_seed.append(
                {
                    "split": split,
                    "workload": w,
                    "seed": s,
                    "template": a[:16],
                    "v13": b[:16],
                    "same": a == b,
                    **aggregate(cell_rows),
                }
            )
        results[split] = {
            "overall": aggregate(rows),
            "changed": aggregate([r for r in rows if not r["same"]]),
            "identical": aggregate([r for r in rows if r["same"]]),
            **{
                w: aggregate([r for r in rows if r["workload"] == w]) for w in WORKLOADS
            },
        }
    blocks.sort()
    check(
        set(raw["direct"]) == seen
        and all(a[1] <= b[0] for a, b in itertools.pairwise(blocks)),
        "Unknown or overlapping cell",
    )
    return {
        "splits": results,
        "by_seed": by_seed,
        "same_source": sum(a == b for a, b in pairs.values()),
        "csr": csr,
        "accounting": accounting(raw),
        "protocol": raw["protocol"],
        "dispatch": raw["dispatch"],
        "evaluation_blocks": len(blocks) - len(seen),
        "fresh_checks": len(seen),
    }


def verify_ablation():
    payload = lzma.decompress((ROOT / "v14_sessions.json.xz").read_bytes())
    summary = json.loads((ROOT / "v14_summary.json").read_bytes())
    expected = summarize(json.loads(payload))
    expected["raw_sha256"] = sha256(payload).hexdigest()
    V13["compare"](summary, expected, "ablation")
    check(
        expected["raw_sha256"] == RAW_SHA256, "Archive differs from the frozen export"
    )
    return {
        "searches": 9,
        "slots": 108,
        "model_calls": 0,
        "matched_cells": expected["fresh_checks"],
        "timing_blocks": expected["evaluation_blocks"],
        "same_source": expected["same_source"],
        "csr_failures_reproduced": len(expected["csr"]),
        "csr_corrected": len(expected["csr"]),
    }


if __name__ == "__main__":
    print(json.dumps(verify_ablation(), indent=2))
