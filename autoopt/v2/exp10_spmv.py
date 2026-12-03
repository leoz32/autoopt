"""One-request CSR admission and a post-seal matched row-order control."""

import hashlib
import json
from pathlib import Path
from statistics import mean

from . import remote_cluster as cluster
from .adapters import cuda_suite as suite
from .schemas import RUNS, digest, save

TASK = "cuda_spmv_csr"
OUT = RUNS / "paper-exp10-platforms" / "cluster" / "spmv"
RESULTS = OUT.parent.parent / "cuda"
POOL = {
    f"k{k}-" + ("sorted" if sort else "direct"): suite.legal(
        TASK, {"kernel": k, "sort": sort}
    )
    for k in (1, 2, 3)
    for sort in (False, True)
}
POLICIES = ("pure", "halving", "cost")
PROTOCOL = {
    "task": TASK,
    "pool": POOL,
    "reference": suite.baseline(TASK),
    "inputs": {level: suite.workload(TASK, level) for level in suite.LEVELS},
    "budget": "Each policy sees six L0 oracle checks and L1 ABBA blocks, three L2 ABBA blocks and one sealed L3 decision. Identical requests share physical receipts.",
    "pure": "Rank by mean of adjacent kernel event ratios in each round.",
    "halving": "Retain the faster half by mean of adjacent inclusive request ratios; select the largest L2 ratio.",
    "cost": "Rank nonnegative fractional request saving divided by the preceding four-process evaluation time. Full adoption, no rejection term. Packing and restoration are inside the request.",
    "deployment": "Seal the highest ranked L2 nominee. Keep the reference if either L2 request ratio is below 1.02. Record both nomination and fallback.",
    "diagnostics": "After all seals, time every distinct nominee, including rejected ones. Also run a prespecified matched L3 ABBA for the warp-per-row kernel, changing only sorting and inverse ordering.",
    "oracle": "Every output versus independent FP64 CSR, including original row order. Sorting, CSR reconstruction and inverse permutation recur on every request.",
}


def fields(block):
    if (
        not block["correct"]
        or len(block["records"]) != 4
        or not all(r["correct"] for r in block["records"])
    ):
        raise ValueError("incomplete or invalid CSR comparison")
    if block["kernel_speedup"] is None:
        raise ValueError("insufficient event resolution")
    cost = sum(r["host_wall_s"] for r in block["records"])
    if cost <= 0 or block["speedup"] <= 0:
        raise ValueError("invalid measured budget or speedup")
    return {
        "pure": block["kernel_speedup"],
        "halving": block["speedup"],
        "cost": max(0, 1 - 1 / block["speedup"]) / cost,
        "four_process_seconds": cost,
    }


def rank(rows, policy):
    return sorted(rows, key=lambda ident: (-fields(rows[ident])[policy], ident))


def mechanism(block):
    a, b, c, d = block["records"]

    def paired(first, second):
        return {
            key: mean((first[key], second[key]))
            for key in (
                "request_ms",
                "kernel_event_ms",
                "transfer_event_ms",
                "prep_ms",
                "restore_ms",
            )
        }

    return {
        "direct": paired(a, d),
        "sorted": paired(b, c),
        "kernel_ratios": block["kernel_paired_speedups"],
        "request_ratios": block["paired_speedups"],
        "both_pairs_reverse": min(block["kernel_paired_speedups"]) > 1
        and max(block["paired_speedups"]) < 1,
    }


def _experiment(d, checkpoint):
    l0 = {
        ident: checkpoint(
            "L0-" + ident, lambda: d.measure(TASK, spec, "L0", "csr-L0-" + ident)
        )
        for ident, spec in POOL.items()
    }
    if not all(r["correct"] for r in l0.values()):
        raise ValueError("CSR oracle failed")

    def compare(ident, level):
        return checkpoint(
            level + "-" + ident,
            lambda: d.abba(
                TASK,
                POOL.get(ident, PROTOCOL["reference"]),
                level,
                "csr-" + level + "-" + ident,
            ),
        )

    first = {ident: compare(ident, "L1") for ident in POOL}
    promote = {p: rank(first, p)[:3] for p in POLICIES}
    checkpoint("promotion", lambda: promote, freeze=True)
    second = {
        ident: compare(ident, "L2") for ident in sorted(set().union(*promote.values()))
    }
    seals = {}
    for p, ids in promote.items():
        nominee = rank({i: second[i] for i in ids}, p)[0]
        chosen = (
            nominee if min(second[nominee]["paired_speedups"]) >= 1.02 else "baseline"
        )
        seals[p] = {
            "promoted": ids,
            "nominee": nominee,
            "selected": chosen,
            "l2_scores": {i: fields(second[i])[p] for i in ids},
            "selection_visible_input_sha256": digest(
                [first, {i: second[i] for i in ids}]
            ),
        }
    checkpoint("seals", lambda: seals, freeze=True)
    choices = sorted({r[k] for r in seals.values() for k in ("nominee", "selected")})
    holdout = {ident: compare(ident, "L3") for ident in choices}
    for arm in seals.values():
        block = holdout[arm["selected"]]
        arm["delivered_speedup"] = (
            1.0 if arm["selected"] == "baseline" else block["speedup"]
        )
        arm["nominee_l3_request_ratios"] = holdout[arm["nominee"]]["paired_speedups"]
        arm["nominee_l3_kernel_ratios"] = holdout[arm["nominee"]][
            "kernel_paired_speedups"
        ]
    fixed = checkpoint(
        "matched-order-L3",
        lambda: d.compare(
            TASK, POOL["k1-direct"], POOL["k1-sorted"], "L3", "csr-matched-order"
        ),
    )
    return {
        "protocol": PROTOCOL,
        "L0": l0,
        "L1": first,
        "L2": second,
        "L3": holdout,
        "policies": seals,
        "matched_order": fixed,
        "matched_order_summary": mechanism(fixed),
        "coverage": {
            "l2_unique": len(second),
            "l3_unique_including_reference_if_retained": len(holdout),
            "pool": len(POOL),
            "unpromoted_l2_unobserved": len(POOL) - len(second),
        },
    }


def run(d):
    platform = cluster.label(d.link.platform)
    root = OUT / platform / ("gpu-" + str(d.link.card["index"]))

    def checkpoint(name, produce, freeze=False):
        path = root / (name + ".json")
        if path.exists():
            data = json.loads(path.read_text())
            if freeze and data != produce():
                raise ValueError("CSR decision or protocol changed")
            return data
        data = produce()
        save(path, data)
        return data

    checkpoint(
        "protocol",
        lambda: dict(
            PROTOCOL,
            device=d.link.card["uuid"],
            source_sha256={
                i: hashlib.sha256(suite.source(TASK, s)).hexdigest()
                for i, s in POOL.items()
            },
        ),
        freeze=True,
    )
    result = _experiment(d, checkpoint)
    return dict(
        platform=platform,
        measured=True,
        device_uuid=d.link.card["uuid"],
        admission=d.link.card,
        **result,
    )


def verify(record):
    """Recompute CSR metrics and decisions from the pinned, per-arm sample records."""
    from statistics import median

    node = record["platform"]
    uid = record["device_uuid"]
    if not record["measured"] or record["protocol"] != PROTOCOL:
        raise ValueError("missing CSR device evidence or protocol drift")
    memory_limit = record["admission"].get(
        "max_idle_mib", 500 if node == cluster.label("h20") else 300
    )

    def admitted(card):
        if not (
            card["uuid"] == uid
            and card["state"] == "idle"
            and card["compute_processes"] == 0
            and card["graphics_processes"] >= 0
            and card["sm_utilization"] == 0
            and card.get("max_idle_mib", memory_limit) == memory_limit
            and 0 <= card["used_mib"] < memory_limit
            and not any(k.startswith("_") for k in card)
        ):
            raise ValueError("invalid CSR device admission")

    admitted(record["admission"])

    def arm(row, spec, level):
        shape = suite.workload(TASK, level)
        samples = row["samples"]
        if not (
            row["platform"] == node
            and row["task"] == TASK
            and row["spec"] == spec
            and row["level"] == level
            and row["correct"]
            and not row["host_only"]
            and row["workload"] == shape
            and len(samples) == shape["reps"]
            and all(
                sample["elements_checked"] == shape["expected_elements"]
                for sample in samples
            )
            and row["build"]["source_sha256"]
            == hashlib.sha256(suite.source(TASK, spec)).hexdigest()
            and row["metric"] == row["request_ms"] > 0
        ):
            raise ValueError("invalid CSR arm")
        for key in (
            "request_ms",
            "kernel_event_ms",
            "transfer_event_ms",
            "prep_ms",
            "restore_ms",
        ):
            if row[key] != median(s[key] for s in samples):
                raise ValueError("CSR sample summary drift")
        admitted(row["admission_before"])
        admitted(row["admission_after"])

    def block(data, a, b, level):
        rows = data["records"]
        if len(rows) != 4 or data["order"] != "ABBA" or not data["correct"]:
            raise ValueError("incomplete CSR block")
        for row, spec in zip(rows, (a, b, b, a)):
            arm(row, spec, level)
        for timer, prefix in (("request_ms", ""), ("kernel_event_ms", "kernel_")):
            ratios = [rows[i][timer] / rows[j][timer] for i, j in ((0, 1), (3, 2))]
            if data[prefix + "paired_speedups"] != ratios or data[
                prefix + "speedup"
            ] != mean(ratios):
                raise ValueError("CSR paired ratio drift")

    for ident, spec in POOL.items():
        arm(record["L0"][ident], spec, "L0")
    for level in ("L1", "L2", "L3"):
        for ident, data in record[level].items():
            block(
                data,
                PROTOCOL["reference"],
                PROTOCOL["reference"] if ident == "baseline" else POOL[ident],
                level,
            )
    block(record["matched_order"], POOL["k1-direct"], POOL["k1-sorted"], "L3")

    def replay(name, produce, freeze=False):
        if freeze:
            return produce()
        if name == "matched-order-L3":
            return record["matched_order"]
        level, ident = name.split("-", 1)
        return record[level][ident]

    expected = _experiment(None, replay)
    if any(record[k] != value for k, value in expected.items()):
        raise ValueError("CSR selection or holdout drift")
    return {
        "device_uuid": uid,
        "physical_visibility": record["admission"]["physical_visibility"],
        "abba_blocks": 1 + sum(len(record[level]) for level in ("L1", "L2", "L3")),
        "l1_ranks": {p: rank(record["L1"], p) for p in POLICIES},
        "matched_order_summary": record["matched_order_summary"],
    }


def measure_platform(platform, gpu=None):
    """Collect one pinned CSR comparison per available target without model calls."""
    node = cluster.label(platform)
    path = RESULTS / ("spmv-" + node + ".json")
    with cluster.Channel(platform) as link:
        state = link.call("status", timeout=75)
        if path.exists():
            record = json.loads(path.read_text())
            verify(record)
            if not any(
                c["uuid"] == record["device_uuid"]
                and c.get("selected", True)
                and (gpu is None or c["index"] == gpu)
                for c in state["gpus"]
            ):
                raise ValueError(
                    "saved comparison belongs to a different device; choose another output directory"
                )
            return "complete"
        runner = suite.Runner(link)
        for card in cluster.selected_cards(state, gpu):
            runner.arch = card["arch"]
            for spec in [PROTOCOL["reference"], *POOL.values()]:
                runner.build(TASK, spec)
            try:
                admitted = link.call(
                    "acquire", gpu=card["index"], session="csr-" + node
                )
            except cluster.Unavailable:
                continue
            try:
                if admitted["uuid"] != card["uuid"] or admitted["arch"] != card["arch"]:
                    raise cluster.Unavailable("device changed before admission")
                result = run(runner)
            finally:
                link.call("release")
            verify(result)
            save(path, result)
            return "measured"
    return "no eligible device with a compatible compiler"


def self_check():
    # Only ordering, fallback, accounting, and sealing are exercised here.
    # No fixture values or device metrics are written to experiment evidence.
    calls = []
    frozen = {}

    class Fixture:
        def measure(self, task, spec, level, ticket):
            return {"correct": True}

        def compare(self, task, a, b, level, ticket):
            calls.append(level)
            if level == "L3" and "seals" not in frozen:
                raise ValueError("holdout before seal")
            faster = 1 + b["kernel"] * 0.04
            pure = 2 + faster if b["sort"] else faster
            wall = 0.7 if b["sort"] else faster
            cost = 1 + 2 * b["kernel"] ** 2
            row = dict(
                correct=True,
                host_wall_s=cost,
                request_ms=1,
                kernel_event_ms=0.2,
                transfer_event_ms=0.1,
                prep_ms=0.1,
                restore_ms=0,
            )
            return dict(
                correct=True,
                records=[row] * 4,
                kernel_speedup=pure,
                speedup=wall,
                kernel_paired_speedups=[pure, pure],
                paired_speedups=[wall, wall],
            )

        def abba(self, task, b, level, ticket):
            return self.compare(task, {}, b, level, ticket)

    def checkpoint(name, produce, freeze=False):
        row = produce()
        if freeze:
            frozen[name] = True
        return row

    result = _experiment(Fixture(), checkpoint)
    p = result["policies"]
    tests = {
        "paired_order_reversal_detected": result["matched_order_summary"][
            "both_pairs_reverse"
        ],
        "pure_falls_back": p["pure"]["selected"] == "baseline",
        "inclusive_selects_direct": p["halving"]["selected"] == "k3-direct",
        "cost_sensitive_selection": p["cost"]["selected"] == "k1-direct",
        "equal_seats": all(len(r["promoted"]) == 3 for r in p.values()),
        "heldout_after_all_seals": "seals" in frozen and calls.count("L1") == 6,
    }
    if not all(tests.values()):
        raise ValueError("CSR controller fixture failed")
    save(OUT / "protocol.json", PROTOCOL)
    save(
        OUT / "functional-check.json",
        {
            "scope": "synthetic decision logic only",
            "gpu_measured": False,
            "checks": tests,
        },
    )
    return tests


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ThreadPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measure", nargs="+", metavar="TARGET", help="local or configured target IDs"
    )
    parser.add_argument(
        "--gpu", type=int, help="restrict each target to this SMI ordinal"
    )
    parser.add_argument(
        "--output", type=Path, help="write results and checkpoints here"
    )
    args = parser.parse_args()
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    if args.output or args.measure:
        RESULTS = (args.output or RUNS / "cuda-local").resolve()
        OUT = RESULTS / "spmv"
    print(self_check())
    if args.measure:
        failed = False
        with ThreadPoolExecutor(max_workers=len(args.measure)) as pool:
            pending = {
                p: pool.submit(measure_platform, p, args.gpu)
                for p in dict.fromkeys(args.measure)
            }
            for target, job in pending.items():
                try:
                    outcome = job.result()
                except (cluster.Unavailable, ValueError, OSError) as exc:
                    outcome = str(exc)
                print(target, outcome)
                failed |= outcome not in ("measured", "complete")
        if failed:
            raise SystemExit(1)
