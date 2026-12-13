"""Read-only, cross-platform evidence and scheduler telemetry for Studio."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import threading
import time

from ..packed_evidence import read_json
from ..v2.schemas import ROOT, RUNS

STUDY = RUNS / "paper-exp10-platforms"
V10 = RUNS / "paper-v10-self-evolving"
FIGURES = ROOT.parent / "docs" / "figures"
FIGURE_IDS = range(1, 12)
TASKS = {
    "cuda_flash_attention": "1 · Flash attention",
    "cuda_gemm_epilogue": "2 · GEMM epilogue",
    "cuda_rmsnorm_residual": "3 · RMSNorm + residual",
    "cuda_softmax_xent": "4 · Softmax cross-entropy",
    "cuda_spmv_csr": "5 · CSR SpMV",
    "cuda_conv2d_halo": "6 · Conv2D halo",
    "sim_gemm_tiled": "7 · Simulator GEMM",
    "sim_layernorm_affine": "8 · Simulator LayerNorm",
    "sim_stencil_conv2d": "9 · Simulator stencil",
    "sim_c2_cnn": "9 · Simulator CNN",
    "eda_openroad_drt": "10 · OpenROAD DRT",
}
NODES = ("ampere-rtx3090", "ampere-a100-40g", "hopper-h20")
CARD_KEYS = (
    "index",
    "name",
    "used_mib",
    "capacity_mib",
    "sm_utilization",
    "state",
    "reserved",
    "selected",
    "compute_processes",
    "graphics_processes",
    "physical_visibility",
    "arch",
    "family",
    "scope",
    "compiler",
    "l2_bytes",
    "shared_memory_per_block_bytes",
)
_cache = {}
_lock = threading.Lock()


def device(value):
    """The scheduler stores a 20-hex digest. Never display an unredacted hardware ID."""
    if not isinstance(value, str) or not value:
        return None
    if re.fullmatch("[0-9a-f]{20}", value):
        return value
    return hashlib.sha256(value.encode()).hexdigest()[:20]


def provenance(row):
    if not row.get("device_uuid"):
        return {}
    result = {
        "start": device(row["device_uuid"]),
        "execution": device(row.get("execution_uuid") or row["device_uuid"]),
    }
    change = row.get("device_change")
    if change:
        result["change"] = {
            **select(
                change,
                "completed_slots",
                "probe_slots",
                "screen_slots",
                "validation_slots",
                "reason",
                "checkpoint_digest",
                "sku",
                "capacity_mib",
            ),
            "from": device(change.get("from_uuid")),
            "to": device(change.get("to_uuid")),
        }
    return result


def telemetry(node, d):
    """Display scheduler classifications verbatim, except never infer idle."""
    cards = []
    for raw in d.get("gpus", []):
        card = {k: raw.get(k) for k in CARD_KEYS}
        card["device"] = device(raw.get("uuid"))
        card["sessions"] = [
            str(lease["session_id"])
            for lease in d.get("leases", [])
            if str(lease.get("gpu")) == str(card["index"]) and lease.get("session_id")
        ]
        if card["state"] == "idle":
            if not d.get("available"):
                card["state"] = "telemetry_missing"
            elif card["reserved"]:
                card["state"] = "reserved"
            elif card["sessions"]:
                card["state"] = "leased"
        if isinstance(card["compiler"], dict):
            card["compiler"] = {
                k: card["compiler"].get(k) for k in ("mode", "flags", "virtual_arch")
            }
        cards.append(card)
    return {
        "node": node,
        "available": bool(d.get("available")),
        "time": d.get("time"),
        "lease_limit": d.get("lease_limit"),
        "gpus": cards,
    }


def recorded(read):
    latest = (read(STUDY / "cluster" / "summary.json", {}) or {}).get("latest", {})
    poll = (read(STUDY / "cluster" / "last-poll.json", {}) or {}).get("nodes", {})
    return [
        telemetry(
            node,
            max(
                (latest.get(node, {}), poll.get(node, {})),
                key=lambda d: d.get("time") or 0,
            ),
        )
        for node in NODES
    ]


def simulator(read):
    rows = (read(STUDY / "sim" / "summary.json", {}) or {}).get("sessions", [])
    return {
        "node": "cyclesim-16nsm",
        "sessions": len(rows),
        "scored": sum(r.get("speedup") is not None for r in rows),
    }


def registry():
    """Advertise trusted target aliases without exporting SSH settings."""
    from ..v2 import gpu_targets, remote_cluster

    try:
        targets = remote_cluster.targets()
        error = None
    except (OSError, ValueError, RuntimeError):
        targets = []
        error = "Check your target configuration and refresh Studio."
    return {
        "architectures": gpu_targets.CATALOG,
        "targets": [
            {
                k: t.get(k)
                for k in ("id", "mode", "arch", "max_idle_mib", "max_leased_gpus")
            }
            for t in targets
        ],
        "error": error,
    }


def clusters(target=None):
    """Probe one registered target, or all targets for the fleet API."""
    from ..v2 import remote_cluster

    names = [row["id"] for row in registry()["targets"]]
    if target is not None and target not in names:
        raise ValueError("Unknown GPU target. Register the alias in targets.json.")
    requested = [target] if target is not None else names
    with _lock:
        cached = _cache.get(target)
        if cached and time.monotonic() - cached[0] < 10:
            return cached[1]
    try:
        readings = (
            remote_cluster.public_statuses()
            if target is None
            else {target: remote_cluster.status(target)}
        )
    except (OSError, ValueError, RuntimeError):
        readings = {}
    value = {
        "nodes": [telemetry(node, readings.get(node, {})) for node in requested],
        "recorded": recorded(read_json),
        "simulator": simulator(read_json),
        "cache_ttl_s": 10,
    }
    with _lock:
        _cache[target] = (time.monotonic(), value)
    return value


def figure(index):
    if index not in FIGURE_IDS:
        raise ValueError("unknown figure")
    return FIGURES / f"f{index}.svg"


def records(read):
    for suite in ("sim", "cuda", "eda"):
        data = read(STUDY / suite / "summary.json", {}) or {}
        for row in data.get("sessions", []):
            yield suite, row
        for row in data.get("glm_recovery", []):
            yield "recovery", {**row, "source": "glm_recovery"}
        for row in data.get("common_parent", []):
            yield suite, row
    portability = read(STUDY / "cuda" / "portability.json", {}) or {}
    proposals = {
        (p.get("task"), p.get("model")): p for p in portability.get("proposals", [])
    }
    for b in portability.get("builds", []):
        proposal = proposals.get((b.get("task"), b.get("model")), {})
        yield (
            "cuda",
            {
                "task": b.get("task"),
                "platform": b.get("platform"),
                "planner": b.get("model"),
                "coder": b.get("model"),
                "policy": "compile_only",
                "source": "portability",
                "slots": 0,
                "eligible": False,
                "compile_pass": int(bool(b.get("compiled"))),
                "compile_tested": 1,
                "curve": [],
                "speedup": None,
                "diff": proposal.get("diff"),
                "winner": proposal.get("spec"),
                "scope": "Cross-architecture compilation only.",
            },
        )


def identity(suite, row):
    key = [suite] + [
        row.get(k)
        for k in (
            "task",
            "platform",
            "planner",
            "coder",
            "policy",
            "source",
            "session",
            "seed",
            "winner",
        )
    ]
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def positive_control(read):
    data = read(STUDY / "sim" / "positive-control.json", {}) or {}
    if not data:
        return None
    levels = {}
    for level, table in data["four_cells"].items():
        levels[level] = {
            "cycles": {key: c.get("cycles") for key, c in table["cells"].items()},
            "correct": all(c.get("correct") for c in table["cells"].values()),
            "gain": table.get("fastest_single_to_joint"),
            "interaction": table.get("interaction_savings_cycles"),
        }
    states = data.get("states", {})
    diff = ""
    if all(isinstance(states.get(key, {}).get("source"), str) for key in ("00", "11")):
        diff = lines(states["00"]["source"], states["11"]["source"], "kernel.ntcu")
        before, after = [
            json.dumps(
                {k: states[key][k] for k in ("knobs", "block") if k in states[key]},
                indent=2,
                sort_keys=True,
            )
            for key in ("00", "11")
        ]
        diff += "\n" + lines(before, after, "launch.json")
    return {
        "task": data["task"],
        "platform": data["platform"],
        "levels": levels,
        "diff": diff,
        "slot": data["automatic_slot"],
        "calls": data["new_model_calls"],
        "speedup": data["L3_speedup"],
    }


def select(row, *keys):
    return {k: row[k] for k in keys if k in row}


def spmv(read):
    for node in NODES:
        r = read(STUDY / "cuda" / ("spmv-" + node + ".json"), {}) or {}
        if not r.get("measured") or r.get("platform") != node:
            continue
        yield {
            "platform": node,
            "device": device(r.get("device_uuid")),
            "physical_visibility": (r.get("admission") or {}).get(
                "physical_visibility"
            ),
            "policies": {
                k: select(v, "nominee", "selected", "delivered_speedup")
                for k, v in r["policies"].items()
            },
            "matched": select(
                r["matched_order_summary"],
                "kernel_ratios",
                "request_ratios",
                "direct",
                "sorted",
            ),
        }


def comparisons(read):
    data = read(STUDY / "cuda" / "summary.json", {}) or {}
    # The transfer protocol uses Luna Full. A seal can coincide across policies
    # if the same device saw identical decisions (for instance six failures).
    by_seal = {
        (r["platform"], r["task"], r["seal"]): r
        for r in data.get("sessions", [])
        if r.get("seal")
        and r.get("policy") == "autoopt_full"
        and r.get("coder") == "codex_luna"
    }
    for t in data.get("transfers", []):
        cold = by_seal.get((t["platform"], t["task"], t.get("cold_seal")), {})
        source = by_seal.get((t["origin"], t["task"], t.get("source_seal")), {})
        item = select(t, "platform", "task", "origin")
        item["complete"] = bool(t.get("complete"))
        item.update(select(cold, "planner", "coder", "source", "policy"))
        item.update(
            cold_retimed=bool(t.get("cold_retimed")),
            device_change_reason=t.get("device_change_reason"),
            previous_device=device(t.get("previous_device_uuid")),
            replacement_digest=t.get("replacement_digest"),
            target_device=device(t.get("device_uuid")),
            cold_search_device=device(
                t.get("cold_search_device_uuid") or cold.get("device_uuid")
            ),
        )
        item["id"] = hashlib.sha256(
            json.dumps(
                [
                    t["origin"],
                    t["platform"],
                    t["task"],
                    t.get("source_seal"),
                    t.get("cold_seal"),
                    t.get("conditioned_seal"),
                    t.get("device_uuid"),
                    t.get("replacement_digest"),
                ]
            ).encode()
        ).hexdigest()
        if t.get("complete"):
            item.update(
                select(
                    t,
                    "cold",
                    "cold_curve",
                    "conditioned",
                    "conditioned_curve",
                    "blind_speedup",
                    "cold_baab",
                    "conditioned_baab",
                    "blind_baab_speedup",
                )
            )
        yield item, t, cold, source


def overview(read):
    fields = (
        "task",
        "platform",
        "planner",
        "coder",
        "policy",
        "source",
        "seed",
        "session",
        "slots",
        "eligible",
        "speedup",
        "baab_speedup",
        "measured_candidates",
        "attribution",
        "compile_pass",
        "compile_tested",
        "model_slots",
        "auto_triggered",
        "auto_valid",
        "curve",
        "status_counts",
    )
    rows = [
        dict(
            id=identity(s, r),
            suite=s,
            devices=provenance(r) if s == "cuda" else {},
            retained=r.get("baseline") is not None and r["baseline"] == r.get("winner"),
            **{k: r.get(k) for k in fields},
        )
        for s, r in records(read)
    ]
    worker = (read(STUDY / "eda" / "summary.json", {}) or {}).get("worker") or {}
    arms = {
        k: {
            name: r.get(name)
            for name in (
                "source",
                "allocator",
                "correct",
                "paired_speedups",
                "speedup",
                "worker_speedup",
            )
        }
        for k, r in worker.get("arms", {}).items()
    }
    if arms:
        changes = (read(STUDY / "eda" / "worker" / "artifacts.json", {}) or {}).get(
            "diffs", {}
        )
        for arm in arms.values():
            arm["diff"] = changes.get(arm["source"])
    return {
        "tasks": TASKS,
        "sessions": [r for r in rows if r["suite"] != "recovery"],
        "glm_recovery": [r for r in rows if r["suite"] == "recovery"],
        "glm_recovery_calls": (read(STUDY / "sim" / "summary.json", {}) or {}).get(
            "glm_recovery_calls", {}
        ),
        "positive_control": positive_control(read),
        "recorded": recorded(read),
        "simulator": simulator(read),
        "transfers": [item for item, *_ in comparisons(read)],
        "spmv": list(spmv(read)),
        "figures": [i for i in FIGURE_IDS if figure(i).is_file()],
        "worker": {
            "markers": worker.get("markers"),
            "arms": arms,
            "history": worker.get("archived_gpu_exp7", []),
        },
        "v10": read(V10 / "v10_summary.json", {}) if V10.is_dir() and not V10.is_symlink() else {},
    }


def lines(old, new, label):
    return "\n".join(
        difflib.unified_diff(
            old.splitlines(),
            new.splitlines(),
            fromfile="baseline/" + label,
            tofile="selected/" + label,
            n=1,
            lineterm="",
        )
    )


def sim_diff(read, row):
    states = []
    for key in ("baseline", "winner"):
        value = row.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            return "", "Source unavailable"
        states.append(read(STUDY / "sim" / "patches" / (value + ".json"), {}) or {})
    before, after = states
    delta = []
    visible = all(isinstance(r.get("source"), str) for r in states)
    if visible:
        delta.append(lines(before["source"], after["source"], "kernel.ntcu"))
    params = [
        json.dumps(
            {k: s[k] for k in ("block", "knobs") if k in s}, indent=2, sort_keys=True
        )
        for s in states
    ]
    delta.append(lines(*params, "launch.json"))
    return "\n".join(x for x in delta if x), (
        "Source and launch"
        if visible
        else "Only the source fingerprint is available. Configuration changes appear below."
    )


def receipt(folder, *parts):
    """Resolve only internal campaign names, including compressed public copies."""
    from ..v2 import gpu_records

    if not all(
        isinstance(p, str) and re.fullmatch(r"[a-zA-Z0-9_.-]+", p) for p in parts
    ):
        return {}
    path = STUDY / "cuda" / folder / ("-".join(parts) + ".json")
    if any(p.is_symlink() for p in (path, path.with_suffix(".json.gz"), path.parent)):
        return {}
    try:
        return gpu_records.read(path)
    except FileNotFoundError:
        return {}


def observed_devices(*rows):
    return sorted(
        {
            ident
            for row in rows
            if row
            for key in ("admission_before", "admission_after")
            if (ident := device((row.get(key) or {}).get("uuid")))
        }
    )


def timing(block):
    if not block:
        return None
    result = select(
        block,
        "order",
        "correct",
        "distinct",
        "speedup",
        "paired_speedups",
        "kernel_speedup",
        "kernel_paired_speedups",
    )
    if re.fullmatch("[0-9a-f]{64}", str(block.get("receipt"))):
        result["receipt"] = block["receipt"]
    result["devices"] = observed_devices(*block.get("records", []))
    visibility = [
        (r.get(k) or {}).get("physical_visibility")
        for r in block.get("records", [])
        for k in ("admission_before", "admission_after")
    ]
    result["physical_visibility"] = (
        False
        if False in visibility
        else True
        if visibility and all(visibility)
        else None
    )
    result["records"] = [
        select(
            r,
            "request_ms",
            "kernel_event_ms",
            "prep_ms",
            "transfer_event_ms",
            "restore_ms",
        )
        for r in block.get("records", [])
    ]
    return result


def sealed_trace(row, seal, origin="cold"):
    if not seal:
        return {}
    trace = receipt(
        "traces",
        row.get("platform"),
        row.get("task"),
        row.get("coder"),
        row.get("policy"),
        origin,
    )
    if (
        not trace.get("complete")
        or trace.get("seal") != seal
        or any(
            trace.get(k) != row.get(k) for k in ("platform", "task", "coder", "policy")
        )
        or (trace.get("foreign") or {}).get("platform", "cold") != origin
    ):
        return {}
    return trace


def trace_details(row, seal, origin="cold"):
    return project_trace(sealed_trace(row, seal, origin))


def project_trace(trace):
    if not trace:
        return {}
    slots = []
    for r in trace.get("history", []):
        item = select(
            r,
            "slot",
            "diff",
            "spec",
            "automatic",
            "parents",
            "l1",
            "timers",
            "failure",
            "validation_failure",
            "prediction_supported",
        )
        item["status"] = r.get("failure") or (
            "L2" if r.get("validation") else "L1" if r.get("l1") else "—"
        )
        item["devices"] = {
            "L0": observed_devices(r.get("probe")),
            "L1": observed_devices(*(r.get("screen") or {}).get("records", [])),
            "L2": observed_devices(*(r.get("validation") or {}).get("records", [])),
        }
        if r.get("validation"):
            item["validation"] = timing(r["validation"])
        slots.append(item)
    return dict(
        **select(
            trace,
            "baseline",
            "winner",
            "diff",
            "attribution",
            "holdout_failure",
            "holdout_baab_failure",
            "speedup",
            "baab_speedup",
            "curve",
        ),
        devices=provenance(trace),
        baseline_devices={
            "L0": observed_devices(trace.get("probe")),
            "L1": observed_devices(*(trace.get("reference") or {}).get("records", [])),
        },
        seal=trace["seal"],
        retained_seal=(trace.get("device_change_checkpoint") or {}).get("seal")
        == trace["seal"],
        interrupted_holdouts=[
            select(x, "failure", "attribution", "trace_digest", "journal_check")
            for x in trace.get("interrupted_holdouts", [])
        ],
        slot_details=slots,
        holdout=timing(trace.get("holdout")),
        holdout_baab=timing(trace.get("holdout_baab")),
    )


def replacement(raw, conditional):
    """Keep earlier attempts separate even when the L2 seal was retained."""
    from ..v2.exp10_cuda import validate_replacement
    from ..v2.schemas import digest

    validate_replacement(raw, conditional)
    checkpoint = raw["replacement_checkpoint"]
    old = checkpoint["trace"]
    resumed = "reference" in old
    if (old.get("seal") and old["seal"] != conditional["seal"]) or (
        not resumed and conditional["device_uuid"] != raw["device_uuid"]
    ):
        raise ValueError("replacement choice or restart device mismatch")
    if resumed:
        change = conditional["device_change"]
        if (
            conditional["device_uuid"] != old["device_uuid"]
            or change["from_uuid"] != old["device_uuid"]
            or change["to_uuid"] != raw["device_uuid"]
            or change["checkpoint_digest"] != digest(old)
        ):
            raise ValueError("replacement stage attribution mismatch")
    earlier = {}
    for arm, record, prefix in (
        ("conditioned", old, "holdout"),
        ("blind", checkpoint["transfer"], "blind"),
        ("cold", checkpoint["transfer"], "matched_cold"),
    ):
        blocks = {
            "holdout": timing(record.get(prefix)),
            "holdout_baab": timing(record.get(prefix + "_baab")),
        }
        if any(blocks.values()):
            if any(
                b and b["devices"] != [device(raw["previous_device_uuid"])]
                for b in blocks.values()
            ):
                raise ValueError("interrupted receipt device mismatch")
            earlier[arm] = blocks
    return {
        "resumed": resumed,
        "completed_slots": len(old.get("curve", [])),
        "previous_seal": old.get("seal"),
        "previous_probe": bool(old.get("probe")),
        "earlier_l3": earlier,
    }


def transfer_detail(read, q):
    for item, t, cold, source in comparisons(read):
        if item["id"] != q["id"][0] or not item.get("complete"):
            continue
        raw = receipt("transfer", t["platform"], t["origin"], t["task"])
        seals = (
            "source_seal",
            "cold_seal",
            "conditioned_seal",
            "device_uuid",
            "cold_retimed",
            "cold_search_device_uuid",
            "previous_device_uuid",
            "replacement_digest",
            "device_change_reason",
        )
        if not raw.get("complete") or any(raw.get(k) != t.get(k) for k in seals):
            raw = t
        target = trace_details(cold, t.get("cold_seal"))
        if item["cold_retimed"]:
            # Keep the original search and L2 seal. Never substitute its old L3
            # blocks when the paired comparison receipt is missing.
            target["original_l3"] = select(
                target, "speedup", "baab_speedup", "holdout", "holdout_baab"
            )
            target.update(
                speedup=t.get("cold"),
                baab_speedup=t.get("cold_baab"),
                holdout=timing(raw.get("matched_cold")),
                holdout_baab=timing(raw.get("matched_cold_baab")),
            )
        conditional = sealed_trace(cold, t.get("conditioned_seal"), t["origin"])
        previous = None
        if item.get("replacement_digest"):
            try:
                previous = replacement(raw, conditional)
            except (KeyError, TypeError, ValueError):
                raise ValueError(
                    "Transfer checkpoint mismatch. Refresh the evidence."
                ) from None
        # Replay uses the source edit but its timing comes exclusively from the target.
        result = dict(
            **item,
            blind=dict(
                **select(source, "baseline", "winner", "diff", "seal"),
                devices=provenance(source),
                **select(raw, "blind_failure", "blind_baab_failure"),
                holdout=timing(raw.get("blind")),
                holdout_baab=timing(raw.get("blind_baab")),
            ),
            target=target,
            seeded=project_trace(conditional),
            previous=previous,
        )
        if previous:
            if (
                not source
                or target.get("seal") != t.get("cold_seal")
                or target.get("devices", {}).get("start") != item["cold_search_device"]
            ):
                raise ValueError(
                    "Board or sealed choice mismatch. Refresh the evidence."
                )
            for arm in ("blind", "target", "seeded"):
                for field, order in (("holdout", "ABBA"), ("holdout_baab", "BAAB")):
                    b = result[arm].get(field)
                    if (
                        not b
                        or b["order"] != order
                        or b["devices"] != [item["target_device"]]
                    ):
                        raise ValueError(
                            "Board or order mismatch across the six timing blocks. Refresh the evidence."
                        )
        return result
    raise ValueError("unknown or incomplete comparison")


def detail(read, q):
    ident = q["id"][0]
    for suite, r in records(read):
        if identity(suite, r) != ident:
            continue
        fields = (
            "task",
            "platform",
            "policy",
            "planner",
            "coder",
            "source",
            "baseline",
            "winner",
            "baseline_cycles",
            "winner_cycles",
            "speedup",
            "baab_speedup",
            "attribution",
            "eligible",
            "curve",
            "scope",
            "status_counts",
            "factorial",
            "auto_L1",
            "compositions",
            "holdout",
            "slot_details",
        )
        result = {k: r[k] for k in fields if k in r}
        delta = r.get("diff")
        note = "Archived edit"
        if suite == "cuda":
            result.update(trace_details(r, r.get("seal")))
            delta = result.get("diff", delta)
            template = ROOT / "v2" / "adapters" / "cuda_suite_kernels.cuh"
            if template.is_file() and not template.is_symlink():
                result["template"] = template.read_text()
                result["template_sha256"] = hashlib.sha256(
                    template.read_bytes()
                ).hexdigest()
            note = "Configuration determines compilation and launch parameters. Inspect the shared CUDA implementation."
        if not delta and suite in ("sim", "recovery"):
            delta, note = sim_diff(read, r)
        if r.get("baseline") is not None and r.get("baseline") == r.get("winner"):
            note = "The selected implementation retains the reference."
            if suite == "cuda" and r.get("attribution") == "no_evaluable_edit":
                note += " No candidate passed screening. Speedup is unavailable."
            elif r.get("speedup") == 1 and not r.get("eligible"):
                note += " The reference scores 1×. The edit effect is unavailable because no model proposal qualified."
        elif not delta and suite not in ("sim", "recovery"):
            note = "No changes recorded."
        return dict(result, diff=delta if isinstance(delta, str) else "", note=note)
    raise ValueError("unknown or replaced session")
