"""Six-slot physical study, compilation audit, and source-to-target replay.

Run with --compile-only for the untimed portability control. The timed path
requires fresh device admission. Only sealed L2 choices can cross devices.
"""

import argparse
import copy
import fcntl
import hashlib
import json
import math
import subprocess
import tempfile
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from statistics import mean
from threading import BoundedSemaphore, Lock
from types import SimpleNamespace

from . import providers
from . import remote_cluster as cluster
from .adapters import cuda_suite as suite
from .schemas import RUNS, digest, save

ROOT = RUNS / "paper-exp10-platforms" / "cuda"
FULL = "autoopt_full"
POLICIES = ("vanilla_reactive", "single_layer", FULL)
REPRESENTATIVE = ("cuda_spmv_csr", "cuda_flash_attention")
GO_REQUESTS = BoundedSemaphore(2)


def read(path):
    return json.loads(path.read_bytes())


def matrix():
    for task in suite.TASKS:
        for model in providers.FLAGSHIPS:
            if model in providers.OPENCODE and task not in REPRESENTATIVE:
                continue
            for policy in POLICIES:
                yield task, model, policy


def compact(value):
    """Omit verbose diagnostics and round prompt numbers only. Receipts stay exact."""
    if isinstance(value, dict):
        return {
            k: compact(v)
            for k, v in value.items()
            if k not in ("scope", "per_request_host_transfer_fractions")
        }
    if isinstance(value, list):
        return [compact(v) for v in value]
    if isinstance(value, float):
        return float(format(value, ".6g"))
    if isinstance(value, str):
        return " ".join(value.split())
    return value


def dispatch(model, request):
    if model != "opencode_glm5":
        return providers.invoke(model, request, timeout=115)
    request = compact(request)
    start = time.monotonic()
    for attempt in (1, 2):
        try:
            answer, meta = providers.invoke(model, request, timeout=115)
        except (TimeoutError, subprocess.TimeoutExpired, urllib.error.HTTPError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (
                408,
                504,
                524,
            ):
                raise
            if attempt == 2:
                raise TimeoutError("two GLM attempts timed out") from None
        else:
            meta.update(
                timeout_retries=attempt - 1,
                latency_ms=round((time.monotonic() - start) * 1000, 1),
            )
            return answer, meta


def propose(task, model, policy, history, profile, arch, transfer=None):
    if model not in providers.FLAGSHIPS or (
        model in providers.OPENCODE and task not in REPRESENTATIVE
    ):
        raise ValueError("model outside the CUDA study quota")
    contract = suite.domain(task)
    request = dict(
        instruction="Minimize synchronized single-request wall time including host work. "
        "Return JSON {spec:complete legal configuration, prediction:one short testable sentence, counter:timer expected to decrease}. "
        "Choose a new configuration. No tools.",
        task=contract,
        device_arch=arch,
        baseline_ms=profile,
        observations=history,
    )
    if policy == "single_layer":
        request["rule"] = (
            "Change kernel fields only. Copy all host fields from baseline."
        )
    if policy == FULL:
        request["rule"] = (
            "Compare kernel and host bottlenecks. First test one layer alone, then the other alone. "
            "Use negative evidence. The next available slot combines improving single edits without a model call. "
            "Predict which timer falls (counter: kernel_event_ms or prep_ms or request_ms)."
        )
        if transfer:
            request["foreign_screen_only"] = transfer
            request["transfer_rule"] = (
                "Treat other architectures as hypotheses. Re-test under target service costs."
            )
    if model in providers.OPENCODE:
        with GO_REQUESTS:
            answer, meta = dispatch(model, request)
    else:
        answer, meta = dispatch(model, request)
    spec = suite.legal(task, answer["spec"])
    if policy == "single_layer" and any(
        spec[k] != contract["baseline"][k] for k in contract["host_keys"]
    ):
        raise ValueError("host edit blocked")
    return dict(
        spec=spec,
        prediction=str(answer.get("prediction", ""))[:250],
        counter=answer.get("counter"),
        provider=meta,
        diff=suite.patch(task, spec),
    )


def compile_audit(platforms=None, gpu=None):
    # One portable suggestion per model/task, shared unchanged across compilers.
    # No pretend search trajectory when a device cannot be admitted.
    platforms = list(dict.fromkeys(platforms or cluster.target_ids()))
    architectures = {}
    for key in platforms:
        cards = cluster.selected_cards(cluster.status(key), gpu, idle=False)
        available = {c["arch"] for c in cards}
        if len(available) != 1:
            raise ValueError(
                "select one compilable architecture per target with --gpu or targets.json"
            )
        architectures[key] = available.pop()
    folder = ROOT / "portability"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(t, m) for t, m, p in matrix() if p == FULL]

    def propose_once(job):
        task, model = job
        path = folder / f"{task}-{model}.json"
        if path.exists():
            return read(path)
        row = dict(task=task, model=model, scope="untimed source portability")
        try:
            with providers.conversation("portable-" + path.stem):
                row.update(
                    propose(
                        task,
                        model,
                        FULL,
                        [],
                        None,
                        "portable " + "/".join(sorted(set(architectures.values()))),
                    )
                )
        except Exception as exc:
            row["failure"] = type(exc).__name__
        save(path, row)
        return row

    with ThreadPoolExecutor(4) as pool:
        proposals = list(pool.map(propose_once, jobs))

    def compile_on(key):
        node = cluster.label(key)
        path = folder / (node + ".json")
        rows = []
        with cluster.Channel(key) as link:
            runner = suite.Runner(link)
            runner.arch = architectures[key]
            for proposal in proposals:
                task, model = proposal["task"], proposal["model"]
                if "spec" not in proposal:
                    continue
                row = dict(task=task, model=model, platform=node)
                try:
                    row["build"] = runner.build(task, proposal["spec"])
                    row["compiled"] = True
                except (ValueError, RuntimeError, OSError) as exc:
                    row.update(compiled=False, error=type(exc).__name__)
                rows.append(row)
                save(path, rows)
        return rows

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(compile_on, platforms))
    # A partial refresh preserves other verified platforms. A previous build
    # from an older source snapshot cannot count toward the current release.
    expected = {
        (r["task"], r["model"]): hashlib.sha256(
            suite.source(r["task"], r["spec"])
        ).hexdigest()
        for r in proposals
        if "spec" in r
    }
    builds = []
    for key in dict.fromkeys([*cluster.target_ids(), *platforms]):
        path = folder / (cluster.label(key) + ".json")
        if path.exists():
            builds.extend(
                r
                for r in read(path)
                if not r["compiled"]
                or r["build"]["source_sha256"] == expected.get((r["task"], r["model"]))
            )
    save(ROOT / "portability.json", dict(proposals=proposals, builds=builds))


TIMER_KEYS = (
    "request_ms",
    "prep_ms",
    "h2d_event_ms",
    "kernel_event_ms",
    "d2h_event_ms",
    "transfer_event_ms",
    "restore_ms",
)


@contextmanager
def exclusive(tag):
    # One writer for a logical study, including competing launches on different
    # devices. An interrupted client drops this local lock and the remote lease.
    directory = Path(tempfile.gettempdir()) / "autoopt-physical-study-locks"
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / (digest([str(ROOT.resolve()), tag]) + ".lock")
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def timers(rows):
    return {k: mean(r[k] for r in rows) for k in TIMER_KEYS}


def serial_profile(block):
    """Use unoverlapped samples only. Build, allocation and oracle are outside the request."""
    fractions = []
    for arm in block["records"]:
        if arm["spec"]["streams"] != 1:
            raise ValueError("serial coverage requires a single stream")
        for s in arm["samples"]:
            path = (
                s["prep_ms"] + s["h2d_event_ms"] + s["d2h_event_ms"] + s["restore_ms"]
            )
            fractions.append(path / s["request_ms"])
    return dict(
        timers(block["records"]),
        host_transfer_fraction=mean(fractions),
        per_request_host_transfer_fractions=fractions,
        scope="single stream; each request divides packing + H2D event + D2H event + restore by synchronized wall. Event spans may include launch delays. Residual time is unassigned.",
    )


def pair(history, task):
    base = suite.baseline(task)
    domain = suite.domain(task)
    axes = []
    for keys in (domain["kernel_keys"], domain["host_keys"]):
        axes.append(
            [
                r
                for r in history
                if r.get("l1", 0) > 1
                and all(r["spec"][k] == base[k] for k in base if k not in keys)
            ]
        )
    options = []
    for kernel in axes[0]:
        for host in axes[1]:
            joint = {
                k: (host if k in domain["host_keys"] else kernel)["spec"][k]
                for k in base
            }
            if not any(r.get("spec") == joint for r in history):
                options.append((kernel["l1"] * host["l1"], joint, (kernel, host)))
    if options:
        _, joint, parents = max(options, key=lambda x: x[0])
        return joint, parents
    return None


def verified(block, task, spec, level, device_uuid, order="ABBA"):
    if order not in ("ABBA", "BAAB"):
        raise ValueError("unknown paired order")
    expected = [suite.baseline(task) if arm == "A" else spec for arm in order]
    rows = block["records"]
    if len(rows) != 4 or block["order"] != order or not block["correct"]:
        raise ValueError("invalid paired block")
    for state, row in zip(expected, rows):
        if (
            not row["correct"]
            or row["host_only"]
            or row["spec"] != state
            or row["level"] != level
            or row["task"] != task
            or row["admission_before"]["uuid"] != device_uuid
            or row["admission_after"]["uuid"] != device_uuid
            or not math.isfinite(row["metric"])
            or row["metric"] <= 0
        ):
            raise ValueError("device, gate or input mismatch")
    pairs = ((0, 1), (3, 2)) if order == "ABBA" else ((1, 0), (2, 3))
    ratios = [rows[i]["metric"] / rows[j]["metric"] for i, j in pairs]
    if block["paired_speedups"] != ratios or block["speedup"] != mean(ratios):
        raise ValueError("inconsistent paired ratio")
    return block


def measured(d, task, spec, level, ticket):
    return verified(
        d.abba(task, spec, level, ticket), task, spec, level, d.link.card["uuid"]
    )


def diagnostic(exc):
    # Keep controlled failure categories. Never publish arbitrary remote stderr.
    message = str(exc)
    if "GPU output failed full independent double oracle" in message:
        return "numerical oracle"
    for prefix in (
        "compiler rejected source",
        "bounded child timed out",
        "workload failed",
        "invalid timing",
        "nonpositive request time",
        "source receipt mismatch",
        "incomplete workload verification",
        "device, gate or input mismatch",
        "inconsistent paired ratio",
        "invalid paired block",
    ):
        if message.startswith(prefix):
            return prefix
    return "other rejected block"


def confirmation(d, task, spec, ticket):
    return verified(
        d.compare(task, suite.baseline(task), spec, "L3", ticket, order="BAAB"),
        task,
        spec,
        "L3",
        d.link.card["uuid"],
        "BAAB",
    )


def probe(d, task, spec, row, ticket, persist):
    if "probe" in row:
        return
    # Charge a cold compile even when admission is deferred after it finishes.
    if "prebuild" not in row:
        row["prebuild"] = d.build(task, spec)
        persist()
    sample = d.measure(task, spec, "L0", ticket)
    if sample["build"]["build_id"] != row["prebuild"]["build_id"]:
        raise ValueError("compiler changed after prebuild")
    if any(
        sample[k]["uuid"] != d.link.card["uuid"]
        for k in ("admission_before", "admission_after")
    ):
        raise ValueError("probe device changed")
    sample["prebuild"] = row.pop("prebuild")
    row["probe"] = sample
    persist()


def series(d):
    """Coalesce adjacent physical blocks only. End a series before deliberation."""
    return d.series() if isinstance(d, ScheduledDevice) else nullcontext()


def test_edit(d, task, row, ticket, persist):
    spec = row["spec"]
    with series(d):
        probe(d, task, spec, row, ticket, persist)
        if not row["probe"]["correct"] or row["probe"]["host_only"]:
            raise ValueError("L0 oracle")
        if "screen" not in row:
            row["screen"] = measured(d, task, spec, "L1", ticket)
            persist()
    screen = row["screen"]
    a, b, c, e = screen["records"]
    old, new = timers([a, e]), timers([b, c])
    row.update(l1=screen["speedup"], timers=new)
    counter = row.get("counter")
    if counter in old:
        row["prediction_supported"] = new[counter] < old[counter]
    # Per-candidate evaluation cost excludes model deliberation and counts the
    # cold L0 compile only if it actually ran. Request timing includes packing.
    physical = [row["probe"], *screen["records"]]
    row["cost_s"] = row["probe"]["prebuild"]["compile_wall_s"] + sum(
        ob["host_wall_s"] + ob["build"]["compile_wall_s"] for ob in physical
    )
    row["utility"] = max(0, 1 - 1 / row["l1"]) / row["cost_s"]


def visible(row, policy):
    keys = ["spec", "l1", "failure"]
    if policy == FULL:
        keys += ["prediction", "prediction_supported", "timers", "utility", "automatic"]
    return {k: row[k] for k in keys if k in row}


def campaign_id(node, task, model, policy, foreign):
    return "-".join(
        (node, task, model, policy, foreign["platform"] if foreign else "cold")
    )


def decision_digest(trace):
    return digest(
        {k: trace[k] for k in ("protocol", "device_uuid", "winner", "history")}
    )


def session(d, node, arch, task, model, policy, foreign=None):
    tag = campaign_id(node, task, model, policy, foreign)
    with exclusive("trace-" + tag):
        return _session(d, node, arch, task, model, policy, foreign, tag)


def matching_sku(trace, card):
    old = trace["probe"]["admission_before"]
    return bool(old.get("name") and old.get("capacity_mib")) and all(
        old[k] == card.get(k) for k in ("name", "capacity_mib", "physical_visibility")
    )


INIT_FAILURE = "CUDA initialization unavailable after fresh admission"


def transition(checkpoint, card):
    if not matching_sku(checkpoint, card) or checkpoint["device_uuid"] == card["uuid"]:
        raise ValueError("expected a different card of the same SKU")
    change = dict(
        from_uuid=checkpoint["device_uuid"],
        to_uuid=card["uuid"],
        completed_slots=len(checkpoint["curve"]),
        reason=INIT_FAILURE
        if checkpoint["foreign"]
        else "original card unavailable at fresh admission",
        sku=card["name"],
        capacity_mib=card["capacity_mib"],
        checkpoint_digest=digest(checkpoint),
    )
    for key in ("probe", "screen", "validation"):
        change[key + "_slots"] = [r["slot"] for r in checkpoint["history"] if key in r]
    return change


def move_checkpoint(trace, card):
    if "device_change" in trace or "initial_unmeasured_pin" in trace:
        raise ValueError("cannot move an already pinned comparison")
    checkpoint = copy.deepcopy(trace)
    trace.update(
        device_change=transition(checkpoint, card),
        execution_uuid=card["uuid"],
        device_change_checkpoint=checkpoint,
    )


def validate_interruption(trace):
    attempts = trace.get("interrupted_holdouts", [])
    if not attempts:
        return
    if len(attempts) != 1 or attempts[0]["journal"] != {
        "complete": False,
        "partial": 0,
    }:
        raise ValueError("invalid holdout recovery journal")
    prior = attempts[0]
    old = trace.get("device_change_checkpoint", {})
    if "holdout_failure" not in old:
        # Reconstruct the rejected receipt from its unchanged sealed history.
        old = {
            k: v
            for k, v in trace.items()
            if k
            not in (
                "holdout",
                "holdout_baab",
                "interrupted_holdouts",
                "holdout_baab_failure",
                "holdout_baab_diagnostic",
                "holdout_diagnostic",
            )
        }
        old.update(
            complete=True,
            eligible=False,
            speedup=None,
            baab_speedup=None,
            holdout_failure=prior["failure"],
            attribution=prior["attribution"],
        )
        if "diagnostic" in prior:
            old["holdout_diagnostic"] = prior["diagnostic"]
    if (
        digest(old) != prior["trace_digest"]
        or old["seal"] != trace["seal"]
        or old["seal"] != decision_digest(old)
        or old.get("speedup") is not None
        or old["attribution"] != "holdout_rejected"
        or "holdout" in old
    ):
        raise ValueError("changed rejection or recovered choice")


def validate_transition(trace, card):
    validate_interruption(trace)
    if "initial_unmeasured_pin" in trace and (
        trace.get("pin_reason") != INIT_FAILURE
        or trace["initial_unmeasured_pin"] == trace["device_uuid"]
        or trace["device_uuid"] != card["uuid"]
        or "device_change" in trace
    ):
        raise ValueError("invalid pre-measurement pin correction")
    if "device_change" not in trace:
        if "execution_uuid" in trace or "device_change_checkpoint" in trace:
            raise ValueError("incomplete device transition")
        return
    old = trace["device_change_checkpoint"]
    if "seal" in old and old["seal"] != decision_digest(old):
        raise ValueError("changed original validation choice")
    for key, order in (("holdout", "ABBA"), ("holdout_baab", "BAAB")):
        if key in old:
            verified(
                old[key], old["task"], old["winner"], "L3", old["device_uuid"], order
            )

    def retained(saved, new):
        # An already compiled proposal acquires its L0 receipt after the move.
        # probe() nests that same build receipt when it checkpoints the sample.
        prior = dict(new)
        if "prebuild" in saved and "probe" in new:
            prior["prebuild"] = new["probe"].get("prebuild")
        return all(prior.get(k) == value for k, value in saved.items())

    if (
        trace["device_change"] != transition(old, card)
        or trace["execution_uuid"] != card["uuid"]
        or any(
            trace[k] != old[k]
            for k in ("device_uuid", "protocol", "probe", "reference", "profile")
        )
        or trace["curve"][: len(old["curve"])] != old["curve"]
        or len(trace["history"]) < len(old["history"])
        or any(
            not retained(saved, new)
            for saved, new in zip(old["history"], trace["history"])
        )
        or (
            "seal" in old
            and (trace["seal"] != old["seal"] or trace["winner"] != old["winner"])
        )
    ):
        raise ValueError("changed device transition or earlier evidence")


def repin_after_initialization(path, original, peer):
    """Record one pre-validation move after leased L0 probes fail on the
    original card with CUDA initialization error and pass on its peer.
    """
    with exclusive("trace-" + path.stem):
        trace = read(path)
        if (
            trace["device_uuid"] != original["uuid"]
            or original["uuid"] == peer["uuid"]
            or any(
                original[k] != peer[k]
                for k in ("name", "capacity_mib", "physical_visibility")
            )
            or trace.get("complete")
            or trace["foreign"]
            or "device_change" in trace
            or "initial_unmeasured_pin" in trace
            or "seal" in trace
            or any(
                "validation" in row or "validation_failure" in row
                for row in trace["history"]
            )
        ):
            raise ValueError("cannot repin this search")
        if "reference" in trace:
            move_checkpoint(trace, peer)
        elif "probe" not in trace and not trace["history"]:
            trace["initial_unmeasured_pin"] = original["uuid"]
            trace["device_uuid"] = peer["uuid"]
        else:
            raise ValueError("finish the interrupted baseline on its original card")
        trace["pin_reason"] = INIT_FAILURE
        save(path, trace)


def continue_on_peer(d, node, arch, task, model, policy):
    """Keep earlier single-card blocks intact and pin the remaining search once."""
    tag = campaign_id(node, task, model, policy, None)
    path = ROOT / "traces" / (tag + ".json")
    with exclusive("trace-" + tag):
        trace = read(path)
        if (
            trace["protocol"] != protocol_id(task, None, arch)
            or trace.get("complete")
            or "seal" in trace
            or "reference" not in trace
            or any("validation" in r for r in trace["history"])
        ):
            raise ValueError("only an unfinished pre-validation search may move")
        move_checkpoint(trace, d.link.card)
        save(path, trace)
        return _session(d, node, arch, task, model, policy, None, tag)


def resume_unstarted_holdout(
    d,
    node,
    arch,
    task,
    model,
    policy,
    *,
    ticket_hash,
    allow_peer=False,
    initialization_probe_failed=False,
):
    """Resume a rejected cold holdout only after checking its remote journal.

    Require an empty remote journal for the exact build, card and order.
    Keep the original rejection, L2 seal and ticket. A legacy failure must
    either predate diagnostic categories or have an independently observed
    baseline initialization failure. Never reopen numerical rejections.
    """
    tag = campaign_id(node, task, model, policy, None)
    path = ROOT / "traces" / (tag + ".json")
    with exclusive("trace-" + tag):
        trace = read(path)
        previous_uuid = trace.get("execution_uuid", trace["device_uuid"])
        infrastructure = (
            initialization_probe_failed
            and trace.get("holdout_diagnostic") == "workload failed"
            and trace["winner"] == trace["baseline"]
        )
        if (
            trace.get("attribution") != "holdout_rejected"
            or trace.get("holdout_failure") != "ValueError"
            or "holdout" in trace
            or ("holdout_diagnostic" in trace and not infrastructure)
            or "interrupted_holdouts" in trace
            or trace["seal"] != decision_digest(trace)
            or (previous_uuid != d.link.card["uuid"] and not allow_peer)
            or trace["protocol"] != protocol_id(task, None, arch)
            or len(ticket_hash) != 64
        ):
            raise ValueError("cannot reopen scored, repeated or mismatched holdout")
        a, b = trace["baseline"], trace["winner"]
        arms = [d.runner.request(task, spec, "L3") for spec in (a, b, b, a)]
        builds = [d.build(task, spec)["build_id"] for spec in (a, b)]
        encoded = json.dumps(
            [tag + "-test", previous_uuid, arms, builds], sort_keys=True
        )
        if hashlib.sha256(encoded.encode()).hexdigest() != ticket_hash:
            raise ValueError("holdout fingerprint mismatch")
        journal = d.runner.link.call("journal", fingerprint=ticket_hash)
        if journal != {"complete": False, "partial": 0}:
            raise ValueError("holdout journal is not empty")
        prior = {
            "journal": journal,
            "failure": trace["holdout_failure"],
            "attribution": trace["attribution"],
            "trace_digest": digest(trace),
            "ticket_hash": ticket_hash,
            "journal_check": "No complete receipt and no completed arm in partial journal. Original error detail unavailable.",
        }
        if infrastructure:
            prior.update(
                diagnostic=trace["holdout_diagnostic"],
                journal_check="No completed or partial block. Separate baseline L0 on the same UUID returned CUDA initialization error. Original L3 stderr was not retained.",
            )
            prior["validation_journals"] = []
            for row in trace["history"]:
                if "validation_failure" not in row:
                    continue
                candidate = row["spec"]
                requests = [
                    d.runner.request(task, spec, "L2")
                    for spec in (a, candidate, candidate, a)
                ]
                ids = [d.build(task, spec)["build_id"] for spec in (a, candidate)]
                ticket = tag + "-validate-" + str(row["slot"])
                key = json.dumps([ticket, previous_uuid, requests, ids], sort_keys=True)
                fp = hashlib.sha256(key.encode()).hexdigest()
                prior["validation_journals"].append(
                    dict(
                        slot=row["slot"],
                        ticket_hash=fp,
                        journal=d.runner.link.call("journal", fingerprint=fp),
                        retained_failure=row["validation_failure"],
                    )
                )
            trace.pop("holdout_diagnostic")
        if previous_uuid != d.link.card["uuid"]:
            move_checkpoint(trace, d.link.card)
        trace["interrupted_holdouts"] = [prior]
        for key in (
            "complete",
            "eligible",
            "attribution",
            "speedup",
            "baab_speedup",
            "holdout_failure",
        ):
            trace.pop(key, None)
        save(path, trace)
        return _session(d, node, arch, task, model, policy, None, tag)


def protocol_id(task, foreign, arch):
    return digest(
        [
            "six total decisions including compositions",
            "L3 ABBA primary then independent BAAB confirmation",
            suite.domain(task),
            suite.SHAPES,
            suite.SEEDS,
            hashlib.sha256(suite.source(task, suite.baseline(task))).hexdigest(),
            foreign,
            arch,
        ]
    )


def _session(d, node, arch, task, model, policy, foreign, tag):
    path = ROOT / "traces" / (tag + ".json")
    base = suite.baseline(task)
    protocol = protocol_id(task, foreign, arch)
    if path.exists():
        trace = read(path)
        validate_transition(trace, d.link.card)
        if (
            trace["protocol"] != protocol
            or trace.get("execution_uuid", trace["device_uuid"]) != d.link.card["uuid"]
        ):
            raise ValueError("changed campaign identity")
        if "seal" in trace and trace["seal"] != decision_digest(trace):
            raise ValueError("changed validation choice")
        if trace.get("complete"):
            return trace
    else:
        trace = dict(
            platform=node,
            device_arch=arch,
            device_uuid=d.link.card["uuid"],
            task=task,
            planner=model,
            coder=model,
            policy=policy,
            protocol=protocol,
            source="v7_1_live",
            baseline=base,
            history=[],
            curve=[],
            foreign=foreign,
            auto_triggered=False,
            auto_valid=False,
            compositions=[],
        )

    def persist():
        save(path, trace)

    persist()
    if "reference" not in trace:
        with series(d):
            probe(d, task, base, trace, tag, persist)
            if not trace["probe"]["correct"] or trace["probe"]["host_only"]:
                raise ValueError("invalid baseline")
            sample = measured(d, task, base, "L1", tag)
            trace.update(profile=serial_profile(sample), reference=sample)
            persist()
    history = trace["history"]
    with providers.conversation(tag):
        for slot in range(len(trace["curve"]) + 1, 7):
            if len(history) < slot:
                proposal = pair(history, task) if policy == FULL else None
                row = {"slot": slot}
                history.append(row)
                if proposal:
                    joint, parents = proposal
                    row.update(
                        automatic=True,
                        spec=joint,
                        diff=suite.patch(task, joint),
                        parents=[r["slot"] for r in parents],
                        model_dispatched=False,
                    )
                    trace["auto_triggered"] = True
                    persist()
                else:
                    # A crash after dispatch spends this model call. A saved
                    # proposal survives subsequent device or transport failures.
                    row["model_dispatched"] = True
                    persist()
                    try:
                        row.update(
                            propose(
                                task,
                                model,
                                policy,
                                [visible(r, policy) for r in history[:-1]],
                                trace["profile"],
                                arch,
                                foreign,
                            )
                        )
                    except Exception as exc:
                        row["failure"] = "proposal_" + type(exc).__name__
                        if isinstance(exc, TimeoutError) and model == "opencode_glm5":
                            row["timeout_retries"] = 1
                        if isinstance(exc, urllib.error.HTTPError):
                            row["http_status"] = exc.code
                    persist()
            row = history[slot - 1]
            if "spec" not in row:
                row.setdefault("failure", "interrupted_model_dispatch")
            elif row["spec"] == base or any(
                r.get("spec") == row["spec"] for r in history[: slot - 1]
            ):
                row["failure"] = "duplicate"
            elif "failure" not in row:
                try:
                    test_edit(d, task, row, tag + "-slot-" + str(slot), persist)
                except ValueError as exc:
                    row["failure"] = "screen_" + type(exc).__name__
                    row["screen_diagnostic"] = diagnostic(exc)
            if row.get("automatic") and "l1" in row:
                parents = [history[i - 1] for i in row["parents"]]
                trace["auto_valid"] = True
                trace["factorial_l1"] = [
                    1,
                    parents[0]["l1"],
                    parents[1]["l1"],
                    row["l1"],
                ]
                trace["compositions"].append(
                    dict(
                        slot=slot,
                        parents=row["parents"],
                        speedups=trace["factorial_l1"],
                    )
                )
            trace["curve"].append(max([1] + [r.get("l1", 0) for r in history]))
            persist()
    with series(d):
        if "winner" not in trace:
            score = "utility" if policy == FULL else "l1"
            promoted = sorted(
                (r for r in history if r.get("l1", 0) > 1),
                key=lambda r: r[score],
                reverse=True,
            )[:2]
            for row in promoted:
                if "validation" not in row and "validation_failure" not in row:
                    try:
                        row["validation"] = measured(
                            d,
                            task,
                            row["spec"],
                            "L2",
                            tag + "-validate-" + str(row["slot"]),
                        )
                    except ValueError as exc:
                        row["validation_failure"] = type(exc).__name__
                        row["validation_diagnostic"] = diagnostic(exc)
                    persist()
            passed = [
                r
                for r in promoted
                if "validation" in r and min(r["validation"]["paired_speedups"]) >= 1.02
            ]
            trace["winner"] = (
                max(passed, key=lambda r: r["validation"]["speedup"])["spec"]
                if passed
                else base
            )
            trace["seal"] = decision_digest(trace)
            persist()
        if trace["seal"] != decision_digest(trace):
            raise ValueError("changed validation choice")
        valid = sum("l1" in row for row in history)
        trace.update(
            slots=len(history),
            model_slots=sum(bool(r.get("model_dispatched")) for r in history),
            measured_candidates=valid,
            diff=suite.patch(task, trace["winner"]),
        )
        try:
            if "holdout" not in trace:
                trace["holdout"] = measured(
                    d, task, trace["winner"], "L3", tag + "-test"
                )
                persist()
            result = trace["holdout"]
            distinct = trace["winner"] != base
            trace.update(
                holdout=result,
                eligible=bool(valid),
                complete=True,
                attribution=(
                    "no_evaluable_edit"
                    if not valid
                    else "distinct"
                    if distinct
                    else "retained"
                ),
                speedup=(result["speedup"] if distinct else 1.0) if valid else None,
            )
        except ValueError as exc:
            trace.update(
                eligible=False,
                complete=True,
                attribution="holdout_rejected",
                speedup=None,
                holdout_failure=type(exc).__name__,
                holdout_diagnostic=diagnostic(exc),
            )
        trace["baab_speedup"] = None
        if "holdout" in trace:
            try:
                mirror = confirmation(d, task, trace["winner"], tag + "-test-baab")
                trace["holdout_baab"] = mirror
                if trace["eligible"]:
                    trace["baab_speedup"] = mirror["speedup"] if distinct else 1.0
            except ValueError as exc:
                trace["holdout_baab_failure"] = type(exc).__name__
                trace["holdout_baab_diagnostic"] = diagnostic(exc)
        persist()
    return trace


def replace_unfinished_transfer(cold, other, card):
    """Record an initialization outage and pin all three arms anew.

    Only an incomplete comparison may move. The full prior trace and every
    original receipt remain available. A sealed choice cannot be reconsidered.
    """
    node, task, source = cold["platform"], cold["task"], other["platform"]
    tag = "-".join((node, source, task))
    path = ROOT / "transfer" / (tag + ".json")
    name = campaign_id(node, task, cold["coder"], FULL, {"platform": source})
    trace_path = ROOT / "traces" / (name + ".json")
    with (
        exclusive("transfer-" + tag),
        exclusive("target-" + node + "-" + task),
        exclusive("trace-" + name),
    ):
        result, current = read(path), read(trace_path)
        if (
            result.get("complete")
            or result["source_seal"] != other["seal"]
            or result["cold_seal"] != cold["seal"]
            or not matching_sku(cold, card)
        ):
            raise ValueError(
                "cannot replace completed, changed or different-SKU transfer"
            )
        if "replacement_checkpoint" not in result:
            if (
                current["device_uuid"] != result["device_uuid"]
                or current.get("execution_uuid")
                or current["foreign"]["platform"] != source
                or current["device_uuid"] == card["uuid"]
                or ("seal" in current and current["seal"] != decision_digest(current))
                or ("reference" not in current and current["history"])
            ):
                raise ValueError("invalid or already moved comparison")
            old = dict(transfer=result, trace=current)
            result = dict(
                platform=node,
                task=task,
                origin=source,
                source_seal=other["seal"],
                cold_seal=cold["seal"],
                device_uuid=card["uuid"],
                previous_device_uuid=current["device_uuid"],
                cold_retimed=True,
                cold_search_device_uuid=cold["device_uuid"],
                device_change_reason=INIT_FAILURE,
                replacement_checkpoint=old,
                replacement_digest=digest(old),
            )
            # Persist the old data first so the operation can resume if interrupted.
            save(path, result)
        prior = result["replacement_checkpoint"]
        if (
            result["device_uuid"] != card["uuid"]
            or digest(prior) != result["replacement_digest"]
        ):
            raise ValueError("changed replacement pin or evidence")
        if current.get("execution_uuid", current["device_uuid"]) == card["uuid"]:
            validate_replacement(result, current)
            return
        if prior["trace"] != current:
            raise ValueError("changed pending checkpoint")
        current = copy.deepcopy(current)
        if "reference" in current:
            move_checkpoint(current, card)
            for key in (
                "holdout",
                "holdout_baab",
                "eligible",
                "complete",
                "attribution",
                "speedup",
                "baab_speedup",
            ):
                current.pop(key, None)
        else:
            # No proposal saw this interrupted baseline. Restart both baseline
            # gates on the replacement before the first decision.
            current.pop("prebuild", None)
            current.pop("probe", None)
            current["device_uuid"] = card["uuid"]
        validate_replacement(result, current)
        save(trace_path, current)


def validate_replacement(raw, conditional):
    if "replacement_checkpoint" not in raw:
        if "replacement_digest" in raw or "previous_device_uuid" in raw:
            raise ValueError("missing replacement checkpoint")
        return
    checkpoint = raw["replacement_checkpoint"]
    old, trace = checkpoint["transfer"], checkpoint["trace"]
    if (
        digest(checkpoint) != raw["replacement_digest"]
        or old.get("complete")
        or old["device_uuid"] != trace["device_uuid"]
        or old["device_uuid"] != raw["previous_device_uuid"]
        or raw["device_uuid"] == old["device_uuid"]
        or not raw["cold_retimed"]
        or raw["device_change_reason"] != INIT_FAILURE
        or raw["device_uuid"]
        != conditional.get("execution_uuid", conditional["device_uuid"])
        or any(
            old[k] != raw[k]
            for k in ("platform", "origin", "task", "source_seal", "cold_seal")
        )
        or any(
            trace[k] != conditional[k]
            for k in ("protocol", "foreign", "task", "platform")
        )
        or (
            "reference" in trace
            and trace != conditional.get("device_change_checkpoint")
        )
        or ("reference" not in trace and trace["history"])
    ):
        raise ValueError("changed replacement receipt or choice")


def transfer(d, node, arch, cold, other, *, allow_peer=False):
    # Transfer is defined at the L2 seal. L3 ratios, timers and predictions
    # cannot enter generation, even if the source's outcome is disappointing.
    task = cold["task"]
    if (
        cold["platform"] != node
        or cold["device_arch"] != arch
        or other["platform"] == node
        or any(
            t["task"] != task
            or t["policy"] != FULL
            or t["foreign"]
            or t["coder"] != "codex_luna"
            or t["seal"] != decision_digest(t)
            for t in (cold, other)
        )
    ):
        raise ValueError("invalid sealed transfer inputs")
    evidence = dict(
        platform=other["platform"],
        device_arch=other["device_arch"],
        screen=other["profile"],
        choice=other["winner"],
        observations=[visible(r, FULL) for r in other["history"]],
    )
    tag = "-".join((node, other["platform"], task))
    path = ROOT / "transfer" / (tag + ".json")
    with exclusive("transfer-" + tag):
        # A different launcher can have pinned the other origin after our
        # inventory snapshot. Serialize only the shared choice, then let both
        # searches deliberate independently.
        with exclusive("target-" + node + "-" + task):
            result = (
                read(path)
                if path.exists()
                else dict(
                    platform=node,
                    task=task,
                    origin=other["platform"],
                    source_seal=other["seal"],
                    cold_seal=cold["seal"],
                    device_uuid=d.link.card["uuid"],
                )
            )
            for prior in (ROOT / "transfer").glob(node + "-*-" + task + ".json"):
                previous = read(prior)
                if (
                    "replacement_checkpoint" not in previous
                    and "replacement_checkpoint" not in result
                    and previous["device_uuid"] != d.link.card["uuid"]
                ):
                    raise cluster.Unavailable("refresh the pinned transfer target")
            if (result["source_seal"], result["cold_seal"], result["device_uuid"]) != (
                other["seal"],
                cold["seal"],
                d.link.card["uuid"],
            ):
                raise ValueError("changed transfer inputs")
            retime = (
                cold["device_uuid"] != d.link.card["uuid"]
                or "replacement_checkpoint" in result
            )
            if retime:
                if not (allow_peer or result.get("cold_retimed")) or not matching_sku(
                    cold, d.link.card
                ):
                    raise ValueError("unapproved transfer device change")
                result.update(
                    cold_retimed=True,
                    cold_search_device_uuid=cold["device_uuid"],
                    device_change_reason=result.get(
                        "device_change_reason",
                        "original card unavailable at fresh admission",
                    ),
                )
            if result.get("complete"):
                return result
            save(path, result)
        conditional = session(d, node, arch, task, cold["coder"], FULL, evidence)
        validate_replacement(result, conditional)
        cold_score, cold_mirror = cold["speedup"], cold["baab_speedup"]
        with series(d):
            if retime:
                # Both origins use the same immutable remote receipt on this
                # target. The ticket binds the original choice before replay.
                ticket = "matched-cold-" + cold["seal"]
                spec = cold["winner"]
                if "matched_cold" not in result:
                    result["matched_cold"] = measured(d, task, spec, "L3", ticket)
                    save(path, result)
                if "matched_cold_baab" not in result:
                    result["matched_cold_baab"] = confirmation(
                        d, task, spec, ticket + "-baab"
                    )
                    save(path, result)
                if cold["eligible"]:
                    cold_score, cold_mirror = [
                        result[k]["speedup"] if result[k]["distinct"] else 1.0
                        for k in ("matched_cold", "matched_cold_baab")
                    ]
            if "blind" not in result and "blind_failure" not in result:
                try:
                    blind = measured(d, task, other["winner"], "L3", tag + "-blind")
                    result.update(
                        blind=blind,
                        blind_speedup=(blind["speedup"] if blind["distinct"] else 1.0)
                        if other["measured_candidates"]
                        else None,
                    )
                except ValueError as exc:
                    result.update(
                        blind_failure=type(exc).__name__,
                        blind_diagnostic=diagnostic(exc),
                        blind_speedup=None,
                    )
                save(path, result)
            result["blind_baab_speedup"] = None
            if "blind" in result:
                try:
                    mirror = confirmation(d, task, other["winner"], tag + "-blind-baab")
                    result["blind_baab"] = mirror
                    if other["measured_candidates"]:
                        result["blind_baab_speedup"] = (
                            mirror["speedup"] if mirror["distinct"] else 1.0
                        )
                except ValueError as exc:
                    result["blind_baab_failure"] = type(exc).__name__
                    result["blind_baab_diagnostic"] = diagnostic(exc)
        result.update(
            conditioned_seal=conditional["seal"],
            cold_baab=cold_mirror,
            conditioned_baab=conditional["baab_speedup"],
            cold=cold_score,
            cold_curve=cold["curve"],
            conditioned=conditional["speedup"],
            conditioned_curve=conditional["curve"],
            complete=True,
        )
        save(path, result)
        return result


def summaries():
    with exclusive("summary"):
        return _summaries()


def _summaries():
    from . import gpu_records

    traces = [gpu_records.read(p) for p in gpu_records.paths(ROOT / "traces")]
    rows = [
        {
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
        }
        for t in traces
        if t.get("complete") and not t["foreign"]
    ]
    transfers = [
        {
            k: v
            for k, v in gpu_records.read(p).items()
            if k
            not in (
                "blind",
                "blind_baab",
                "matched_cold",
                "matched_cold_baab",
                "replacement_checkpoint",
            )
        }
        for p in gpu_records.paths(ROOT / "transfer")
    ]
    save(
        ROOT / "summary.json",
        dict(
            sessions=rows,
            transfers=transfers,
            planned_per_device=len(list(matrix())),
            measurement="L3 ABBA synchronized request, separate BAAB confirmation",
        ),
    )
    return [t for t in traces if t.get("complete") and not t["foreign"]]


class ScheduledDevice:
    """One pinned card per trace, one short remote lease per timing series.

    The unleased channel stays open between requests. A local mutex queues
    competing sessions fairly cheaply, but only remote flock and fresh
    telemetry authorize a device launch, including after a lost channel.
    """

    def __init__(self, runner, card, guard, capacity):
        # Keep identity visible to the controller even between leases. The
        # underlying Runner sees a card only during a successful acquisition.
        self.link = SimpleNamespace(card=card)
        self.runner = runner
        self.runner.arch = card["arch"]
        self.guard = guard
        self.capacity = capacity
        self.prepared = set()
        self.active = None

    @contextmanager
    def series(self):
        with ExitStack() as active:
            self.active = active
            try:
                yield
            finally:
                self.active = None

    def build(self, task, spec):
        if self.active is not None:
            # A resume or blind replay may need a new binary mid-series.
            self.active.close()
        receipt = self.runner.build(task, spec)
        self.prepared.add(suite.header(task, spec))
        return receipt

    @contextmanager
    def timed(self, ticket):
        if self.active is None:
            with self.acquire(ticket) as runner:
                yield runner
            return
        if self.runner.link.card is None:
            # RPC failures drop the remote lease. Exit the old local contexts
            # before starting the next independently admitted block.
            self.active.close()
            self.active.enter_context(self.acquire(ticket))
        yield self.runner

    @contextmanager
    def acquire(self, ticket):
        card, channel = self.link.card, self.runner.link
        with self.guard, self.capacity:
            session_id = ticket if len(ticket) <= 120 else "timing-" + digest(ticket)
            admitted = channel.call(
                "acquire", timeout=120, gpu=card["index"], session=session_id
            )
            try:
                if (
                    admitted["uuid"] != card["uuid"]
                    or admitted["index"] != card["index"]
                    or admitted.get("arch") != card.get("arch")
                ):
                    raise cluster.Unavailable("pinned device changed")
                channel.card = admitted
                yield self.runner
            finally:
                channel.card = None
                channel.call("release")

    def measure(self, task, spec, level, ticket):
        # A resumed probe may reopen a channel after its build was checkpointed.
        if suite.header(task, spec) not in self.prepared:
            self.build(task, spec)
        with self.timed(ticket) as runner:
            return runner.measure(task, spec, level, ticket)

    def abba(self, task, spec, level, ticket):
        return self.compare(task, suite.baseline(task), spec, level, ticket)

    def compare(self, task, original, spec, level, ticket, *, order="ABBA"):
        # Includes the blind source winner, which may be new to this target.
        for state in (original, spec):
            if suite.header(task, state) not in self.prepared:
                self.build(task, state)
        with self.timed(ticket) as runner:
            return runner.compare(task, original, spec, level, ticket, order=order)


def pending(key, phase, cold):
    """Yield only missing campaigns and carry forward the exact sealed target."""
    node = cluster.label(key)
    if phase == "transfer":
        seeds = [
            t
            for t in cold
            if t["coder"] == "codex_luna" and t["policy"] == FULL and not t["foreign"]
        ]
        for target in seeds:
            if target["platform"] != node:
                continue
            for source in seeds:
                if source["task"] != target["task"] or source["platform"] == node:
                    continue
                tag = "-".join((node, source["platform"], target["task"]))
                path = ROOT / "transfer" / (tag + ".json")
                saved = read(path) if path.exists() else {}
                if not saved.get("complete"):
                    yield (
                        tag,
                        saved.get("device_uuid", target["device_uuid"]),
                        (target, source),
                    )
        return
    items = sorted(matrix(), key=lambda item: item[2] != FULL)
    for item in items:
        if (item[1] == "codex_luna") != (phase == "luna"):
            continue
        tag = campaign_id(node, *item, None)
        path = ROOT / "traces" / (tag + ".json")
        saved = read(path) if path.exists() else {}
        if not saved.get("complete"):
            yield tag, saved.get("execution_uuid", saved.get("device_uuid")), item


def run_host(key, state, phase, cold, workers, allow_peer=False):
    node = cluster.label(key)
    available = cluster.selected_cards(state)
    if not available:
        return

    # A target is one experimental population. Freeze its SKU across rounds
    # so a second architecture becoming idle cannot change a pooled score.
    def identity(card):
        return {
            k: card[k] for k in ("arch", "name", "capacity_mib", "physical_visibility")
        }

    path = ROOT / ".targets" / (node + ".json")
    with exclusive("sku-" + node):
        if not path.exists():
            previous = next(
                (t for t in cold if t["platform"] == node and "probe" in t), None
            )
            if previous:
                card = dict(
                    previous["probe"]["admission_before"], arch=previous["device_arch"]
                )
            else:
                card = available[0]
            save(path, identity(card))
        sku = read(path)
    cards = {g["uuid"]: g for g in available if identity(g) == sku}
    if not cards:
        return
    arch = sku["arch"]
    guards = {uid: Lock() for uid in cards}
    capacity = BoundedSemaphore(min(len(cards), state.get("lease_limit", 1)))
    jobs = []
    pins = {}
    replacements = set()
    if phase == "transfer":
        for path in (ROOT / "transfer").glob("*.json"):
            saved = read(path)
            if saved["platform"] == node:
                if "replacement_checkpoint" in saved:
                    replacements.add(path.stem)
                    continue
                if (
                    pins.setdefault(saved["task"], saved["device_uuid"])
                    != saved["device_uuid"]
                ):
                    raise ValueError("transfer targets differ across origins")
    approved = set(pins)
    occupied = {g["uuid"] for g in state["gpus"] if g.get("state") == "external_busy"}
    for tag, wanted, item in pending(key, phase, cold):
        moving = False
        if phase == "transfer":
            task = item[0]["task"]
            if tag in replacements:
                if wanted in cards:
                    jobs.append((tag, wanted, item, False))
                continue
            if task in pins:
                wanted = pins[task]
            elif wanted in occupied and allow_peer:
                peers = [
                    uid for uid, card in cards.items() if matching_sku(item[0], card)
                ]
                if peers:
                    wanted = peers[len(jobs) % len(peers)]
            pins[task] = wanted
        elif wanted in occupied and allow_peer:
            old = read(ROOT / "traces" / (tag + ".json"))
            if (
                "reference" in old
                and "device_change" not in old
                and "initial_unmeasured_pin" not in old
                and "seal" not in old
                and not any("validation" in r for r in old["history"])
            ):
                peers = [uid for uid, card in cards.items() if matching_sku(old, card)]
                if peers:
                    wanted = peers[len(jobs) % len(peers)]
                    moving = True
        if wanted is None:
            wanted = list(cards)[len(jobs) % len(cards)]
        if wanted in cards:
            jobs.append((tag, wanted, item, moving))

    def worker(tag, wanted, item, moving):
        try:
            with cluster.Channel(key) as link:
                d = ScheduledDevice(
                    suite.Runner(link), cards[wanted], guards[wanted], capacity
                )
                if phase == "transfer":
                    result = transfer(
                        d,
                        node,
                        arch,
                        *item,
                        allow_peer=allow_peer or item[0]["task"] in approved,
                    )
                elif moving:
                    result = continue_on_peer(d, node, arch, *item)
                else:
                    result = session(d, node, arch, *item)
            return dict(tag=tag, complete=result["complete"])
        except cluster.Unavailable as exc:
            # No model slot is repeated. The next round requires a fresh idle
            # observation, then another double-checked remote acquisition.
            category = next(
                (
                    reason
                    for reason in (
                        "CUDA initialization unavailable",
                        "cluster RPC timeout",
                        "SSH unavailable",
                        "invalid cluster response",
                        "exclusive resource already leased",
                        "external_busy",
                        "admission denied",
                        "pinned device changed",
                        "refresh the pinned transfer target",
                    )
                    if str(exc).startswith(reason)
                ),
                "admission or transport unavailable",
            )
            return dict(tag=tag, complete=False, status=category)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, *job) for job in jobs]
        for future in as_completed(futures):
            report = future.result()
            print(json.dumps(report), flush=True)
            if report["complete"]:
                summaries()


def wave_two_done(platforms, cold):
    nodes = {cluster.label(k) for k in platforms}
    selected = [t for t in cold if t["platform"] in nodes]
    return not any(
        next(pending(k, phase, selected), None)
        for phase in ("luna", "transfer")
        for k in platforms
    )


def _round(platforms, wave="all", workers=6, allow_peer=False, gpu=None):
    # Wave 1 has its own deterministic runner. Always finish the Luna cold
    # stage before replay, and run the remaining models only in the last stage.
    if any(
        list((ROOT / folder).glob("*.json.gz")) for folder in ("traces", "transfer")
    ):
        raise ValueError("archive present: use a separate writable CUDA run directory")
    phases = {
        "2": ("luna", "transfer"),
        "3": ("remaining",),
        "all": ("luna", "transfer", "remaining"),
    }[wave]
    active = {cluster.label(k) for k in platforms}
    inventory = {}
    for phase in phases:
        cold = [t for t in summaries() if t["platform"] in active]
        if not any(next(pending(k, phase, cold), None) for k in platforms):
            continue
        inventory = {}
        if (
            phase == "remaining"
            and wave == "all"
            and not wave_two_done(platforms, cold)
        ):
            required = []
            for key in platforms:
                if cluster.config(key)["optional"]:
                    inventory[key] = cluster.status(key)
                    if not inventory[key].get("reachable"):
                        continue
                required.append(key)
            if not wave_two_done(required, cold):
                return inventory

        def start(key):
            state = inventory.get(key) or cluster.status(key)
            if gpu is not None:
                state = dict(state, idle=[i for i in state["idle"] if i == gpu])
            run_host(key, state, phase, cold, workers, allow_peer)
            return key, state

        # Let each host dispatch as soon as its own inventory is ready.
        with ThreadPoolExecutor(max_workers=len(platforms)) as pool:
            reports = list(pool.map(start, platforms))
        inventory = dict(reports)
        summaries()
    return inventory


def finished(platforms, wave):
    nodes = {cluster.label(k) for k in platforms}
    rows = [t for t in summaries() if t["platform"] in nodes]
    if wave != "2" and any(
        next(pending(k, "remaining", rows), None) for k in platforms
    ):
        return False
    return wave == "3" or wave_two_done(platforms, rows)


def run(
    platforms=None,
    watch_seconds=0,
    poll_seconds=30,
    wave="all",
    workers=6,
    allow_peer=False,
    gpu=None,
):
    platforms = list(dict.fromkeys(platforms or cluster.target_ids()))
    deadline = time.monotonic() + max(0, watch_seconds)
    while True:
        inventory = _round(platforms, wave, workers, allow_peer, gpu)
        print(
            json.dumps({cluster.label(k): r["idle"] for k, r in inventory.items()}),
            flush=True,
        )
        if finished(platforms, wave):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(remaining, max(2, poll_seconds)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument(
        "--same-sku",
        action="store_true",
        help="if a card becomes externally busy, allow one recorded pre-validation move or a matched cold replay on a free card of the same SKU",
    )
    parser.add_argument(
        "--platform", action="append", help="local or a configured target ID"
    )
    parser.add_argument(
        "--gpu", type=int, help="restrict execution to this SMI ordinal on each target"
    )
    parser.add_argument("--watch-seconds", type=int, default=0)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--wave", choices=("2", "3", "all"), default="all")
    parser.add_argument(
        "--workers", type=int, default=6, help="concurrent proposal sessions per host"
    )
    parser.add_argument(
        "--output", type=Path, help="separate writable campaign directory"
    )
    args = parser.parse_args()
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    if args.output:
        ROOT = args.output.resolve()
    if args.compile_only:
        compile_audit(args.platform, args.gpu)
    else:
        if not run(
            args.platform,
            args.watch_seconds,
            args.poll_seconds,
            args.wave,
            args.workers,
            args.same_sku,
            args.gpu,
        ):
            raise SystemExit(
                "Some campaigns remain pending. Resume with the same arguments."
            )
