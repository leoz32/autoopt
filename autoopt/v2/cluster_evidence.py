"""Record live admission, compiler checks and independent host numerical controls."""

import argparse
import hashlib
import json
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import remote_cluster as cluster
from .adapters import cuda_suite as suite
from .schemas import folder
from .schemas import save as save_json

OUT = folder("paper-exp10-platforms") / "cluster"


def save(path, data):
    save_json(path, cluster.public(data))


def snapshot():
    t = time.monotonic()
    nodes = cluster.statuses()
    save(OUT / "snapshots" / (str(time.time_ns()) + ".json"), nodes)
    save(OUT / "last-poll.json", {"wall_seconds": time.monotonic() - t, "nodes": nodes})
    return {node: r["idle"] for node, r in nodes.items()}


def admission_controls():
    # Test the same XML parser and both halves of the admission handshake in
    # an isolated local process. No fixture is passed to a live remote channel.
    import io
    from contextlib import ExitStack
    from unittest.mock import patch

    from . import cluster_node as n

    def fixture(
        used="299",
        util="0",
        procs="",
        listing=True,
        platform="rtx3090",
        allocation=None,
        capacity=24576,
    ):
        records = "<processes>" + procs + "</processes>" if listing else ""
        xml = (
            "<nvidia_smi_log><attached_gpus>1</attached_gpus><gpu><product_name>RTX 3090</product_name>"
            "<uuid>GPU-11111111-1111-1111-1111-111111111111</uuid>"
            "<fb_memory_usage><used>"
            + used
            + " MiB</used><total>24576 MiB</total></fb_memory_usage>"
            "<utilization><gpu_util>"
            + util
            + " %</gpu_util></utilization>"
            + "<gpu_virtualization_mode><virtualization_mode>None</virtualization_mode></gpu_virtualization_mode>"
            + records
            + "</gpu></nvidia_smi_log>"
        )
        xml = xml.replace(
            "RTX 3090", {"rtx3090": "RTX 3090", "a100": "A100", "h20": "H20"}[platform]
        )
        return n.inventory(
            platform,
            xml.replace("24576", str(capacity)),
            allocation,
            idle_limit=500 if platform == "h20" else 300,
        )[0]

    compute = "<process_info><pid>4</pid><type>C</type></process_info>"
    graphics = "<process_info><pid>7</pid><type>G</type></process_info>"
    combined = graphics.replace(">G<", ">C+G<")
    scoped = (fixture()["_uid"], set(), set())

    def h20(used, allocation=scoped):
        return fixture(
            used=used,
            listing=False,
            platform="h20",
            allocation=allocation,
            capacity=8806,
        )

    checks = {
        "idle_at_299": fixture()["state"] == "idle",
        "deny_at_300": fixture(used="300")["state"] == "external_busy",
        "deny_one_percent": fixture(util="1")["state"] == "external_busy",
        "deny_compute_even_at_zero": fixture(procs=compute)["state"] == "external_busy",
        "idle_static_graphics": fixture(procs=graphics)["state"] == "idle",
        "graphics_count": fixture(procs=graphics)["graphics_processes"] == 1,
        "deny_combined": fixture(procs=combined)["state"] == "external_busy"
        and fixture(procs=combined)["graphics_processes"] == 0,
        "deny_unknown_kind": fixture(procs=graphics.replace(">G<", ">?<"))["state"]
        == "telemetry_missing",
        "deny_invalid_graphics_id": fixture(procs=graphics.replace(">7<", ">N/A<"))[
            "state"
        ]
        == "telemetry_missing",
        "private_ids_stripped": not any(
            k.startswith("_") for k in n.public(fixture(procs=graphics))
        ),
        "scoped_idle_at_499": h20("499")["state"] == "idle"
        and not h20("499")["physical_visibility"],
        "scoped_busy_at_500": h20("500")["state"] == "external_busy",
        "scoped_busy_compute": h20("0", (scoped[0], {1}, set()))["state"]
        == "external_busy",
        "scoped_missing_lists": h20("0", None)["state"] == "telemetry_missing",
        "scoped_uuid_mismatch": h20("0", ("other", set(), set()))["state"]
        == "telemetry_missing",
        "physical_h20": fixture(platform="h20", capacity=131072)["physical_visibility"],
        "deny_missing_process_inventory": fixture(listing=False)["state"]
        == "telemetry_missing",
        "deny_unknown_memory": fixture(used="N/A")["state"] == "telemetry_missing",
        "deny_unknown_utilization": fixture(util="N/A")["state"] == "telemetry_missing",
    }

    def denied(fn):
        try:
            fn()
        except (ValueError, BlockingIOError):
            return True
        return False

    with (
        tempfile.TemporaryDirectory() as scratch,
        patch.object(n, "ROOT", Path(scratch).resolve(), create=True),
        patch.object(n, "PLATFORM", "a100", create=True),
        patch.object(n, "observe"),
        patch.object(n, "LEASE_LIMIT", 1),
        patch.object(n, "enable_fast_poll", side_effect=lambda card: card),
    ):
        n.safe("leases").mkdir()
        with patch.object(n, "observe", return_value=[dict(index=0)]) as inspect:
            n.admission_inventory()
            checks["bounded_a100_admission_wait"] = inspect.call_args.kwargs == {
                "timeout": 25
            }
            n.fresh({"index": 0})
            checks[
                "monitor_keeps_short_observation_deadline"
            ] = not inspect.call_args.kwargs
        for platform, limit in (("a100", 2), ("rtx3090", 4)):
            n.PLATFORM = platform
            n.LEASE_LIMIT = limit
            n.observe = lambda **_kw: [
                dict(fixture(platform=n.PLATFORM), index=i) for i in range(8)
            ]
            with ExitStack() as held:
                for i in range(limit):
                    lock, receipt, _ = n.acquire(i, "low-ordinal")
                    held.callback(lock.close)
                    held.callback(receipt.unlink)
                checks["host_cap_" + platform] = denied(
                    lambda limit=limit: n.acquire(limit, "overflow")
                )
            lock, receipt, _ = n.acquire(limit, "released-slot")
            receipt.unlink()
            lock.close()
            checks["low_ordinals_and_slot_reuse_" + platform] = True

        baseline = fixture(used="16", procs=graphics)
        for label, current in (
            ("compute", fixture(used="16", procs=compute)),
            ("new_graphics", fixture(used="16", procs=graphics.replace(">7<", ">8<"))),
            ("vram_growth", fixture(used="17", procs=graphics)),
        ):
            n.observe = lambda current=current: [current]
            checks["quiet_denies_" + label] = denied(lambda: n.checked_card(baseline))
            if label != "vram_growth":
                with patch.object(n, "descendant", return_value=False):
                    checks["monitor_denies_" + label] = denied(
                        lambda: n.monitor(baseline, 41)
                    )
        n.observe = lambda **_kw: [fixture(procs=graphics + compute)]
        n.monitor(baseline, 4)
        with patch.object(n, "descendant", return_value=True):
            n.monitor(baseline, 41)
        checks["monitor_allows_static_display_and_owned_compute"] = True

        # Simulate a foreign arrival while a real, CPU-only child sleeps.
        # Only the child started by execute may be signalled.
        fake = n.safe("v7/bin/guard-child")
        n.atom(fake, b"#!/bin/sh\nexec sleep 8\n")
        fake.chmod(0o700)
        stream = io.StringIO(
            "\n".join(
                json.dumps(x)
                for x in [
                    dict(action="acquire", gpu=0, session="test"),
                    dict(action="run", sha256="test", host=False, args=[0] * 8),
                    dict(action="acquire", gpu=0, session="again"),
                    dict(action="release"),
                ]
            )
        )
        output = io.StringIO()
        observations = iter(
            [[baseline]] * 3 + [[fixture(procs=compute)]] + [[baseline]] * 2
        )
        n.observe = lambda **_kw: next(observations)
        with (
            patch.object(n, "compile_source", return_value={"build_id": "guard-child"}),
            patch.object(n, "descendant", return_value=False),
            patch.object(n.sys, "stdin", stream),
            patch.object(n.sys, "stdout", output),
        ):
            start = time.monotonic()
            n.serve()
        replies = [json.loads(s) for s in output.getvalue().splitlines()]
        checks["abort_child_and_release_on_conflict"] = (
            time.monotonic() - start < 5
            and [r["ok"] for r in replies] == [True, False, True, True]
            and "external_busy" in replies[1]["error"]
            and not n.safe("leases/gpu-0.json").exists()
            and json.loads(n.conflict_path(0).read_text())["state"] == "external_busy"
        )
        calls = iter([[fixture()], [fixture(procs=compute)]])
        n.observe = lambda **_kw: next(calls)
        try:
            n.acquire(0, "race")
        except ValueError:
            checks["recheck_inside_lock"] = True
        else:
            checks["recheck_inside_lock"] = False
        n.observe = lambda **_kw: [fixture()]
        first, path, _ = n.acquire(0, "first")
        try:
            try:
                n.acquire(0, "second")
            except BlockingIOError:
                checks["exclusive_flock"] = True
            else:
                checks["exclusive_flock"] = False
        finally:
            path.unlink(missing_ok=True)
            first.close()
        retry, path, _ = n.acquire(0, "retry")
        path.unlink(missing_ok=True)
        retry.close()
        checks["release_then_retry"] = True
        for i, p in enumerate(("../outside", "/absolute", "v7/../../x")):
            try:
                n.safe(p)
            except ValueError:
                checks["reject_outside_path_" + str(i)] = True
            else:
                checks["reject_outside_path_" + str(i)] = False
    if not all(checks.values()):
        raise ValueError(
            "admission controls failed " + str([k for k, v in checks.items() if not v])
        )
    return {
        "scope": "local XML fixtures and actual local kernel flock; no GPU execution",
        "checks": checks,
    }


def supervision_controls(source):
    """Use isolated workers, CPU sleepers and sentinel locks. No real device is visible."""
    import fcntl
    import json
    import os
    import signal
    import subprocess
    import sys
    import tempfile
    import time
    from pathlib import Path

    bootstrap = (
        source.split('if __name__ == "__main__":')[0]
        + """
ROOT = Path.cwd()
PLATFORM = "h20"
safe("leases").mkdir()
card = dict(index=0, uuid="fixture", state="idle", used_mib=0, reserved=False,
            _valid=True, _uid="fixture", _compute_pids=set(), _graphics_pids=set())
observe = lambda **_kw: [card]
enable_fast_poll = lambda c: c
compile_source = lambda *args: {"build_id":"sleep"}
for sig in (signal.SIGHUP, signal.SIGTERM):
    signal.signal(sig, stop)
serve()
"""
    )
    sleeper = """import fcntl, pathlib, time
f = open("sentinel", "a+")
fcntl.flock(f, fcntl.LOCK_EX)
pathlib.Path("ready").touch()
time.sleep(12)
"""
    tests = {"term": signal.SIGTERM, "hangup": signal.SIGHUP}
    if sys.platform == "linux":
        tests["detached_after_exit"] = None
    passed = {}
    for name, sig in tests.items():
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            child = root / "v7/bin/sleep"
            child.parent.mkdir(parents=True)
            child.write_text("#!" + sys.executable + "\n" + sleeper)
            child.chmod(0o700)
            worker = subprocess.Popen(
                [sys.executable, "-I", "-u", "-c", bootstrap],
                cwd=root,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            )
            try:

                def send(req, process=worker):
                    process.stdin.write(json.dumps(req) + "\n")
                    process.stdin.flush()

                send({"action": "acquire", "gpu": 0, "session": "test"})
                if not json.loads(worker.stdout.readline())["ok"]:
                    raise ValueError("fixture lock failed")
                if sig:
                    send(
                        {
                            "action": "run",
                            "sha256": "test",
                            "host": False,
                            "args": [0] * 8,
                        }
                    )
                else:
                    send(
                        {
                            "action": "legacy_h20",
                            "seconds": 4,
                            "command": "setsid ./v7/bin/sleep >/dev/null & while [ ! -f ready ]; do sleep 0.01; done",
                        }
                    )
                deadline = time.monotonic() + 4
                while not (root / "ready").exists():
                    if time.monotonic() > deadline:
                        raise ValueError("fixture child did not start")
                    time.sleep(0.01)
                if sig:
                    worker.send_signal(sig)
                else:
                    reply = json.loads(worker.stdout.readline())
                    if reply.get("error") != "legacy launcher left active children":
                        raise ValueError("escaped legacy child was accepted")
                # Opening the lease must imply that the child has dropped its lock already.
                leasefile = root / "leases/gpu-0.lock"
                marker = root / "sentinel"
                with leasefile.open("a+") as lease, marker.open("a+") as sentinel:
                    while True:
                        try:
                            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() > deadline:
                                raise ValueError("fixture lease leaked")
                            time.sleep(0.01)
                    fcntl.flock(sentinel, fcntl.LOCK_EX | fcntl.LOCK_NB)
                passed[name] = not (root / "leases/gpu-0.json").exists()
            finally:
                worker.stdin.close()
                try:
                    worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
                    raise
                worker.stdout.close()
    if not all(passed.values()):
        raise ValueError("worker supervision failed")
    return passed


def live_guard(platform):
    report = cluster.status(platform)
    tickets = []
    # A probe can race a departing external job. Acquire only the lock and
    # release immediately on success; this check never starts a CUDA process.
    indexes = [
        g["index"]
        for g in report["gpus"]
        if not g["reserved"] and g["state"] in ("external_busy", "telemetry_missing")
    ][:1]
    if not indexes and report.get("reachable") and report.get("telemetry_missing"):
        indexes = [0]
    with cluster.Channel(platform) as link:
        payload = b"AutoOpt isolated transfer round-trip v7\n"
        sha = hashlib.sha256(payload).hexdigest()
        filename = "transport/" + sha
        link.put(filename, payload)
        if link.get(filename) != payload:
            raise ValueError("transfer round-trip failed")
        for index in indexes:
            t = time.monotonic()
            try:
                link.call("acquire", gpu=index, session="admission-observation")
                message = "became admissible before lock; released without execution"
            except cluster.Unavailable as exc:
                message = str(exc)
            tickets.append(
                dict(gpu=index, decision=message, elapsed_s=time.monotonic() - t)
            )
    return {
        "platform": platform,
        "snapshot": report,
        "attempts": tickets,
        "transport_sha256": sha,
        "cuda_processes_started": 0,
    }


def controls():
    save(OUT / "guard-local.json", admission_controls())
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(live_guard, p): p for p in cluster.target_ids()}
        for f in as_completed(futures):
            platform = futures[f]
            try:
                r = f.result()
            except (OSError, RuntimeError, ValueError) as exc:
                r = {"platform": platform, "unavailable": type(exc).__name__}
            save(OUT / "guard-live" / (cluster.label(platform) + ".json"), r)


def check_tasks(platform, partition):
    with cluster.Channel(platform) as link:
        runner = suite.Runner(link)
        for task in suite.TASKS[partition::2]:
            for variant in range(4):
                spec = suite.legal(task, {"kernel": variant})
                sha = hashlib.sha256(suite.source(task, spec)).hexdigest()
                path = (
                    OUT
                    / "builds"
                    / cluster.label(platform)
                    / (task + "-" + str(variant) + ".json")
                )
                if (
                    path.exists()
                    and json.loads(path.read_text()).get("source_sha256") == sha
                ):
                    continue
                try:
                    obs = runner.build(task, spec)
                    save(
                        path,
                        dict(
                            task=task,
                            platform=platform,
                            spec=spec,
                            compiled=True,
                            gpu_executed=False,
                            **obs,
                        ),
                    )
                except RuntimeError as exc:
                    save(
                        path,
                        dict(
                            task=task,
                            platform=platform,
                            spec=spec,
                            compiled=False,
                            error=str(exc),
                        ),
                    )
            for sort in [False, True] if task == "cuda_spmv_csr" else [False]:
                spec = suite.legal(task, {"sort": sort})
                sha = hashlib.sha256(suite.source(task, spec)).hexdigest()
                for level in suite.LEVELS:
                    ticket = "-".join((task, level, "sorted" if sort else "original"))
                    path = OUT / "oracle" / cluster.label(platform) / (ticket + ".json")
                    if path.exists():
                        old = json.loads(path.read_text())
                        if old.get("build", {}).get("source_sha256") == sha and old.get(
                            "workload"
                        ) == suite.workload(task, level):
                            continue
                    try:
                        obs = runner.measure(task, spec, level, ticket, host=True)
                    except RuntimeError as exc:
                        obs = dict(
                            task=task,
                            level=level,
                            correct=False,
                            host_only=True,
                            error=str(exc),
                        )
                    save(path, obs)


def compile_all():
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [
            pool.submit(check_tasks, p, i)
            for p in cluster.target_ids()
            for i in range(2)
        ]
        for job in as_completed(jobs):
            job.result()


def summary():
    def read(path):
        return json.loads(path.read_text())

    snapshots = sorted((OUT / "snapshots").glob("*.json"))
    latest = read(snapshots[-1]) if snapshots else {}
    data = {
        "scope": "Admission and compile/oracle coverage. Timing outcomes are reported separately by the device campaigns.",
        "snapshot_count": len(snapshots),
        "latest": latest,
        "builds": {},
        "oracle": {},
        "guard_checks": {},
        "status_counts_over_polls": {},
    }
    for platform in map(cluster.label, cluster.target_ids()):
        builds = [read(p) for p in sorted((OUT / "builds" / platform).glob("*.json"))]
        oracle = [read(p) for p in sorted((OUT / "oracle" / platform).glob("*.json"))]
        data["builds"][platform] = dict(
            expected=24,
            attempts=len(builds),
            compiled=sum(bool(x.get("compiled")) for x in builds),
            scope="CUDA compilation only; four source algorithms per workload, baseline launch geometry",
        )
        good = [x for x in oracle if x.get("correct") and x.get("host_only")]
        data["oracle"][platform] = dict(
            expected=28,
            attempts=len(oracle),
            passed=len(good),
            elements_checked=sum(x["samples"][0]["elements_checked"] for x in good),
            corruption_controls=sum(
                x["samples"][0]["corruptions_rejected"] for x in good
            ),
            scope="CPU staging and output restoration; reverse-order FP32 checked against FP64, no CUDA execution",
        )
        states = Counter()
        for path in snapshots:
            node = read(path).get(platform)
            if node is None:
                continue
            if not node["gpus"]:
                states[
                    "telemetry_missing" if node.get("reachable") else "unreachable"
                ] += 1
            states.update(g["state"] for g in node["gpus"])
        data["status_counts_over_polls"][platform] = dict(states)
    if (OUT / "guard-local.json").exists():
        data["guard_checks"]["local"] = read(OUT / "guard-local.json")
    data["guard_checks"]["live"] = {
        p.stem: read(p) for p in (OUT / "guard-live").glob("*.json")
    }
    if (OUT / "last-poll.json").exists():
        data["latest_poll_wall_s"] = read(OUT / "last-poll.json")["wall_seconds"]
    save(OUT / "summary.json", data)
    return {
        p: (
            data["builds"][p]["compiled"],
            data["oracle"][p]["passed"],
            latest.get(p, {}).get("idle"),
        )
        for p in map(cluster.label, cluster.target_ids())
    }


def audit():
    """Verify published compiler receipts and CPU controls without a device."""
    from . import exp10_spmv, gpu_records
    from .exp10_cuda_check import run as controller_check
    from .privacy import clean

    supervision = supervision_controls(cluster.worker_source())
    controller = controller_check()
    save(OUT / "controller-check.json", controller)
    guard = json.loads((OUT / "guard-local.json").read_text())["checks"]
    spmv = json.loads((OUT / "spmv/functional-check.json").read_text())["checks"]
    portable = json.loads((OUT.parent / "cuda/portability.json").read_text())
    proposals = {
        (p["task"], p["model"]): p["spec"] for p in portable["proposals"] if "spec" in p
    }
    platforms = set(cluster.ARCHIVE_NODES.values())

    def identity(task, spec):
        return hashlib.sha256(suite.source(task, spec)).hexdigest()

    builds = [json.loads(p.read_text()) for p in (OUT / "builds").glob("*/*.json")]
    oracle = [json.loads(p.read_text()) for p in (OUT / "oracle").glob("*/*.json")]
    expected_builds = {
        (node, task, k) for node in platforms for task in suite.TASKS for k in range(4)
    }
    expected_oracles = {
        (node, task, level, sort)
        for node in platforms
        for task in suite.TASKS
        for level in suite.LEVELS
        for sort in ([False, True] if task == "cuda_spmv_csr" else [False])
    }
    matched_builds = {
        (b["platform"], b["task"], b["spec"]["kernel"])
        for b in builds
        if b["compiled"]
        and not b["gpu_executed"]
        and b["source_sha256"] == identity(b["task"], b["spec"])
    }
    matched_oracles = {
        (o["platform"], o["task"], o["level"], o["spec"]["sort"])
        for o in oracle
        if o["correct"]
        and o["host_only"]
        and o["metric"] is None
        and o["kernel_event_ms"] is None
        and o["build"]["source_sha256"] == identity(o["task"], o["spec"])
        and o["samples"][0]["elements_checked"]
        == suite.workload(o["task"], o["level"])["expected_elements"]
        and o["samples"][0]["corruptions_rejected"] == 2
    }
    matched_proposals = {
        (b["platform"], b["task"], b["model"])
        for b in portable["builds"]
        if b["compiled"]
        and b["build"]["source_sha256"]
        == identity(b["task"], proposals[(b["task"], b["model"])])
    }
    # Scan packed release traces as well as writable JSON, one file at a time.
    platform_ok = privacy_ok = True
    for base in (OUT, OUT.parent / "cuda"):
        for pattern in ("*.json", "*.json.gz"):
            for path in base.rglob(pattern):
                value = gpu_records.read(path)
                platform_ok &= cluster.public(value) == value
                privacy_ok &= clean(value) == value
    csr = {}
    for node in sorted(platforms):
        path = OUT.parent / "cuda" / ("spmv-" + node + ".json")
        if path.exists() or path.with_suffix(".json.gz").exists():
            record = gpu_records.read(path)
            if record["platform"] != node:
                raise ValueError("CSR platform mismatch")
            csr[node] = exp10_spmv.verify(record)

    files = [
        Path(__file__).with_name(n + ".py")
        for n in (
            "cluster_node",
            "remote_cluster",
            "cluster_evidence",
            "exp10_cuda",
            "exp10_cuda_check",
            "exp10_spmv",
        )
    ]
    files.extend(
        suite.ROOT / n
        for n in ("cuda_suite.py", "cuda_suite_driver.cu", "cuda_suite_kernels.cuh")
    )
    checks = {
        "registered_cuda_builds": matched_builds == expected_builds
        and len(builds) == len(expected_builds),
        "cpu_controls": matched_oracles == expected_oracles
        and len(oracle) == len(expected_oracles),
        "model_compile_receipts": bool(proposals)
        and matched_proposals == {(node, *p) for node in platforms for p in proposals},
        "offline_controller": all(controller["checks"].values()),
        "worker_cleanup": all(supervision.values()),
        "admission": all(guard.values()) and guard == admission_controls()["checks"],
        "spmv_decisions": all(spmv.values()),
        "public_platform_values": platform_ok,
        "redaction": privacy_ok
        and all(clean(f.read_text()) == f.read_text() for f in files),
    }
    result = {
        "pass": all(checks.values()),
        "checks": checks,
        "source_builds": len(matched_builds),
        "host_controls": len(matched_oracles),
        "portable_builds": len(matched_proposals),
        "controller_cases": len(controller["checks"]),
        "admission_cases": len(guard),
        "spmv_cases": len(spmv),
        "csr_device_checks": csr,
        "scope": "Compiler identities, CPU and admission controls, offline regressions and replay of available CSR device receipts. Model search and transfer checks are separate.",
    }
    save(OUT / "acceptance.json", result)
    if not result["pass"]:
        raise ValueError(
            "failed checks: " + str([k for k, v in checks.items() if not v])
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("snapshot", "controls", "compile", "summary", "audit")
    )
    args = parser.parse_args()
    if args.action == "snapshot":
        snapshot()
    if args.action == "controls":
        controls()
    if args.action == "compile":
        compile_all()
    print(audit() if args.action == "audit" else summary())
