"""Run fixed operations inside the assigned local or remote work directory."""

import base64
import ctypes
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as xml
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

if __package__:
    from . import gpu_targets


def sha(data):
    return hashlib.sha256(data).hexdigest()


def scalar(value, unit):
    match = re.fullmatch(r"(\d+)\s*" + unit, (value or "").strip())
    return int(match.group(1)) if match else None


IDLE_LIMIT = 300
LEASE_LIMIT = 1
ARCH = "auto"
GPU_INDEX = -1
MINIMUM_BOARD_MIB = None
SHARED_LOCKS = None


_stopping = False
_in_request = False


def stop(signum, frame):
    # An asynchronous exception between Popen and its finally block could
    # abandon the child and drop flock. Defer cancellation to a safe point.
    global _stopping
    _stopping = True
    if not _in_request:
        raise SystemExit(128 + signum)


def check_stop():
    if _stopping:
        raise ValueError("worker shutdown requested")


def conflict_path(index):
    return safe("leases/last-conflict-%d.json" % index)


def inventory(
    platform, xml_bytes, allocation=None, *, idle_limit=None, container=False
):
    """Keep raw UUIDs and process IDs local, exposing only counts and a device hash."""
    root = xml.fromstring(xml_bytes)
    cards = []
    legacy = gpu_targets.LEGACY_ALLOCATION.get(platform, {})
    limit = legacy.get("max_idle_mib", IDLE_LIMIT) if idle_limit is None else idle_limit
    minimum = (
        legacy.get("minimum_board_mib", 0)
        if MINIMUM_BOARD_MIB is None
        else MINIMUM_BOARD_MIB
    )
    for ordinal, gpu in enumerate(root.findall("gpu")):
        # Minor device numbers are not guaranteed to equal nvidia-smi ordinals.
        uid = gpu.findtext("uuid", "")
        product = gpu.findtext("product_name", "")
        memory = scalar(gpu.findtext("fb_memory_usage/used"), "MiB")
        capacity = scalar(gpu.findtext("fb_memory_usage/total"), "MiB")
        util = scalar(gpu.findtext("utilization/gpu_util"), "%")
        listing = gpu.find("processes")
        processes = [] if listing is None else listing.findall("process_info")
        compute, graphics = set(), set()
        listed = (
            listing is not None
            and not (listing.text or "").strip()
            and len(listing) == len(processes)
        )
        source = "smi" if listed else None
        for proc in processes:
            kind = proc.findtext("type", "").strip()
            pid = scalar(proc.findtext("pid"), "")
            if not pid or ("C" not in kind and kind != "G"):
                listed = False
            if "C" in kind:
                compute.add(pid)
            elif kind == "G":
                graphics.add(pid)
        graphics -= compute
        # Some managed allocations omit the XML listing entirely. Require both
        # NVML inventories on the very same UUID before filling that gap.
        scope = None
        listing_by_uuid = (
            allocation.get(uid) if isinstance(allocation, dict) else allocation
        )
        if listing_by_uuid is not None and uid == listing_by_uuid[0]:
            _, nc, ng = listing_by_uuid
            ng = ng - nc
            scope = dict(compute_process_count=len(nc), graphics_process_count=len(ng))
            if listing is None:
                listed, source = True, "nvml"
            elif nc != compute or ng != graphics:
                listed = False
            compute |= nc
            graphics = (graphics | ng) - compute
        mig = gpu.findtext("mig_mode/current_mig", "Disabled") in (
            "Enabled",
            "Enabling",
        )
        virtualization = (
            gpu.findtext("gpu_virtualization_mode/virtualization_mode", "")
            .strip()
            .lower()
        )
        if mig:
            scope_name = "mig"
        elif virtualization in ("vgpu", "virtual gpu", "vgpu guest"):
            scope_name = "vgpu"
        elif container or source == "nvml" or (minimum and (capacity or 0) < minimum):
            scope_name = "container"
        elif virtualization in ("none", "bare metal"):
            scope_name = "bare-metal"
        else:
            scope_name = "unknown"
        # A parent MIG inventory cannot safely lease an individual instance.
        required = (
            bool(product.strip())
            and re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", uid)
            and listed
            and None not in (memory, capacity, util)
            and capacity > 0
            and memory <= capacity
            and util <= 100
            and not mig
        )
        if compute:
            state, why = "external_busy", "external compute context"
        elif not required:
            state, why = (
                "telemetry_missing",
                "incomplete or incompatible nvidia-smi data",
            )
        elif memory >= limit or util != 0:
            state, why = "external_busy", "memory or utilization above admission limit"
        else:
            state, why = "idle", "all admission checks passed"
        cards.append(
            dict(
                index=ordinal,
                name=product or "unknown",
                uuid=sha(uid.encode())[:20] if uid else None,
                capacity_mib=capacity,
                used_mib=memory,
                sm_utilization=util,
                state=state,
                reason=why,
                compute_processes=len(compute) if listed or compute else None,
                graphics_processes=len(graphics) if listed else None,
                process_count=len(compute | graphics) if listed else None,
                process_source=source,
                nvml_visible_scope=scope,
                reserved=False,
                physical_visibility=scope_name == "bare-metal",
                scope=scope_name,
                max_idle_mib=limit,
                _uid=uid,
                _compute_pids=compute,
                _graphics_pids=graphics,
                _valid=bool(required),
            )
        )
    if len({c["_uid"] for c in cards}) != len(cards):
        raise ValueError("ambiguous telemetry")
    declared = root.findtext("attached_gpus")
    if (
        not cards
        or declared is None
        or not declared.isdigit()
        or int(declared) != len(cards)
    ):
        raise ValueError("missing nvidia-smi inventory")
    return cards


@lru_cache(maxsize=1)
def nvml():
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    if lib.nvmlInit_v2() != 0:
        raise ValueError("NVML initialization failed")
    return lib


def allocation_telemetry():
    # The managed node's SMI may omit process lists entirely.
    lib = nvml()
    n = ctypes.c_uint()
    if lib.nvmlDeviceGetCount_v2(ctypes.byref(n)) != 0:
        return {}
    listings = {}
    for index in range(n.value):
        handle = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) != 0:
            continue
        listing = process_lists(lib, handle)
        if listing:
            if listing[0] in listings:
                raise ValueError("duplicate NVML identity")
            listings[listing[0]] = listing
    return listings


def process_lists(lib, handle):
    uid = ctypes.create_string_buffer(96)
    if lib.nvmlDeviceGetUUID(handle, uid, len(uid)) != 0:
        return None

    class Process(ctypes.Structure):
        _fields_ = [
            ("pid", ctypes.c_uint),
            ("used", ctypes.c_ulonglong),
            ("gpu_instance", ctypes.c_uint),
            ("compute_instance", ctypes.c_uint),
        ]

    result = [uid.value.decode("ascii")]
    for kind in ("Compute", "Graphics"):
        fn = getattr(lib, "nvmlDeviceGet" + kind + "RunningProcesses_v3", None)
        records = (Process * 1024)()
        count = ctypes.c_uint(len(records))
        if (
            not fn
            or fn(handle, ctypes.byref(count), records) != 0
            or count.value > len(records)
        ):
            return None
        pids = {r.pid for r in records[: count.value]}
        if 0 in pids:
            return None
        result.append(pids)
    return result


class MemoryV2(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint)] + [
        (field, ctypes.c_ulonglong) for field in ("total", "reserved", "free", "used")
    ]


def poll_nvml(card):
    """Read the leased ordinal directly so full-server SMI latency cannot hide a new tenant."""
    lib = nvml()
    handle = ctypes.c_void_p()
    memory = MemoryV2(version=(2 << 24) | ctypes.sizeof(MemoryV2))
    util = (ctypes.c_uint * 2)()
    if (
        lib.nvmlDeviceGetHandleByIndex_v2(card["index"], ctypes.byref(handle))
        or lib.nvmlDeviceGetMemoryInfo_v2(handle, ctypes.byref(memory))
        or lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util))
    ):
        raise ValueError("incomplete NVML telemetry")
    listing = process_lists(lib, handle)
    if not listing or listing[0] != card["_uid"]:
        raise ValueError("missing process telemetry or device identity drift")
    _, compute, graphics = listing
    graphics -= compute
    mib = 1 << 20
    used = memory.used // mib
    if (
        memory.total // mib != card["capacity_mib"]
        or memory.used > memory.total
        or util[0] > 100
    ):
        raise ValueError("invalid device telemetry")
    idle = not compute and used < IDLE_LIMIT and util[0] == 0
    scope = dict(
        compute_process_count=len(compute), graphics_process_count=len(graphics)
    )
    return dict(
        card,
        used_mib=used,
        sm_utilization=util[0],
        process_source="nvml",
        process_count=len(compute | graphics),
        compute_processes=len(compute),
        graphics_processes=len(graphics),
        nvml_visible_scope=scope,
        state="idle" if idle else "external_busy",
        reason="all admission checks passed" if idle else "GPU activity",
        _compute_pids=compute,
        _graphics_pids=graphics,
        _poll_nvml=True,
    )


def fresh(card):
    if card.get("_poll_nvml"):
        return poll_nvml(card)
    return observe()[card["index"]]


def enable_fast_poll(card):
    # Use direct device queries only after calibrating to the SMI snapshot.
    # Drivers can round used bytes differently by one MiB. Subsequent checks
    # compare like with like. A failed poll during a run always aborts.
    try:
        sample = poll_nvml(card)
    except (OSError, AttributeError, ValueError):
        return card
    if (
        sample["state"] != "idle"
        or sample["_graphics_pids"] != card["_graphics_pids"]
        or abs(sample["used_mib"] - card["used_mib"]) > 1
    ):
        raise ValueError("external_busy or inconsistent NVML telemetry")
    return sample


def observe(timeout=6):
    def smi(*args):
        return subprocess.run(
            ["nvidia-smi", *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout,
        ).stdout

    try:
        raw = smi("-q", "-x")
        allocation = None
        if MINIMUM_BOARD_MIB or any(
            device.find("processes") is None
            for device in xml.fromstring(raw).findall("gpu")
        ):
            try:
                allocation = allocation_telemetry()
            except (OSError, AttributeError, ValueError):
                pass
        container = (
            Path("/.dockerenv").exists()
            or Path("/run/.containerenv").exists()
            or bool(os.environ.get("NVIDIA_VISIBLE_DEVICES"))
        )
        cards = inventory(
            PLATFORM, raw, allocation, container=container, idle_limit=IDLE_LIMIT
        )
        # Match SMI's two views by physical ordinal and UUID. On older drivers
        # the CUDA Driver API can supply capability if the CSV field is absent.
        try:
            rows = gpu_targets.parse_csv(
                smi("--query-gpu=" + gpu_targets.QUERY, "--format=csv,noheader,nounits")
            )
        except subprocess.CalledProcessError:
            lines = smi("--query-gpu=index,uuid", "--format=csv,noheader,nounits")
            rows = []
            for line in lines.splitlines():
                idx, uid = line.split(",")
                rows.append(dict(index=int(idx), uuid=uid.strip()))
        if [(r["index"], r["uuid"]) for r in rows] != [
            (c["index"], c["_uid"]) for c in cards
        ]:
            raise ValueError("ambiguous physical GPU ordinals")
        properties = gpu_targets.driver_properties()
        for card, row in zip(cards, rows):
            props = properties.get(card["_uid"], {})
            arch = row.get("arch") or props.get("arch")
            visible = "CUDA_VISIBLE_DEVICES" not in os.environ or bool(props)
            consistent = not (props.get("arch") and props["arch"] != arch)
            if "total" in row:
                consistent &= (
                    row["name"] == card["name"]
                    and row["total"] == card["capacity_mib"]
                    and row["used"] is not None
                    and row["utilization"] is not None
                )
                if (
                    consistent
                    and card["state"] == "idle"
                    and (row["used"] >= IDLE_LIMIT or row["utilization"] != 0)
                ):
                    card.update(
                        state="external_busy", reason="GPU activity during discovery"
                    )
            if not visible or not consistent or not arch:
                card["_valid"] = False
                if card["state"] != "external_busy":
                    card.update(
                        state="telemetry_missing",
                        reason="inconsistent or incomplete device identity",
                    )
            if ARCH != "auto":
                if ARCH.rstrip("a") != arch:
                    card["_valid"] = False
                    if card["state"] != "external_busy":
                        card.update(
                            state="telemetry_missing",
                            reason="outside the configured architecture",
                        )
                else:
                    arch = ARCH
            selected = GPU_INDEX in (-1, card["index"]) and (
                ARCH == "auto" or arch == ARCH
            )
            card.update(
                selected=selected,
                arch=arch,
                family=gpu_targets.FAMILY.get(arch, "NVIDIA"),
                l2_bytes=props.get("l2_bytes"),
                shared_memory_per_block_bytes=props.get(
                    "shared_memory_per_block_bytes"
                ),
            )
        return cards
    except (ValueError, xml.ParseError, subprocess.SubprocessError, OSError):
        raise ValueError("nvidia-smi telemetry unavailable") from None


def admission_inventory():
    # Discovery may take longer on a busy host. Monitoring keeps its short deadline.
    return observe(timeout=25)


def public(card):
    return {k: v for k, v in card.items() if not k.startswith("_")}


def safe(relative):
    if not isinstance(relative, str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", relative
    ):
        raise ValueError("invalid relative path")
    if set(relative.split("/")) & {".", ".."}:
        raise ValueError("invalid relative path")
    p = ROOT / relative
    if p.resolve() != p:
        raise ValueError("linked paths disallowed")
    return p


def atom(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


def lock_path(index):
    return safe("leases/gpu-%d.lock" % index)


def device_locks(stack, card):
    # Keep the original ordinal lock for older workers. UUID coordination also
    # covers two aliases, different work directories and reordered inventories.
    paths = [lock_path(card["index"])]
    if SHARED_LOCKS is not None:
        paths.append(SHARED_LOCKS / ("gpu-" + card["uuid"] + ".lock"))
    for path in paths:
        handle = stack.enter_context(path.open("a+"))
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def inspect():
    report = dict(
        node=LABEL,
        platform=PLATFORM,
        arch=ARCH,
        available=True,
        time=time.time(),
        idle=[],
        gpus=[],
        leases=[],
        lease_limit=LEASE_LIMIT,
    )
    try:
        cards = admission_inventory()
    except ValueError:
        report.update(
            available=False,
            reason="nvidia-smi telemetry unavailable",
            telemetry_missing=True,
            reachable=True,
        )
        return report
    arches = {card["arch"] for card in cards if card.get("arch")}
    if len(arches) == 1:
        report["arch"] = next(iter(arches))
    for card in cards:
        card["compiler"] = gpu_targets.compilation(NVCC, card.get("arch"))
        idx = card["index"]
        with ExitStack() as stack:
            try:
                device_locks(stack, card)
            except BlockingIOError:
                session = "occupied"
                receipt = safe("leases/gpu-%d.json" % idx)
                try:
                    value = json.loads(receipt.read_text()).get("session_id", "")
                    if re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", value):
                        session = value
                except (OSError, ValueError):
                    pass
                report["leases"].append(dict(gpu=idx, session_id=session))
                card.update(
                    state="leased",
                    reason="exclusive AutoOpt lock held",
                    session_id=session,
                )
        try:
            event = json.loads(conflict_path(idx).read_text())
            if event["uuid"] == card["uuid"]:
                card["last_conflict"] = {
                    "state": "external_busy",
                    "time": float(event["time"]),
                }
        except (OSError, KeyError, TypeError, ValueError):
            pass
        if card["state"] == "idle" and card["selected"]:
            report["idle"].append(idx)
        report["gpus"].append(public(card))
    report["reachable"] = True
    return report


def eligible(index):
    cards = admission_inventory()
    if index < 0 or index >= len(cards):
        raise ValueError("GPU absent")
    card = cards[index]
    if not card.get("selected", True):
        raise ValueError("device outside configured target")
    if card["state"] != "idle" or card["reserved"]:
        raise ValueError("admission denied: " + card["state"])
    return card


def reserve_slot(locks, root):
    # Aliases can request different limits. Honor the tightest limit among
    # active leases. A closed descriptor releases its seat even after a crash.
    with (root / "admission.lock").open("a+") as admission:
        fcntl.flock(admission, fcntl.LOCK_EX)
        active = 0
        limit = LEASE_LIMIT
        free = None
        for path in root.glob("slot-*.lock"):
            with path.open("r") as seat:
                try:
                    fcntl.flock(seat, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    active += 1
                    # A legacy slot file has no stored limit.
                    previous = seat.read().strip()
                    if previous:
                        limit = min(limit, int(previous))
                else:
                    free = path
        if active >= limit:
            raise BlockingIOError("host lease limit reached")
        if free is None:
            index = 0
            while (root / f"slot-{index}.lock").exists():
                index += 1
            free = root / f"slot-{index}.lock"
        seat = locks.enter_context(free.open("a+"))
        fcntl.flock(seat, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seat.truncate(0)
        seat.write(str(LEASE_LIMIT))
        seat.flush()


def acquire(index, session):
    if type(index) is not int or index < 0:
        raise ValueError("invalid GPU ordinal")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", session):
        raise ValueError("invalid session")
    before = enable_fast_poll(eligible(index))
    locks = ExitStack()
    try:
        device_locks(locks, before)
        reserve_slot(locks, safe("leases"))
        if SHARED_LOCKS is not None and SHARED_LOCKS != safe("leases"):
            reserve_slot(locks, SHARED_LOCKS)
        after = fresh(before)
        check_quiet(before, after)
        if after["state"] != "idle":
            raise ValueError("admission denied: " + after["state"])
        receipt = safe("leases/gpu-%d.json" % index)
        atom(
            receipt,
            json.dumps(
                dict(gpu=index, session_id=session, expires_at=time.time() + 86400)
            ).encode(),
        )
        return locks, receipt, after
    except BaseException:
        locks.close()
        raise


def environment():
    cache = safe("v7/tmp")
    cache.mkdir(parents=True, exist_ok=True)
    return dict(
        os.environ,
        TMPDIR=str(cache),
        CUDA_CACHE_PATH=str(cache / "cuda-cache"),
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )


def compile_source(source_hash, host=False, arch=None):
    if not re.fullmatch(r"[0-9a-f]{64}", source_hash):
        raise ValueError("invalid source digest")
    src = safe("v7/sources/" + source_hash + ".cu")
    if sha(src.read_bytes()) != source_hash:
        raise ValueError("source identity drift")
    compiler = "g++" if host else NVCC
    env = environment()
    version = subprocess.run(
        [compiler, "--version"], env=env, capture_output=True, timeout=10, check=True
    ).stdout.decode()
    flags = ["-O3", "-std=c++17"]
    if host:
        flags += ["-x", "c++", "-DHOST_ONLY"]
    else:
        if not arch and ARCH != "auto":
            arch = ARCH
        if not arch:
            arches = {
                c["arch"]
                for c in admission_inventory()
                if c["_valid"] and c["selected"]
            }
            if len(arches) != 1:
                raise ValueError("select a device architecture before compiling")
            arch = arches.pop()
        flags += gpu_targets.compiler_plan(
            arch, *gpu_targets.toolkit_targets(compiler)
        )["flags"]
    ident = sha(json.dumps([source_hash, flags, version]).encode())
    path = safe("v7/bin/" + ident)
    path.parent.mkdir(parents=True, exist_ok=True)
    with safe("v7/bin/" + ident + ".lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        cached = path.is_file()
        started = time.monotonic()
        if not cached:
            target = path.with_suffix(".partial")
            p = subprocess.run(
                [compiler, *flags, str(src), "-o", str(target)],
                env=env,
                capture_output=True,
                timeout=140,
            )
            if p.returncode:
                # Only the controlled compiler source and messages are relevant.
                message = p.stderr.decode(errors="replace").replace(str(ROOT), "[work]")
                raise ValueError("compiler rejected source: " + message[:600])
            os.replace(target, path)
        return dict(
            build_id=ident,
            source_sha256=source_hash,
            binary_sha256=sha(path.read_bytes()),
            cached=cached,
            compile_wall_s=time.monotonic() - started,
            flags=flags,
            host_only=host,
            compiler_version=version.strip().splitlines()[-1][:120],
        )


def check_quiet(baseline, current):
    if not current["_valid"] or current["_uid"] != baseline["_uid"]:
        raise ValueError("external_busy or incomplete telemetry")
    if (
        current["_compute_pids"]
        or current["_graphics_pids"] - baseline["_graphics_pids"]
        or current["used_mib"] > baseline["used_mib"]
    ):
        raise ValueError("external_busy: context or memory changed")


def checked_card(card):
    # Only utilization may need time to settle after our own process exits.
    for attempt in range(12):
        current = fresh(card)
        check_quiet(card, current)
        if current["state"] == "idle":
            return current
        time.sleep(0.2)
    raise ValueError("external_busy or incomplete telemetry")


def monitor(before, owner):
    current = fresh(before)
    if not current["_valid"] or current["_uid"] != before["_uid"]:
        raise ValueError("external_busy or incomplete telemetry")
    candidates = current["_compute_pids"] | (
        current["_graphics_pids"] - before["_graphics_pids"]
    )
    if any(pid != owner and not descendant(pid, owner) for pid in candidates):
        raise ValueError("external_busy: new external GPU context")


def execute(req, card):
    build = compile_source(
        req["sha256"], req["host"], card.get("arch") if card else req.get("arch")
    )
    cmd = [str(safe("v7/bin/" + build["build_id"]))]
    if len(req["args"]) != 8 or any(
        type(x) is not int or x < 0 or x > 1000000 for x in req["args"]
    ):
        raise ValueError("invalid runner arguments")
    cmd.extend(map(str, req["args"]))
    env = environment()
    before = None
    if not req["host"]:
        if card is None:
            raise ValueError("active GPU lease required")
        before = checked_card(card)
        # Bind by the UUID freshly resolved for the admitted ordinal. This
        # avoids remapping an SMI ordinal onto another GPU in CUDA's ordering.
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=card["_uid"])
    check_stop()
    start = time.monotonic()
    child = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    polls = 0
    try:
        while True:
            check_stop()
            try:
                data, err = child.communicate(
                    timeout=0.05 if before and before.get("_poll_nvml") else 0.20
                )
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() - start > 120:
                    raise ValueError("bounded child timed out")
                if not req["host"]:
                    polls += 1
                    monitor(before, child.pid)
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    check_stop()
    if child.returncode:
        raise ValueError(
            "workload failed: "
            + err.decode(errors="replace")[-320:].replace(str(ROOT), "[work]")
        )
    wall = time.monotonic() - start
    after = checked_card(before) if not req["host"] else None
    return dict(
        samples=[json.loads(v) for v in data.splitlines()],
        build=build,
        host_wall_s=wall,
        admission_before=public(before) if before else None,
        admission_after=public(after) if after else None,
        monitor_polls=polls,
    )


def timed_block(req, card):
    """Persist only complete, uninterrupted ABBA blocks as reusable receipts."""
    if card is None:
        raise ValueError("active GPU lease required")
    arms = req["arms"]
    if (
        len(arms) != 4
        or arms[0] != arms[3]
        or arms[1] != arms[2]
        or any(a["host"] for a in arms)
    ):
        raise ValueError("a timed block requires symmetric device arms")
    builds = [compile_source(a["sha256"], False, card.get("arch")) for a in arms[:2]]
    fingerprint = sha(
        json.dumps(
            [req["ticket"], card["uuid"], arms, [b["build_id"] for b in builds]],
            sort_keys=True,
        ).encode()
    )
    path = safe("v7/timing/" + fingerprint + ".json")
    if path.exists():
        block = json.loads(path.read_text())
        if len(block["records"]) != 4:
            raise ValueError("incomplete saved block")
        block["recovered"] = True
        return block
    attempt = "%d" % time.time_ns()
    partial = safe("v7/timing/partial/" + fingerprint + "-" + attempt + ".json")
    result = {"id": fingerprint, "attempt": attempt, "records": [], "recovered": False}
    for arm in arms:
        result["records"].append(execute(arm, card))
        atom(partial, json.dumps(result, allow_nan=False).encode())
    os.replace(partial, path)
    return result


def descendant(pid, owner):
    # Traverse outwards from our own launcher. Never query a foreign PID,
    # inspect command lines or use telemetry as a signal target.
    pending = [owner]
    seen = set()
    while pending:
        parent = pending.pop()
        if parent == pid:
            return True
        if parent in seen:
            continue
        seen.add(parent)
        for children in Path("/proc/%d/task" % parent).glob("*/children"):
            try:
                pending.extend(map(int, children.read_text().split()))
            except FileNotFoundError:
                continue
    return False


def own_children():
    # The SSH worker runs one command at a time on its main Linux thread.
    return [int(x) for x in Path("/proc/thread-self/children").read_text().split()]


def reap_legacy():
    # PR_SET_CHILD_SUBREAPER adopts grandchildren even if a launcher exits
    # or starts a detached session. Only signal unreaped direct children.
    # waitpid confirms parentage and no competing thread can recycle the PID.
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid:
            continue
        for child in own_children():
            try:
                if os.waitpid(child, os.WNOHANG)[0] == 0:
                    os.kill(child, signal.SIGKILL)
            except (ChildProcessError, ProcessLookupError):
                continue
        time.sleep(0.01)


def legacy_h20(req, card):
    """Run one trusted legacy adapter command inside the same locked SSH session."""
    if PLATFORM != "h20" or card is None:
        raise ValueError("H20 lease required")
    before = checked_card(card)
    env = environment()
    env.update(CUDA_VISIBLE_DEVICES=card["_uid"], CUDA_DEVICE_ORDER="PCI_BUS_ID")
    deadline = time.monotonic() + min(86400, float(req["seconds"]))
    if own_children() or ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:
        raise ValueError("legacy child supervision unavailable")
    check_stop()
    link = subprocess.Popen(
        ["/bin/sh", "-c", req["command"]],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        while True:
            check_stop()
            try:
                data, _ = link.communicate(
                    timeout=0.05 if before.get("_poll_nvml") else 0.25
                )
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    raise ValueError("legacy workload timeout")
                monitor(before, os.getpid())
        if own_children():
            raise ValueError("legacy launcher left active children")
    finally:
        if link.poll() is None:
            link.kill()
            link.wait()
        reap_legacy()
    check_stop()
    if link.returncode:
        raise ValueError("legacy adapter failed with status %d" % link.returncode)
    checked_card(before)
    return data.decode(errors="replace").replace(card["_uid"], str(card["index"]))


def handle(req, card):
    action = req["action"]
    if action == "status":
        return inspect()
    if action == "journal":
        fingerprint = req.get("fingerprint")
        if not isinstance(fingerprint, str) or not re.fullmatch(
            r"[0-9a-f]{64}", fingerprint
        ):
            raise ValueError("invalid timing fingerprint")
        root = safe("v7/timing")
        partial = safe("v7/timing/partial")
        return {
            "complete": (root / (fingerprint + ".json")).exists(),
            "partial": sum(1 for _ in partial.glob(fingerprint + "-*.json")),
        }
    if action == "block":
        return timed_block(req, card)
    if action == "legacy_h20":
        return legacy_h20(req, card)
    if action in ("put", "get"):
        path = safe("v7/" + req["path"])
        if action == "put":
            binary = base64.b64decode(req["data"], validate=True)
            if sha(binary) != req["sha256"]:
                raise ValueError("upload checksum mismatch")
            if path.exists() and sha(path.read_bytes()) != req["sha256"]:
                raise ValueError("immutable transfer collision")
            if not path.exists():
                atom(path, binary)
        content = path.read_bytes()
        result = {"sha256": sha(content), "size": len(content)}
        if action == "get":
            result["data"] = base64.b64encode(content).decode("ascii")
        return result
    if action == "compile":
        return compile_source(
            req["sha256"], req["host"], card.get("arch") if card else req.get("arch")
        )
    if action == "run":
        return execute(req, card)
    raise ValueError("unknown operation")


def serve():
    global _in_request
    lease = None
    card = None

    def release():
        nonlocal lease, card
        if lease:
            try:
                receipt.unlink(missing_ok=True)
            finally:
                lease.close()
                lease = card = None

    try:
        for line in sys.stdin:
            _in_request = True
            try:
                check_stop()
                req = json.loads(line)
                if req["action"] == "acquire":
                    if lease:
                        raise ValueError("session already holds a GPU")
                    lease, receipt, card = acquire(req["gpu"], req["session"])
                    result = public(card)
                elif req["action"] == "release":
                    release()
                    result = True
                else:
                    result = handle(req, card)
                response = {"ok": True, "data": result}
            except BlockingIOError:
                response = {"ok": False, "error": "exclusive resource already leased"}
            except (
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                OSError,
                subprocess.SubprocessError,
            ) as exc:
                response = {
                    "ok": False,
                    "error": str(exc)[:680]
                    if isinstance(exc, ValueError)
                    else type(exc).__name__,
                }
            if not response["ok"]:
                if card and response["error"].startswith("external_busy:"):
                    atom(
                        conflict_path(card["index"]),
                        json.dumps(
                            {
                                "state": "external_busy",
                                "uuid": card["uuid"],
                                "time": time.time(),
                            }
                        ).encode(),
                    )
                release()
            _in_request = False
            if _stopping:
                return
            print(json.dumps(response, allow_nan=False), flush=True)
    finally:
        _in_request = True
        try:
            release()
        finally:
            _in_request = False


if __name__ == "__main__":
    PLATFORM, LABEL, ARCH, NVCC = sys.argv[1:5]
    os.umask(0o077)
    work = Path(sys.argv[5]).expanduser()
    IDLE_LIMIT, LEASE_LIMIT, GPU_INDEX, MINIMUM_BOARD_MIB = map(int, sys.argv[6:10])
    if work.is_symlink():
        raise ValueError("linked work directory disallowed")
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    ROOT = Path.cwd()
    NVCC = str(Path(NVCC).expanduser())
    if (
        NVCC == "nvcc"
        and not shutil.which(NVCC)
        and Path("/usr/local/cuda/bin/nvcc").is_file()
    ):
        NVCC = "/usr/local/cuda/bin/nvcc"
    cache_root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    SHARED_LOCKS = cache_root / "autoopt/leases"
    SHARED_LOCKS.mkdir(parents=True, exist_ok=True)
    safe("leases").mkdir(exist_ok=True)
    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    serve()
