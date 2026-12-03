"""Local and SSH worker channels with the same telemetry and lease protocol."""

import base64
import hashlib
import json
import os
import re
import selectors
import shlex
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from . import gpu_targets, remote_h20
from .schemas import name

# The original aliases remain explicit entry points and stable archive keys.
# New checkouts discover only the local target until the user configures others.
LEGACY = {
    "rtx3090": dict(
        node="ampere-rtx3090",
        host="rtx3090",
        nvcc="/usr/local/cuda/bin/nvcc",
        work_dir="~/autoopt_3090_work",
        max_leased_gpus=4,
    ),
    "a100": dict(
        node="ampere-a100-40g",
        host="a100",
        nvcc="/usr/local/cuda-12.4/bin/nvcc",
        work_dir="~/autoopt_a100_work",
        max_leased_gpus=2,
    ),
    "h20": dict(
        node="hopper-h20",
        work_dir=remote_h20.WORK,
        **gpu_targets.LEGACY_ALLOCATION["h20"],
        private_connection=True,
        optional=True,
    ),
}
ARCHIVE_NODES = {key: row["node"] for key, row in LEGACY.items()}


class Unavailable(RuntimeError):
    pass


def _registry():
    explicit = os.environ.get("AUTOOPT_TARGETS_FILE")
    path = Path(explicit or "~/.config/autoopt/targets.json").expanduser()
    if not explicit and not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError("cannot read the GPU target configuration") from None
    if isinstance(data, dict):
        data = data.get("targets", data)
    if not isinstance(data, dict):
        raise ValueError("expected a mapping of target IDs to configurations")
    for key, value in data.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,47}", key) or not isinstance(
            value, dict
        ):
            raise ValueError("invalid GPU target entry")
        if key in ARCHIVE_NODES.values():
            raise ValueError("reserved archive ID")
        if set(value) - {
            "host",
            "mode",
            "arch",
            "work_dir",
            "nvcc",
            "max_idle_mib",
            "max_leased_gpus",
            "optional",
            "gpu",
        }:
            raise ValueError("unknown GPU target setting")
    return data


def config(platform):
    registered = _registry()
    if platform not in registered and platform not in LEGACY and platform != "local":
        raise ValueError("unknown GPU target")
    row = registered.get(platform, LEGACY.get(platform, {}))
    target = dict(
        node=platform,
        mode="local" if platform == "local" else "ssh",
        work_dir="~/.cache/autoopt/worker",
        nvcc="nvcc",
        arch="auto",
        max_idle_mib=300,
        max_leased_gpus=1,
        optional=False,
        gpu=None,
    )
    target.update(row)
    target["node"] = ARCHIVE_NODES.get(platform, platform)
    if target["mode"] not in ("local", "ssh") or (
        platform == "local" and target["mode"] != "local"
    ):
        raise ValueError("invalid GPU transport")
    if target["mode"] == "ssh" and not target.get("private_connection"):
        host = target.get("host")
        if not isinstance(host, str) or not re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.:@-]*", host
        ):
            raise ValueError("an SSH target requires a host or SSH alias")
    for field in ("nvcc", "work_dir"):
        value = target[field]
        if (
            not isinstance(value, str)
            or not value.strip()
            or any(ord(ch) < 32 for ch in value)
        ):
            raise ValueError("invalid GPU worker path")
    for field in ("max_idle_mib", "max_leased_gpus"):
        if type(target[field]) is not int or target[field] <= 0:
            raise ValueError("GPU admission limits must be positive integers")
    if target["gpu"] is not None and (
        type(target["gpu"]) is not int or target["gpu"] < 0
    ):
        raise ValueError("GPU ordinal must be a nonnegative integer")
    if type(target["optional"]) is not bool:
        raise ValueError("optional must be a boolean")
    if target["arch"] != "auto":
        target["arch"] = gpu_targets.architecture(target["arch"])
    return target


def target_ids():
    explicit = _registry()
    if (
        not explicit
        and remote_h20.CONFIG.is_file()
        and "AUTOOPT_TARGETS_FILE" not in os.environ
    ):
        return list(LEGACY)
    return list(dict.fromkeys(["local", *explicit]))


def targets():
    """Return public settings without disclosing hosts or filesystem paths."""
    keys = dict.fromkeys(["local", *target_ids()])
    fields = ("mode", "arch", "gpu", "max_idle_mib", "max_leased_gpus")
    result = []
    for key in keys:
        row = config(key)
        result.append(dict(id=key, **{k: row[k] for k in fields}))
    return result


def worker_source():
    # Ship both modules through the isolated Python interpreter. This also
    # works on nodes without a shared checkout or an SFTP subsystem.
    helpers = Path(gpu_targets.__file__).read_text(encoding="utf-8")
    worker = Path(__file__).with_name("cluster_node.py").read_text(encoding="utf-8")
    return (
        "import types\n"
        "gpu_targets = types.ModuleType('gpu_targets')\n"
        f"exec({helpers!r}, gpu_targets.__dict__)\n" + worker
    )


def _command(platform):
    row = config(platform)
    command = [
        "python3",
        "-I",
        "-u",
        "-c",
        worker_source(),
        platform,
        row["node"],
        row["arch"],
        row["nvcc"],
        row["work_dir"],
        str(row["max_idle_mib"]),
        str(row["max_leased_gpus"]),
        str(row["gpu"] if row["gpu"] is not None else -1),
        str(row.get("minimum_board_mib", 0)),
    ]
    if row["mode"] == "local":
        command[0] = sys.executable
        return command
    if row.get("private_connection"):
        options, host = remote_h20.connection()
    else:
        host = row["host"]
        options = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=7",
            "-o",
            "ServerAliveInterval=5",
            "-o",
            "ServerAliveCountMax=2",
        ]
    return [*options, host, shlex.join(command)]


class Channel:
    """The worker holding the lock runs each timed arm."""

    def __init__(self, platform):
        self.platform = platform
        self.proc = None
        self.card = None

    def __enter__(self):
        try:
            self.proc = subprocess.Popen(
                _command(self.platform),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, remote_h20.RemoteUnavailable) as exc:
            raise Unavailable("worker configuration or transport unavailable") from exc
        return self

    def __exit__(self, *exc):
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=150)
        self.proc.stdout.close()
        self.proc = None

    def call(self, action, timeout=26, **fields):
        if action == "acquire" and timeout == 26:
            timeout = 120
        if self.proc is None:
            raise Unavailable("closed cluster session")
        try:
            self.proc.stdin.write(
                json.dumps(dict(action=action, **fields), allow_nan=False).encode()
                + b"\n"
            )
            self.proc.stdin.flush()
            end = time.monotonic() + timeout
            data = bytearray()
            with selectors.DefaultSelector() as selector:
                selector.register(self.proc.stdout, selectors.EVENT_READ)
                while not data.endswith(b"\n"):
                    if not selector.select(max(0, end - time.monotonic())):
                        raise Unavailable("cluster RPC timeout")
                    chunk = os.read(self.proc.stdout.fileno(), 65536)
                    if not chunk:
                        raise Unavailable(
                            "worker unavailable or cluster session closed"
                        )
                    data.extend(chunk)
            reply = json.loads(data)
        except (OSError, ValueError):
            raise Unavailable(
                "invalid cluster response or unavailable worker channel"
            ) from None
        if not reply["ok"]:
            self.card = None
            error = reply["error"]
            # A driver initialization failure can affect every binary on an
            # otherwise idle card. Preserve the slot and re-admit on resume.
            if error.strip() == "workload failed: initialization error":
                raise Unavailable("CUDA initialization unavailable")
            if error.startswith(
                (
                    "compiler rejected source",
                    "workload failed",
                    "bounded child timed out",
                )
            ):
                raise ValueError(error)
            raise Unavailable(error)
        if action in ("acquire", "release"):
            self.card = reply["data"] if action == "acquire" else None
        return reply["data"]

    def put(self, path, content):
        sha = hashlib.sha256(content).hexdigest()
        result = self.call(
            "put",
            timeout=90,
            path=str(path),
            sha256=sha,
            data=base64.b64encode(content).decode("ascii"),
        )
        if result["sha256"] != sha:
            raise Unavailable("remote upload checksum mismatch")
        return result

    def get(self, path):
        result = self.call("get", timeout=90, path=str(path))
        content = base64.b64decode(result["data"], validate=True)
        if result["sha256"] != hashlib.sha256(content).hexdigest():
            raise Unavailable("download checksum mismatch")
        return content


def label(platform):
    return ARCHIVE_NODES.get(platform, platform)


def public(value):
    if isinstance(value, dict):
        return {public(k): public(v) for k, v in value.items()}
    if isinstance(value, list):
        return [public(v) for v in value]
    return label(value) if isinstance(value, str) and value in ARCHIVE_NODES else value


def get_public(platform):
    return public(status(platform))


def public_statuses():
    ids = [entry["id"] for entry in targets()]
    with ThreadPoolExecutor(max_workers=len(ids)) as pool:
        return dict(zip(ids, pool.map(get_public, ids)))


def push(platform, local, remote):
    with Channel(platform) as link:
        return link.put(remote, Path(local).read_bytes())


def pull(platform, remote, local):
    with Channel(platform) as link:
        data = link.get(remote)
    path = Path(local)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
    os.replace(stream.name, path)
    return hashlib.sha256(data).hexdigest()


def status(platform="local"):
    row = config(platform)
    try:
        with Channel(platform) as link:
            return dict(link.call("status", timeout=75), mode=row["mode"])
    except (OSError, RuntimeError, ValueError):
        return dict(
            node=row["node"],
            mode=row["mode"],
            platform=platform,
            arch=row["arch"],
            available=False,
            reachable=False,
            reason="worker or telemetry unavailable",
            gpus=[],
            leases=[],
            idle=[],
            time=time.time(),
        )


def selected_cards(state, gpu=None, *, idle=True):
    """Return devices that can compile a workload on the requested target."""
    return [
        card
        for card in state["gpus"]
        if (gpu is None or card["index"] == gpu)
        and (not idle or card["index"] in state["idle"])
        and card.get("selected", True)
        and card.get("arch")
        and card.get("compiler", {}).get("mode") != "unavailable"
    ]


def statuses():
    ids = target_ids()
    with ThreadPoolExecutor(max_workers=len(ids)) as pool:
        return dict(zip(ids, pool.map(status, ids)))


@contextmanager
def lease(platform, gpu, session):
    if type(gpu) is not int or gpu < 0:
        raise Unavailable("invalid GPU ordinal")
    with Channel(platform) as link:
        link.card = link.call("acquire", gpu=gpu, session=name(session))
        yield link
