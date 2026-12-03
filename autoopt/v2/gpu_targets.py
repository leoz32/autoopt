"""Discover NVIDIA devices by UUID and select a compatible CUDA compiler target.

This module travels with the worker. It uses only Python's standard library and
the driver and toolkit installed on the selected machine.
"""

import csv
import ctypes
import re
import subprocess
import uuid
from functools import lru_cache

# The legacy allocation can expose only part of a board, even when the
# driver reports virtualization as disabled. This lower bound qualifies
# visibility metadata only. It never controls admission or compilation.
LEGACY_ALLOCATION = {"h20": dict(max_idle_mib=500, minimum_board_mib=128 * 1024)}

CATALOG = [
    dict(family="Volta", architectures=["sm_70"], examples=["V100"]),
    dict(family="Turing", architectures=["sm_75"], examples=["T4", "RTX 2080 Ti"]),
    dict(
        family="Ampere",
        architectures=["sm_80", "sm_86"],
        examples=["A100", "A40", "A10", "RTX 3080", "RTX 3090"],
    ),
    dict(
        family="Ada Lovelace",
        architectures=["sm_89"],
        examples=["RTX 4090", "RTX 4080", "L40S", "L4"],
    ),
    dict(family="Hopper", architectures=["sm_90", "sm_90a"], examples=["H100", "H200"]),
    dict(
        family="Blackwell",
        architectures=["sm_100", "sm_120"],
        examples=["B100", "B200", "RTX 5090"],
    ),
]
FAMILY = {arch: row["family"] for row in CATALOG for arch in row["architectures"]}
QUERY = "index,uuid,name,compute_cap,memory.total,memory.used,utilization.gpu"


def architecture(capability):
    """Convert the reported major and minor numbers without float rounding."""
    value = str(capability).strip()
    if re.fullmatch(r"sm_[1-9]\d{1,2}a?", value):
        return value
    match = re.fullmatch(r"([1-9]\d?)\.(\d)", value)
    if not match:
        raise ValueError("invalid CUDA compute capability")
    return "sm_" + "".join(match.groups())


def parse_csv(text):
    """Keep identities private until the worker joins the independent XML census."""
    result = []
    for row in csv.reader(text.splitlines(), skipinitialspace=True):
        if not row:
            continue
        if len(row) != 7:
            raise ValueError("incomplete GPU query")
        index, uid, name, cap, total, used, util = (x.strip() for x in row)
        result.append(
            dict(
                index=int(index),
                uuid=uid,
                name=name,
                arch=architecture(cap) if re.fullmatch(r"\d+\.\d", cap) else None,
                total=int(total) if total.isdigit() else None,
                used=int(used) if used.isdigit() else None,
                utilization=int(util) if util.isdigit() else None,
            )
        )
    return result


@lru_cache(maxsize=1)
def driver_properties():
    """Read properties without retaining a context or launching a kernel.

    Driver ordinals can differ from SMI ordinals, especially inside allocations.
    Only UUID matches are usable. Attributes 38 and 97 are L2 capacity and the
    opt-in per-block shared memory ceiling in the CUDA Driver API.
    """
    result = {}
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int()
        if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)):
            return result
        for index in range(count.value):
            device = ctypes.c_int()
            raw = ctypes.create_string_buffer(16)
            if driver.cuDeviceGet(
                ctypes.byref(device), index
            ) or driver.cuDeviceGetUuid(raw, device):
                continue
            attrs = {}
            for key in (38, 97, 8, 75, 76):
                value = ctypes.c_int()
                attrs[key] = (
                    None
                    if driver.cuDeviceGetAttribute(ctypes.byref(value), key, device)
                    else value.value
                )
            cap = None
            if attrs[75] and attrs[76] is not None:
                cap = architecture(f"{attrs[75]}.{attrs[76]}")
            result["GPU-" + str(uuid.UUID(bytes=raw.raw))] = dict(
                arch=cap,
                l2_bytes=attrs[38],
                shared_memory_per_block_bytes=attrs[97] or attrs[8],
            )
    except (OSError, AttributeError, ValueError):
        pass
    return result


@lru_cache(maxsize=8)
def toolkit_targets(nvcc):
    """Ask the installed compiler for its SASS and PTX dialects."""

    def query(flag, prefix):
        try:
            process = subprocess.run(
                [nvcc, flag], capture_output=True, text=True, timeout=6, check=True
            )
        except (OSError, subprocess.SubprocessError):
            return set()
        return set(re.findall(r"\b" + prefix + r"_(\d+a?)\b", process.stdout))

    codes = query("--list-gpu-code", "sm")
    virtual = query("--list-gpu-arch", "compute")
    return codes, virtual or codes


def compiler_plan(arch, codes, virtual=None):
    """An architecture-specific PTX dialect cannot serve as a portable fallback."""
    if not arch:
        raise ValueError("compute capability unavailable")
    target = architecture(arch)[3:]
    native = {v[3:] if v.startswith("sm_") else v for v in codes}
    dialects = {
        v[8:] if v.startswith("compute_") else v
        for v in (virtual if virtual is not None else native)
    }
    base = target.rstrip("a")
    if target in native and target in dialects:
        if target.endswith("a"):
            if base not in dialects:
                raise ValueError(
                    "portable PTX unavailable for the requested architecture"
                )
            flags = [
                "-gencode",
                f"arch=compute_{target},code=sm_{target}",
                "-gencode",
                f"arch=compute_{base},code=compute_{base}",
            ]
        else:
            flags = ["-gencode", f"arch=compute_{base},code=[sm_{base},compute_{base}]"]
        return dict(mode="sass+ptx", virtual_arch="compute_" + base, flags=flags)
    compatible = [int(v) for v in dialects if v.isdigit() and int(v) <= int(base)]
    if not compatible:
        raise ValueError("the toolkit has no compatible CUDA target")
    ptx = "compute_" + str(max(compatible))
    return dict(
        mode="ptx-jit", virtual_arch=ptx, flags=["-gencode", f"arch={ptx},code={ptx}"]
    )


def compilation(nvcc, arch):
    try:
        return compiler_plan(arch, *toolkit_targets(nvcc))
    except ValueError as exc:
        return dict(mode="unavailable", virtual_arch=None, flags=[], reason=str(exc))
