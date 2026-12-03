"""Cross-device CUDA study. A spec selects actual source variants and host policies."""

import difflib
import hashlib
import json
import math
import statistics
from contextlib import contextmanager
from pathlib import Path

from ..remote_cluster import label

TASKS = (
    "cuda_flash_attention",
    "cuda_gemm_epilogue",
    "cuda_rmsnorm_residual",
    "cuda_softmax_xent",
    "cuda_spmv_csr",
    "cuda_conv2d_halo",
)
KERNELS = (
    [
        "one thread/query online softmax",
        "warp/query online shuffles",
        "shared 8-row KV tiles with warp updates",
        "shared 16-row KV tiles with warp updates",
    ],
    [
        "one output/thread naive dot",
        "16x16 shared tile",
        "two rows/thread register tile",
        "2x2 register tile with padded shared memory",
    ],
    [
        "one row/thread",
        "shared CTA tree",
        "warp plus CTA reduction",
        "float4 loads with warp reduction and tail",
    ],
    [
        "scalar row max/sum/target",
        "CTA max and sum",
        "online max/sum warp merge",
        "vectorized online max/sum with tail",
    ],
    [
        "scalar row",
        "warp per row",
        "warp per row with read-only loads",
        "8-lane subwarp per row with read-only loads",
    ],
    [
        "one pixel/thread",
        "shared halo tile",
        "double-width shared halo, two outputs/thread",
        "direct unrolled interior with guarded boundary",
    ],
)
LAYOUT = (
    "Independent SDPA batches m with n tokens and k=32 features. Pack the host KV pages on each request.",
    "Row-major X[m,k] @ Y[k,n], bias and fused SiLU.",
    "Row-wise RMSNorm(X+Y) with k features and a scale vector, epsilon 1e-5.",
    "Row-wise stable cross entropy over k logits and an integer target.",
    "Power-law CSR, m rows and k columns. sort pays for row ordering, rebuilding and restoring output every request.",
    "m single-channel images, n columns and k rows. Same-shape 3x3 zero-padded correlation.",
)
SHAPES = (
    [(4, 13, 32), (12, 129, 32), (16, 193, 32), (20, 257, 32)],
    [(19, 17, 23), (383, 267, 257), (639, 397, 387), (887, 511, 523)],
    [(11, 1, 67), (1024, 1, 513), (2048, 1, 1025), (3072, 1, 1537)],
    [(11, 1, 67), (512, 1, 1027), (768, 1, 2051), (1024, 1, 4099)],
    [(53, 1, 137), (12289, 1, 32749), (24593, 1, 65521), (49157, 1, 131071)],
    [(5, 17, 19), (19, 193, 177), (23, 257, 249), (31, 319, 301)],
)
LEVELS = ("L0", "L1", "L2", "L3")
SEEDS = (11, 29, 47, 83)
ROOT = Path(__file__).resolve().parent


def baseline(task):
    if task not in TASKS:
        raise ValueError("unknown CUDA workload")
    return dict(kernel=0, threads=128, unroll=1, pinned=False, streams=1, sort=False)


def domain(task):
    i = TASKS.index(task)
    return {
        "task": task,
        "layout": LAYOUT[i],
        "kernels": dict(enumerate(KERNELS[i])),
        "kernel": [0, 1, 2, 3],
        "threads": [128] if i == 1 else [64, 128, 256],
        "unroll": [1, 2, 4],
        "pinned": [False, True],
        "streams": [1, 2, 4],
        "sort": [False, True] if i == 4 else [False],
        "baseline": baseline(task),
        "geometry": "fixed 16x16 CTA, threads field ignored"
        if i == 1
        else "threads per CTA",
        "kernel_keys": ["kernel", "threads", "unroll"],
        "host_keys": ["pinned", "streams", "sort"],
        "screen_shape_m_n_k": list(SHAPES[i][1]),
    }


def legal(task, spec):
    values = baseline(task)
    allowed = domain(task)
    if not isinstance(spec, dict):
        raise ValueError("CUDA edits must be a JSON object")
    for key, value in spec.items():
        if (
            key not in values
            or type(value) is not type(values[key])
            or value not in allowed[key]
        ):
            raise ValueError("illegal CUDA parameter: " + str(key)[:48])
        values[key] = value
    return values


def header(task, spec):
    spec = legal(task, spec)
    return "".join(
        "#define %s %d\n" % (key.upper(), value)
        for key, value in [("task", TASKS.index(task))]
        + [(k, spec[k]) for k in ("kernel", "threads", "unroll")]
    )


def patch(task, spec, parent=None):
    def rendered(values):
        values = legal(task, values)
        return (
            header(task, values)
            + "// launch configuration\n"
            + json.dumps(
                {k: values[k] for k in ("pinned", "streams", "sort")}, sort_keys=True
            )
            + "\n"
        ).splitlines(True)

    return "".join(
        difflib.unified_diff(
            rendered(parent or {}),
            rendered(spec),
            fromfile="a/variant",
            tofile="b/variant",
        )
    )


def source(task, spec):
    kernels = (
        (ROOT / "cuda_suite_kernels.cuh").read_text().replace("#pragma once\n", "")
    )
    driver = (ROOT / "cuda_suite_driver.cu").read_text()
    return (
        header(task, spec)
        + driver.replace('#include "cuda_suite_kernels.cuh"', kernels)
    ).encode()


def workload(task, level):
    i = TASKS.index(task)
    j = LEVELS.index(level)
    m, n, k = SHAPES[i][j]
    return dict(
        shape=[m, n, k],
        seed=SEEDS[j],
        reps=(1 if j == 0 else 5),
        expected_elements=m * (n * k, n, k, 1, 1, n * k)[i],
    )


class Runner:
    def __init__(self, link):
        self.link = link
        self.arch = None
        self.uploaded = set()

    def deploy(self, task, spec):
        code = source(task, spec)
        sha = hashlib.sha256(code).hexdigest()
        if sha not in self.uploaded:
            self.link.put("sources/" + sha + ".cu", code)
            self.uploaded.add(sha)
        return sha

    def build(self, task, spec, host=False):
        return self.link.call(
            "compile",
            timeout=165,
            sha256=self.deploy(task, spec),
            host=host,
            arch=self.arch,
        )

    def request(self, task, spec, level, host=False):
        spec = legal(task, spec)
        shape = workload(task, level)
        args = shape["shape"] + [
            shape["seed"],
            spec["streams"],
            int(spec["pinned"]),
            int(spec["sort"]),
            shape["reps"],
        ]
        return dict(sha256=self.deploy(task, spec), host=host, args=args)

    def measure(self, task, spec, level, ticket, host=False):
        req = self.request(task, spec, level, host)
        raw = self.link.call("run", timeout=290, **req)
        return self.observation(task, spec, level, ticket, host, raw)

    def observation(self, task, spec, level, ticket, host, raw):
        shape = workload(task, level)
        spec = legal(task, spec)
        if (
            raw["build"]["source_sha256"]
            != hashlib.sha256(source(task, spec)).hexdigest()
        ):
            raise ValueError("source receipt mismatch")
        samples = raw["samples"]
        if len(samples) != (1 if host else shape["reps"]) or any(
            v["elements_checked"] != shape["expected_elements"]
            or not math.isfinite(v["max_abs_error"])
            for v in samples
        ):
            raise ValueError("incomplete workload verification")
        row = dict(
            task=task,
            level=level,
            platform=label(self.link.platform),
            ticket=ticket,
            spec=spec,
            correct=True,
            metric=None,
            kernel_event_ms=None,
            unit="ms/request",
            host_only=host,
            workload=shape,
            **raw,
        )
        if host:
            if not all(
                s["host_only"] and s["corruptions_rejected"] == 2 for s in samples
            ):
                raise ValueError("host oracle failed negative controls")
            row["scope"] = (
                "host staging, reverse-order FP32 and FP64 oracle checks only"
            )
            return row
        for key in (
            "request_ms",
            "prep_ms",
            "restore_ms",
            "kernel_event_ms",
            "transfer_event_ms",
            "h2d_event_ms",
            "d2h_event_ms",
        ):
            values = [s[key] for s in samples]
            if any(not math.isfinite(x) or x < 0 for x in values):
                raise ValueError("invalid timing")
            row[key] = statistics.median(values)
        if row["request_ms"] <= 0:
            raise ValueError("nonpositive request time")
        row["metric"] = row["request_ms"]
        row["scope"] = (
            "steady-state input staging, per-request preprocessing, transfers, kernels, sync and order restoration"
        )
        row["event_scope"] = (
            "sum of stream-local intervals; intervals on different streams may overlap"
        )
        return row

    def abba(self, task, spec, level, ticket):
        return self.compare(task, baseline(task), spec, level, ticket)

    def compare(self, task, original, spec, level, ticket, *, order="ABBA"):
        if order not in ("ABBA", "BAAB"):
            raise ValueError("unknown paired order")
        if self.link.card is None:
            raise ValueError("exclusive device lease required")
        original = legal(task, original)
        spec = legal(task, spec)
        specs = [original if arm == "A" else spec for arm in order]
        pairs = ((0, 1), (3, 2)) if order == "ABBA" else ((1, 0), (2, 3))
        requests = [self.request(task, state, level) for state in specs]
        block = self.link.call("block", timeout=840, ticket=ticket, arms=requests)
        if len(block["records"]) != 4:
            raise ValueError("incomplete paired receipt")
        records = [
            self.observation(task, state, level, str(ticket) + "-" + str(i), False, raw)
            for i, (state, raw) in enumerate(zip(specs, block["records"]))
        ]
        ratios = [records[a]["metric"] / records[b]["metric"] for a, b in pairs]
        events = [
            records[a]["kernel_event_ms"] / records[b]["kernel_event_ms"]
            if records[b]["kernel_event_ms"] > 0
            else None
            for a, b in pairs
        ]
        return dict(
            order=order,
            correct=True,
            records=records,
            paired_speedups=ratios,
            receipt=block["id"],
            recovered=block["recovered"],
            attempt=block["attempt"],
            speedup=statistics.mean(ratios),
            kernel_paired_speedups=events,
            distinct=original != spec,
            kernel_speedup=statistics.mean(events)
            if all(x is not None for x in events)
            else None,
            platform=label(self.link.platform),
            task=task,
            level=level,
            ticket=ticket,
            spec=spec,
            reference_spec=original,
        )


@contextmanager
def device(platform, gpu, session):
    from ..remote_cluster import lease

    with lease(platform, gpu, session) as link:
        yield Runner(link)
