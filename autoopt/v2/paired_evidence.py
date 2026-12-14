"""Reconstruct CUDA request comparisons from the public numerical archive."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from itertools import product
from pathlib import Path
from statistics import geometric_mean as gm
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "runs" / "paired-requests"
INDEX = "f2666e23a5a470243819daa208dcb2d234342f68eb3ad2f9d3678c861f2d5c3e"
TASKS = ("GEMM", "CSR", "SDPA")
ORDERS = ("ABBA", "BAAB")
SEQUENCES = ("ABBABAAB", "BAABABBA", "ABBABAAB")
N = 31
GROUPS = ((101, 202, 303), (404, 505, 606))
SEEDS = GROUPS[0] + GROUPS[1]
ARMS = ("T", "N", "H")
ROLES = ("TN", "TH", "NH", "MT", "MN", "MH")
PANELS = {
    "data": {
        "GEMM": [1024, 1024, 1024, 3931079],
        "CSR": [49157, 131071, 24, 3931079],
        "SDPA": [32, 256, 64, 3931079],
    },
    "resize": {
        "GEMM": [1173, 1001, 1225, 3931087],
        "CSR": [54773, 196613, 21, 3931087],
        "SDPA": [29, 341, 96, 3931087],
    },
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def order_blocks(sets):
    """Return total wall-time ratio, ABBA then BAAB. Inputs use physical A,B order."""
    groups = {"ABBA": [], "BAAB": []}
    total = {"A": [], "B": []}
    for sequence, sweep in zip(SEQUENCES, sets, strict=True):
        require(len(sweep) == 8, "Incomplete traversal")
        for j in (0, 4):
            direction = sequence[j : j + 4]
            logs = []
            for role, calls in zip(direction, sweep[j : j + 4], strict=True):
                require(len(calls) == N, "Incomplete request vector")
                require(
                    all(
                        len(r) == 2 and all(0 < v < math.inf for v in r) for r in calls
                    ),
                    "Invalid request",
                )
                values = [r[0] for r in calls]
                total[role].extend(values)
                logs.append(math.log(median(values)) * (1 if role == "A" else -1))
            groups[direction].append(math.fsum(logs) / 2)
    return [
        math.fsum(total["A"]) / math.fsum(total["B"]),
        *[math.exp(math.fsum(g) / len(g)) for g in groups.values()],
    ]


def subjects(doc):
    table = {(v["task"], v["seed"], v["policy"]): v["child"] for v in doc["selections"]}
    require(
        set(table) == set(product(TASKS, SEEDS, ARMS)) and len(doc["selections"]) == 54,
        "Incomplete shared policies",
    )
    require(set(doc["anchors"]) == set(TASKS), "Missing exhaustive reference")
    for w, z, role in product(TASKS, SEEDS, ROLES):
        ref = doc["anchors"][w] if role[0] == "M" else table[w, z, role[0]]
        yield w, z, role, ref, table[w, z, role[1]]


def endpoint(item):
    panel, w, h = item["key"]
    require(len(h) == 64 and type(item["ok"]) is bool, "Malformed endpoint")
    if not item["ok"]:
        return 0
    n = math.prod(PANELS[panel][w][: {"GEMM": 2, "CSR": 1, "SDPA": 3}[w]])
    require(len(item["checks"]) == 3, "Incomplete FP64 audit")
    for i, x in enumerate(item["checks"]):
        require(
            x["sample"] == i
            and x["checked"] == n
            and x["integrity"] is True
            and 0 <= x["max_scaled_err"] <= 0.001,
            "Failed value check",
        )
    return 3 * n


def summarize(rows, seeds):
    require(
        len(rows) == len(seeds) * 3
        and {(r["task"], r["seed"]) for r in rows} == set(product(TASKS, seeds)),
        "Missing search",
    )
    result = {
        "ok": sum(x["ok"] for x in rows),
        "pass": False,
        "same": sum(x["same"] for x in rows),
        "same_source": sum(x["same_source"] for x in rows),
    }
    if result["ok"] != len(rows):
        return result

    def means(rs, raw=False):
        return [
            gm(r["times"][i] if raw or not r["same"] else 1.0 for r in rs)
            for i in range(3)
        ]

    total = means(rows)
    each = {str(z): means([r for r in rows if r["seed"] == z]) for z in seeds}
    minimum = min(min(vals) for vals in each.values())
    return {
        **result,
        "gm": total,
        "raw": means(rows, True),
        "tasks": {w: means([r for r in rows if r["task"] == w]) for w in TASKS},
        "seeds": each,
        "min_seed": minimum,
        "pass": min(total) > 1.03 and minimum > 1,
    }


def aggregate(doc):
    keys = doc["keys"]
    checks = {tuple(r["key"]): endpoint(r) for r in doc["checks"]}
    require(len(checks) == len(doc["checks"]), "Duplicate audit")
    seen = set()
    pairs = {}
    for p in doc["pairs"]:
        k = tuple(p["key"])
        panel, w, a, b = k
        require(
            k not in pairs and a <= b and p["input"] == PANELS[panel][w],
            "Wrong order, input or duplicate pair",
        )
        pairs[k] = order_blocks(p["samples"])
    needed = set()
    panels = {}
    for panel in PANELS:
        groups = {k: [] for k in ROLES}
        for w, z, k, a, b in subjects(doc):
            u, v = (panel, w, a), (panel, w, b)
            require(a in keys and b in keys, "Missing compilation key")
            require(u in checks and v in checks, "Missing output audit")
            seen.update((u, v))
            r = {
                "task": w,
                "seed": z,
                "same": keys[a] == keys[b],
                "same_source": a == b,
                "ok": bool(checks[u] and checks[v]),
            }
            if r["ok"]:
                job = (panel, w, *sorted((a, b)))
                require(job in pairs, "Missing physical comparison")
                needed.add(job)
                r["times"] = [t if a <= b else 1.0 / t for t in pairs[job]]
            groups[k].append(r)
        panels[panel] = {}
        for k, rows in groups.items():
            cohorts = [
                summarize([r for r in rows if r["seed"] in zs], zs) for zs in GROUPS
            ]
            panels[panel][k] = {
                "cohorts": cohorts,
                "combined": summarize(rows, SEEDS),
                "rows": rows,
            }
    require(needed == set(pairs) and seen == set(checks), "Unexpected pair or audit")
    require(
        set(keys) == {h for _, _, h in seen}
        and all(len(h) == 64 for h in keys.values()),
        "Changed compilation keys",
    )
    return {
        "panels": panels,
        "stable": {
            k: all(g["pass"] for p in panels.values() for g in p[k]["cohorts"])
            for k in ROLES
        },
        "checks": len(checks),
        "verified": sum(bool(v) for v in checks.values()),
        "elements": sum(checks.values()),
        "pairs": len(pairs),
        "requests": len(pairs) * len(SEQUENCES) * 8 * N,
    }


def load(folder=ROOT):
    """Read little-endian doubles once and require an exact partition of the file."""
    meta = (folder / "index.json").read_bytes()
    raw = (folder / "observations.f64").read_bytes()
    require(hashlib.sha256(meta).hexdigest() == INDEX, "Different measurement index")
    spans = []

    def decode(row):
        if set(row) != {"offset", "length"}:
            return row
        offset, n = row["offset"], row["length"]
        require(n in (4, 31) and 0 <= offset <= len(raw) // 8 - n, "Bad trace range")
        values = struct.unpack_from(f"<{n}d", raw, 8 * offset)
        require(all(0 < v < math.inf for v in values), "Invalid duration")
        spans.append((offset, n))
        return values

    d = json.loads(meta, object_hook=decode)
    require(
        d["version"] == 1 and hashlib.sha256(raw).hexdigest() == d["digest"],
        "Different measurement vectors",
    )
    end = 0
    for offset, n in sorted(spans):
        require(offset == end, "Overlapping or missing request vectors")
        end += n
    require(end * 8 == len(raw), "Trailing observations")
    for pair in d["six"]["pairs"]:
        pair["samples"] = [
            [list(zip(wall, event, strict=True)) for wall, event in sweep]
            for sweep in pair["samples"]
        ]
    return d


def crossed(data):
    """Compare the original, kernel, host and joint changes with equal call counts."""
    require(set(data) == {"A100", "H20"}, "Missing device")
    result = {}
    for device, rows in data.items():
        require(
            len(rows) == 9
            and {(r["task"], r["seed"]) for r in rows}
            == set(product(TASKS, GROUPS[0])),
            "Incomplete crossed design",
        )
        for r in rows:
            require(
                len(r["sweeps"]) == 2
                and set(r["sources"]) == set("ABCD")
                and len(set(r["sources"].values())) == 4,
                "Incomplete programs",
            )
            for sweep in r["sweeps"]:
                require(
                    set(sweep) == set("ABCD")
                    and all(
                        len(block) == 4 and all(len(arm) == N for arm in block)
                        for block in sweep.values()
                    ),
                    "Incomplete sweep",
                )
        device_result = {}
        for task in (*TASKS, "All"):
            group = [r["sweeps"] for r in rows if task == "All" or task == r["task"]]
            a, b, c, d = (
                gm(
                    median(arm)
                    for sweeps in group
                    for sweep in sweeps
                    for arm in sweep[k]
                )
                for k in "ABCD"
            )
            elapsed = gm(
                math.fsum(x for s in seq for arm in s["A"] for x in arm)
                / math.fsum(x for s in seq for arm in s["D"] for x in arm)
                for seq in group
            )
            kernel, host = math.sqrt(a * c / (b * d)), math.sqrt(a * b / (c * d))
            require(math.isclose(kernel * host, a / d), "Inconsistent attribution")
            device_result[task] = {
                "kernel_only": a / b,
                "host_only": a / c,
                "joint": a / d,
                "total": elapsed,
                "kernel": kernel,
                "host": host,
            }
        result[device] = device_result
    return result


def direct(rows):
    """Retain real same-source times and compute a separate identity adjustment."""
    policies = ("fragments", "fragments-parent-M", "fragments-parent-T")
    sources, values = {}, {}
    for row in rows:
        key = row["policy"], row["task"], row["seed"]
        src = tuple(row["sources"])
        require(len(src) == 2 and sources.setdefault(key, src) == src, "Changed source")
        require(set(row["ms"]) == set(ORDERS), "Incomplete order")
        for order, ms in row["ms"].items():
            label = (*key, row["block"], order)
            require(len(ms) == 4 and label not in values, "Invalid block")
            a, b = (
                [v for v, k in zip(ms, order, strict=True) if k == role]
                for role in "AB"
            )
            values[label] = (a[0] / b[0] + a[1] / b[1]) / 2
    require(
        set(values) == set(product(policies, TASKS, GROUPS[0], (1, 2, 3), ORDERS)),
        "Missing direct comparison",
    )
    for task, z in product(TASKS, GROUPS[0]):
        a, b = sources[policies[0], task, z]
        require(
            a == sources[policies[2], task, z][1]
            and b == sources[policies[1], task, z][1],
            "Different selected program in parent test",
        )
    result = {}
    for policy in policies:
        identical = {
            (w, z) for (p, w, z), (a, b) in sources.items() if p == policy and a == b
        }
        by_cell = {
            (w, z, o): gm(values[policy, w, z, j, o] for j in (1, 2, 3))
            for w, z, o in product(TASKS, GROUPS[0], ORDERS)
        }
        result[policy] = {
            "same": len(identical),
            "raw": [
                gm(v for (_, _, q), v in by_cell.items() if q == o) for o in ORDERS
            ],
            "adjusted": [
                gm(
                    1 if (w, z) in identical else v
                    for (w, z, q), v in by_cell.items()
                    if q == o
                )
                for o in ORDERS
            ],
            "attention": {
                z: [by_cell["SDPA", z, o] for o in ORDERS] for z in GROUPS[0]
            },
        }
    return result


def results():
    d = load()
    pooled = aggregate(d["six"])
    require(
        pooled["verified"] == pooled["checks"] == 28
        and pooled["pairs"] == 48
        and pooled["requests"] == 35712,
        "Incomplete six-seed replay",
    )
    return {
        "six": pooled,
        "crossed": crossed(d["crossed"]),
        "direct": direct(d["direct"]),
    }


def main():
    r = results()
    s = r["six"]
    print(
        f"{s['requests']} timed requests, {s['pairs']} physical pairs, "
        f"{s['elements']} output elements checked"
    )
    print("A100   reference/candidate   equal work    ABBA    BAAB    matching keys")
    for panel, rows in s["panels"].items():
        for role, row in rows.items():
            v = row["combined"]
            print(
                f"{panel:8s} {role:>8s}        ",
                *(f"{x:8.5f}" for x in v["gm"]),
                f"   {v['same']}/18",
            )
    print("Passed both panels in each cohort", [k for k, v in s["stable"].items() if v])
    print("A100 direct orders before and after tying identical sources")
    for k, v in r["direct"].items():
        print(k, *(f"{x:.5f}" for x in v["raw"] + v["adjusted"]))
    print("A100 selected attention vs parent, ABBA and BAAB")
    for z, values in r["direct"]["fragments-parent-M"]["attention"].items():
        print(z, *(f"{v:.5f}" for v in values))
    print("Device task    kernel only  host only  joint median  joint equal work")
    for host, rows in r["crossed"].items():
        for k, v in rows.items():
            print(
                f"{host:6s} {k:5s}",
                *(
                    f"{v[name]:11.5f}"
                    for name in ("kernel_only", "host_only", "joint", "total")
                ),
            )


if __name__ == "__main__":
    main()
