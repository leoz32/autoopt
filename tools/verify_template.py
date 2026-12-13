"""Replay one sealed template-only search using the archived CUDA text and timers.

The source anchors commit to the unmodified driver and all permitted operator
fragments, including both choices at the adaptive stream slot. No CUDA runtime,
model client, compilation, or external code is needed.
"""

from __future__ import annotations

import json
import math
from hashlib import sha256
from itertools import product

PROTOCOL = "867882fff60e4faf9649a2e9db3f0bbfa220228f53a9cb433aa532276c4a8fc3"
ANCHORS = {
    "open_gemm_silu": {
        "baseline": "14da4d469fe0281866a0915313f4d25d920bf45be8ad97c029c5ebd70536db9a",
        "registered": "25076104444eb4f1d8cf542a13a48f45e2b62ac8d9431fa2e30c35b568adaaee",
        "geometry0": "40253ea45eb95551e6f92174b27d3a6e83d58186aa45b229a1aca47fa66588d8",
        "geometry1": "5844c1e35d3a3e90da774a894708784e4917eba995745d18ea4ee9c70d5b57ff",
        "geometry2": "e0394de7e9e50e92da2934ec6a42af6347855a7623f612e6c50fab11b32da4d9",
        "stream1": "26773a38a5af4c2da33140f160b7664028865d78887d21cb2f7369ad095ebbf8",
        "stream2": "2b4e016e34a509d334f131987446a35b27e6dd8af04994b8918268d1168598ca",
        "stream4": "95fcddb235046e9c62937cfda814cc579499d9a7b31f8f9cca6272a6350e7b2f",
        "stream8": "720ae3540b1f0f3f5a754116f940a5f06254fc20892641cf08fcd5048a8806f5",
    },
    "open_spmv_csr": {
        "baseline": "afe9f83b855448e5deeea078ab1fa1ed2e57dcdc6cf1fb0fb49333ce7a477132",
        "registered": "36dafa675c2714965d183a94d132e0583f92fc48cb6fb9c56f37d49a3189cba6",
        "geometry0": "127b5a133797a5e3ceb0a643350ab55080905232592ce7df143d5ca0d82c51ac",
        "geometry1": "f73cc18f8826c118b3ad01577657a848aa6b2b2747fd18d01d3fd09714bcce93",
        "geometry2": "2f65bf2310419adf51e314963b4ebde22444652f9212abf358dd158d934d6295",
        "stream1": "8c4b2515bea9dfffc30b149d100d5b952652ed01437443fee5c453d0c11b0ec6",
        "stream2": "1ca112b60edfcf9719eee1240610a3bfcff8fab9b3a9f2bbae11689036e89fc2",
        "stream4": "ca27628abbe339120dd564da7c2b858fd6c3c46080c0dd3362f7bd2f591959fd",
        "stream8": "c894d0876a3e8bcbc7bef6e97457812a0587aee06c4f51653c837cc31072d2f4",
    },
    "open_sdpa": {
        "baseline": "b18cd4968141f125b021b65e014344f3e9ccf58020ae5595e43e0e402fe85e49",
        "registered": "f39f9af9b88dc543274736b0ca0b5492c1302d70e5f0eaaf177a64819b6487a1",
        "geometry0": "c10fda06b67add89c5e25fedf4fad29e9b959603ef3c086ff93a01bec4160e6f",
        "geometry1": "a2f6ab614e9ec637e6abd0c3be223df4572e745800aa30808c80dc7fcf0e4c10",
        "geometry2": "5e96ecb24edc4a6ba3258b33284e25b0014f3585b4598723df121e6d3914ff87",
        "stream1": "fe4c51830076bc34992f915555cb9a75cf19bb67f879b0afb21b8c0187de77f8",
        "stream2": "139fc27c87c27cf40fb1332d4b1ff0e901747bb8d112e446300e7a3cc65fd8ec",
        "stream4": "f0a194d44349c3bd82787bb74525be28240053cb3c77be2f464b9f868d1836de",
        "stream8": "d5f53989984af51d52e3b55d916f6d9bd4c6b7e10ef671f12b0f1f32b9f6f6ad",
    },
}

KERNEL = "\n// === AXIS_KERNEL ===\n"
HOST = "\n// === AXIS_HOST ===\n"
DRIVER = "\n// === FROZEN_DRIVER ===\n"
WARM = "    TimerRecord warm{};"
CLEANUP = "    RegistrationLifetime cleanup;\n"


def _require(condition, label):
    if not condition:
        raise ValueError(label)


def _digest(text):
    return sha256(text.encode()).hexdigest()


def _same(actual, expected, label):
    # Preserve JSON types, in particular false vs zero in slot metadata.
    def encoded(data):
        return json.dumps(data, sort_keys=True, allow_nan=False)

    _require(encoded(actual) == encoded(expected), label)


def _keys(row, fields):
    _require(
        isinstance(row, dict) and set(row) == set(fields.split()),
        f"Expected fields {fields}",
    )


def _metric(row, role=None):
    required = {"ok", "request_ms", "kernel_ms", "max_err"}
    if role is not None:
        required.add("role")
        _require(row["role"] == role, "Wrong L2 arm order")
    extra = {
        "prep_ms",
        "d2h_ms",
        "h2d_ms",
        "nnz",
        "tflops",
        "bw_gbs",
        "kernel_bw_gbs",
        "req_bw_gbs",
    }
    _require(
        required <= row.keys() <= required | extra and row["ok"] is True,
        "Invalid timer or failed oracle",
    )
    for name in row.keys() - {"ok", "role"}:
        v = row[name]
        _require(
            type(v) in (int, float) and math.isfinite(v) and v >= 0, f"Invalid {name}"
        )
    _require(row["kernel_ms"] > 0 and row["request_ms"] > 0, "Nonpositive timing")
    return row["request_ms"]


def _ratios(obs, tested):
    if tested is None:
        _same(obs, {}, "Unexpected L2 observation without challenger")
        return []
    if obs["ok"] is False:
        _same(obs, {"ok": False}, "Unexpected failed L2 evidence")
        return []
    _keys(obs, "ok ABBA")
    abba = obs["ABBA"]
    rows = abba["records"]
    _require(
        obs["ok"] is True and isinstance(rows, list) and len(rows) == 4,
        "Incomplete L2 ABBA",
    )
    for row, role in zip(rows, "ABBA"):
        _metric(row, role)
    expected = {"ok": True, "records": rows}
    for key, tag in (("request_ms", "req"), ("kernel_ms", "kern")):
        a0, b0, b1, a1 = (r[key] for r in rows)
        ratios = (a0 / b0, a1 / b1)
        # The actual gate uses rounded pair ratios, not the rounded mean.
        expected[f"paired_{tag}_speedups"] = [round(x, 4) for x in ratios]
        expected[f"{tag}_speedup"] = round(0.5 * sum(ratios), 4)
        expected[f"base_{tag}_ms"] = round(0.5 * (a0 + a1), 4)
        expected[f"cand_{tag}_ms"] = round(0.5 * (b0 + b1), 4)
    _same(abba, expected, "L2 summary disagrees with raw arms")
    return expected["paired_req_speedups"]


def _cross(history):
    """Score unseen pairs from the prefix alone, counting failed pairs as seen."""
    kernels, hosts, seen = {}, {}, set()
    for t in history:
        k, h = t["pair"]
        hosts.setdefault(h, t["slot"])
        if t["axis"] in ("reuse", "cross", "geometry"):
            kernels.setdefault(k, (t["params"]["geometry"], t["slot"]))
        seen.add((k, h))

    def best(component, index):
        times = (t["ms"] for t in history if t["ok"] and t["pair"][index] == component)
        return min(times, default=math.inf)

    def score(pair):
        k, h = pair
        return best(k, 0) * best(h, 1), kernels[k][0], hosts[h]

    k, h = min(set(product(kernels, hosts)) - seen, key=score)
    kernel_ms, host_ms = best(k, 0), best(h, 1)
    params = {
        "geometry": kernels[k][0],
        "kernel_slot": kernels[k][1],
        "host_slot": hosts[h],
        "kernel_best_ms": kernel_ms if math.isfinite(kernel_ms) else None,
        "host_best_ms": host_ms if math.isfinite(host_ms) else None,
    }
    return "template_cross", params, (k, h)


def _proposal(history, champion, anchors):
    base = history[0]
    slot = len(history)
    if slot <= 3:
        early = ("reuse", "direct") if base["kernel_first"] else ("direct", "reuse")
        axis = (*early, "cross")[slot - 1]
        registered = axis != "reuse"
        kernel = base["pair"][0] if axis == "direct" else anchors["geometry0"]
        host = anchors["registered"] if registered else base["pair"][1]
        params = {"geometry": None if axis == "direct" else 0, "registered": registered}
        return axis, params, (kernel, host)
    if slot in (5, 6):
        geo = slot - 4
        return (
            "geometry",
            {"geometry": geo},
            (anchors[f"geometry{geo}"], champion["pair"][1]),
        )
    if slot in (4, 9, 10):
        chunks = {4: 2, 9: 4}.get(slot)
        if chunks is None:
            streaming = [r["ms"] for r in history if r["ok"] and r["axis"] == "stream"]
            others = [r["ms"] for r in history if r["ok"] and r["axis"] != "stream"]
            chunks = 8 if streaming and min(streaming) < min(others) else 1
        return (
            "stream",
            {"chunks": chunks},
            (champion["pair"][0], anchors[f"stream{chunks}"]),
        )
    return _cross(history)


def _search(search, sources):
    _keys(
        search,
        "workload seed method model baseline protocol_id trials checkpoints cid sha256",
    )
    _require(
        search["method"] == "template_only" and search["model"] is None,
        "Unexpected search method or model",
    )
    _require(
        type(search["seed"]) is int and search["seed"] in (101, 202, 303),
        "Unknown seed",
    )
    _require(search["protocol_id"] == PROTOCOL, "Unregistered protocol")
    trials, checks = search["trials"], search["checkpoints"]
    _require(
        isinstance(trials, list)
        and len(trials) == 12
        and isinstance(checks, list)
        and len(checks) == 3,
        "Wrong search budget",
    )
    anchors = ANCHORS[search["workload"]]
    base_digest = anchors["baseline"]
    baseline = sources[base_digest]
    _require(_digest(baseline) == base_digest, "Incorrect baseline source")
    preamble, body = baseline.split(KERNEL)
    base_kernel, body = body.split(HOST)
    base_host, driver = body.split(DRIVER)
    base_ms = _metric(search["baseline"])
    history = [
        {
            "slot": 0,
            "cid": base_digest[:16],
            "ok": True,
            "axis": "baseline",
            "ms": base_ms,
            "pair": (_digest(base_kernel), _digest(base_host)),
            "kernel_first": search["baseline"]["kernel_ms"] / base_ms >= 0.80,
        }
    ]
    digests = {base_digest[:16]: base_digest}
    selected, floor = base_digest[:16], 1.0
    tried = set()
    for slot, trial in enumerate(trials, 1):
        gen = (slot - 1) // 4 + 1
        _require(
            type(trial["ok"]) is bool and trial["automatic"] is True,
            "Invalid trial flags",
        )
        fields = "slot generation parent automatic axis params code cid ok "
        _keys(trial, fields + ("metrics promoted" if trial["ok"] else "stage"))
        champion = min((t for t in history if t["ok"]), key=lambda t: t["ms"])
        axis, params, pair = _proposal(history, champion, anchors)
        expected = [slot, gen, champion["cid"], axis, params]
        _same(
            [trial[k] for k in ("slot", "generation", "parent", "axis", "params")],
            expected,
            f"Slot {slot} differs from the online policy",
        )
        code = trial["code"]
        _keys(code, "cid kernel host")
        k, h = code["kernel"], code["host"]
        _require(
            (_digest(k), _digest(h)) == pair, f"Wrong operator bytes at slot {slot}"
        )
        # Only a registered host owns a cleanup guard in the otherwise fixed driver.
        tail = driver if h == base_host else driver.replace(WARM, CLEANUP + WARM)
        source = preamble + KERNEL + k + HOST + h + DRIVER + tail
        digest = _digest(source)
        cid = digest[:16]
        _require(
            trial["cid"] == code["cid"] == cid and sources[digest] == source,
            f"Source mismatch at slot {slot}",
        )
        _require(cid not in digests, "Repeated source in template schedule")
        digests[cid] = digest
        if trial["ok"]:
            ms = _metric(trial["metrics"])
            _require(
                trial["promoted"] is (ms < champion["ms"]), "L1 promotion mismatch"
            )
        else:
            _require(
                trial["stage"] in ("static_guard", "compile", "L0", "L1"),
                "Unexpected failure stage",
            )
            ms = None
        history.append(dict(trial, pair=pair, ms=ms))
        if slot % 4:
            continue

        eligible = [
            r
            for r in history
            if r["ok"] and r["ms"] < base_ms and r["cid"] not in tried
        ]
        tested = min(eligible, key=lambda r: r["ms"])["cid"] if eligible else None
        tried.add(tested)
        checkpoint = checks[gen - 1]
        _keys(checkpoint, "generation tested selected ratios passed observation")
        ratios = _ratios(checkpoint["observation"], tested)
        passed = len(ratios) == 2 and min(ratios) >= 1.015
        if passed and min(ratios) > floor:
            selected, floor = tested, min(ratios)
        _same(
            [
                checkpoint[k]
                for k in ("generation", "tested", "ratios", "passed", "selected")
            ],
            [gen, tested, ratios, passed, selected],
            f"L2 decision mismatch in generation {gen}",
        )
    _require(
        search["cid"] == selected and search["sha256"] == digests[selected],
        "Wrong sealed selection",
    )
    return digests[selected]


def verify_search(search, sources):
    """Return the full selected SHA-256 or raise ValueError on inconsistent data.

    The caller binds this session to the cohort manifest and verifies the
    archive digest. This routine verifies all sources used by the session.
    """
    try:
        return _search(search, sources)
    except (KeyError, IndexError, TypeError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Malformed template search ({type(exc).__name__})") from exc
