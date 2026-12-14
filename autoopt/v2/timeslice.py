"""Bounded paired timing for a possibly time-sliced CUDA deployment.

A block consists of four consecutive arms in one order. Each arm provides all
synchronised wall observations in ms and, optionally, matching event intervals.
A declared threshold is a risk flag, never a sample filter or a slice estimate.
Only an external caller owns the device, oracle and candidate budget.
"""

from __future__ import annotations

import math
from statistics import geometric_mean, mean, median

VERSION = "paired-timeslice-1"
ORDERS = ("ABBA", "BAAB")


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def percentile(raw, p):
    seq = sorted(raw)
    x = p * (len(seq) - 1)
    low = math.floor(x)
    high = math.ceil(x)
    return seq[low] + (seq[high] - seq[low]) * (x - low)


def summary(samples, threshold):
    m = median(samples)
    return {
        "n": len(samples),
        "min": min(samples),
        "p10": percentile(samples, 0.1),
        "median": m,
        "p90": percentile(samples, 0.9),
        "max": max(samples),
        "mad": median(abs(x - m) for x in samples),
        "at_or_above": sum(x >= threshold for x in samples),
    }


def quotient(a, b):
    q = a / b
    if not positive(q):
        raise ValueError("Nonfinite or underflowed ratio")
    return q


def assess(blocks, *, threshold_ms=9.0, min_gain=1.0, max_blocks=4):
    """Return a decision and diagnostics, without mutating inputs or dropping tails.

    ABBA and BAAB are required even on a fast device. Risk or order disagreement
    consumes the remaining predeclared pairs of blocks. Only a persistent relative
    improvement over the floor in every adjacent pair and in the pooled lower
    quantiles is eligible. Highly dispersed arm medians remain inconclusive.
    A stable long result concerns the deployment wall time only.
    """
    if not positive(threshold_ms) or not positive(min_gain) or min_gain < 1:
        raise ValueError("Invalid timing thresholds")
    if (
        type(max_blocks) is not int
        or max_blocks < 2
        or max_blocks % 2
        or not 1 <= len(blocks) <= max_blocks
    ):
        raise ValueError("Use a bounded number of dual-order blocks")
    flags = set()
    stats = []
    wall = {"A": [], "B": []}
    events = {"A": [], "B": []}
    centers = {"A": [], "B": []}
    ratios = []
    block_means = []
    width = None
    have_events = None
    for i, block in enumerate(blocks):
        order = ORDERS[i % 2]
        if block["order"] != order or len(block["arms"]) != 4:
            raise ValueError("Expected four arms in " + order)
        items = []
        for role, arm in zip(order, block["arms"], strict=True):
            if arm.get("role", role) != role or arm.get("correct", True) is not True:
                raise ValueError("Incorrect candidate or order")
            raw = arm["wall_ms"]
            if (
                not isinstance(raw, (tuple, list))
                or not raw
                or not all(positive(x) for x in raw)
            ):
                raise ValueError("Wall time must be positive finite milliseconds")
            if width is None:
                width = len(raw)
                have_events = arm.get("event_ms") is not None
            if len(raw) != width or have_events != (arm.get("event_ms") is not None):
                raise ValueError("Incompatible arm sampling")
            s = summary(raw, threshold_ms)
            wall[role].extend(raw)
            centers[role].append(s["median"])
            item = {"role": role, "wall_ms": s}
            if have_events:
                ev = arm["event_ms"]
                if (
                    not isinstance(ev, (tuple, list))
                    or len(ev) != width
                    or not all(
                        type(x) in (int, float) and math.isfinite(x) and x >= 0
                        for x in ev
                    )
                ):
                    raise ValueError("Invalid CUDA event series")
                item["event_ms"] = summary(ev, threshold_ms)
                events[role].extend(ev)
            items.append(item)
        ar = [s["wall_ms"]["median"] for s in items if s["role"] == "A"]
        br = [s["wall_ms"]["median"] for s in items if s["role"] == "B"]
        pair = [quotient(a, b) for a, b in zip(ar, br, strict=True)]
        ratios.extend(pair)
        block_means.append(mean(pair))
        stats.append(
            {"order": order, "arms": items, "ratios": pair, "ratio": mean(pair)}
        )
    timing = {r: summary(t, threshold_ms) for r, t in wall.items()}
    device = (
        {r: summary(t, threshold_ms) for r, t in events.items()} if have_events else {}
    )
    for role in "AB":
        s = timing[role]
        if s["at_or_above"]:
            flags.add("wall_threshold")
            if s["at_or_above"] == s["n"]:
                flags.add("all_long_" + role)
        if s["max"] > max(5.0, 10 * s["median"]):
            flags.add("wall_tail")
        if s["max"] - s["min"] >= threshold_ms:
            flags.add("wall_gap")
        if s["p90"] > 1.5 * s["p10"]:
            flags.add("wall_spread")
        if max(centers[role]) > 1.5 * min(centers[role]):
            flags.add("unstable_arms")
        if have_events:
            e = device[role]
            if e["at_or_above"]:
                flags.add("event_threshold")
            if e["max"] > max(1.0, 10 * e["median"]):
                flags.add("event_tail")
            if e["max"] - e["min"] >= threshold_ms:
                flags.add("event_gap")
    if min(ratios) <= min_gain < max(ratios):
        flags.add("pair_disagreement")
    if max(ratios) > 1.5 * min(ratios):
        flags.add("ratio_spread")
    order_means = {
        order: geometric_mean(block_means[j::2])
        for j, order in enumerate(ORDERS)
        if j < len(blocks)
    }
    if min(order_means.values()) <= min_gain < max(order_means.values()):
        flags.add("order_disagreement")
    lower = quotient(timing["A"]["p10"], timing["B"]["p10"])
    if min([lower, *ratios]) <= min_gain < max([lower, *ratios]):
        flags.add("lower_tail_disagreement")
    floor = min(lower, *ratios)
    if len(blocks) % 2 or (flags and len(blocks) < max_blocks):
        action = "repeat"
    elif flags.intersection(
        (
            "unstable_arms",
            "ratio_spread",
            "wall_spread",
            "order_disagreement",
            "lower_tail_disagreement",
        )
    ):
        action = "uncertain"
    elif floor > min_gain:
        action = "promote"
    else:
        action = "retain"
    return {
        "version": VERSION,
        "blocks": len(blocks),
        "max_blocks": max_blocks,
        "threshold_ms": threshold_ms,
        "min_gain": min_gain,
        "action": action,
        "eligible": action == "promote",
        "flags": sorted(flags),
        "observed_ratio": geometric_mean(block_means),
        "conservative_ratio": floor,
        "lower_decile_ratio": lower,
        "order_ratios": order_means,
        "paired_ratios": ratios,
        "wall_ms": timing,
        "event_ms": device,
        "details": stats,
        "scope": "synchronized request on the measured partition",
    }
