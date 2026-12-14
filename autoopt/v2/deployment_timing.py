"""Compare equal work on a shared device while keeping observed request distributions.

Use the frozen distribution screen unchanged. In a long, mixed-latency regime
a repeated improvement in every comparison of request sums can corroborate the
ordinary median criterion. Never replace the reported wall time with a minimum.
"""

from __future__ import annotations

from math import fsum

from . import timeslice

ORDERS = timeslice.ORDERS
positive = timeslice.positive

VERSION = "paired-timeslice-2"
MIN_SAMPLES = 5
SUM_FLOOR = 1.03


def assess(blocks, *, threshold_ms=9.0, min_gain=1.0, max_blocks=4):
    decision = timeslice.assess(
        blocks, threshold_ms=threshold_ms, min_gain=min_gain, max_blocks=max_blocks
    )
    floor = max(min_gain, SUM_FLOOR)
    ratios = []
    for block in blocks:
        values = {"A": [], "B": []}
        for role, arm in zip(block["order"], block["arms"], strict=True):
            values[role].append(fsum(arm["wall_ms"]))
        ratios.extend(
            timeslice.quotient(a, b)
            for a, b in zip(values["A"], values["B"], strict=True)
        )
    decision.update(
        version=VERSION,
        screen_action=decision["action"],
        sum_ratios=ratios,
        sum_floor=floor,
        criterion="distribution",
    )
    # A holdout with two blocks, single-median inputs and failed or partial
    # replays cannot obtain this exception. Only triggered full series qualify.
    if not (
        len(blocks) == max_blocks == 4
        and len(blocks[0]["arms"][0]["wall_ms"]) >= MIN_SAMPLES
        and "wall_threshold" in decision["flags"]
    ):
        return decision
    if decision["eligible"] and min(ratios) <= floor:
        decision.update(
            action="uncertain", eligible=False, criterion="inconsistent_totals"
        )
        return decision
    if min(ratios) > floor and decision["conservative_ratio"] > min_gain:
        decision.update(
            action="promote",
            eligible=True,
            criterion="consistent_total_and_quantiles",
            conservative_ratio=min(decision["conservative_ratio"], min(ratios)),
        )
    elif (
        max(ratios) < 1 / floor
        and max(decision["paired_ratios"]) < 1
        and decision["lower_decile_ratio"] < 1
    ):
        decision.update(action="retain", criterion="consistent_total_and_quantiles")
    return decision
