"""Offline behavioural checks for paired CUDA request diagnostics."""

from __future__ import annotations

from copy import deepcopy

from . import deployment_timing as live
from .timeslice import assess


def frames(a, b, n=2):
    return [
        {
            "order": o,
            "arms": [{"role": r, "wall_ms": list(a if r == "A" else b)} for r in o],
        }
        for o in ["ABBA", "BAAB", "ABBA", "BAAB"][:n]
    ]


def main():
    short = frames([1.2], [1.0])
    assert assess(short[:1])["action"] == "repeat"
    assert assess(short)["action"] == "promote"
    assert assess(short, min_gain=1.2)["action"] == "retain"
    assert assess(frames([0.8], [1.0]))["action"] == "retain"
    high = frames([9], [8], 4)
    assert assess(high[:2])["action"] == "repeat"
    assert assess(high)["eligible"]
    assert "all_long_A" in assess(high)["flags"]
    assert assess(high[:2], threshold_ms=10)["eligible"]
    split = frames([1, 1, 1, 24, 25, 25, 25], [0.9] * 7, 4)
    assert assess(split)["action"] == "uncertain"
    assert assess(split)["wall_ms"]["A"]["at_or_above"] == 32
    flip = frames([2], [1], 4)
    flip[1]["arms"][0]["wall_ms"] = [3]
    assert assess(flip)["action"] == "uncertain"
    spike = frames([0.15] * 30 + [8], [0.1] * 31, 4)
    src = deepcopy(spike)
    assert (
        "wall_tail" in assess(spike[:2])["flags"]
        and assess(spike[:2])["action"] == "repeat"
    )
    assert assess(spike)["wall_ms"]["A"]["n"] == 248
    assert src == spike
    noisy = frames([1], [1.1], 4)
    for block in noisy:
        for i, arm in enumerate(block["arms"]):
            arm["event_ms"] = [0.01 if i != 0 else 12]
    assert "event_threshold" in assess(noisy)["flags"]
    for bad in [
        [],
        short[::-1],
        frames([0], [1]),
        frames([float("nan")], [1]),
        frames([1], [2, 3]),
        frames([1], [True]),
        frames([], []),
    ]:
        try:
            assess(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid observations accepted")
    mixed = frames([2, 2, 2, 24, 26], [1, 1, 1, 1, 24], 4)
    assert assess(mixed)["action"] == "uncertain"
    assert live.assess(mixed[:2])["action"] == "repeat"
    assert live.assess(mixed[:2], max_blocks=2)["action"] == "uncertain"
    assert live.assess(mixed)["eligible"]
    assert live.assess(mixed)["screen_action"] == "uncertain"
    assert len(live.assess(mixed)["sum_ratios"]) == 8
    mixed[-1]["arms"][0]["wall_ms"][-1] = 60
    assert live.assess(mixed)["action"] == "uncertain"
    fast = frames([2] * 31, [1] * 30 + [100], 4)
    assert assess(fast)["eligible"]
    assert live.assess(fast)["action"] == "uncertain"
    assert (
        live.assess(frames([1, 1, 1, 1, 24], [2, 2, 2, 24, 26], 4))["action"]
        == "retain"
    )
    assert live.assess(frames([2] * 31, [1] * 31))["eligible"]
    assert (
        live.assess(frames([0.1, 1, 3, 27, 30], [1, 1, 1, 1, 3], 4))["action"]
        != "promote"
    )
    print("Passed paired timing checks and total-time sensitivity tests")


if __name__ == "__main__":
    main()
