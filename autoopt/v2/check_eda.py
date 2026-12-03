"""Reconstruct the EDA selections and paired ratios from the public measurements."""

import json
from collections import Counter
from math import isclose
from statistics import geometric_mean

from .eda_worker import CPU_MARKERS
from .exp10_eda import BASE, FAMILIES, OUT, POLICIES, combine, read, slots


def check_pairs(record, level):
    raw = record["samples"]
    assert record["level"] == level
    assert "".join(x["role"] for x in raw) == (
        "AB" if level in ("L0", "L1") else "ABBA"
    )
    assert len({x["trace_sha256"] for x in raw}) == 1
    assert all(x["requests"] == record["requests"] > 0 for x in raw)
    pairs = [(raw[0], raw[1])] + ([(raw[3], raw[2])] if len(raw) == 4 else [])
    ratios = [a["process_ms"] / b["process_ms"] for a, b in pairs]
    assert record["correct"] and ratios == record["paired_speedups"]
    assert isclose(geometric_mean(ratios), record["speedup"])


def check_worker(study):
    summary = study["worker"]
    root = OUT / "worker"
    evidence = read(root / "artifacts.json")
    assert summary["markers"] == 107 and summary["geometry_sha256"] == CPU_MARKERS
    assert len(evidence["marker_multisets_sha256_each"][CPU_MARKERS]) == 107
    assert len(evidence["reports"]) == 32
    assert summary["probe"]["visits"] > 0 and summary["probe"]["correct"]
    winners = read(root / "seal.json")
    for k, r in summary["arms"].items():
        assert [r["source"], r["allocator"]] == winners[k]
        ratios = []
        worker = []
        for order in ("ABBA", "BAAB"):
            samples = read(root / (k + "-" + order + ".json"))
            for i, x in enumerate(samples):
                proof = evidence["reports"][k + "-" + order + "-" + str(i)]
                assert proof["exact"] and proof["report_sha256"] == x["report_sha256"]
                assert (
                    x["correct"]
                    and x["markers"] == 107
                    and x["geometry_sha256"] == CPU_MARKERS
                )
                expected = winners[k] if order[i] == "B" else ["baseline", "default"]
                assert [x["source"], x["allocator"]] == expected
            for i in (0, 2):
                a, b = samples[i : i + 2]
                if order[i] == "B":
                    a, b = b, a
                ratios.append(a["process_s"] / b["process_s"])
                worker.append(a["worker_s"] / b["worker_s"])
        assert ratios == r["paired_speedups"] and isclose(
            r["speedup"], geometric_mean(ratios)
        )
        assert isclose(r["worker_speedup"], geometric_mean(worker))
    return {k: r["speedup"] for k, r in summary["arms"].items()}


def check():
    study = read(OUT / "summary.json")
    split = read(OUT / "protocol.json")["split"]
    assert len(set(sum(split.values(), []))) == sum(map(len, split.values())) == 28
    assert len(study["sessions"]) == 6
    assert {(r["planner"], r["policy"]) for r in study["sessions"]} == {
        (f, p) for f in FAMILIES for p in POLICIES
    }
    statuses = Counter()
    traces = set()
    for session in study["sessions"]:
        folder = OUT / "sessions" / (session["planner"] + "-" + session["policy"])
        rows = slots(folder)
        for i, x in enumerate(rows):
            assert x["slot"] == i + 1
            expected = (
                combine(rows[:i]) if session["policy"] == "autoopt_full" else None
            )
            assert x["automatic"] == (expected is not None)
            if expected:
                assert tuple(x["state"]) == expected
            statuses[x["status"]] += 1
            if x["valid"]:
                for level in ("L0", "L1"):
                    check_pairs(x[level], level)
                    assert x[level]["source_sha256"] == x["source_sha256"]
        seal = read(folder / "seal.json")
        promoted = sorted(
            (r for r in rows if r["valid"]), key=lambda r: -r["L1"]["speedup"]
        )[:2]
        assert [r["state"] for r in promoted] == [r["state"] for r in seal["tested"]]
        winner = list(BASE)
        best = 1
        for r in seal["tested"]:
            check_pairs(r["L2"], "L2")
            assert r["L2"]["source_sha256"] == rows[r["slot"] - 1]["source_sha256"]
            if r["L2"]["speedup"] > best:
                best = r["L2"]["speedup"]
                winner = r["state"]
        assert winner == seal["winner"] and "/".join(winner) == session["winner"]
        end = read(folder / "holdout.json")
        if tuple(winner) != BASE:
            chosen = next(x for x in rows if x.get("state") == winner and x["valid"])
            assert chosen["source_sha256"] == end["source_sha256"]
        check_pairs(end, "L3")
        traces.add(end["samples"][0]["trace_sha256"])
        assert (
            end == session["holdout"] and end["tiles"] == 14 and end["requests"] == 59
        )
        ratio = 1 if tuple(winner) == BASE else end["speedup"]
        assert isclose(ratio, session["speedup"])
    assert len(traces) == 1
    return dict(slots=dict(statuses), holdouts=6, worker=check_worker(study))


if __name__ == "__main__":
    print(json.dumps(check()))
