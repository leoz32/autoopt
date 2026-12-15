"""Recompute the held-out policy comparison using matched CUDA triples."""

import csv
from collections import defaultdict, Counter
from pathlib import Path
from statistics import geometric_mean as gm
from math import isfinite


def verify(path):
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    groups = defaultdict(dict)
    policies = ("vanilla_reactive", "single_layer", "autoopt_full")
    assert len(rows) == 276 and Counter(r["source"] for r in rows) == {
        "fill": 90,
        "original": 186,
    }
    assert sum(r["source"] == "fill" and r["status"] == "eligible" for r in rows) == 81
    for r in rows:
        key = r["model"], r["target"], r["task"]
        p = r["policy"]
        assert p in policies and p not in groups[key]
        assert r["status"] in ("NE", "eligible")
        if r["status"] == "NE":
            assert not r["l3"] and not r["baab"]
        else:
            for k in ("l3", "baab") if key[2].startswith("cuda_") else ("l3",):
                assert isfinite(float(r[k])) and float(r[k]) > 0
        groups[key][p] = r
    assert len(groups) == 92 and all(len(g) == 3 for g in groups.values())
    assert Counter(
        r["task"].split("_")[0] for r in rows if r["status"] == "eligible"
    ) == {"cuda": 212, "sim": 38, "eda": 12}
    for phase in ("combined", "fill"):
        print(phase, "model n | ABBA React One Full | BAAB React One Full")
        pooled = []
        for model in sorted({k[0] for k in groups}):
            matched = [
                g
                for (m, _, task), g in groups.items()
                if m == model
                and task.startswith("cuda_")
                and all(
                    r["status"] == "eligible"
                    and (phase == "combined" or r["source"] == phase)
                    for r in g.values()
                )
            ]
            if matched:
                pooled.extend(matched)
                print(
                    model,
                    len(matched),
                    *[
                        f"{gm(float(g[p][k]) for g in matched):.3f}"
                        for k in ("l3", "baab")
                        for p in policies
                    ],
                )
        assert len(pooled) == (69 if phase == "combined" else 22)
        for k in ("l3", "baab"):
            print(
                k,
                "Full/React, Full/One",
                *[
                    f"{gm(float(g[policies[2]][k]) / float(g[p][k]) for g in pooled):.4f}"
                    for p in policies[:2]
                ],
            )
    return rows


if __name__ == "__main__":
    verify(Path(__file__).with_name("policy_matrix.csv"))
