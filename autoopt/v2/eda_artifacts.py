"""Recompute the worker marker multiset and source-change evidence from saved local reports."""

import argparse
import difflib
import hashlib
import json
import re
from pathlib import Path


def evidence(bundle):
    from eda_worker import CASE, CPU_MARKERS, DRT, sha

    reports = {}
    marker_sets = {}
    for path in sorted(Path("native-trials").glob("*/worker.drc.rpt")):
        saved = path.with_name("result.json")
        if not saved.is_file():
            continue
        records = []
        for item in re.split(
            r"^[ \t]*violation type:[ \t]*", path.read_text(), flags=re.M
        )[1:]:
            kind, sources, box = [x.strip() for x in item.splitlines() if x.strip()]
            records.append((kind, sorted(sources.removeprefix("srcs:").split()), box))
        encoded = lambda value: json.dumps(
            value, separators=(",", ":"), ensure_ascii=False
        ).encode()
        signature = hashlib.sha256(encoded(sorted(records))).hexdigest()
        saved_result = json.loads(saved.read_bytes())
        if (
            saved_result["geometry_sha256"] != signature
            or sha(path) != saved_result["report_sha256"]
        ):
            raise ValueError("report no longer agrees with recorded measurement")
        reports[path.parent.name] = dict(
            report_sha256=sha(path),
            geometry_sha256=signature,
            exact=signature == CPU_MARKERS and len(records) == 107,
        )
        marker_sets[signature] = sorted(
            hashlib.sha256(encoded(row)).hexdigest() for row in records
        )
    original = (DRT / "dr/FlexGridGraph_maze.cpp").read_text().splitlines()
    changes = {}
    for name in ("retain", "early", "indexed", "retain-early"):
        current = Path(name, "maze.cpp").read_text().splitlines()
        changes[name] = "\n".join(
            difflib.unified_diff(
                original,
                current,
                fromfile="baseline/maze.cpp",
                tofile=name + "/maze.cpp",
                n=0,
                lineterm="",
            )
        )
    case = bundle / "case" / CASE
    return dict(
        reports=reports,
        marker_multisets_sha256_each=marker_sets,
        diffs=changes,
        worker_inputs={
            str(p.relative_to(case)): sha(p)
            for p in sorted(case.rglob("*"))
            if p.is_file()
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle", type=Path)
    print(json.dumps(evidence(ap.parse_args().bundle)))
