"""Compare measured chip-level QoR in two OpenROAD flow reports."""
import argparse
import collections
import csv
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

def read_run(path, drc, lvs):
    with path.open(newline="") as src:
        rows = list(csv.DictReader(src))
    if len(rows) != 1:
        raise ValueError(f"expected one row: {path}")
    row = rows[0]
    data = {"csv": str(path)}
    for key in ("total_cells", "chip_area_um2", "WNS", "TNS", "DRV_count"):
        try:
            value = float(row[key])
            if not math.isfinite(value):
                raise ValueError
            if key in ("total_cells", "chip_area_um2") and value <= 0:
                raise ValueError
            if key in ("total_cells", "DRV_count") and (not value.is_integer() or value < 0):
                raise ValueError
        except (TypeError, KeyError, ValueError, OverflowError):
            value = None
        data[key] = value
    data.update({k: row.get(k) for k in ("DRC_result", "LVS_result")})
    if drc:
        root = ET.parse(drc).getroot()
        if root.tag != "report-database" or root.findtext("top-cell") != "NutShellGPUbackend" or root.find("items") is None:
            raise ValueError(f"unexpected KLayout report structure or design: {drc}")
        counts = collections.Counter(x.findtext("category") for x in root.findall("items/item"))
        data["foundry_drc_items"] = sum(counts.values())
        data["foundry_drc_by_rule"] = dict(counts)
    if lvs:
        log = lvs.read_text(errors="replace")
        success = "Congratulations" in log
        failure = "don't match" in log
        data["lvs_log_result"] = "Pass" if success and not failure else ("Fail" if failure else "Unknown")
    return data

def compare(base, candidate):
    checks = {}
    for key in ("total_cells", "chip_area_um2", "WNS", "TNS", "DRV_count"):
        a, b = base[key], candidate[key]
        if a is None or b is None:
            status = "missing"
        elif key in ("total_cells", "chip_area_um2"):
            status = "pass" if a == b else "fail"
        elif key == "DRV_count":
            status = "pass" if b <= a else "fail"
        else:
            status = "pass" if b >= a else "fail"
        checks[key] = status
    for name, tag in (("DRC", "foundry_drc_items"), ("LVS", "lvs_log_result")):
        reported = candidate[name+"_result"]
        evidence = candidate.get(tag)
        if reported == "Fail" or (evidence is not None and
                (evidence > 0 if name == "DRC" else evidence == "Fail")):
            checks[name] = "fail"
        elif reported == "Pass" and evidence == (0 if name == "DRC" else "Pass"):
            checks[name] = "pass"
        else:
            checks[name] = "missing"
    status = "fail" if "fail" in checks.values() else ("missing" if "missing" in checks.values() else "pass")
    return {"checks": checks, "chip_qor_gate": status}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline_csv", type=Path)
    ap.add_argument("candidate_csv", type=Path)
    for role in ("baseline", "candidate"):
        ap.add_argument(f"--{role}-drc", type=Path, help="foundry drc_klayout.lyrdb")
        ap.add_argument(f"--{role}-lvs-log", type=Path, help="reference 10_lvs.log")
    args = ap.parse_args()
    base = read_run(args.baseline_csv, args.baseline_drc, args.baseline_lvs_log)
    test = read_run(args.candidate_csv, args.candidate_drc, args.candidate_lvs_log)
    result = dict(baseline=base, candidate=test, **compare(base, test))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return {"pass": 0, "fail": 1, "missing": 2}[result["chip_qor_gate"]]

if __name__ == "__main__":
    raise SystemExit(main())
