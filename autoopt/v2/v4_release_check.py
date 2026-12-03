"""Verify exported evidence, study splits and absence of configured private identifiers."""

import collections
import json
from pathlib import Path
import stat

from .privacy import private_identifiers
from .schemas import ROOT
from .v4_evidence import slot_ledger

DOCS = ROOT.parent / "docs"
EXP5 = ROOT / "runs/paper-exp5-live-open-evolution"
EXP6 = ROOT / "runs/paper-exp6-h20-closed-loop"


def read(path):
    return json.loads(path.read_text())


def verify_sessions(study, expected_sessions, expected_slots):
    records = sorted((study / "sessions").glob("*/result.json"))
    assert len(records) == expected_sessions
    inputs = read(study / "protocol.json")["shapes"]
    for name, levels in inputs.items():
        assert len(set(map(tuple, levels.values()))) == 4
        if name == "c2_cnn":
            segments = sorted(levels.values())
            assert all(a[1] <= b[0] for a, b in zip(segments, segments[1:]))
    count = 0
    holdouts = 0
    for record in records:
        item = read(record)
        slots = item["slots"]
        assert [r["slot"] for r in slots] == list(range(1, 7))
        seal = read(record.parent / "holdout-seal.json")
        assert item["winner"] == seal["winner"]
        assert item["winner"] == item["holdout_winner"]["state_sha"]
        assert item["baseline"] == item["holdout_base"]["state_sha"]
        assert item["winner"] in item["validated_L2"]
        acceptable = {k: r for k, r in item["validated_L2"].items() if r["correct"]}
        assert acceptable[item["winner"]]["cycles"] == min(
            r["cycles"] for r in acceptable.values()
        )
        holdouts += int(item["holdout_winner"]["correct"])
        count += len(slots)
    assert count == expected_slots
    return {
        "sessions": len(records),
        "slots": count,
        "oracle_pass_including_fallback": holdouts,
    }


def privacy_check():
    config = ROOT / ".local_providers.json"
    remote = ROOT / ".local_remote.json"
    keys = (
        {v["api_key"] for v in read(config)["providers"].values() if v.get("api_key")}
        if config.is_file()
        else set()
    )
    tokens = [
        s.encode().lower()
        for s in [str(Path.home()), *private_identifiers(), *keys]
        if s
    ]
    counts = collections.Counter()
    files = 0
    for folder in (ROOT, DOCS):
        for path in folder.rglob("*"):
            if path in (config, remote) or not path.is_file():
                continue
            data = path.read_bytes().lower()
            assert not any(term in data for term in tokens), (
                "Private identifier in public artifact"
            )
            files += 1
            counts[path.suffix] += 1
    private = [f for f in (config, remote) if f.is_file()]
    ignores = set((ROOT / ".gitignore").read_text().splitlines())
    assert all(
        stat.S_IMODE(f.stat().st_mode) == 0o600 and f.name in ignores for f in private
    )
    return {
        "files_scanned": files,
        "configured_value_hits": 0,
        "private_config_files_excluded": len(private),
        "private_mode_0600_and_ignored": True,
    }


def verify():
    studies = {
        s: verify_sessions(ROOT / "runs" / s, n, 6 * n)
        for s, n in [
            ("paper-exp5-live-open-evolution", 32),
            ("paper-exp5-transport-v1", 24),
            ("paper-exp5-open", 32),
        ]
    }
    additional = ROOT / "runs/paper-exp5-codex-policy-controls"
    if (additional / "summary.json").exists():
        studies[additional.name] = verify_sessions(additional, 16, 96)
    decisions = 0
    for study in (EXP5, ROOT / "runs/paper-exp5-transport-v1", additional):
        exported = [
            json.loads(line)
            for line in (study / "decisions.jsonl").read_text().splitlines()
        ]
        if slot_ledger(study) != exported:
            raise ValueError(
                f"Reconstructed decisions differ from the export in {study.name}"
            )
        decisions += len(exported)
    assert decisions == 432
    pa2 = read(EXP6 / "pa2/protocol.json")["groups"]
    a, b = ({t["sha256"] for t in pa2[k]} for k in ("search", "holdout"))
    assert len(a) == len(b) == 14 and not (a & b)
    hard = read(EXP5 / "summary.json")["provider_calls"]
    assert (
        hard["deepseek_r1"]["attempts"] == 144 and hard["deepseek_r1"]["success"] == 0
    )
    h20 = read(EXP6 / "h20-summary.json")
    for data in h20["workloads"].values():
        assert data["measured"] or data.get("paired_speedups") is None
    gpu_pairs = read(EXP6 / "pa2/native.json")["fresh_pairs"]
    privacy = privacy_check()
    result = {
        "verified_decisions": decisions,
        "studies": studies,
        "pa2_split_sha_overlap": len(a & b),
        "pa2_snapshots": [len(a), len(b)],
        "h20_device_measured": {k: v["measured"] for k, v in h20["workloads"].items()},
        "native_fresh_pairs": gpu_pairs,
        "publication_privacy": privacy,
    }
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
