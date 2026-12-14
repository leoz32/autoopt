"""Validate the public checkout, including records stored in compressed archives."""

import argparse
import io
import shutil
import sys
import subprocess
import tempfile
import gzip
import hashlib
import json
import lzma
from pathlib import Path
import re
import runpy
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = (
    b"s" + b"k-",
    b"gh" + b"o_",
    b"gh" + b"p_",
    b"AI" + b"za",
    b"300" + b"22",
    b".".join((b"aiep", b"ucas", b"ac", b"cn")),
    b"GPT_" + b"V",
    b"oc_s" + b"k_",
    b"/Users/" + b"leo",
)
policy = runpy.run_path(str(ROOT / "autoopt/v2/privacy.py"))
FORBIDDEN += tuple(x.encode() for x in policy["LAB"] + policy["PORTS"])
CREDENTIAL = re.compile(
    rb"(?:oc_s[k]_[A-Za-z0-9_-]+|s[k][-][A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9]{12,}|"
    rb"github_pat_[A-Za-z0-9_]{20,}|A[I]za[A-Za-z0-9_-]{20,}|"
    rb"-----BEGIN (?:OPENSSH |EC |RSA |DSA |ENCRYPTED )?PRIVATE KEY-----)"
)
FIXTURE_TAR_SHA = "4df699d8256b7b79d5c709ca9c44e51a316a328d416fcd71b9c0ad53477facf6"
DENIED = {
    ".local_privacy.json",
    ".local_providers.json",
    ".local_remote.json",
    ".DS_Store",
    "__pycache__",
    ".locks",
    ".deterministic",
    "gpu_course_sync_20261122",
}


CJK = re.compile(
    r"[\u3000-\u303f\u3400-\u9fff\uf900-\ufaff\uff00-\uffef\U00020000-\U000323af]"
)
PRIVATE_ADDRESS = re.compile(
    rb"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))"
    rb"\.\d{1,3}\.\d{1,3}(?![\d.])"
)
PRIVATE_PATH = re.compile(rb"/(?:Users|home)/[a-zA-Z0-9_][\w.-]*/")
LOCAL_HOST = re.compile(
    rb"(?i)\b[\w-]*(?:macbook|imac|mac-mini|mac-studio)[\w-]*\.local\b"
)
MANUSCRIPT_EXTENSIONS = {".pdf", ".tex", ".bib", ".bst", ".cls", ".bbl"}
PRIVATE_NAMES = {"targets.json", "paper_evidence_summary.md"}


def check_name(name):
    path = Path(name.replace("\\", "/").lower())
    if (
        CJK.search(name)
        or "paper" in path.parts
        or path.suffix in MANUSCRIPT_EXTENSIONS
        or path.name in PRIVATE_NAMES
        or set(path.parts) & {entry.lower() for entry in DENIED}
        or path.name.startswith("gpt_")
        or path.name.endswith(".local.md")
    ):
        raise ValueError(f"Excluded publication path: {name}")


def scan(data, label):
    if any(
        rule.search(data)
        for rule in (CREDENTIAL, PRIVATE_ADDRESS, PRIVATE_PATH, LOCAL_HOST)
    ) or any(p in data for p in FORBIDDEN):
        raise ValueError(f"Credential or prohibited literal in {label}")
    if data.startswith(b"%PDF-") or re.search(
        rb"\\documentclass(?:\[[^\]]*\])?\{", data
    ):
        raise ValueError(f"Manuscript content in {label}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        # Binary logits, images and compressed streams have no text encoding.
        # Members of supported archives are checked independently below.
        if Path(label).suffix.lower() in {
            ".py",
            ".md",
            ".js",
            ".mjs",
            ".json",
            ".jsonl",
            ".svg",
            ".html",
            ".css",
            ".csv",
            ".txt",
            ".yaml",
            ".yml",
            ".cpp",
            ".cu",
        }:
            raise ValueError(f"Invalid UTF-8 text in {label}") from None
        return
    if CJK.search(text):
        raise ValueError(f"CJK text in {label}")
    if r"\u" in text and (
        label.endswith((".json", ".jsonl")) or text.lstrip().startswith(("{", "["))
    ):
        for code in re.findall(r"\\u([0-9a-fA-F]{4})", text):
            if CJK.fullmatch(chr(int(code, 16))):
                raise ValueError(f"Escaped CJK text in {label}")


def inspect_content(data, name):
    """Apply the same rules to working files, Git blobs and nested archive members."""
    check_name(name)
    scan(name.encode(), "filename")
    scan(data, name)
    if data.startswith(b"PK\x03\x04"):
        count = 0
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for entry in archive.infolist():
                check_name(entry.filename)
                if not entry.is_dir():
                    count += 1 + inspect_content(archive.read(entry), entry.filename)
        return count
    if data.startswith((b"\x1f\x8b", b"\xfd7zXZ")):
        raw = (
            gzip.decompress(data)
            if data.startswith(b"\x1f\x8b")
            else lzma.decompress(data)
        )
        if name.endswith((".tgz", ".tar.gz", ".tar.xz")) or raw[257:262] == b"ustar":
            data = raw
            if Path(name).name in {"epoch_tiles.tgz", "epoch_tiles.tar.xz"}:
                if hashlib.sha256(data).hexdigest() != FIXTURE_TAR_SHA:
                    raise ValueError("Unexpected routing fixture fingerprint")
        else:
            inner = (
                str(Path(name).with_suffix("")) if Path(name).suffix else name + ".data"
            )
            return 1 + inspect_content(raw, inner)
    if data[257:262] != b"ustar" and not name.endswith(
        (".tar", ".tgz", ".tar.gz", ".tar.xz")
    ):
        return 0
    count = 0
    tiles = set()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for entry in archive:
            check_name(entry.name)
            if entry.isdir():
                continue
            if not entry.isfile():
                raise ValueError("Unexpected archive link or special file")
            path = Path(entry.name)
            if name.endswith("evidence.tar.xz") and path.suffix not in {
                ".json",
                ".jsonl",
            }:
                raise ValueError("Unexpected experiment archive member")
            if Path(name).name in {"epoch_tiles.tgz", "epoch_tiles.tar.xz"}:
                if path.parent.as_posix() != "tiles" or path.suffix not in {
                    ".maze",
                    ".meta",
                }:
                    raise ValueError("Unexpected routing fixture member")
                tiles.add(path)
            count += 1 + inspect_content(archive.extractfile(entry).read(), entry.name)
    if tiles:
        graphs = {p for p in tiles if p.suffix == ".maze"}
        if len(graphs) != 28 or tiles != graphs | {
            p.with_suffix(".maze.meta") for p in graphs
        }:
            raise ValueError("Expected 28 complete graph/metadata pairs")
    return count


def scan_tree(data, oid_bytes):
    # Git tree entries contain a mode, a UTF-8 name, a NUL and a binary object ID.
    offset = 0
    while offset < len(data):
        end = data.index(b"\0", offset)
        name = data[offset:end].split(b" ", 1)[1].decode("utf-8")
        check_name(name)
        scan(name.encode(), "tree entry")
        offset = end + 1 + oid_bytes


def verify_v10():
    directory = ROOT / "autoopt/runs/paper-v10-self-evolving"
    summary = json.loads((directory / "v10_summary.json").read_bytes())
    with lzma.open(directory / "v10_sessions.json.xz", "rt", encoding="utf-8") as stream:
        raw = json.load(stream)
    if any("counters" in t for s in raw["cyclesim_sessions"] for t in s["trials"]):
        raise ValueError("Unexpected raw CycleSim counters")
    if summary["pa2_gpu"]["session_count"] != len(raw["pa2_gpu_sessions"]):
        raise ValueError("Routing session count differs between archive and summary")
    routing = {}
    for session in raw["pa2_gpu_sessions"]:
        for method, result in session["methods"].items():
            key = (session["host"], method, session["model"], session["seed"])
            if key in routing or result["exact_match"] is not True:
                raise ValueError("Duplicate or incorrect held-out routing measurement")
            routing[key] = (result["l3_speedup_vs_cpu"], result["l3_speedup_vs_serial_gpu"])
    for host, methods in summary["pa2_gpu"]["by_host"].items():
        for method, group in methods.items():
            if "observations" in group:
                for row in group["observations"]:
                    key = (host, method, row["model"], row["seed"])
                    measured = (row["l3_speedup_vs_cpu"], row["l3_speedup_vs_serial_gpu"])
                    if measured != routing[key] or not row["exact_match"]:
                        raise ValueError("Held-out routing speedup differs from the archived session")

    groups = summary["open_cuda"]
    sessions = raw.get("open_cuda_sessions", [])
    expected = sorted((host, task, method, seed) for host, tasks in groups["sessions"].items()
                      for task, methods in tasks.items() for method, group in methods.items()
                      for seed in group["seeds"])
    if expected != sorted((s["host"], s["workload"], s["method"], s["seed"]) for s in sessions):
        raise ValueError("Open CUDA session coverage differs between archive and summary")
    audit = groups.get("audit", {})
    if raw.get("open_cuda_audit", {}) != audit:
        raise ValueError("Open CUDA audit decisions differ between archive and summary")
    accepted = set(audit.get("accepted", []))
    if accepted != {s["tag"] for s in sessions if s["host"] == "a100"} or (
        accepted & (set(audit.get("failed", {})) | set(audit.get("pending", {})))
    ):
        raise ValueError("Open CUDA archive includes unverified A100 results")
    verified = {
        (session, role, r["workload"], r["seed"], r["cid"], r["level"])
        for doc in raw.get("open_cuda_audits", {}).values() for r in doc["rows"]
        if r.get("fresh_inputs_ok") is True for session, role in r["roles"]
    }
    pairs = {
        (tag, pair["workload"], pair["seed"], pair["checkpoint"], pair["candidate_cid"]): pair
        for doc in raw.get("open_cuda_audits", {}).values() for pair in doc.get("paired_kernel", [])
        for tag in pair["sessions"] if pair["status"] == "ok" and pair["level"] == "L3"
    }
    paired_count = 0
    for s in sessions:
        if s["tag"] not in accepted:
            continue
        stages = [(name, cp["cid"], level) for name, cp in s["checkpoints"].items() for level in ("L2", "L3")]
        stages.extend((f"slot{t['slot']}", t["cid"], "L1") for t in s["trials"] if t.get("promoted_champion"))
        for role, cid, level in stages:
            if (s["tag"], role, s["workload"], s["seed"], cid, level) not in verified:
                raise ValueError(f"Missing independent replay of {s['tag']}/{role}/{level}")
        final = f"B{s['total_slots']}"
        pair = pairs[s["tag"], s["workload"], s["seed"], final, s["checkpoints"][final]["cid"]]
        baseline = (s["tag"], "baseline", s["workload"], s["seed"], pair["baseline_cid"], "L3")
        if baseline not in verified:
            raise ValueError("Kernel comparison uses an unverified baseline")
        group = groups["sessions"][s["host"]][s["workload"]][s["method"]]
        observation, = [o for o in group["observations"] if (o["seed"], o["model"]) == (s["seed"], s["model"])]
        if (observation["kernel_status"] != "paired_activity" or
            observation["kernel_ms"] != pair["ABBA"]["cand_kern_ms"]):
            raise ValueError("Kernel latency differs from the independent activity measurement")
        for order in ("ABBA", "BAAB"):
            block = pair[order]
            if (observation["kern_" + order.lower()] != block["kern_speedup"] or
                [r["role"] for r in block["records"]] != list(order)):
                raise ValueError("Kernel speedup or arm order differs from the independent measurement")
            for arm in block["records"]:
                if len(arm["samples"]) != pair["reps_per_arm"] or any(
                    not r["fresh_inputs_ok"] or r["kernel_count"] < 1 or not r["activity_ms"] > 0
                    for r in arm["samples"]
                ):
                    raise ValueError("Incomplete kernel activity samples")
        paired_count += 1
    for key in ("matched_opentuner", "matched_vendors"):
        controls = sorted((host, task, seed) for host, tasks in groups.get(key, {}).items()
                          for task, group in tasks.items() for seed in group["seeds"])
        actual = raw.get("open_cuda_" + key, [])
        if controls != sorted((s["host"], s["workload"], s["seed"]) for s in actual):
            raise ValueError(f"Missing {key} records")
    from verify_matched import verify_matched
    matched = verify_matched(summary, raw)
    return {"matched_a100": matched, "open_cuda_sessions": len(sessions), "a100_audited": len(accepted), "paired_kernel": paired_count,
            "pa2_gpu_sessions": len(raw["pa2_gpu_sessions"])}


def verify_current_records():
    from pack_studies_v6 import verify

    runs = ROOT / "autoopt" / "runs"
    frozen = runs / "paper-exp5-transport-v1/frozen-code"
    for name, rule in json.loads(
        (frozen / "source-normalization.json").read_bytes()
    ).items():
        data = (frozen / name).read_bytes()
        omit = set(rule["delete_byte_offsets_zero_based"])
        restored = bytes(v for i, v in enumerate(data) if i not in omit)
        if hashlib.sha256(restored).hexdigest() != rule["registered_sha256"]:
            raise ValueError("Frozen source reconstruction failed")
    manifests = sorted(runs.glob("paper-*/release-index.json"))
    for manifest in manifests:
        verify(manifest.parent)
    interleaved = runs / "paper-exp8-multimodel-interleaved"
    if len(manifests) != 7:
        raise ValueError("Expected seven indexed studies")
    reg = json.loads((interleaved / "protocol.json").read_text())["source_sha"]
    runtime = json.loads((interleaved / "runtime-manifest.json").read_text())
    transport = json.loads((interleaved / "transport-at-dispatch.json").read_text())
    source = "".join(transport["utf8_lines"]).encode()
    if hashlib.sha256(source).hexdigest() != runtime["transport_source_sha256"]:
        raise ValueError("Archived campaign transport differs from registered source")
    normalization = json.loads((interleaved / "source-normalization.json").read_text())
    for name, expected in reg.items():
        data = (ROOT / "autoopt" / "v2" / name).read_bytes()
        if name == "exp5.py":
            if hashlib.sha256(data).hexdigest() != normalization["release_sha256"]:
                raise ValueError("Unexpected public evaluator identity")
            rule = normalization["replace_utf8_hex"]
            data = data.replace(
                bytes.fromhex(rule["from"]), bytes.fromhex(rule["to"]), rule["count"]
            )
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Registered evaluator fingerprint differs for " + name)
    return len(manifests)


def verify_platforms():
    """Recompute the published decisions in isolation, including CI on Linux."""
    from pack_platforms import verify

    count = verify()
    checks = (
        ("autoopt.v2.exp10_sim_report", "--verify"),
        ("autoopt.v2.verify_gpu",),
        ("autoopt.v2.check_gpu_targets",),
        ("autoopt.v2.check_timeslice",),
        ("autoopt.v2.paired_evidence",),
        ("autoopt.v2.v4_release_check",),
        ("autoopt.v2.check_eda",),
        ("autoopt.v2.check_flagships",),
        ("autoopt.v2.cluster_evidence", "audit"),
        ("autoopt.web.check_platforms",),
    )
    with tempfile.TemporaryDirectory() as directory:
        checkout = Path(directory) / "review"
        shutil.copytree(
            ROOT, checkout, symlinks=True, ignore=shutil.ignore_patterns(".git")
        )
        for command in checks:
            subprocess.run(
                [sys.executable, "-B", "-m", *command],
                cwd=checkout,
                check=True,
                stdout=subprocess.DEVNULL,
                timeout=120,
            )
    return count


def history(revision):
    if (
        subprocess.check_output(
            ["git", "rev-parse", "--is-shallow-repository"], cwd=ROOT
        ).strip()
        == b"true"
    ):
        raise ValueError("History verification requires a full clone")
    tip = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"],
        cwd=ROOT,
    ).strip()
    objects = subprocess.check_output(
        ["git", "rev-list", "--objects", tip], cwd=ROOT
    ).splitlines()
    with subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as reader:
        for record in objects:
            oid = record.split(b" ", 1)[0]
            reader.stdin.write(oid + b"\n")
            reader.stdin.flush()
            actual, kind, size = reader.stdout.readline().split()
            data = reader.stdout.read(int(size))
            if (
                actual != oid
                or len(data) != int(size)
                or reader.stdout.read(1) != b"\n"
            ):
                raise ValueError("Incomplete Git object")
            if kind == b"tree":
                scan_tree(data, len(oid) // 2)
            elif kind == b"blob":
                name = record.partition(b" ")[2].decode("utf-8") or oid.decode()
                inspect_content(data, name)
            else:
                scan(data, kind.decode() + " " + oid.decode())
        reader.stdin.close()
    if reader.returncode:
        raise ValueError("Git object traversal failed")
    return {
        "tip": tip.decode(),
        "reachable_objects": len(objects),
        "literal_matches": 0,
        "cjk_matches": 0,
        "manuscripts": 0,
    }


def inspect():
    from verify_multiseed import verify_multiseed
    from verify_ablation import verify_ablation

    total = files = expanded = largest = 0
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if ".git" in rel.parts:
            continue
        check_name(str(rel))
        if path.is_dir() and not path.is_symlink():
            continue
        if path.is_symlink() and (
            not path.resolve().is_relative_to(ROOT / "autoopt/runs")
            or not path.is_file()
        ):
            raise ValueError(f"Unresolved or external link: {rel}")
        if path.suffix in {
            ".pyc",
            ".pyo",
            ".o",
            ".dylib",
            ".so",
            ".maze",
        } or path.name in {"ntsim", "replay"}:
            raise ValueError(f"Build or extraction output: {rel}")
        if not path.is_file():
            raise ValueError(f"Unexpected filesystem entry: {rel}")
        size = path.lstat().st_size
        scan(str(rel).encode(), "filename")
        if path.is_symlink():
            scan(path.readlink().as_posix().encode(), str(rel))
        else:
            data = path.read_bytes()
            expanded += inspect_content(data, str(rel))
            largest = max(largest, size)
            if size >= 20_000_000:
                raise ValueError(f"File reaches the 20 MB limit: {rel}")
            if size > 1 and (
                data.startswith(b"\x7fELF")
                or data[:4]
                in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe")
            ):
                raise ValueError(f"Unexpected compiled executable: {rel}")
        total += size
        files += 1
    for name in ["platforms", "transfer", "evolution", "guardrails"]:
        if (
            not (ROOT / "docs/demo" / f"studio-{name}.png")
            .read_bytes()
            .startswith(b"\x89PNG\r\n\x1a\n")
        ):
            raise ValueError("Missing Studio capture")
    figures = ROOT / "docs/figures"
    if {p.name for p in figures.glob("*.svg")} != {f"f{i}.svg" for i in range(1, 13)}:
        raise ValueError("Expected twelve generated SVG figures")
    if total >= 30_000_000:
        raise ValueError(f"Release payload is {total:,} bytes (limit 30 MB)")
    return dict(
        files=files,
        payload_bytes=total,
        largest_file_bytes=largest,
        expanded_records_checked=expanded,
        verified_study_manifests=verify_current_records(),
        verified_v10_records=verify_v10(),
        verified_v13_records=verify_multiseed(),
        verified_v14_records=verify_ablation(),
        verified_platform_records=verify_platforms(),
        credential_matches=0,
        cjk_matches=0,
        manuscripts=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", metavar="REVISION")
    args = parser.parse_args()
    report = inspect()
    if args.history:
        report["history"] = history(args.history)
    print(json.dumps(report, indent=2))
