"""Verify frozen data and extract CUDA sources and evidence into a new directory.

No CUDA installation is needed. No source is compiled or executed.
For template_only, A is the template and B is the matched V13 selection.
For other measured methods, A is the scalar baseline and B is the selection.
"""

import argparse
import json
import lzma
import os
from hashlib import sha256
from pathlib import Path
from statistics import mean

import verify_multiseed as v13

FIXED = ("baseline", "vendor", "vendor_refresh")
TEMPLATE = "template_only"
REFRESH = "vendor_refresh"


def archive(directory, version, expected):
    payload = lzma.decompress((directory / f"{version}_sessions.json.xz").read_bytes())
    v13.check(sha256(payload).hexdigest() == expected, f"{version} archive mismatch")
    return json.loads(payload), json.loads(
        (directory / f"{version}_summary.json").read_bytes()
    )


def bundle(w, m, seed, split):
    v13.check((m in FIXED) == (seed is None), "Only searched methods require --seed")
    v13.check(m != REFRESH or w == "open_spmv_csr", "vendor_refresh is CSR only")
    old, summary = archive(v13.DIRECTORY, "v13", v13.RAW_SHA256)
    v13.validate(summary, old)
    roster = v13.selections(old)
    files = {}
    info = {
        "workload": w,
        "method": m,
        "seed": seed,
        "split": split,
        "shape_and_input": old["shapes"][split][w],
        "archives": {"v13": v13.RAW_SHA256},
        "status": "complete",
    }

    def add(label, raw, cid):
        files[f"{label}.cu"] = raw["sources"][cid].encode()
        files[f"{label}_audit.cu"] = raw["audited_sources"][cid].encode()

    add("baseline", old, roster[w, "baseline", None])
    a, b = "baseline", "selected"
    blocks = []
    if m == "baseline":
        info["status"] = "reference_only"
    elif m in (TEMPLATE, REFRESH):
        import verify_ablation as v14

        raw, summary = archive(v14.ROOT, "v14", v14.RAW_SHA256)
        v13.compare(
            summary, {**v14.summarize(raw), "raw_sha256": v14.RAW_SHA256}, "v14"
        )
        info["archives"]["v14"] = v14.RAW_SHA256
        info["post_hoc"] = True
        if m == TEMPLATE:
            cell = raw["direct"][f"{split}/{w}/s{seed}"]
            blocks, info["fresh"] = cell["blocks"], cell["fresh"]
            a, b = "selected", "stream_evolve"
            add(b, old, roster[w, v13.NEW, seed])
        else:
            cell = raw["csr"][split]
            blocks, info["fresh"] = [cell["request"]], cell["refresh"]
        add("selected", raw, info["fresh"]["parents"]["A" if m == TEMPLATE else "B"])
    else:
        label = f"{split}/{w}/{m}" + (f"_s{seed}" if seed else "")
        v13.check(label in old["cells"], "Method was not evaluated on this split")
        cell = old["cells"][label]
        add("selected", old, roster[w, m, seed])
        if cell["status"] == "invalid":
            info.update(status="invalid", failure=cell["failure"])
        else:
            blocks, info["fresh"] = [cell["request"]], cell["fresh"]
            if "activity" in cell:
                info["activity"] = cell["activity"]

    hashes = {name: sha256(data).hexdigest() for name, data in files.items()}
    info["sha256"] = hashes
    if blocks:
        info["arms"] = {"A": a, "B": b}
        info["same_source"] = hashes[a + ".cu"] == hashes[b + ".cu"]
        info["request_blocks"] = []
        for obs in [info["fresh"], *blocks]:
            suffix = "_audit.cu" if obs is info["fresh"] else ".cu"
            check = {
                role: hashes[label + suffix] for role, label in info["arms"].items()
            }
            v13.check(
                obs["compiled_source_sha256"] == check, "Selected source mismatch"
            )
        for block in blocks:
            scores = {
                o: mean(v13.ratios(block[o], o, "request_ms")[0]) for o in v13.ORDERS
            }
            info["request_blocks"].append({**block, "request_ratio_A_over_B": scores})
    files["record.json"] = (json.dumps(info, indent=2, allow_nan=False) + "\n").encode()
    return info["status"], files


def write_new(path, files):
    # The parent must exist. Never use an archive string as a filesystem path.
    v13.check(
        path.name and ".." not in path.parts, "Choose a new directory without '..'"
    )
    path.mkdir(mode=0o700)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:

        def create(name, flags):
            return os.open(name, flags | os.O_NOFOLLOW, 0o600, dir_fd=fd)

        for name, data in files.items():
            v13.check(name == Path(name).name and name != "..", "Invalid output name")
            with open(name, "xb", opener=create) as out:
                out.write(data)
    finally:
        os.close(fd)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--workload", required=True, choices=v13.WORKLOADS)
    cli.add_argument(
        "--method", required=True, choices=(*v13.METHODS, *FIXED, TEMPLATE)
    )
    cli.add_argument(
        "--seed",
        type=int,
        choices=v13.SEEDS,
        help="Omit for baseline and vendor programs",
    )
    cli.add_argument("--split", default="replay", choices=v13.SPLITS)
    cli.add_argument(
        "--output", required=True, type=Path, help="New directory in an existing parent"
    )
    args = cli.parse_args()
    try:
        status, files = bundle(args.workload, args.method, args.seed, args.split)
        write_new(args.output, files)
    except (ValueError, KeyError, OSError, lzma.LZMAError) as exc:
        cli.error(str(exc))
    if status == "invalid":
        print("INVALID: changed-input check failed. No score is reported.")
    print(status, args.output / "record.json")


if __name__ == "__main__":
    main()
