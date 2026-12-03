"""Replay a real NutShellGPU DRT worker in the course's local x86 Docker image."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile

DRT = Path(__file__).resolve().parents[2] / "pa2_gpu_drt"
IMAGE = "efabless/openlane:2024.09.22"
IMAGE_ID = "sha256:8f2021abf12d55915117cf15836a714622d211bf6c65edceda569fbe39e1d057"
WORKER = "workerx193200_y193200"
ARCHIVE = DRT / "results" / "worker" / (WORKER + ".tgz")
DRIVER = DRT / "profile" / "replay_worker.py"
ARCHIVE_SHA = "5d0443d53397b4cff4622a3941d9f785c7123c07c4685ac46362c99c4d78604e"
SHA = "8b1528a7fdefc0bfa4185da5646b97d75ad71a585a121f168df80ab1bab4c802"
OPENROAD = "b16bda7e82721d10566ff7e2b68f1ff0be9f9e38"
SCOPE = "PA2 OpenROAD process / one epoch-0 CPU DRT worker / 148 intersecting guide nets"
TCACHE_COUNTS = (4, 16, 32, 64)

def validate_inputs():
    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA:
        raise ValueError("worker archive does not match the course capture")

def observed(directory):
    summaries = list(directory.glob("replay-*/summary.json"))
    if len(summaries) != 1:
        raise RuntimeError(f"expected a single replay summary in {directory}")
    summary = json.loads(summaries[0].read_text())
    report = summary.get("drc") or {}
    correct = (summary["rc"] == 0 and summary["returned"] and summary["worker_updated"] == "true"
               and summary["reported_final_markers"] == 107 and report.get("violations") == 107
               and report.get("marker_multiset_sha256") == SHA)
    return dict(correct=correct, metric=summary["elapsed_s"], unit="s", scope=SCOPE, details={
        "worker_command_s": summary["worker_command_s"], "worker_updated": summary["worker_updated"],
        "markers": report.get("violations"), "marker_types": report.get("types"),
        "marker_multiset_sha256": report.get("marker_multiset_sha256"),
        "summary": str(summaries[0].relative_to(directory)), "image": IMAGE_ID})

def run_worker(target, tcache_count, context):
    if tcache_count is not None and (type(tcache_count) is not int or tcache_count not in TCACHE_COUNTS):
        raise ValueError("unsupported glibc small-object free list length")
    target = target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    if list(target.glob("replay-*")):
        raise ValueError("worker output directory already has a replay")
    validate_inputs()
    docker = ["docker", "--context", context]
    probe = subprocess.run(docker + ["image", "inspect", "--format={{.Id}}", IMAGE],
                           text=True, capture_output=True)
    if probe.returncode:
        raise RuntimeError(f"local Docker context {context} needs to be running with {IMAGE}: {probe.stderr.strip()}")
    if probe.stdout.strip() != IMAGE_ID:
        raise RuntimeError("course image ID differs from the measured worker environment")
    flags = ["-e", f"GLIBC_TUNABLES=glibc.malloc.tcache_count={tcache_count}"] if tcache_count else []
    cmd = docker + ["run", "--rm", "--pull=never", "--platform=linux/amd64", "--network=none",
                    "--cpus=2", "--memory=2g", *flags, "-e", "EXPECTED_OPENROAD="+OPENROAD,
                    "-v", f"{ARCHIVE}:/input/worker.tgz:ro", "-v", f"{DRIVER}:/replay.py:ro",
                    "-v", f"{target}:/output", "--entrypoint=bash", IMAGE_ID, "-ec",
                    'test "$(openroad -version | tr -d "[:space:]")" = "$EXPECTED_OPENROAD"\n'
                    'mkdir /tmp/input\ntar xf /input/worker.tgz -C /tmp/input\n'
                    'exec python3 /replay.py --openroad "$(command -v openroad)"'
                    ' --worker /tmp/input/workerx193200_y193200 --out /output']
    with (target / "container.log").open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"worker failed: {target}/container.log")
    return observed(target)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--context", default="colima")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="worker-", dir=args.out.resolve()))
    print(run, flush=True)
    rows = []
    result = dict(scope=SCOPE, host=platform.platform(), image=IMAGE_ID, openroad=OPENROAD,
                  archive_sha256=ARCHIVE_SHA, expected_marker_multiset_sha256=SHA, threads=2, runs=rows)
    dest = run / "result.json"
    for i, count in enumerate((None, 32, 32, None), start=1):
        mode = "baseline" if count is None else f"tcache{count}"
        name = f"{i}-{mode}"
        obs = run_worker(run / name, count, args.context)
        rows.append(dict(run=name, mode=mode, correct=obs["correct"], elapsed_s=obs["metric"],
                         worker_command_s=obs["details"]["worker_command_s"],
                         source=f"{name}/{obs['details']['summary']}"))
        dest.write_text(json.dumps(result, indent=2)+"\n")
        print(name, obs["metric"], obs["correct"], flush=True)
        if not obs["correct"]:
            raise SystemExit("worker write-back or marker equivalence check failed")
    means = {mode: statistics.mean(r["elapsed_s"] for r in rows if r["mode"] == mode)
             for mode in ("baseline", "tcache32")}
    result.update(process_mean_s=means, speedup=means["baseline"]/means["tcache32"])
    dest.write_text(json.dumps(result, indent=2)+"\n")

if __name__ == "__main__":
    main()
