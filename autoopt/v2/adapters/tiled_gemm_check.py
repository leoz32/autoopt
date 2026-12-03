"""Fixed 2x2 GEMM control with explicit per-block shared memory, separate from LLM arms."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from . import sim_suite as sim
from ..schemas import ROOT, digest, save

OUT = ROOT / "runs/paper-exp5-gemm-shared-control"
SOURCE = Path(__file__).with_name("gemm_tile4.ntcu")
LEVELS = ("L0", "L1", "L2", "L3")


def observe(level, implementation, shared_kib):
    sys.path[:0] = [str(sim.pa.legacy.MODS), str(sim.pa.legacy.TOOLCHAIN)]
    from ntcc_ext import compile_file
    from ntsession_ext import ExtSession

    args, reference, _ = sim.fixture("gemm_tiled", 0, level)
    rows, cols, _ = sim.SHAPES["gemm_tiled"][level]
    binary = sim.binary()
    kernel = Path("gemm.ntcu")
    tiled = implementation == "shared"
    kernel.write_text(SOURCE.read_text() if tiled else sim.GEMM)
    module = compile_file(kernel, Path("gemm"))
    smem_bytes = 128 if tiled else 0
    os.environ.update(NTSIM_C_SMEM=str(shared_kib * 1024), AUTOOPT_L1_ASSOC="4",
                      SUITE_LINE="128", SUITE_SECTOR="32")
    os.environ.pop("AUTOOPT_REVERSE_RR", None)

    class CheckedSession(ExtSession):
        def _receive(self):
            reply = super()._receive()
            if "n_nsm" in reply:
                assert (reply["n_nsm"], reply["smem_size"], reply["l1d_size"]) == (
                    16, shared_kib * 1024, (64 - shared_kib) * 1024)
            return reply

    guard = bytes([92]) * 16
    outputs = []
    for mode in ("func", "cycle"):
        with CheckedSession(binary, mode, module) as session:
            bound = {k: session.upload(v) if isinstance(v, bytes) else v for k, v in args.items()}
            dst = session.upload(guard + bytes([255]) * (rows * cols * 4) + guard)
            bound["y"] = dst + len(guard)
            session.launch(0, [math.ceil(cols / 4), math.ceil(rows / 4)], [4, 4], bound, smem=smem_bytes)
            run = session.run(slice_=4000000, limit=40000000)
            data = session.download(dst, 32 + rows * cols * 4)
            assert data[:16] == data[-16:] == guard
            result = data[16:-16]
            error = max(abs(a - b) for a, b in zip(sim.floats(result), reference["y"]))
            assert all(math.isfinite(v) and abs(v - y) <= 1e-4 + 1e-4 * abs(y)
                       for v, y in zip(sim.floats(result), reference["y"]))
            for key in ("a", "b"):
                assert session.download(bound[key], len(args[key])) == args[key]
            outputs.append(result)
    assert outputs[0] == outputs[1]
    stats = json.loads(Path("stats.json").read_text())
    assert not stats["unsupported_timing_ops"] and stats["cycles"] == run["cycles"]
    assert (stats["smem_accesses"] > 0) == tiled
    return dict(correct=True, level=level, implementation=implementation, shared_kib=shared_kib,
                per_cta_shared_bytes=smem_bytes, shape=sim.SHAPES["gemm_tiled"][level], block=[4, 4],
                source_sha=hashlib.sha256(kernel.read_bytes()).hexdigest(), max_abs_error=error,
                output_sha=hashlib.sha256(outputs[0]).hexdigest(), cycles=stats["cycles"],
                counters={k: stats[k] for k in ("smem_accesses", "instructions", "l1_miss_sectors", "dram_reads")})


def study():
    protocol = {"scope": "handwritten four-cell engineering control; excluded from all open-policy comparisons",
                "levels": LEVELS, "baseline": "scalar GEMM with 4x4 block, 32 KiB shared + 32 KiB L1",
                "A": "4x4 cooperative shared-memory tiling; 128 bytes per block",
                "B": "48 KiB shared + 16 KiB L1: all other knobs frozen",
                "oracle": "independent CPU numeric oracle; matching functional and cycle bytes; guard and input checks",
                "fingerprint": digest([SOURCE.read_text(), sim.GEMM, sim.SHAPES["gemm_tiled"]])}
    sealed = OUT / "protocol.json"
    if sealed.exists() and json.loads(sealed.read_text()) != json.loads(json.dumps(protocol)):
        raise ValueError("protocol drift")
    if not sealed.is_file():
        save(sealed, protocol)
    records = {}
    for level in LEVELS:
        cells = {}
        for label, impl, kib in (("00","scalar",32),("10","shared",32),("01","scalar",48),("11","shared",48)):
            dest = OUT / f"{level}-{label}.json"
            if not dest.exists():
                with tempfile.TemporaryDirectory() as work:
                    env = {**os.environ, "PYTHONPATH": str(ROOT.parent), "PYTHONDONTWRITEBYTECODE": "1"}
                    cmd = [sys.executable, "-B", "-m", "autoopt.v2.adapters.tiled_gemm_check", level, impl, str(kib)]
                    proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=90)
                    if proc.returncode:
                        raise RuntimeError(sim.clean(proc.stderr[-1500:]))
                    save(dest, json.loads(proc.stdout))
            cells[label] = json.loads(dest.read_text())
        assert len({r["output_sha"] for r in cells.values()}) == 1
        c = {k:v["cycles"] for k,v in cells.items()}
        records[level] = {"cycles": c, "interaction_savings_cycles": c["10"] + c["01"] - c["00"] - c["11"],
                          "numerically_correct": True, "output_sha": cells["00"]["output_sha"]}
    save(OUT/"summary.json", {"scope": protocol["scope"], "levels": records})


if __name__=="__main__":
    if len(sys.argv)==1:
        study()
    else:
        level, impl, kib=sys.argv[1:]
        print(json.dumps(observe(level,impl,int(kib))))
