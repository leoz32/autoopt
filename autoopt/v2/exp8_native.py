"""Expanded exp8 validation inputs and compile-keyed, process-isolated native evaluation."""
from functools import lru_cache
from pathlib import Path
from threading import BoundedSemaphore
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

from .adapters import sim_suite as sim
from . import exp5_binary_cache as cache
from .schemas import digest, folder, save

STUDY = "paper-exp8-multimodel-interleaved"
OUT = folder(STUDY)
SHAPES = {
    "c2_cnn": {"L2": (4200, 4360), "L3": (5000, 5240)},
    "gemm_tiled": {"L2": (64, 72, 48), "L3": (96, 104, 72)},
    "layernorm_affine": {"L2": (64, 97), "L3": (96, 129)},
    "stencil_conv2d": {"L2": (80, 88), "L3": (120, 136)},
}
NATIVE_JOBS = BoundedSemaphore(3)


def shapes():
    return {w: {**sim.SHAPES[w], **SHAPES[w]} for w in sim.WORKLOADS}


def install_shapes():
    """Only the dedicated study/worker process uses the expanded shape table."""
    expected = shapes()
    if sim.SHAPES != expected:
        sim.SHAPES = expected
        cache.inputs.cache_clear()


def layout(w, sid):
    return sid % 2 if w == "c2_cnn" else 0


def seed(w, sid):
    return sim.seed(w, layout(w, sid))


def read(path):
    return json.loads(path.read_text())


def snapshot(state):
    key = digest(state)
    p = OUT / "patches" / (key + ".json")
    if not p.exists():
        save(p, state)
    return key


def state(key):
    return read(OUT / "patches" / (key + ".json"))


def execute(w, sid, level, st):
    with NATIVE_JOBS, tempfile.TemporaryDirectory() as tmp:
        start = time.monotonic()
        env = {"PATH": os.environ["PATH"], "HOME": tmp, "TMPDIR": tempfile.gettempdir(), "LC_ALL": "C",
               "PYTHONPATH": str(sim.pa.ROOT.parent), "PYTHONDONTWRITEBYTECODE": "1"}
        proc = subprocess.Popen([sys.executable, "-B", "-m", "autoopt.v2.exp8_native"], cwd=tmp, env=env,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                start_new_session=True, text=True)
        req = {"workload": w, "seed": layout(w, sid), "state": st, "level": level}
        try:
            out, _ = proc.communicate(json.dumps(req), timeout=150)
            if proc.returncode:
                raise ValueError("native process exited")
            obs = json.loads(out)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            obs = {"correct": False, "compiled": None, "error": "native process deadline"}
        except (ValueError, TypeError):
            obs = {"correct": False, "compiled": None, "error": "native observation unavailable"}
    return {**obs, "eval_s": time.monotonic() - start}


def measure(w, sid, level, st):
    sha = snapshot(st)
    n = layout(w, sid)
    key = digest(["exp8-source", cache.runtime(), w, n, level, sim.SHAPES[w][level], cache.inputs(w, n, level), sha])
    out = OUT / "measurements" / (key + ".json")
    guard = OUT / "claims" / key
    guard.parent.mkdir(parents=True, exist_ok=True)
    with guard.open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        if out.exists():
            return {**read(out), "cache_hit": True}
        relative = "measurements/" + out.name
        obs = cache.wrap(w, n, level, st, {"study": STUDY, "artifact": relative}, lambda: execute(w, sid, level, st))
        row = {**obs, "workload": w, "input_layout": n, "state_sha": sha, "level": level,
               "physical_key": key, "artifact": relative, "shape": sim.SHAPES[w][level]}
        save(out, row)
        return row


if __name__ == "__main__":
    install_shapes()
    sys.path[:0] = [str(sim.pa.legacy.MODS), str(sim.pa.legacy.TOOLCHAIN)]
    print(json.dumps(sim.worker(json.load(sys.stdin)), allow_nan=False))
