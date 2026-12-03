"""Six-slot V7 CycleSim campaign. Run as a dedicated autoopt.v2.exp10_sim process."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import threading
from unittest.mock import patch

from . import exp5, exp8, exp8_native as native, providers
from .adapters import sim_suite as sim
from .schemas import RUNS

PUBLISHED = RUNS / "paper-exp10-platforms" / "sim"
OUT = PUBLISHED.with_name("sim-replay") if os.getenv("AUTOOPT_SIM_REPLAY") == "1" else PUBLISHED
ARCHIVE = RUNS / "paper-exp8-multimodel-interleaved"
LUNA, SOL = "codex_luna", "codex_sol"
GO = ("opencode_glm5", "opencode_qwen_max")
REPRESENTATIVES = ("gemm_tiled", "stencil_conv2d")
ABLATIONS = ("no_cross_layer", "no_conditioned_ledger", "no_counter_falsification", "no_cost_aware")
CURRENT = ContextVar("sim_arm")
RANK, CALL = exp5.rank_plans, exp8.call
LIMITS = {p: threading.BoundedSemaphore(3 if p in GO else 10) for p in providers.FLAGSHIPS}
STOP = {p: threading.Event() for p in LIMITS}


@dataclass(frozen=True)
class Arm:
    planner: str
    coder: str
    workload: str
    policy: str

    def args(self):
        # Encode the variant in the session name. The shared engine implements
        # structured planning, axis exploration and composition in the full arm.
        policy = self.policy if self.policy in exp8.POLICIES else "autoopt_full"
        return (f"{self.planner}-{self.coder}-{self.policy}", self.workload, policy, 0)


def design():
    for w in REPRESENTATIVES:
        for policy in ("autoopt_full", "single_layer", "vanilla_reactive"):
            for p in GO:
                yield Arm(p, p, w, policy)
        for p in (*GO, SOL):
            yield Arm(LUNA, p, w, "autoopt_full")
    for policy in ("autoopt_full", "single_layer", "vanilla_reactive", *ABLATIONS):
        for w in sim.WORKLOADS:
            yield Arm(LUNA, LUNA, w, policy)


def rank(raw, prior, parent, history):
    policy = CURRENT.get().policy
    if policy == "no_cross_layer" and isinstance(raw.get("alternatives"), list):
        raw = {"alternatives": [a for a in raw["alternatives"]
                                if isinstance(a, dict) and a.get("layer") == "program"]}
    if policy == "no_conditioned_ledger":
        # Pool counter misses across parents instead of matching the state.
        history = [{**r, "parent_sha": parent} for r in history]
    if policy == "no_counter_falsification":
        # The frozen ranker uses counters only for its zero-floor veto.
        prior = {**prior, "counters": dict.fromkeys(prior["counters"], 1)}
        history = []
    plan, audit = RANK(raw, prior, parent, history)
    if policy == "no_cost_aware":
        for alternative in audit["alternatives"]:
            alternative["score"] = alternative["predicted_fraction_saved"]
        plan = max((a for a in audit["alternatives"] if not a["eliminated"]), key=lambda a: a["score"])
        audit["selected"] = plan
    return plan, audit


def request_for(arm, request):
    req = dict(request)
    if arm.policy == "no_cross_layer":
        req["allowed_layers"] = ["program"]
        req.pop("legal_architecture_values")
        if "required_json" in req:
            req["instruction"] = "Give 2-4 independent program plans, layer=program. Hardware frozen. JSON only."
        else:
            req["allowed_output"] = {k: v for k, v in req["allowed_output"].items() if k != "knobs"}
    # Keep equality of parent conditions with short local labels.
    history = [dict(r) for r in request["history"]]
    for row in history:
        for field in ("parent_sha", "state_sha"):
            if field in row:
                if arm.policy == "no_conditioned_ledger":
                    del row[field]
                else:
                    row[field] = row[field][:12]
        if arm.policy == "no_counter_falsification":
            row.pop("feedback", None)
            row.pop("prediction", None)
    req["history"] = history
    if "plan" in req:
        req["plan"] = {k: v for k, v in req["plan"].items()
                       if k in ("layer", "mechanism", "hypothesis", "expected_counter", "direction")}
        req["instruction"] = ("Return only changed fields as JSON. Follow plan layer exactly. "
                              "Program = source and/or block. Architecture = knobs only. Joint = both. "
                              "Prefer short exact edits. No host changes.")
    else:
        req["instruction"] += " Be concise. Optimize cycles across unseen sizes. Program includes block."
    return req


def dispatch(family, request, path):
    arm = CURRENT.get()
    provider = arm.planner if path.stem == "planner" else arm.coder
    req = request_for(arm, request)
    with LIMITS[provider]:
        if STOP[provider].is_set():
            raise RuntimeError("provider suspended after quota or authentication failure")
        answer, meta = CALL(provider, req, path)
        if meta.get("http_status") in (401, 402, 403, 429):
            STOP[provider].set()
            raise RuntimeError("provider suspended after quota or authentication failure")
        return answer, meta


def run_arm(arm):
    token = CURRENT.set(arm)
    try:
        args = arm.args()
        with providers.conversation("exp10-" + exp8.tag(*args)):
            for i in range(1, exp8.SLOTS + 1):
                if STOP[arm.planner].is_set() or STOP[arm.coder].is_set():
                    raise RuntimeError("provider suspended")
                row = exp8.slot(args, i)
                print(exp8.tag(*args), i, row["status"], flush=True)
            exp8.finalize(args)
    finally:
        CURRENT.reset(token)


def matching_runtime():
    """Only the two equivalent redaction regex spellings may differ in the launcher."""
    expected = native.read(ARCHIVE / "protocol.json")["trusted_native_runtime"]
    runtime = dict(native.cache.runtime())
    if runtime["oracle_launcher"] != expected["oracle_launcher"]:
        source = Path(sim.__file__).read_bytes()
        if (hashlib.sha256(source).hexdigest() != runtime["oracle_launcher"]
                or source.count(b"s[k][-]") != 2):
            raise ValueError("unrecognized public simulator source")
        original = source.replace(b"s[k][-]", b"s" + b"k-")
        runtime["oracle_launcher"] = hashlib.sha256(original).hexdigest()
    if runtime != expected:
        raise ValueError("runtime differs from archived controls")
    return runtime


class WorkerProcess:
    """Preserve the explicitly supplied course root inside the isolated native worker."""
    PIPE = subprocess.PIPE
    DEVNULL = subprocess.DEVNULL
    TimeoutExpired = subprocess.TimeoutExpired

    @staticmethod
    def Popen(*args, env, **kwargs):
        course = os.getenv("AUTOOPT_COURSE_ROOT")
        if course:
            env = {**env, "AUTOOPT_COURSE_ROOT": str(Path(course).expanduser().resolve())}
        return subprocess.Popen(*args, env=env, **kwargs)


@contextmanager
def runtime_context():
    if OUT == PUBLISHED and (PUBLISHED / "trials.json.gz").exists():
        raise ValueError("Use AUTOOPT_SIM_REPLAY=1 to write fresh results under sim-replay")
    runtime = matching_runtime()
    with patch.object(native.cache, "runtime", lambda: runtime), patch.object(native, "subprocess", WorkerProcess):
        yield


def register():
    native.install_shapes()
    archive = native.read(ARCHIVE / "protocol.json")
    runtime = matching_runtime()
    for w in sim.WORKLOADS:
        for level, shape in native.shapes()[w].items():
            if (list(shape) != archive["shape"][w][level] or
                    native.cache.inputs(w, 0, level) != archive["inputs"][w]["0"][level]):
                raise ValueError("archive input mismatch")
    exp8.registered(OUT / "protocol.json", {
        "live": [asdict(a) for a in design()], "seed": exp8.SEEDS[0], "slots": exp8.SLOTS,
        "archived_controls": "Exp8 seed index 0, Sol and GLM Flash. Same inputs, budget, native runtime and selection. Historical transport and prompts differ.",
        "models": {k: v[1] for k, v in providers.FLAGSHIPS.items()},
        "runtime": runtime, "shape": native.shapes(), "domain": sim.DOMAIN,
        "inputs": {w: archive["inputs"][w]["0"] for w in sim.WORKLOADS},
        "protocol": "Exp8 slot, parent choice, positive axis composition, fixed L2 promotion seats and sealed L3. Independent sessions without a global round barrier. 90 s provider deadline. Any transport failure costs the seat. No Go format retry.",
        "no_cross_layer": "Structured full ranker restricted to program including block. Hardware frozen.",
        "no_conditioned_ledger": "Strip history state/parent keys. Pool falsified mechanism and counter-direction tuples across all parents.",
        "no_counter_falsification": "Hide historical direction predictions and feedback. Disable zero-floor and falsified-plan vetoes. Keep current counters and log misses for audit.",
        "no_cost_aware": "Rank by predicted fraction saved alone, omitting the evaluation-cost divisor. Keep exploration, validation seats and sealed selection fixed.",
    })


def run(pool_name, jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    # Bind only the dedicated campaign process to a fresh study. Reuse the
    # frozen slot engine and physical cache without mutating the archive.
    with ExitStack() as stack:
        stack.enter_context(runtime_context())
        lock = stack.enter_context((OUT / (pool_name + ".lock")).open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        register()
        stack.enter_context(patch.multiple(native, STUDY=OUT.relative_to(RUNS).as_posix(), OUT=OUT))
        stack.enter_context(patch.multiple(exp8, OUT=OUT, call=dispatch))
        stack.enter_context(patch.object(exp5, "rank_plans", rank))
        selected = [a for a in design() if (a.coder in GO) == (pool_name == "go")]
        failures = []
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(run_arm, a): a for a in selected}
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as error:
                    failures.append((futures[future], type(error).__name__))
                    print("incomplete", failures[-1], flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} sessions incomplete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pool", choices=["go", "codex", "register"])
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.pool == "register":
        with runtime_context():
            register()
    else:
        run(args.pool, args.jobs)
