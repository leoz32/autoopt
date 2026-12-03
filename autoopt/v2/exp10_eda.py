"""Bounded, model-selected CPU source transformations on disjoint routing snapshots."""

import difflib
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import providers
from .adapters import pa2_contest as pa
from .adapters import pa2_native
from .schemas import RUNS, digest, save

OUT = Path(os.environ.get("AUTOOPT_EDA_OUT", RUNS / "paper-exp10-platforms" / "eda"))
LOCAL = os.environ.get("AUTOOPT_EDA_LOCAL")
if LOCAL:
    WORK = str(Path(LOCAL).expanduser().resolve())
else:
    from . import remote_h20 as remote

    WORK = str(remote.WORK) + "/eda_cpu_v7"
FAMILIES = ("codex_luna", "codex_sol")
POLICIES = ("vanilla_reactive", "single_layer", "autoopt_full")
QUEUES = ("binary", "radix", *[f"dary{i}" for i in range(2, 17)])
STORES = ("plain", "stamp", "packed", "stamp-packed", "retain")
BASE = ("binary", "plain")
TIMER = threading.Lock()


def engine_source(state):
    queue, store = state
    if (
        queue not in QUEUES
        or store not in STORES
        or (store == "retain" and queue != "radix")
    ):
        raise ValueError("outside source-edit grammar")
    source = pa2_native.algorithm_pool()["baseline"]
    transforms = {r["id"]: r["payload"]["region_replace"] for r in pa.candidates()}
    edits = []
    if store == "retain":
        edits += transforms["radix-reuse"]
    elif queue == "radix":
        edits += transforms["radix"]
    elif queue != "binary":
        edits.append({"old": pa.BINARY, "new": f"DaryQueue<{int(queue[4:])}> queue;"})
    if "stamp" in store:
        edits += transforms["radix-generation"][1:]
    if "packed" in store:
        edits += transforms["radix-packed"][1:]
    for edit in edits:
        if source.count(edit["old"]) != 1:
            raise ValueError("frozen source anchor differs")
        source = source.replace(edit["old"], edit["new"], 1)
    return source


def delta(state):
    return "\n".join(
        difflib.unified_diff(
            engine_source(BASE).splitlines(),
            engine_source(state).splitlines(),
            fromfile="baseline/search.h",
            tofile="candidate/search.h",
            n=0,
            lineterm="",
        )
    )


def persist(path, value):
    if path.exists():
        if json.loads(path.read_bytes()) != json.loads(json.dumps(value)):
            raise ValueError("sealed evidence differs")
    else:
        save(path, value)


def upload(path, name, timeout=50):
    if LOCAL:
        Path(WORK).mkdir(parents=True, exist_ok=True)
        target = Path(WORK) / name
        if Path(path).resolve() != target.resolve():
            shutil.copyfile(path, target)
    else:
        remote.push(path, WORK + "/" + name, timeout=timeout)


def run(argv, timeout=100):
    if LOCAL:
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            HOME=WORK,
            TMPDIR=WORK,
            PYTHONDONTWRITEBYTECODE="1",
        )
        return subprocess.check_output(
            argv, cwd=WORK, env=env, text=True, timeout=timeout
        )
    command = (
        "cd "
        + shlex.quote(WORK)
        + " && export CUDA_VISIBLE_DEVICES='' HOME=$PWD TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 && "
        + shlex.join(argv)
    )
    return remote.run(command, timeout=timeout)


def setup():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        bundle = tmp / "tiles"
        bundle.mkdir()
        data = bundle / "data"
        data.mkdir()
        tiles = sorted(
            pa.legacy.extract_tiles(data),
            key=lambda p: hashlib.sha256(
                ("autoopt-14x14-v1/" + p.name).encode()
            ).digest(),
        )
        assert len(tiles) == 28
        for f in tiles:
            if f.parent != data:
                shutil.copyfile(f, data / f.name)
        split = {
            k: [p.name for p in tiles[a:b]]
            for k, a, b in (("L0", 0, 1), ("L1", 1, 6), ("L2", 6, 14), ("L3", 14, 28))
        }
        (bundle / "split.json").write_text(json.dumps(split))
        for name in ("maze.h", "bench_fixture.h"):
            shutil.copy(pa.legacy.MAZE / name, bundle)
        shutil.copy(pa.legacy.HERE / "queues.h", bundle)
        shutil.copy(
            Path(pa.__file__).with_name("pa2_replay.cpp"), bundle / "replay.cpp"
        )
        for q in QUEUES:
            for store in STORES:
                if store == "retain" and q != "radix":
                    continue
                state = (q, store)
                folder = bundle / digest(state)
                folder.mkdir()
                (folder / "candidate_search.h").write_text(engine_source(state))
        protocol = {
            "task": "eda_openroad_drt",
            "execution": "CPU, x86-64 host of hopper-h20, single fresh process, CUDA hidden",
            "models": list(FAMILIES),
            "policies": list(POLICIES),
            "slots": 6,
            "role_timeout_s": 90,
            "generation": "One local Codex invocation per ordinary slot combines plan and typed code selection. Grammar emits a real C++ edit. No unconstrained source generation.",
            "axes": {
                "queue": list(QUEUES),
                "storage": list(STORES),
                "constraint": "retain requires radix",
            },
            "allocation": "Reactive sees scores and chooses both axes. Single freezes storage. Full sees inclusive and pure timing, and automatically pairs an unseen combination of independently positive axes before requesting another edit.",
            "ordering": "Interleave six sessions at every slot. One L0 and one L1 AB pair per unique in-session source. Nominate the two best correct L1 results for L2 ABBA; retain reference on ties or no gains. Seal before L3 ABBA. Queue compilation can be reused; process samples are fresh.",
            "scope": "28 disjoint tile files from one previously studied worker. L3 reuses the historical held-out set. Independent native validation uses separately authored worker edits.",
            "split": split,
            "tile_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tiles
            },
            "harness_sha256": hashlib.sha256(
                (bundle / "replay.cpp").read_bytes()
            ).hexdigest(),
        }
        persist(OUT / "protocol.json", protocol)
        tgz = tmp / "tiles.tgz"
        with tarfile.open(tgz, "w:gz", compresslevel=1) as tar:
            tar.add(bundle, arcname="tiles")
        upload(tgz, "tiles.tgz", timeout=150)
        upload(Path(__file__).with_name("eda_tiles.py"), "eda_tiles.py")
        run(["tar", "xzf", "tiles.tgz"], 60)


def evaluate(state, level, label):
    expected = hashlib.sha256(engine_source(state).encode()).hexdigest()
    with TIMER:
        result = json.loads(
            run(
                ["python3", "-B", "eda_tiles.py", digest(state), level, label],
                timeout=140,
            )
        )
    if result.get("source_sha256") != expected or result.get("level") != level:
        raise ValueError("trial name is already bound to different source or level")
    return result


def combine(rows):
    queue = [
        r
        for r in rows
        if r.get("valid")
        and r["state"][0] != "binary"
        and r["state"][1] == "plain"
        and r["L1"]["speedup"] > 1
    ]
    store = [
        r
        for r in rows
        if r.get("valid")
        and r["state"][0] == "binary"
        and r["state"][1] != "plain"
        and r["L1"]["speedup"] > 1
    ]
    seen = {tuple(r["state"]) for r in rows if r.get("state")}
    pairs = [
        (a["L1"]["speedup"] * b["L1"]["speedup"], (a["state"][0], b["state"][1]))
        for a in queue
        for b in store
        if (a["state"][0], b["state"][1]) not in seen
    ]
    return max(pairs)[1] if pairs else None


def advance(args):
    family, policy, i = args
    folder = OUT / "sessions" / (family + "-" + policy)
    p = folder / f"slot-{i}.json"
    if p.is_file():
        return json.loads(p.read_bytes())
    rows = [json.loads((folder / f"slot-{j}.json").read_bytes()) for j in range(1, i)]
    full = policy == "autoopt_full"
    state = combine(rows) if full else None
    automatic = state is not None
    item = {
        "slot": i,
        "automatic": automatic,
        "valid": False,
        "status": "model_failed",
        "model_s": 0,
    }
    if automatic:
        item["parents"] = [[state[0], "plain"], ["binary", state[1]]]
    else:
        hist = [
            {
                "state": r.get("state"),
                "status": r["status"],
                "process_speedup": r.get("L1", {}).get("speedup"),
                **(
                    {
                        "query_speedup": r.get("L1", {}).get("query_ratio"),
                        "predicted": r.get("prediction"),
                    }
                    if full
                    else {}
                ),
            }
            for r in rows
        ]
        prompt = {
            "operation": "CPU Dijkstra over nonnegative integer edge costs with changing ownership. Minimize complete new process time including graph construction. Exact ordered paths required. Starting code uses a binary min heap, per-query touched-list distance reset and separate CSR arrays.",
            "edits": "Select a C++ queue source rewrite and independent storage transform. radix uses monotone buckets and exact ties; daryN replaces binary heap. stamp uses generation counters. packed builds a compact edge array each tile. retain keeps radix bucket capacities across calls, only legal with radix.",
            "queue": list(QUEUES),
            "storage": ["plain"] if policy == "single_layer" else list(STORES),
            "policy": policy,
            "slot": i,
            "budget": 6,
            "history": hist,
            "instruction": "Return JSON only: queue, storage, hypothesis (brief public rationale), predict_query_faster (boolean). Avoid repeats. "
            + (
                "Consider testing positive individual axes first for automatic combination."
                if full
                else ""
            ),
        }
        begin = time.monotonic()
        try:
            with providers.conversation("eda-" + family + "-" + policy):
                reply, meta = providers.invoke(family, prompt, timeout=90)
            item["model_s"] = time.monotonic() - begin
            item["model"] = meta.get("model")
            item["status"] = "invalid_proposal"
            state = (reply["queue"], reply["storage"])
            if policy == "single_layer" and state[1] != "plain":
                raise ValueError("frozen storage")
            engine_source(state)
            item.update(
                hypothesis=str(reply.get("hypothesis", ""))[:360],
                prediction=reply.get("predict_query_faster")
                if type(reply.get("predict_query_faster")) is bool
                else None,
            )
        except Exception as ex:
            item.update(error_class=type(ex).__name__, model_s=time.monotonic() - begin)
            persist(p, item)
            return item
    item.update(
        state=state,
        diff=delta(state),
        source_sha256=hashlib.sha256(engine_source(state).encode()).hexdigest(),
    )
    if state == BASE or any(tuple(r.get("state") or ()) == state for r in rows):
        item["status"] = "duplicate"
    else:
        item["status"] = "measurement_failed"
        try:
            for level in ("L0", "L1"):
                item[level] = evaluate(state, level, folder.name + f"-s{i}-" + level)
                if not item[level]["correct"]:
                    break
            if item.get("L1", {}).get("correct"):
                item.update(status="valid", valid=True)
        except Exception as ex:
            item["error_class"] = type(ex).__name__
    persist(p, item)
    return item


def search():
    sessions = [(f, p) for f in FAMILIES for p in POLICIES]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(1, 7):
            order = sessions[i:] + sessions[:i]
            rows = list(pool.map(advance, [(*a, i) for a in order]))
            print(i, [r["status"] for r in rows], flush=True)


def read(path):
    return json.loads(path.read_bytes())


def slots(folder):
    return [read(folder / f"slot-{i}.json") for i in range(1, 7)]


def select(folder):
    rows = slots(folder)
    ranks = sorted((r for r in rows if r["valid"]), key=lambda r: -r["L1"]["speedup"])
    winner = BASE
    best = 1.0
    tested = []
    for r in ranks[:2]:
        state = tuple(r["state"])
        result = evaluate(state, "L2", folder.name + "-select-" + str(r["slot"]))
        tested.append(dict(slot=r["slot"], state=state, L2=result))
        if result["correct"] and result["speedup"] > best:
            winner = state
            best = result["speedup"]
    persist(folder / "seal.json", dict(tested=tested, winner=winner, best_L2=best))


def finalize():
    from collections import Counter

    studies = [
        (f, p, OUT / "sessions" / (f + "-" + p)) for f in FAMILIES for p in POLICIES
    ]
    for _, _, folder in studies:
        select(folder)
    rows = []
    for family, policy, folder in studies:
        attempts = slots(folder)
        seal = read(folder / "seal.json")
        state = tuple(seal["winner"])
        result = evaluate(state, "L3", folder.name + "-confirm")
        persist(folder / "holdout.json", result)
        best = 1.0
        curve = []
        for r in attempts:
            if r["valid"]:
                best = max(best, r["L1"]["speedup"])
            curve.append(best)
        eligible = any(r["valid"] for r in attempts) and result["correct"]
        ratio = (1.0 if state == BASE else result["speedup"]) if eligible else None
        # A successful executable implies successful compilation, including reuses.
        compiled = sum("L0" in r for r in attempts)
        rows.append(
            dict(
                task="eda_openroad_drt",
                platform="hopper-h20",
                planner=family,
                coder=family,
                policy=policy,
                source="v7_live_typed_cpu",
                slots=len(attempts),
                eligible=eligible,
                speedup=ratio,
                compile_pass=compiled,
                compile_tested=compiled,
                model_slots=sum(not r["automatic"] for r in attempts),
                auto_triggered=sum(r["automatic"] for r in attempts),
                auto_valid=sum(r["automatic"] and r["valid"] for r in attempts),
                curve=curve,
                baseline="/".join(BASE),
                winner="/".join(state),
                diff=delta(state),
                scope="CPU snapshot replay on the host, hidden CUDA. A compile pass includes reuse. L3 is two fresh ordered pairs on historically used files.",
                status_counts=dict(Counter(r["status"] for r in attempts)),
                holdout=result,
                retained=state == BASE,
                dispatch_scope="Logical combined plan/edit slots. A provider-side JSON repair may occur within the same timeout.",
                directional_tested=sum(
                    r["valid"] and r.get("prediction") is not None for r in attempts
                ),
                directional_hits=sum(
                    r["valid"]
                    and r.get("prediction") is not None
                    and (r["L1"]["query_ratio"] > 1) == r["prediction"]
                    for r in attempts
                ),
                auto_L1=[
                    dict(
                        slot=r["slot"],
                        parents=r["parents"],
                        ratios_reference_queue_storage_joint=[
                            1,
                            *[
                                next(
                                    p["L1"]["speedup"]
                                    for p in attempts
                                    if p.get("state") == parent
                                )
                                for parent in r["parents"]
                            ],
                            r["L1"]["speedup"],
                        ],
                    )
                    for r in attempts
                    if r["automatic"] and r["valid"]
                ],
                slot_details=[
                    {
                        k: r[k]
                        for k in (
                            "slot",
                            "status",
                            "automatic",
                            "state",
                            "diff",
                            "hypothesis",
                            "prediction",
                            "parents",
                            "source_sha256",
                        )
                        if k in r
                    }
                    for r in attempts
                ],
            )
        )
    save(OUT / "sessions.json", rows)
    summarize()


def summarize():
    worker = OUT / "worker" / "summary.json"
    sessions = OUT / "sessions.json"
    save(
        OUT / "summary.json",
        dict(
            sessions=read(sessions) if sessions.is_file() else [],
            worker=read(worker) if worker.is_file() else None,
            scope="Typed CPU routing snapshot search and a distinct engineering control on the native CPU worker. Neither measures an entire layout.",
        ),
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("setup", "search", "finalize", "summarize"))
    globals()[ap.parse_args().phase]()
