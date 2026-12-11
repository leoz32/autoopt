"""Exercise the published platform matrix and synthetic lease states without submitting tasks."""

import argparse
import gzip
import json
import os
import secrets
import tempfile
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen

from ..packed_evidence import read_json
from ..v2 import remote_cluster
from ..v2.schemas import digest
from . import platforms, server
from .check_workspace_card import browser_check


@contextmanager
def fixture(root, mode):
    """Keep synthetic controller values in a temporary HTTP test tree only."""
    original = platforms.STUDY
    origin, target, h20 = platforms.NODES
    task = "cuda_flash_attention"

    def put(name, value, packed=False):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(value).encode()
        if packed:
            path = path.with_suffix(".json.gz")
            data = gzip.compress(data)
        path.write_bytes(data)

    before, after, donor = "a" * 20, "b" * 20, "c" * 20

    def block(order, score, uid=after):
        return {
            "order": order,
            "paired_speedups": [score, score],
            "speedup": score,
            "records": [
                {
                    "request_ms": 2,
                    "private_field": "omit-marker",
                    "admission_before": {"physical_visibility": False, "uuid": uid},
                    "admission_after": {"physical_visibility": False, "uuid": uid},
                }
            ]
            * 4,
        }

    def trace(node, key, score, foreign=None, mixed=False):
        start = donor if node == origin else after if foreign else before
        end = after if mixed else start
        row = {
            "platform": node,
            "task": task,
            "policy": "single_layer" if mixed else "autoopt_full",
            "device_uuid": start,
            "protocol": "fixture-protocol",
            "planner": "codex_luna",
            "coder": "codex_luna",
            "source": "v7_1_live",
            "seal": key,
            "complete": True,
            "eligible": True,
            "slots": 6,
            "measured_candidates": 1,
            "speedup": score,
            "baab_speedup": score + 0.01,
            "baseline": {"kernel": 0},
            "winner": {"kernel": 1},
            "diff": "@@ -1 +1 @@\n-old\n+" + key,
            "curve": [score] * 6,
            "foreign": {"platform": foreign} if foreign else None,
        }
        if mixed:
            row.update(
                execution_uuid=end,
                device_change={
                    "from_uuid": start,
                    "to_uuid": end,
                    "completed_slots": 1,
                    "probe_slots": [1],
                    "screen_slots": [1],
                    "validation_slots": [],
                    "reason": "same SKU",
                    "sku": "fixture",
                    "capacity_mib": 40000,
                    "checkpoint_digest": "fixture-checkpoint",
                    "private_field": "omit-marker",
                },
            )
        raw = dict(
            **row,
            probe=block("ABBA", 1, start)["records"][0],
            reference=block("ABBA", 1, start),
            holdout=block("ABBA", score, end),
            holdout_baab=block("BAAB", score + 0.01, end),
            history=[
                {
                    "slot": 1,
                    "diff": row["diff"],
                    "l1": score,
                    "probe": block("ABBA", score, start)["records"][0],
                    "screen": block("ABBA", score, start),
                    "validation": block("ABBA", score, end),
                    "private_field": "omit-marker",
                }
            ]
            + [{"slot": i, "failure": "duplicate"} for i in range(2, 7)],
        )
        name = "-".join([node, task, row["coder"], row["policy"], foreign or "cold"])
        put("cuda/traces/" + name + ".json", raw, packed=node == target)
        return row

    first = trace(origin, "fixture-source", 1.1)
    second = trace(target, "fixture-cold", 1.2)
    seeded = trace(target, "fixture-seeded", 1.3, origin)
    mixed = trace(target, "fixture-resumed", 1.15, mixed=True)
    move = {
        "platform": target,
        "origin": origin,
        "task": task,
        "complete": True,
        "source_seal": first["seal"],
        "cold_seal": second["seal"],
        "conditioned_seal": seeded["seal"],
        "device_uuid": after,
        "cold_search_device_uuid": before,
        "cold_retimed": True,
        "cold": 1.25,
        "conditioned": seeded["speedup"],
        "blind_speedup": 0.92,
        "cold_curve": second["curve"],
        "conditioned_curve": seeded["curve"],
        "cold_baab": 1.26,
        "conditioned_baab": seeded["baab_speedup"],
        "blind_baab_speedup": 0.91,
    }
    archive = {}
    if mode != "ordinary":
        name = f"cuda/traces/{target}-{task}-codex_luna-autoopt_full-{origin}.json"
        current = json.loads(gzip.decompress((root / (name + ".gz")).read_bytes()))
        prior = "d" * 20
        old = {
            "device_uuid": prior,
            "platform": target,
            "task": task,
            "protocol": current["protocol"],
            "foreign": current["foreign"],
            "history": [],
            "curve": [],
            "private_field": "omit-marker",
        }
        if mode == "resume":
            old.update(
                reference=block("ABBA", 1, prior),
                probe=block("ABBA", 1, prior)["records"][0],
                seal=current["seal"],
                curve=current["curve"],
                holdout=block("ABBA", 7.5, prior),
            )
            current.update(
                probe=old["probe"],
                reference=old["reference"],
                device_uuid=prior,
                execution_uuid=after,
            )
            current["history"][0].update(
                probe=old["probe"],
                screen=block("ABBA", 1.3, prior),
                validation=block("ABBA", 1.3, prior),
            )
            old["history"] = current["history"]
            current.update(
                device_change_checkpoint=old,
                device_change={
                    "from_uuid": prior,
                    "to_uuid": after,
                    "completed_slots": 6,
                    "checkpoint_digest": digest(old),
                },
            )
            put(name, current, packed=True)
        prior_move = {
            k: move[k]
            for k in ("origin", "platform", "task", "source_seal", "cold_seal")
        }
        checkpoint = {"transfer": dict(**prior_move, device_uuid=prior), "trace": old}
        move.update(
            previous_device_uuid=prior,
            replacement_digest=digest(checkpoint),
            device_change_reason="CUDA initialization unavailable after fresh admission",
        )
        archive["replacement_checkpoint"] = checkpoint
    put(
        f"cuda/transfer/{target}-{origin}-{task}.json",
        dict(
            **move,
            **archive,
            blind=block("ABBA", 0.92),
            blind_baab=block("BAAB", 0.91),
            matched_cold=block("ABBA", 1.25),
            matched_cold_baab=block("BAAB", 1.26),
        ),
        packed=True,
    )
    put(
        "cuda/summary.json",
        {
            "sessions": [first, second, mixed],
            "transfers": [
                move,
                {
                    "origin": target,
                    "platform": origin,
                    "task": task,
                    "blind_speedup": 9,
                },
            ],
        },
    )
    put(
        "cuda/spmv-" + target + ".json",
        {
            "platform": target,
            "measured": True,
            "policies": {
                "pure": {
                    "nominee": "sorted",
                    "selected": "baseline",
                    "delivered_speedup": 1,
                }
            },
            "matched_order_summary": {
                "kernel_ratios": [1.2, 1.3],
                "request_ratios": [0.8, 0.9],
            },
        },
    )
    put(
        "cluster/summary.json",
        {
            "latest": {
                h20: {
                    "available": True,
                    "time": 1,
                    "gpus": [
                        {
                            "index": 0,
                            "state": "idle",
                            "physical_visibility": False,
                            "graphics_processes": 1,
                        }
                    ],
                }
            }
        },
    )
    put("cluster/last-poll.json", {})
    sample = {
        "local": {
            "available": True,
            "leases": [{"gpu": 1, "session_id": "example"}],
            "gpus": [
                {"index": i, "state": s, "_compute_pids": ["omit-marker"]}
                for i, s in enumerate(
                    ["idle", "idle", "external_busy", "telemetry_missing"]
                )
            ],
        },
        "compute-west": {
            "available": True,
            "lease_limit": 2,
            "gpus": [
                {
                    "index": 0,
                    "state": "idle",
                    "arch": "sm_120",
                    "name": "Example Blackwell",
                    "compiler": {
                        "mode": "ptx-jit",
                        "flags": [],
                        "virtual_arch": "compute_90",
                        "path": "omit-marker",
                    },
                    "compute_processes": 0,
                    "graphics_processes": 1,
                    "reserved": False,
                }
            ],
        },
    }

    def read(path, default=None):
        if path.is_relative_to(root) and not path.is_file():
            relative = path.relative_to(root)
            if not relative.name.startswith("spmv-"):
                path = original / relative
        return read_json(path, default)

    with (
        patch.object(platforms, "STUDY", root),
        patch.object(platforms, "read_json", read),
        patch.object(server, "read", read),
        patch.object(remote_cluster, "public_statuses", return_value=sample),
        patch.object(
            remote_cluster,
            "targets",
            return_value=[
                {"id": "local", "mode": "local"},
                {"id": "compute-west", "mode": "ssh", "host": "omit-marker"},
                {"id": "offline", "mode": "ssh"},
            ],
        ),
        patch.object(
            remote_cluster, "status", side_effect=lambda key: sample.get(key, {})
        ),
        patch.object(platforms, "_cache", {}),
    ):
        yield


def check_fixture(get, mode):
    data = get("/api/platforms")
    assert len(data["spmv"]) == 1
    assert data["simulator"]["scored"] > 0
    clusters = get("/api/clusters")
    nodes = clusters["nodes"]
    assert nodes[0]["gpus"][1]["sessions"] == ["example"]
    assert nodes[0]["gpus"][1]["state"] == "leased"
    assert nodes[1]["gpus"][0]["state"] == "idle"
    assert not nodes[2]["available"] and not nodes[2]["gpus"]
    assert clusters["recorded"][2]["gpus"][0]["physical_visibility"] is False
    registry = get("/api/gpu-targets")
    assert [t["id"] for t in registry["targets"]] == [
        "local",
        "compute-west",
        "offline",
    ]
    west = get("/api/clusters?target=compute-west")
    assert len(west["nodes"]) == 1
    gpu = west["nodes"][0]["gpus"][0]
    assert gpu["arch"] == "sm_120" and gpu["compiler"]["mode"] == "ptx-jit"
    assert "omit-marker" not in json.dumps([registry, west])
    try:
        get("/api/clusters?target=unregistered")
    except HTTPError as error:
        assert error.code == 400
    else:
        raise AssertionError("Unregistered target accepted")
    active, pending = data["transfers"]
    assert not pending["complete"] and "blind_speedup" not in pending
    assert active["planner"] == "codex_luna"
    comparison = get("/api/platforms/transfer?id=" + active["id"])
    for arm, expected in (("blind", 0.92), ("target", 1.25), ("seeded", 1.3)):
        block = comparison[arm]
        assert block["holdout"]["speedup"] == expected
        assert block["holdout"]["physical_visibility"] is False
        assert block["holdout_baab"]["order"] == "BAAB"
        assert "@@" in block["diff"]
        assert block["holdout"]["devices"] == [comparison["target_device"]]
    assert (
        comparison["cold_retimed"]
        and comparison["target"]["holdout_baab"]["speedup"] == 1.26
    )
    original = comparison["target"]["original_l3"]
    assert original["speedup"] == 1.2 and original["holdout"]["devices"] == [
        comparison["cold_search_device"]
    ]
    resumed = next(r for r in data["sessions"] if r["devices"].get("change"))
    detail = get("/api/platforms/detail?id=" + resumed["id"])
    devices = detail["devices"]
    assert detail["slot_details"][0]["devices"] == {
        "L0": [devices["start"]],
        "L1": [devices["start"]],
        "L2": [devices["execution"]],
    }
    assert detail["holdout"]["devices"] == [devices["execution"]]
    assert "omit-marker" not in json.dumps(detail)
    assert "fixture-source" in comparison["blind"]["diff"]
    assert "fixture-seeded" in comparison["seeded"]["slot_details"][0]["diff"]
    assert "omit-marker" not in json.dumps([clusters, data, comparison])
    assert not platforms.trace_details(active, "mismatched-seal")
    read_receipt = platforms.receipt

    def stale(folder, *parts):
        raw = read_receipt(folder, *parts)
        return {**raw, "cold_seal": "stale"} if folder == "transfer" else raw

    if mode == "ordinary":
        assert comparison["previous"] is None
        with patch.object(platforms, "receipt", stale):
            unmatched = get("/api/platforms/transfer?id=" + active["id"])["target"]
            assert unmatched["holdout"] is None and unmatched["holdout_baab"] is None
            assert unmatched["original_l3"] == original
        return
    old = comparison["previous"]
    assert old["resumed"] == (mode == "resume")
    if old["resumed"]:
        assert old["previous_seal"] == comparison["seeded"]["seal"]
        first = old["earlier_l3"]["conditioned"]["holdout"]
        assert first["speedup"] == 7.5 and first["devices"] == [
            comparison["previous_device"]
        ]
        assert comparison["seeded"]["retained_seal"]
    else:
        assert not old["earlier_l3"] and not old["previous_seal"]
        assert comparison["seeded"]["devices"]["start"] == comparison["target_device"]

    def changed(folder, *parts):
        raw = read_receipt(folder, *parts)
        if folder == "transfer":
            raw["replacement_checkpoint"]["trace"]["curve"].append(99)
        return raw

    def wrong_board(folder, *parts):
        raw = read_receipt(folder, *parts)
        if folder == "transfer":
            raw["matched_cold"]["records"][0]["admission_before"]["uuid"] = raw[
                "previous_device_uuid"
            ]
        return raw

    for altered in (stale, changed, wrong_board):
        with patch.object(platforms, "receipt", altered):
            try:
                get("/api/platforms/transfer?id=" + active["id"])
            except HTTPError as exc:
                assert exc.code == 400
            else:
                raise AssertionError("mismatched replacement receipt was accepted")


def check(browser=False, live=False):
    with ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        http.token = secrets.token_urlsafe(24)
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        address = "http://127.0.0.1:" + str(http.server_port)

        def get(path):
            with urlopen(address + path, timeout=45) as f:
                return json.load(f)

        try:
            data = get("/api/platforms")
            assert (
                len({label.split(" · ")[0] for label in data["tasks"].values()}) == 10
            )
            assert len({r["id"] for r in data["sessions"]}) == len(data["sessions"])
            diffs = set()
            for r in data["sessions"]:
                if r["task"] in diffs:
                    continue
                x = get("/api/platforms/detail?id=" + r["id"])
                assert x["task"] == r["task"] and x["platform"] == r["platform"]
                if x["diff"]:
                    diffs.add(x["task"])
            assert set(data["tasks"]) <= diffs, "missing a published task diff"
            assert data["figures"] == list(range(1, 11))
            assert data["worker"]["arms"]["joint"]["correct"]
            assert data["positive_control"]["levels"]["L3"]["correct"]
            assert data["glm_recovery_calls"] or data["glm_recovery"]
            assert all(r["suite"] != "recovery" for r in data["sessions"])
            for row in data["glm_recovery"]:
                assert (
                    get("/api/platforms/detail?id=" + row["id"])["source"]
                    == "glm_recovery"
                )
            for i in data["figures"]:
                with urlopen(address + f"/figures/f{i}.svg") as f:
                    assert (
                        f.headers.get_content_type() == "image/svg+xml"
                        and b"<svg" in f.read(2048)
                    )
            result = {
                "sessions": len(data["sessions"]),
                "tasks_with_diff": sorted(diffs),
                "figures": data["figures"],
                "glm_recovery": len(data["glm_recovery"]),
                "recovery_request_groups": len(data["glm_recovery_calls"]),
            }
            if live:
                nodes = get("/api/clusters")["nodes"]
                assert [n["node"] for n in nodes] == [
                    t["id"] for t in get("/api/gpu-targets")["targets"]
                ]
                result["live"] = {
                    n["node"]: [c["state"] for c in n["gpus"]] for n in nodes
                }
            timed = [
                r
                for r in data["sessions"]
                if r["suite"] == "cuda" and r["source"] == "v7_1_live"
            ]
            for row in timed:
                detail = get("/api/platforms/detail?id=" + row["id"])
                assert len(detail["slot_details"]) == len(row["curve"]) == 6
                if row["devices"].get("change"):
                    changes = row["devices"]["change"]
                    for level, key in (
                        ("L0", "probe_slots"),
                        ("L1", "screen_slots"),
                        ("L2", "validation_slots"),
                    ):
                        for slot in detail["slot_details"]:
                            ids = slot["devices"][level]
                            if ids:
                                assert ids == [
                                    changes["from"]
                                    if slot["slot"] in changes[key]
                                    else changes["to"]
                                ]
                if row["speedup"] is not None:
                    assert detail["holdout"]["order"] == "ABBA"
                    assert detail["holdout"]["devices"] == [row["devices"]["execution"]]
                if row["baab_speedup"] is not None:
                    assert detail["holdout_baab"]["order"] == "BAAB"
            transfers = [t for t in data["transfers"] if t["complete"]]
            resumed_transfers = restart_transfers = prior_l3 = 0
            for t in transfers:
                detail = get("/api/platforms/transfer?id=" + t["id"])
                if t.get("replacement_digest"):
                    old = detail["previous"]
                    resumed_transfers += int(old["resumed"])
                    restart_transfers += int(not old["resumed"])
                    prior_l3 += int(bool(old["earlier_l3"]))
                    if old["previous_seal"]:
                        assert old["previous_seal"] == detail["seeded"]["seal"]
                    assert (
                        detail["seeded"]["devices"]["execution"] == t["target_device"]
                    )
                assert detail["seeded"]["curve"] == t["conditioned_curve"]
                assert detail["target"]["curve"] == t["cold_curve"]
                if t.get("cold_retimed"):
                    assert detail["target"]["original_l3"]["holdout"]["devices"] == [
                        t["cold_search_device"]
                    ]
                for key in ("blind", "target", "seeded"):
                    for name in ("holdout", "holdout_baab"):
                        if detail[key].get(name):
                            assert detail[key][name]["devices"] == [t["target_device"]]
                if t.get("blind_speedup") is not None:
                    assert detail["blind"]["holdout"]["order"] == "ABBA"
            result.update(
                cuda_sessions=len(timed),
                comparisons=len(transfers),
                resumed=sum(bool(r["devices"].get("change")) for r in timed),
                retimed=sum(t["cold_retimed"] for t in transfers),
                resumed_transfers=resumed_transfers,
                restarted_transfers=restart_transfers,
                previous_l3=prior_l3,
                measured_spmv=len(data["spmv"]),
            )
            if browser:
                with (
                    tempfile.TemporaryDirectory() as d,
                    patch.dict(os.environ, {"QA_PUBLISHED_PLATFORMS": "1"}),
                ):
                    browser_check(address, None, Path(d))
            for mode in ("ordinary", "restart", "resume"):
                with tempfile.TemporaryDirectory() as d, fixture(Path(d), mode):
                    check_fixture(get, mode)
                    if browser and mode == "resume":
                        browser_check(address, None, Path(d) / "browser")
            result.update(fixture_http=True, browser=browser)
            return result
        finally:
            http.shutdown()
            thread.join()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--browser", action="store_true")
    ap.add_argument(
        "--live",
        action="store_true",
        help="Read only the configured scheduler telemetry.",
    )
    args = ap.parse_args()
    print(json.dumps(check(args.browser, args.live)))
