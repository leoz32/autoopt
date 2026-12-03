"""Offline regressions for dispatch, sealing, telemetry and transfer. No model or device calls."""

import hashlib
import io
import json
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from . import cluster_node
from . import exp10_cuda as study
from . import remote_cluster as cluster
from .adapters import cuda_suite as suite
from .schemas import save

TASK = "cuda_spmv_csr"
MODEL = "codex_luna"
NODE = cluster.label("a100")


class Device:
    def __init__(self):
        self.link = SimpleNamespace(
            card={
                "uuid": "fixture-device",
                "index": 5,
                "name": "fixture SKU",
                "arch": "sm_80",
                "capacity_mib": 40960,
                "physical_visibility": True,
            },
            platform="a100",
        )
        self.stop = None
        self.reject = None
        self.blocks = []
        self.no_gain = False

    def build(self, task, spec):
        return {"compile_wall_s": 0.5, "build_id": "fixture"}

    def measure(self, task, spec, level, ticket):
        return dict(
            correct=True,
            host_only=False,
            host_wall_s=1,
            admission_before=self.link.card,
            admission_after=self.link.card,
            build={"compile_wall_s": 0, "build_id": "fixture"},
        )

    def abba(self, task, spec, level, ticket):
        return self.compare(task, suite.baseline(task), spec, level, ticket)

    def compare(self, task, original, spec, level, ticket, *, order="ABBA"):
        if self.stop == level:
            self.stop = None
            raise cluster.Unavailable("interrupted transport fixture")
        if self.reject == level and spec != suite.baseline(task):
            raise ValueError("numeric rejection fixture")
        self.blocks.append((task, level, ticket))
        base = suite.baseline(task)
        rows = []
        for arm in order:
            state = base if arm == "A" else spec
            time = 10.0 + int(self.no_gain and state != base)
            if not self.no_gain:
                time -= (
                    int(state["kernel"] != 0)
                    + int(state["pinned"])
                    + 2 * int(state["kernel"] != 0 and state["pinned"])
                )
            sample = dict(
                request_ms=time,
                prep_ms=1.0,
                h2d_event_ms=2.0,
                kernel_event_ms=2.0,
                d2h_event_ms=1.0,
                transfer_event_ms=3.0,
                restore_ms=0.5,
            )
            rows.append(
                dict(
                    self.measure(task, state, level, ticket),
                    **sample,
                    spec=state,
                    metric=time,
                    level=level,
                    task=task,
                    samples=[sample],
                )
            )
        ratios = [
            rows[a]["metric"] / rows[b]["metric"]
            for a, b in (((0, 1), (3, 2)) if order == "ABBA" else ((1, 0), (2, 3)))
        ]
        return dict(
            order=order,
            correct=True,
            records=rows,
            paired_speedups=ratios,
            speedup=mean(ratios),
            distinct=spec != base,
        )


def block_recovery(root):
    count = []
    req = {"arms": [{"sha256": "code", "host": False}] * 4, "ticket": "retry-probe"}

    def execute(*_):
        count.append(1)
        if len(count) == 3:
            raise ValueError("partial")
        return len(count)

    card = {"uuid": "offline"}
    with (
        patch.object(cluster_node, "ROOT", root, create=True),
        patch.object(cluster_node, "execute", execute),
        patch.object(
            cluster_node, "compile_source", return_value={"build_id": "fixture"}
        ),
    ):
        try:
            cluster_node.timed_block(req, card)
        except ValueError:
            pass
        else:
            return False
        complete = cluster_node.timed_block(req, card)
        recovered = cluster_node.timed_block(req, card)
        return (
            complete["records"] == recovered["records"] == [4, 5, 6, 7]
            and recovered["recovered"]
            and len(count) == 7
        )


def exercise(root):
    real_propose = study.propose
    checks = {}
    model_calls = []
    inputs = []

    def suggest(task, model, policy, history, profile, arch, transfer):
        model_calls.append(1)
        inputs.append(json.dumps([history, profile, transfer]))
        spec = {"kernel": 1} if not history else {"pinned": True}
        return {"spec": suite.legal(task, spec), "counter": "request_ms"}

    d = Device()

    def session(policy=study.FULL):
        return study.session(d, NODE, "sm_80", TASK, MODEL, policy)

    with patch.object(study, "ROOT", root), patch.object(study, "propose", suggest):
        # A saved model edit survives a lost timing channel.
        d.stop = "L2"
        try:
            session()
        except cluster.Unavailable:
            pass
        else:
            raise AssertionError("interrupted evaluation should remain pending")
        before = len(model_calls)
        outcome = session()
        checks["resume_without_reissuing_saved_edits"] = len(model_calls) == before
        checks["composition_uses_slot_without_model_call"] = (
            outcome["slots"] == 6
            and outcome["model_slots"] == 5
            and outcome["history"][2]["parents"] == [1, 2]
        )
        checks["serial_fraction_uses_transfer_and_wall"] = (
            outcome["profile"]["host_transfer_fraction"] == 0.45
        )
        before = len(d.blocks)
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: session(), range(2)))
        checks["completed_session_reopened_without_new_pairs"] = len(
            d.blocks
        ) == before and all(r == outcome for r in results)
        with ThreadPoolExecutor(2) as pool:
            simultaneous = list(
                pool.map(lambda _: session("vanilla_reactive"), range(2))
            )
        checks["concurrent_single_writer"] = (
            simultaneous[0] == simultaneous[1]
            and sum(
                level == "L3"
                and "vanilla_reactive" in ticket
                and not ticket.endswith("-baab")
                for _, level, ticket in d.blocks
            )
            == 1
        )
        with patch.object(
            study, "confirmation", side_effect=cluster.Unavailable("lost after ABBA")
        ):
            try:
                session("mirror-recovery")
            except cluster.Unavailable:
                pass
            else:
                raise AssertionError("interrupted confirmation should remain pending")
        before = len(model_calls)
        recovered = session("mirror-recovery")
        checks["mirror_resume_does_not_repeat_primary"] = (
            recovered["complete"]
            and len(model_calls) == before
            and [
                ticket.split("-test")[-1]
                for _, level, ticket in d.blocks
                if level == "L3" and "mirror-recovery" in ticket
            ]
            == ["", "-baab"]
        )
        foreign = {
            **outcome,
            "platform": cluster.label("rtx3090"),
            "device_arch": "sm_86",
            "holdout": "HELDOUT-SENTINEL",
            "speedup": "HELDOUT-SENTINEL",
        }
        transfer = study.transfer(d, NODE, "sm_80", outcome, foreign)
        checks["transfer_filters_source_holdout"] = (
            all("HELDOUT-SENTINEL" not in s for s in inputs) and transfer["complete"]
        )
        checks["conditioned_choices_precede_blind_measurement"] = d.blocks[-1][
            2
        ].endswith("-blind-baab")
        checks["mirrored_confirmation_preserves_direction"] = (
            outcome["holdout_baab"]["order"] == "BAAB"
            and outcome["baab_speedup"] == outcome["speedup"] > 1
            and transfer["blind_baab_speedup"] == transfer["blind_speedup"]
            and bool(transfer["conditioned_seal"])
        )
        checks["off_lease_compile_cost_counted_once"] = (
            outcome["history"][0]["cost_s"] == 5.5
        )
        original = d.link.card
        peer = {**original, "uuid": "peer-device", "index": 6}
        unused = root / "pre-measurement.json"
        save(unused, dict(device_uuid=original["uuid"], foreign=None, history=[]))
        study.repin_after_initialization(unused, original, peer)
        corrected = study.read(unused)
        study.validate_transition(corrected, peer)
        try:
            study.move_checkpoint(corrected, original)
        except ValueError:
            checks["initial_pin_correction_recorded_once"] = (
                corrected["initial_unmeasured_pin"] == original["uuid"]
                and corrected["device_uuid"] == peer["uuid"]
            )
        d.stop = "L1"
        try:
            session("transition")
        except cluster.Unavailable:
            pass
        else:
            raise AssertionError("expected incomplete baseline")
        # Complete the baseline and save a first proposal before a simulated
        # loss of admission during its physical screen.
        old_compare = d.compare

        def interrupt_edit(task, original, spec, level, ticket, **kwargs):
            if level == "L1" and spec != original:
                raise cluster.Unavailable("fixture preemption")
            return old_compare(task, original, spec, level, ticket, **kwargs)

        with patch.object(d, "compare", interrupt_edit):
            try:
                session("transition")
            except cluster.Unavailable:
                pass
        args = (d, NODE, "sm_80", TASK, MODEL, "transition")
        d.link.card = {**peer, "name": "different SKU"}
        try:
            study.continue_on_peer(*args)
        except ValueError:
            checks["transition_rejects_other_sku"] = True
        d.link.card = peer
        moved = study.continue_on_peer(*args)
        checks["transition_preserves_original_and_pins_later_blocks"] = (
            moved["device_change"]["probe_slots"] == [1]
            and moved["device_change"]["screen_slots"] == []
            and moved["history"][0]["probe"]["admission_before"] == original
            and moved["holdout"]["records"][0]["admission_before"] == peer
            and session("transition") == moved
        )
        moved["device_change_checkpoint"]["curve"].append(9)
        try:
            study.validate_transition(moved, peer)
        except ValueError:
            checks["transition_rejects_changed_checkpoint"] = True
        second = {**foreign, "platform": cluster.label("h20"), "device_arch": "sm_90"}
        try:
            study.transfer(d, NODE, "sm_80", outcome, second, allow_peer=True)
        except cluster.Unavailable:
            checks["competing_transfer_respects_shared_target"] = True
        with patch.object(study, "ROOT", root / "retimed"):
            matched = study.transfer(d, NODE, "sm_80", outcome, second, allow_peer=True)
        checks["peer_transfer_retimes_cold_on_target"] = (
            matched["cold_retimed"]
            and matched["cold_search_device_uuid"] == original["uuid"]
            and matched["device_uuid"] == peer["uuid"]
            and matched["cold_seal"] == outcome["seal"]
            and all(
                r["admission_before"] == peer
                for k in ("matched_cold", "matched_cold_baab", "blind", "blind_baab")
                for r in matched[k]["records"]
            )
        )
        with patch.object(study, "ROOT", root / "retimed"):
            target = {**original, "uuid": "healthy-device", "index": 7}
            try:
                study.replace_unfinished_transfer(outcome, second, target)
            except ValueError:
                checks["complete_transfer_never_replaced"] = True
            path = study.ROOT / "transfer" / f"{NODE}-{second['platform']}-{TASK}.json"
            unfinished = {
                k: matched[k]
                for k in (
                    "platform",
                    "task",
                    "origin",
                    "source_seal",
                    "cold_seal",
                    "device_uuid",
                )
            }
            save(path, unfinished)
            before = len(model_calls)
            study.replace_unfinished_transfer(outcome, second, target)
            d.link.card = target
            result = study.transfer(d, NODE, "sm_80", outcome, second)
            tr = next(study.read(p) for p in (study.ROOT / "traces").glob("*.json"))
            study.validate_replacement(result, tr)
            study.validate_transition(tr, target)
            checks["unfinished_transfer_repeats_both_orders_on_peer"] = (
                before == len(model_calls)
                and result["conditioned_seal"] == matched["conditioned_seal"]
                and result["replacement_checkpoint"]["trace"]["holdout"]["records"][0][
                    "admission_before"
                ]
                == peer
                and all(
                    row["admission_before"] == target
                    for b in [
                        tr["holdout"],
                        tr["holdout_baab"],
                        result["blind"],
                        result["blind_baab"],
                        result["matched_cold"],
                        result["matched_cold_baab"],
                    ]
                    for row in b["records"]
                )
            )
            result["replacement_checkpoint"]["trace"]["curve"] = []
            try:
                study.validate_replacement(result, tr)
            except ValueError:
                checks["replacement_rejects_changed_prior_receipts"] = True
        d.link.card = {"uuid": "another-device", "index": 6}
        try:
            session()
        except ValueError:
            checks["resume_checks_device_identity"] = True
        d.link.card = outcome["probe"]["admission_before"]
        path = (
            root
            / "traces"
            / (study.campaign_id(NODE, TASK, MODEL, study.FULL, None) + ".json")
        )
        changed = study.read(path)
        changed["winner"]["streams"] = 4
        save(path, changed)
        try:
            session()
        except ValueError:
            checks["changed_seal_refused"] = True
        d.reject = "L3"
        failed = session("reject")
        checks["holdout_failure_has_no_speedup"] = (
            not failed["eligible"] and failed["speedup"] is None
        )
        try:
            study.resume_unstarted_holdout(
                d, NODE, "sm_80", TASK, MODEL, "reject", ticket_hash="0" * 64
            )
        except ValueError:
            checks["reported_oracle_rejection_not_reopened"] = True
        # Simulate an old transport that retained only the exception class.
        tag = study.campaign_id(NODE, TASK, MODEL, "reject", None)
        failed.pop("holdout_diagnostic")
        save(root / "traces" / (tag + ".json"), failed)
        journal = {"complete": False, "partial": 1}
        d.runner = SimpleNamespace(
            request=lambda task, spec, level: spec,
            link=SimpleNamespace(call=lambda *a, **kw: journal),
        )
        a, b = failed["baseline"], failed["winner"]
        encoded = json.dumps(
            [tag + "-test", original["uuid"], [a, b, b, a], ["fixture", "fixture"]],
            sort_keys=True,
        )
        key = hashlib.sha256(encoded.encode()).hexdigest()

        def recover():
            return study.resume_unstarted_holdout(
                d, NODE, "sm_80", TASK, MODEL, "reject", ticket_hash=key
            )

        try:
            recover()
        except ValueError:
            checks["partial_journal_blocks_recovery"] = True
        journal["partial"] = 0
        d.reject = None
        n = len(model_calls)
        recovered = recover()
        checks["empty_journal_recovery_preserves_seal"] = (
            recovered["eligible"]
            and recovered["seal"] == failed["seal"]
            and recovered["interrupted_holdouts"][0]["trace_digest"]
            == study.digest(failed)
            and len(model_calls) == n
        )
        d.reject = "L1"
        empty = session("no-valid-edits")
        checks["no_interventions_not_unit_speedup"] = (
            empty["speedup"] is None and not empty["eligible"]
        )
        d.reject = None
        d.no_gain = True
        retained = session("retained")
        checks["evaluated_then_retained"] = (
            retained["speedup"] == 1 and retained["attribution"] == "retained"
        )
        # Simulate loss immediately after dispatch but before receiving the provider reply.
        calls = []

        def uncertain(*args):
            calls.append(1)
            raise KeyboardInterrupt

        with patch.object(study, "propose", uncertain):
            try:
                session("interrupted-dispatch")
            except KeyboardInterrupt:
                pass
        n = len(model_calls)
        resumed = session("interrupted-dispatch")
        checks["uncertain_model_call_spent_once"] = (
            len(calls) == 1
            and len(model_calls) - n == 5
            and resumed["history"][0]["failure"] == "interrupted_model_dispatch"
        )
        checks["interrupted_physical_block_restarts_whole_order_once"] = block_recovery(
            root
        )
        # One invocation waits through a fully unavailable poll and starts a
        # campaign only when a later poll offers an eligible ordinal.
        events = []
        card = d.link.card

        def status(_):
            events.append("poll")
            return {"idle": [5] if events.count("poll") > 1 else [], "gpus": [card]}

        class Channel:
            card = None
            leased = False

            def call(self, action, **kwargs):
                events.append(action)
                if action == "acquire":
                    assert not self.leased
                    self.leased = True
                    return card
                assert action == "release" and self.leased
                self.leased = False

        channel = Channel()

        @contextmanager
        def connected(_):
            yield channel
            assert not channel.leased

        class Runner(Device):
            def __init__(self, link):
                super().__init__()
                self.link = link

            def build(self, *args):
                assert not channel.leased
                events.append("build")
                return super().build(*args)

            def measure(self, *args):
                assert channel.leased
                return super().measure(*args)

        def unleased(*args):
            assert not channel.leased
            events.append("proposal")
            return suggest(*args)

        with (
            patch.object(cluster, "status", status),
            patch.object(cluster, "Channel", connected),
            patch.object(suite, "Runner", Runner),
            patch.object(study, "propose", unleased),
            patch.object(
                study,
                "matrix",
                side_effect=lambda: iter([(TASK, MODEL, "recovered-window")]),
            ),
            redirect_stdout(io.StringIO()),
        ):
            study._round(["a100"], "2")
            study._round(["a100"], "2")
        checks["later_admission_renews_work_without_early_binding"] = events[:3] == [
            "poll",
            "poll",
            "build",
        ]
        checks["release_before_proposal_and_compilation"] = (
            events.count("acquire") == events.count("release") > 1
            and events.count("proposal") == 6
        )
        # Baseline, two unique edits, then one sealed validation/holdout series.
        checks["coalesce_only_adjacent_measurements"] = events.count("acquire") == 4
        wrong = {**card, "uuid": "wrong-card"}
        mismatched = study.ScheduledDevice(
            Runner(channel), wrong, study.Lock(), study.Lock()
        )
        try:
            mismatched.measure(TASK, suite.baseline(TASK), "L0", "wrong-card")
        except cluster.Unavailable:
            checks[
                "recheck_uuid_after_lock_and_release_on_mismatch"
            ] = not channel.leased

        def gate(reachable):
            launched = []

            def queue(key, phase, cold):
                if phase == "remaining" or (phase == "luna" and key == "h20"):
                    yield ("fixture", None, ())

            def run_host(key, state, phase, cold, workers, allow_peer):
                if state["reachable"]:
                    launched.append((key, phase))

            with (
                patch.object(study, "pending", queue),
                patch.object(cluster, "config", lambda k: dict(optional=k == "h20")),
                patch.object(study, "run_host", run_host),
                patch.object(
                    cluster,
                    "status",
                    lambda key: {"reachable": key != "h20" or reachable},
                ),
            ):
                study._round(["rtx3090", "h20"], "all")
            return ("rtx3090", "remaining") in launched

        checks["remaining_waits_for_reachable_luna"] = not gate(True)
        checks["optional_disconnected_h20_does_not_stall_ampere"] = gate(False)
        launched = Event()

        def discovery(key):
            if key == "a100":
                checks["independent_host_during_slow_discovery"] = launched.wait(2)
            return {"idle": []}

        def launch(key, *args):
            if key == "rtx3090":
                launched.set()

        with (
            patch.object(cluster, "status", discovery),
            patch.object(study, "run_host", launch),
            patch.object(study, "pending", lambda *args: iter([("fixture", None, ())])),
        ):
            study._round(["a100", "rtx3090"], "3")
        with patch.object(study.providers.time, "time", return_value=0):
            error = urllib.error.HTTPError(
                "fixture",
                429,
                "quota",
                {"Retry-After": "Thu, 01 Jan 1970 00:02:00 GMT"},
                io.BytesIO(b'{"error":{"retryAfter":90}}'),
            )
            checks["honor_longer_reset_without_transport_retry"] = (
                study.providers._rate_delay(error) == (120, "Retry-After", True)
            )
        with patch.object(study.providers, "ROOT", root):
            study.providers._go_window(90, "provider reset", True)
            event = json.loads((root / "runs/.locks/glm-throttle.jsonl").read_text())
            checks["record_sanitized_quota_wait"] = (
                event["status"] == 429
                and event["resume_at"] - event["observed_at"] == 90
            )
        payload = {"scope": "omit", "observations": [{"prediction": "two   words"}]}
        with patch.object(
            study.providers, "invoke", side_effect=[TimeoutError(), ({}, {})]
        ) as call:
            _, meta = study.dispatch("opencode_glm5", payload)
            checks["compact_glm_single_retry"] = (
                call.call_count == 2
                and meta["timeout_retries"] == 1
                and call.call_args_list[0] == call.call_args_list[1]
                and call.call_args.args[1]
                == {"observations": [{"prediction": "two words"}]}
            )
        with patch.object(
            study.providers, "invoke", side_effect=TimeoutError()
        ) as call:
            try:
                study.dispatch("opencode_glm5", payload)
            except TimeoutError:
                checks["glm_second_timeout_stops"] = call.call_count == 2
        with patch.object(
            study.providers,
            "invoke",
            side_effect=urllib.error.HTTPError("fixture", 429, "quota", {}, None),
        ) as call:
            try:
                study.dispatch("opencode_glm5", payload)
            except urllib.error.HTTPError:
                checks["quota_errors_never_retried"] = call.call_count == 1
        with patch.object(study.providers, "invoke") as call:
            try:
                real_propose(
                    "cuda_conv2d_halo", "opencode_qwen_max", study.FULL, [], {}, "sm_80"
                )
            except ValueError:
                checks["quota_allows_representative_tasks_only"] = not call.called
        sample = d.abba(TASK, suite.baseline(TASK), "L1", "fixture")
        sample["records"][0]["spec"]["streams"] = 2
        try:
            study.serial_profile(sample)
        except ValueError:
            checks["overlapped_streams_excluded_from_serial_fraction"] = True
        sample = d.abba(TASK, suite.baseline(TASK), "L1", "fixture")
        sample["paired_speedups"] = [2.0, 2.0]
        try:
            study.verified(sample, TASK, suite.baseline(TASK), "L1", "fixture-device")
        except ValueError:
            checks["forged_ratio_rejected"] = True
        sample = d.abba(TASK, suite.baseline(TASK), "L1", "fixture")
        sample["records"][2]["correct"] = False
        try:
            study.verified(sample, TASK, suite.baseline(TASK), "L1", "fixture-device")
        except ValueError:
            checks["invalid_inner_arm_rejected"] = True
    return checks


def run():
    with TemporaryDirectory(prefix="autoopt-cuda-check-") as tmp:
        checks = exercise(Path(tmp).resolve())
    if len(checks) != 45 or not all(checks.values()):
        raise AssertionError(checks)
    return {
        "scope": "offline synthetic controller and recovery checks only",
        "gpu_measured": False,
        "checks": checks,
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
