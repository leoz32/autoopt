"""Exercise real CLI dispatch and request construction with isolated, offline transports."""

from contextlib import contextmanager, redirect_stdout
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from .. import cli
from . import providers as p, remote_cluster as cluster, remote_h20 as legacy
from .adapters import generic_repo
from .schemas import save


def cli_call(*args):
    output = StringIO()
    with patch.object(sys, "argv", ["autoopt", *args]), redirect_stdout(output):
        cli.main()
    return json.loads(output.getvalue())


def denied(callback):
    try:
        callback()
    except (ValueError, RuntimeError):
        return True
    return False


def provider_checks(root):
    cli_calls = []
    posts = []
    checks = {}

    def offline_cli(args, **kwargs):
        if args[0] != "/fixture/codex":
            raise AssertionError("unexpected subprocess")
        cli_calls.append((args, kwargs["input"]))
        Path(args[args.index("-o") + 1]).write_text('{"status":"ok"}')
        return SimpleNamespace(returncode=0, stdout="")

    def offline_http(url, headers, body, timeout):
        posts.append((url, headers, body))
        return {
            "model": body["model"],
            "choices": [
                {"message": {"content": '{"status":"ok","thinking":"private"}'}}
            ],
        }

    def generic(manifest, study, **kwargs):
        return {"planner": kwargs["planner"], "coder": kwargs["coder"]}

    environment = {
        "OPENAI_API_KEY": "offline-cli-marker",
        "OPENCODE_API_KEY": "offline-go-marker",
        "AUTOOPT_CODEX_LUNA_MODEL": "other",
        "AUTOOPT_OPENCODE_GLM5_MODEL": "other",
    }
    with (
        patch.dict(os.environ, environment, clear=True),
        patch.object(p, "ROOT", root),
        patch.object(p, "CONFIG", root / "registry.json"),
        patch.object(p, "_post_json", offline_http),
        patch.object(
            p,
            "executable",
            lambda ident: "/fixture/codex" if ident in p.CODEX else None,
        ),
        patch.object(p.subprocess, "run", offline_cli),
        patch.object(
            p, "_opencode_cli", side_effect=AssertionError("unexpected CLI fallback")
        ),
    ):
        p.update("codex_sol", {"reasoning": "medium"})
        p.update("opencode_glm5", {"api_key": "private-fixture-value"})
        checks["private_registry_permissions"] = (
            p.CONFIG.stat().st_mode & 0o777 == 0o600
        )
        public = cli_call("providers", "status")
        checks["public_status_omits_private_values"] = (
            "private-fixture-value" not in json.dumps(public)
        )
        for ident in p.FLAGSHIPS:
            response = cli_call("providers", "test", ident)
            checks["cli_routes_" + ident] = (
                response["connected"]
                and response["json_ok"]
                and response["model"] == p.FLAGSHIPS[ident][1]
            )
        checks["codex_local_isolation"] = all(
            "--ignore-user-config" in args
            and "--ephemeral" in args
            and args[args.index("--sandbox") + 1] == "read-only"
            for args, _ in cli_calls
        )
        checks["codex_model_and_effort"] = [
            (args[args.index("--model") + 1], args[args.index("-c") + 1])
            for args, _ in cli_calls
        ] == [
            ("gpt-6-luna", 'model_reasoning_effort="low"'),
            ("gpt-6.2-sol", 'model_reasoning_effort="medium"'),
        ]
        checks["fixed_compact_go_http"] = len(posts) == 2 and all(
            url == p.GO_URL + "/chat/completions"
            and body["response_format"] == {"type": "json_object"}
            and headers["Authorization"].startswith("Bearer ")
            and body["messages"][0]["content"]
            == json.dumps(
                json.loads(body["messages"][0]["content"]), separators=(",", ":")
            )
            for url, headers, body in posts
        )
        with p.conversation("offline-a"):
            reply, _ = p.invoke("opencode_glm5", {"check": 1})
            p.invoke("opencode_qwen_max", {"check": 2})
        with p.conversation("offline-b"):
            p.invoke("opencode_glm5", {"check": 3})
        sessions = [headers["x-opencode-session"] for _, headers, _ in posts[-3:]]
        checks["opaque_session_per_campaign"] = (
            sessions[0] == sessions[1] != sessions[2] and "offline" not in sessions[0]
        )
        checks["private_reasoning_removed"] = "thinking" not in reply
        checks["locked_models_and_route"] = all(
            denied(lambda: p.update(ident, {"model": "unexpected"}))
            for ident in p.FLAGSHIPS
        )
        checks["locked_effort_and_template"] = denied(
            lambda: p.update("codex_luna", {"reasoning": "high"})
        ) and denied(lambda: p.update("codex_cli", {"args_template": "exec"}))
        p.update("codex_cli", {"model": "gpt-6.2-sol", "reasoning": "low"})
        cfg = p.read_config()
        cfg["providers"]["codex_cli"]["args_template"] = "stale"
        save(p.CONFIG, cfg)
        p.invoke("codex_cli", {"check": "legacy"})
        args = cli_calls[-1][0]
        checks["legacy_codex_cannot_override_flags"] = (
            "stale" not in args and "--ignore-user-config" in args
        )
        count = len(posts)
        restricted = ("deepseek-v4-pro", "kimi-k3.1-pro", "gpt-6-luna")
        checks["denied_go_routes"] = all(
            denied(lambda: p.update("opencode_glm", {"model": model}))
            for model in restricted
        )
        os.environ["AUTOOPT_LLM_CMD"] = "opencode run --model=opencode-go/kimi-k3.1-pro"
        checks["legacy_command_obeys_route_restriction"] = denied(p.command_args)
        os.environ["AUTOOPT_LLM_CMD"] = "codex exec -"
        cmd = p.command_args()
        checks["legacy_command_codex_isolated"] = (
            "--ignore-user-config" in cmd and 'model_reasoning_effort="low"' in cmd
        )
        del os.environ["AUTOOPT_LLM_CMD"]
        cfg = p.read_config()
        cfg["providers"]["openai_compatible"] = {
            "base_url": p.GO_URL,
            "model": "provider/GPT-6-LUNA ",
        }
        save(p.CONFIG, cfg)
        checks["disabled_alias_stopped_before_transport"] = (
            not p.status("openai_compatible")["available"]
            and denied(lambda: p.invoke("openai_compatible", {}))
            and len(posts) == count
        )
        with patch.object(
            p,
            "_post_json",
            return_value={
                "model": "different",
                "choices": [{"message": {"content": "{}"}}],
            },
        ):
            checks["mismatched_flagship_rejected"] = denied(
                lambda: p.invoke("opencode_glm5", {})
            )
        with patch.object(
            p, "_post_json", return_value={"choices": [{"message": {"content": "bad"}}]}
        ) as post:
            checks["no_paid_format_retry"] = (
                denied(lambda: p.invoke("opencode_qwen_max", {}))
                and post.call_count == 1
            )
        cli_call(
            "providers", "bind", "--planner", "codex_luna", "--coder", "opencode_glm5"
        )
        with patch.object(generic_repo, "campaign", generic):
            roles = cli_call("step", "--task", "custom:offline.json")
            checks["custom_task_inherits_role_bindings"] = roles == {
                "planner": "codex_luna",
                "coder": "opencode_glm5",
            }
            roles = cli_call(
                "optimize",
                "--task",
                "custom:offline.json",
                "--planner-provider",
                "codex_sol",
                "--coder-provider",
                "opencode_qwen_max",
                "--max-steps",
                "1",
            )
            checks["explicit_cli_roles_win"] = roles == {
                "planner": "codex_sol",
                "coder": "opencode_qwen_max",
            }
        with (
            patch.object(cli, "require_assets", create=True),
            patch.object(
                cli,
                "one_step",
                lambda args: {"planner": p.role("planner"), "coder": p.role("coder")},
            ),
        ):
            roles = cli_call(
                "step",
                "--task",
                "pa2-contest",
                "--study",
                "flagship-offline-check",
                "--budget-s",
                "5",
                "--planner-provider",
                "opencode_qwen_max",
                "--coder-provider",
                "codex_luna",
            )
            checks["builtin_cli_role_order"] = roles == {
                "planner": "opencode_qwen_max",
                "coder": "codex_luna",
            }
        with patch.object(p, "status", return_value={"available": False}):
            checks["explicit_unavailable_provider_not_relabeled"] = (
                p.role("coder") == "codex_luna"
            )
    return checks


def legacy_checks(root):
    checks = {}
    commands = []

    class Link:
        def call(self, action, **kwargs):
            commands.append((action, kwargs["command"]))
            return "measured"

    @contextmanager
    def admitted(platform, gpu, session):
        if platform != "h20" or gpu != 0:
            raise AssertionError("unexpected resource")
        yield Link()

    @contextmanager
    def refused(*_):
        raise cluster.Unavailable("external_busy")
        yield

    def dispatch():
        return legacy.run("CUDA_VISIBLE_DEVICES=0 python3 trusted_driver.py")

    with (
        patch.object(legacy, "connection", return_value=(["offline"], "fixture")),
        patch.object(legacy, "bounded", side_effect=lambda args, timeout: args[-1]),
    ):
        checks["no_unleased_legacy_gpu_dispatch"] = denied(dispatch)
        cpu = legacy.run("export CUDA_VISIBLE_DEVICES='' && python3 cpu_worker.py")
        checks["cpu_transport_stays_device_hidden"] = cpu.startswith(
            "export CUDA_VISIBLE_DEVICES='';"
        )
        with patch.object(cluster, "lease", refused):

            def attempt():
                with legacy.lease(0, "fixture"):
                    dispatch()

            checks["legacy_uses_physical_admission"] = denied(attempt) and not commands
        with patch.object(cluster, "lease", admitted):
            with legacy.lease(0, "fixture") as gpu:
                with ThreadPoolExecutor(1) as pool:
                    result = pool.submit(dispatch).result()
                checks["legacy_worker_uses_same_locked_channel"] = (
                    gpu == 0
                    and result == "measured"
                    and commands
                    == [
                        (
                            "legacy_h20",
                            'CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" python3 trusted_driver.py',
                        )
                    ]
                )
                checks["different_gpu_refused"] = denied(
                    lambda: legacy.run("CUDA_VISIBLE_DEVICES=1 python3 driver.py")
                )
            checks["release_closes_legacy_dispatch"] = denied(dispatch)
        with (
            patch.object(legacy, "CONFIG", root / "registry.json"),
            patch.object(
                cluster,
                "get_public",
                return_value={
                    "idle": [],
                    "available": True,
                    "gpus": [{"state": "telemetry_missing"}],
                },
            ),
        ):
            checks["legacy_inventory_preserves_missing_visibility"] = (
                legacy.status()["gpus"][0]["state"] == "telemetry_missing"
            )
    return checks


def run():
    with TemporaryDirectory(prefix="autoopt-flagship-check-") as tmp:
        root = Path(tmp)
        checks = {**provider_checks(root), **legacy_checks(root)}
    if not all(checks.values()):
        raise AssertionError([k for k, v in checks.items() if not v])
    return dict(
        scope="offline dispatch and admission checks",
        model_requests=0,
        gpu_launches=0,
        passed=sum(checks.values()),
        total=len(checks),
        checks=checks,
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
