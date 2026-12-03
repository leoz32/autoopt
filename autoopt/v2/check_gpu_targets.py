"""Offline NVIDIA discovery, compiler and lease tests. No network or model calls."""

import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
import uuid
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from . import cluster_node as worker
from . import exp10_cuda as study
from . import gpu_targets as gpu
from . import remote_cluster as cluster
from .adapters import cuda_suite

DEVICES = [
    ("Tesla V100", "7.0", "sm_70", "Volta"),
    ("Tesla T4", "7.5", "sm_75", "Turing"),
    ("RTX 2080 Ti", "7.5", "sm_75", "Turing"),
    ("A100", "8.0", "sm_80", "Ampere"),
    ("A40", "8.6", "sm_86", "Ampere"),
    ("RTX 3090", "8.6", "sm_86", "Ampere"),
    ("RTX 4090", "8.9", "sm_89", "Ada Lovelace"),
    ("L40S", "8.9", "sm_89", "Ada Lovelace"),
    ("L4", "8.9", "sm_89", "Ada Lovelace"),
    ("H100", "9.0", "sm_90", "Hopper"),
    ("H200", "9.0", "sm_90", "Hopper"),
    ("B200", "10.0", "sm_100", "Blackwell"),
    ("RTX 5090", "12.0", "sm_120", "Blackwell"),
]


def fixture(devices):
    xml = [f"<nvidia_smi_log><attached_gpus>{len(devices)}</attached_gpus>"]
    csv = []
    for i, (name, cap, _, _) in enumerate(devices):
        uid = "GPU-" + str(uuid.UUID(int=i + 1))
        xml.append(f"""<gpu><product_name>{name}</product_name><uuid>{uid}</uuid>
        <fb_memory_usage><total>24576 MiB</total><used>16 MiB</used></fb_memory_usage>
        <utilization><gpu_util>0 %</gpu_util></utilization>
        <gpu_virtualization_mode><virtualization_mode>None</virtualization_mode></gpu_virtualization_mode>
        <processes><process_info><type>G</type><pid>7</pid></process_info></processes></gpu>""")
        csv.append(f'{i}, {uid}, "{name}", {cap}, 24576, 16, 0')
    return "".join(xml) + "</nvidia_smi_log>", "\n".join(csv)


class Discovery(unittest.TestCase):
    def observe(self, xml, csv, props=None, visible=None):
        def smi(command, **kwargs):
            if command == ["nvidia-smi", "-q", "-x"]:
                return subprocess.CompletedProcess(command, 0, xml)
            self.assertEqual(
                command,
                [
                    "nvidia-smi",
                    "--query-gpu=" + gpu.QUERY,
                    "--format=csv,noheader,nounits",
                ],
            )
            return subprocess.CompletedProcess(command, 0, csv)

        with (
            patch.object(worker, "PLATFORM", "fixture", create=True),
            patch.object(worker.subprocess, "run", side_effect=smi),
            patch.object(gpu, "driver_properties", return_value=props or {}),
            patch.dict(os.environ),
        ):
            if visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = visible
            return worker.observe()

    def test_every_generation(self):
        cards = self.observe(*fixture(DEVICES))
        self.assertEqual(len(cards), len(DEVICES))
        for card, (name, _, arch, family) in zip(cards, DEVICES):
            with self.subTest(name=name):
                self.assertEqual(
                    (card["arch"], card["family"], card["state"]),
                    (arch, family, "idle"),
                )
                self.assertEqual(card["graphics_processes"], 1)
                self.assertNotIn(card["_uid"], json.dumps(worker.public(card)))
                code = arch[3:]
                self.assertEqual(
                    gpu.compiler_plan(arch, [arch])["flags"],
                    [
                        "-gencode",
                        f"arch=compute_{code},code=[sm_{code},compute_{code}]",
                    ],
                )

    def test_generic_device_name(self):
        card = self.observe(
            *fixture([("Unlisted accelerator, large memory", "12.1", "", "")])
        )[0]
        self.assertEqual(card["arch"], "sm_121")

    def test_driver_properties_and_visibility(self):
        xml, csv = fixture(DEVICES[:2])
        props = {
            gpu.parse_csv(csv)[1]["uuid"]: dict(
                arch="sm_75", l2_bytes=1234, shared_memory_per_block_bytes=5678
            )
        }
        a, b = self.observe(xml, csv, props, "1")
        self.assertEqual(a["state"], "telemetry_missing")
        self.assertEqual(
            (b["state"], b["l2_bytes"], b["shared_memory_per_block_bytes"]),
            ("idle", 1234, 5678),
        )
        self.assertEqual(
            self.observe(xml, csv.replace("7.5", "8.0"), props)[1]["state"],
            "telemetry_missing",
        )

    def test_disagreeing_views(self):
        xml, csv = fixture(DEVICES[:2])
        with self.assertRaises(ValueError):
            self.observe(xml, "\n".join(reversed(csv.splitlines())))
        self.assertEqual(
            self.observe(xml, csv.replace(", 16, 0", ", 300, 0"))[0]["state"],
            "external_busy",
        )
        self.assertEqual(
            self.observe(xml, csv.replace(", 16, 0", ", 16, 1"))[0]["state"],
            "external_busy",
        )
        self.assertEqual(
            self.observe(xml, csv.replace("24576", "N/A"))[0]["state"],
            "telemetry_missing",
        )

    def test_scope(self):
        xml, _ = fixture(DEVICES[:1])

        def card(text, **kwargs):
            return worker.inventory("any", text, **kwargs)[0]

        self.assertTrue(card(xml)["physical_visibility"])
        self.assertEqual(card(xml, container=True)["scope"], "container")
        self.assertEqual(card(xml.replace("None", "VGPU"))["scope"], "vgpu")
        mig = card(
            xml.replace(
                "<gpu>", "<gpu><mig_mode><current_mig>Enabled</current_mig></mig_mode>"
            )
        )
        self.assertEqual((mig["scope"], mig["state"]), ("mig", "telemetry_missing"))

    def test_architecture_filter(self):
        with patch.object(worker, "ARCH", "sm_90a"):
            hopper, blackwell = self.observe(*fixture([DEVICES[9], DEVICES[-1]]))
            self.assertEqual(hopper["arch"], "sm_90a")
            self.assertTrue(hopper["selected"])
            self.assertFalse(blackwell["selected"])

    def test_portable_ptx(self):
        for target in ("sm_89", "sm_90", "sm_100", "sm_120"):
            plan = gpu.compiler_plan(
                target,
                ["sm_70", "sm_86", "sm_90a"],
                ["compute_70", "compute_86", "compute_90a"],
            )
            self.assertEqual(
                plan["flags"], ["-gencode", "arch=compute_86,code=compute_86"]
            )
            self.assertEqual(plan["mode"], "ptx-jit")
        self.assertEqual(
            gpu.compiler_plan("sm_120", ["sm_89", "sm_100"])["virtual_arch"],
            "compute_100",
        )
        with self.assertRaises(ValueError):
            gpu.compiler_plan("sm_70", ["sm_75"])
        with self.assertRaises(ValueError):
            gpu.compiler_plan("sm_120", ["sm_90a"])

    def test_hopper_specialization(self):
        plan = gpu.compiler_plan("sm_90a", ["sm_90", "sm_90a"])
        self.assertEqual(
            plan["flags"],
            [
                "-gencode",
                "arch=compute_90a,code=sm_90a",
                "-gencode",
                "arch=compute_90,code=compute_90",
            ],
        )
        self.assertEqual(
            gpu.compiler_plan("sm_90", ["sm_90", "sm_90a"])["virtual_arch"],
            "compute_90",
        )


class Channels(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.config = self.base / "targets.json"
        self.env = patch.dict(
            os.environ,
            {
                "AUTOOPT_TARGETS_FILE": str(self.config),
                "XDG_CACHE_HOME": str(self.base / "cache"),
                "PATH": str(self.base) + os.pathsep + os.environ["PATH"],
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        self.settings = {
            "mode": "local",
            "work_dir": str(self.base / "work area"),
            "max_leased_gpus": 2,
        }
        self.configure(local=self.settings)

    def configure(self, **rows):
        self.config.write_text(json.dumps({"targets": rows}))

    def program(self, name, body):
        path = self.base / name
        path.write_text("#!/bin/sh\nset -eu\n" + body + "\n")
        path.chmod(0o700)

    def devices(self):
        xml, csv = fixture([DEVICES[5], DEVICES[-1]])
        os.environ.update(TEST_GPU_XML=xml, TEST_GPU_CSV=csv)
        self.program(
            "nvidia-smi",
            """case "$1" in
        -q) printf '%s' "$TEST_GPU_XML" ;;
        --query-gpu=*) printf '%s' "$TEST_GPU_CSV" ;;
        *) exit 1 ;;
        esac""",
        )
        os.environ["FIXTURE_BINARY"] = str(self.base / "fixture-run")
        self.program(
            "fixture-run", r"""printf '{"bound":"%s"}\n' "$CUDA_VISIBLE_DEVICES" """
        )
        self.program(
            "nvcc",
            r"""case "$1" in
        --list-gpu-code) echo "sm_80 sm_86 sm_90 sm_90a" ;;
        --list-gpu-arch) echo "compute_80 compute_86 compute_90 compute_90a" ;;
        --version) echo "fixture compiler" ;;
        *) while [ "$1" != "-o" ]; do shift; done
           cp "$FIXTURE_BINARY" "$2"
           chmod +x "$2" ;;
        esac""",
        )

    def test_unavailable_host(self):
        os.environ["PATH"] = str(self.base)
        result = cluster.status("local")
        self.assertTrue(result["reachable"])
        self.assertFalse(result["available"])
        self.assertEqual(result["gpus"], [])

    def test_config_and_local_transport(self):
        self.devices()
        other = dict(self.settings, work_dir=str(self.base / "another"), gpu=1)
        self.configure(local=self.settings, second=other)
        status = cluster.status("local")
        self.assertEqual(status["idle"], [0, 1])
        self.assertEqual(
            [g["compiler"]["mode"] for g in status["gpus"]], ["sass+ptx", "ptx-jit"]
        )
        self.assertEqual(cluster.status("second")["idle"], [1])
        with cluster.lease("local", 1, "first") as link:
            self.assertEqual(cluster.status("second")["gpus"][1]["state"], "leased")
            with (
                self.assertRaises(cluster.Unavailable),
                cluster.lease("second", 1, "duplicate"),
            ):
                pass
            digest = link.put("scratch", b"fixture")["sha256"]
            link.put("sources/" + digest + ".cu", b"fixture")
            result = link.call("run", sha256=digest, host=False, args=[0] * 8)
            self.assertIn("arch=compute_90,code=compute_90", result["build"]["flags"])
            self.assertEqual(
                result["samples"][0]["bound"],
                gpu.parse_csv(os.environ["TEST_GPU_CSV"])[1]["uuid"],
            )
            with cluster.lease("local", 0, "different") as second:
                runner = cuda_suite.Runner(second)
                self.assertIn(
                    "arch=compute_86,code=[sm_86,compute_86]",
                    runner.build("cuda_spmv_csr", cuda_suite.baseline("cuda_spmv_csr"))[
                        "flags"
                    ],
                )
        self.assertEqual(cluster.status("second")["idle"], [1])

    def test_lease_and_memory_limits(self):
        self.devices()
        self.configure(local=dict(self.settings, max_idle_mib=16))
        self.assertEqual(cluster.status()["idle"], [])
        self.configure(local=dict(self.settings, max_idle_mib=17, max_leased_gpus=1))
        with cluster.lease("local", 0, "held"):
            with (
                self.assertRaises(cluster.Unavailable),
                cluster.lease("local", 1, "extra"),
            ):
                pass

    def test_shared_alias_limit(self):
        self.devices()
        self.configure(
            local=dict(self.settings, max_leased_gpus=1),
            other=dict(self.settings, work_dir=str(self.base / "second")),
        )
        with cluster.lease("local", 0, "held"):
            with (
                self.assertRaises(cluster.Unavailable),
                cluster.lease("other", 1, "second"),
            ):
                pass

    def test_missing_compiler(self):
        self.devices()
        self.configure(local=dict(self.settings, nvcc=str(self.base / "missing")))
        status = cluster.status()
        self.assertEqual(status["idle"], [0, 1])
        self.assertEqual(cluster.selected_cards(status), [])

    def test_cli_and_deterministic_runner(self):
        self.devices()
        result = subprocess.run(
            [sys.executable, "-B", "-m", "autoopt.cli", "gpu-probe"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(json.loads(result.stdout)["gpus"][1]["arch"], "sm_120")
        # Exercise the full local entry point with synthetic CPU responses in
        # an isolated temporary directory. Nothing enters the evidence archive.
        binary = self.base / "fixture-run"
        binary.write_text(r"""#!/bin/sh
while [ "$8" -gt 0 ]; do
  printf '{"elements_checked":%s,"max_abs_error":0,"request_ms":4,"prep_ms":1,"restore_ms":0,"kernel_event_ms":1,"transfer_event_ms":2,"h2d_event_ms":1,"d2h_event_ms":1}\n' "$1"
  set -- "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$(($8-1))"
done
""")
        binary.chmod(0o700)
        output = self.base / "synthetic-output"
        command = [
            sys.executable,
            "-B",
            "-m",
            "autoopt.v2.exp10_spmv",
            "--measure",
            "local",
            "--gpu",
            "1",
            "--output",
            str(output),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=80)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        row = json.loads((output / "spmv-local.json").read_text())
        self.assertEqual(
            (row["admission"]["index"], row["admission"]["arch"]), (1, "sm_120")
        )
        self.assertEqual(row["matched_order"]["order"], "ABBA")
        self.assertEqual(cluster.status()["leases"], [])

    def test_ssh_worker_payload_offline(self):
        self.devices()
        row = dict(
            self.settings, mode="ssh", host="fixture-host", nvcc=str(self.base / "nvcc")
        )
        self.configure(remote=row)
        self.assertNotIn(row["host"], json.dumps(cluster.targets()))
        command = cluster._command("remote")
        self.assertEqual((command[0], command[-2]), ("ssh", row["host"]))
        # Run the exact quoted worker payload in a local shell.
        self.assertEqual(shlex.split(command[-1])[0], "python3")
        reply = subprocess.run(
            ["/bin/sh", "-c", command[-1]],
            input='{"action":"status"}\n',
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        self.assertEqual(json.loads(reply.stdout)["data"]["idle"], [0, 1])

    def test_mixed_architecture_scheduler(self):
        self.devices()
        self.configure(local=self.settings, other=dict(self.settings, gpu=1))
        observed = []

        def session(device, node, arch):
            task = "cuda_spmv_csr"
            build = device.build(task, cuda_suite.baseline(task))
            with device.acquire("mixed-host") as runner:
                self.assertEqual(runner.link.card["arch"], arch)
                observed.append((node, arch, build["flags"][-1]))
            return {"complete": False}

        def pending(*args):
            return [("first", None, ()), ("second", None, ())]

        with (
            patch.object(study, "ROOT", self.base / "study"),
            patch.object(study, "session", session),
            patch.object(study, "pending", pending),
            redirect_stdout(io.StringIO()),
        ):
            state = cluster.status("local")
            study.run_host("local", state, "luna", [], 1)
            # A different SKU becoming idle cannot replace the recorded type.
            study.run_host("local", dict(state, idle=[1]), "luna", [], 1)
            study.run_host("other", cluster.status("other"), "luna", [], 1)
        self.assertEqual(
            observed,
            [("local", "sm_86", "arch=compute_86,code=[sm_86,compute_86]")] * 2
            + [("other", "sm_120", "arch=compute_90,code=compute_90")] * 2,
        )

    def test_legacy_worker_channel(self):
        self.devices()
        xml, csv = fixture([("H20", "9.0", "sm_90", "Hopper")])
        os.environ.update(
            TEST_GPU_XML=xml.replace("16 MiB", "499 MiB"),
            TEST_GPU_CSV=csv.replace(", 16, 0", ", 499, 0"),
        )
        config = dict(cluster.LEGACY["h20"], work_dir=str(self.base / "legacy"))
        with (
            patch.dict(cluster.LEGACY, h20=config),
            patch.object(
                cluster.remote_h20, "connection", return_value=(["ssh"], "fixture")
            ) as connection,
        ):
            payload = cluster._command("h20")
            connection.assert_called_once_with()
        self.assertEqual(payload[:2], ["ssh", "fixture"])
        requests = [
            dict(action="status"),
            dict(action="acquire", gpu=0, session="legacy"),
            dict(action="release"),
        ]
        reply = subprocess.run(
            ["/bin/sh", "-c", payload[-1]],
            input="".join(json.dumps(x) + "\n" for x in requests),
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        results = [json.loads(s) for s in reply.stdout.splitlines()]
        self.assertEqual([r["ok"] for r in results], [True] * 3)
        self.assertEqual(results[0]["data"]["idle"], [0])
        self.assertFalse(results[1]["data"]["physical_visibility"])
        self.assertEqual(results[1]["data"]["arch"], "sm_90")

    def test_invalid_target(self):
        for change in (
            dict(max_idle_mib=0),
            dict(max_leased_gpus=True),
            dict(gpu=-1),
            dict(mode="ssh", host="-invalid"),
            dict(arch="sm_unknown"),
        ):
            self.configure(test={**self.settings, **change})
            with self.assertRaises(ValueError):
                cluster.config("test")


if __name__ == "__main__":
    unittest.main(verbosity=2)
