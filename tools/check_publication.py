"""Regression checks for publication rules and exported CUDA evidence."""

import gzip
import io
import json
import sys
import unittest
import zipfile

from extract_cuda import bundle
from release_check import ROOT, inspect_content

sys.path.insert(0, str(ROOT))
try:
    from autoopt.v2 import paired_evidence as paired
finally:
    sys.path.pop(0)


class PublicationTests(unittest.TestCase):
    def test_public_text(self):
        self.assertEqual(
            inspect_content(b"Measured on a reference tier.", "docs/run.md"), 0
        )

    def test_unicode_boundaries(self):
        for code in (0x3000, 0x303F, 0x3400, 0x9FFF, 0xF900, 0xFAFF, 0xFF00, 0xFFEF):
            value = chr(code)
            with self.subTest(code=code):
                with self.assertRaises(ValueError):
                    inspect_content(value.encode(), "caption.svg")
                with self.assertRaises(ValueError):
                    inspect_content(b"{}", value + ".json")
                with self.assertRaises(ValueError):
                    inspect_content(json.dumps({"note": value}).encode(), "record.json")

    def test_private_machine_details(self):
        for value in (b"/home/" + b"example/project", b"example-macbook" + b".local"):
            with self.assertRaises(ValueError):
                inspect_content(value, "metadata.json")

    def test_nested_archive(self):
        for name, data in (
            ("results.json.gz", gzip.compress(chr(0x4E00).encode())),
            ("draft.tex", b"source"),
            ("paper/notes.md", b"draft"),
            ("renamed.bin", b"%PDF-1.7"),
            ("targets.json", b"{}"),
        ):
            with self.subTest(name=name):
                stream = io.BytesIO()
                with zipfile.ZipFile(stream, "w") as archive:
                    archive.writestr(name, data)
                with self.assertRaises(ValueError):
                    inspect_content(stream.getvalue(), "records.zip")


class EvidenceTests(unittest.TestCase):
    def test_invalid_reference_is_unscored(self):
        status, data = bundle("open_spmv_csr", "vendor", None, "replay")
        record = json.loads(data["record.json"])
        self.assertEqual(status, "invalid")
        self.assertEqual(record["failure"]["detail"]["returncode"], 5)
        self.assertNotIn("request_blocks", record)
        repaired, other = bundle("open_spmv_csr", "vendor_refresh", None, "replay")
        self.assertEqual(repaired, "complete")
        self.assertNotEqual(data["selected.cu"], other["selected.cu"])
        self.assertEqual(data["baseline.cu"], other["baseline.cu"])
        new = json.loads(other["record.json"])
        self.assertTrue(new["post_hoc"])
        self.assertEqual(len(new["request_blocks"]), 1)

    def test_control_uses_unchanged_counterparty(self):
        _, paired = bundle("open_gemm_silu", "template_only", 101, "replay")
        _, original = bundle("open_gemm_silu", "stream_evolve", 101, "replay")
        record = json.loads(paired["record.json"])
        self.assertEqual(record["arms"], {"A": "selected", "B": "stream_evolve"})
        self.assertEqual(len(record["request_blocks"]), 3)
        self.assertEqual(paired["stream_evolve.cu"], original["selected.cu"])
        self.assertEqual(paired["stream_evolve_audit.cu"], original["selected_audit.cu"])

    def test_unmeasured_method_is_unavailable(self):
        with self.assertRaises(ValueError):
            bundle("open_gemm_silu", "naive_ai", 101, "extra")


class PairedMeasurements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = paired.load()
        cls.results = paired.results()

    def test_six_seed_grid(self):
        data = self.results["six"]
        self.assertEqual((data["pairs"], data["requests"]), (48, 35712))
        self.assertEqual(data["elements"], 54059928)
        for panel, expected in (("data", 1.034993), ("resize", 1.017840)):
            treated = data["panels"][panel]["TH"]["combined"]
            self.assertEqual(treated["same"], 13)
            self.assertAlmostEqual(treated["gm"][0], expected, places=6)
        self.assertFalse(any(data["stable"].values()))

    def test_order_and_identity(self):
        program = self.results["direct"]["fragments"]
        self.assertEqual(program["same"], 6)
        self.assertGreater(min(program["raw"]), 1.03)
        self.assertLess(max(program["adjusted"]), 1.03)
        shared = self.results["crossed"]["H20"]["GEMM"]
        self.assertAlmostEqual(shared["joint"], 57.076, places=3)
        self.assertAlmostEqual(shared["total"], 3.229, places=3)

    def test_missing_or_malformed_evidence(self):
        d = self.data
        with self.assertRaises(ValueError):
            paired.direct(d["direct"][1:])
        with self.assertRaises(ValueError):
            paired.aggregate({**d["six"], "pairs": d["six"]["pairs"][1:]})
        with self.assertRaises(ValueError):
            paired.crossed({**d["crossed"], "A100": d["crossed"]["A100"][:-1]})
        with self.assertRaises(ValueError):
            paired.order_blocks(d["six"]["pairs"][0]["samples"][:-1])


if __name__ == "__main__":
    unittest.main()
