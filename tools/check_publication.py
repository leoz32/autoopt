"""Regression checks for publication rules. Fixtures exist only in memory."""

import gzip
import io
import json
import unittest
import zipfile

from release_check import inspect_content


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


if __name__ == "__main__":
    unittest.main()
