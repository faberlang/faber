"""End-to-end smoke checks for the repository entry point."""

import subprocess
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "translate"


class ImportTest(unittest.TestCase):
    def test_translate_from_another_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "translated"
            for selection in ("all", "partition"):
                subprocess.run(
                    [TOOL, selection, "--out-dir", out], cwd=directory, check=True
                )
            for module, name in (
                ("overlap", "find_cross_chunk_overlap"),
                ("engine", "queue_write"),
                ("partition", "chunk_workgroups"),
            ):
                source = (out / f"{module}.fab").read_text(encoding="utf-8")
                self.assertIn(f"fn {name}(", source)
                self.assertGreater((out / f"{module}.hir").stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
