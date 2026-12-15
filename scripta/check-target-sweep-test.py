#!/usr/bin/env python3
"""Fixture test for scripta/check-target-sweep (run by check-static-gates).

Proves the ratchet mechanics of the check/emit agreement gate with a stub
`faber` whose verdicts the test plants, so no compiler build or real corpus
walk is needed:

  - an all-agree sweep against an exact baseline exits 0
  - a planted check-passes-emit-refuses above its baseline line fails (exit 1)
  - a planted check-refuses-emit-passes above its baseline line fails (exit 1)
  - a count that fell below its line fails (the stale baseline must be lowered)
  - a swept target with no baseline line fails as unbaselined
  - an input that fails plain check is skipped, never swept, even when its
    planted verdicts disagree
  - explicit-paths mode prints per-target counts and never consults the
    baseline
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GATE = Path(__file__).resolve().parent / "check-target-sweep"

# The stub `faber`: decides each verdict from a behavior.json sidecar written
# by the test, keyed by input basename. Every refusal prints one identifying
# line to stderr so the gate's sample output is assertable.
STUB = """\
#!/usr/bin/env python3
import json
import sys
from pathlib import Path

args = sys.argv[1:]
behavior = json.loads((Path(__file__).parent / "behavior.json").read_text())
name = Path(args[-1]).name
mode = behavior.get(name, "agree")

if args[0] == "check" and "--target" not in args:
    # Plain-analysis probe: only a "skip" input refuses.
    if mode == "skip":
        print(f"stub: {name} fails plain check", file=sys.stderr)
        sys.exit(1)
    sys.exit(0)

if mode == "skip":
    mode = "agree"  # never reached: skipped inputs are not swept
if args[0] == "check":
    refuses = mode == "overrefusal"
else:  # emit
    refuses = mode == "violation"
if refuses:
    print(f"stub: {name} refused by {args[0]}", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
"""


class CheckTargetSweep(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.stub_dir = self.root / "stub"
        self.stub_dir.mkdir()
        stub = self.stub_dir / "faber"
        stub.write_text(STUB, encoding="utf-8")
        stub.chmod(0o755)
        (self.stub_dir / "behavior.json").write_text("{}", encoding="utf-8")

    def corpus(self, files: dict[str, str]) -> None:
        for rel, text in files.items():
            path = self.root / "corpus" / "reference" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    def behavior(self, mapping: dict[str, str]) -> None:
        (self.stub_dir / "behavior.json").write_text(
            json.dumps(mapping), encoding="utf-8"
        )

    def baseline(self, lines: list[str]) -> None:
        scripta = self.root / "scripta"
        scripta.mkdir(exist_ok=True)
        (scripta / "check-target-sweep.baseline").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    def sweep(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                str(GATE),
                "--faber",
                str(self.stub_dir / "faber"),
                "--root",
                str(self.root),
                "--targets",
                "rust",
                *args,
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )

    def test_agreeing_sweep_against_an_exact_baseline_passes(self):
        self.corpus({"a/clean.fab": "main {}\n", "a/other.fab": "main {}\n"})
        self.behavior({"clean.fab": "agree", "other.fab": "agree"})
        self.baseline(["rust\t0\t0"])
        result = self.sweep()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("0 disagreements", result.stdout)

    def test_check_passes_emit_refuses_above_baseline_fails(self):
        self.corpus({"a/clean.fab": "main {}\n", "a/broken.fab": "main {}\n"})
        self.behavior({"clean.fab": "agree", "broken.fab": "violation"})
        self.baseline(["rust\t0\t0"])
        result = self.sweep()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(
            "rust: check-passes-emit-refuses rose to 1 (baseline 0)", result.stdout
        )
        self.assertIn("violation: [rust]", result.stdout)
        self.assertIn("stub: broken.fab refused by emit", result.stdout)

    def test_check_refuses_emit_passes_above_baseline_fails(self):
        self.corpus({"a/broken.fab": "main {}\n"})
        self.behavior({"broken.fab": "overrefusal"})
        self.baseline(["rust\t0\t0"])
        result = self.sweep()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(
            "rust: check-refuses-emit-passes rose to 1 (baseline 0)", result.stdout
        )
        self.assertIn("overrefusal: [rust]", result.stdout)
        self.assertIn("stub: broken.fab refused by check", result.stdout)

    def test_a_count_below_its_baseline_line_fails(self):
        self.corpus({"a/clean.fab": "main {}\n"})
        self.behavior({"clean.fab": "agree"})
        self.baseline(["rust\t1\t0"])
        result = self.sweep()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(
            "rust: check-passes-emit-refuses fell to 0; lower its line", result.stdout
        )

    def test_a_target_without_a_baseline_line_fails(self):
        self.corpus({"a/clean.fab": "main {}\n"})
        self.behavior({"clean.fab": "agree"})
        self.baseline(["ts\t0\t0"])
        result = self.sweep()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("unbaselined target: rust", result.stdout)

    def test_an_input_failing_plain_check_is_skipped_not_swept(self):
        # negative.fab would disagree on the target sweep, but it fails the
        # plain-analysis probe, so the gate skips it and stays green.
        self.corpus({"a/negative.fab": "main {}\n", "a/clean.fab": "main {}\n"})
        self.behavior({"negative.fab": "skip", "clean.fab": "agree"})
        self.baseline(["rust\t0\t0"])
        result = self.sweep()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("1 skipped (fail plain check)", result.stdout)

    def test_explicit_paths_print_counts_and_ignore_the_baseline(self):
        self.corpus({"a/broken.fab": "main {}\n"})
        self.behavior({"broken.fab": "violation"})
        self.baseline(["rust\t0\t0"])
        result = self.sweep(str(self.root / "corpus/a/broken.fab"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(
            "rust: 0 agree, 0 skipped, 1 check-passes-emit-refuses", result.stdout
        )


if __name__ == "__main__":
    unittest.main()
