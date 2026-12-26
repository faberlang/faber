#!/usr/bin/env python3
"""Fixture tests for scripta/check-readme-examples.

The checker's compiler is a stub here: these tests prove which fences are sent
to it, that a rejection fails the checker, and that a malformed fragment
contract is refused before the stub is invoked.
"""

import os
import re
import runpy
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKER = ROOT / "scripta/check-readme-examples"
MODULE = runpy.run_path(str(CHECKER))

STUB = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import os
    import pathlib
    import sys

    marker = pathlib.Path(os.environ["STUB_MARKER"])
    with marker.open("a", encoding="utf-8") as log:
        log.write(" ".join(sys.argv[1:]) + "\\n")
    output = os.environ.get("STUB_OUTPUT", "")
    if output:
        print(output)
    raise SystemExit(int(os.environ.get("STUB_EXIT", "0")))
    """
)


class ReadmeExampleChecker(unittest.TestCase):
    def run_checker(self, markdown, exit_code=0, output=""):
        with tempfile.TemporaryDirectory(prefix="readme-checker-test-") as temporary:
            root = Path(temporary)
            stub = root / "faber"
            stub.write_text(STUB, encoding="utf-8")
            stub.chmod(0o755)
            readme = root / "README.md"
            readme.write_text(markdown, encoding="utf-8")
            marker = root / "calls.txt"
            environment = dict(
                os.environ,
                STUB_MARKER=str(marker),
                STUB_EXIT=str(exit_code),
                STUB_OUTPUT=output,
            )
            result = subprocess.run(
                [sys.executable, str(CHECKER), "--faber", str(stub), str(readme)],
                capture_output=True,
                text=True,
                check=False,
                env=environment,
            )
            calls = marker.read_text(encoding="utf-8").splitlines() if marker.exists() else []
            return result, calls

    def test_runnable_fab_fences_are_checked(self):
        result, calls = self.run_checker(
            textwrap.dedent(
                """\
                Prose about the language.

                ```sh
                faber run example.fab
                ```

                ```fab
                main {
                    print "one"
                }
                ```

                ```text
                1
                ```

                ```fab
                main {
                    print "two"
                }
                ```
                """
            )
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(calls), 2, calls)
        self.assertTrue(all("check" in call for call in calls), calls)
        self.assertIn("2 block(s), 0 failure(s)", result.stdout)

    def test_compiler_rejection_fails_the_checker(self):
        result, calls = self.run_checker(
            "```fab\nfor from price and count let p and n { }\n```\n",
            exit_code=1,
            output="E0194 lockstep_sources_use_with",
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(len(calls), 1, calls)
        self.assertIn("FAIL", result.stdout)
        self.assertIn("E0194", result.stdout)

    def test_extra_fragment_attribute_fails_before_compiler(self):
        result, calls = self.run_checker("```fab fragment typo\nmain { }\n```\n")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(calls, [])
        self.assertIn("FAIL", result.stdout)
        self.assertIn("fragment takes no attribute", result.stdout)

    def test_exact_fragment_is_skipped_without_compiler(self):
        result, calls = self.run_checker("```fab fragment\nmain { }\n```\n")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(calls, [])
        self.assertIn("SKIP fab fragment", result.stdout)

    def test_fragment_contract_requires_the_exact_token(self):
        contract = MODULE["contract_for"]
        self.assertTrue(contract("fab fragment").skipped)
        self.assertFalse(contract("fab fragment typo").valid)
        self.assertFalse(contract("fab reject=E0194").valid)

    def test_packaged_readme_has_eight_runnable_programs(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        lines = readme.splitlines()
        blocks = MODULE["extract_blocks"](readme)
        self.assertEqual(len(blocks), 8)
        for index, block in enumerate(blocks, 1):
            contract = MODULE["contract_for"](block.info)
            self.assertTrue(contract.ok and not contract.skipped, block.info)
            code_without_strings = re.sub(r'"(?:\\.|[^"\\])*"', '""', block.source)
            self.assertNotIn("·", code_without_strings, f"retired middle dot at line {block.line}")
            self.assertNotRegex(block.source, r"(?m)^\s*print\s+")
            source = block.source
            if source.startswith("+++ toml"):
                source = source.split("+++ faber\n", 1)[1]
            if "+++ faber test" not in source:
                self.assertRegex(source, r'import from "(?:faber|norma):console"')
            self.assert_corpus_source_matches(f"public-{index}", source)

            case = (ROOT / f"corpus/behavior/getting-started-readme/public-{index}/main.fab").read_text(
                encoding="utf-8"
            )
            if "\n+++ text stdout\n" not in case:
                continue
            after_example = "\n".join(lines[block.line :])
            following = after_example.split("```\n", 1)[1].lstrip()
            if following.startswith("```sh\n"):
                following = following.split("\n```\n", 1)[1].lstrip()
            self.assertTrue(following.startswith("```text\n"), f"public-{index} missing text output")
            output = following.removeprefix("```text\n").split("\n```", 1)[0]
            self.assertEqual(case.split("+++ text stdout\n", 1)[1].rstrip("\n"), output)

    def assert_corpus_source_matches(self, name, source):
        path = ROOT / "corpus/behavior/getting-started-readme" / name / "main.fab"
        case = path.read_text(encoding="utf-8").split("+++ faber\n", 1)[1]
        self.assertEqual(case.split("\n+++ text stdout\n", 1)[0].rstrip("\n"), source.rstrip("\n"))

    def test_skill_examples_match_hyginus_cases(self):
        examples = (
            ("skills/faber/SKILL.md", "fn scratch_sum(signed seed)", "skill-pick"),
            ("skills/faber/references/locales.md", "fn echo(string value)", "locale-en"),
            ("skills/faber/references/locales.md", "functio echo(textus value)", "locale-la"),
            ("skills/faber/references/locales.md", "fn greet()", "locale-greet"),
        )
        for path, marker, name in examples:
            blocks = MODULE["extract_blocks"]((ROOT / path).read_text(encoding="utf-8"))
            source = next(block.source for block in blocks if marker in block.source)
            if source.startswith("+++ toml"):
                source = source.split("+++ faber", 1)[1].lstrip("\n")
            self.assert_corpus_source_matches(name, source)

    def test_reference_examples_match_hyginus_cases(self):
        indices = {
            "grammar": (1, 3, 4, 5),
            "idioms": (2, 3, 4, 5, 7, 14),
            "patterns": (3, 4, 6, 8, 9, 13, 14, 15, 19, 20, 22, 24, 25, 31),
            "performance": (1, 2, 4),
        }
        for name, numbers in indices.items():
            path = ROOT / f"skills/faber/references/{name}.md"
            blocks = MODULE["extract_blocks"](path.read_text(encoding="utf-8"))
            for number in numbers:
                source = blocks[number - 1].source
                if source.startswith("+++ toml"):
                    source = source.split("+++ faber", 1)[1].lstrip("\n").split("\n+++ ", 1)[0]
                self.assertNotRegex(source, r"(?m)^\s*(?:print|nota)\s+")
                self.assert_corpus_source_matches(f"{name}-{number}", source)

    def test_root_readme_snapshot_uses_console(self):
        readme = (ROOT / "docs/language-snapshot.md").read_text(encoding="utf-8")
        blocks = MODULE["extract_blocks"](readme)
        snapshot = next(block for block in blocks if "class Point" in block.source)
        self.assertIn('import from "norma:console"', snapshot.source)
        self.assertNotRegex(snapshot.source, r"(?m)^\s*print\s+")
        self.assert_corpus_source_matches("snapshot", snapshot.source)


if __name__ == "__main__":
    unittest.main()
