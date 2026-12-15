#!/usr/bin/env python3
"""Regression tests for the handoff-cache key gate."""

import importlib.machinery
import importlib.util
import tempfile
import unittest
from pathlib import Path

CHECK = Path(__file__).resolve().parent / "check-handoff-cache-keys"
LOADER = importlib.machinery.SourceFileLoader("handoff_cache_keys", str(CHECK))
SPEC = importlib.util.spec_from_loader(LOADER.name, LOADER)
KEYS = importlib.util.module_from_spec(SPEC)
LOADER.exec_module(KEYS)

WORKFLOWS = Path(".github/workflows")
PAIR = """
      - name: Take the previous night's results
        uses: actions/cache/restore@v4
        with:
          path: ${{ runner.temp }}/tests-handoff
          key: nightly-tests-${{ github.run_id }}-${{ github.run_attempt }}
          restore-keys: nightly-tests-
      - name: Leave this night's results for the next night
        if: always()
        uses: actions/cache/save@v4
        with:
          path: ${{ runner.temp }}/tests-handoff
          key: nightly-tests-${{ github.run_id }}-${{ github.run_attempt }}
"""


PAIR_INLINE = """
      - uses: actions/cache/restore@v4
        with:
          path: ${{ runner.temp }}/tests-handoff
          key: nightly-tests-${{ github.run_id }}-${{ github.run_attempt }}
          restore-keys: nightly-tests-
      - uses: actions/cache/save@v4
        with:
          path: ${{ runner.temp }}/tests-handoff
          key: nightly-tests-${{ github.run_id }}-${{ github.run_attempt }}
"""


def problems(text: str) -> list[str]:
    return KEYS.workflow_problems(Path("workflow.yml"), text)


class HandoffCacheKeys(unittest.TestCase):
    def test_committed_workflows_pass(self):
        self.assertEqual(KEYS.run_gate(WORKFLOWS), [])

    def test_attempt_keyed_pair_passes(self):
        self.assertEqual(problems(PAIR), [])

    def test_save_key_without_attempt_is_reported(self):
        broken = PAIR.replace(
            "key: nightly-tests-${{ github.run_id }}-${{ github.run_attempt }}\n",
            "key: nightly-tests-${{ github.run_id }}\n",
        )
        self.assertTrue(any("must carry" in problem and "run_attempt" in problem for problem in problems(broken)))

    def test_restore_key_without_attempt_is_reported(self):
        broken = PAIR.replace(
            "key: nightly-tests-${{ github.run_id }}-${{ github.run_attempt }}\n          restore-keys",
            "key: nightly-tests-${{ github.run_id }}\n          restore-keys",
        )
        self.assertTrue(any("must carry" in problem and "run_attempt" in problem for problem in problems(broken)))

    def test_attempt_outside_the_key_tail_is_reported(self):
        broken = PAIR.replace(
            "nightly-tests-${{ github.run_id }}-${{ github.run_attempt }}",
            "nightly-tests-${{ github.run_attempt }}-${{ github.run_id }}",
        )
        self.assertTrue(any("must end with" in problem for problem in problems(broken)))

    def test_changed_restore_prefix_breaks_the_next_run(self):
        broken = PAIR.replace("restore-keys: nightly-tests-", "restore-keys: nightly-")
        self.assertTrue(any("not a restore-keys entry" in problem for problem in problems(broken)))

    def test_restore_without_restore_keys_is_reported(self):
        broken = PAIR.replace("          restore-keys: nightly-tests-\n", "")
        self.assertTrue(any("keeps no restore-keys prefix" in problem for problem in problems(broken)))

    def test_save_without_matching_restore_is_reported(self):
        broken = PAIR.split("      - name: Take the previous")[1]
        broken = "      - name: Take the previous" + broken.split("      - name: Leave")[0]
        broken = broken.replace("actions/cache/restore@v4", "actions/cache/save@v4")
        self.assertTrue(any("has no restore step" in problem for problem in problems(broken)))

    def test_inline_list_item_pair_passes(self):
        self.assertEqual(problems(PAIR_INLINE), [])

    def test_inline_list_item_without_attempt_is_reported(self):
        broken = PAIR_INLINE.replace(
            "nightly-tests-${{ github.run_id }}-${{ github.run_attempt }}",
            "nightly-tests-${{ github.run_id }}",
        )
        self.assertTrue(any("must carry" in problem and "run_attempt" in problem for problem in problems(broken)))

    def test_empty_workflow_directory_fails_closed(self):
        with tempfile.TemporaryDirectory() as empty:
            self.assertTrue(KEYS.run_gate(Path(empty)))


if __name__ == "__main__":
    unittest.main()
