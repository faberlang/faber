import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("owner_issues", Path(__file__).with_name("emitter-issues.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class OwnerReports(unittest.TestCase):
    def test_group_by_owner_and_ignore_experiments_and_successes(self):
        row = dict(tier="preview", status="fail", owner="faberlang/faber-emit")
        grouped = mod.failures(dict(emitters={
            "a": row, "b": row, "c": dict(row, status="pass"), "d": dict(row, tier="experimental"),
            "e": dict(row, owner="other/repo"), "f": dict(row, owner="faberlang/faber", tier="stable"),
            "g": dict(row, owner="faberlang/faber-emit-rust", tier="stable"),
        }))
        self.assertEqual(len(grouped), 2)
        self.assertEqual(set(grouped[("faberlang/faber-emit", "preview")]), {"a", "b"})

    def test_repeat_is_idempotent_and_changed_failure_updates_issue(self):
        cases = {"compat/rust/linux": dict(reason="schema mismatch", tag="v1")}
        args = ("faberlang/faber-emit-rust", "stable", cases, dict(issue=22, sha="a"*40, run_url="link"))
        with patch.object(mod, "api", side_effect=[[[]], {"html_url": "url"}]) as api:
            mod.report(*args)
            payload = api.call_args.args[1]
            self.assertIn("faberlang/faber#22", payload["body"])
        issue = dict(number=5, user={"type": "Bot"}, body=payload["body"], html_url="url")
        with patch.object(mod, "api", side_effect=[[[issue]], [[]]]) as api:
            mod.report(*args)
            self.assertEqual(api.call_count, 2)
        cases["compat/rust/linux"]["reason"] = "new error"
        with patch.object(mod, "api", side_effect=[[[issue]], [[]], {}]) as api:
            mod.report(*args)
            self.assertTrue(api.call_args.args[0].endswith("/5/comments"))


if __name__ == "__main__":
    unittest.main()
