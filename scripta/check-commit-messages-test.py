#!/usr/bin/env python3
"""Regression tests for commit-message input from the GitHub API and local checks."""
import json
import re
from pathlib import Path
import subprocess
import sys
import unittest


CHECKER = Path(__file__).with_name("check-commit-messages")


class JsonInputTest(unittest.TestCase):
    def check_messages(self, data):
        return subprocess.run(
            [sys.executable, str(CHECKER), "--json"],
            input=data, capture_output=True, text=True, check=False,
        )

    def test_pretty_printed_sequence_checks_every_non_merge_commit(self):
        records = [
            {"sha": "first", "message": "Valid subject\n\nBody", "parents": 1},
            {"sha": "merge", "message": "Agent change without a commit message", "parents": 2},
            {"sha": "last", "message": "Agent change without a commit message", "parents": 1},
        ]
        result = self.check_messages("\n".join(json.dumps(row, indent=2) for row in records))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("last", result.stdout)
        self.assertNotIn("merge", result.stdout)
        self.assertIn("1 commit(s)", result.stdout)

    def test_compact_and_pretty_objects_accept_multiline_messages_and_skip_merges(self):
        records = [
            {"sha": "first", "message": "Valid subject\n\nBody", "parents": 1},
            {"sha": "merge", "message": "", "parents": 2},
        ]
        for indent in (None, 2):
            with self.subTest(indent=indent):
                data = "\n".join(json.dumps(row, indent=indent) for row in records) + "\n"
                result = self.check_messages(data)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), "commit messages: ok")

    def test_truncated_object_fails(self):
        result = self.check_messages('{\n  "sha": "incomplete"')
        self.assertNotEqual(result.returncode, 0)


class CommitMessagesWorkflowTest(unittest.TestCase):
    def test_api_responses_are_checked(self):
        workflow = Path('.github/workflows/studio-ci.yml').read_text()
        expression = re.search(r'--jq "(\$jq_list \| .*?)"', workflow).group(1)
        commit = lambda message, parents: {
            'sha': 'abc123', 'commit': {'message': message}, 'parents': [{}] * parents,
        }
        for selector, response in [
            ('.[]', [commit('A subject\n\nA body', 1), commit('Agent change without a commit message', 2)]),
            ('.commits[]', {'commits': [commit('A subject\n\nA body', 1), commit('Agent change without a commit message', 2)]}),
        ]:
            with self.subTest(selector=selector):
                projection = subprocess.run(
                    ['jq', expression.replace('$jq_list', selector)],
                    input=json.dumps(response), text=True, capture_output=True, check=True,
                ).stdout
                result = subprocess.run(
                    ['python3', 'scripta/check-commit-messages', '--json'],
                    input=projection, text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                bad = projection.replace('A subject', 'Agent change without a commit message')
                result = subprocess.run(
                    ['python3', 'scripta/check-commit-messages', '--json'],
                    input=bad, text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)


class CommitMessagesStreamTest(unittest.TestCase):
    def check_stream(self, records):
        # gh api --jq prints individual objects in pretty-printed form.
        stream = "\n".join(json.dumps(record, indent=2) for record in records)
        compact = subprocess.run(["jq", "-c", "."], input=stream, text=True,
                                 capture_output=True, check=True)
        return subprocess.run(["python3", str(CHECKER), "--json"], input=compact.stdout,
                              text=True, capture_output=True)

    def test_multiline_objects_and_merge_are_accepted(self):
        result = self.check_stream([
            {"sha": "a" * 40, "message": "polish: simplify walks\n\nDetail", "parents": 1},
            {"sha": "b" * 40, "message": "Agent change without a commit message", "parents": 2},
        ])
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("commit messages: ok", result.stdout)

    def test_non_merge_fallback_is_rejected(self):
        result = self.check_stream([
            {"sha": "c" * 40, "message": "Agent change without a commit message", "parents": 1},
        ])
        self.assertEqual(result.returncode, 1, result.stderr + result.stdout)
        self.assertIn("runner's fallback subject", result.stdout)

if __name__ == "__main__":
    unittest.main()
