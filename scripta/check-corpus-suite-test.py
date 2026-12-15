#!/usr/bin/env python3
"""Fixture tests for scripta/check-corpus-suite."""

import importlib.machinery
import importlib.util
import unittest
from pathlib import Path
from unittest import mock

SCRIPTA = Path(__file__).resolve().parent


def load_gate():
    loader = importlib.machinery.SourceFileLoader("check_corpus_suite", str(SCRIPTA / "check-corpus-suite"))
    spec = importlib.util.spec_from_loader("check_corpus_suite", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


GATE = load_gate()


class CorpusSuiteGate(unittest.TestCase):
    def test_delegates_to_check_norma_suite(self):
        fake = mock.Mock(returncode=0)
        with mock.patch.object(GATE.subprocess, "run", return_value=fake) as run_mock:
            self.assertEqual(GATE.check_norma_suite(SCRIPTA.parent), 0)
        run_mock.assert_called_once()
        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd[1], "scripta/check-norma-suite")


if __name__ == "__main__":
    unittest.main()
