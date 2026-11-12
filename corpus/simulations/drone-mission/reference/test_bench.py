"""Regression tests for benchmark measurement policy."""
import unittest
from unittest.mock import patch

import bench


class ReferenceTimingPolicy(unittest.TestCase):
    def test_faber_seconds_rejects_reference_device_before_running(self):
        argv = ["faber", "run", "--device", "reference", "package"]
        with patch.object(bench.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "correctness oracle.*must not be timed"):
                bench.faber_seconds("faber", argv, reps=1, warmup=0, cwd=".")
        run.assert_not_called()

    def test_receipt_runner_rejects_reference_device_before_running(self):
        with patch.object(bench.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "correctness oracle.*must not be timed"):
                bench.faber_sweep_route_receipts(
                    "faber", "reference", None, mode=0, kernel_reps=1, wall_reps=1,
                    cwd=".", receipt_dir=".")
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
