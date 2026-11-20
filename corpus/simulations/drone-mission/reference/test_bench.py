"""Regression tests for benchmark measurement policy."""
import os
import tempfile
import unittest
from unittest.mock import patch

import bench


class InterpreterTimingPolicy(unittest.TestCase):
    def test_faber_seconds_accepts_explicit_reference_runner(self):
        result = bench.subprocess.CompletedProcess(
            ["faber"], 0, stdout=b"== time\n", stderr=b""
        )
        argv = ["faber", "run", "--device", "interpreter", "package"]
        with patch.object(bench.subprocess, "run", return_value=result) as run:
            row, kernel = bench.faber_seconds("faber", argv, reps=1, warmup=0, cwd=".")
        self.assertEqual(row["n"], 1)
        self.assertIsNone(kernel)
        run.assert_called_once_with(argv, cwd=".", capture_output=True, check=True)

    def test_receipt_runner_records_reference_as_interpreter(self):
        result = bench.subprocess.CompletedProcess(
            ["faber"], 0, stdout=b"sweep,0,0.125\n", stderr=b""
        )
        with tempfile.TemporaryDirectory() as receipt:
            with patch.object(bench.subprocess, "run", return_value=result) as run:
                walls, kernel = bench.faber_sweep_route_receipts(
                    "faber", "reference", None, mode=0, kernel_reps=1, wall_reps=1,
                    cwd="/sim", receipt_dir=receipt)
            self.assertEqual(run.call_count, 3)
            for call in run.call_args_list:
                argv = call.args[0]
                self.assertEqual(argv[argv.index("--device") + 1], "reference")
                self.assertNotIn("--stats-file", argv)
            self.assertEqual(walls["n"], 1)
            self.assertEqual(kernel["n"], 2)
            self.assertTrue(os.path.isfile(os.path.join(receipt, "reference-x-mode0-walls.txt")))
            self.assertTrue(os.path.isfile(os.path.join(receipt, "reference-x-mode0-kernel-samples.txt")))
            self.assertFalse(os.path.exists(os.path.join(receipt, "reference-x-mode0-stats.json")))


if __name__ == "__main__":
    unittest.main()
