#!/usr/bin/env python3
"""Regression tests for the global-flood reference comparison script."""
import pathlib
import subprocess
import sys
import tempfile
import unittest


COMPARE = pathlib.Path(__file__).with_name("refcheck_compare.py")


class RefcheckCompareTests(unittest.TestCase):
    def test_rejects_nan_in_later_cell(self):
        for nan_side in ("faber", "reference"):
            with self.subTest(nan_side=nan_side), tempfile.TemporaryDirectory() as tmp:
                tmp_path = pathlib.Path(tmp)
                faber_values = ["1.0", "nan"]
                reference_values = ["1.0", "2.0"]
                if nan_side == "reference":
                    faber_values, reference_values = reference_values, faber_values

                faber = tmp_path / "faber.csv"
                faber.write_text(
                    f"h,0,0,{faber_values[0]}\nh,0,1,{faber_values[1]}\n",
                    encoding="utf-8",
                )
                reference = tmp_path / "reference.csv"
                reference.write_text(
                    f"0,0,{reference_values[0]}\n0,1,{reference_values[1]}\n",
                    encoding="utf-8",
                )

                result = subprocess.run(
                    [sys.executable, str(COMPARE), str(faber), str(reference)],
                    capture_output=True,
                    text=True,
                    check=False,
                )

                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("FAIL", result.stdout)
                self.assertIn("non-finite", result.stdout)


if __name__ == "__main__":
    unittest.main()
