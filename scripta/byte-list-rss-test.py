#!/usr/bin/env python3
"""Compiler-free tests for the byte-list RSS measurement harness."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("byte_list_rss", Path(__file__).with_name("byte-list-rss.py"))
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


class HarnessTest(unittest.TestCase):
    def test_payloads(self):
        expected = (
            ("478508483cbb05defd7dcdac355dadf06282a6f2e14342cccba99e840202f943", 190),
            ("13ee2dc16596c6a212aeb9e4eada09bf907a40408ce9c387e9acc4443e835d3b", 195446378),
            ("213120c2958232c52e76b1554a4dd591d1c7c832b260957f3394cdf025e1d7ed", 2146320935),
        )
        with tempfile.TemporaryDirectory() as directory:
            for size, result in zip(harness.SIZES, expected):
                path = Path(directory) / str(size)
                self.assertEqual(harness.write_payload(path, size), result)
                self.assertEqual(path.stat().st_size, size)

    def test_rss_and_table(self):
        self.assertEqual(harness.rss_bytes(42, "Darwin"), 42)
        self.assertEqual(harness.rss_bytes(42, "Linux"), 43008)
        with self.assertRaises(ValueError):
            harness.rss_bytes(42, "other")
        self.assertEqual(harness.HEADER.split(" | "), ["payload (B)", "route", "file size (B)", "peak RSS (MiB)", "delta vs baseline (MiB)", "delta B/byte", "checksum"])
        self.assertEqual(harness.format_row(1, "ref", 1, harness.MIB, harness.MIB, 190), "1 | ref | 1 | 1.00 | 0.00 | - | 190")
        self.assertEqual(harness.format_row(1025, "owned", 1025, 2 * harness.MIB, harness.MIB, 42), "1025 | owned | 1025 | 2.00 | 1.00 | 1024.00 | 42")

    def test_wait4_and_probe(self):
        import sys
        rss, checksum = harness.measure([sys.executable, "-c", "print(123)"])
        self.assertGreater(rss, 0)
        self.assertEqual(checksum, 123)
        with self.assertRaises(RuntimeError):
            harness.measure([sys.executable, "-c", "raise SystemExit(1)"])
        source = harness.PROBE.read_text()
        for text in ("fs.read_bytes(path)", "class Frame", "Frame ∪ none", "sum_owned(list<b8>", "sum_ref(ref list<b8>", 'route ≡ "ref"', 'route ≡ "owned"', 'route ≡ "frame"'):
            self.assertIn(text, source)


if __name__ == "__main__":
    unittest.main()
