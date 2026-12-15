#!/usr/bin/env python3
"""Tests for scripta/perf-ab (argument and spec parsing, the receipt reader,
the median walk and its cause/gain rules, phase parsing, phase probe
outcomes, and the self-test)."""

from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parent / "perf-ab"


def load():
    loader = importlib.machinery.SourceFileLoader("perf_ab", str(SCRIPT))
    spec = importlib.util.spec_from_loader("perf_ab", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


tool = load()


def write_receipt(directory: Path, name: str, doc: dict) -> Path:
    path = directory / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def schema_two(cases: dict) -> dict:
    """A schema-2 perf receipt: {case: {column: {status, samples_ms}}}."""
    return {"schema": 2, "results": cases}


def samples_by_rev(rev_docs: dict) -> dict:
    return {rev: tool.load_receipt_samples(path) for rev, path in rev_docs.items()}


class SuiteTests(unittest.TestCase):
    def test_corpus_and_scenario_routing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = root / "suite"
            suite.mkdir()
            with self.assertRaisesRegex(tool.PerfABError, "corpus.toml"):
                tool.resolve_suite("suite", root)
            (suite / "corpus.toml").write_text("")
            nested = suite / "nested"
            nested.mkdir()
            manifest = nested / "case.toml"
            manifest.write_text('[other]\nperf = true\n')
            tool.resolve_suite("suite", root)
            for text in ('[perf]\n', 'perf = false\n'):
                manifest.write_text(text)
                with self.assertRaises(tool.PerfABError) as error:
                    tool.resolve_suite("suite", root)
                self.assertIn(str(manifest), str(error.exception))
                self.assertIn("--case", str(error.exception))
            manifest.write_text('[perf\n')
            with self.assertRaisesRegex(tool.PerfABError, "cannot inspect"):
                tool.resolve_suite("suite", root)

    def test_skipped_directories_and_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "corpus.toml").write_text("")
            for name in (".hidden", ".git", "target"):
                path = root / name
                path.mkdir()
                (path / "case.toml").write_text('[perf]\n')
            tool.resolve_suite(str(root), root)
            (root / "link").symlink_to(root / "target", target_is_directory=True)
            with self.assertRaisesRegex(tool.PerfABError, "symlink"):
                tool.resolve_suite(str(root), root)


class ParseTests(unittest.TestCase):
    def test_cases_are_required_without_self_test(self):
        with self.assertRaises(SystemExit):
            tool.parse_args(["--faber", "a=b", "--faber", "c=d"])

    def test_self_test_takes_no_faber_or_cases(self):
        self.assertTrue(tool.parse_args(["--self-test"]).self_test)
        with self.assertRaises(SystemExit):
            tool.parse_args(["--self-test", "--faber", "a=b"])
        with self.assertRaises(SystemExit):
            tool.parse_args(["--self-test", "--cases", "alpha"])

    def test_defaults_match_the_documented_surface(self):
        args = tool.parse_args(["--cases", "alpha"])
        self.assertEqual((args.suite, args.threads, args.max_load, args.out),
                         (tool.DEFAULT_SUITE, "1,8", 4.0, "target/perf-ab"))

    def test_faber_specs_split_in_walk_order(self):
        with tempfile.TemporaryDirectory() as directory:
            one = Path(directory) / "one"
            two = Path(directory) / "two"
            one.write_text("", encoding="utf-8")
            two.write_text("", encoding="utf-8")
            revs = tool.parse_faber_specs([f"a={one}", f"b={two}"])
        self.assertEqual([rev for rev, _ in revs], ["a", "b"])

    def test_faber_specs_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "faber"
            binary.write_text("")
            for bad in (["only-one"], [f"a={binary}"]):
                with self.assertRaises(tool.PerfABError):
                    tool.parse_faber_specs(bad)
            for bad in ("novalue", "nopath=", "=nopath", "bad|label=x"):
                with self.assertRaises(tool.PerfABError):
                    tool.parse_faber_specs([bad, f"other={binary}"])
            with self.assertRaises(tool.PerfABError):
                tool.parse_faber_specs([f"a={binary}", f"a={binary}"])

    def test_faber_specs_resolve_relative_paths_against_the_caller(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "faber"
            binary.write_text("", encoding="utf-8")
            previous = os.getcwd()
            os.chdir(directory)
            try:
                revs = tool.parse_faber_specs(["a=faber", "b=./faber"])
            finally:
                os.chdir(previous)
        self.assertEqual([path for _, path in revs], [binary.resolve()] * 2)

    def test_cases_and_threads_parse(self):
        self.assertEqual(tool.parse_cases("alpha, beta"), ["alpha", "beta"])
        with self.assertRaises(tool.PerfABError):
            tool.parse_cases(" , ")
        self.assertEqual(tool.parse_threads("1,8"), [1, 8])
        for bad in ("", "a", "0"):
            with self.assertRaises(tool.PerfABError):
                tool.parse_threads(bad)


class ResolveCasesTests(unittest.TestCase):
    def suite(self, directory: Path, files: list[str]) -> Path:
        suite = Path(directory) / "suite"
        for name in files:
            entry = suite / name
            entry.parent.mkdir(parents=True, exist_ok=True)
            entry.write_text("", encoding="utf-8")
        return suite

    def resolve(self, suite: Path, raw: list[str]):
        return tool.resolve_cases(raw, str(suite), suite.parent)

    def test_a_bare_directory_name_maps_to_its_main_fab_id(self):
        with tempfile.TemporaryDirectory() as directory:
            suite = self.suite(Path(directory), ["alpha/main.fab"])
            resolved = self.resolve(suite, ["alpha"])
        self.assertEqual(
            resolved,
            [("alpha/main.fab", Path(str(suite)) / "alpha" / "main.fab")],
        )

    def test_a_full_corpus_id_is_used_as_given(self):
        with tempfile.TemporaryDirectory() as directory:
            suite = self.suite(Path(directory), ["integer-collatz/main.fab"])
            resolved = self.resolve(suite, ["integer-collatz/main.fab"])
        self.assertEqual(
            resolved,
            [("integer-collatz/main.fab", Path(str(suite)) / "integer-collatz" / "main.fab")],
        )

    def test_a_missing_entry_fails_closed_naming_the_case(self):
        with tempfile.TemporaryDirectory() as directory:
            suite = self.suite(Path(directory), ["alpha/main.fab"])
            with self.assertRaises(tool.PerfABError) as raised:
                self.resolve(suite, ["alpha", "nope"])
        self.assertIn("case nope:", str(raised.exception))
        self.assertIn("integer-collatz/main.fab", str(raised.exception))

    def test_two_spellings_of_one_case_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            suite = self.suite(Path(directory), ["alpha/main.fab"])
            with self.assertRaises(tool.PerfABError) as raised:
                self.resolve(suite, ["alpha", "alpha/main.fab"])
        self.assertIn("duplicate case alpha/main.fab", str(raised.exception))

    def test_the_stats_name_flattens_the_case_id(self):
        self.assertEqual(
            tool.stats_filename("base", "integer-collatz/main.fab"),
            "base-integer-collatz_main.fab.json",
        )
        self.assertEqual(tool.stats_filename("r", "alpha"), "r-alpha.json")


class ResolveOutTests(unittest.TestCase):
    def test_a_relative_out_anchors_at_the_radix_root(self):
        root = Path("/somewhere/radix")
        self.assertEqual(tool.resolve_out("target/perf-ab", root), root / "target/perf-ab")

    def test_an_absolute_out_is_used_as_given(self):
        root = Path("/somewhere/radix")
        self.assertEqual(tool.resolve_out("/tmp/ab", root), Path("/tmp/ab"))


class AnyCwdTests(unittest.TestCase):
    def test_the_walk_runs_from_a_directory_other_than_the_root(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            fake = scratch / "fake-faber"
            fake.write_text(tool.FAKE_FABER)
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            suite = scratch / "suite"
            entry = suite / "alpha" / "main.fab"
            entry.parent.mkdir(parents=True, exist_ok=True)
            entry.write_text("", encoding="utf-8")
            (suite / "corpus.toml").write_text("")
            out = scratch / "receipts"
            nested = scratch / "nested"
            nested.mkdir()
            previous = os.getcwd()
            os.chdir(nested)
            try:
                code, stdout, stderr = tool.run_main(
                    [
                        "--faber", "base=../fake-faber",
                        "--faber", "shift=../fake-faber",
                        "--cases", "alpha",
                        "--suite", str(suite),
                        "--out", os.path.relpath(out, Path(SCRIPT).resolve().parent.parent),
                    ]
                )
            finally:
                os.chdir(previous)
            self.assertEqual(code, tool.EXIT_CAUSE, stderr)
            self.assertTrue((out / "base.json").is_file())
            self.assertTrue((out / "phases" / "base-alpha_main.fab.json").is_file())


class MathTests(unittest.TestCase):
    def test_median_matches_perf_semantics(self):
        self.assertEqual(tool.median([3.0, 1.0, 2.0]), 2.0)
        self.assertEqual(tool.median([4.0, 1.0, 2.0, 3.0]), 2.5)

    def test_percentile_interpolates_linearly(self):
        self.assertEqual(tool.percentile([1.0, 2.0, 3.0, 4.0], 0.25), 1.75)
        self.assertEqual(tool.percentile([1.0, 2.0, 3.0, 4.0], 0.0), 1.0)
        self.assertEqual(tool.percentile([1.0, 2.0, 3.0, 4.0], 1.0), 4.0)

    def test_dispersion_is_the_interquartile_band_over_the_median(self):
        # p25 = 1.75, p75 = 3.25, median = 2.5 -> 60 %.
        self.assertAlmostEqual(tool.dispersion_pct([1.0, 2.0, 3.0, 4.0]), 60.0)
        self.assertEqual(tool.dispersion_pct([5.0] * 5), 0.0)
        with self.assertRaises(ValueError):
            tool.dispersion_pct([0.0, 0.0])


class ReceiptTests(unittest.TestCase):
    def test_reads_schema_two_samples_and_skips_unsettled_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_receipt(
                Path(directory),
                "r.json",
                schema_two(
                    {
                        "alpha": {
                            "clif-jit": {"status": "pass", "samples_ms": [50.0, 50.1, 50.2]},
                            "clif-jit@8": {"status": "refused"},
                            "clif-jit@1": {"status": "error", "reason": "x"},
                        }
                    }
                ),
            )
            rows = tool.load_receipt_samples(path)
        self.assertEqual(rows, {("alpha", "clif-jit"): [50.0, 50.1, 50.2]})

    def test_reads_the_older_results_array_with_rep_ms(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_receipt(
                Path(directory),
                "r.json",
                {"results": [{"case": "alpha", "target": "clif-jit", "rep_ms": [5.0, 6.0]}]},
            )
            rows = tool.load_receipt_samples(path)
        self.assertEqual(rows, {("alpha", "clif-jit"): [5.0, 6.0]})

    def test_an_unreadable_receipt_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "r.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(tool.PerfABError):
                tool.load_receipt_samples(path)


class WalkTests(unittest.TestCase):
    def multi_docs(self, directory: Path, per_rev: dict) -> dict:
        docs = {}
        for rev, cases in per_rev.items():
            docs[rev] = write_receipt(directory, f"{rev}.json", schema_two(cases))
        return docs

    def rev_docs(self, directory: Path, per_rev: dict) -> dict:
        return self.multi_docs(
            directory, {rev: {"alpha": cells} for rev, cells in per_rev.items()}
        )

    def walk(self, per_rev: dict):
        return self.walk_multi(
            {rev: {"alpha": cells} for rev, cells in per_rev.items()}, ["alpha"]
        )

    def walk_multi(self, per_rev: dict, cases: list):
        with tempfile.TemporaryDirectory() as directory:
            docs = self.multi_docs(Path(directory), per_rev)
            return tool.walk_steps(list(per_rev), samples_by_rev(docs), cases)

    def cell(self, samples):
        return {"status": "pass", "samples_ms": samples}

    def test_a_step_beyond_max_dispersion_and_five_percent_is_a_cause(self):
        walk = self.walk(
            {
                "base": {"clif-jit": self.cell([50.0] * 5)},
                "slow": {"clif-jit": self.cell([60.0] * 5)},
            }
        )
        self.assertEqual(len(walk.causes), 1)
        step = walk.causes[0]
        self.assertEqual((step.prev_rev, step.rev, step.kind), ("base", "slow", "cause"))
        self.assertAlmostEqual(step.step_pct, 20.0)
        self.assertIn(
            "cause: alpha/clif-jit base->slow 50.0->60.0 ms (+20.0%, threshold 5.0%)",
            tool.format_step(step),
        )

    def test_a_step_within_five_percent_names_nothing(self):
        walk = self.walk(
            {
                "base": {"clif-jit": self.cell([50.0] * 5)},
                "next": {"clif-jit": self.cell([52.0] * 5)},
            }
        )
        self.assertEqual((walk.causes, walk.gains), ([], []))

    def test_dispersion_raises_the_threshold_and_hides_noise(self):
        walk = self.walk(
            {
                # p25 = 48, p75 = 52, median 50: an 8 % noise band.
                "base": {"clif-jit": self.cell([40.0, 48.0, 50.0, 52.0, 60.0])},
                "next": {"clif-jit": self.cell([41.6, 49.9, 52.0, 54.1, 62.4])},
            }
        )
        # +4 % is below the 8 % dispersion band, so it is within noise.
        self.assertEqual((walk.causes, walk.gains), ([], []))

    def test_a_faster_step_is_a_gain_not_a_cause(self):
        walk = self.walk(
            {
                "base": {"clif-jit": self.cell([50.0] * 5)},
                "fast": {"clif-jit": self.cell([40.0] * 5)},
            }
        )
        self.assertEqual(walk.causes, [])
        self.assertEqual(len(walk.gains), 1)
        self.assertIn("gain: alpha/clif-jit base->fast 50.0->40.0 ms (-20.0%", tool.format_step(walk.gains[0]))

    def test_a_missing_row_fails_closed_naming_the_rev(self):
        with self.assertRaises(tool.PerfABError) as raised:
            self.walk(
                {
                    "base": {"clif-jit": self.cell([50.0] * 5)},
                    "hole": {},
                }
            )
        self.assertIn("rev hole: receipt has no timed row for alpha/clif-jit", str(raised.exception))

    def test_fewer_than_three_samples_fail_closed(self):
        with self.assertRaises(tool.PerfABError) as raised:
            self.walk(
                {
                    "base": {"clif-jit": self.cell([50.0] * 5)},
                    "thin": {"clif-jit": self.cell([50.0, 50.0])},
                }
            )
        self.assertIn("needs at least 3", str(raised.exception))

    def test_no_requested_case_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            docs = self.rev_docs(Path(directory), {"base": {"clif-jit": self.cell([50.0] * 5)}})
            with self.assertRaises(tool.PerfABError) as raised:
                tool.walk_steps(["base"], samples_by_rev(docs), ["other"])
        self.assertIn("rev base: no timed row for the requested case other", str(raised.exception))

    def test_all_requested_cases_missing_in_first_rev_names_first_case(self):
        with self.assertRaises(tool.PerfABError) as raised:
            self.walk_multi(
                {
                    "base": {},
                    "slow": {
                        "alpha": {"clif-jit": self.cell([60.0] * 5)},
                        "beta": {"clif-jit": self.cell([70.0] * 5)},
                    },
                },
                ["alpha", "beta"],
            )
        self.assertIn("rev base: no timed row for the requested case alpha", str(raised.exception))

    def test_a_case_missing_in_the_first_rev_fails_closed_naming_it(self):
        with self.assertRaises(tool.PerfABError) as raised:
            self.walk_multi(
                {
                    "base": {"alpha": {"clif-jit": self.cell([50.0] * 5)}},
                    "slow": {
                        "alpha": {"clif-jit": self.cell([60.0] * 5)},
                        "beta": {"clif-jit": self.cell([70.0] * 5)},
                    },
                },
                ["alpha", "beta"],
            )
        self.assertIn("rev base: no timed row for the requested case beta", str(raised.exception))

    def test_a_non_passing_first_rev_cell_fails_closed_like_an_absent_case(self):
        with self.assertRaises(tool.PerfABError) as raised:
            self.walk_multi(
                {
                    "base": {
                        "alpha": {"clif-jit": self.cell([50.0] * 5)},
                        "beta": {"clif-jit": {"status": "error", "reason": "boom"}},
                    },
                    "slow": {
                        "alpha": {"clif-jit": self.cell([60.0] * 5)},
                        "beta": {"clif-jit": self.cell([70.0] * 5)},
                    },
                },
                ["alpha", "beta"],
            )
        self.assertIn("rev base: no timed row for the requested case beta", str(raised.exception))

    def test_a_column_missing_in_the_first_rev_fails_closed_like_a_later_gap(self):
        with self.assertRaises(tool.PerfABError) as raised:
            self.walk_multi(
                {
                    "base": {"alpha": {"clif-jit": self.cell([50.0] * 5)}},
                    "slow": {
                        "alpha": {
                            "clif-jit": self.cell([60.0] * 5),
                            "clif-jit@8": self.cell([80.0] * 5),
                        }
                    },
                },
                ["alpha"],
            )
        self.assertIn(
            "rev base: receipt has no timed row for alpha/clif-jit@8", str(raised.exception)
        )


class PhaseTests(unittest.TestCase):
    def cold(self, **over):
        cold = {
            "package_analysis_ns": 1_500_000,
            "mir_lowering_ns": 2_500_000,
            "host_compile_ns": 3_000_000,
            "execution_ns": 50_000_000,
        }
        cold.update(over)
        return cold

    def values(self, doc) -> list:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            return tool.phase_values(path)

    def test_the_four_cold_start_fields_print_in_ms(self):
        self.assertEqual(
            self.values({"cold_start": self.cold()}),
            ["1.500000ms", "2.500000ms", "3.000000ms", "50.000000ms"],
        )

    def test_a_missing_field_or_cold_start_is_a_dash(self):
        cold = self.cold()
        del cold["host_compile_ns"]
        self.assertEqual(
            self.values({"cold_start": cold}),
            ["1.500000ms", "2.500000ms", "-", "50.000000ms"],
        )
        self.assertEqual(self.values({"kind": "faber-run-stats"}), ["-", "-", "-", "-"])

    def test_total_requires_all_four_phases(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.json"
            path.write_text(json.dumps({"cold_start": self.cold()}), encoding="utf-8")
            self.assertEqual(tool.phase_total(path), "57.000000ms")
            cold = self.cold()
            del cold["execution_ns"]
            path.write_text(json.dumps({"cold_start": cold}), encoding="utf-8")
            self.assertEqual(tool.phase_total(path), "-")
            cold["execution_ns"] = True
            path.write_text(json.dumps({"cold_start": cold}), encoding="utf-8")
            self.assertEqual(tool.phase_total(path), "-")

    def test_an_absent_or_unparseable_file_is_all_dashes(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(tool.phase_values(Path(directory) / "nope.json"), ["-", "-", "-", "-"])
            bad = Path(directory) / "bad.json"
            bad.write_text("{", encoding="utf-8")
            self.assertEqual(tool.phase_values(bad), ["-", "-", "-", "-"])


class PhaseProbeTests(unittest.TestCase):
    """run_phases probe outcomes: an unsupported `--stats-file` keeps the
    dashes; failed, timed-out and unstartable probes abort with exit 2."""

    # One fake per probe outcome, selected by the rev name inside the stats
    # filename. Successful phases and the missing-receipt warning stay with
    # the planted self-test fixtures.
    PROBE_FABER = '''#!/usr/bin/env python3
import json
import sys
from pathlib import Path

argv = sys.argv[1:]
if "--stats-file" not in argv:
    print("old output")
    sys.exit(0)
stats = Path(argv[argv.index("--stats-file") + 1])
mode = next(name for name in ("clap", "mention", "misleading", "oldword", "boom", "quiet") if name in stats.name)
if mode == "clap":
    print("error: unexpected argument '--stats-file' found", file=sys.stderr)
    print("", file=sys.stderr)
    print("Usage: faber run [OPTIONS] <ENTRY>", file=sys.stderr)
    print("", file=sys.stderr)
    print("For more information, try '--help'.", file=sys.stderr)
    sys.exit(2)
if mode == "mention":
    print(f"warning: --stats-file was requested but {stats.name} is unwritable", file=sys.stderr)
    sys.exit(3)
if mode == "misleading":
    print("internal error: unexpected argument '--stats-file' while compiling", file=sys.stderr)
    sys.exit(2)
if mode == "oldword":
    print("error: unrecognized argument '--stats-file'", file=sys.stderr)
    sys.exit(2)
if mode == "boom":
    print("internal error: the probe exploded", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
'''

    def probe(self, rev: str):
        """One rev x case probe run; returns (stdout, stderr) or raises."""
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            binary = scratch / "probe-faber"
            binary.write_text(self.PROBE_FABER, encoding="utf-8")
            binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
            entry = scratch / "suite" / "alpha" / "main.fab"
            entry.parent.mkdir(parents=True)
            entry.write_text("", encoding="utf-8")
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                tool.run_phases([(rev, binary)], [("alpha/main.fab", entry)], scratch, scratch / "out")
            return stdout.getvalue(), stderr.getvalue()

    def write_faber(self, scratch: Path, body: str, executable: bool = True) -> Path:
        binary = scratch / "probe-faber"
        binary.write_text(body, encoding="utf-8")
        if executable:
            binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
        return binary

    def scratch_entry(self, scratch: Path) -> Path:
        entry = scratch / "suite" / "alpha" / "main.fab"
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text("", encoding="utf-8")
        return entry

    def test_checksum_mismatch_aborts_by_case_and_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            binary = self.write_faber(scratch, '''#!/usr/bin/env python3
import sys
print("different" if "second-" in sys.argv[-1] else "baseline")
''')
            entry = self.scratch_entry(scratch)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(tool.PerfABError, "rev second case alpha/main.fab: stdout checksum differs"):
                    tool.run_phases([(name, binary) for name in ("first", "second")],
                                    [("alpha/main.fab", entry)], scratch, scratch / "out")

    def test_old_binary_checksum_probe_failure_aborts(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            binary = self.write_faber(scratch, '''#!/usr/bin/env python3
import sys
if "--stats-file" in sys.argv:
    print("error: unexpected argument '--stats-file' found", file=sys.stderr)
    sys.exit(2)
print("old run failed", file=sys.stderr)
sys.exit(1)
''')
            entry = self.scratch_entry(scratch)
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(tool.PerfABError, "checksum probe exited 1: old run failed"):
                    tool.run_phases([("old", binary)], [("alpha/main.fab", entry)], scratch, scratch / "out")

    def test_an_unsupported_flag_probe_prints_dashes_without_aborting(self):
        out, err = self.probe("clap")
        self.assertIn("phases: alpha/main.fab clap analysis - lowering - host-compile - execution -", out)
        self.assertIn("checksum: alpha/main.fab clap sha256 ", out)
        self.assertEqual(err, "")

    def test_a_failed_probe_raises_naming_rev_case_exit_and_stderr(self):
        with self.assertRaises(tool.PerfABError) as raised:
            self.probe("boom")
        message = str(raised.exception)
        self.assertIn("rev boom case alpha/main.fab", message)
        self.assertIn("`faber run` exited 1", message)
        self.assertIn("the probe exploded", message)

    def test_misleading_diagnostic_aborts_probe(self):
        with self.assertRaises(tool.PerfABError) as raised:
            self.probe("misleading")
        self.assertIn("rev misleading case alpha/main.fab", str(raised.exception))
        self.assertIn("unexpected argument '--stats-file' while compiling", str(raised.exception))

    def test_a_failed_probe_prints_no_misleading_phase_row(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            binary = self.write_faber(scratch, self.PROBE_FABER)
            entry = self.scratch_entry(scratch)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                with self.assertRaises(tool.PerfABError):
                    tool.run_phases([("boom", binary)], [("alpha/main.fab", entry)], scratch, scratch / "out")
        self.assertEqual(stdout.getvalue(), "")

    def test_a_failed_phase_probe_exits_two_with_a_contextual_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            binary = self.write_faber(scratch, tool.FAKE_FABER)
            entry = self.scratch_entry(scratch)
            (scratch / "suite" / "corpus.toml").write_text("")
            real_run = subprocess.run

            def fake_run(command, *args, **kwargs):
                if command[1:2] == ["run"]:
                    return subprocess.CompletedProcess(
                        command, 1, b"", b"internal error: the probe exploded\n"
                    )
                return real_run(command, *args, **kwargs)

            with mock.patch.object(tool.subprocess, "run", side_effect=fake_run):
                code, out, err = tool.run_main(
                    [
                        "--faber", f"base={binary}",
                        "--faber", f"other={binary}",
                        "--cases", "alpha",
                        "--suite", str(scratch / "suite"),
                        "--out", str(scratch / "out"),
                    ]
                )
        self.assertEqual(code, tool.EXIT_COULD_NOT_START)
        self.assertIn(
            "rev base case alpha/main.fab: `faber run` exited 1: internal error: the probe exploded",
            err,
        )
        self.assertNotIn("phases:", out)

    def test_a_flag_mention_without_the_unknown_argument_diagnostic_fails_closed(self):
        with self.assertRaises(tool.PerfABError) as raised:
            self.probe("mention")
        message = str(raised.exception)
        self.assertIn("rev mention case alpha/main.fab", message)
        self.assertIn("exited 3", message)
        self.assertIn("--stats-file", message)

    def test_an_unknown_rejection_wording_fails_closed(self):
        with self.assertRaises(tool.PerfABError) as raised:
            self.probe("oldword")
        message = str(raised.exception)
        self.assertIn("rev oldword case alpha/main.fab", message)
        self.assertIn("exited 2", message)
        self.assertIn("unrecognized argument", message)

    def test_a_timed_out_probe_raises_naming_rev_case_and_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            binary = self.write_faber(scratch, "#!/usr/bin/env python3\nimport time\ntime.sleep(60)\n")
            entry = self.scratch_entry(scratch)
            expired = subprocess.TimeoutExpired(cmd=str(binary), timeout=tool.RUN_TIMEOUT_S)
            with mock.patch.object(tool.subprocess, "run", side_effect=expired):
                with self.assertRaises(tool.PerfABError) as raised:
                    tool.run_phases([("slow", binary)], [("alpha/main.fab", entry)], scratch, scratch / "out")
        message = str(raised.exception)
        self.assertIn("rev slow case alpha/main.fab", message)
        self.assertIn(f"timed out after {tool.RUN_TIMEOUT_S}s", message)

    def test_a_probe_that_cannot_start_raises_naming_rev_and_case(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            binary = self.write_faber(scratch, "#!/usr/bin/env python3\n", executable=False)
            entry = self.scratch_entry(scratch)
            with self.assertRaises(tool.PerfABError) as raised:
                tool.run_phases([("noexec", binary)], [("alpha/main.fab", entry)], scratch, scratch / "out")
        message = str(raised.exception)
        self.assertIn("rev noexec case alpha/main.fab", message)
        self.assertIn("cannot run", message)

    def test_a_stale_phase_receipt_is_cleared_and_never_printed(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            binary = self.write_faber(scratch, self.PROBE_FABER)
            entry = self.scratch_entry(scratch)
            out = scratch / "out"
            stale = out / "phases" / tool.stats_filename("quiet", "alpha/main.fab")
            stale.parent.mkdir(parents=True)
            stale.write_text(
                json.dumps(
                    {
                        "cold_start": {
                            "package_analysis_ns": 9_000_000,
                            "mir_lowering_ns": 9_000_000,
                            "host_compile_ns": 9_000_000,
                            "execution_ns": 9_000_000,
                        }
                    }
                ),
                encoding="utf-8",
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                tool.run_phases([("quiet", binary)], [("alpha/main.fab", entry)], scratch, out)
            self.assertNotIn("9.0ms", stdout.getvalue())
            self.assertIn("phases: alpha/main.fab quiet analysis - lowering - host-compile - execution -", stdout.getvalue())
            self.assertIn("wrote no stats file", stderr.getvalue())
            self.assertFalse(stale.exists())

    def test_the_unsupported_flag_matcher_is_narrow(self):
        clap = (
            "error: unexpected argument '--stats-file' found\n\n"
            "Usage: faber run [OPTIONS] <ENTRY>\n\n"
            "For more information, try '--help'.\n"
        )
        self.assertTrue(tool.unsupported_stats_flag(clap.encode("utf-8")))
        self.assertFalse(tool.unsupported_stats_flag(None))
        self.assertFalse(tool.unsupported_stats_flag(b""))
        self.assertFalse(tool.unsupported_stats_flag("warning: --stats-file was slow".encode("utf-8")))
        self.assertFalse(tool.unsupported_stats_flag("error: unexpected argument '--other' found".encode("utf-8")))
        self.assertFalse(tool.unsupported_stats_flag(b"error: unexpected argument '--stats-file' found while compiling"))
        self.assertFalse(tool.unsupported_stats_flag(b"internal error: unexpected argument '--stats-file' found"))
        self.assertFalse(tool.unsupported_stats_flag(b"\xff\xfe\x00 invalid utf8"))


class SelfTestTests(unittest.TestCase):
    def test_the_planted_fixtures_pass(self):
        self.assertEqual(tool.self_test(), 0)


if __name__ == "__main__":
    unittest.main()
