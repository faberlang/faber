#!/usr/bin/env python3
"""Fixture tests for the compatibility measurement scripts (no cargo).

Covers the verdict parser, the term join with excluded exempla, the driver's
column selection with and without the extra producer, the cross-check between
the private harness and the public tool, and the export-policy facts the split
depends on: the public columns' backends and the generators ship, the private
producer does not, and the exempla the export drops are the ones the join
leaves out.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

SCRIPTA = Path(__file__).resolve().parent
ROOT = SCRIPTA.parent
sys.path.insert(0, str(SCRIPTA))
sys.path.insert(0, str(SCRIPTA / "export-public"))

import compat_measure as cm  # noqa: E402
import export_rules  # noqa: E402


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


emit = load("emit_compat_json", SCRIPTA / "emit-compat-json.py")
extra = load("compat_extra", SCRIPTA / "compat_extra.py")

GOOD = "ab/ab.fab\tfaber\tcapable\ncd/cd.fab\tfaber\tno-hir\n"


class ParseMeasureOutput(unittest.TestCase):
    def test_reads_every_cell(self) -> None:
        verdicts = cm.parse_measure_output(GOOD, ["faber"])
        self.assertEqual(
            verdicts,
            {
                "ab/ab.fab": {"faber": "capable"},
                "cd/cd.fab": {"faber": "no-hir"},
            },
        )

    def test_rejects_what_would_read_as_a_partial_measurement(self) -> None:
        bad = {
            "empty": "",
            "malformed line": "ab/ab.fab\tfaber\n",
            "unrequested column": "ab/ab.fab\tgo\tcapable\n",
            "unknown verdict": "ab/ab.fab\tfaber\tmaybe\n",
            "repeated cell": "ab/ab.fab\tfaber\tcapable\nab/ab.fab\tfaber\tcapable\n",
            "missing column": "ab/ab.fab\tfaber\tcapable\n",
        }
        for label, text in bad.items():
            with self.subTest(label), self.assertRaises(ValueError):
                cm.parse_measure_output(text, ["faber", "rust"])


class Rows(unittest.TestCase):
    def test_mir_gap_text_with_a_pipe_does_not_shift_target_columns(self) -> None:
        # The matrix writer escapes pipes in gap descriptions. Keep that pipe
        # within the MIR cell.
        text = (
            "ROWS\n"
            "ab/ab.fab|MirLowered|unsupported\\|detail\n"
        )
        verdicts = extra.parse_mir(text)
        self.assertEqual(verdicts["ab/ab.fab"], {"metal-text": "gap"})
        self.assertEqual(extra.split_mir_fields(r"a|b|unsupported\|detail|ok"),
                         ["a", "b", "unsupported|detail", "ok"])

    def test_only_capable_and_gap_are_analyzable(self) -> None:
        terms = [("t", "keyword", ["a.fab", "b.fab", "c.fab", "d.fab", "e.fab"])]
        verdicts = {
            "a.fab": {"faber": "capable"},
            "b.fab": {"faber": "gap"},
            "c.fab": {"faber": "n/a"},
            "d.fab": {"faber": "no-hir"},
        }
        rows, summary = cm.target_rows(terms, verdicts, "faber")
        self.assertEqual(rows, [{"term": "t", "rule": "keyword", "capable": 1, "analyzable": 2}])
        self.assertEqual(summary, {"capable": 1, "analyzable": 2})

    def test_producers_agree_when_unanalyzable_cells_are_spelled_differently(self) -> None:
        harness = {"a.fab": {"faber": "capable"}, "b.fab": {}}
        tool = {"a.fab": {"faber": "capable"}, "b.fab": {"faber": "no-hir"}}
        self.assertEqual(cm.disagreements(harness, tool, ["faber"]), [])

    def test_producers_disagree_on_a_changed_verdict(self) -> None:
        harness = {"a.fab": {"faber": "capable"}}
        tool = {"a.fab": {"faber": "gap"}}
        self.assertEqual(cm.disagreements(harness, tool, ["faber"]), ["a.fab [faber]: capable != gap"])

    def test_merge_prefers_the_later_map(self) -> None:
        merged = cm.merged({"a": {"x": "gap", "y": "gap"}}, {"a": {"x": "capable"}})
        self.assertEqual(merged, {"a": {"x": "capable", "y": "gap"}})


class TermJoin(unittest.TestCase):
    def test_excluded_exempla_leave_the_join(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            (corpus / "kept").mkdir()
            (corpus / "hidden").mkdir()
            (corpus / "kept" / "one.fab").write_text(
                '+++\nterm = "glyph"\nkind = "keyword"\nexplains = ["glyph"]\n+++\n', encoding="utf-8"
            )
            (corpus / "hidden" / "two.fab").write_text(
                '+++\nterm = "glyph"\n+++\n', encoding="utf-8"
            )
            saved = cm.CORPUS
            cm.CORPUS = corpus
            try:
                everything = cm.load_terms()
                public = cm.load_terms(lambda rel: rel.startswith("hidden/"))
            finally:
                cm.CORPUS = saved
        self.assertEqual(everything, [("glyph", "keyword", ["hidden/two.fab", "kept/one.fab"])])
        self.assertEqual(public, [("glyph", "keyword", ["kept/one.fab"])])


class Driver(unittest.TestCase):
    def run_main(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = emit.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_without_the_extra_producer_only_the_public_columns_are_measurable(self) -> None:
        saved = emit.EXTRA_PRODUCER
        emit.EXTRA_PRODUCER = SCRIPTA / "no-such-extra-producer.py"
        try:
            code, out, _ = self.run_main(["--list"])
            self.assertEqual((code, out.split()), (0, cm.PUBLIC_TARGETS))
            code, _, err = self.run_main(["--targets", "rust"])
            self.assertEqual(code, 2)
            self.assertIn("not measurable in this checkout: rust", err)
            code, _, err = self.run_main(["--targets", "nonesuch"])
            self.assertEqual(code, 2)
            self.assertIn("unknown column(s): nonesuch", err)
        finally:
            emit.EXTRA_PRODUCER = saved

    def test_with_the_extra_producer_every_column_is_measurable(self) -> None:
        code, out, _ = self.run_main(["--list"])
        self.assertEqual((code, out.split()), (0, cm.ALL_TARGETS))

    def test_a_harness_that_disagrees_with_the_public_tool_stops_the_run(self) -> None:
        class Harness:
            TARGETS = cm.ALL_TARGETS

            @staticmethod
            def measure(targets):
                return {"a.fab": {"faber": "gap", "rust": "capable"}}

        saved = cm.measure_public
        cm.measure_public = lambda targets: {"a.fab": {"faber": "capable"}}
        try:
            with self.assertRaises(SystemExit) as stop:
                emit.measure(["faber", "rust"], Harness)
        finally:
            cm.measure_public = saved
        self.assertIn("a.fab [faber]: gap != capable", str(stop.exception))

    def test_agreeing_producers_give_the_harness_rows_and_the_tool_rows(self) -> None:
        class Harness:
            TARGETS = cm.ALL_TARGETS

            @staticmethod
            def measure(targets):
                return {"a.fab": {"faber": "capable", "rust": "gap"}}

        saved = cm.measure_public
        cm.measure_public = lambda targets: {"a.fab": {"faber": "capable"}}
        try:
            verdicts = emit.measure(["faber", "rust"], Harness)
        finally:
            cm.measure_public = saved
        self.assertEqual(verdicts, {"a.fab": {"faber": "capable", "rust": "gap"}})

    def test_the_harness_does_not_run_for_public_columns_alone(self) -> None:
        class Harness:
            TARGETS = cm.ALL_TARGETS

            @staticmethod
            def measure(targets):
                raise AssertionError("the private harness must not run for public columns")

        saved = cm.measure_public
        cm.measure_public = lambda targets: {"a.fab": {"faber": "capable"}}
        try:
            verdicts = emit.measure(["faber"], Harness)
        finally:
            cm.measure_public = saved
        self.assertEqual(verdicts, {"a.fab": {"faber": "capable"}})


class ExtraProducerRouting(unittest.TestCase):
    HIR = "ROWS\n" + "".join(f"ab/ab.fab\t{target}\tcapable\n" for target in cm.HIR_TARGETS)
    MIR = "ROWS\nab/ab.fab|mir|" + "|".join(["ok"] * len(cm.MIR_TARGETS)) + "\n"

    def capture(self, log_env: str, command: list[str]) -> str:
        if log_env == "EBNF_MATRIX_HIR_LOG":
            self.assertEqual(command, extra.CARGO_HIR)
            return self.HIR
        self.assertEqual(log_env, "EBNF_MATRIX_MIR_LOG")
        self.assertEqual(command, extra.CARGO_MIR)
        return self.MIR

    def test_only_requested_lanes_are_measured(self) -> None:
        cases = [
            (["rust"], [mock.call("EBNF_MATRIX_HIR_LOG", extra.CARGO_HIR)]),
            (["metal-text"], [mock.call("EBNF_MATRIX_MIR_LOG", extra.CARGO_MIR)]),
            (cm.ALL_TARGETS, [
                mock.call("EBNF_MATRIX_HIR_LOG", extra.CARGO_HIR),
                mock.call("EBNF_MATRIX_MIR_LOG", extra.CARGO_MIR),
            ]),
        ]
        for targets, calls in cases:
            with self.subTest(targets=targets), mock.patch.object(
                extra, "run_or_read", side_effect=self.capture
            ) as producer:
                verdicts = extra.measure(targets)
                self.assertEqual(producer.call_args_list, calls)
                for target in targets:
                    self.assertEqual(verdicts["ab/ab.fab"][target], "capable")

    def test_mixed_lanes_keep_the_public_verdict_cross_check(self) -> None:
        with mock.patch.object(extra, "run_or_read", side_effect=self.capture) as producer:
            with mock.patch.object(cm, "measure_public", return_value={
                "ab/ab.fab": {"faber": "gap"}
            }) as public:
                with self.assertRaises(SystemExit) as stop:
                    emit.measure(["faber", "metal-text"], extra)
            public.assert_called_once_with(["faber"])
            self.assertEqual(producer.call_args_list, [
                mock.call("EBNF_MATRIX_HIR_LOG", extra.CARGO_HIR),
                mock.call("EBNF_MATRIX_MIR_LOG", extra.CARGO_MIR),
            ])
        self.assertIn("ab/ab.fab [faber]: capable != gap", str(stop.exception))

    def test_rust_only_driver_writes_only_rust_without_other_producers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(emit.os.environ, {"COMPAT_OUT": tmp}))
            stack.enter_context(mock.patch.object(emit, "load_extra_producer", return_value=extra))
            stack.enter_context(mock.patch.object(
                cm, "load_terms", return_value=[("ab", "keyword", ["ab/ab.fab"])]
            ))
            stack.enter_context(mock.patch.object(
                cm, "measure_public", side_effect=AssertionError("public producer must not run")
            ))
            producer = stack.enter_context(mock.patch.object(
                extra, "run_or_read", side_effect=self.capture
            ))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            self.assertEqual(emit.main(["--targets", "rust"]), 0)
            producer.assert_called_once_with("EBNF_MATRIX_HIR_LOG", extra.CARGO_HIR)
            self.assertEqual(
                [p.relative_to(tmp).as_posix() for p in Path(tmp).rglob("*.json")],
                ["compat/rust.json"],
            )
            payload = json.loads((Path(tmp) / "compat/rust.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["target"], "rust")
            self.assertEqual(payload["summary"], {"capable": 1, "analyzable": 1})
            self.assertEqual(payload["terms"], [
                {"term": "ab", "rule": "keyword", "capable": 1, "analyzable": 1}
            ])


class MeasurementCommand(unittest.TestCase):
    """The cargo invocation must satisfy the example's declared features."""

    def test_the_command_enables_the_example_required_features(self) -> None:
        manifest = tomllib.loads((ROOT / "crates" / "radix" / "Cargo.toml").read_text(encoding="utf-8"))
        example = next(e for e in manifest["example"] if e["name"] == "compat_measure")
        required = example["required-features"]

        self.assertIn("--example", cm.MEASURE_CMD)
        self.assertEqual(cm.MEASURE_CMD[cm.MEASURE_CMD.index("--example") + 1], "compat_measure")
        self.assertLess(cm.MEASURE_CMD.index("--features"), cm.MEASURE_CMD.index("--"))
        enabled = cm.MEASURE_CMD[cm.MEASURE_CMD.index("--features") + 1].split(",")
        self.assertEqual(sorted(enabled), sorted(required))

    def test_the_mir_matrix_command_enables_the_deferred_fold_feature(self) -> None:
        """Without the Cranelift JIT the matrix cannot fold `praefixum` and drifts."""
        manifest = tomllib.loads(
            (ROOT / "private" / "corpus-matrix" / "Cargo.toml").read_text(encoding="utf-8")
        )
        features = manifest["features"]
        self.assertIn("radix/mir-clif", features["mir-clif"])
        enabled = extra.CARGO_MIR[extra.CARGO_MIR.index("--features") + 1].split(",")
        self.assertEqual(sorted(enabled), ["mir-clif", "mir-core"])
        for feature in enabled:
            self.assertIn(feature, features)


class ExportPolicy(unittest.TestCase):
    """The split holds only while the export policy ships what the public columns need."""

    BACKEND = {"faber": "crates/radix-hir-faber/src/lib.rs"}

    def test_every_public_column_has_a_backend_in_the_export(self) -> None:
        self.assertEqual(sorted(self.BACKEND), sorted(cm.PUBLIC_TARGETS))
        for target, backend in self.BACKEND.items():
            self.assertTrue(export_rules.KEPT(backend), f"{target}: {backend} is not exported")

    def test_no_private_column_is_claimed_as_public(self) -> None:
        private_backends = {
            "rust": "crates/faber-hir-rust/src/lib.rs",
            "go": "crates/radix-hir-go/src/lib.rs",
            "ts": "crates/radix-hir-ts/src/lib.rs",
            "metal-text": "emitters/faber-emit-metal/src/lib.rs",
            "wasm-text": "crates/radix-mir-wasm/src/lib.rs",
            "wasm": "crates/radix-mir-wasm/src/lib.rs",
            "wgsl-text": "crates/radix-mir-wgsl/src/lib.rs",
            "sexp-struct": "crates/radix-mir-sexp/src/lib.rs",
            "sexp": "crates/radix-mir-sexp/src/lib.rs",
        }
        self.assertTrue((set(cm.ALL_TARGETS) - set(cm.PUBLIC_TARGETS)) <= set(private_backends))
        for target, backend in private_backends.items():
            self.assertFalse(export_rules.KEPT(backend), f"{target}: {backend} is exported")

    def test_the_measurement_scripts_and_tool_ship_and_the_private_producer_does_not(self) -> None:
        shipped = [
            "crates/radix/examples/compat_measure.rs",
            "scripta/emit-compat-json.py",
            "scripta/compat_measure.py",
            "scripta/check-compat-json-freshness",
            "scripta/compare-compat-json.py",
            "scripta/render-matrices.py",
        ]
        for path in shipped:
            self.assertTrue(export_rules.KEPT(path), f"{path} is not exported")
            self.assertTrue((ROOT / path).is_file(), f"{path} does not exist")
        self.assertFalse(export_rules.KEPT("scripta/compat_extra.py"))
        self.assertFalse(export_rules.KEPT("private/corpus-matrix/Cargo.toml"))

    def test_the_join_leaves_out_exactly_the_exempla_the_export_drops(self) -> None:
        self.assertTrue(extra.corpus_excluded("kernel/cuda/matmul-proof.fab"))
        self.assertFalse(extra.corpus_excluded("keyword/ab/ab.fab"))
        for path in (ROOT / "corpus" / "reference").rglob("*.fab"):
            rel = path.relative_to(ROOT / "corpus" / "reference").as_posix()
            self.assertEqual(
                extra.corpus_excluded(rel),
                not export_rules.KEPT("corpus/reference/" + rel),
                rel,
            )


if __name__ == "__main__":
    unittest.main()
