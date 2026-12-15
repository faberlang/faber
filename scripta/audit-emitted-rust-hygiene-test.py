#!/usr/bin/env python3
"""Finite fixture proof for audit-emitted-rust-hygiene (no faber binary needed)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("audit-emitted-rust-hygiene")
_LOADER = importlib.machinery.SourceFileLoader("audit_emitted_rust_hygiene", str(SCRIPT))
_SPEC = importlib.util.spec_from_loader(_LOADER.name, _LOADER)
assert _SPEC
AUDIT = importlib.util.module_from_spec(_SPEC)
_LOADER.exec_module(AUDIT)


class ClassifyTest(unittest.TestCase):
    def cats(self, text: str) -> dict:
        return AUDIT.scan_text(text)[0]

    def test_expect_by_message(self) -> None:
        got = self.cats('let a = v.get(0).cloned().expect("lista index trap");')
        self.assertEqual(got, {"expect:lista index trap": 1})

    def test_panic_format_stub(self) -> None:
        got = self.cats('panic!("{}", "norma:text.encode is deferred pending Stage 2 dispatch");')
        self.assertEqual(got, {"panic:deferred-stub": 1})

    def test_unwrap_narrowed_option_and_regex(self) -> None:
        got = self.cats(
            'let r = faber::Regex::new("a*").unwrap();\nlet n = x.clone().unwrap();\n'
        )
        self.assertEqual(got, {"unwrap:regex-new": 1, "unwrap:narrowed-option": 1})

    def test_let_underscore_kinds(self) -> None:
        got = self.cats("let _ = &cancellation;\nlet _ = responses.done();\nlet _x = 1;\n")
        self.assertEqual(got, {"let_underscore:unused-var": 1, "let_underscore:dropped-result": 1})

    def test_unknown_message_lands_in_other(self) -> None:
        got = self.cats('x.expect("a brand new message");')
        self.assertEqual(got, {"other:expect": 1})

    def test_informational_not_counted_as_violation(self) -> None:
        cats, info = AUDIT.scan_text("a.ok(); assert_eq!(1, 1); std::process::exit(1);")
        self.assertEqual(cats, {})
        self.assertEqual(info["ok()"], 1)
        self.assertEqual(info["assert!/assert_eq!/assert_ne!"], 1)
        self.assertEqual(info["std::process::exit"], 1)

    def test_nested_call_literals(self) -> None:
        text = 'x.expect(format!("a ({})", "b"));'
        i = text.index("(", text.index("expect")) + 1
        self.assertEqual(AUDIT.call_literals(text, i), ["a ({})", "b"])


class CheckTest(unittest.TestCase):
    def agg(self, cats: dict, no_output: list | None = None) -> dict:
        results = [{"file": "a.fab", "emitted": True, "categories": cats, "info": {}}]
        for f in no_output or []:
            results.append({"file": f, "emitted": False, "categories": {}, "info": {}})
        return AUDIT.aggregate(results)

    def test_equal_or_lower_passes(self) -> None:
        base = AUDIT.baseline_view(self.agg({"expect:x": 3}))
        self.assertEqual(AUDIT.check_against(self.agg({"expect:x": 3}), base), [])
        self.assertEqual(AUDIT.check_against(self.agg({"expect:x": 1}), base), [])
        self.assertEqual(AUDIT.check_against(self.agg({}), base), [])

    def test_higher_and_new_category_fail(self) -> None:
        base = AUDIT.baseline_view(self.agg({"expect:x": 3}))
        problems = AUDIT.check_against(self.agg({"expect:x": 4, "panic:y": 1}), base)
        self.assertEqual(len(problems), 2)

    def test_newly_unemitting_exemplar_fails(self) -> None:
        base = AUDIT.baseline_view(self.agg({}))
        problems = AUDIT.check_against(self.agg({}, no_output=["b.fab"]), base)
        self.assertEqual(len(problems), 1)
        self.assertIn("b.fab", problems[0])


if __name__ == "__main__":
    unittest.main()
