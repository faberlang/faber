#!/usr/bin/env python3
"""Fixture tests for scripta/hotspots (pure Python, no rust-code-analysis-cli needed)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripta" / "hotspots"


def load_hotspots_module():
    loader = importlib.machinery.SourceFileLoader("hotspots_mod", str(SCRIPT))
    spec = importlib.util.spec_from_loader("hotspots_mod", loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hotspots_mod"] = mod
    loader.exec_module(mod)
    return mod


HOTSPOTS = load_hotspots_module()


def make_rca_space(
    name: str,
    kind: str,
    start_line: int,
    end_line: int,
    *,
    cog: float = 0.0,
    cyc: float = 1.0,
    ploc: float = 10.0,
    nexits: float = 0.0,
    nargs_fn: float = 0.0,
    nargs_closures: float = 0.0,
    mi_vs: float = 50.0,
    spaces: list[dict] | None = None,
) -> dict:
    # Matches Mozilla rust-code-analysis-cli JSON schema, where `nargs.total_functions`
    # holds the sum of parameter counts for functions (distinct from `nom.functions`,
    # which counts the functions themselves).
    return {
        "name": name,
        "kind": kind,
        "start_line": start_line,
        "end_line": end_line,
        "metrics": {
            "cognitive": {"sum": cog},
            "cyclomatic": {"sum": cyc},
            "loc": {"ploc": ploc},
            "nexits": {"sum": nexits},
            "nargs": {
                "total_functions": nargs_fn,
                "total_closures": nargs_closures,
                "total": nargs_fn + nargs_closures,
                "functions_max": nargs_fn,
            },
            "nom": {
                "functions": 1.0 if kind == "function" and name != "<anonymous>" else 0.0,
                "closures": 1.0 if kind == "function" and name == "<anonymous>" else 0.0,
            },
            "mi": {"mi_visual_studio": mi_vs},
        },
        "spaces": spaces or [],
    }


class ScrubberAndDepthTest(unittest.TestCase):
    def test_scrub_preserves_length_and_newlines(self):
        src = (
            'fn demo<\'a>(x: &\'a str) {\n'
            '    // comment with { and "unclosed\n'
            '    /* outer /* nested { } */ still comment */\n'
            '    let s = "hello \\" { } \\n world";\n'
            '    let raw = r#"struct Fake {\n'
            '        a: bool, b: bool, c: bool,\n'
            '    }"#;\n'
            "    let ch = '\\'';\n"
            "    let b = b\"{\";\n"
            "}\n"
        )
        scrubbed = HOTSPOTS.scrub_rust_source(src)
        self.assertEqual(len(scrubbed), len(src))
        self.assertEqual(scrubbed.count("\n"), src.count("\n"))
        self.assertIn("'a", scrubbed)
        self.assertNotIn("Fake", scrubbed)
        self.assertNotIn("still comment", scrubbed)
        # Only the outer function braces remain.
        self.assertEqual(scrubbed.count("{"), 1)
        self.assertEqual(scrubbed.count("}"), 1)

    def test_strip_cfg_test_blocks(self):
        src = (
            "pub struct Prod { a: bool, b: bool, c: bool }\n"
            "#[cfg(test)]\n"
            "mod tests {\n"
            "    struct TestOnly { a: bool, b: bool, c: bool }\n"
            "}\n"
        )
        stripped = HOTSPOTS.strip_cfg_test_blocks(HOTSPOTS.scrub_rust_source(src))
        self.assertEqual(stripped.count("\n"), src.count("\n"))
        self.assertIn("Prod", stripped)
        self.assertNotIn("TestOnly", stripped)

    def test_strip_cfg_test_handles_array_return_type_semicolon(self):
        src = (
            "pub fn prod() -> [u8; 2] { [1, 2] }\n"
            "#[cfg(test)]\n"
            "fn helper_array() -> [u8; 2] {\n"
            "    let _ = x.unwrap();\n"
            "    [3, 4]\n"
            "}\n"
            "#[cfg(test)]\n"
            "mod external_test_mod;\n"
            "pub fn after_mod() { let _ = 1; }\n"
        )
        scrubbed = HOTSPOTS.scrub_rust_source(src)
        spans = HOTSPOTS.find_cfg_test_spans(scrubbed)
        ranges = HOTSPOTS.cfg_test_line_ranges(scrubbed, spans)
        stripped = HOTSPOTS.strip_cfg_test_blocks(scrubbed, spans)
        prod_lines = stripped.splitlines()

        self.assertIn("prod", stripped)
        self.assertIn("after_mod", stripped)
        self.assertNotIn("helper_array", stripped)
        self.assertNotIn("unwrap", stripped)
        self.assertTrue(
            HOTSPOTS._is_inline_test_function({"name": "helper_array", "start_line": 3}, prod_lines, ranges)
        )
        self.assertFalse(
            HOTSPOTS._is_inline_test_function({"name": "after_mod", "start_line": 9}, prod_lines, ranges)
        )

    def test_nested_item_with_array_return_type_excluded_from_depth(self):
        src = (
            "fn outer(x: i32) {\n"
            "    fn helper() -> [u8; 2] { if true { if true { if true {} } } [0, 0] }\n"
            "    if x > 0 { let _ = helper(); }\n"
            "}\n"
        )
        lines = HOTSPOTS.scrub_rust_source(src).splitlines()
        self.assertEqual(
            HOTSPOTS.measure_max_brace_depth(lines, 1, 4, [("function", "helper", 2, 2)]),
            1,
        )

    def test_same_line_inline_test_keeps_surrounding_prod_functions(self):
        src = (
            "pub fn prod_before() { let _ = 1; } "
            "#[cfg(test)] mod t { fn inline_test_fn() { let _ = 2; } } "
            "pub fn prod_after() { let _ = 3; }\n"
        )
        scrubbed = HOTSPOTS.scrub_rust_source(src)
        spans = HOTSPOTS.find_cfg_test_spans(scrubbed)
        ranges = HOTSPOTS.cfg_test_line_ranges(scrubbed, spans)
        prod_lines = HOTSPOTS.strip_cfg_test_blocks(scrubbed, spans).splitlines()

        self.assertFalse(
            HOTSPOTS._is_inline_test_function({"name": "prod_before", "start_line": 1}, prod_lines, ranges)
        )
        self.assertTrue(
            HOTSPOTS._is_inline_test_function({"name": "inline_test_fn", "start_line": 1}, prod_lines, ranges)
        )
        self.assertFalse(
            HOTSPOTS._is_inline_test_function({"name": "prod_after", "start_line": 1}, prod_lines, ranges)
        )

    def test_brace_depth_ignores_strings_and_comments(self):
        src = (
            "fn nested(x: i32) {\n"
            "    if x > 0 {\n"
            "        for i in 0..x {\n"
            "            match i {\n"
            "                0 => {\n"
            '                    let _ = "{{{{{{"; // {{{{\n'
            "                }\n"
            "                _ => {}\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}\n"
        )
        lines = HOTSPOTS.scrub_rust_source(src).splitlines()
        self.assertEqual(HOTSPOTS.measure_max_brace_depth(lines, 1, len(lines)), 4)

    def test_brace_depth_excludes_nested_named_item_ranges(self):
        src = (
            "fn outer(x: i32) {\n"
            "    fn deeply_nested_helper(y: i32) {\n"
            "        if y > 0 {\n"
            "            if y > 1 {\n"
            "                if y > 2 {\n"
            "                    if y > 3 {\n"
            "                        let _ = y;\n"
            "                    }\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    if x > 0 {\n"
            "        deeply_nested_helper(x);\n"
            "    }\n"
            "}\n"
        )
        lines = HOTSPOTS.scrub_rust_source(src).splitlines()
        # Without exclusion the nested helper inflates outer to depth 5.
        self.assertEqual(HOTSPOTS.measure_max_brace_depth(lines, 1, 16), 5)
        # With nested helper item (lines 2-12) excluded by span, outer only has depth 1.
        self.assertEqual(
            HOTSPOTS.measure_max_brace_depth(lines, 1, 16, [("function", "deeply_nested_helper", 2, 12)]),
            1,
        )
        # The nested helper measured on its own has depth 4.
        self.assertEqual(HOTSPOTS.measure_max_brace_depth(lines, 2, 12), 4)

    def test_brace_depth_excludes_same_line_and_shared_line_nested_items(self):
        # Nested item on the enclosing function's opening line AND surrounding control flow
        # sharing a line with a local item must both preserve enclosing depth accurately.
        src = (
            "fn one_line(x: i32) { fn inner() { if true { if true { if true {} } } } if x > 0 { if x > 1 {} } }\n"
            "fn shared_line(x: i32) {\n"
            "    if x > 0 { fn helper() { if true { if true { if true {} } } } if x > 1 {\n"
            "        if x > 2 { let _ = x; }\n"
            "    } }\n"
            "}\n"
        )
        lines = HOTSPOTS.scrub_rust_source(src).splitlines()
        # one_line: inner has depth 3 inside its own body (would inflate outer to 4); outer has depth 2.
        self.assertEqual(
            HOTSPOTS.measure_max_brace_depth(lines, 1, 1, [("function", "inner", 1, 1)]),
            2,
        )
        # shared_line: helper shares line 3 with `if x > 0 {` and `if x > 1 {`; outer depth is 3.
        self.assertEqual(
            HOTSPOTS.measure_max_brace_depth(lines, 2, 6, [("function", "helper", 3, 3)]),
            3,
        )


class RcaExtractionTest(unittest.TestCase):
    def test_subtracts_nested_impl_keeps_closures_and_zero_mi(self):
        closure = make_rca_space("<anonymous>", "function", 12, 15, cog=3, cyc=2, ploc=4)
        inner_method = make_rca_space(
            "visit_expr",
            "function",
            30,
            80,
            cog=40,
            cyc=20,
            ploc=50,
            nexits=3,
            nargs_fn=2,
            mi_vs=0.0,
        )
        local_impl = make_rca_space(
            "super::LocalVisitor<'_>",
            "impl",
            25,
            85,
            cog=40,
            cyc=21,
            ploc=55,
            nexits=3,
            nargs_fn=2,
            spaces=[inner_method],
        )
        outer_fn = make_rca_space(
            "rewrite_tree",
            "function",
            10,
            90,
            cog=48,
            cyc=26,
            ploc=75,
            nexits=4,
            nargs_fn=5,
            mi_vs=0.0,
            spaces=[closure, local_impl],
        )
        doc = make_rca_space("crates/alpha/src/lib.rs", "unit", 1, 95, spaces=[outer_fn])

        extracted = HOTSPOTS.extract_functions_from_rca_doc(doc)
        by_name = {f["name"]: f for f in extracted}

        self.assertIn("rewrite_tree", by_name)
        self.assertIn("rewrite_tree::LocalVisitor::visit_expr", by_name)
        # Outer fn keeps its own + closure metrics, minus nested impl metrics.
        outer = by_name["rewrite_tree"]
        self.assertEqual(outer["cognitive"], 8)
        self.assertEqual(outer["cyclomatic"], 5)
        self.assertEqual(outer["ploc"], 20)
        self.assertEqual(outer["nexits"], 1)
        self.assertEqual(outer["nargs"], 3)
        self.assertEqual(outer["mi"], 0.0)

        inner = by_name["rewrite_tree::LocalVisitor::visit_expr"]
        self.assertEqual(inner["cognitive"], 40)
        self.assertEqual(inner["nargs"], 2)
        self.assertEqual(inner["mi"], 0.0)

    def test_subtracts_named_items_nested_inside_closures(self):
        closure_helper = make_rca_space(
            "inner_helper",
            "function",
            20,
            40,
            cog=18,
            cyc=10,
            ploc=20,
            nexits=2,
            nargs_fn=3,
            mi_vs=30.0,
        )
        closure = make_rca_space(
            "<anonymous>",
            "function",
            15,
            45,
            cog=22,
            cyc=12,
            ploc=30,
            nexits=3,
            nargs_fn=3,
            spaces=[closure_helper],
        )
        outer = make_rca_space(
            "drive",
            "function",
            10,
            50,
            cog=25,
            cyc=14,
            ploc=40,
            nexits=4,
            nargs_fn=5,
            spaces=[closure],
        )
        doc = make_rca_space("crates/alpha/src/lib.rs", "unit", 1, 55, spaces=[outer])
        extracted = HOTSPOTS.extract_functions_from_rca_doc(doc)
        by_name = {f["name"]: f for f in extracted}

        self.assertIn("drive", by_name)
        self.assertIn("drive::inner_helper", by_name)
        # Outer keeps its own + closure's own metrics, minus inner_helper's metrics & range.
        self.assertEqual(by_name["drive"]["cognitive"], 7)
        self.assertEqual(by_name["drive"]["cyclomatic"], 4)
        self.assertEqual(by_name["drive"]["ploc"], 20)
        self.assertEqual(by_name["drive"]["nargs"], 2)
        self.assertEqual(by_name["drive"]["excluded_items"], [("function", "inner_helper", 20, 40)])
        self.assertEqual(by_name["drive::inner_helper"]["cognitive"], 18)
        self.assertEqual(by_name["drive::inner_helper"]["nargs"], 3)


class StructSmellTest(unittest.TestCase):
    def test_detects_state_machine_candidates_and_skips_clean_structs(self):
        src = (
            "pub struct Clean {\n"
            "    pub id: u32,\n"
            "    pub name: String,\n"
            "}\n\n"
            "pub struct TupleStruct(bool, bool, bool, bool);\n\n"
            "pub struct MessyState<T> where T: Clone {\n"
            "    #[allow(dead_code)]\n"
            "    pub(crate) in_loop: bool,\n"
            "    in_kernel: bool,\n"
            "    has_error: bool,\n"
            "    current_fn: Option<DefId>,\n"
            "    pending: Option<HashMap<String, Vec<T>>>,\n"
            "    items: Vec<T>,\n"
            "    seen: FxHashSet<u32>,\n"
            "    cache: RefCell<BTreeMap<u32, String>>,\n"
            "    dirty: Cell<bool>,\n"
            "}\n"
        )
        scrubbed = HOTSPOTS.scrub_rust_source(src)
        churn = HOTSPOTS.ChurnInfo(commits=4, fix_commits=2)
        hits = HOTSPOTS.scan_struct_smells("alpha", "crates/alpha/src/state.rs", scrubbed, churn, False)
        self.assertEqual([h.name for h in hits], ["MessyState"])
        hit = hits[0]
        self.assertEqual(hit.field_count, 9)
        self.assertEqual(hit.bool_fields, 3)
        self.assertEqual(hit.option_fields, 2)
        self.assertEqual(hit.collection_fields, 4)
        self.assertEqual(hit.interior_mut_fields, 2)
        self.assertGreater(hit.smell_score, 0.0)

    def test_detects_parallel_collections_in_small_struct(self):
        src = (
            "pub struct ParallelTables {\n"
            "    names: Vec<String>,\n"
            "    types: Vec<u32>,\n"
            "    spans: Vec<usize>,\n"
            "    owners: Vec<u32>,\n"
            "}\n"
        )
        scrubbed = HOTSPOTS.scrub_rust_source(src)
        hits = HOTSPOTS.scan_struct_smells(
            "alpha", "crates/alpha/src/tables.rs", scrubbed, HOTSPOTS.ChurnInfo(), False
        )
        self.assertEqual([h.name for h in hits], ["ParallelTables"])
        self.assertEqual(hits[0].field_count, 4)
        self.assertEqual(hits[0].collection_fields, 4)
        self.assertIn("4 parallel collections", hits[0].reasons)

    def test_is_test_file_matches_all_companion_test_names(self):
        for path in (
            "crates/alpha/src/foo_test.rs",
            "crates/alpha/src/foo_tests.rs",
            "crates/alpha/src/foo.test.rs",
            "crates/alpha/src/tests.rs",
            "crates/alpha/src/test.rs",
            "crates/alpha/src/test_support.rs",
        ):
            self.assertTrue(HOTSPOTS.is_test_file(path), f"expected test file: {path}")
        self.assertFalse(HOTSPOTS.is_test_file("crates/alpha/src/foo.rs"))


class ProvabilityScanTest(unittest.TestCase):
    def test_torn_state_dominance_and_safe_patterns(self):
        src = (
            "struct Machine { a: u32, b: u32 }\n"
            "impl Machine {\n"
            "    fn torn_try(&mut self) -> Result<(), ()> {\n"
            "        self.a = 1;\n"
            "        check()?;\n"
            "        self.b = 2;\n"
            "        Ok(())\n"
            "    }\n"
            "    fn torn_guard_return(&mut self, bad: bool) -> Result<(), ()> {\n"
            "        self.a = 1;\n"
            "        if bad { return Err(()); }\n"
            "        self.b = 2;\n"
            "        Ok(())\n"
            "    }\n"
            "    fn safe_validate_first(&mut self, bad: bool) -> Result<(), ()> {\n"
            "        check()?;\n"
            "        if bad { return Err(()); }\n"
            "        self.a = 1;\n"
            "        self.b = 2;\n"
            "        Ok(())\n"
            "    }\n"
            "    fn safe_branch_local_return(&mut self, special: bool) -> Result<(), ()> {\n"
            "        if special {\n"
            "            self.a = 1;\n"
            "            return Ok(());\n"
            "        }\n"
            "        self.b = 2;\n"
            "        Ok(())\n"
            "    }\n"
            "}\n"
        )
        scrubbed = HOTSPOTS.scrub_rust_source(src)
        mut_fns, _trans, torn, _sav = HOTSPOTS._scan_functions_provability(scrubbed)
        self.assertEqual(mut_fns, 4)
        self.assertEqual(torn, ["torn_guard_return", "torn_try"])

    def test_save_restore_default_spread_wildcards_effects_and_nondet_maps(self):
        src = (
            "use std::collections::HashMap;\n"
            "pub enum StepPhase { Init, Running, Done }\n"
            "pub struct RunnerState {\n"
            "    phase: StepPhase,\n"
            "    in_scope: bool,\n"
            "    index: HashMap<u32, u32>,\n"
            "    fast: FxHashMap<u32, u32>,\n"
            "}\n"
            "impl RunnerState {\n"
            "    pub fn step(&mut self, k: StepPhase, s: &str, n: u32, b: u8) {\n"
            "        let prev = self.in_scope;\n"
            "        self.in_scope = true;\n"
            "        let _fresh = RunnerState { in_scope: false, ..Default::default() };\n"
            "        let _now = Instant::now();\n"
            "        match k {\n"
            "            StepPhase::Init => { self.phase = StepPhase::Running; }\n"
            "            StepPhase::Running => self.phase = StepPhase::Done,\n"
            "            _ => {}\n"
            "        }\n"
            "        // Primitive / literal and 1-arm predicate matches must be skipped.\n"
            "        let _ = match s { \"a\" => 1, \"b\" => 2, _ => 0 };\n"
            "        let _ = match n { 0..=9 => 1, _ => 2 };\n"
            "        let _ = match b { b'x' => 1, b'y' => 2, _ => 0 };\n"
            "        let _ = match k { StepPhase::Done => true, _ => false };\n"
            "        self.in_scope = prev;\n"
            "    }\n"
            "}\n"
        )
        scrubbed = HOTSPOTS.scrub_rust_source(src)
        prov = HOTSPOTS.scan_provability(
            "alpha",
            "crates/alpha/src/runner.rs",
            scrubbed,
            [],
            panic_surface=3,
            churn=HOTSPOTS.ChurnInfo(commits=5, fix_commits=2),
            has_proof_test=False,
        )
        self.assertIsNotNone(prov)
        assert prov is not None
        self.assertEqual(prov.state_types, ["RunnerState", "StepPhase"])
        self.assertEqual(prov.transition_fns, 1)
        self.assertEqual(prov.save_restore_count, 1)
        self.assertEqual(prov.default_spread_count, 1)
        self.assertEqual(prov.wildcard_matches, 1)
        self.assertEqual(prov.silent_wildcards, 1)
        self.assertEqual(prov.effect_sites, 1)
        self.assertEqual(prov.effect_kinds, ["clock"])
        self.assertEqual(prov.nondet_collections, 1)
        self.assertGreater(prov.provability_score, 0.0)
        for tag in (
            "save-restore",
            "default-spread",
            "wildcard-match",
            "effect-entangled",
            "nondet-map",
            "panic-on-state",
            "unproved-machine",
        ):
            self.assertIn(tag, prov.tags)

    def test_passive_ast_data_file_not_flagged_as_unproved_machine(self):
        src = (
            "pub enum LoopMode { Forward, Reverse }\n"
            "pub struct NodeData {\n"
            "    a: bool,\n"
            "    b: bool,\n"
            "    c: bool,\n"
            "}\n"
        )
        scrubbed = HOTSPOTS.scrub_rust_source(src)
        smells = HOTSPOTS.scan_struct_smells(
            "alpha", "crates/alpha/src/ast.rs", scrubbed, HOTSPOTS.ChurnInfo(), False
        )
        self.assertEqual(len(smells), 1)
        prov = HOTSPOTS.scan_provability(
            "alpha",
            "crates/alpha/src/ast.rs",
            scrubbed,
            smells,
            panic_surface=0,
            churn=HOTSPOTS.ChurnInfo(),
            has_proof_test=False,
        )
        self.assertIsNone(prov)


class EndToEndCliTest(unittest.TestCase):
    def _build_fixture_repo(self, tmp: Path) -> Path:
        # Root Cargo.toml with `alpha` and `runtime/clif` in default-members and `beta` outside.
        (tmp / "Cargo.toml").write_text(
            '[workspace]\n'
            'members = ["crates/alpha", "crates/beta", "runtime/clif"]\n'
            'default-members = ["crates/alpha", "runtime/clif"]\n',
            encoding="utf-8",
        )
        alpha_src = tmp / "crates" / "alpha" / "src"
        beta_src = tmp / "crates" / "beta" / "src"
        runtime_src = tmp / "runtime" / "clif" / "src"
        alpha_src.mkdir(parents=True)
        beta_src.mkdir(parents=True)
        runtime_src.mkdir(parents=True)

        (alpha_src / "engine.rs").write_text(
            "pub struct EngineState {\n"
            "    flag_a: bool,\n"
            "    flag_b: bool,\n"
            "    flag_c: bool,\n"
            "    pending: Option<u32>,\n"
            "    active: Option<u32>,\n"
            "}\n"
            "pub fn tangled(x: i32) {\n"
            "    if x > 0 {\n"
            "        for i in 0..x {\n"
            "            if i > 1 {\n"
            "                if i > 2 {\n"
            "                    if i > 3 {\n"
            "                        let _ = i;\n"
            "                    }\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}\n"
            "pub fn flat_dispatch(x: i32) -> i32 { x }\n"
            "#[cfg(test)]\n"
            "mod inline_tests {\n"
            "    fn huge_inline_test() {\n"
            "        let _ = 1;\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        # Companion proof test for engine.rs.
        (alpha_src / "engine_proof_test.rs").write_text("// proof test\n", encoding="utf-8")

        (beta_src / "emitter.rs").write_text(
            "#[allow(clippy::too_many_arguments)]\n"
            "pub fn emit_giant(x: i32) { let _ = x; }\n",
            encoding="utf-8",
        )

        (runtime_src / "rt.rs").write_text(
            "pub struct RuntimeState {\n"
            "    a: bool,\n"
            "    b: bool,\n"
            "    c: bool,\n"
            "}\n"
            "pub fn rt_dispatch(x: i32) {\n"
            "    if x > 0 {\n"
            "        let _ = x;\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )

        # Initialize a minimal git repo with a feature commit and a fix commit.
        def git(*args: str) -> None:
            subprocess.run(
                ["git", "-C", str(tmp), *args],
                check=True,
                capture_output=True,
                text=True,
            )

        git("init", "-q")
        git("config", "user.name", "Test")
        git("config", "user.email", "test@example.com")
        git("add", ".")
        git("commit", "-q", "-m", "Add initial alpha and beta crates")

        (alpha_src / "engine.rs").write_text(
            (alpha_src / "engine.rs").read_text(encoding="utf-8") + "// touch\n",
            encoding="utf-8",
        )
        git("add", ".")
        git("commit", "-q", "-m", "Fix tangled state bug in engine")

        # Synthetic RCA JSONL stream (order deliberately varies in determinism test).
        doc_alpha = make_rca_space(
            str(alpha_src / "engine.rs"),
            "unit",
            1,
            27,
            spaces=[
                make_rca_space(
                    "tangled",
                    "function",
                    8,
                    20,
                    cog=60,
                    cyc=20,
                    ploc=80,
                    nexits=4,
                    nargs_fn=2,
                    mi_vs=18.5,
                ),
                make_rca_space(
                    "flat_dispatch",
                    "function",
                    21,
                    21,
                    cog=20,
                    cyc=50,
                    ploc=60,
                    nexits=2,
                    nargs_fn=1,
                    mi_vs=42.0,
                ),
                make_rca_space(
                    "huge_inline_test",
                    "function",
                    24,
                    26,
                    cog=500,
                    cyc=200,
                    ploc=300,
                    nexits=10,
                    nargs_fn=0,
                    mi_vs=0.0,
                ),
            ],
        )
        doc_runtime = make_rca_space(
            str(runtime_src / "rt.rs"),
            "unit",
            1,
            10,
            spaces=[
                make_rca_space(
                    "rt_dispatch",
                    "function",
                    6,
                    10,
                    cog=25,
                    cyc=10,
                    ploc=40,
                    nexits=1,
                    nargs_fn=1,
                    mi_vs=35.0,
                )
            ],
        )
        doc_beta = make_rca_space(
            str(beta_src / "emitter.rs"),
            "unit",
            1,
            5,
            spaces=[
                make_rca_space(
                    "emit_giant",
                    "function",
                    2,
                    2,
                    cog=120,
                    cyc=100,
                    ploc=400,
                    nexits=25,
                    nargs_fn=9,
                    mi_vs=0.0,
                )
            ],
        )
        doc_proof_test = make_rca_space(
            str(alpha_src / "engine_proof_test.rs"),
            "unit",
            1,
            1,
            spaces=[],
        )
        rca_file = tmp / "rca.jsonl"
        rca_file.write_text(
            "\n".join(
                json.dumps(d)
                for d in (doc_alpha, doc_proof_test, doc_runtime, doc_beta)
            )
            + "\n",
            encoding="utf-8",
        )
        return rca_file

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_lenses_scopes_formats_and_determinism(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rca_a = self._build_fixture_repo(tmp)
            # Reversed order RCA file to verify byte-identical deterministic output.
            lines = rca_a.read_text(encoding="utf-8").splitlines()
            rca_b = tmp / "rca_rev.jsonl"
            rca_b.write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")

            # 1. --core excludes beta, keeps alpha + runtime/clif, strips inline #[cfg(test)], detects churn & proof test.
            res_core = self._run_cli(
                "--root", str(tmp), "--rca-json", str(rca_a), "--core", "--format", "json"
            )
            self.assertEqual(res_core.returncode, 0, res_core.stderr)
            payload = json.loads(res_core.stdout)
            fn_names = [f["name"] for f in payload["functions"]]
            self.assertEqual(fn_names, ["tangled", "rt_dispatch", "flat_dispatch"])
            self.assertNotIn("huge_inline_test", fn_names)
            self.assertEqual(payload["functions"][0]["commits"], 2)
            self.assertEqual(payload["functions"][0]["fix_commits"], 1)
            self.assertEqual(payload["functions"][0]["max_depth"], 5)
            self.assertTrue(payload["functions"][0]["has_proof_test"])
            self.assertEqual(
                {s["name"] for s in payload["structs"]},
                {"EngineState", "RuntimeState"},
            )
            # File fn_count on engine.rs excludes huge_inline_test (only 2 prod functions).
            engine_file = next(f for f in payload["files"] if f["file"] == "crates/alpha/src/engine.rs")
            self.assertEqual(engine_file["fn_count"], 2)
            self.assertEqual(engine_file["max_cognitive"], 60)

            # 1b. --crate runtime/clif resolves the runtime member cleanly.
            res_rt = self._run_cli(
                "--root", str(tmp), "--rca-json", str(rca_a), "--crate", "runtime/clif", "--format", "json"
            )
            self.assertEqual(res_rt.returncode, 0, res_rt.stderr)
            rt_payload = json.loads(res_rt.stdout)
            self.assertEqual([f["name"] for f in rt_payload["functions"]], ["rt_dispatch"])
            self.assertEqual(rt_payload["functions"][0]["commits"], 1)
            self.assertEqual([s["name"] for s in rt_payload["structs"]], ["RuntimeState"])

            # 1c. --include-tests retains inline #[cfg(test)] functions.
            res_inc = self._run_cli(
                "--root", str(tmp), "--rca-json", str(rca_a), "--crate", "alpha", "--include-tests", "--format", "json"
            )
            self.assertEqual(res_inc.returncode, 0, res_inc.stderr)
            inc_payload = json.loads(res_inc.stdout)
            self.assertIn("huge_inline_test", [f["name"] for f in inc_payload["functions"]])

            # 2. Byte-identical determinism regardless of RCA input order.
            res_rev = self._run_cli(
                "--root", str(tmp), "--rca-json", str(rca_b), "--core", "--format", "json"
            )
            self.assertEqual(res_rev.returncode, 0, res_rev.stderr)
            self.assertEqual(res_core.stdout, res_rev.stdout)

            # 3. Nesting lens ranks `tangled` above `flat_dispatch` (which has cog/cyc=0.4).
            res_nest = self._run_cli(
                "--root", str(tmp), "--rca-json", str(rca_a), "--core", "--lens", "nesting"
            )
            self.assertEqual(res_nest.returncode, 0, res_nest.stderr)
            self.assertIn("tangled", res_nest.stdout)
            self.assertNotIn("flat_dispatch", res_nest.stdout)

            # 4. --brief outputs Markdown review packet with recent commits & structs.
            res_md = self._run_cli(
                "--root", str(tmp), "--rca-json", str(rca_a), "--core", "--brief"
            )
            self.assertEqual(res_md.returncode, 0, res_md.stderr)
            self.assertIn("# Radix Hotspot Review Brief", res_md.stdout)
            self.assertIn("Fix tangled state bug in engine", res_md.stdout)
            self.assertIn("`EngineState`", res_md.stdout)

            # 5. State-machine and provability lenses work WITHOUT rust-code-analysis-cli or --rca-json.
            res_sm = self._run_cli(
                "--root", str(tmp), "--core", "--lens", "state-machine", "--no-git"
            )
            self.assertEqual(res_sm.returncode, 0, res_sm.stderr)
            self.assertIn("EngineState", res_sm.stdout)

            # Add an active state machine with torn-state + wildcard in beta to exercise provability CLI.
            (tmp / "crates" / "beta" / "src" / "machine.rs").write_text(
                "pub enum WorkerPhase { Idle, Busy, Done }\n"
                "pub struct WorkerMachine { phase: WorkerPhase, step: u32 }\n"
                "impl WorkerMachine {\n"
                "    pub fn step(&mut self, ok: Result<(), ()>) -> Result<(), ()> {\n"
                "        self.phase = WorkerPhase::Busy;\n"
                "        ok?;\n"
                "        self.step += 1;\n"
                "        match self.phase {\n"
                "            WorkerPhase::Idle => {},\n"
                "            WorkerPhase::Busy => { self.phase = WorkerPhase::Done; }\n"
                "            _ => {}\n"
                "        }\n"
                "        Ok(())\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
            res_prov = self._run_cli(
                "--root", str(tmp), "--crate", "beta", "--lens", "provability", "--no-git"
            )
            self.assertEqual(res_prov.returncode, 0, res_prov.stderr)
            self.assertIn("crates/beta/src/machine.rs", res_prov.stdout)
            self.assertIn("torn-state", res_prov.stdout)
            self.assertIn("unproved-machine", res_prov.stdout)

            res_prov_md = self._run_cli(
                "--root", str(tmp), "--crate", "beta", "--lens", "provability", "--brief", "--no-git"
            )
            self.assertEqual(res_prov_md.returncode, 0, res_prov_md.stderr)
            self.assertIn("## Provability / Anti-Proof Hotspots", res_prov_md.stdout)
            self.assertIn("Eliminate torn-state mutation risk in `step`", res_prov_md.stdout)

            res_prov_json = self._run_cli(
                "--root", str(tmp), "--crate", "beta", "--lens", "provability", "--format", "json", "--no-git"
            )
            self.assertEqual(res_prov_json.returncode, 0, res_prov_json.stderr)
            prov_payload = json.loads(res_prov_json.stdout)
            self.assertEqual(prov_payload["summary"]["provability_candidates"], 1)
            self.assertEqual(prov_payload["provability"][0]["torn_state_fns"], ["step"])
            (tmp / "crates" / "beta" / "src" / "machine.rs").unlink()

            # 6. All crates without --core includes beta's `emit_giant`.
            res_all = self._run_cli(
                "--root", str(tmp), "--rca-json", str(rca_a), "--lens", "all"
            )
            self.assertEqual(res_all.returncode, 0, res_all.stderr)
            self.assertIn("emit_giant", res_all.stdout)
            self.assertIn("tangled", res_all.stdout)
            self.assertIn("=== provability / anti-proof hotspots", res_all.stdout)

    def test_fail_closed_usage_and_missing_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bad_json = tmp / "corrupt.jsonl"
            bad_json.write_text('{"name": "ok.rs"}\n{not valid json\n', encoding="utf-8")
            non_obj_json = tmp / "array.jsonl"
            non_obj_json.write_text("[1, 2, 3]\n", encoding="utf-8")
            empty_json = tmp / "empty.jsonl"
            empty_json.write_text("\n", encoding="utf-8")
            unnamed_json = tmp / "unnamed.jsonl"
            unnamed_json.write_text('{"kind": "unit"}\n', encoding="utf-8")
            for bad_args in (
                ["--top", "0"],
                ["--min-cognitive", "-1"],
                ["--root", str(tmp), "--rca-json", str(tmp / "missing.jsonl")],
                ["--root", str(tmp), "--rca-json", str(bad_json), "--no-git"],
                ["--root", str(tmp), "--rca-json", str(non_obj_json), "--no-git"],
                ["--root", str(tmp), "--rca-json", str(empty_json), "--no-git"],
                ["--root", str(tmp), "--rca-json", str(unnamed_json), "--no-git"],
                ["--root", str(tmp), "--core", "--lens", "state-machine"],
                ["--root", str(tmp), "--crate", "does-not-exist", "--lens", "state-machine", "--no-git"],
                ["--root", str(tmp), "--path", "crates/does-not-exist", "--lens", "state-machine", "--no-git"],
            ):
                res = self._run_cli(*bad_args)
                self.assertEqual(res.returncode, 2, f"expected exit 2 for {bad_args}: {res.stderr}")
                self.assertNotIn("Traceback", res.stderr)

            # Empty intersection, duplicate RCA entries, partial/truncated RCA, and unmatched RCA fail closed.
            rca_a = self._build_fixture_repo(tmp)
            first_line = rca_a.read_text(encoding="utf-8").splitlines()[0]
            dup_json = tmp / "dup.jsonl"
            dup_json.write_text(first_line + "\n" + first_line + "\n", encoding="utf-8")
            partial_json = tmp / "partial.jsonl"
            # Only alpha/src/engine.rs is present; --core also requires runtime/clif/src/rt.rs.
            partial_json.write_text(first_line + "\n", encoding="utf-8")
            unmatched_json = tmp / "unmatched.jsonl"
            unmatched_json.write_text(
                json.dumps(make_rca_space("crates/other/src/lib.rs", "unit", 1, 1)) + "\n",
                encoding="utf-8",
            )
            for bad_scope in (
                ["--root", str(tmp), "--rca-json", str(rca_a), "--core", "--crate", "beta"],
                ["--root", str(tmp), "--rca-json", str(rca_a), "--crate", "alpha", "--exclude-crate", "alpha"],
                ["--root", str(tmp), "--rca-json", str(dup_json), "--crate", "alpha"],
                ["--root", str(tmp), "--rca-json", str(partial_json), "--core"],
                ["--root", str(tmp), "--rca-json", str(unmatched_json), "--crate", "alpha"],
            ):
                res = self._run_cli(*bad_scope)
                self.assertEqual(res.returncode, 2, f"expected exit 2 for {bad_scope}: {res.stderr}")
                self.assertNotIn("Traceback", res.stderr)


if __name__ == "__main__":
    unittest.main()
