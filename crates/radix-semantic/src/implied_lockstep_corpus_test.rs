//! Parse proofs for the implied-range lockstep concept case under the live `en` pack.
//!
//! The regression report named PARSE022 `block_absent` on the joined
//! `with` binder over implied and explicit ranges; these tests pin the exact
//! corpus source against the real locale pack.

use radix_lexer::lex_with_locale_pack;
use radix_parser::{ParseResult, parse};
use radix_syntax::{ExprKind, ForMode, IfBody, StmtKind};

use crate::locale::{LocalePack, workspace_locale_pack_path};

const LOCKSTEP_CASE: &str =
    include_str!("../../../corpus/reference/concept/range-head-sugar-en/mir-implied-lockstep.fab");

fn parse_case_fixture() -> ParseResult {
    parse_fixture(LOCKSTEP_CASE)
}

fn parse_fixture(fixture: &str) -> ParseResult {
    let source = fixture
        .split_once("+++ faber\n")
        .expect("faber section")
        .1
        .split_once("\n+++ text stdout")
        .expect("source section end")
        .0;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load en pack");
    parse(lex_with_locale_pack(source, &pack))
}

#[test]
fn aligned_versus_product_corpus_preserves_head_structure() {
    let fixture = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/aligned-versus-product.fab"
    );
    let result = parse_fixture(fixture);
    assert!(result.success(), "case parse errors: {:?}", result.errors);
    let program = result.program.as_ref().expect("parsed program");
    let entry = program
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            StmtKind::Entry(entry) => Some(entry),
            _ => None,
        })
        .expect("entry");
    let IfBody::Block(body) = &entry.body else {
        panic!("entry block")
    };
    let loops: Vec<_> = body
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            StmtKind::For(loop_stmt) => Some(loop_stmt),
            _ => None,
        })
        .collect();
    assert_eq!(loops.len(), 2);
    assert_eq!(loops[0].clauses.len(), 1);
    assert_eq!(loops[0].clauses[0].sources.len(), 2);
    assert_eq!(loops[1].clauses.len(), 2);
    assert!(
        loops[1]
            .clauses
            .iter()
            .all(|clause| clause.sources.len() == 1)
    );
}

#[test]
fn implied_lockstep_concept_case_parses_under_the_live_en_pack() {
    let result = parse_case_fixture();
    assert!(result.success(), "case parse errors: {:?}", result.errors);
}

#[test]
fn implied_lockstep_heads_keep_two_sources_and_two_binders() {
    let result = parse_case_fixture();
    let program = result.program.as_ref().expect("parsed program");
    let mut loops = Vec::new();
    for statement in &program.statements {
        let StmtKind::Entry(entry) = &statement.kind else {
            continue;
        };
        let IfBody::Block(body_block) = &entry.body else {
            continue;
        };
        for inner in &body_block.statements {
            let StmtKind::For(loop_stmt) = &inner.kind else {
                continue;
            };
            loops.push(loop_stmt);
        }
    }
    for loop_stmt in &loops {
        assert_eq!(loop_stmt.clauses.len(), 1, "one clause per loop");
        let clause = &loop_stmt.clauses[0];
        assert!(matches!(clause.mode, ForMode::Range));
        assert_eq!(clause.sources.len(), 2, "joined `with` sources");
        for source in &clause.sources {
            assert!(
                matches!(source.kind, ExprKind::Range(_)),
                "every lockstep source is a range"
            );
        }
        assert_eq!(loop_stmt.bindings.len(), 1);
        assert_eq!(loop_stmt.bindings[0].len(), 2, "one binder per source");
    }
    assert_eq!(loops.len(), 11, "the case walks eleven joined heads");
}

#[test]
fn range_lockstep_reject_cases_keep_e0924_after_dynamic_admission() {
    for fixture in [
        include_str!("../../../corpus/reference/reject/itera/range-lockstep-decline.fab"),
        include_str!(
            "../../../corpus/reference/reject/itera/range-lockstep-full-width-mismatch.fab"
        ),
        include_str!(
            "../../../corpus/reference/reject/itera/range-lockstep-mixed-head-decline.fab"
        ),
        include_str!(
            "../../../corpus/reference/reject/itera/lockstep-parametric-length-decline.fab"
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        for target in [radix_target::Target::MirClif, radix_target::Target::HirRust] {
            let mut config = crate::PassConfig::for_target(target);
            config.locale_pack =
                Some(LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap());
            let result = crate::test_support::analyze_source_with_config(source, config);
            assert!(
                result.diagnostics.iter().any(|d| d.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)),
                "{target:?}: {:?}",
                result.diagnostics
            );
        }
    }
}

#[test]
fn mixed_list_range_reject_fixtures_report_e0924_lengths() {
    for (locale, fixture, pairs) in [
        (
            "en",
            include_str!(
                "../../../corpus/reference/reject/itera/range-lockstep-mixed-list-decline.fab"
            ),
            vec![(3u64, 0u64), (1u64, 3u64)],
        ),
        (
            "la",
            include_str!(
                "../../../corpus/reference/reject/itera/range-lockstep-mixed-list-decline-la.fab"
            ),
            vec![(3u64, 0u64)],
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        for target in [radix_target::Target::MirClif, radix_target::Target::HirRust] {
            let mut config = crate::PassConfig::for_target(target);
            config.locale_pack =
                Some(LocalePack::from_toml_path(workspace_locale_pack_path(locale)).unwrap());
            let result = crate::test_support::analyze_source_with_config(source, config);
            let mismatches: Vec<_> = result
                .diagnostics
                .iter()
                .filter(|d| {
                    d.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)
                })
                .collect();
            assert_eq!(
                mismatches.len(),
                pairs.len(),
                "{locale} {target:?}: {:?}",
                result.diagnostics
            );
            for (diagnostic, (expected, actual)) in mismatches.iter().zip(pairs.clone()) {
                for (name, value) in [("expected", expected), ("actual", actual)] {
                    assert!(
                        diagnostic
                            .args
                            .iter()
                            .any(|arg| arg.name == name && arg.value == value.to_string()),
                        "{locale} {target:?}: {:?}",
                        diagnostic.args
                    );
                }
            }
        }
    }
}

#[test]
fn tensor_lockstep_reject_fixtures_report_independence_reasons() {
    for (fixture, reason, expected) in [
        (
            include_str!(
                "../../../corpus/reference/reject/itera/lockstep-tensor-alias-decline.fab"
            ),
            "source_alias",
            2,
        ),
        (
            include_str!(
                "../../../corpus/reference/reject/itera/lockstep-tensor-neighbour-read-decline.fab"
            ),
            "written_storage_neighbor_read",
            1,
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        for target in [radix_target::Target::MirClif, radix_target::Target::HirRust] {
            let mut config = crate::PassConfig::for_target(target);
            config.locale_pack =
                Some(LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap());
            let result = crate::test_support::analyze_source_with_config(source, config);
            let matching = result
                .diagnostics
                .iter()
                .filter(|d| {
                    d.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)
                        && d.args
                            .iter()
                            .any(|arg| arg.name == "reason" && arg.value == reason)
                })
                .count();
            assert_eq!(matching, expected, "{target:?}: {:?}", result.diagnostics);
        }
    }
}

#[test]
fn implied_lockstep_reject_fixtures_report_length_arguments() {
    for (locale, fixture, expected, actual) in [
        (
            "en",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/invalid-lockstep-empty-mismatch.fab"
            ),
            "0",
            "3",
        ),
        (
            "la",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-la/invalid-lockstep-empty-first.fab"
            ),
            "0",
            "3",
        ),
        (
            "la",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-la/invalid-lockstep-empty-later.fab"
            ),
            "2",
            "0",
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        for target in [radix_target::Target::MirClif, radix_target::Target::HirRust] {
            let mut config = crate::PassConfig::for_target(target);
            config.locale_pack =
                Some(LocalePack::from_toml_path(workspace_locale_pack_path(locale)).unwrap());
            let result = crate::test_support::analyze_source_with_config(source, config);
            let error = result
                .diagnostics
                .iter()
                .find(|d| {
                    d.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch)
                })
                .expect("E0924");
            let args: Vec<_> = error
                .args
                .iter()
                .map(|arg| (arg.name, arg.value.as_str()))
                .collect();
            assert_eq!(
                args,
                [("expected", expected), ("actual", actual)],
                "{locale} {target:?}"
            );
        }
    }
}
