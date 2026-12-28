#![cfg(feature = "private-tests")]
//! Tests for HIR-to-MIR lowering.
//!
//! Coverage-law W3-C: split with section headers, edge siblings,
//! and tightened assertions.
//!
//! Section map:
//!   A — Function shells, params, locals, entry prefix
//!   B — Constants, literals, return values
//!   C — Matrix / vector / tensor operations
//!   D — Control flow: si, elige, dum, fac/cape, rumpe/perge, itera
//!   E — Discerne & enum variant operations (moved to lower/discerne_test.rs)
//!   F — Failable functions & error handlers
//!   G — Direct calls, intrinsics, methods
//!   H — Aggregate construction (struct, array, map, set, tensor)
//!   I — Collection runtime methods
//!   J — Closures, callable values, captured environments
//!   K — Generic monomorphization & explicit type args
//!   L — Builder-level unit tests (manual HIR construction)
//!   M — Shader stage identity (compute / vertex / fragment)

use super::*;
use crate::codegen::Target;
use crate::driver::AnalyzedModule;
use crate::driver::{AnalyzeRequest, Config, ModuleCompileRequest, ModuleImportContract, Session};
use crate::hir::HirId;
use crate::mir::type_contains_param;
use crate::mir::validate_program;
use std::path::PathBuf;

fn la_config() -> Config {
    Config::default().with_latin_locale()
}

fn analyze(source: &str) -> AnalyzedModule {
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()).expect("analysis succeeds")
}

fn assert_stage_annotation_requires_contract(source: &str) {
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let Err(errors) = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()) else {
        panic!("unbound graphics annotation must fail analysis")
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::AnnotatioUnknownContract)),
        "expected unknown-contract diagnostic, got {errors:?}"
    );
}

fn dump_source(source: &str) -> String {
    let unit = analyze(source);
    dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds")
}

#[test]
fn list_sum_checked_store_clif_object_has_wide_trap() {
    for (fixture, suffix) in [
        (
            include_str!("../../../../corpus/behavior/lista/a-list-sum-at-the-cap-is-a-checked-store/main.fab"),
            " does not fit in `i64` (declaration of `s`)",
        ),
        (
            include_str!("../../../../corpus/behavior/lista/a-list-sum-overflow-at-assignment/main.fab"),
            " does not fit in `i64` (assignment to `s`)",
        ),
    ] {
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stderr")
            .unwrap()
            .0;
        let session = Session::new(la_config().with_target(Target::MirClif));
        let result = crate::driver::compile(&session, "test.fab", source, ModuleCompileRequest::default());
        assert!(result.success(), "{:?}", result.diagnostics);
        let Some(crate::Output::ClifObject(object)) = result.output else {
            panic!("no object")
        };
        for name in [
            "__faber_clif_v1_list_sum_wide",
            "__faber_clif_v1_trap_store_wide",
            suffix,
        ] {
            assert!(
                object
                    .bytes
                    .windows(name.len())
                    .any(|w| w == name.as_bytes()),
                "missing {name}"
            );
        }
    }
}

#[test]
fn list_sum_checked_stores_execute_clif_jit() {
    const CHILD: &str = "RADIX_LIST_SUM_STORE_CHILD";
    let cases = [
        (
            include_str!("../../../../corpus/behavior/lista/a-list-sum-overflow-at-assignment/main.fab"),
            Some("9223372036854775808 does not fit in `i64` (assignment to `s`)"),
        ),
        (
            include_str!("../../../../corpus/behavior/lista/a-list-sum-at-the-cap-is-a-checked-store/main.fab"),
            Some("18446744073709551614 does not fit in `i64` (declaration of `s`)"),
        ),
        (
            include_str!("../../../../corpus/behavior/lista/runner-sums-empty-numerus-lista/main.fab"),
            None,
        ),
    ];
    if let Some(index) = std::env::var_os(CHILD) {
        let index: usize = index.to_str().unwrap().parse().unwrap();
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            la_config()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = crate::driver::compile(&session, "test.fab", cases[index].0, ModuleCompileRequest::default());
        assert!(result.success(), "{:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("no JIT image")
        };
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    for (index, (_, expected)) in cases.iter().enumerate() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "mir::lower::tests::list_sum_checked_stores_execute_clif_jit",
                "--nocapture",
            ])
            .env(CHILD, index.to_string())
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        if let Some(expected) = expected {
            assert_eq!(output.status.code(), Some(70), "{output:?}");
            assert!(stderr.contains(expected), "{stderr}");
        } else {
            assert!(output.status.success(), "{output:?}");
            assert!(stderr.is_empty(), "{stderr}");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(stdout.lines().any(|line| line == "0"), "{stdout}");
        }
    }
}

#[test]
fn air_rank1_tensor_iteration_lowers_and_compiles_for_clif() {
    let source = r#"
@ radix { lane = "air" }
fn tensor_sum(tf32[4] x) → f32 {
    mut f32 total ← 0.0
    for from x let value {
        total ← total + value
    }
    return total
}
"#;
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit = crate::driver::analyze_source(&session, "air-rank1.fab", source, AnalyzeRequest::default())
        .expect("AIR rank-1 source analysis succeeds");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("AIR rank-1 iteration lowers to validated MIR");
    let gathers = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorGet)
            )
        })
        .count();
    assert_eq!(gathers, 4, "each statically unrolled lane reads one tensor element");
    let result = crate::driver::compile_analyzed(&session, "air-rank1.fab", source, unit);
    assert!(result.success(), "CLIF compilation failed: {:?}", result.diagnostics);
    assert!(
        matches!(result.output, Some(crate::Output::ClifObject(_))),
        "expected a CLIF object for the declaration-only AIR function"
    );
}

#[test]
fn lowers_decimal_ordering_on_the_shared_scaled_carrier() {
    let dump = dump_source(
        r"
functio maior(d64 a, d64 b) → bivalens {
    redde a ≻ b
}
",
    );
    assert_eq!(
        dump.matches("runtime convert runtime").count(),
        0,
        "same-width decimals compare with no conversion:\n{dump}"
    );
    assert!(
        dump.contains(" > "),
        "comparison must remain a primitive MIR ordering op:\n{dump}"
    );
}

#[test]
fn lowers_decimal_integer_ordering_at_the_d64_scaled_carrier() {
    let dump = dump_source(
        r"
functio maior(d64 a, signatus n) → bivalens {
    redde a ≻ n
}
",
    );
    // Ruling 22: a decimal beside a non-constant integer compares by exact
    // value; neither operand is converted (a conversion could trap).
    assert_eq!(
        dump.matches("runtime convert runtime").count(),
        0,
        "decimal and integer operands must not be joined:\n{dump}"
    );
    assert!(
        dump.contains(" > "),
        "comparison must stay a primitive MIR ordering op:\n{dump}"
    );
}

#[test]
fn lowers_decimal_equality_on_the_shared_scaled_carrier() {
    let dump = dump_source(
        r"
functio aequalis(d64 a, d64 b) → bivalens {
    redde a ≅ b
}
",
    );
    assert_eq!(
        dump.matches("runtime convert runtime").count(),
        0,
        "same-width decimals compare with no conversion:\n{dump}"
    );
    assert!(
        dump.contains(" =="),
        "comparison must remain a primitive MIR equality op:\n{dump}"
    );
}

#[test]
fn lowers_decimal_literal_text_to_the_exact_carrier_across_mir() {
    // prior work: the original digit text — not the f64 re-derivation —
    // must decide the MIR constant. 92233720368.54775807 × 10⁸ is exactly
    // i64::MAX; a carrier derived from the rounded f64 leaves the width.
    let dump = dump_source(
        r"
functio exacta() → d64 {
    sit d64 x ← 92233720368.54775807
    redde x
}
",
    );
    assert!(
        dump.contains("const signed 9223372036854775807"),
        "the exact scaled carrier must reach MIR:\n{dump}"
    );
    assert!(
        !dump.contains("const float"),
        "no float constant may intermediate on the decimal path:\n{dump}"
    );
}

#[test]
fn lowers_decimal_fuzzy_equality_on_the_d64_scaled_carrier() {
    let dump = dump_source(
        r"
functio aequalis(d64 a, d64 b) → bivalens {
    redde a ≈ b
}
",
    );
    assert_eq!(
        dump.matches("runtime convert runtime").count(),
        0,
        "same-width fuzzy equality needs no conversion:\n{dump}"
    );
}

#[test]
fn queue_and_stack_methods_lower_to_core_collection_walkers() {
    let queue = dump_source(
        r"incipit {
    varia queue<signatus> q ← vacua
    q.appende(1)
    sit signatus ∪ nihil item ← q.decapita()
    sit signatus size ← q.longitudo()
    nota item
    nota size
}",
    );
    assert!(queue.contains("runtime collection append"), "missing queue push MIR: {queue}");
    assert!(
        queue.contains("runtime collection remove_first"),
        "missing queue pop MIR: {queue}"
    );
    assert!(queue.contains("runtime collection length"), "missing queue length MIR: {queue}");

    let stack = dump_source(
        r#"incipit {
    varia stack<textus> s ← vacua
    s.appende("top")
    sit textus ∪ nihil item ← s.detrahe()
    nota item
}"#,
    );
    assert!(stack.contains("runtime collection append"), "missing stack push MIR: {stack}");
    assert!(
        stack.contains("runtime collection remove_last"),
        "missing stack pop MIR: {stack}"
    );
}

/// Return the body text of the first `bb0:` block in a MIR dump.
///
/// WHY: breakable-block CFG bugs seal the entry block with `unreachable` while
/// still emitting stray `goto bb` edges elsewhere. Asserting on the entry block
/// specifically catches regressions that whole-dump `contains` checks hide.
fn first_block_body(dump: &str) -> String {
    let start = dump.find("bb0:").expect("dump has an entry block");
    let body_start = start + "bb0:".len();
    let end = dump[body_start..]
        .find("\n  bb")
        .or_else(|| dump[body_start..].find("\n}"))
        .map_or(dump.len(), |offset| body_start + offset);
    dump[body_start..end].to_owned()
}

fn unsupported_range_expr(numerus: crate::semantic::TypeId, span: crate::lexer::Span, first_id: u32) -> HirExpression {
    // A `verte` with aggregate entries onto a scalar type is declined by MIR lowering.
    let literal = |offset: u32, value: u64| HirExpression {
        id: HirId(first_id + offset),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(numerus),
        span,
    };
    HirExpression {
        id: HirId(first_id),
        kind: HirExpressionKind::Ascribe {
            source: Box::new(literal(1, 5)),
            target: numerus,
            entries: Some(Vec::new()),
        },
        ty: Some(numerus),
        span,
    }
}

// ===========================================================================
// Section A: Function shells, params, locals, entry prefix
// ===========================================================================

fn count_occurrences(haystack: &str, needle: &str) -> usize {
    haystack.matches(needle).count()
}

#[path = "device_catch_lower_test.rs"]
mod device_catch_lower_test;
#[path = "lower/discerne_test.rs"]
mod discerne_tests;
#[path = "lower_tuple_sort_test.rs"]
mod lower_tuple_sort_test;

#[path = "closure_migration_test.rs"]
mod closure_migration_test;

#[path = "routed_u32_test.rs"]
mod routed_u32_test;

#[path = "lower_shells_test.rs"]
mod lower_shells_test;

#[path = "lower_aggregates_test.rs"]
mod lower_aggregates_test;

#[path = "lower_collections_test.rs"]
mod lower_collections_test;

#[path = "lower_generics_test.rs"]
mod lower_generics_test;

#[path = "lower_stage_async_test.rs"]
mod lower_stage_async_test;

#[path = "lower_regressions_test.rs"]
mod lower_regressions_test;
