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
functio maior(d64 a, numerus n) → bivalens {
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
    // need: the original digit text — not the f64 re-derivation —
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
        dump.contains("const int 9223372036854775807"),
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
    varia queue<numerus> q ← vacua
    q.appende(1)
    sit numerus ∪ nihil item ← q.decapita()
    sit numerus size ← q.longitudo()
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

#[test]
fn lowers_empty_function_shell_to_mir_dump() {
    let dump = dump_source("functio saluta() {}");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  bb0:
    return
}
"
    );
}

// ===========================================================================
// Section B: Constants, literals, return values
// ===========================================================================

#[test]
fn lowers_top_level_static_as_entry_prefix_local() {
    // The top-level constant is `generis` (a static, D5.8-D5.9) or, since
    // st1, a top-level `fixum T X = e`; both spellings carry the same HIR
    // constant. MIR entry lowering (`mir/lower.rs::lower_entry`) lowers every
    // top-level `HirItemKind::Constant` item as a local prefixed onto the
    // entry function; there is no separate MIR-level static/global
    // representation.
    let dump = dump_source(
        r"
fixum numerus age = 25

incipit {
    nota age
}
",
    );

    assert!(dump.contains("let _0: ty#1"));
    assert!(dump.contains("_0 = const int 25: ty#1"));
    assert!(dump.contains("runtime diagnostic nota(_0)"));
    assert!(!dump.contains("top-level const"));
}

#[test]
fn top_level_const_constant_lowers_like_the_static_including_the_hole() {
    // st1 R1/R2: `fixum T X = e` and `fixum _ X = e` at top level are the
    // same constant the `generis` spelling names; `_` infers the type.
    let static_dump = dump_source("fixum numerus age = 25\n\nincipit {\n    nota age\n}\n");
    for spelling in ["fixum numerus age = 25", "fixum _ age = 25"] {
        let dump = dump_source(&format!("{spelling}\n\nincipit {{\n    nota age\n}}\n"));
        assert_eq!(dump, static_dump, "{spelling}");
    }
}

#[test]
fn lowers_top_level_static_paths_inside_functions() {
    // D5.7 retired top-level `fixum`; the top-level equivalent is `generis`.
    let dump = dump_source(
        r"
fixum numerus answer = 42

functio readAnswer() → numerus {
    redde answer
}
",
    );

    assert!(dump.contains("let _0: ty#1"));
    assert!(dump.contains("_0 = const int 42: ty#1"));
    assert!(dump.contains("return _0"));
    assert!(!dump.contains("path that does not resolve to a local value"));
}

#[test]
fn top_level_conversion_init_rejects_as_top_level_binding() {
    // Used to prove: an item-scope `↤` conversion-directed initializer
    // lowers through the shared conversion owner exactly once. D5.7 retired
    // top-level `fixum`/`varia` (SEM062); `generis` statics accept only a
    // compile-time-evaluable `=` initializer (D5.9), which `↤` (a runtime
    // conversion) can never be — `generis`'s own grammar only accepts `=`.
    // There is no static equivalent for this fixture; assert the rejection.
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let source = r#"
sit numerus answer ↤ "42"

incipit {
    nota answer
}
"#;
    let Err(errors) = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()) else {
        panic!("item-scope ↤ init must fail closed at analysis (SEM062)")
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::TopLevelBinding)),
        "expected TopLevelBinding rejection: {:?}",
        errors.iter().map(|e| e.diagnostic_id).collect::<Vec<_>>()
    );
}

#[test]
fn lowers_atomic_methods_to_dedicated_mir_intrinsics() {
    let dump = dump_source(
        r"
functio atomic_ops(varia atomic<i32> cell, i32 value) → bivalens {
    sit i32 loaded ← cell.load()
    cell.store(value)
    sit i32 old ← cell.exchange(loaded)
    redde cell.compare_exchange(old, value)
}
",
    );

    assert!(dump.contains("runtime atomic load(_0)"));
    assert!(dump.contains("runtime atomic store(_0, _1)"));
    assert!(dump.contains("runtime atomic exchange(_0, _2)"));
    assert!(dump.contains("runtime atomic compare_exchange(_0, _3, _1)"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_function_params_into_mir_params() {
    let dump = dump_source("functio saluta(textus nomen, numerus aetas) {}");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  params:
    _0: ty#0
    _1: ty#1
  locals:
    let _0: ty#0
    let _1: ty#1
  bb0:
    return
}
"
    );
}

#[test]
fn lowers_function_params_as_mir_locals() {
    let unit = analyze("functio saluta(textus nomen, numerus aetas) {}");
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("MIR lowering succeeds");
    let function = &program.functions[0];

    assert_eq!(function.params.len(), 2);
    assert_eq!(function.locals.len(), 2);
    assert_eq!(function.params[0].local, function.locals[0].id);
    assert_eq!(function.params[1].local, function.locals[1].id);
    assert!(!function.locals[0].mutable);
    assert!(!function.locals[1].mutable);
}

#[test]
fn scalar_mut_param_preserves_in_mode_through_mir_lowering() {
    let source = r#"
functio duplica(varia numerus value) → vacuum {
    value ← value * 2
}

incipit {
    nota "mutabile"
    varia numerus value ← 3
    duplica(varia value)
    nota value
    nota "salve"
}
"#;
    let unit = analyze(source);
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("MIR lowering succeeds");
    let function = &program.functions[0];

    assert_eq!(function.params[0].mode, MirParamMode::MutRef);
    assert!(function.locals[0].mutable, "in parameter must be writable in MIR");
    assert!(function.blocks[0].statements.iter().any(|statement| {
        matches!(
            &statement.kind,
            MirStatementKind::Assign { place, .. } if *place == MirPlace::local(function.params[0].local)
        )
    }));
}

#[cfg(feature = "interpreter")]
#[test]
fn scalar_mut_param_write_is_visible_to_the_caller() {
    let source = r#"
functio duplica(varia numerus value) → vacuum {
    value ← value * 2
}

incipit {
    nota "mutabile"
    varia numerus value ← 3
    duplica(varia value)
    nota value
    nota "salve"
}
"#;
    let mut host = crate::mir::BufferHost::default();
    crate::mir::run_source(
        &Session::new(la_config().with_target(Target::HirTypeScript)),
        "scalar-mut-param.fab",
        source,
        &mut host,
    )
    .unwrap_or_else(|error| panic!("MIR runner proof should execute: {error:?}"));
    assert_eq!(host.stdout_lines, ["mutabile", "6", "salve"]);
}

// ===========================================================================
// Section C: Matrix / vector / tensor operations
// ===========================================================================

#[test]
fn lowers_matrix_elementwise_method_to_matrix_cells() {
    let dump = dump_source(
        r"
functio matrix_ops(matrix<f32, [2, 2]> a, matrix<f32, [2, 2]> b) → matrix<f32, [2, 2]> {
    redde a.addita(b)
}
",
    );

    assert!(dump.contains("_0.cell0_0 + _1.cell0_0"), "{dump}");
    assert!(dump.contains("_0.cell0_1 + _1.cell0_1"), "{dump}");
    assert!(dump.contains("_0.cell1_0 + _1.cell1_0"), "{dump}");
    assert!(dump.contains("_0.cell1_1 + _1.cell1_1"), "{dump}");
    assert!(dump.contains("construct matrix"), "{dump}");
    assert!(!dump.contains("matrix method before MIR lowering"), "{dump}");
}

#[test]
fn lowers_matrix_matmul_to_cell_mul_add() {
    let dump = dump_source(
        r"
functio product(matrix<f32, [2, 2]> a, matrix<f32, [2, 2]> b) → matrix<f32, [2, 2]> {
    redde a.matmul(b)
}
",
    );

    assert!(dump.contains("_0.cell0_0 * _1.cell0_0"), "{dump}");
    assert!(dump.contains("_0.cell0_1 * _1.cell1_0"), "{dump}");
    assert!(dump.contains("construct matrix"), "{dump}");
    assert!(!dump.contains("matrix method before MIR lowering"), "{dump}");
}

#[test]
fn lowers_matrix_apply_to_cell_lane_mul_add() {
    let dump = dump_source(
        r"
functio apply(matrix<f32, [2, 2]> m, vector<f32, magnitudo 2> v) → vector<f32, magnitudo 2> {
    redde m.applica(v)
}
",
    );

    assert!(dump.contains("_0.cell0_0 * _1.lane0"), "{dump}");
    assert!(dump.contains("_0.cell0_1 * _1.lane1"), "{dump}");
    assert!(dump.contains("construct vector"), "{dump}");
    assert!(!dump.contains("matrix method before MIR lowering"), "{dump}");
}

#[test]
fn lowers_matrix_transpose_to_cell_permutation() {
    let dump = dump_source(
        r"
functio swap(matrix<f32, [2, 2]> m) → matrix<f32, [2, 2]> {
    redde m.transpose()
}
",
    );

    assert!(dump.contains("construct matrix"), "{dump}");
    assert!(dump.contains("_0.cell0_1"), "{dump}");
    assert!(dump.contains("_0.cell1_0"), "{dump}");
    assert!(!dump.contains('*'), "transpose is a pure permutation, no arithmetic\n{dump}");
    assert!(!dump.contains("matrix method before MIR lowering"), "{dump}");
}

#[test]
fn lowers_matrix_transpose_non_square_swaps_shape() {
    let dump = dump_source(
        r"
functio swap(matrix<f32, [2, 3]> m) → matrix<f32, [3, 2]> {
    redde m.transpose()
}
",
    );

    // Result [3, 2]: row-major fields visit receiver cells column-major.
    assert!(dump.contains("construct matrix"), "{dump}");
    assert!(
        dump.contains("[_0.cell0_0, _0.cell1_0, _0.cell0_1, _0.cell1_1, _0.cell0_2, _0.cell1_2]"),
        "transpose [2,3]→[3,2] must permute receiver cells column-major\n{dump}"
    );
    assert!(!dump.contains("matrix method before MIR lowering"), "{dump}");
}

#[test]
fn lowers_vector_norma_to_sqrt_of_dot() {
    // R-W3-lane (wave3 residual C-1): assert the full sum-of-squares structure.
    // The prior `contains(".lane0")` OR-fallback was near-vacuous for any vector dump.
    let dump = dump_source(
        r"
functio length(vector<f32, magnitudo 3> v) → f32 {
    redde v.norm()
}
",
    );
    assert!(dump.contains("sqrt"), "norm must lower through sqrt\n{dump}");
    assert!(
        dump.contains("_0.lane0 * _0.lane0"),
        "norm must square lane0 for dot(v,v)\n{dump}"
    );
    assert!(
        dump.contains("_0.lane1 * _0.lane1"),
        "norm must square lane1 for vector<f32,magnitudo 3>\n{dump}"
    );
    assert!(
        dump.contains("_0.lane2 * _0.lane2"),
        "norm must square lane2 for vector<f32,magnitudo 3>\n{dump}"
    );
}

#[test]
fn lowers_matrix_invert_2x2_to_det_and_option() {
    let dump = dump_source(
        r"
functio inv(matrix<f32, [2, 2]> m) → matrix<f32, [2, 2]> ∪ nihil {
    redde m.inversa()
}
",
    );
    assert!(
        dump.contains("construct matrix"),
        "inversa must build a matrix in the some arm\n{dump}"
    );
    assert!(dump.contains("some("), "inversa must wrap the matrix in option some\n{dump}");
    assert!(
        dump.contains("none"),
        "inversa must produce option none for singular input\n{dump}"
    );
}

#[test]
fn lowers_matrix_materialize_from_nested_list() {
    let dump = dump_source(
        r"
functio identitas() → matrix<f32, [2, 2]> {
    redde [[1.0, 0.0], [0.0, 1.0]] ↦ matrix<f32, [2, 2]>
}
",
    );

    assert!(dump.contains("construct matrix"), "{dump}");
    assert!(dump.contains("const float 1.0") || dump.contains("const float 1"), "{dump}");
}

#[test]
fn lowers_explicit_no_value_return_as_trivial_return() {
    let dump = dump_source("functio saluta() → vacuum { redde }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  bb0:
    return
}
"
    );
}

#[test]
fn gpu_builtin_call_never_reaches_mir_lowering() {
    // A thread-id builtin is a raw lane id (gpu-reset rule 12.5): user source
    // that calls one is rejected at check time, so HIR-to-MIR lowering only
    // sees builtin reads the compiler binds itself (lane parameters).
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let errors = crate::driver::analyze_source(
        &session,
        "test.fab",
        r"
@ nucleum
functio index() → u32 {
    redde global_invocation_x()
}
",
        AnalyzeRequest::default(),
    )
    .err()
    .expect("a user-written thread-id call is rejected");

    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::KernelRawLaneId)),
        "{errors:?}"
    );
}

#[test]
fn lowers_primitive_constants_and_explicit_return() {
    let dump = dump_source(
        r#"functio constantes() → bivalens {
  varia textus t ← "salve"
  varia fractus f ← 1.5
  varia bivalens b ← verum
  redde b
}"#,
    );

    assert_eq!(
        dump,
        // `varia` (Batch E) and `verum` (Batch C) are tokenless, so they are
        // interned as identifiers and shift the string constant's symbol
        // index (sym#6 rather than sym#4).
        "\
function f0 -> ty#3 {
  locals:
    var _0: ty#0
    var _1: ty#2
    var _2: ty#3
  bb0:
    _0 = const string sym#6: ty#0
    _1 = const float 1.5: ty#2
    _2 = const bool true: ty#3
    return _2
}
"
    );
}

#[test]
fn lowers_empty_to_empty_collection_aggregates() {
    let dump = dump_source(
        r"functio inanes() → numerus {
  sit lista<numerus> numeri ← vacua
  sit tabula<textus, numerus> pondera ← vacua
  sit copia<textus> nomina ← vacua
  redde 0
}",
    );

    assert!(dump.contains("construct array:"));
    assert!(dump.contains("construct map:"));
    assert!(dump.contains("construct set:"));
    assert!(dump.contains("[]"));
    assert!(dump.contains("{}"));
}

#[test]
fn lowers_tensor_empty_to_rank_zero_aggregate() {
    let dump = dump_source(
        r"functio empty_tensor() → numerus {
  sit tensor<f32, []> grid ← vacua
  redde 0
}",
    );

    assert!(dump.contains("construct tensor:"));
}

#[test]
fn lowers_class_method_calls_with_explicit_receiver_param() {
    let dump = dump_source(
        r"genus Capsa {
  varia numerus n = 1
  functio value() → numerus { redde ego.n }
}

incipit {
  sit _ c ← Capsa { n = 4 }
  nota c.value()
}",
    );

    assert!(dump.contains("function f0 -> ty#1 {\n  params:\n    _0:"));
    assert!(dump.contains("return _0.sym#"));
    assert!(dump.contains("%1 = call def#"));
    assert!(dump.contains("runtime diagnostic nota(%1)"));
}

#[test]
fn lowers_non_nullable_coalesce_without_requiring_nullable_lhs() {
    let dump = dump_source(
        r"incipit {
  sit _ zero ← 0
  nota zero vel 999
}",
    );

    assert!(dump.contains("option coalesce("));
    assert!(dump.contains("runtime diagnostic nota("));
}

#[test]
fn lowers_coalesce_with_effectful_fallback_to_a_nil_branch() {
    // Operator ruling 2026-09-24: `vel` short-circuits like `et`/`aut` — the
    // fallback runs only when the left operand is `nihil`, so an effectful
    // fallback must lower into its own block behind a nil check.
    let dump = dump_source(
        r"
functio forte() → numerus ∪ nihil { redde nulla }
functio latus() → numerus {
    nota 1
    redde 9
}
incipit {
  sit numerus x ← forte() vel latus()
  nota x
}",
    );
    let entry = dump.split("function f2").nth(1).unwrap_or_default();
    assert!(!entry.contains("option coalesce("), "{entry}");
    assert!(entry.contains("= is_nil %"), "{entry}");
    assert!(entry.contains("option unwrap_assume("), "{entry}");
    let calls: Vec<usize> = entry
        .lines()
        .enumerate()
        .filter(|(_, l)| l.contains("= call def#"))
        .map(|(i, _)| i)
        .collect();
    let branch_line = entry
        .lines()
        .position(|l| l.trim_start().starts_with("branch "));
    assert_eq!(calls.len(), 2, "{entry}");
    assert!(
        branch_line.is_some_and(|b| calls[0] < b && b < calls[1]),
        "fallback call must sit behind the nil branch:\n{entry}"
    );
}

#[test]
fn lowers_coalesce_with_literal_fallback_as_single_option_op() {
    let dump = dump_source(r#"functio maybe(textus ∪ nihil name) → textus { redde name vel "ignotus" }"#);
    assert!(dump.contains("option coalesce(_0, const string sym#"), "{dump}");
    assert!(!dump.contains("branch "), "{dump}");
}

#[test]
fn lowers_optional_chain_on_known_present_base() {
    let dump = dump_source(
        r#"genus Address {
  varia textus city
}

genus User {
  varia textus name
  varia Address address sponte
}

incipit {
  sit _ alice ← User { name = "Alice", address = Address { city = "Roma" } }
  nota alice?.address?.city
}"#,
    );

    assert!(dump.contains("option chain("));
    assert!(dump.contains("runtime diagnostic nota("));
}

// WHY: lowers_field_projection_from_object_literal_map_shape was removed in
// literal-family Stage 6. It tested field projection (`.x`) from anonymous
// object literals, a retired feature now that bare `{ }` is JSON value.
#[test]
fn materializes_constant_int_return_with_type() {
    let dump = dump_source("functio unum() → numerus { redde 1 }");
    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  temps:
    %0: ty#1
  bb0:
    %0 = const int 1: ty#1
    return %0
}
"
    );
}

#[test]
fn materializes_constant_nil_return_with_type() {
    let dump = dump_source("functio nullum() → nihil { redde nulla }");
    assert_eq!(
        dump,
        "\
function f0 -> ty#4 {
  temps:
    %0: ty#4
  bb0:
    %0 = const nil: ty#4
    return %0
}
"
    );
}

#[test]
fn allows_no_value_return_for_none_side_effect_function() {
    let dump = dump_source(
        r#"
functio log() → nihil {
    nota "ok"
}
"#,
    );

    assert!(dump.contains("runtime diagnostic nota"));
    // A fall-through optional return is none, not a missing value: the return edge carries
    // the declared type's nil (see radix-mir-lower fall-through return lowering).
    assert!(dump.contains("return const nil\n"), "{dump}");
    assert!(!dump.contains("return\n"));
}

#[test]
// ===========================================================================
// Section F: Failable functions — iace, return_error, mori, handlers
// ===========================================================================

fn failable_function_dump_renders_alternate_exit_type() {
    let dump = dump_source(r#"functio fail() → numerus ⇥ textus { iace "bad" }"#);

    assert!(dump.starts_with("function f0 -> ty#1 ⇥ ty#0 {\n"));
    assert!(dump.contains("  temps:\n    %0: ty#0\n"));
    assert!(dump.contains("    %0 = const string sym#"));
    assert!(dump.contains("    return_error %0\n"));
}

#[test]
fn lowers_throw_to_return_error() {
    let dump = dump_source(
        r#"functio divide(numerus a, numerus b) → numerus ⇥ textus {
  si b ≡ 0 ergo iace "division by zero"
  redde a / b
}"#,
    );

    assert!(dump.contains("function f0 -> ty#1 ⇥ ty#0 {\n"));
    assert!(dump.contains("branch %0 bb1 bb2"));
    assert!(dump.contains("return_error %1"));
    // The quotient is a checked return store: `i64::MIN / -1` does not fit.
    assert!(dump.contains("return %3"), "{dump}");
}

#[test]
fn lowers_failable_call_in_alternate_exit_function_to_return_error_edge() {
    let dump = dump_source(
        r#"
functio fail() → numerus ⇥ textus { iace "bad" }

functio caller() → numerus ⇥ textus {
    sit numerus x ← fail()
    redde x + 1
}
"#,
    );

    assert!(dump.contains("function f1 -> ty#1 ⇥ ty#0 {\n"));
    assert!(dump.contains("try_call def#4096()"));
    assert!(dump.contains("error %0 -> bb"));
    assert!(dump.contains("return_error %0"));
}

#[test]
fn lowers_declared_error_conversion_before_return_error() {
    let dump = dump_source(
        r"
discretio Sourceum { Failed }
discretio Destinatio { Converted }
@ conversio
functio ex_source(Sourceum err) → Destinatio { redde finge Converted {} ∷ Destinatio }
functio fail() → vacuum ⇥ Sourceum { iace finge Failed {} ∷ Sourceum }
functio caller() → vacuum ⇥ Destinatio { fail() }
",
    );
    // The enrolled row's ordinary function is the conversion call; it must
    // run before the propagated ReturnError.
    let call = dump
        .find("call def#")
        .expect("enrolled conversion function call");
    let return_error = dump[call..]
        .find("return_error %1")
        .map(|offset| call + offset)
        .expect("converted value is propagated");
    assert!(call < return_error, "conversion must precede ReturnError:\n{dump}");
}

#[test]
fn lowers_mori_to_abort_runtime_call_and_unreachable() {
    let dump = dump_source(r#"functio impossible() → vacuum { mori "impossible state" }"#);

    assert!(dump.contains("function f0 -> ty#5 {\n"));
    assert!(dump.contains("runtime abort(const string sym#"));
    assert!(dump.contains(") -> ty#6\n"));
    assert!(dump.contains("    unreachable\n"));
}

#[test]
fn lowers_params_and_local_reads_into_places() {
    let dump = dump_source("functio idem(numerus n) → numerus { redde n }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  params:
    _0: ty#1
  locals:
    let _0: ty#1
  bb0:
    return _0
}
"
    );
}

#[test]
fn lowers_locals_assignment_and_binary_ops() {
    let dump = dump_source("functio computa() → numerus { varia numerus x ← 1 x ← x + 2 redde x }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  locals:
    var _0: ty#1
  temps:
    %0: ty#1
    %1: ty#1
  bb0:
    _0 = const int 1: ty#1
    %0 = _0 + const int 2: ty#1
    %1 = runtime convert runtime ty#1 -> ty#1(%0) -> ty#1
    _0 = %1: ty#1
    return _0
}
"
    );
}

#[test]
fn lowers_postfix_increment_and_decrement() {
    let dump = dump_source("functio computa() → numerus { varia numerus x ← 1 x ↑ x ↓ redde x }");

    // The successor lands through the slot's checked store (cap2, ruling 17).
    assert!(dump.contains("%0 = _0 + const int 1: ty#1"));
    assert!(dump.contains("%1 = runtime convert runtime ty#1 -> ty#1(%0) -> ty#1"));
    assert!(dump.contains("_0 = %1: ty#1"));
    assert!(dump.contains("%2 = _0 - const int 1: ty#1"));
    assert!(dump.contains("%3 = runtime convert runtime ty#1 -> ty#1(%2) -> ty#1"));
    assert!(dump.contains("_0 = %3: ty#1"));
}

#[test]
fn lowers_postfix_increment_evaluates_index_once() {
    let dump = dump_source(
        r"functio f() → numerus { redde 0 }
functio bump(varia lista<numerus> xs) {
  xs[f()] ↑
}",
    );

    let f1_body = dump
        .split("function f1")
        .nth(1)
        .expect("missing f1 lowering");
    let f_calls = f1_body.matches("call def#").count();
    assert_eq!(f_calls, 1, "index expression must be evaluated once: {dump}");
}

#[test]
fn lowers_unary_ops_to_typed_temps() {
    let dump = dump_source("functio logicum(bivalens a) → bivalens { redde non a }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#3 {
  params:
    _0: ty#3
  locals:
    let _0: ty#3
  temps:
    %0: ty#3
  bb0:
    %0 = not _0: ty#3
    return %0
}
"
    );
}

#[test]
fn lowers_canonical_predicate_replacements_to_mir_primitives() {
    let dump = dump_source(
        r"
functio pred(numerus n, fractus f, bivalens flag, textus ∪ nihil maybe) → bivalens {
    sit _ positive ← n ≻ 0
    sit _ negative ← f ≺ 0
    sit _ enabled ← flag ≡ verum
    sit _ disabled ← flag ≡ falsum
    sit _ absent ← maybe est nihil
    redde positive et negative et enabled et disabled et absent
}
",
    );

    assert!(dump.contains("%0 = _0 > const int 0: ty#3"));
    assert!(dump.contains("%1 = _1 < const int 0: ty#3"));
    assert!(dump.contains("%2 = _2 == const bool true: ty#3"));
    assert!(dump.contains("%3 = _2 == const bool false: ty#3"));
    assert!(dump.contains("%4 = is_nil _3: ty#3"));
    assert!(!dump.contains("unary operator without a MIR primitive"));
    assert!(!dump.contains("binary operator without a MIR primitive"));
}

#[test]
fn lowers_is_type_check_to_runner_dispatched_variant_tag_intrinsic() {
    // F-023: `est numerus` must NOT lower to `<inner> == false`.
    // Since S5-U3, `est`/`non est` lower to the runner-dispatched
    // MirIntrinsic::TypeCheck carrying the target type instead of the older
    // IsNil/IsNotNil nullity approximation.
    let dump = dump_source(
        r"
functio check(valor v) → bivalens {
    sit _ positive ← v est numerus
    sit _ negative ← v non est numerus
    redde positive et negative
}
",
    );

    // est number must NOT approximate as v == false
    assert!(!dump.contains("== const bool false"), "F-023: est must not lower to == false");
    // est number lowers to a positive variant-tag type check
    assert!(
        dump.contains("type_check positive=true"),
        "est numerus should lower to a positive type check"
    );
    // non est number lowers to a negated variant-tag type check
    assert!(
        dump.contains("type_check positive=false"),
        "non est numerus should lower to a negated type check"
    );
}

/// `match a with b { case X with Y ... default ... }` lowers to a chain of tag
/// probes over the subject tuple: one equality branch per variant column, a
/// miss falling to the next arm, and the default arm reached after the last.
#[test]
fn lowers_multi_subject_match_to_a_tag_probe_chain() {
    let dump = dump_source(
        r#"+++
locale = "en"
+++

union Forma {
    Circulus,
    Quadratum
}

fn pair(Forma a, Forma b) → string {
    match a with b {
        case Circulus with Quadratum {
            return "circle-square"
        }
        default {
            return "other"
        }
    }
}
"#,
    );
    let probes: Vec<&str> = dump
        .lines()
        .filter(|line| line.contains("type_check positive=true type#"))
        .collect();
    assert_eq!(probes.len(), 2, "one tag probe per column:\n{dump}");
    assert!(
        !dump.contains("construct variant"),
        "a tag probe compares definition IDs, it rebuilds no variant:\n{dump}"
    );
    assert_eq!(dump.matches("branch %").count(), 2, "one branch per column:\n{dump}");
    assert!(
        probes[0].contains("(_0)") && probes[1].contains("(_1)"),
        "columns probe a then b:\n{dump}"
    );
    assert_eq!(dump.matches("return %").count(), 2, "arm body and default both return:\n{dump}");
    assert!(!dump.contains("switch"), "no single-subject switch:\n{dump}");
}

// ===========================================================================
// Section G: Direct calls, intrinsics, methods
// ===========================================================================

/// `target ⇇ value`: the value is evaluated once and one `TensorCopyInto`
/// writes the target's existing storage. The statement is `vacuum`.
#[test]
fn lowers_copy_into_to_one_tensor_copy_into_with_the_value_evaluated_once() {
    let dump = dump_source(
        r"functio copy(tf32[3, 3] a, tf32[3, 3] b, varia tf32[3, 3] out) → vacuum {
    out ⇇ a + b
}",
    );

    assert_eq!(
        dump.matches("tensor_copy_into").count(),
        1,
        "exactly one copy-into call:\n{dump}"
    );
    assert_eq!(
        dump.matches("tensor_add").count(),
        1,
        "the value is evaluated exactly once:\n{dump}"
    );
    let add = dump.find("tensor_add").expect("add call");
    let copy = dump.find("tensor_copy_into").expect("copy-into call");
    assert!(add < copy, "the value is computed before the copy:\n{dump}");
}

/// A view source copies through the view: the transpose is evaluated once and
/// is the source operand of the single `TensorCopyInto`.
#[test]
fn lowers_copy_into_of_a_view_source_with_one_call() {
    let dump = dump_source(
        r"functio copy(tf32[2, 3] a, varia tf32[3, 2] out) → vacuum {
    out ⇇ a.transpose()
}",
    );

    assert_eq!(dump.matches("tensor_copy_into").count(), 1, "{dump}");
    assert_eq!(dump.matches("tensor_transpose").count(), 1, "{dump}");
}

#[test]
fn lowers_direct_calls_to_definition_callees() {
    let dump =
        dump_source("functio duplex(numerus n) → numerus { redde n * 2 } functio usa() → numerus { redde duplex(4) }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  params:
    _0: ty#1
  locals:
    let _0: ty#1
  temps:
    %0: ty#1
    %1: ty#1
  bb0:
    %0 = _0 * const int 2: ty#1
    %1 = runtime convert runtime ty#1 -> ty#1(%0) -> ty#1
    return %1
}

function f1 -> ty#1 {
  temps:
    %0: ty#1
  bb0:
    %0 = call def#4096(const int 4)
    return %0
}
"
    );
}

#[test]
fn lowers_void_direct_calls_without_destinations() {
    let dump = dump_source("functio ping() → vacuum { redde } functio usa() → vacuum { ping() redde }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  bb0:
    return
}

function f1 -> ty#5 {
  bb0:
    call def#4096()
    return
}
"
    );
}

#[test]
fn lowers_empty_entry_block_as_synthetic_function() {
    let dump = dump_source("incipit {}");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  bb0:
    return
}
"
    );
}

#[test]
fn lowers_non_empty_entry_block_as_synthetic_function_body() {
    let dump = dump_source(r"incipit { sit numerus n ← 1 + 2 }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  locals:
    let _0: ty#1
  temps:
    %0: ty#1
  bb0:
    %0 = const int 1 + const int 2: ty#1
    _0 = %0: ty#1
    return
}
"
    );
}

#[test]
fn lowers_main_exit_tail_as_int_returning_entry() {
    let dump = dump_source(r"incipit exitus 3 { tacet }");

    assert!(
        !dump.starts_with("function f0 -> ty#5"),
        "an int exitus tail makes the entry non-vacuum; the dump must not open with the vacuum entry header:\n{dump}"
    );
    assert!(
        dump.starts_with("function f0 -> ty#1 {"),
        "the int-returning entry header pins ty#1 (numerus):\n{dump}"
    );
    assert!(
        dump.contains("const int 3"),
        "the exitus tail is evaluated inside the entry body:\n{dump}"
    );
    assert!(
        dump.contains("return %0"),
        "the entry terminates with Return(Some) carrying the tail temp: {dump}"
    );
}

#[test]
fn lowers_non_integer_exit_tail_keeps_void_entry() {
    // SEM010 now rejects a non-integer entry tail before MIR lowering. Keep
    // the void-entry lowering proof on the canonical no-exit form instead.
    let dump = dump_source("incipit { tacet }");

    assert!(
        dump.starts_with("function f0 -> ty#5 {"),
        "a non-int exitus tail keeps the vacuum entry header:\n{dump}"
    );
    assert!(
        !dump.contains("return %"),
        "a non-int tail is never returned; the entry ends with a bare return:\n{dump}"
    );
}

#[test]
fn lowers_pass_to_noop() {
    let dump = dump_source(r"incipit { tacet }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  bb0:
    return
}
"
    );
}

#[test]
// ===========================================================================
// Section L: Builder-level unit tests (L4 — manual HIR construction)
// ===========================================================================

fn failed_local_initializer_does_not_bind_local() {
    use crate::hir::{DefId, HirLocal};
    use crate::lexer::{Span, Symbol};
    use crate::semantic::{Primitive, TypeTable};

    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let span = Span::default();
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let local = HirLocal {
        def_id: DefId(9),
        name: Symbol(9),
        ty: Some(numerus),
        init: Some(unsupported_range_expr(numerus, span, 0)),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    };

    assert!(builder.lower_local(&local, span).is_none());
    assert!(!builder.bindings.contains_key(&DefId(9)));
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_verte_cast_before_aggregate_mir_lowering_not_yet"
    );

    let deferred = HirLocal {
        def_id: DefId(10),
        name: Symbol(10),
        ty: Some(numerus),
        init: None,
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    };
    assert!(builder.lower_local(&deferred, span).is_some());
    assert!(builder.bindings.contains_key(&DefId(10)));
}

#[test]
fn failed_top_level_const_initializer_does_not_bind_const() {
    use crate::hir::{DefId, HirConst};
    use crate::lexer::{Span, Symbol};
    use crate::semantic::{Primitive, TypeTable};

    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let span = Span::default();
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let konst = HirConst {
        name: Symbol(7),
        ty: Some(numerus),
        value: unsupported_range_expr(numerus, span, 0),
        is_await: false,
        statica: None,
        mutable: false,
    };

    assert!(
        builder
            .lower_const_binding(DefId(7), &konst, span)
            .is_none()
    );
    assert!(!builder.bindings.contains_key(&DefId(7)));
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_verte_cast_before_aggregate_mir_lowering_not_yet"
    );
}

#[test]
fn ignores_top_level_type_metadata_items() {
    let unit = analyze(
        "genus Persona { varia textus nomen } discretio Eventus { Bonum { textus nuntius } } functio salve() {}",
    );
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("type metadata should not block MIR lowering");

    assert_eq!(program.functions.len(), 1);
}

#[test]
// ===========================================================================
// Section D: Control flow — si, elige, dum, fac/cape, rumpe/perge, itera
// ===========================================================================

fn lowers_if_to_branch_and_join_blocks() {
    let dump = dump_source("functio signum(numerus n) → numerus { si n ≻ 0 ergo redde n redde 0 }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  params:
    _0: ty#1
  locals:
    let _0: ty#1
  temps:
    %0: ty#3
    %1: ty#1
  bb0:
    %0 = _0 > const int 0: ty#3
    branch %0 bb1 bb2
  bb1:
    return _0
  bb2:
    %1 = const int 0: ty#1
    return %1
}
"
    );
}

#[test]
fn lowers_expression_valued_if_into_shared_destination() {
    let dump = dump_source("functio positum(numerus n) → numerus { sit numerus x ← n ≻ 0 ✓ 1 ✗ 0 redde x }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  params:
    _0: ty#1
  locals:
    let _0: ty#1
    let _1: ty#1
  temps:
    %0: ty#3
  bb0:
    %0 = _0 > const int 0: ty#3
    branch %0 bb1 bb2
  bb1:
    _1 = const int 1: ty#1
    goto bb3
  bb2:
    _1 = const int 0: ty#1
    goto bb3
  bb3:
    return _1
}
"
    );
}

#[test]
fn lowers_literal_switch_to_switch_terminator() {
    let dump = dump_source(
        r#"
functio status(numerus code) → textus {
    elige code {
        casu 200 { redde "ok" }
        casu 404 { redde "missing" }
        ceterum { redde "other" }
    }
}
"#,
    );

    assert!(dump.contains("switch _0 [const int 200: bb"));
    assert!(dump.contains("const int 404: bb"));
    assert!(dump.contains("default bb"));
    assert!(!dump.contains("discerne before switch MIR lowering"));
}

#[path = "lower/discerne_test.rs"]
mod discerne_tests;

#[test]
// ===========================================================================
// Section H: Aggregate construction — struct, array, map, set, tensor
// ===========================================================================

fn lowers_struct_construction_and_field_read() {
    let dump = dump_source(
        r#"
genus Persona { varia textus nomen varia numerus aetas }
functio nomen() → textus {
    sit Persona p ← Persona { nomen = "Ada", aetas = 36 }
    redde p.nomen
}
"#,
    );

    assert!(dump.contains("construct struct def#"));
    assert!(dump.contains("sym#"));
    assert!(dump.contains("const string sym#"));
    assert!(dump.contains("const int 36"));
    assert!(dump.contains("return _0.sym#"));
}

#[test]
fn lowers_struct_construction_field_defaults() {
    let dump = dump_source(
        r#"
genus Persona { varia textus nomen varia numerus aetas = 0 }
functio aetas() → numerus {
    sit Persona p ← Persona { nomen = "Ada" }
    redde p.aetas
}
"#,
    );

    assert!(dump.contains("construct struct def#"));
    assert!(dump.contains("const string sym#"));
    assert!(dump.contains("const int 0"));
    assert!(dump.contains("return _0.sym#"));
}

#[test]
fn lowers_array_spread_and_index_read() {
    let dump = dump_source(
        r"
functio primus() → numerus {
    sit lista<numerus> xs ← [1, 2]
    sit lista<numerus> ys ← [0, sparge xs]
    redde ys[0]
}
",
    );

    assert!(dump.contains("construct array"));
    assert!(dump.contains("[const int 0, ..._0]"));
    assert!(dump.contains("return _1[const int 0]"));
}

#[test]
fn lowers_array_literal_with_spread_of_inferred_lists() {
    // WHY: the spread sources are inferred bounded-array literals; the outer
    // list construction routes through an inferred local because a
    // return-position spread of a bounded local is rejected by the frontend
    // expected-element check, not by MIR lowering.
    let dump = dump_source(
        r"
functio build() → lista<numerus> {
    sit _ a ← [1, 2]
    sit _ b ← [3, 4]
    sit _ c ← [0, sparge a, sparge b, 5]
    redde c
}
",
    );

    assert!(dump.contains("construct array"));
    assert!(dump.contains("[const int 0, ..._"));
}

#[test]
fn lowers_nested_json_value_literal() {
    let dump = dump_source(
        r#"
incipit {
    sit valor nidum ← { "extra": { "medium": 1 }, "items": [1, { "x": 2 }] } ↦ valor
    nota nidum
}
"#,
    );

    assert!(dump.contains("construct map"));
    assert!(dump.contains("construct array"));
    assert!(dump.contains("=> const int 1"));
    assert!(dump.contains("=> const int 2"));
    assert!(!dump.contains("nested JSON valor before nested aggregate MIR lowering"));
    assert!(!dump.contains("path that does not resolve to a local value"));
}

#[ignore = "MIR JsonValor — map/set construction lowering not yet implemented"]
#[test]
fn lowers_map_and_set_construction() {
    let map_dump = dump_source(
        r#"
functio lectio() → numerus {
    sit tabula<textus, numerus> xs ← { "a": 1, "b": 2 }
    redde xs["a"]
}
"#,
    );
    assert!(map_dump.contains("construct map"));
    assert!(map_dump.contains("=> const int 1"));
    assert!(map_dump.contains("return _0[const string sym#"));

    let set_dump = dump_source("functio setum() → copia<numerus> { redde [1, 2] ∷ copia<numerus> }");
    assert!(set_dump.contains("construct set"));
    assert!(set_dump.contains("[const int 1, const int 2]"));
}

#[test]
fn edge_empty_list_ascribed_to_map_rejects_semantically() {
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let errors = crate::driver::analyze_source(
        &session,
        "test.fab",
        r#"
incipit {
    varia tabula<textus, numerus> vides ← [] ∷ tabula<textus, numerus>
    vides["alpha"] ← 10
    nota vides["alpha"]
}
"#,
        AnalyzeRequest::default(),
    );
    let errors = match errors {
        Ok(_) => panic!("an array ascribed to tabula must be rejected semantically"),
        Err(errors) => errors,
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::ArrayAscriptionToMap)),
        "the rejection must identify the array-to-map ascription rule: {errors:?}"
    );
}

#[test]
fn mir_rejects_map_construction_without_object_entries() {
    let mut types = TypeTable::new();
    let textus = types.primitive(Primitive::String);
    let numerus = types.primitive(Primitive::Int);
    let array = types.intern(Type::Array(numerus));
    let map = types.intern(Type::Map(textus, numerus));
    let span = Span::default();
    let source = HirExpression { id: HirId(0), kind: HirExpressionKind::Array(Vec::new()), ty: Some(array), span };
    let expr = HirExpression { id: HirId(1), kind: HirExpressionKind::Empty, ty: Some(map), span };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    assert!(builder.lower_verte(&source, map, None, &expr).is_none());
    assert!(
        builder.blocks[0].statements.is_empty(),
        "rejected construction must emit no MIR"
    );
    assert_eq!(builder.errors.len(), 1, "the fail-closed guard must report one error");
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_map_construction_without_object_entries_before_aggregate_mir_lowering"
    );
}

#[test]
fn sanctioned_empty_map_constructions_still_lower() {
    let object_dump = dump_source(
        r#"
incipit {
    varia tabula<textus, numerus> vides ← { "alpha": 1 }
    nota vides["alpha"]
}
"#,
    );
    assert!(
        object_dump.contains("construct map:"),
        "the object/entry construction must still build the map: {object_dump}"
    );

    let braces_dump = dump_source(
        r"
incipit {
    varia tabula<textus, numerus> vides ← {}
    nota vides.longitudo()
}
",
    );
    assert!(
        braces_dump.contains("construct map:"),
        "the empty braced literal is the no-entry object spelling and must construct the empty map: {braces_dump}"
    );

    let vacua_dump = dump_source(
        r"
incipit {
    varia tabula<textus, numerus> vides ← vacua
    nota vides.longitudo()
}
",
    );
    assert!(
        vacua_dump.contains("construct map:"),
        "the vacua marker must still construct the empty map: {vacua_dump}"
    );

    let en_empty_dump = dump_source(
        r#"+++
locale = "en"
+++
main {
    mut map<string, int> seen ← empty
    print seen.length()
}
"#,
    );
    assert!(
        en_empty_dump.contains("construct map:"),
        "the en-locale empty marker must still construct the empty map: {en_empty_dump}"
    );
}

#[test]
fn lowers_field_and_index_assignment_places() {
    let field_dump = dump_source(
        r#"
genus Persona { varia textus nomen varia numerus aetas }
functio muta() → numerus {
    varia Persona p ← Persona { nomen = "Ada", aetas = 36 }
    p.aetas ← 37
    redde p.aetas
}
"#,
    );
    assert!(field_dump.contains("_0.sym#"));
    assert!(field_dump.contains("= const int 37"));

    let index_dump = dump_source(
        r"
functio muta() → numerus {
    varia lista<numerus> xs ← [1, 2]
    xs[0] ← 5
    redde xs[0]
}
",
    );
    assert!(index_dump.contains("_0[const int 0] = const int 5"));
    assert!(index_dump.contains("return _0[const int 0]"));
}

#[test]
fn lowers_tensor_bracket_access_to_tensor_runtime_ops() {
    let dump = dump_source(
        r"
functio muta(tf32[4] input, varia tf32[4] output, u32 id) → f32 {
    sit f32 value ← input[id]
    output[id] ← value
    redde value
}
",
    );

    assert!(dump.contains("construct array"));
    assert!(dump.contains("runtime collection tensor_get"));
    assert!(dump.contains("runtime collection tensor_set"));
    assert!(!dump.contains("Tensor"));
}

#[test]
fn lowers_tensor_activation_relu_to_tensor_relu_runtime_call() {
    let dump = dump_source(
        r"
functio muta(tf32[2] input) → tf32[2] {
    redde input.relu()
}
",
    );

    assert!(dump.contains("runtime collection tensor_relu"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn host_tensor_silu_keeps_f32_composition_wide_until_result_conversion() {
    let dump = dump_source(
        r"
functio silu(tf32[4] input) → tf32[4] {
    redde input.silu()
}
",
    );
    assert_eq!(dump.matches("runtime convert runtime ty#").count(), 2, "{dump}");
    assert!(dump.contains("runtime collection tensor_neg"), "{dump}");
    assert!(dump.contains("runtime collection tensor_add"), "{dump}");
    assert!(dump.contains("runtime collection tensor_div"), "{dump}");
}

#[test]
fn host_scalar_activations_keep_f32_composition_wide_until_result_conversion() {
    for (method, math_call) in [("gelu", "scalar_math_tanh"), ("silu", "scalar_math_exp")] {
        let source = format!(
            r"
functio act(f32 x) → f32 {{
    redde x.{method}()
}}
"
        );
        let unit = analyze(&source);
        let lowered =
            lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
        validate_program(lowered.validated.program(), lowered.validated.validation())
            .expect("composed scalar activation MIR must validate");
        let dump = dump_program(lowered.validated.program());
        assert_eq!(dump.matches("runtime convert runtime ty#").count(), 2, "{method}:\n{dump}");
        assert!(dump.contains(math_call), "{method}:\n{dump}");
    }

    // Trapping f32 yields bare f32 and widens to binary64 on host, while saturating f32 stays per-step.
    let trapping_unit = analyze(
        r"
functio trap_act(exactus<f32> x) → exactus<f32> {
    redde x.gelu()
}
",
    );
    let trapping_lowered = lower_analyzed_unit(trapping_unit.application_view(), MirLoweringOptions::default())
        .expect("trapping scalar gelu MIR lowering succeeds");
    validate_program(trapping_lowered.validated.program(), trapping_lowered.validated.validation())
        .expect("trapping scalar gelu MIR must validate");
    let trapping_dump = dump_program(trapping_lowered.validated.program());
    assert!(
        trapping_dump.matches("runtime convert runtime ty#").count() >= 2,
        "{trapping_dump}"
    );

    let saturating_unit = analyze(
        r"
functio sat_act(saturatus<f32> x) → saturatus<f32> {
    redde x.silu()
}
",
    );
    let saturating_lowered = lower_analyzed_unit(saturating_unit.application_view(), MirLoweringOptions::default())
        .expect("saturating scalar silu MIR lowering succeeds");
    validate_program(
        saturating_lowered.validated.program(),
        saturating_lowered.validated.validation(),
    )
    .expect("saturating scalar silu MIR must validate");
    let saturating_dump = dump_program(saturating_lowered.validated.program());
    assert_eq!(
        saturating_dump
            .matches("runtime convert runtime ty#")
            .count(),
        0,
        "saturating f32 composes per-step without binary64 lift:\n{saturating_dump}"
    );
}

#[test]
fn lowers_tensor_silu_to_gi3_composed_elementwise_ops() {
    let source = r"
@ nucleum
functio silu(tf32[4] input) → tf32[4] {
    redde input.silu()
}
";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the composed SiLU MIR must validate");
    let dump = dump_program(lowered.validated.program());
    assert!(dump.contains("runtime collection tensor_neg"), "missing negation: {dump}");
    assert!(dump.contains("exp "), "missing tensor Exp unary: {dump}");
    assert!(
        dump.contains("runtime collection tensor_add"),
        "missing denominator add: {dump}"
    );
    assert!(dump.contains("runtime collection tensor_div"), "missing SiLU division: {dump}");
    assert!(
        !dump.contains("runtime convert runtime ty#"),
        "kernel SiLU must retain per-operation f32 width: {dump}"
    );
    assert!(!dump.contains("method call before runtime/provider MIR lowering"), "{dump}");
    assert!(!dump.contains("tensor_silu"), "SiLU must not grow a dedicated MIR op: {dump}");
}

#[test]
fn indexed_tensor_view_kernel_lowers_device_brackets_to_projections() {
    let dump = dump_source(
        r"
@ nucleum
functio copy(tf32[4] input, varia tf32[4] output, u32 id) → vacuum {
    output[id] ← input[id]
}
",
    );

    assert!(dump.contains("_1[_2] = _0[_2]"));
    assert!(!dump.contains("runtime collection tensor_get"));
    assert!(!dump.contains("runtime collection tensor_set"));
}

#[test]
fn lowers_optional_chain_non_null_and_coalesce() {
    let chain_dump = dump_source(
        r"
genus Persona { varia textus nomen }
functio maybe(Persona ∪ nihil p) → textus ∪ nihil {
    redde p?.nomen
}
",
    );
    // The receiver is captured into a temp before the guard.
    assert!(chain_dump.contains("option chain(%0, .sym#"), "{chain_dump}");

    let non_null_dump = dump_source(
        r"
genus Persona { varia textus nomen }
functio certum(Persona ∪ nihil p) → textus {
    redde p!.nomen
}
",
    );
    assert!(non_null_dump.contains("option unwrap_assert(_0)"));
    assert!(non_null_dump.contains("return %0.sym#"));

    let coalesce_dump = dump_source(r#"functio maybe(textus ∪ nihil name) → textus { redde name vel "ignotus" }"#);
    assert!(coalesce_dump.contains("option coalesce(_0, const string sym#"));
}

#[test]
fn lowers_non_null_method_call_with_store_back_only_for_receiver_writes() {
    // audit1-a2: `xs!.appende(1)` writes the unwrapped payload temp, so the
    // storage is re-wrapped from it; the read `xs!.longitudo()` is not.
    let write_dump = dump_source(
        r"
functio f() → vacuum {
    varia lista<numerus> ∪ nihil xs ← [1]
    xs!.appende(1)
}
",
    );
    assert!(write_dump.contains("option unwrap_assert("), "{write_dump}");
    assert!(write_dump.contains("option some("), "{write_dump}");
    assert!(!write_dump.contains("method call before runtime/provider MIR lowering"));

    let read_dump = dump_source(
        r"
functio f(lista<numerus> ∪ nihil xs) → numerus {
    redde xs!.longitudo()
}
",
    );
    assert!(read_dump.contains("option unwrap_assert(_0)"), "{read_dump}");
    assert!(!read_dump.contains("option some("), "{read_dump}");
}

#[test]
fn lowers_enum_variant_construction() {
    let dump = dump_source(
        r#"
discretio Eventus { Bonum { textus nuntius } }
functio crea() → Eventus {
    redde finge Bonum { nuntius = "ok" } ∷ Eventus
}
"#,
    );

    assert!(dump.contains("construct variant def#"));
    assert!(dump.contains("{sym#"));
    assert!(dump.contains("const string sym#"));
}

#[test]
fn lowers_unit_enum_variant_path_values() {
    let source = r"
ordo Color { rubrum, viridis }
functio elige_color() → Color {
    redde Color.rubrum
}
";
    let dump = dump_source(source);

    assert!(dump.contains("construct variant def#"));
    assert!(dump.contains("return %"));
    assert!(!dump.contains("path that does not resolve to a local value"));

    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    let (enum_def, variants) = lowered
        .validated
        .validation()
        .enum_variants
        .iter()
        .next()
        .expect("unit enum metadata");
    assert_eq!(variants.len(), 2);
    for variant in variants {
        assert_eq!(lowered.validated.validation().variant_parents.get(variant), Some(enum_def));
        assert!(
            lowered
                .validated
                .validation()
                .variant_fields
                .get(variant)
                .is_some_and(std::collections::HashMap::is_empty)
        );
    }
}

#[test]
fn mut_nominal_struct_with_tagged_union_field_gets_recursive_zero_init() {
    // M-007 no-initializer `varia` of a nominal struct whose fields include a
    // tagged union without a `nihil` member (mirrors `varia parametrum.Parametrum
    // p2` in gradus/src/optimize.fab:390). The decl-site zero must recurse:
    // struct → f32 zero temp + enum zero (first variant) instead of falling
    // through to the `_ =>` unsupported arm.
    let dump = dump_source(
        r"
discretio Statio { Trainabilis, Gelida }
genus Parametrum {
    varia numerus versio
    varia f32 lentus
    varia Statio statio
}
functio f() → numerus {
    varia Parametrum p2
    redde 1
}
",
    );

    assert!(
        dump.contains("construct struct def#"),
        "struct zero must construct a struct aggregate"
    );
    assert!(
        dump.contains("construct variant def#"),
        "statio field zero must construct the first variant"
    );
    assert!(dump.contains("const int 0"), "numerus field zero");
    assert!(dump.contains("const float 0.0"), "f32 field zero through the sized typed temp");
    assert!(!dump.contains("type zero-init before MIR lowering completed"));
}

#[test]
fn lowers_sized_numeric_mut_zero_init_through_typed_temp() {
    // LIB-MIR fire-22 F2 regression: lock the SizedNumeric zero-init arms in
    // type_zero_operand (radix 43c0102ba). `varia` of a sized number/float
    // (e.g. f32, number<u8>) must wrap its zero in a typed temp carrying the
    // sized type via assign_temp — a bare constant carries the primitive
    // number/float type, which the validator rejects against a sized
    // destination. Without the arms the decl falls to the unsupported
    // "type zero-init before MIR lowering completed" diagnostic.
    let dump = dump_source(
        r"
functio f() → numerus {
    varia f32 x
    varia u8 y
    redde 1
}
",
    );

    assert!(
        dump.contains("%0 = const float 0.0"),
        "f32 zero must go through the sized typed temp: {dump}"
    );
    assert!(
        dump.contains("%1 = const int 0"),
        "u8 zero must go through the sized typed temp: {dump}"
    );
    assert!(!dump.contains("type zero-init before MIR lowering completed"), "{dump}");
    assert!(dump.contains("return"), "lowering must reach return: {dump}");
}

#[test]
fn lowers_policy_float_mut_zero_init_through_typed_temp() {
    // N7E-3 (D2): a policy-float cell zero-inits like the bare float of its
    // width: a typed temp carrying the cell type, never the unsupported
    // "type zero-init before MIR lowering completed" diagnostic.
    let dump = dump_source(
        r"
functio f() → numerus {
    varia exactus<f32> x
    varia saturatus<f64> y
    redde 1
}
",
    );

    assert!(
        dump.matches("const float 0.0").count() >= 2,
        "each cell zero must go through a typed temp: {dump}"
    );
    assert!(!dump.contains("type zero-init before MIR lowering completed"), "{dump}");
    assert!(dump.contains("return"), "lowering must reach return: {dump}");
}

#[test]
fn refuses_ranged_float_mut_zero_init() {
    let unit = analyze(
        r"
functio f() → numerus {
    varia exactus<f64, 1.0…2.0> x
    redde 1
}
",
    );
    let Err(errors) = dump_analyzed_unit(unit.application_view()) else {
        panic!("uninitialized ranged float must not silently zero-init 0.0");
    };
    assert!(
        errors.iter().any(|error| {
            error.issue == "unsupported_mir_lowering_type_zero_init_before_mir_lowering_completed_not_yet"
        }),
        "expected zero-init refusal for ranged float, got: {errors:?}"
    );
}

#[test]
fn lowers_enum_switch_statement_continues_after_match() {
    let dump = dump_source(
        r#"
ordo Color { rubrum, viridis }
incipit {
    sit _ color ← Color.rubrum
    elige color {
        casu Color.rubrum { nota "rubrum" }
        casu Color.viridis { nota "viridis" }
    }
    nota "finis"
}
"#,
    );

    assert_eq!(
        dump.matches("runtime diagnostic nota(const string sym#")
            .count(),
        3
    );
    assert!(dump.contains("unreachable"));
    assert!(
        dump.contains("return"),
        "statement after exhaustive unit-variant elige must remain reachable: {dump}"
    );
}

#[test]
fn lowers_all_returning_variant_match_without_fallthrough_return() {
    let dump = dump_source(
        r#"
discretio Condicio { Agens, Iners }
functio nomina(Condicio s) → textus {
    discerne s {
        casu Agens { redde "agens" }
        casu Iners { redde "iners" }
    }
}
"#,
    );

    assert!(dump.contains("return %"));
    assert!(
        !dump.contains("return\n"),
        "all-returning variant discerne must not synthesize a no-value return: {dump}"
    );
}

#[test]
fn lowers_all_returning_boolean_match_without_fallthrough_return() {
    let dump = dump_source(
        r#"
functio signum(bivalens b) → numerus {
    discerne b {
        casu verum { redde 1 }
        casu falsum { redde 0 }
    }
}
"#,
    );

    assert!(dump.contains("return %") || dump.contains("return 1"));
    assert!(
        !dump.contains("return\n"),
        "all-returning bivalens discerne must not synthesize a no-value return: {dump}"
    );
}

#[test]
fn lowers_all_returning_type_test_match_without_fallthrough_return() {
    let dump = dump_source(
        r#"
functio mensura(numerus ∪ textus u) → numerus {
    discerne u {
        casu numerus sit n { redde n }
        casu textus sit s { redde 0 }
    }
}
"#,
    );

    assert!(
        !dump.contains("return\n"),
        "all-returning type-test discerne must not synthesize a no-value return: {dump}"
    );
}

#[test]
fn lowers_scalar_rename_as_target_typed_passthrough() {
    let dump = dump_source(
        r"
functio absent() → textus ∪ nihil {
    redde nulla ∷ textus ∪ nihil
}
",
    );

    assert!(dump.contains("const nil: ty#"));
    assert!(dump.contains("return %"));
    assert!(!dump.contains("verte cast before aggregate MIR lowering"));
}

#[test]
fn lowers_membership_to_collection_contains() {
    let dump = dump_source(
        r#"
functio validum(textus status) → bivalens {
    redde status ∈ ["pending", "active"]
}
"#,
    );

    assert!(dump.contains("runtime collection contains"));
    assert!(!dump.contains("binary operator without a MIR primitive"));
}

// WHY: rejects_unsupported_map_spread_shape was removed in literal-family
// Stage 6. It tested MIR rejection of `sparge` on anonymous objects, a retired
// feature. JSON value literals reject `sparge` at parse time, so the MIR-level
// rejection no longer has a producer.

#[test]
fn lowers_diagnostic_verbs_to_runtime_intrinsics() {
    let dump = dump_source(
        r#"
functio log(textus name) → vacuum {
    nota "salve"
    vide name
    mone "cave"
}
"#,
    );

    assert!(dump.contains("runtime diagnostic nota(const string sym#"));
    assert!(dump.contains("runtime diagnostic vide(_0)"));
    assert!(dump.contains("runtime diagnostic mone(const string sym#"));
}

#[test]
fn lowers_multi_arg_diagnostics_to_unary_runtime_calls() {
    let dump = dump_source(
        r#"
functio log(textus name, numerus age) → vacuum {
    nota "Name:", name, "Age:", age
}
"#,
    );

    assert_eq!(dump.matches("runtime diagnostic nota(").count(), 1, "{dump}");
    assert!(dump.contains("runtime convert runtime ty#"), "{dump}");
    assert!(!dump.contains(", _0,"));
}

#[test]
fn lowers_assert_to_assert_runtime_intrinsics() {
    let dump = dump_source(
        r#"
functio check(textus name, numerus count) → vacuum {
    adfirma count ≻ 0
    adfirma name ≢ "" mori "name must not be empty"
}
"#,
    );

    assert!(dump.contains("runtime assert(%0) -> ty#"));
    assert!(dump.contains("runtime assert(%1, const string sym#"));
    assert!(!dump.contains("adfirma before assert intrinsic MIR lowering"));
}

#[test]
fn lowers_ascii_format_hole_with_materialized_conversion_target() {
    let dump = dump_source(
        r#"+++
locale = "en"
+++
main {
    let _ inferred_hex ← 255 ↦ ascii<size _> via hex
    let _ inferred_bin ← 255 ↦ ascii<size _> via bin
    let _ inferred_oct ← 255 ↦ ascii<size _> via oct
}
"#,
    );
    assert_eq!(
        count_occurrences(&dump, "runtime convert runtime"),
        3,
        "each inferred ascii format pack must lower to one conversion:\n{dump}"
    );
}

#[test]
fn lowers_format_conversion_collection_and_provider_runtime_intrinsics() {
    let format_dump = dump_source(r#"functio greet(textus name) → textus { redde "Salve, §!"(name) }"#);
    assert!(format_dump.contains("runtime format_string template sym#"));
    assert!(!format_dump.contains("format!"));

    let conversion_dump = dump_source(r"functio parse(textus raw) → i32 { redde raw ↦ i32 via hex ⊥ 0 ∷ i32 }");
    assert!(conversion_dump.contains("runtime convert runtime ty#"));
    assert!(conversion_dump.contains(" -> ty#"));
    assert!(conversion_dump.contains("hints [sym#"));
    assert!(conversion_dump.contains("recovery"));

    let collection_dump = dump_source(r"functio count(lista<numerus> xs) → numerus { redde xs.longitudo() }");
    assert!(collection_dump.contains("runtime collection length(_0)"));
    assert!(!collection_dump.contains(".len"));

    let provider_dump = dump_source(
        r#"
importa ex "norma:consolum" consolum
functio read() → ignotum {
    redde consolum.lege()
}
"#,
    );
    assert!(provider_dump.contains("runtime provider sym#"));
    assert!(provider_dump.contains("::sym#"));
}

#[test]
fn lowers_expression_call_to_channel_runtime_intrinsics() {
    let dump = dump_source(
        r#"
incipit {
    sit textus t ← ad 'runtime:echo' ("salve") ↦ textus
    adfirma t ≡ "salve"
}
"#,
    );

    assert!(dump.contains("runtime sermo_open(const string sym#"));
    assert!(dump.contains("runtime convert runtime ty#"));
    assert!(dump.contains(" -> ty#"));
    assert!(dump.contains("runtime sermo_set_opener(%0, %1)"));
    assert!(!dump.contains("ad expression before stream conversation MIR lowering"));
}

#[test]
fn lowers_numeric_operator_methods_to_binary_mir() {
    let dump = dump_source(
        r"
incipit {
    sit fractus x ← 2.0
    sit fractus chained ← x.addita(1.0).multiplicata(3.0)
    varia fractus acc ← 10.0
    acc.adde(5.0)
    sit numerus mask ← 12
    sit numerus bits ← mask.coniuncta(10)
    nota chained
    nota acc
    nota bits
}
",
    );

    assert!(dump.contains("%0 = _0 + const float 1.0"));
    assert!(dump.contains("%1 = %0 * const float 3.0"));
    assert!(dump.contains("%2 = _2 + const float 5.0"));
    assert!(dump.contains("_2 = %2"));
    assert!(dump.contains("%3 = _3 & const int 10"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_logical_operators_to_short_circuit_branches() {
    let dump = dump_source(
        r#"
functio side() → bivalens {
    nota "bad"
    redde verum
}

incipit {
    sit _ left_false ← falsum et side()
    sit _ left_true ← verum aut side()
    nota left_false
    nota left_true
}
"#,
    );

    assert!(dump.contains("branch const bool false"));
    assert!(dump.contains("branch const bool true"));
    assert!(!dump.contains("const bool false and"));
    assert!(!dump.contains("const bool true or"));
}

#[test]
fn rejects_unsupported_runtime_method_shapes() {
    // Need: a method absent from a builtin receiver's registry is
    // refused at the checker as `unknown_method`, so the call never reaches
    // MIR lowering. The fail-closed boundary moved from lowering to analysis.
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let diagnostics = crate::driver::analyze_source(
        &session,
        "test.fab",
        r"functio malum(lista<numerus> xs) → numerus { redde xs.praepone(1) }",
        AnalyzeRequest::default(),
    )
    .map(|_| ())
    .expect_err("unsupported method remains fail-closed at analysis");

    assert!(
        diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(crate::diagnostics::DiagnosticId::UnknownMethod)),
        "expected the named UnknownMethod error: {diagnostics:?}"
    );
}

#[test]
fn lowers_imported_nominal_method_to_provider_runtime_call() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceMethodExport, InterfaceStructExport,
        InterfaceTypeSnapshot,
    };
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Sample".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Sample".to_owned(),
            fields: Vec::new(),
            methods: vec![InterfaceMethodExport {
                name: "metire".to_owned(),
                callable: InterfaceCallable {
                    mutates_receiver: Some(false),
                    type_params: Vec::new(),
                    params: Vec::new(),
                    ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
                    err: None,
                    is_async: false,
                    is_generator: false,
                    tensor_edge_policy_requirements: Vec::new(),
                    eligibility: None,
                    device: None,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                },
                visibility: crate::syntax::MemberVisibility::Public,
                unavailable: Vec::new(),
            }],
            annotation_contract: None,
        }),
    });

    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let unit = crate::driver::analyze_source(
        &session,
        "test.fab",
        r#"
importa ex "demo:lib" demo
functio legebatur(demo.Sample value) → numerus {
    redde value.metire()
}
"#,
        crate::driver::AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                namespace_exports: std::collections::BTreeMap::new(),
                file_interfaces: std::collections::BTreeMap::from([("demo".to_owned(), interface)]),
                ..ModuleImportContract::default()
            },
        },
    )
    .expect("imported nominal method source analyzes");
    let dump = dump_analyzed_unit(unit.application_view()).expect("imported nominal method lowers");

    assert!(dump.contains("runtime provider"), "expected provider MIR, got:\n{dump}");
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_cross_family_scalar_conversion_to_a_runtime_convert() {
    // Cross-family scalar changes (float -> integer, narrowing) are `↦`
    // conversions; `∷` no longer admits them (SEM016). The MIR has to carry
    // the conversion (`1.9 ↦ numerus via trunc`, `300.0 ↦ i8 via trunc`); a pass-through
    // operand left the runner storing the raw float carrier in a number slot
    //. Same-family provable ascriptions stay pass-through and
    // keep no conversion.
    let dump = dump_source(
        r"
functio ascriptiones() → numerus ⇥ textus {
  sit numerus truncatum ← 1.9 ↦ numerus via trunc
  sit i8 saturatum ← 300.0 ↦ i8 via trunc
  sit i32 idem ← 7 ∷ i32
  redde truncatum
}",
    );

    assert_eq!(dump.matches("runtime convert runtime").count(), 2, "{dump}");
    assert!(!dump.contains("runtime convert cast"), "{dump}");
}

#[test]
// ===========================================================================
// Section I: Collection runtime methods — list, tabula, copia, text, intervallum
// ===========================================================================

fn lowers_collection_runtime_methods_to_intrinsics() {
    let dump = dump_source(
        r"
incipit {
    varia lista<numerus> items ← vacua
    items.appende(1)
    nota items.longitudo()
    nota items.primus()
}
",
    );

    assert!(dump.contains("runtime collection append"));
    assert!(dump.contains("runtime collection length"));
    assert!(dump.contains("runtime collection first"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_list_mutatio_methods() {
    let dump = dump_source(
        r"
incipit {
    varia _ res ← [3, 1, 2] ∷ lista<numerus>
    res.appende(4)
    sit _ primusremotus ← res.decapita()
    sit _ ultimusremotus ← res.detrahe()
    res.inverte()
    res.ordina()
    nota res, primusremotus, ultimusremotus
}
",
    );

    assert!(dump.contains("runtime collection append"));
    assert!(dump.contains("runtime collection remove_first"));
    assert!(dump.contains("runtime collection reverse_in_place"));
    assert!(dump.contains("runtime collection sort"));
    assert!(dump.contains("_0 = %"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
    assert!(!dump.contains("path that does not resolve to a local value"));
}

#[test]
fn lowers_list_sort_direction_policy_and_forwarded_clones() {
    let en_pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("English locale pack");
    let source = r#"
class Item {
    mut int key
}

fn order_copy<via Dir ∈ [asc, desc]>(list<int> xs) → list<int> {
    return xs.sorted<via Dir>()
}

fn order_in_place<via Dir ∈ [asc, desc]>(mut list<int> xs) {
    xs.sort<via Dir>()
}

main {
    mut list<int> xs ← [3, 1, 2]
    xs.sort<via desc>()
    let list<int> ys ← xs.sorted<via desc>()
    mut list<Item> items ← [Item { key = 2 }, Item { key = 1 }]
    items.sort<via desc>(Item item ∴ item.key)
    let list<int> fwd_asc ← order_copy<via asc>(xs)
    let list<int> fwd_desc ← order_copy<via desc>(xs)
    order_in_place<via desc>(mut xs)
    print ys.length(), fwd_asc.length(), fwd_desc.length()
}
"#;
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_resolved_locale_pack(en_pack);
    let session = Session::new(config.clone());
    let mut unit = crate::driver::analyze_source(&session, "sort_policy.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    crate::driver::qualify_for_target(&mut unit, &config, "sort_policy.fab", source)
        .expect("qualification specializes forwarded policy clones");
    let specialized_names: Vec<String> = unit
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            crate::hir::HirItemKind::Function(func) => Some(unit.interner.resolve(func.name).to_owned()),
            _ => None,
        })
        .collect();
    assert!(
        specialized_names
            .iter()
            .any(|name| name == "order_copy__ascendens"),
        "ascending specialized clone missing: {specialized_names:?}"
    );
    assert!(
        specialized_names
            .iter()
            .any(|name| name == "order_copy__descendens"),
        "descending specialized clone missing: {specialized_names:?}"
    );
    assert!(
        specialized_names
            .iter()
            .any(|name| name == "order_in_place__descendens"),
        "in-place descending specialized clone missing: {specialized_names:?}"
    );
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
    assert!(
        dump.contains("runtime collection reverse"),
        "descending sort must bracket with reverse:\n{dump}"
    );
    assert!(
        dump.contains("runtime collection sort_by_keys"),
        "keyed descending sort must use sort_by_keys:\n{dump}"
    );
}

#[path = "lower_tuple_sort_test.rs"]
mod lower_tuple_sort_test;

#[cfg(feature = "interpreter")]
#[test]
fn executes_list_sort_direction_policy_corpus_cases_on_mir_runner() {
    let en_pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("English locale pack");
    let la_pack = crate::locale::latin_locale_pack();
    for (name, pack, fixture) in [
        (
            "sort-method-direction-policy",
            en_pack.clone(),
            include_str!("../../../../corpus/behavior/ordina-key/sort-method-direction-policy/main.fab"),
        ),
        (
            "sort-method-direction-policy-la",
            la_pack.clone(),
            include_str!("../../../../corpus/behavior/ordina-key/sort-method-direction-policy-la/main.fab"),
        ),
        (
            "sort-method-direction-policy-forward",
            en_pack,
            include_str!("../../../../corpus/behavior/ordina-key/sort-method-direction-policy-forward/main.fab"),
        ),
        (
            "sort-method-direction-policy-forward-la",
            la_pack,
            include_str!("../../../../corpus/behavior/ordina-key/sort-method-direction-policy-forward-la/main.fab"),
        ),
    ] {
        let (_, rest) = fixture.split_once("+++ faber\n").expect("faber section");
        let (source, expected) = rest
            .split_once("\n+++ text stdout\n")
            .expect("stdout section");
        let expected_lines: Vec<&str> = expected.lines().collect();
        let config = Config::default()
            .with_target(Target::MirClif)
            .with_resolved_locale_pack(pack);
        let session = Session::new(config);
        let mut host = crate::mir::BufferHost::default();
        crate::mir::run_source(&session, name, source, &mut host)
            .unwrap_or_else(|error| panic!("{name} must run cleanly: {error:?}"));
        assert_eq!(host.stdout_lines, expected_lines, "stdout mismatch for {name}");
    }
}

#[test]
fn lowers_list_copy_view_methods() {
    let dump = dump_source(
        r"
incipit {
    sit _ res ← [1, 2, 3, 4, 5] ∷ lista<numerus>
    sit _ sectio ← res.sectio(1, 4)
    sit _ primaduo ← res.prima(2)
    sit _ ultimaduo ← res.ultima(2)
    sit _ omissaduo ← res.omissa(2)
    nota sectio, primaduo, ultimaduo, omissaduo
}
",
    );

    assert!(dump.contains("runtime collection slice"));
    assert!(dump.contains("runtime collection take"));
    assert!(dump.contains("runtime collection take_last"));
    assert!(dump.contains("runtime collection drop_first"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
    assert!(!dump.contains("path that does not resolve to a local value"));
}

#[test]
fn lowers_byte_list_count_windows_through_the_checked_helper() {
    let dump = dump_source(
        r"
incipit {
    sit _ octeti ← |01 02 03|
    sit _ ultimaduo ← octeti.ultima(2)
    sit _ omissaduo ← octeti.omissa(1)
    nota ultimaduo, omissaduo
}
",
    );

    assert!(dump.contains("try_call f1"));
    assert!(dump.contains("try_call f2"));
    assert!(dump.contains("runtime collection take_last"));
    assert!(dump.contains("runtime collection drop_first"));
    assert!(dump.contains("return_error"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_tensor_length_to_collection_length() {
    let dump = dump_source(
        r"
incipit {
    sit tensor<f32, []> empty_tensor ← vacua
    nota empty_tensor.longitudo()
}
",
    );

    assert!(dump.contains("runtime collection length"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_tensor_intrinsic_methods_to_collection_ops() {
    let dump = dump_source(
        r"
incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    varia tf32[2, 2] grid ← flat ↦ tf32[2, 2]
    nota grid.shape()
    sit tf32[4] reshaped ← grid.reshape([4]).materialize()
    grid.ponde([0, 0], 9.0)
    sit f32 corner ← grid.accipe([0, 0])
    varia tf32[2, 2] filler ← tf32[2, 2] {}.reple(1.0)
    filler.reple(4.0)
    sit tf32[1, 2] slice ← grid.sectio(0, 1)
    sit lista<f32> out ← slice.flatten()
    sit tf32[2, 2] sum ← grid + filler
    sit tf32[2, 2] diff ← sum - filler
    sit tf32[2, 2] prod ← diff ⊙ grid
    nota prod.summa()
    nota prod.mean()
    nota reshaped.longitudo()
    nota corner
    nota out.longitudo()
}
",
    );

    for op in [
        "tensor_from_flat",
        "tensor_shape",
        "tensor_reshape",
        "tensor_set",
        "tensor_get",
        "tensor_create",
        "tensor_fill",
        "tensor_slice",
        "tensor_flatten",
        "tensor_add",
        "tensor_sub",
        "tensor_mul",
        "sum",
        "tensor_mean",
    ] {
        assert!(dump.contains(&format!("runtime collection {op}")), "missing {op} in:\n{dump}");
    }
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_symbolic_count_preserving_formata_to_tensor_reshape() {
    let case = include_str!("../../../../corpus/behavior/tensor-type-directed/symbolic-formata-static-count/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    let dump = dump_source(source);
    assert!(
        dump.contains("runtime collection tensor_reshape"),
        "missing tensor_reshape in:\n{dump}"
    );
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_assert_proven_symbolic_formata_to_tensor_reshape() {
    let case = include_str!("../../../../corpus/behavior/tensor-type-directed/formata-assert-count-proof/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    let dump = dump_source(source);
    assert!(
        dump.contains("runtime collection tensor_reshape"),
        "missing tensor_reshape in:\n{dump}"
    );
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_generic_tensor_formata_to_tensor_reshape() {
    let dump = dump_source(
        r"
incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    varia tf32[2, 2] grid ← flat ↦ tf32[2, 2]
    sit tf32[4] view ← grid.formata<tf32[4]>()
    nota view.longitudo()
}
",
    );

    assert!(
        dump.contains("runtime collection tensor_reshape"),
        "missing tensor_reshape in:\n{dump}"
    );
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

fn assert_list_to_tensor_conversion_lowers_to_tensor_from_flat(source: &str) {
    let dump = dump_source(source);
    assert!(
        dump.contains("runtime collection tensor_from_flat"),
        "missing tensor_from_flat in:\n{dump}"
    );
    assert!(
        !dump.contains("runtime convert runtime"),
        "unexpected generic convert in:\n{dump}"
    );
}

#[test]
fn lowers_shaped_list_to_tensor_conversion_to_tensor_from_flat() {
    assert_list_to_tensor_conversion_lowers_to_tensor_from_flat(
        r"
incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    sit tf32[2, 2] grid ← flat ↦ tf32[2, 2]
    nota grid.shape()
}
",
    );
}

#[test]
fn lowers_rectangular_list_literal_to_tensor_conversion_to_tensor_from_flat() {
    assert_list_to_tensor_conversion_lowers_to_tensor_from_flat(
        r"
incipit {
    sit tf32[2, 2] grid ← [[1.0, 2.0], [3.0, 4.0]] ↦ tf32[2, 2]
    nota grid.shape()
}
",
    );
}

#[test]
fn lowers_literal_list_to_narrow_float_tensor_conversion_to_tensor_from_flat() {
    // Typecheck admits the literal's untyped float constants into the `f32`
    // tensor element (padded snapshot route); lowering must take the same
    // route instead of leaving a generic aggregate-to-aggregate convert.
    assert_list_to_tensor_conversion_lowers_to_tensor_from_flat(
        r"
incipit {
    sit tf32[3] row ← [1.0, 2.0, 3.0] ↦ tf32[3]
    nota row.longitudo()
}
",
    );
}

#[test]
fn lowers_set_runtime_methods_to_intrinsics() {
    let dump = dump_source(
        r"
incipit {
    varia copia<numerus> left ← vacua
    varia copia<numerus> right ← vacua
    left.adde(1)
    right.adde(2)
    nota left.habet(1)
    nota left.dele(1)
    nota left.vacua()
    nota left.unio(right)
    nota left.intersectio(right)
    nota left.differentia(right)
    nota left.symmetrica(right)
    nota left.subseteq(right)
    nota left.supseteq(right)
    nota left.subset(right)
    nota left.supset(right)
}
",
    );

    assert!(dump.contains("runtime collection append"));
    assert!(dump.contains("runtime collection contains"));
    assert!(dump.contains("runtime collection delete"));
    assert!(dump.contains("runtime collection is_empty"));
    assert!(dump.contains("runtime collection union"));
    assert!(dump.contains("runtime collection intersection"));
    assert!(dump.contains("runtime collection difference"));
    assert!(dump.contains("runtime collection symmetric_difference"));
    assert!(dump.contains("runtime collection is_subset"));
    assert!(dump.contains("runtime collection is_superset"));
    assert!(dump.contains("runtime collection is_strict_subset"));
    assert!(dump.contains("runtime collection is_strict_superset"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_set_inclusion_glyphs_to_collection_ops() {
    let dump = dump_source(
        r"
incipit {
    varia copia<numerus> left ← vacua
    left.adde(1)
    varia copia<numerus> right ← vacua
    right.adde(1)
    right.adde(2)
    nota left ⊂ right
    nota left ⊆ right
    nota right ⊃ left
    nota right ⊇ left
}
",
    );

    assert!(dump.contains("runtime collection is_strict_subset"));
    assert!(dump.contains("runtime collection is_subset"));
    assert!(dump.contains("runtime collection is_strict_superset"));
    assert!(dump.contains("runtime collection is_superset"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_value_and_range_clamp_methods_to_interval_clamp() {
    let dump = dump_source(
        r"
incipit {
    sit intervallum<numerus> bounds ← 0‥10
    sit numerus exclusive ← bounds.clamp(15)
    sit numerus inclusive ← (0…10).clamp(15)
    sit intervallum<numerus> wide ← 0…20
    sit intervallum<numerus> narrowed ← wide.clamp(bounds)
    nota exclusive
    nota inclusive
    nota narrowed
}
",
    );

    assert_eq!(dump.matches("runtime collection interval_clamp").count(), 3, "{dump}");
}

#[test]
fn lowers_range_clamp_to_interval_clamp() {
    let dump = dump_source(
        r"
incipit {
    sit intervallum<numerus> wide ← 0‥10
    nota wide.clamp(2…8)
}
",
    );

    assert!(dump.contains("runtime collection interval_clamp"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_map_runtime_methods_to_intrinsics() {
    let dump = dump_source(
        r#"
incipit {
    varia tabula<textus, numerus> items ← vacua
    items.pone("a", 1)
    nota items.accipe("a")
    nota items.habet("a")
    nota items.dele("a")
    nota items.claves()
    nota items.valores()
    nota items.longitudo()
    nota items.vacua()
}
"#,
    );

    assert!(dump.contains("runtime collection put"));
    assert!(dump.contains("runtime collection index"));
    assert!(dump.contains("runtime collection contains"));
    assert!(dump.contains("runtime collection delete"));
    assert!(dump.contains("runtime collection keys"));
    assert!(dump.contains("runtime collection values"));
    assert!(dump.contains("runtime collection length"));
    assert!(dump.contains("runtime collection is_empty"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn edge_empty_map_has_lowers_to_collection_contains() {
    let dump = dump_source(
        r#"
incipit {
    sit tabula<textus, numerus> items ← vacua
    nota items.habet("a")
}
"#,
    );

    assert!(
        dump.contains("runtime collection contains"),
        "habet on empty tabula must lower to contains: {dump}"
    );
    assert!(
        dump.contains("construct map:"),
        "empty tabula init must lower to construct map: {dump}"
    );
}

#[test]
fn lowers_text_runtime_methods_to_intrinsics() {
    let dump = dump_source(
        r#"
incipit {
    sit _ nuntius ← " Ave Roma "
    nota nuntius.longitudo()
    nota nuntius.sectio(1, 4)
    nota nuntius.continet("Roma")
    nota nuntius.initium(" Ave")
    nota nuntius.finis(" ")
    nota nuntius.maiuscula()
    nota nuntius.minuscula()
    nota nuntius.recide()
    nota nuntius.divide(" ")
    nota nuntius.muta("Roma", "Munde")
}
"#,
    );

    assert!(dump.contains("runtime collection length"));
    assert!(dump.contains("runtime collection slice"));
    assert!(dump.contains("runtime collection contains"));
    assert!(dump.contains("runtime collection starts_with"));
    assert!(dump.contains("runtime collection ends_with"));
    assert!(dump.contains("runtime collection uppercase"));
    assert!(dump.contains("runtime collection lowercase"));
    assert!(dump.contains("runtime collection trim"));
    assert!(dump.contains("runtime collection split"));
    assert!(dump.contains("runtime collection replace"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_text_get_to_collection_index_intrinsic() {
    // LIB-MIR fire-22 F2 regression: lock the Text `accipe` registry row
    // (radix 43c0102ba). Without the row, collection_method_op → lookup
    // for (Text, accipe, 1) → None, and the call fails with the deferred
    // "method call before runtime/provider MIR lowering" diagnostic.
    let dump = dump_source(
        r#"
incipit {
    sit textus nuntius ← "Ave Roma"
    nota nuntius.accipe(0)
}
"#,
    );

    assert!(
        dump.contains("runtime collection index"),
        "textus.accipe must lower to the collection Index intrinsic: {dump}"
    );
    assert!(
        !dump.contains("method call before runtime/provider MIR lowering"),
        "textus.accipe must not fall through to the deferred method-call diagnostic: {dump}"
    );
    assert!(dump.contains("return"), "lowering must reach return: {dump}");
}

#[test]
fn edge_empty_text_length_lowers_to_collection_length() {
    let dump = dump_source(
        r#"
incipit {
    sit _ len ← "".longitudo()
    nota len
}
"#,
    );

    assert!(
        dump.contains("runtime collection length(const string sym#"),
        "empty string len must lower to collection length on const: {dump}"
    );
    assert!(dump.contains("return"), "lowering must reach return: {dump}");
    assert!(!dump.contains("method call before runtime/provider MIR lowering"), "{dump}");
}

#[test]
fn lowers_numeric_runtime_methods_to_intrinsics() {
    let dump = dump_source(
        r"
incipit {
    sit numerus n ← -7
    nota n.abs()
    nota n.sign()
    nota n.minimus(3)
    nota n.maximus(3)

    sit fractus f ← -3.75
    nota f.abs()
    nota f.sign()
    nota f.minimus(2.5)
    nota f.maximus(2.5)
    nota f.approximata(3.8, 0.1)
    nota f.round()
    nota f.floor()
    nota f.ceiling()
    nota f.truncate()
}
",
    );

    assert!(dump.contains("runtime collection absolute"));
    assert!(dump.contains("runtime collection signum"));
    assert!(dump.contains("runtime collection minimum"));
    assert!(dump.contains("runtime collection maximum"));
    assert!(dump.contains("runtime collection approximate"));
    assert!(dump.contains("runtime collection round"));
    assert!(dump.contains("runtime collection floor"));
    assert!(dump.contains("runtime collection ceiling"));
    assert!(dump.contains("runtime collection truncate"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn float_rounding_methods_and_glyphs_lower_to_matching_operations() {
    for (method, glyph, operation) in [
        ("f.round()", Some("⌊f⌉"), "round"),
        ("f.floor()", Some("⌊f⌋"), "floor"),
        ("f.ceiling()", Some("⌈f⌉"), "ceiling"),
        ("f.truncate()", None, "truncate"),
    ] {
        for expression in std::iter::once(method).chain(glyph) {
            let source = format!("incipit {{ sit fractus f ← -3.75 nota {expression} }}");
            let dump = dump_source(&source);
            for candidate in ["round", "floor", "ceiling", "truncate"] {
                let needle = format!("runtime collection {candidate}");
                assert_eq!(dump.contains(&needle), candidate == operation, "{expression}: {dump}");
            }
            assert!(!dump.contains("method call before runtime/provider MIR lowering"), "{dump}");
        }
    }
}

#[test]
fn lowers_power_to_exponentiation_identity() {
    // `power` is a CodegenOnly numeric registry row (no `MirCollectionOp`
    // surface). Float receivers lower to IEEE 754 `pow` (operator ruling
    // 2026-09-24) composed from existing MIR ops — special-case branches, an
    // exact squaring path, and `(y · ln(x)).exp()` — no new MIR op. Regression for the PKG001
    // "method call before runtime/provider MIR lowering" the gradus nn.fab
    // `_exponens` (`(2.718281828459045 ∷ f32).power(x)`) tripped on the
    // PML4 FMIR lane (fails on revert of the `lower_potentia` arm).
    let source = r"
functio _exponens(f32 x) → f32 ⇥ textus {
    redde (2.718281828459045 ∷ f32).power(x)
}
";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the IEEE pow MIR must validate (special-case/power/join blocks reachable)");
    let dump = dump_program(lowered.validated.program());
    assert!(
        !dump.contains("method call before runtime/provider MIR lowering"),
        "potentia must not trip the unsupported-method fallthrough: {dump}"
    );
    assert!(
        dump.contains("log ") && dump.contains("exp "),
        "the exponentiation identity (exp(exp·ln(base))) must compose from MIR unary ops: {dump}"
    );
    assert!(dump.contains("branch "), "the IEEE special-case branches must appear: {dump}");
}

#[test]
fn lowers_collection_higher_order_methods_with_synthetic_closures() {
    let dump =
        dump_source(r"functio evens(lista<numerus> xs) → lista<numerus> { redde xs.filtrata(numerus x ∴ x % 2 ≡ 0) }");

    assert!(dump.contains("runtime collection length"));
    assert!(dump.contains("runtime collection append"));
    assert!(dump.contains("call f1"));
    assert!(!dump.contains("collection higher-order methods before callable-value MIR lowering"));
}

#[test]
fn lowers_nested_collection_higher_order_synthetic_closures() {
    let dump = dump_source(
        r"functio counts(lista<numerus> xs) → lista<numerus> {
  redde xs.mappata(numerus x ∴ [x].filtrata(numerus y ∴ y ≽ 0).longitudo())
}",
    );

    assert!(dump.contains("function f1"));
    assert!(dump.contains("function f2"));
    assert!(dump.contains("call f2"));
    assert!(dump.contains("call f1"));
}

#[test]
fn routed_u32_case_builds_device_program() {
    let case = include_str!(
        "../../../../corpus/behavior/device-programs/unmasked-runtime-sized-routed-u32-matrix-product/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout")
        .unwrap()
        .0;
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit =
        crate::driver::analyze_source(&session, "routed.fab", source, AnalyzeRequest::default()).expect("analysis");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering");
    let routed = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "routed_matmul")
        })
        .expect("routed_matmul MIR function");
    let (program, _) = radix_kir_lower::device_program::build_device_program(
        &lowered.validated,
        &lowered.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
    )
    .expect("device program");
    assert!(
        program
            .kernels
            .iter()
            .any(|kernel| kernel.function == routed.id),
        "device program must contain routed_matmul: {:?}",
        program.kernels
    );
}

#[test]
fn production_named_public_kernel_metadata_reaches_device_program_selection() {
    let unit = analyze(
        r"
@ nucleum
@ publica
functio publica_entry(f32 value) → f32 {
    redde value
}

@ nucleum
functio privata_helper(f32 value) → f32 {
    redde value
}
",
    );
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    let (program, _semantics) = radix_kir_lower::device_program::build_device_program(
        &lowered.validated,
        &lowered.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
    )
    .expect("device-program admission succeeds");

    assert_eq!(program.kernels.len(), 1, "only the public named kernel is admitted");
    let admitted = &program.kernels[0];
    // ca2499dc-3.1: the admitted entry carries the compiler-owned `k<id>`
    // spelling; the source name survives only as decoration.
    assert_eq!(
        admitted.entry, "k0",
        "the public named kernel is the selected entry under its k<id> name"
    );
}

#[test]
fn lowers_map_callback_to_result_element_type() {
    let dump = dump_source(
        r#"functio labels(lista<numerus> xs) → lista<textus> {
  redde xs.mappata(numerus x → textus ∴ "§"(x))
}"#,
    );

    assert!(dump.contains("function f1 -> ty#0"));
    assert!(dump.contains("call f1"));
    assert!(dump.contains("runtime collection append"));
}

#[test]
fn lowers_captured_collection_callback_environment() {
    let dump = dump_source(
        r"functio scale(lista<numerus> xs, numerus factor) → lista<numerus> {
  redde xs.mappata(numerus x ∴ x * factor)
}",
    );

    assert!(dump.contains("construct closure_env env"), "{dump}");
    assert!(dump.contains("call closure f"), "{dump}");
    assert!(dump.contains(".env"), "{dump}");
    assert!(!dump.contains("path that does not resolve to a local value"), "{dump}");
}

#[test]
fn lowers_list_reduce_with_synthetic_reducer() {
    let dump = dump_source(
        r"functio total(lista<numerus> xs) → numerus {
  redde xs.reducta((numerus acc, numerus x) ∴ acc + x, 0)
}",
    );

    assert!(dump.contains("runtime collection length"));
    assert!(dump.contains("function f1"));
    assert!(dump.contains("call f1"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
    assert!(!dump.contains("path that does not resolve to a local value"));
}

#[test]
fn lowers_list_cumulate_with_synthetic_reducer() {
    let dump = dump_source(
        r"functio prefixes(lista<numerus> xs) → lista<numerus> {
  redde xs.cumulata((numerus acc, numerus x) ∴ acc + x, 0)
}",
    );

    assert!(dump.contains("runtime collection length"));
    assert!(dump.contains("runtime collection append"));
    assert!(dump.contains("function f1"));
    assert!(dump.contains("call f1"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
    assert!(!dump.contains("path that does not resolve to a local value"));
}

#[test]
fn collection_callback_errors_do_not_publish_synthetic_functions() {
    use crate::hir::{DefId, HirExpression, HirExpressionKind, HirId, HirParam, HirParamMode};
    use crate::lexer::{Span, Symbol};
    use crate::semantic::{Primitive, TypeTable};

    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let list = types.array(numerus);
    let span = Span::default();
    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(DefId(0), Symbol(0), list, crate::hir::HirParamMode::Owned, span);

    let receiver = HirExpression { id: HirId(0), kind: HirExpressionKind::Path(DefId(0)), ty: Some(list), span };
    let callback_body = unsupported_range_expr(numerus, span, 1);
    let closure = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Closure(
            vec![HirParam {
                def_id: DefId(1),
                name: Symbol(1),
                ty: numerus,
                mode: HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span,
            }],
            Some(numerus),
            None,
            Box::new(callback_body),
        ),
        ty: None,
        span,
    };
    let expr = HirExpression { id: HirId(5), kind: HirExpressionKind::Empty, ty: Some(list), span };

    assert!(builder.lower_mappata(&receiver, &closure, &expr).is_none());
    assert_eq!(builder.take_synthetic_functions().len(), 0);
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_verte_cast_before_aggregate_mir_lowering_not_yet"
    );
}

#[test]
fn rejects_assignment_targets_that_are_not_places() {
    use crate::hir::{DefId, HirExpression, HirExpressionKind, HirId, HirLiteral};
    use crate::lexer::Symbol;
    use crate::semantic::{Primitive, TypeTable};

    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let span = crate::lexer::Span::default();
    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(DefId(0), Symbol(0), numerus, crate::hir::HirParamMode::Owned, span);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    let path = HirExpression { id: HirId(0), kind: HirExpressionKind::Path(DefId(0)), ty: Some(numerus), span };
    let one =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Literal(HirLiteral::Int(1)), ty: Some(numerus), span };
    let lhs = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Binary(crate::hir::HirBinOp::Add, Box::new(path), Box::new(one)),
        ty: Some(numerus),
        span,
    };
    let rhs =
        HirExpression { id: HirId(3), kind: HirExpressionKind::Literal(HirLiteral::Int(2)), ty: Some(numerus), span };
    let assignment = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Assign(Box::new(lhs), Box::new(rhs)),
        ty: Some(numerus),
        span,
    };

    assert!(builder.lower_assignment_expr(&assignment).is_none());
    assert!(builder.blocks[0].statements.is_empty());
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_assignment_target_that_is_not_an_addressable_place_not_yet"
    );
}

#[test]
fn function_builder_hir_visitor_lowers_statement_blocks() {
    use crate::hir::{HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirStatement, HirStatementKind};
    use crate::semantic::{Primitive, TypeTable};

    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let span = crate::lexer::Span::default();
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    let block = HirBlock {
        statements: vec![HirStatement {
            id: HirId(0),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: Some(numerus),
                span,
            })),
            span,
        }],
        expr: None,
        span,
        ..Default::default()
    };

    <FunctionBuilder as HirVisitor>::visit_block(&mut builder, &block);

    assert!(builder.errors.is_empty());
    assert_eq!(builder.temps.len(), 1);
    assert_eq!(builder.blocks[0].statements.len(), 1);
    assert!(matches!(
        builder.blocks[0]
            .terminator
            .as_ref()
            .map(|terminator| &terminator.kind),
        Some(MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))))
    ));
}

#[test]
fn function_builder_expr_visitor_emits_value_mir() {
    use crate::hir::{HirBinOp, HirExpression, HirExpressionKind, HirId, HirLiteral};
    use crate::mir::MirPlaceBase;
    use crate::semantic::{Primitive, TypeTable};

    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let span = crate::lexer::Span::default();
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    let lhs =
        HirExpression { id: HirId(0), kind: HirExpressionKind::Literal(HirLiteral::Int(1)), ty: Some(numerus), span };
    let rhs =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Literal(HirLiteral::Int(2)), ty: Some(numerus), span };
    let expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Binary(HirBinOp::Add, Box::new(lhs), Box::new(rhs)),
        ty: Some(numerus),
        span,
    };

    let operand = <FunctionBuilder as HirExpressionLoweringVisitor>::lower_expr_value(&mut builder, &expr);

    assert_eq!(operand, Some(MirOperand::Temp(MirTempId(0))));
    assert!(builder.errors.is_empty());
    assert_eq!(builder.temps.len(), 1);
    assert!(matches!(
        builder.blocks[0].statements.first().map(|stmt| &stmt.kind),
        Some(MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Temp(MirTempId(0)), .. }, value })
            if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Add, .. })
    ));
}

#[test]
fn lowers_do_catch_handler_error_message_projection() {
    let dump = dump_source(
        r#"
incipit {
    fac {
        iace "simulated failure"
    } cape err {
        nota "Caught error: §"(err.nuntius)
    }
}
"#,
    );
    assert!(dump.contains("_0 = %0: ty#0\n    goto bb1"));
    assert!(dump.contains("runtime diagnostic nota"));
    assert!(!dump.contains("field sym#"));
}

#[test]
fn const_deferred_local_declares_without_zero_init() {
    let dump = dump_source(
        r"
functio scale(bivalens compact, numerus base) → numerus {
    sit numerus factor
    si compact { factor ← 10 } secus { factor ← 100 }
    redde base * factor
}
",
    );
    assert!(dump.contains("let _"));
    assert!(!dump.contains("_0 = const int 0"));
}

#[test]
fn lowers_optional_struct_field_with_type_zero() {
    let source = r#"
genus User {
    varia textus name
    varia textus email sponte
}
incipit {
    sit User u ← User { name = "Ada" }
    nota u.name
}
"#;
    let mut unit = analyze(source);
    let name_field = unit.interner.intern("name");
    let email_field = unit.interner.intern("email");
    let ada = unit.interner.intern("Ada");
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("MIR lowering succeeds");

    let fields = program
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Construct { aggregate, .. } if matches!(aggregate.kind, MirAggregateKind::Struct(_)) => {
                match &aggregate.fields {
                    MirAggregateFields::Named(named) => Some(named.as_slice()),
                    _ => None,
                }
            }
            _ => None,
        })
        .expect("struct literal lowers to construct struct");

    assert_eq!(fields.len(), 2, "expected explicit name plus sponte email fill");

    let name = fields
        .iter()
        .find(|field| field.name == name_field)
        .expect("name field present in struct construct");
    let email = fields
        .iter()
        .find(|field| field.name == email_field)
        .expect("email sponte field present in struct construct");

    assert_eq!(
        name.value,
        MirOperand::Constant(MirConstant::String(ada)),
        "provided name literal must lower unchanged"
    );
    assert_eq!(
        email.value,
        MirOperand::Constant(MirConstant::Nil),
        "omitted sponte email must receive nihil"
    );
}

#[test]
fn lowers_multi_arm_nullable_optional_struct_field_to_nil_zero() {
    let source = r#"
genus User {
    varia textus name
    varia textus ∪ numerus ∪ nihil tag sponte
}
incipit {
    sit User u ← User { name = "Ada" }
    nota u.name
}
"#;
    let mut unit = analyze(source);
    let tag_field = unit.interner.intern("tag");
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("MIR lowering succeeds");

    let fields = program
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Construct { aggregate, .. } if matches!(aggregate.kind, MirAggregateKind::Struct(_)) => {
                match &aggregate.fields {
                    MirAggregateFields::Named(named) => Some(named.as_slice()),
                    _ => None,
                }
            }
            _ => None,
        })
        .expect("struct literal lowers to construct struct");

    let tag = fields
        .iter()
        .find(|field| field.name == tag_field)
        .expect("tag sponte field present in struct construct");

    assert_eq!(
        tag.value,
        MirOperand::Constant(MirConstant::Nil),
        "multi-arm unions that include nihil keep the MIR zero-init policy"
    );
}

#[test]
fn lowers_optional_prefix_before_defaulted_param() {
    let dump = dump_source(
        r"
functio f(textus a sponte, numerus b sponte vel 1) → numerus {
    redde b
}
incipit {
    nota f()
}
",
    );
    assert!(dump.contains("const nil"));
    assert!(dump.contains("const int 1"));
}

#[test]
// ===========================================================================
// Section J: Closures, callable values, captured environments
// ===========================================================================

fn lowers_callable_closure_values_and_indirect_calls() {
    let dump = dump_source(
        r"incipit {
  sit _ duplica ← numerus x ∴ x * 2
  nota duplica(5)
}",
    );
    assert!(dump.contains("const function"));
    assert!(dump.contains("%0 = const function f1"), "{dump}");
    assert!(dump.contains("_0 = %0"), "{dump}");
    assert!(dump.contains("call _0(const int 5)"));
    assert!(!dump.contains("closures before callable-value MIR lowering"));
    assert!(!dump.contains("indirect calls before callable-value MIR lowering"));
}

#[test]
fn lowers_captured_closure_environment_layout() {
    let dump = dump_source(
        r"incipit {
  sit _ base ← 10
  sit _ adde ← numerus x ∴ x + base
  nota adde(5)
}",
    );
    assert!(dump.contains("construct closure_env env"), "{dump}");
    assert!(dump.contains("closure f"), "{dump}");
    assert!(dump.contains(".env"), "{dump}");
    assert!(dump.contains("call closure f"), "{dump}");
    assert!(dump.contains("env env1 via %0(const int 5)"), "{dump}");
    assert!(!dump.contains("path that does not resolve to a local value"), "{dump}");
}

#[test]
fn lowers_failable_captured_closure_call_to_try_call() {
    let dump = dump_source(
        r"incipit {
  sit _ base ← 10
  sit _ adde ← (numerus x) → numerus ⇥ textus ∴ x + base
  fac {
    sit _ value ← adde(5)
    nota value
  }
  cape err {
    nota err
  }
}",
    );
    assert!(dump.contains("call closure f"), "{dump}");
    assert!(dump.contains("try_call closure f"), "{dump}");
    assert!(dump.contains("error"), "{dump}");
}

#[test]
fn validates_captured_closure_callee_environment_function_match() {
    let unit = analyze(
        r"incipit {
  sit _ base ← 10
  sit _ adde ← numerus x ∴ x + base
  nota adde(5)
}",
    );
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    let mut corrupted_context = lowered.validated.validation().clone();
    let environment_id = corrupted_context
        .closure_environments
        .keys()
        .next()
        .copied()
        .expect("captured closure environment recorded");
    corrupted_context
        .closure_environments
        .get_mut(&environment_id)
        .expect("captured closure environment metadata")
        .function = MirFunctionId(999);

    let errors =
        validate_program(lowered.validated.program(), &corrupted_context).expect_err("corrupt closure metadata fails");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "mir_validation_closure_callee_function_does_not_match_environment_metadata"),
        "{errors:#?}"
    );
}

#[test]
fn lowers_nested_captured_closure_environment_layout() {
    let dump = dump_source(
        r"incipit {
  sit _ base ← 10
  sit _ maker ← numerus y ∴ numerus z ∴ z + y + base
  sit _ adde ← maker(2)
  nota adde(5)
}",
    );
    assert!(dump.matches("construct closure_env env").count() >= 2, "{dump}");
    assert!(dump.contains(".env"), "{dump}");
    assert!(dump.contains("call closure f"), "{dump}");
    assert!(dump.contains("env env1 via %0(const int 2)"), "{dump}");
    assert!(dump.contains("call _2(const int 5)"), "{dump}");
    assert!(!dump.contains("path that does not resolve to a local value"), "{dump}");
}

#[test]
fn rejects_legacy_typed_call_statement_for_mir() {
    let result = crate::driver::compile(
        &crate::Session::new(crate::Config::default().with_latin_locale()),
        "legacy-ad.fab",
        r#"incipit {
  ad "fasciculus:lege" ("salve.txt") → textus textus ⇥ textus {
    nota textus
  }
}"#,
        ModuleCompileRequest::default(),
    );
    assert!(
        !result.success(),
        "legacy typed ad statement should fail parse: {:?}",
        result.diagnostics
    );
}

#[test]
fn lowers_yield_yield_in_cursor_function() {
    let dump = dump_source(
        r"functio stream() fiunt → numerus {
  cede 1
  cede 2
}
incipit {
  nota stream()
}",
    );
    assert!(dump.contains("runtime cede"));
    assert!(!dump.contains("cede before async MIR lowering"));
}

#[test]
fn lowers_function_typed_class_field_call_as_value_callee() {
    let dump = dump_source(
        r"genus H {
  varia (numerus) → numerus f
}
incipit {
  sit _ h ← H { f = numerus x ∴ x + 100 }
  nota h.f(1)
  sit _ g ← h.f
  nota g(2)
}",
    );
    assert!(
        !dump.contains("method call before runtime/provider MIR lowering"),
        "a function-typed genus field call lowers as a value call:\n{dump}"
    );
    assert!(dump.contains("const int 1"), "both call arguments lower:\n{dump}");
    assert!(dump.contains("const int 2"), "both call arguments lower:\n{dump}");
    assert!(dump.contains("call "), "the value call is emitted:\n{dump}");
}

#[test]
fn arrowless_do_closure_head_lowers_without_return_clause() {
    let dump = dump_source(
        r"incipit {
  sit (numerus) → vacuum p ← numerus n ∴ fac { nota n }
  p(5)
  varia numerus total ← 0
  sit (numerus) → vacuum adde ← numerus n ∴ fac { total ← total + n }
  adde(21)
  nota total
}",
    );
    assert!(
        dump.contains("const function f"),
        "the capture-free closure constant lowers:\n{dump}"
    );
    assert!(
        dump.contains("construct closure_env env"),
        "the capturing closure lowers:\n{dump}"
    );
    assert!(dump.contains("call closure f"), "the capturing closure call lowers:\n{dump}");
    assert!(dump.contains("const int 21"), "the argument literal lowers:\n{dump}");
}

#[test]
// ===========================================================================
// Section K: Generic monomorphization & explicit type args
// ===========================================================================

fn generic_call_with_explicit_type_args_lowers_and_validates() {
    let source = r#"
functio identitas<T>(T x) → T {
    redde x
}

incipit {
    nota identitas<textus>("creata")
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("generic call-site MIR validates");
}

#[test]
fn generic_tensor_edge_resolves_builtin_and_custom_policies_in_mir_instances() {
    let source = include_str!(
        "../../../../corpus/reference/type/tensor-edge-policy-generic-forwarding/edge-policy-forwarding.fab"
    );
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("generic tensor edge policy calls lower to concrete MIR dispatches");

    // Inspect the actual instantiated fixture: this lowering currently erases the generic
    // policy argument, leaving concrete intrinsic dispatches rather than policy-typed slots.
    let types = lowered.validated.validation().types.as_table();
    let policy_slots = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| {
            function
                .locals
                .iter()
                .map(|slot| slot.ty)
                .chain(function.temps.iter().map(|slot| slot.ty))
                .chain(function.params.iter().map(|slot| slot.ty))
        })
        .filter(|ty| matches!(types.get(ty.semantic_id()), radix_types::Type::TensorEdgePolicy(_)))
        .count();
    assert_eq!(policy_slots, 0, "inspect instantiated MIR policy slots");

    let limes = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter())
        .flat_map(|block| block.statements.iter())
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                MirIntrinsic::TensorEdgePolicy(policy) => Some(policy),
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(limes.len(), 2, "both generic call sites must have an instantiated limes call");
    assert!(
        limes
            .iter()
            .any(|policy| matches!(policy, MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp))),
        "the builtin policy must resolve to its tagged MIR dispatch"
    );
    let custom = limes
        .iter()
        .find_map(|policy| match policy {
            MirEdgePolicy::Custom { policy_def, remap, transform } => Some((*policy_def, *remap, *transform)),
            MirEdgePolicy::Builtin(_) => None,
        })
        .expect("the custom policy must resolve to callback MIDs");
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .any(|function| function.id == custom.1),
        "the custom remap MID must resolve in the final program"
    );
    let Some(transform) = custom.2 else {
        panic!("the fixture's custom policy has a value transform");
    };
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .any(|function| function.id == transform),
        "the custom transform MID must resolve in the final program"
    );
}

#[test]
fn generic_enum_payload_binding_lowers_with_concrete_type() {
    let source = r#"
discretio Resultatus<T> {
    Ok { T valor },
    Err { textus nuntius }
}

functio describe(Resultatus<numerus> r) → textus {
    discerne r {
        casu Ok sit valor { redde "ok: §"(valor) }
        casu Err sit nuntius { redde "err: §"(nuntius) }
    }
}
"#;
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("generic enum payload MIR lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("generic enum payload MIR validates");
}

/// A generic `rope_norm<magnitudo d>(pos)` template lowers its compile-time dimension to
/// the existing symbolic shape-size MIR constant, so the non-AIR MIR
/// monomorphizer can bind it later. The path must never resolve to a runtime
/// local.
#[test]
fn generic_rope_dim_lowers_to_symbolic_shape_size_operand() {
    let source = r"
functio rope_q<T, magnitudo D, magnitudo d, magnitudo P>(tensor<T, [D, d]> input, tensor<T, [P, d, 3]> rota, varia tensor<T, [D, d]> output) → vacuum {
    output ⇇ input.rope<magnitudo d>(0, rota)
}
";
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("generic rope template must lower, not reject the size-param path");

    assert_eq!(lowered.generic_templates.len(), 1, "rope_q stays one generic template");
    let template = &lowered.generic_templates[0];
    let rope_calls = template
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => Some(call),
            _ => None,
        })
        .filter(|call| matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorRope)))
        .collect::<Vec<_>>();
    assert_eq!(rope_calls.len(), 1, "one tensor-rope call in the template");
    let call = rope_calls[0];
    assert!(
        matches!(call.args.get(1), Some(MirOperand::Constant(MirConstant::Int(0)))),
        "rope position stays a literal: {:?}",
        call.args
    );
    let Some(MirOperand::Constant(MirConstant::ShapeSize { shape, axis: None })) = call.args.get(2) else {
        panic!("rope dim must carry the symbolic size operand: {:?}", call.args);
    };
    match unit.types.get_index(*shape) {
        IndexExpr::Param(symbol) => assert_eq!(
            unit.interner.resolve(*symbol),
            "d",
            "the operand must reference the size parameter's own interned node"
        ),
        other => panic!("shape node must be the d parameter, got {other:?}"),
    }
}

#[test]
// Sparse tensor operations (interleaved with generic monomorphization above).
fn sparse_count_nonzero_lowers_to_distinct_runtime_operation() {
    let dump = dump_source(
        r"incipit {
    sit tf32[2, 2] dense ← [[1.0, 0.0], [0.0, 2.0]] ↦ tf32[2, 2]
    sit sf32[2, 2] sparse ← dense ↦ sf32[2, 2]
    nota sparse.count_nonzero()
}",
    );
    assert!(dump.contains("runtime collection sparse_nonzero_count("), "{dump}");
}

#[test]
fn sparse_representation_empty_access_and_densify_lower_distinctly() {
    let dump = dump_source(
        r"incipit {
    varia sf32[2, 3] sparse ← vacua
    sparse.ponde([0, 1], 4.0)
    sit _ value ← sparse.accipe([0, 1])
    sit tf32[2, 3] dense ← sparse.densata()
    nota value, dense.longitudo()
}",
    );
    assert!(dump.contains("construct sparse_tensor:"), "{dump}");
    assert!(dump.contains("runtime collection sparse_set("), "{dump}");
    assert!(dump.contains("runtime collection sparse_get("), "{dump}");
    assert!(dump.contains("runtime collection sparse_densify("), "{dump}");
    assert!(!dump.contains("construct tensor:"), "{dump}");
}

#[test]
fn sparse_shape_lowers_to_tensor_shape_and_validates() {
    let source = r"incipit {
    sit sf32[2, 3] sparse ← vacua
    sit _ shape ← sparse.shape()
    nota shape
}";
    let dump = dump_source(source);
    assert!(dump.contains("runtime collection tensor_shape("), "{dump}");

    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("sparsa shape MIR lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation()).expect("sparsa shape MIR validates");
}

#[test]
fn stage3_mir_closeout_preserves_interval_and_channel_operations() {
    let interval = dump_source(
        r"incipit {
    sit intervallum<numerus> left ← 0‥6
    sit intervallum<numerus> right ← 4…10
    sit _ overlap ← left.inter(right)
    sit _ values ← left ↦ lista<numerus>
    nota overlap, values
}",
    );
    assert!(interval.contains("construct interval_exclusive:"), "{interval}");
    assert!(interval.contains("runtime collection interval_intersect("), "{interval}");
    assert!(interval.contains("runtime collection interval_materialize("), "{interval}");

    let sermo = dump_source(
        r#"incipit {
    sit sermo stream ← ad 'runtime:echo' ("salve")
    itera ex stream.tuus<textus>().cursor() sit frame {
        adfirma frame.data ≡ "salve"
    }
}"#,
    );
    assert!(sermo.contains("runtime sermo_view_tuus("), "{sermo}");
    assert!(sermo.contains("runtime sermo_cursor("), "{sermo}");
    assert!(sermo.contains("runtime sermo_receive("), "{sermo}");
}

#[test]
fn mir_generic_call_with_composite_explicit_type_args_lowers_and_validates() {
    let source = r#"
functio identitas_lista<T>(lista<T> xs) → lista<T> {
    redde xs
}

incipit {
    sit lista<textus> xs ← ["creata"]
    sit lista<textus> ys ← identitas_lista<textus>(xs)
    nota ys
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("composite generic call-site MIR validates");
}

#[test]
fn mir_generic_call_with_nullable_return_lowers_and_validates() {
    let source = r#"
functio fortasse<T>(T x) → T ∪ nihil {
    redde x
}

incipit {
    sit textus ∪ nihil value ← fortasse<textus>("creata")
    nota value
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("nullable generic return MIR validates");
}

#[test]
fn collection_length_keeps_integer_call_result_when_context_is_nullable() {
    let source = r"
functio count(lista<fractus> values) → numerus ∪ nihil {
    redde values.longitudo()
}
";
    let unit = analyze(source);
    let numerus = unit.types.primitive(Primitive::Int);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("nullable collection length lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("nullable collection length validates");

    let function = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.source.is_some())
        .expect("count function is lowered");
    let length_return_ty = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::Length)).then_some(call.return_ty)
        });
    assert_eq!(length_return_ty, Some(MirType::semantic(numerus)));

    let return_value = function.blocks.iter().find_map(|block| {
        let MirTerminatorKind::Return(Some(value)) = &block.terminator.kind else {
            return None;
        };
        Some(value)
    });
    let Some(MirOperand::Temp(temp)) = return_value else {
        panic!("nullable return wraps the collection length in an option temp");
    };
    let returned_ty = function
        .temps
        .iter()
        .find(|candidate| candidate.id == *temp)
        .map(|candidate| candidate.ty);
    assert_eq!(returned_ty, Some(function.return_ty));
}

#[test]
fn narrowed_nullable_collection_projection_emits_valid_mir() {
    let source = r"
functio first(lista<numerus> ∪ nihil values) → numerus {
    si values non est nihil {
        redde values[0]
    }
    redde 0
}
";
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("narrowed collection lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("narrowed collection projection validates");
}

#[test]
fn mir_generic_explicit_type_arg_for_nil_lowers_and_validates() {
    let source = r"
functio consume<T>(T ∪ nihil x) → vacuum {}

incipit {
    consume<textus>(nulla)
}
";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("explicit nil generic call validates");
}

#[test]
fn mir_generic_call_with_projected_struct_field_lowers_and_validates() {
    let source = r#"
genus Capsa {
    varia textus nomen
}

functio identitas<T>(T x) → T {
    redde x
}

incipit {
    sit Capsa capsa ← Capsa { nomen = "creata" }
    sit textus nomen ← identitas(capsa.nomen)
    nota nomen
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("projected struct field generic call validates");
}

#[test]
fn mir_generic_scratch_fields_substitute_type_and_size_arguments() {
    let source = r"
class Scratch<T, size D, size Q> {
    let T label
    mut tensor<f32, [D]> hidden
    mut tensor<f32, [Q]> partial
}

@ public
kernel fill<size N>(mut tensor<f32, [N]> output) → void {
    for from output at [i] thread lane let old {
        output[[i]] ← 1.0
    }
}

fn fill_scratch<size D, size Q>(mut Scratch<int, D, Q> scratch) → void {
    fill(mut scratch.hidden)
    fill(mut scratch.partial)
}

fn identity<T>(T value) → T {
    return value
}

main {
    mut tensor<f32, [4]> hidden ← tf32[4] {}
    mut tensor<f32, [2]> partial ← tf32[2] {}
    mut Scratch<int, 4, 2> scratch ← Scratch<int, 4, 2> {
        label = 7, hidden = hidden, partial = partial
    }
    fill_scratch(mut scratch)
    print identity(scratch.label)
}
";
    let session = Session::new(Config::default());
    let unit = crate::driver::analyze_source(&session, "scratch.fab", source, AnalyzeRequest::default())
        .expect("generic scratch checks");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("applied fields supply concrete call witnesses");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("mixed type/size field substitutions validate");
    assert_eq!(
        lowered.monomorphizations.len(),
        4,
        "one host helper, two fill extents, one identity"
    );
}

#[test]
fn mir_generic_call_with_indexed_list_element_lowers_and_validates() {
    let source = r#"
functio identitas<T>(T x) → T {
    redde x
}

incipit {
    sit lista<textus> verba ← ["creata"]
    sit textus verbum ← identitas(verba![0])
    nota verbum
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("indexed list element generic call validates");
}

#[test]
fn mir_generic_monomorphization_deduplicates_and_rewrites_direct_calls() {
    let source = r#"
functio identitas<T>(T x) → T {
    redde x
}

incipit {
    sit _ a ← identitas<textus>("creata")
    sit _ b ← identitas<textus>("iterum")
    sit _ c ← identitas<numerus>(7)
    nota a
    nota b
    nota c
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");

    assert_eq!(lowered.monomorphizations.len(), 2);
    let textus_instance = lowered.monomorphizations[0].function;
    let numerus_instance = lowered.monomorphizations[1].function;
    assert_ne!(textus_instance, numerus_instance);

    let direct_calls = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter())
        .flat_map(|block| block.statements.iter())
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Call { callee: MirCallee::Function(id), .. } => Some(*id),
            MirStatementKind::Call { callee: MirCallee::Definition { .. }, .. } => {
                panic!("generic definition callee leaked after monomorphization")
            }
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(
        direct_calls
            .iter()
            .filter(|id| **id == textus_instance)
            .count(),
        2
    );
    assert_eq!(
        direct_calls
            .iter()
            .filter(|id| **id == numerus_instance)
            .count(),
        1
    );
    let types = lowered.validated.validation().types.as_table();
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .all(|function| {
                function
                    .params
                    .iter()
                    .all(|param| !type_contains_param(types, param.ty.semantic_id()))
                    && function
                        .locals
                        .iter()
                        .all(|local| !type_contains_param(types, local.ty.semantic_id()))
                    && function
                        .temps
                        .iter()
                        .all(|temp| !type_contains_param(types, temp.ty.semantic_id()))
                    && !type_contains_param(types, function.return_ty.semantic_id())
            })
    );
}

// ──────────────────────────────────────────────────────────────────────
// 4A — magnitudo shape params monomorphize at concrete call sites.
// ──────────────────────────────────────────────────────────────────────

#[test]
fn monomorphized_device_instance_carries_copied_template_metadata() {
    let unit = analyze(
        r"
@ nucleum
@ publica
functio duplum<T>(T x) → T {
    redde x
}

incipit {
    sit numerus v ← duplum<numerus>(7)
    nota v
}
",
    );
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");

    assert_eq!(lowered.monomorphizations.len(), 1);
    let instance_id = lowered.monomorphizations[0].function;
    let instance = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.id == instance_id)
        .expect("monomorphized instance in program");
    let template = lowered
        .generic_templates
        .iter()
        .find(|template| template.source == instance.source)
        .expect("generic template survives lowering");

    let template_row = lowered
        .device_function_metadata
        .get(&template.id)
        .expect("template device metadata row still present (copy, not move)");
    let instance_row = lowered
        .device_function_metadata
        .get(&instance_id)
        .expect("instance carries the copied device metadata row");

    assert_eq!(
        instance_row.identity.parent, instance_id,
        "instance row parent is the instance id"
    );
    assert_eq!(instance_row.role, template_row.role);
    assert_eq!(instance_row.visibility, template_row.visibility);
    assert_eq!(instance_row.origin, template_row.origin);
    assert_eq!(template_row.identity.parent, template.id, "template row keeps its own parent");
}

/// Every tensor dimension of `ty` (through the type table) is a literal.
fn assert_tensor_dims_literal(types: &TypeTable, ty: MirType) {
    match types.get(ty.semantic_id()) {
        Type::Tensor(_, shape) | Type::Matrix(_, shape) | Type::Sparse(_, shape) => {
            let IndexExpr::Tuple(dims) = types.get_index(*shape) else {
                panic!("shape is not a rank-n tuple: {shape:?}");
            };
            for dim in dims {
                assert!(
                    matches!(types.get_index(*dim), IndexExpr::Literal(_)),
                    "dimension {dim:?} is not literal after monomorphization"
                );
            }
        }
        _ => {}
    }
}

#[test]
fn mir_generic_shape_params_monomorphize_to_literal_dims() {
    let source = r"
functio add_tensors<magnitudo B, magnitudo D>(tensor<f32, [B, D]> a, tensor<f32, [B, D]> b) → tensor<f32, [B, D]> {
    redde a + b
}

incipit {
    sit tensor<f32, [2, 8]> x ← vacua
    sit tensor<f32, [2, 8]> y ← vacua
    sit tensor<f32, [2, 8]> z ← add_tensors(x, y)
    nota z
}
";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");

    assert_eq!(lowered.monomorphizations.len(), 1);
    let instance_id = lowered.monomorphizations[0].function;

    // The call site rewrites to the concrete instance.
    let direct_calls = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter())
        .flat_map(|block| block.statements.iter())
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Call { callee: MirCallee::Function(id), .. } => Some(*id),
            MirStatementKind::Call { callee: MirCallee::Definition { .. }, .. } => {
                panic!("generic definition callee leaked after monomorphization")
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(direct_calls, vec![instance_id]);

    // Instance signature carries concrete shapes: no params remain, and every
    // tensor shape is literal dims.
    let instance = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.id == instance_id)
        .expect("monomorphized instance exists");
    let types = lowered.validated.validation().types.as_table();
    assert!(
        instance
            .params
            .iter()
            .all(|param| !type_contains_param(types, param.ty.semantic_id()))
    );
    assert!(!type_contains_param(types, instance.return_ty.semantic_id()));
    for param in &instance.params {
        assert_tensor_dims_literal(types, param.ty);
    }
    assert_tensor_dims_literal(types, instance.return_ty);
    // R6 / Q3: the literal instance's sizes were proven at the typed call
    // site, so it carries no runtime shape check at entry or return.
    let shape_checks = instance
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::TensorShapeCheck(_))
            )
        })
        .count();
    assert_eq!(shape_checks, 0, "a literal instance has no runtime shape check");
}

#[test]
fn mir_generic_shape_params_bind_explicit_natural_type_args() {
    // Size-only generic: explicit NATURAL typeArguments bind magnitudo params.
    // K is declared but absent from argument/return shapes, so D1 witnesses
    // cannot supply it — the call-site list is the only source.
    let source = r"
functio take<magnitudo M, magnitudo K, magnitudo N>(tensor<f32, [M, N]> x) → tensor<f32, [M, N]> {
    redde x
}

incipit {
    sit tensor<f32, [2, 2]> a ← vacua
    sit tensor<f32, [2, 2]> b ← take<magnitudo 2, magnitudo 2, magnitudo 2>(a)
    nota b.longitudo()
}
";
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("explicit NATURAL size args must lower");
    assert_eq!(lowered.monomorphizations.len(), 1);
    let shape_args = lowered.monomorphizations[0].key.shape_args.clone();
    assert_eq!(shape_args.len(), 3);
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("explicit NATURAL size-arg monomorphization validates");
    let types = lowered.validated.validation().types.as_table();
    for shape in shape_args {
        assert!(
            matches!(types.get_index(shape), IndexExpr::Literal(_)),
            "explicit NATURAL size arg must bind a literal shape, got {shape:?}"
        );
    }
}

#[test]
fn mir_generic_shape_params_distinct_shapes_produce_distinct_instances() {
    let source = r"
functio add_tensors<magnitudo B, magnitudo D>(tensor<f32, [B, D]> a, tensor<f32, [B, D]> b) → tensor<f32, [B, D]> {
    redde a + b
}

incipit {
    sit tensor<f32, [2, 8]> x ← vacua
    sit tensor<f32, [2, 8]> y ← vacua
    sit tensor<f32, [4, 4]> p ← vacua
    sit tensor<f32, [4, 4]> q ← vacua
    sit tensor<f32, [2, 8]> z ← add_tensors(x, y)
    sit tensor<f32, [4, 4]> r ← add_tensors(p, q)
    nota z
    nota r
}
";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");

    assert_eq!(lowered.monomorphizations.len(), 2);
    let first = lowered.monomorphizations[0].function;
    let second = lowered.monomorphizations[1].function;
    assert_ne!(first, second, "distinct shapes must produce distinct instances");

    // Same shape again deduplicates to the existing instance (2 instances for
    // 3 call sites across two shapes is exercised by the key's shape args).
    let param_ty = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.id == first)
        .map(|function| function.params[0].ty)
        .expect("instance param");
    assert_tensor_dims_literal(&unit.types, param_ty);
}

#[test]
fn mir_generic_shape_params_same_shape_deduplicates_instances() {
    let source = r"
functio add_tensors<magnitudo B, magnitudo D>(tensor<f32, [B, D]> a, tensor<f32, [B, D]> b) → tensor<f32, [B, D]> {
    redde a + b
}

incipit {
    sit tensor<f32, [2, 8]> x ← vacua
    sit tensor<f32, [2, 8]> y ← vacua
    sit tensor<f32, [2, 8]> p ← vacua
    sit tensor<f32, [2, 8]> q ← vacua
    sit tensor<f32, [2, 8]> z ← add_tensors(x, y)
    sit tensor<f32, [2, 8]> r ← add_tensors(p, q)
    nota z
    nota r
}
";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    assert_eq!(
        lowered.monomorphizations.len(),
        1,
        "two same-shape call sites share one monomorphized instance"
    );
}

#[test]
fn runtime_shape_origins_share_generic_instance_but_keep_call_witnesses() {
    let source = r#"+++
locale = "en"
+++
fn runtime_extent(int value) → int {
    return value
}

fn require_extent<size N>(ref tf32[N] value) → int {
    return 7
}

main {
    let size short ← runtime_extent(2)
    let size long ← runtime_extent(3)
    let list<f32> short_flat ← [1.0, 2.0]
    let list<f32> long_flat ← [3.0, 4.0, 5.0]
    let tf32[short] short_value ← short_flat ↦ tf32[short]
    let tf32[long] long_value ← long_flat ↦ tf32[long]
    print require_extent(short_value)
    print require_extent(long_value)
}
"#;
    let unit = analyze(source);
    let (monomorphizations, program) = {
        let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
            .expect("runtime generic shape origins lower");
        (lowered.monomorphizations.clone(), lowered.validated.program().clone())
    };

    assert_eq!(
        monomorphizations.len(),
        1,
        "runtime values must not split the generic instance key"
    );
    let instance = monomorphizations[0].function;
    let [shape_key] = monomorphizations[0].key.shape_args.as_slice() else {
        panic!("expected one stable runtime shape key");
    };
    assert!(
        matches!(
            unit.types.get_index(*shape_key),
            IndexExpr::Runtime(radix_types::RuntimeExtentId::FunctionParameterAxis { parameter: 0, axis: 0 })
        ),
        "specialization key must use the stable formal tensor axis, got {:?}",
        unit.types.get_index(*shape_key)
    );

    let mut calls_to_instance = Vec::new();
    let mut shape_checks = Vec::new();
    for (function_index, function) in program.functions.iter().enumerate() {
        for statement in function.blocks.iter().flat_map(|block| &block.statements) {
            match &statement.kind {
                MirStatementKind::Call { callee: MirCallee::Function(target), .. } if *target == instance => {
                    calls_to_instance.push(statement);
                }
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::TensorShapeCheck(_)) =>
                {
                    shape_checks.push((function_index, call));
                }
                _ => {}
            }
        }
    }
    assert_eq!(
        calls_to_instance.len(),
        2,
        "both runtime origins should call the shared instance"
    );
    // The conversion boundary now emits its own shape checks: each origin
    // keeps three TensorShapeChecks where the from_flat costume folded
    // everything into the call — the callee size-parameter binding, the
    // conversion's extent relations, and the call boundary. Checks group by
    // kind (even index = the short origin, odd = the long origin); the
    // origin identity lives in the checked tensor carriers.
    assert_eq!(
        shape_checks.len(),
        6,
        "each origin keeps its size binding, conversion relations, and boundary check"
    );
    let checks: Vec<_> = shape_checks
        .iter()
        .map(|(_, call)| match &call.intrinsic {
            MirIntrinsic::TensorShapeCheck(check) => check,
            _ => unreachable!(),
        })
        .collect();
    for (short, long) in [(checks[0], checks[1]), (checks[2], checks[3]), (checks[4], checks[5])] {
        assert_eq!(
            short.relations.len(),
            long.relations.len(),
            "both origins check the same extent law"
        );
        for relation in short.relations.iter().chain(long.relations.iter()) {
            // The stable scalar witness guards the physical tensor extent.
            assert!(
                matches!(relation.left, crate::mir::MirShapeExpr::TensorAxis { argument: 0, axis: 0 })
                    && matches!(relation.right, crate::mir::MirShapeExpr::ScalarArgument { .. })
            );
        }
        assert_eq!(
            short.size_bindings.len(),
            long.size_bindings.len(),
            "both origins carry the same binding shape"
        );
        for binding in short.size_bindings.iter().chain(long.size_bindings.iter()) {
            assert_eq!(binding.parameter, 0);
            assert!(matches!(binding.witness, crate::mir::MirShapeExpr::ScalarArgument { .. }));
        }
    }
    assert_ne!(
        shape_checks[0].1.args[0], shape_checks[1].1.args[0],
        "per-call shape guards must read each call's actual tensor carrier"
    );
    assert_ne!(
        shape_checks[2].1.args[1], shape_checks[3].1.args[1],
        "each origin retains its own immutable scalar witness"
    );
    assert_ne!(
        shape_checks[4].1.args[0], shape_checks[5].1.args[0],
        "each origin guards its own destination local at the call boundary"
    );
}

#[test]
fn runtime_return_shape_relations_are_scoped_to_their_result_expression() {
    let mut types = TypeTable::new();
    let formal_axis = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
        parameter: 0,
        axis: 0,
    }));
    let first_result_axis =
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis { expression: 41, axis: 0 }));
    let second_result_axis =
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis { expression: 42, axis: 0 }));
    let first_relation = ShapeRelation {
        left: first_result_axis,
        right: formal_axis,
        span: Span::default(),
        boundary: ShapeRelationBoundary::FunctionReturn,
    };
    let second_relation = ShapeRelation { left: second_result_axis, ..first_relation };

    assert!(super::runtime::shape_relation_applies_to_return(&types, &first_relation, 41,));
    assert!(!super::runtime::shape_relation_applies_to_return(&types, &first_relation, 42,));
    assert!(super::runtime::shape_relation_applies_to_return(&types, &second_relation, 42,));
}

fn assert_literal_shape_arg(types: &TypeTable, shape: crate::semantic::IndexId) {
    match types.get_index(shape) {
        IndexExpr::Literal(_) => {}
        IndexExpr::Tuple(dims) => {
            for dim in dims {
                assert_literal_shape_arg(types, *dim);
            }
        }
        other => panic!("nested monomorphization key kept symbolic shape {other:?}"),
    }
}

#[test]
fn mir_nested_shape_generic_monomorphization_direct_calls_use_concrete_child_keys() {
    let source = r"
functio inner<magnitudo N>(tensor<f32, [N]> x) → tensor<f32, [N]> {
    redde x
}

functio outer<magnitudo N>(tensor<f32, [N]> x) → tensor<f32, [N]> {
    redde inner(x)
}

incipit {
    sit tensor<f32, [4]> a ← vacua
    sit tensor<f32, [4]> b ← vacua
    sit tensor<f32, [8]> c ← vacua
    sit tensor<f32, [4]> first ← outer(a)
    sit tensor<f32, [4]> duplicate ← outer(b)
    sit tensor<f32, [8]> distinct ← outer(c)
    nota first
    nota duplicate
    nota distinct
}
";
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("nested generic lowering succeeds");

    assert_eq!(
        lowered.monomorphizations.len(),
        4,
        "outer and inner each form one deduplicated instance per concrete shape"
    );
    let mut instances_per_source = std::collections::HashMap::new();
    for monomorphization in &lowered.monomorphizations {
        assert_eq!(monomorphization.key.shape_args.len(), 1);
        assert_literal_shape_arg(
            lowered.validated.validation().types.as_table(),
            monomorphization.key.shape_args[0],
        );
        *instances_per_source
            .entry(monomorphization.key.source)
            .or_insert(0usize) += 1;
    }
    assert_eq!(instances_per_source.len(), 2);
    assert!(instances_per_source.values().all(|count| *count == 2));
}

#[test]
fn mir_nested_shape_generic_monomorphization_try_calls_use_concrete_child_keys() {
    let source = r"
functio inner<magnitudo N>(tensor<f32, [N]> x) → tensor<f32, [N]> ⇥ textus {
    redde x
}

functio outer<magnitudo N>(tensor<f32, [N]> x) → tensor<f32, [N]> ⇥ textus {
    redde inner(x)
}

incipit {
    sit tensor<f32, [4]> x ← vacua
    fac {
        sit tensor<f32, [4]> y ← outer(x)
        nota y
    } cape err {
        nota err
    }
}
";
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("nested failable generic lowering succeeds");

    assert_eq!(lowered.monomorphizations.len(), 2);
    for monomorphization in &lowered.monomorphizations {
        assert_eq!(monomorphization.key.shape_args.len(), 1);
        assert_literal_shape_arg(
            lowered.validated.validation().types.as_table(),
            monomorphization.key.shape_args[0],
        );
    }
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .all(|function| {
                function.blocks.iter().all(|block| {
                    !matches!(
                        block.terminator.kind,
                        MirTerminatorKind::TryCall { callee: MirCallee::Definition { .. }, .. }
                    )
                })
            })
    );
}

#[test]
fn mir_nested_shape_generic_monomorphization_still_rejects_truly_unbound_child() {
    let source = r"
functio inner<magnitudo N>() → numerus {
    redde 1
}

functio outer<magnitudo N>(tensor<f32, [N]> x) → numerus {
    redde inner()
}

incipit {
    sit tensor<f32, [4]> x ← vacua
    sit numerus value ← outer(x)
    nota value
}
";
    // GPD-2: `inner<magnitudo N>` declares a size param its own signature
    // shapes never mention. The declared sort is authoritative (no
    // shape-occurrence derivation), so the unbound child fails closed at
    // analysis with SEM014 instead of surfacing an unresolved param at MIR
    // lowering.
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let Err(errors) = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()) else {
        panic!("unbound child shape must fail closed")
    };
    assert!(
        errors.iter().any(|error| {
            error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::CannotInferSizeParam)
                && error
                    .args
                    .iter()
                    .any(|arg| arg.name == "param" && arg.value == "N")
        }),
        "expected CannotInferSizeParam for N, got {errors:?}"
    );
}

// ──────────────────────────────────────────────────────────────────────
// Shader stage identity (MirKernelShaderStage) assigned during HIR→MIR
// lowering. Kernel metadata selects Compute; graphics stages are supplied by
// stage bindings. MirDeviceRole stays compute-only (Kernel/Device).
// ──────────────────────────────────────────────────────────────────────

#[test]
// ===========================================================================
// Section M: Shader stage identity — compute, vertex, fragment
// ===========================================================================

fn lowers_kernel_annotation_to_compute_shader_stage() {
    let unit = analyze("@ nucleum\nfunctio kernel_entry() → vacuum { redde }");
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("MIR lowering succeeds");
    let function = &program.functions[0];
    assert_eq!(
        function.shader_stage,
        Some(MirKernelShaderStage::Compute),
        "@ nucleum must lower to MirKernelShaderStage::Compute"
    );
}

#[test]
fn vertex_annotation_requires_a_contract() {
    assert_stage_annotation_requires_contract("@ vertex\nfunctio vertex_entry() → vacuum { redde }");
}

#[test]
fn fragment_annotation_requires_a_contract() {
    assert_stage_annotation_requires_contract("@ fragment\nfunctio fragment_entry() → vacuum { redde }");
}

#[test]
fn lowers_plain_function_without_shader_stage() {
    let unit = analyze("functio plain() → vacuum { redde }");
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("MIR lowering succeeds");
    let function = &program.functions[0];
    assert_eq!(function.shader_stage, None, "plain function must have no shader stage");
}

#[test]
fn vertex_and_fragment_annotations_each_require_contracts() {
    assert_stage_annotation_requires_contract("@ vertex\n@ fragment\nfunctio conflict() → vacuum { redde }");
}

#[test]
fn vertex_annotation_requires_contract_even_on_a_kernel() {
    assert_stage_annotation_requires_contract("@ nucleum\n@ vertex\nfunctio conflict() → vacuum { redde }");
}

#[test]
fn vertex_method_annotation_requires_a_contract() {
    assert_stage_annotation_requires_contract(
        "genus Renderer {\n  varia numerus dummy = 0\n  @ vertex\n  functio draw() → vacuum { redde }\n}",
    );
}

#[test]
fn fragment_method_annotation_requires_a_contract() {
    assert_stage_annotation_requires_contract(
        "genus Renderer {\n  varia numerus dummy = 0\n  @ fragment\n  functio shade() → vacuum { redde }\n}",
    );
}

#[test]
fn vertex_annotation_is_rejected_even_with_an_empty_body() {
    assert_stage_annotation_requires_contract("@ vertex\nfunctio v() → vacuum { redde }");
}

// ──────────────────────────────────────────────────────────────────────
// F-024: variant_payload must report errors for missing metadata or arity
// mismatch instead of silently falling back to Ordered fields.
// ──────────────────────────────────────────────────────────────────────

#[test]
fn variant_payload_errors_on_missing_field_metadata() {
    let types = TypeTable::new();
    let span = Span::default();
    let mut builder = FunctionBuilder::new(&types);

    // No variant field metadata in the empty context — must error, not silently Ordered.
    let fields = builder.variant_payload(DefId(999), vec![MirOperand::Constant(MirConstant::Nil)], span);

    assert!(
        matches!(fields, MirAggregateFields::Ordered(_)),
        "degraded output must still be Ordered"
    );
    assert_eq!(builder.errors.len(), 1, "must report one error, got: {:?}", builder.errors);
    assert!(
        builder.errors[0]
            .issue
            .contains("variant_payload_field_metadata_missing"),
        "error issue must encode missing variant payload metadata, got: {}",
        builder.errors[0].issue
    );
}

#[test]
fn variant_payload_errors_on_arity_mismatch() {
    let types = TypeTable::new();
    let span = Span::default();
    let mut builder = FunctionBuilder::new(&types);

    // Inject a variant with 2 field names into the context.
    let variant = DefId(200);
    let field_a = Symbol(1);
    let field_b = Symbol(2);
    let variant_fields_map = {
        let mut map = FxHashMap::default();
        map.insert(variant, vec![field_a, field_b]);
        Arc::new(map)
    };
    builder.context.variant_fields = variant_fields_map;

    // Call with 1 arg when 2 are expected — must error, not silently Ordered.
    let fields = builder.variant_payload(variant, vec![MirOperand::Constant(MirConstant::Nil)], span);

    assert!(
        matches!(fields, MirAggregateFields::Ordered(_)),
        "degraded output must still be Ordered"
    );
    assert_eq!(builder.errors.len(), 1, "must report one error, got: {:?}", builder.errors);
    assert!(
        builder.errors[0]
            .issue
            .contains("variant_payload_arity_mismatch"),
        "error issue must encode variant payload arity mismatch, got: {}",
        builder.errors[0].issue
    );
}

#[test]
fn variant_payload_produces_named_fields_when_metadata_and_arity_match() {
    let types = TypeTable::new();
    let span = Span::default();
    let mut builder = FunctionBuilder::new(&types);

    // Inject a variant with 2 field names into the context.
    let variant = DefId(300);
    let field_a = Symbol(11);
    let field_b = Symbol(12);
    let variant_fields_map = {
        let mut map = FxHashMap::default();
        map.insert(variant, vec![field_a, field_b]);
        Arc::new(map)
    };
    builder.context.variant_fields = variant_fields_map;

    let fields = builder.variant_payload(
        variant,
        vec![
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Int(2)),
        ],
        span,
    );

    assert!(
        matches!(fields, MirAggregateFields::Named(_)),
        "must produce Named fields when metadata and arity match, got {fields:?}"
    );
    assert!(builder.errors.is_empty(), "no errors expected, got: {:?}", builder.errors);
}

// ---------------------------------------------------------------------------
// N — Shared MIR CLI-program lowering (wasm-host-parity promotion packet P1)
// ---------------------------------------------------------------------------

fn analyze_example_for_mir(rel: &str) -> AnalyzedModule {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(rel);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    analyze(&source)
}

/// Collect the field names of every `record` aggregate construct in the
/// lowered program, resolved against the lowering interner.
fn record_aggregate_fields(program: &MirProgram, interner: &Interner) -> Vec<Vec<String>> {
    let mut surfaces = Vec::new();
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::Construct { aggregate, .. } = &statement.kind else {
                    continue;
                };
                let MirAggregateFields::Named(items) = &aggregate.fields else {
                    continue;
                };
                if !matches!(aggregate.kind, MirAggregateKind::Record) {
                    continue;
                }
                let names = items
                    .iter()
                    .map(|item| interner.resolve(item.name).to_owned())
                    .collect::<Vec<_>>();
                surfaces.push(names);
            }
        }
    }
    surfaces
}

/// Locate the field value for `field` in the first record aggregate that
/// carries it.
fn record_field_value<'a>(function: &'a MirFunction, field: &str, interner: &Interner) -> Option<&'a MirOperand> {
    for block in &function.blocks {
        for statement in &block.statements {
            let MirStatementKind::Construct { aggregate, .. } = &statement.kind else {
                continue;
            };
            let MirAggregateFields::Named(items) = &aggregate.fields else {
                continue;
            };
            if let Some(item) = items
                .iter()
                .find(|item| interner.resolve(item.name) == field)
            {
                return Some(&item.value);
            }
        }
    }
    None
}

/// All ten `shared-mir` CLI-family rows (promotion packet P1 §2) must lower
/// through the default `lower_analyzed_unit` path — the
/// `allow_cli_program` gate is lifted and the shared lowering derives the
/// complete `argumenta` record surface from the CLI descriptor.
#[test]
fn cli_fixture_family_lowers_through_default_path() {
    let fixtures = [
        "reference/annotation/cli/cli.fab",
        "reference/keyword/argumenta/argumenta.fab",
        "reference/keyword/descriptio/descriptio.fab",
        "reference/keyword/exitus/exitus.fab",
        "reference/annotation/versio/versio.fab",
        "reference/keyword/operandus/operandus.fab",
        "reference/keyword/optio/optio.fab",
        "reference/keyword/ubique/ubique.fab",
        "reference/annotation/cli/cli-braced.fab",
        "reference/annotation/optio/optio-braced.fab",
    ];
    for fixture in fixtures {
        let analysis = analyze_example_for_mir(fixture);
        let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
            .unwrap_or_else(|errors| panic!("{fixture} must lower through the default path: {errors:?}"));
        let surfaces = record_aggregate_fields(lowered.validated.program(), &lowered.interner);
        assert!(
            !surfaces.is_empty(),
            "{fixture} must construct the CLI `argumenta` record aggregate through the default path, got: {surfaces:?}"
        );
    }
}

/// The shared entry/args contract carries the option/operand binding: the
/// entry `argumenta` record (global surface) and the `greet` command record
/// (global + command-local) are both constructed from the descriptor.
#[test]
fn cli_fab_subcommand_records_carry_option_and_operand_binding() {
    let analysis = analyze_example_for_mir("reference/annotation/cli/cli.fab");
    let lowered =
        lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default()).expect("lower cli/cli.fab");
    let surfaces = record_aggregate_fields(lowered.validated.program(), &lowered.interner);
    assert!(
        surfaces.contains(&vec!["verbose".to_owned()]),
        "entry record must bind the global verbose option, got: {surfaces:?}"
    );
    assert!(
        surfaces.contains(&vec!["verbose".to_owned(), "nomen".to_owned()]),
        "greet record must bind the global verbose option and the nomen operand, got: {surfaces:?}"
    );

    let greet = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "greet")
        })
        .expect("greet command function");
    // Global flag default: false. Required operand placeholder: empty text.
    let verbose = record_field_value(greet, "verbose", &lowered.interner).expect("greet record binds verbose");
    assert!(
        matches!(verbose, MirOperand::Constant(MirConstant::Bool(false))),
        "verbose flag must carry its typed default false, got: {verbose:?}"
    );
    let nomen = record_field_value(greet, "nomen", &lowered.interner).expect("greet record binds nomen");
    let MirOperand::Constant(MirConstant::String(symbol)) = nomen else {
        panic!("nomen must carry a textus placeholder, got: {nomen:?}");
    };
    assert_eq!(lowered.interner.resolve(*symbol), "", "nomen placeholder is the empty textus");
}

/// Option/operand binding semantics through the shared path: flags default to
/// false, undefaulted value options to `nihil`, rest operands to an empty
/// array aggregate.
#[test]
fn cli_option_and_operand_binding_typed_defaults() {
    let optio = analyze_example_for_mir("reference/keyword/optio/optio.fab");
    let lowered =
        lower_analyzed_unit(optio.application_view(), MirLoweringOptions::default()).expect("lower optio/optio.fab");
    let surfaces = record_aggregate_fields(lowered.validated.program(), &lowered.interner);
    assert!(
        surfaces.contains(&vec!["verbose".to_owned(), "count".to_owned()]),
        "optio record must bind verbose and count, got: {surfaces:?}"
    );
    let entry = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.source.is_none() && function.name.is_none())
        .expect("synthetic entry function");
    let verbose = record_field_value(entry, "verbose", &lowered.interner).expect("verbose binding");
    assert!(
        matches!(verbose, MirOperand::Constant(MirConstant::Bool(false))),
        "verbose flag default false, got: {verbose:?}"
    );
    let count = record_field_value(entry, "count", &lowered.interner).expect("count binding");
    assert!(
        matches!(count, MirOperand::Constant(MirConstant::Nil)),
        "undefaulted value option is nihil, got: {count:?}"
    );

    let operandus = analyze_example_for_mir("reference/keyword/operandus/operandus.fab");
    let lowered = lower_analyzed_unit(operandus.application_view(), MirLoweringOptions::default())
        .expect("lower operandus/operandus.fab");
    let entry = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.source.is_none() && function.name.is_none())
        .expect("synthetic entry function");
    let files = record_field_value(entry, "files", &lowered.interner).expect("files rest binding");
    assert!(
        matches!(files, MirOperand::Temp(_)),
        "rest operand must bind an empty array aggregate temp, got: {files:?}"
    );
    let input = record_field_value(entry, "input", &lowered.interner).expect("input binding");
    assert!(
        matches!(input, MirOperand::Constant(MirConstant::String(_))),
        "required operand carries a textus placeholder, got: {input:?}"
    );
}

// ---------------------------------------------------------------------------
// O — P3 frontend async/promissum fixtures (wasm-host-parity packet P3)
// ---------------------------------------------------------------------------

/// Shared analysis path: prepare the program-layer import contract and
/// analyze a corpus fixture. Bare `analyze_source` stays fail-closed
/// (empty contracts); on-disk async providers need the prepared path.
fn analyze_example_for_mir_async(rel: &str) -> AnalyzedModule {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(rel);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    let session = Session::new(
        la_config()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    crate::program::analyze_prepared_program_path(&session, &path, &source).unwrap_or_else(|diagnostics| {
        let facts: Vec<String> = diagnostics
            .iter()
            .map(|d| format!("{:?} {:?}", d.diagnostic_id, d.args))
            .collect();
        panic!("{rel} must analyze: {facts:?}")
    })
}

/// The three `frontend_analysis_failed` rows (promotion packet P3 §2) must
/// analyze through the prepared program-layer contract (RTR1b) and lower
/// to non-empty MIR without the await/yield rejection — closing the
/// SEM010/SEM011 analysis gap and the `unsupported_mir_lowering_await_yield_expression`
/// lowering gap in one shared path.
#[test]
fn async_fixture_family_analyzes_and_lowers_through_shared_path() {
    for fixture in [
        "reference/concept/async-fs-leget/async-solum-leget.fab",
        "reference/concept/async-tempus-dormiet/async-tempus-dormiet.fab",
        "reference/concept/fs-lege-carpe-hauri/solum-lege-generic.fab",
    ] {
        let analysis = analyze_example_for_mir_async(fixture);
        assert!(
            !analysis.diagnostics.iter().any(|d| {
                matches!(
                    d.diagnostic_id,
                    Some(
                        crate::diagnostics::DiagnosticId::AwaitBindRequiresPromise
                            | crate::diagnostics::DiagnosticId::YieldRequiresPromise
                            | crate::diagnostics::DiagnosticId::DynamicReceiverMethodTypeArgs
                    )
                )
            }),
            "{fixture} must not reject await/cede on promissum-returning receivers: {:?}",
            analysis.diagnostics
        );
        let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
            .unwrap_or_else(|errors| panic!("{fixture} must lower: {errors:?}"));
        assert!(
            !lowered.validated.program().functions.is_empty(),
            "{fixture} must lower to a non-empty MIR program"
        );
    }
}

/// `await tempus.dormiet(ms)` lowers the awaited provider call (the promissum
/// carrier temp) and discards the payload; the tempus:dormiet route survives.
#[test]
fn async_tempus_await_lowers_provider_call_and_discards_payload() {
    let analysis = analyze_example_for_mir_async("reference/concept/async-tempus-dormiet/async-tempus-dormiet.fab");
    let lowered =
        lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default()).expect("lower async tempus");
    let dump = crate::mir::dump_program(lowered.validated.program());
    let provider_calls = dump.matches("runtime provider").count();
    assert!(
        provider_calls >= 2,
        "tempus expectet + dormiet routes must lower through the shared provider intrinsic ({provider_calls} calls):\n{dump}"
    );
    assert!(
        !dump.contains("unsupported"),
        "no unsupported surface in the async tempus unit:\n{dump}"
    );
}

/// `await_const` on a promissum-returning receiver binds the payload carrier
/// into the awaited local (the shared payload-carrier fact).
#[test]
fn async_only_await_const_binds_payload_carrier() {
    let analysis = analyze_example_for_mir_async("reference/concept/async-fs-leget/async-solum-leget.fab");
    let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("lower async solum leget");
    let dump = crate::mir::dump_program(lowered.validated.program());
    assert!(
        dump.matches("runtime provider").count() >= 2,
        "solum scribe + leget routes must lower through the shared provider intrinsic:\n{dump}"
    );
    assert!(
        !dump.contains("unsupported"),
        "no unsupported surface in the async solum leget unit:\n{dump}"
    );
}

/// `redde exspecta future` (await-and-return) materializes the awaited payload into the
/// enclosing function's declared return carrier so the return terminator
/// validates against the declared (payload) return type.
#[test]
fn return_await_awaits_promise_and_returns_payload() {
    let source = r"
functio fetch() fiet → numerus {
    redde 42
}
functio forward() fiet → numerus {
    redde exspecta fetch()
}
incipit fiet {
    nota 1
}
";
    let analysis = analyze(source);
    let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("lower redde exspecta unit");
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .any(|function| function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "forward")),
        "forward function must lower"
    );
    let dump = crate::mir::dump_program(lowered.validated.program());
    assert!(
        !dump.contains("unsupported"),
        "no unsupported surface in the redde exspecta unit:\n{dump}"
    );
}

/// An awaited `@ future` call produces the success payload, so a void-payload
/// async call lowers to a destination-less `Call` rather than a
/// `promissum<vacuum>` temp. This pins both halves of the async-callee typing
/// change at the statement level (c75db9ed-11).
#[test]
fn await_future_void_call_validates() {
    let source = r"
functio pause() fiet → vacuum {
    nota 0
}

incipit fiet {
    exspecta pause()
}
";
    let analysis = analyze(source);
    let lowered =
        lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default()).expect("lower await unit");

    let pause = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "pause")
        })
        .and_then(|function| function.source)
        .expect("pause function must lower with a source definition");

    let mut destinations = Vec::new();
    for function in &lowered.validated.program().functions {
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::Call { destination, callee: MirCallee::Definition { source, .. }, .. } =
                    &statement.kind
                    && *source == pause
                {
                    destinations.push(destination.is_some());
                }
            }
        }
    }

    assert!(!destinations.is_empty(), "the await of pause() must lower to a definition call");
    assert!(
        destinations.iter().all(|has_destination| !has_destination),
        "a void-payload async call must have no destination temp: {destinations:?}"
    );
}

/// An awaited in-unit generic `@ future` call instantiates its payload, so the
/// call destination temp carries the concrete `T` (`textus` here) rather than
/// the callee's declared `promissum<T>` handle. Pins the non-void generic case
/// the void-only async tests could not see (c75db9ed-13.1).
#[test]
fn await_generic_future_call_destination_is_instantiated() {
    let source = r#"
functio lege<T>(T x) fiet → T {
    redde x
}

incipit fiet {
    sit textus corpus ↢ lege<textus>("verbum")
    nota 1
}
"#;
    let analysis = analyze(source);
    let lowered = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("lower awaited generic unit");

    let dump = crate::mir::dump_program(lowered.validated.program());
    assert!(
        !dump.contains("unsupported"),
        "no unsupported surface in the awaited generic unit:\n{dump}"
    );

    let lege = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "lege")
        })
        .and_then(|function| function.source)
        .expect("lege function must lower with a source definition");

    let types = lowered.validated.validation().types.as_table();

    let mut destination_types = Vec::new();
    for function in &lowered.validated.program().functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::Call { destination, callee, .. } = &statement.kind else {
                    continue;
                };
                // The generic callee monomorphizes to a definition-backed
                // `Function`; a non-generic in-unit callee stays `Definition`.
                // Resolve either back to `lege`'s source definition.
                let callee_source = match callee {
                    MirCallee::Definition { source, .. } => Some(*source),
                    MirCallee::Function(id) => lowered
                        .validated
                        .program()
                        .functions
                        .iter()
                        .find(|candidate| candidate.id == *id)
                        .and_then(|candidate| candidate.source),
                    MirCallee::Closure(_) | MirCallee::Value(_) => None,
                };
                if callee_source != Some(lege) {
                    continue;
                }
                let place = destination
                    .as_ref()
                    .expect("an awaited non-void generic call must carry a destination temp");
                let MirPlaceBase::Temp(temp_id) = place.base else {
                    panic!("awaited generic call destination must be an unprojected temp: {place:?}");
                };
                let temp = function
                    .temps
                    .iter()
                    .find(|temp| temp.id == temp_id)
                    .expect("destination temp must exist on the owning function");
                destination_types.push(temp.ty.semantic_id());
            }
        }
    }

    assert!(
        !destination_types.is_empty(),
        "the await of lege<textus>() must lower to a definition call"
    );
    let textus = Type::Primitive(Primitive::String);
    assert!(
        destination_types.iter().all(|id| types.get(*id) == &textus),
        "awaited generic call destination must carry the instantiated payload, not promissum<textus>: {:?}",
        destination_types
            .iter()
            .map(|id| types.get(*id))
            .collect::<Vec<_>>()
    );
}

// ===========================================================================
// Section N — CDA-U6: `↤` conversion-directed assignment lowering
// ===========================================================================

fn count_occurrences(haystack: &str, needle: &str) -> usize {
    haystack.matches(needle).count()
}

#[test]
fn conversion_assign_lowers_through_shared_conversion_owner() {
    // `count ↤ "42"` must lower through the shared `↦` conversion owner
    // (`lower_conversio`) exactly once, then store into the destination place
    // exactly once — no codegen-only rewrite duplicating evaluation.
    let dump = dump_source("incipit {\n  varia numerus count ← 0\n  count ↤ \"42\"\n}\n");
    assert!(
        dump.contains("runtime convert runtime"),
        "↤ must lower through the shared conversion owner:\n{dump}"
    );
    assert_eq!(
        count_occurrences(&dump, "runtime convert runtime"),
        1,
        "conversion must happen exactly once:\n{dump}"
    );
    assert_eq!(
        count_occurrences(&dump, " = %"),
        1,
        "the converted value must be stored into the destination exactly once:\n{dump}"
    );
    assert!(!dump.contains("unsupported"), "no unsupported surface:\n{dump}");
}

#[test]
fn conversion_assign_typed_init_lowers_single_convert_then_store() {
    // `sit numerus n ↤ "42"`: the destination is the local being declared;
    // convert the source to the written type once, store once.
    let dump = dump_source("incipit {\n  sit numerus n ↤ \"42\"\n}\n");
    assert_eq!(
        count_occurrences(&dump, "runtime convert runtime"),
        1,
        "typed ↤ init must convert exactly once:\n{dump}"
    );
    assert_eq!(
        count_occurrences(&dump, " = %"),
        1,
        "typed ↤ init must store into the local exactly once:\n{dump}"
    );
    assert!(!dump.contains("unsupported"), "no unsupported surface:\n{dump}");
}

#[test]
fn conversion_assign_recovery_lowers_through_conversion_recovery_slot() {
    // `⊥` default travels through the same conversion intrinsic as `↦`.
    let dump = dump_source("incipit {\n  varia numerus count ← 0\n  count ↤ \"x\" ⊥ 0\n}\n");
    assert!(
        dump.contains("runtime convert runtime"),
        "↤ with recovery must lower through the conversion owner:\n{dump}"
    );
    assert!(
        dump.contains("recovery"),
        "⊥ recovery must be carried by the conversion:\n{dump}"
    );
}

#[test]
fn conversion_assign_call_recovery_is_deferred_out_of_the_main_flow() {
    // CTO-3: a side-effecting `⊥ fb()` recovery CALL is lowered into an
    // orphan block — NOT into the main (bb0) flow — so it cannot run when the
    // conversion succeeds (fallback-not-run-on-success; the runner invokes it
    // lazily at the failure point).
    let dump = dump_source(
        "functio fb() → numerus {\n  redde 0\n}\nincipit {\n  varia numerus count ← 0\n  count ↤ \"42\" ⊥ fb()\n}\n",
    );
    let body = first_block_body(&dump);
    assert!(
        !body.contains("call def#"),
        "the side-effecting recovery call must not be in the main flow (it would run on success):\n{dump}"
    );
    assert!(
        dump.contains("runtime convert runtime") && dump.contains("recovery"),
        "the conversion must still carry the deferred recovery:\n{dump}"
    );
}

#[test]
fn conversion_recovery_with_branching_fallback_validates_as_a_recovery_region() {
    // need: a `⊥` fallback with its own branches (`c ✓ fb() ✗ 0`)
    // lowers into a detached multi-block recovery region; validation must
    // accept the whole region, not only its tail block.
    let source = "functio fb() → numerus {\n  redde 7\n}\nincipit {\n  sit bivalens c ← verum\n  \
                  sit numerus n ← \"x\" ↦ numerus ⊥ (c ✓ fb() ✗ 0)\n  nota n\n}\n";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("branching conversion recovery validates");
}

#[test]
fn conversion_assign_chain_lowers_inner_then_outer_conversion() {
    // Right-associated chain `a ↤ b ↤ "42"`: the inner conversion feeds the
    // outer conversion; exactly two conversions, one store per link.
    let dump = dump_source("incipit {\n  varia numerus a ← 0\n  varia numerus b ← 0\n  a ↤ b ↤ \"42\"\n}\n");
    assert_eq!(
        count_occurrences(&dump, "runtime convert runtime"),
        2,
        "chain must convert inner-to-outer exactly once per link:\n{dump}"
    );
    assert_eq!(count_occurrences(&dump, " = %"), 2, "chain must store once per link:\n{dump}");
    assert!(!dump.contains("unsupported"), "no unsupported surface:\n{dump}");
}

// ---------------------------------------------------------------------------
// SFR-4: sequential `reducta via summa ex` MIR fold over the apud tensor-iteration arm
// ---------------------------------------------------------------------------

#[cfg(feature = "hir-ts")]
#[test]
fn sequential_reduction_sum_identity_term_uses_the_portable_fold() {
    let source = r"functio total(tensor<f32, [8]> a) → f32 {
    redde reducta via summa ex a apud [i] sit s { redde s }
}";
    let unit = analyze(source);
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("sequential sum fold lowers");
    assert!(
        dump.contains("runtime collection tensor_get"),
        "host sum must read elements in MIR:\n{dump}"
    );
    assert!(
        !dump.contains("filum_reduce"),
        "ordinary host reductions must not require the device-only reduction ABI:\n{dump}"
    );
    let additions = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Assign { value, .. }
                    if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Add, .. })
            )
        })
        .count();
    assert!(
        additions >= 2,
        "the fold must advance its index and accumulate the yielded element:\n{dump}"
    );
}

#[test]
fn sequential_reduction_sum_without_at_lowers_rank1() {
    let dump = dump_source(
        r"functio total(tensor<f32, [8]> a) → f32 {
    redde reducta via summa ex a sit s { redde s }
}",
    );
    assert!(!dump.contains("unsupported"), "no unsupported surface:\n{dump}");
}

#[test]
fn sequential_reduction_sum_integer_term_folds_int_zero() {
    let dump = dump_source(
        r"functio total(tensor<i32, [4]> a) → i32 {
    redde reducta via summa ex a apud [i] sit s { redde s }
}",
    );
    assert!(!dump.contains("unsupported"), "no unsupported surface:\n{dump}");
    assert!(
        dump.contains("const int 0"),
        "numerus accumulator zero-init must be present:\n{dump}"
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn sequential_reduction_sum_transformed_term_runs_inside_the_portable_fold() {
    let source = r"functio total(tensor<f32, [8]> a) → f32 {
    redde reducta via summa ex a apud [i] sit s {
        varia f32 t ← s
        t ← t + 1.0
        redde t
    }
}";
    let unit = analyze(source);
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("transformed sequential sum fold lowers");
    assert!(
        dump.contains("runtime collection tensor_get"),
        "host sum must read elements in MIR:\n{dump}"
    );
    assert!(
        !dump.contains("filum_reduce"),
        "ordinary host reductions must not require the device-only reduction ABI:\n{dump}"
    );
    let additions = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Assign { value, .. }
                    if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Add, .. })
            )
        })
        .count();
    assert!(
        additions >= 3,
        "the fold must advance its index, transform the element, and accumulate it:\n{dump}"
    );
}

#[test]
fn grouped_arg_extremum_lowers_optional_winner_coordinates() {
    let source = r"functio winners(tensor<numerus, [3]> values, tensor<numerus, [3]> keys) → tensor<numerus ∪ nihil, [3]> {
    redde reducta via argmaxima ex values apud [i] pro [keys[i]]
}
functio axis_winners(tensor<numerus, [2, 3]> values) → tensor<numerus ∪ nihil, [2]> {
    redde values.argmaxima(axis 1)
}
functio filled(tensor<numerus, [3]> values, tensor<numerus, [3]> keys) → tensor<numerus, [3]> {
    redde reducta via argminima ex values apud [i] pro [keys[i]] vel singula -1
}";
    let unit = analyze(source);
    let dump = dump_analyzed_unit(unit.application_view()).expect("grouped arg-extremum lowers to MIR");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("grouped arg-extremum MIR validates");
    assert!(
        dump.contains("runtime collection tensor_get"),
        "host grouped arg-extrema traverse the source tensor:\n{dump}"
    );
    assert!(
        !dump.contains("filum_reduce"),
        "grouped arg-extrema stay on the host path:\n{dump}"
    );
    assert!(!lowered.validated.program().functions.is_empty());
}

#[cfg(feature = "interpreter")]
#[test]
fn grouped_arg_extrema_corpus_case_runs_on_the_mir_runner() {
    let source =
        include_str!("../../../../corpus/behavior/reduction/grouped-arg-extrema-return-coordinate-per-bucket/main.fab");
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let mut host = crate::mir::BufferHost::default();
    crate::mir::run_source(&session, "grouped-arg-extrema.fab", source, &mut host)
        .unwrap_or_else(|error| panic!("grouped arg-extrema corpus case must run: {error:?}"));
    assert_eq!(host.stdout_lines, ["[0, nihil, 2]", "[0, -1, 2]"]);
}

#[cfg(feature = "interpreter")]
#[test]
fn grouped_arg_extrema_keep_the_single_unkeyed_axis_at_rank_three() {
    let source = r#"+++ toml
locale = "la"

+++ faber
incipit {
    sit lista<numerus> flat ← [1, 5, 5, 4, 2, 9, 1, 3, 3, 6, 6, 6]
    sit tensor<numerus, [2, 2, 3]> xs ← flat ↦ tensor<numerus, [2, 2, 3]>
    sit tensor<numerus ∪ nihil, [2, 2]> winners ← reducta via argmaxima ex xs apud [i, j, k] pro [i, j]
    nota winners
}"#;
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let mut host = crate::mir::BufferHost::default();
    crate::mir::run_source(&session, "grouped-arg-extrema-rank-three.fab", source, &mut host)
        .unwrap_or_else(|error| panic!("rank-three grouped arg-extrema must run: {error:?}"));
    assert_eq!(host.stdout_lines, ["[1, 2, 1, 0]"]);
}

#[test]
fn ungrouped_float_host_sum_uses_the_portable_sequential_fold() {
    let dump = dump_source(
        r"functio total(tensor<f32, [4]> values) → f32 {
    redde reducta via summa ex values
}",
    );
    assert!(
        dump.contains("runtime collection tensor_get"),
        "flat host sums must traverse the source tensor in portable MIR:\n{dump}"
    );
    assert!(
        !dump.contains("filum_reduce"),
        "host-only sums must not require a device reduction ABI:\n{dump}"
    );
}

#[test]
fn ungrouped_integer_host_sum_keeps_the_sequential_fold() {
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = crate::driver::analyze_source(
        &session,
        "host-sum.fab",
        r"fn total(ti8[3] values) → i8 {
    return reduce via sum from values
}",
        AnalyzeRequest::default(),
    )
    .expect("integer tensor sum analysis succeeds");
    let dump = dump_analyzed_unit(unit.application_view()).expect("integer tensor sum lowers");
    assert!(
        !dump.contains("filum_reduce"),
        "integer sums must retain the ordinary fold instead of the float-only reduction recipe:\n{dump}"
    );
    assert!(
        dump.contains("tensor_get"),
        "the sequential fold must read tensor elements:\n{dump}"
    );
}

#[test]
fn thread_reduction_sum_lowers_to_declared_plan_entry() {
    // SFR-5: the `filum` spelling lowers to the declared `FilumReduce` (the
    // kernel-plan entry), never inline base-lane MIR.
    let unit = analyze(
        r"@ nucleum
functio k(tensor<f32, [256]> a) → f32 {
    redde reducta via summa ex a apud [i] filum lane sit s { redde s }
}",
    );
    let dump = dump_analyzed_unit(unit.application_view()).expect("filum summa lowers to the SFR-5 declaration");
    assert!(
        dump.contains("filum_reduce op=sum form=declared"),
        "expected the FilumReduce declaration in the MIR dump:\n{dump}"
    );
}

#[test]
fn list_elementwise_dynamic_pair_lowers_to_array_mir_op() {
    let dump = dump_source(
        r"functio addita(lista<numerus> a, lista<numerus> b) → lista<numerus> {
    redde a + b
}",
    );
    assert!(
        dump.contains("runtime collection array_add"),
        "dynamic lista arithmetic must use the runner collection op:\n{dump}"
    );
    assert!(!dump.contains("invalid MIR"), "dynamic lista arithmetic must validate:\n{dump}");
}

// A literal capacity is a storage limit, never the live length: expanding the
// operation over `N` cells read past the live length of any list shorter than
// `N` (the audit defect), so a bounded pair takes the runtime op like any other
// pair and the runner pairs the live lengths.
#[test]
fn list_elementwise_literal_bounds_take_the_runtime_op() {
    let dump = dump_source(
        r"functio addita(lista<numerus, magnitudo 3> a, lista<numerus, magnitudo 3> b) → lista<numerus, magnitudo 3> {
    redde a + b
}",
    );
    assert!(
        dump.contains("runtime collection array_add"),
        "literal-bounded lista arithmetic must pair live lengths at run time:\n{dump}"
    );
    assert!(
        !dump.contains("construct array"),
        "a capacity must not be expanded into cells:\n{dump}"
    );
}

#[test]
fn minmax_infix_clamp_surfaces_route_through_method_twins() {
    let dump = dump_source(
        r"
functio scalar(numerus value, numerus bound) → numerus {
    redde value ⊔ bound
}

functio collection(lista<numerus> values, numerus bound) → lista<numerus> {
    redde values ⊔ bound
}

functio tensorium(tensor<f32, [3]> values, f32 bound) → tensor<f32, [3]> {
    redde values ⊔ bound
}

functio chained(lista<numerus> values, numerus lower, numerus upper) → lista<numerus> {
    redde values ⊔ lower ⊓ upper
}
",
    );
    assert_eq!(dump.matches("runtime collection maximum").count(), 4, "{dump}");
    assert_eq!(dump.matches("runtime collection minimum").count(), 1, "{dump}");
    assert!(!dump.contains("method call before runtime/provider MIR lowering"), "{dump}");
}

// ──────────────────────────────────────────────────────────────────────
// VEC-5a: a constant index on a vector is a lane projection, never an Index
// projection (a vector is a register value, not a storage buffer).
// ──────────────────────────────────────────────────────────────────────

const VECTOR_LANE_SOURCE: &str = r"
functio lane(vector<f32, magnitudo 3> v) → f32 {
    redde v[1]
}
functio asserted(vector<f32, magnitudo 3> ∪ nihil v) → f32 {
    redde v![2]
}
functio write(vector<f32, magnitudo 3> v) → vector<f32, magnitudo 3> {
    varia vector<f32, magnitudo 3> u ← v
    u[0] ← 4.0
    redde u
}
";

#[test]
fn vector_constant_index_lowers_to_a_lane_projection() {
    let dump = dump_source(VECTOR_LANE_SOURCE);
    for lane in ["lane1", "lane2", "lane0"] {
        assert!(dump.contains(&format!(".{lane}")), "missing .{lane} in:\n{dump}");
    }
    assert!(
        !dump.contains("[1]") && !dump.contains("[2]"),
        "vector lane lowered as Index:\n{dump}"
    );
}

// ──────────────────────────────────────────────────────────────────────
// VEC-5b: a run-time index on a vector is the checked lane select, an Index
// projection on the vector base (a constant lane stays VectorLane).
// ──────────────────────────────────────────────────────────────────────

const VECTOR_LANE_SELECT_SOURCE: &str = r"
functio pick(vector<f32, magnitudo 3> v, numerus i) → f32 {
    redde v[i]
}
functio store(numerus i) → vector<f32, magnitudo 3> {
    varia vector<f32, magnitudo 3> u ← [0.0, 0.0, 0.0] ↦ vector<f32, magnitudo 3>
    u[i] ← 4.0
    redde u
}
";

#[test]
fn vector_runtime_index_lowers_to_an_index_projection_on_the_vector() {
    let dump = dump_source(VECTOR_LANE_SELECT_SOURCE);
    for projection in ["return _0[_1]", "_1[_0] = "] {
        assert!(
            dump.contains(projection),
            "run-time vector index did not lower to an Index projection ({projection}):\n{dump}"
        );
    }
    assert!(!dump.contains(".lane"), "run-time index became a constant lane:\n{dump}");
}

/// A device function lowers `⇇` to the output-buffer store the recipes already
/// write (one forwarding assign, no copy-into call); a host function keeps the
/// storage-preserving `TensorCopyInto`.
#[test]
fn a_device_function_lowers_copy_into_to_a_forwarding_store() {
    let dump = dump_source(
        "+++\nlocale = \"en\"\n+++\n@ kernel\n@ public\nfn k(tf32[16, 8] a, tf32[8, 16] b, mut tf32[16, 16] out, u32 id) → void {\n    out ⇇ a ⋅ b\n}\n",
    );

    assert_eq!(dump.matches("tensor_matmul").count(), 1, "{dump}");
    assert_eq!(
        dump.matches("tensor_copy_into").count(),
        0,
        "a device function has no copy-into call:\n{dump}"
    );
    assert!(dump.contains("_2 = %0"), "the result is stored into the output param:\n{dump}");
}

#[test]
fn a_host_function_keeps_the_storage_preserving_copy_into() {
    let dump = dump_source(
        r"functio copy(tf32[3, 3] a, varia tf32[3, 3] out) → vacuum {
    out ⇇ a
}",
    );

    assert_eq!(dump.matches("tensor_copy_into").count(), 1, "{dump}");
}

#[test]
fn bounded_append_inside_do_catch_lowers_through_a_failable_helper() {
    // Fixed-capacity lists, queues, and stacks use a failable helper so the
    // capacity check precedes mutation and the error edge reaches the handler.
    let dump = dump_source(
        r"
functio exemplo() → vacuum {
    varia lista<numerus, magnitudo 2> xs ← [1, 2]
    fac { xs.appende(3) } cape err { nota err }
    varia queue<numerus, magnitudo 2> q ← vacua
    fac { q.appende(3) } cape err { nota err }
    varia stack<numerus, magnitudo 2> s ← vacua
    fac { s.appende(3) } cape err { nota err }
}
",
    );

    assert!(
        dump.matches("try_call").count() >= 3,
        "each bounded append reaches its handler through a try_call: {dump}"
    );
    assert!(
        dump.matches("return_error").count() >= 3,
        "each synthesized append helper returns capacity failure: {dump}"
    );
    assert!(
        dump.contains("function f1 -> ty#") && dump.contains("append"),
        "the synthesized helper performs the append: {dump}"
    );
}

#[test]
fn bounded_append_in_a_failable_function_propagates_on_the_declared_channel() {
    // Fixed-capacity lists, queues, and stacks use a failable helper so the
    // capacity check precedes mutation and the error edge leaves the `⇥`
    // function through its declared channel, where a caller's handler catches it.
    let source = r"
functio grow_list() → vacuum ⇥ textus {
    varia lista<numerus, magnitudo 2> xs ← vacua
    xs.appende(1)
    xs.appende(2)
    xs.appende(3)
}
functio grow_queue() → vacuum ⇥ textus {
    varia queue<numerus, magnitudo 2> q ← vacua
    q.appende(1)
    q.appende(2)
    q.appende(3)
}
functio grow_stack() → vacuum ⇥ textus {
    varia stack<numerus, magnitudo 2> s ← vacua
    s.appende(1)
    s.appende(2)
    s.appende(3)
}
incipit {
    fac { grow_list() } cape err { nota err }
    fac { grow_queue() } cape err { nota err }
    fac { grow_stack() } cape err { nota err }
}
";
    let dump = dump_source(source);

    // Every append routes through one synthesized helper per receiver kind, so
    // the only bare append statements are the three inside those helpers.
    assert_eq!(
        dump.matches("runtime collection append").count(),
        3,
        "each receiver kind appends only inside its helper: {dump}"
    );
    assert_eq!(
        dump.matches("runtime collection length").count(),
        3,
        "each helper checks the live length before mutating: {dump}"
    );
    assert!(
        dump.matches("try_call").count() >= 9,
        "each of the nine appends is a failable call: {dump}"
    );
    assert!(
        dump.matches("return_error").count() >= 12,
        "every capacity failure returns on the error channel (nine propagation sites plus three helper exits): {dump}"
    );

    // The CLIF backend must lower that helper-call MIR rather than declining it.
    let session = Session::new(la_config().with_target(Target::MirClif));
    let unit =
        crate::driver::analyze_source(&session, "bounded-append-propagates.fab", source, AnalyzeRequest::default())
            .expect("bounded append source analysis succeeds");
    let result = crate::driver::compile_analyzed(&session, "bounded-append-propagates.fab", source, unit);
    assert!(result.success(), "CLIF compilation failed: {:?}", result.diagnostics);
    assert!(
        matches!(result.output, Some(crate::Output::ClifObject(_))),
        "the compiled artifact is a CLIF object"
    );
}

#[test]
fn bounded_append_without_a_recovery_route_keeps_the_bare_operation() {
    // In an infallible body with no handler, the raw append stays: the
    // backend's capacity trap is the documented death for that shape.
    let dump = dump_source(
        r"
incipit {
    varia lista<numerus, magnitudo 2> xs ← [1, 2]
    xs.appende(3)
}
",
    );

    assert_eq!(dump.matches("runtime collection append").count(), 1, "{dump}");
    assert!(!dump.contains("try_call"), "no recovery route exists: {dump}");
    assert!(!dump.contains("return_error"), "no error edge is invented: {dump}");
}

#[test]
fn bounded_sink_on_a_mut_parameter_propagates_on_the_declared_channel() {
    // The sink method on a bounded list reached through a `mut` parameter (not
    // only through a local) must keep its failable routing: the append goes
    // through the checked helper, so the capacity failure leaves the callee on
    // its `⇥` channel and the caller's catch sees it with the list unchanged.
    // Without the routing, the bare append traps at capacity on the backend.
    let source = r#"+++
locale = "en"
+++
fn grow(mut list<int, size 2> xs) → void ⇥ string {
    xs.sink(3)
}
main {
    mut list<int, size 2> xs ← [1, 2]
    do {
        grow(mut xs)
        print "no overflow"
    }
    catch err {
        print "reported"
    }
    print xs.length()
}
"#;
    let dump = dump_source(source);

    let grow_body = dump
        .split("function f0")
        .nth(1)
        .expect("grow lowers")
        .split("function f1")
        .next()
        .expect("the append helper follows grow");
    assert!(
        grow_body.contains("try_call f1"),
        "the sink on a mut-parameter receiver calls the checked append helper: {dump}"
    );
    assert!(
        !grow_body.contains("runtime collection append"),
        "no bare append stays in the failable callee: {dump}"
    );
    assert_eq!(
        dump.matches("runtime collection append").count(),
        1,
        "the program appends only inside the helper: {dump}"
    );
    assert!(
        dump.matches("return_error").count() >= 2,
        "the helper reports capacity and the callee propagates it on `⇥`: {dump}"
    );
    assert!(
        dump.matches("try_call").count() >= 2,
        "the sink helper and the call into the failable function are both failable calls: {dump}"
    );

    // The CLIF backend must lower that helper-call MIR rather than declining it.
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit =
        crate::driver::analyze_source(&session, "bounded-sink-mut-parameter.fab", source, AnalyzeRequest::default())
            .expect("bounded sink source analysis succeeds");
    let result = crate::driver::compile_analyzed(&session, "bounded-sink-mut-parameter.fab", source, unit);
    assert!(result.success(), "CLIF compilation failed: {:?}", result.diagnostics);
}

#[test]
fn ascribed_json_object_literal_constructs_the_typed_map() {
    let dump = dump_source(
        r#"+++
locale = "en"
+++
main {
    let _ a ← {"a": 1} ∷ map<string, int>
    let _ b ← {"a": null} ∷ map<string, int ∪ none>
    print a
    print b
}
"#,
    );
    assert_eq!(
        dump.matches("construct map:").count(),
        2,
        "each ascribed JSON object literal must build the ascribed map: {dump}"
    );
}

#[test]
fn json_struct_wire_key_with_a_backslash_escape_loweres_decoded() {
    // A `@ json` name is a text literal: `«a\\b»` names the three characters
    // `a\b`, the same key the JSON object literal `{ "a\\b": 4 }` decodes to.
    // Recording must store the decoded text, never the interned payload with
    // its escape pair intact (corpus: json-genus/backslash-wire-key-keeps-one-backslash).
    let source = r#"+++
locale = "en"
+++
@ json
class Record {
    @ json { name = «a\\b» }
    mut int slashed
    mut int plain
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    let validation = lowered.validated.validation();
    let keys = validation
        .json_struct_field_keys
        .values()
        .next()
        .expect("the @ json class records one field-key map");
    let interner = validation
        .interner
        .as_interner()
        .expect("validation carries the interner");
    let wire_key = |field: &str| {
        keys.iter()
            .find(|(symbol, _)| interner.resolve(**symbol) == field)
            .map(|(_, key)| key.as_str())
    };
    assert_eq!(wire_key("slashed"), Some("a\\b"), "the wire key is the decoded literal text");
    assert_eq!(wire_key("plain"), Some("plain"), "a field without an override keeps its name");
}

#[test]
fn missing_array_row_is_a_named_lowering_error_not_a_dropped_statement() {
    // Loop and reduction lowering reach `lista<T>` rows through
    // `require_array`; a bare `find_array(..)?` returned `None` with no
    // diagnostic and the enclosing loop vanished from MIR. Lowering
    // pre-interns the rows source programs need, so the missing row is pinned
    // at the helper every loop site shares.
    let types = TypeTable::new();
    let fractus = types.primitive(Primitive::Float);
    assert!(types.find_array(fractus).is_none(), "the fixture row must start absent");
    let mut builder = FunctionBuilder::new(&types);
    assert_eq!(
        builder.require_array(fractus, Span::default(), "itera cursor element list"),
        None
    );
    assert_eq!(builder.errors.len(), 1, "the miss must push exactly one error");
    assert_eq!(
        builder.errors[0].issue,
        "missing_type_information_for_mir_lowering_itera_cursor_element_list"
    );

    let mut types = TypeTable::new();
    let fractus = types.primitive(Primitive::Float);
    let array = types.array(fractus);
    let mut builder = FunctionBuilder::new(&types);
    assert_eq!(
        builder.require_array(fractus, Span::default(), "itera cursor element list"),
        Some(array)
    );
    assert!(builder.errors.is_empty(), "the happy path pushes nothing");
}

#[test]
fn thread_return_is_refused_by_semantic_analysis_until_lane_lowering_lands() {
    let source = r"
@ nucleum
@ publica
functio k(in tensor<f32, [4]> out, de tensor<f32, [4]> src) → vacuum {
    itera ex src apud [i] filum lane sit value {
        redde filum
    }
}
";
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let diagnostics = match crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()) {
        Err(diagnostics) => diagnostics,
        Ok(_) => panic!("`redde filum` must be refused before MIR lowering"),
    };
    assert!(
        diagnostics.iter().any(|diagnostic| diagnostic.diagnostic_id
            == Some(crate::diagnostics::DiagnosticId::ReturnThreadLoweringPending))
    );
}

#[test]
fn generic_size_carrier_uses_an_annotated_whole_shape() {
    let source = r#"
functio fac<T, magnitudo Figura>(T x) → tensor<T, Figura> {
    redde vacua
}

incipit {
    sit tensor<numerus, [2, 2]> u ← fac(5)
    nota u.longitudo()
}
"#;
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("a size inferred from the store annotation lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the bound-from-annotation call validates");

    assert_eq!(lowered.monomorphizations.len(), 1);
    let call_args = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Call { args, .. } if args.len() == 2 => Some(args.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        call_args,
        [vec![
            MirOperand::Constant(MirConstant::Int(5)),
            MirOperand::Constant(MirConstant::Int(4))
        ]],
        "the hidden size formal receives the annotated shape's element count"
    );
}

#[test]
fn generic_size_class_argument_binds_the_caller_size_index() {
    let source = r#"
class Session<size C> {
    mut list<tensor<f32, [C, 4]>> ka
    mut tensor<f32, [2, C]> sc
    mut int length
}

fn feed<size C>(mut Session<size C> s, int n) → int {
    s.length ← s.length + n
    return s.length
}

fn run(int capacity) → void {
    let size C ← capacity
    let tensor<f32, [2, C]> sc ← tf32[2, C] {}
    mut list<tensor<f32, [C, 4]>> ka ← empty
    for range 0 ‥ 3 let l {
        let tensor<f32, [C, 4]> k ← tf32[C, 4] {}
        ka.append(k)
    }
    mut Session<size C> s ← Session<size C> { ka = ka, sc = sc, length = 0 }
    print feed(mut s, 5)
}

main {
    run(16)
}
"#;
    let session = Session::new(Config::default());
    let unit =
        crate::driver::analyze_source(&session, "generic-size-class-argument.fab", source, AnalyzeRequest::default())
            .expect("analysis succeeds");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("a size-generic class argument lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the size-generic class call validates");

    // The call keys `feed` by the caller's runtime size index, so the instance's
    // class parameter and the passed argument carry the same applied size.
    assert_eq!(lowered.monomorphizations.len(), 1, "one feed instance");
    let instance = lowered.monomorphizations[0].function;
    let functions = &lowered.validated.program().functions;
    let formal = functions
        .iter()
        .find(|function| function.id == instance)
        .expect("instance body")
        .params[0]
        .ty;
    let types = lowered.validated.validation().types.as_table();
    let radix_types::Type::Applied(_, formal_args) = types.get(formal.semantic_id()) else {
        panic!("the instance formal is the size-generic class application");
    };
    let [radix_types::AppliedArg::Size(formal_size)] = formal_args.as_slice() else {
        panic!("the class application carries one size argument");
    };
    assert!(
        matches!(
            types.get_index(*formal_size),
            radix_types::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(_))
        ),
        "the instance formal carries the caller's own size witness, not the callee's field axis: {:?}",
        types.get_index(*formal_size)
    );

    let mut argument_sizes = Vec::new();
    for function in functions.iter().filter(|function| function.id != instance) {
        for statement in function.blocks.iter().flat_map(|block| &block.statements) {
            let MirStatementKind::Call { callee: MirCallee::Function(target), args, .. } = &statement.kind else {
                continue;
            };
            if *target != instance {
                continue;
            }
            let [MirOperand::Place(place), ..] = args.as_slice() else {
                panic!("the class argument is a place");
            };
            let MirPlaceBase::Local(local) = place.base else {
                panic!("the class argument is a local place");
            };
            let argument_ty = function
                .locals
                .iter()
                .find(|decl| decl.id == local)
                .expect("local declaration")
                .ty;
            let radix_types::Type::Applied(_, argument_args) = types.get(argument_ty.semantic_id()) else {
                panic!("the argument is the same class application");
            };
            let [radix_types::AppliedArg::Size(size)] = argument_args.as_slice() else {
                panic!("the argument carries one size argument");
            };
            argument_sizes.push(*size);
        }
    }
    assert_eq!(argument_sizes.len(), 1, "one rewritten feed call");
    assert!(
        types.index_equals(argument_sizes[0], *formal_size),
        "the instance formal and the argument carry the same size index"
    );
}

#[test]
fn generic_size_class_argument_instance_body_uses_the_size() {
    let source = r#"
class Session<size C> {
    mut list<tensor<f32, [C, 4]>> ka
    mut tensor<f32, [2, C]> sc
    mut int length
}

fn feed<size C>(mut Session<size C> s, int n) → int {
    s.sc ← tf32[2, C] {}
    s.length ← s.length + n
    return s.length
}

fn run(int capacity) → void {
    let size C ← capacity
    let tensor<f32, [2, C]> sc ← tf32[2, C] {}
    mut list<tensor<f32, [C, 4]>> ka ← empty
    for range 0 ‥ 3 let l {
        let tensor<f32, [C, 4]> k ← tf32[C, 4] {}
        ka.append(k)
    }
    mut Session<size C> s ← Session<size C> { ka = ka, sc = sc, length = 0 }
    print feed(mut s, 5)
}

main {
    run(16)
}
"#;
    let session = Session::new(Config::default());
    let unit =
        crate::driver::analyze_source(&session, "generic-size-class-argument.fab", source, AnalyzeRequest::default())
            .expect("analysis succeeds");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("a size-generic class argument whose body uses the size lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the instance body resolves its size from its own parameter");
}

#[test]
fn generic_size_carrier_multiplies_an_explicit_whole_shape() {
    let source = r#"
functio make<T, magnitudo Figura>(T x) → tensor<T, Figura> {
    redde vacua
}

incipit {
    sit tensor<numerus, [2, 2]> u ← make<numerus, magnitudo [2, 2]>(5)
    nota u.longitudo()
}
"#;
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("an explicit multi-axis size lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the explicit multi-axis call validates");

    assert_eq!(lowered.monomorphizations.len(), 1);
    let call_args = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Call { args, .. } if args.len() == 2 => Some(args.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        call_args,
        [vec![
            MirOperand::Constant(MirConstant::Int(5)),
            MirOperand::Constant(MirConstant::Int(4))
        ]],
        "the hidden size formal receives the explicit shape's element count"
    );
}

// ---------------------------------------------------------------------------
// J — Closures capturing a value whose type carries a run-time size
// ---------------------------------------------------------------------------

/// What a closure body that reads a run-time-sized capture lowered to.
struct RuntimeSizeClosures {
    /// Per closure environment, the names of its captured bindings, sorted.
    captures: Vec<Vec<String>>,
    /// Calls left against a generic definition inside a closure body.
    generic_calls_in_closures: usize,
    /// Calls in closure bodies that reach a monomorphized instance directly.
    instance_calls_in_closures: Vec<Vec<MirOperand>>,
}

/// Lower for the clif target and validate; then report how the closure bodies call. A closure
/// that captures a run-time-sized value must bind the size in its own body, so every generic call
/// it makes resolves to a concrete instance: no backend dispatches a generic definition.
fn lower_runtime_size_closures(name: &str, source: &str) -> RuntimeSizeClosures {
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit =
        crate::driver::analyze_source(&session, name, source, AnalyzeRequest::default()).expect("analysis succeeds");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("closure capturing a run-time-sized value lowers: {errors:?}"));
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("closure capturing a run-time-sized value validates");

    let instances = lowered
        .monomorphizations
        .iter()
        .map(|instance| instance.function)
        .collect::<Vec<_>>();
    let closure_functions = lowered
        .closure_environments
        .iter()
        .map(|environment| environment.function)
        .collect::<Vec<_>>();
    let mut generic_calls_in_closures = 0;
    let mut instance_calls_in_closures = Vec::new();
    for function in lowered
        .validated
        .program()
        .functions
        .iter()
        .filter(|function| closure_functions.contains(&function.id))
    {
        for statement in function.blocks.iter().flat_map(|block| &block.statements) {
            match &statement.kind {
                MirStatementKind::Call { callee: MirCallee::Definition { .. }, .. } => generic_calls_in_closures += 1,
                MirStatementKind::Call { callee: MirCallee::Function(target), args, .. }
                    if instances.contains(target) =>
                {
                    instance_calls_in_closures.push(args.clone());
                }
                _ => {}
            }
        }
    }
    let captures = lowered
        .closure_environments
        .iter()
        .map(|environment| {
            let mut names = environment
                .captures
                .iter()
                .map(|capture| lowered.interner.resolve(capture.name).to_owned())
                .collect::<Vec<_>>();
            names.sort();
            names
        })
        .collect();
    RuntimeSizeClosures { captures, generic_calls_in_closures, instance_calls_in_closures }
}

#[test]
fn closure_capturing_a_runtime_size_class_value_binds_the_size() {
    let source = r#"
class Weights<size D> {
    let tensor<f32, [D]> out_norm
}

fn build(int d) → (int) → int {
    let size D ← d
    let tensor<f32, [D]> n ← tf32[D] {}
    let Weights<size D> w ← Weights<size D> { out_norm = n }
    return (int ignored) → int ∴ w.out_norm.length()
}

main {
    let (int) → int count ← build(3)
    print count(0)
}
"#;
    let lowered = lower_runtime_size_closures("captured-runtime-size-value.fab", source);
    assert_eq!(
        lowered.captures,
        [vec!["D".to_owned(), "w".to_owned()]],
        "the environment carries the size witness beside the value whose type names it"
    );
    assert_eq!(lowered.generic_calls_in_closures, 0);
}

#[test]
fn closure_calling_a_size_generic_function_reaches_a_concrete_instance() {
    let source = r#"
class Weights<size D> {
    let tensor<f32, [D]> out_norm
}

fn width<size D>(Weights<size D> w, int k) → int {
    let tensor<f32, [D]> scratch ← tf32[D] {}
    return scratch.length() + k
}

fn build(int d) → (int) → int {
    let size D ← d
    let tensor<f32, [D]> n ← tf32[D] {}
    let Weights<size D> w ← Weights<size D> { out_norm = n }
    return (int k) → int ∴ width(w, k)
}

main {
    let (int) → int run ← build(3)
    print run(5)
}
"#;
    let lowered = lower_runtime_size_closures("captured-runtime-size-call.fab", source);
    assert_eq!(
        lowered.generic_calls_in_closures, 0,
        "the closure body binds the captured size, so the call is monomorphized like any caller's"
    );
    assert_eq!(
        lowered.instance_calls_in_closures.len(),
        1,
        "the closure calls the size-generic function's concrete instance"
    );
}

#[test]
fn closure_passing_a_captured_size_as_a_hidden_size_argument() {
    let source = r#"
fn extent<size N>() → int {
    let tensor<f32, [N]> scratch ← tf32[N] {}
    return scratch.length()
}

fn build(int d) → (int) → int {
    let size D ← d
    let tensor<f32, [D]> n ← tf32[D] {}
    return (int k) → int ∴ extent<size D>() + n.length() + k
}

main {
    let (int) → int run ← build(3)
    print run(5)
}
"#;
    let lowered = lower_runtime_size_closures("captured-runtime-size-hidden.fab", source);
    assert_eq!(lowered.generic_calls_in_closures, 0);
    let [args] = lowered.instance_calls_in_closures.as_slice() else {
        panic!("one instance call in the closure: {:?}", lowered.instance_calls_in_closures);
    };
    assert!(
        matches!(args.as_slice(), [MirOperand::Place(_)]),
        "the hidden size formal receives the captured size, not a constant: {args:?}"
    );
}

#[test]
fn closure_capturing_a_size_named_only_as_an_explicit_size_argument() {
    let source = r#"
fn extent<size N>() → int {
    let tensor<f32, [N]> scratch ← tf32[N] {}
    return scratch.length()
}

fn build(int d) → (int) → int {
    let size D ← d
    return (int k) → int ∴ extent<size D>() + k
}

main {
    let (int) → int run ← build(3)
    print run(5)
}
"#;
    let lowered = lower_runtime_size_closures("captured-runtime-size-explicit.fab", source);
    assert_eq!(
        lowered.captures,
        [vec!["D".to_owned()]],
        "a size named only as an explicit size argument is captured for the hidden carrier"
    );
    let [args] = lowered.instance_calls_in_closures.as_slice() else {
        panic!("one instance call in the closure: {:?}", lowered.instance_calls_in_closures);
    };
    assert!(matches!(args.as_slice(), [MirOperand::Place(_)]), "{args:?}");
}

#[test]
fn closures_sharing_a_captured_runtime_size_class_value_each_bind_the_size() {
    let source = r#"
class Weights<size D> {
    let tensor<f32, [D]> out_norm
}

class Model {
    let (int) → string run
    let (int) → int count
}

fn use_weights<size D>(Weights<size D> w, int k) → string {
    return "k=§"(k)
}

fn build(int d) → Model {
    let size D ← d
    let tensor<f32, [D]> n ← tf32[D] {}
    let Weights<size D> w ← Weights<size D> { out_norm = n }
    return Model {
        run = (int k) → string ∴ use_weights(w, k),
        count = (int ignored) → int ∴ w.out_norm.length()
    }
}

main {
    let Model model ← build(3)
    print model.run(5)
    print model.count(0)
}
"#;
    let lowered = lower_runtime_size_closures("captured-runtime-size-shared.fab", source);
    assert_eq!(
        lowered.captures,
        [
            vec!["D".to_owned(), "w".to_owned()],
            vec!["D".to_owned(), "w".to_owned()]
        ],
        "each closure environment carries its own copy of the size witness"
    );
    assert_eq!(lowered.generic_calls_in_closures, 0);
    assert_eq!(
        lowered.instance_calls_in_closures.len(),
        1,
        "run calls the use_weights instance"
    );
}

#[test]
fn text_slice_return_into_nullable_result_lowers_without_a_contract_diagnostic() {
    // A `sectio` slice returned straight into a `textus ∪ nihil` result, in
    // both recovery forms (`⊥` default and the `fac`/`cape` handler). The
    // checked call records its own textus type; the union widening belongs to
    // the `⊥` default / return boundary, so MIR validation sees the exact
    // intrinsic contract instead of `text slice result is not textus`.
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let source = r#"
fn element_tag(string text, int a) → string ∪ none {
    return text.at(a) ⊥ null
}
fn tag_catch(string text, int a, int b) → string ∪ none {
    do { return text.slice(a, b) } catch err { return null }
}
fn main() → int { return 0 }
"#;
    let unit = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    let lowered = match lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()) {
        Ok(lowered) => lowered,
        Err(errors) => {
            assert!(
                errors
                    .iter()
                    .all(|error| error.issue != "invalid_mir_text_slice_result_is_not_textus"),
                "MIR must not report invalid_mir_text_slice_result_is_not_textus: {errors:?}"
            );
            panic!("MIR lowering failed: {errors:?}");
        }
    };
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .filter(|function| function.name.is_some())
            .count()
            >= 3,
        "the lowered unit carries main and both slice-returning functions"
    );
}

#[test]
fn size_generic_axis_reduction_lowers_and_populates_group_dimensions() {
    let session = Session::new(Config::default());
    let source = r#"+++
locale = "en"
+++
@ public
kernel row_sums<size R, size C>(tensor<f32, [R, C]> xs) → tensor<f32, [R]> {
    return xs.sum(axis 1)
}

@ public
kernel col_sums<size R, size C>(tensor<f32, [R, C]> xs) → tensor<f32, [C]> {
    return xs.sum(axis 0)
}

main {
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tensor<f32, [2, 3]> grid_a ← flat ↦ tensor<f32, [2, 3]>
    print row_sums(grid_a)
    print col_sums(grid_a)
    let tensor<f32, [3, 2]> grid_b ← flat ↦ tensor<f32, [3, 2]>
    print row_sums(grid_b)
}
"#;
    let unit = crate::driver::analyze_source(&session, "axis_generic.fab", source, AnalyzeRequest::default())
        .expect("size-generic axis reduction checks");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("size-generic axis reduction lowers");
    let mut group_dims: Vec<Vec<u64>> = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                MirIntrinsic::ThreadReduce(filum) => filum.group.as_ref().map(|g| g.dimensions.clone()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    group_dims.sort();
    assert_eq!(group_dims, vec![vec![2], vec![3], vec![3]]);
}

#[test]
fn register_products_into_optional_and_union_returns_lower_cleanly() {
    let session = Session::new(Config::default());
    let source = r#"+++
locale = "en"
+++
type Mat2 = matrix<f32, [2, 2]>

fn compose(matrix<f32, [2, 2]> a, matrix<f32, [2, 2]> b) → matrix<f32, [2, 2]> ∪ none {
    return a ⋅ b
}

fn compose_method(matrix<f32, [2, 2]> a, matrix<f32, [2, 2]> b) → matrix<f32, [2, 2]> ∪ none {
    return a.matmul(b)
}

fn compose_union(matrix<f32, [2, 2]> a, matrix<f32, [2, 2]> b) → matrix<f32, [2, 2]> ∪ int {
    return a ⋅ b
}

fn compose_alias(Mat2 a, Mat2 b) → Mat2 ∪ none {
    return a ⋅ b
}

fn transpose_opt(matrix<f32, [2, 3]> a) → matrix<f32, [3, 2]> ∪ none {
    return a.transpose()
}

fn matvec_opt(matrix<f32, [2, 2]> a, vector<f32, size 2> v) → vector<f32, size 2> ∪ none {
    return a ⋅ v
}

fn vecmat_opt(vector<f32, size 2> v, matrix<f32, [2, 2]> a) → vector<f32, size 2> ∪ none {
    return v ⋅ a
}

fn outer_opt(vector<f32, size 2> u, vector<f32, size 2> v) → matrix<f32, [2, 2]> ∪ none {
    return u ⊗ v
}

main {
    let matrix<f32, [2, 2]> a ← [[1.0, 0.0], [0.0, 1.0]] ↦ matrix<f32, [2, 2]>
    let matrix<f32, [2, 3]> r ← [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] ↦ matrix<f32, [2, 3]>
    let vector<f32, size 2> v ← [1.0, 2.0] ↦ vector<f32, size 2>
    let _ c1 ← compose(a, a)
    let _ c2 ← compose_method(a, a)
    let _ c3 ← compose_union(a, a)
    let _ c4 ← compose_alias(a, a)
    let _ c5 ← transpose_opt(r)
    let _ c6 ← matvec_opt(a, v)
    let _ c7 ← vecmat_opt(v, a)
    let _ c8 ← outer_opt(v, v)
    print c1 is none
    print c2 is none
    print c3 is int
    print c4 is none
    print c5 is none
    print c6 is none
    print c7 is none
    print c8 is none
}
"#;
    let unit = crate::driver::analyze_source(&session, "matrix_optional_return.fab", source, AnalyzeRequest::default())
        .expect("register optional/union returns check");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("register optional/union returns lower and validate");
    let compose_fn = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| unit.interner.resolve(name) == "compose")
        })
        .expect("compose function present in lowered MIR");
    let builds_matrix = compose_fn.blocks.iter().any(|block| {
        block.statements.iter().any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Construct { aggregate, .. }
                    if aggregate.kind == radix_mir::MirAggregateKind::Matrix
            )
        })
    });
    assert!(
        builds_matrix,
        "compose must construct a concrete Matrix aggregate before returning into the optional slot"
    );
}

#[test]
fn char_classification_unicode_corpus_compiles_for_clif() {
    let fixture = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/behavior/littera/char-classification-unicode/main.fab"
    ));
    let source = fixture
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("\n+++ text stdout")
        .next()
        .unwrap();
    // The fixture declares `locale = "en"`, so its method surfaces come from
    // that pack; the la default would not exercise the English reader rows.
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("installed en pack should load");
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_locale_pack(pack),
    );
    let unit = crate::driver::analyze_source(&session, "char-classification.fab", source, AnalyzeRequest::default())
        .expect("classification source analyzes");
    let result = crate::driver::compile_analyzed(&session, "char-classification.fab", source, unit);
    assert!(result.success(), "CLIF compilation failed: {:?}", result.diagnostics);
}

#[test]
fn char_classification_ascii_literal_receiver_is_rejected() {
    let source = "main { print '7'.letter() }";
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let Err(errors) = crate::driver::analyze_source(&session, "char-literal.fab", source, AnalyzeRequest::default())
    else {
        panic!("ASCII receiver must be rejected");
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::UnknownMethod)),
        "{errors:?}"
    );
}

#[test]
fn alias_class_head_construction_lowers_struct() {
    let source = r#"
class C<T> { let T value }
type SV = C<int>
fn build() → int {
    let SV sv ← SV { value = 7 }
    return sv.value
}
"#;
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
    assert!(dump.contains("construct struct def#"), "{dump}");
    assert!(!dump.contains("verte cast before aggregate MIR lowering"));
}

#[test]
fn alias_record_identity_ascription_lowers() {
    let source = r#"
type R = record<value: int>
fn read() → int {
    let record<value: int> original ← record<value: int> { value = 7 }
    let R copy ← original ∷ R
    return copy.value
}
"#;
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
    assert!(dump.contains("construct record"), "{dump}");
}

#[test]
fn alias_collection_identity_ascription_lowers() {
    let source = r#"
type Numbers = list<int>
type NumbersAgain = Numbers
type Vec2 = vector<f32, size 2>
type Unique = set<int>
type Scores = map<string, int>
fn read() {
    let list<int> xs ← [7, 8]
    let NumbersAgain ys ← xs ∷ NumbersAgain
    print ys
    let vector<f32, size 2> v ← [1.0, 2.0] ↦ vector<f32, size 2>
    let Vec2 w ← v ∷ Vec2
    print w[1]
    let set<int> s ← [3, 4, 3]
    let Unique t ← s ∷ Unique
    print t.length(), t.has(4)
    let map<string, int> m ← { "a": 10 }
    let Scores n ← m ∷ Scores
    print n.length(), n["a"]
}
"#;
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
    assert!(dump.contains("construct array"), "{dump}");
}

#[test]
fn aliased_b8_generic_word_and_page_endian_conversions_keep_matching_return_types() {
    for (case, source, expected_capacity) in [
        (
            "generic-page-aliased-b8-matching-accepts",
            include_str!(
                "../../../../corpus/behavior/conversio-matrix/generic-page-aliased-b8-matching-accepts/main.fab"
            ),
            8192_u64,
        ),
        (
            "generic-word-aliased-b8-matching-accepts",
            include_str!(
                "../../../../corpus/behavior/conversio-matrix/generic-word-aliased-b8-matching-accepts/main.fab"
            ),
            8_u64,
        ),
    ] {
        let session = Session::new(Config::default().with_target(Target::MirClif));
        let unit = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
            .unwrap_or_else(|errors| panic!("{case}: analysis fails: {errors:?}"));
        let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
            .unwrap_or_else(|errors| panic!("{case}: MIR lowering fails: {errors:?}"));
        let types = &lowered.validated.validation().types;
        let mut checked = 0;
        for call in lowered
            .validated
            .program()
            .functions
            .iter()
            .chain(lowered.generic_templates.iter())
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. } => Some(call),
                _ => None,
            })
        {
            let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
                continue;
            };
            let Type::BoundedBytes { capacity } = types.get(conversion.target_ty.semantic_id()) else {
                continue;
            };
            let IndexExpr::Literal(value) = types.get_index(*capacity) else {
                panic!("{case}: bounded byte-list capacity is not a literal");
            };
            assert_eq!(*value, expected_capacity, "{case}: unexpected conversion capacity");
            assert!(
                types.equals(conversion.target_ty.semantic_id(), call.return_ty.semantic_id()),
                "{case}: endian conversion target {:?} does not match its return type {:?}",
                conversion.target_ty,
                call.return_ty
            );
            checked += 1;
        }
        assert!(checked > 0, "{case}: no aliased b8 endian conversion reached MIR");
    }
}

#[test]
fn dynamic_ranged_gather_corpus_lowers_to_mir() {
    let case = include_str!("../../../../corpus/behavior/dynamic-ranged-tensor-gather/main.fab");
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit = crate::driver::analyze_source(&session, "gather.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("gather lowers to MIR");
}

#[test]
fn dynamic_ranged_gather_operand_without_cli_does_not_bind() {
    let case = include_str!("../../../../corpus/behavior/dynamic-ranged-tensor-gather/main.fab");
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let annotation = "@ cli { name = \"dynamic-ranged-tensor-gather\" }\n";
    assert_eq!(source.matches(annotation).count(), 1);
    let source = source.replace(annotation, "");
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let Err(errors) = crate::driver::analyze_source(&session, "gather.fab", &source, AnalyzeRequest::default()) else {
        panic!("an operand without a CLI root must not create an argument record");
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::TypeHasNoField)),
        "expected the missing args.n field, got {errors:?}"
    );
}

#[test]
fn dynamic_ranged_gather_cli_on_kernel_is_rejected() {
    let case = include_str!("../../../../corpus/behavior/dynamic-ranged-tensor-gather/main.fab");
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let annotation = "@ cli { name = \"dynamic-ranged-tensor-gather\" }\n";
    assert_eq!(source.matches(annotation).count(), 1);
    let source = source
        .replacen(annotation, "", 1)
        .replacen("@ kernel\n", &format!("{annotation}@ kernel\n"), 1);
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let Err(errors) = crate::driver::analyze_source(&session, "gather.fab", &source, AnalyzeRequest::default()) else {
        panic!("a CLI annotation on a kernel must be rejected");
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::CliOnNotMain)),
        "expected CliOnNotMain, got {errors:?}"
    );
}

#[test]
fn dynamic_trapping_gather_corpus_cli_analyzes() {
    let case = include_str!("../../../../corpus/behavior/dynamic-trapping-tensor-gather/main.fab");
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let session = Session::new(Config::default().with_target(Target::HirRust));
    crate::driver::analyze_source(&session, "gather.fab", source, AnalyzeRequest::default())
        .expect("trapping gather CLI analyzes");
}

#[test]
fn intersection_bound_reference_lowers_to_validated_mir() {
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let source = include_str!("../../../../corpus/reference/keyword/implet/multi-bound.fab");
    let unit = crate::driver::analyze_source(&session, "multi-bound.fab", source, AnalyzeRequest::default())
        .expect("intersection bound reference checks");
    lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("intersection bound reference lowers to validated MIR");
}

#[test]
fn lowers_formata_hole_inferred_from_expected_tensor() {
    let case =
        include_str!("../../../../corpus/behavior/tensor-type-directed/formata-hole-infers-from-expected/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    let dump = dump_source(source);
    assert!(dump.contains("runtime collection tensor_reshape"), "{dump}");
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn generic_struct_with_direction_policy_monomorphizes_and_validates() {
    let source = r#"+++
locale = "en"
+++

class Box<K, via Dir ∈ [asc, desc] = asc> {
    mut list<K> index = []

    fn put(K key) → void {
        insert<K, via Dir>(mut self.index, key)
    }

    fn keys() → list<K> {
        return self.index
    }
}

fn empty<K, via Dir ∈ [asc, desc] = asc>() → Box<K, via Dir> {
    return Box {}
}

@ private
fn insert<K, via Dir ∈ [asc, desc]>(mut list<K> index, K key) → void {
    index.append(key)
    index.sort<via Dir>()
}

main {
    mut Box<string, via asc> a ← empty<string, via asc>()
    mut Box<string, via desc> d ← empty<string, via desc>()
    a.put("b")
    a.put("a")
    d.put("b")
    d.put("a")
    assert a.keys().length() ≡ 2
    assert d.keys().length() ≡ 2
}
"#;
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit =
        crate::driver::analyze_source(&session, "box.fab", source, AnalyzeRequest::default()).expect("Box analyzes");
    lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("generic struct with asc and desc direction policies lowers to validated MIR");
}

#[test]
fn lowers_range_inclusion_methods_and_glyphs_to_validated_mir() {
    let source = r"fn check(range<int> a, range<int> b) → bool {
    let bool g1 ← a ⊂ b
    let bool g2 ← a ⊆ b
    let bool g3 ← a ⊃ b
    let bool g4 ← a ⊇ b
    let bool m1 ← a.subset(b)
    let bool m2 ← a.subseteq(b)
    let bool m3 ← a.supset(b)
    let bool m4 ← a.supseteq(b)
    return g1 and g2 and g3 and g4 and m1 and m2 and m3 and m4
}";
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit = crate::driver::analyze_source(&session, "range_inclusion.fab", source, AnalyzeRequest::default())
        .expect("range inclusion checks");
    let dump = dump_analyzed_unit(unit.application_view()).expect("range inclusion lowers to validated MIR");
    for op in [
        "runtime collection is_strict_subset",
        "runtime collection is_subset",
        "runtime collection is_strict_superset",
        "runtime collection is_superset",
    ] {
        assert_eq!(
            dump.matches(op).count(),
            2,
            "expected glyph + method lowering for `{op}` in:\n{dump}"
        );
    }
}

#[test]
fn lowers_specialized_conversion_policy_corpus_cases() {
    for (locale, fixture) in [
        (
            "en",
            include_str!("../../../../corpus/behavior/conversion-policy-param/en/main.fab"),
        ),
        (
            "la",
            include_str!("../../../../corpus/behavior/conversion-policy-param/la/main.fab"),
        ),
    ] {
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout\n")
            .unwrap()
            .0;
        let pack =
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale)).unwrap();
        let config = Config::default()
            .with_target(Target::MirClif)
            .with_resolved_locale_pack(pack);
        let session = Session::new(config.clone());
        let mut unit =
            crate::driver::analyze_source(&session, "conversion_policy.fab", source, AnalyzeRequest::default())
                .expect("analysis succeeds");
        crate::driver::qualify_for_target(&mut unit, &config, "conversion_policy.fab", source)
            .expect("qualification specializes policy bindings");
        let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
        assert!(dump.contains("runtime convert runtime"), "{locale}: {dump}");
    }
}

#[test]
fn rejects_specialized_conversion_policy_corpus_cases() {
    for (locale, fixture) in [
        (
            "en",
            include_str!("../../../../corpus/reference/reject/conversion-policy-param/en/main.fab"),
        ),
        (
            "la",
            include_str!("../../../../corpus/reference/reject/conversion-policy-param/la/main.fab"),
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let pack =
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale)).unwrap();
        let config = Config::default()
            .with_target(Target::MirClif)
            .with_resolved_locale_pack(pack);
        let session = Session::new(config.clone());
        let errors =
            match crate::driver::analyze_source(&session, "conversion_policy.fab", source, AnalyzeRequest::default()) {
                Ok(_) => panic!("wrong-family policy must be rejected"),
                Err(errors) => errors,
            };
        assert!(
            errors
                .iter()
                .any(|error| error.diagnostic_id
                    == Some(crate::diagnostics::DiagnosticId::ConversionViaPolicyParamMismatch)),
            "{locale}: {errors:?}"
        );
    }
}

#[test]
fn lowers_forwarded_rope_layout_policy_parameter_for_both_layouts() {
    let source = r#"
fn apply_rope<size D, via Layout ∈ [interleaved, half]>(
    tensor<f32, [4]> x,
    int pos,
    tensor<f32, [1, 2, 3]> table
) → tensor<f32, [4]> {
    return x.rope<size D, via Layout>(pos, table)
}

fn outer_rope<size D, via L ∈ [interleaved, half]>(
    tensor<f32, [4]> x,
    int pos,
    tensor<f32, [1, 2, 3]> table
) → tensor<f32, [4]> {
    return apply_rope<size D, via L>(x, pos, table)
}

main {
    let list<f32> flat ← [1.0, 0.0, 0.0, 0.0]
    let tensor<f32, [4]> x ← flat ↦ tensor<f32, [4]>
    let list<f32> table_flat ← [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    let tensor<f32, [1, 2, 3]> rope_table ← table_flat ↦ tensor<f32, [1, 2, 3]>
    print outer_rope<size 4, via interleaved>(x, 0, rope_table)
    print outer_rope<size 4, via half>(x, 0, rope_table)
}
"#;
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_resolved_locale_pack(pack);
    let session = Session::new(config.clone());
    let mut unit =
        crate::driver::analyze_source(&session, "rope_policy_forward.fab", source, AnalyzeRequest::default())
            .expect("analysis succeeds");
    crate::driver::qualify_for_target(&mut unit, &config, "rope_policy_forward.fab", source)
        .expect("qualification succeeds");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("MIR lowering succeeds for forwarded rope layout policy");
    let ops: Vec<radix_mir::MirCollectionOp> = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            radix_mir::MirStatementKind::RuntimeCall { call, .. } => match call.intrinsic {
                radix_mir::MirIntrinsic::Collection(op) => Some(op),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert!(
        ops.contains(&radix_mir::MirCollectionOp::TensorRope),
        "expected TensorRope in specialized MIR: {ops:?}"
    );
    assert!(
        ops.contains(&radix_mir::MirCollectionOp::TensorRopeHalf),
        "expected TensorRopeHalf in specialized MIR: {ops:?}"
    );
}

#[test]
fn lowers_forwarded_softmax_mask_policy_parameter_for_both_masks() {
    let source = r#"
fn apply_softmax<via Mask ∈ [full, causal]>(tensor<f32, [2, 2]> x) → tensor<f32, [2, 2]> {
    return x.softmax<via Mask>()
}

fn outer_softmax<via M ∈ [full, causal]>(tensor<f32, [2, 2]> x) → tensor<f32, [2, 2]> {
    return apply_softmax<via M>(x)
}

main {
    let list<f32> flat ← [0.0, 0.0, 0.0, 0.0]
    let tensor<f32, [2, 2]> x ← flat ↦ tensor<f32, [2, 2]>
    print outer_softmax<via full>(x)
    print outer_softmax<via causal>(x)
}
"#;
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_resolved_locale_pack(pack);
    let session = Session::new(config.clone());
    let mut unit =
        crate::driver::analyze_source(&session, "softmax_policy_forward.fab", source, AnalyzeRequest::default())
            .expect("analysis succeeds");
    crate::driver::qualify_for_target(&mut unit, &config, "softmax_policy_forward.fab", source)
        .expect("qualification succeeds");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("MIR lowering succeeds for forwarded softmax mask policy");
    let ops: Vec<radix_mir::MirCollectionOp> = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            radix_mir::MirStatementKind::RuntimeCall { call, .. } => match call.intrinsic {
                radix_mir::MirIntrinsic::Collection(op) => Some(op),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert!(
        ops.contains(&radix_mir::MirCollectionOp::TensorSoftmax),
        "expected TensorSoftmax in specialized MIR: {ops:?}"
    );
    assert!(
        ops.contains(&radix_mir::MirCollectionOp::TensorCausalMaskedSoftmax),
        "expected TensorCausalMaskedSoftmax in specialized MIR: {ops:?}"
    );
}

#[path = "device_catch_lower_test.rs"]
mod device_catch_lower_test;
