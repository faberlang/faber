//! AC-5: `apud` coordinate iteration typechecking — tensor/matrix element
//! dispatch, arity-vs-rank rule, mode rule, and fail-closed decline shapes.
//!
//! Assertions are structured (`code` + `DiagnosticId` + args), never rendered prose.

use radix_diagnostics::DiagnosticId;

use crate::test_support::{self, AnalyzedFixture};

/// First error diagnostic carrying `expected`, if any.
fn find_error(result: &AnalyzedFixture, expected: DiagnosticId) -> Option<crate::SemanticError> {
    result
        .diagnostics
        .iter()
        .find(|err| err.is_error() && err.diagnostic_id == Some(expected))
        .cloned()
}

/// Assert the diagnostic's catalog code and a named string arg value.
fn assert_code_and_arg(err: &crate::SemanticError, code: &str, name: &str, value: &str) {
    assert_eq!(
        crate::semantic_spec(err.kind).code,
        code,
        "diagnostic code for {:?}",
        err.diagnostic_id
    );
    assert_eq!(
        err.args
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| arg.value.as_str()),
        Some(value),
        "diagnostic arg {name:?} for {:?}",
        err.diagnostic_id
    );
}

fn assert_rejects_arity(source: &str, expected: &str, actual: &str) {
    let result = test_support::analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected arity rejection, got: {:?}",
        result.diagnostics
    );
    let err = find_error(&result, DiagnosticId::ForLoopApudArityMismatch).unwrap_or_else(|| {
        panic!(
            "missing ForLoopApudArityMismatch in {:?}",
            result.diagnostics
        )
    });
    assert_code_and_arg(&err, "SEM010", "expected", expected);
    assert_code_and_arg(&err, "SEM010", "actual", actual);
}

#[test]
fn rank2_indexed_single_coordinate_rejects_with_arity_issue() {
    assert_rejects_arity(
        r"
functio grid(tensor<f32, [2, 3]> m) → vacuum {
    itera ex m apud [i] sit cell {
        tacet
    }
}",
        "2",
        "1",
    );
}

#[test]
fn rank2_tensor_without_indexed_rejects_with_arity_issue() {
    assert_rejects_arity(
        r"
functio grid(tensor<f32, [2, 3]> m) → vacuum {
    itera ex m sit cell {
        tacet
    }
}",
        "2",
        "0",
    );
}

#[test]
fn rank2_indexed_three_coordinates_rejects_with_arity_issue() {
    assert_rejects_arity(
        r"
functio grid(tensor<f32, [2, 3]> m) → vacuum {
    itera ex m apud [i, j, k] sit cell {
        tacet
    }
}",
        "2",
        "3",
    );
}

#[test]
fn matrix_indexed_wrong_arity_rejects_with_arity_issue() {
    assert_rejects_arity(
        r"
functio grid(matrix<f32, [2, 3]> m) → vacuum {
    itera ex m apud [i] sit cell {
        tacet
    }
}",
        "2",
        "1",
    );
}

#[test]
fn matrix_without_indexed_rejects_with_arity_issue() {
    assert_rejects_arity(
        r"
functio grid(matrix<f32, [2, 3]> m) → vacuum {
    itera ex m sit cell {
        tacet
    }
}",
        "2",
        "0",
    );
}

#[test]
fn indexed_on_zero_origin_range_is_accepted_and_materializes_coordinate_local() {
    let result = test_support::analyze_source_la(
        r"
functio count() → signatus {
    varia signatus total ← 0
    itera ab 0‥3 apud [i] sit x {
        total ← total + i + x
    }
    redde total
}",
    );
    assert!(
        result.is_ok(),
        "expected zero-origin range apud to pass, got: {:?}",
        result.diagnostics
    );
    assert_eq!(
        result.presentation.loops.range_coordinates.len(),
        1,
        "expected one range_coordinates witness"
    );
    let witness = result.presentation.loops.range_coordinates[0];
    let body = result
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func) => func.body.as_ref(),
            _ => None,
        })
        .expect("function body");
    let loop_expr = body
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            radix_hir::HirStatementKind::Expr(expr)
                if matches!(expr.kind, radix_hir::HirExpressionKind::For { .. }) =>
            {
                Some(expr)
            }
            _ => None,
        })
        .expect("itera expression");
    let radix_hir::HirExpressionKind::For {
        mode,
        coordinates,
        binding,
        body: loop_body,
        ..
    } = &loop_expr.kind
    else {
        unreachable!();
    };
    assert_eq!(*mode, radix_hir::HirForMode::Range);
    assert!(coordinates.is_empty(), "range Itera coordinates must clear");
    assert_eq!(witness.expr, loop_expr.id);
    let first_stmt = loop_body.statements.first().expect("synthesized local");
    assert_eq!(first_stmt.id, witness.stmt_id);
    let radix_hir::HirStatementKind::Local(local) = &first_stmt.kind else {
        panic!("expected synthesized local, got {:?}", first_stmt.kind);
    };
    assert!(!local.mutable);
    assert_eq!(local.def_id, witness.local);
    assert!(matches!(
        local.init.as_ref().map(|expr| &expr.kind),
        Some(radix_hir::HirExpressionKind::Path(def_id)) if *def_id == *binding
    ));
}

#[test]
fn indexed_on_implied_zero_origin_ranges_is_accepted() {
    for source in [
        r"
functio excl(signatus n) → signatus {
    varia signatus total ← 0
    itera ante n apud [i] sit x {
        total ← total + i + x
    }
    redde total
}",
        r"
functio incl(signatus n) → signatus {
    varia signatus total ← 0
    itera usque n apud [i] sit x {
        total ← total + i + x
    }
    redde total
}",
    ] {
        let result = test_support::analyze_source_la(source);
        assert!(
            result.is_ok(),
            "implied range apud failed: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn single_range_apud_wrong_arity_rejects_with_arity_issue() {
    assert_rejects_arity(
        r"
functio count() → vacuum {
    itera ab 0‥3 apud [i, j] sit x {
        tacet
    }
}",
        "1",
        "2",
    );
}

#[test]
fn non_thread_range_apud_admits_nonzero_stepped_and_reverse_ranges() {
    for source in [
        r"
functio nonzero() → signatus {
    varia signatus total ← 0
    itera ab 1‥4 apud [i] sit x {
        total ← total + i + x
    }
    redde total
}",
        r"
functio stepped() → signatus {
    varia signatus total ← 0
    itera ab 0‥4 per 2 apud [i] sit x {
        total ← total + i + x
    }
    redde total
}",
        r"
functio implied_stepped() → signatus {
    varia signatus total ← 0
    itera ante 4 per 2 apud [i] sit x {
        total ← total + i + x
    }
    redde total
}",
        r"
functio descending() → signatus {
    varia signatus total ← 0
    itera retro 0…6 per 2 apud [i] sit x {
        total ← total + i + x
    }
    redde total
}",
        r"
functio unbounded() → signatus {
    varia signatus total ← 0
    itera ab 0‥∞ apud [i] sit x {
        si i ≡ 3 { rumpe }
        total ← total + i + x
    }
    redde total
}",
        r"
functio comma_nonzero(lista<signatus> xs) → signatus {
    varia signatus total ← 0
    itera ex xs, ab 1‥4 apud [i, j] sit x, k {
        total ← total + i + j + x + k
    }
    redde total
}",
        r"
functio comma_two_nonzero_ranges() → signatus {
    varia signatus total ← 0
    itera ab 1‥3, ab 10‥12 apud [i, j] sit a, b {
        total ← total + i + j + a + b
    }
    redde total
}",
    ] {
        let result = test_support::analyze_source_la(source);
        assert!(
            result.is_ok(),
            "expected non-thread range apud to pass, got: {:?}\nsource:\n{source}",
            result.diagnostics
        );
        assert!(
            !result.presentation.loops.range_coordinates.is_empty(),
            "expected materialized range_coordinates witness for:\n{source}"
        );
        assert!(
            find_error(&result, DiagnosticId::ForLoopLaneRangeRequiresZeroOrigin).is_none(),
            "non-thread range apud must not emit filum diagnostic: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn thread_range_coord_nonzero_or_step_uses_lane_zero_origin_issue() {
    for source in [
        r"
@ nucleum
@ publica
functio bad_origin(varia tensor<f32, [4]> out) → vacuum {
    itera ab 1‥4 apud [i] filum lane sit x {
        out[[i]] ← 1.0
    }
}",
        r"
@ nucleum
@ publica
functio bad_step(varia tensor<f32, [8]> out) → vacuum {
    itera ab 0‥8 per 2 apud [i] filum lane sit x {
        out[[i]] ← 1.0
    }
}",
    ] {
        let result = test_support::analyze_source_la(source);
        let err = find_error(&result, DiagnosticId::ForLoopLaneRangeRequiresZeroOrigin)
            .unwrap_or_else(|| {
                panic!(
                    "missing ForLoopLaneRangeRequiresZeroOrigin in {:?}",
                    result.diagnostics
                )
            });
        assert_eq!(crate::semantic_spec(err.kind).code, "SEM008");
        assert!(
            find_error(&result, DiagnosticId::ForLoopApudRangeRequiresZeroOrigin).is_none(),
            "thread range should not duplicate non-filum diagnostic: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn comma_head_apud_splits_across_ranges_lockstep_and_multiple_ex_clauses() {
    for source in [
        // Two range clauses in a thread lane kernel
        r"
@ nucleum
@ publica
functio range_grid(varia tensor<i32, [2, 3]> out) → vacuum {
    itera ab 0‥2, ab 0‥3 apud [i, j] filum lane sit r, c {
        out[[i, j]] ← r * 10 + c
    }
}",
        // Rank-2 ex + range in a thread lane kernel
        r"
@ nucleum
@ publica
functio ex_then_range(tensor<i32, [2, 3]> grid, varia tensor<i32, [2, 3, 4]> out) → vacuum {
    itera ex grid, ab 0‥4 apud [r, c, k] filum lane sit cell, j {
        out[[r, c, k]] ← cell + j
    }
}",
        // Range + rank-2 ex in a thread lane kernel
        r"
@ nucleum
@ publica
functio range_then_ex(tensor<i32, [2, 3]> grid, varia tensor<i32, [4, 2, 3]> out) → vacuum {
    itera ab 0‥4, ex grid apud [k, r, c] filum lane sit i, cell {
        out[[k, r, c]] ← i + cell
    }
}",
        // Two rank-2 ex clauses (lifting the at-most-one ex clause restriction)
        r"
@ nucleum
@ publica
functio two_rank2_ex(tensor<i32, [2, 2]> a, tensor<i32, [2, 3]> b, varia tensor<i32, [2, 2, 2, 3]> out) → vacuum {
    itera ex a, ex b apud [r1, c1, r2, c2] filum lane sit va, vb {
        out[[r1, c1, r2, c2]] ← va + vb
    }
}",
        // Rank-2 ex + range + rank-2 ex across three clauses
        r"
functio three_clause_split(tensor<i32, [2, 2]> a, tensor<i32, [2, 2]> b) → i32 {
    varia i32 total ← 0
    itera ex a, ab 0‥3, ex b apud [r1, c1, k, r2, c2] sit va, x, vb {
        total ← total + va + vb + x + r1 + c1 + k + r2 + c2
    }
    redde total
}",
        // Lockstep + range
        r"
functio lockstep_and_range() → signatus {
    varia signatus total ← 0
    itera ex [1, 2] cum [3, 4], ab 0‥3 apud [i, j] sit a cum b, k {
        total ← total + a + b + i + j + k
    }
    redde total
}",
    ] {
        let result = test_support::analyze_source_la(source);
        assert!(
            result.is_ok(),
            "expected comma-head apud split to pass, got: {:?}",
            result.diagnostics
        );
    }
}

fn assert_rejects_head_arity(source: &str, expected: &str, actual: &str) {
    let result = test_support::analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected comma-head arity rejection, got: {:?}",
        result.diagnostics
    );
    let err =
        find_error(&result, DiagnosticId::ForLoopApudHeadArityMismatch).unwrap_or_else(|| {
            panic!(
                "missing ForLoopApudHeadArityMismatch in {:?}",
                result.diagnostics
            )
        });
    assert_code_and_arg(&err, "SEM010", "expected", expected);
    assert_code_and_arg(&err, "SEM010", "actual", actual);
}

#[test]
fn comma_head_apud_count_mismatch_rejects_with_head_arity_issue() {
    // 2 ranges = 2 axes, only 1 name
    assert_rejects_head_arity(
        r"
functio short_ranges(signatus m, signatus n) → vacuum {
    itera ab 0‥m, ab 0‥n apud [i] sit r, c {
        tacet
    }
}",
        "2",
        "1",
    );
    // rank-2 tensor + range = 3 axes, only 2 names (parser groups 1+1)
    assert_rejects_head_arity(
        r"
functio short_tensor_and_range(tensor<i32, [2, 3]> grid) → vacuum {
    itera ex grid, ab 0‥4 apud [r, c] sit cell, k {
        tacet
    }
}",
        "3",
        "2",
    );
    // two rank-2 tensors = 4 axes, only 3 names
    assert_rejects_head_arity(
        r"
functio short_two_tensors(tensor<i32, [2, 3]> a, tensor<i32, [2, 3]> b) → vacuum {
    itera ex a, ex b apud [r1, c1, r2] sit va, vb {
        tacet
    }
}",
        "4",
        "3",
    );
    // 2 ranges = 2 axes, 3 names
    assert_rejects_head_arity(
        r"
functio extra_names() → vacuum {
    itera ab 0‥2, ab 0‥3 apud [i, j, k] sit r, c {
        tacet
    }
}",
        "2",
        "3",
    );
}

#[test]
fn comma_head_apud_over_unindexed_clause_admits_rank1_ordinal() {
    let result = test_support::analyze_source_la(
        r"
functio set_and_range(copia<signatus> s) → signatus {
    varia signatus total ← 0
    itera ex s, ab 0‥3 apud [i, j] sit x, k {
        total ← total + i + j + x + k
    }
    redde total
}",
    );
    assert!(
        result.is_ok(),
        "expected comma-head unindexed clause with rank-1 ordinal to pass, got: {:?}",
        result.diagnostics
    );
    assert_rejects_head_arity(
        r"
functio set_and_range_extra(copia<signatus> s) → vacuum {
    itera ex s, ab 0‥3 apud [i, j, extra] sit x, k {
        tacet
    }
}",
        "2",
        "3",
    );
}

#[test]
fn indexed_on_reference_admits_same_coordinates_as_from() {
    for source in [
        r"
functio indices(lista<signatus> xs) → signatus {
    varia signatus total ← 0
    itera de xs apud [i] sit k {
        total ← total + i + k
    }
    redde total
}",
        r"
functio grid(tensor<f32, [2, 3]> g) → signatus {
    varia signatus total ← 0
    itera de g apud [r, c] sit idx {
        total ← total + r + c + idx
    }
    redde total
}",
        r"
functio mat(matrix<f32, [2, 3]> m) → signatus {
    varia signatus total ← 0
    itera de m apud [r, c] sit idx {
        total ← total + r + c + idx
    }
    redde total
}",
        r"
functio map_scalar(tabula<textus, signatus> m) → signatus {
    varia signatus total ← 0
    itera de m apud [k] sit key {
        si k ≡ key { total ← total + 1 }
    }
    redde total
}",
        r"
functio map_tuple(tabula<iuncta<textus, signatus>, signatus> m) → signatus {
    varia signatus total ← 0
    itera de m apud [name, n] sit key {
        total ← total + n
    }
    redde total
}",
    ] {
        let result = test_support::analyze_source_la(source);
        assert!(
            result.is_ok(),
            "expected ref apud to pass, got: {:?}\nsource:\n{source}",
            result.diagnostics
        );
    }
    assert_rejects_arity(
        r"
functio ref_grid_wrong_arity(tensor<f32, [2, 3]> g) → vacuum {
    itera de g apud [i] sit idx {
        tacet
    }
}",
        "2",
        "1",
    );
    assert_rejects_arity(
        r"
functio ref_tuple_map_wrong_arity(tabula<iuncta<textus, signatus>, signatus> m) → vacuum {
    itera de m apud [k] sit key {
        tacet
    }
}",
        "2",
        "1",
    );
}

#[test]
fn indexed_on_ragged_nested_list_rejects_with_rank1_arity() {
    // design note: a list is rank 1 — `xs[i]` takes one index — so two names are
    // an arity mismatch, never a ragged rank-2 walk.
    assert_rejects_arity(
        r"
functio ragged(lista<lista<signatus>> pairs) → vacuum {
    itera ex pairs apud [i, j] sit cell {
        tacet
    }
}",
        "1",
        "2",
    );
}

#[test]
fn indexed_on_tuple_key_map_with_one_name_rejects_arity() {
    assert_rejects_arity(
        r"
functio sales(tabula<iuncta<textus, signatus>, signatus> m) → vacuum {
    itera ex m apud [k] sit v {
        tacet
    }
}",
        "2",
        "1",
    );
}

fn assert_rejects_indexed(source: &str) {
    let result = test_support::analyze_source_la(source);
    let err = find_error(&result, DiagnosticId::ForLoopApudRequiresIndexedIterable).unwrap_or_else(
        || {
            panic!(
                "missing ForLoopApudRequiresIndexedIterable in {:?}",
                result.diagnostics
            )
        },
    );
    assert_eq!(crate::semantic_spec(err.kind).code, "SEM010");
}

#[test]
fn indexed_on_unindexed_iterables_admits_single_ordinal_and_rejects_extra_coords() {
    for source in [
        r"
functio members(copia<signatus> s) → signatus {
    varia signatus total ← 0
    itera ex s apud [i] sit x {
        total ← total + i + x
    }
    redde total
}",
        r"
functio queue_walk(queue<signatus> q) → signatus {
    varia signatus total ← 0
    itera ex q apud [i] sit x {
        total ← total + i + x
    }
    redde total
}",
        r"
functio stack_walk(stack<signatus> st) → signatus {
    varia signatus total ← 0
    itera ex st apud [i] sit x {
        total ← total + i + x
    }
    redde total
}",
        r"
functio text_walk(textus s) → signatus {
    varia signatus total ← 0
    itera ex s apud [i] sit ch {
        total ← total + i
    }
    redde total
}",
        r"
functio ascii_walk(ascii s) → signatus {
    varia signatus total ← 0
    itera ex s apud [i] sit ch {
        total ← total + i
    }
    redde total
}",
        r"
functio bounded_list_walk(lista<signatus, magnitudo 4> xs) → signatus {
    varia signatus total ← 0
    itera ex xs apud [i] sit x {
        total ← total + i + x
    }
    redde total
}",
        r"
ordo Color { Rubrum, Viride, Caeruleum }
functio enum_walk() → signatus {
    varia signatus total ← 0
    itera ex Color apud [i] sit c {
        total ← total + i
    }
    redde total
}",
    ] {
        let result = test_support::analyze_source_la(source);
        assert!(
            result.is_ok(),
            "expected unindexed apud [i] to pass, got: {:?}\nsource:\n{source}",
            result.diagnostics
        );
    }

    // `cursor` is spelled via the locale pack; test with `la` pack loaded.
    let la_pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .expect("la locale pack");
    let cursor_src = r"
functio gen() fiunt → signatus {
    cede 1
}
functio stream() → signatus {
    varia signatus total ← 0
    itera ex gen() apud [i] sit x {
        total ← total + i + x
    }
    redde total
}";
    let lexed = radix_lexer::lex_with_locale_pack(cursor_src, &la_pack);
    assert!(lexed.errors.is_empty(), "{:?}", lexed.errors);
    let parsed = radix_parser::parse(lexed);
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let mut interner = parsed.interner;
    let mut config = crate::PassConfig::for_checking();
    config.locale_pack = Some(la_pack);
    let cursor_result = crate::analyze(parsed.program.as_ref().unwrap(), &config, &mut interner);
    assert!(
        cursor_result.success(),
        "expected cursor apud [i] to pass, got: {:?}",
        cursor_result.diagnostics
    );

    for source in [
        r"
functio members_two(copia<signatus> s) → vacuum {
    itera ex s apud [i, j] sit x {
        tacet
    }
}",
        r"
functio text_two(textus s) → vacuum {
    itera ex s apud [i, j] sit ch {
        tacet
    }
}",
        r"
functio queue_two(queue<signatus> q) → vacuum {
    itera ex q apud [i, j] sit x {
        tacet
    }
}",
        r"
functio stack_two(stack<signatus> st) → vacuum {
    itera ex st apud [i, j] sit x {
        tacet
    }
}",
    ] {
        assert_rejects_arity(source, "1", "2");
    }

    // Two coordinates on a generator cursor must also reject as arity (1 vs 2).
    let la_pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .expect("la locale pack");
    let cursor_two_src = r"
functio gen() fiunt → signatus {
    cede 1
}
functio stream_two() → vacuum {
    itera ex gen() apud [i, j] sit x {
        tacet
    }
}";
    let lexed = radix_lexer::lex_with_locale_pack(cursor_two_src, &la_pack);
    let parsed = radix_parser::parse(lexed);
    let mut interner = parsed.interner;
    let mut config = crate::PassConfig::for_checking();
    config.locale_pack = Some(la_pack);
    let cursor_two_result =
        crate::analyze(parsed.program.as_ref().unwrap(), &config, &mut interner);
    let err = cursor_two_result
        .diagnostics
        .iter()
        .find(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ForLoopApudArityMismatch))
        .unwrap_or_else(|| {
            panic!(
                "missing ForLoopApudArityMismatch in {:?}",
                cursor_two_result.diagnostics
            )
        });
    assert_code_and_arg(err, "SEM010", "expected", "1");
    assert_code_and_arg(err, "SEM010", "actual", "2");
}

#[test]
fn indexed_on_sparse_rejects_fail_closed() {
    assert_rejects_indexed(
        r"
functio sparse(sparsa<f32, [2, 3]> s) → vacuum {
    itera ex s apud [i, j] sit cell {
        tacet
    }
}",
    );
}

#[test]
fn comma_head_with_de_clause_and_apud_is_admitted() {
    // The parser rejects `de` in comma heads, so flip one clause of a lowered
    // comma head to `HirForMode::Ref` to verify typecheck admits its coordinates
    // identically to `HirForMode::From` (both as outer and inner clause).
    let cases = [
        (
            r"
functio outer_de(lista<signatus> xs) → vacuum {
    varia signatus total ← 0
    itera ex xs, ab 0‥3 apud [i, j] sit x, k {
        total ← total + i + j + x + k
    }
}",
            true,
        ),
        (
            r"
functio inner_de(lista<signatus> xs) → vacuum {
    varia signatus total ← 0
    itera ab 0‥3, ex xs apud [i, j] sit k, x {
        total ← total + i + j + k + x
    }
}",
            false,
        ),
    ];
    for (source, flip_outer) in cases {
        let lexed = radix_lexer::lex(source);
        assert!(lexed.errors.is_empty(), "{:?}", lexed.errors);
        let parsed = radix_parser::parse(lexed);
        assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
        let program = parsed.program.expect("program");
        let mut interner = parsed.interner;
        let mut resolver = crate::Resolver::new();
        let mut types = crate::TypeTable::new();
        let _ = crate::passes::collect::collect(&program, &mut resolver, &mut types);
        let _ = crate::passes::resolve::resolve(&program, &mut resolver, &interner, &mut types);
        let (mut lowered, lower_errors) = crate::lower::lower(crate::lower::LowerRequest {
            program: &program,
            resolver: &mut resolver,
            types: &mut types,
            interner: &mut interner,
            cli_program: None,
            locale_pack: None,
            annotation_contracts: None,
        });
        assert!(lower_errors.is_empty(), "{lower_errors:?}");
        let body = lowered
            .hir
            .items
            .iter_mut()
            .find_map(|item| match &mut item.kind {
                radix_hir::HirItemKind::Function(func) => func.body.as_mut(),
                _ => None,
            })
            .expect("function body");
        let radix_hir::HirStatementKind::Expr(outer_expr) = &mut body.statements[1].kind else {
            panic!("expected outer loop expr");
        };
        let radix_hir::HirExpressionKind::For {
            mode: outer_mode,
            body: outer_body,
            ..
        } = &mut outer_expr.kind
        else {
            panic!("expected outer Itera");
        };
        if flip_outer {
            *outer_mode = radix_hir::HirForMode::Ref;
        } else {
            let radix_hir::HirStatementKind::Expr(inner_expr) =
                &mut outer_body.statements.last_mut().expect("inner stmt").kind
            else {
                panic!("expected inner loop expr");
            };
            let radix_hir::HirExpressionKind::For {
                mode: inner_mode, ..
            } = &mut inner_expr.kind
            else {
                panic!("expected inner Itera");
            };
            *inner_mode = radix_hir::HirForMode::Ref;
        }
        let config = crate::PassConfig::for_checking();
        let mut shape_obligations = crate::ShapeObligationTable::default();
        let mut tensor_edge_policies = crate::TensorEdgePolicyTable::default();
        let mut dead_call_defaults = Vec::new();
        let mut callable_coercions = Vec::new();
        let result = crate::passes::typecheck::typecheck_with_config(
            &mut lowered.hir,
            &resolver,
            &mut types,
            Some(&interner),
            &config,
            None,
            Some(&mut lowered.presentation),
            Some(&lowered.comma_head_coords),
            Some(&lowered.member_name_spans),
            None,
            &mut shape_obligations,
            &mut tensor_edge_policies,
            &mut dead_call_defaults,
            &mut callable_coercions,
            &mut Default::default(),
        );
        assert!(
            result.is_ok(),
            "expected de comma head with apud to be admitted, got: {:?}",
            result.err()
        );
    }
}

#[test]
fn comma_head_inner_source_sees_outer_coordinates() {
    for source in [
        // Inner range source references outer `ex` coordinate `i`
        r"
functio ex_then_dependent_range(lista<signatus> rows) → signatus {
    varia signatus total ← 0
    itera ex rows, ab 0‥i apud [i, j] sit row, col {
        total ← total + row + col + i + j
    }
    redde total
}",
        // Inner range source references outer `ab` coordinate `i`
        r"
functio range_then_dependent_range() → signatus {
    varia signatus total ← 0
    itera ab 0‥4, ab 0‥i apud [i, j] sit a, b {
        total ← total + a + b + i + j
    }
    redde total
}",
        // Inner range source references outer rank-2 `ex` coordinates `r` and `c`
        r"
functio rank2_ex_then_dependent_range(tensor<i32, [2, 3]> grid) → i32 {
    varia i32 total ← 0
    itera ex grid, ab 0‥(r + c) apud [r, c, j] sit cell, k {
        total ← total + cell + k + r + c + j
    }
    redde total
}",
    ] {
        let result = test_support::analyze_source_la(source);
        assert!(
            result.is_ok(),
            "expected inner clause source to resolve outer coordinate, got: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn comma_head_inner_source_restores_shadowed_outer_binding() {
    // Both 2-coord (`apud_flat.len() == clauses.len()`) and 3-coord
    // (`apud_flat.len() != clauses.len()`) forms must resolve `j` in clause 1's
    // source to the outer local `j`, never silently capturing clause 1's own
    // coordinate `j`.
    for source in [
        r"
functio outer_j_two_coords(lista<signatus> rows) → signatus {
    sit signatus j ← 3
    varia signatus total ← 0
    itera ex rows, ab 0‥j apud [i, j] sit row, col {
        total ← total + row + col + i + j
    }
    redde total
}",
        r"
functio outer_j_three_coords(tensor<i32, [2, 3]> grid) → i32 {
    sit i32 j ← 3
    varia i32 total ← 0
    itera ex grid, ab 0‥j apud [r, c, j] sit cell, k {
        total ← total + cell + k + r + c + j
    }
    redde total
}",
    ] {
        let result = test_support::analyze_source_la(source);
        assert!(
            result.is_ok(),
            "expected shadowed outer binding to stay visible in inner source, got: {:?}",
            result.diagnostics
        );
        let hir = result.result.hir.as_ref().expect("hir");
        let body = hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                radix_hir::HirItemKind::Function(func) => func.body.as_ref(),
                _ => None,
            })
            .expect("function body");
        let radix_hir::HirStatementKind::Local(outer_local) = &body.statements[0].kind else {
            panic!("expected outer local j");
        };
        let radix_hir::HirStatementKind::Expr(outer_loop) = &body.statements[2].kind else {
            panic!("expected outer loop");
        };
        let radix_hir::HirExpressionKind::For {
            body: outer_body, ..
        } = &outer_loop.kind
        else {
            panic!("expected outer Itera");
        };
        let radix_hir::HirStatementKind::Expr(inner_loop) =
            &outer_body.statements.last().expect("inner loop").kind
        else {
            panic!("expected inner loop expr");
        };
        let radix_hir::HirExpressionKind::For {
            iter: inner_iter,
            body: inner_body,
            ..
        } = &inner_loop.kind
        else {
            panic!("expected inner Itera");
        };
        let radix_hir::HirExpressionKind::Range { end, .. } = &inner_iter.kind else {
            panic!("expected inner range intervallum");
        };
        let radix_hir::HirExpressionKind::Path(end_def) = end.kind else {
            panic!("expected Path for inner range end, got {:?}", end.kind);
        };
        assert_eq!(
            end_def, outer_local.def_id,
            "inner clause source must reference outer `j`, not its own coordinate"
        );
        let radix_hir::HirStatementKind::Local(coord_local) = &inner_body.statements[0].kind else {
            panic!("expected materialized range coordinate local `j`");
        };
        assert_ne!(
            end_def, coord_local.def_id,
            "inner clause source must not capture clause 1's coordinate `j`"
        );
    }
}

#[test]
fn comma_head_inner_source_rejects_forward_coordinate_reference() {
    for source in [
        // 2-coord case (parser groups `[[i], [j]]`): resolve rejects bare `j`
        r"
functio forward_ref_two_coords(lista<signatus> rows) → vacuum {
    itera ex rows, ab 0‥j apud [i, j] sit row, col {
        nota row, col, i, j
    }
}",
        // 3-coord case (parser groups `[[r, c, j], []]`): typecheck rejects unclaimed `j`
        r"
functio forward_ref_three_coords(tensor<i32, [2, 3]> grid) → vacuum {
    itera ex grid, ab 0‥j apud [r, c, j] sit cell, k {
        nota cell, k, r, c, j
    }
}",
    ] {
        let result = test_support::analyze_source_la(source);
        assert!(
            !result.is_ok(),
            "expected forward reference to clause 1 coordinate to fail, got: {:?}",
            result.diagnostics
        );
        let err = find_error(&result, DiagnosticId::UnknownIdentifier)
            .unwrap_or_else(|| panic!("missing UnknownIdentifier in {:?}", result.diagnostics));
        assert_eq!(crate::semantic_spec(err.kind).code, "SEM001");
    }
}

#[test]
fn kernel_apud_loop_interns_plain_coordinate_list_carriers() {
    // MIR lowering's shaped kernel walk addresses every coordinate as one
    // plain carrier (`i32`, or `numerus` when no typed body use exists) and
    // reads the lista row through `require_array` without interning, so the
    // kernel pass must leave those plain rows in the arena beside the
    // `trapping<i32, 0 ‥ E>` rows the per-dimension arms intern. The module
    // deliberately interns no `lista<i32>` of its own.
    let result = test_support::analyze_source_la(
        "@ nucleum
functio k(tensor<f32, [2, 8]> weights, varia tensor<f32, [2]> out) → vacuum {
    itera ex out apud [row] filum lane sit v {
        out[[row]] ← v + 1.0
    }
}
",
    );
    assert!(
        result.is_ok(),
        "kernel apud loop must typecheck, got: {:?}",
        result.diagnostics
    );
    let types = &result.result.types;
    let i32 = types
        .find_sized_numeric(radix_types::Primitive::Int, radix_types::NumericWidth::I32)
        .expect("kernel coordinate carrier i32 is interned");
    assert!(
        types.find_array(i32).is_some(),
        "the plain lista<i32> row must exist for MIR lowering's coordinate list"
    );
    let numerus = types
        .find_equal(&radix_types::Type::Primitive(radix_types::Primitive::Int))
        .expect("plain signatus is interned");
    assert!(
        types.find_array(numerus).is_some(),
        "the plain lista<signatus> row must exist for an untyped coordinate body use"
    );
}
