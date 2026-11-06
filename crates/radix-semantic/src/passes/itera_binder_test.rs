// Loop-pattern binders reuse binding-position HIR expansion.
// Nested heads parse into grouped AST; lowering retains only single-clause behavior.

use crate::test_support::{self, AnalyzedFixture};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirItemKind, HirIteraMode, HirStatementKind,
};

#[test]
fn rejects_de_var_reproduction_at_binding_site() {
    test_support::assert_rejects_with_issue(
        r"
functio bad(lista<numerus> ys) → vacuum {
    itera de ys varia y {
        y ← y + 5
    }
}
",
        "itera_de_requires_fixum",
    );
}

#[test]
fn accepts_de_const_bindings_for_array_index_and_map_key() {
    let _ = test_support::analyze_ok(
        r"
functio arrays(lista<numerus> ys) → vacuum {
    itera de ys sit index {
        nota index
    }
}

functio maps(tabula<textus, numerus> values) → vacuum {
    itera de values sit key {
        nota key
    }
}
",
    );
}

#[test]
fn accepts_ex_var_element_binding() {
    let _ = test_support::analyze_ok(
        r"
functio values(lista<numerus> ys) → vacuum {
    itera ex ys varia value {
        value ← value + 5
    }
}
",
    );
}

fn function_body(unit: &AnalyzedFixture) -> &HirBlock {
    unit.hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) => function.body.as_ref(),
            _ => None,
        })
        .expect("function body")
}

fn expression_shape(expr: &HirExpression, unit: &AnalyzedFixture) -> String {
    match &expr.kind {
        HirExpressionKind::Path(_) => "path".to_owned(),
        HirExpressionKind::Literal(literal) => format!("literal:{literal:?}"),
        HirExpressionKind::Index(object, index) => {
            format!(
                "index({}, {})",
                expression_shape(object, unit),
                expression_shape(index, unit)
            )
        }
        HirExpressionKind::Field(object, name) => {
            format!(
                "field({}, {})",
                expression_shape(object, unit),
                unit.interner.resolve(*name)
            )
        }
        HirExpressionKind::MethodCall(receiver, name, _, args, _) => {
            let args = args
                .iter()
                .map(|arg| expression_shape(&arg.expr, unit))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "call({}.{}, {args})",
                expression_shape(receiver, unit),
                unit.interner.resolve(*name)
            )
        }
        HirExpressionKind::Tuple(elements, _) => {
            let elements = elements
                .iter()
                .map(|element| expression_shape(element, unit))
                .collect::<Vec<_>>()
                .join(", ");
            format!("tuple({elements})")
        }
        other => format!("other:{other:?}"),
    }
}

fn local_shapes(block: &HirBlock, unit: &AnalyzedFixture) -> Vec<(bool, String)> {
    block
        .statements
        .iter()
        .filter_map(|statement| {
            let HirStatementKind::Local(local) = &statement.kind else {
                return None;
            };
            Some((
                local.mutable,
                local
                    .init
                    .as_ref()
                    .map_or_else(|| "none".to_owned(), |init| expression_shape(init, unit)),
            ))
        })
        .collect()
}

fn loop_body(unit: &AnalyzedFixture) -> &HirBlock {
    let statement = function_body(unit)
        .statements
        .iter()
        .find(|statement| matches!(&statement.kind, HirStatementKind::Expr(_)))
        .expect("loop statement");
    let HirStatementKind::Expr(expr) = &statement.kind else {
        unreachable!("loop statement is an expression statement");
    };
    let HirExpressionKind::Itera { body, .. } = &expr.kind else {
        panic!("expected itera HIR, got {:?}", expr.kind);
    };
    body
}

#[test]
fn array_loop_binder_matches_binding_position_reads() {
    let binding = test_support::analyze_ok(
        r"
functio bind(lista<numerus> pair) → vacuum {
    sit [a, b] ← pair
    tacet
}
",
    );
    let looping = test_support::analyze_ok(
        r"
functio loopum(lista<lista<numerus>> pairs) → vacuum {
    itera ex pairs sit [a, b] {
        tacet
    }
}
",
    );

    assert_eq!(
        local_shapes(function_body(&binding), &binding),
        local_shapes(loop_body(&looping), &looping),
        "array binder must lower to the same per-element index reads",
    );
}

#[test]
fn object_loop_binder_matches_binding_position_fields_and_aliases() {
    let binding = test_support::analyze_ok(
        r"
genus Point {
    varia numerus x = 0
    varia numerus y = 0
}

functio bind(Point point) → vacuum {
    sit {x ut left, y} ← point
    tacet
}
",
    );
    let looping = test_support::analyze_ok(
        r"
genus Point {
    varia numerus x = 0
    varia numerus y = 0
}

functio loopum(lista<Point> points) → vacuum {
    itera ex points sit {x ut left, y} {
        tacet
    }
}
",
    );

    assert_eq!(
        local_shapes(function_body(&binding), &binding),
        local_shapes(loop_body(&looping), &looping),
        "object binder must lower to the same per-element field reads",
    );
}

#[test]
fn labeled_tuple_loop_binder_binds_by_label() {
    let binding = test_support::analyze_ok(
        r"
functio bind(iuncta<gx: numerus, gw: numerus> pair) → vacuum {
    sit {gx} ← pair
    tacet
}
",
    );
    let looping = test_support::analyze_ok(
        r"
functio loopum() → vacuum {
    sit lista<iuncta<gx: numerus, gw: numerus>> xs ← [
        iuncta<numerus, numerus> [1, 2],
        iuncta<numerus, numerus> [3, 4]
    ]
    itera ex xs sit {gx} {
        tacet
    }
}
",
    );

    assert_eq!(
        local_shapes(function_body(&binding), &binding),
        local_shapes(loop_body(&looping), &looping),
        "by-label binder over a labeled-tuple list must lower to the same \
         per-element index reads as binding position",
    );
}

#[test]
fn loop_pattern_failure_uses_binding_position_issue() {
    test_support::assert_rejects_with_issue(
        r"
functio bad(iuncta<numerus> pair) → vacuum {
    sit [a, b] ← pair
    tacet
}
",
        "tuple_index_out_of_bounds",
    );
    test_support::assert_rejects_with_issue(
        r"
functio bad(lista<iuncta<numerus>> pairs) → vacuum {
    itera ex pairs sit [a, b] {
        tacet
    }
}
",
        "tuple_index_out_of_bounds",
    );
}

#[test]
fn mutable_loop_pattern_locals_inherit_binding_mutability() {
    let looping = test_support::analyze_ok(
        r"
functio loopum(lista<lista<numerus>> pairs) → vacuum {
    itera ex pairs varia [_, head, ceteri tail] {
        tacet
    }
}
",
    );

    assert_eq!(
        local_shapes(loop_body(&looping), &looping),
        vec![
            (true, "index(path, literal:Int(1))".to_owned()),
            // D14.1: the rest binds the tail after both authored positions.
            (true, "call(path.omissa, literal:Int(2))".to_owned()),
        ],
        "array holes and rest must retain binding-form mutability",
    );
}

// ---------------------------------------------------------------------------
// Nested clauses remain parseable and named-refused until lowering is added.
// ---------------------------------------------------------------------------

#[test]
fn nested_range_clauses_are_named_until_nested_lowering_is_added() {
    for source in [
        r#"
functio grid(numerus m, numerus n) → vacuum {
    itera ab 0‥m, ab 1‥n sit i, j {
        nota i
    }
}
"#,
        r#"
functio cube(numerus m, numerus n, numerus k) → vacuum {
    itera ab 0‥m, ab 1‥n, ab 2‥k sit i, j, p {
        nota i
    }
}
"#,
    ] {
        test_support::assert_rejects_with_issue(source, "itera_nested_clause_unsupported");
    }
}

#[test]
fn single_range_ab_stays_on_shared_itera_node() {
    let unit = test_support::analyze_ok(
        r"
functio line(numerus m) → vacuum {
    itera ab 0‥m sit i {
        nota i
    }
}
",
    );
    let body = function_body(&unit);
    let HirStatementKind::Expr(expr) = &body.statements[0].kind else {
        panic!("expected expression statement");
    };
    let HirExpressionKind::Itera { mode, iter, .. } = &expr.kind else {
        panic!(
            "N=1 ab must stay HirExpressionKind::Itera, got: {:?}",
            expr.kind
        );
    };
    assert_eq!(*mode, HirIteraMode::Ab);
    assert!(
        matches!(iter.kind, HirExpressionKind::Intervallum { .. }),
        "N=1 keeps its single range source"
    );
}

#[test]
fn range_clause_rejects_source_binder_count_mismatch() {
    test_support::assert_rejects_with_issue(
        r"
functio short(numerus m) → vacuum {
    itera ab 0‥m sit i et j {
        nota i
    }
}
",
        "itera_range_source_binder_arity_mismatch",
    );
    let diagnostics = test_support::analyze_and_get_diagnostics(
        r"
functio short(numerus m) → vacuum {
    itera ab 0‥m sit i et j {
        nota i
    }
}
",
    );
    let arity = diagnostics
        .iter()
        .find(|err| err.issue() == Some("itera_range_source_binder_arity_mismatch"))
        .expect("structured arity issue");
    assert!(
        arity
            .args
            .iter()
            .any(|arg| arg.name == "expected" && arg.value == "1")
            && arity
                .args
                .iter()
                .any(|arg| arg.name == "actual" && arg.value == "2"),
        "arity issue carries the counts: {:?}",
        arity.args
    );
}

#[test]
fn multiple_range_clauses_are_named_until_nested_lowering_is_added() {
    test_support::assert_rejects_with_issue(
        r"
functio shadow(numerus m, numerus k) → vacuum {
    itera ab 0‥m, ab 0‥k sit i, k {
        nota i
    }
}
",
        "itera_nested_clause_unsupported",
    );
}

#[test]
fn range_clause_refuses_sources_joined_with_et() {
    test_support::assert_rejects_with_issue(
        r"
functio mixed(numerus m, numerus n) → vacuum {
    itera ab 0‥m et n sit i et j {
        nota i
    }
}
",
        "itera_range_lockstep_sources_unsupported",
    );
}

#[test]
fn multiple_range_clauses_refuse_apud_with_the_nested_clause_issue() {
    test_support::assert_rejects_with_issue(
        r"
functio coord(numerus m, numerus n) → vacuum {
    itera ab 0‥m, ab 0‥n apud [c] sit i, j {
        nota i
    }
}
",
        "itera_nested_clause_unsupported",
    );
}

#[test]
fn single_clause_lockstep_retains_its_node_and_checks_arity() {
    test_support::assert_rejects_with_issue(
        r"
functio zip() → vacuum {
    itera ex [1, 2] et [3, 4] sit x {
        nota x
    }
}
",
        "itera_lockstep_source_binder_arity_mismatch",
    );
    let unit = test_support::analyze_ok(
        r"
functio zip() → vacuum {
    itera ex [1, 2] et [3, 4] sit x et y {
        nota x
    }
}
",
    );
    let body = function_body(&unit);
    let HirStatementKind::Expr(expr) = &body.statements[0].kind else {
        panic!("expected expression statement");
    };
    assert!(
        matches!(expr.kind, HirExpressionKind::IteraLockstep { .. }),
        "ex series keeps IteraLockstep, got: {:?}",
        expr.kind
    );
}

#[test]
fn accepts_filum_lane_binder_on_single_source_itera() {
    // BUG-4D4D0AE9 (K2): the lane binder lowers as declared metadata on the
    // single-source `Itera` node; the runner keeps plain-loop semantics.
    let _ = test_support::analyze_ok(
        r"
functio walk(lista<numerus> ys) → vacuum {
    itera ex ys apud [i] filum f sit y {
        nota i, y
    }
}
",
    );
}

#[test]
fn declines_filum_clause_on_lockstep_series() {
    test_support::assert_rejects_with_issue(
        r"
functio zip_walk(lista<numerus> ks, lista<numerus> vs) → vacuum {
    itera ex ks et vs apud [i] filum f sit k et v {
        nota k, v
    }
}
",
        "itera_filum_requires_single_source",
    );
}

#[test]
fn declines_filum_clause_on_range_clauses() {
    test_support::assert_rejects_with_issue(
        r"
functio grid_walk(numerus m, numerus n) → vacuum {
    itera ab 0‥m, ab 0‥n filum f sit r, c {
        nota r, c
    }
}
",
        "itera_nested_clause_unsupported",
    );
}
