//! Focused tests for arm-attached `cape` emission on Rust `si` chains,
//! loop-attached `cape` on `dum`/`itera`, `elige` cape, and the
//! Cartesian range-product emission (NR-4).

use super::*;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLiteral, HirModule, HirRangeKind, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, TypeTable};

fn hir_with_expression(function_name: radix_lexer::Symbol, expr: HirExpression) -> HirModule {
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1000),
            def_id: DefId(1001),
            kind: HirItemKind::Function(Box::new(HirFunction {
                cli_args: None,
                name: function_name,
                type_params: Vec::new(),
                params: Vec::new(),
                ret_ty: None,
                err_ty: None,
                body: Some(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(1002),
                        kind: HirStatementKind::Expr(expr),
                        span: Span::new(0, 0),
                    }],
                    None,
                    Span::new(0, 0),
                )),
                posture: CallablePosture::SyncFinite,
                is_async: false,
                is_generator: false,
                is_kernel: false,
                is_arena: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
            })),
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn integer_literal(id: u32, value: u64, number: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(number),
        span: Span::new(0, 0),
    }
}

fn range(
    id: u32,
    start: u64,
    end: u64,
    step: Option<u64>,
    kind: HirRangeKind,
    number: radix_types::TypeId,
) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Range {
            start: Box::new(integer_literal(id + 1, start, number)),
            end: Box::new(integer_literal(id + 2, end, number)),
            step: step.map(|value| Box::new(integer_literal(id + 3, value, number))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind,
            descending: false,
            implied_start: false,
        },
        ty: None,
        span: Span::new(0, 0),
    }
}

fn binder_path(id: u32, def_id: u32, number: radix_types::TypeId) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(id + 1),
            kind: HirExpressionKind::Path(DefId(def_id)),
            ty: Some(number),
            span: Span::new(0, 0),
        }),
        span: Span::new(0, 0),
    }
}

fn range_product(
    ranges: Vec<HirExpression>,
    bindings: Vec<(DefId, radix_lexer::Symbol)>,
    body_stmts: Vec<HirStatement>,
    unit: radix_types::TypeId,
) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::ForRange {
            ranges,
            bindings,
            body: HirBlock::simple(body_stmts, None, Span::new(0, 0)),
            mutable: false,
        },
        ty: Some(unit),
        span: Span::new(0, 0),
    }
}

#[test]
fn range_product_declines_non_range_member_fail_closed() {
    let mut interner = Interner::new();
    let i_name = interner.intern("i");
    let j_name = interner.intern("j");
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let unit = types.primitive(Primitive::Void);

    let mixed = range_product(
        vec![
            range(10, 0, 2, None, HirRangeKind::Exclusive, number),
            HirExpression {
                id: HirId(20),
                kind: HirExpressionKind::Path(DefId(90)),
                ty: Some(number),
                span: Span::new(0, 0),
            },
        ],
        vec![(DefId(60), i_name), (DefId(61), j_name)],
        vec![binder_path(30, 61, number)],
        unit,
    );

    let hir = hir_with_expression(interner.intern("test"), mixed.clone());
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut writer = CodeWriter::new();
    let err = generate_expr(&codegen, &mixed, &types, &mut writer, false, false, false)
        .expect_err("mixed product members must fail closed");
    // Issue identity only: the mixed-member decline carries its structured
    // issue arg; non-renderer tests never assert the prose message (hygiene:
    // `non_renderer_tests_do_not_assert_diagnostic_text`).
    assert!(
        err.args.iter().any(|arg| {
            arg.name == "issue" && arg.value == "rust_range_product_member_not_intervallum"
        }),
        "decline names the range-product law: {err:?}"
    );
}

// ── SCR-09M-a: non-iterator carrier receiver forms ─────────────────────────
