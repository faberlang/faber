use super::*;
use crate::expr::ExprEmitPolicy;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirId, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::NumericWidth;

fn emit(lhs_type: Type, rhs_type: Type) -> String {
    let mut types = TypeTable::new();
    let lhs_ty = types.intern(lhs_type);
    let rhs_ty = types.intern(rhs_type);
    let lit = |id, ty| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(7)),
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    let lhs = lit(1, lhs_ty);
    let rhs = lit(2, rhs_ty);
    assert!(numeric_value_comparison_operands(&lhs, &rhs, &types));
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    generate_numeric_value_equality_with_emitter(
        &mut emitter,
        HirBinOp::StrictEq,
        &lhs,
        &rhs,
        false,
    )
    .unwrap();
    writer.finish()
}

#[test]
fn mixed_policy_equality_joins_widths_and_signedness() {
    let unsigned = emit(
        Type::SaturatingWord(NumericWidth::U8),
        Type::ModularWord(NumericWidth::U16),
    );
    assert!(unsigned.contains("u16"), "{unsigned}");
    let mixed = emit(
        Type::SaturatingWord(NumericWidth::I64),
        Type::ModularWord(NumericWidth::U64),
    );
    assert_eq!(mixed.matches("i128").count(), 2, "{mixed}");
}

#[test]
fn same_policy_equality_keeps_its_native_carrier() {
    let code = emit(
        Type::SaturatingWord(NumericWidth::U8),
        Type::SaturatingWord(NumericWidth::U8),
    );
    assert!(!code.contains("i128"), "{code}");
    assert!(code.contains("=="), "{code}");
}

#[test]
fn fuzzy_float_literals_use_the_join_width_for_abs() {
    for (width, spelling) in [(NumericWidth::F32, "f32"), (NumericWidth::F64, "f64")] {
        let mut types = TypeTable::new();
        let ty = types.intern(Type::SizedNumeric(Primitive::Float, width));
        let literal = |id, value| HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Literal(HirLiteral::Float(value)),
            ty: Some(ty),
            span: Span::new(0, 0),
        };
        let hir = HirModule {
            items: Vec::new(),
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        let interner = Interner::new();
        let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        );
        generate_fuzzy_numeric_equality_with_emitter(
            &mut emitter,
            HirBinOp::FuzzyEq,
            &literal(1, 2.0),
            &literal(2, 1.0),
            false,
        )
        .unwrap();
        let code = writer.finish();
        assert_eq!(
            code.matches(&format!("{spelling}::abs(")).count(),
            3,
            "{code}"
        );
    }
}

fn emit_text(op: HirBinOp, bounded: bool, same: bool) -> String {
    let mut types = TypeTable::new();
    let capacity = types.intern_index(radix_types::IndexExpr::Literal(8));
    let lhs_ty = types.intern(if bounded {
        Type::BoundedString { capacity }
    } else {
        Type::Primitive(Primitive::String)
    });
    let rhs_ty = if same {
        lhs_ty
    } else {
        types.intern(if bounded {
            Type::BoundedAscii { capacity }
        } else {
            Type::Primitive(Primitive::Ascii)
        })
    };
    let mut interner = Interner::new();
    let text = interner.intern("hi");
    let lhs = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::String(text)),
        ty: Some(lhs_ty),
        span: Span::new(0, 0),
    };
    let rhs = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(if same {
            HirLiteral::String(text)
        } else {
            HirLiteral::Ascii(text)
        }),
        ty: Some(rhs_ty),
        span: Span::new(0, 0),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    generate_binary_expr_with_emitter(&mut emitter, op, &lhs, &rhs, None, false, None).unwrap();
    writer.finish()
}

#[test]
fn text_value_equality_dispatch_widens_both_carriers() {
    for (op, symbol) in [
        (HirBinOp::Eq, "=="),
        (HirBinOp::StrictEq, "=="),
        (HirBinOp::NotEq, "!="),
        (HirBinOp::StrictNotEq, "!="),
        (HirBinOp::ApproxEq, "=="),
        (HirBinOp::ApproxNotEq, "!="),
        (HirBinOp::Lt, "<"),
    ] {
        for bounded in [false, true] {
            let code = emit_text(op, bounded, false);
            assert_eq!(code.matches("AsRef::<str>::as_ref").count(), 2, "{code}");
            assert_eq!(
                code.matches(".to_string()").count(),
                if bounded { 2 } else { 1 },
                "{code}"
            );
            assert!(code.contains(symbol), "{code}");
            let same = emit_text(op, bounded, true);
            assert_eq!(same.matches("AsRef::<str>::as_ref").count(), 2, "{same}");
            assert!(same.contains(symbol), "{same}");
        }
    }
}

#[test]
fn text_guard_peels_access_but_rejects_optional() {
    let mut types = TypeTable::new();
    let text = types.intern(Type::Primitive(Primitive::Ascii));
    let marked = types.access_marker(radix_types::AccessMarker::Ref, text);
    let optional = types.intern(Type::Option(text));
    let expr = |ty| HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    assert!(is_cord_text_expr(&expr(marked), &types));
    assert!(!is_cord_text_expr(&expr(optional), &types));
}

#[test]
fn negation_wraps_text_comparisons() {
    let mut types = TypeTable::new();
    let capacity = types.intern_index(radix_types::IndexExpr::Literal(1));
    let bounded = types.intern(Type::BoundedString { capacity });
    let text_ty = types.intern(Type::Primitive(Primitive::String));
    let bool_ty = types.intern(Type::Primitive(Primitive::Bool));
    let mut interner = Interner::new();
    let symbol = interner.intern("1");
    let literal = |id, ty| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::String(symbol)),
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    for op in [
        HirBinOp::Eq,
        HirBinOp::StrictEq,
        HirBinOp::ApproxEq,
        HirBinOp::Lt,
    ] {
        let comparison = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Binary(
                op,
                Box::new(literal(1, text_ty)),
                Box::new(literal(2, bounded)),
            ),
            ty: Some(bool_ty),
            span: Span::new(0, 0),
        };
        assert!(matches!(
            expr_emission_shape(&comparison, &types, &codegen),
            ExprEmissionShape::Operator(RANK_COMPARISON)
        ));
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        );
        generate_unary_expr_with_emitter(
            &mut emitter,
            HirUnOp::Not,
            &comparison,
            Some(bool_ty),
            false,
        )
        .unwrap();
        let code = writer.finish();
        assert!(code.starts_with("!("), "{code}");
        assert!(code.ends_with(')'), "{code}");
    }
}

#[test]
fn value_boxing_widens_bounded_text_after_validation() {
    let mut types = TypeTable::new();
    let capacity = types.intern_index(radix_types::IndexExpr::Literal(1));
    let bounded = types.intern(Type::BoundedString { capacity });
    let unbounded = types.intern(Type::Primitive(Primitive::String));
    let alias = types.intern(Type::Alias(radix_hir::DefId(42), bounded));
    let reference = types.reference(radix_types::SemanticMutability::Immutable, alias);
    let alias_reference = types.intern(Type::Alias(radix_hir::DefId(43), reference));
    let mut interner = Interner::new();
    let text = interner.intern("-");
    let literal = |ty| HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::String(text)),
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    assert!(super::super::value_conversion::is_bounded_text_for_value(
        &emitter,
        &literal(alias_reference),
    ));
    assert!(
        !super::super::value_conversion::write_bounded_text_for_value(
            &mut emitter,
            &literal(unbounded),
        )
        .unwrap()
    );
    assert!(
        super::super::value_conversion::write_bounded_text_for_value(
            &mut emitter,
            &literal(bounded),
        )
        .unwrap()
    );
    let code = writer.finish();
    assert!(code.contains("faber::TextusN::<1>::new("), "{code}");
    assert!(code.ends_with(".to_string()"), "{code}");
}

#[test]
fn long_text_concatenations_are_emitted_without_nested_format_macros() {
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let mut interner = Interner::new();
    let symbol = interner.intern("x");
    let literal = |id| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::String(symbol)),
        ty: Some(text),
        span: Span::new(0, 0),
    };
    let mut expr = literal(0);
    for id in 1..=40 {
        expr = HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Binary(HirBinOp::Add, Box::new(expr), Box::new(literal(id))),
            ty: Some(text),
            span: Span::new(0, 0),
        };
    }
    let HirExpressionKind::Binary(_, lhs, rhs) = &expr.kind else {
        panic!("expected concatenation");
    };
    assert!(text_concat_is_long(lhs, rhs, &types));
    assert!(!text_concat_is_long(&literal(1), &literal(2), &types));
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    assert!(matches!(
        binary_emission_shape(HirBinOp::Add, lhs, rhs, Some(text), &codegen, &types),
        ExprEmissionShape::Block
    ));
    assert!(matches!(
        binary_emission_shape(
            HirBinOp::Add,
            &literal(1),
            &literal(2),
            Some(text),
            &codegen,
            &types,
        ),
        ExprEmissionShape::Value
    ));
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(false, false, false),
    );
    generate_binary_expr_with_emitter(
        &mut emitter,
        HirBinOp::Add,
        lhs,
        rhs,
        Some(text),
        false,
        None,
    )
    .unwrap();
    let code = writer.finish();
    assert_eq!(code.matches(".push_str(&format!").count(), 41, "{code}");
    assert!(!code.contains("format!(\"{}{}\""), "{code}");
}

#[test]
fn negation_wraps_instant_and_dynamic_nil_comparisons() {
    let mut types = TypeTable::new();
    let instant = types.primitive(Primitive::Instant);
    let dynamic = types.primitive(Primitive::Value);
    let nil = types.primitive(Primitive::None);
    let bool_ty = types.primitive(Primitive::Bool);
    let option = types.intern(Type::Option(instant));
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let expr = |id, ty, kind| HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    let path = |id, ty| expr(id, ty, HirExpressionKind::Path(radix_hir::DefId(id)));
    for (op, lhs, rhs, infix) in [
        (HirBinOp::NotEq, instant, instant, true),
        (HirBinOp::StrictNotEq, instant, instant, true),
        (HirBinOp::IsNot, instant, instant, true),
        (HirBinOp::ApproxNotEq, instant, instant, true),
        (HirBinOp::Eq, dynamic, nil, true),
        (HirBinOp::NotEq, nil, dynamic, true),
        (HirBinOp::Eq, instant, instant, false),
        (HirBinOp::Eq, option, nil, false),
    ] {
        let operand = |id, ty| {
            if ty == nil {
                expr(id, ty, HirExpressionKind::Literal(HirLiteral::Nil))
            } else {
                path(id, ty)
            }
        };
        let comparison = expr(
            3,
            bool_ty,
            HirExpressionKind::Binary(op, Box::new(operand(1, lhs)), Box::new(operand(2, rhs))),
        );
        let shape = expr_emission_shape(&comparison, &types, &codegen);
        assert_eq!(
            matches!(shape, ExprEmissionShape::Operator(RANK_COMPARISON)),
            infix
        );
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        );
        generate_unary_expr_with_emitter(
            &mut emitter,
            HirUnOp::Not,
            &comparison,
            Some(bool_ty),
            false,
        )
        .unwrap();
        let code = writer.finish();
        assert_eq!(code.starts_with("!("), infix, "{op:?}: {code}");
        if infix {
            assert!(code.ends_with(')'), "{code}");
        }
    }
}
