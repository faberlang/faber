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

#[test]
fn wide_128_comparisons_never_truncate_to_64_bits() {
    let mut types = TypeTable::new();
    let i128_ty = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128));
    let u128_ty = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(128));
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let i96_ty = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(96));
    let u96_ty = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(96));
    let mod_u64 = types.intern(Type::ModularWord(NumericWidth::U64));
    let mod_u128 = types.intern(Type::ModularWord(NumericWidth::UnsignedBits(128)));
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);

    let mk_expr = |id, ty, kind| HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    let var = |id, ty| mk_expr(id, ty, HirExpressionKind::Path(radix_hir::DefId(id)));
    let lit = |id, ty, v| mk_expr(id, ty, HirExpressionKind::Literal(HirLiteral::Int(v)));

    let emit_cmp = |op, lhs: &HirExpression, rhs: &HirExpression| {
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        );
        match op {
            HirBinOp::Lt | HirBinOp::LtEq | HirBinOp::Gt | HirBinOp::GtEq => {
                generate_ordering_comparison_with_emitter(&mut emitter, op, lhs, rhs, false)
            }
            _ => generate_numeric_value_equality_with_emitter(&mut emitter, op, lhs, rhs, false),
        }
        .unwrap();
        writer.finish()
    };

    // Regression for #3802: `p_a < 0`, `l_abs_b != 0`, and `p_a == 0` on `i128`
    // must compare at i128 width (never truncating via `as i64`, which turns
    // `1_i128 << 64` and `-(1_i128 << 64)` into 0).
    for (op, sym) in [
        (HirBinOp::Lt, "<"),
        (HirBinOp::LtEq, "<="),
        (HirBinOp::Gt, ">"),
        (HirBinOp::GtEq, ">="),
        (HirBinOp::Eq, "=="),
        (HirBinOp::NotEq, "!="),
        (HirBinOp::StrictEq, "=="),
        (HirBinOp::StrictNotEq, "!="),
    ] {
        let code = emit_cmp(op, &var(1, i128_ty), &lit(2, i64_ty, 0));
        assert!(
            !code.contains("as i64") && !code.contains("as u64"),
            "{op:?} truncated i128: {code}"
        );
        assert!(
            code.contains(&format!(" {sym} (0_i128)")),
            "{op:?} expected i128 literal comparison, got: {code}"
        );

        let same_i128 = emit_cmp(op, &var(1, i128_ty), &var(2, i128_ty));
        assert!(
            !same_i128.contains("as i64") && !same_i128.contains("as u64"),
            "{op:?} truncated i128 vs i128: {same_i128}"
        );
        assert!(
            same_i128.contains(&format!(" {sym} ")),
            "{op:?} expected direct i128 comparison, got: {same_i128}"
        );

        let widened_rhs = emit_cmp(op, &var(1, i128_ty), &var(2, i64_ty));
        assert!(
            !widened_rhs.contains("as i64") && widened_rhs.contains("as i128)"),
            "{op:?} expected rhs widened to i128, got: {widened_rhs}"
        );

        let widened_lhs = emit_cmp(op, &var(1, i64_ty), &var(2, i128_ty));
        assert!(
            !widened_lhs.contains("as i64") && widened_lhs.contains("as i128)"),
            "{op:?} expected lhs widened to i128, got: {widened_lhs}"
        );

        let u128_zero = emit_cmp(op, &var(1, u128_ty), &lit(2, u64_ty, 0));
        assert!(
            !u128_zero.contains("as i64") && !u128_zero.contains("as u64"),
            "{op:?} truncated u128: {u128_zero}"
        );
        assert!(
            u128_zero.contains(&format!(" {sym} (0_u128)")),
            "{op:?} expected u128 literal comparison, got: {u128_zero}"
        );

        let u128_u64 = emit_cmp(op, &var(1, u128_ty), &var(2, u64_ty));
        assert!(
            !u128_u64.contains("as i64")
                && !u128_u64.contains("as u64")
                && u128_u64.contains("as u128)"),
            "{op:?} expected u64 widened to u128, got: {u128_u64}"
        );
    }

    // Sub-128 wide integer widths (`i96`, `u96`) must also join at 128 bits.
    let i96_zero = emit_cmp(HirBinOp::Lt, &var(1, i96_ty), &lit(2, i64_ty, 0));
    assert!(
        !i96_zero.contains("as i64") && i96_zero.contains("(0_i128)"),
        "i96 < 0 truncated: {i96_zero}"
    );
    let u96_zero = emit_cmp(HirBinOp::Gt, &var(1, u96_ty), &lit(2, u64_ty, 0));
    assert!(
        !u96_zero.contains("as i64")
            && !u96_zero.contains("as u64")
            && u96_zero.contains("(0_u128)"),
        "u96 > 0 truncated: {u96_zero}"
    );

    // Ordering between modular words of width `u64` and `u128` must widen to `u128`.
    let mod_ord = emit_cmp(HirBinOp::Lt, &var(1, mod_u64), &var(2, mod_u128));
    assert!(
        !mod_ord.contains("as u64") && !mod_ord.contains("as i64") && mod_ord.contains("as u128)"),
        "modulus<u64> < modulus<u128> truncated: {mod_ord}"
    );

    // Mixed `u128` vs signed must guard sign instead of casting `u128` to `i128`,
    // and bind operands in source order so side effects stay left-to-right.
    let mut call_interner = Interner::new();
    let span = Span::new(0, 0);
    let mut mk_fn_item = |def_id, name, ret| {
        let fn_name = call_interner.intern(name);
        radix_hir::HirItem {
            annotations: Vec::new(),
            id: HirId(def_id),
            def_id: radix_hir::DefId(def_id),
            kind: radix_hir::HirItemKind::Function(Box::new(radix_hir::HirFunction {
                cli_args: None,
                name: fn_name,
                type_params: Vec::new(),
                params: Vec::new(),
                ret_ty: Some(ret),
                err_ty: None,
                body: None,
                posture: radix_syntax::CallablePosture::SyncFinite,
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
            span,
        }
    };
    let fn_ty = |types: &mut TypeTable, ret| {
        types.intern(Type::Func(radix_types::FuncSig {
            type_params: Vec::new(),
            params: Vec::new(),
            ret,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }))
    };
    let u_fn_ty = fn_ty(&mut types, u128_ty);
    let s64_fn_ty = fn_ty(&mut types, i64_ty);
    let s128_fn_ty = fn_ty(&mut types, i128_ty);
    let call_hir = HirModule {
        items: vec![
            mk_fn_item(10, "u_call", u128_ty),
            mk_fn_item(11, "s64_call", i64_ty),
            mk_fn_item(12, "s128_call", i128_ty),
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let call_codegen = RustCodegen::new_with_types(&call_hir, &call_interner, &types);
    let emit_call_cmp = |op, lhs: &HirExpression, rhs: &HirExpression| {
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &call_codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        );
        match op {
            HirBinOp::Lt | HirBinOp::LtEq | HirBinOp::Gt | HirBinOp::GtEq => {
                generate_ordering_comparison_with_emitter(&mut emitter, op, lhs, rhs, false)
            }
            _ => generate_numeric_value_equality_with_emitter(&mut emitter, op, lhs, rhs, false),
        }
        .unwrap();
        writer.finish()
    };
    let call_expr = |id, def_id, fty, ret| {
        mk_expr(
            id,
            ret,
            HirExpressionKind::Call(
                Box::new(mk_expr(
                    id + 100,
                    fty,
                    HirExpressionKind::Path(radix_hir::DefId(def_id)),
                )),
                Vec::new(),
                Vec::new(),
                None,
            ),
        )
    };
    let u_call = call_expr(1, 10, u_fn_ty, u128_ty);
    let s64_call = call_expr(2, 11, s64_fn_ty, i64_ty);
    let s128_call = call_expr(3, 12, s128_fn_ty, i128_ty);

    let mut harness_checks = String::new();
    for (op, u_expected, s_expected, expected_cmp) in [
        (
            HirBinOp::Eq,
            "__s >= 0 && __u == (__s as u128)",
            "__s >= 0 && __u == (__s as u128)",
            "eq",
        ),
        (
            HirBinOp::StrictEq,
            "__s >= 0 && __u == (__s as u128)",
            "__s >= 0 && __u == (__s as u128)",
            "eq",
        ),
        (
            HirBinOp::ApproxEq,
            "__s >= 0 && __u == (__s as u128)",
            "__s >= 0 && __u == (__s as u128)",
            "eq",
        ),
        (
            HirBinOp::NotEq,
            "__s < 0 || __u != (__s as u128)",
            "__s < 0 || __u != (__s as u128)",
            "ne",
        ),
        (
            HirBinOp::StrictNotEq,
            "__s < 0 || __u != (__s as u128)",
            "__s < 0 || __u != (__s as u128)",
            "ne",
        ),
        (
            HirBinOp::ApproxNotEq,
            "__s < 0 || __u != (__s as u128)",
            "__s < 0 || __u != (__s as u128)",
            "ne",
        ),
        (
            HirBinOp::Lt,
            "__s >= 0 && __u < (__s as u128)",
            "__s < 0 || __u > (__s as u128)",
            "lt",
        ),
        (
            HirBinOp::LtEq,
            "__s >= 0 && __u <= (__s as u128)",
            "__s < 0 || __u >= (__s as u128)",
            "le",
        ),
        (
            HirBinOp::Gt,
            "__s < 0 || __u > (__s as u128)",
            "__s >= 0 && __u < (__s as u128)",
            "gt",
        ),
        (
            HirBinOp::GtEq,
            "__s < 0 || __u >= (__s as u128)",
            "__s >= 0 && __u <= (__s as u128)",
            "ge",
        ),
    ] {
        let u_lhs = emit_call_cmp(op, &u_call, &s64_call);
        assert!(
            u_lhs.starts_with("{ let __u: u128 = u_call(); let __s: i128 = (s64_call() as i128); ")
                && u_lhs.contains(u_expected)
                && u_lhs.matches("u_call()").count() == 1
                && u_lhs.matches("s64_call()").count() == 1
                && !u_lhs.contains("as i64"),
            "{op:?} mixed u128/i64: {u_lhs}"
        );
        let s_lhs = emit_call_cmp(op, &s128_call, &u_call);
        assert!(
            s_lhs
                .starts_with("{ let __s: i128 = (s128_call() as i128); let __u: u128 = u_call(); ")
                && s_lhs.contains(s_expected)
                && s_lhs.matches("s128_call()").count() == 1
                && s_lhs.matches("u_call()").count() == 1,
            "{op:?} mixed i128/u128: {s_lhs}"
        );
        let s64_lhs = emit_call_cmp(op, &s64_call, &u_call);
        assert!(
            s64_lhs
                .starts_with("{ let __s: i128 = (s64_call() as i128); let __u: u128 = u_call(); ")
                && s64_lhs.contains(s_expected)
                && s64_lhs.matches("s64_call()").count() == 1
                && s64_lhs.matches("u_call()").count() == 1
                && !s64_lhs.contains("as i64"),
            "{op:?} mixed i64/u128: {s64_lhs}"
        );

        harness_checks.push_str(&format!(
            r#"
    for &(u, s) in &cases {{
        let u_log = std::cell::RefCell::new(String::new());
        let u_call = || {{ u_log.borrow_mut().push('L'); u }};
        let s64_call = || {{ u_log.borrow_mut().push('R'); s as i64 }};
        let got_u = {u_lhs};
        assert_eq!(*u_log.borrow(), "LR", "{op:?} u128 op i64 order for u={{u}} s={{s}}");
        assert_eq!(got_u, expect_{expected_cmp}(u, s as i64 as i128), "{op:?} u128 op i64 for u={{u}} s={{s}}");

        let s_log = std::cell::RefCell::new(String::new());
        let s128_call = || {{ s_log.borrow_mut().push('L'); s }};
        let u_call = || {{ s_log.borrow_mut().push('R'); u }};
        let got_s = {s_lhs};
        assert_eq!(*s_log.borrow(), "LR", "{op:?} i128 op u128 order for s={{s}} u={{u}}");
        assert_eq!(got_s, expect_{expected_cmp}_su(s, u), "{op:?} i128 op u128 for s={{s}} u={{u}}");

        let s64_log = std::cell::RefCell::new(String::new());
        let s64_call = || {{ s64_log.borrow_mut().push('L'); s as i64 }};
        let u_call = || {{ s64_log.borrow_mut().push('R'); u }};
        let got_s64 = {s64_lhs};
        assert_eq!(*s64_log.borrow(), "LR", "{op:?} i64 op u128 order for s={{s}} u={{u}}");
        assert_eq!(got_s64, expect_{expected_cmp}_su(s as i64 as i128, u), "{op:?} i64 op u128 for s={{s}} u={{u}}");
    }}"#
        ));
    }

    let harness = format!(
        r#"
fn expect_eq(u: u128, s: i128) -> bool {{ s >= 0 && u == s as u128 }}
fn expect_ne(u: u128, s: i128) -> bool {{ !expect_eq(u, s) }}
fn expect_lt(u: u128, s: i128) -> bool {{ s >= 0 && u < s as u128 }}
fn expect_le(u: u128, s: i128) -> bool {{ s >= 0 && u <= s as u128 }}
fn expect_gt(u: u128, s: i128) -> bool {{ s < 0 || u > s as u128 }}
fn expect_ge(u: u128, s: i128) -> bool {{ s < 0 || u >= s as u128 }}
fn expect_eq_su(s: i128, u: u128) -> bool {{ expect_eq(u, s) }}
fn expect_ne_su(s: i128, u: u128) -> bool {{ expect_ne(u, s) }}
fn expect_lt_su(s: i128, u: u128) -> bool {{ expect_gt(u, s) }}
fn expect_le_su(s: i128, u: u128) -> bool {{ expect_ge(u, s) }}
fn expect_gt_su(s: i128, u: u128) -> bool {{ expect_lt(u, s) }}
fn expect_ge_su(s: i128, u: u128) -> bool {{ expect_le(u, s) }}
fn main() {{
    let cases: [(u128, i128); 7] = [
        (u128::MAX, -1),
        (0, -1),
        (0, i128::MIN),
        (0, 0),
        (5, 5),
        (u128::MAX, 5),
        ((i128::MAX as u128) + 1, i128::MAX),
    ];
    {harness_checks}
}}
"#
    );
    let dir = std::env::temp_dir().join(format!(
        "faber-mixed-u128-eval-order-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("probe.rs");
    let binary = dir.join("probe");
    std::fs::write(&input, harness).unwrap();
    let compile = std::process::Command::new("rustc")
        .args(["--edition=2024", "-Awarnings"])
        .arg(&input)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    if !compile.status.success() {
        let _ = std::fs::remove_dir_all(&dir);
        panic!("{}", String::from_utf8_lossy(&compile.stderr));
    }
    let run = std::process::Command::new(&binary).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}
