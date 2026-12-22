//! Rust emit pins for implied-zero range reductions (`∑ exclusive n`,
//! Latin `ante`/`usque`): the fold walks native ascending ranges, which are
//! empty at or below zero, while explicit two-bound ranges keep the runtime
//! `Intervallum` walk guarded against implicit descent.

use super::*;
use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirId, HirModule, HirReductionOp};
use radix_lexer::Interner;
use radix_types::{Primitive, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: radix_lexer::Span::new(0, 1),
    }
}

fn endpoint(id: u32, value: i64, ty: TypeId) -> HirExpression {
    if value < 0 {
        expr(
            id,
            HirExpressionKind::Unary(
                HirUnOp::Neg,
                Box::new(expr(
                    id + 100,
                    HirExpressionKind::Literal(HirLiteral::Int(-value as u64)),
                    Some(ty),
                )),
            ),
            Some(ty),
        )
    } else {
        expr(
            id,
            HirExpressionKind::Literal(HirLiteral::Int(value as u64)),
            Some(ty),
        )
    }
}

/// Emitted Rust text of a bodyless `∑ <range>` over an implied or explicit
/// range head with the given bounds.
fn emit_range_sum(kind: HirRangeKind, implied: bool, end_value: i64, step: Option<i64>) -> String {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let interval = types.intervallum(number);
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let start = endpoint(1, 0, number);
    let end = endpoint(2, end_value, number);
    let step_expr = step.map(|value| endpoint(3, value, number));
    let source = expr(
        4,
        HirExpressionKind::Range {
            start: Box::new(start),
            end: Box::new(end),
            step: step_expr.map(Box::new),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind,
            descending: false,
            implied_start: implied,
        },
        Some(interval),
    );
    let sum = expr(
        5,
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(source),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(number),
    );
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut writer = CodeWriter::new();
    crate::expr::generate_expr(&codegen, &sum, &types, &mut writer, false, false, false)
        .expect("range sum emits");
    writer.finish()
}

#[test]
fn implied_range_folds_walk_native_ascending_ranges() {
    let negative = emit_range_sum(HirRangeKind::Exclusive, true, -3, None);
    assert!(negative.contains(".finis >= 0"), "{negative}");
    assert!(
        negative.contains(".take_while(")
            && negative.contains(" < ")
            && negative.contains(".finis"),
        "{negative}"
    );
    let inclusive_zero = emit_range_sum(HirRangeKind::Inclusive, true, 0, None);
    assert!(
        inclusive_zero.contains(".finis >= 0") && inclusive_zero.contains(" <= "),
        "{inclusive_zero}"
    );
    let stepped = emit_range_sum(HirRangeKind::Exclusive, true, 6, Some(2));
    assert!(
        stepped.contains(" > 0") && stepped.contains("Trap::RangeStep"),
        "{stepped}"
    );
    assert!(stepped.contains(".take_while("), "{stepped}");
}

#[test]
fn explicit_ranges_keep_the_runtime_intervallum_walk() {
    let inverted = emit_range_sum(HirRangeKind::Exclusive, false, -3, None);
    assert!(inverted.contains(".ambula()"), "{inverted}");
    assert!(inverted.contains(".take_while("), "{inverted}");
    assert!(!inverted.contains("(0.."), "{inverted}");
}
