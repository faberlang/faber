use super::*;
use crate::expr::ExprEmitPolicy;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirId, HirModule, HirRangeKind, HirRangeStepFact};
use radix_lexer::{Interner, Span};
use radix_types::NumericWidth;

#[test]
fn inf_interval_membership() {
    let mut types = TypeTable::new();
    let bounded = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let inf = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf));
    let lit = |id, value, ty| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(ty),
        span: Span::new(0, 0),
    };
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    for (start, stepped) in [(0, false), (1, false), (1, true)] {
        let range = HirExpression {
            id: HirId(4),
            kind: HirExpressionKind::Range {
                start: Box::new(lit(1, start, bounded)),
                end: Box::new(lit(2, 9, inf)),
                step: stepped.then(|| Box::new(lit(3, 2, bounded))),
                step_fact: HirRangeStepFact::Unknown,
                kind: HirRangeKind::Inclusive,
                descending: false,
                implied_start: false,
            },
            ty: None,
            span: Span::new(0, 0),
        };
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        );
        generate_binary_expr_with_emitter(
            &mut emitter,
            HirBinOp::InRange,
            &lit(5, 1, bounded),
            &range,
            None,
            false,
            None,
        )
        .unwrap();
        let code = writer.finish();
        assert!(code.contains("faber::Magnus::from_i128("), "{code}");
        assert!(code.contains("faber::Magnus::from_u64(9"), "{code}");
        if !stepped {
            assert!(
                code.contains("faber::Intervallum::inclusive(faber::Magnus::from_i128("),
                "{code}"
            );
        }
        assert!(
            code.contains(".continet(&faber::Magnus::from_i128("),
            "{code}"
        );
        if stepped {
            assert!(code.contains("faber::Magnus::zero()"), "{code}");
        }
    }
}
