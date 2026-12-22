//! Go emit pins for `bytes` window ↦ `W via be|le`.

use super::*;
use crate::GoCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirConversionTarget, HirId, HirModule, HirRangeKind};
use radix_lexer::Interner;
use radix_types::{NumericWidth, TypeTable};

fn span() -> radix_lexer::Span {
    radix_lexer::Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<radix_types::TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

fn empty_program() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn render_endian(hint: &str, width: NumericWidth) -> Result<String, CodegenError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let bytes = types.primitive(Primitive::Bytes);
    let number = types.primitive(Primitive::Int);
    let target_ty = types.sized_numeric(Primitive::Int, width);
    let range_ty = types.intervallum(number);
    let payload = interner.intern("de ad be ef");
    let hint_sym = interner.intern(hint);
    let program = empty_program();
    let codegen = GoCodegen::new(&program, &types, &interner);

    let source = expr(
        1,
        HirExpressionKind::Index(
            Box::new(expr(
                2,
                HirExpressionKind::Literal(HirLiteral::Bytes(payload)),
                Some(bytes),
            )),
            Box::new(expr(
                3,
                HirExpressionKind::Range {
                    start: Box::new(expr(
                        4,
                        HirExpressionKind::Literal(HirLiteral::Int(0)),
                        Some(number),
                    )),
                    end: Box::new(expr(
                        5,
                        HirExpressionKind::Literal(HirLiteral::Int(4)),
                        Some(number),
                    )),
                    step: None,
                    step_fact: radix_hir::HirRangeStepFact::Absent,
                    kind: HirRangeKind::Exclusive,
                    implied_start: false,
                    descending: false,
                },
                Some(range_ty),
            )),
        ),
        Some(bytes),
    );
    let conversionn = expr(
        6,
        HirExpressionKind::Conversion {
            route: None,
            source: Box::new(source),
            target: HirConversionTarget::Type(target_ty),
            params: vec![hint_sym],
            recovery: None,
            implicit: None,
        },
        Some(target_ty),
    );

    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &conversionn, &mut writer)?;
    Ok(writer.finish())
}

#[test]
fn bytes_endian_u8_fails_closed() {
    let err = render_endian("be", NumericWidth::U8).expect_err("u8 endian is unsupported");
    assert!(
        err.args.iter().any(
            |arg| arg.name == "issue" && arg.value == "octeti_endian_width_unsupported_not_yet"
        ),
        "expected named octeti_endian_width_unsupported, got: {err:?}"
    );
}
