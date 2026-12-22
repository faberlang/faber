//! TypeScript emit pins for `bytes` window ↦ `W via be|le`.

use super::*;
use crate::module::TsCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirConversionTarget, HirId, HirModule};
use radix_lexer::Interner;
use radix_types::{NumericWidth, TypeTable};

fn span() -> radix_lexer::Span {
    radix_lexer::Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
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

/// The conversion target of an endian unpack: one scalar lane, or a register
/// of `lanes` lanes.
#[derive(Clone, Copy)]
enum EndianTarget {
    Scalar(NumericWidth),
    Register(NumericWidth, u64),
}

fn render_endian_target(
    hint: &str,
    target: EndianTarget,
    recovery: Option<u64>,
) -> Result<String, CodegenError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let bytes = types.primitive(Primitive::Bytes);
    let number = types.primitive(Primitive::Int);
    let lane_ty = types.sized_numeric(Primitive::Int, lane_width(target));
    let target_ty = match target {
        EndianTarget::Scalar(_) => lane_ty,
        EndianTarget::Register(_, lanes) => {
            let extent = types.intern_index(radix_types::IndexExpr::Literal(lanes));
            types.vector_with_width(lane_ty, extent)
        }
    };
    let range_ty = types.intervallum(number);
    let payload = interner.intern("de ad be ef");
    let hint_sym = interner.intern(hint);
    let program = empty_program();
    let codegen = TsCodegen::new(&program, &types, &interner);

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
    let conversion = expr(
        6,
        HirExpressionKind::Conversion {
            route: None,
            source: Box::new(source),
            target: HirConversionTarget::Type(target_ty),
            params: vec![hint_sym],
            recovery: recovery.map(|value| {
                Box::new(expr(
                    7,
                    HirExpressionKind::Literal(HirLiteral::Int(value)),
                    Some(number),
                ))
            }),
            implicit: None,
        },
        Some(target_ty),
    );

    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &conversion, &mut writer)?;
    Ok(writer.finish())
}

fn lane_width(target: EndianTarget) -> NumericWidth {
    match target {
        EndianTarget::Scalar(width) | EndianTarget::Register(width, _) => width,
    }
}

fn render_endian(hint: &str, width: NumericWidth) -> Result<String, CodegenError> {
    render_endian_target(hint, EndianTarget::Scalar(width), None)
}

#[test]
fn bytes_endian_u64_fails_closed() {
    let err = render_endian("be", NumericWidth::U64).expect_err("u64 endian is unsupported on TS");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "bytes_endian_width_unsupported_not_yet"),
        "expected named bytes_endian_width_unsupported, got: {err:?}"
    );
}

/// A byte window that is not the scalar's width is a conversion failure: the
/// authored `⊥` value stands in for it inline, and nothing traps fatally.
#[test]
fn bytes_endian_short_window_takes_the_inline_recovery() {
    let code = render_endian_target("le", EndianTarget::Scalar(NumericWidth::U16), Some(7))
        .expect("a short u16 window with recovery emits");
    assert!(
        code.contains("if (b.length !== 2) { return __recover(); }"),
        "the mismatch branch must yield the `⊥` value: {code}"
    );
    assert!(
        code.contains(", () => (7))"),
        "recovery must be outside the byte parameter scope: {code}"
    );
    assert!(
        !code.contains("endian width mismatch"),
        "a recovered mismatch must not raise: {code}"
    );
}

/// Without a `⊥` value the same mismatch raises the conversion class, never the
/// fatal trap class, so a `⇥` frame can carry it to its handler.
#[test]
fn bytes_endian_short_window_without_recovery_is_a_conversion_failure() {
    let code = render_endian_target("le", EndianTarget::Scalar(NumericWidth::U16), None)
        .expect("a short u16 window without recovery emits");
    assert!(
        code.contains(
            r#"throw Object.assign(__faberRaise("list<b8> endian width mismatch",65,false),{__faberConversion:true})"#
        ),
        "the unrecovered mismatch must raise the conversion class: {code}"
    );
    assert!(
        !code.contains(r#"endian width mismatch",70,false)"#),
        "no endian mismatch branch may raise the fatal trap class: {code}"
    );
}

/// The register arm reads one window per lane: its length-mismatch branch takes
/// the same conversion class instead of the fatal trap.
#[test]
fn bytes_endian_register_window_mismatch_is_a_conversion_failure() {
    let code = render_endian_target("be", EndianTarget::Register(NumericWidth::U16, 3), None)
        .expect("a short u16 register window emits");
    assert!(
        code.contains("if (b.length !== 6) { throw Object.assign(__faberRaise("),
        "the register mismatch must be a conversion failure: {code}"
    );
    assert!(
        !code.contains(r#"endian width mismatch",70,false)"#),
        "no endian mismatch branch may raise the fatal trap class: {code}"
    );
}

#[test]
fn bytes_endian_register_recovery_is_outside_byte_scope() {
    let code = render_endian_target("be", EndianTarget::Register(NumericWidth::U16, 3), Some(7))
        .expect("register recovery emits");
    assert!(
        code.contains("if (b.length !== 6) { return __recover(); }"),
        "{code}"
    );
    assert!(code.contains(", () => (7))"), "{code}");
}
