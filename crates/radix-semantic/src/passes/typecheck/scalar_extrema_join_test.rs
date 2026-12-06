//! Scalar extrema join mixed plain widths the way arithmetic does.
//!
//! `u8 ⊔ u16` reads both operands, so it must widen to `u16`; narrowing the
//! wider argument to the receiver's cell would trap on a value the cell cannot
//! hold. The assertions read the typed `maximus`/`minimus` call from HIR.

use crate::Type;
use crate::test_support::analyze_source_la;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind};
use radix_types::{NumericWidth, Primitive, TypeId};

#[derive(Default)]
struct ExtremaCalls {
    typed: Vec<TypeId>,
}

impl HirVisitor for ExtremaCalls {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::MethodCall(_, _, _, _, _) = &expr.kind
            && let Some(ty) = expr.ty
        {
            self.typed.push(ty);
        }
        walk_expr(self, expr);
    }
}

fn extrema_call_types(source: &str) -> Vec<Type> {
    let fixture = analyze_source_la(source);
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let mut calls = ExtremaCalls::default();
    calls.visit_program(fixture.hir.as_ref().expect("hir"));
    calls
        .typed
        .iter()
        .map(|ty| fixture.types.get(*ty).clone())
        .collect()
}

fn sized(width: NumericWidth) -> Type {
    Type::SizedNumeric(Primitive::Int, width)
}

fn sized_float(width: NumericWidth) -> Type {
    Type::SizedNumeric(Primitive::Float, width)
}

#[test]
fn a_narrow_receiver_widens_to_a_wider_argument() {
    let types = extrema_call_types(
        "functio high(u8 a, u16 b) → u16 {\n    redde a ⊔ b\n}\n\
         functio low(u8 a, u16 b) → u16 {\n    redde a ⊓ b\n}\n",
    );
    assert_eq!(
        types,
        vec![sized(NumericWidth::U16), sized(NumericWidth::U16)]
    );
}

#[test]
fn a_wide_receiver_widens_a_narrow_argument() {
    let types = extrema_call_types(
        "functio high(u16 a, u8 b) → u16 {\n    redde a ⊔ b\n}\n\
         functio low(u16 a, u8 b) → u16 {\n    redde a ⊓ b\n}\n",
    );
    assert_eq!(
        types,
        vec![sized(NumericWidth::U16), sized(NumericWidth::U16)]
    );
}

#[test]
fn a_narrow_float_receiver_widens_to_a_wider_float_argument() {
    let types = extrema_call_types(
        "functio high(f32 a, f64 b) → f64 {\n    redde a ⊔ b\n}\n\
         functio low(f32 a, f64 b) → f64 {\n    redde a ⊓ b\n}\n",
    );
    assert_eq!(
        types,
        vec![
            sized_float(NumericWidth::F64),
            sized_float(NumericWidth::F64)
        ]
    );
}

#[test]
fn a_written_integer_literal_takes_a_float_receiver_width() {
    let types = extrema_call_types(
        "functio clamp(f32 a) → f32 {\n    redde a ⊔ 2\n}\n\
         functio floor(f32 a) → f32 {\n    redde a ⊓ 2\n}\n",
    );
    assert_eq!(
        types,
        vec![
            sized_float(NumericWidth::F32),
            sized_float(NumericWidth::F32)
        ]
    );
}

#[test]
fn bare_integer_extrema_keep_the_native_carrier() {
    let types = extrema_call_types(
        "functio high(numerus a, numerus b) → numerus {\n    redde a.maximus(b)\n}\n\
         functio low(numerus a) → numerus {\n    redde a ⊓ 2\n}\n\
         functio sized_high(i64 a) → i64 {\n    redde a ⊔ 2\n}\n",
    );
    assert_eq!(
        types,
        vec![
            Type::Primitive(Primitive::Int),
            Type::Primitive(Primitive::Int),
            sized(NumericWidth::I64),
        ]
    );
}

#[test]
fn a_written_literal_keeps_the_receiver_width() {
    let types = extrema_call_types(
        "functio clamp(u8 a) → u8 {\n    redde a ⊔ 2\n}\n\
         functio floor(u8 a) → u8 {\n    redde a ⊓ 2\n}\n",
    );
    assert_eq!(
        types,
        vec![sized(NumericWidth::U8), sized(NumericWidth::U8)]
    );
}
