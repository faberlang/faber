//! Kernel arithmetic width joins (operator ruling 2026-11-25 on device
//! arithmetic): device bodies share the host plain-width join, refuse implicit
//! widening into `f64` by name, and keep the `u64`/signed refusal that host
//! typing reaches through the range path. Host typing is unchanged.
//!
//! Assertions carry the diagnostic kind and issue, never prose; result types
//! are read from the typed `+` expressions in the HIR.

use crate::test_support::analyze_source_la;
use crate::{SemanticErrorKind, Type};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind};
use radix_types::{NumericWidth, Primitive, TypeId};

/// The typed `+` expressions of a program in visit order, as table `Type`s.
fn add_types(source: &str) -> Vec<Type> {
    let fixture = analyze_source_la(source);
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let mut adds = AddTypes::default();
    adds.visit_program(fixture.hir.as_ref().expect("hir"));
    adds.typed
        .iter()
        .map(|ty| fixture.types.get(*ty).clone())
        .collect()
}

/// Reject `source` with the `OperandTypesInvalid` (SEM011) diagnostic for `expected`.
fn rejects_sem011(source: &str, expected: DiagnosticId) {
    let result = analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && err.kind == SemanticErrorKind::OperandTypesInvalid
            && err.diagnostic_id == Some(expected)),
        "expected SEM011:{expected:?}, got: {:?}",
        result.diagnostics
    );
}

#[derive(Default)]
struct AddTypes {
    typed: Vec<TypeId>,
}

impl HirVisitor for AddTypes {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Binary(HirBinOp::Add | HirBinOp::BitAnd, ..) = &expr.kind
            && let Some(ty) = expr.ty
        {
            self.typed.push(ty);
        }
        walk_expr(self, expr);
    }
}

/// One lane probe over the kernel's tensors, with the probe expression last.
/// `v` is the `u8` element of `bytes`; `marks[[i]]` supplies a typed `i32` peer.
fn lane_probe(decls: &str, probe: &str) -> String {
    format!(
        "@ nucleum
functio k<magnitudo N>(tensor<u8, [N]> bytes, tensor<i32, [N]> marks, varia tensor<i32, [N]> out) → vacuum {{
    {decls}
    itera ex bytes apud [i] filum lane sit v {{
        {probe}
    }}
}}
"
    )
}

fn lane_add_types(decls: &str, probe: &str) -> Vec<Type> {
    add_types(&lane_probe(decls, probe))
}

fn assert_sized_int(types: &[Type], width: NumericWidth) {
    assert_eq!(
        types,
        &[Type::SizedNumeric(Primitive::Int, width)][..],
        "the kernel add must type at the joined width"
    );
}

// --- accepted plain-width joins ---

#[test]
fn kernel_u8_plus_i32_types_as_i32() {
    let types = lane_add_types("", "sit _ r ← v + marks[[i]]");
    assert_sized_int(&types, NumericWidth::I32);
}

#[test]
fn kernel_i32_plus_i64_types_as_i64() {
    let types = lane_add_types("sit i64 w ← 4", "sit _ r ← marks[[i]] + w");
    assert_sized_int(&types, NumericWidth::I64);
}

#[test]
fn kernel_coordinate_plus_u16_types_as_i32() {
    let source = "@ nucleum
functio k<magnitudo N>(tensor<u8, [N]> bytes, varia tensor<i32, [N]> out) → vacuum {
    sit u16 w ← 4
    itera ex bytes apud [i] filum lane sit v {
        out[[i]] ← i + w
    }
}
";
    let types = add_types(source);
    assert_eq!(
        types,
        &[Type::SizedNumeric(Primitive::Int, NumericWidth::I32)][..],
        "an i32 coordinate plus u16 widens to i32"
    );
}

#[test]
fn kernel_f16_plus_f32_types_as_f32() {
    let source = "@ nucleum
functio k<magnitudo N>(tensor<f16, [N]> halves, varia tensor<f32, [N]> out) → vacuum {
    sit f32 s ← 1.0
    itera ex halves apud [i] filum lane sit v {
        out[[i]] ← v + s
    }
}
";
    let types = add_types(source);
    assert_eq!(
        types,
        &[Type::SizedNumeric(Primitive::Float, NumericWidth::F32)][..],
        "the kernel float add must type at the wider written width"
    );
}

#[test]
fn kernel_i32_plus_i32_stays_i32() {
    let types = lane_add_types("sit i32 a ← 1", "sit _ r ← a + marks[[i]]");
    assert_sized_int(&types, NumericWidth::I32);
}

#[test]
fn kernel_converted_f64_plus_f64_peer_is_accepted() {
    let source = "@ nucleum
functio k<magnitudo N>(tensor<u64, [N]> src, varia tensor<f64, [N]> out) → vacuum {
    sit f64 y64 ← 1.0
    itera ex src apud [i] filum lane sit v {
        out[[i]] ← (v ↦ f64) + y64
    }
}
";
    let fixture = analyze_source_la(source);
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let types = add_types(source);
    assert_eq!(
        types,
        &[Type::SizedNumeric(Primitive::Float, NumericWidth::F64)][..],
        "a written f64 conversion computes in f64 beside an f64 peer"
    );
}

#[test]
fn host_u8_plus_i32_result_type_is_unchanged() {
    let source = "functio h(u8 a, i32 b) → i32 { redde a + b }
";
    let fixture = analyze_source_la(source);
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let types = add_types(source);
    assert_eq!(
        types,
        &[Type::Primitive(Primitive::Int)][..],
        "host typing is unchanged: u8 + i32 still types at the program's signed carrier"
    );
}

// --- refused kernel pairs ---

#[test]
fn kernel_u64_plus_signed_refuses() {
    for probe in ["sit _ r ← big + marks[[i]]", "sit _ r ← marks[[i]] + big"] {
        let source = lane_probe("sit u64 big ← 8", probe);
        rejects_sem011(
            &source,
            DiagnosticId::SemanticNumericArithmeticOperandsIdentical011,
        );
    }
}

#[test]
fn kernel_integer_plus_f32_refuses_family_crossing() {
    let source = lane_probe("sit f32 s ← 1.0", "sit _ r ← v + s");
    rejects_sem011(
        &source,
        DiagnosticId::NumericFamilyCrossingRequiresConversion,
    );
}

#[test]
fn kernel_i32_plus_f64_refuses_float_widening() {
    let source = "@ nucleum
functio k<magnitudo N>(tensor<i32, [N]> src, varia tensor<f64, [N]> out) → vacuum {
    sit f64 w ← 1.0
    itera ex src apud [i] filum lane sit v {
        out[[i]] ← v + w
    }
}
";
    rejects_sem011(&source, DiagnosticId::KernelFloatWideningRequiresConversion);
}

#[test]
fn kernel_f32_plus_f64_refuses_float_widening() {
    for (decls, probe) in [
        ("sit f32 a ← 1.0", "sit _ r ← a + f"),
        ("sit f16 a ← 1.0", "sit _ r ← f + a"),
    ] {
        let source = format!(
            "@ nucleum
functio k<magnitudo N>(tensor<f64, [N]> src, varia tensor<f64, [N]> out) → vacuum {{
    {decls}
    itera ex src apud [i] filum lane sit f {{
        {probe}
    }}
}}
"
        );
        rejects_sem011(&source, DiagnosticId::KernelFloatWideningRequiresConversion);
    }
}

#[test]
fn kernel_modulus_plus_u16_joins_at_the_plain_width() {
    // Ruling 51 in a device body, where range typing is skipped: a modulus
    // cell read is a value, so the join widens to the plain u16, and the
    // store into the i32 tensor stays a plain widening store.
    // A typed probe slot: checks the plain widening store into u16 directly.
    let source = lane_probe("sit modulus<u8> m ← 0", "sit u16 r ← m + v");
    assert!(
        analyze_source_la(&source).is_ok(),
        "{:?}",
        analyze_source_la(&source).diagnostics
    );
    assert_sized_int(&add_types(&source), NumericWidth::U16);
}

#[test]
fn kernel_tensor_f32_f64_element_arithmetic_stays_refused() {
    let source = "@ nucleum
functio k<magnitudo N>(tensor<f32, [N]> fast, tensor<f64, [N]> slow, varia tensor<f64, [N]> out) → vacuum {
    itera ex fast apud [i] filum lane sit v {
        out[[i]] ← v + slow[[i]]
    }
}
";
    rejects_sem011(&source, DiagnosticId::KernelFloatWideningRequiresConversion);
}

#[test]
fn kernel_modulus_plus_plain_same_width_types_at_the_word_width() {
    // Ruling 51 in a device body, where range typing is skipped: a modulus
    // cell read is a value, so the mixed pair types as the plain value at
    // their shared width, not as the operand's word.
    let types = lane_add_types("sit modulus<u8> m ← 0", "sit _ r ← m + v");
    assert_sized_int(&types, NumericWidth::U8);
}

#[test]
fn kernel_modulus_plus_saturating_types_at_the_plain_width() {
    // Mixed policy words join as plain values on the device too.
    let types = lane_add_types(
        "sit modulus<u8> m ← 0\n    sit saturatus<u8> s ← 0",
        "sit _ r ← m + s",
    );
    assert_sized_int(&types, NumericWidth::U8);
}

#[test]
fn kernel_modulus_bitwise_with_saturating_types_at_the_plain_width() {
    // Mixed-policy bitwise: both the arithmetic admission and the bitwise
    // join see plain integer shapes at their width on the device.
    let source = lane_probe(
        "sit modulus<u8> m ← 0\n    sit saturatus<u8> s ← 0",
        "sit _ r ← m ∧ s",
    );
    assert!(
        analyze_source_la(&source).is_ok(),
        "{:?}",
        analyze_source_la(&source).diagnostics
    );
    assert_eq!(
        add_types(&source),
        vec![Type::SizedNumeric(Primitive::Int, NumericWidth::U8)]
    );
}

#[test]
fn kernel_equal_policy_operands_produce_plain_values() {
    let types = lane_add_types(
        "sit modulus<u8> a ← 200\n    sit modulus<u8> b ← 100",
        "sit modulus<u16> r ← a + b",
    );
    assert_sized_int(&types, NumericWidth::U8);
    assert_sized_int(&types, NumericWidth::U8);
    let types = lane_add_types(
        "sit saturatus<u8> a ← 200\n    sit saturatus<u8> b ← 100",
        "sit modulus<u16> r ← a + b",
    );
    assert_sized_int(&types, NumericWidth::U8);
    let types = lane_add_types(
        "sit modulus<u8> a ← 200\n    sit modulus<u8> b ← 100",
        "sit modulus<u16> r ← a ∧ b",
    );
    assert_sized_int(&types, NumericWidth::U8);
}
