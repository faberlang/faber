//! Kernel arithmetic width joins (operator ruling 2026-11-25 on device
//! arithmetic): device bodies share the host plain-width join, refuse implicit
//! widening into `f64` by name, and keep the `u64`/signed refusal that host
//! typing reaches through the range path. Host typing is unchanged.
//!
//! Assertions carry the diagnostic kind and issue, never prose; result types
//! are read from the typed `+` expressions in the HIR.

use crate::test_support::analyze_source_la;
use crate::{SemanticErrorKind, Type};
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

/// Reject `source` with the `OperandTypesInvalid` (SEM011) diagnostic for `issue`.
fn rejects_sem011(source: &str, issue: &str) {
    let result = analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|err| err.is_error()
            && err.kind == SemanticErrorKind::OperandTypesInvalid
            && err
                .args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == issue)),
        "expected SEM011:{issue}, got: {:?}",
        result.diagnostics
    );
}

#[derive(Default)]
struct AddTypes {
    typed: Vec<TypeId>,
}

impl HirVisitor for AddTypes {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Binary(HirBinOp::Add, ..) = &expr.kind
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
        &[Type::SizedNumeric(Primitive::Numerus, width)][..],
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
        &[Type::SizedNumeric(Primitive::Numerus, NumericWidth::I32)][..],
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
        &[Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32)][..],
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
        &[Type::SizedNumeric(Primitive::Fractus, NumericWidth::F64)][..],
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
        &[Type::Primitive(Primitive::Numerus)][..],
        "host typing is unchanged: u8 + i32 still types at the program's int carrier"
    );
}

// --- refused kernel pairs ---

#[test]
fn kernel_u64_plus_signed_refuses() {
    for probe in ["sit _ r ← big + marks[[i]]", "sit _ r ← marks[[i]] + big"] {
        let source = lane_probe("sit u64 big ← 8", probe);
        rejects_sem011(&source, "u64_signed_arithmetic_requires_conversion");
    }
}

#[test]
fn kernel_integer_plus_f32_refuses_family_crossing() {
    let source = lane_probe("sit f32 s ← 1.0", "sit _ r ← v + s");
    rejects_sem011(&source, "numeric_family_crossing_requires_conversio");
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
    rejects_sem011(&source, "kernel_float_widening_requires_conversion");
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
        rejects_sem011(&source, "kernel_float_widening_requires_conversion");
    }
}

#[test]
fn kernel_modulus_plus_u16_stays_refused() {
    let source = "@ nucleum
functio k<magnitudo N>(tensor<u16, [N]> src, varia tensor<i32, [N]> out) → vacuum {
    sit modulus<u8> m ← modulus<u8> {}
    itera ex src apud [i] filum lane sit v {
        out[[i]] ← m + v
    }
}
";
    rejects_sem011(&source, "numeric_arithmetic_operands_identical");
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
    rejects_sem011(&source, "kernel_float_widening_requires_conversion");
}
