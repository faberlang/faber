//! Rust admission rows for the half-width `fractus` family.
//!
//! Bare `f16` and `bf16` values use an exact `f32` carrier, including the
//! raw-bit conversion helpers. Half-width policy cells still fail closed
//! because their store boundary needs a native-width runtime representation.

use radix_diagnostics::parse_arg_value;
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

use crate::codegen_helpers::reject_rust_unsupported_types;

#[test]
fn bare_half_float_markers_are_admitted() {
    let mut types = TypeTable::new();
    let _f16 = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F16));
    let _bf16 = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::BF16));
    reject_rust_unsupported_types(&types).expect("bare half values use exact f32 carriers");
}

#[test]
fn float_f32_and_f64_still_admit() {
    let mut types = TypeTable::new();
    let _f32 = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let _f64 = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64));
    reject_rust_unsupported_types(&types).expect("f32/f64 stay admitted");
}

/// Policy cells retain their declared-width store boundary and remain unsupported.
#[test]
fn policy_float_half_width_cells_reject_with_named_rows() {
    for (width, issue) in [
        (
            NumericWidth::F16,
            "rust_target_fractus_f16_unsupported_not_yet",
        ),
        (
            NumericWidth::BF16,
            "rust_target_fractus_bf16_unsupported_not_yet",
        ),
    ] {
        let mut types = TypeTable::new();
        let _ = types.intern(Type::PolicyFloat(radix_types::FloatPolicy::Trapping, width));
        let error = reject_rust_unsupported_types(&types)
            .expect_err("half-width policy cells need native-width stores");
        assert_eq!(
            parse_arg_value(&error.args, "issue").as_deref(),
            Some(issue)
        );
    }
    let mut types = TypeTable::new();
    let _ = types.intern(Type::PolicyFloat(
        radix_types::FloatPolicy::Saturating,
        NumericWidth::F32,
    ));
    reject_rust_unsupported_types(&types).expect("f32 cells stay admitted");
}

#[test]
fn witness_ended_ranges_are_admitted() {
    use radix_types::{IndexExpr, IntPolicy};

    let mut types = TypeTable::new();
    let zero = types.intern_index(IndexExpr::Literal(0));
    let n = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    types.witness_ranged_int(IntPolicy::Trapping, NumericWidth::I32, zero, n);
    reject_rust_unsupported_types(&types)
        .expect("the Rust target carries the run-time witness store check");
}
