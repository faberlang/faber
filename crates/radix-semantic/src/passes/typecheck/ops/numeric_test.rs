//! Companion unit tests for scalar numeric shape helpers and numeric operator admission.

use super::{
    IntFamily, NumericShape, either_policy, family_mismatch_issue, float_f64_shape,
    numeric_bin_shapes_conflict, u64_signed_width_pair,
};
use crate::passes::typecheck::ops::{
    NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL, POLICY_FLOAT_FAMILY_MISMATCH,
};
use crate::passes::typecheck::test_support::{assert_accepts_la, assert_rejects_with_id_la};
use crate::{NumericWidth, Primitive};
use radix_lexer::Symbol;
use radix_types::FloatPolicy;

fn shape(prim: Primitive, width: Option<NumericWidth>, family: IntFamily) -> NumericShape {
    NumericShape {
        prim,
        width,
        family,
    }
}

#[test]
fn numeric_bin_shapes_conflict_detects_non_integer_family_and_policy_width_mismatches() {
    let plain_i32 = shape(Primitive::Int, Some(NumericWidth::I32), IntFamily::Plain);
    let plain_i64 = shape(Primitive::Int, Some(NumericWidth::I64), IntFamily::Plain);
    let mod_u32 = shape(Primitive::Int, Some(NumericWidth::U32), IntFamily::Modular);
    let sat_u32 = shape(
        Primitive::Int,
        Some(NumericWidth::U32),
        IntFamily::Saturating,
    );
    let int_param_i = shape(
        Primitive::Int,
        None,
        IntFamily::IntegerParam(Symbol(1), true),
    );
    let int_param_j = shape(
        Primitive::Int,
        None,
        IntFamily::IntegerParam(Symbol(2), true),
    );
    let float_param = shape(Primitive::Float, None, IntFamily::FloatParam(Symbol(3)));
    let plain_f32 = shape(Primitive::Float, Some(NumericWidth::F32), IntFamily::Plain);
    let trap_f32 = shape(
        Primitive::Float,
        Some(NumericWidth::F32),
        IntFamily::Policy(FloatPolicy::Trapping),
    );
    let trap_f64 = shape(
        Primitive::Float,
        Some(NumericWidth::F64),
        IntFamily::Policy(FloatPolicy::Trapping),
    );

    assert!(!numeric_bin_shapes_conflict(
        Some(plain_i32),
        Some(plain_i64)
    ));
    assert!(!numeric_bin_shapes_conflict(Some(plain_i32), Some(mod_u32)));
    assert!(!numeric_bin_shapes_conflict(Some(mod_u32), Some(plain_i32)));
    assert!(!numeric_bin_shapes_conflict(Some(mod_u32), Some(sat_u32)));
    assert!(!numeric_bin_shapes_conflict(Some(sat_u32), Some(mod_u32)));
    assert!(numeric_bin_shapes_conflict(
        Some(int_param_i),
        Some(int_param_j)
    ));
    assert!(numeric_bin_shapes_conflict(
        Some(int_param_i),
        Some(plain_i32)
    ));
    assert!(numeric_bin_shapes_conflict(
        Some(int_param_i),
        Some(mod_u32)
    ));
    assert!(numeric_bin_shapes_conflict(
        Some(float_param),
        Some(plain_f32)
    ));
    assert!(numeric_bin_shapes_conflict(Some(trap_f32), Some(plain_f32)));
    assert!(numeric_bin_shapes_conflict(Some(trap_f32), Some(trap_f64)));
    assert!(!numeric_bin_shapes_conflict(Some(trap_f32), Some(trap_f32)));
    assert!(!numeric_bin_shapes_conflict(None, Some(mod_u32)));
}

#[test]
fn family_mismatch_issue_preserves_diagnostic_precedence() {
    let float_param = shape(Primitive::Float, None, IntFamily::FloatParam(Symbol(1)));
    let policy = shape(
        Primitive::Float,
        Some(NumericWidth::F32),
        IntFamily::Policy(FloatPolicy::Trapping),
    );
    let plain_f32 = shape(Primitive::Float, Some(NumericWidth::F32), IntFamily::Plain);
    let int_param_i = shape(
        Primitive::Int,
        None,
        IntFamily::IntegerParam(Symbol(2), true),
    );
    let int_param_j = shape(
        Primitive::Int,
        None,
        IntFamily::IntegerParam(Symbol(3), true),
    );

    assert_eq!(
        family_mismatch_issue(Some(float_param), Some(policy)),
        NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL
    );
    assert_eq!(
        family_mismatch_issue(Some(policy), Some(plain_f32)),
        POLICY_FLOAT_FAMILY_MISMATCH
    );
    assert_eq!(
        family_mismatch_issue(Some(int_param_i), Some(int_param_j)),
        NUMERIC_ARITHMETIC_OPERANDS_IDENTICAL
    );
}

#[test]
fn width_and_policy_predicates_classify_pairs_symmetrically() {
    assert!(u64_signed_width_pair(NumericWidth::U64, NumericWidth::I32));
    assert!(u64_signed_width_pair(NumericWidth::I64, NumericWidth::U64));
    assert!(!u64_signed_width_pair(NumericWidth::U64, NumericWidth::U32));
    assert!(!u64_signed_width_pair(NumericWidth::I32, NumericWidth::I64));

    let f32_plain = shape(Primitive::Float, Some(NumericWidth::F32), IntFamily::Plain);
    let f64_plain = shape(Primitive::Float, Some(NumericWidth::F64), IntFamily::Plain);
    let f32_policy = shape(
        Primitive::Float,
        Some(NumericWidth::F32),
        IntFamily::Policy(FloatPolicy::Trapping),
    );
    assert!(float_f64_shape(f32_plain, f64_plain));
    assert!(float_f64_shape(f64_plain, f32_plain));
    assert!(!float_f64_shape(f32_plain, f32_policy));
    assert!(either_policy(f32_plain, f32_policy));
    assert!(!either_policy(f32_plain, f64_plain));
}

#[test]
fn scalar_arithmetic_and_common_type_reject_incompatible_families() {
    assert_accepts_la("functio f(f32 a, f64 b) → f64 { redde a + b }");
    assert_accepts_la(
        "functio f(saturatus<u8> a, modulus<u8> b) → bivalens { redde a ≺ b et a ≅ b }",
    );
    assert_rejects_with_id_la(
        "functio f(i32 a, f32 b) → f32 { redde a + b }",
        radix_diagnostics::DiagnosticId::NumericFamilyCrossingRequiresConversion,
    );
    assert_rejects_with_id_la(
        "functio f(exactus<f32> a, f32 b) → bivalens { redde a ≺ b }",
        radix_diagnostics::DiagnosticId::PolicyFloatFamilyMismatch,
    );
    assert_rejects_with_id_la(
        "functio f(bivalens c) → numerus { redde c ✓ 1 ✗ \"x\" }",
        radix_diagnostics::DiagnosticId::CommonTypeMismatch,
    );
}

#[test]
fn integer_policy_normalization_preserves_generic_and_float_families() {
    let modular = shape(Primitive::Int, Some(NumericWidth::U32), IntFamily::Modular);
    let saturating = shape(
        Primitive::Int,
        Some(NumericWidth::U32),
        IntFamily::Saturating,
    );
    let generic = shape(
        Primitive::Int,
        None,
        IntFamily::IntegerParam(Symbol(1), false),
    );
    let float = shape(
        Primitive::Float,
        Some(NumericWidth::F32),
        IntFamily::Policy(FloatPolicy::Trapping),
    );
    assert!(matches!(
        modular.without_integer_policy().family,
        IntFamily::Plain
    ));
    assert!(matches!(
        saturating.without_integer_policy().family,
        IntFamily::Plain
    ));
    assert!(matches!(
        generic.without_integer_policy().family,
        IntFamily::IntegerParam(Symbol(1), false)
    ));
    assert!(matches!(
        float.without_integer_policy().family,
        IntFamily::Policy(FloatPolicy::Trapping)
    ));
}
