use super::*;
use radix_types::{IndexExpr, IntPolicy, NumericWidth, Primitive, Type};

#[test]
fn clif_admits_the_range_carrier_for_ranged_lists() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Numerus);
    types.intern(Type::RangedArray {
        element,
        min: 1,
        max: None,
    });

    assert!(reject_ranged_list_type(&types, Target::MirClif).is_ok());
    assert!(reject_ranged_list_type(&types, Target::HirGo).is_err());
}

#[test]
fn ranged_float_policy_is_admitted_for_faber_and_clif() {
    let mut types = TypeTable::new();
    types.ranged_float(
        radix_types::FloatPolicy::Trapping,
        NumericWidth::F32,
        0.0,
        1.0,
        false,
    );

    for target in [Target::HirFaber, Target::MirClif] {
        assert!(
            reject_ranged_float_type(&types, target).is_ok(),
            "{target:?} admits ranged floats"
        );
    }
    for target in [Target::HirRust, Target::MirLlvm, Target::MirStepper] {
        let error = reject_ranged_float_type(&types, target)
            .expect_err("targets without ranged float lowering must refuse ranged floats");
        assert_eq!(
            radix_diagnostics::parse_arg_value(&error.args, "issue").as_deref(),
            Some("ranged_policy_target_unsupported_not_yet"),
            "{target:?}"
        );
    }
}

/// The interpreter, Rust and Cranelift apply witness-ended range stores; LLVM still refuses them.
#[test]
fn witness_ended_ranges_follow_the_run_time_store_check_targets() {
    let mut types = TypeTable::new();
    let zero = types.intern_index(IndexExpr::Literal(0));
    let n = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    types.witness_ranged_int(IntPolicy::Trapping, NumericWidth::I32, zero, n);

    let error = reject_ranged_int_type(&types, Target::MirLlvm)
        .expect_err("LLVM still lacks a witness-ended range store check");
    assert_eq!(
        radix_diagnostics::parse_arg_value(&error.args, "issue").as_deref(),
        Some("ranged_witness_store_not_built_not_yet")
    );
    let error = reject_ranged_int_type(&types, Target::HirC)
        .expect_err("C still refuses a genuinely declared witness-ended ranged integer");
    assert_eq!(
        radix_diagnostics::parse_arg_value(&error.args, "issue").as_deref(),
        Some("ranged_witness_store_not_built_not_yet")
    );
    for target in [Target::MirStepper, Target::HirRust, Target::MirClif] {
        assert!(
            reject_ranged_int_type(&types, target).is_ok(),
            "{target:?} applies witness-ended range stores"
        );
    }
}
