use super::*;
use radix_types::{IndexExpr, IntPolicy, NumericWidth, Primitive, Type};

#[test]
fn clif_and_go_admit_the_range_carrier_for_ranged_lists() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    types.intern(Type::RangedArray {
        element,
        min: 1,
        max: None,
    });

    assert!(reject_ranged_list_type(&types, Target::MirClif).is_ok());
    assert!(reject_ranged_list_type(&types, Target::HirGo).is_ok());
    assert!(reject_ranged_list_type(&types, Target::HirTypeScript).is_err());
}

#[test]
fn ranged_float_policy_is_admitted_for_faber_rust_ts_go_and_clif() {
    let mut types = TypeTable::new();
    types.ranged_float(
        radix_types::FloatPolicy::Trapping,
        NumericWidth::F32,
        0.0,
        1.0,
        false,
    );

    for target in [
        Target::HirFaber,
        Target::HirRust,
        Target::HirTypeScript,
        Target::HirGo,
        Target::MirClif,
    ] {
        assert!(
            reject_ranged_float_type(&types, target).is_ok(),
            "{target:?} admits ranged floats"
        );
    }
    let error = reject_ranged_float_type(&types, Target::MirStepper)
        .expect_err("the interpreter has no ranged float lowering");
    assert_eq!(
        radix_diagnostics::parse_arg_value(&error.args, "issue").as_deref(),
        Some("ranged_policy_target_unsupported_not_yet"),
        "MirStepper"
    );
}

/// The interpreter, Rust, Faber re-emission and Cranelift apply witness-ended range stores;
/// every other target still refuses them by name.
#[test]
fn witness_ended_ranges_follow_the_run_time_store_check_targets() {
    let mut types = TypeTable::new();
    let zero = types.intern_index(IndexExpr::Literal(0));
    let n = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    types.witness_ranged_int(IntPolicy::Trapping, NumericWidth::I32, zero, n);

    let applies_store_check = |target: Target| {
        matches!(
            target,
            Target::MirStepper
                | Target::HirRust
                | Target::HirFaber
                | Target::MirClif
                | Target::HirGo
        )
    };
    for target in Target::ALL {
        let error = reject_ranged_int_type(&types, *target);
        if applies_store_check(*target) {
            assert!(
                error.is_ok(),
                "{target:?} applies witness-ended range stores"
            );
        } else {
            let error =
                error.expect_err("this target still lacks a witness-ended range store check");
            assert_eq!(
                radix_diagnostics::parse_arg_value(&error.args, "issue").as_deref(),
                Some("ranged_witness_store_not_built_not_yet"),
                "{target:?}"
            );
        }
    }
    let error = reject_ranged_int_type(&types, Target::MirWasm)
        .expect_err("Wasm still lacks a witness-ended range store check");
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
}

#[test]
fn supported_target_lists_match_target_capabilities_and_omit_stepper() {
    assert_eq!(
        supported_target_list(Target::lowers_ranged_int),
        "`clif`, `rust`, `ts`, `go`, `c`, `faber`, and `metal`"
    );
    assert_eq!(
        supported_target_list(Target::lowers_ranged_float),
        "`clif`, `rust`, `ts`, `go`, and `faber`"
    );
    assert_eq!(
        supported_target_list(Target::lowers_witness_ranged_int),
        "`clif`, `rust`, `go`, and `faber`"
    );
    assert_eq!(
        supported_target_list(Target::lowers_ranged_list),
        "`clif`, `rust`, `go`, and `faber`"
    );
}

#[test]
fn ranged_int_and_float_gates_admit_and_refuse_expected_targets() {
    let mut int_types = TypeTable::new();
    int_types.ranged_int(IntPolicy::Saturating, NumericWidth::I32, 0, 10);

    for target in [
        Target::MirClif,
        Target::HirRust,
        Target::HirTypeScript,
        Target::HirGo,
        Target::HirC,
        Target::HirFaber,
        Target::MirMetal,
    ] {
        assert!(
            reject_ranged_int_type(&int_types, target).is_ok(),
            "{target:?} admits ranged integers"
        );
    }
    for target in [Target::HirPython, Target::HirSwift, Target::MirWasm] {
        let error = reject_ranged_int_type(&int_types, target)
            .expect_err("target has no ranged integer lowering");
        assert_eq!(
            radix_diagnostics::parse_arg_value(&error.args, "issue").as_deref(),
            Some("ranged_policy_target_unsupported_not_yet"),
            "{target:?}"
        );
    }

    let mut float_types = TypeTable::new();
    float_types.ranged_float(
        radix_types::FloatPolicy::Saturating,
        NumericWidth::F64,
        0.0,
        1.0,
        false,
    );
    for target in [
        Target::HirPython,
        Target::HirSwift,
        Target::MirWasm,
        Target::HirC,
        Target::MirStepper,
    ] {
        let error = reject_ranged_float_type(&float_types, target)
            .expect_err("target has no ranged float lowering");
        assert_eq!(
            radix_diagnostics::parse_arg_value(&error.args, "issue").as_deref(),
            Some("ranged_policy_target_unsupported_not_yet"),
            "{target:?}"
        );
    }
}

#[test]
fn metal_admits_all_static_ranged_u8_policies() {
    for policy in [
        IntPolicy::Saturating,
        IntPolicy::Wrapping,
        IntPolicy::Trapping,
    ] {
        let mut types = TypeTable::new();
        types.ranged_int(policy, NumericWidth::U8, 10, 240);
        assert!(
            reject_ranged_int_type(&types, Target::MirMetal).is_ok(),
            "metal must admit {policy:?}<u8, 10..240>"
        );
    }
}
