use super::{reject_non_native_int_type, reject_wide_int_type};

#[test]
fn refusals_spell_targets_as_cli_names_not_debug_variants() {
    let mut types = TypeTable::new();
    let _ = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));
    let ts = reject_non_native_int_type(&types, Target::HirTypeScript)
        .expect_err("ts refuses non-native widths");
    assert!(
        ts.args
            .iter()
            .any(|arg| arg.name == "target" && arg.value == "ts")
    );
    let mut wide = TypeTable::new();
    let _ = wide.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128));
    let wasm = reject_wide_int_type(&wide, Target::MirWasm).expect_err("wasm refuses wide widths");
    assert!(
        wasm.args
            .iter()
            .any(|arg| arg.name == "target" && arg.value == Target::MirWasm.as_str())
    );
}
use radix_target::Target;
use radix_types::{NumericWidth, Primitive, TypeTable};

#[test]
fn admits_non_native_int_on_faber_fhir_rust_and_mir_execution_and_rejects_other_targets() {
    let mut types = TypeTable::new();
    let _ = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));

    assert!(reject_non_native_int_type(&types, Target::HirFaber).is_ok());
    assert!(reject_non_native_int_type(&types, Target::HirFhir).is_ok());
    assert!(reject_non_native_int_type(&types, Target::HirRust).is_ok());
    // Phase 2 wave 2: the interpreter and the FMIR package images carry
    // the widths end to end.
    assert!(reject_non_native_int_type(&types, Target::MirStepper).is_ok());
    assert!(reject_non_native_int_type(&types, Target::MirMetal).is_ok());

    for target in [
        Target::MirClif,
        Target::HirTypeScript,
        Target::HirGo,
        Target::HirSwift,
        Target::HirPython,
        Target::HirC,
        Target::MirWasm,
    ] {
        let err = reject_non_native_int_type(&types, target)
            .expect_err("target must reject non-native signed width");
        for (name, value) in [
            (
                "issue",
                "non_native_int_width_target_unsupported_not_yet".to_owned(),
            ),
            ("type", "unsigned[6]".to_owned()),
            ("target", target.as_str().to_owned()),
        ] {
            assert!(
                err.args
                    .iter()
                    .any(|arg| arg.name == name && arg.value == value),
                "missing {name}={value} for {target:?}: {:?}",
                err.args
            );
        }
    }
}

#[test]
fn native_int_widths_pass_every_target() {
    let mut types = TypeTable::new();
    let _ = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let _ = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    assert!(reject_non_native_int_type(&types, Target::MirClif).is_ok());
    assert!(reject_non_native_int_type(&types, Target::HirTypeScript).is_ok());
}

#[test]
fn clif_gate_rejects_packed_width_boundaries_with_type_and_target() {
    for (width, marker) in [
        (NumericWidth::UnsignedBits(1), "unsigned[1]"),
        (NumericWidth::UnsignedBits(63), "unsigned[63]"),
        (NumericWidth::SignedBits(2), "signed[2]"),
        (NumericWidth::SignedBits(63), "signed[63]"),
    ] {
        let mut types = TypeTable::new();
        let _ = types.sized_numeric(Primitive::Int, width);
        assert!(reject_non_native_int_type(&types, Target::MirMetal).is_ok());
        assert!(reject_non_native_int_type(&types, Target::MirStepper).is_ok());
        let err = reject_non_native_int_type(&types, Target::MirClif)
            .expect_err("CLIF must still reject authored packed widths");
        for (name, value) in [
            ("issue", "non_native_int_width_target_unsupported_not_yet"),
            ("type", marker),
            ("target", "clif"),
        ] {
            assert!(
                err.args
                    .iter()
                    .any(|arg| arg.name == name && arg.value == value),
                "missing {name}={value} for {marker}: {:?}",
                err.args
            );
        }
    }
}

#[test]
fn wide_int_gate_admits_host_all_and_rust_up_to_128_and_refuses_other_targets() {
    let mut i128_types = TypeTable::new();
    let _ = i128_types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128));

    for admitted in [
        Target::HirFaber,
        Target::HirFhir,
        Target::HirRust,
        Target::MirStepper,
        Target::MirClif,
    ] {
        assert!(
            reject_non_native_int_type(&i128_types, admitted).is_ok(),
            "expected {admitted:?} to admit i128"
        );
    }

    for refused in [
        Target::MirMetal,
        Target::HirTypeScript,
        Target::HirGo,
        Target::HirSwift,
        Target::HirPython,
        Target::HirC,
        Target::MirWasm,
    ] {
        let err = reject_non_native_int_type(&i128_types, refused)
            .expect_err("secondary/device target must refuse i128");
        assert!(
            err.args.iter().any(|arg| {
                arg.name == "issue" && arg.value == "wide_int_width_target_unsupported_not_yet"
            }),
            "unexpected args for {refused:?}: {:?}",
            err.args
        );
    }

    let mut u256_types = TypeTable::new();
    let _ = u256_types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(256));
    assert!(reject_non_native_int_type(&u256_types, Target::MirClif).is_ok());
    assert!(reject_non_native_int_type(&u256_types, Target::MirStepper).is_ok());
    assert!(reject_non_native_int_type(&u256_types, Target::HirFaber).is_ok());
    let rust_err = reject_non_native_int_type(&u256_types, Target::HirRust)
        .expect_err("HirRust must refuse >128-bit integer widths");
    assert!(
        rust_err.args.iter().any(|arg| {
            arg.name == "issue" && arg.value == "wide_int_width_target_unsupported_not_yet"
        }),
        "unexpected args for HirRust u256: {:?}",
        rust_err.args
    );
    let direct_wide_err = reject_wide_int_type(&u256_types, Target::HirRust)
        .expect_err("reject_wide_int_type must refuse HirRust u256");
    assert!(
        direct_wide_err.args.iter().any(|arg| {
            arg.name == "issue" && arg.value == "wide_int_width_target_unsupported_not_yet"
        }),
        "unexpected direct wide gate args for HirRust u256: {:?}",
        direct_wide_err.args
    );
}

#[test]
fn combined_gate_distinguishes_inferred_arithmetic_from_authored_wide_slots() {
    for (target, width, marker) in [
        (Target::HirGo, NumericWidth::SignedBits(128), "i128"),
        (Target::HirRust, NumericWidth::SignedBits(256), "i256"),
    ] {
        let mut types = TypeTable::new();
        types.inferred_int(width);
        assert!(
            reject_non_native_int_type(&types, target).is_ok(),
            "{target:?} must admit inferred {marker}"
        );

        types.sized_numeric(Primitive::Int, width);
        let err = reject_non_native_int_type(&types, target)
            .expect_err("the same width, authored, must be refused");
        for (name, value) in [
            ("issue", "wide_int_width_target_unsupported_not_yet"),
            ("type", marker),
            ("target", target.as_str()),
        ] {
            assert!(
                err.args
                    .iter()
                    .any(|arg| arg.name == name && arg.value == value),
                "missing {name}={value} for {target:?}: {:?}",
                err.args
            );
        }
    }
}

#[test]
fn native_only_refuses_inferred_wide_intermediates() {
    for width in [
        NumericWidth::SignedBits(128),
        NumericWidth::UnsignedBits(128),
    ] {
        let mut types = TypeTable::new();
        let _ = types.inferred_int(width);
        for target in [Target::MirWasm] {
            let err = reject_wide_int_type(&types, target)
                .expect_err("wide intermediate needs a carrier");
            assert!(err.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "wide_int_width_target_unsupported_not_yet"));
            assert!(
                err.args
                    .iter()
                    .any(|arg| arg.name == "target" && arg.value == target.as_str())
            );
        }
        assert!(reject_wide_int_type(&types, Target::HirRust).is_ok());
    }
}

#[test]
fn authored_wide_marker_takes_precedence_over_inferred_width() {
    let mut types = TypeTable::new();
    let _ = types.inferred_int(NumericWidth::SignedBits(128));
    let _ = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(128));
    let err = reject_wide_int_type(&types, Target::HirGo).expect_err("authored wide type");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "type" && arg.value == "u128")
    );
}

#[test]
fn checked_carrier_text_emitters_admit_inferred_wide_and_refuse_authored_wide() {
    for target in [
        Target::HirC,
        Target::HirGo,
        Target::HirPython,
        Target::HirSwift,
        Target::HirTypeScript,
    ] {
        let mut inferred = TypeTable::new();
        let _ = inferred.inferred_int(NumericWidth::SignedBits(128));
        assert!(
            reject_wide_int_type(&inferred, target).is_ok(),
            "{target:?} lowers inferred wide intermediates in its checked native carrier"
        );

        let mut authored = TypeTable::new();
        let _ = authored.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128));
        let err = reject_wide_int_type(&authored, target)
            .expect_err("an authored wide slot has no carrier");
        assert!(
            err.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "wide_int_width_target_unsupported_not_yet")
        );
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "target" && arg.value == target.as_str())
        );
    }
}

#[test]
fn rust_wide_gate_prefers_authored_over_inferred_marker() {
    let mut types = TypeTable::new();
    types.inferred_int(NumericWidth::SignedBits(256));
    types.inferred_int(NumericWidth::UnsignedBits(256));
    types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128));
    types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(256));
    let err = reject_wide_int_type(&types, Target::HirRust).unwrap_err();
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "type" && arg.value == "u256")
    );
    let mut inferred = TypeTable::new();
    inferred.inferred_int(NumericWidth::SignedBits(256));
    assert!(reject_wide_int_type(&inferred, Target::HirRust).is_ok());
}

#[test]
fn checked_carrier_text_emitters_admit_inferred_over_128() {
    let mut types = TypeTable::new();
    types.inferred_int(NumericWidth::SignedBits(256));
    for target in [
        Target::HirGo,
        Target::HirC,
        Target::HirSwift,
        Target::HirPython,
        Target::HirTypeScript,
    ] {
        assert!(reject_wide_int_type(&types, target).is_ok(), "{target:?}");
    }
}
