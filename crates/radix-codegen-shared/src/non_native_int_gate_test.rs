use super::reject_non_native_int_type;
use radix_target::Target;
use radix_types::{NumericWidth, Primitive, TypeTable};

#[test]
fn admits_non_native_int_on_faber_fhir_rust_and_mir_execution_and_rejects_other_targets() {
    let mut types = TypeTable::new();
    let _ = types.sized_numeric(Primitive::Numerus, NumericWidth::UnsignedBits(6));

    assert!(reject_non_native_int_type(&types, Target::HirFaber).is_ok());
    assert!(reject_non_native_int_type(&types, Target::HirFhir).is_ok());
    assert!(reject_non_native_int_type(&types, Target::HirRust).is_ok());
    // Phase 2 wave 2 (#2666): the interpreter and the FMIR package images carry
    // the widths end to end.
    assert!(reject_non_native_int_type(&types, Target::MirStepper).is_ok());
    assert!(reject_non_native_int_type(&types, Target::MirFmir).is_ok());
    assert!(reject_non_native_int_type(&types, Target::MirFmirBinary).is_ok());

    for target in [
        Target::MirClif,
        Target::MirMetal,
        Target::HirTypeScript,
        Target::HirGo,
        Target::HirSwift,
        Target::HirPython,
        Target::HirC,
        Target::HirHaskell,
        Target::MirWasm,
    ] {
        let err = reject_non_native_int_type(&types, target)
            .expect_err("target must reject non-native int width");
        for (name, value) in [
            (
                "issue",
                "non_native_int_width_target_unsupported_not_yet".to_owned(),
            ),
            ("type", "u6".to_owned()),
            ("target", format!("{target:?}")),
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
    let _ = types.sized_numeric(Primitive::Numerus, NumericWidth::I8);
    let _ = types.sized_numeric(Primitive::Numerus, NumericWidth::U32);
    assert!(reject_non_native_int_type(&types, Target::MirClif).is_ok());
    assert!(reject_non_native_int_type(&types, Target::HirTypeScript).is_ok());
}

#[test]
fn clif_gate_rejects_packed_width_boundaries_with_type_and_target() {
    for (width, marker) in [
        (NumericWidth::UnsignedBits(1), "u1"),
        (NumericWidth::UnsignedBits(63), "u63"),
        (NumericWidth::SignedBits(2), "i2"),
        (NumericWidth::SignedBits(63), "i63"),
    ] {
        let mut types = TypeTable::new();
        let _ = types.sized_numeric(Primitive::Numerus, width);
        let err = reject_non_native_int_type(&types, Target::MirClif)
            .expect_err("CLIF must still reject authored packed widths");
        for (name, value) in [
            ("issue", "non_native_int_width_target_unsupported_not_yet"),
            ("type", marker),
            ("target", "MirClif"),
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
