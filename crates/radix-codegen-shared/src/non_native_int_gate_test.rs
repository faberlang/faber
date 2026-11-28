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
    ] {
        let err = reject_non_native_int_type(&types, target)
            .expect_err("target must reject non-native int width");
        assert!(
            err.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "non_native_int_width_target_unsupported_not_yet"),
            "unexpected args for {target:?}: {:?}",
            err.args
        );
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
