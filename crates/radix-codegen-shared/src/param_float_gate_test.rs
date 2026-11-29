use super::reject_param_float_type;
use radix_target::Target;
use radix_types::{FloatFormat, NumericWidth, Primitive, Type, TypeTable};

#[test]
fn param_float_gate_admits_format_aware_targets_and_refuses_source_emitters() {
    let mut types = TypeTable::new();
    let e4m3 = FloatFormat::new(true, 4, 3).expect("e4m3");
    types.intern(Type::SizedNumeric(
        Primitive::Fractus,
        NumericWidth::FloatBits(e4m3),
    ));

    for admitted in [
        Target::HirFaber,
        Target::HirFhir,
        Target::MirClif,
        Target::MirStepper,
        Target::MirFmir,
        Target::MirFmirBinary,
    ] {
        assert!(
            reject_param_float_type(&types, admitted).is_ok(),
            "{admitted:?} should admit parameterized floats"
        );
    }

    for refused in [
        Target::HirGo,
        Target::HirRust,
        Target::HirTypeScript,
        Target::HirPython,
        Target::HirSwift,
        Target::HirC,
        Target::MirWasm,
        Target::MirWgsl,
    ] {
        let err = reject_param_float_type(&types, refused)
            .expect_err(&format!("{refused:?} should refuse float[4, 3]"));
        assert!(
            err.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "param_float_width_target_unsupported_not_yet"),
            "unexpected args for {refused:?}: {:?}",
            err.args
        );
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "type" && arg.value == "float[4, 3]"),
            "unexpected type arg for {refused:?}: {:?}",
            err.args
        );
    }
}

#[test]
fn param_float_gate_passes_canonical_standard_floats_on_all_targets() {
    let mut types = TypeTable::new();
    for width in [
        NumericWidth::F16,
        NumericWidth::BF16,
        NumericWidth::F32,
        NumericWidth::F64,
    ] {
        types.intern(Type::SizedNumeric(Primitive::Fractus, width));
    }
    assert!(reject_param_float_type(&types, Target::HirGo).is_ok());
    assert!(reject_param_float_type(&types, Target::HirRust).is_ok());
    assert!(reject_param_float_type(&types, Target::MirWasm).is_ok());
}
