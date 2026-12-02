use super::reject_param_decimal_type;
use radix_target::Target;
use radix_types::{NumericWidth, Primitive, TypeTable};

#[test]
fn param_decimal_gate_admits_format_aware_targets_and_refuses_source_emitters() {
    let mut types = TypeTable::new();
    let dec_currency = NumericWidth::decimal_bits(64, 2).expect("decimal[2]");
    let _ = types.sized_numeric(Primitive::Int, dec_currency);

    for admitted in [
        Target::HirFaber,
        Target::HirFhir,
        Target::MirClif,
        Target::MirStepper,
        Target::MirFmir,
        Target::MirFmirBinary,
    ] {
        assert!(
            reject_param_decimal_type(&types, admitted).is_ok(),
            "{admitted:?} should admit decimal[2]"
        );
    }

    for refused in [
        Target::HirRust,
        Target::HirTypeScript,
        Target::HirGo,
        Target::HirPython,
        Target::HirSwift,
        Target::HirC,
        Target::MirWasm,
    ] {
        let err = reject_param_decimal_type(&types, refused)
            .expect_err("source emitters should refuse non-d64 parameterized decimals");
        assert!(
            err.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "param_decimal_width_target_unsupported_not_yet"),
            "expected structured refusal issue for {refused:?}, got {:?}",
            err.args
        );
    }
}

#[test]
fn param_decimal_gate_passes_canonical_d64_on_all_targets() {
    let mut types = TypeTable::new();
    let d64 = NumericWidth::decimal_bits(64, 8).expect("d64");
    assert_eq!(d64, NumericWidth::D64);
    let _ = types.sized_numeric(Primitive::Int, d64);
    let _ = types.primitive(Primitive::Decimal);

    assert!(reject_param_decimal_type(&types, Target::HirGo).is_ok());
    assert!(reject_param_decimal_type(&types, Target::HirRust).is_ok());
    assert!(reject_param_decimal_type(&types, Target::MirWasm).is_ok());
}
