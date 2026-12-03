use super::reject_complex_type;
use radix_target::Target;
use radix_types::{FloatFormat, NumericWidth, Primitive, Type, TypeTable};

#[test]
fn complex_gate_admits_supported_targets_and_refuses_others() {
    let mut types = TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    types.complex(f32_ty);

    for admitted in [
        Target::HirFaber,
        Target::HirFhir,
        Target::MirClif,
        Target::MirStepper,
    ] {
        assert!(
            reject_complex_type(&types, admitted).is_ok(),
            "{admitted:?} should admit complex types"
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
        let err = reject_complex_type(&types, refused)
            .expect_err(&format!("{refused:?} should refuse cf32"));
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "issue"
                    && arg.value == "complex_type_target_unsupported_not_yet"),
            "unexpected args for {refused:?}: {:?}",
            err.args
        );
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "type" && arg.value == "cf32"),
            "unexpected type arg for {refused:?}: {:?}",
            err.args
        );
    }
}

#[test]
fn complex_gate_formats_param_float_component_in_diagnostic() {
    let mut types = TypeTable::new();
    let e4m3 = FloatFormat::new(true, 4, 3).expect("e4m3");
    let elem = types.intern(Type::SizedNumeric(
        Primitive::Float,
        NumericWidth::FloatBits(e4m3),
    ));
    types.complex(elem);

    let err = reject_complex_type(&types, Target::HirRust).expect_err("rust should refuse");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "type" && arg.value == "complex<float[4, 3]>"),
        "unexpected type arg: {:?}",
        err.args
    );

    // Combined preflight must report the complex-type refusal before parameterized-float refusal.
    for target in [Target::HirRust, Target::HirGo, Target::MirWasm] {
        let combined = crate::reject_unlowered_value_types(&types, target)
            .expect_err(&format!("{target:?} should refuse complex<float[4, 3]>"));
        assert!(
            combined
                .args
                .iter()
                .any(|arg| arg.name == "issue"
                    && arg.value == "complex_type_target_unsupported_not_yet"),
            "expected complex refusal before param-float refusal for {target:?}, got {:?}",
            combined.args
        );
    }
}

#[test]
fn complex_gate_formats_symbolic_integer_components() {
    for (signed, expected) in [
        (true, "complex<signed[W]>"),
        (false, "complex<unsigned[W]>"),
    ] {
        let mut types = TypeTable::new();
        let width = types.intern_index(radix_types::IndexExpr::Param(radix_lexer::Symbol(0)));
        let elem = if signed {
            types.symbolic_signed(width)
        } else {
            types.symbolic_unsigned(width)
        };
        types.complex(elem);
        let err = reject_complex_type(&types, Target::HirRust).expect_err("rust refuses complex");
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "type" && arg.value == expected)
        );
        assert!(crate::param_float_gate::reject_param_float_type(&types, Target::HirRust).is_ok());
    }
}
