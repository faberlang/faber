//! Retirement diagnostics preserve the complex constructor head and recover once.
use crate::test_support::parse_program_la;
use radix_diagnostics::DiagnosticId;

#[test]
fn complex_constructor_retired_calls() {
    for head in ["cf32", "cf64", "complexus<f32>", "complexus<T>"] {
        let source = format!("sit _ z ← {head}(1.0, 2.0)");
        let result = parse_program_la(&source);
        assert_eq!(result.errors.len(), 1, "{source}: {:?}", result.errors);
        let error = &result.errors[0];
        assert_eq!(
            error.diagnostic_id,
            Some(DiagnosticId::ComplexCallConstructorRetired)
        );
        for (key, value) in [
            ("issue", "complex_call_constructor_retired".to_owned()),
            ("form", format!("{head}(re, im)")),
            ("replacement", format!("{head} {{ re ← …, im ← … }}")),
        ] {
            assert!(
                error.args.iter().any(|a| a.name == key && a.value == value),
                "{source}: {:?}",
                error.args
            );
        }
    }
}

#[test]
fn complex_constructor_retired_does_not_affect_braces_or_ascription() {
    for expr in [
        "cf32 { re ← 1.0, im ← 2.0 }",
        "cf32 {}",
        "cf32 { re ← 1.0 } ex z",
        "complexus<T> { re ← 1.0 }",
        "iuncta<f32, f32> [1.0, 2.0] ∷ cf32",
    ] {
        let source = format!("sit _ z ← {expr}");
        let result = parse_program_la(&source);
        assert!(result.success(), "{source}: {:?}", result.errors);
    }
}

#[test]
fn complex_constructor_retired_each_site_once() {
    let result = parse_program_la(
        "incipit { sit _ a ← cf32(1.0, 2.0)
 sit _ b ← cf64(3.0, 4.0) }",
    );
    assert_eq!(result.errors.len(), 2, "{:?}", result.errors);
    assert!(
        result
            .errors
            .iter()
            .all(|error| error.diagnostic_id == Some(DiagnosticId::ComplexCallConstructorRetired))
    );
    assert_ne!(result.errors[0].span, result.errors[1].span);
}
