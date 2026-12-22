//! Size-type Z3 law 1: a value parameter's name in a signature param/return
//! figura is a remote binding (the evidence crosses through the value slot)
//! and is refused with a did-you-mean at the typecheck.
//!
//! Law text: `design topic: size-type`, Proposal row "signature
//! param/return term" and Z3 done-when 3 (`fn f(int n, tf32[n] x)` and
//! `→ tf32[h, w]` over `int` parameters).

use crate::locale::LocalePack;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn analyze(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed English locale pack"),
    );
    analyze_source_with_config(source, config)
}

/// Structured facts only: diagnostic identity plus the did-you-mean argument.
fn diagnostic_args(result: &AnalyzedFixture, id: DiagnosticId, arg: &str) -> Vec<String> {
    result
        .result
        .diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(id))
        .filter_map(|diag| {
            diag.args
                .iter()
                .find(|candidate| candidate.name == arg)
                .map(|candidate| candidate.value.clone())
        })
        .collect()
}

#[test]
fn signature_param_value_name_extent_is_refused_with_did_you_mean() {
    let result = analyze("fn f(signed n, tf32[n] x) → signed { return 1 }\nmain {}\n");
    assert!(result.is_err(), "remote value binding must refuse");
    assert_eq!(
        diagnostic_args(&result, DiagnosticId::SignatureExtentBareValueName, "param"),
        vec!["n".to_owned()],
        "{:?}",
        result.err()
    );
}

#[test]
fn signature_return_value_name_extents_are_refused_with_did_you_mean() {
    // g14 as originally written: the return figura names the int parameters.
    let result =
        analyze("fn make(signed h, signed w) → tf32[h, w] { return tf32[2, 3] {} }\nmain {}\n");
    assert!(result.is_err(), "remote return binding must refuse");
    let names = diagnostic_args(&result, DiagnosticId::SignatureExtentBareValueName, "param");
    assert!(
        names.contains(&"h".to_owned()) && names.contains(&"w".to_owned()),
        "did-you-mean must name each value parameter: {names:?}"
    );
}

#[test]
fn value_param_name_in_param_and_return_is_reported_per_function() {
    let result = analyze("fn f(signed n, tf32[n] x) → tf32[n] { return x }\nmain {}\n");
    assert!(result.is_err());
    // One refusal per figura position (the parameter term and the return
    // term), each naming the value parameter.
    assert_eq!(
        diagnostic_args(&result, DiagnosticId::SignatureExtentBareValueName, "param"),
        vec!["n".to_owned(), "n".to_owned()],
        "{:?}",
        result.err()
    );
}

#[test]
fn generic_kernel_max_from_a_potentially_empty_shape_is_nullable() {
    // g10's form: size-typed generics over tensor parameters at a kernel.
    let source = r#"@ kernel
fn mx<size H, size W>(tensor<f32, [H, W]> a, mut tensor<f32, [1]> out) → void {
    out[[0]] ← reduce via max from a at [i, j] thread lane let c { return c }
}
main {}
"#;
    let result = analyze(source);
    assert!(
        result
            .err()
            .is_some_and(|errors| errors.iter().any(|error| {
                error.diagnostic_id
                    == Some(
                        radix_diagnostics::DiagnosticId::ReductionNullableResultRequiresCoalesce,
                    )
            })),
        "generic shape extents do not prove the maximum source non-empty"
    );
}
