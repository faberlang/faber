//! The deprecated I/O advisory (W0064) never stands in for a real refusal on the
//! Rust target. The two reference cases the corpus sweep reported at `a88e327b97`
//! analyze cleanly (the CLI exemplar and the console-sink field-map exemplar), the
//! deprecated `print` spelling carries W0064 as `Info`, and only an explicit
//! denial promotes it. Rust emission is served by the external `faber-emit-rust`
//! plugin, so after a clean analysis the one error an in-tree Rust compile
//! reports is the named target-unavailable refusal in the codegen phase.

use super::{Config, DiagnosticPolicy};
use crate::Target;
use crate::diagnostics::{DiagnosticId, DiagnosticPhase, Severity};

fn analyze_on_rust(path: &std::path::Path, policy: DiagnosticPolicy) -> crate::CompileResult {
    let base = Config::default()
        .with_dev_locale_root()
        .with_target(Target::HirRust)
        .with_diagnostic_policy(policy);
    crate::program::compile_cli_input_with_locale_pack(
        &[path.display().to_string()],
        false,
        Target::HirRust,
        None,
        crate::codegen::OutputMode::Application,
        None,
        Some(&base),
    )
}

fn reference_case(relative: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference")
        .join(relative)
}

fn write_source(name: &str, body: &str) -> tempfile::NamedTempFile {
    let file = tempfile::Builder::new()
        .prefix(name)
        .suffix(".fab")
        .tempfile()
        .expect("temp source");
    std::fs::write(file.path(), body).expect("write source");
    file
}

fn deprecated_advisories(result: &crate::CompileResult) -> Vec<&crate::diagnostics::Diagnostic> {
    result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::IoFormDeprecated))
        .collect()
}

/// The unit's analysis is clean on the Rust target: no W0064, and every error is
/// the in-tree target-unavailable refusal (E1763, codegen phase), never an
/// analysis diagnostic.
fn assert_clean_rust_analysis(result: &crate::CompileResult, label: &str) {
    assert!(result.output.is_none(), "{label}");
    for diagnostic in &result.diagnostics {
        assert_ne!(
            diagnostic.diagnostic_id,
            Some(DiagnosticId::IoFormDeprecated),
            "{label}: {:?}",
            result.diagnostics
        );
        if diagnostic.is_error() {
            assert_eq!(
                diagnostic.diagnostic_id,
                Some(DiagnosticId::CodegenTargetUnavailable),
                "{label}: {:?}",
                result.diagnostics
            );
            assert_eq!(diagnostic.phase, DiagnosticPhase::Codegen, "{label}: {:?}", result.diagnostics);
        }
    }
}

/// The CLI reference exemplar (`check_only`) analyzes cleanly on the Rust target:
/// its `console.out ⇇` writes are the sink spelling, so W0064 never accompanies it.
#[test]
fn cli_reference_case_analysis_is_clean_on_rust() {
    let result = analyze_on_rust(&reference_case("annotation/cli/cli.fab"), DiagnosticPolicy::default());
    assert_clean_rust_analysis(&result, "cli.fab");
}

/// The field-map reference exemplar (expected stdout) is written with a console
/// sink, so its Rust analysis reports no W0064; the only error is the named
/// target-unavailable refusal, which the Rust corpus lane judges `refused`.
#[test]
fn field_map_reference_case_analysis_is_clean_on_rust() {
    let result = analyze_on_rust(&reference_case("feature/field-map/identity.fab"), DiagnosticPolicy::default());
    assert_clean_rust_analysis(&result, "identity.fab");
}

/// W0064 is advisory: the deprecated `print` spelling of the field-map shape
/// carries it as `Info` and is never the reason the unit is rejected. Only the
/// explicit denials promote the same diagnostic to an error.
#[test]
fn deprecated_io_advisory_does_not_reject_a_valid_rust_unit() {
    let source = write_source(
        "advisory",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn copy(record<a: signed, b: int> r) → record<a: signed, b: int> {\n    return map from r let x { return x }\n}\n\nmain {\n    let record<a: signed, b: int> r ← record<a: signed, b: int> { a = 1, b = 2 }\n    print copy(r)\n}\n",
    );
    let result = analyze_on_rust(source.path(), DiagnosticPolicy::default());
    let [advisory] = deprecated_advisories(&result)[..] else {
        panic!("one I/O deprecation: {:?}", result.diagnostics)
    };
    assert_eq!(advisory.severity, Severity::Info);
    for diagnostic in &result.diagnostics {
        if diagnostic.is_error() {
            assert_eq!(
                diagnostic.diagnostic_id,
                Some(DiagnosticId::CodegenTargetUnavailable),
                "{:?}",
                result.diagnostics
            );
        }
    }
    for policy in [
        DiagnosticPolicy::deny_deprecated(),
        DiagnosticPolicy::default().with_deny("W0064"),
    ] {
        let denied = analyze_on_rust(source.path(), policy);
        assert!(denied.output.is_none());
        assert!(
            denied.diagnostics.iter().any(|diagnostic| {
                diagnostic.diagnostic_id == Some(DiagnosticId::IoFormDeprecated)
                    && diagnostic.severity == Severity::Error
            }),
            "{:?}",
            denied.diagnostics
        );
    }
}

/// A genuine analysis error stays an error with W0064 beside it: the advisory is
/// `Info` and the error is the analysis diagnostic, never the deprecation.
#[test]
fn deprecated_io_advisory_leaves_a_genuine_analysis_error_an_error() {
    let source = write_source(
        "genuine",
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    print missing\n}\n",
    );
    let result = analyze_on_rust(source.path(), DiagnosticPolicy::default());
    assert!(result.output.is_none());
    let advisory = deprecated_advisories(&result);
    if let [advisory] = advisory[..] {
        assert_eq!(advisory.severity, Severity::Info);
    }
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error()
                && !matches!(
                    diagnostic.diagnostic_id,
                    Some(DiagnosticId::IoFormDeprecated | DiagnosticId::CodegenTargetUnavailable)
                )
        }),
        "{:?}",
        result.diagnostics
    );
}
