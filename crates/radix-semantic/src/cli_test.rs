//! Mounted command modules report each CLI validation error once.

use super::{CliAnalysis, analyze_mounted_module};
use radix_diagnostics::DiagnosticId;
use radix_parser::parse;

fn analyze_mounted(source: &str, prefix: &[&str]) -> CliAnalysis {
    let parsed = parse(crate::test_support::lex_latin(source));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let prefix: Vec<String> = prefix.iter().map(|part| (*part).to_owned()).collect();
    analyze_mounted_module(
        parsed.program.as_ref().expect("program"),
        &parsed.interner,
        &prefix,
    )
}

fn diagnostic_ids(analysis: &CliAnalysis) -> Vec<DiagnosticId> {
    analysis
        .errors
        .iter()
        .filter_map(|err| err.diagnostic_id)
        .collect()
}

#[test]
fn mounted_duplicate_short_flag_is_reported_once() {
    let analysis = analyze_mounted(
        r#"
@ imperium "jobs"
@ optio left brevis "x"
@ optio right brevis "x"
functio jobs() argumenta args {}
"#,
        &["tool"],
    );

    let found = diagnostic_ids(&analysis);
    assert_eq!(
        found
            .iter()
            .filter(|id| **id == DiagnosticId::DuplicateShortFlag)
            .count(),
        1,
        "{found:?}"
    );
}

#[test]
fn mounted_duplicate_binding_is_reported_once() {
    let analysis = analyze_mounted(
        r#"
@ imperium "jobs"
@ optio same longum "left"
@ optio same longum "right"
functio jobs() argumenta args {}
"#,
        &["tool"],
    );

    let found = diagnostic_ids(&analysis);
    assert_eq!(
        found
            .iter()
            .filter(|id| **id == DiagnosticId::DuplicateBinding)
            .count(),
        1,
        "{found:?}"
    );
}

#[test]
fn mounted_alias_path_is_still_rejected_before_prefixing() {
    let analysis = analyze_mounted(
        r#"
@ imperium "jobs"
@ alias "a/b"
functio jobs() argumenta args {}
"#,
        &["tool"],
    );

    assert!(
        diagnostic_ids(&analysis).contains(&DiagnosticId::InvalidCommandAlias),
        "{:?}",
        diagnostic_ids(&analysis)
    );
}

#[test]
fn braced_and_sugar_boolean_options_both_lower_as_flags() {
    let analysis = analyze_mounted(
        r#"
@ imperium "jobs"
@ optio { binding = braced, longum = "braced", typus = bivalens }
@ optio sugar longum "sugar" typus bivalens
functio jobs() argumenta args {}
"#,
        &["tool"],
    );

    assert!(analysis.errors.is_empty(), "{:?}", analysis.errors);
    let program = analysis.program.as_ref().expect("program");
    let options = &program.commands[0].options;
    assert_eq!(options.len(), 2, "{options:?}");
    for option in options {
        assert!(option.flag, "{} did not lower as a flag", option.binding);
    }
}

#[test]
fn cli_mode_marker_on_braced_option_type_is_unsupported_type_shape() {
    let analysis = analyze_mounted(
        r#"
@ imperium "jobs"
@ optio { binding = braced, longum = "braced", typus = de bivalens }
functio jobs() argumenta args {}
"#,
        &["tool"],
    );

    let found = diagnostic_ids(&analysis);
    assert!(
        found.contains(&DiagnosticId::UnsupportedTypeShape),
        "{found:?}"
    );
}

#[test]
fn cli_mode_marker_on_sugar_option_type_is_unsupported_type_shape() {
    let analysis = analyze_mounted(
        r#"
@ imperium "jobs"
@ optio sugar longum "sugar" typus de bivalens
functio jobs() argumenta args {}
"#,
        &["tool"],
    );

    let found = diagnostic_ids(&analysis);
    assert!(
        found.contains(&DiagnosticId::UnsupportedTypeShape),
        "{found:?}"
    );
}
