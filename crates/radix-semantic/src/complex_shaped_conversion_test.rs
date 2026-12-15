#![cfg(feature = "private-tests")]
//! Complex shaped conversion admission and localized corpus diagnostics.

use crate::test_support::analyze_source_la;
use radix_diagnostics::DiagnosticId;

fn shaped_errors(source: &str) -> Vec<DiagnosticId> {
    analyze_source_la(source)
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .filter_map(|d| d.diagnostic_id)
        .collect()
}

#[test]
fn shaped_conversion_complex_pairs_and_invalid_shapes() {
    for (from, to) in [
        ("cf32", "cf64"),
        ("cf64", "cf32"),
        ("complexus<f16>", "complexus<fractus[4, 3]>"),
    ] {
        let source = format!(
            "functio probe(tensor<{from}, [2, 3]> x) → tensor<{to}, [2, 3]> {{ redde x ↠ {to} }}"
        );
        assert_eq!(shaped_errors(&source), [], "{source}");
        let bad_shape = format!(
            "functio probe(tensor<{from}, [2, 3]> x) → tensor<{to}, [3, 2]> {{ sit tensor<{to}, [3, 2]> y ↞ x\n redde y }}"
        );
        assert!(
            shaped_errors(&bad_shape).contains(&DiagnosticId::ShapedConversionShapeMismatch),
            "{bad_shape}"
        );
    }
    let mixed = "functio probe(tensor<cf32, [2]> x) → tensor<f64, [2]> { redde x ↠ f64 }";
    assert!(shaped_errors(mixed).contains(&DiagnosticId::ShapedConversionOperandInvalid));
}

#[test]
fn complex_latin_corpus_expressions_and_diagnostics_analyze() {
    let path = "../../corpus/behavior/complex/";
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    for case in [
        "latin-mixed-imaginary",
        "latin-shaped-casts",
        "latin-reject-positional",
        "latin-reject-component",
    ] {
        let fixture = std::fs::read_to_string(root.join(case).join("main.fab")).unwrap();
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("+++ text stdout")
            .next()
            .unwrap();
        let mut source_without_console = String::new();
        for (i, line) in source.lines().enumerate() {
            if line.starts_with("importa ") {
                continue;
            }
            if let Some(expr) = line.trim().strip_prefix("console.out ⇇ \"§\\n\"") {
                source_without_console.push_str(&format!("sit _ result{i} ← {expr}\n"));
            } else {
                source_without_console.push_str(line);
                source_without_console.push('\n');
            }
        }
        let errors = shaped_errors(&source_without_console);
        match case {
            "latin-reject-positional" => assert!(
                errors.contains(&DiagnosticId::ComplexCallConstructorRetired),
                "{errors:?}"
            ),
            "latin-reject-component" => assert!(
                errors.contains(&DiagnosticId::ComplexComponentNotBinaryFloat),
                "{errors:?}"
            ),
            _ => assert!(errors.is_empty(), "{case}: {errors:?}"),
        }
    }
}

#[test]
fn complex_shaped_casts_reject_policy_and_kernel_routes() {
    let policy = "functio cast(tensor<cf32, [2]> x) → tensor<cf64, [2]> { redde x ↠ cf64 via le }";
    assert!(
        shaped_errors(policy).contains(&DiagnosticId::ComplexViaNotAllowed),
        "{:?}",
        shaped_errors(policy)
    );
    let kernel = "nucleum cast(tensor<cf32, [2]> x) → tensor<cf64, [2]> { redde x ↠ cf64 }";
    assert!(shaped_errors(kernel).contains(&DiagnosticId::ShapedConversionExecutionUnsupported));
}

#[test]
fn complex_shaped_cast_corpus_expressions_analyze_in_english() {
    for fixture in [
        include_str!("../../../corpus/behavior/complex/shaped-casts/main.fab"),
        include_str!("../../../corpus/behavior/complex/shaped-register-casts/main.fab"),
    ] {
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("+++ text stdout")
            .next()
            .unwrap();
        let mut isolated = String::new();
        for (i, line) in source.lines().enumerate() {
            if line.starts_with("import ") {
                continue;
            }
            if let Some(expr) = line.trim().strip_prefix("console.out ⇇ \"§\\n\"") {
                isolated.push_str(&format!("let _ result{i} ← {expr}\n"));
            } else {
                isolated.push_str(line);
                isolated.push('\n');
            }
        }
        let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
        let pack =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locale/en/pack.toml");
        config.locale_pack = Some(crate::locale::LocalePack::from_toml_path(pack).unwrap());
        let result = crate::test_support::analyze_source_with_config(&isolated, config).result;
        assert!(result.success(), "{:?}", result.diagnostics);
    }
}
