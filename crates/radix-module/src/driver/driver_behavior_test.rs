//! Behavioural coverage for driver entrypoints and fail-closed target routes.

use super::{Config, DiagnosticPolicy, ModuleCompileRequest, Session, compile, compile_analyzed};
use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticId, Severity};
use crate::test_support::diagnostic_arg_eq;

#[test]
fn compile_refuses_routes_owned_by_package_or_artifact_workflows() {
    let refused_targets = [
        (Target::MirStepper, "stepper_not_codegen_target"),
        (Target::MirScena, "package_artifact_route_required"),
        (Target::HirFhir, "fhir_serialization_dispatch_only"),
    ];

    for (target, issue) in refused_targets {
        let session = Session::new(Config::default().with_latin_locale().with_target(target));
        let result = compile(
            &session,
            "route.fab",
            "functio septem() → numerus { redde 7 }",
            ModuleCompileRequest::default(),
        );

        assert!(
            result.output.is_none(),
            "{target} must not emit through the ordinary compile route"
        );
        assert!(
            result.diagnostics.iter().any(|diagnostic| {
                diagnostic.diagnostic_id == Some(DiagnosticId::CodegenSourceReemissionFailed)
                    && diagnostic_arg_eq(diagnostic, "issue", issue)
            }),
            "{target} must report its route refusal ({issue}): {:?}",
            result
                .diagnostics
                .iter()
                .map(|d| (d.diagnostic_id, d.args.clone()))
                .collect::<Vec<_>>(),
        );
    }
}

#[test]
fn wasm_cli_codegen_refuses_class_collection_keys_by_name() {
    let source = r#"
class Key { let string name }
main {
    mut map<Key, int> values ← empty
    values.put(Key { name = "a" }, 1)
    print values.get(Key { name = "a" })
}
"#;
    let session = Session::new(Config::default().with_target(Target::MirWasm));
    let result = compile(&session, "class-key.fab", source, ModuleCompileRequest::default());

    assert!(result.output.is_none(), "Wasm CLI codegen must refuse unsupported genus keys");
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)
                && diagnostic_arg_eq(diagnostic, "issue", "wasm_genus_collection_key_unsupported_not_yet")
        }),
        "Wasm must name its class-key gap: {:?}",
        result
            .diagnostics
            .iter()
            .map(|diagnostic| (diagnostic.diagnostic_id, diagnostic.args.clone()))
            .collect::<Vec<_>>(),
    );
}

#[test]
fn wasm_file_compile_refuses_class_collection_keys_by_name() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/tabula/class-map-key.fab");
    let compiler = crate::Compiler::new(Config::default().with_target(Target::MirWasm));
    let result = compiler.compile(&path);

    assert!(result.output.is_none(), "Wasm file compile must refuse unsupported genus keys");
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)
                && diagnostic_arg_eq(diagnostic, "issue", "wasm_genus_collection_key_unsupported_not_yet")
        }),
        "Wasm file compile must name its class-key gap: {:?}",
        result
            .diagnostics
            .iter()
            .map(|diagnostic| (diagnostic.diagnostic_id, diagnostic.args.clone()))
            .collect::<Vec<_>>(),
    );
}

#[cfg(feature = "mir-wasm")]
#[test]
fn wasm_unpromoted_unnecessary_cast_warning_does_not_block_output() {
    let source = r#"
main {
    let _ value ← 42.145 ∷ f64 ≅ 42.0 ∷ f64
    print value
}
"#;
    let session = Session::new(Config::default().with_target(Target::MirWasm));
    let result = compile(&session, "wasm-warning.fab", source, ModuleCompileRequest::default());

    assert!(
        result.output.is_some(),
        "an unpromoted lint warning must not block Wasm output: {:?}",
        result.diagnostics
    );
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::WarnUnnecessaryCast005)
                && diagnostic.severity == Severity::Warning
        }),
        "the redundant casts should remain visible as warnings: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .all(|diagnostic| !diagnostic.is_error())
    );
}

#[test]
fn compile_analyzed_promotes_denied_warning_before_codegen() {
    let analysis_session = Session::new(Config::default().with_latin_locale());
    let source = "functio septem() → numerus { redde 7 }";
    let mut analyzed = super::analyze_source(&analysis_session, "denied.fab", source, super::AnalyzeRequest::default())
        .expect("source analysis");
    analyzed
        .diagnostics
        .push(Diagnostic::from_id(DiagnosticId::WarnUnusedVariable001, "unused binding"));

    let compile_session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_diagnostic_policy(DiagnosticPolicy::default().with_deny(DiagnosticId::WarnUnusedVariable001.code())),
    );
    let result = compile_analyzed(&compile_session, "denied.fab", source, analyzed);

    assert!(result.output.is_none(), "a promoted analysis warning must stop code generation");
    let denied = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::WarnUnusedVariable001))
        .expect("the denied warning remains in the result");
    assert_eq!(denied.severity, Severity::Error);
}

#[test]
fn diagnostic_line_adjustment_uses_only_complete_utf8_prefixes() {
    let mut diagnostic = Diagnostic::error("failure");
    diagnostic.line = Some(2);
    super::adjust_diagnostic_lines_for_body(std::slice::from_mut(&mut diagnostic), "+++\nlocale = 'la'\n+++\nbody", 22);
    assert_eq!(diagnostic.line, Some(5));

    // An offset into a multibyte code point is not a valid source boundary;
    // the diagnostic remains unchanged rather than being assigned a false line.
    let mut invalid_boundary = Diagnostic::error("failure");
    invalid_boundary.line = Some(2);
    super::adjust_diagnostic_lines_for_body(std::slice::from_mut(&mut invalid_boundary), "é\nbody", 1);
    assert_eq!(invalid_boundary.line, Some(2));
}

#[cfg(feature = "mir-clif")]
#[test]
fn source_math_refusal_no_route_diagnostic_preserves_operation() {
    use super::{AnalyzeRequest, analyze_source, clif_codegen_error, compile_codegen_error};
    use crate::diagnostics::DiagnosticPhase;
    use crate::mir::{MirLoweringOptions, lower_analyzed_unit};

    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    for method in ["exp2", "log2", "expm1", "log1p", "hypot", "atan2"] {
        let argument = if matches!(method, "hypot" | "atan2") { "x" } else { "" };
        let source = format!(
            "fn probe(tf32[3] x) → tf32[3] {{ return x.{method}({argument}) }}\nmain {{ let tf32[3] x ← tf32[3] {{}} let tf32[3] y ← probe(x) print y.flatten() }}\n"
        );
        let analysis = analyze_source(&session, "probe.fab", &source, AnalyzeRequest::default()).unwrap();
        let error = {
            let unit = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default()).unwrap();
            radix_mir_clif::emit_object(&unit.validated, &unit.interner)
                .err()
                .expect("no route must refuse")
        };
        let result = compile_codegen_error(analysis, "probe.fab", &source, clif_codegen_error(error).into());
        assert!(result.output.is_none());
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.phase == DiagnosticPhase::Codegen
                    && d.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)
                    && d.code == Some("E1765")
                    && d.args
                        .iter()
                        .any(|a| a.name == "category" && a.value == "clif-policy")
                    && d.args.iter().any(|a| a.name == "detail"
                        && a.value
                            .split(", ")
                            .any(|v| v == format!("runtime call tensor {method}")))),
            "{method}: {:?}",
            result.diagnostics
        );
    }
}
