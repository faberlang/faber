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
            "functio septem() → signatus { redde 7 }",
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

#[test]
fn compile_analyzed_promotes_denied_warning_before_codegen() {
    let analysis_session = Session::new(Config::default().with_latin_locale());
    let source = "functio septem() → signatus { redde 7 }";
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

#[test]
fn external_plugin_targets_report_plugin_name_not_full_targets() {
    let source = "main { let signed x ← 1 }\n";
    for (target, plugin) in [
        (Target::MirWasm, "faber-emit-wasm"),
        (Target::HirRust, "faber-emit-rust"),
    ] {
        let session = Session::new(Config::default().with_target(target));
        let result = compile(&session, "external.fab", source, ModuleCompileRequest::default());
        assert!(result.output.is_none(), "{target} must not emit in-tree");
        let unavailable = result
            .diagnostics
            .iter()
            .find(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::CodegenTargetUnavailable))
            .unwrap_or_else(|| panic!("{target} must report E1763 target_unavailable: {:?}", result.diagnostics));
        assert!(
            diagnostic_arg_eq(unavailable, "plugin", plugin),
            "{target} must name {plugin}: {:?}",
            unavailable.args
        );
        assert!(
            !unavailable.args.iter().any(|arg| arg.name == "feature"),
            "{target} refusal must not carry a Cargo feature arg: {:?}",
            unavailable.args
        );
        assert_ne!(
            unavailable.diagnostic_id,
            Some(DiagnosticId::CodegenUnsupportedNotYet),
            "{target} refusal is not E1765"
        );
    }
}
