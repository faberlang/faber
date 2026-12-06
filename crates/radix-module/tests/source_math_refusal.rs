//! Source controls for the CLIF object route.
use radix_module::driver::Config;
use radix_module::{Compiler, Output, Target};

#[test]
fn host_tensor_elementary_math_emits_an_object() {
    let compiler = Compiler::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    for method in ["exp2", "log2", "expm1", "log1p", "hypot"] {
        let argument = if method == "hypot" { "y" } else { "" };
        let source = format!(
            "fn probe(tf32[3] x, tf32[3] y) → tf32[3] {{ return x.{method}({argument}) }}\nmain {{ let tf32[3] x ← tf32[3] {{}} let tf32[3] y ← tf32[3] {{}} let tf32[3] z ← probe(x, y) print z.flatten() }}\n"
        );
        let result = compiler.compile_str("probe.fab", &source);
        assert!(
            matches!(result.output, Some(Output::ClifObject(ref object)) if !object.bytes.is_empty()),
            "{method}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn host_scalar_elementary_math_emits_an_object() {
    let compiler = Compiler::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    for method in ["exp2", "log2", "expm1", "log1p", "hypot"] {
        let argument = if method == "hypot" { "y" } else { "" };
        let source = format!(
            "fn probe(f32 x, f32 y) → f32 {{ return x.{method}({argument}) }}\nmain {{ print probe(1.0, 2.0) }}\n"
        );
        let result = compiler.compile_str("probe.fab", &source);
        assert!(
            matches!(result.output, Some(Output::ClifObject(ref object)) if !object.bytes.is_empty()),
            "{method}: {:?}",
            result.diagnostics
        );
    }
}

/// The driver supplies an empty device route; use the no-route leaf explicitly to
/// check its detail, independently of the ordinary object control above.
#[test]
fn source_tensor_math_no_route_retains_the_operation() {
    use radix_module::driver::{AnalyzeRequest, Session, analyze_source};
    use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    for method in ["exp2", "log2", "expm1", "log1p", "hypot", "atan2"] {
        let argument = if method == "hypot" || method == "atan2" {
            "x"
        } else {
            ""
        };
        let source = format!(
            "fn probe(tf32[3] x) → tf32[3] {{ return x.{method}({argument}) }}\nmain {{ let tf32[3] x ← tf32[3] {{}} let tf32[3] y ← probe(x) print y.flatten() }}\n"
        );
        let analysis = analyze_source(&session, "probe.fab", &source, AnalyzeRequest::default())
            .unwrap_or_else(|errors| panic!("{method}: {errors:?}"));
        let unit = lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
            .unwrap_or_else(|errors| panic!("{method}: {errors:?}"));
        let error = match radix_mir_clif::emit_object(&unit.validated, &unit.interner) {
            Ok(_) => panic!("{method}: no-route object unexpectedly emitted"),
            Err(error) => error,
        };
        assert!(
            error
                .detail
                .split(", ")
                .any(|shape| shape == format!("runtime call tensor {method}")),
            "{method}: {error:?}"
        );
        assert_eq!(error.category, "clif-policy");
    }
}

/// The source-facing no-route refusal through the real `Compiler` path: the
/// driver's test seam selects the absent CLIF tensor route, and the resulting
/// E1765 diagnostic must name each method's tensor operation exactly.
#[test]
fn compiler_no_route_tensor_math_names_each_operation_in_e1765() {
    use radix_module::diagnostics::{DiagnosticId, DiagnosticPhase};
    use radix_module::driver::with_clif_no_tensor_route;

    let compiler = Compiler::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    for method in ["exp2", "log2", "expm1", "log1p", "hypot", "atan2"] {
        let argument = if matches!(method, "hypot" | "atan2") { "x" } else { "" };
        let source = format!(
            "fn probe(tf32[3] x) → tf32[3] {{ return x.{method}({argument}) }}\nmain {{ let tf32[3] x ← tf32[3] {{}} let tf32[3] y ← probe(x) print y.flatten() }}\n"
        );
        let result = with_clif_no_tensor_route(|| compiler.compile_str("probe.fab", &source));
        assert!(result.output.is_none(), "{method}: an output was emitted");
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet))
            .unwrap_or_else(|| panic!("{method}: no E1765 diagnostic in {:#?}", result.diagnostics));
        assert_eq!(diagnostic.phase, DiagnosticPhase::Codegen, "{method}");
        assert_eq!(diagnostic.code.as_deref(), Some("E1765"), "{method}");
        assert!(
            diagnostic
                .args
                .iter()
                .any(|a| a.name == "category" && a.value == "clif-policy"),
            "{method}: {:?}",
            diagnostic.args
        );
        assert!(
            diagnostic.args.iter().any(|a| a.name == "detail"
                && a.value
                    .split(", ")
                    .any(|v| v == format!("runtime call tensor {method}"))),
            "{method}: {:?}",
            diagnostic.args
        );
    }
}

#[test]
fn object_route_refuses_unrouted_kernel_dispatch() {
    use radix_module::diagnostics::{DiagnosticId, DiagnosticPhase};
    let compiler = Compiler::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    let source = r#"
@ public
kernel probe(tf32[3] src, mut tf32[3] dst) → void {
    for from src at [i] thread lane let v { dst[[i]] ← v.exp2() }
}
main {
    let tf32[3] src ← tf32[3] {}
    mut tf32[3] dst ← tf32[3] {}
    probe(src, mut dst)
}
"#;
    let result = compiler.compile_str("probe.fab", source);
    assert!(result.output.is_none());
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.phase == DiagnosticPhase::Codegen
                && diagnostic.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)
                && diagnostic.code == Some("E1765")
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == "clif-policy")
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "shape" && arg.value.contains("shader function `probe`"))
        }),
        "{:?}",
        result.diagnostics
    );
}
