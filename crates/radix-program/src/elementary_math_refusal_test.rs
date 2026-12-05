//! Source-to-package no-route refusals retain the backend's complete gap detail.
use super::compile_package_clif_with_timing;
use radix_module::codegen::Target;
use radix_module::diagnostics::{DiagnosticId, DiagnosticPhase};
use radix_module::driver::Config;

#[test]
fn elementary_math_no_route_package_diagnostic_names_each_operation() {
    let dir = crate::test_support::test_temp_dir("elementary-math-refusal");
    let path = dir.join("main.fab");
    let config = Config::default().with_target(Target::MirClif);
    let seams = crate::test_support::test_mir_seams();
    for method in ["exp2", "log2", "expm1", "log1p", "hypot"] {
        let arg = if method == "hypot" { "x" } else { "" };
        std::fs::write(&path, format!(
            "fn probe(tf32[3] x) → tf32[3] {{ return x.{method}({arg}) }}\nmain {{ let tf32[3] x ← tf32[3] {{}} let tf32[3] y ← probe(x) print y.flatten() }}\n"
        )).unwrap();
        let diagnostics = match compile_package_clif_with_timing(&config, &path, &seams, &[]) {
            Ok(_) => panic!("{method}: no-route compile emitted an artifact"),
            Err(diagnostics) => diagnostics,
        };
        assert!(
            diagnostics.iter().any(|d| {
                d.phase == DiagnosticPhase::Codegen
                    && d.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)
                    && d.code == Some("E1765")
                    && d.args
                        .iter()
                        .any(|a| a.name == "issue" && a.value == "clif-policy")
                    && d.args.iter().any(|a| {
                        a.name == "detail"
                            && a.value
                                .split(", ")
                                .any(|shape| shape == format!("runtime call tensor {method}"))
                    })
            }),
            "{method}: {diagnostics:?}"
        );
    }
}

#[test]
fn elementary_math_unrouted_kernel_package_diagnostic_is_codegen_refusal() {
    use super::compile_package_clif;
    let dir = crate::test_support::test_temp_dir("elementary-kernel-refusal");
    let path = dir.join("main.fab");
    std::fs::write(
        &path,
        r#"
@ public
kernel probe(tf32[3] src, mut tf32[3] dst) → void {
    for from src at [i] thread lane let v { dst[[i]] ← v.exp2() }
}
main {
    let tf32[3] src ← tf32[3] {}
    mut tf32[3] dst ← tf32[3] {}
    probe(src, mut dst)
}
"#,
    )
    .unwrap();
    let config = Config::default().with_target(Target::MirClif);
    let result = compile_package_clif(&config, &path, &crate::test_support::test_mir_seams());
    assert!(result.output.is_none());
    assert!(
        result.diagnostics.iter().any(|d| {
            d.phase == DiagnosticPhase::Codegen
                && d.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)
                && d.code == Some("E1765")
                && d.args
                    .iter()
                    .any(|a| a.name == "issue" && a.value == "clif-policy")
                && d.args
                    .iter()
                    .any(|a| a.name == "shape" && a.value.contains("shader function `probe`"))
        }),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn elementary_math_tensor_decomposition_refusal_has_named_detail() {
    let dir = crate::test_support::test_temp_dir("tensor-math-decomposition");
    let path = dir.join("main.fab");
    let config = Config::default().with_target(Target::MirClif);
    for method in ["exp2", "log2", "expm1", "log1p", "hypot"] {
        let arg = if method == "hypot" { "y" } else { "" };
        let source = format!(
            "@ public\nkernel probe(tf32[3] x, tf32[3] y) → tf32[3] {{ return x.{method}({arg}) }}\nmain {{ let tf32[3] x ← tf32[3] {{}} let tf32[3] y ← tf32[3] {{}} let tf32[3] z ← probe(x, y) print z.flatten() }}\n"
        );
        std::fs::write(&path, source).unwrap();
        let diagnostics = faber_cli::package::device_kernels::inspect(&config, &path)
            .expect_err("an unplanned tensor operation must not produce a device artifact");
        assert!(
            diagnostics.iter().any(|d| {
                d.diagnostic_id == Some(DiagnosticId::DeviceDescriptorInvalid)
                    && d.args.iter().any(|arg| {
                        arg.name == "detail"
                            && arg
                                .value
                                .contains(&format!("collection op `{method}` has no kernel plan"))
                    })
            }),
            "{method}: {diagnostics:?}"
        );
    }
}
