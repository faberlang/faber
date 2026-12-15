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
        let diagnostics =
            faber_cli::package::kir_document::emit_documents(&config, &path, "cranelift")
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

#[test]
fn row_absolute_maximum_refuses_before_abi_with_actionable_diagnostic() {
    let dir = crate::test_support::test_temp_dir("row-absolute-maximum-diagnostic");
    let source = dir.join("main.fab");
    std::fs::write(
        &source,
        r#"+++ toml
locale = "en"

+++ faber
@ public
kernel row_max<size R, size C>(tensor<f32, [R, C]> w, mut tensor<f32, [R]> a) → void {
    a ⇇ w.abs().max(axis 1)
}
main {
    let tensor<f32, [2, 4]> w ← tf32[2, 4] {}
    mut tensor<f32, [2]> a ← tf32[2] {}
    row_max(w, mut a)
}
"#,
    )
    .unwrap();
    let config = Config::default().with_target(Target::MirClif);
    let diagnostics =
        faber_cli::package::kir_document::emit_documents(&config, &source, "cranelift")
            .expect_err("the grouped reduction into a mutable output is not supported");
    assert!(
        diagnostics.iter().any(|d| {
            d.diagnostic_id == Some(DiagnosticId::DeviceUnsupported)
                && d.code == Some("E0478")
                && d.args
                    .iter()
                    .any(|a| a.name == "kernel" && a.value == "row_max")
                && d.args.iter().any(|a| {
                    a.name == "detail"
                        && a.value.contains("absolute-value tensor temporary")
                        && a.value.contains("CPU implementation")
                })
        }),
        "{diagnostics:?}"
    );
}

#[test]
fn row_absolute_maximum_issue_shape_is_refused_before_abi() {
    let dir = crate::test_support::test_temp_dir("row-absolute-maximum");
    let source = dir.join("main.fab");
    std::fs::write(
        &source,
        r#"+++ toml
locale = "en"

+++ faber
@ public
kernel row_max<size R, size C>(tensor<f32, [R,C]> w, mut tensor<f32, [R]> a) → void {
    a ⇇ w.abs().max(axis 1)
}
main {
    let tensor<f32, [2, 256]> w ← tf32[2, 256] {}
    mut tensor<f32, [2]> a ← tf32[2] {}
    row_max(w, mut a)
    assert a[[0]] ≡ 0.0 ∷ f32
}
"#,
    )
    .unwrap();
    let config = Config::default().with_target(Target::MirClif);
    let check = crate::analyze::check_package(
        &config,
        &source,
        &crate::test_support::test_analysis_seams(),
    );
    assert!(
        !check
            .iter()
            .any(|d| d.severity == radix_module::diagnostics::Severity::Error),
        "{check:?}"
    );
    let diagnostics =
        faber_cli::package::kir_document::emit_documents(&config, &source, "cranelift")
            .unwrap_err();
    assert!(
        diagnostics.iter().any(|d| d.code == Some("E0478")
            && d.args
                .iter()
                .any(|arg| arg.name == "kernel" && arg.value == "row_max")
            && d.args
                .iter()
                .any(|arg| arg.name == "detail" && arg.value.contains("CPU implementation"))),
        "{diagnostics:?}"
    );
}

#[test]
fn row_absolute_refusal_does_not_match_other_compositions() {
    let dir = crate::test_support::test_temp_dir("row-absolute-other");
    let source = dir.join("main.fab");
    let config = Config::default().with_target(Target::MirClif);
    for expression in ["w.max(axis 1)", "w.abs().min(axis 1)"] {
        // The second expression is also a grouped reduction of an abs temporary:
        // it must receive the same actionable refusal, independently of its reducer.
        let code = format!(
            r#"+++ toml
locale = "en"

+++ faber
@ public
kernel row_max<size R, size C>(tensor<f32, [R,C]> w, mut tensor<f32, [R]> a) → void {{
    a ⇇ {expression}
}}
main {{
    let tensor<f32, [2, 256]> w ← tf32[2, 256] {{}}
    mut tensor<f32, [2]> a ← tf32[2] {{}}
    row_max(w, mut a)
}}
"#
        );
        std::fs::write(&source, code).unwrap();
        let result =
            faber_cli::package::kir_document::emit_documents(&config, &source, "cranelift");
        let is_refused = result.as_ref().err().is_some_and(|diags| {
            diags.iter().any(|d| {
                d.code == Some("E0478")
                    && d.args.iter().any(|a| {
                        a.name == "detail" && a.value.contains("absolute-value tensor temporary")
                    })
            })
        });
        assert_eq!(
            is_refused,
            expression.contains("abs()"),
            "{expression}: {result:?}"
        );
    }
}

#[test]
fn row_absolute_maximum_through_locals_and_blocks_is_refused() {
    let dir = crate::test_support::test_temp_dir("row-absolute-variant");
    let source = dir.join("main.fab");
    let config = Config::default().with_target(Target::MirClif);
    for (body, expected) in [
        (
            "let tensor<f32, [R, C]> abs_w ← w.abs()\n    let tensor<f32, [R]> result ← abs_w.max(axis 1)\n    a ⇇ result",
            true,
        ),
        (
            "let tensor<f32, [R]> result ← w.abs().max(axis 1)\n    if flag { a ⇇ result } else { a ⇇ result }",
            true,
        ),
        (
            "let tensor<f32, [R, C]> abs_w ← w.abs()\n    if flag { let bool other ← flag }\n    a ⇇ abs_w.max(axis 1)",
            true,
        ),
        (
            "mut tensor<f32, [R]> result ← w.abs().max(axis 1)\n    result ⇇ w.max(axis 1)\n    a ⇇ result",
            false,
        ),
        (
            "mut tensor<f32, [R, C]> abs_w ← w.abs()\n    abs_w ⇇ w\n    a ⇇ abs_w.max(axis 1)",
            false,
        ),
    ] {
        std::fs::write(
            &source,
            format!(
                r#"+++ toml
locale = "en"

+++ faber
@ public
kernel row_max<size R, size C>(tensor<f32, [R,C]> w, mut tensor<f32, [R]> a, bool flag) → void {{
    {body}
}}
main {{
    let tensor<f32, [2, 256]> w ← tf32[2, 256] {{}}
    mut tensor<f32, [2]> a ← tf32[2] {{}}
    row_max(w, mut a, true)
}}
"#
            ),
        )
        .unwrap();
        let check = crate::analyze::check_package(
            &config,
            &source,
            &crate::test_support::test_analysis_seams(),
        );
        assert!(
            !check
                .iter()
                .any(|d| d.severity == radix_module::diagnostics::Severity::Error),
            "{body}: {check:?}"
        );
        let result =
            faber_cli::package::kir_document::emit_documents(&config, &source, "cranelift");
        let refused = result.as_ref().err().is_some_and(|diagnostics| {
            diagnostics.iter().any(|d| {
                d.code == Some("E0478")
                    && d.args.iter().any(|a| {
                        a.name == "detail" && a.value.contains("absolute-value tensor temporary")
                    })
            })
        });
        assert_eq!(refused, expected, "{body}: {result:?}");
    }
}
