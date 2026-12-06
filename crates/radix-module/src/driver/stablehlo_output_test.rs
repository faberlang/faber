use super::super::{Config, ModuleCompileRequest, Session, compile};
use crate::codegen::Target;

fn emit(source: &str) -> String {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::AirStableHlo),
    );
    let result = compile(&session, "stablehlo.fab", source, ModuleCompileRequest::default());
    assert!(result.output.is_some(), "{:?}", result.diagnostics);
    match result.output.unwrap() {
        crate::Output::AirStableHlo(out) => out.code,
        _ => panic!("wrong output"),
    }
}

#[test]
fn stablehlo_forward_and_backward() {
    let source = r#"
@ radix lane "air"
@ radix backward "loss_backward"
functio loss(tf32[5] x, tf32[5] y) → tf32[5] {
    redde x + y
}
"#;
    let text = emit(source);
    assert_eq!(text, emit(source));
    assert!(text.contains("loss_backward"), "{text}");
}

#[test]
fn stablehlo_normalization() {
    let source = r#"
@ radix lane "air"
functio norm(tf32[2, 8] x, tf32[8] gamma) → tf32[2, 8] {
    redde x.rms_norm(axis 1, 1e-5, gamma)
}
"#;
    assert!(emit(source).contains("stablehlo"));
}

#[test]
fn stablehlo_matmul_and_softmax() {
    let source = r#"
@ radix lane "air"
functio dense(tf32[2, 3] x, tf32[3, 4] w) → tf32[2, 4] {
    sit tf32[2, 4] z ← x ⋅ w
    redde z.softmax(axis 1)
}
"#;
    let text = emit(source);
    assert!(text.contains("stablehlo.dot_general"), "{text}");
    assert!(text.contains("stablehlo.exponential"), "{text}");
}

#[test]
fn stablehlo_rejects_host_entry_and_non_air_function() {
    use crate::test_support::diagnostic_arg_eq;
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::AirStableHlo),
    );
    for (source, issue) in [
        ("incipit { sit numerus x ← 2 }", "stablehlo_host_entry_unsupported_not_yet"),
        (
            "functio f(numerus x) → numerus { redde x }",
            "stablehlo_host_function_unsupported_not_yet",
        ),
        (
            r#"
functio identity<T>(T x) → T { redde x }
@ radix lane "air"
functio f(tf32[2] x) → tf32[2] { redde x + x }
"#,
            "stablehlo_host_function_unsupported_not_yet",
        ),
    ] {
        let result = compile(&session, "host.fab", source, ModuleCompileRequest::default());
        assert!(result.output.is_none());
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| diagnostic_arg_eq(d, "issue", issue)),
            "{:?}",
            result.diagnostics
        );
    }
}

#[test]
fn stablehlo_stencil_step() {
    let source = r#"
@ radix lane "air"
functio step(tf32[4, 4] grid, tensor<i32, [4]> north, tensor<i32, [4]> south, tensor<i32, [4]> west, tensor<i32, [4]> east) → tf32[4, 4] {
    sit tf32[4, 4] n ← grid.gather(axis 0, north)
    sit tf32[4, 4] s ← grid.gather(axis 0, south)
    sit tf32[4, 4] w ← grid.gather(axis 1, west)
    sit tf32[4, 4] e ← grid.gather(axis 1, east)
    redde n + s + w + e
}
"#;
    let text = emit(source);
    assert!(text.contains("stablehlo.gather"), "{text}");
    assert!(text.contains("stablehlo.add"), "{text}");
}

#[test]
fn stablehlo_error_categories_and_spans() {
    use super::StableHloError as E;
    let span = crate::lexer::Span::new(7, 13);
    for (error, issue) in [
        (E::NotYetImplemented { span }, "stablehlo_op_unsupported_not_yet"),
        (
            E::TensorOpNotYetImplemented { span, name: "scan" },
            "stablehlo_op_unsupported_not_yet",
        ),
        (E::UnsupportedType { span }, "stablehlo_unsupported_type"),
        (E::UnsupportedElementWidth { span }, "stablehlo_unsupported_element_width"),
        (E::DynamicShape { span }, "stablehlo_dynamic_shape"),
        (E::UnsupportedNode { span }, "stablehlo_unsupported_node"),
        (E::UnsupportedLiteral { span }, "stablehlo_unsupported_literal"),
        (E::UnsupportedParamMode { span }, "stablehlo_unsupported_param_mode"),
        (E::DuplicateFunction { span }, "stablehlo_duplicate_function"),
        (E::DuplicateValue { span }, "stablehlo_duplicate_value"),
        (E::UnknownValue { span }, "stablehlo_unknown_value"),
        (E::TypeMismatch { span }, "stablehlo_type_mismatch"),
        (E::MissingBlockResult { span }, "stablehlo_missing_block_result"),
    ] {
        let result = super::stablehlo_error(error);
        assert_eq!(result.span, Some(span));
        assert!(
            result
                .args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == issue)
        );
    }
}
