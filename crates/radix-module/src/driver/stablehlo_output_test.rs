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
fn stablehlo_relu_backward_emits_exact_compare_and_select() {
    let source = r#"
@ radix lane "air"
@ radix backward "relu_sum_backward"
functio relu_sum(tf32[4] x) → f32 {
    redde x.relu().summa()
}
"#;
    let text = emit(source);
    assert!(text.contains("relu_sum_backward"), "{text}");
    assert!(
        text.contains("comparison_direction GT>, compare_type = #stablehlo<comparison_type FLOAT>}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>"),
        "{text}"
    );
    assert!(
        text.contains("\"stablehlo.select\"")
            && text.contains(": (tensor<4xi1>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>"),
        "{text}"
    );
    assert!(
        !text.contains("0x0DA24260") && !text.contains("stablehlo.divide"),
        "ReLU backward must not use epsilon division: {text}"
    );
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
fn stablehlo_remaining_ops_and_records_end_to_end() {
    let emit_en = |source: &str| {
        let session = Session::new(Config::default().with_target(Target::AirStableHlo));
        let result = compile(&session, "stablehlo.fab", source, ModuleCompileRequest::default());
        assert!(result.output.is_some(), "{:?}", result.diagnostics);
        match result.output.unwrap() {
            crate::Output::AirStableHlo(out) => out.code,
            _ => panic!("wrong output"),
        }
    };

    // LayerNorm with gamma and beta
    let ln = emit(
        r#"
@ radix lane "air"
functio ln(tf32[2, 4] x, tf32[4] gamma, tf32[4] beta) → tf32[2, 4] {
    redde x.layer_norm(axis 1, 1e-5, gamma, beta)
}
"#,
    );
    assert!(ln.contains("stablehlo.rsqrt"), "{ln}");
    assert!(ln.contains("broadcast_dimensions = array<i64: 1>"), "{ln}");

    // LogSumExp primal + backward companion (LogSumExpVjp)
    let lse = emit_en(
        r#"
@ faber { lane = "air" }
@ faber backward "lse_backward"
fn lse(tf32[2, 3, 4] x) → tf32[2, 4] {
    return x.logsumexp(axis 1)
}
"#,
    );
    assert!(lse.contains("@\"lse\""), "{lse}");
    assert!(lse.contains("@\"lse_backward\""), "{lse}");
    assert!(lse.contains("stablehlo.log"), "{lse}");
    assert!(lse.contains("stablehlo.divide"), "{lse}");

    // Integer CrossEntropy primal + backward companion (CrossEntropyIntegerVjp)
    let ce = emit_en(
        r#"
@ faber { lane = "air" }
@ faber backward "ce_backward"
fn ce(tf32[2, 3] logits, tensor<i32, [2]> ids) → f32 {
    return logits.cross_entropy(ids)
}
"#,
    );
    assert!(ce.contains("@\"ce\""), "{ce}");
    assert!(ce.contains("@\"ce_backward\""), "{ce}");
    assert!(ce.contains("\"stablehlo.iota\""), "{ce}");

    // BatchedAttention causal primal
    let attn = emit_en(
        r#"
@ faber { lane = "air" }
fn attn(tf32[2, 2, 3, 4] q, tf32[2, 3, 4] k, tf32[2, 3, 4] v) → tf32[3, 16] {
    return q.attention<via causal>(k, v, 0.5)
}
"#,
    );
    assert!(attn.contains("stablehlo.dot_general"), "{attn}");
    assert!(attn.contains("\"stablehlo.iota\""), "{attn}");
    assert!(attn.contains("permutation = array<i64: 2, 0, 1, 3>"), "{attn}");

    // Nested aliased record parameter + backward companion (record-flattened tuples)
    let rec = emit_en(
        r#"
type Weights = record<w: tf32[2], b: tf32[2]>
type Model = record<enc: Weights, step: int>

@ faber { lane = "air" }
@ faber backward "loss_bwd"
fn loss(Model m) → f32 {
    return (m.enc.w + m.enc.b).sum()
}
"#,
    );
    assert!(rec.contains("@\"loss\""), "{rec}");
    assert!(rec.contains("@\"loss_bwd\""), "{rec}");
    assert!(rec.contains("tuple<tuple<tensor<2xf32>, tensor<2xf32>>, tensor<i64>>"), "{rec}");
    assert!(rec.contains("\"stablehlo.get_tuple_element\""), "{rec}");
    assert!(rec.contains("\"stablehlo.tuple\""), "{rec}");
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
        (E::UnsupportedType { span }, "stablehlo_unsupported_type_not_yet"),
        (
            E::UnsupportedElementWidth { span },
            "stablehlo_unsupported_element_width_not_yet",
        ),
        (E::DynamicShape { span }, "stablehlo_dynamic_shape_not_yet"),
        (E::UnsupportedNode { span }, "stablehlo_unsupported_node_not_yet"),
        (E::UnsupportedLiteral { span }, "stablehlo_unsupported_literal_not_yet"),
        (E::UnsupportedParamMode { span }, "stablehlo_unsupported_param_mode_not_yet"),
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

#[test]
fn stablehlo_generated_gradient_reference() {
    use super::super::{AnalyzeRequest, analyze_source};
    use crate::air::reverse_ad_callgraph::generate_companions_bottom_up;
    use crate::air::{AirNameAllocator, independent_reference::reference_gradients_f32};

    let source = include_str!("../../../../scripta/fixtures/stablehlo-xla/source/gradient.fab");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::AirStableHlo),
    );
    let mut analysis = analyze_source(&session, "stablehlo.fab", source, AnalyzeRequest::default()).unwrap();
    let bundle = super::air_backward::prepare_air_backward_bundle(&mut analysis)
        .unwrap_or_else(|e| panic!("{}", e.message))
        .unwrap();
    let primals = super::air_backward::backward_primal_metadata(&analysis, &bundle.air_program)
        .unwrap_or_else(|e| panic!("{}", e.message));
    let ids = primals.iter().map(|p| p.primal_def_id).collect::<Vec<_>>();
    let names = primals
        .iter()
        .map(|p| (p.primal_def_id, p.companion_name))
        .collect();
    let declared = primals
        .iter()
        .map(|p| (p.primal_def_id, p.companion_def_id))
        .collect();
    let generated = generate_companions_bottom_up(
        &bundle.air_program,
        &ids,
        &names,
        &declared,
        &mut AirNameAllocator::new(),
        &analysis.types,
        &bundle.matmul_transpose_types,
        &mut analysis.interner,
    )
    .unwrap();
    let x = vec![1., 2., 3., 4., 5.];
    let y = vec![5., 4., 3., 2., 1.];
    let gradients =
        reference_gradients_f32(&generated.annotated_companions[0], &[x.clone(), y.clone()], 1., 5).unwrap();
    let scaled_gradients =
        reference_gradients_f32(&generated.annotated_companions[0], &[x.clone(), y.clone()], -0.5, 5).unwrap();
    assert_eq!(gradients.len(), 2);
    assert!((gradients[0][0] - 1.0).abs() < 1e-6);
    assert!((gradients[1][0] - 0.2).abs() < 1e-6);
    let emitted = emit(source);
    assert!(emitted.contains("loss_backward"));
    if let Some(python) = std::env::var_os("STABLEHLO_XLA_PYTHON") {
        let dir = tempfile::tempdir().unwrap();
        let mlir = dir.path().join("program.mlir");
        let cases = dir.path().join("cases.json");
        let reference = dir.path().join("reference.json");
        let outputs = dir.path().join("outputs.json");
        std::fs::write(&mlir, emitted).unwrap();
        let tensor = |data: serde_json::Value| serde_json::json!({"dtype":"f32", "shape":[5], "data":data});
        let input_case = |name: &str, seed: f64| serde_json::json!({"name":name, "inputs":[tensor(x.clone().into()), tensor(y.clone().into()), {"dtype":"f32", "shape":[], "data":[seed]}]});
        std::fs::write(
            &cases,
            serde_json::json!({"cases":[input_case("gradient", 1.), input_case("scaled", -0.5)]}).to_string(),
        )
        .unwrap();
        let output_case = |name: &str, values: Vec<Vec<f32>>| serde_json::json!({"name":name, "outputs":values.into_iter().map(|g| tensor(g.into())).collect::<Vec<_>>()});
        std::fs::write(
            &reference,
            serde_json::json!({"cases":[output_case("gradient", gradients.clone()), output_case("scaled", scaled_gradients)]})
                .to_string(),
        )
        .unwrap();
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripta/run-stablehlo-xla.py");
        let platform = std::env::var("STABLEHLO_XLA_PLATFORM").unwrap_or_else(|_| "cpu".into());
        let status = std::process::Command::new(python)
            .arg(script)
            .arg("--mlir")
            .arg(&mlir)
            .arg("--cases")
            .arg(&cases)
            .arg("--reference")
            .arg(&reference)
            .arg("--outputs")
            .arg(&outputs)
            .args([
                "--entry",
                "loss_backward",
                "--unit-arg",
                "2",
                "--tuple-output",
                "--platform",
                &platform,
            ])
            .status()
            .unwrap();
        assert!(status.success(), "PJRT gradient verification failed: {status}");

        // Feed the measured gradient into an SGD update and independently
        // interpret the same primal AIR on the updated inputs.
        use crate::air::independent_reference::forward::{Data, Tensor, evaluate};
        let actual: serde_json::Value = serde_json::from_slice(&std::fs::read(outputs).unwrap()).unwrap();
        let grad = actual["cases"][0]["outputs"][0]["data"].as_array().unwrap();
        let updated: Vec<f32> = x
            .iter()
            .zip(grad)
            .map(|(&v, g)| v as f32 - 0.1 * g.as_f64().unwrap() as f32)
            .collect();
        let input = |data: Vec<f32>| Tensor { shape: vec![5], data: Data::F32(data) };
        let expected = evaluate(
            &bundle.air_program.functions[0],
            &analysis.types,
            &[input(updated.clone()), input(y.iter().map(|&v| v as f32).collect())],
        )
        .unwrap();
        let Data::F32(loss) = expected.data else {
            panic!("expected f32 loss")
        };
        std::fs::write(
            &cases,
            serde_json::json!({"cases":[{"name":"sgd", "inputs":[tensor(updated.into()), tensor(y.into())]}]})
                .to_string(),
        )
        .unwrap();
        std::fs::write(
            &reference,
            serde_json::json!({"cases":[{"name":"sgd", "outputs":[{"dtype":"f32", "shape":[], "data":loss}]}]})
                .to_string(),
        )
        .unwrap();
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripta/run-stablehlo-xla.py");
        let status = std::process::Command::new(std::env::var_os("STABLEHLO_XLA_PYTHON").unwrap())
            .arg(script)
            .arg("--mlir")
            .arg(&mlir)
            .arg("--cases")
            .arg(&cases)
            .arg("--reference")
            .arg(&reference)
            .args(["--entry", "loss", "--platform", &platform])
            .status()
            .unwrap();
        assert!(status.success(), "PJRT SGD primal verification failed: {status}");
    }
}

#[test]
fn stablehlo_capability_refusals_emit_e1765_not_e0002() {
    use crate::diagnostics::DiagnosticId;
    use crate::locale::{LocalePack, workspace_locale_pack_path};
    use crate::test_support::diagnostic_arg_eq;

    let en = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en pack");
    let session = Session::new(
        Config::default()
            .with_resolved_locale_pack(en)
            .with_target(Target::AirStableHlo),
    );
    for (name, source, expected_issue) in [
        (
            "string_param",
            r#"
@ faber lane "air"
fn f(string s) → string {
    return s
}
"#,
            "stablehlo_unsupported_type_not_yet",
        ),
        (
            "record_param",
            r#"
@ faber lane "air"
fn f(record<w: tf32[2]> r) → record<w: tf32[2]> {
    return r
}
"#,
            "stablehlo_unsupported_type_not_yet",
        ),
    ] {
        let result = compile(&session, name, source, ModuleCompileRequest::default());
        assert!(result.output.is_none(), "{name} must be refused");
        assert!(
            result.diagnostics.iter().any(|diag| {
                diag.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)
                    && diag.code == Some("E1765")
                    && diagnostic_arg_eq(diag, "issue", expected_issue)
            }),
            "{name}: expected E1765 ({expected_issue}), got {:?}",
            result.diagnostics
        );
    }
}
