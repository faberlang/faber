#![cfg(feature = "private-tests")]
use super::super::{Config, Session};
use crate::codegen::Target;

pub(super) fn external_mlir(source: &str, config: Config) -> String {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let air = crate::services::emit_standalone_air_document("stablehlo.fab", source, config).expect("standalone AIR");
    let mut child = Command::new("faber-emit-stablehlo")
        .args(["emit", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("install faber-emit-stablehlo on PATH");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(air.text.as_bytes())
        .unwrap();
    let result = child.wait_with_output().unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    String::from_utf8(result.stdout).unwrap()
}

fn emit(source: &str) -> String {
    external_mlir(source, Config::default().with_latin_locale())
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
    let emit_en = |source: &str| external_mlir(source, Config::default());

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
    let config = Config::default().with_latin_locale();
    for (source, issue) in [
        ("incipit { sit signatus x ← 2 }", "air_host_entry_unsupported_not_yet"),
        (
            "functio f(signatus x) → signatus { redde x }",
            "air_host_function_unsupported_not_yet",
        ),
        (
            r#"
functio identity<T>(T x) → T { redde x }
@ radix lane "air"
functio f(tf32[2] x) → tf32[2] { redde x + x }
"#,
            "air_host_function_unsupported_not_yet",
        ),
    ] {
        let failure =
            crate::services::emit_standalone_air_document("host.fab", source, config.clone()).expect_err(issue);
        assert_eq!(failure[0].split_once(':').unwrap().0, "error[E1765]");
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
fn stablehlo_generated_gradient_reference() {
    use super::super::{AnalyzeRequest, analyze_source};
    use crate::air::reverse_ad_callgraph::generate_companions_bottom_up;
    use crate::air::{AirNameAllocator, independent_reference::reference_gradients_f32};

    let source = include_str!("../../../../scripta/fixtures/stablehlo-xla/source/gradient.fab");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::MirStepper),
    );
    let mut analysis = analyze_source(&session, "stablehlo.fab", source, AnalyzeRequest::default()).unwrap();
    let bundle = super::super::air_backward::prepare_air_backward_bundle(&mut analysis)
        .unwrap_or_else(|e| panic!("{}", e.message))
        .unwrap();
    let primals = super::super::air_backward::backward_primal_metadata(&analysis, &bundle.air_program)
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
    let gradients = reference_gradients_f32(
        &generated.annotated_companions[0],
        &[x.clone(), y.clone()],
        1.,
        5,
        Some(&analysis.interner),
    )
    .unwrap();
    let scaled_gradients = reference_gradients_f32(
        &generated.annotated_companions[0],
        &[x.clone(), y.clone()],
        -0.5,
        5,
        Some(&analysis.interner),
    )
    .unwrap();
    assert_eq!(gradients.len(), 2);
    assert!((gradients[0][0] - 1.0).abs() < 1e-6);
    assert!((gradients[1][0] - 0.2).abs() < 1e-6);
    let emitted = emit(source);
    // The materialized companion takes the two primals and the scalar seed.
    assert!(emitted.contains(r#"@"loss_backward"(%v0: tensor<5xf32>, %v1: tensor<5xf32>, %v2: tensor<f32>)"#));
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
            .args(["--entry", "loss_backward", "--tuple-output", "--platform", &platform])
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
fn stablehlo_refuses_non_numeric_parameters() {
    let source = r#"@ faber lane "air"
fn f(string s) → string { return s }
"#;
    let errors = crate::services::emit_standalone_air_document("string.fab", source, Config::default()).unwrap_err();
    assert_eq!(errors[0].split_once(':').unwrap().0, "error[E1765]");
}
