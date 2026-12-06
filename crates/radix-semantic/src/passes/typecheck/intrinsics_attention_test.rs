//! Attention's exact-arity registration, source policy forms, shape/GQA typing, and refusals.

use super::tensor_policy_invalid_issue;
use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la};
use radix_diagnostics::DiagnosticId;
use radix_intrinsics::{IntrinsicReceiver, lookup_method};

#[test]
fn attention_policy_has_its_own_issue_and_exact_arity_rows() {
    for arity in [3, 5] {
        let row = lookup_method(IntrinsicReceiver::Tensor, "attention", arity)
            .unwrap_or_else(|| panic!("attention/{arity} should be registered"));
        assert!(row.admits_via_word("full"));
        assert!(row.admits_via_word("causal"));
        assert!(!row.admits_via_word("half"));
        assert_eq!(
            tensor_policy_invalid_issue(row.faber_name),
            "attention_policy_unknown"
        );
    }
    assert!(lookup_method(IntrinsicReceiver::Tensor, "attention", 4).is_none());
    assert_eq!(tensor_policy_invalid_issue("rope"), "rope_policy_invalid");
    assert_eq!(
        tensor_policy_invalid_issue("scatter"),
        "scatter_policy_invalid"
    );
    assert!(lookup_method(IntrinsicReceiver::Tensor, "scatter", 3).is_none());
    assert_eq!(
        tensor_policy_invalid_issue("softmax"),
        "softmax_policy_invalid"
    );
}

fn concrete_attention_source(policy: &str) -> String {
    format!(
        "functio attend(tensor<f32, [2, 4, 3, 8]> q, tensor<f32, [2, 5, 8]> k, tensor<f32, [2, 5, 8]> v, f32 scale) → tensor<f32, [3, 64]> {{\n    redde q.attention{policy}(k, v, scale)\n}}\n"
    )
}

fn attention_call_ty(fixture: &crate::test_support::AnalyzedFixture) -> crate::TypeId {
    let hir = fixture.hir.as_ref().expect("hir");
    let item = hir.items.first().expect("function item");
    let radix_hir::HirItemKind::Function(function) = &item.kind else {
        panic!("expected function item");
    };
    let radix_hir::HirStatementKind::Return(Some(expression)) = &function
        .body
        .as_ref()
        .expect("function body")
        .statements
        .first()
        .expect("return statement")
        .kind
    else {
        panic!("expected a returned attention call");
    };
    assert!(
        matches!(
            expression.kind,
            radix_hir::HirExpressionKind::MethodCall(..)
        ),
        "expected the returned expression to be the attention method call, got {:?}",
        expression.kind
    );
    expression.ty.expect("inferred attention call type")
}

fn assert_tensor_shape(
    fixture: &crate::test_support::AnalyzedFixture,
    ty: crate::TypeId,
    expected: &[Option<u64>],
) {
    let crate::Type::Tensor(element, shape) = fixture.types.get(ty) else {
        panic!("expected a tensor result, got {:?}", fixture.types.get(ty));
    };
    assert!(matches!(
        fixture.types.get(*element),
        crate::Type::SizedNumeric(crate::Primitive::Float, crate::NumericWidth::F32)
    ));
    let crate::IndexExpr::Tuple(dims) = fixture.types.get_index(*shape) else {
        panic!(
            "expected a ranked result shape, got {:?}",
            fixture.types.get_index(*shape)
        );
    };
    assert_eq!(dims.len(), expected.len());
    for (dim, expected) in dims.iter().zip(expected) {
        match expected {
            Some(expected) => assert_eq!(
                fixture.types.get_index(*dim),
                &crate::IndexExpr::Literal(*expected)
            ),
            None => assert!(
                matches!(fixture.types.get_index(*dim), crate::IndexExpr::Param(_)),
                "unexpected non-symbolic row extent: {:?}",
                fixture.types.get_index(*dim)
            ),
        }
    }
}

#[test]
fn attention_infers_the_gqa_result_shape_with_qpk_greater_than_one() {
    let fixture = analyze_ok_la(&concrete_attention_source("<via causal>"));
    let call = attention_call_ty(&fixture);
    // Q is [kv=2, qpk=4, rows=3, D=8]; K/V are [2, 5, 8]. The result head is
    // kv*qpk*D = 64 and the runtime/symbolic row axis is preserved as 3 here.
    assert_tensor_shape(&fixture, call, &[Some(3), Some(64)]);
}

#[test]
fn attention_accepts_the_omitted_policy_default() {
    let fixture = analyze_ok_la(&concrete_attention_source(""));
    let call = attention_call_ty(&fixture);
    assert_tensor_shape(&fixture, call, &[Some(3), Some(64)]);
}

#[test]
fn attention_accepts_a_forwarded_policy_parameter() {
    let fixture = analyze_ok_la(
        "functio attend<via Mask ∈ [full, causal]>(tensor<f32, [2, 4, 3, 8]> q, tensor<f32, [2, 5, 8]> k, tensor<f32, [2, 5, 8]> v, f32 scale) → tensor<f32, [3, 64]> {\n    redde q.attention<via Mask>(k, v, scale)\n}\n",
    );
    let call = attention_call_ty(&fixture);
    assert_tensor_shape(&fixture, call, &[Some(3), Some(64)]);
}

#[test]
fn attention_preserves_a_symbolic_row_extent_in_the_result() {
    let fixture = analyze_ok_la(
        "functio attend<magnitudo R>(tensor<f32, [2, 4, R, 8]> q, tensor<f32, [2, 5, 8]> k, tensor<f32, [2, 5, 8]> v, f32 scale) → tensor<f32, [R, 64]> {\n    redde q.attention<via causal>(k, v, scale)\n}\n",
    );
    let call = attention_call_ty(&fixture);
    assert_tensor_shape(&fixture, call, &[None, Some(64)]);
}

#[test]
fn attention_rejects_an_unknown_policy_word() {
    assert_rejects_with_id_la(
        &concrete_attention_source("<via half>"),
        DiagnosticId::AttentionPolicyUnknown,
    );
}

#[test]
fn attention_rejects_incompatible_head_or_depth_shapes() {
    for key_shape in ["[2, 5, 9]", "[3, 5, 8]"] {
        let source = format!(
            "functio attend(tensor<f32, [2, 4, 3, 8]> q, tensor<f32, {key_shape}> k, tensor<f32, {key_shape}> v, f32 scale) {{\n    redde q.attention<via causal>(k, v, scale)\n}}\n"
        );
        assert_rejects_with_id_la(&source, DiagnosticId::AttentionShapeUnsupported);
    }
}

#[test]
fn attention_rejects_non_f32_elements_and_scale() {
    assert_rejects_with_id_la(
        "functio attend(tensor<f64, [2, 4, 3, 8]> q, tensor<f64, [2, 5, 8]> k, tensor<f64, [2, 5, 8]> v, f32 scale) {\n    redde q.attention<via causal>(k, v, scale)\n}\n",
        DiagnosticId::AttentionElementUnsupported,
    );
    assert_rejects_with_id_la(
        "functio attend(tensor<f32, [2, 4, 3, 8]> q, tensor<f32, [2, 5, 8]> k, tensor<f32, [2, 5, 8]> v, f64 scale) {\n    redde q.attention<via causal>(k, v, scale)\n}\n",
        DiagnosticId::AttentionElementUnsupported,
    );
}

#[test]
fn attention_wrong_value_arity_is_an_unknown_method() {
    assert_rejects_with_id_la(
        "functio attend(tensor<f32, [2, 4, 3, 8]> q, tensor<f32, [2, 5, 8]> k, tensor<f32, [2, 5, 8]> v, f32 scale) {\n    nota q.attention<via causal>(k, v, scale, 0)\n}\n",
        DiagnosticId::UnknownMethod,
    );
}

#[test]
fn attention_accepts_the_cached_five_argument_form() {
    let _ = analyze_ok_la(
        "functio attend(tensor<f32, [2, 4, 3, 8]> q, tensor<f32, [2, 5, 8]> k, tensor<f32, [2, 5, 8]> v, f32 scale, i32 valid, i32 pos) → tensor<f32, [3, 64]> {\n    redde q.attention<via causal>(k, v, scale, valid, pos)\n}\n",
    );
}

#[test]
fn attention_rejects_non_i32_cursors() {
    assert_rejects_with_id_la(
        "functio attend(tensor<f32, [2, 4, 3, 8]> q, tensor<f32, [2, 5, 8]> k, tensor<f32, [2, 5, 8]> v, f32 scale, f32 valid, i32 pos) {\n    redde q.attention<via causal>(k, v, scale, valid, pos)\n}\n",
        DiagnosticId::AttentionElementUnsupported,
    );
}

/// Analyze English source with the installed `en` reader, the pack the corpus cases use.
fn analyze_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed en pack should load");
    let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    crate::test_support::analyze_source_with_config(source, config)
}

/// Each rejection fixture in the attention corpus suite reaches the code its header pins.
///
/// This judges the checked-in case source through the production analysis entry point, so a
/// fixture whose English `print` form misses the ruled refusal fails here rather than only
/// when the corpus suite runs.
#[test]
fn attention_corpus_rejects_reach_their_pinned_codes() {
    let suite =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/attention");
    let mut judged = 0usize;
    for entry in std::fs::read_dir(&suite).expect("attention corpus suite") {
        let dir = entry.expect("suite entry").path();
        if !dir.is_dir() {
            continue;
        }
        let text = std::fs::read_to_string(dir.join("main.fab")).expect("case source");
        let (header, source) = text
            .split_once("+++ faber")
            .expect("a corpus case carries a +++ faber section");
        let pinned: Vec<&str> = header
            .lines()
            .find_map(|line| line.trim().strip_prefix("diagnostics"))
            .expect("diagnostics oracle")
            .split('"')
            .skip(1)
            .step_by(2)
            .collect();
        assert!(!pinned.is_empty(), "{} pins no code", dir.display());
        let result = analyze_en(source);
        assert!(!result.success(), "{} should be refused", dir.display());
        for code in pinned {
            let expected = DiagnosticId::from_code(code)
                .unwrap_or_else(|| panic!("unknown diagnostic code {code}"));
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|error| error.is_error() && error.diagnostic_id == Some(expected)),
                "{} should report {code}, got {:?}",
                dir.display(),
                result.diagnostics
            );
        }
        judged += 1;
    }
    assert_eq!(judged, 4, "the suite holds the four ruled refusals");
}
