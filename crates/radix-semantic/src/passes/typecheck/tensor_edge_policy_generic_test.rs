//! Generic forwarding and concrete discharge for `limes<P>` obligations.

use crate::ResolvedTensorEdgePolicy;
use radix_diagnostics::DiagnosticId;
use radix_types::BuiltinTensorEdgePolicy;

fn analyze(source: &str) -> crate::test_support::AnalyzedFixture {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack");
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    crate::test_support::analyze_source_with_config(source, config)
}

fn rejects_with_id(source: &str, id: DiagnosticId) {
    let result = analyze(source);
    assert!(
        !result.is_ok(),
        "expected `{id:?}` failure, got {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.is_error() && diagnostic.diagnostic_id == Some(id)),
        "expected `{id:?}`, got {:?}",
        result.diagnostics
    );
}

fn tensor_seed() -> &'static str {
    "let tf32[3] base ← [1.0, 2.0, 3.0] ↦ tf32[3]"
}

#[test]
fn one_hop_forwarding_discharges_builtin_policy() {
    let result = analyze(&format!(
        "fn forward<via P>(tf32[3] base) → tf32[3] {{\n    return base.shift([1]).edge<via P>().materialize()\n}}\nmain {{\n{}\nlet tf32[3] mapped ← forward<via wrap>(base)\n}}",
        tensor_seed()
    ));
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);

    let policies = &result.tensor_edge_policies;
    assert_eq!(policies.function_requirements.len(), 1);
    assert!(policies.provider_impls.iter().any(|provider| {
        provider.policy == ResolvedTensorEdgePolicy::Builtin(BuiltinTensorEdgePolicy::Wrap)
            && provider.rank == 1
    }));
}

#[test]
fn two_hop_forwarding_propagates_and_discharges_the_same_obligation() {
    let result = analyze(&format!(
        "fn inner<via P>(tf32[3] base) → tf32[3] {{\n    return base.shift([1]).edge<via P>().materialize()\n}}\nfn middle<via Q>(tf32[3] base) → tf32[3] {{\n    return inner<via Q>(base)\n}}\nfn outer<via R>(tf32[3] base) → tf32[3] {{\n    return middle<via R>(base)\n}}\nmain {{\n{}\nlet tf32[3] mapped ← outer<via reflect>(base)\n}}",
        tensor_seed()
    ));
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);

    let policies = &result.tensor_edge_policies;
    assert_eq!(policies.function_requirements.len(), 3);
    assert!(policies.provider_impls.iter().any(|provider| {
        provider.policy == ResolvedTensorEdgePolicy::Builtin(BuiltinTensorEdgePolicy::Reflect)
            && provider.rank == 1
    }));
}

#[test]
fn generic_method_forwarding_keeps_the_method_definition_identity() {
    let result = analyze(&format!(
        "class Router {{\n    fn forward<via P>(tf32[3] base) → tf32[3] {{\n        return base.shift([1]).edge<via P>().materialize()\n    }}\n}}\nmain {{\n{}\nlet Router router ← Router {{}}\nlet tf32[3] mapped ← router.forward<via wrap>(base)\n}}",
        tensor_seed()
    ));
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    assert_eq!(result.tensor_edge_policies.function_requirements.len(), 1);
    assert!(
        result
            .tensor_edge_policies
            .provider_impls
            .iter()
            .any(|provider| {
                provider.policy == ResolvedTensorEdgePolicy::Builtin(BuiltinTensorEdgePolicy::Wrap)
                    && provider.rank == 1
            })
    );
}

#[test]
fn forwarded_custom_policy_retains_checked_callback_identities() {
    let result = analyze(&format!(
        "class ZeroGhost {{\n    fn remap(vector<signed, size 1> coord) → vector<signed, size 1> {{ return coord }}\n    fn transform(vector<signed, size 1> coord, f32 value) → f32 {{ return value }}\n}}\nfn forward<via P>(tf32[3] base) → tf32[3] {{\n    return base.shift([1]).edge<via P>().materialize()\n}}\nmain {{\n{}\nlet tf32[3] mapped ← forward<via ZeroGhost>(base)\n}}",
        tensor_seed()
    ));
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);

    assert!(
        result
            .tensor_edge_policies
            .provider_impls
            .iter()
            .any(|provider| {
                matches!(
                    provider.policy,
                    ResolvedTensorEdgePolicy::Custom {
                        remap: _,
                        transform: Some(_),
                        ..
                    }
                ) && provider.rank == 1
            })
    );
}

#[test]
fn forwarded_policy_rejects_a_concrete_class_with_an_invalid_callback() {
    rejects_with_id(
        &format!(
            "class InvalidPolicy {{\n    fn remap(vector<signed, size 1> coord) → signed {{ return 0 }}\n}}\nfn forward<via P>(tf32[3] base) → tf32[3] {{\n    return base.shift([1]).edge<via P>()\n}}\nmain {{\n{}\nlet tf32[3] mapped ← forward<via InvalidPolicy>(base)\n}}",
            tensor_seed()
        ),
        DiagnosticId::TensorLimesPolicyInvalid,
    );
}

#[test]
fn forwarded_policy_rejects_a_class_with_runtime_state() {
    rejects_with_id(
        &format!(
            "class StatefulPolicy {{\n    mut signed state\n    fn remap(vector<signed, size 1> coord) → vector<signed, size 1> {{ return coord }}\n}}\nfn forward<via P>(tf32[3] base) → tf32[3] {{\n    return base.shift([1]).edge<via P>()\n}}\nmain {{\n{}\nlet tf32[3] mapped ← forward<via StatefulPolicy>(base)\n}}",
            tensor_seed()
        ),
        DiagnosticId::TensorLimesPolicyInvalid,
    );
}

#[test]
fn forwarded_builtin_marker_cannot_bind_a_runtime_parameter() {
    rejects_with_id(
        &format!(
            "fn stored<via P>(P value, tf32[3] base) → tf32[3] {{\n    return base.shift([1]).edge<via P>()\n}}\nmain {{\n{}\nlet tf32[3] mapped ← stored<via wrap>(base, base)\n}}",
            tensor_seed()
        ),
        DiagnosticId::TensorEdgePolicyMarkerNotRuntimeValueOperand,
    );
}

#[test]
fn custom_policy_parameter_cannot_carry_a_runtime_value() {
    rejects_with_id(
        &format!(
            "class ZeroGhost {{\n    fn remap(vector<signed, size 1> coord) → vector<signed, size 1> {{ return coord }}\n}}\nfn stored<via P>(P value, tf32[3] base) → tf32[3] {{\n    return base.shift([1]).edge<via P>()\n}}\nmain {{\n{}\nlet tf32[3] mapped ← stored<via ZeroGhost>(ZeroGhost {{}}, base)\n}}",
            tensor_seed()
        ),
        DiagnosticId::TensorLimesPolicyInvalid,
    );
}

#[test]
fn policy_type_names_do_not_reserve_value_function_names() {
    let result = analyze(&format!(
        "fn wrap(list<signed> values) → list<signed> ∪ none {{ return values }}\nmain {{\n{}\nlet list<signed> ∪ none values ← wrap([1, 2])\nprint values!length()\nlet tf32[3] mapped ← base.shift([1]).edge<via wrap>()\n}}",
        tensor_seed()
    ));
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    assert!(
        result
            .tensor_edge_policies
            .provider_impls
            .iter()
            .any(|provider| {
                provider.policy == ResolvedTensorEdgePolicy::Builtin(BuiltinTensorEdgePolicy::Wrap)
            })
    );
}

#[test]
fn edge_policy_forwarding_rejects_unbound_and_foreign_words() {
    let source = format!(
        "class ZeroGhost {{ fn remap(vector<signed, size 1> coord) → vector<signed, size 1> {{ return coord }} }}\nfn forward<via P>(tf32[3] base) → tf32[3] {{ return base.shift([1]).edge<via P>().materialize() }}\nmain {{\n{}\nlet tf32[3] mapped ← forward<via ZeroGhost>(base)\n}}",
        tensor_seed()
    );
    let result = analyze(&source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    let chain = source
        .replace(
            "main {",
            "fn middle<via Q>(tf32[3] base) → tf32[3] { return forward<via Q>(base) }\nmain {",
        )
        .replace(
            "forward<via ZeroGhost>(base)",
            "middle<via ZeroGhost>(base)",
        );
    let chained = analyze(&chain);
    assert!(chained.is_ok(), "diagnostics: {:?}", chained.diagnostics);
    let invalid_provider = source
        .replace("return coord", "return 0")
        .replace("→ vector<signed, size 1>", "→ signed");
    rejects_with_id(&invalid_provider, DiagnosticId::TensorLimesPolicyInvalid);
    let unrelated = "class ZeroGhost {}\nfn tag<via P>(signed x) → signed { return x }\nmain { let signed x ← tag<via ZeroGhost>(1) }";
    rejects_with_id(unrelated, DiagnosticId::GenericPolicyArgInvalid);
    let unbound = "fn tag<via P>(signed x) → signed { return x }\nfn forward<via P>(signed x) → signed { return tag<via Missing>(x) }\nmain { let signed x ← forward<via max>(1) }";
    rejects_with_id(&unbound, DiagnosticId::GenericPolicyArgInvalid);
    for word in ["Missing", "nonexistent", "clampa"] {
        let invalid = source.replace(
            "forward<via ZeroGhost>(base)",
            &format!("forward<via {word}>(base)"),
        );
        rejects_with_id(&invalid, DiagnosticId::GenericPolicyArgInvalid);
    }
}

#[test]
fn imported_policy_arguments_validate_and_discharge() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceCallableParam,
        InterfaceTensorEdgePolicyRequirement, InterfaceTypeParamConstraint, InterfaceTypeSnapshot,
    };
    use crate::passes::visibility_annotation::VisibilityTier;
    use radix_syntax::GenericParamKind;
    use std::collections::BTreeMap;

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "resolve".into(),
        kind: FileExportKind::Function(InterfaceCallable {
            type_params: vec![InterfaceCallableParam {
                name: "P".into(),
                kind: GenericParamKind::Policy,
                constraint: InterfaceTypeParamConstraint::Any,
                default: None,
                domain: None,
                domain_named: false,
            }],
            tensor_edge_policy_requirements: vec![InterfaceTensorEdgePolicyRequirement {
                policy_param: "P".into(),
                element_type: InterfaceTypeSnapshot::Primitive(crate::Primitive::Float),
                rank: 1,
            }],
            params: vec![],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(crate::Primitive::Int)),
            err: None,
            is_async: false,
            is_generator: false,
            mutates_receiver: Some(false),
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }),
    });
    let check = |policy: &str| {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        config.namespace_exports = BTreeMap::from([(
            "lib".into(),
            BTreeMap::from([("resolve".into(), VisibilityTier::Public)]),
        )]);
        config.file_interfaces = BTreeMap::from([("lib".into(), interface.clone())]);
        crate::test_support::analyze_source_with_config(
            &format!(
                r#"import from "./lib" let lib
class ZeroGhost {{
    fn remap(vector<signed, size 1> coord) → vector<signed, size 1> {{ return coord }}
}}
class BadGhost {{
    fn remap(vector<signed, size 1> coord) → signed {{ return 0 }}
}}
main {{ let signed x ← lib.resolve<via {policy}>() }}"#
            ),
            config,
        )
    };
    for policy in ["clamp", "ZeroGhost"] {
        let result = check(policy);
        assert!(result.is_ok(), "{policy}: {:?}", result.diagnostics);
        assert!(
            !result.tensor_edge_policies.provider_impls.is_empty(),
            "{policy}: missing provider"
        );
    }
    let bad = check("BadGhost");
    assert!(
        bad.diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::TensorLimesPolicyInvalid)),
        "{:?}",
        bad.diagnostics
    );
    for policy in ["MissingPolicy", "clampa"] {
        let result = check(policy);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::GenericPolicyArgInvalid)),
            "{policy}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn specialized_forwarding_retains_checked_dispatch_per_clone() {
    use radix_hir::visit::{HirVisitor, walk_expr};
    use radix_hir::{HirExpression, HirExpressionKind};
    let source = format!(
        "class ZeroGhost {{ fn remap(vector<signed, size 1> coord) → vector<signed, size 1> {{ return coord }} }}\nfn forward<via P>(tf32[3] base) → tf32[3] {{ return base.shift([1]).edge<via P>().materialize() }}\nmain {{\n{}\nlet tf32[3] a ← forward<via clamp>(base)\nlet tf32[3] b ← forward<via ZeroGhost>(base)\n}}",
        tensor_seed()
    );
    let mut fixture = analyze(&source);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let mut hir = fixture.result.hir.take().unwrap();
    let mut lanes = fixture.result.radix_lanes.clone();
    let mut types = fixture.result.types.clone();
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    let report = crate::passes::numeric_specialize::materialize_checked(
        &mut hir,
        &mut lanes,
        &mut types,
        &mut fixture.interner,
        &fixture.result.resolver,
        Some(&pack),
        &[],
        &[],
        crate::passes::air_specialize::SpecializationSelector::NumericHost,
        true,
    )
    .unwrap();
    assert_eq!(report.cloned_expr_ids.len(), 2);
    let source_policies = fixture.result.tensor_edge_policies.calls.clone();
    report.transfer_tensor_edge_policies(
        &mut fixture.result.tensor_edge_policies,
        &hir,
        &mut types,
        &fixture.interner,
        &fixture.result.resolver,
        Some(&pack),
    );
    for pairs in &report.cloned_expr_ids {
        let (old, new) = pairs
            .iter()
            .find(|(old, _)| source_policies.contains_key(old))
            .expect("cloned edge call");
        let old_context = fixture
            .result
            .tensor_edge_policies
            .limes_contexts
            .get(old)
            .unwrap();
        let new_context = fixture
            .result
            .tensor_edge_policies
            .limes_contexts
            .get(new)
            .unwrap();
        assert_eq!(
            pairs
                .iter()
                .find(|(source, _)| *source == old_context.shift_expression)
                .unwrap()
                .1,
            new_context.shift_expression
        );
        assert!(fixture.result.tensor_edge_policies.calls.contains_key(new));
    }
    struct Calls(Vec<radix_hir::HirId>);
    impl HirVisitor for Calls {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MethodCall(..) = &expr.kind {
                self.0.push(expr.id);
            }
            walk_expr(self, expr);
        }
    }
    let mut calls = Calls(Vec::new());
    calls.visit_program(&hir);
    let policies: Vec<_> = calls
        .0
        .iter()
        .filter_map(|id| fixture.result.tensor_edge_policies.calls.get(id))
        .collect();
    assert_eq!(
        policies.len(),
        2,
        "each specialized edge call needs a dispatch"
    );
    assert!(policies.iter().any(|p| matches!(
        p,
        ResolvedTensorEdgePolicy::Builtin(BuiltinTensorEdgePolicy::Clamp)
    )));
    assert!(
        policies
            .iter()
            .any(|p| matches!(p, ResolvedTensorEdgePolicy::Custom { .. }))
    );
}

#[test]
fn deferred_edge_capture_reports_its_own_diagnostic() {
    let source =
        include_str!("../../../../../corpus/reference/reject/tensor/edge-policy-capture.fab")
            .split_once("+++ faber\n")
            .unwrap()
            .1;
    let result = analyze(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(
        errors[0].diagnostic_id,
        Some(DiagnosticId::TensorEdgePolicyCapture)
    );
    assert_eq!(errors[0].diagnostic_id.unwrap().code(), "E1962");
    assert_eq!(errors[0].issue(), Some("tensor_edge_policy_capture"));
    let concrete = analyze(&source.replace("edge<via P>", "edge<via wrap>"));
    assert!(concrete.success(), "{:?}", concrete.diagnostics);
}
