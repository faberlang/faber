//! Semantic checking for `<via V>` compile-time policy generic parameters and call arguments.

use radix_diagnostics::DiagnosticId;
use radix_types::{GenericBindingSource, GenericPolicyArg, GenericWitness};

use crate::test_support::AnalyzedFixture;

fn accepts(fixture: &AnalyzedFixture) {
    assert!(
        fixture.is_ok(),
        "expected success, got diagnostics: {:?}",
        fixture.result.diagnostics
    );
}

fn rejects_with_id(fixture: &AnalyzedFixture, expected: DiagnosticId) {
    assert!(
        fixture.is_err(),
        "expected failure with {expected:?}, got diagnostics: {:?}",
        fixture.result.diagnostics
    );
    assert!(
        fixture
            .result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(expected)),
        "expected diagnostic {expected:?}, got: {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn accepts_a_scoped_policy_domain() {
    let named = crate::test_support::analyze_source_la(
        r"ordo Strategy {
    summa,
    alia
}

functio tag<via V ∈ Strategy>(signatus x) → signatus {
    redde x
}

incipit {
    sit signatus y ← tag<via summa>(7)
}",
    );
    accepts(&named);

    let listed = crate::test_support::analyze_source_la(
        r"functio tag<via V ∈ [par, impar] = par>(signatus x) → signatus {
    redde x
}

incipit {
    sit signatus y ← tag(7)
}",
    );
    accepts(&listed);
}

#[test]
fn scoped_policy_reports_invalid_members_without_the_unsupported_refusal() {
    for (domain, expected) in [
        (
            "[par, impar, par] = par",
            DiagnosticId::PolicyDomainDuplicateMember,
        ),
        ("[par, impar] = alia", DiagnosticId::PolicyArgOutsideDomain),
    ] {
        let source = format!(
            "functio tag<via V ∈ {domain}>(signatus x) → signatus {{ redde x }}\nincipit {{ }}"
        );
        let fixture = crate::test_support::analyze_source_la(&source);
        assert!(
            fixture.result.diagnostics.iter().any(|diag| {
                diag.kind == crate::SemanticErrorKind::OperandTypesInvalid
                    && diag.diagnostic_id == Some(expected)
            }),
            "expected SEM011:{expected:?}, got {:?}",
            fixture.result.diagnostics
        );
        rejects_with_id(&fixture, expected);
        assert!(
            !fixture
                .result
                .diagnostics
                .iter()
                .any(|diag| diag.kind == crate::SemanticErrorKind::LoweringError)
        );
    }

    let fixture = crate::test_support::analyze_source_la(
        "functio tag<via V ∈ [par, impar] = impar>(signatus x) → signatus { redde x }\nincipit { }",
    );
    accepts(&fixture);
}

#[test]
fn named_policy_domain_rejects_default_outside_enum() {
    let fixture = crate::test_support::analyze_source_la(
        "ordo Strategy { prima, secunda }\nfunctio tag<via V ∈ Strategy = alia>(signatus x) → signatus { redde x }\nincipit { }",
    );
    assert!(
        fixture.result.diagnostics.iter().any(|diag| {
            diag.kind == crate::SemanticErrorKind::OperandTypesInvalid
                && diag.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain)
        }),
        "expected SEM011:policy_arg_outside_domain, got {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn rejects_a_named_domain_that_is_not_an_enum() {
    let missing = crate::test_support::analyze_source_la(
        "functio tag<via V ∈ Strategy>(signatus x) → signatus { redde x }\nincipit { }",
    );
    rejects_with_id(&missing, DiagnosticId::UnknownType);

    let non_enum = crate::test_support::analyze_source_la(
        "typus Strategy = signatus\nfunctio tag<via V ∈ Strategy>(signatus x) → signatus { redde x }\nincipit { }",
    );
    rejects_with_id(&non_enum, DiagnosticId::UnknownType);
}

#[test]
fn binds_concrete_policy_and_records_witness() {
    let fixture = crate::test_support::analyze_source_la(
        r"functio tag<via V>(signatus x) → signatus {
    redde x
}

incipit {
    sit signatus y ← tag<via summa>(7)
}",
    );
    accepts(&fixture);
    let binding = fixture
        .result
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|row| row.bindings.iter())
        .find(|binding| fixture.interner.resolve(binding.name) == "V")
        .expect("resolved V binding");
    assert_eq!(binding.source, GenericBindingSource::Explicit);
    match binding.witness {
        GenericWitness::Policy(GenericPolicyArg::Policy(sym)) => {
            assert_eq!(fixture.interner.resolve(sym), "summa");
        }
        other => panic!("expected concrete Via(Policy) witness, got {other:?}"),
    }
}

#[test]
fn defaulted_policy_binds_the_declared_member_when_the_call_omits_it() {
    let fixture = crate::test_support::analyze_source_la(
        r"functio tag<via V = summa>(signatus x) → signatus {
    redde x
}

incipit {
    sit signatus y ← tag(7)
}",
    );
    accepts(&fixture);
    let binding = fixture
        .result
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|row| row.bindings.iter())
        .find(|binding| fixture.interner.resolve(binding.name) == "V")
        .expect("resolved V binding");
    assert_eq!(binding.source, GenericBindingSource::Defaulted);
    match binding.witness {
        GenericWitness::Policy(GenericPolicyArg::Policy(sym)) => {
            assert_eq!(fixture.interner.resolve(sym), "summa");
        }
        other => panic!("expected defaulted Via(Policy) witness, got {other:?}"),
    }
}

#[test]
fn explicit_policy_argument_overrides_the_default() {
    let fixture = crate::test_support::analyze_source_la(
        r"functio tag<via V = summa>(signatus x) → signatus {
    redde x
}

incipit {
    sit signatus y ← tag<via maxima>(7)
}",
    );
    accepts(&fixture);
    let binding = fixture
        .result
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|row| row.bindings.iter())
        .find(|binding| fixture.interner.resolve(binding.name) == "V")
        .expect("resolved V binding");
    assert_eq!(binding.source, GenericBindingSource::Explicit);
}

#[test]
fn defaulted_policy_member_still_uses_the_policy_vocabulary() {
    let fixture = crate::test_support::analyze_source_la(
        r"functio tag<via V = nonsense>(signatus x) → signatus {
    redde x
}

incipit {
    sit signatus y ← tag(7)
}",
    );
    rejects_with_id(&fixture, DiagnosticId::GenericPolicyArgInvalid);
}

#[test]
fn local_value_with_same_name_does_not_collide_with_policy_arg() {
    let fixture = crate::test_support::analyze_source_la(
        r"functio tag<via V>(signatus x) → signatus {
    redde x
}

incipit {
    sit signatus summa ← 10
    sit signatus y ← tag<via summa>(summa)
}",
    );
    accepts(&fixture);
}

#[test]
fn forwards_enclosing_policy_param() {
    let fixture = crate::test_support::analyze_source_la(
        r"functio inner<via W>(signatus x) → signatus {
    redde x
}

functio outer<via V>(signatus x) → signatus {
    redde inner<via V>(x)
}

incipit {
    sit signatus a ← inner<via summa>(1)
    sit signatus b ← outer<via maxima>(2)
}",
    );
    accepts(&fixture);
    let has_forwarded_v = fixture
        .result
        .types
        .resolved_generic_calls
        .iter()
        .any(|row| {
            row.bindings.iter().any(|b| {
                fixture.interner.resolve(b.name) == "W"
                    && b.source == GenericBindingSource::Explicit
                    && matches!(
                        b.witness,
                        GenericWitness::Policy(GenericPolicyArg::Param(sym))
                            if fixture.interner.resolve(sym) == "V"
                    )
            })
        });
    assert!(has_forwarded_v, "expected forwarded W = Param(V) binding");
}

#[test]
fn mixed_type_size_and_policy_parameters_bind_independently() {
    let fixture = crate::test_support::analyze_source_la(
        r"functio keep<T, magnitudo N, via V>(tensor<T, [N]> x) → tensor<T, [N]> {
    redde x
}

incipit {
    sit tensor<f32, [4]> t ← vacua
    sit tensor<f32, [4]> u ← keep<via summa>(t)
    sit tensor<f32, [4]> v ← keep<f32, magnitudo 4, via maxima>(t)
}",
    );
    accepts(&fixture);
}

#[test]
fn rejects_invalid_or_foreign_locale_concrete_policy_names() {
    let nonexistent = crate::test_support::analyze_source_la(
        r"functio tag<via V>(signatus x) → signatus {
    redde x
}

incipit {
    sit signatus y ← tag<via nonexistent>(7)
}",
    );
    rejects_with_id(&nonexistent, DiagnosticId::GenericPolicyArgInvalid);

    // `max` is English; Latin requires `maxima`.
    let foreign_locale = crate::test_support::analyze_source_la(
        r"functio tag<via V>(signatus x) → signatus {
    redde x
}

incipit {
    sit signatus y ← tag<via max>(7)
}",
    );
    rejects_with_id(&foreign_locale, DiagnosticId::GenericPolicyArgInvalid);
}

#[test]
fn substitutes_policy_witnesses_in_instantiated_call_signatures() {
    let ok = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus n
}

functio pass<via V>(Capsa<via V> b) → Capsa<via V> {
    redde b
}

incipit {
    sit Capsa<via summa> c ← Capsa<via summa> { n = 1 }
    sit Capsa<via summa> d ← pass<via summa>(c)
}",
    );
    accepts(&ok);

    let mismatched = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus n
}

functio pass<via V>(Capsa<via V> b) → Capsa<via V> {
    redde b
}

incipit {
    sit Capsa<via maxima> c ← Capsa<via maxima> { n = 1 }
    sit Capsa<via summa> d ← pass<via summa>(c)
}",
    );
    assert!(
        mismatched.is_err(),
        "passing Capsa<via maxima> to pass<via summa> must fail after signature policy substitution"
    );
}

#[test]
fn rejects_missing_required_policy_arg() {
    let fixture = crate::test_support::analyze_source_la(
        r"functio tag<via V>(signatus x) → signatus {
    redde x
}

incipit {
    sit signatus y ← tag(7)
}",
    );
    rejects_with_id(&fixture, DiagnosticId::GenericPolicyArgRequired);
}

#[test]
fn rejects_unmarked_forwarded_policy_param() {
    let fixture = crate::test_support::analyze_source_la(
        r"functio inner<via W>(signatus x) → signatus {
    redde x
}

functio outer<via V>(signatus x) → signatus {
    redde inner<V>(x)
}",
    );
    rejects_with_id(&fixture, DiagnosticId::ViaMarkerRequired);
}

#[test]
fn rejects_unexpected_via_marker_on_non_policy_callee() {
    let fixture = crate::test_support::analyze_source_la(
        r"functio id<T>(T x) → T {
    redde x
}

incipit {
    sit signatus y ← id<signatus, via summa>(7)
}",
    );
    rejects_with_id(&fixture, DiagnosticId::ViaMarkerUnexpected);
}

#[test]
fn rejects_enclosing_type_or_size_param_passed_with_via_marker() {
    let type_as_policy = crate::test_support::analyze_source_la(
        r"functio inner<via W>(signatus x) → signatus {
    redde x
}

functio outer<T>(T x) → signatus {
    redde inner<via T>(1)
}",
    );
    rejects_with_id(&type_as_policy, DiagnosticId::GenericTypeArgSort);

    let size_as_policy = crate::test_support::analyze_source_la(
        r"functio inner<via W>(signatus x) → signatus {
    redde x
}

functio outer<magnitudo N>(signatus x) → signatus {
    redde inner<via N>(x)
}",
    );
    rejects_with_id(&size_as_policy, DiagnosticId::GenericTypeArgSort);

    let type_param_to_policy_only = crate::test_support::analyze_source_la(
        r"functio inner<via W>(signatus x) → signatus {
    redde x
}

functio outer<T>(T x) → signatus {
    redde inner<T>(1)
}",
    );
    rejects_with_id(&type_param_to_policy_only, DiagnosticId::GenericTypeArgSort);

    let concrete_type_to_policy_only = crate::test_support::analyze_source_la(
        r"functio inner<via W>(signatus x) → signatus {
    redde x
}

incipit {
    sit signatus y ← inner<signatus>(1)
}",
    );
    rejects_with_id(
        &concrete_type_to_policy_only,
        DiagnosticId::CalleeTypeArgsUnsupported,
    );
}

#[test]
fn rejects_policy_arg_in_builtin_type_position() {
    let fixture = crate::test_support::analyze_source_la(
        r"incipit {
    sit lista<via summa> xs ← vacua
}",
    );
    rejects_with_id(&fixture, DiagnosticId::GenericPolicyArgumentInTypePosition);
}

#[test]
fn rejects_invalid_concrete_policy_name_in_applied_type() {
    let bogus_la = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus x
}

incipit {
    sit Capsa<via nonexistent> c ← Capsa<via nonexistent> { x = 1 }
}",
    );
    rejects_with_id(&bogus_la, DiagnosticId::GenericPolicyArgInvalid);

    let foreign_en_in_la = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus x
}

functio f(Capsa<via sum> c) → signatus {
    redde c.x
}",
    );
    rejects_with_id(&foreign_en_in_la, DiagnosticId::GenericPolicyArgInvalid);

    let enum_payload_bogus = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus x
}

discretio Res {
    Item { Capsa<via nonexistent> capsa }
}",
    );
    rejects_with_id(&enum_payload_bogus, DiagnosticId::GenericPolicyArgInvalid);

    let interface_method_foreign = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus x
}

implendum Porta {
    functio sume(Capsa<via sum> c) → Capsa<via summa>
}",
    );
    rejects_with_id(
        &interface_method_foreign,
        DiagnosticId::GenericPolicyArgInvalid,
    );
}

#[test]
fn forwards_enclosing_policy_param_to_a_tensor_policy_row() {
    let fixture = crate::test_support::analyze_source_la(
        r"functio rotate<magnitudo D, via Layout ∈ [interleaved, half]>(tensor<f32, [D]> x, tensor<f32, [1, D, 3]> table) → tensor<f32, [D]> {
    redde x.rope<magnitudo D, via Layout>(0, table)
}

functio mask<via Mask ∈ [full, causal]>(tensor<f32, [4, 4]> x) → tensor<f32, [4, 4]> {
    redde x.softmax<via Mask>()
}

incipit {
    sit tensor<f32, [4]> x ← vacua
    sit tensor<f32, [1, 4, 3]> table ← vacua
    sit tensor<f32, [4]> y ← rotate<magnitudo 4, via half>(x, table)
    sit tensor<f32, [4, 4]> m ← vacua
    sit tensor<f32, [4, 4]> n ← mask<via causal>(m)
}",
    );
    accepts(&fixture);
}

#[test]
fn tensor_policy_forwarding_requires_subset_at_definition() {
    for (domain, method) in [
        ("", "softmax"),
        (" ∈ [full, half]", "softmax"),
        ("", "rope"),
        (" ∈ [half, causal]", "rope"),
    ] {
        let call = if method == "rope" {
            "x.rope<magnitudo 4, via P>(0, table)"
        } else {
            "x.softmax<via P>()"
        };
        let source = format!(
            "functio f<via P{domain}>(tensor<f32, [4]> x, tensor<f32, [1, 4, 3]> table) → tensor<f32, [4]> {{ redde {call} }}\nincipit {{ }}"
        );
        let fixture = crate::test_support::analyze_source_la(&source);
        rejects_with_id(&fixture, DiagnosticId::PolicyDomainNotSubset);
    }
}

#[test]
fn genus_policy_forwarding_checks_enclosing_domain_and_shadowing() {
    let accepts_bounded = crate::test_support::analyze_source_la(
        r"functio inner<via W ∈ [full, causal]>(signatus x) → signatus {
    redde x
}

genus Attn<via Mask ∈ [full, causal]> {
    functio run(tensor<f32, [4, 4]> x) → tensor<f32, [4, 4]> {
        sit signatus y ← inner<via Mask>(1)
        redde x.softmax<via Mask>()
    }
}

incipit { }",
    );
    accepts(&accepts_bounded);

    for source in [
        r"genus Attn<via Mask ∈ [full, half]> {
    functio run(tensor<f32, [4, 4]> x) → tensor<f32, [4, 4]> {
        redde x.softmax<via Mask>()
    }
}
incipit { }",
        r"genus Attn<via Mask> {
    functio run(tensor<f32, [4, 4]> x) → tensor<f32, [4, 4]> {
        redde x.softmax<via Mask>()
    }
}
incipit { }",
        r"genus Attn<via Mask ∈ [full, causal]> {
    functio run<via Mask>(tensor<f32, [4, 4]> x) → tensor<f32, [4, 4]> {
        redde x.softmax<via Mask>()
    }
}
incipit { }",
    ] {
        let fixture = crate::test_support::analyze_source_la(source);
        rejects_with_id(&fixture, DiagnosticId::PolicyDomainNotSubset);
    }
}

#[test]
fn scoped_policy_call_membership_and_forwarding() {
    let declaration = "functio inner<via W ∈ [par, impar]>(signatus x) → signatus { redde x }\n";
    for (call, expected) in [
        (
            "incipit { sit signatus y ← inner<via summa>(1) }",
            Some(DiagnosticId::PolicyArgOutsideDomain),
        ),
        (
            "incipit { sit signatus y ← inner<via alia>(1) }",
            Some(DiagnosticId::PolicyArgOutsideDomain),
        ),
        ("incipit { sit signatus y ← inner<via par>(1) }", None),
        (
            "functio outer<via V ∈ [par]>(signatus x) → signatus { redde inner<via V>(x) }",
            None,
        ),
        (
            "functio outer<via V ∈ [par, impar, alia]>(signatus x) → signatus { redde inner<via V>(x) }",
            Some(DiagnosticId::PolicyDomainNotSubset),
        ),
        (
            "functio outer<via V>(signatus x) → signatus { redde inner<via V>(x) }",
            Some(DiagnosticId::PolicyDomainNotSubset),
        ),
    ] {
        let source = format!("{declaration}{call}\n");
        let fixture = crate::test_support::analyze_source_la(&source);
        if let Some(expected) = expected {
            rejects_with_id(&fixture, expected);
        } else {
            accepts(&fixture);
        }
    }
}

#[test]
fn scoped_policy_subset_is_directional_and_scope_is_restored() {
    let fixture = crate::test_support::analyze_source_la(
        r"functio narrow<via W ∈ [par]>(signatus x) → signatus { redde x }
functio wide<via V ∈ [par, impar]>(signatus x) → signatus { redde narrow<via V>(x) }
incipit { }",
    );
    rejects_with_id(&fixture, DiagnosticId::PolicyDomainNotSubset);

    let fixture = crate::test_support::analyze_source_la(
        r"functio inner<via W ∈ [par, impar]>(signatus x) → signatus { redde x }
functio first<via V ∈ [par]>(signatus x) → signatus { redde inner<via V>(x) }
functio second<via V>(signatus x) → signatus { redde inner<via V>(x) }
incipit { }",
    );
    rejects_with_id(&fixture, DiagnosticId::PolicyDomainNotSubset);
}

#[test]
fn bare_policy_hole_in_applied_type_requires_via() {
    for source in [
        "genus Capsa<via V> { varia signatus x }\nfunctio f(Capsa<_> c) → signatus { redde 0 }",
        "genus Capsa<via V> { varia signatus x }\nincipit { sit Capsa<_> c ← vacua }",
    ] {
        let fixture = crate::test_support::analyze_source_la(source);
        assert!(
            fixture.result.diagnostics.iter().any(|diagnostic| {
                crate::semantic_spec(diagnostic.kind).code == "SEM008"
                    && diagnostic.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::PolicyHoleRequiresVia)
            }),
            "expected SEM008:policy_hole_requires_via, got {:?}",
            fixture.result.diagnostics
        );
    }

    let type_hole = crate::test_support::analyze_source_la(
        "genus Capsa<T, via V> { varia T x }\nincipit { sit Capsa<_, via summa> c ← Capsa<signatus, via summa> { x = 1 }\nnota c.x }",
    );
    accepts(&type_hole);
    assert!(!type_hole.result.diagnostics.iter().any(|diagnostic| {
        diagnostic.diagnostic_id == Some(radix_diagnostics::DiagnosticId::PolicyHoleRequiresVia)
    }));

    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let source =
        "class Box<via V> { mut signed value }\nfn use_box(Box<_> box) → signed { return 0 }";
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    let diagnostic = fixture
        .result
        .diagnostics
        .iter()
        .find(|diagnostic| {
            crate::semantic_spec(diagnostic.kind).code == "SEM008"
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::PolicyHoleRequiresVia)
        })
        .expect("English policy-hole diagnostic");
    assert_eq!(
        &source[diagnostic.span.start as usize..diagnostic.span.end as usize],
        "_"
    );
}

#[test]
fn bare_policy_hole_in_call_requires_via() {
    for source in [
        "functio tag<via V>(signatus x) → signatus { redde x }\nincipit { sit signatus y ← tag<_>(7) }",
        "functio tag<T, via V>(T x) → T { redde x }\nincipit { sit signatus y ← tag<signatus, _>(7) }",
        "functio tag<T, magnitudo N, via V>(T x) → T { redde x }\nincipit { sit signatus y ← tag<signatus, magnitudo 4, _>(7) }",
    ] {
        let fixture = crate::test_support::analyze_source_la(source);
        assert!(
            fixture.result.diagnostics.iter().any(|diagnostic| {
                crate::semantic_spec(diagnostic.kind).code == "SEM008"
                    && diagnostic.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::PolicyHoleRequiresVia)
            }),
            "expected policy hole diagnostic, got {:?}",
            fixture.result.diagnostics
        );
    }
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let english = crate::test_support::analyze_source_with_config(
        "fn tag<via V>(signed x) → signed { return x }\nmain { let signed y ← tag<_>(7) }",
        config,
    );
    assert!(
        english.result.diagnostics.iter().any(|diagnostic| {
            crate::semantic_spec(diagnostic.kind).code == "SEM008"
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::PolicyHoleRequiresVia)
        }),
        "English diagnostic: {:?}",
        english.result.diagnostics
    );
    let fixture = crate::test_support::analyze_source_la(
        "functio tag<T, via V>(T x) → T { redde x }\nincipit { sit signatus y ← tag<_, via summa>(7) }",
    );
    accepts(&fixture);
    assert!(
        !fixture
            .result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::PolicyHoleRequiresVia)),
        "type hole must not be treated as a policy hole: {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn via_infer_hole_in_signature_is_refused() {
    let fixture = crate::test_support::analyze_source_la(
        "genus Capsa<via V> { varia signatus x }\nfunctio f(Capsa<via _> c) → signatus { redde 0 }",
    );
    assert!(
        fixture.result.diagnostics.iter().any(|diagnostic| {
            crate::semantic_spec(diagnostic.kind).code == "SEM008"
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::PolicyHoleInSignature)
        }),
        "expected SEM008:policy_hole_in_signature, got {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn via_infer_hole_unsolved_is_refused() {
    for source in [
        // Unsolved in a local annotation: no initializer witness solves it.
        "genus Capsa<via V> { varia signatus x }\nincipit { sit Capsa<via _> c ← vacua }",
        // Unsolved in a call turbofish.
        "functio tag<via V>(signatus x) → signatus { redde x }\nincipit { sit signatus y ← tag<via _>(7) }",
        // Unsolved on a tensor policy method call.
        "functio norm(tf32[4] x) → tf32[4] { redde x.softmax<via _>() }",
    ] {
        let fixture = crate::test_support::analyze_source_la(source);
        assert!(
            fixture.result.diagnostics.iter().any(|diagnostic| {
                crate::semantic_spec(diagnostic.kind).code == "SEM008"
                    && diagnostic.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::PolicyHoleUnsolved)
            }),
            "expected SEM008:policy_hole_unsolved for {source}, got {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn via_infer_hole_unsolved_is_refused_in_english_locale() {
    for source in [
        "class Box<via V> { mut signed value }\nmain { mut Box<via _> box ← empty }",
        "fn tag<via V>(signed x) → signed { return x }\nmain { let signed y ← tag<via _>(7) }",
        "class Box<via V> { mut signed value }\nfn use_box(Box<via _> box) → signed { return 0 }",
    ] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("English locale pack"),
        );
        let fixture = crate::test_support::analyze_source_with_config(source, config);
        let expected = if source.contains("use_box") {
            DiagnosticId::PolicyHoleInSignature
        } else {
            DiagnosticId::PolicyHoleUnsolved
        };
        assert!(
            fixture.result.diagnostics.iter().any(|diagnostic| {
                crate::semantic_spec(diagnostic.kind).code == "SEM008"
                    && diagnostic.diagnostic_id == Some(expected)
            }),
            "expected SEM008:{expected:?} for {source}, got {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn via_infer_function_type_slots_are_signature_positions() {
    for source in [
        "genus Capsa<via V> { varia signatus x }\nincipit { sit (Capsa<via _>) → signatus handler ← vacua }",
        "genus Capsa<via V> { varia signatus x }\nincipit { sit (signatus) → Capsa<via _> handler ← vacua }",
    ] {
        let fixture = crate::test_support::analyze_source_la(source);
        assert!(
            fixture.result.diagnostics.iter().any(|diagnostic| {
                crate::semantic_spec(diagnostic.kind).code == "SEM008"
                    && diagnostic.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::PolicyHoleInSignature)
            }),
            "expected signature refusal for {source}, got {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn via_infer_function_type_alias_slots_are_signature_positions() {
    for source in [
        "genus Capsa<via V> { varia signatus x }\ntypus Handler = (Capsa<via _>) → signatus",
        "genus Capsa<via V> { varia signatus x }\ntypus Handler = (signatus) → Capsa<via _>",
        "genus Capsa<via V> { varia signatus x }\ntypus Handler = (lista<Capsa<via _>>) → signatus",
        "genus Capsa<via V> { varia signatus x }\ntypus Handler = lista<(Capsa<via _>) → signatus>",
        "genus Capsa<via V> { varia signatus x }\ntypus Handler = (signatus) → signatus ⇥ Capsa<via _>",
    ] {
        let parsed = radix_parser::parse(crate::test_support::lex_latin(source));
        assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
        let program = parsed.program.as_ref().expect("program");
        let mut resolver = crate::Resolver::new();
        let mut types = crate::TypeTable::new();
        crate::passes::collect::collect(program, &mut resolver, &mut types).expect("collect");
        let errors =
            crate::passes::resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
                .expect_err("signature hole must be rejected during declaration type resolution");
        let diagnostic = errors
            .iter()
            .find(|diagnostic| {
                crate::semantic_spec(diagnostic.kind).code == "SEM008"
                    && diagnostic.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::PolicyHoleInSignature)
            })
            .unwrap_or_else(|| panic!("resolve diagnostics: {errors:?}"));
        assert_eq!(
            &source[diagnostic.span.start as usize..diagnostic.span.end as usize],
            "via _"
        );
        let fixture = crate::test_support::analyze_source_la(source);
        assert!(
            fixture.result.diagnostics.iter().any(|diagnostic| {
                crate::semantic_spec(diagnostic.kind).code == "SEM008"
                    && diagnostic.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::PolicyHoleInSignature)
            }),
            "expected signature refusal for {source}, got {:?}",
            fixture.result.diagnostics
        );
        assert!(
            !fixture.result.diagnostics.iter().any(|diagnostic| {
                diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::GenericSizeArgumentInTypePosition)
            }),
            "unexpected size diagnostic for {source}: {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn explicit_policy_parameter_in_function_type_alias_resolves() {
    let source = "genus Capsa<via V> { varia signatus x }\ntypus Handler<via V> = (Capsa<via V>) → Capsa<via V>";
    let parsed = radix_parser::parse(crate::test_support::lex_latin(source));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = crate::Resolver::new();
    let mut types = crate::TypeTable::new();
    crate::passes::collect::collect(program, &mut resolver, &mut types).expect("collect");
    crate::passes::resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
        .expect("explicit policy parameter must resolve");
}

#[test]
fn via_infer_function_type_alias_english_signature_is_refused() {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let source = "class Box<via V> { mut signed x }\ntype Handler = (Box<via _>) → signed";
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    assert!(
        fixture.result.diagnostics.iter().any(|diagnostic| {
            crate::semantic_spec(diagnostic.kind).code == "SEM008"
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::PolicyHoleInSignature)
        }),
        "{:?}",
        fixture.result.diagnostics
    );
    assert!(
        !fixture.result.diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::GenericSizeArgumentInTypePosition)
        }),
        "{:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn via_infer_call_checks_arguments_before_refusal() {
    let fixture = crate::test_support::analyze_source_la(
        "functio tag<via V>(signatus x) → signatus { redde x }\nincipit { sit signatus y ← tag<via _>(verum) }",
    );
    assert!(
        fixture
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::PolicyHoleUnsolved)),
        "{:?}",
        fixture.result.diagnostics
    );
    assert!(
        fixture.result.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch)),
        "argument was not checked: {:?}",
        fixture.result.diagnostics
    );
}

fn no_unresolved_policy_witness(fixture: &AnalyzedFixture) {
    for row in &fixture.result.types.resolved_generic_calls {
        for binding in &row.bindings {
            assert!(
                !matches!(
                    binding.witness,
                    GenericWitness::Policy(GenericPolicyArg::Infer(_))
                ),
                "unresolved policy hole leaked into resolved_generic_calls: {:?}",
                row.bindings
            );
        }
    }
}

#[test]
fn via_infer_solves_from_initializer_and_call_argument() {
    let fixture = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus x
}

functio fac() → Capsa<via maxima> {
    redde Capsa<via maxima> { x = 7 }
}

functio trans<via V>(Capsa<via V> c) → Capsa<via V> {
    redde c
}

incipit {
    sit Capsa<via _> a ← fac()
    sit Capsa<via _> b ← trans<via _>(a)
    sit Capsa<via maxima> c ← b
}",
    );
    accepts(&fixture);
    no_unresolved_policy_witness(&fixture);

    let binding = fixture
        .result
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|row| row.bindings.iter())
        .find(|binding| fixture.interner.resolve(binding.name) == "V")
        .expect("resolved V binding for trans<via _>");
    assert_eq!(binding.source, GenericBindingSource::Inferred);
    match binding.witness {
        GenericWitness::Policy(GenericPolicyArg::Policy(sym)) => {
            assert_eq!(fixture.interner.resolve(sym), "maxima");
        }
        other => panic!("expected inferred Policy(maxima), got {other:?}"),
    }
}

#[test]
fn via_infer_solves_from_expected_return_type() {
    let fixture = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus x
}

functio crea<via V>(signatus x) → Capsa<via V> {
    redde Capsa<via V> { x = x }
}

incipit {
    sit Capsa<via causal> c ← crea<via _>(5)
}",
    );
    accepts(&fixture);
    no_unresolved_policy_witness(&fixture);

    let binding = fixture
        .result
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|row| row.bindings.iter())
        .find(|binding| fixture.interner.resolve(binding.name) == "V")
        .expect("resolved V binding for crea<via _>");
    assert_eq!(binding.source, GenericBindingSource::Inferred);
    match binding.witness {
        GenericWitness::Policy(GenericPolicyArg::Policy(sym)) => {
            assert_eq!(fixture.interner.resolve(sym), "causal");
        }
        other => panic!("expected inferred Policy(causal), got {other:?}"),
    }
}

#[test]
fn via_infer_solves_two_independent_holes_and_partial_explicit_args() {
    let fixture = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus x
}

functio par<via A, via B>(Capsa<via A> sinistra, Capsa<via B> dextra) → signatus {
    redde sinistra.x + dextra.x
}

incipit {
    sit Capsa<via summa> s ← Capsa<via summa> { x = 1 }
    sit Capsa<via maxima> m ← Capsa<via maxima> { x = 2 }
    sit signatus p ← par<via _, via _>(s, m)
    sit signatus q ← par<via _, via maxima>(s, m)
}",
    );
    accepts(&fixture);
    no_unresolved_policy_witness(&fixture);

    assert_eq!(fixture.result.types.resolved_generic_calls.len(), 2);
    {
        use radix_hir::visit::{HirVisitor, walk_expr};
        use radix_hir::{HirExpression, HirExpressionKind, HirId};
        #[derive(Default)]
        struct Calls(Vec<HirId>);
        impl HirVisitor for Calls {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if matches!(expr.kind, HirExpressionKind::Call(..)) {
                    self.0.push(expr.id);
                }
                walk_expr(self, expr);
            }
        }
        let mut calls = Calls::default();
        calls.visit_program(fixture.result.hir.as_ref().expect("typed HIR"));
        assert_eq!(calls.0.len(), 2);
        let rows = &fixture.result.types.resolved_generic_calls;
        assert_eq!(rows[0].call_id, Some(calls.0[0]));
        assert_eq!(rows[1].call_id, Some(calls.0[1]));
        assert_ne!(rows[0].call_id, rows[1].call_id);
    }
    let first = &fixture.result.types.resolved_generic_calls[0].bindings;
    assert_eq!(first.len(), 2);
    assert_eq!(first[0].source, GenericBindingSource::Inferred);
    assert_eq!(first[1].source, GenericBindingSource::Inferred);
    match (first[0].witness, first[1].witness) {
        (
            GenericWitness::Policy(GenericPolicyArg::Policy(a)),
            GenericWitness::Policy(GenericPolicyArg::Policy(b)),
        ) => {
            assert_eq!(fixture.interner.resolve(a), "summa");
            assert_eq!(fixture.interner.resolve(b), "maxima");
        }
        other => panic!("expected independent (summa, maxima), got {other:?}"),
    }

    let second = &fixture.result.types.resolved_generic_calls[1].bindings;
    assert_eq!(second[0].source, GenericBindingSource::Inferred);
    assert_eq!(second[1].source, GenericBindingSource::Explicit);
}

#[test]
fn via_infer_preserves_forwarded_policy_parameter() {
    let fixture = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus x
}

functio interior<via V>(Capsa<via V> c) → Capsa<via V> {
    redde c
}

functio exterior<via W>(Capsa<via W> c) → Capsa<via W> {
    sit Capsa<via _> t ← interior<via _>(c)
    redde t
}

incipit {
    sit Capsa<via full> a ← Capsa<via full> { x = 3 }
    sit Capsa<via _> b ← exterior<via _>(a)
}",
    );
    accepts(&fixture);
    no_unresolved_policy_witness(&fixture);

    let forwarded = fixture
        .result
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|row| row.bindings.iter())
        .any(|binding| {
            fixture.interner.resolve(binding.name) == "V"
                && binding.source == GenericBindingSource::Inferred
                && matches!(
                    binding.witness,
                    GenericWitness::Policy(GenericPolicyArg::Param(sym))
                        if fixture.interner.resolve(sym) == "W"
                )
        });
    assert!(
        forwarded,
        "expected forwarded V = Inferred(Param(W)), got {:?}",
        fixture.result.types.resolved_generic_calls
    );
}

#[test]
fn via_infer_conflicting_witnesses_report_policy_hole_conflict() {
    let fixture = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus x
}

functio eadem<via V>(Capsa<via V> a, Capsa<via V> b) → signatus {
    redde a.x + b.x
}

incipit {
    sit Capsa<via summa> a ← Capsa<via summa> { x = 1 }
    sit Capsa<via maxima> b ← Capsa<via maxima> { x = 2 }
    sit signatus c ← eadem<via _>(a, b)
}",
    );
    let diagnostic = fixture
        .result
        .diagnostics
        .iter()
        .find(|diagnostic| {
            crate::semantic_spec(diagnostic.kind).code == "SEM008"
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::PolicyHoleConflict)
        })
        .unwrap_or_else(|| {
            panic!(
                "expected SEM008:policy_hole_conflict, got {:?}",
                fixture.result.diagnostics
            )
        });
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "existing" && arg.value == "summa")
    );
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "incoming" && arg.value == "maxima")
    );
    assert!(
        !fixture
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::PolicyHoleUnsolved)),
        "conflict must not also emit policy_hole_unsolved: {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn via_infer_unsolved_never_falls_back_to_default_policy() {
    for source in [
        "functio tag<via V = summa>(signatus x) → signatus { redde x }\nincipit { sit signatus y ← tag<via _>(7) }",
        "genus Capsa<via V = summa> { varia signatus x }\nincipit { varia Capsa<via _> c ← vacua }",
    ] {
        let fixture = crate::test_support::analyze_source_la(source);
        assert!(
            fixture.result.diagnostics.iter().any(|diagnostic| {
                crate::semantic_spec(diagnostic.kind).code == "SEM008"
                    && diagnostic.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::PolicyHoleUnsolved)
            }),
            "expected SEM008:policy_hole_unsolved for {source}, got {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn via_infer_solved_witness_enforces_policy_domains() {
    let outside = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus x
}

functio narrow<via V ∈ [full, causal]>(Capsa<via V> c) → signatus {
    redde c.x
}

incipit {
    sit Capsa<via summa> c ← Capsa<via summa> { x = 1 }
    sit signatus y ← narrow<via _>(c)
}",
    );
    rejects_with_id(&outside, DiagnosticId::PolicyArgOutsideDomain);

    let not_subset = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus x
}

functio narrow<via V ∈ [full, causal]>(Capsa<via V> c) → signatus {
    redde c.x
}

functio wide<via W>(Capsa<via W> c) → signatus {
    redde narrow<via _>(c)
}

incipit { }",
    );
    rejects_with_id(&not_subset, DiagnosticId::PolicyDomainNotSubset);

    let subset_ok = crate::test_support::analyze_source_la(
        r"genus Capsa<via V> {
    varia signatus x
}

functio narrow<via V ∈ [full, causal]>(Capsa<via V> c) → signatus {
    redde c.x
}

functio sub<via W ∈ [causal]>(Capsa<via W> c) → signatus {
    redde narrow<via _>(c)
}

incipit { }",
    );
    accepts(&subset_ok);
    no_unresolved_policy_witness(&subset_ok);
}

fn en_pass_config() -> crate::PassConfig {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    config
}

#[test]
fn mixed_bound_policy_domain_accepts_ordinary_and_bound_witnesses() {
    let declaration = r#"fn tag<via V ∈ [upper, custom]>(signed x) → signed { return x }
fn forward<via W ∈ [upper, custom]>(signed x) → signed { return tag<via W>(x) }
"#;
    for witness in ["upper", "custom"] {
        let source = format!(
            "{declaration}main {{ print tag<via {witness}>(1)\n print forward<via {witness}>(1) }}"
        );
        accepts(&crate::test_support::analyze_source_with_config(
            &source,
            en_pass_config(),
        ));
    }
    for witness in ["lower", "other", "superior"] {
        for callee in ["tag", "forward"] {
            let source = format!("{declaration}main {{ print {callee}<via {witness}>(1) }}");
            let fixture =
                crate::test_support::analyze_source_with_config(&source, en_pass_config());
            rejects_with_id(&fixture, DiagnosticId::PolicyArgOutsideDomain);
        }
    }
    let latin = crate::test_support::analyze_source_la(
        "functio tag<via V ∈ [superior, custom]>(signatus x) → signatus { redde x }\nincipit { nota tag<via custom>(1)\n nota tag<via superior>(1) }",
    );
    accepts(&latin);
}

#[test]
fn list_bisect_default_policy_is_accepted_but_unrelated_policy_is_rejected() {
    let default = crate::test_support::analyze_source_with_config(
        "main { let list<signed> xs ← [1, 2]\n print xs.bisect(1) }",
        en_pass_config(),
    );
    accepts(&default);
    let latin = crate::test_support::analyze_source_la(
        "incipit { sit lista<signatus> xs ← [1, 2]\n nota xs.biseca(1) }",
    );
    accepts(&latin);
    let invalid = crate::test_support::analyze_source_with_config(
        "main { let list<signed> xs ← [1, 2]\n print xs.bisect<via bogus>(1) }",
        en_pass_config(),
    );
    rejects_with_id(&invalid, DiagnosticId::PolicyArgOutsideDomain);
}

#[test]
fn list_bisect_bound_policies_are_locale_sealed_and_forwardable() {
    let en = crate::test_support::analyze_source_with_config(
        r#"fn search<via Bound ∈ [lower, upper]>(list<signed> xs) → signed {
    return xs.bisect<via Bound>(2)
}
main {
    let list<signed> xs ← [1, 2, 2]
    print xs.bisect<via lower>(2)
    print xs.bisect<via upper>(2)
    print search<via upper>(xs)
}"#,
        en_pass_config(),
    );
    accepts(&en);
    let words: Vec<&str> = en
        .result
        .types
        .resolved_generic_calls
        .iter()
        .filter_map(|row| row.policy_argument(&en.interner, "direction"))
        .filter_map(|arg| match arg {
            GenericPolicyArg::Policy(sym) => Some(en.interner.resolve(sym)),
            _ => None,
        })
        .collect();
    assert!(words.contains(&"inferior"));
    assert!(words.contains(&"superior"));

    let la = crate::test_support::analyze_source_la(
        "incipit { sit lista<signatus> xs ← [1, 2]\n nota xs.biseca<via superior>(2) }",
    );
    accepts(&la);
    for source in [
        "main { let list<signed> xs ← [1, 2]\n print xs.bisect<via superior>(1) }",
        "main { let list<signed> xs ← [1, 2]\n print xs.bisect<via asc>(1) }",
    ] {
        let invalid = crate::test_support::analyze_source_with_config(source, en_pass_config());
        rejects_with_id(&invalid, DiagnosticId::PolicyArgOutsideDomain);
    }
    let wide = crate::test_support::analyze_source_with_config(
        "fn search<via Bound ∈ [upper, asc]>(list<signed> xs) → signed { return xs.bisect<via Bound>(1) }\nmain {}",
        en_pass_config(),
    );
    rejects_with_id(&wide, DiagnosticId::PolicyDomainNotSubset);
    let bad_call = crate::test_support::analyze_source_with_config(
        "fn search<via Bound ∈ [lower, upper]>(list<signed> xs) → signed { return xs.bisect<via Bound>(1) }\nmain { let list<signed> xs ← [1]\n print search<via asc>(xs) }",
        en_pass_config(),
    );
    rejects_with_id(&bad_call, DiagnosticId::PolicyArgOutsideDomain);
}

#[test]
fn list_sort_direction_policy_admits_concrete_default_and_forwarded_in_en_and_la() {
    let en = crate::test_support::analyze_source_with_config(
        r#"class Item {
    mut signed key
}

fn forward_all<via Dir ∈ [asc, desc]>(mut list<signed> xs, mut list<Item> items) → list<signed> {
    xs.sort<via Dir>()
    items.sort<via Dir>(fn (Item item) ∴ item.key)
    return xs.sorted<via Dir>()
}

main {
    mut list<signed> xs ← [3, 1, 2]
    xs.sort()
    xs.sort<via asc>()
    xs.sort<via desc>()
    let list<signed> a ← xs.sorted()
    let list<signed> b ← xs.sorted<via asc>()
    let list<signed> c ← xs.sorted<via desc>()
    mut list<Item> items ← [Item { key = 2 }, Item { key = 1 }]
    items.sort(fn (Item item) ∴ item.key)
    items.sort<via asc>(fn (Item item) ∴ item.key)
    items.sort<via desc>(fn (Item item) ∴ item.key)
    let list<signed> d ← forward_all<via desc>(mut xs, mut items)
    let signed ? ← a.length() + b.length() + c.length() + d.length()
}"#,
        en_pass_config(),
    );
    accepts(&en);
    // All direct sort method rows must record canonical Latin direction witnesses.
    let directions: Vec<&str> = en
        .result
        .types
        .resolved_generic_calls
        .iter()
        .filter_map(|row| row.policy_argument(&en.interner, "direction"))
        .filter_map(|arg| match arg {
            GenericPolicyArg::Policy(sym) => Some(en.interner.resolve(sym)),
            _ => None,
        })
        .collect();
    assert_eq!(
        directions,
        vec![
            "ascendens",
            "ascendens",
            "descendens",
            "ascendens",
            "ascendens",
            "descendens",
            "ascendens",
            "ascendens",
            "descendens",
        ]
    );

    let la = crate::test_support::analyze_source_la(
        r#"functio ordo<via Dir ∈ [ascendens, descendens]>(varia lista<signatus> xs) → lista<signatus> {
    xs.ordina<via Dir>()
    redde xs.ordinata<via Dir>()
}

incipit {
    varia lista<signatus> xs ← [3, 1, 2]
    xs.ordina<via descendens>()
    sit lista<signatus> ys ← ordo<via descendens>(in xs)
    sit signatus ? ← ys.longitudo()
}"#,
    );
    accepts(&la);
}

#[test]
fn list_sort_direction_policy_rejects_invalid_foreign_wide_and_retired_keyed() {
    for (source, expected_id) in [
        (
            "main { mut list<signed> xs ← [1, 2]\n xs.sort<via full>() }",
            DiagnosticId::OrdinaPolicyInvalid,
        ),
        (
            "main { let list<signed> xs ← [1, 2]\n let list<signed> ys ← xs.sorted<via bogus>() }",
            DiagnosticId::OrdinaPolicyInvalid,
        ),
        (
            "main { mut list<signed> xs ← [1, 2]\n xs.sort<via descendens>() }",
            DiagnosticId::OrdinaPolicyInvalid,
        ),
        (
            "main { mut list<signed> xs ← [1, 2]\n xs.sort<via asc, via desc>() }",
            DiagnosticId::WrongNumberOfTypeArguments,
        ),
        (
            "main { mut list<signed> xs ← [1, 2]\n xs.sort<via _>() }",
            DiagnosticId::PolicyHoleUnsolved,
        ),
        (
            "main { mut list<signed> xs ← [1, 2]\n xs.sort<_>() }",
            DiagnosticId::PolicyHoleRequiresVia,
        ),
        (
            "fn f<via Dir>(mut list<signed> xs) { xs.sort<via Dir>() }\nmain {}",
            DiagnosticId::PolicyDomainNotSubset,
        ),
        (
            "fn f<via Dir ∈ [asc, full]>(mut list<signed> xs) { xs.sort<via Dir>() }\nmain {}",
            DiagnosticId::PolicyDomainNotSubset,
        ),
        (
            "class Item { mut signed key }\nmain { let list<Item> xs ← [Item { key = 1 }]\n let list<Item> ys ← xs.sorted<via desc>(fn (Item x) ∴ x.key) }",
            DiagnosticId::SortedKeyRetired,
        ),
        (
            "class Item { mut signed key }\nmain { let list<Item> xs ← [Item { key = 1 }]\n let list<Item> ys ← xs.sorted<via full>(fn (Item x) ∴ x.key) }",
            DiagnosticId::OrdinaPolicyInvalid,
        ),
    ] {
        let fixture = crate::test_support::analyze_source_with_config(source, en_pass_config());
        rejects_with_id(&fixture, expected_id);
    }

    let la_foreign = crate::test_support::analyze_source_la(
        "incipit { varia lista<signatus> xs ← [1, 2]\n xs.ordina<via desc>() }",
    );
    rejects_with_id(&la_foreign, DiagnosticId::OrdinaPolicyInvalid);

    let la_retired = crate::test_support::analyze_source_la(
        "genus Item { varia signatus clavis }\nincipit { sit lista<Item> xs ← [Item { clavis = 1 }]\n sit lista<Item> ys ← xs.ordinata<via descendens>(functio (Item x) ∴ x.clavis) }",
    );
    rejects_with_id(&la_retired, DiagnosticId::SortedKeyRetired);
}

#[test]
fn policy_dispatch_and_predicates_compile_for_bounded_domains() {
    let source = r"
ordo Modus {
    duplex,
    dimidium,
    recta
}

functio elige_modum<via M ∈ Modus = duplex>(signatus x) → signatus {
    sit signatus signum ← M ≡ dimidium ✓ 1 ✗ 2
    sit signatus delta
    si M ≢ recta {
        delta ← x * signum
    } secus {
        delta ← x
    }
    discerne M {
        casu duplex { redde delta + 10 }
        casu dimidium { redde delta + 20 }
        ceterum { redde delta + 30 }
    }
}

functio inline_dispatch<via D ∈ [par, impar]>(signatus x) → signatus {
    sit signatus out
    discerne D {
        casu par { out ← x + 1 }
        casu impar { out ← x - 1 }
    }
    redde out
}

functio wildcard_dispatch<via D ∈ [a, b, c]>(signatus x) → signatus {
    discerne D {
        casu a aut b { redde x + 1 }
        casu _ { redde x }
    }
}

incipit {
    nota elige_modum(3)
    nota elige_modum<via dimidium>(3)
    nota elige_modum<via recta>(3)
    nota inline_dispatch<via par>(4)
    nota wildcard_dispatch<via c>(5)
}
";
    let fixture = crate::test_support::analyze_source_la(source);
    assert!(
        fixture.result.is_ok(),
        "expected policy dispatch and predicates to check cleanly, got {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn policy_dispatch_rejects_non_exhaustive_at_definition_time() {
    // Never called from incipit — exhaustiveness must fire at definition time.
    let source = r"
functio partial<via P ∈ [a, b, c]>(signatus x) → signatus {
    discerne P {
        casu a { redde x + 1 }
        casu b { redde x + 2 }
    }
    redde x
}
";
    let fixture = crate::test_support::analyze_source_la(source);
    assert!(
        fixture.result.diagnostics.iter().any(|d| {
            crate::semantic_spec(d.kind).code == "SEM040"
                && d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::MissingCases)
        }),
        "expected SEM040:missing_cases at definition time, got {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn policy_dispatch_and_predicate_reject_foreign_member_at_definition_time() {
    let dispatch_source = r"
functio bad_arm<via P ∈ [a, b]>(signatus x) → signatus {
    discerne P {
        casu a { redde x }
        casu foreign { redde x + 1 }
        ceterum { redde x }
    }
}
";
    let fixture = crate::test_support::analyze_source_la(dispatch_source);
    assert!(
        fixture.result.diagnostics.iter().any(|d| {
            crate::semantic_spec(d.kind).code == "SEM011"
                && d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain)
        }),
        "expected SEM011:policy_arg_outside_domain for foreign arm, got {:?}",
        fixture.result.diagnostics
    );

    let pred_eq_source = r"
functio bad_eq<via P ∈ [a, b]>(signatus x) → signatus {
    redde P ≡ foreign ✓ x ✗ 0
}
";
    let fixture = crate::test_support::analyze_source_la(pred_eq_source);
    assert!(
        fixture.result.diagnostics.iter().any(|d| {
            crate::semantic_spec(d.kind).code == "SEM011"
                && d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain)
        }),
        "expected SEM011:policy_arg_outside_domain for foreign ≡ comparand, got {:?}",
        fixture.result.diagnostics
    );

    let pred_neq_source = r"
functio bad_neq<via P ∈ [a, b]>(signatus x) → signatus {
    si P ≢ foreign { redde x }
    redde 0
}
";
    let fixture = crate::test_support::analyze_source_la(pred_neq_source);
    assert!(
        fixture.result.diagnostics.iter().any(|d| {
            crate::semantic_spec(d.kind).code == "SEM011"
                && d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::PolicyArgOutsideDomain)
        }),
        "expected SEM011:policy_arg_outside_domain for foreign ≢ comparand, got {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn policy_dispatch_and_predicate_reject_unbounded_policy_param() {
    let dispatch_source = r"
functio unbounded_match<via P>(signatus x) → signatus {
    discerne P {
        casu summa { redde x }
        ceterum { redde 0 }
    }
}
";
    let fixture = crate::test_support::analyze_source_la(dispatch_source);
    assert!(
        fixture.result.diagnostics.iter().any(|d| {
            crate::semantic_spec(d.kind).code == "SEM011"
                && d.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::PolicyDispatchRequiresDomain)
        }),
        "expected SEM011:policy_dispatch_requires_domain, got {:?}",
        fixture.result.diagnostics
    );

    let pred_source = r"
functio unbounded_test<via P>(signatus x) → signatus {
    redde P ≡ summa ✓ x ✗ 0
}
";
    let fixture = crate::test_support::analyze_source_la(pred_source);
    assert!(
        fixture.result.diagnostics.iter().any(|d| {
            crate::semantic_spec(d.kind).code == "SEM011"
                && d.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::PolicyDispatchRequiresDomain)
        }),
        "expected SEM011:policy_dispatch_requires_domain, got {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn policy_dispatch_rejects_qualified_arm_and_value_position_param() {
    let qualified_source = r"
ordo Modus {
    a,
    b
}
functio qualified<via P ∈ Modus>(signatus x) → signatus {
    discerne P {
        casu Modus.a { redde x }
        ceterum { redde 0 }
    }
}
";
    let fixture = crate::test_support::analyze_source_la(qualified_source);
    assert!(
        fixture.result.diagnostics.iter().any(|d| {
            crate::semantic_spec(d.kind).code == "SEM011"
                && d.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::PolicyDispatchPatternInvalid)
        }),
        "expected SEM011:policy_dispatch_pattern_invalid for qualified arm, got {:?}",
        fixture.result.diagnostics
    );

    let value_pos_source = r"
functio value_use<via P ∈ [a, b]>() → signatus {
    sit _ v ← P
    redde 0
}
";
    let fixture = crate::test_support::analyze_source_la(value_pos_source);
    assert!(
        fixture
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::NameNotValue)),
        "expected value-position refusal SEM001:name_not_value, got {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn via_infer_solves_alongside_type_and_size_holes() {
    let fixture = crate::test_support::analyze_source_with_config(
        r"class Wrap<T, size N, via V> {
    let tensor<T, [N]> data
}

fn process<T, size N, via V>(Wrap<T, size N, via V> w) → T {
    return w.data[[0]]
}

main {
    let tensor<f32, [4]> t ← tf32[4] {}
    let Wrap<f32, size 4, via desc> w ← Wrap<f32, size 4, via desc> { data = t }
    let Wrap<_, size _, via _> w2 ← w
    let f32 a ← process<f32, size 4, via _>(w2)
    let f32 b ← process<_, via _>(w2)
}",
        en_pass_config(),
    );
    accepts(&fixture);
    no_unresolved_policy_witness(&fixture);
}

#[test]
fn via_infer_solves_nested_call_holes_from_enclosing_annotation() {
    let fixture = crate::test_support::analyze_source_with_config(
        r"class Box<via V> {
    mut signed value
}

fn create<via V ∈ [full, causal]>(signed x) → Box<via V> {
    return Box<via V> { value = x }
}

fn pass<via V>(Box<via V> b) → Box<via V> {
    return b
}

main {
    let Box<via full> x ← pass<via _>(create<via _>(1))
    let _ y ← pass<via _>(create<via _>(2))
    let Box<via causal> z ← y
}",
        en_pass_config(),
    );
    accepts(&fixture);
    no_unresolved_policy_witness(&fixture);

    let solved: Vec<&str> = fixture
        .result
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|row| row.bindings.iter())
        .filter(|binding| fixture.interner.resolve(binding.name) == "V")
        .map(|binding| {
            assert_eq!(binding.source, GenericBindingSource::Inferred);
            match binding.witness {
                GenericWitness::Policy(GenericPolicyArg::Policy(sym)) => {
                    fixture.interner.resolve(sym)
                }
                other => panic!("expected inferred Policy witness, got {other:?}"),
            }
        })
        .collect();
    assert_eq!(
        solved.iter().filter(|&&name| name == "full").count(),
        2,
        "expected both pass<via _> and create<via _> to resolve to full, got {solved:?}"
    );
    assert_eq!(
        solved.iter().filter(|&&name| name == "causal").count(),
        2,
        "expected both deferred flow-constrained calls to resolve to causal, got {solved:?}"
    );
}

#[test]
fn via_infer_unconstrained_nested_call_holes_still_refuse_unsolved() {
    let fixture = crate::test_support::analyze_source_with_config(
        r"class Box<via V> {
    mut signed value
}

fn create<via V>(signed x) → Box<via V> {
    return Box<via V> { value = x }
}

fn pass<via V>(Box<via V> b) → Box<via V> {
    return b
}

main {
    let _ x ← pass<via _>(create<via _>(1))
}",
        en_pass_config(),
    );
    assert!(
        fixture.result.diagnostics.iter().any(|diagnostic| {
            crate::semantic_spec(diagnostic.kind).code == "SEM008"
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::PolicyHoleUnsolved)
        }),
        "expected SEM008:policy_hole_unsolved, got {:?}",
        fixture.result.diagnostics
    );
    no_unresolved_policy_witness(&fixture);
}

#[test]
fn via_infer_nested_call_holes_enforce_domains_after_solving() {
    for (outer_policy, expected_id) in [
        ("wrong", DiagnosticId::PolicyArgOutsideDomain),
        ("sum", DiagnosticId::PolicyArgOutsideDomain),
    ] {
        let source = format!(
            r"class Box<via V> {{
    mut signed value
}}

fn create<via V ∈ [full, causal]>(signed x) → Box<via V> {{
    return Box<via V> {{ value = x }}
}}

fn pass<via V>(Box<via V> b) → Box<via V> {{
    return b
}}

main {{
    let Box<via {outer_policy}> x ← pass<via _>(create<via _>(1))
}}"
        );
        let fixture = crate::test_support::analyze_source_with_config(&source, en_pass_config());
        rejects_with_id(&fixture, expected_id);
        assert!(
            !fixture
                .result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::PolicyHoleUnsolved)),
            "solved domain violation for {outer_policy} must not report policy_hole_unsolved: {:?}",
            fixture.result.diagnostics
        );
        no_unresolved_policy_witness(&fixture);
    }

    // Forwarded enclosing policy parameters keep their declared domain snapshot
    // across deferred inner-call finalization.
    let subset_ok = crate::test_support::analyze_source_with_config(
        r"class Box<via V> {
    mut signed value
}

fn create<via V ∈ [full, causal]>(signed x) → Box<via V> {
    return Box<via V> { value = x }
}

fn pass<via V>(Box<via V> b) → Box<via V> {
    return b
}

fn outer<via W ∈ [causal]>(signed x) → Box<via W> {
    return pass<via _>(create<via _>(x))
}

main { }",
        en_pass_config(),
    );
    accepts(&subset_ok);
    no_unresolved_policy_witness(&subset_ok);

    let not_subset = crate::test_support::analyze_source_with_config(
        r"class Box<via V> {
    mut signed value
}

fn create<via V ∈ [full, causal]>(signed x) → Box<via V> {
    return Box<via V> { value = x }
}

fn pass<via V>(Box<via V> b) → Box<via V> {
    return b
}

fn outer<via W>(signed x) → Box<via W> {
    return pass<via _>(create<via _>(x))
}

main { }",
        en_pass_config(),
    );
    rejects_with_id(&not_subset, DiagnosticId::PolicyDomainNotSubset);
    no_unresolved_policy_witness(&not_subset);
}

#[test]
fn nominal_direction_policy_accepts_default_and_rejects_invalid_and_foreign() {
    let en_ok = crate::test_support::analyze_source_with_config(
        r#"
class Ordered<K, V, via Dir ∈ [asc, desc] = asc> {
    mut list<K> index = []
}
fn make<K, V, via Dir ∈ [asc, desc] = asc>() → Ordered<K, V, via Dir> {
    return Ordered {}
}
main {
    let Ordered<string, signed> a ← make<string, signed>()
    let Ordered<string, signed, via asc> b ← make<string, signed, via asc>()
    let Ordered<string, signed, via desc> c ← make<string, signed, via desc>()
    let Ordered<string, signed, via asc> d ← a
    let signed ? ← b.index.length() + c.index.length() + d.index.length()
}
"#,
        en_pass_config(),
    );
    accepts(&en_ok);

    let la_ok = crate::test_support::analyze_source_la(
        r#"
genus Ordinata<K, V, via Dir ∈ [ascendens, descendens] = ascendens> {
    varia lista<K> index = []
}
functio crea<K, V, via Dir ∈ [ascendens, descendens] = ascendens>() → Ordinata<K, V, via Dir> {
    redde Ordinata {}
}
incipit {
    sit Ordinata<textus, signatus> a ← crea<textus, signatus>()
    sit Ordinata<textus, signatus, via descendens> b ← crea<textus, signatus, via descendens>()
    sit signatus ? ← a.index.longitudo() + b.index.longitudo()
}
"#,
    );
    accepts(&la_ok);

    for (source, expected_id) in [
        (
            r#"
class Ordered<K, V, via Dir ∈ [asc, desc] = asc> {
    mut list<K> index = []
}
main {
    let Ordered<string, signed, via sum> m ← Ordered {}
    let signed ? ← m.index.length()
}
"#,
            DiagnosticId::PolicyArgOutsideDomain,
        ),
        (
            r#"
class Ordered<K, V, via Dir ∈ [asc, desc] = asc> {
    mut list<K> index = []
}
main {
    let Ordered<string, signed, via descendens> m ← Ordered {}
    let signed ? ← m.index.length()
}
"#,
            DiagnosticId::PolicyArgOutsideDomain,
        ),
    ] {
        let fixture = crate::test_support::analyze_source_with_config(source, en_pass_config());
        rejects_with_id(&fixture, expected_id);
    }

    let la_foreign = crate::test_support::analyze_source_la(
        r#"
genus Ordinata<K, V, via Dir ∈ [ascendens, descendens] = ascendens> {
    varia lista<K> index = []
}
incipit {
    sit Ordinata<textus, signatus, via desc> m ← Ordinata {}
    sit signatus ? ← m.index.longitudo()
}
"#,
    );
    rejects_with_id(&la_foreign, DiagnosticId::PolicyArgOutsideDomain);
}

#[test]
fn scoped_policy_members_keep_authored_identity_with_builtin_default() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    let check = |word: &str| {
        let source = format!(
            r#"enum Strategy {{ sum, custom }}
fn tag<via V ∈ Strategy = sum>(signed x) → signed {{ return x }}
fn forward<via V ∈ Strategy>(signed x) → signed {{ return tag<via V>(x) }}
main {{ let signed a ← tag(1)
 let signed b ← forward<via {word}>(2) }}"#
        );
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(pack.clone());
        crate::test_support::analyze_source_with_config(&source, config)
    };
    let fixture = check("custom");
    accepts(&fixture);
    let function = fixture
        .result
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| {
            if let radix_hir::HirItemKind::Function(f) = &item.kind {
                (fixture.interner.resolve(f.name) == "tag").then_some(f)
            } else {
                None
            }
        })
        .expect("tag");
    let Some(radix_hir::HirTypeParamDomain::Named { members, .. }) =
        &function.type_params[0].domain
    else {
        panic!("named domain")
    };
    assert_eq!(
        members
            .iter()
            .map(|s| fixture.interner.resolve(*s))
            .collect::<Vec<_>>(),
        ["sum", "custom"]
    );
    let witnesses: Vec<_> = fixture
        .result
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|r| &r.bindings)
        .filter_map(|b| {
            if let GenericWitness::Policy(GenericPolicyArg::Policy(s)) = b.witness {
                Some(fixture.interner.resolve(s))
            } else {
                None
            }
        })
        .collect();
    assert!(witnesses.contains(&"sum"), "{witnesses:?}");
    assert!(witnesses.contains(&"custom"), "{witnesses:?}");
    rejects_with_id(&check("other"), DiagnosticId::PolicyArgOutsideDomain);
}

#[test]
fn forwarded_bisect_domain_seals_foreign_bound_spelling() {
    // A list domain that names the Latin upper bound in an English file keeps
    // that literal identifier in the declaration, so forwarding it to bisect
    // refuses it against bisect's active-locale bound vocabulary.
    for source in [
        r#"fn search<via Bound ∈ [superior]>(list<signed> xs) → signed {
    return xs.bisect<via Bound>(1)
}
main { }"#,
        r#"fn search<via Bound ∈ [superior] = superior>(list<signed> xs) → signed {
    return xs.bisect<via Bound>(1)
}
main { }"#,
        r#"fn search<via Bound ∈ [lower, superior]>(list<signed> xs) → signed {
    return xs.bisect<via Bound>(1)
}
main { }"#,
        r#"fn search<via Bound ∈ [lower, superior] = superior>(list<signed> xs) → signed {
    return xs.bisect<via Bound>(1)
}
main {
    let list<signed> xs ← [1, 2]
    print search(xs)
}"#,
        r#"fn search<via Bound ∈ [ascendens, descendens]>(list<signed> xs) → signed {
    return xs.bisect<via Bound>(1)
}
main { }"#,
    ] {
        let fixture = crate::test_support::analyze_source_with_config(source, en_pass_config());
        rejects_with_id(&fixture, DiagnosticId::PolicyDomainNotSubset);
    }

    // Mirror the seal in Latin: an English bound spelling is foreign there. It
    // survives canonicalization unchanged, so it must not reach bisect through
    // forwarding or a default witness; the forwarded subset check refuses it
    // against bisect's canonical members.
    for source in [
        r#"functio quaere<via Bound ∈ [upper]>(lista<signatus> xs) → signatus {
    redde xs.biseca<via Bound>(1)
}
incipit { }"#,
        r#"functio quaere<via Bound ∈ [upper] = upper>(lista<signatus> xs) → signatus {
    redde xs.biseca<via Bound>(1)
}
incipit { }"#,
        // Mixed domain: Latin `superior` canonicalizes while `upper` stays foreign.
        r#"functio quaere<via Bound ∈ [superior, upper]>(lista<signatus> xs) → signatus {
    redde xs.biseca<via Bound>(1)
}
incipit { }"#,
        // The default supplies the foreign spelling when the call omits a witness.
        r#"functio quaere<via Bound ∈ [inferior, upper] = upper>(lista<signatus> xs) → signatus {
    redde xs.biseca<via Bound>(1)
}
incipit {
    sit lista<signatus> xs ← [1, 2]
    nota quaere(xs)
}"#,
    ] {
        let fixture = crate::test_support::analyze_source_la(source);
        rejects_with_id(&fixture, DiagnosticId::PolicyDomainNotSubset);
    }

    // Paired direct-versus-forwarded: the direct call refuses the same spelling.
    let direct = crate::test_support::analyze_source_with_config(
        r#"fn search<via Bound ∈ [lower, upper]>(list<signed> xs) → signed {
    return xs.bisect<via Bound>(1)
}
main {
    let list<signed> xs ← [1, 2]
    print xs.bisect<via superior>(1)
}"#,
        en_pass_config(),
    );
    rejects_with_id(&direct, DiagnosticId::PolicyArgOutsideDomain);

    let la_direct = crate::test_support::analyze_source_la(
        r#"functio quaere<via Bound ∈ [inferior, superior]>(lista<signatus> xs) → signatus {
    redde xs.biseca<via Bound>(1)
}
incipit {
    sit lista<signatus> xs ← [1, 2]
    nota xs.biseca<via upper>(1)
}"#,
    );
    rejects_with_id(&la_direct, DiagnosticId::PolicyArgOutsideDomain);

    // Already-canonicalized descriptors from valid localized declarations stay
    // usable through forwarding, with and without a default witness.
    let en = crate::test_support::analyze_source_with_config(
        r#"fn search<via Bound ∈ [lower, upper] = upper>(list<signed> xs) → signed {
    return xs.bisect<via Bound>(1)
}
main {
    let list<signed> xs ← [1, 2]
    print search(xs)
    print search<via lower>(xs)
}"#,
        en_pass_config(),
    );
    accepts(&en);
    let la = crate::test_support::analyze_source_la(
        r#"functio quaere<via Bound ∈ [inferior, superior] = superior>(lista<signatus> xs) → signatus {
    redde xs.biseca<via Bound>(1)
}
incipit {
    sit lista<signatus> xs ← [1, 2]
    nota quaere(xs)
    nota quaere<via inferior>(xs)
}"#,
    );
    accepts(&la);
}

#[test]
fn forwarded_genus_bisect_domain_seals_foreign_bound_spelling() {
    // A genus policy domain reaches its method bodies, so the same foreign
    // spelling must not enter bisect through a genus-level declaration either.
    let genus = crate::test_support::analyze_source_with_config(
        r#"class Search<via Bound ∈ [superior]> {
    fn find(list<signed> xs) → signed {
        return xs.bisect<via Bound>(1)
    }
}
main { }"#,
        en_pass_config(),
    );
    rejects_with_id(&genus, DiagnosticId::PolicyDomainNotSubset);

    let genus_default = crate::test_support::analyze_source_with_config(
        r#"class Search<via Bound ∈ [lower, superior] = superior> {
    fn find(list<signed> xs) → signed {
        return xs.bisect<via Bound>(1)
    }
}
main { }"#,
        en_pass_config(),
    );
    rejects_with_id(&genus_default, DiagnosticId::PolicyDomainNotSubset);

    // The same refusal holds in Latin for an English bound spelling, whether
    // the genus domain forwards it or its default supplies it.
    let la_genus = crate::test_support::analyze_source_la(
        r#"genus Quaesitum<via Bound ∈ [upper]> {
    functio inveni(lista<signatus> xs) → signatus {
        redde xs.biseca<via Bound>(1)
    }
}
incipit { }"#,
    );
    rejects_with_id(&la_genus, DiagnosticId::PolicyDomainNotSubset);

    let la_genus_default = crate::test_support::analyze_source_la(
        r#"genus Quaesitum<via Bound ∈ [inferior, upper] = upper> {
    functio inveni(lista<signatus> xs) → signatus {
        redde xs.biseca<via Bound>(1)
    }
}
incipit { }"#,
    );
    rejects_with_id(&la_genus_default, DiagnosticId::PolicyDomainNotSubset);

    let la = crate::test_support::analyze_source_la(
        r#"genus Quaesitum<via Bound ∈ [inferior, superior] = superior> {
    functio inveni(lista<signatus> xs) → signatus {
        redde xs.biseca<via Bound>(1)
    }
}
incipit { }"#,
    );
    accepts(&la);
}

#[test]
fn listed_reduction_domains_preserve_literal_identity_into_exports() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap();
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    let fixture = crate::test_support::analyze_source_with_config(
        r#"fn fold<via V ∈ [sum, product] = sum>(signed x) → signed {
    return x
}
class Scores<via M ∈ [sum, max] = sum> {
    mut signed value
}
main { }"#,
        config,
    );
    accepts(&fixture);
    let hir = fixture.result.hir.as_ref().unwrap();
    let resolve = |sym| fixture.interner.resolve(sym).to_owned();
    let members = |domain: &radix_hir::HirTypeParamDomain| match domain {
        radix_hir::HirTypeParamDomain::Members(members) => members
            .iter()
            .map(|member| resolve(*member))
            .collect::<Vec<_>>(),
        radix_hir::HirTypeParamDomain::Named { .. } => panic!("expected a listed domain"),
    };
    let function = hir
        .items
        .iter()
        .find_map(|item| {
            if let radix_hir::HirItemKind::Function(function) = &item.kind
                && resolve(function.name) == "fold"
            {
                Some(function)
            } else {
                None
            }
        })
        .expect("fold");
    assert_eq!(
        members(function.type_params[0].domain.as_ref().expect("domain")),
        ["sum", "product"]
    );
    let Some(radix_types::SemanticGenericParamDefault::PolicyName(default)) =
        function.type_params[0].default
    else {
        panic!("expected a policy default")
    };
    assert_eq!(resolve(default), "sum");

    let scores = fixture.interner.lookup("Scores").expect("Scores");
    let def_id = fixture.result.resolver.lookup(scores).expect("Scores def");
    let descriptor = &fixture
        .result
        .resolver
        .generic_param_descriptors(def_id)
        .expect("descriptors")[0];
    let domain = descriptor.domain.as_ref().expect("descriptor domain");
    assert_eq!(
        domain
            .members
            .iter()
            .map(|member| resolve(*member))
            .collect::<Vec<_>>(),
        ["sum", "max"]
    );
    let Some(radix_types::SemanticGenericParamDefault::PolicyName(default)) = descriptor.default
    else {
        panic!("expected a descriptor policy default")
    };
    assert_eq!(resolve(default), "sum");
}

#[test]
fn listed_reduction_policy_direct_and_forwarded_members_agree() {
    let decl = r#"fn tag<via V ∈ [sum, custom]>(signed x) → signed { return x }
fn forward<via W ∈ [sum, custom]>(signed x) → signed { return tag<via W>(x) }
"#;
    for word in ["sum", "custom"] {
        for callee in ["tag", "forward"] {
            let source = format!("{decl}main {{ print {callee}<via {word}>(1) }}");
            accepts(&crate::test_support::analyze_source_with_config(
                &source,
                en_pass_config(),
            ));
        }
    }
    for callee in ["tag", "forward"] {
        let source = format!("{decl}main {{ print {callee}<via max>(1) }}");
        rejects_with_id(
            &crate::test_support::analyze_source_with_config(&source, en_pass_config()),
            DiagnosticId::PolicyArgOutsideDomain,
        );
    }
    let source = format!(
        "{decl}fn bad<via W ∈ [sum, max]>(signed x) → signed {{ return tag<via W>(x) }}\nmain {{ }}"
    );
    rejects_with_id(
        &crate::test_support::analyze_source_with_config(&source, en_pass_config()),
        DiagnosticId::PolicyDomainNotSubset,
    );
}

#[test]
fn listed_reduction_policy_seals_foreign_canonical_spelling() {
    let direct = crate::test_support::analyze_source_with_config(
        "fn tag<via V ∈ [sum]>(signed x) → signed { return x }\nmain { print tag<via summa>(1) }",
        en_pass_config(),
    );
    rejects_with_id(&direct, DiagnosticId::PolicyArgOutsideDomain);
    let forwarded = crate::test_support::analyze_source_with_config(
        "fn tag<via V ∈ [sum]>(signed x) → signed { return x }\nfn forward<via W ∈ [summa]>(signed x) → signed { return tag<via W>(x) }\nmain { }",
        en_pass_config(),
    );
    rejects_with_id(&forwarded, DiagnosticId::PolicyDomainNotSubset);
}

#[test]
fn named_enum_member_is_not_a_reduction_identity() {
    // The authored variant `summa` and the English reduction word `sum` are
    // distinct identities even though the word resolves to the canonical
    // builtin `summa`: a named enum domain compares its witnesses literally.
    let declared = "enum Strategy { summa, custom }\nfn tag<via V ∈ Strategy>(signed x) → signed { return x }\nfn forward<via W ∈ Strategy>(signed x) → signed { return tag<via W>(x) }\n";
    for callee in ["tag", "forward"] {
        let accepted = crate::test_support::analyze_source_with_config(
            &format!("{declared}main {{ print {callee}<via summa>(1) }}"),
            en_pass_config(),
        );
        accepts(&accepted);
        let rejected = crate::test_support::analyze_source_with_config(
            &format!("{declared}main {{ print {callee}<via sum>(1) }}"),
            en_pass_config(),
        );
        rejects_with_id(&rejected, DiagnosticId::PolicyArgOutsideDomain);
    }
    let collision = format!(
        "{declared}fn listed<via W ∈ [sum]>(signed x) → signed {{ return tag<via W>(x) }}\nmain {{ }}"
    );
    rejects_with_id(
        &crate::test_support::analyze_source_with_config(&collision, en_pass_config()),
        DiagnosticId::PolicyDomainNotSubset,
    );
    let reverse = format!(
        "{declared}fn listed<via W ∈ [sum]>(signed x) → signed {{ return x }}\nfn bad<via W ∈ Strategy>(signed x) → signed {{ return listed<via W>(x) }}\nmain {{ }}"
    );
    rejects_with_id(
        &crate::test_support::analyze_source_with_config(&reverse, en_pass_config()),
        DiagnosticId::PolicyDomainNotSubset,
    );
    let ordinary = "enum Strategy { custom }\nfn tag<via V ∈ Strategy>(signed x) → signed { return x }\nfn forward<via W ∈ [custom]>(signed x) → signed { return tag<via W>(x) }\nmain { print forward<via custom>(1) }";
    accepts(&crate::test_support::analyze_source_with_config(
        ordinary,
        en_pass_config(),
    ));
}

#[test]
fn named_direction_collision_keeps_enum_identity() {
    let source = r#"enum Strategy { asc, custom }
fn tag<via V ∈ Strategy = asc>(signed x) → signed { return x }
main { print tag(1)
 print tag<via asc>(2) }"#;
    let fixture = crate::test_support::analyze_source_with_config(source, en_pass_config());
    accepts(&fixture);
    let witnesses: Vec<_> = fixture
        .result
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|r| &r.bindings)
        .filter_map(|b| match b.witness {
            GenericWitness::Policy(GenericPolicyArg::Policy(s)) => {
                Some(fixture.interner.resolve(s))
            }
            _ => None,
        })
        .collect();
    assert_eq!(witnesses, ["asc", "asc"]);
}

#[test]
fn named_builtin_domain_direct_and_inferred_witness_agree() {
    let source = r#"enum Strategy { asc, custom }
class Box<via V ∈ Strategy> { mut signed x }
fn tag<via V ∈ Strategy>(Box<via V> box) → signed { return box.x }
main { let Box<via asc> box ← Box<via asc> { x = 1 }
 print tag<via asc>(box)
 print tag<via _>(box) }"#;
    for word in ["asc", "sum", "summa"] {
        let source = source.replace("asc", word);
        let fixture = crate::test_support::analyze_source_with_config(&source, en_pass_config());
        accepts(&fixture);
        let witnesses: Vec<_> = fixture
            .result
            .types
            .resolved_generic_calls
            .iter()
            .flat_map(|r| &r.bindings)
            .filter_map(|b| match b.witness {
                GenericWitness::Policy(GenericPolicyArg::Policy(s)) => {
                    Some(fixture.interner.resolve(s))
                }
                _ => None,
            })
            .collect();
        assert_eq!(witnesses, [word, word]);
    }
    let wrong = r#"enum Strategy { summa }
class Box<via V ∈ Strategy> { mut signed x }
main { let Box<via sum> box ← Box<via sum> { x = 1 } }"#;
    rejects_with_id(
        &crate::test_support::analyze_source_with_config(wrong, en_pass_config()),
        DiagnosticId::PolicyArgOutsideDomain,
    );
}

#[test]
fn named_reduction_collision_inferred_forwarding_is_not_a_builtin_subset() {
    let declarations = r#"enum Strategy { summa }
class Box<via V> { mut signed x }
fn target<via V ∈ [sum]>(Box<via V> box) → signed { return box.x }
"#;
    for arg in ["V", "_"] {
        let source = format!(
            "{declarations}fn forward<via V ∈ Strategy>(Box<via V> box) → signed {{ return target<via {arg}>(box) }}\nmain {{ }}"
        );
        rejects_with_id(
            &crate::test_support::analyze_source_with_config(&source, en_pass_config()),
            DiagnosticId::PolicyDomainNotSubset,
        );
    }
}

#[test]
fn listed_reduction_nominal_seals_foreign_key() {
    let source = "class Box<via V ∈ [sum]> { mut signed x }\nmain { let Box<via summa> box ← Box<via summa> { x = 1 } }";
    let fixture = crate::test_support::analyze_source_with_config(source, en_pass_config());
    rejects_with_id(&fixture, DiagnosticId::PolicyArgOutsideDomain);
}

#[test]
fn named_reduction_collision_is_not_a_builtin_subset() {
    let source = r#"enum Strategy { sum, custom }
fn target<via V ∈ [sum]>(signed x) → signed { return x }
fn forward<via V ∈ Strategy>(signed x) → signed { return target<via V>(x) }
main { }"#;
    let fixture = crate::test_support::analyze_source_with_config(source, en_pass_config());
    rejects_with_id(&fixture, DiagnosticId::PolicyDomainNotSubset);
}

#[test]
fn listed_domain_with_builtin_word_matches_and_tests_literally() {
    let source = r#"
fn summarize<via Mode ∈ [sum, peak] = sum>(list<f64> xs) → f64 {
    match Mode {
        case sum {
            mut f64 total ← 0.0
            for from xs let v { total ← total + v }
            return total
        }
        case peak {
            mut f64 best ← 0.0
            for from xs let v {
                if v ≻ best { best ← v }
            }
            return best
        }
    }
}

fn is_sum<via Mode ∈ [sum, peak] = sum>() → bool {
    return Mode ≡ sum
}

main {
    let list<f64> xs ← [1.0, 4.0, 2.0]
    let f64 a ← summarize(xs)
    let f64 b ← summarize<via sum>(xs)
    let f64 c ← summarize<via peak>(xs)
    let bool d ← is_sum()
    let bool e ← is_sum<via peak>()
    print a, b, c, d, e
}
"#;
    let fixture = crate::test_support::analyze_source_with_config(source, en_pass_config());
    accepts(&fixture);

    // Canonical Latin `summa` is not the English listed member `sum` in `match` or `≡`.
    let bad_case = r#"
fn summarize<via Mode ∈ [sum, peak] = sum>(signed x) → signed {
    match Mode {
        case summa { return x }
        case peak { return x }
    }
}
main { }
"#;
    rejects_with_id(
        &crate::test_support::analyze_source_with_config(bad_case, en_pass_config()),
        DiagnosticId::PolicyArgOutsideDomain,
    );

    let bad_test = r#"
fn is_sum<via Mode ∈ [sum, peak] = sum>() → bool {
    return Mode ≡ summa
}
main { }
"#;
    rejects_with_id(
        &crate::test_support::analyze_source_with_config(bad_test, en_pass_config()),
        DiagnosticId::PolicyArgOutsideDomain,
    );
}

#[test]
fn listed_domain_keeps_distinct_localized_spellings_separate() {
    let source = r#"
fn pick_reduction<via R ∈ [sum, summa] = sum>() → signed {
    match R {
        case sum { return 1 }
        case summa { return 2 }
    }
}

fn pick_direction<via D ∈ [asc, ascendens] = asc>() → signed {
    if D ≡ asc { return 1 }
    if D ≡ ascendens { return 2 }
    return 0
}

fn pick_bound<via B ∈ [lower, inferior] = lower>() → signed {
    match B {
        case lower { return 1 }
        case inferior { return 2 }
    }
}

main {
    print pick_reduction(), pick_reduction<via sum>(), pick_reduction<via summa>()
    print pick_direction(), pick_direction<via asc>(), pick_direction<via ascendens>()
    print pick_bound(), pick_bound<via lower>(), pick_bound<via inferior>()
}
"#;
    let fixture = crate::test_support::analyze_source_with_config(source, en_pass_config());
    accepts(&fixture);
}

#[test]
fn listed_domain_forwarding_validates_contextually_at_builtin_consumers() {
    let valid = r#"
fn fold<via Op ∈ [sum, product] = sum>(tf32[4] xs) → f32 {
    return reduce via Op from xs let x { return x }
}

fn order<via Dir ∈ [asc, desc] = asc>(list<signed> xs) → list<signed> {
    let list<signed> a ← sort via Dir from xs
    let list<signed> b ← a.sorted<via Dir>()
    let list<signed> idx ← b.argsort<via Dir>()
    let [vals, top_idx] ← b.topk<via Dir>(1)
    let signed ? ← idx.length() + vals.length() + top_idx.length()
    return b
}

fn search<via Bound ∈ [lower, upper] = lower>(list<signed> xs) → signed {
    return xs.bisect<via Bound>(2)
}

fn scatter_fwd<via Op ∈ [sum, product] = sum>(tf32[2, 3] x, tensor<i32, [2]> ids, tf32[2, 2] values) → tf32[2, 3] {
    return x.scatter<via Op>(axis 1, ids, values)
}

main {
    let tf32[4] ts ← empty
    let f32 ? ← fold(ts) + fold<via product>(ts)
    let list<signed> xs ← [3, 1, 2]
    let signed ? ← order(xs).length() + order<via desc>(xs).length() + search(xs) + search<via upper>(xs)
    let tf32[2, 3] x ← empty
    let tensor<i32, [2]> ids ← empty
    let tf32[2, 2] values ← empty
    let tf32[2, 3] ? ← scatter_fwd(x, ids, values)
    let tf32[2, 3] ? ← scatter_fwd<via product>(x, ids, values)
}
"#;
    accepts(&crate::test_support::analyze_source_with_config(
        valid,
        en_pass_config(),
    ));

    // Forwarding a foreign or unsupported spelling to a built-in consumer is
    // rejected at the consumer site without mutating the declared domain.
    for (source, expected) in [
        (
            r#"
fn order_bad<via Dir ∈ [asc, ascendens]>(list<signed> xs) → list<signed> {
    return xs.sorted<via Dir>()
}
main { }
"#,
            DiagnosticId::PolicyDomainNotSubset,
        ),
        (
            r#"
fn topk_bad<via Dir ∈ [asc, peak]>(list<signed> xs) → tuple<list<signed>, list<signed>> {
    return xs.topk<via Dir>(1)
}
main { }
"#,
            DiagnosticId::PolicyDomainNotSubset,
        ),
        (
            r#"
fn argsort_bad<via Dir ∈ [asc, descendens]>(list<signed> xs) → list<signed> {
    return xs.argsort<via Dir>()
}
main { }
"#,
            DiagnosticId::PolicyDomainNotSubset,
        ),
        (
            r#"
fn scatter_bad<via Op ∈ [sum, summa]>(tf32[2, 3] x, tensor<i32, [2]> ids, tf32[2, 2] values) → tf32[2, 3] {
    return x.scatter<via Op>(axis 1, ids, values)
}
main { }
"#,
            DiagnosticId::PolicyDomainNotSubset,
        ),
    ] {
        rejects_with_id(
            &crate::test_support::analyze_source_with_config(source, en_pass_config()),
            expected,
        );
    }
}
