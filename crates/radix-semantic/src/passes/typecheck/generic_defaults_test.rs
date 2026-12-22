#![cfg(feature = "private-tests")]
//! GPD-3: kind-aware call binder with ordered precedence.
//!
//! Explicit prefix, then inference, then the declared `=` default, then a
//! structured unresolved diagnostic. Every checked generic call records its
//! complete ordered resolved vector on the type table.

use radix_diagnostics::DiagnosticId;
use radix_types::{
    GenericBindingSource, GenericWitness, IndexExpr, Primitive, ResolvedGenericBinding,
};

use crate::test_support::AnalyzedFixture;

fn compile(source: &str) -> AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn accepts(fixture: &AnalyzedFixture) {
    assert!(
        fixture.is_ok(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );
}

fn rejects_with_id(fixture: &AnalyzedFixture, expected: DiagnosticId) {
    assert!(
        fixture.is_err(),
        "expected failure, got: {:?}",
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

/// The recorded binding for `name` in the (single) resolved vector whose
/// declaration order puts `name` first — fixtures keep one generic call.
fn binding_named<'a>(fixture: &'a AnalyzedFixture, name: &str) -> &'a ResolvedGenericBinding {
    fixture
        .result
        .types
        .resolved_generic_calls
        .iter()
        .flat_map(|row| row.bindings.iter())
        .find(|binding| fixture.interner.resolve(binding.name) == name)
        .unwrap_or_else(|| {
            panic!(
                "no resolved binding for {name}: {:?}",
                fixture.result.types.resolved_generic_calls
            )
        })
}

fn assert_type_witness(
    fixture: &AnalyzedFixture,
    binding: &ResolvedGenericBinding,
    primitive: Primitive,
) {
    let GenericWitness::Type(ty) = binding.witness else {
        panic!("expected a type witness, got {:?}", binding.witness);
    };
    assert!(
        fixture
            .result
            .types
            .equals(ty, fixture.result.types.primitive(primitive)),
        "expected {primitive:?} witness, got {:?}",
        fixture.result.types.get(ty)
    );
}

fn assert_size_witness(fixture: &AnalyzedFixture, binding: &ResolvedGenericBinding, value: u64) {
    let GenericWitness::Size(id) = binding.witness else {
        panic!("expected a size witness, got {:?}", binding.witness);
    };
    assert!(
        matches!(fixture.result.types.get_index(id), IndexExpr::Literal(actual) if *actual == value),
        "expected literal {value}, got {:?}",
        fixture.result.types.get_index(id)
    );
}

#[test]
fn defaulted_alias_parameter_accepts_matching_argument() {
    let fixture = compile(concat!(
        "typus Alias<T = textus> = T\n",
        "functio use_alias(Alias value) → textus { redde value }\n",
        "functio g() → textus { redde use_alias(\"salve\") }\n",
    ));
    accepts(&fixture);
}

#[test]
fn defaulted_alias_parameter_rejects_incompatible_argument() {
    let source = include_str!(
        "../../../../../corpus/behavior/named-type-defaults/defaulted-alias-argument-mismatch/main.fab"
    );
    let fixture = compile(source.split_once("+++ faber\n").unwrap().1);
    rejects_with_id(&fixture, DiagnosticId::SemanticArgumentTypeMismatch);
    assert!(fixture.result.diagnostics.iter().any(|diagnostic| {
        crate::semantic_spec(diagnostic.kind).code == "SEM010"
            && diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::SemanticArgumentTypeMismatch)
    }));
}

#[test]
fn explicit_type_arg_beats_declared_default() {
    let fixture = compile(
        r"functio pick<T = textus>(T x) → T {
    redde x
}

incipit {
    sit _ n ← pick<signatus>(1)
}",
    );
    accepts(&fixture);
    let binding = binding_named(&fixture, "T");
    assert_eq!(binding.source, GenericBindingSource::Explicit);
    assert_type_witness(&fixture, binding, Primitive::Int);
}

#[test]
fn inferred_witness_beats_declared_default() {
    let fixture = compile(
        r"functio pick<T = textus>(T x) → T {
    redde x
}

incipit {
    sit _ n ← pick(1)
}",
    );
    accepts(&fixture);
    let binding = binding_named(&fixture, "T");
    assert_eq!(binding.source, GenericBindingSource::Inferred);
    assert_type_witness(&fixture, binding, Primitive::Int);
}

#[test]
fn unconstrained_type_param_uses_declared_default() {
    let fixture = compile(
        r#"functio fallback<T = textus>() → textus {
    redde "salve"
}

incipit {
    nota fallback()
}"#,
    );
    accepts(&fixture);
    let binding = binding_named(&fixture, "T");
    assert_eq!(binding.source, GenericBindingSource::Defaulted);
    assert_type_witness(&fixture, binding, Primitive::String);
}

#[test]
fn size_param_absent_from_all_shapes_still_defaults() {
    let fixture = compile(
        r"functio sized<magnitudo D = 4>(signatus x) → signatus {
    redde x
}

incipit {
    sit _ n ← sized(7)
}",
    );
    accepts(&fixture);
    let binding = binding_named(&fixture, "D");
    assert_eq!(binding.source, GenericBindingSource::Defaulted);
    assert_size_witness(&fixture, binding, 4);
}

#[test]
fn partial_type_prefix_defaults_trailing_suffix() {
    let fixture = compile(
        r"functio duo<T, U = textus>(T a) → T {
    redde a
}

incipit {
    sit _ n ← duo<signatus>(1)
}",
    );
    accepts(&fixture);
    let explicit = binding_named(&fixture, "T");
    assert_eq!(explicit.source, GenericBindingSource::Explicit);
    assert_type_witness(&fixture, explicit, Primitive::Int);
    let defaulted = binding_named(&fixture, "U");
    assert_eq!(defaulted.source, GenericBindingSource::Defaulted);
    assert_type_witness(&fixture, defaulted, Primitive::String);
}

#[test]
fn partial_size_prefix_defaults_trailing_suffix() {
    let fixture = compile(
        r"functio tag<magnitudo M, magnitudo N = 2>(signatus x) → signatus {
    redde x
}

incipit {
    sit _ n ← tag<magnitudo 9>(1)
}",
    );
    accepts(&fixture);
    let explicit = binding_named(&fixture, "M");
    assert_eq!(explicit.source, GenericBindingSource::Explicit);
    assert_size_witness(&fixture, explicit, 9);
    let defaulted = binding_named(&fixture, "N");
    assert_eq!(defaulted.source, GenericBindingSource::Defaulted);
    assert_size_witness(&fixture, defaulted, 2);
}

#[test]
fn mixed_sort_vector_records_defaults_for_both_kinds() {
    let fixture = compile(
        r"functio trio<T = textus, magnitudo D = 8>(signatus x) → signatus {
    redde x
}

incipit {
    sit _ n ← trio(5)
}",
    );
    accepts(&fixture);
    let typus = binding_named(&fixture, "T");
    assert_eq!(typus.source, GenericBindingSource::Defaulted);
    assert_type_witness(&fixture, typus, Primitive::String);
    let magnitudo = binding_named(&fixture, "D");
    assert_eq!(magnitudo.source, GenericBindingSource::Defaulted);
    assert_size_witness(&fixture, magnitudo, 8);
}

#[test]
fn unresolved_size_param_without_default_still_rejected() {
    let fixture = compile(
        r"functio need<magnitudo D>(signatus x) → signatus {
    redde x
}

incipit {
    sit _ n ← need(1)
}",
    );
    rejects_with_id(&fixture, DiagnosticId::CannotInferSizeParam);
}

#[test]
fn unresolved_type_param_without_default_keeps_binding_incomplete() {
    let fixture = compile(
        r"functio open<T>() → T {
    redde vacua
}

incipit {
    nota open()
}",
    );
    // No explicit arg, no inference witness, no default: the slot stays
    // unresolved, so no complete resolved vector is recorded for the call.
    assert!(
        fixture
            .result
            .types
            .resolved_generic_calls
            .iter()
            .all(|row| row
                .bindings
                .iter()
                .all(|binding| { fixture.interner.resolve(binding.name) != "T" }))
    );
}

#[test]
fn size_arg_on_typus_only_callee_rejects_unexpected_marker() {
    let fixture = compile(
        r#"functio id<T>(T x) → T {
    redde x
}

incipit {
    sit _ x ← id<magnitudo 64>("salve")
}"#,
    );
    rejects_with_id(&fixture, DiagnosticId::SizeMarkerUnexpected);
}

#[test]
fn bare_natural_in_explicit_list_requires_the_size_marker() {
    let fixture = compile(
        r#"functio id<T>(T x) → T {
    redde x
}

incipit {
    sit _ x ← id<64>("salve")
}"#,
    );
    rejects_with_id(&fixture, DiagnosticId::SizeMarkerRequired);
}

#[test]
fn bare_natural_beside_defaulted_size_requires_the_size_marker() {
    let fixture = compile(
        r"functio duo<T, magnitudo D = 4>(signatus x) → signatus {
    redde x
}

incipit {
    sit _ n ← duo<signatus, 7>(1)
}",
    );
    rejects_with_id(&fixture, DiagnosticId::SizeMarkerRequired);
}

#[test]
fn marked_size_after_type_binds_the_defaulted_size_param() {
    let fixture = compile(
        r"functio duo<T, magnitudo D = 4>(signatus x) → signatus {
    redde x
}

incipit {
    sit _ n ← duo<signatus, magnitudo 7>(1)
}",
    );
    accepts(&fixture);
    let explicit = binding_named(&fixture, "T");
    assert_eq!(explicit.source, GenericBindingSource::Explicit);
    let size = binding_named(&fixture, "D");
    assert_eq!(size.source, GenericBindingSource::Explicit);
    assert_size_witness(&fixture, size, 7);
}

#[test]
fn too_many_explicit_type_args_rejected() {
    let fixture = compile(
        r"functio one<T>(T x) → T {
    redde x
}

incipit {
    sit _ x ← one<signatus, textus>(1)
}",
    );
    rejects_with_id(&fixture, DiagnosticId::WrongNumberOfTypeArguments);
}

#[test]
fn prefix_shorter_than_required_params_rejected() {
    let fixture = compile(
        r"functio duo<T, U>(T a, U b) → T {
    redde a
}

incipit {
    sit _ n ← duo<signatus>(1, 2)
}",
    );
    rejects_with_id(&fixture, DiagnosticId::WrongNumberOfTypeArguments);
}

#[test]
fn explicit_witness_conflicting_with_argument_still_errors() {
    let fixture = compile(
        r#"functio id<T>(T x) → T {
    redde x
}

incipit {
    sit _ x ← id<signatus>("salve")
}"#,
    );
    rejects_with_id(&fixture, DiagnosticId::SemanticArgumentTypeMismatch);
}

#[test]
fn caller_witness_direct_return_retains_call_type() {
    let case = include_str!(
        "../../../../../corpus/reference/operator-group/range/ranged-witness-caller-direct.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    accepts(&fixture);
    let hir = fixture.result.hir.as_ref().unwrap();
    let radix_hir::HirItemKind::Function(function) = &hir.items[1].kind else {
        panic!("expected function")
    };
    let radix_hir::HirStatementKind::Return(Some(expr)) =
        &function.body.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected return")
    };
    assert!(matches!(expr.kind, radix_hir::HirExpressionKind::Call(..)));
    assert!(
        matches!(
            fixture.result.types.get(expr.ty.unwrap()),
            radix_types::Type::WitnessRangedInt { .. }
        ),
        "call lost its witness type"
    );
}

#[test]
fn nested_generic_calls_record_distinct_expression_ids() {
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
    let fixture = compile(
        r"functio pick<T>(T x) → T { redde x }
incipit { sit _ n ← pick(pick(1)) }",
    );
    accepts(&fixture);
    let mut calls = Calls::default();
    calls.visit_program(fixture.result.hir.as_ref().expect("typed HIR"));
    assert_eq!(calls.0.len(), 2);
    let rows = &fixture.result.types.resolved_generic_calls;
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].call_id, Some(calls.0[1]));
    assert_eq!(rows[1].call_id, Some(calls.0[0]));
    assert_ne!(rows[0].call_id, rows[1].call_id);
}
