#![cfg(feature = "private-tests")]
use crate::Type;
use crate::test_support::analyze_source_la;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind};
use radix_types::TypeId;

#[derive(Default)]
struct Closures(Vec<TypeId>);

impl HirVisitor for Closures {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if matches!(expr.kind, HirExpressionKind::Closure(..)) {
            self.0.push(expr.ty.expect("typed closure"));
        }
        walk_expr(self, expr);
    }
}

#[test]
fn clausura_qualifier_widen_preserves_authored_signature() {
    let fixture = analyze_source_la(
        r#"
typus Captura = (signatus) captura → signatus
typus Purus = (signatus) purus → signatus
typus Nudus = (signatus) → signatus
incipit {
    sit Captura ∪ nihil a ← functio (signatus x) captura → signatus ∴ x + 1
    sit Purus ∪ textus b ← functio (signatus x) purus → signatus ∴ x + 2
    sit Nudus ∪ nihil c ← functio (signatus x) → signatus ∴ x + 3
}
"#,
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let mut closures = Closures::default();
    closures.visit_program(fixture.hir.as_ref().expect("hir"));
    let types: Vec<_> = closures.0.iter().map(|id| fixture.types.get(*id)).collect();
    assert_eq!(types.len(), 3);
    assert!(
        matches!(types[0], Type::Func(sig) if sig.is_capturing && !sig.is_pure),
        "{:?}",
        types[0]
    );
    assert!(
        matches!(types[1], Type::Func(sig) if sig.is_pure && !sig.is_capturing),
        "{:?}",
        types[1]
    );
    assert!(
        matches!(types[2], Type::Option(_) | Type::Union(_)),
        "{:?}",
        types[2]
    );
}

#[test]
fn clausura_qualifier_widen_preserves_authored_readonly_signature() {
    let fixture = analyze_source_la(
        r#"
typus Immutata = (signatus) immutata → signatus
typus Nudus = (signatus) → signatus
incipit {
    sit Immutata ∪ nihil a ← functio (signatus x) immutata → signatus ∴ x + 1
    sit Nudus ∪ nihil c ← functio (signatus x) → signatus ∴ x + 3
}
"#,
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let mut closures = Closures::default();
    closures.visit_program(fixture.hir.as_ref().expect("hir"));
    let types: Vec<_> = closures.0.iter().map(|id| fixture.types.get(*id)).collect();
    assert_eq!(types.len(), 2);
    let sig_readonly = |ty: &Type| match ty {
        Type::Option(inner) | Type::Ref(_, inner) => matches!(
            fixture.types.get(*inner),
            Type::Func(sig) if sig.is_readonly && !sig.is_capturing && !sig.is_pure
        ),
        Type::Func(sig) => sig.is_readonly && !sig.is_capturing && !sig.is_pure,
        _ => false,
    };
    assert!(sig_readonly(types[0]), "{:?}", types[0]);
    assert!(
        matches!(types[1], Type::Option(_) | Type::Union(_)),
        "{:?}",
        types[1]
    );
}

#[test]
fn readonly_closure_assigns_to_mutable_capable_target_but_not_reverse() {
    // readonly <: mutable-capable: a readonly closure value fits a plain
    // function-type binding, while an unqualified closure does not fit a
    // readonly binding.
    let ok = analyze_source_la(
        r#"
typus Immutata = (signatus) immutata → signatus
typus Nudus = (signatus) → signatus
incipit {
    sit Nudus ∪ nihil a ← functio (signatus x) immutata → signatus ∴ x + 1
}
"#,
    );
    assert!(ok.is_ok(), "{:?}", ok.diagnostics);
    let refused = analyze_source_la(
        r#"
typus Immutata = (signatus) immutata → signatus
incipit {
    sit Immutata ∪ nihil a ← functio (signatus x) → signatus ∴ x + 1
}
"#,
    );
    assert!(
        refused.diagnostics.iter().any(|d| d.is_error()),
        "expected a mismatch, got {:?}",
        refused.diagnostics
    );
}

#[test]
fn clausura_qualifier_widen_preserves_authored_static_signature() {
    let fixture = analyze_source_la(
        r#"
typus Statica = (signatus) generis → signatus
typus Nudus = (signatus) → signatus
incipit {
    sit Statica ∪ nihil a ← functio (signatus x) generis → signatus ∴ x + 1
    sit Nudus ∪ nihil b ← functio (signatus x) generis → signatus ∴ x + 2
}
"#,
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let mut closures = Closures::default();
    closures.visit_program(fixture.hir.as_ref().expect("hir"));
    let types: Vec<_> = closures.0.iter().map(|id| fixture.types.get(*id)).collect();
    assert_eq!(types.len(), 2);
    for ty in types {
        assert!(
            matches!(ty, Type::Func(sig) if sig.is_static && !sig.is_capturing && !sig.is_pure),
            "expected authored static closure signature, got {ty:?}"
        );
    }

    // An unlabeled non-capturing closure may satisfy static after its body is
    // checked by callable-discipline inference.
    let inferred = analyze_source_la(
        r#"
typus Statica = (signatus) generis → signatus
incipit {
    sit Statica ∪ nihil a ← functio (signatus x) → signatus ∴ x + 1
}
"#,
    );
    assert!(
        inferred.is_ok(),
        "expected inferred static closure, got {:?}",
        inferred.diagnostics
    );
}

#[test]
fn clausura_qualifier_widen_parameter_reject_fixture_reaches_typecheck() {
    let fixture = include_str!(
        "../../../../../corpus/behavior/type-mismatch/closure-parameter-type-mismatch-uses-structured-issue-arg/main.fab"
    );
    let source = fixture.split_once("+++ faber\n").unwrap().1;
    let result = analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ClosureParameterTypeMismatch)
        }),
        "{:?}",
        result.diagnostics
    );
}
