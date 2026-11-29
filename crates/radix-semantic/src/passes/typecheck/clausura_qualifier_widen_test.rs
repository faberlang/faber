use crate::Type;
use crate::test_support::analyze_source_la;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind};
use radix_types::TypeId;

#[derive(Default)]
struct Closures(Vec<TypeId>);

impl HirVisitor for Closures {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if matches!(expr.kind, HirExpressionKind::Clausura(..)) {
            self.0.push(expr.ty.expect("typed closure"));
        }
        walk_expr(self, expr);
    }
}

#[test]
fn clausura_qualifier_widen_preserves_authored_signature() {
    let fixture = analyze_source_la(
        r#"
typus Liber = (numerus) liber → numerus
typus Purus = (numerus) purus → numerus
typus Nudus = (numerus) → numerus
incipit {
    sit Liber ∪ nihil a ← (numerus x) liber → numerus ∴ x + 1
    sit Purus ∪ textus b ← (numerus x) purus → numerus ∴ x + 2
    sit Nudus ∪ nihil c ← (numerus x) → numerus ∴ x + 3
}
"#,
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    let mut closures = Closures::default();
    closures.visit_program(fixture.hir.as_ref().expect("hir"));
    let types: Vec<_> = closures.0.iter().map(|id| fixture.types.get(*id)).collect();
    assert_eq!(types.len(), 3);
    assert!(
        matches!(types[0], Type::Func(sig) if sig.is_free && !sig.is_pure),
        "{:?}",
        types[0]
    );
    assert!(
        matches!(types[1], Type::Func(sig) if sig.is_pure && !sig.is_free),
        "{:?}",
        types[1]
    );
    assert!(
        matches!(types[2], Type::Option(_) | Type::Union(_)),
        "{:?}",
        types[2]
    );
}
