//! Expression type IDs must resolve in the arena belonging to each unit.

use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::hir::visit::{HirVisitorMut, walk_expr_mut};
use radix_hir::{HirExpression, HirExpressionKind};
use radix_hir_fhir::ProviderCarriageEntryWire;
use radix_types::TypeId;

struct CorruptLiteral(bool);

impl HirVisitorMut for CorruptLiteral {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if !self.0 && matches!(expr.kind, HirExpressionKind::Literal(_)) {
            self.0 = true;
            expr.ty = Some(TypeId(u32::MAX));
        }
        walk_expr_mut(self, expr);
    }
}

#[test]
fn portable_hir_validity_rejects_unresolved_type_in_each_unit_arena() {
    let session = Session::new(Config::default());
    let mut unit = analyze_source(&session, "root.fab", "main { print 1.0 }\n", AnalyzeRequest::default()).unwrap();
    let provider = crate::program::provider_unit_for_target(
        &session,
        std::path::Path::new("provider.fab"),
        "fn value() → float { return 1.0 }\n",
    );
    assert!(provider.lock_unit().is_some());
    unit.provider_units.insert("./provider", provider);
    let artifact = crate::hir::serialize::from_analyzed(&unit, "test", "root.fab");
    super::check(&artifact).expect("analyzed types resolve");

    for provider in [false, true] {
        let mut invalid = artifact.clone();
        let hir = if provider {
            let Some(ProviderCarriageEntryWire::Unit(unit)) = invalid.provider_units.get_mut("./provider") else {
                panic!("provider missing")
            };
            &mut unit.hir
        } else {
            &mut invalid.hir
        };
        let mut corrupt = CorruptLiteral(false);
        corrupt.visit_program_mut(hir);
        assert!(corrupt.0);
        assert!(
            super::check(&invalid).is_err(),
            "foreign ID must not be treated as a valid type"
        );
        let payload = radix_hir_fhir::encode_sexp(&invalid).unwrap();
        let document = format!("+++ sexp hir\n{payload}");
        let errors = analyze_source(&session, "root.fab", &document, AnalyzeRequest::default())
            .err()
            .expect("unresolved expression type must be rejected by the loader");
        assert!(
            errors
                .iter()
                .any(|d| d.issue() == Some("invalid_portable_hir"))
        );
        assert!(
            !errors
                .iter()
                .any(|d| d.issue() == Some("portable_hir_carried_provider_admission_not_yet"))
        );
    }
}
