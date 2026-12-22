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

#[test]
fn portable_hir_validity_rejects_untyped_returned_locals_in_each_unit() {
    use crate::hir::visit::{HirVisitor, walk_stmt};
    use crate::hir::{HirStatement, HirStatementKind};
    struct FindReturn(Option<crate::hir::HirId>);
    impl HirVisitor for FindReturn {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Return(Some(expr)) = &stmt.kind
                && matches!(expr.kind, HirExpressionKind::Path(_))
                && expr.ty.is_some()
            {
                self.0 = Some(expr.id);
            }
            walk_stmt(self, stmt);
        }
    }
    struct RemoveType(crate::hir::HirId);
    impl HirVisitorMut for RemoveType {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if expr.id == self.0 {
                expr.ty = None;
            }
            walk_expr_mut(self, expr);
        }
    }
    let session = Session::new(Config::default().with_target(crate::codegen::Target::HirFhir));
    let source = "fn identity(signed x) → signed { return x }\nmain { mut signed y ← 1\n y ← identity(y)\n print y }\n";
    let mut unit = analyze_source(&session, "unit.fab", source, AnalyzeRequest::default()).unwrap();
    let provider = crate::program::provider_unit_for_target(
        &session,
        std::path::Path::new("provider.fab"),
        "fn identity(signed x) → signed { return x }\n",
    );
    assert!(provider.lock_unit().is_some());
    unit.provider_units.insert("./provider", provider);
    let artifact = crate::hir::serialize::from_analyzed(&unit, "", "unit.fab");
    let valid = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    crate::hir::artifact::load_hir_sexp(&valid).expect("analyzed assignment and provider load");

    for provider in [false, true] {
        let mut invalid = artifact.clone();
        let hir = if provider {
            let Some(ProviderCarriageEntryWire::Unit(provider)) = invalid.provider_units.get_mut("./provider") else {
                panic!("provider missing")
            };
            &mut provider.hir
        } else {
            &mut invalid.hir
        };
        let mut find = FindReturn(None);
        find.visit_program(hir);
        let id = find.0.expect("fixture has a typed returned local");
        RemoveType(id).visit_program_mut(hir);
        let text = radix_hir_fhir::encode_sexp(&invalid).unwrap();
        radix_hir_fhir::decode_sexp(&text).expect("codec accepts missing optional type");
        let document = format!("+++ sexp hir\n{text}");
        let error = analyze_source(&session, "unit.fab", &document, AnalyzeRequest::default())
            .err()
            .expect("untyped returned local must fail before admission");
        assert!(
            error
                .iter()
                .any(|error| error.issue() == Some("invalid_portable_hir"))
        );
    }
}

#[test]
fn portable_hir_validity_checks_field_steps_not_authored_body() {
    struct EraseStepType(bool);
    impl HirVisitorMut for EraseStepType {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if !self.0 && matches!(expr.kind, HirExpressionKind::Binary(..)) && expr.ty.is_some() {
                expr.ty = None;
                self.0 = true;
            }
            walk_expr_mut(self, expr);
        }
    }
    struct CorruptFieldStep(bool);
    impl HirVisitorMut for CorruptFieldStep {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if let HirExpressionKind::ForFields { steps, .. } = &mut expr.kind {
                let mut erase = EraseStepType(false);
                erase.visit_block_mut(&mut steps[0].body);
                self.0 = erase.0;
                return;
            }
            walk_expr_mut(self, expr);
        }
    }
    let source = include_str!("../../../../corpus/reference/keyword/itera/campi-record.fab");
    let session = Session::new(Config::default().with_target(crate::codegen::Target::HirFhir));
    let unit = analyze_source(&session, "campi-record.fab", source, AnalyzeRequest::default()).unwrap();
    let mut artifact = crate::hir::serialize::from_analyzed(&unit, "test", "campi-record.fab");
    let payload = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    super::super::load_hir_sexp(&payload).expect("untyped authored bodies are not executed");

    let mut corrupt = CorruptFieldStep(false);
    corrupt.visit_program_mut(&mut artifact.hir);
    assert!(corrupt.0, "erase a type in the checked step, not the authored copy");
    let payload = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    assert!(matches!(
        super::super::load_hir_sexp(&payload),
        Err(radix_hir_fhir::HirArtifactError::MalformedSnapshot { kind: "HIR", .. })
    ));
}
