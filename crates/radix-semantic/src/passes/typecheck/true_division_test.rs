//! `÷` true division (d11-6 ruling 15) and cross-family comparison
//! (ruling 22) typecheck probes.

use crate::test_support;
use crate::test_support::assert_accepts_la;

#[test]
fn cross_family_comparison_is_accepted() {
    for (lhs, rhs) in [
        ("signatus", "f64"),
        ("u8", "f32"),
        ("d64", "f64"),
        ("d64", "signatus"),
        ("f32", "i64"),
        ("f64", "d64"),
    ] {
        for glyph in ["≺", "≻", "≼", "≽", "≅", "≇", "≈", "≉"] {
            assert_accepts_la(&format!(
                "functio p({lhs} a, {rhs} b) → bivalens {{ redde a {glyph} b }}"
            ));
        }
    }
}

#[test]
fn a_wide_quotient_rounds_into_an_f32_return_slot() {
    // The quotient keeps the operand width (f64); the return store rounds it to f32.
    assert_accepts_la("functio p(f64 a, f64 b) → f32 { redde a ÷ b }");
    assert_accepts_la("functio p(signatus a, signatus b) → f32 { redde a ÷ b }");
}

#[test]
fn a_wide_quotient_does_not_store_into_an_integer_return_slot() {
    test_support::assert_rejects_with_id_la(
        "functio p(signatus a, signatus b) → signatus { redde a ÷ b }",
        radix_diagnostics::DiagnosticId::ReturnTypeMismatch,
    );
}

#[test]
fn integer_true_division_destination_and_expression_types() {
    use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
    use radix_hir::{HirBinOp, HirExpression, HirExpressionKind};
    #[derive(Default)]
    struct Quotients(Vec<radix_types::TypeId>);
    impl HirVisitor for Quotients {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Binary(HirBinOp::TrueDiv, ..)) {
                self.0.push(expr.ty.expect("quotient type"));
            }
            walk_expr(self, expr);
        }
    }
    let mut config = crate::PassConfig::for_target(crate::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale"),
    );
    let fixture = test_support::analyze_source_with_config(
        r#"main {
        let i16 a ← -7
        let i16 b ← 2
        let i64 c ← -7
        let i64 d ← 2
        let _ n ← a ÷ b
        let f32 n32 ← a ÷ b
        let f64 n64 ← a ÷ b
        let _ w ← c ÷ d
        let f32 w32 ← c ÷ d
        let f64 w64 ← c ÷ d
    }"#,
        config,
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let mut quotients = Quotients::default();
    walk_program(&mut quotients, fixture.hir.as_ref().expect("hir"));
    let types: Vec<_> = quotients
        .0
        .iter()
        .map(|ty| fixture.types.get(*ty))
        .collect();
    use crate::types::{Primitive, Type};
    use radix_types::NumericWidth::{F32, F64};
    let f32_ty = Type::SizedNumeric(Primitive::Float, F32);
    let f64_ty = Type::SizedNumeric(Primitive::Float, F64);
    let default_f64 = Type::Primitive(Primitive::Float);
    assert_eq!(
        types,
        vec![
            &f32_ty,
            &f32_ty,
            &f64_ty,
            &default_f64,
            &default_f64,
            &f64_ty
        ]
    );
    let locals: Vec<_> = test_support::entry_local_tys(&fixture)
        .iter()
        .skip(4)
        .map(|ty| fixture.types.get(*ty))
        .collect();
    assert_eq!(
        locals,
        vec![&f32_ty, &f32_ty, &f64_ty, &default_f64, &f32_ty, &f64_ty]
    );
}
