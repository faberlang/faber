//! MU-2 `ref` deep-read-only pins.
//!
//! Catalog-keyed mutating-receiver bans, projection assignment, pass into
//! `mut`/`own`, and genus-field transitivity. Unmarked code stays on the
//! MU-1 baseline tests.

use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la};
use crate::{SemanticMutability, Type};
use radix_diagnostics::DiagnosticId;

#[test]
fn ref_list_read_methods_are_legal() {
    let _ = analyze_ok_la(
        r"
incipit {
    sit de lista<signatus> xs ← [1, 2, 3]
    nota xs.longitudo()
}
",
    );
}

#[test]
fn ref_list_mutating_receiver_rejects() {
    assert_rejects_with_id_la(
        r"
incipit {
    sit de lista<signatus> xs ← [1, 2, 3]
    xs.appende(4)
}
",
        DiagnosticId::MutatingReceiverThroughRef,
    );
}

#[test]
fn unmarked_list_mutating_receiver_stays_legal() {
    let _ = analyze_ok_la(
        r"
incipit {
    varia lista<signatus> xs ← vacua
    xs.appende(4)
}
",
    );
}

#[test]
fn projection_assignment_through_ref_rejects() {
    assert_rejects_with_id_la(
        r"
incipit {
    sit de lista<signatus> xs ← [1, 2, 3]
    xs[0] ← 9
}
",
        DiagnosticId::AssignThroughRef,
    );
}

#[test]
fn unmarked_projection_assignment_stays_legal() {
    let _ = analyze_ok_la(
        r"
incipit {
    varia lista<signatus> xs ← [1, 2, 3]
    xs[0] ← 9
}
",
    );
}

#[test]
fn ref_to_mut_position_rejects() {
    assert_rejects_with_id_la(
        r"
functio poke(varia lista<signatus> xs) → vacuum {
    xs.appende(4)
}
incipit {
    sit de lista<signatus> a ← [1, 2, 3]
    poke(varia a)
}
",
        DiagnosticId::RefToMutOrOwnPosition,
    );
}

#[test]
fn ref_to_own_position_rejects() {
    assert_rejects_with_id_la(
        r"
functio take(own lista<signatus> xs) → vacuum {
    nota xs.longitudo()
}
incipit {
    sit de lista<signatus> a ← [1, 2, 3]
    take(own a)
}
",
        DiagnosticId::RefToMutOrOwnPosition,
    );
}

#[test]
fn unmarked_into_mut_param_stays_legal() {
    let _ = analyze_ok_la(
        r"
functio poke(varia lista<signatus> xs) → vacuum {
    xs.appende(4)
}
incipit {
    varia lista<signatus> a ← [1, 2, 3]
    poke(varia a)
}
",
    );
}

#[test]
fn record_field_projection_is_a_ref_view() {
    let result = crate::test_support::analyze_source_with_console_la(
        r"
genus Persona {
    varia lista<signatus> amici
}
incipit {
    sit de Persona p ← Persona { amici = [1, 2] }
    nota p.amici
}
",
    );
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    let entry = result.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let field_ty = entry.statements.iter().find_map(|stmt| match &stmt.kind {
        radix_hir::HirStatementKind::Expr(expr) => field_expr_ty(expr),
        _ => None,
    });
    let field_ty = field_ty.expect("nota p.amici field type");
    assert!(
        matches!(
            result.types.get(field_ty),
            Type::Ref(SemanticMutability::Immutable, _)
        ),
        "field projection of a ref genus must be a ref view, got {:?}",
        result.types.get(field_ty)
    );
}

fn field_expr_ty(expr: &radix_hir::HirExpression) -> Option<crate::TypeId> {
    use radix_hir::HirExpressionKind as K;
    match &expr.kind {
        radix_hir::HirExpressionKind::Field(_, _) => expr.ty,
        radix_hir::HirExpressionKind::Call(_, _, args, _) => {
            args.iter().find_map(|arg| field_expr_ty(&arg.expr))
        }
        // `nota p.amici` lowers to the console rewrite: a sink of a format call.
        K::SinkInto { item, .. } => field_expr_ty(item),
        K::FormatCall(_, items) => items.iter().find_map(field_expr_ty),
        _ => None,
    }
}

#[test]
fn record_field_mutating_receiver_rejects() {
    assert_rejects_with_id_la(
        r"
genus Persona {
    varia lista<signatus> amici
}
incipit {
    sit de Persona p ← Persona { amici = [1, 2] }
    p.amici.appende(3)
}
",
        DiagnosticId::MutatingReceiverThroughRef,
    );
}

#[test]
fn record_field_projection_assignment_rejects() {
    assert_rejects_with_id_la(
        r"
genus Persona {
    varia lista<signatus> amici
}
incipit {
    sit de Persona p ← Persona { amici = [1, 2] }
    p.amici[0] ← 9
}
",
        DiagnosticId::AssignThroughRef,
    );
}

#[test]
fn ref_param_field_write_has_no_reference_parameter_report() {
    let src = "genus Punctum { varia signatus x }\nfunctio f(de Punctum p) → vacuum { p.x ← 1 }\nincipit { }";
    let result = crate::test_support::analyze_source_la(src);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(
        errors
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::AssignThroughRef)),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .all(|e| e.diagnostic_id != Some(DiagnosticId::AssignToFromParameter)),
        "one fault, one report: {errors:?}"
    );
}

#[test]
fn ref_param_field_write_reports_exactly_one_diagnostic() {
    let src = "genus Punctum { varia signatus x }\nfunctio f(de Punctum p) → vacuum { p.x ← 1 }\nincipit { }";
    let result = crate::test_support::analyze_source_la(src);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "one fault, one report: {errors:?}");
    assert_eq!(
        errors[0].diagnostic_id,
        Some(DiagnosticId::AssignThroughRef),
        "{errors:?}"
    );
}

#[test]
fn ref_param_index_write_reports_exactly_one_diagnostic() {
    let src = "functio f(de lista<signatus> xs) → vacuum { xs[0] ← 9 }\nincipit { }";
    let result = crate::test_support::analyze_source_la(src);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert_eq!(errors.len(), 1, "one fault, one report: {errors:?}");
    assert_eq!(
        errors[0].diagnostic_id,
        Some(DiagnosticId::AssignThroughRef),
        "{errors:?}"
    );
}
