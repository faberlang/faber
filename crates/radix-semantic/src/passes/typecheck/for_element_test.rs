//! design note: `itera` element typing has no silent `numerus` fallback.
//!
//! Every iterable binds its real element type (`copia<T>` binds `T`,
//! `textus` binds `littera` (design note), tensors bind their element), and a
//! non-iterable source is `itera_source_not_iterable`. Assertions are
//! structured (issue identity), never rendered prose.

use crate::test_support;
use radix_hir::{HirExpressionKind, HirItemKind, HirStatementKind};

/// Type recorded on the `itera` source expression of the first function body.
fn iteration_source_type(unit: &test_support::AnalyzedFixture) -> Option<radix_types::Type> {
    let hir = unit.hir.as_ref()?;
    let body = hir.items.iter().find_map(|item| match &item.kind {
        HirItemKind::Function(function) => function.body.as_ref(),
        _ => None,
    })?;
    let expr = body
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            HirStatementKind::Expr(expr) => Some(expr),
            _ => None,
        })?;
    let HirExpressionKind::For { iter, .. } = &expr.kind else {
        return None;
    };
    Some(unit.types.get(iter.ty?).clone())
}

#[test]
fn iteration_enum_from_members_check_and_bind_the_enum() {
    // Operator ruling 2026-10-15: an enum name in `itera ex`
    // source position iterates the enum's own members in declared order. The
    // loop checks with no error and the binder takes the enum type; the
    // negative annotation is refused by the binder's real row, never by
    // falling back to `error_type` or `numerus`.
    let unit = test_support::analyze_source_la(
        "ordo Color { rubrum, viridis, caeruleum }
functio f() → vacuum {
    itera ex Color sit c {
        sit Color x ← c
        nota x
    }
}",
    );
    assert!(unit.is_ok(), "diagnostics: {:?}", unit.diagnostics);
    let source_ty = iteration_source_type(&unit).expect("enum iteration source type");
    assert!(
        matches!(source_ty, radix_types::Type::Enum(_)),
        "binder source dispatch type is the enum itself, got {source_ty:?}"
    );
    test_support::assert_rejects_with_id_la(
        "ordo Color { rubrum, viridis, caeruleum }
functio f() → vacuum {
    itera ex Color sit c {
        sit signatus x ← c
        nota x
    }
}",
        radix_diagnostics::DiagnosticId::InitializerAnnotationMismatch,
    );
}
