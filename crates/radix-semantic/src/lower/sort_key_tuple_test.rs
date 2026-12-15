//! Sort-selector bracket keys decide tuple eligibility before lowering children.

use super::*;
use crate::lower::expr::lower_expr;
use crate::{Resolver, TypeTable};
use radix_hir::{HirArrayElement, HirExpressionKind};

/// Lower one implicit-entry initializer from a fresh parse and lowerer state,
/// returning the expression and how many HIR IDs the entry point allocated.
fn lower_initializer(
    source: &str,
    entry: impl FnOnce(&mut Lowerer<'_>, &radix_syntax::Expr) -> HirExpression,
) -> (HirExpression, u32) {
    let pack = crate::test_support::latin_pack();
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("program");
    let radix_syntax::StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected binding statement");
    };
    let expr = var.init.as_deref().expect("initializer");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut lowerer = Lowerer::new_with_contracts(
        &mut resolver,
        &mut types,
        &mut parsed.interner,
        None,
        Some(&pack),
        None,
    );
    let lowered = entry(&mut lowerer, expr);
    (lowered, lowerer.next_id)
}

#[test]
fn sort_key_tuple_fallback_lowers_prefix_once() {
    // A valid prefix element followed by a spread is not a tuple key, so the
    // sort-key path must fall back to ordinary array lowering without lowering
    // the prefix first.
    let source = "sit _ x ← [1, sparge [2, 3]]";
    let (sort_key, sort_key_ids) =
        lower_initializer(source, |lowerer, expr| lowerer.lower_sort_key_value(expr));
    let (ordinary, ordinary_ids) =
        lower_initializer(source, |lowerer, expr| lower_expr(lowerer, expr));

    let HirExpressionKind::Array(elements) = &sort_key.kind else {
        panic!("expected array fallback, got {:?}", sort_key.kind);
    };
    assert_eq!(elements.len(), 2, "{elements:?}");
    assert!(matches!(elements[0], HirArrayElement::Expr(_)));
    assert!(matches!(elements[1], HirArrayElement::Spread(_)));
    assert!(
        matches!(ordinary.kind, HirExpressionKind::Array(_)),
        "ordinary lowering changed shape: {:?}",
        ordinary.kind
    );
    assert_eq!(
        ordinary_ids, sort_key_ids,
        "sort-key fallback allocated extra HIR IDs"
    );
}
