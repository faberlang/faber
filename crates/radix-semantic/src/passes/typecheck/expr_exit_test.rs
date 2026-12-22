//! Entry seams of `TypeChecker::check_expr_with_expected`.
//!
//! Corpus cases pin accepted and refused behavior end to end. These tests read
//! the analyzed HIR for the three stages the entry hands to helpers: the
//! preflight stage settles one node and the next statement still types, the
//! kind dispatch's in-place numeric twin becomes `vacuum`, and the store site
//! the entry consumes is applied to the stored node alone.

use super::test_support;
use crate::Primitive;
use crate::types::{Type, TypeId};
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{
    HirBinOp, HirConversionTarget, HirExpression, HirExpressionKind, HirLiteral, HirStoreKind,
};

/// Expression facts the seam tests assert on, in source order.
#[derive(Default)]
struct Seams {
    /// The type annotated on every assignment node.
    assign_types: Vec<Option<TypeId>>,
    /// Every binary operator with its annotated type.
    binaries: Vec<(HirBinOp, Option<TypeId>)>,
    /// Every implicit store node: its site kind and the shape of its source.
    implicit_stores: Vec<(HirStoreKind, &'static str)>,
    /// Every integer literal with its annotated type.
    integer_literals: Vec<(u64, Option<TypeId>)>,
}

impl HirVisitor for Seams {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Assign(..) => self.assign_types.push(expr.ty),
            HirExpressionKind::Binary(op, ..) => self.binaries.push((*op, expr.ty)),
            HirExpressionKind::Conversion {
                source,
                target: HirConversionTarget::Type(_),
                implicit: Some(site),
                ..
            } => {
                let shape = match &source.kind {
                    HirExpressionKind::Binary(..) => "binary",
                    HirExpressionKind::Literal(..) => "literal",
                    HirExpressionKind::Path(..) => "path",
                    _ => "other",
                };
                self.implicit_stores.push((site.kind, shape));
            }
            HirExpressionKind::Literal(HirLiteral::Int(value)) => {
                self.integer_literals.push((*value, expr.ty));
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

fn seams_of(source: &str) -> (Seams, test_support::AnalyzedFixture) {
    let result = test_support::analyze_ok_la(source);
    let hir = result.hir.as_ref().expect("hir");
    let mut seams = Seams::default();
    walk_program(&mut seams, hir);
    (seams, result)
}

/// An in-place numeric twin is the rewritten assignment, and that node is
/// typed `vacuum`, not the assignment slot's type.
#[test]
fn in_place_numeric_twin_is_typed_vacuum() {
    let (seams, result) = seams_of("incipit {\n    varia signatus x ← 1\n    x.adde(2)\n}\n");
    assert_eq!(
        seams.assign_types.len(),
        1,
        "the twin must rewrite to exactly one assignment"
    );
    let ty = seams.assign_types[0].expect("the assignment node is annotated");
    assert_eq!(
        result.types.get(ty),
        &Type::Primitive(Primitive::Void),
        "an in-place twin mutates and yields no value"
    );
}

/// A preflight refusal settles its own node; the statement after it still
/// types normally instead of inheriting the refusal or a pending route.
#[test]
fn a_preflight_refusal_does_not_reach_the_next_statement() {
    let result = test_support::analyze_source_la(
        "incipit {\n  sit tf32[2, 3] s ← vacua\n  sit _ r ← s.expande([2, 4, 3], axis 5)\n  sit signatus n ← 9\n}\n",
    );
    assert!(!result.is_ok(), "the out-of-range axis is refused");
    let ids: Vec<radix_diagnostics::DiagnosticId> = result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .filter_map(|diagnostic| diagnostic.diagnostic_id)
        .collect();
    assert_eq!(
        ids,
        vec![radix_diagnostics::DiagnosticId::ExpandedAxisOutOfRange],
        "only the refused node is diagnosed"
    );
    let hir = result.hir.as_ref().expect("hir");
    let mut seams = Seams::default();
    walk_program(&mut seams, hir);
    let ty = seams
        .integer_literals
        .iter()
        .find(|(value, _)| *value == 9)
        .expect("the following initializer is still checked")
        .1
        .expect("the literal is annotated");
    assert_eq!(
        result.types.get(ty),
        &Type::Primitive(Primitive::Signed),
        "the following statement keeps its own synthesized type"
    );
}

/// The store site the entry consumes is applied to the stored node alone: the
/// operand tree of a bounded declaration initializer carries no store of its
/// own.
#[test]
fn the_store_site_belongs_to_the_stored_node_only() {
    let (seams, result) = seams_of(
        "incipit {\nsit signatus n ← 200\nvaria u8 x ← 100\nsit u8 y ← 50\nsit u8 z ← x * 3 / 2\nnota z\nnota n\nnota y\n}\n",
    );
    assert_eq!(
        seams.implicit_stores,
        vec![(HirStoreKind::Declaration, "binary")],
        "exactly the declaration initializer root stores"
    );
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn list_literal_keeps_concrete_type_in_unknown_store() {
    struct Arrays(Vec<TypeId>);
    impl HirVisitor for Arrays {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Array(_)) {
                self.0.push(expr.ty.expect("typed array"));
            }
            walk_expr(self, expr);
        }
    }
    let result = test_support::analyze_ok_la("incipit {\n sit ignotum xs ← [1, 2, 3]\n}\n");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::WarnExplicitUnknownAnnotation010))
    );
    let mut arrays = Arrays(Vec::new());
    walk_program(&mut arrays, result.hir.as_ref().expect("hir"));
    assert_eq!(arrays.0.len(), 1);
    assert!(
        matches!(result.types.get(arrays.0[0]), Type::Array(_)),
        "{:?}",
        result.types.get(arrays.0[0])
    );
}
