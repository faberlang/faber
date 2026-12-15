//! Store-policy coverage for exact decimal method tails.

use super::test_support;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirExpression, HirExpressionKind, HirStoreKind};

#[derive(Default)]
struct Stores(Vec<HirStoreKind>);

impl HirVisitor for Stores {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Conversion {
            implicit: Some(site),
            ..
        } = &expr.kind
        {
            self.0.push(site.kind);
        }
        walk_expr(self, expr);
    }
}

#[test]
fn decimal_abs_exact_tail_gets_a_store_but_stored_receiver_does_not() {
    let source = "incipit {\nsit d64 a ← 0.00000001\nsit d64 b ← 0.5\nsit d64 rounded ← (-a * b).abs()\nsit d64 already ← a.abs()\nsit d64 signed ← (a * b).sign()\nnota rounded\nnota already\nnota signed\n}\n";
    let result = test_support::analyze_ok_la(source);
    let mut stores = Stores::default();
    walk_program(&mut stores, result.hir.as_ref().expect("hir"));
    assert_eq!(stores.0, vec![HirStoreKind::Declaration]);
}

#[test]
fn decimal_abs_branch_tail_gets_a_store() {
    let source = "functio rounded(bivalens pick, d64 a, d64 b) → d64 {\nsit d64 result ← pick ✓ (-a * b).abs() ✗ a\nredde result\n}\n";
    let result = test_support::analyze_ok_la(source);
    let mut stores = Stores::default();
    walk_program(&mut stores, result.hir.as_ref().expect("hir"));
    assert_eq!(stores.0, vec![HirStoreKind::Declaration]);
}
