//! Rust emission support for the `¶` format operator (D2.1, D2.5, D2.7).
//!
//! `value ¶ "spec"` lowers to a call into `faber::format` (the renderers and
//! the `faber::Fmt` spec type live in the runtime crate; see
//! `faber/runtime/rust/src/format.rs`). A program that uses `¶` therefore
//! depends on the runtime crate: [`hir_needs_format_helpers`] is how
//! `collect_rust_needs` learns it.

use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirModule};

/// Whether the module contains a `¶` expression (it calls `faber::format`).
#[must_use]
pub fn hir_needs_format_helpers(hir: &HirModule) -> bool {
    struct Detector {
        found: bool,
    }

    impl HirVisitor for Detector {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Format { .. }) {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }

    let mut detector = Detector { found: false };
    detector.visit_program(hir);
    detector.found
}

#[cfg(test)]
#[path = "format_value_test.rs"]
mod format_value_test;
