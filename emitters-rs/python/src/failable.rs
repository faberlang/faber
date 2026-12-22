//! Failable-function facts installed at the dispatch boundary.
//!
//! E3 lane inventory: unsupported-with-diagnostic for declared enum error
//! conversions; Python's exception carrier is intentionally untyped.

use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirItemKind, HirModule};

pub use radix_hir::FailableFacts;

/// Whether the HIR emits a panic or failed assertion that uses `FaberTrap`.
#[must_use]
pub(crate) fn contains_trap_surface(hir: &HirModule) -> bool {
    let mut visitor = TrapSurfaceVisitor { found: false };
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => visitor.visit_function(func),
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    visitor.visit_function(&method.func);
                }
            }
            _ => {}
        }
    }
    if let Some(entry) = &hir.entry {
        visitor.visit_block(entry);
    }
    visitor.found
}

struct TrapSurfaceVisitor {
    found: bool,
}

impl HirVisitor for TrapSurfaceVisitor {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.found {
            return;
        }
        if matches!(
            expr.kind,
            HirExpressionKind::Panic(_) | HirExpressionKind::Assert(_, _)
        ) {
            self.found = true;
        } else {
            walk_expr(self, expr);
        }
    }
}

/// Whether the HIR contains throw or handled surfaces.
#[must_use]
pub(crate) fn contains_throw_surface(hir: &HirModule) -> bool {
    let mut visitor = ThrowSurfaceVisitor { found: false };
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => visitor.visit_function(func),
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    visitor.visit_function(&method.func);
                }
            }
            _ => {}
        }
    }
    if let Some(entry) = &hir.entry {
        visitor.visit_block(entry);
    }
    visitor.found
}

struct ThrowSurfaceVisitor {
    found: bool,
}

impl HirVisitor for ThrowSurfaceVisitor {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.found {
            return;
        }
        match &expr.kind {
            HirExpressionKind::Throw(_)
            | HirExpressionKind::Handled { .. }
            | HirExpressionKind::CallDefault { .. } => {
                self.found = true;
            }
            _ => walk_expr(self, expr),
        }
    }
}
