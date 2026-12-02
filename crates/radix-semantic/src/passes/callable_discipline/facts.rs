//! Local call-graph edge collection for discipline inference.
//!
//! This is only an edge scan, not a complete discipline fact scan. It must not
//! be used to settle callable flags until intrinsic effects and non-local
//! signature contracts are collected too.

use super::fixed_point::CallableKey;
use crate::{Type, TypeTable};
use handroll::FxHashMap;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    HirExpression, HirExpressionKind, HirItemKind, HirModule, HirNonNullKind, HirOptionalChainKind,
};

#[allow(dead_code)]
pub(super) fn local_edges(
    hir: &HirModule,
    types: &TypeTable,
) -> FxHashMap<CallableKey, Vec<CallableKey>> {
    let mut edges = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) if func.body.is_some() => {
                edges.insert(CallableKey::Function(item.def_id), Vec::new());
            }
            HirItemKind::Struct(s) => {
                for method in &s.methods {
                    if method.func.body.is_some() {
                        edges.insert(
                            CallableKey::Method(item.def_id, method.func.name),
                            Vec::new(),
                        );
                    }
                }
            }
            _ => {}
        }
    }
    let local = edges.keys().copied().collect();
    let mut scanner = EdgeScanner {
        types,
        local,
        edges: Vec::new(),
    };
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                if let Some(body) = &func.body {
                    scanner.visit_block(body);
                    edges.insert(
                        CallableKey::Function(item.def_id),
                        std::mem::take(&mut scanner.edges),
                    );
                }
            }
            HirItemKind::Struct(s) => {
                for method in &s.methods {
                    if let Some(body) = &method.func.body {
                        scanner.visit_block(body);
                        edges.insert(
                            CallableKey::Method(item.def_id, method.func.name),
                            std::mem::take(&mut scanner.edges),
                        );
                    }
                }
            }
            _ => {}
        }
    }
    edges
}

struct EdgeScanner<'a> {
    types: &'a TypeTable,
    local: handroll::FxHashSet<CallableKey>,
    edges: Vec<CallableKey>,
}

impl EdgeScanner<'_> {
    fn record(&mut self, key: CallableKey) {
        if self.local.contains(&key) && !self.edges.contains(&key) {
            self.edges.push(key);
        }
    }
}

impl HirVisitor for EdgeScanner<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            // Creating a closure does not execute its body.
            HirExpressionKind::Closure(..) => return,
            HirExpressionKind::Call(callee, _, _, _)
            | HirExpressionKind::OptionalChain(callee, HirOptionalChainKind::Call(_))
            | HirExpressionKind::NonNull(callee, HirNonNullKind::Call(_)) => {
                if let HirExpressionKind::Path(def) = callee.kind {
                    self.record(CallableKey::Function(def));
                }
            }
            HirExpressionKind::MethodCall(receiver, method, _, _, _) => {
                if let Some(mut ty) = receiver.ty {
                    loop {
                        match self.types.get(ty) {
                            Type::Alias(_, inner)
                            | Type::Ref(_, inner)
                            | Type::Applied(inner, _) => ty = *inner,
                            Type::Struct(def) => {
                                self.record(CallableKey::Method(*def, *method));
                                break;
                            }
                            _ => break,
                        }
                    }
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

#[cfg(test)]
#[path = "facts_test.rs"]
mod tests;
