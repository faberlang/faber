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

/// Collect allocation-family expression sites independently of callee edges.
/// This is only one part of the static falsifier scan: callers must also account
/// for boxing and call contracts.
/// Keep the expression cases in sync with `StaticVerifier::check_static_expr`.
#[allow(dead_code)]
pub(super) fn allocating_bodies(
    hir: &HirModule,
    types: &TypeTable,
    resolver: &crate::Resolver,
    facts: &super::ModuleFacts,
    interner: &radix_lexer::Interner,
    authored: &super::AuthoredCallables,
) -> handroll::FxHashSet<CallableKey> {
    let mut result = handroll::FxHashSet::default();
    let mut scanner = AllocationScanner {
        types,
        resolver,
        bindings: FxHashMap::default(),
        return_ty: None,
        facts,
        interner,
        authored,
        found: false,
    };
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                if let Some(body) = &func.body {
                    scanner.start_body(func);
                    scanner.visit_block(body);
                    if scanner.found {
                        result.insert(CallableKey::Function(item.def_id));
                    }
                }
            }
            HirItemKind::Struct(s) => {
                for method in &s.methods {
                    if let Some(body) = &method.func.body {
                        scanner.start_body(&method.func);
                        scanner.visit_block(body);
                        if scanner.found {
                            result.insert(CallableKey::Method(item.def_id, method.func.name));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    result
}

struct AllocationScanner<'a> {
    types: &'a TypeTable,
    resolver: &'a crate::Resolver,
    bindings: FxHashMap<radix_hir::DefId, crate::TypeId>,
    return_ty: Option<crate::TypeId>,
    facts: &'a super::ModuleFacts,
    interner: &'a radix_lexer::Interner,
    authored: &'a super::AuthoredCallables,
    found: bool,
}

impl HirVisitor for AllocationScanner<'_> {
    fn visit_local(&mut self, local: &radix_hir::HirLocal) {
        if let Some(ty) = local.ty {
            self.bindings.insert(local.def_id, ty);
            if let Some(init) = &local.init {
                self.check_boxing(ty, init);
            }
            let marked = local.init.as_ref().is_some_and(|init| {
                matches!(
                    init.kind,
                    HirExpressionKind::Marked {
                        marker: radix_hir::HirArgMarker::Copy,
                        ..
                    }
                )
            });
            if self.types.peel_access_marker(ty).0 == Some(crate::AccessMarker::Copy)
                && !marked
                && crate::passes::kernel_legality_types::allocating_family(
                    ty, self.types, self.facts,
                )
                .is_some()
            {
                self.found = true;
            }
        }
        radix_hir::visit::walk_local(self, local);
    }

    fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
        if let radix_hir::HirStatementKind::Return(Some(expr)) = &stmt.kind
            && let Some(ty) = self.return_ty
        {
            self.check_boxing(ty, expr);
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        use radix_hir::{HirArgMarker, HirBinOp};
        if matches!(expr.kind, HirExpressionKind::Closure(..)) {
            if self
                .authored
                .closures
                .get(&expr.id)
                .is_some_and(|mark| mark.is_capturing)
            {
                self.found = true;
            }
            return;
        }
        if let HirExpressionKind::Assign(target, value) = &expr.kind
            && let Some(ty) = target.ty
        {
            self.check_boxing(ty, value);
        }
        let args = match &expr.kind {
            HirExpressionKind::Call(_, _, args, _)
            | HirExpressionKind::OptionalChain(_, HirOptionalChainKind::Call(args))
            | HirExpressionKind::NonNull(_, HirNonNullKind::Call(args))
            | HirExpressionKind::MethodCall(_, _, _, args, _) => Some(args),
            _ => None,
        };
        if let Some(args) = args {
            for arg in args {
                if arg.marker == Some(HirArgMarker::Copy)
                    && arg.expr.ty.is_some_and(|ty| {
                        crate::passes::kernel_legality_types::allocating_family(
                            ty, self.types, self.facts,
                        )
                        .is_some()
                    })
                {
                    self.found = true;
                }
            }
        }
        if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
            && let Some(ty) = receiver.ty
            && !self.is_struct_or_interface(ty)
            && crate::passes::kernel_legality_types::allocating_family(ty, self.types, self.facts)
                .is_some()
            && radix_intrinsics::lookup_method_for_type_id(
                ty,
                self.types,
                self.interner.resolve(*method),
                args.len(),
            )
            .is_some_and(radix_intrinsics::is_mutating_receiver)
        {
            self.found = true;
        }
        let ty = match &expr.kind {
            HirExpressionKind::FormatCall(..)
            | HirExpressionKind::Format { .. }
            | HirExpressionKind::Literal(_)
            | HirExpressionKind::Empty
            | HirExpressionKind::Array(_)
            | HirExpressionKind::Struct(..)
            | HirExpressionKind::Tuple(..)
            | HirExpressionKind::Sort { .. }
            | HirExpressionKind::Conversion { .. }
            | HirExpressionKind::Widen { .. }
            | HirExpressionKind::Unary(_, _) => expr.ty,
            HirExpressionKind::Ascribe { target, .. } => Some(expr.ty.unwrap_or(*target)),
            HirExpressionKind::ConversionAssign { target, .. } => expr.ty.or(target.ty),
            HirExpressionKind::Binary(op, _, _) if !matches!(op, HirBinOp::Coalesce) => expr.ty,
            HirExpressionKind::Marked {
                marker: HirArgMarker::Copy,
                expr: inner,
            } => expr.ty.or(inner.ty),
            HirExpressionKind::CopyInto { target, value } => target.ty.or(value.ty),
            _ => None,
        };
        if ty.is_some_and(|ty| {
            crate::passes::kernel_legality_types::allocating_family(ty, self.types, self.facts)
                .is_some()
        }) {
            self.found = true;
        }
        walk_expr(self, expr);
    }
}

impl AllocationScanner<'_> {
    fn start_body(&mut self, func: &radix_hir::HirFunction) {
        self.found = func.is_async;
        self.return_ty = func.ret_ty;
        self.bindings.clear();
        for param in &func.params {
            self.bindings.insert(param.def_id, param.ty);
        }
    }

    fn check_boxing(&mut self, ty: crate::TypeId, source: &HirExpression) {
        if super::alloc::is_interface_boxing(ty, source, self.types, self.resolver, &self.bindings)
            && crate::passes::kernel_legality_types::allocating_family(ty, self.types, self.facts)
                .is_some()
        {
            self.found = true;
        }
    }

    // The verifier resolves struct and interface methods before intrinsic growth.
    fn is_struct_or_interface(&self, mut ty: crate::TypeId) -> bool {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Applied(inner, _) => {
                    ty = *inner
                }
                Type::Struct(_) | Type::Interface(_) => return true,
                _ => return false,
            }
        }
    }
}
