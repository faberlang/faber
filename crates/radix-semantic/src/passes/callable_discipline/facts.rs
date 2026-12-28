//! Same-module static fact and call-graph collection for discipline inference.
//!
//! Scans every same-module callable into `CallableFacts` using the shared
//! allocation, interface-boxing, and call-target resolution helpers from
//! `alloc.rs` and `calls.rs` so inference stays in exact parity with
//! `StaticVerifier`.
//!
//! Imported callables, interface methods, and bodiless declarations contribute
//! strictly their signature flags (`InterfaceCallable` / HIR flags), never
//! cross-module or dynamic body inference.
//!

use super::alloc::{
    StaticExprAction, classify_static_expr, func_sig_from_type, has_allocating_copy_arg,
    is_interface_boxing, unmarked_copy_local_type,
};
use super::calls::{
    CallResolutionCtx, ResolvedCall, ResolvedMethodCall, resolve_call_target,
    resolve_method_call_target,
};
use super::fixed_point::{CallableFacts, CallableKey, Discipline};
use super::signatures::{AuthoredCallables, CallableContracts};
use crate::passes::kernel_legality::ModuleFacts;
use crate::passes::kernel_legality_types::{allocating_family, direct_allocating_family};
use crate::{Resolver, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirLocal,
    HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Symbol};

/// Collect local static falsifiers, external call contracts, and same-module call edges.
pub(super) fn scan(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    module_facts: &ModuleFacts,
    contracts: &CallableContracts,
    authored: &AuthoredCallables,
) -> FxHashMap<CallableKey, CallableFacts> {
    let mut local_bodies = FxHashSet::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                if func.body.is_some() {
                    local_bodies.insert(CallableKey::Function(item.def_id));
                }
            }
            HirItemKind::Struct(struct_item) => {
                for method in &struct_item.methods {
                    if method.func.body.is_some() {
                        local_bodies.insert(CallableKey::Method(item.def_id, method.func.name));
                    }
                }
            }
            HirItemKind::Interface(_)
            | HirItemKind::Enum(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Space(_)
            | HirItemKind::Constant(_)
            | HirItemKind::Import(_) => {}
        }
    }

    let mut scanner = FactScanner {
        ctx: CallResolutionCtx {
            contracts,
            resolver,
            types,
            facts: module_facts,
            interner,
        },
        authored,
        local_bodies,
        bindings: FxHashMap::default(),
        return_ty: None,
        static_ok: true,
        pure_ok: true,
        callees: Vec::new(),
        closure_facts: FxHashMap::default(),
        console_defs: resolver
            .deprecated_io_console_defs(interner)
            .into_iter()
            .collect(),
    };

    let mut result = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                let key = CallableKey::Function(item.def_id);
                let fact = scanner.scan_function(func, None);
                result.insert(key, fact);
            }
            HirItemKind::Struct(struct_item) => {
                for method in &struct_item.methods {
                    let key = CallableKey::Method(item.def_id, method.func.name);
                    let fact = scanner.scan_function(&method.func, Some(item.def_id));
                    result.insert(key, fact);
                }
            }
            HirItemKind::Interface(iface) => {
                for method in &iface.methods {
                    let authored_discipline = Discipline {
                        is_pure: method.is_pure,
                        is_static: method.is_static,
                    };
                    result.insert(
                        CallableKey::InterfaceMethod(item.def_id, method.name),
                        CallableFacts {
                            authored: authored_discipline,
                            intrinsic: authored_discipline,
                            callees: Vec::new(),
                        },
                    );
                }
            }
            HirItemKind::Constant(constant) => {
                scanner.bindings.clear();
                scanner.return_ty = None;
                scanner.static_ok = true;
                scanner.pure_ok = true;
                scanner.callees.clear();
                scanner.visit_expr(&constant.value);
            }
            HirItemKind::Enum(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Space(_)
            | HirItemKind::Import(_) => {}
        }
    }
    if let Some(entry) = &hir.entry {
        scanner.bindings.clear();
        scanner.return_ty = None;
        scanner.static_ok = true;
        scanner.pure_ok = true;
        scanner.callees.clear();
        scanner.visit_block(entry);
    }
    result.extend(scanner.closure_facts);

    result
}

struct FactScanner<'a> {
    ctx: CallResolutionCtx<'a>,
    authored: &'a AuthoredCallables,
    local_bodies: FxHashSet<CallableKey>,
    bindings: FxHashMap<DefId, TypeId>,
    return_ty: Option<TypeId>,
    static_ok: bool,
    pure_ok: bool,
    callees: Vec<CallableKey>,
    closure_facts: FxHashMap<CallableKey, CallableFacts>,
    console_defs: FxHashSet<DefId>,
}

impl FactScanner<'_> {
    fn scan_function(
        &mut self,
        func: &HirFunction,
        receiver_struct: Option<DefId>,
    ) -> CallableFacts {
        let authored = Discipline {
            is_pure: func.is_pure,
            is_static: func.is_static,
        };
        let Some(body) = &func.body else {
            return CallableFacts {
                authored,
                intrinsic: authored,
                callees: Vec::new(),
            };
        };

        self.bindings.clear();
        if let Some(struct_def) = receiver_struct
            && let Some(symbol) = self.ctx.resolver.get_symbol(struct_def)
            && let Some(ty) = symbol.ty
        {
            self.bindings.insert(struct_def, ty);
        }
        for param in &func.params {
            self.bindings.insert(param.def_id, param.ty);
        }
        self.return_ty = func.ret_ty;
        self.static_ok = !func.is_async && !func.is_capturing;
        self.pure_ok = !func.is_async && !func.is_generator;
        self.callees.clear();

        self.visit_block(body);

        CallableFacts {
            authored,
            intrinsic: Discipline {
                is_pure: self.pure_ok,
                is_static: self.static_ok,
            },
            callees: std::mem::take(&mut self.callees),
        }
    }

    fn record_edge(&mut self, key: CallableKey) {
        if !self.callees.contains(&key) {
            self.callees.push(key);
        }
    }

    fn check_allocating(&mut self, ty: TypeId) {
        if allocating_family(ty, self.ctx.types, self.ctx.facts).is_some() {
            self.static_ok = false;
        }
    }

    fn check_direct_allocating(&mut self, ty: TypeId) {
        if direct_allocating_family(ty, self.ctx.types, self.ctx.facts).is_some() {
            self.static_ok = false;
        }
    }

    fn check_boxing(&mut self, target_ty: TypeId, source: &HirExpression) {
        if is_interface_boxing(
            target_ty,
            source,
            self.ctx.types,
            self.ctx.resolver,
            &self.bindings,
        ) {
            self.check_allocating(target_ty);
        }
    }

    fn check_param_boxing(&mut self, param_types: &[TypeId], args: &[HirCallArg]) {
        for (&param_ty, arg) in param_types.iter().zip(args.iter()) {
            self.check_boxing(param_ty, &arg.expr);
        }
    }

    fn scan_call(&mut self, callee: &HirExpression, args: &[HirCallArg]) {
        if has_allocating_copy_arg(args, self.ctx.types, self.ctx.facts) {
            self.static_ok = false;
        }
        match resolve_call_target(callee, &self.ctx) {
            ResolvedCall::Function {
                def_id,
                is_static,
                is_pure,
                param_types,
            } => {
                self.check_param_boxing(&param_types, args);
                let key = CallableKey::Function(def_id);
                if self.local_bodies.contains(&key) {
                    self.record_edge(key);
                } else {
                    self.static_ok &= is_static;
                    self.pure_ok &= is_pure;
                }
            }
            ResolvedCall::Signature {
                is_static,
                is_pure,
                param_types,
            } => {
                self.check_param_boxing(&param_types, args);
                self.static_ok &= is_static;
                self.pure_ok &= is_pure;
            }
            ResolvedCall::Unknown => {}
        }
    }

    fn scan_method_call(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        type_arg_count: usize,
        args: &[HirCallArg],
        result_ty: Option<TypeId>,
    ) {
        if has_allocating_copy_arg(args, self.ctx.types, self.ctx.facts) {
            self.static_ok = false;
        }
        match resolve_method_call_target(
            receiver,
            method,
            type_arg_count,
            args,
            result_ty,
            &self.ctx,
        ) {
            ResolvedMethodCall::Namespace {
                is_static,
                is_pure,
                param_types,
            } => {
                self.check_param_boxing(&param_types, args);
                if is_pure == Some(false) {
                    self.pure_ok = false;
                }
                if is_static == Some(false) {
                    self.static_ok = false;
                }
            }
            ResolvedMethodCall::StructMethod {
                struct_def,
                method,
                is_static,
                is_pure,
                param_types,
            } => {
                self.check_param_boxing(&param_types, args);
                let key = CallableKey::Method(struct_def, method);
                if self.local_bodies.contains(&key) {
                    self.record_edge(key);
                } else {
                    self.static_ok &= is_static;
                    self.pure_ok &= is_pure;
                }
            }
            ResolvedMethodCall::StructField {
                is_static,
                is_pure,
                param_types,
            }
            | ResolvedMethodCall::InterfaceMethod {
                is_static,
                is_pure,
                param_types,
            } => {
                self.check_param_boxing(&param_types, args);
                self.static_ok &= is_static;
                self.pure_ok &= is_pure;
            }
            ResolvedMethodCall::MutatingReceiverGrowth { .. }
            | ResolvedMethodCall::AllocatingIntrinsic { .. } => {
                self.static_ok = false;
            }
            ResolvedMethodCall::Other => {}
        }
    }
}

impl HirVisitor for FactScanner<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        if let Some(local_ty) = local.ty {
            self.bindings.insert(local.def_id, local_ty);
            if let Some(init) = &local.init {
                self.check_boxing(local_ty, init);
            }
        }
        if let Some(copy_ty) = unmarked_copy_local_type(local, self.ctx.types) {
            self.check_allocating(copy_ty);
        }
        walk_local(self, local);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::Return(Some(expr)) = &stmt.kind
            && let Some(ret_ty) = self.return_ty
        {
            self.check_boxing(ret_ty, expr);
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Closure(params, ret_ty, _, body) = &expr.kind {
            let mark = self
                .authored
                .closures
                .get(&expr.id)
                .copied()
                .unwrap_or_default();
            if mark.is_capturing {
                self.static_ok = false;
            }
            // Scan the closure's own body independently so `CallableDisciplineReport`
            // settles `{is_pure, is_static}` for closures as well as named callables.
            // Creating a closure still does not execute its body inside the enclosing caller.
            let prev_return_ty = self.return_ty;
            let prev_static_ok = self.static_ok;
            let prev_pure_ok = self.pure_ok;
            let prev_callees = std::mem::take(&mut self.callees);
            for param in params {
                self.bindings.insert(param.def_id, param.ty);
            }
            let closure_ret_ty = (*ret_ty).or_else(|| {
                expr.ty
                    .and_then(|ty| func_sig_from_type(ty, self.ctx.types).map(|sig| sig.ret))
            });
            self.return_ty = closure_ret_ty;
            self.static_ok = !mark.is_capturing && !mark.is_async;
            self.pure_ok = !mark.is_async;
            if let Some(expected_ret) = closure_ret_ty {
                if let HirExpressionKind::Block(block) = &body.kind {
                    if let Some(tail) = &block.expr {
                        self.check_boxing(expected_ret, tail);
                    }
                } else {
                    self.check_boxing(expected_ret, body);
                }
            }
            self.visit_expr(body);
            let closure_fact = CallableFacts {
                authored: Discipline {
                    is_pure: mark.is_pure,
                    is_static: mark.is_static,
                },
                intrinsic: Discipline {
                    is_pure: self.pure_ok,
                    is_static: self.static_ok,
                },
                callees: std::mem::take(&mut self.callees),
            };
            self.closure_facts
                .insert(CallableKey::Closure(expr.id), closure_fact);
            self.return_ty = prev_return_ty;
            self.static_ok = prev_static_ok;
            self.pure_ok = prev_pure_ok;
            self.callees = prev_callees;
            return;
        }

        // Deprecated output rewrites to a sink into the hidden console namespace,
        // which is a host effect like the legacy output node it replaces.
        let console_sink = match &expr.kind {
            HirExpressionKind::CopyInto { target, .. } => Some(target.as_ref()),
            HirExpressionKind::SinkInto { sink, .. } => Some(sink.as_ref()),
            _ => None,
        };
        if let Some(HirExpressionKind::Field(object, _)) = console_sink.map(|sink| &sink.kind)
            && matches!(&object.kind, HirExpressionKind::Path(def_id) if self.console_defs.contains(def_id))
        {
            self.pure_ok = false;
        }

        if matches!(
            expr.kind,
            |HirExpressionKind::ReadLine| HirExpressionKind::Route { .. }
                | HirExpressionKind::LegacySuspend(_)
                | HirExpressionKind::Yield(_)
                | HirExpressionKind::ReturnAwait(_)
                | HirExpressionKind::Await(_)
        ) {
            self.pure_ok = false;
        }

        if let HirExpressionKind::SinkInto { sink, .. } = &expr.kind
            && let Some(sink_method) = self
                .ctx
                .interner
                .lookup(crate::radix_contract::SINKING_METHOD)
            && let Some(sink_ty) = sink.ty
        {
            let (_, inner) = self.ctx.types.peel_access_marker(sink_ty);
            match self.ctx.types.get(inner) {
                radix_types::Type::Struct(_)
                | radix_types::Type::Interface(_)
                | radix_types::Type::Applied(..) => {
                    self.scan_method_call(sink, sink_method, 0, &[], expr.ty);
                }
                radix_types::Type::Param(_) => {
                    if let Some(contract) = self.ctx.types.sinking_contract
                        && self
                            .ctx
                            .contracts
                            .interface_methods
                            .get(&(contract, sink_method))
                            .is_some_and(|sig| !sig.is_pure)
                    {
                        self.pure_ok = false;
                    }
                }
                _ => {}
            }
        }

        match classify_static_expr(expr, self.ctx.types) {
            StaticExprAction::Allocating(ty) => self.check_allocating(ty),
            StaticExprAction::DirectAllocating(ty) => self.check_direct_allocating(ty),
            StaticExprAction::AllocatingFamily(_) => self.static_ok = false,
            StaticExprAction::Assign { target, value } => {
                if let Some(target_ty) = target.ty {
                    self.check_boxing(target_ty, value);
                }
            }
            StaticExprAction::Call { callee, args } => self.scan_call(callee, args),
            StaticExprAction::MethodCall {
                receiver,
                method,
                type_arg_count,
                args,
                result_ty,
            } => self.scan_method_call(receiver, method, type_arg_count, args, result_ty),
            StaticExprAction::None => {}
        }

        walk_expr(self, expr);
    }
}

#[cfg(test)]
#[path = "facts_test.rs"]
mod tests;
