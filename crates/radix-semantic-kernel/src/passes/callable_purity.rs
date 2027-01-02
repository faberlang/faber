//! Decidable semantic enforcement for `captura` (`capture`), `purus` (`pure`), and
//! `immutata` (`readonly`) callables.
//!
//! - Capture-free by default (`captura` / `capture` opts in): unless marked `capture`,
//!   no binding declared in an enclosing function, method, entry block, or outer closure
//!   may be referenced inside a closure body. Module-level functions, types, and
//!   namespaces do not require a closure environment and remain permitted.
//! - `purus` (`pure`): effect-free callable. Forbids `async`/`generator` posture and
//!   suspension/yield forms (`cede`, `yield`, `await`, `reddet`, `exspecta`), host
//!   I/O and ambient conversation effects (`scribe`, `read_line`, `ad`), and calls
//!   to non-`pure` functions, methods, or callable values. Deterministic local `mut`
//!   bindings, explicit `mut` parameters (isolated by `SEM065`), `⇥ E` error
//!   channels, and ordinary runtime-checked traps (`xs[i]`, overflow, `mori`) remain
//!   permitted. A `pure` closure may mutate only its own locals and its own
//!   explicit `mut` parameters: assignments (`←`, `↤`, `⇇`), postfix `↑`/`↓`, and
//!   receiver-mutating method calls that target a binding declared in an
//!   enclosing callable or closure are rejected (`pure_capture_mutation_forbidden`).
//! - `immutata` (`readonly`): protects declared functions' and methods' parameter
//!   and receiver roots, readonly closures' parameter roots, including in nested
//!   closures. Calls require a readonly contract: declared, imported, and
//!   interface method contracts are consulted; callables with no recorded
//!   contract conservatively count as mutating.

use super::callable_discipline::{CallableDisciplineReport, fixed_point::CallableKey};
use super::method_receiver_mutation::{self, MutatingMethods, class_def, place_root};
use crate::{Resolver, SemanticError, SemanticErrorKind, SymbolKind, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirArgMarker, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirItemKind,
    HirLocal, HirModule, HirParamMode, HirStatement, HirStatementKind,
};
use radix_intrinsics::{is_mutating_receiver, lookup_method_for_type_id};
use radix_lexer::{Interner, Span, Symbol};

use radix_diagnostics::DiagnosticId;

const ISSUE_PURE_ASYNC_FORBIDDEN: DiagnosticId = DiagnosticId::PureAsyncForbidden;
const ISSUE_PURE_HOST_EFFECT_FORBIDDEN: DiagnosticId = DiagnosticId::PureHostEffectForbidden;
const ISSUE_PURE_IMPURE_CALL_FORBIDDEN: DiagnosticId = DiagnosticId::PureImpureCallForbidden;
const ISSUE_PURE_CAPTURE_MUTATION_FORBIDDEN: DiagnosticId =
    DiagnosticId::PureCaptureMutationForbidden;
const ISSUE_READONLY_MUTATION_FORBIDDEN: DiagnosticId = DiagnosticId::ReadonlyMutationForbidden;
const ISSUE_READONLY_MUT_PARAM_FORBIDDEN: DiagnosticId = DiagnosticId::ReadonlyMutParamForbidden;
const ISSUE_CLOSURE_CAPTURE_FORBIDDEN: DiagnosticId = DiagnosticId::ClosureCaptureForbidden;

/// Check all functions, struct methods, interface methods, and nested closures in
/// `hir` for default capture-freedom (`captura` opt-in), `purus` (`pure`)
/// effect-freedom, and `immutata` (`readonly`) protection.
#[must_use]
pub fn check(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    report: &CallableDisciplineReport,
    coerced_pure_closures: &FxHashSet<radix_hir::HirId>,
) -> Vec<SemanticError> {
    let mut func_purity: FxHashMap<DefId, bool> = FxHashMap::default();
    let mut method_readonly: FxHashSet<(DefId, Symbol)> = FxHashSet::default();
    let mut interface_method_readonly: FxHashSet<(DefId, Symbol)> = FxHashSet::default();
    let mut method_purity: FxHashMap<(DefId, Symbol), bool> = FxHashMap::default();
    let mut interface_method_purity: FxHashMap<(DefId, Symbol), bool> = FxHashMap::default();
    let mut field_types: FxHashMap<(DefId, Symbol), TypeId> = FxHashMap::default();

    let mut mutating_methods = FxHashSet::default();
    for (def, fields, methods, _) in resolver.imported_file_structs() {
        for field in fields {
            field_types.insert((def, field.name), field.ty);
        }
        for method in methods {
            if method.mutates_receiver.unwrap_or(true) {
                mutating_methods.insert((def, method.name));
                mutating_methods.insert((def, method.surface_name));
            }
            method_purity.insert((def, method.name), method.sig.is_pure);
            method_purity.insert((def, method.surface_name), method.sig.is_pure);
            if method.sig.is_readonly {
                method_readonly.insert((def, method.name));
                method_readonly.insert((def, method.surface_name));
            }
        }
    }
    let mutating_methods =
        method_receiver_mutation::collect_with_seed(hir, types, interner, &mutating_methods);
    for (def, methods) in resolver.imported_file_interfaces() {
        for method in methods {
            interface_method_purity.insert((def, method.name), method.sig.is_pure);
            interface_method_purity.insert((def, method.surface_name), method.sig.is_pure);
            if method.sig.is_readonly {
                interface_method_readonly.insert((def, method.name));
                interface_method_readonly.insert((def, method.surface_name));
            }
        }
    }

    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                func_purity.insert(
                    item.def_id,
                    func.is_pure
                        || report
                            .get(&CallableKey::Function(item.def_id))
                            .is_some_and(|f| f.settled.is_pure),
                );
            }
            HirItemKind::Struct(struct_item) => {
                for field in &struct_item.fields {
                    field_types.insert((item.def_id, field.name), field.ty);
                }
                for method in &struct_item.methods {
                    if resolver.is_readonly_callable(method.def_id) {
                        method_readonly.insert((item.def_id, method.func.name));
                    }
                    method_purity.insert(
                        (item.def_id, method.func.name),
                        method.func.is_pure
                            || report
                                .get(&CallableKey::Method(item.def_id, method.func.name))
                                .is_some_and(|f| f.settled.is_pure),
                    );
                }
            }
            HirItemKind::Interface(iface) => {
                for method in &iface.methods {
                    interface_method_purity.insert((item.def_id, method.name), method.is_pure);
                    if method.is_readonly {
                        interface_method_readonly.insert((item.def_id, method.name));
                    }
                }
            }
            _ => {}
        }
    }

    let mut checker = PurityChecker {
        resolver,
        types,
        interner,
        func_purity,
        method_purity,
        method_readonly,
        interface_method_readonly,
        interface_method_purity,
        field_types,
        mutating_methods,
        coerced_pure_closures,
        diagnostics: Vec::new(),
        declared: FxHashMap::default(),
        capture_aliases: FxHashMap::default(),
        closure_blocks: Vec::new(),
        closure_depth: 0,
        sealed_depths: Vec::new(),
        in_pure: false,
        readonly_roots: FxHashSet::default(),
        readonly_aliases: FxHashSet::default(),
        readonly_depths: Vec::new(),
        block_depth: 0,
        loop_analysis_depth: 0,
        round_declared: None,
    };

    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                checker.check_function(func, item.def_id, item.span, None);
            }
            HirItemKind::Struct(struct_item) => {
                for method in &struct_item.methods {
                    checker.check_function(
                        &method.func,
                        method.def_id,
                        method.span,
                        Some(item.def_id),
                    );
                }
            }
            HirItemKind::Interface(iface) => {
                for method in &iface.methods {
                    if method.is_pure && (method.posture.is_async() || method.posture.is_stream()) {
                        checker.report(ISSUE_PURE_ASYNC_FORBIDDEN, method.span);
                    }
                    // A readonly interface contract refuses `mut` parameters:
                    // implementations could mutate through them.
                    if method.is_readonly
                        && method
                            .params
                            .iter()
                            .any(|param| param.mode == HirParamMode::Mut)
                    {
                        checker.report(ISSUE_READONLY_MUT_PARAM_FORBIDDEN, method.span);
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(entry) = &hir.entry {
        checker.reset_body_state(false);
        checker.visit_block(entry);
    }

    checker.diagnostics
}

struct PurityChecker<'a> {
    resolver: &'a Resolver,
    types: &'a TypeTable,
    interner: &'a Interner,
    func_purity: FxHashMap<DefId, bool>,
    method_purity: FxHashMap<(DefId, Symbol), bool>,
    method_readonly: FxHashSet<(DefId, Symbol)>,
    interface_method_readonly: FxHashSet<(DefId, Symbol)>,
    interface_method_purity: FxHashMap<(DefId, Symbol), bool>,
    field_types: FxHashMap<(DefId, Symbol), TypeId>,
    mutating_methods: MutatingMethods,
    coerced_pure_closures: &'a FxHashSet<radix_hir::HirId>,
    diagnostics: Vec<SemanticError>,
    declared: FxHashMap<DefId, u32>,
    capture_aliases: FxHashMap<DefId, u32>,
    closure_blocks: Vec<u32>,
    closure_depth: u32,
    sealed_depths: Vec<u32>,
    in_pure: bool,
    /// Authored readonly declaration parameters and receivers, not local bindings.
    readonly_roots: FxHashSet<DefId>,
    /// Closure depths of active readonly closures; outer captures below these
    /// depths are read-only inside their bodies.
    readonly_depths: Vec<u32>,
    // Conservative provenance for reference locals, retained across control-flow joins.
    readonly_aliases: FxHashSet<DefId>,
    block_depth: u32,
    loop_analysis_depth: u32,
    /// Binding events observed while walking one fixed-point round of a loop.
    /// A `visit_def` that fires inside the round walk names a binding the loop
    /// machinery re-initializes every iteration — a loop binder (For,
    /// ForLockstep, ForFields, ForRange, Reduction, CarriedReduction,
    /// CarriedReduce, Scan), an iteration-local local, or a pattern binding —
    /// so provenance recorded for it during the round describes one iteration
    /// and must not be retained as loop-carried state at the round merge. Loop
    /// binders never pass through `visit_local`, so the per-declaration reset
    /// there does not reach them. `None` outside a loop's round walk.
    round_declared: Option<FxHashSet<DefId>>,
}

impl PurityChecker<'_> {
    fn reset_body_state(&mut self, in_pure: bool) {
        self.declared.clear();
        self.capture_aliases.clear();
        self.closure_blocks.clear();
        self.closure_depth = 0;
        self.sealed_depths.clear();
        self.in_pure = in_pure;
        self.readonly_roots.clear();
        self.readonly_aliases.clear();
        self.readonly_depths.clear();
        self.block_depth = 0;
        self.loop_analysis_depth = 0;
        self.round_declared = None;
    }

    fn check_function(
        &mut self,
        func: &HirFunction,
        def_id: DefId,
        span: Span,
        receiver: Option<DefId>,
    ) {
        if func.is_pure && (func.is_async || func.is_generator) {
            self.report(ISSUE_PURE_ASYNC_FORBIDDEN, span);
        }
        let Some(body) = &func.body else {
            return;
        };
        self.reset_body_state(func.is_pure);
        if let Some(receiver) = receiver {
            // Lowering represents `ego`/`self` as Path(class_def), not a
            // separate HIR variant. Treat that path as an enclosing binding.
            self.declared.insert(receiver, 0);
        }
        for param in &func.params {
            self.declared.insert(param.def_id, 0);
        }
        if let Some(cli_args) = &func.cli_args {
            self.declared.insert(cli_args.def_id, 0);
        }
        if self.resolver.is_readonly_callable(def_id) {
            self.readonly_roots.extend(receiver);
            self.readonly_roots
                .extend(func.params.iter().map(|param| param.def_id));
            self.readonly_roots
                .extend(func.cli_args.iter().map(|param| param.def_id));
        }
        self.visit_block(body);
    }

    fn is_readonly_place(&self, place: &HirExpression) -> bool {
        place_root(place).is_some_and(|root| {
            self.readonly_roots.contains(&root)
                || self.readonly_aliases.contains(&root)
                || self.declared.get(&root).is_some_and(|&decl_depth| {
                    self.readonly_depths.iter().any(|&depth| decl_depth < depth)
                })
        })
    }

    /// Whether a reference alias is a local binding of the innermost active
    /// readonly callable. A binding captured from an enclosing scope stays
    /// protected state: rebinding it mutates something outside the callable.
    fn readonly_alias_is_local(&self, id: DefId) -> bool {
        let Some(&readonly_depth) = self.readonly_depths.last() else {
            // No readonly closure is active: the enclosing readonly declared
            // callable owns every alias it recorded.
            return true;
        };
        self.declared
            .get(&id)
            .is_some_and(|&decl_depth| decl_depth >= readonly_depth)
    }

    /// In write position, a contiguous window writes its receiver, not a temporary.
    fn window_write_place<'place>(&self, place: &'place HirExpression) -> &'place HirExpression {
        super::tensor_window::writable_window_receiver(place, self.types, self.interner)
            .unwrap_or(place)
    }

    fn check_readonly_mutation(&mut self, place: &HirExpression, span: Span) {
        if self.is_readonly_place(place) {
            self.report(ISSUE_READONLY_MUTATION_FORBIDDEN, span);
            return;
        }
    }

    fn report(&mut self, id: DiagnosticId, span: Span) {
        self.diagnostics.push(SemanticError::from_id(
            id,
            SemanticErrorKind::TypeMismatch,
            span,
        ));
    }

    fn func_sig_from_type(&self, mut ty: TypeId) -> Option<&radix_types::FuncSig> {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) => ty = *inner,
                Type::Func(sig) => return Some(sig),
                _ => return None,
            }
        }
    }

    fn struct_def_from_type(&self, mut ty: TypeId) -> Option<DefId> {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Applied(base, _) => ty = *base,
                Type::Struct(def_id) => return Some(*def_id),
                _ => return None,
            }
        }
    }

    fn interface_def_from_type(&self, mut ty: TypeId) -> Option<DefId> {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Applied(base, _) => ty = *base,
                Type::Interface(def_id) => return Some(*def_id),
                _ => return None,
            }
        }
    }

    fn check_call_target(&mut self, callee: &HirExpression, call_span: Span) {
        if let HirExpressionKind::Path(def_id) = &callee.kind {
            if let Some(&is_pure) = self.func_purity.get(def_id) {
                if !is_pure {
                    self.report(ISSUE_PURE_IMPURE_CALL_FORBIDDEN, call_span);
                }
                return;
            }
            if let Some(ty) = callee.ty
                && let Some(sig) = self.func_sig_from_type(ty)
            {
                if !sig.is_pure {
                    self.report(ISSUE_PURE_IMPURE_CALL_FORBIDDEN, call_span);
                }
                return;
            }
            if let Some(symbol) = self.resolver.get_symbol(*def_id)
                && let Some(ty) = symbol.ty
                && let Some(sig) = self.func_sig_from_type(ty)
                && !sig.is_pure
            {
                self.report(ISSUE_PURE_IMPURE_CALL_FORBIDDEN, call_span);
            }
            return;
        }

        if let Some(ty) = callee.ty
            && let Some(sig) = self.func_sig_from_type(ty)
            && !sig.is_pure
        {
            self.report(ISSUE_PURE_IMPURE_CALL_FORBIDDEN, call_span);
        }
    }

    fn check_method_call_target(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        call_span: Span,
    ) {
        if let HirExpressionKind::Path(def_id) = &receiver.kind
            && let Some(symbol) = self.resolver.get_symbol(*def_id)
            && symbol.kind == SymbolKind::Module
        {
            if let Some(false) = self.resolver.namespace_export_is_pure(symbol.name, method) {
                self.report(ISSUE_PURE_IMPURE_CALL_FORBIDDEN, call_span);
            }
            return;
        }

        let Some(receiver_ty) = receiver.ty else {
            return;
        };
        if let Some(struct_def) = self.struct_def_from_type(receiver_ty) {
            if let Some(&is_pure) = self.method_purity.get(&(struct_def, method)) {
                if !is_pure {
                    self.report(ISSUE_PURE_IMPURE_CALL_FORBIDDEN, call_span);
                }
            } else if let Some(&ty) = self.field_types.get(&(struct_def, method))
                && let Some(sig) = self.func_sig_from_type(ty)
                && !sig.is_pure
            {
                self.report(ISSUE_PURE_IMPURE_CALL_FORBIDDEN, call_span);
            }
            return;
        }
        if let Some(iface_def) = self.interface_def_from_type(receiver_ty)
            && let Some(&is_pure) = self.interface_method_purity.get(&(iface_def, method))
            && !is_pure
        {
            self.report(ISSUE_PURE_IMPURE_CALL_FORBIDDEN, call_span);
        }
    }

    fn shares_storage(&self, ty: TypeId) -> bool {
        if self.types.is_exclusive_value(ty) {
            return false;
        }
        let (_, inner) = self.types.peel_access_marker(ty);
        if self.types.binds_by_sharing_through_option(inner) {
            return true;
        }
        match self.types.get(inner) {
            Type::Struct(_) | Type::Interface(_) => true,
            Type::Option(inner) | Type::Alias(_, inner) => self.shares_storage(*inner),
            _ => false,
        }
    }

    fn capture_origin(&self, expr: &HirExpression) -> Option<u32> {
        if expr.ty.is_some_and(|ty| self.types.is_exclusive_value(ty)) {
            return None;
        }
        let root = place_root(expr)?;
        self.capture_aliases
            .get(&root)
            .copied()
            .or_else(|| self.declared.get(&root).copied())
    }

    /// Reject a store through a place rooted at a binding declared outside the
    /// current closure. Only meaningful inside a `pure` closure: an enclosing
    /// callable's own locals stay mutable at depth 0, and the closure's own
    /// locals and `mut` parameters sit at `closure_depth` itself.
    fn check_outer_capture_mutation(&mut self, place: &HirExpression, span: Span) {
        if self.closure_depth == 0 {
            return;
        }
        if let Some(root) = place_root(place)
            && (self
                .declared
                .get(&root)
                .is_some_and(|&depth| depth < self.closure_depth)
                || (!matches!(place.kind, HirExpressionKind::Path(_))
                    && self
                        .capture_aliases
                        .get(&root)
                        .is_some_and(|&depth| depth < self.closure_depth)))
        {
            self.report(ISSUE_PURE_CAPTURE_MUTATION_FORBIDDEN, span);
        }
    }

    fn check_alias_path_mutation(&mut self, place: &HirExpression, span: Span) {
        if let HirExpressionKind::Path(id) = place.kind
            && self
                .declared
                .get(&id)
                .is_some_and(|&depth| depth >= self.closure_depth)
            && self
                .capture_aliases
                .get(&id)
                .is_some_and(|&depth| depth < self.closure_depth)
        {
            self.report(ISSUE_PURE_CAPTURE_MUTATION_FORBIDDEN, span);
        }
    }

    /// A protected receiver may only be passed to a known readonly contract.
    fn method_is_readonly(
        &self,
        receiver: &HirExpression,
        method: Symbol,
        arg_count: usize,
    ) -> bool {
        if self.interner.resolve(method) == "__faber_glyph_imaginary" && arg_count == 0 {
            return true;
        }
        let Some(ty) = receiver.ty else {
            return false;
        };
        if let Some(def) = self.struct_def_from_type(ty) {
            return self.method_readonly.contains(&(def, method));
        }
        if let Some(iface_def) = self.interface_def_from_type(ty) {
            // Interface contracts preserve readonly through FuncSig and the
            // imported-surface tables; an unknown method counts as mutating.
            return self
                .interface_method_readonly
                .contains(&(iface_def, method));
        }
        let method_name = radix_semantic_core::passes::shared::normalize_power_glyph_name(
            self.interner.resolve(method),
        );
        lookup_method_for_type_id(ty, self.types, method_name, arg_count)
            .is_some_and(|entry| !is_mutating_receiver(entry))
    }

    /// Whether a method call writes its receiver: a mutating intrinsic row or a
    /// local or imported method that writes its receiver or has no available summary.
    fn method_mutates_receiver(
        &self,
        receiver: &HirExpression,
        method: Symbol,
        arg_count: usize,
    ) -> bool {
        let Some(ty) = receiver.ty else {
            return false;
        };
        if class_def(self.types, ty)
            .is_some_and(|def| self.mutating_methods.contains(&(def, method)))
        {
            return true;
        }
        let method_name = radix_semantic_core::passes::shared::normalize_power_glyph_name(
            self.interner.resolve(method),
        );
        lookup_method_for_type_id(ty, self.types, method_name, arg_count)
            .is_some_and(is_mutating_receiver)
    }
}

impl HirVisitor for PurityChecker<'_> {
    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        if let Some(round) = self.round_declared.as_mut() {
            round.insert(def_id);
        }
        self.declared.entry(def_id).or_insert(self.closure_depth);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        // A declaration initializes a fresh binding. Loop fixed-point rounds
        // re-walk the same bodies, so provenance recorded for this binding in
        // an earlier round describes a previous iteration and must not leak
        // into this one; the initializer below re-records whatever it aliases.
        self.capture_aliases.remove(&local.def_id);
        self.readonly_aliases.remove(&local.def_id);
        if self.in_pure && local.is_await {
            let span = local
                .init
                .as_ref()
                .map_or(Span::default(), |init| init.span);
            self.report(ISSUE_PURE_ASYNC_FORBIDDEN, span);
        }
        if local
            .ty
            .is_some_and(|ty| matches!(self.types.get(ty), Type::Ref(..)))
            && local
                .init
                .as_ref()
                .is_some_and(|init| self.is_readonly_place(init))
        {
            self.readonly_aliases.insert(local.def_id);
        }
        if let (Some(ty), Some(init)) = (local.ty, &local.init)
            && self.shares_storage(ty)
            && !self.types.is_ref_view(ty)
            && let Some(depth) = self.capture_origin(init)
            && depth < self.closure_depth
        {
            self.capture_aliases.insert(local.def_id, depth);
        }
        walk_local(self, local);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::IncDec(inc_dec) = &stmt.kind {
            self.check_readonly_mutation(&inc_dec.target, stmt.span);
        }
        if self.in_pure
            && let HirStatementKind::IncDec(inc_dec) = &stmt.kind
        {
            self.check_outer_capture_mutation(&inc_dec.target, stmt.span);
        }
        // Only a direct statement in the callable body is known to execute
        // unconditionally. Keep aliases at nested control-flow joins.
        let local_rebind = match &stmt.kind {
            HirStatementKind::Expr(expr) if self.block_depth == 1 && self.closure_depth == 0 => {
                if let HirExpressionKind::Assign(target, value) = &expr.kind
                    && let HirExpressionKind::Path(id) = &target.kind
                    && matches!(value.kind, HirExpressionKind::Path(_))
                    && target
                        .ty
                        .is_some_and(|ty| matches!(self.types.get(ty), Type::Ref(..)))
                    && !self.readonly_roots.contains(id)
                    && !self.is_readonly_place(value)
                {
                    Some(*id)
                } else {
                    None
                }
            }
            _ => None,
        };
        let capture_rebind = if let HirStatementKind::Expr(expr) = &stmt.kind
            && let HirExpressionKind::Assign(target, value) = &expr.kind
            && let HirExpressionKind::Path(id) = target.kind
            && target.ty.is_some_and(|ty| self.shares_storage(ty))
            && self
                .declared
                .get(&id)
                .is_some_and(|&depth| depth == self.closure_depth)
        {
            Some((id, self.capture_origin(value)))
        } else {
            None
        };
        walk_stmt(self, stmt);
        if let Some((id, origin)) = capture_rebind {
            if let Some(depth) = origin.filter(|&depth| depth < self.closure_depth) {
                self.capture_aliases
                    .entry(id)
                    .and_modify(|old| *old = (*old).min(depth))
                    .or_insert(depth);
            } else if self
                .closure_blocks
                .last()
                .is_some_and(|&depth| self.block_depth == depth)
            {
                self.capture_aliases.remove(&id);
            }
        }
        if let Some(id) = local_rebind {
            self.readonly_aliases.remove(&id);
        }
    }

    fn visit_block(&mut self, block: &HirBlock) {
        let prev_pure = self.in_pure;
        self.in_pure |= block.discipline.pure;
        let readonly_snapshot = block.discipline.readonly.then(|| {
            let roots = self.readonly_roots.clone();
            let aliases = self.readonly_aliases.clone();
            self.readonly_roots.extend(self.declared.keys().copied());
            (roots, aliases)
        });
        // A pure block may mutate its own locals, but not bindings captured
        // from outside that block, including through a mutable call argument.
        if block.discipline.pure {
            self.closure_depth += 1;
        }
        self.block_depth += 1;
        walk_block(self, block);
        self.block_depth -= 1;
        if block.discipline.pure {
            self.closure_depth -= 1;
        }
        if let Some((roots, aliases)) = readonly_snapshot {
            self.readonly_roots = roots;
            self.readonly_aliases = aliases;
        }
        self.in_pure = prev_pure;
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        // An empty field map has no checked step to carry the implicit pure
        // discipline. Visit the authored body, with its checked expression
        // types, as pure without changing syntax the formatter must re-emit.
        if let HirExpressionKind::MapFields {
            source,
            additional,
            name_binding,
            coordinates,
            binder,
            binder_name,
            authored_body,
            steps,
            ..
        } = &expr.kind
            && steps.is_empty()
            && expr.ty.is_some_and(|ty| {
                matches!(
                    self.types.get(self.types.peel_access_marker(ty).1),
                    Type::Struct(_) | Type::Record(_)
                )
            })
        {
            self.visit_expr(source);
            for (source, _, _) in additional {
                self.visit_expr(source);
            }
            self.visit_def(*binder, *binder_name);
            for (_, def, name) in additional {
                self.visit_def(*def, *name);
            }
            if let Some((def, name)) = name_binding {
                self.visit_def(*def, *name);
            }
            for (def, name) in coordinates {
                self.visit_def(*def, *name);
            }
            let mut body = (**authored_body).clone();
            body.discipline.pure = true;
            self.visit_block(&body);
            return;
        }
        // Compute loop-carried alias provenance before emitting diagnostics.
        if (!self.readonly_roots.is_empty() || (self.in_pure && self.closure_depth > 0))
            && self.loop_analysis_depth == 0
            && matches!(
                &expr.kind,
                HirExpressionKind::For { .. }
                    | HirExpressionKind::ForLockstep { .. }
                    | HirExpressionKind::ForFields { .. }
                    | HirExpressionKind::ForRange { .. }
                    | HirExpressionKind::Reduction { .. }
                    | HirExpressionKind::CarriedReduction { .. }
                    | HirExpressionKind::CarriedReduce { .. }
                    | HirExpressionKind::Scan { .. }
            )
        {
            // A binding whose `visit_def` event fires inside a round's walk is
            // re-initialized by the loop every iteration — a loop binder (For,
            // ForLockstep, ForFields, ForRange, Reduction, CarriedReduction,
            // CarriedReduce, Scan), an iteration-local local, or a pattern
            // binding. Provenance recorded for it during the round describes
            // one iteration only, so the merge below drops it instead of
            // retaining it as loop-carried state; bindings declared before the
            // loop keep their carried provenance (a binder never passes
            // through `visit_local`, so the per-declaration reset there does
            // not reach it). Rounds re-walk the same subtree, so the event set
            // is identical every round. Fixed-point rounds only start at
            // `loop_analysis_depth == 0`, so no other round walk can be live
            // here; the saved slot keeps the enclosing final walk's set intact.
            let prev_round_declared = self.round_declared.take();
            self.round_declared = Some(FxHashSet::default());
            loop {
                let before = self.readonly_aliases.clone();
                let captured_before = self.capture_aliases.clone();
                let diagnostic_count = self.diagnostics.len();
                self.loop_analysis_depth += 1;
                walk_expr(self, expr);
                self.loop_analysis_depth -= 1;
                self.diagnostics.truncate(diagnostic_count);
                self.readonly_aliases.extend(before.iter().copied());
                for (&id, &depth) in &captured_before {
                    self.capture_aliases
                        .entry(id)
                        .and_modify(|old| *old = (*old).min(depth))
                        .or_insert(depth);
                }
                let round_declared = self.round_declared.as_ref();
                if let Some(round_declared) = round_declared {
                    self.readonly_aliases
                        .retain(|id| !round_declared.contains(id));
                    self.capture_aliases
                        .retain(|id, _| !round_declared.contains(id));
                }
                if self.readonly_aliases == before && self.capture_aliases == captured_before {
                    break;
                }
            }
            self.round_declared = prev_round_declared;
        }

        if let HirExpressionKind::Closure(params, _, _, body) = &expr.kind {
            let qualifiers = self.resolver.clausura_qualifiers(expr.id);
            let prev_pure = self.in_pure;
            self.in_pure = qualifiers.is_pure || self.coerced_pure_closures.contains(&expr.id);
            self.closure_depth += 1;
            self.closure_blocks.push(self.block_depth + 1);
            if !qualifiers.is_capturing {
                self.sealed_depths.push(self.closure_depth);
            }
            if qualifiers.is_readonly {
                // A readonly closure protects its parameters; its own locals
                // stay mutable. Parameter identity is unique, so the roots can
                // stay in the flat set for the rest of the enclosing body.
                for param in params {
                    if param.mode == HirParamMode::Mut {
                        self.report(ISSUE_READONLY_MUT_PARAM_FORBIDDEN, param.span);
                    }
                    self.readonly_roots.insert(param.def_id);
                }
                self.readonly_depths.push(self.closure_depth);
            }
            for param in params {
                self.declared.insert(param.def_id, self.closure_depth);
            }
            self.visit_expr(body);
            if qualifiers.is_readonly {
                self.readonly_depths.pop();
            }
            if !qualifiers.is_capturing {
                self.sealed_depths.pop();
            }
            self.closure_blocks.pop();
            self.closure_depth -= 1;
            self.in_pure = prev_pure;
            return;
        }

        if let HirExpressionKind::Path(def_id) = &expr.kind
            && !self.sealed_depths.is_empty()
            && let Some(&decl_depth) = self.declared.get(def_id)
            && self
                .sealed_depths
                .iter()
                .any(|&sealed_depth| decl_depth < sealed_depth)
        {
            self.report(ISSUE_CLOSURE_CAPTURE_FORBIDDEN, expr.span);
        }

        match &expr.kind {
            HirExpressionKind::Assign(target, value) => {
                // Rebinding a local reference does not write through its referent,
                // but a captured reference binding stays protected.
                let local_alias_rebind = matches!(
                    &target.kind,
                    HirExpressionKind::Path(id)
                        if self.readonly_aliases.contains(id)
                            && self.readonly_alias_is_local(*id)
                );
                if !local_alias_rebind {
                    self.check_readonly_mutation(target, expr.span);
                }
                if target
                    .ty
                    .is_some_and(|ty| matches!(self.types.get(ty), Type::Ref(..)))
                    && self.is_readonly_place(value)
                    && let HirExpressionKind::Path(root) = &target.kind
                    && !self.readonly_roots.contains(root)
                {
                    self.readonly_aliases.insert(*root);
                }
            }
            HirExpressionKind::ConversionAssign { target, .. } => {
                self.check_readonly_mutation(target, expr.span)
            }
            HirExpressionKind::CopyInto { target, .. } => {
                self.check_readonly_mutation(self.window_write_place(target), expr.span)
            }
            HirExpressionKind::SinkInto { sink, .. } => {
                self.check_readonly_mutation(sink, expr.span)
            }
            HirExpressionKind::Call(_, _, args, _)
            | HirExpressionKind::MethodCall(_, _, _, args, _) => {
                for arg in args {
                    match arg.marker {
                        Some(HirArgMarker::Mut) => self
                            .check_readonly_mutation(self.window_write_place(&arg.expr), arg.span),
                        Some(HirArgMarker::Own) => {
                            self.check_readonly_mutation(&arg.expr, arg.span)
                        }
                        _ => {}
                    }
                }
                if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
                    && !self.method_is_readonly(receiver, *method, args.len())
                {
                    self.check_readonly_mutation(receiver, expr.span);
                }
            }
            _ => {}
        }

        if self.in_pure {
            match &expr.kind {
                HirExpressionKind::ReadLine | HirExpressionKind::Route { .. } => {
                    self.report(ISSUE_PURE_HOST_EFFECT_FORBIDDEN, expr.span);
                }
                HirExpressionKind::LegacySuspend(_)
                | HirExpressionKind::Yield(_)
                | HirExpressionKind::ReturnAwait(_)
                | HirExpressionKind::Await(_) => {
                    self.report(ISSUE_PURE_ASYNC_FORBIDDEN, expr.span);
                }
                HirExpressionKind::Assign(target, _)
                | HirExpressionKind::ConversionAssign { target, .. } => {
                    self.check_outer_capture_mutation(target, expr.span);
                }
                HirExpressionKind::CopyInto { target, .. } => {
                    // A copy into the hidden console sink is the deprecated-output
                    // rewrite, a host effect like the legacy output node.
                    if let Some(target_ty) = target.ty
                        && let Some(struct_def) = self.struct_def_from_type(target_ty)
                        && self
                            .resolver
                            .is_console_host_struct(struct_def, self.interner)
                    {
                        self.report(ISSUE_PURE_HOST_EFFECT_FORBIDDEN, expr.span);
                    }
                    let receiver = super::tensor_window::writable_window_receiver(
                        target,
                        self.types,
                        self.interner,
                    );
                    self.check_outer_capture_mutation(receiver.unwrap_or(target), expr.span);
                    if let Some(receiver) = receiver {
                        self.check_alias_path_mutation(receiver, expr.span);
                    }
                }
                HirExpressionKind::SinkInto { sink, .. } => {
                    self.check_outer_capture_mutation(sink, expr.span);
                    if let Some(sink_ty) = sink.ty {
                        if let Some(struct_def) = self.struct_def_from_type(sink_ty)
                            && self
                                .resolver
                                .is_console_host_struct(struct_def, self.interner)
                        {
                            self.report(ISSUE_PURE_HOST_EFFECT_FORBIDDEN, expr.span);
                        } else if let Some(sink_method) =
                            self.interner.lookup(crate::radix_contract::SINKING_METHOD)
                        {
                            let (_, inner) = self.types.peel_access_marker(sink_ty);
                            match self.types.get(inner) {
                                Type::Struct(_) | Type::Interface(_) | Type::Applied(..) => {
                                    self.check_method_call_target(sink, sink_method, expr.span);
                                }
                                Type::Param(_) => {
                                    if let Some(contract) = self.types.sinking_contract
                                        && self
                                            .interface_method_purity
                                            .get(&(contract, sink_method))
                                            == Some(&false)
                                    {
                                        self.report(ISSUE_PURE_IMPURE_CALL_FORBIDDEN, expr.span);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                HirExpressionKind::Call(callee, _, args, _) => {
                    self.check_call_target(callee, expr.span);
                    for arg in args {
                        if arg.marker == Some(HirArgMarker::Mut) {
                            let place = self.window_write_place(&arg.expr);
                            self.check_outer_capture_mutation(place, arg.span);
                            self.check_alias_path_mutation(place, arg.span);
                        }
                    }
                }
                HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                    self.check_method_call_target(receiver, *method, expr.span);
                    for arg in args {
                        if arg.marker == Some(HirArgMarker::Mut) {
                            let place = self.window_write_place(&arg.expr);
                            self.check_outer_capture_mutation(place, arg.span);
                            self.check_alias_path_mutation(place, arg.span);
                        }
                    }
                    if self.method_mutates_receiver(receiver, *method, args.len()) {
                        self.check_outer_capture_mutation(receiver, expr.span);
                        self.check_alias_path_mutation(receiver, expr.span);
                    }
                }
                _ => {}
            }
        }

        walk_expr(self, expr);
    }
}
