//! Direct HIR collector for owner-indexed dependency facts.
//!
//! Records direct value, call, method, implicit sink, nested closure,
//! address-taken callable, type-demand, route, constant, variant,
//! struct-construction, conversion-route, and imported-member references under
//! their owning body or initializer, keeping calls inside handled regions
//! visible even when `FunctionFact.call_edges` suppresses them.

use super::callables::{CallableIndex, MethodLookupCtx};
use super::closures::record_struct_field_method_value;
use super::imports::DependencyContext;
use super::routes::{NestedRouteBuffer, RouteWalkState, collect_route_declarations};
use super::table::{DependencyFactTable, OpenCallableSet};
use super::type_refs::{
    OwnerTypeProjector, TypeDemandRole, TypeDependencyCache, record_declaration_item,
    record_expr_types,
};
use super::types::{
    DependencyEdge, DependencyEdgeKind, DependencyModuleKey, DependencyOwner, DependencyPhase,
    DependencyTarget, IncompleteEvidenceReason, OwnerDependencyRow,
};
use crate::analyzed_application::PackageImportIdentities;
use crate::qualified_identity::QualifiedIdentityTable;
use crate::{Resolver, TypeTable};
use radix_hir::visit::{HirVisitor, walk_cape, walk_expr, walk_pattern};
use radix_hir::{
    DefId, HirCatch, HirConversionRoute, HirExpression, HirExpressionKind, HirFunction,
    HirItemKind, HirLocal, HirModule, HirNonNullKind, HirOptionalChainKind, HirParam, HirPattern,
    HirPresentation, LibraryRegistry,
};
use radix_lexer::{Interner, Symbol};
use radix_types::TypeId;
use std::collections::{BTreeMap, BTreeSet};

/// Borrowed same-analysis inputs consumed by [`super::analyze_dependency_facts`].
#[derive(Clone, Copy)]
pub struct DependencyAnalysisInput<'a> {
    /// Lowered, typechecked HIR module.
    pub hir: &'a HirModule,
    /// Matching type arena for the module.
    pub types: &'a TypeTable,
    /// Matching resolver carrying symbol, variant, and namespace metadata.
    pub resolver: &'a Resolver,
    /// Library provenance side table for imported bindings, items, and re-exports.
    pub libraries: &'a LibraryRegistry,
    /// Portable qualified identities derived from `libraries`.
    pub qualified_identities: &'a QualifiedIdentityTable,
    /// Optional package-level import identities for user-code sibling imports.
    pub package_import_identities: Option<&'a PackageImportIdentities>,
    /// Interner owning every [`Symbol`] in `hir` and `resolver`.
    pub interner: &'a Interner,
}

pub(super) struct CollectorEnv<'a> {
    pub(super) ctx: DependencyContext<'a>,
    pub(super) callables: CallableIndex,
    pub(super) types: &'a TypeTable,
    pub(super) libraries: &'a LibraryRegistry,
    pub(super) qualified: &'a QualifiedIdentityTable,
    pub(super) interner: &'a Interner,
    pub(super) presentation: Option<&'a HirPresentation>,
}

struct WalkCtx<'a, 'input> {
    env: &'a CollectorEnv<'input>,
    type_cache: &'a mut TypeDependencyCache<'input>,
    projector: &'a mut OwnerTypeProjector,
    nested_routes: &'a mut NestedRouteBuffer,
    nested_rows: &'a mut BTreeMap<DependencyOwner, OwnerDependencyRow>,
}

/// Collect direct dependency facts and separate import declarations for one unit.
#[must_use]
pub(super) fn collect_dependency_facts(input: &DependencyAnalysisInput<'_>) -> DependencyFactTable {
    collect_dependency_facts_with_presentation(input, None)
}

/// Collect direct dependency facts, reading pre-alias authored route spellings from `presentation`.
#[must_use]
pub(super) fn collect_dependency_facts_with_presentation(
    input: &DependencyAnalysisInput<'_>,
    presentation: Option<&HirPresentation>,
) -> DependencyFactTable {
    let unit_module = input.package_import_identities.map_or(
        DependencyModuleKey::LocalUnit,
        DependencyModuleKey::from_package_unit,
    );
    let mut table = DependencyFactTable::new(unit_module.clone());
    let ctx = DependencyContext::build(unit_module.clone(), input, &mut table);
    collect_route_declarations(input.hir, input.resolver, input.interner, &mut table);
    let callables = CallableIndex::build(unit_module, input.hir, input.resolver, input.interner);
    let env = CollectorEnv {
        ctx,
        callables,
        types: input.types,
        libraries: input.libraries,
        qualified: input.qualified_identities,
        interner: input.interner,
        presentation,
    };
    let mut nested_routes = NestedRouteBuffer::default();
    let mut nested_rows = BTreeMap::new();
    let mut type_cache = TypeDependencyCache::new(input.types);
    let mut projector = OwnerTypeProjector::new();
    let mut w = WalkCtx {
        env: &env,
        type_cache: &mut type_cache,
        projector: &mut projector,
        nested_routes: &mut nested_routes,
        nested_rows: &mut nested_rows,
    };

    for item in &input.hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                let owner = DependencyOwner::Function(item.def_id);
                let row = table.entry_row(owner.clone());
                walk_function_body(&mut w, owner, row, func);
            }
            HirItemKind::Struct(strukt) => {
                walk_declaration_item(&mut w, &mut table, item);
                for method in &strukt.methods {
                    let owner = DependencyOwner::Method {
                        owner_type: item.def_id,
                        method: method.def_id,
                    };
                    let row = table.entry_row(owner.clone());
                    walk_function_body(&mut w, owner, row, &method.func);
                }
            }
            HirItemKind::Space(space) => {
                walk_declaration_item(&mut w, &mut table, item);
                for method in &space.methods {
                    let owner = DependencyOwner::Method {
                        owner_type: item.def_id,
                        method: method.def_id,
                    };
                    let row = table.entry_row(owner.clone());
                    let mut routes = RouteWalkState::new(
                        owner.clone(),
                        env.interner,
                        env.presentation,
                        w.nested_routes,
                    );
                    let mut v = DirectBodyVisitor::new(
                        w.env,
                        owner,
                        w.type_cache,
                        w.projector,
                        row,
                        &mut routes,
                        w.nested_rows,
                        DependencyPhase::Runtime,
                        BTreeSet::new(),
                    );
                    v.visit_expr(&method.body);
                }
            }
            HirItemKind::Constant(konst) => {
                w.projector.reset_owner();
                let owner = DependencyOwner::Constant(item.def_id);
                let row = table.entry_row(owner.clone());
                if let Some(ty) = konst.ty {
                    w.projector.record_type(
                        &w.env.ctx,
                        w.type_cache,
                        row,
                        ty,
                        TypeDemandRole::TypeSignature,
                        false,
                    );
                }
                let phase = if konst.statica.is_some() {
                    DependencyPhase::CompileTime
                } else {
                    DependencyPhase::Runtime
                };
                let mut routes = RouteWalkState::new(
                    owner.clone(),
                    env.interner,
                    env.presentation,
                    w.nested_routes,
                );
                let mut v = DirectBodyVisitor::new(
                    w.env,
                    owner,
                    w.type_cache,
                    w.projector,
                    row,
                    &mut routes,
                    w.nested_rows,
                    phase,
                    BTreeSet::new(),
                );
                if let Some(authored) = konst.statica.as_ref().and_then(|s| s.authored.as_deref()) {
                    v.visit_expr(authored);
                }
                v.visit_expr(&konst.value);
            }
            HirItemKind::Enum(_)
            | HirItemKind::Interface(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Schema(_) => walk_declaration_item(&mut w, &mut table, item),
            HirItemKind::Import(_) => {}
        }
    }

    if let Some(entry) = &input.hir.entry {
        w.projector.reset_owner();
        let owner = DependencyOwner::Entry;
        let row = table.entry_row(owner.clone());
        let mut routes = RouteWalkState::new(
            owner.clone(),
            env.interner,
            env.presentation,
            w.nested_routes,
        );
        let mut v = DirectBodyVisitor::new(
            w.env,
            owner,
            w.type_cache,
            w.projector,
            row,
            &mut routes,
            w.nested_rows,
            DependencyPhase::Runtime,
            BTreeSet::new(),
        );
        v.visit_block(entry);
    }

    table.rows.extend(nested_rows);
    nested_routes.flush_into(&mut table);
    table
}

fn walk_declaration_item(
    w: &mut WalkCtx<'_, '_>,
    table: &mut DependencyFactTable,
    item: &radix_hir::HirItem,
) {
    let deferred = record_declaration_item(&w.env.ctx, w.type_cache, w.projector, table, item);
    if deferred.is_empty() {
        return;
    }
    let owner = DependencyOwner::Declaration(item.def_id);
    let row = table.entry_row(owner.clone());
    let mut routes = RouteWalkState::new(
        owner.clone(),
        w.env.interner,
        w.env.presentation,
        w.nested_routes,
    );
    let mut v = DirectBodyVisitor::new(
        w.env,
        owner,
        w.type_cache,
        w.projector,
        row,
        &mut routes,
        w.nested_rows,
        DependencyPhase::Runtime,
        BTreeSet::new(),
    );
    for (expr, role) in deferred {
        v.with_role_override(role, |v| v.visit_expr(expr));
    }
}

fn walk_function_body(
    w: &mut WalkCtx<'_, '_>,
    owner: DependencyOwner,
    row: &mut OwnerDependencyRow,
    func: &HirFunction,
) {
    w.projector.reset_owner();
    w.projector
        .record_function_signature(&w.env.ctx, w.type_cache, row, func);
    let mut declared: BTreeSet<u32> = func.params.iter().map(|p| p.def_id.0).collect();
    if let Some(cli_args) = &func.cli_args {
        declared.insert(cli_args.def_id.0);
    }
    let mut routes = RouteWalkState::new(
        owner.clone(),
        w.env.interner,
        w.env.presentation,
        w.nested_routes,
    );
    let mut v = DirectBodyVisitor::new(
        w.env,
        owner,
        w.type_cache,
        w.projector,
        row,
        &mut routes,
        w.nested_rows,
        DependencyPhase::Runtime,
        declared,
    );
    for param in &func.params {
        if let Some(default) = &param.default {
            v.with_role_override(Some(TypeDemandRole::DefaultInit), |v| {
                v.visit_expr(default);
            });
        }
    }
    if let Some(cli_args) = &func.cli_args
        && let Some(default) = &cli_args.default
    {
        v.with_role_override(Some(TypeDemandRole::DefaultInit), |v| {
            v.visit_expr(default);
        });
    }
    if let Some(body) = &func.body {
        v.visit_block(body);
    }
}

pub(super) struct DirectBodyVisitor<'env, 'input, 'row, 'routes, 'buf, 'nest> {
    pub(super) env: &'env CollectorEnv<'input>,
    pub(super) owner: DependencyOwner,
    pub(super) type_cache: &'row mut TypeDependencyCache<'input>,
    pub(super) projector: &'row mut OwnerTypeProjector,
    pub(super) row: &'row mut OwnerDependencyRow,
    pub(super) routes: &'routes mut RouteWalkState<'input, 'buf>,
    pub(super) nested_rows: &'nest mut BTreeMap<DependencyOwner, OwnerDependencyRow>,
    pub(super) phase: DependencyPhase,
    pub(super) type_role_override: Option<TypeDemandRole>,
    pub(super) in_handled_region: bool,
    pub(super) nested_ordinal: u32,
    pub(super) declared: BTreeSet<u32>,
    pub(super) known_closures: BTreeMap<u32, DependencyOwner>,
}

impl<'env, 'input, 'row, 'routes, 'buf, 'nest>
    DirectBodyVisitor<'env, 'input, 'row, 'routes, 'buf, 'nest>
{
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        env: &'env CollectorEnv<'input>,
        owner: DependencyOwner,
        type_cache: &'row mut TypeDependencyCache<'input>,
        projector: &'row mut OwnerTypeProjector,
        row: &'row mut OwnerDependencyRow,
        routes: &'routes mut RouteWalkState<'input, 'buf>,
        nested_rows: &'nest mut BTreeMap<DependencyOwner, OwnerDependencyRow>,
        phase: DependencyPhase,
        declared: BTreeSet<u32>,
    ) -> Self {
        Self {
            env,
            owner,
            type_cache,
            projector,
            row,
            routes,
            nested_rows,
            phase,
            type_role_override: None,
            in_handled_region: false,
            nested_ordinal: 0,
            declared,
            known_closures: BTreeMap::new(),
        }
    }

    pub(super) fn active_type_role(&self) -> TypeDemandRole {
        self.type_role_override.unwrap_or(match self.phase {
            DependencyPhase::CompileTime => TypeDemandRole::CompileTimeType,
            DependencyPhase::Runtime => TypeDemandRole::RuntimeLayout,
        })
    }

    pub(super) fn record_type(&mut self, ty: TypeId, role: TypeDemandRole) {
        self.projector.record_type(
            &self.env.ctx,
            self.type_cache,
            self.row,
            ty,
            role,
            self.in_handled_region,
        );
    }

    pub(super) fn with_role_override(
        &mut self,
        role: Option<TypeDemandRole>,
        f: impl FnOnce(&mut Self),
    ) {
        let prev = self.type_role_override;
        self.type_role_override = role;
        f(self);
        self.type_role_override = prev;
    }

    pub(super) fn record(&mut self, target: DependencyTarget, kind: DependencyEdgeKind) {
        self.row.insert_edge(
            DependencyEdge {
                target,
                kind,
                phase: self.phase,
            },
            self.in_handled_region,
        );
    }

    pub(super) fn mark_open(&mut self, reason: IncompleteEvidenceReason, open: OpenCallableSet) {
        self.row.open_callables.insert(open);
        self.row.mark_incomplete(reason);
    }

    fn method_ctx(&self, type_arg_count: usize, arg_count: usize) -> MethodLookupCtx<'_> {
        MethodLookupCtx {
            types: self.env.types,
            resolver: self.env.ctx.resolver,
            interner: self.env.interner,
            type_arg_count,
            arg_count,
            in_handled_region: self.in_handled_region,
        }
    }

    pub(super) fn record_conversion_target(&mut self, conv_def: DefId) {
        let resolved = self.env.ctx.resolve_def_target(conv_def);
        let is_imported = resolved.kind == DependencyEdgeKind::ImportedMemberUse
            || resolved.secondary_kind == Some(DependencyEdgeKind::ImportedMemberUse);
        self.record(resolved.target.clone(), DependencyEdgeKind::ConversionCall);
        if is_imported {
            self.record(resolved.target, DependencyEdgeKind::ImportedMemberUse);
        }
    }

    pub(super) fn record_err_conv(&mut self, err_conv: Option<DefId>) {
        if let Some(conv_def) = err_conv {
            self.record_conversion_target(conv_def);
        }
    }

    pub(super) fn with_handled(&mut self, handled: bool, f: impl FnOnce(&mut Self)) {
        let prev = self.in_handled_region;
        self.in_handled_region = handled;
        f(self);
        self.in_handled_region = prev;
    }

    fn with_phase(&mut self, phase: DependencyPhase, f: impl FnOnce(&mut Self)) {
        let prev = self.phase;
        self.phase = phase;
        f(self);
        self.phase = prev;
    }

    pub(super) fn namespace_member_target(
        &self,
        expr: &HirExpression,
        member: Symbol,
    ) -> Option<(DefId, DependencyTarget)> {
        let HirExpressionKind::Path(def_id) = &expr.kind else {
            return None;
        };
        let ns_info = self.env.ctx.namespace_info(*def_id)?;
        let target = self
            .env
            .ctx
            .resolve_namespace_member_target(*def_id, &ns_info, member);
        Some((*def_id, target))
    }
}

impl HirVisitor for DirectBodyVisitor<'_, '_, '_, '_, '_, '_> {
    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.declared.insert(def_id.0);
    }

    fn visit_param(&mut self, param: &HirParam) {
        self.declared.insert(param.def_id.0);
        self.record_type(param.ty, TypeDemandRole::TypeSignature);
        if let Some(default) = &param.default {
            self.with_role_override(Some(TypeDemandRole::DefaultInit), |v| {
                v.visit_expr(default);
            });
        }
    }

    fn visit_local(&mut self, local: &HirLocal) {
        self.declared.insert(local.def_id.0);
        if let Some(ty) = local.ty {
            self.record_type(ty, self.active_type_role());
        }
        if let Some(init) = &local.init {
            if !local.mutable
                && let HirExpressionKind::Closure(params, _, _, body) = &init.kind
            {
                let nested_owner = self.visit_closure_expr(params, body, false);
                self.known_closures.insert(local.def_id.0, nested_owner);
                return;
            }
            self.visit_expr(init);
        }
    }

    fn visit_cape(&mut self, cape: &HirCatch) {
        if let Some(ty) = cape.binding_ty {
            self.record_type(ty, self.active_type_role());
        }
        walk_cape(self, cape);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        let preds = record_expr_types(
            &self.env.ctx,
            self.type_cache,
            self.projector,
            self.row,
            expr,
            self.active_type_role(),
            self.in_handled_region,
        );
        for pred in preds {
            self.visit_expr(pred);
        }
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.record_def_ref(*def_id),
            HirExpressionKind::Field(base, member) => {
                if let Some((ns_def, target)) = self.namespace_member_target(base, *member) {
                    self.record_namespace_member_use(ns_def, *member, target);
                    return;
                }
                if let HirExpressionKind::Path(enum_def) = &base.kind
                    && let Some(variant_def) =
                        self.env.ctx.resolver.variant_child(*enum_def, *member)
                {
                    let resolved = self.env.ctx.resolve_def_target(variant_def);
                    self.record(resolved.target, DependencyEdgeKind::VariantRef);
                    return;
                }
                if let Some((target, imported)) = record_struct_field_method_value(
                    &self.env.callables,
                    base.ty,
                    *member,
                    self.env.types,
                    self.env.ctx.resolver,
                ) {
                    self.row
                        .record_callable_value(target.clone(), self.in_handled_region);
                    if imported {
                        self.record(target, DependencyEdgeKind::ImportedMemberUse);
                    }
                }
                self.visit_expr(base);
            }
            HirExpressionKind::OptionalChain(base, HirOptionalChainKind::Member(member))
            | HirExpressionKind::NonNull(base, HirNonNullKind::Member(member)) => {
                if let Some((ns_def, target)) = self.namespace_member_target(base, *member) {
                    self.record_namespace_member_use(ns_def, *member, target);
                    return;
                }
                self.visit_expr(base);
            }
            HirExpressionKind::OptionalChain(base, HirOptionalChainKind::Call(args))
            | HirExpressionKind::NonNull(base, HirNonNullKind::Call(args)) => {
                self.visit_call_expr(base, args, None);
            }
            HirExpressionKind::Call(callee, _, args, err_conv) => {
                self.visit_call_expr(callee, args, *err_conv);
            }
            HirExpressionKind::MethodCall(receiver, method, type_args, args, err_conv) => {
                if let Some((ns_def, target)) = self.namespace_member_target(receiver, *method) {
                    self.record_namespace_member_call(ns_def, target);
                } else {
                    let ctx = self.method_ctx(type_args.len(), args.len());
                    let outcome =
                        self.env
                            .callables
                            .resolve_receiver_method(receiver.ty, *method, ctx);
                    self.apply_method_outcome(outcome, DependencyEdgeKind::DirectCall);
                    self.visit_expr(receiver);
                }
                self.record_err_conv(*err_conv);
                for arg in args {
                    self.visit_expr(&arg.expr);
                }
            }
            HirExpressionKind::SinkInto { sink, item } => {
                self.visit_expr(sink);
                self.visit_expr(item);
                let ctx = self.method_ctx(0, 1);
                let outcome = self.env.callables.resolve_sink_method(sink.ty, ctx);
                self.apply_method_outcome(outcome, DependencyEdgeKind::ImplicitSinkCall);
            }
            HirExpressionKind::Struct(def_id, fields) => {
                let resolved = self.env.ctx.resolve_def_target(*def_id);
                self.record(resolved.target, DependencyEdgeKind::StructConstruct);
                for (_, value) in fields {
                    self.visit_expr(value);
                }
            }
            HirExpressionKind::Comptime(inner) => {
                self.with_role_override(None, |v| {
                    v.with_phase(DependencyPhase::CompileTime, |v| v.visit_expr(inner));
                });
            }
            HirExpressionKind::Handled { body, catch } => {
                self.with_handled(true, |v| v.visit_block(body));
                self.visit_cape(catch);
            }
            HirExpressionKind::Trap(body) => {
                self.with_handled(true, |v| v.visit_block(body));
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                self.with_handled(true, |v| v.visit_block(body));
                self.visit_expr(default);
            }
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                self.visit_expr(cond);
                if let Some(catch) = then_catch {
                    self.with_handled(true, |v| v.visit_block(then_block));
                    self.visit_cape(catch);
                } else {
                    self.visit_block(then_block);
                }
                if let Some(else_block) = else_block {
                    self.visit_block(else_block);
                }
            }
            HirExpressionKind::Conversion {
                source,
                route,
                recovery,
                ..
            } => {
                if let Some(HirConversionRoute::Function { def_id, .. }) = route {
                    self.with_handled(recovery.is_some() || self.in_handled_region, |v| {
                        v.record_conversion_target(*def_id);
                    });
                }
                self.visit_expr(source);
                if let Some(recovery) = recovery {
                    self.visit_expr(recovery);
                }
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                params,
            } => {
                self.visit_expr(target);
                self.visit_expr(source);
                self.record_conversion_assign_route(
                    expr,
                    target,
                    source,
                    params,
                    recovery.is_some(),
                );
                if let Some(recovery) = recovery {
                    self.visit_expr(recovery);
                }
            }
            HirExpressionKind::Closure(params, _, _, body) => {
                self.visit_closure_expr(params, body, true);
            }
            HirExpressionKind::Route { route, opener } => {
                self.routes.record_route(
                    self.row,
                    expr.id,
                    *route,
                    opener.as_deref(),
                    self.in_handled_region,
                );
                if let Some(opener) = opener {
                    self.visit_expr(opener);
                }
            }
            HirExpressionKind::Error => {
                self.row
                    .mark_incomplete(IncompleteEvidenceReason::SkippedForm(
                        "error_expression".to_owned(),
                    ));
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_pattern(&mut self, pattern: &HirPattern) {
        match pattern {
            HirPattern::Variant(def_id, _) => {
                let resolved = self.env.ctx.resolve_def_target(*def_id);
                self.record(resolved.target, DependencyEdgeKind::VariantRef);
            }
            HirPattern::TypeTest { ty, .. } => {
                self.record_type(*ty, TypeDemandRole::RuntimeMetadata);
            }
            HirPattern::Family {
                resolved: Some(ty), ..
            } => {
                self.record_type(*ty, TypeDemandRole::RuntimeMetadata);
            }
            _ => {}
        }
        walk_pattern(self, pattern);
    }
}
