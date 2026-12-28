//! Direct HIR collector for owner-indexed dependency facts.
//!
//! Records direct value, call, constant, variant, struct-construction,
//! conversion-route, and imported-member references under their owning body or
//! initializer, keeping calls inside handled regions visible even when
//! `FunctionFact.call_edges` suppresses them for failure propagation.

use super::imports::DependencyContext;
use super::routes::{NestedRouteBuffer, RouteWalkState, collect_route_declarations};
use super::table::DependencyFactTable;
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
use crate::{ConversionPair, Resolver, TypeTable};
use radix_hir::visit::{HirVisitor, walk_cape, walk_expr, walk_local, walk_pattern};
use radix_hir::{
    DefId, HirCatch, HirConversionRoute, HirExpression, HirExpressionKind, HirFunction,
    HirItemKind, HirLocal, HirModule, HirNonNullKind, HirOptionalChainKind, HirParam, HirPattern,
    HirPresentation, LibraryRegistry,
};
use radix_lexer::{Interner, Symbol};
use radix_types::TypeId;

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
    let ctx = DependencyContext::build(unit_module, input, &mut table);
    collect_route_declarations(input.hir, input.resolver, input.interner, &mut table);
    let mut nested_routes = NestedRouteBuffer::default();
    let mut type_cache = TypeDependencyCache::new(input.types);
    let mut projector = OwnerTypeProjector::new();

    for item in &input.hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                let owner = DependencyOwner::Function(item.def_id);
                let row = table.entry_row(owner.clone());
                let mut routes =
                    RouteWalkState::new(owner, input.interner, presentation, &mut nested_routes);
                walk_function_body(
                    &ctx,
                    &mut type_cache,
                    &mut projector,
                    row,
                    &mut routes,
                    func,
                );
            }
            HirItemKind::Struct(strukt) => {
                let mut decl_routes = RouteWalkState::new(
                    DependencyOwner::Declaration(item.def_id),
                    input.interner,
                    presentation,
                    &mut nested_routes,
                );
                record_declaration_item(
                    &ctx,
                    &mut type_cache,
                    &mut projector,
                    &mut table,
                    &mut decl_routes,
                    item,
                    walk_expr_with_role,
                );
                for method in &strukt.methods {
                    let owner = DependencyOwner::Method {
                        owner_type: item.def_id,
                        method: method.def_id,
                    };
                    let row = table.entry_row(owner.clone());
                    let mut routes = RouteWalkState::new(
                        owner,
                        input.interner,
                        presentation,
                        &mut nested_routes,
                    );
                    walk_function_body(
                        &ctx,
                        &mut type_cache,
                        &mut projector,
                        row,
                        &mut routes,
                        &method.func,
                    );
                }
            }
            HirItemKind::Constant(konst) => {
                projector.reset_owner();
                let owner = DependencyOwner::Constant(item.def_id);
                let row = table.entry_row(owner.clone());
                if let Some(ty) = konst.ty {
                    projector.record_type(
                        &ctx,
                        &mut type_cache,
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
                let mut routes =
                    RouteWalkState::new(owner, input.interner, presentation, &mut nested_routes);
                let mut visitor = DirectBodyVisitor::new(
                    &ctx,
                    &mut type_cache,
                    &mut projector,
                    row,
                    &mut routes,
                    phase,
                );
                if let Some(authored) = konst
                    .statica
                    .as_ref()
                    .and_then(|statica| statica.authored.as_deref())
                {
                    visitor.visit_expr(authored);
                }
                visitor.visit_expr(&konst.value);
            }
            HirItemKind::Enum(_)
            | HirItemKind::Interface(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Space(_) => {
                let mut decl_routes = RouteWalkState::new(
                    DependencyOwner::Declaration(item.def_id),
                    input.interner,
                    presentation,
                    &mut nested_routes,
                );
                record_declaration_item(
                    &ctx,
                    &mut type_cache,
                    &mut projector,
                    &mut table,
                    &mut decl_routes,
                    item,
                    walk_expr_with_role,
                );
            }
            HirItemKind::Import(_) => {}
        }
    }

    if let Some(entry) = &input.hir.entry {
        projector.reset_owner();
        let row = table.entry_row(DependencyOwner::Entry);
        let mut routes = RouteWalkState::new(
            DependencyOwner::Entry,
            input.interner,
            presentation,
            &mut nested_routes,
        );
        let mut visitor = DirectBodyVisitor::new(
            &ctx,
            &mut type_cache,
            &mut projector,
            row,
            &mut routes,
            DependencyPhase::Runtime,
        );
        visitor.visit_block(entry);
    }

    nested_routes.flush_into(&mut table);
    table
}

fn walk_expr_with_role<'input>(
    ctx: &DependencyContext<'input>,
    cache: &mut TypeDependencyCache<'input>,
    projector: &mut OwnerTypeProjector,
    row: &mut OwnerDependencyRow,
    routes: &mut RouteWalkState<'input, '_>,
    expr: &HirExpression,
    role_override: Option<TypeDemandRole>,
) {
    let mut v =
        DirectBodyVisitor::new(ctx, cache, projector, row, routes, DependencyPhase::Runtime);
    v.type_role_override = role_override;
    v.visit_expr(expr);
}

fn walk_function_body<'input>(
    ctx: &DependencyContext<'input>,
    cache: &mut TypeDependencyCache<'input>,
    projector: &mut OwnerTypeProjector,
    row: &mut OwnerDependencyRow,
    routes: &mut RouteWalkState<'input, '_>,
    func: &HirFunction,
) {
    projector.reset_owner();
    projector.record_function_signature(ctx, cache, row, func);
    let mut visitor =
        DirectBodyVisitor::new(ctx, cache, projector, row, routes, DependencyPhase::Runtime);
    for param in &func.params {
        if let Some(default) = &param.default {
            visitor.with_role_override(Some(TypeDemandRole::DefaultInit), |v| {
                v.visit_expr(default);
            });
        }
    }
    if let Some(cli_args) = &func.cli_args
        && let Some(default) = &cli_args.default
    {
        visitor.with_role_override(Some(TypeDemandRole::DefaultInit), |v| {
            v.visit_expr(default);
        });
    }
    if let Some(body) = &func.body {
        visitor.visit_block(body);
    }
}

struct DirectBodyVisitor<'ctx, 'input, 'row, 'routes, 'buf> {
    ctx: &'ctx DependencyContext<'input>,
    type_cache: &'row mut TypeDependencyCache<'input>,
    projector: &'row mut OwnerTypeProjector,
    row: &'row mut OwnerDependencyRow,
    routes: &'routes mut RouteWalkState<'input, 'buf>,
    phase: DependencyPhase,
    type_role_override: Option<TypeDemandRole>,
    in_handled_region: bool,
}

impl<'ctx, 'input, 'row, 'routes, 'buf> DirectBodyVisitor<'ctx, 'input, 'row, 'routes, 'buf> {
    fn new(
        ctx: &'ctx DependencyContext<'input>,
        type_cache: &'row mut TypeDependencyCache<'input>,
        projector: &'row mut OwnerTypeProjector,
        row: &'row mut OwnerDependencyRow,
        routes: &'routes mut RouteWalkState<'input, 'buf>,
        phase: DependencyPhase,
    ) -> Self {
        Self {
            ctx,
            type_cache,
            projector,
            row,
            routes,
            phase,
            type_role_override: None,
            in_handled_region: false,
        }
    }

    fn active_type_role(&self) -> TypeDemandRole {
        self.type_role_override.unwrap_or(match self.phase {
            DependencyPhase::CompileTime => TypeDemandRole::CompileTimeType,
            DependencyPhase::Runtime => TypeDemandRole::RuntimeLayout,
        })
    }

    fn record_type(&mut self, ty: TypeId, role: TypeDemandRole) {
        self.projector.record_type(
            self.ctx,
            self.type_cache,
            self.row,
            ty,
            role,
            self.in_handled_region,
        );
    }

    fn with_role_override(&mut self, role: Option<TypeDemandRole>, f: impl FnOnce(&mut Self)) {
        let prev = self.type_role_override;
        self.type_role_override = role;
        f(self);
        self.type_role_override = prev;
    }

    fn record(&mut self, target: DependencyTarget, kind: DependencyEdgeKind) {
        let edge = DependencyEdge {
            target,
            kind,
            phase: self.phase,
        };
        self.row.insert_edge(edge, self.in_handled_region);
    }

    fn record_def_ref(&mut self, def_id: DefId) {
        let resolved = self.ctx.resolve_def_target(def_id);
        self.record(resolved.target.clone(), resolved.kind);
        if let Some(secondary) = resolved.secondary_kind {
            self.record(resolved.target, secondary);
        }
    }

    fn record_def_call(&mut self, def_id: DefId) {
        let resolved = self.ctx.resolve_def_target(def_id);
        self.record(resolved.target.clone(), DependencyEdgeKind::DirectCall);
        self.record(resolved.target.clone(), resolved.kind);
        if let Some(secondary) = resolved.secondary_kind {
            self.record(resolved.target, secondary);
        }
    }

    fn record_namespace_member_use(&mut self, ns_def: DefId, target: DependencyTarget) {
        self.row.record_namespace_binding_use(ns_def);
        self.record(target, DependencyEdgeKind::ImportedMemberUse);
    }

    fn record_namespace_member_call(&mut self, ns_def: DefId, target: DependencyTarget) {
        self.row.record_namespace_binding_use(ns_def);
        self.record(target.clone(), DependencyEdgeKind::DirectCall);
        self.record(target, DependencyEdgeKind::ImportedMemberUse);
    }

    fn record_err_conv(&mut self, err_conv: Option<DefId>) {
        if let Some(conv_def) = err_conv {
            let resolved = self.ctx.resolve_def_target(conv_def);
            self.record(resolved.target, DependencyEdgeKind::ConversionCall);
        }
    }

    fn with_handled(&mut self, handled: bool, f: impl FnOnce(&mut Self)) {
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

    fn namespace_member_target(
        &self,
        expr: &HirExpression,
        member: Symbol,
    ) -> Option<(DefId, DependencyTarget)> {
        let HirExpressionKind::Path(def_id) = &expr.kind else {
            return None;
        };
        let ns_info = self.ctx.namespace_info(*def_id)?;
        let target = self
            .ctx
            .resolve_namespace_member_target(*def_id, &ns_info, member);
        Some((*def_id, target))
    }

    fn visit_call_expr(
        &mut self,
        callee: &HirExpression,
        args: &[radix_hir::HirCallArg],
        err_conv: Option<DefId>,
    ) {
        match &callee.kind {
            HirExpressionKind::Path(def_id) => {
                self.record_def_call(*def_id);
                if self.ctx.is_local_callable_binding(*def_id) {
                    self.row
                        .mark_incomplete(IncompleteEvidenceReason::IndirectCall);
                }
            }
            HirExpressionKind::Field(base, member) => {
                if let Some((ns_def, target)) = self.namespace_member_target(base, *member) {
                    self.record_namespace_member_call(ns_def, target);
                } else {
                    self.row
                        .mark_incomplete(IncompleteEvidenceReason::IndirectCall);
                    self.visit_expr(callee);
                }
            }
            _ => {
                self.row
                    .mark_incomplete(IncompleteEvidenceReason::IndirectCall);
                self.visit_expr(callee);
            }
        }
        self.record_err_conv(err_conv);
        self.visit_call_args(args);
    }

    fn record_conversion_assign_route(
        &mut self,
        expr: &HirExpression,
        target: &HirExpression,
        source: &HirExpression,
        params: &[Symbol],
        has_recovery: bool,
    ) {
        if !params.is_empty() {
            self.row
                .mark_incomplete(IncompleteEvidenceReason::SkippedForm(
                    "conversion_assign_route".to_owned(),
                ));
            return;
        }
        let (Some(src_ty), Some(dst_ty)) = (source.ty, target.ty.or(expr.ty)) else {
            self.row
                .mark_incomplete(IncompleteEvidenceReason::SkippedForm(
                    "conversion_assign_route".to_owned(),
                ));
            return;
        };
        let rows = self
            .ctx
            .resolver
            .conversion_rows_for(ConversionPair::new(src_ty, dst_ty));
        if rows.len() > 1 {
            self.row
                .mark_incomplete(IncompleteEvidenceReason::SkippedForm(
                    "conversion_assign_route".to_owned(),
                ));
        }
        let handled = has_recovery || self.in_handled_region;
        self.with_handled(handled, |v| {
            for row in rows {
                if let Some(fn_def) = row.fn_def_id {
                    let resolved = v.ctx.resolve_def_target(fn_def);
                    v.record(resolved.target, DependencyEdgeKind::ConversionCall);
                }
            }
        });
    }

    fn visit_call_args(&mut self, args: &[radix_hir::HirCallArg]) {
        for arg in args {
            self.visit_expr(&arg.expr);
        }
    }
}

impl HirVisitor for DirectBodyVisitor<'_, '_, '_, '_, '_> {
    fn visit_param(&mut self, param: &HirParam) {
        self.record_type(param.ty, TypeDemandRole::TypeSignature);
        if let Some(default) = &param.default {
            self.with_role_override(Some(TypeDemandRole::DefaultInit), |v| {
                v.visit_expr(default);
            });
        }
    }

    fn visit_local(&mut self, local: &HirLocal) {
        if let Some(ty) = local.ty {
            self.record_type(ty, self.active_type_role());
        }
        walk_local(self, local);
    }

    fn visit_cape(&mut self, cape: &HirCatch) {
        if let Some(ty) = cape.binding_ty {
            self.record_type(ty, self.active_type_role());
        }
        walk_cape(self, cape);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        let (role, phase, handled) = (self.active_type_role(), self.phase, self.in_handled_region);
        let role_override = self.type_role_override;
        record_expr_types(
            self.ctx,
            self.type_cache,
            self.projector,
            self.row,
            self.routes,
            expr,
            role,
            handled,
            |ctx, cache, proj, row, routes, pred| {
                let mut v = DirectBodyVisitor::new(ctx, cache, proj, row, routes, phase);
                v.type_role_override = role_override;
                v.in_handled_region = handled;
                v.visit_expr(pred);
            },
        );
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.record_def_ref(*def_id),
            HirExpressionKind::Field(base, member) => {
                if let Some((ns_def, target)) = self.namespace_member_target(base, *member) {
                    self.record_namespace_member_use(ns_def, target);
                    return;
                }
                if let HirExpressionKind::Path(enum_def) = &base.kind
                    && let Some(variant_def) = self.ctx.resolver.variant_child(*enum_def, *member)
                {
                    let resolved = self.ctx.resolve_def_target(variant_def);
                    self.record(resolved.target, DependencyEdgeKind::VariantRef);
                    return;
                }
                self.visit_expr(base);
            }
            HirExpressionKind::OptionalChain(base, HirOptionalChainKind::Member(member)) => {
                if let Some((ns_def, target)) = self.namespace_member_target(base, *member) {
                    self.record_namespace_member_use(ns_def, target);
                    return;
                }
                self.visit_expr(base);
            }
            HirExpressionKind::OptionalChain(base, HirOptionalChainKind::Call(args)) => {
                self.visit_call_expr(base, args, None);
            }
            HirExpressionKind::NonNull(base, HirNonNullKind::Member(member)) => {
                if let Some((ns_def, target)) = self.namespace_member_target(base, *member) {
                    self.record_namespace_member_use(ns_def, target);
                    return;
                }
                self.visit_expr(base);
            }
            HirExpressionKind::NonNull(base, HirNonNullKind::Call(args)) => {
                self.visit_call_expr(base, args, None);
            }
            HirExpressionKind::Call(callee, _, args, err_conv) => {
                self.visit_call_expr(callee, args, *err_conv);
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, err_conv) => {
                if let Some((ns_def, target)) = self.namespace_member_target(receiver, *method) {
                    self.record_namespace_member_call(ns_def, target);
                } else {
                    self.row
                        .mark_incomplete(IncompleteEvidenceReason::UnresolvedMethodCall);
                    self.visit_expr(receiver);
                }
                self.record_err_conv(*err_conv);
                self.visit_call_args(args);
            }
            HirExpressionKind::Struct(def_id, fields) => {
                let resolved = self.ctx.resolve_def_target(*def_id);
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
                if let Some(recovery) = recovery {
                    if let Some(HirConversionRoute::Function { def_id, .. }) = route {
                        self.with_handled(true, |v| {
                            let resolved = v.ctx.resolve_def_target(*def_id);
                            v.record(resolved.target, DependencyEdgeKind::ConversionCall);
                        });
                    }
                    self.visit_expr(source);
                    self.visit_expr(recovery);
                } else {
                    if let Some(HirConversionRoute::Function { def_id, .. }) = route {
                        let resolved = self.ctx.resolve_def_target(*def_id);
                        self.record(resolved.target, DependencyEdgeKind::ConversionCall);
                    }
                    self.visit_expr(source);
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
                self.row
                    .mark_incomplete(IncompleteEvidenceReason::UnanalyzedNestedCallable);
                for param in params {
                    self.visit_param(param);
                }
                let prev_owner = self.routes.push_closure();
                // Closures execute when invoked, not inside the enclosing failure handler.
                self.with_handled(false, |v| v.visit_expr(body));
                self.routes.pop_closure(prev_owner);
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
                let resolved = self.ctx.resolve_def_target(*def_id);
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
