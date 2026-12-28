//! Direct HIR collector for owner-indexed dependency facts.
//!
//! Records direct value, call, constant, variant, struct-construction,
//! conversion-route, and imported-member references under their owning body or
//! initializer, keeping calls inside handled regions visible even when
//! `FunctionFact.call_edges` suppresses them for failure propagation.

use super::imports::DependencyContext;
use super::routes::{NestedRouteBuffer, collect_route_declarations};
use super::routes_classify::classify_route_expr;
use super::table::DependencyFactTable;
use super::types::{
    DependencyEdge, DependencyEdgeKind, DependencyModuleKey, DependencyOwner, DependencyPhase,
    DependencyTarget, IncompleteEvidenceReason, OwnerDependencyRow,
};
use crate::analyzed_application::PackageImportIdentities;
use crate::qualified_identity::QualifiedIdentityTable;
use crate::{ConversionPair, Resolver, TypeTable};
use radix_hir::visit::{HirVisitor, walk_expr, walk_pattern};
use radix_hir::{
    DefId, HirConversionRoute, HirExpression, HirExpressionKind, HirFunction, HirItemKind,
    HirModule, HirNonNullKind, HirOptionalChainKind, HirPattern, HirPresentation, LibraryRegistry,
};
use radix_lexer::{Interner, Symbol};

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

    for item in &input.hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                let owner = DependencyOwner::Function(item.def_id);
                let row = table.entry_row(owner.clone());
                walk_function_body(
                    &ctx,
                    row,
                    owner,
                    input.interner,
                    presentation,
                    &mut nested_routes,
                    func,
                );
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    let owner = DependencyOwner::Method {
                        owner_type: item.def_id,
                        method: method.def_id,
                    };
                    let row = table.entry_row(owner.clone());
                    walk_function_body(
                        &ctx,
                        row,
                        owner,
                        input.interner,
                        presentation,
                        &mut nested_routes,
                        &method.func,
                    );
                }
            }
            HirItemKind::Constant(konst) => {
                let owner = DependencyOwner::Constant(item.def_id);
                let row = table.entry_row(owner.clone());
                let phase = if konst.statica.is_some() {
                    DependencyPhase::CompileTime
                } else {
                    DependencyPhase::Runtime
                };
                let mut visitor = DirectBodyVisitor::new(
                    &ctx,
                    row,
                    owner,
                    input.interner,
                    presentation,
                    &mut nested_routes,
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
            | HirItemKind::Space(_)
            | HirItemKind::Import(_) => {}
        }
    }

    if let Some(entry) = &input.hir.entry {
        let row = table.entry_row(DependencyOwner::Entry);
        let mut visitor = DirectBodyVisitor::new(
            &ctx,
            row,
            DependencyOwner::Entry,
            input.interner,
            presentation,
            &mut nested_routes,
            DependencyPhase::Runtime,
        );
        visitor.visit_block(entry);
    }

    nested_routes.flush_into(&mut table);
    table
}

fn walk_function_body(
    ctx: &DependencyContext<'_>,
    row: &mut OwnerDependencyRow,
    owner: DependencyOwner,
    interner: &Interner,
    presentation: Option<&HirPresentation>,
    nested_routes: &mut NestedRouteBuffer,
    func: &HirFunction,
) {
    let mut visitor = DirectBodyVisitor::new(
        ctx,
        row,
        owner,
        interner,
        presentation,
        nested_routes,
        DependencyPhase::Runtime,
    );
    for param in &func.params {
        if let Some(default) = &param.default {
            visitor.visit_expr(default);
        }
    }
    if let Some(cli_args) = &func.cli_args
        && let Some(default) = &cli_args.default
    {
        visitor.visit_expr(default);
    }
    if let Some(body) = &func.body {
        visitor.visit_block(body);
    }
}

struct DirectBodyVisitor<'ctx, 'input, 'row, 'routes> {
    ctx: &'ctx DependencyContext<'input>,
    row: &'row mut OwnerDependencyRow,
    root_owner: DependencyOwner,
    route_owner: DependencyOwner,
    closure_ordinals: Vec<u32>,
    interner: &'input Interner,
    presentation: Option<&'input HirPresentation>,
    nested_routes: &'routes mut NestedRouteBuffer,
    phase: DependencyPhase,
    in_handled_region: bool,
}

impl<'ctx, 'input, 'row, 'routes> DirectBodyVisitor<'ctx, 'input, 'row, 'routes> {
    fn new(
        ctx: &'ctx DependencyContext<'input>,
        row: &'row mut OwnerDependencyRow,
        owner: DependencyOwner,
        interner: &'input Interner,
        presentation: Option<&'input HirPresentation>,
        nested_routes: &'routes mut NestedRouteBuffer,
        phase: DependencyPhase,
    ) -> Self {
        Self {
            ctx,
            row,
            root_owner: owner.clone(),
            route_owner: owner,
            closure_ordinals: vec![0],
            interner,
            presentation,
            nested_routes,
            phase,
            in_handled_region: false,
        }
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

impl HirVisitor for DirectBodyVisitor<'_, '_, '_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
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
                self.with_phase(DependencyPhase::CompileTime, |v| v.visit_expr(inner));
            }
            HirExpressionKind::Handled { body, catch } => {
                self.with_handled(true, |v| v.visit_block(body));
                self.visit_block(&catch.body);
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
                    self.visit_block(&catch.body);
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
                    // Recovery catches failure of the conversion itself (its route
                    // function); source runs beforehand under the outer region.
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
                // Source evaluation precedes conversion recovery, matching function_facts.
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
                    if let Some(default) = &param.default {
                        self.visit_expr(default);
                    }
                }
                let ordinal = self.closure_ordinals.last().copied().unwrap_or(0);
                if let Some(last) = self.closure_ordinals.last_mut() {
                    *last = last.saturating_add(1);
                }
                let next_owner = DependencyOwner::NestedCallable {
                    parent: Box::new(self.route_owner.clone()),
                    ordinal,
                };
                let prev_owner = std::mem::replace(&mut self.route_owner, next_owner);
                self.closure_ordinals.push(0);
                self.visit_expr(body);
                self.closure_ordinals.pop();
                self.route_owner = prev_owner;
            }
            HirExpressionKind::Route { route, opener } => {
                let classified = classify_route_expr(
                    expr.id,
                    *route,
                    opener.as_deref(),
                    self.interner,
                    self.presentation,
                );
                if self.route_owner == self.root_owner {
                    for evidence in classified.evidence {
                        self.row.insert_route(evidence, self.in_handled_region);
                    }
                    if classified.dynamic_route_incomplete {
                        self.row
                            .mark_incomplete(IncompleteEvidenceReason::DynamicRoute);
                    }
                } else {
                    for evidence in classified.evidence {
                        self.nested_routes.record(
                            self.route_owner.clone(),
                            evidence,
                            self.in_handled_region,
                            classified.dynamic_route_incomplete,
                        );
                    }
                }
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
        if let HirPattern::Variant(def_id, _) = pattern {
            let resolved = self.ctx.resolve_def_target(*def_id);
            self.record(resolved.target, DependencyEdgeKind::VariantRef);
        }
        walk_pattern(self, pattern);
    }
}
