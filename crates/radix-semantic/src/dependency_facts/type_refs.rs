//! Per-owner type dependency roles, projection, and declaration collection.
//!
//! Demand roles keep compile-time type validation and instantiation demand
//! (`TypeSignature`, `CompileTimeType`) distinct from runtime storage/layout,
//! default-initializer, and metadata demand (`RuntimeLayout`, `RuntimeMetadata`,
//! `DefaultInit`). Type-only references never emit call, value, or service edges.

use super::imports::DependencyContext;
use super::routes::RouteWalkState;
use super::table::DependencyFactTable;
pub(super) use super::type_cache::TypeDependencyCache;
use super::types::{
    DependencyEdge, DependencyEdgeKind, DependencyOwner, DependencyPhase, DependencyTarget,
    IncompleteEvidenceReason, OwnerDependencyRow,
};
use handroll::FxHashSet;
use radix_hir::{
    DefId, HirConversionTarget, HirExpression, HirExpressionKind, HirFunction, HirItem,
    HirItemKind, HirSpaceExpr, HirSpaceExprKind, HirTypeParam, HirTypeParamConstraint,
};
use radix_types::{AppliedArg, SemanticGenericParamDefault, TypeId};
use serde::{Deserialize, Serialize};

/// Fine-grained classification of why an owner references a type definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TypeDemandRole {
    /// Signature annotation (parameter, CLI args, return, error, interface method,
    /// declared constant type, schema column, or space axis/method return type).
    TypeSignature,
    /// Compile-time type validation or generic instantiation (type alias target,
    /// generic parameter default/bound, `implet` contract ref, explicit
    /// call/method/tuple type argument, `ascribe`/`widen` target, compile-time
    /// expression type, or derived space expression).
    CompileTimeType,
    /// Runtime value storage or aggregate layout (struct/enum field storage,
    /// struct/point construction, typed local/binding slot, runtime expression
    /// type, conversion target, `MapFields.conversion`, or `CarriedReduce.state_ty`).
    RuntimeLayout,
    /// Runtime type check, tag test, or dynamic metadata (`TypeCheck`,
    /// `HirPattern::TypeTest`, or `HirPattern::Family` resolved target).
    RuntimeMetadata,
    /// Default initializer expression demand (`HirField::init` or parameter default).
    DefaultInit,
}

impl TypeDemandRole {
    /// Coarse [`DependencyEdgeKind`] matching this demand role.
    #[must_use]
    pub const fn edge_kind(self) -> DependencyEdgeKind {
        match self {
            Self::TypeSignature | Self::CompileTimeType => DependencyEdgeKind::TypeRef,
            Self::RuntimeLayout | Self::DefaultInit => DependencyEdgeKind::TypeLayout,
            Self::RuntimeMetadata => DependencyEdgeKind::TypeMetadata,
        }
    }

    /// Coarse [`DependencyPhase`] matching this demand role.
    #[must_use]
    pub const fn phase(self) -> DependencyPhase {
        match self {
            Self::TypeSignature | Self::CompileTimeType => DependencyPhase::CompileTime,
            Self::RuntimeLayout | Self::RuntimeMetadata | Self::DefaultInit => {
                DependencyPhase::Runtime
            }
        }
    }

    /// Whether this role demands runtime storage, layout, default initialization, or metadata.
    #[must_use]
    pub const fn requires_runtime_layout_or_metadata(self) -> bool {
        matches!(
            self,
            Self::RuntimeLayout | Self::RuntimeMetadata | Self::DefaultInit
        )
    }
}

/// One deduplicated type-dependency fact recorded on an [`OwnerDependencyRow`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TypeDependencyFact {
    /// Target nominal, alias, interface, or space definition.
    pub target: DependencyTarget,
    /// Role distinguishing compile-time validation from runtime layout/metadata.
    pub role: TypeDemandRole,
    /// Compile-time vs runtime phase aligned with [`TypeDemandRole::phase`].
    pub phase: DependencyPhase,
}

/// Per-owner projection helper that deduplicates repeated `(TypeId, role, in_handled)` mentions.
pub(super) struct OwnerTypeProjector {
    seen_type_roles: FxHashSet<(u32, TypeDemandRole, bool)>,
}

impl OwnerTypeProjector {
    pub(super) fn new() -> Self {
        Self {
            seen_type_roles: FxHashSet::default(),
        }
    }

    pub(super) fn reset_owner(&mut self) {
        self.seen_type_roles.clear();
    }

    pub(super) fn record_type(
        &mut self,
        ctx: &DependencyContext<'_>,
        cache: &mut TypeDependencyCache<'_>,
        row: &mut OwnerDependencyRow,
        ty: TypeId,
        role: TypeDemandRole,
        in_handled_region: bool,
    ) {
        if !self.seen_type_roles.insert((ty.0, role, in_handled_region)) {
            return;
        }
        let summary = cache.summary_for(ty);
        if summary.missing_metadata {
            row.mark_incomplete(IncompleteEvidenceReason::MissingTypeMetadata);
        }
        for &def_id in &summary.defs {
            record_type_def(ctx, row, def_id, role, in_handled_region);
        }
    }

    pub(super) fn record_type_params(
        &mut self,
        ctx: &DependencyContext<'_>,
        cache: &mut TypeDependencyCache<'_>,
        row: &mut OwnerDependencyRow,
        type_params: &[HirTypeParam],
    ) {
        let ct = TypeDemandRole::CompileTimeType;
        for tp in type_params {
            if let Some(SemanticGenericParamDefault::Type(ty)) = tp.default {
                self.record_type(ctx, cache, row, ty, ct, false);
            }
            match &tp.constraint {
                HirTypeParamConstraint::OneOf(members) => {
                    for &ty in members {
                        self.record_type(ctx, cache, row, ty, ct, false);
                    }
                }
                HirTypeParamConstraint::Implements(contracts) => {
                    for contract in contracts {
                        record_type_def(ctx, row, contract.contract, ct, false);
                        for &arg in &contract.args {
                            self.record_type(ctx, cache, row, arg, ct, false);
                        }
                    }
                }
                HirTypeParamConstraint::Any
                | HirTypeParamConstraint::Float
                | HirTypeParamConstraint::Signed
                | HirTypeParamConstraint::Unsigned
                | HirTypeParamConstraint::Bits
                | HirTypeParamConstraint::Word
                | HirTypeParamConstraint::Page
                | HirTypeParamConstraint::Decimal => {}
            }
        }
    }

    pub(super) fn record_function_signature(
        &mut self,
        ctx: &DependencyContext<'_>,
        cache: &mut TypeDependencyCache<'_>,
        row: &mut OwnerDependencyRow,
        func: &HirFunction,
    ) {
        let sig = TypeDemandRole::TypeSignature;
        self.record_type_params(ctx, cache, row, &func.type_params);
        for param in &func.params {
            self.record_type(ctx, cache, row, param.ty, sig, false);
        }
        if let Some(cli_args) = &func.cli_args {
            self.record_type(ctx, cache, row, cli_args.ty, sig, false);
        }
        if let Some(ret) = func.ret_ty {
            self.record_type(ctx, cache, row, ret, sig, false);
        }
        if let Some(err) = func.err_ty {
            self.record_type(ctx, cache, row, err, sig, false);
        }
    }

    pub(super) fn record_space_expr_types<'input>(
        &mut self,
        ctx: &DependencyContext<'input>,
        cache: &mut TypeDependencyCache<'input>,
        row: &mut OwnerDependencyRow,
        routes: &mut RouteWalkState<'input, '_>,
        root: &HirSpaceExpr,
        in_handled_region: bool,
        mut visit_expr: impl FnMut(
            &DependencyContext<'input>,
            &mut TypeDependencyCache<'input>,
            &mut Self,
            &mut OwnerDependencyRow,
            &mut RouteWalkState<'input, '_>,
            &HirExpression,
        ),
    ) {
        let mut stack = vec![root];
        while let Some(space) = stack.pop() {
            match &space.kind {
                HirSpaceExprKind::Named {
                    def_id: Some(d), ..
                } => {
                    record_type_def(
                        ctx,
                        row,
                        *d,
                        TypeDemandRole::CompileTimeType,
                        in_handled_region,
                    );
                }
                HirSpaceExprKind::Named { def_id: None, .. } => {
                    row.mark_incomplete(IncompleteEvidenceReason::MissingTypeMetadata);
                }
                HirSpaceExprKind::Paren(inner) => stack.push(inner),
                HirSpaceExprKind::Specialize { base, args } => {
                    stack.push(base);
                    for arg in args {
                        if let AppliedArg::Type(ty) = arg {
                            self.record_type(
                                ctx,
                                cache,
                                row,
                                *ty,
                                TypeDemandRole::CompileTimeType,
                                in_handled_region,
                            );
                        }
                    }
                }
                HirSpaceExprKind::Refine { base, constraints } => {
                    stack.push(base);
                    for constraint in constraints {
                        visit_expr(ctx, cache, self, row, routes, &constraint.predicate);
                    }
                }
                HirSpaceExprKind::Binary { left, right, .. } => {
                    stack.push(right);
                    stack.push(left);
                }
            }
        }
    }
}

/// Record one nominal, alias, interface, or space definition under `role`.
///
/// Deliberately emits only type-demand edges (`TypeRef`, `TypeLayout`, or
/// `TypeMetadata`) and never emits call, value, conversion, or service edges.
pub(super) fn record_type_def(
    ctx: &DependencyContext<'_>,
    row: &mut OwnerDependencyRow,
    def_id: DefId,
    role: TypeDemandRole,
    in_handled_region: bool,
) {
    let target = ctx.resolve_def_target(def_id).target;
    let phase = role.phase();
    let kind = role.edge_kind();
    row.insert_type_demand(TypeDependencyFact {
        target: target.clone(),
        role,
        phase,
    });
    row.insert_edge(
        DependencyEdge {
            target,
            kind,
            phase,
        },
        in_handled_region,
    );
}

/// Signature of the expression-walk callback passed into declaration collection.
pub(super) type ExprRoleWalker<'input> = fn(
    &DependencyContext<'input>,
    &mut TypeDependencyCache<'input>,
    &mut OwnerTypeProjector,
    &mut OwnerDependencyRow,
    &mut RouteWalkState<'input, '_>,
    &HirExpression,
    Option<TypeDemandRole>,
);

/// Collect type and initializer dependencies for non-callable declaration items.
pub(super) fn record_declaration_item<'input>(
    ctx: &DependencyContext<'input>,
    cache: &mut TypeDependencyCache<'input>,
    projector: &mut OwnerTypeProjector,
    table: &mut DependencyFactTable,
    routes: &mut RouteWalkState<'input, '_>,
    item: &HirItem,
    walk: ExprRoleWalker<'input>,
) {
    projector.reset_owner();
    let (ct, sig, layout) = (
        TypeDemandRole::CompileTimeType,
        TypeDemandRole::TypeSignature,
        TypeDemandRole::RuntimeLayout,
    );
    match &item.kind {
        HirItemKind::Struct(strukt) => {
            let row = table.entry_row(DependencyOwner::Declaration(item.def_id));
            projector.record_type_params(ctx, cache, row, &strukt.type_params);
            for contract in &strukt.implements {
                record_type_def(ctx, row, contract.contract, ct, false);
                for &arg in &contract.args {
                    projector.record_type(ctx, cache, row, arg, ct, false);
                }
            }
            for field in &strukt.fields {
                projector.record_type(ctx, cache, row, field.ty, layout, false);
                if let Some(init) = &field.init {
                    walk(
                        ctx,
                        cache,
                        projector,
                        row,
                        routes,
                        init,
                        Some(TypeDemandRole::DefaultInit),
                    );
                }
            }
        }
        HirItemKind::Enum(enum_item) => {
            let row = table.entry_row(DependencyOwner::Declaration(item.def_id));
            projector.record_type_params(ctx, cache, row, &enum_item.type_params);
            for field in &enum_item.commune_fields {
                projector.record_type(ctx, cache, row, field.ty, layout, false);
            }
            for variant in &enum_item.variants {
                for field in &variant.fields {
                    projector.record_type(ctx, cache, row, field.ty, layout, false);
                }
            }
        }
        HirItemKind::Interface(iface) => {
            let row = table.entry_row(DependencyOwner::Declaration(item.def_id));
            projector.record_type_params(ctx, cache, row, &iface.type_params);
            for method in &iface.methods {
                for param in &method.params {
                    projector.record_type(ctx, cache, row, param.ty, sig, false);
                    if let Some(default) = &param.default {
                        walk(
                            ctx,
                            cache,
                            projector,
                            row,
                            routes,
                            default,
                            Some(TypeDemandRole::DefaultInit),
                        );
                    }
                }
                for ty in [method.ret_ty, method.err_ty].into_iter().flatten() {
                    projector.record_type(ctx, cache, row, ty, sig, false);
                }
            }
        }
        HirItemKind::TypeAlias(alias) => {
            let row = table.entry_row(DependencyOwner::Declaration(item.def_id));
            projector.record_type_params(ctx, cache, row, &alias.type_params);
            projector.record_type(ctx, cache, row, alias.ty, ct, false);
        }
        HirItemKind::Schema(schema) => {
            let row = table.entry_row(DependencyOwner::Declaration(item.def_id));
            for col in &schema.columns {
                projector.record_type(ctx, cache, row, col.ty, sig, false);
            }
        }
        HirItemKind::Space(space) => {
            let row = table.entry_row(DependencyOwner::Declaration(item.def_id));
            projector.record_type_params(ctx, cache, row, &space.type_params);
            if let Some(derived) = &space.derived {
                projector.record_space_expr_types(
                    ctx,
                    cache,
                    row,
                    routes,
                    derived,
                    false,
                    |ctx, cache, proj, row, routes, pred| {
                        walk(ctx, cache, proj, row, routes, pred, None);
                    },
                );
            }
            for axis in &space.axes {
                projector.record_type(ctx, cache, row, axis.ty, sig, false);
                walk(ctx, cache, projector, row, routes, &axis.domain, None);
            }
            for constraint in &space.constraints {
                walk(
                    ctx,
                    cache,
                    projector,
                    row,
                    routes,
                    &constraint.predicate,
                    None,
                );
            }
            for method in &space.methods {
                projector.record_type(ctx, cache, row, method.ret_ty, sig, false);
                walk(ctx, cache, projector, row, routes, &method.body, None);
            }
        }
        HirItemKind::Function(_) | HirItemKind::Constant(_) | HirItemKind::Import(_) => {}
    }
}

/// Record type metadata carried directly on `expr` (excluding recursive child walks).
pub(super) fn record_expr_types<'input>(
    ctx: &DependencyContext<'input>,
    cache: &mut TypeDependencyCache<'input>,
    proj: &mut OwnerTypeProjector,
    row: &mut OwnerDependencyRow,
    routes: &mut RouteWalkState<'input, '_>,
    expr: &HirExpression,
    active_role: TypeDemandRole,
    in_handled: bool,
    walk_pred: impl FnMut(
        &DependencyContext<'input>,
        &mut TypeDependencyCache<'input>,
        &mut OwnerTypeProjector,
        &mut OwnerDependencyRow,
        &mut RouteWalkState<'input, '_>,
        &HirExpression,
    ),
) {
    let ct = TypeDemandRole::CompileTimeType;
    let sig = TypeDemandRole::TypeSignature;
    let mut rec = |ty: TypeId, role: TypeDemandRole| {
        proj.record_type(ctx, cache, row, ty, role, in_handled);
    };
    if let Some(ty) = expr.ty {
        rec(ty, active_role);
    }
    match &expr.kind {
        HirExpressionKind::Call(_, type_args, _, _)
        | HirExpressionKind::MethodCall(_, _, type_args, _, _)
        | HirExpressionKind::Tuple(_, Some(type_args)) => {
            for &ty in type_args {
                rec(ty, ct);
            }
        }
        HirExpressionKind::Struct(def_id, _) => {
            record_type_def(ctx, row, *def_id, active_role, in_handled);
        }
        HirExpressionKind::Ascribe { target, .. } => rec(*target, ct),
        HirExpressionKind::Widen { from, to, .. } => {
            rec(*from, ct);
            rec(*to, ct);
        }
        HirExpressionKind::TypeCheck { ty, .. } => rec(*ty, TypeDemandRole::RuntimeMetadata),
        HirExpressionKind::For {
            binding_ty: Some(ty),
            ..
        }
        | HirExpressionKind::MapFields {
            conversion: Some(ty),
            ..
        }
        | HirExpressionKind::CarriedReduce {
            state_ty: Some(ty), ..
        }
        | HirExpressionKind::CallDefault {
            err_ty: Some(ty), ..
        }
        | HirExpressionKind::Conversion {
            target: HirConversionTarget::Type(ty),
            ..
        } => {
            rec(*ty, active_role);
        }
        HirExpressionKind::Closure(_, ret_ty, err_ty, _) => {
            for ty in [*ret_ty, *err_ty].into_iter().flatten() {
                rec(ty, sig);
            }
        }
        HirExpressionKind::ShapedConversion(conv) => rec(conv.target_element, active_role),
        HirExpressionKind::PointConstruct { space, target, .. } => {
            rec(*target, active_role);
            proj.record_space_expr_types(ctx, cache, row, routes, space, in_handled, walk_pred);
        }
        _ => {}
    }
}
