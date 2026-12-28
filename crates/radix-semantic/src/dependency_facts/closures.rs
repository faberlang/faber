//! Closure capture scanning, nested-callable traversal, and conversion-route helpers.
//!
//! Extracted from `collector.rs` and `callables.rs` to keep closure capture,
//! nested-callable traversal, and conversion-route logic cohesive.

use super::callables::{CallableIndex, MethodLookupCtx, ResolvedMethodOutcome};
use super::collector::DirectBodyVisitor;
use super::table::{IntrinsicCallFact, NestedCallableMetadata, OpenCallableKind, OpenCallableSet};
use super::type_refs::{OwnerTypeProjector, TypeDemandRole};
use super::types::{
    DependencyEdgeKind, DependencyOwner, DependencyTarget, IncompleteEvidenceReason,
    OwnerDependencyRow,
};
use crate::{ConversionPair, Resolver, SymbolKind, Type, TypeId, TypeTable};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{DefId, HirCallArg, HirExpression, HirExpressionKind, HirParam};
use radix_intrinsics::{lookup_method_for_type_id, lookup_method_generic, receivers_for_type_id};
use radix_lexer::{Interner, Symbol};
use std::collections::BTreeSet;

const MAX_TYPE_PEEL_DEPTH: usize = 64;

pub(super) fn open_outcome(
    kind: OpenCallableKind,
    reason: impl Into<String>,
    candidates: Vec<DependencyTarget>,
    ctx: MethodLookupCtx<'_>,
) -> ResolvedMethodOutcome {
    ResolvedMethodOutcome::Open {
        set: OpenCallableSet {
            kind,
            reason: reason.into(),
            candidates,
            inside_handled_region: ctx.in_handled_region,
        },
        cyclic: false,
    }
}

pub(super) fn cyclic_open_outcome(
    kind: OpenCallableKind,
    reason: impl Into<String>,
    candidates: Vec<DependencyTarget>,
    ctx: MethodLookupCtx<'_>,
) -> ResolvedMethodOutcome {
    ResolvedMethodOutcome::Open {
        set: OpenCallableSet {
            kind,
            reason: reason.into(),
            candidates,
            inside_handled_region: ctx.in_handled_region,
        },
        cyclic: true,
    }
}

pub(super) enum TypePeelError {
    OutOfBounds,
    CycleOrDepthLimit,
}

impl TypePeelError {
    pub(super) fn reason(self, subject: &str) -> &'static str {
        match self {
            Self::OutOfBounds => match subject {
                "sink" => "sink receiver type ID is out of bounds",
                _ => "receiver type ID is out of bounds",
            },
            Self::CycleOrDepthLimit => match subject {
                "sink" => "sink receiver type cycle or wrapper depth limit exceeded",
                _ => "receiver type cycle or wrapper depth limit exceeded",
            },
        }
    }
}

/// Safely peel references/access markers, aliases, and applied generics.
pub(super) fn peel_receiver_type(
    mut ty: TypeId,
    types: &TypeTable,
) -> Result<TypeId, TypePeelError> {
    let arena = types.types();
    for _ in 0..MAX_TYPE_PEEL_DEPTH {
        match arena.get(ty.0 as usize).ok_or(TypePeelError::OutOfBounds)? {
            Type::Ref(_, inner) | Type::Alias(_, inner) | Type::Applied(inner, _) => ty = *inner,
            _ => return Ok(ty),
        }
    }
    Err(TypePeelError::CycleOrDepthLimit)
}

pub(super) fn lookup_intrinsic_method(
    payload_ty: TypeId,
    method_name: &str,
    ctx: MethodLookupCtx<'_>,
) -> Option<IntrinsicCallFact> {
    ctx.types.types().get(payload_ty.0 as usize)?;
    let entry = lookup_method_for_type_id(payload_ty, ctx.types, method_name, ctx.arg_count)
        .or_else(|| {
            receivers_for_type_id(payload_ty, ctx.types)
                .iter()
                .find_map(|family| {
                    lookup_method_generic(*family, method_name, ctx.type_arg_count, ctx.arg_count)
                })
        })?;
    Some(IntrinsicCallFact {
        family: format!("{:?}", entry.receiver),
        method_name: entry.faber_name.to_owned(),
    })
}

/// Collect enclosing bindings captured by a closure `(params, body)`.
pub(super) fn collect_closure_captures(
    params: &[HirParam],
    body: &HirExpression,
    enclosing_declared: &BTreeSet<u32>,
    resolver: &Resolver,
) -> Vec<DefId> {
    struct CaptureScan<'a> {
        inner_declared: BTreeSet<u32>,
        enclosing_declared: &'a BTreeSet<u32>,
        resolver: &'a Resolver,
        captured: BTreeSet<u32>,
    }
    impl HirVisitor for CaptureScan<'_> {
        fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
            self.inner_declared.insert(def_id.0);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Path(def_id)
                    if !self.inner_declared.contains(&def_id.0)
                        && (self.enclosing_declared.contains(&def_id.0)
                            || self.resolver.get_symbol(*def_id).is_some_and(|s| {
                                matches!(s.kind, SymbolKind::Local | SymbolKind::Param)
                            })) =>
                {
                    self.captured.insert(def_id.0);
                }
                HirExpressionKind::Closure(inner_params, _, _, inner_body) => {
                    for param in inner_params {
                        self.inner_declared.insert(param.def_id.0);
                        if let Some(default) = &param.default {
                            self.visit_expr(default);
                        }
                    }
                    self.visit_expr(inner_body);
                    return;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let inner_declared = params.iter().map(|p| p.def_id.0).collect();
    let mut scan = CaptureScan {
        inner_declared,
        enclosing_declared,
        resolver,
        captured: BTreeSet::new(),
    };
    for param in params {
        if let Some(default) = &param.default {
            scan.visit_expr(default);
        }
    }
    scan.visit_expr(body);
    scan.captured.into_iter().map(DefId).collect()
}

pub(super) fn nested_owner_key(owner: &DependencyOwner) -> String {
    match owner {
        DependencyOwner::Function(def) => format!("fn:{}", def.0),
        DependencyOwner::Method { owner_type, method } => {
            format!("method:{}:{}", owner_type.0, method.0)
        }
        DependencyOwner::Constant(def) => format!("const:{}", def.0),
        DependencyOwner::Declaration(def) => format!("decl:{}", def.0),
        DependencyOwner::Entry => "entry".to_owned(),
        DependencyOwner::NestedCallable { parent, ordinal } => {
            format!("{}::closure:{ordinal}", nested_owner_key(parent))
        }
    }
}

pub(super) fn interner_text(interner: &Interner, sym: Symbol) -> String {
    interner
        .strings()
        .get(sym.0 as usize)
        .cloned()
        .unwrap_or_else(|| format!("sym-{}", sym.0))
}

impl DirectBodyVisitor<'_, '_, '_, '_> {
    pub(super) fn record_def_ref(&mut self, def_id: DefId) {
        if let Some(nested_owner) = self.known_closures.get(&def_id.0).cloned()
            && let Some(row) = self.state.nested_rows.get_mut(&nested_owner)
            && let Some(meta) = &mut row.nested_callable
        {
            meta.escapes_immediate_call = true;
        }
        let resolved = self.env.ctx.resolve_def_target(def_id);
        self.record(resolved.target.clone(), resolved.kind);
        if let Some(secondary) = resolved.secondary_kind {
            self.record(resolved.target.clone(), secondary);
        }
        if self.env.callables.is_declared_callable(
            def_id,
            self.env.ctx.resolver,
            self.env.libraries,
            self.env.qualified,
        ) {
            self.row
                .record_callable_value(resolved.target, self.in_handled_region);
        }
    }

    pub(super) fn record_def_call(&mut self, def_id: DefId) {
        let resolved = self.env.ctx.resolve_def_target(def_id);
        self.record(resolved.target.clone(), DependencyEdgeKind::DirectCall);
        self.record(resolved.target.clone(), resolved.kind);
        if let Some(secondary) = resolved.secondary_kind {
            self.record(resolved.target, secondary);
        }
    }

    pub(super) fn record_namespace_member_use(
        &mut self,
        ns_def: DefId,
        member: Symbol,
        target: DependencyTarget,
    ) {
        self.row.record_namespace_binding_use(ns_def);
        self.record(target.clone(), DependencyEdgeKind::ImportedMemberUse);
        if let Some(ns_sym) = self
            .env
            .ctx
            .namespace_info(ns_def)
            .and_then(|info| info.namespace_sym)
            && self
                .env
                .ctx
                .resolver
                .namespace_file_function_canonical(ns_sym, member)
                .is_some()
        {
            self.row
                .record_callable_value(target, self.in_handled_region);
        }
    }

    pub(super) fn record_namespace_member_call(&mut self, ns_def: DefId, target: DependencyTarget) {
        self.row.record_namespace_binding_use(ns_def);
        self.record(target.clone(), DependencyEdgeKind::DirectCall);
        self.record(target, DependencyEdgeKind::ImportedMemberUse);
    }

    pub(super) fn apply_method_outcome(
        &mut self,
        outcome: ResolvedMethodOutcome,
        call_kind: DependencyEdgeKind,
    ) {
        match outcome {
            ResolvedMethodOutcome::Method { target, imported } => {
                self.record(target.clone(), call_kind);
                if imported {
                    self.record(target, DependencyEdgeKind::ImportedMemberUse);
                }
            }
            ResolvedMethodOutcome::ClosedCandidates(targets) => {
                for (target, imported) in targets {
                    self.record(target.clone(), call_kind);
                    if imported {
                        self.record(target, DependencyEdgeKind::ImportedMemberUse);
                    }
                }
            }
            ResolvedMethodOutcome::Intrinsic(fact) => {
                self.row.intrinsic_calls.insert(fact);
            }
            ResolvedMethodOutcome::Open { set, .. } => {
                self.mark_open(IncompleteEvidenceReason::UnresolvedMethodCall, set);
            }
        }
    }

    pub(super) fn visit_closure_expr(
        &mut self,
        params: &[HirParam],
        ret_ty: Option<TypeId>,
        err_ty: Option<TypeId>,
        body: &HirExpression,
        escapes: bool,
    ) -> DependencyOwner {
        let ordinal = self.nested_ordinal;
        self.nested_ordinal += 1;
        let nested_owner = DependencyOwner::NestedCallable {
            parent: Box::new(self.owner.clone()),
            ordinal,
        };
        let target = self.env.callables.nested_callable_target(&nested_owner);
        self.record(target, DependencyEdgeKind::ClosureConstruct);

        let captured_bindings =
            collect_closure_captures(params, body, &self.declared, self.env.ctx.resolver);
        for cap_def in &captured_bindings {
            if let Some(captured_closure) = self.known_closures.get(&cap_def.0)
                && let Some(row) = self.state.nested_rows.get_mut(captured_closure)
                && let Some(meta) = &mut row.nested_callable
            {
                meta.escapes_immediate_call = true;
            }
        }
        let mut child_declared = self.declared.clone();
        for param in params {
            child_declared.insert(param.def_id.0);
        }
        let mut child_row = OwnerDependencyRow::complete_empty();
        child_row.nested_callable = Some(NestedCallableMetadata {
            parent: self.owner.clone(),
            ordinal,
            captured_bindings,
            escapes_immediate_call: escapes,
        });
        let saved_projector =
            std::mem::replace(&mut self.state.projector, OwnerTypeProjector::new());
        {
            let mut child_visitor = DirectBodyVisitor::new(
                self.env,
                nested_owner.clone(),
                self.state,
                &mut child_row,
                self.phase,
                child_declared,
            );
            for param in params {
                child_visitor.record_type(param.ty, TypeDemandRole::TypeSignature);
                if let Some(default) = &param.default {
                    child_visitor.with_role_override(Some(TypeDemandRole::DefaultInit), |v| {
                        v.visit_expr(default);
                    });
                }
            }
            for ty in [ret_ty, err_ty].into_iter().flatten() {
                child_visitor.record_type(ty, TypeDemandRole::TypeSignature);
            }
            // Closures execute when invoked, not inside the creator's failure handler.
            child_visitor.visit_expr(body);
        }
        self.state.projector = saved_projector;
        self.state
            .nested_rows
            .insert(nested_owner.clone(), child_row);
        nested_owner
    }

    pub(super) fn visit_call_expr(
        &mut self,
        callee: &HirExpression,
        args: &[HirCallArg],
        err_conv: Option<DefId>,
    ) {
        match &callee.kind {
            HirExpressionKind::Closure(params, ret_ty, err_ty, body) => {
                self.record_expr_head_types(callee);
                let nested_owner = self.visit_closure_expr(params, *ret_ty, *err_ty, body, false);
                let target = self.env.callables.nested_callable_target(&nested_owner);
                self.record(target, DependencyEdgeKind::ClosureInvoke);
            }
            HirExpressionKind::Path(def_id) => {
                if let Some(nested_owner) = self.known_closures.get(&def_id.0).cloned() {
                    let target = self.env.callables.nested_callable_target(&nested_owner);
                    self.record(target, DependencyEdgeKind::ClosureInvoke);
                } else if self.env.ctx.is_local_callable_binding(*def_id)
                    || self.declared.contains(&def_id.0)
                {
                    let resolved = self.env.ctx.resolve_def_target(*def_id);
                    self.record(resolved.target, resolved.kind);
                    self.mark_open(
                        IncompleteEvidenceReason::IndirectCall,
                        OpenCallableSet {
                            kind: OpenCallableKind::DynamicFunctionValue {
                                binding: Some(*def_id),
                            },
                            reason: "call target is a local callable binding or parameter"
                                .to_owned(),
                            candidates: Vec::new(),
                            inside_handled_region: self.in_handled_region,
                        },
                    );
                } else {
                    self.record_def_call(*def_id);
                }
            }
            HirExpressionKind::Field(base, member) => {
                if let Some((ns_def, target)) = self.namespace_member_target(base, *member) {
                    self.record_namespace_member_call(ns_def, target);
                } else {
                    self.mark_dynamic_callee(
                        callee,
                        "call target is a field expression rather than a direct function",
                    );
                }
            }
            _ => self.mark_dynamic_callee(callee, "call target is a dynamic expression"),
        }
        self.record_err_conv(err_conv);
        for arg in args {
            self.visit_expr(&arg.expr);
        }
    }

    fn mark_dynamic_callee(&mut self, callee: &HirExpression, reason: &str) {
        self.mark_open(
            IncompleteEvidenceReason::IndirectCall,
            OpenCallableSet {
                kind: OpenCallableKind::DynamicFunctionValue { binding: None },
                reason: reason.to_owned(),
                candidates: Vec::new(),
                inside_handled_region: self.in_handled_region,
            },
        );
        self.visit_expr(callee);
    }

    pub(super) fn record_conversion_assign_route(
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
            .env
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
                    v.record_conversion_target(fn_def);
                }
            }
        });
    }
}

pub(super) fn record_struct_field_method_value(
    callables: &CallableIndex,
    base_ty: Option<TypeId>,
    member: Symbol,
    types: &TypeTable,
    resolver: &Resolver,
) -> Option<(DependencyTarget, bool)> {
    let payload = peel_receiver_type(base_ty?, types).ok()?;
    let Type::Struct(struct_def) = types.types().get(payload.0 as usize)? else {
        return None;
    };
    callables.lookup_struct_method(*struct_def, member, resolver)
}
