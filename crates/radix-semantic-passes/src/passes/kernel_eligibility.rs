//! Read-only eligibility inference for scalar-f32 and fixed-shape tensor-f32 helpers.

pub use radix_semantic_core::passes::kernel_eligibility_report::{
    DependencyClosureWork, EligibilityDiagnostic, EligibilityReason, EligibilityStatus,
    FunctionEligibility, KernelEligibilityReport, MAX_SOURCE_HELPER_FRAMES, ScalarScan,
    callable_ids, close_dependency_candidates, fixed_tensor, fixed_tensor_signature,
    positive_shape, pure_static_helpers, pure_static_scalar_f32_helpers, scalar,
    scalar_f32_helpers, scalar_parameter, tensor_body_shape, tensor_parameter, tensor_type, vacuum,
};

use super::kernel_legality::{Env, KernelFact, Sink, collect_facts};
use super::kernel_legality_body::check_policy_callback;
use crate::{Resolver, TensorEdgePolicyTable, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirItemKind, HirModule, HirParamMode};
use radix_lexer::Interner;

#[must_use]
pub fn infer(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    tensor_edge_policies: &TensorEdgePolicyTable,
) -> KernelEligibilityReport {
    let mut facts = collect_facts(hir, interner);
    let mut callables = Vec::new();
    let mut methods = FxHashSet::default();
    let mut report = KernelEligibilityReport::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) => {
                callables.push((item.def_id, function.as_ref(), item.span));
            }
            HirItemKind::Struct(strukt) => {
                methods.extend(strukt.methods.iter().map(|method| method.def_id));
                callables.extend(
                    strukt
                        .methods
                        .iter()
                        .map(|method| (method.def_id, &method.func, method.span)),
                );
            }
            HirItemKind::Interface(interface) => {
                for method in &interface.methods {
                    report.functions.insert(
                        method.def_id,
                        FunctionEligibility {
                            status: EligibilityStatus::Unproven,
                            reasons: vec![EligibilityReason::MissingBody],
                            dependencies: Vec::new(),
                        },
                    );
                }
            }
            _ => {}
        }
    }
    let known: FxHashSet<_> = callables.iter().map(|(id, _, _)| *id).collect();
    for id in &known {
        facts.kernels.insert(*id, KernelFact { public: false });
    }
    let env = Env {
        facts: &facts,
        resolver,
        types,
        interner,
        tensor_edge_policies,
        target: radix_target::Target::HirFaber,
    };
    let mut edges = FxHashMap::default();
    for (id, function, span) in callables {
        let mut sink = Sink::default();
        let shared_calls = check_policy_callback(&env, &mut sink, function, span);
        let tensor_mode = function
            .params
            .iter()
            .any(|param| tensor_type(types, param.ty));
        let mut scan = ScalarScan::for_function(types, &known, function, shared_calls);
        if methods.contains(&id) {
            scan.reasons
                .push(EligibilityReason::OutsideSupportedSubset(span));
        }
        if function.body.is_none() {
            scan.reasons.push(EligibilityReason::MissingBody);
        }
        if !function.type_params.is_empty() {
            scan.reasons.push(EligibilityReason::Generic);
        }
        if !function
            .ret_ty
            .is_some_and(|ty| scalar(types, ty) || (tensor_mode && vacuum(types, ty)))
            || function.err_ty.is_some()
            || function.cli_args.is_some()
        {
            scan.reasons
                .push(EligibilityReason::OutsideSupportedSubset(span));
        }
        for param in &function.params {
            let allowed = if tensor_mode {
                scalar_parameter(types, param.ty, param.mode)
                    || tensor_parameter(types, param.ty, param.mode)
            } else {
                scalar(types, param.ty) && matches!(param.mode, HirParamMode::Owned)
            };
            if !allowed || param.optional || param.default.is_some() {
                scan.reasons
                    .push(EligibilityReason::OutsideSupportedSubset(param.span));
            }
            if let Some(default) = &param.default {
                scan.visit_expr(default);
            }
        }
        if let Some(body) = &function.body {
            if tensor_mode && !tensor_body_shape(body) {
                scan.reasons
                    .push(EligibilityReason::OutsideSupportedSubset(span));
            }
            scan.visit_block(body);
        }
        let mut graph = CallGraphScan {
            calls: Vec::new(),
            env: &env,
        };
        graph.visit_function(function);
        scan.calls.extend(graph.calls);
        for callee in &scan.calls {
            if !known.contains(callee) {
                scan.reasons
                    .push(EligibilityReason::UnresolvedDependency(*callee));
            }
        }
        scan.calls.sort_unstable_by_key(|id| id.0);
        scan.calls.dedup();
        let status = if sink.errors.is_empty() {
            if scan.reasons.is_empty() {
                EligibilityStatus::Proven
            } else if scan
                .reasons
                .iter()
                .all(|reason| matches!(reason, EligibilityReason::Generic))
            {
                EligibilityStatus::Conditional
            } else {
                EligibilityStatus::Unproven
            }
        } else {
            EligibilityStatus::Rejected
        };
        scan.reasons.extend(
            sink.errors
                .into_iter()
                .map(|error| EligibilityReason::Legality(error.into())),
        );
        edges.insert(id, scan.calls.clone());
        report.functions.insert(
            id,
            FunctionEligibility {
                status,
                reasons: scan.reasons,
                dependencies: scan.calls,
            },
        );
    }
    let components = radix_types::type_graph::strongly_connected_components(&known, &edges);
    let mut sizes = FxHashMap::<usize, usize>::default();
    for component in components.values() {
        *sizes.entry(*component).or_default() += 1;
    }
    for (id, component) in &components {
        let recursive =
            sizes[component] > 1 || edges.get(id).is_some_and(|callees| callees.contains(id));
        if recursive && let Some(row) = report.functions.get_mut(id) {
            if matches!(
                row.status,
                EligibilityStatus::Proven | EligibilityStatus::Conditional
            ) {
                row.status = EligibilityStatus::Unproven;
            }
            row.reasons.push(EligibilityReason::Recursion);
        }
    }
    let mut reverse = FxHashMap::<DefId, Vec<DefId>>::default();
    for (caller, callees) in &edges {
        for callee in callees {
            reverse.entry(*callee).or_default().push(*caller);
        }
    }
    let mut failures: Vec<_> = reverse
        .keys()
        .copied()
        .filter(|id| {
            !report
                .functions
                .get(id)
                .is_some_and(FunctionEligibility::is_eligible)
        })
        .collect();
    failures.sort_unstable_by_key(|id| id.0);
    let mut queue: std::collections::VecDeque<_> = failures.into();
    while let Some(callee) = queue.pop_front() {
        let Some(callers) = reverse.get(&callee) else {
            continue;
        };
        for caller in callers {
            if let Some(row) = report.functions.get_mut(caller)
                && matches!(
                    row.status,
                    EligibilityStatus::Proven | EligibilityStatus::Conditional
                )
            {
                row.status = EligibilityStatus::Unproven;
                row.reasons.push(EligibilityReason::Dependency(callee));
                queue.push_back(*caller);
            }
        }
    }
    report
}

struct CallGraphScan<'a, 'b> {
    calls: Vec<DefId>,
    env: &'a Env<'b>,
}

impl HirVisitor for CallGraphScan<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(crate::ResolvedTensorEdgePolicy::Custom {
            remap, transform, ..
        }) = self.env.tensor_edge_policies.calls.get(&expr.id)
        {
            self.calls.push(*remap);
            self.calls.extend(transform.iter().copied());
        }
        if let HirExpressionKind::Call(callee, ..) = &expr.kind
            && let HirExpressionKind::Path(id) = &callee.kind
        {
            self.calls.push(*id);
        }
        if let HirExpressionKind::MethodCall(receiver, method, ..) = &expr.kind
            && let Some(target) = receiver
                .ty
                .and_then(|ty| super::kernel_legality::struct_def_from_type(ty, self.env.types))
                .and_then(|id| self.env.facts.method_index.get(&(id, *method)).copied())
        {
            self.calls.push(target);
        }
        walk_expr(self, expr);
    }
}
