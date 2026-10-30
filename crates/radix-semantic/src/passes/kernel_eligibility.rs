//! Read-only device proof for the bounded scalar-f32 helper spike.
//!
//! Authored roles and ordinary typed cells remain untouched. Unsupported
//! constructs carry missing-proof reasons rather than inheriting kernel posture.
use super::kernel_legality::{Env, KernelFact, Sink, collect_facts};
use super::kernel_legality_body::check_policy_callback;
use crate::{
    NumericWidth, Primitive, Resolver, SemanticError, TensorEdgePolicyTable, Type, TypeId,
    TypeTable,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirBinOp, HirExpression, HirExpressionKind, HirItemKind, HirLocal, HirModule,
    HirParamMode, HirStatement, HirStatementKind, HirUnOp, NucleumRole,
};
use radix_lexer::{Interner, Span};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EligibilityStatus {
    Proven,
    /// Generic parameters are the only remaining local uncertainty.
    Conditional,
    Rejected,
    Unproven,
}

impl EligibilityStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Proven => "proven",
            Self::Conditional => "conditional",
            Self::Rejected => "rejected",
            Self::Unproven => "unproven",
        }
    }
}

/// Portable diagnostic identity. No rendered prose or static argument names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EligibilityDiagnostic {
    pub code: String,
    pub issue: Option<String>,
    pub span: Span,
    pub args: Vec<(String, String)>,
}
impl From<SemanticError> for EligibilityDiagnostic {
    fn from(error: SemanticError) -> Self {
        Self {
            code: crate::semantic_spec(error.kind).code.to_owned(),
            issue: error.issue().map(str::to_owned),
            span: error.span,
            args: error
                .args
                .into_iter()
                .map(|arg| (arg.name.to_owned(), arg.value))
                .collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EligibilityReason {
    Legality(EligibilityDiagnostic),
    MissingBody,
    /// Definition synthesized after the original typed-HIR proof.
    MissingAnalysis,
    /// A direct edge whose target has no local proof.
    UnresolvedDependency(DefId),
    Generic,
    OutsideScalarSubset(Span),
    UnknownCall(Span),
    Recursion,
    Dependency(DefId),
}

impl EligibilityReason {
    /// Stable reason identity for structured report consumers.
    #[must_use]
    pub const fn issue(&self) -> &'static str {
        match self {
            Self::Legality(_) => "legality",
            Self::MissingBody => "missing_body",
            Self::MissingAnalysis => "missing_analysis",
            Self::UnresolvedDependency(_) => "unresolved_dependency",
            Self::Generic => "generic",
            Self::OutsideScalarSubset(_) => "outside_scalar_subset",
            Self::UnknownCall(_) => "unknown_call",
            Self::Recursion => "recursion",
            Self::Dependency(_) => "dependency",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionEligibility {
    pub status: EligibilityStatus,
    pub reasons: Vec<EligibilityReason>,
    pub dependencies: Vec<DefId>,
}
impl FunctionEligibility {
    #[must_use]
    pub fn is_eligible(&self) -> bool {
        self.status == EligibilityStatus::Proven
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KernelEligibilityReport {
    pub functions: FxHashMap<DefId, FunctionEligibility>,
}
impl KernelEligibilityReport {
    #[must_use]
    pub fn get(&self, function: DefId) -> Option<&FunctionEligibility> {
        self.functions.get(&function)
    }

    /// Preserve proof identity across later AIR rewrites. New definitions have
    /// no original-body proof and must never inherit a positive fact.
    pub fn cover_synthesized(&mut self, hir: &HirModule) {
        for id in callable_ids(hir) {
            self.functions
                .entry(id)
                .or_insert_with(|| FunctionEligibility {
                    status: EligibilityStatus::Unproven,
                    reasons: vec![EligibilityReason::MissingAnalysis],
                    dependencies: Vec::new(),
                });
        }
    }

    #[must_use]
    pub fn missing_function(&self, hir: &HirModule) -> Option<DefId> {
        callable_ids(hir)
            .into_iter()
            .find(|id| !self.functions.contains_key(id))
    }

    #[must_use]
    pub fn eligible_helpers(&self) -> FxHashSet<DefId> {
        self.functions
            .iter()
            .filter_map(|(id, row)| row.is_eligible().then_some(*id))
            .collect()
    }
}

/// Infer a row for every local named definition, including bodyless methods.
/// A proof covers only concrete synchronous f32 arithmetic and direct local calls.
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
                callables.push((item.def_id, function.as_ref(), item.span))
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
    // Temporary callable facts admit all local candidates to the shared body
    // checks. The independent graph below establishes their transitive proof.
    let known: FxHashSet<_> = callables.iter().map(|(id, _, _)| *id).collect();
    for id in &known {
        facts.kernels.insert(
            *id,
            KernelFact {
                role: NucleumRole::Entry,
                public: false,
            },
        );
    }
    let env = Env {
        facts: &facts,
        resolver,
        types,
        interner,
        tensor_edge_policies,
    };
    let mut edges = FxHashMap::default();
    for (id, function, span) in callables {
        let mut sink = Sink::default();
        let shared_calls = check_policy_callback(&env, &mut sink, function, span);
        let mut scan = ScalarScan {
            types,
            known: &known,
            locals: function.params.iter().map(|param| param.def_id).collect(),
            reasons: Vec::new(),
            calls: shared_calls,
        };
        // The spike has no receiver ABI proof, even when a method never reads it.
        if methods.contains(&id) {
            scan.unsupported(span);
        }
        if function.body.is_none() {
            scan.reasons.push(EligibilityReason::MissingBody);
        }
        if !function.type_params.is_empty() {
            scan.reasons.push(EligibilityReason::Generic);
        }
        if !function.ret_ty.is_some_and(|ty| scalar(types, ty))
            || function.err_ty.is_some()
            || function.cli_args.is_some()
        {
            scan.unsupported(span);
        }
        for param in &function.params {
            if !scalar(types, param.ty)
                || param.optional
                || param.default.is_some()
                || !matches!(param.mode, HirParamMode::Owned)
            {
                scan.unsupported(param.span);
            }
            if let Some(default) = &param.default {
                scan.visit_expr(default);
            }
        }
        if let Some(body) = &function.body {
            scan.visit_block(body);
        }
        // A separate unconditional traversal includes callee expressions and
        // every handler, trap, and default even when scalar checking declines.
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
    // Reverse edges visit only callers affected by a failed proof.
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

fn callable_ids(hir: &HirModule) -> Vec<DefId> {
    let mut ids = Vec::new();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(_) => ids.push(item.def_id),
            HirItemKind::Struct(strukt) => {
                ids.extend(strukt.methods.iter().map(|method| method.def_id))
            }
            HirItemKind::Interface(interface) => {
                ids.extend(interface.methods.iter().map(|method| method.def_id))
            }
            _ => {}
        }
    }
    ids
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
                .and_then(|ty| super::fragment_definition::struct_def_from_type(ty, self.env.types))
                .and_then(|id| self.env.facts.method_index.get(&(id, *method)).copied())
        {
            self.calls.push(target);
        }
        walk_expr(self, expr);
    }
}

fn scalar(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32)
    )
}

struct ScalarScan<'a> {
    types: &'a TypeTable,
    known: &'a FxHashSet<DefId>,
    locals: FxHashSet<DefId>,
    reasons: Vec<EligibilityReason>,
    calls: Vec<DefId>,
}
impl ScalarScan<'_> {
    fn unsupported(&mut self, span: Span) {
        self.reasons
            .push(EligibilityReason::OutsideScalarSubset(span));
    }
}
impl HirVisitor for ScalarScan<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if !matches!(
            stmt.kind,
            HirStatementKind::Local(_)
                | HirStatementKind::Expr(_)
                | HirStatementKind::Redde(Some(_))
        ) {
            self.unsupported(stmt.span);
        }
        walk_stmt(self, stmt);
    }
    fn visit_local(&mut self, local: &HirLocal) {
        if !local.ty.is_some_and(|ty| scalar(self.types, ty)) || local.is_await {
            self.unsupported(Span::default());
        }
        walk_local(self, local);
        self.locals.insert(local.def_id);
    }
    fn visit_expr(&mut self, expr: &HirExpression) {
        if !expr.ty.is_some_and(|ty| scalar(self.types, ty)) {
            self.unsupported(expr.span);
        }
        match &expr.kind {
            HirExpressionKind::Path(id) if self.locals.contains(id) => {}
            HirExpressionKind::Literal(_) => {}
            HirExpressionKind::Binary(
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div,
                _,
                _,
            )
            | HirExpressionKind::Unary(HirUnOp::Neg, _)
            | HirExpressionKind::Block(_) => {}
            HirExpressionKind::Call(callee, bindings, args, conversion) => {
                match &callee.kind {
                    HirExpressionKind::Path(id) if self.known.contains(id) => self.calls.push(*id),
                    _ => self.reasons.push(EligibilityReason::UnknownCall(expr.span)),
                }
                if !bindings.is_empty() || conversion.is_some() {
                    self.unsupported(expr.span);
                }
                // A callee path has function type, not a runtime scalar value.
                for arg in args {
                    if arg.spread || arg.marker.is_some() {
                        self.unsupported(arg.span);
                    }
                    self.visit_expr(&arg.expr);
                }
                return;
            }
            _ => self.unsupported(expr.span),
        }
        walk_expr(self, expr);
    }
}
