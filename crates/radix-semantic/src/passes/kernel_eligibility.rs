//! Read-only device proof for bounded scalar and fixed-shape tensor f32 helpers.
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
    DefId, HirArgMarker, HirArrayElement, HirBinOp, HirExpression, HirExpressionKind, HirFunction,
    HirItemKind, HirIteraMode, HirLiteral, HirLocal, HirModule, HirParamMode, HirStatement,
    HirStatementKind, HirUnOp, NucleumRole,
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
    OutsideSupportedSubset(Span),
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
            Self::OutsideSupportedSubset(_) => "outside_supported_subset",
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
/// A proof covers synchronous f32 arithmetic and bounded fixed-shape tensor bodies.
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
        if !function
            .ret_ty
            .is_some_and(|ty| scalar(types, ty) || (tensor_mode && vacuum(types, ty)))
            || function.err_ty.is_some()
            || function.cli_args.is_some()
        {
            scan.unsupported(span);
        }
        for param in &function.params {
            let allowed = if tensor_mode {
                scalar_parameter(types, param.ty, param.mode)
                    || tensor_parameter(types, param.ty, param.mode)
            } else {
                scalar(types, param.ty) && matches!(param.mode, HirParamMode::Owned)
            };
            if !allowed || param.optional || param.default.is_some() {
                scan.unsupported(param.span);
            }
            if let Some(default) = &param.default {
                scan.visit_expr(default);
            }
        }
        if let Some(body) = &function.body {
            if tensor_mode && !tensor_body_shape(body) {
                scan.unsupported(span);
            }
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

/// Exact local scalar-f32 proof domain for the portable `ScalarF32V1`
/// contract. A general positive eligibility row can also prove tensor code;
/// this narrower projection reuses the body scan and closes its dependencies.
#[must_use]
pub fn scalar_f32_helpers(
    hir: &HirModule,
    types: &TypeTable,
    report: &KernelEligibilityReport,
) -> FxHashSet<DefId> {
    let functions: FxHashMap<_, _> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some((item.def_id, function.as_ref())),
            _ => None,
        })
        .collect();
    let known = functions.keys().copied().collect();
    let mut selected: FxHashSet<_> = functions
        .iter()
        .filter_map(|(id, function)| {
            let signature = function.nucleum_role().is_none()
                && !function.is_vertex
                && !function.is_fragment
                && !function.is_async
                && !function.is_generator
                && !function.posture.is_async()
                && !function.posture.is_stream()
                && function.type_params.is_empty()
                && function.cli_args.is_none()
                && function.err_ty.is_none()
                && function.ret_ty.is_some_and(|ty| scalar(types, ty))
                && function.params.iter().all(|param| {
                    !param.optional
                        && param.default.is_none()
                        && scalar_parameter(types, param.ty, param.mode)
                });
            if !signature
                || !report
                    .get(*id)
                    .is_some_and(FunctionEligibility::is_eligible)
            {
                return None;
            }
            let body = function.body.as_ref()?;
            let mut scan = ScalarScan::for_function(types, &known, function, Vec::new());
            scan.visit_block(body);
            scan.reasons.is_empty().then_some(*id)
        })
        .collect();
    close_dependency_candidates(&mut selected, &known, |id| {
        report
            .get(id)
            .map(|row| row.dependencies.clone())
            .unwrap_or_default()
    });
    selected
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct DependencyClosureWork {
    pub(super) candidate_checks: usize,
    pub(super) dependency_checks: usize,
    pub(super) propagation_checks: usize,
}

/// Remove candidates with an edge outside the initial candidate set and propagate
/// rejection only over reverse edges. Each candidate and dependency edge is visited
/// a bounded number of times, independent of dependency-chain depth.
pub(super) fn close_dependency_candidates(
    candidates: &mut FxHashSet<DefId>,
    known: &FxHashSet<DefId>,
    mut dependencies: impl FnMut(DefId) -> Vec<DefId>,
) -> DependencyClosureWork {
    let initial = candidates.clone();
    let mut reverse = FxHashMap::<DefId, Vec<DefId>>::default();
    let mut rejected = FxHashSet::default();
    let mut queue = std::collections::VecDeque::new();
    let mut work = DependencyClosureWork::default();
    for caller in &initial {
        work.candidate_checks += 1;
        for callee in dependencies(*caller) {
            work.dependency_checks += 1;
            if !known.contains(&callee) || !initial.contains(&callee) {
                if rejected.insert(*caller) {
                    queue.push_back(*caller);
                }
            } else {
                reverse.entry(callee).or_default().push(*caller);
            }
        }
    }
    while let Some(callee) = queue.pop_front() {
        if let Some(callers) = reverse.get(&callee) {
            for caller in callers {
                work.propagation_checks += 1;
                if rejected.insert(*caller) {
                    queue.push_back(*caller);
                }
            }
        }
    }
    candidates.retain(|id| !rejected.contains(id));
    work
}

fn callable_ids(hir: &HirModule) -> Vec<DefId> {
    let mut ids = Vec::new();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(_) => ids.push(item.def_id),
            HirItemKind::Struct(strukt) => {
                ids.extend(strukt.methods.iter().map(|method| method.def_id));
            }
            HirItemKind::Interface(interface) => {
                ids.extend(interface.methods.iter().map(|method| method.def_id));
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

fn tensor_type(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => tensor_type(types, *inner),
        Type::Tensor(_, _) => true,
        _ => false,
    }
}

fn vacuum(types: &TypeTable, ty: TypeId) -> bool {
    matches!(types.get(ty), Type::Primitive(Primitive::Vacuum))
}

fn fixed_tensor(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Alias(_, inner)
        | Type::Ref(
            crate::SemanticMutability::Immutable | crate::SemanticMutability::Mutable,
            inner,
        ) => fixed_tensor(types, *inner),
        Type::Tensor(element, shape) if scalar(types, *element) => {
            positive_shape(types, *shape).is_some()
        }
        _ => false,
    }
}

fn positive_shape(types: &TypeTable, shape: crate::IndexId) -> Option<u32> {
    match types.get_index(shape) {
        crate::IndexExpr::Literal(value) => u32::try_from(*value).ok().filter(|value| *value > 0),
        crate::IndexExpr::Tuple(axes) if !axes.is_empty() => {
            axes.iter().try_fold(1_u32, |size, axis| {
                size.checked_mul(positive_shape(types, *axis)?)
            })
        }
        _ => None,
    }
}

fn scalar_parameter(types: &TypeTable, ty: TypeId, mode: HirParamMode) -> bool {
    scalar(types, ty) && matches!(mode, HirParamMode::Owned)
}

fn tensor_parameter(types: &TypeTable, ty: TypeId, mode: HirParamMode) -> bool {
    fixed_tensor(types, ty)
        && matches!(
            mode,
            HirParamMode::Owned | HirParamMode::De | HirParamMode::In
        )
}

/// The bounded tensor ABI alone is not a body or dependency proof.
#[must_use]
pub fn fixed_tensor_signature(function: &HirFunction, types: &TypeTable) -> bool {
    function.type_params.is_empty()
        && function.err_ty.is_none()
        && function
            .params
            .iter()
            .any(|param| tensor_type(types, param.ty))
        && function.params.iter().all(|param| {
            !param.optional
                && param.default.is_none()
                && (scalar_parameter(types, param.ty, param.mode)
                    || tensor_parameter(types, param.ty, param.mode))
        })
        && function
            .ret_ty
            .is_some_and(|ty| scalar(types, ty) || vacuum(types, ty))
}

// Lane lowering has one launch region and no whole-grid postlude. Refuse
// unsupported representation before optional candidate registration.
fn tensor_body_shape(body: &radix_hir::HirBlock) -> bool {
    let mut lane_seen = false;
    for statement in &body.statements {
        let lane = matches!(&statement.kind, HirStatementKind::Expr(expr) if matches!(expr.kind, HirExpressionKind::Itera { filum: Some(_), .. }));
        if lane {
            if lane_seen {
                return false;
            }
            lane_seen = true;
        } else if lane_seen
            && !matches!(
                statement.kind,
                HirStatementKind::Redde(None) | HirStatementKind::Tacet
            )
        {
            return false;
        }
    }
    !lane_seen || body.expr.is_none()
}

struct ScalarScan<'a> {
    tensor_mode: bool,
    tensor_params: FxHashSet<DefId>,
    indexes: FxHashSet<DefId>,
    lane_depth: usize,
    types: &'a TypeTable,
    known: &'a FxHashSet<DefId>,
    locals: FxHashSet<DefId>,
    reasons: Vec<EligibilityReason>,
    calls: Vec<DefId>,
}
impl<'a> ScalarScan<'a> {
    fn for_function(
        types: &'a TypeTable,
        known: &'a FxHashSet<DefId>,
        function: &HirFunction,
        calls: Vec<DefId>,
    ) -> Self {
        Self {
            tensor_mode: function
                .params
                .iter()
                .any(|param| tensor_type(types, param.ty)),
            tensor_params: function
                .params
                .iter()
                .filter(|param| tensor_type(types, param.ty))
                .map(|param| param.def_id)
                .collect(),
            indexes: FxHashSet::default(),
            lane_depth: 0,
            types,
            known,
            locals: function.params.iter().map(|param| param.def_id).collect(),
            reasons: Vec::new(),
            calls,
        }
    }
}

impl ScalarScan<'_> {
    fn visit_tensor_expr(&mut self, expr: &HirExpression) {
        let value_type = expr.ty.is_some_and(|ty| {
            scalar(self.types, ty) || fixed_tensor(self.types, ty) || vacuum(self.types, ty)
        });
        if !value_type {
            self.unsupported(expr.span);
        }
        match &expr.kind {
            HirExpressionKind::Path(id) if self.locals.contains(id) => {}
            HirExpressionKind::Literal(_) if expr.ty.is_some_and(|ty| scalar(self.types, ty)) => {}
            HirExpressionKind::Binary(
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div,
                lhs,
                rhs,
            ) => {
                if !expr.ty.is_some_and(|ty| scalar(self.types, ty)) {
                    self.unsupported(expr.span);
                }
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            HirExpressionKind::Unary(HirUnOp::Neg, value) => self.visit_expr(value),
            HirExpressionKind::Index(receiver, index) => {
                if !receiver.ty.is_some_and(|ty| fixed_tensor(self.types, ty)) {
                    self.unsupported(receiver.span);
                }
                self.visit_expr(receiver);
                self.visit_tensor_index(index);
            }
            HirExpressionKind::Assign(target, value) => {
                if !matches!(target.kind, HirExpressionKind::Index(..)) {
                    self.unsupported(target.span);
                }
                if matches!(target.kind, HirExpressionKind::Path(id) if self.tensor_params.contains(&id))
                {
                    self.unsupported(target.span);
                }
                self.visit_expr(target);
                self.visit_expr(value);
            }
            HirExpressionKind::Itera {
                mode: HirIteraMode::Ex,
                coordinates,
                filum: Some(_),
                binding,
                iter,
                body,
                mutable: false,
                ..
            } => {
                if self.lane_depth != 0 || !iter.ty.is_some_and(|ty| fixed_tensor(self.types, ty)) {
                    self.unsupported(expr.span);
                }
                self.visit_expr(iter);
                let before = self.indexes.clone();
                self.indexes.extend(coordinates.iter().map(|(id, _)| *id));
                self.locals.insert(*binding);
                self.lane_depth += 1;
                self.visit_block(body);
                self.lane_depth -= 1;
                self.indexes = before;
            }
            HirExpressionKind::Block(body) => self.visit_block(body),
            HirExpressionKind::Call(callee, bindings, args, conversion) => {
                match callee.kind {
                    HirExpressionKind::Path(id) if self.known.contains(&id) => self.calls.push(id),
                    _ => self.reasons.push(EligibilityReason::UnknownCall(expr.span)),
                }
                if !bindings.is_empty() || conversion.is_some() {
                    self.unsupported(expr.span);
                }
                for arg in args {
                    let marker_ok = arg.marker.is_none()
                        || (arg.expr.ty.is_some_and(|ty| fixed_tensor(self.types, ty))
                            && matches!(arg.marker, Some(HirArgMarker::Ref | HirArgMarker::Mut)));
                    if arg.spread || !marker_ok {
                        self.unsupported(arg.span);
                    }
                    self.visit_expr(&arg.expr);
                }
            }
            _ => self.unsupported(expr.span),
        }
    }

    fn visit_tensor_index(&mut self, index: &HirExpression) {
        match &index.kind {
            HirExpressionKind::Path(id) if self.indexes.contains(id) => {}
            HirExpressionKind::Literal(HirLiteral::Int(_)) => {}
            HirExpressionKind::Array(elements) => {
                for element in elements {
                    if let HirArrayElement::Expr(value) = element {
                        self.visit_tensor_index(value);
                    } else {
                        self.unsupported(index.span);
                    }
                }
            }
            _ => self.unsupported(index.span),
        }
    }

    fn unsupported(&mut self, span: Span) {
        self.reasons
            .push(EligibilityReason::OutsideSupportedSubset(span));
    }
}
impl HirVisitor for ScalarScan<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if self.tensor_mode && matches!(stmt.kind, HirStatementKind::Redde(None)) {
            return;
        }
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
        if self.tensor_mode {
            self.visit_tensor_expr(expr);
            return;
        }
        if !expr.ty.is_some_and(|ty| scalar(self.types, ty)) {
            self.unsupported(expr.span);
        }
        match &expr.kind {
            HirExpressionKind::Literal(_) | HirExpressionKind::Path(_)
                if !matches!(
                    &expr.kind,
                    HirExpressionKind::Path(id) if !self.locals.contains(id)
                ) => {}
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
