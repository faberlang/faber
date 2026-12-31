//! Kernel helper eligibility report carriers, dependency closure, and scalar/pure-static projections.

use crate::{NumericWidth, Primitive, Resolver, SemanticError, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirArgMarker, HirArrayElement, HirBinOp, HirExpression, HirExpressionKind, HirForMode,
    HirFunction, HirItemKind, HirLiteral, HirLocal, HirModule, HirParamMode, HirStatement,
    HirStatementKind, HirUnOp,
};
use radix_lexer::Span;

pub use super::kernel_eligibility_device::MAX_SOURCE_HELPER_FRAMES;
pub use super::kernel_eligibility_pure_static::pure_static_helpers;

/// Outcome of the bounded helper proof, distinct from authored device role or target support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EligibilityStatus {
    Proven,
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

/// Owned structured legality diagnostic retained in an eligibility row, without localized prose.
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
            code: error.diagnostic_id.map_or_else(
                || crate::semantic_spec(error.kind).code.to_owned(),
                |id| id.code().to_owned(),
            ),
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

/// Evidence explaining why a row is not a complete proof; multiple reasons may describe one site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EligibilityReason {
    Legality(EligibilityDiagnostic),
    MissingBody,
    MissingAnalysis,
    UnresolvedDependency(DefId),
    Generic,
    OutsideSupportedSubset(Span),
    UnknownCall(Span),
    Recursion,
    Dependency(DefId),
}

impl EligibilityReason {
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

/// One named callable's local proof and dependency inventory.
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

/// Module-local proof side table for named callables, independent of helper-admission settings.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KernelEligibilityReport {
    pub functions: FxHashMap<DefId, FunctionEligibility>,
}

impl KernelEligibilityReport {
    #[must_use]
    pub fn get(&self, function: DefId) -> Option<&FunctionEligibility> {
        self.functions.get(&function)
    }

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

    #[must_use]
    pub fn device_helpers(
        &self,
        hir: &HirModule,
        types: &TypeTable,
        resolver: &Resolver,
    ) -> FxHashSet<DefId> {
        let mut helpers = self.eligible_helpers();
        helpers.extend(self.inline_helper_depths(hir, types, resolver).into_keys());
        helpers
    }

    #[must_use]
    pub fn inline_helper_depths(
        &self,
        hir: &HirModule,
        types: &TypeTable,
        resolver: &Resolver,
    ) -> FxHashMap<DefId, usize> {
        super::kernel_eligibility_device::inline_depths(hir, types, resolver, self)
    }
}

pub fn callable_ids(hir: &HirModule) -> Vec<DefId> {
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
            let signature = !function.is_kernel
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

#[must_use]
pub fn pure_static_scalar_f32_helpers(
    hir: &HirModule,
    types: &TypeTable,
    report: &KernelEligibilityReport,
) -> FxHashSet<DefId> {
    let mut selected = scalar_f32_helpers(hir, types, report);
    let known: FxHashSet<_> = hir
        .items
        .iter()
        .filter_map(|item| {
            if let HirItemKind::Function(function) = &item.kind {
                if !function.is_pure || !function.is_static {
                    selected.remove(&item.def_id);
                }
                Some(item.def_id)
            } else {
                None
            }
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
#[allow(clippy::struct_field_names)]
pub struct DependencyClosureWork {
    pub candidate_checks: usize,
    pub dependency_checks: usize,
    pub propagation_checks: usize,
}

pub fn close_dependency_candidates(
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

pub fn scalar(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Alias(_, inner) => scalar(types, *inner),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => true,
        _ => false,
    }
}

pub fn tensor_type(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => tensor_type(types, *inner),
        Type::Tensor(_, _) => true,
        _ => false,
    }
}

pub fn vacuum(types: &TypeTable, ty: TypeId) -> bool {
    matches!(types.get(ty), Type::Primitive(Primitive::Void))
}

pub fn fixed_tensor(types: &TypeTable, ty: TypeId) -> bool {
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

pub fn positive_shape(types: &TypeTable, shape: crate::IndexId) -> Option<u32> {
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

pub fn scalar_parameter(types: &TypeTable, ty: TypeId, mode: HirParamMode) -> bool {
    scalar(types, ty) && matches!(mode, HirParamMode::Owned)
}

pub fn tensor_parameter(types: &TypeTable, ty: TypeId, mode: HirParamMode) -> bool {
    fixed_tensor(types, ty)
        && matches!(
            mode,
            HirParamMode::Owned | HirParamMode::Ref | HirParamMode::Mut
        )
}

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

pub fn tensor_body_shape(body: &radix_hir::HirBlock) -> bool {
    let mut lane_seen = false;
    for statement in &body.statements {
        let lane = matches!(&statement.kind, HirStatementKind::Expr(expr) if matches!(expr.kind, HirExpressionKind::For { filum: Some(_), .. }));
        if lane {
            if lane_seen {
                return false;
            }
            lane_seen = true;
        } else if lane_seen
            && !matches!(
                statement.kind,
                HirStatementKind::Return(None) | HirStatementKind::Pass
            )
        {
            return false;
        }
    }
    !lane_seen || body.expr.is_none()
}

pub struct ScalarScan<'a> {
    pub tensor_mode: bool,
    pub tensor_params: FxHashSet<DefId>,
    pub indexes: FxHashSet<DefId>,
    pub lane_depth: usize,
    pub types: &'a TypeTable,
    pub known: &'a FxHashSet<DefId>,
    pub locals: FxHashSet<DefId>,
    pub reasons: Vec<EligibilityReason>,
    pub calls: Vec<DefId>,
}

impl<'a> ScalarScan<'a> {
    pub fn for_function(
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

    fn visit_tensor_expr(&mut self, expr: &HirExpression) {
        let value_type = expr.ty.is_some_and(|ty| {
            scalar(self.types, ty) || fixed_tensor(self.types, ty) || vacuum(self.types, ty)
        });
        if !value_type {
            self.not_yet(expr.span);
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
                    self.not_yet(expr.span);
                }
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            HirExpressionKind::Unary(HirUnOp::Neg, value) => self.visit_expr(value),
            HirExpressionKind::Index(receiver, index) => {
                if !receiver.ty.is_some_and(|ty| fixed_tensor(self.types, ty)) {
                    self.not_yet(receiver.span);
                }
                self.visit_expr(receiver);
                self.visit_tensor_index(index);
            }
            HirExpressionKind::Assign(target, value) => {
                if !matches!(target.kind, HirExpressionKind::Index(..)) {
                    self.not_yet(target.span);
                }
                if matches!(target.kind, HirExpressionKind::Path(id) if self.tensor_params.contains(&id))
                {
                    self.not_yet(target.span);
                }
                self.visit_expr(target);
                self.visit_expr(value);
            }
            HirExpressionKind::For {
                mode: HirForMode::From,
                coordinates,
                filum: Some(_),
                binding,
                iter,
                body,
                mutable: false,
                ..
            } => {
                if self.lane_depth != 0 || !iter.ty.is_some_and(|ty| fixed_tensor(self.types, ty)) {
                    self.not_yet(expr.span);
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
                    self.not_yet(expr.span);
                }
                for arg in args {
                    let marker_ok = arg.marker.is_none()
                        || (arg.expr.ty.is_some_and(|ty| fixed_tensor(self.types, ty))
                            && matches!(arg.marker, Some(HirArgMarker::Ref | HirArgMarker::Mut)));
                    if arg.spread || !marker_ok {
                        self.not_yet(arg.span);
                    }
                    self.visit_expr(&arg.expr);
                }
            }
            _ => self.not_yet(expr.span),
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
                        self.not_yet(index.span);
                    }
                }
            }
            _ => self.not_yet(index.span),
        }
    }

    fn not_yet(&mut self, span: Span) {
        self.reasons
            .push(EligibilityReason::OutsideSupportedSubset(span));
    }
}

impl HirVisitor for ScalarScan<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if self.tensor_mode && matches!(stmt.kind, HirStatementKind::Return(None)) {
            return;
        }
        if !matches!(
            stmt.kind,
            HirStatementKind::Local(_)
                | HirStatementKind::Expr(_)
                | HirStatementKind::Return(Some(_))
        ) {
            self.not_yet(stmt.span);
        }
        walk_stmt(self, stmt);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        if !local.ty.is_some_and(|ty| scalar(self.types, ty)) || local.is_await {
            self.not_yet(Span::default());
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
            self.not_yet(expr.span);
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
                match callee.kind {
                    HirExpressionKind::Path(id) if self.known.contains(&id) => self.calls.push(id),
                    _ => self.reasons.push(EligibilityReason::UnknownCall(expr.span)),
                }
                if !bindings.is_empty() || conversion.is_some() {
                    self.not_yet(expr.span);
                }
                for arg in args {
                    if arg.spread || arg.marker.is_some() {
                        self.not_yet(arg.span);
                    }
                    self.visit_expr(&arg.expr);
                }
                return;
            }
            _ => self.not_yet(expr.span),
        }
        walk_expr(self, expr);
    }
}
