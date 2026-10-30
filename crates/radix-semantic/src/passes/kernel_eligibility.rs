//! Read-only device proof for the bounded scalar-f32 helper spike.
//!
//! Authored roles and ordinary typed cells remain untouched. Unsupported
//! constructs carry missing-proof reasons rather than inheriting kernel posture.
use super::kernel_legality::{Env, KernelFact, Sink, collect_facts, kernels_on_cycles};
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
    Rejected,
    Unproven,
}

#[derive(Debug, Clone)]
pub enum EligibilityReason {
    Legality(SemanticError),
    MissingBody,
    Generic,
    OutsideScalarSubset(Span),
    UnknownCall(Span),
    Recursion,
    Dependency(DefId),
}

#[derive(Debug, Clone)]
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

#[derive(Debug, Clone, Default)]
pub struct KernelEligibilityReport {
    pub functions: FxHashMap<DefId, FunctionEligibility>,
}
impl KernelEligibilityReport {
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
        scan.calls.sort_unstable_by_key(|id| id.0);
        scan.calls.dedup();
        let status = if sink.errors.is_empty() {
            if scan.reasons.is_empty() {
                EligibilityStatus::Proven
            } else {
                EligibilityStatus::Unproven
            }
        } else {
            EligibilityStatus::Rejected
        };
        scan.reasons
            .extend(sink.errors.into_iter().map(EligibilityReason::Legality));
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
    for id in kernels_on_cycles(&edges) {
        if let Some(row) = report.functions.get_mut(&id) {
            if row.status == EligibilityStatus::Proven {
                row.status = EligibilityStatus::Unproven;
            }
            row.reasons.push(EligibilityReason::Recursion);
        }
    }
    // Unconditional fixedpoint: cycles and missing callees cannot acquire proof
    // merely because all local checks happened to produce no diagnostics.
    loop {
        let failures: Vec<_> = report
            .functions
            .iter()
            .filter(|(_, row)| row.is_eligible())
            .filter_map(|(id, row)| {
                row.dependencies
                    .iter()
                    .find(|callee| {
                        !report
                            .functions
                            .get(callee)
                            .is_some_and(FunctionEligibility::is_eligible)
                    })
                    .map(|callee| (*id, *callee))
            })
            .collect();
        if failures.is_empty() {
            break;
        }
        for (id, callee) in failures {
            if let Some(row) = report.functions.get_mut(&id) {
                row.status = EligibilityStatus::Unproven;
                row.reasons.push(EligibilityReason::Dependency(callee));
            }
        }
    }
    report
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
