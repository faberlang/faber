//! Explicit pure-static portable helper candidate selection.
use super::kernel_eligibility::{
    EligibilityReason, KernelEligibilityReport, close_dependency_candidates, vacuum,
};
use crate::{Primitive, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirBinOp, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirLiteral,
    HirLocal, HirModule, HirParamMode, HirStatement, HirStatementKind, HirUnOp,
};
use radix_lexer::Span;

/// Select the explicitly pure-static helper domain for the portable `PureStaticV1` contract.
///
/// Unlike [`super::kernel_eligibility::scalar_f32_helpers`], this projection is driven by
/// explicit `purus generis` marks, not by the general eligibility report: an explicitly marked
/// helper whose body the widened scan below admits is selected even when the inferred f32 report
/// is unproven.
/// A new `PureStaticScan` visitor is used rather than widening `ScalarScan`, whose f32-only
/// shape is load-bearing for `ScalarF32V1`. The scan admits fixed-width scalar, bit, vector,
/// and nominal operations: arithmetic, bitwise, and shift binaries over fixed-width leaves,
/// member reads on nominals, constant/path vector indexing, and direct calls to known
/// functions. `do`/`catch` and every other statement form, unsized numerics, unbounded or
/// bounded collections, tensors, borrowing parameter modes, and unknown callees are refused.
/// An unsized integer literal is allowed only as a constant vector index. An empty set is a valid
/// result, not an analysis error.
///
/// `report` must come from `infer` for this HIR and type arena. No inputs are mutated and no
/// diagnostics are emitted.
///
/// # Panics
///
/// Type handles visited by the signature/body scan must belong to `types`; invalid handles can
/// panic in arena accessors. Recursive alias chains must terminate.
#[must_use]
pub fn pure_static_helpers(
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
            let marked = function.is_pure && function.is_static;
            // The dependency closure alone preserves cycles; the shared call graph has
            // already marked their members. Missing rows cannot establish acyclicity.
            let acyclic = report.get(*id).is_some_and(|row| {
                !row.reasons
                    .iter()
                    .any(|reason| matches!(reason, EligibilityReason::Recursion))
            });
            let shape = !function.is_kernel
                && !function.is_async
                && !function.is_generator
                && !function.posture.is_async()
                && !function.posture.is_stream()
                && function.type_params.is_empty()
                && function.cli_args.is_none()
                && function.err_ty.is_none()
                && function
                    .ret_ty
                    .is_some_and(|ty| fixed_width_leaf(types, ty) || vacuum(types, ty))
                && function.params.iter().all(|param| {
                    !param.optional
                        && param.default.is_none()
                        && matches!(param.mode, HirParamMode::Owned)
                        && fixed_width_leaf(types, param.ty)
                });
            if !marked || !shape || !acyclic {
                return None;
            }
            let body = function.body.as_ref()?;
            let mut scan = PureStaticScan::for_function(types, &known, function);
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

/// Fixed-width leaf admitted by the `PureStaticV1` contract: sized numerics, raw bits,
/// register-class vectors, and nominal structs or enums through aliases. Unsized numerics,
/// booleans, text, collections, tensors, refs, options, and function types are not leaves.
fn fixed_width_leaf(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Alias(_, inner) => fixed_width_leaf(types, *inner),
        Type::SizedNumeric(..)
        | Type::Bits(..)
        | Type::Vector(..)
        | Type::Struct(..)
        | Type::Enum(..) => true,
        _ => false,
    }
}

/// Fail-closed expression whitelist for explicitly pure-static helpers. Tensor and lane
/// forms belong to the scalar-f32 and bounded-tensor domains, not this contract; every
/// statement outside `Local`/`Expr`/`Return` — including `do`/`catch` recovery — is refused.
struct PureStaticScan<'a> {
    types: &'a TypeTable,
    known: &'a FxHashSet<DefId>,
    reasons: Vec<EligibilityReason>,
    allow_unsized_index_literal: bool,
}
impl<'a> PureStaticScan<'a> {
    fn for_function(
        types: &'a TypeTable,
        known: &'a FxHashSet<DefId>,
        _function: &HirFunction,
    ) -> Self {
        Self {
            types,
            known,
            reasons: Vec::new(),
            allow_unsized_index_literal: false,
        }
    }

    /// A proof gap, not a language diagnostic.
    fn not_yet(&mut self, span: Span) {
        self.reasons
            .push(EligibilityReason::OutsideSupportedSubset(span));
    }
}
impl HirVisitor for PureStaticScan<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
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
        if !local.ty.is_some_and(|ty| fixed_width_leaf(self.types, ty)) || local.is_await {
            self.not_yet(Span::default());
        }
        walk_local(self, local);
    }
    fn visit_expr(&mut self, expr: &HirExpression) {
        // An integer literal used as a vector index is a compile-time index, not an
        // unsized runtime value. Paths and all other expressions still need leaf types.
        let index_literal = std::mem::take(&mut self.allow_unsized_index_literal)
            && matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
            && expr.ty.is_some_and(|ty| {
                matches!(
                    self.types.get(ty),
                    Type::Primitive(Primitive::Int | Primitive::Signed)
                )
            });
        if !index_literal
            && !expr
                .ty
                .is_some_and(|ty| fixed_width_leaf(self.types, ty) || vacuum(self.types, ty))
        {
            self.not_yet(expr.span);
        }
        match &expr.kind {
            HirExpressionKind::Path(_)
            | HirExpressionKind::Literal(
                HirLiteral::Int(_) | HirLiteral::Float(_) | HirLiteral::FloatText { .. },
            ) => {}
            HirExpressionKind::Binary(
                HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::Mod
                | HirBinOp::BitAnd
                | HirBinOp::BitOr
                | HirBinOp::BitXor
                | HirBinOp::Shl
                | HirBinOp::Shr,
                _,
                _,
            ) => {}
            HirExpressionKind::Unary(HirUnOp::Neg | HirUnOp::Not | HirUnOp::BitNot, _) => {}
            HirExpressionKind::Field(object, _) => {
                if !object.ty.is_some_and(|ty| fixed_width_leaf(self.types, ty)) {
                    self.not_yet(object.span);
                }
                self.visit_expr(object);
                return;
            }
            HirExpressionKind::Index(receiver, index) => {
                if !receiver
                    .ty
                    .is_some_and(|ty| matches!(self.types.get(ty), Type::Vector(..)))
                {
                    self.not_yet(receiver.span);
                }
                if !matches!(
                    &index.kind,
                    HirExpressionKind::Literal(HirLiteral::Int(_)) | HirExpressionKind::Path(_)
                ) {
                    self.not_yet(index.span);
                }
                self.visit_expr(receiver);
                self.allow_unsized_index_literal = true;
                self.visit_expr(index);
                return;
            }
            HirExpressionKind::Block(_) => {}
            HirExpressionKind::Call(callee, bindings, args, conversion) => {
                match &callee.kind {
                    HirExpressionKind::Path(id) if self.known.contains(id) => {}
                    _ => self.reasons.push(EligibilityReason::UnknownCall(expr.span)),
                }
                if !bindings.is_empty() || conversion.is_some() {
                    self.not_yet(expr.span);
                }
                for arg in args {
                    if arg.spread || arg.marker.is_some() || arg.name.is_some() {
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

#[cfg(test)]
#[path = "kernel_eligibility_receiver_test.rs"]
mod receiver_scan_tests;
