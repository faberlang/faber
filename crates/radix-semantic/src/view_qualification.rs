//! Checked, reusable per-module view-lowering requirements derived from analyzed HIR.
//!
//! Receiver, lifetime, size, and shape errors remain eager frontend diagnostics on every
//! target. Only a well-formed byte or tensor slice view is preserved on the neutral FHIR
//! target and checked independently for each consuming target via [`ViewRequirements`].
//! No syntax, type names, or probe results are inferred from fixture paths.

use crate::passes::borrow::is_byte_list;
use crate::{IndexExpr, IndexId, SemanticError, SemanticErrorKind, Type, TypeId, TypeTable};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr, walk_function, walk_stmt};
use radix_hir::{
    HirExpression, HirExpressionKind, HirFunction, HirId, HirModule, HirStatement, HirStatementKind,
};
use radix_intrinsics::{IntrinsicMirKind, lookup_method_for_type_id};
use radix_lexer::{Interner, Span};
use radix_target::Target;
use radix_types::DefId;
use std::collections::HashSet;

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub(crate) enum View {
    Bytes,
    Tensor,
}

impl View {
    pub(crate) fn refusal(self, target: Target) -> Option<DiagnosticId> {
        match self {
            Self::Bytes if matches!(target, Target::HirRust | Target::MirClif) => None,
            Self::Tensor if target == Target::MirClif => None,
            Self::Bytes => Some(DiagnosticId::SliceViewTargetUnsupported),
            Self::Tensor => Some(DiagnosticId::TensorSliceViewTargetUnsupported),
        }
    }
}

/// Checked, per-module slice-view lowering requirements in deterministic HIR walk order.
///
/// Built from an analyzed module's HIR, type table, and interner so live modules,
/// carried providers, and decoded HIR artifacts derive the exact same entries and spans
/// without out-of-band collectors or wire-schema extensions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ViewRequirements {
    entries: Vec<(View, Span)>,
}

impl ViewRequirements {
    /// Collect all well-formed byte and tensor slice views in `hir` with their source spans.
    ///
    /// Invalid receivers, non-static sizes, missing sizes, wrong generic sorts, and
    /// unresolved/empty tensor shapes are excluded here because semantic analysis refuses
    /// them eagerly on every target.
    #[must_use]
    pub fn collect(hir: &HirModule, types: &TypeTable, interner: &Interner) -> Self {
        let mut collector = Collector {
            types,
            interner,
            entries: Vec::new(),
            in_kernel: false,
            kernel_slice_locals: HashSet::new(),
            admitted_slice_exprs: HashSet::new(),
        };
        collector.visit_program(hir);
        Self {
            entries: collector.entries,
        }
    }

    /// Number of recorded well-formed view sites.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the module contains no well-formed byte or tensor slice views.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Serialize per-module view evidence separately from HIR.
    #[doc(hidden)]
    pub fn snapshot(&self) -> Result<Vec<u8>, postcard::Error> {
        postcard::to_allocvec(&self.entries)
    }

    /// Recover a complete snapshot, rejecting trailing data and reversed spans.
    #[doc(hidden)]
    pub fn restore(bytes: &[u8]) -> Result<Self, postcard::Error> {
        let (entries, rest) = postcard::take_from_bytes::<Vec<(View, Span)>>(bytes)?;
        if !rest.is_empty() || entries.iter().any(|(_, span)| span.start > span.end) {
            return Err(postcard::Error::DeserializeBadEncoding);
        }
        Ok(Self { entries })
    }

    /// Check every recorded view site independently for `target`.
    #[must_use]
    pub fn refusals(&self, target: Target) -> Vec<(DiagnosticId, Span)> {
        self.entries
            .iter()
            .filter_map(|(kind, span)| kind.refusal(target).map(|id| (id, *span)))
            .collect()
    }

    /// Build structured semantic errors for every view site refused on `target`.
    #[must_use]
    pub fn refusal_errors(&self, target: Target) -> Vec<SemanticError> {
        self.refusals(target)
            .into_iter()
            .map(|(id, span)| {
                SemanticError::from_id(id, SemanticErrorKind::OperandTypesInvalid, span)
            })
            .collect()
    }
}

fn payload_type(types: &TypeTable, mut ty: TypeId) -> TypeId {
    loop {
        let (_, inner) = types.peel_access_marker(ty);
        match types.get(inner) {
            Type::Alias(_, target) => ty = *target,
            _ => return inner,
        }
    }
}

fn is_static_view_size(types: &TypeTable, index: IndexId) -> bool {
    matches!(
        types.get_index(index),
        IndexExpr::Literal(_) | IndexExpr::Param(_)
    )
}

fn view_kind_for_expr(
    expr: &HirExpression,
    types: &TypeTable,
    interner: &Interner,
) -> Option<View> {
    let HirExpressionKind::MethodCall(receiver, method, generic_args, args, _) = &expr.kind else {
        return None;
    };
    if args.len() != 1 || generic_args.len() != 1 {
        return None;
    }
    let receiver_ty = payload_type(types, receiver.ty?);
    let name = interner.strings().get(method.0 as usize)?;
    let entry = lookup_method_for_type_id(receiver_ty, types, name, args.len())?;
    let result_ty = payload_type(types, expr.ty?);
    match entry.mir_kind {
        IntrinsicMirKind::ByteSliceView => {
            if !is_byte_list(types, receiver_ty) {
                return None;
            }
            match types.get(result_ty) {
                Type::BoundedBytes { capacity } if is_static_view_size(types, *capacity) => {
                    Some(View::Bytes)
                }
                Type::BoundedArray { element, capacity }
                    if matches!(types.get(*element), Type::Bits(radix_types::BitsWidth::B8))
                        && is_static_view_size(types, *capacity) =>
                {
                    Some(View::Bytes)
                }
                _ => None,
            }
        }
        IntrinsicMirKind::TensorSliceView => {
            let Type::Tensor(_, recv_shape) = *types.get(receiver_ty) else {
                return None;
            };
            let IndexExpr::Tuple(recv_dims) = types.get_index(recv_shape) else {
                return None;
            };
            if recv_dims.is_empty() {
                return None;
            }
            let Type::Tensor(_, res_shape) = *types.get(result_ty) else {
                return None;
            };
            let IndexExpr::Tuple(res_dims) = types.get_index(res_shape) else {
                return None;
            };
            res_dims
                .first()
                .is_some_and(|lead| is_static_view_size(types, *lead))
                .then_some(View::Tensor)
        }
        _ => None,
    }
}

pub(crate) fn is_admitted_kernel_vector_slice_expr(
    expr: &HirExpression,
    types: &TypeTable,
    interner: &Interner,
    kernel_slice_locals: &HashSet<DefId>,
) -> bool {
    let HirExpressionKind::MethodCall(receiver, method, generic_args, args, _) = &expr.kind else {
        return false;
    };
    if args.len() != 1 || generic_args.len() != 1 {
        return false;
    }
    let HirExpressionKind::Path(def_id) = &receiver.kind else {
        return false;
    };
    if kernel_slice_locals.contains(def_id) {
        return false;
    }
    let Some(receiver_ty) = receiver.ty else {
        return false;
    };
    let receiver_ty = payload_type(types, receiver_ty);
    let Some(name) = interner.strings().get(method.0 as usize) else {
        return false;
    };
    let Some(entry) = lookup_method_for_type_id(receiver_ty, types, name, args.len()) else {
        return false;
    };
    if !matches!(entry.mir_kind, IntrinsicMirKind::TensorSliceView) {
        return false;
    }
    let Type::Tensor(_, recv_shape) = *types.get(receiver_ty) else {
        return false;
    };
    let rank_one = match types.get_index(recv_shape) {
        IndexExpr::Tuple(dims) => dims.len() == 1,
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Scale { .. } => true,
        IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
    };
    if !rank_one {
        return false;
    }
    let Some(result_ty) = expr.ty else {
        return false;
    };
    let result_ty = payload_type(types, result_ty);
    let Type::Tensor(_, res_shape) = *types.get(result_ty) else {
        return false;
    };
    match types.get_index(res_shape) {
        IndexExpr::Literal(n) => matches!(*n, 2 | 3 | 4),
        IndexExpr::Tuple(dims) => {
            dims.len() == 1 && matches!(types.get_index(dims[0]), IndexExpr::Literal(2 | 3 | 4))
        }
        _ => false,
    }
}

fn is_vector_expr(expr: &HirExpression, types: &TypeTable) -> bool {
    expr.ty
        .is_some_and(|ty| matches!(types.get(payload_type(types, ty)), Type::Vector(_, _)))
}

struct Collector<'a> {
    types: &'a TypeTable,
    interner: &'a Interner,
    entries: Vec<(View, Span)>,
    in_kernel: bool,
    kernel_slice_locals: HashSet<DefId>,
    admitted_slice_exprs: HashSet<HirId>,
}

impl Collector<'_> {
    fn record_kernel_slice_local(&mut self, stmt: &HirStatement) {
        if !self.in_kernel {
            return;
        }
        let HirStatementKind::Local(local) = &stmt.kind else {
            return;
        };
        let Some(init) = &local.init else {
            return;
        };
        if let HirExpressionKind::Index(_, index) = &init.kind
            && expr_contains_range(index)
        {
            self.kernel_slice_locals.insert(local.def_id);
        }
    }

    fn note_admitted_vector_slice_bridge(&mut self, expr: &HirExpression) {
        if !self.in_kernel {
            return;
        }
        match &expr.kind {
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery: None,
                params,
            } if params.is_empty()
                && is_vector_expr(target, self.types)
                && is_admitted_kernel_vector_slice_expr(
                    source,
                    self.types,
                    self.interner,
                    &self.kernel_slice_locals,
                ) =>
            {
                self.admitted_slice_exprs.insert(source.id);
            }
            HirExpressionKind::CopyInto { target, value }
                if is_vector_expr(value, self.types)
                    && is_admitted_kernel_vector_slice_expr(
                        target,
                        self.types,
                        self.interner,
                        &self.kernel_slice_locals,
                    ) =>
            {
                self.admitted_slice_exprs.insert(target.id);
            }
            _ => {}
        }
    }
}

fn expr_contains_range(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Range { .. } => true,
        HirExpressionKind::Tuple(items, _) => items.iter().any(expr_contains_range),
        HirExpressionKind::Array(items) => items.iter().any(|item| match item {
            radix_hir::HirArrayElement::Expr(expr) | radix_hir::HirArrayElement::Spread(expr) => {
                expr_contains_range(expr)
            }
            radix_hir::HirArrayElement::Infer(_) => false,
        }),
        _ => false,
    }
}

impl HirVisitor for Collector<'_> {
    fn visit_function(&mut self, function: &HirFunction) {
        let prev_kernel = self.in_kernel;
        let prev_locals = std::mem::take(&mut self.kernel_slice_locals);
        let prev_admitted = std::mem::take(&mut self.admitted_slice_exprs);
        self.in_kernel = function.is_kernel;
        walk_function(self, function);
        self.in_kernel = prev_kernel;
        self.kernel_slice_locals = prev_locals;
        self.admitted_slice_exprs = prev_admitted;
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        self.record_kernel_slice_local(stmt);
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        self.note_admitted_vector_slice_bridge(expr);
        if !self.admitted_slice_exprs.contains(&expr.id)
            && let Some(kind) = view_kind_for_expr(expr, self.types, self.interner)
        {
            // Match `check_intrinsic_method_call`'s diagnostic span (`receiver.span`)
            // so deferred refusals agree verbatim with eager target diagnostics.
            let span = match &expr.kind {
                HirExpressionKind::MethodCall(receiver, ..) => receiver.span,
                _ => expr.span,
            };
            self.entries.push((kind, span));
        }
        walk_expr(self, expr);
    }
}

#[cfg(test)]
#[path = "view_qualification_test.rs"]
mod tests;
