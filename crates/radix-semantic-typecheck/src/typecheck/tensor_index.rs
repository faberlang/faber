//! Tensor shape constraints, bracket-result typing, and static index evidence during typecheck.
//!
//! Expression, binding, conversion, operator, and intrinsic checking delegate here after
//! resolution and AST-to-HIR lowering. IDs and symbols must belong to the current checker's
//! HIR, resolver, type/index arenas, and interner; referenced terms and substitution chains
//! must be valid and acyclic. Intrinsic hooks consume checked argument HIR, while bracket
//! helpers check their own slot expressions and annotate coordinate-list nodes for lowering.
//!
//! Outputs are interned types/shapes, index-inference substitutions, and initializer or
//! coordinate evidence in `shape_witnesses`, `static_collection_lengths`, and
//! `coordinate_binder_extents`. Those binding tables are checker-local evidence, not runtime
//! storage. Shape tuples preserve axis order; some helpers also accept a bare literal as a
//! rank-one shape. Each helper states its own representation requirements. Fresh whole-shape
//! holes preserve the tensor family without inventing extents, and finalization diagnoses
//! unresolved obligations. Neither a recovery type nor a partially solved shape proves success.
//!
//! Static contradictions append structured diagnostics. Unavailable evidence usually leaves
//! inference or runtime validation to later consumers; register slices instead need static
//! retained extents. Failed checks can retain earlier substitutions and allocations. The
//! static classifier also controls whether failable tensor methods need an error sink, but
//! does not populate bounds-check-elimination facts. Kernel warnings are advisory;
//! `flow_range_index` separately records whole-access proofs in the shape-obligation table.
//!
//! `access` owns receiver/index admission, `intrinsics` owns catalog signatures, `ops` owns
//! glyph dispatch, and `index_infer` owns the constraint solver. `finalize` resolves HIR types
//! before subsequent analyses and HIR consumers, including HIR-to-MIR lowering. This module
//! mutates checker state and HIR annotations only; it reads no files and launches no processes.

use crate::index::{IndexExpr, IndexId};
use crate::{SemanticErrorKind, Type, TypeId};
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirExpression, HirExpressionKind, HirLiteral, HirRangeKind,
    HirStoreKind,
};
use radix_lexer::Span;

use super::flow_range::{AxisIdentity, BoundKey, IntRange};
use super::store::StoreSite;

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_intrinsics::IntrinsicId;

// Shape rules dispatch on canonical intrinsic names, not localized source spellings.
/// Canonical intrinsic name used after source transpose-glyph admission.
pub(super) const TENSOR_TRANSPONE: &str = IntrinsicId::Transpose.canonical_key();
/// Lowering-only method marker that preserves the glyph's stricter rank checks.
pub(super) const GLYPH_TRANSPOSE_METHOD: &str = "__faber_glyph_transpose";
/// Glyph rejection for a receiver outside the tensor and matrix families.
pub(super) const ISSUE_GLYPH_TRANSPOSE_OPERANDS_UNSUPPORTED: &str =
    "glyph_transpose_operands_unsupported";
/// Glyph rejection when no row/column distinction exists at the known rank.
pub(super) const ISSUE_GLYPH_TRANSPOSE_RANK1: &str =
    "glyph_transpose_rank1_no_row_column_distinction";
/// Glyph rejection when the receiver's rank cannot be read from its shape form.
pub(super) const ISSUE_GLYPH_TRANSPOSE_RANK_REQUIRED: &str = "glyph_transpose_static_rank_required";

/// Broadcast elementwise tensor methods whose result shape merges receiver and argument.
fn is_tensor_broadcast_elementwise(method_name: &str) -> bool {
    matches!(
        IntrinsicId::from_canonical_key(method_name),
        Some(
            IntrinsicId::Added
                | IntrinsicId::Subtracted
                | IntrinsicId::Multiplied
                | IntrinsicId::Divided
        )
    )
}

/// Whether a tensor intrinsic is rank-2 matrix multiply.
fn is_tensor_matmul(method_name: &str) -> bool {
    IntrinsicId::from_canonical_key(method_name) == Some(IntrinsicId::Matmul)
}

/// Record initializer evidence under a local definition from the current analysis.
///
/// Expression-only lists and witnessed immutable paths contribute a collection length,
/// independent of element values or types. Unsigned integer-literal lists and witnessed paths also
/// contribute shape tuples. The initializer must already have been checked by `stmt`;
/// this helper does not validate its type, mutability, or a later write.
///
/// These are initializer snapshots keyed by `DefId`, not live collection-length facts.
/// Unsupported initializers add nothing and do not clear an earlier entry; lexical scope
/// teardown does not remove these tables. Do not reuse a definition ID for another binding.
pub(super) fn record_shape_witness_from_init(
    checker: &mut TypeChecker<'_>,
    def_id: DefId,
    init: &HirExpression,
) {
    if let Some(length) = static_collection_length(checker, init) {
        checker
            .const_values
            .static_collection_lengths
            .insert(def_id, length);
    }
    if let Some(index) = static_number_list_index(checker, init) {
        checker.const_values.shape_witnesses.insert(def_id, index);
    }
}

/// Raw row and column indices of a two-axis matrix shape tuple.
///
/// Requires a raw two-entry tuple in the checker's index arena; the helper does
/// not resolve an outer hole or its dimensions. Returns `None` for any other form
/// or arity, even if inference could later make it a matrix shape.
pub(super) fn matrix_shape_dims(
    checker: &TypeChecker<'_>,
    index_id: IndexId,
) -> Option<(IndexId, IndexId)> {
    let IndexExpr::Tuple(dims) = checker.types.get_index(index_id) else {
        return None;
    };
    let [rows, columns] = dims.as_slice() else {
        return None;
    };
    Some((*rows, *columns))
}

/// Intern a tensor of `elem` with a new unconstrained whole-shape inference hole.
///
/// The element must belong to the checker's type arena. The caller must constrain
/// or otherwise account for the hole before finalization; it is not a solved shape.
pub(super) fn tensor_with_fresh_shape(checker: &mut TypeChecker<'_>, elem: TypeId) -> TypeId {
    tensor_with_fresh_shape_hole(checker, elem).0
}

/// Intern a tensor and return both its type and the same fresh whole-shape hole.
///
/// Allocates an index-inference variable so callers can constrain the result
/// independently of the receiver without accidentally equating their shapes.
pub(super) fn tensor_with_fresh_shape_hole(
    checker: &mut TypeChecker<'_>,
    elem: TypeId,
) -> (TypeId, IndexId) {
    let shape = checker.fresh_index_hole();
    (checker.types.tensor_with_shape(elem, shape), shape)
}

/// Return a transpose-glyph admission issue, or `None` when this gate admits it.
///
/// Resolves the receiver and peels access markers. Tensor scalar-dimension shapes
/// and tuples of length zero or one have no row/column distinction; whole-shape
/// parameters, holes, and unspecified shapes do not establish rank. Tensor tuples
/// of length at least two and any matrix tuple pass this local gate. This is not
/// a guarantee that a later MIR consumer supports that rank. No diagnostic is
/// emitted here; `call` owns reporting the returned issue and canonicalizing the call.
pub(super) fn glyph_transpose_rank_issue(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
) -> Option<&'static str> {
    let resolved = checker.resolve_inferred_type(receiver_ty);
    let (_, payload) = checker.types.peel_access_marker(resolved);
    let shape = match checker.types.get(payload) {
        Type::Tensor(_, shape) => *shape,
        // Matrix construction owns the two-axis invariant. This gate only
        // requires its tuple representation rather than revalidating its arity.
        Type::Matrix(_, shape) => {
            let shape = checker.resolve_index(*shape);
            return match checker.types.get_index(shape) {
                IndexExpr::Tuple(_) => None,
                _ => Some(ISSUE_GLYPH_TRANSPOSE_RANK_REQUIRED),
            };
        }
        _ => return Some(ISSUE_GLYPH_TRANSPOSE_OPERANDS_UNSUPPORTED),
    };
    let shape = checker.resolve_index(shape);
    match checker.types.get_index(shape) {
        IndexExpr::Literal(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Scale { .. } => Some(ISSUE_GLYPH_TRANSPOSE_RANK1),
        IndexExpr::Tuple(dims) => match dims.len() {
            0 | 1 => Some(ISSUE_GLYPH_TRANSPOSE_RANK1),
            _ => None,
        },
        IndexExpr::Param(_) | IndexExpr::Infer(_) | IndexExpr::Unspecified => {
            Some(ISSUE_GLYPH_TRANSPOSE_RANK_REQUIRED)
        }
    }
}

/// Whether generic intrinsic return typing must allocate a fresh result shape.
///
/// Accepts canonical method names. Reshape, slicing, expansion, transpose,
/// elementwise broadcast, and matmul must not inherit the receiver shape blindly.
/// This predicate is not the complete set of shape rules: `gather` obtains its
/// fresh return shape through its own catalog return kind.
pub(super) fn tensor_intrinsic_changes_shape(method_name: &str) -> bool {
    matches!(
        IntrinsicId::from_canonical_key(method_name),
        Some(
            IntrinsicId::Reshape
                | IntrinsicId::Slice
                | IntrinsicId::Expanded
                | IntrinsicId::Transpose
        )
    ) || is_tensor_broadcast_elementwise(method_name)
        || is_tensor_matmul(method_name)
}

/// Relate a checked intrinsic's result shape to its receiver and arguments.
///
/// Requires canonical `method_name`, coherent type/index arenas, and argument HIR
/// whose analyzed types are already set. Non-tensor results, unknown rules,
/// unmatched dispatch arities, or missing argument types leave the shape unchanged. Known
/// rules may append constraints or diagnostics and intern new dimensions; they do
/// not rewrite the call or prove dynamic bounds. Argument arity/type validation
/// belongs to the intrinsic checker before this hook: reshape reads its first argument,
/// and slicing reads at most three, rather than diagnosing extra arguments here.
/// A later failure does not undo constraints established by an earlier step.
pub(super) fn apply_tensor_intrinsic_shape_constraints(
    checker: &mut TypeChecker<'_>,
    method_name: &str,
    receiver: &HirExpression,
    receiver_ty: TypeId,
    ret_ty: TypeId,
    args: &[radix_hir::HirCallArg],
    span: Span,
) {
    let Some(result_shape) = (if is_tensor_matmul(method_name) {
        tensor_or_matrix_shape_id(checker, ret_ty)
    } else {
        tensor_shape_id(checker, ret_ty)
    }) else {
        return;
    };

    match IntrinsicId::from_canonical_key(method_name) {
        Some(IntrinsicId::Reshape) if !args.is_empty() => {
            constrain_reshape_result_shape(checker, receiver_ty, result_shape, &args[0].expr, span);
        }
        Some(IntrinsicId::Slice) if args.len() >= 2 => {
            constrain_sectio_result_shape(checker, receiver_ty, result_shape, args, span);
        }
        Some(IntrinsicId::Expanded) if args.len() == 1 => {
            constrain_expanded_result_shape(
                checker,
                receiver,
                receiver_ty,
                result_shape,
                &args[0].expr,
                span,
            );
        }
        _ if is_tensor_broadcast_elementwise(method_name) && args.len() == 1 => {
            // WHY: the argument has been typechecked by this point, so its tensor
            // shape is available. Broadcast-unify receiver and argument shapes,
            // then pin the result shape hole to the merged shape.
            let Some(arg_tensor_ty) = args[0].expr.ty else {
                return;
            };
            constrain_elementwise_result_shape(
                checker,
                receiver_ty,
                arg_tensor_ty,
                result_shape,
                span,
            );
        }
        _ if is_tensor_matmul(method_name) && args.len() == 1 => {
            // Contraction is not elementwise broadcast: inner dimensions must
            // agree exactly. The helper also handles admitted leading batch axes.
            let Some(arg_tensor_ty) = args[0].expr.ty else {
                return;
            };
            constrain_matmul_result_shape(checker, receiver_ty, arg_tensor_ty, result_shape, span);
        }
        Some(IntrinsicId::Transpose) => {
            // Transpose swaps the trailing pair without changing batch axes.
            let Some(receiver_shape) = tensor_shape_id(checker, receiver_ty) else {
                return;
            };
            constrain_transpose_result_shape(checker, receiver_shape, result_shape, span);
        }
        Some(IntrinsicId::Gather) if args.len() == 1 => {
            // WHY: row gather `table[V, D]` + `ids[n]` → `[n, D]`. The row
            // count is the ids tensor's own extent, so the extent travels with
            // the value instead of being recovered from a literal.
            let Some(ids_ty) = args[0].expr.ty else {
                return;
            };
            constrain_gather_result_shape(checker, receiver_ty, ids_ty, result_shape, span);
        }
        Some(IntrinsicId::Gather) if args.len() == 2 => {
            if let (Some(axis), Some(ids_ty)) =
                (static_number_literal(&args[0].expr), args[1].expr.ty)
            {
                constrain_indexed_gather_result_shape(
                    checker,
                    receiver_ty,
                    ids_ty,
                    result_shape,
                    axis,
                    span,
                );
            }
        }
        Some(IntrinsicId::Scatter) if args.len() == 3 => {
            if let (Some(axis), Some(ids_ty), Some(updates_ty)) = (
                static_number_literal(&args[0].expr),
                args[1].expr.ty,
                args[2].expr.ty,
            ) {
                if let Some(updates_shape) = tensor_shape_id(checker, updates_ty) {
                    constrain_indexed_gather_result_shape(
                        checker,
                        receiver_ty,
                        ids_ty,
                        updates_shape,
                        axis,
                        span,
                    );
                }
            }
        }
        _ => {}
    }
}

/// Constrain axis-zero `sectio(start, end[, step])`, preserving the receiver rank.
///
/// Literal nonnegative ordered endpoints and a positive literal/default step
/// determine the first extent. Otherwise that extent is witnessed by the result
/// carrier itself, including invalid windows whose success path is unreachable.
/// This records shape, not a bounds proof; the checked call owns the error exit.
fn constrain_sectio_result_shape(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    result_shape: IndexId,
    args: &[radix_hir::HirCallArg],
    span: Span,
) {
    let Some(input_shape) = tensor_shape_id(checker, receiver_ty) else {
        return;
    };
    let bounds = args.first().zip(args.get(1)).and_then(|(start, end)| {
        static_number_literal(&start.expr).zip(static_number_literal(&end.expr))
    });
    let step = args
        .get(2)
        .map_or(Some(1), |step| static_number_literal(&step.expr));
    if let (Some((start, end)), Some(step)) = (bounds, step)
        && let Some(output) = sectio_axis0_shape(checker, input_shape, start, end, step)
    {
        checker.constrain_index_equal(result_shape, output, span);
        return;
    }
    let Some(call) = checker.shape_site.call else {
        return;
    };
    let resolved = checker.resolve_index(input_shape);
    let mut dims = match checker.types.get_index(resolved).clone() {
        IndexExpr::Tuple(dims) if !dims.is_empty() => dims,
        IndexExpr::Literal(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. } => vec![resolved],
        _ => return,
    };
    dims[0] = checker
        .types
        .intern_index(IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis {
            expression: call.0,
            axis: 0,
        }));
    let output = checker.types.intern_index(IndexExpr::Tuple(dims));
    checker.constrain_index_equal(result_shape, output, span);
}

/// Resolve and strictly unify two indices in the checker's inference state.
///
/// Despite the name, callers also use this for vector widths and bounded
/// capacities. Success returns the unifier's representative; this is equality,
/// not broadcast compatibility, and may solve inference variables.
///
/// # Errors
///
/// On a conflicting index relation, append a type-mismatch diagnostic with
/// `incompatible_tensor_index` at `span` and return `Err(())`. The result does
/// not promise rollback of earlier inference changes.
pub(super) fn unify_tensor_shape_indices(
    checker: &mut TypeChecker<'_>,
    left_shape: IndexId,
    right_shape: IndexId,
    span: Span,
) -> Result<IndexId, ()> {
    let shape_a = checker.resolve_index(left_shape);
    let shape_b = checker.resolve_index(right_shape);
    let mut unifier = checker.index_infer.unifier(checker.types);
    unifier.unify(shape_a, shape_b).map_err(|_| {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
            span,
        );
    })
}

/// Constrain named `matmul` for rank-two or leading-batch tensor operands.
///
/// Rank-two `[M, K]` by `[K, N]` gives `[M, N]`. Rank-three/four receivers
/// also admit a rank-two-or-higher argument whose batch axes are an exact prefix
/// of the receiver's. A rank-one argument is rejected here, unlike glyph GEMV.
/// Invalid known ranks or dimension equalities append diagnostics without pinning
/// a result; a non-tensor operand leaves this shape hook inactive. Element typing
/// and call arity must already have been checked by the caller.
pub(super) fn constrain_matmul_result_shape(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    arg_ty: TypeId,
    result_shape: IndexId,
    span: Span,
) {
    constrain_matmul_result_shape_with_rank1(
        checker,
        receiver_ty,
        arg_ty,
        result_shape,
        span,
        false,
    );
}

/// Constrain the glyph `⋅` result shape, admitting a rank-1 RHS `[K]` as the
/// GEMV promotion of `[K, 1]` and demoting the observable result to `[M]`.
///
/// Only rank-two receivers get this promotion. Other admitted shapes, diagnostic
/// behavior, and the requirement for checked tensor operands match the named
/// matmul hook. A rank-one RHS must still be represented as a one-entry tuple.
pub(super) fn constrain_glyph_matmul_result_shape(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    arg_ty: TypeId,
    result_shape: IndexId,
    span: Span,
) {
    constrain_matmul_result_shape_with_rank1(
        checker,
        receiver_ty,
        arg_ty,
        result_shape,
        span,
        true,
    );
}

/// Destructure a resolved matmul operand shape as its dim tuple. A rank-agnostic
/// shape (whole-shape param or hole) emits the caller's typed issue instead.
fn matmul_operand_tuple(
    checker: &mut TypeChecker<'_>,
    resolved_shape: IndexId,
    issue: radix_diagnostics::DiagnosticId,
    span: Span,
) -> Option<Vec<IndexId>> {
    if let IndexExpr::Tuple(dims) = checker.types.get_index(resolved_shape) {
        Some(dims.clone())
    } else {
        checker.error_id(SemanticErrorKind::TypeMismatch, issue, span);
        None
    }
}

/// Share contraction rules while keeping glyph-only GEMV promotion explicit.
/// Both operands must expose tuple rank before equality constraints can be added.
fn constrain_matmul_result_shape_with_rank1(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    arg_ty: TypeId,
    result_shape: IndexId,
    span: Span,
    allow_rank1_argument: bool,
) {
    let Some(receiver_shape) = tensor_or_matrix_shape_id(checker, receiver_ty) else {
        return;
    };
    let Some(arg_shape) = tensor_or_matrix_shape_id(checker, arg_ty) else {
        return;
    };
    let resolved_receiver = checker.resolve_index(receiver_shape);
    let resolved_arg = checker.resolve_index(arg_shape);
    let Some(receiver_tuple) = matmul_operand_tuple(
        checker,
        resolved_receiver,
        radix_diagnostics::DiagnosticId::MatmulReceiverShapeMustBeTuple,
        span,
    ) else {
        return;
    };
    let Some(arg_tuple) = matmul_operand_tuple(
        checker,
        resolved_arg,
        radix_diagnostics::DiagnosticId::MatmulArgumentShapeMustBeTuple,
        span,
    ) else {
        return;
    };
    // Leading batch axes use prefix matching, not right-aligned broadcast:
    // either operand's batch prefix may be the shorter one, and one shared
    // matrix serves the other operand's extra axes without changing their
    // order. GEMV promotion stays rank-two-only: batched contraction requires
    // a trailing `[K, N]` argument matrix.
    let batched = (2..=4).contains(&receiver_tuple.len())
        && (receiver_tuple.len() >= 3 || arg_tuple.len() >= 3);
    if batched {
        constrain_batched_matmul_result_shape(
            checker,
            &receiver_tuple,
            &arg_tuple,
            result_shape,
            span,
        );
        return;
    }
    if receiver_tuple.len() != 2 {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::MatmulReceiverRankMustBeTwo,
            span,
        );
        return;
    }
    let (argument_k, result_rank1) = match arg_tuple.as_slice() {
        [argument_k] if allow_rank1_argument => (*argument_k, true),
        [argument_k, _] => (*argument_k, false),
        _ => {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::MatmulArgumentRankMustBeTwo,
                span,
            );
            return;
        }
    };
    // WHY: enforce K (receiver cols) == K (argument rows) before publishing the
    // result shape. A failed inner-dimension check must not also let downstream
    // constraints treat the contraction as valid.
    if unify_tensor_shape_indices(checker, receiver_tuple[1], argument_k, span).is_err() {
        return;
    }
    // WHY: the rank-1 argument is promoted to [K, 1] for the tiled recipe, but
    // its observable GEMV result is demoted back to [M]. Rank-2 matmul retains
    // the conventional [M, N] result shape.
    let m_expr = checker.types.get_index(receiver_tuple[0]).clone();
    let m_id = checker.types.intern_index(m_expr);
    let result_dims = if result_rank1 {
        vec![m_id]
    } else {
        let n_expr = checker.types.get_index(arg_tuple[1]).clone();
        let n_id = checker.types.intern_index(n_expr);
        vec![m_id, n_id]
    };
    let result = checker.types.intern_index(IndexExpr::Tuple(result_dims));
    checker.constrain_index_equal(result_shape, result, span);
}

/// Constrain batch-prefix matmul: receiver
/// `[B…, M, K]` × argument `[b…, K, N]` → `[B…, M, N]`, where the
/// shorter of the two batch prefixes `b…`/`B…` is a PREFIX of the longer
/// (symmetrically: a rank-two `[M, K]` receiver also takes a batched
/// `[B…, K, N]` argument). A prefix-axis mismatch, a rank above four, or a
/// rank-1 argument emits a typed matmul rank issue or
/// `incompatible_tensor_index` from the unifier. The caller guarantees
/// operand tuples of rank two through four with at least one of rank three
/// or four; batch and contraction checks precede the result constraint, but
/// earlier successful equalities are not rolled back if a later axis fails.
fn constrain_batched_matmul_result_shape(
    checker: &mut TypeChecker<'_>,
    receiver_tuple: &[IndexId],
    arg_tuple: &[IndexId],
    result_shape: IndexId,
    span: Span,
) {
    if arg_tuple.len() < 2
        || arg_tuple.len() > 4
        || receiver_tuple.len() > 4
        || (receiver_tuple.len() == 2 && arg_tuple.len() == 2)
    {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::MatmulArgumentRankMustBeTwo,
            span,
        );
        return;
    }
    let batch_axis_count = arg_tuple.len().min(receiver_tuple.len()) - 2;
    // WHY: unify each shared leading axis exactly, like the rank-2 inner-dim
    // check — a failed batch-axis unification must not let downstream
    // constraints treat the contraction as valid (the unifier emits
    // `incompatible_tensor_index`).
    for axis in 0..batch_axis_count {
        if unify_tensor_shape_indices(checker, receiver_tuple[axis], arg_tuple[axis], span).is_err()
        {
            return;
        }
    }
    let receiver_rows = receiver_tuple[receiver_tuple.len() - 2];
    let receiver_cols = receiver_tuple[receiver_tuple.len() - 1];
    let argument_rows = arg_tuple[arg_tuple.len() - 2];
    let argument_cols = arg_tuple[arg_tuple.len() - 1];
    if unify_tensor_shape_indices(checker, receiver_cols, argument_rows, span).is_err() {
        return;
    }
    // The result carries the longer batch prefix verbatim (the shorter one
    // broadcast-shares it), then `[M, N]`.
    let longer_batch = if receiver_tuple.len() >= arg_tuple.len() {
        receiver_tuple
    } else {
        arg_tuple
    };
    let mut result_dims = longer_batch[..longer_batch.len() - 2].to_vec();
    result_dims.push(receiver_rows);
    result_dims.push(argument_cols);
    let result = checker.types.intern_index(IndexExpr::Tuple(result_dims));
    checker.constrain_index_equal(result_shape, result, span);
}

/// Constrain the `gather` result shape: table `[.., D]` and ids `[n]` give `[n, D]`.
/// Requires a receiver tuple with at least two axes and a one-axis ids tuple.
/// Other types, ranks, and non-tuple shapes leave the result unconstrained without
/// diagnostics; argument admission belongs to the intrinsic checker.
fn constrain_gather_result_shape(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    ids_ty: TypeId,
    result_shape: IndexId,
    span: Span,
) {
    let Some(receiver_shape) = tensor_shape_id(checker, receiver_ty) else {
        return;
    };
    let Some(ids_shape) = tensor_shape_id(checker, ids_ty) else {
        return;
    };
    let resolved_receiver = checker.resolve_index(receiver_shape);
    let resolved_ids = checker.resolve_index(ids_shape);
    let IndexExpr::Tuple(receiver_dims) = checker.types.get_index(resolved_receiver).clone() else {
        return;
    };
    let IndexExpr::Tuple(ids_dims) = checker.types.get_index(resolved_ids).clone() else {
        return;
    };
    let [_, .., columns] = receiver_dims.as_slice() else {
        return;
    };
    let [rows] = ids_dims.as_slice() else {
        return;
    };
    let result = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![*rows, *columns]));
    checker.constrain_index_equal(result_shape, result, span);
}

/// Replace the selected receiver extent with the rank-one ID extent.
///
/// The receiver and ids shapes accept both an authored tuple and a bare scalar
/// dimension form, which also denotes a rank-one tensor: `tensor<T, 3>` and
/// `tensor<T, [3]>` carry the same rank here. The checked result keeps the
/// scalar form when it was authored that way, so a form change alone is not a
/// shape contradiction.
fn constrain_indexed_gather_result_shape(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    ids_ty: TypeId,
    result_shape: IndexId,
    axis: u64,
    span: Span,
) {
    let (Some(receiver_shape), Some(ids_shape)) = (
        tensor_shape_id(checker, receiver_ty),
        tensor_shape_id(checker, ids_ty),
    ) else {
        return;
    };
    let receiver_shape = checker.resolve_index(receiver_shape);
    let ids_shape = checker.resolve_index(ids_shape);
    let Some(mut dims) = TypeChecker::shape_dimensions(receiver_shape, checker.types) else {
        return;
    };
    let Ok(axis) = usize::try_from(axis) else {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::AxisReductionOutOfRange,
            span,
        );
        return;
    };
    if axis >= dims.len() {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::AxisReductionOutOfRange,
            span,
        );
        return;
    }
    let Some(ids) = TypeChecker::shape_dimensions(ids_shape, checker.types) else {
        return;
    };
    let [extent] = ids.as_slice() else {
        return;
    };
    dims[axis] = *extent;
    let result_shape = checker.resolve_index(result_shape);
    let result_is_scalar_form =
        !matches!(checker.types.get_index(result_shape), IndexExpr::Tuple(_))
            && TypeChecker::shape_dimensions(result_shape, checker.types).is_some();
    let shape = if result_is_scalar_form && dims.len() == 1 {
        dims[0]
    } else {
        checker.types.intern_index(IndexExpr::Tuple(dims))
    };
    checker.constrain_index_equal(result_shape, shape, span);
}

/// Constrain `result_shape` to the transpose of `receiver`'s shape.
///
/// For a rank-2 receiver [R, C], the result is [C, R]. For rank-1, it is
/// identity when represented as a tuple. For higher ranks the leading batch
/// axes stay verbatim and the trailing `[M, N]` pair swaps:
/// `[B…, M, N] → [B…, N, M]`. Non-tuple shapes leave the result unconstrained;
/// dimension holes within a tuple are retained. Glyph rank admission is separate.
fn constrain_transpose_result_shape(
    checker: &mut TypeChecker<'_>,
    receiver_shape: IndexId,
    result_shape: IndexId,
    span: Span,
) {
    let resolved = checker.resolve_index(receiver_shape);
    let receiver_tuple = if let IndexExpr::Tuple(dims) = checker.types.get_index(resolved) {
        dims.clone()
    } else {
        // Non-tuple forms establish no axis list to permute. Do not bind the fresh
        // result hole to a guessed rank; later constraints/finalization own it.
        return;
    };
    if receiver_tuple.len() < 2 {
        // There is no trailing pair at rank zero/one. Preserve shape identity here;
        // glyph-specific rejection is a separate admission gate, not this shape rule.
        checker.constrain_index_equal(result_shape, receiver_shape, span);
        return;
    }
    // Swap the trailing pair; the leading batch axes (if any) stay
    // verbatim — the batched transpose law.
    let rows = checker
        .types
        .get_index(receiver_tuple[receiver_tuple.len() - 2])
        .clone();
    let columns = checker
        .types
        .get_index(receiver_tuple[receiver_tuple.len() - 1])
        .clone();
    let rows_id = checker.types.intern_index(rows);
    let columns_id = checker.types.intern_index(columns);
    let mut result_dims = receiver_tuple[..receiver_tuple.len() - 2].to_vec();
    result_dims.push(columns_id);
    result_dims.push(rows_id);
    let result = checker.types.intern_index(IndexExpr::Tuple(result_dims));
    checker.constrain_index_equal(result_shape, result, span);
}

/// Pin `result_shape` to the broadcast merge of `receiver_ty` and `arg_ty` shapes.
///
/// Reuses the broadcast constraint solver; element strict-equality is already
/// enforced by the `TensorPeer` parameter resolution against the argument.
/// This is the named elementwise method path only; the numeric `+` glyph
/// enforces exact shape equality in `ops.rs` instead. Missing tensor shapes
/// leave the result unchanged; broadcast conflicts are diagnosed by the solver.
/// Success adds an equality from the result to the merged shape.
pub(super) fn constrain_elementwise_result_shape(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    arg_ty: TypeId,
    result_shape: IndexId,
    span: Span,
) {
    let Some(receiver_shape) = tensor_or_matrix_shape_id(checker, receiver_ty) else {
        return;
    };
    let Some(arg_shape) = tensor_or_matrix_shape_id(checker, arg_ty) else {
        return;
    };
    if let Some(merged) = checker.constrain_index_broadcast(receiver_shape, arg_shape, span) {
        checker.constrain_index_equal(result_shape, merged, span);
    }
}

/// Resolve a type and peel access markers, returning only a tensor's shape.
/// Matrix/vector families return `None`; this is not a general shaped-type query.
fn tensor_shape_id(checker: &mut TypeChecker<'_>, ty: TypeId) -> Option<IndexId> {
    let resolved = checker.resolve_inferred_type(ty);
    let resolved = checker.types.peel_access_marker(resolved).1;
    match checker.types.get(resolved) {
        Type::Tensor(_, shape) => Some(*shape),
        _ => None,
    }
}

/// Resolve a type and peel access markers, returning a tensor's or matrix's shape.
fn tensor_or_matrix_shape_id(checker: &mut TypeChecker<'_>, ty: TypeId) -> Option<IndexId> {
    let resolved = checker.resolve_inferred_type(ty);
    let resolved = checker.types.peel_access_marker(resolved).1;
    match checker.types.get(resolved) {
        Type::Tensor(_, shape) | Type::Matrix(_, shape) => Some(*shape),
        _ => None,
    }
}

/// Infer one target extent from a flat conversion source's known element count.
///
/// The caller supplies a tensor target's shape and an already-checked source.
/// Expression-only list literals and recorded binding lengths supply counts;
/// other expressions do nothing. Only one tuple-dimension hole can be solved.
/// Multiple holes, unknown factors, or a whole-shape hole remain for finalization;
/// product overflow or non-exact division emits an incompatible-index diagnostic.
pub(super) fn constrain_conversion_target_hole_from_flat_count(
    checker: &mut TypeChecker<'_>,
    flat_expr: &HirExpression,
    target_shape: IndexId,
    span: Span,
) {
    if let Some(count) = static_collection_length(checker, flat_expr) {
        infer_single_shape_hole_from_count(checker, target_shape, count, span);
    }
}

/// Refine a list-to-tensor target whose shape names a witnessed integer list.
///
/// First require an admitted list-to-tensor source/target pair. A target shape
/// naming an integer-list binding, directly or through a one-entry tuple, can use
/// that binding's recorded literal shape witness as authoritative extents. Scalar
/// integer bindings do not become shape lists. Returns `None` when inapplicable or
/// unwitnessed; the caller then retains the written target. No diagnostic or count
/// check is produced here, and an unwitnessed runtime value shape is not inferred.
pub(super) fn conversion_value_shape_target(
    checker: &mut TypeChecker<'_>,
    source_ty: TypeId,
    target: TypeId,
) -> Option<TypeId> {
    if crate::lista_tensor_conversio::validate_lista_to_tensor_source(
        checker.resolve_inferred_type(source_ty),
        checker.resolve_inferred_type(target),
        checker.types,
    )
    .is_err()
    {
        return None;
    }
    let resolved = checker.resolve_inferred_type(target);
    let Type::Tensor(elem, shape) = checker.types.get(resolved) else {
        return None;
    };
    let elem = *elem;
    let shape = checker.resolve_index(*shape);
    // The figura bracket always wraps a tuple, so the single-value form is
    // `Tuple([extent])`; a scalar extent keeps the scalar-extent reading.
    let shape = match checker.types.get_index(shape).clone() {
        IndexExpr::Tuple(dims) if dims.len() == 1 => checker.resolve_index(dims[0]),
        _ => shape,
    };
    let IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(def_id)) = checker.types.get_index(shape)
    else {
        return None;
    };
    let def_id = *def_id;
    // Only a list-typed binding is a value shape; a scalar extent keeps the
    // scalar-extent reading of the same index form.
    let binding = checker.lookup_binding(def_id)?;
    if binding.mutable
        || !crate::numeric_width::is_integer_index_vector(
            checker.types,
            checker.resolve_inferred_type(binding.ty),
        )
    {
        return None;
    }
    let witness = checker.const_values.shape_witnesses.get(&def_id).copied()?;
    Some(checker.types.tensor_with_shape(elem, witness))
}

/// Extract the requested shape, solve one hole from a known receiver count if
/// possible, then relate it to the result. Count equality for fully known shapes
/// is not checked here; failure to extract a shape leaves the result unchanged.
fn constrain_reshape_result_shape(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    result_shape: IndexId,
    shape_expr: &HirExpression,
    span: Span,
) {
    let Some(shape) = shape_list_index(checker, shape_expr) else {
        return;
    };
    if let Some(count) = static_tensor_element_count(checker, receiver_ty) {
        infer_single_shape_hole_from_count(checker, shape, count, span);
    }
    checker.constrain_index_equal(result_shape, shape, span);
}

/// Resolve one structural shape-list hole when the flat element count and all
/// other extents are statically known. Runtime constructors still validate the
/// final count; this contributes a static result shape only when the division
/// is unique and exact. No hole, multiple holes, an unknown factor, or a zero
/// known product leaves inference unchanged. Product overflow and a non-exact
/// quotient append an incompatible-index diagnostic without solving the hole.
fn infer_single_shape_hole_from_count(
    checker: &mut TypeChecker<'_>,
    shape: IndexId,
    element_count: u64,
    span: Span,
) {
    let shape = checker.resolve_index(shape);
    let IndexExpr::Tuple(dims) = checker.types.get_index(shape).clone() else {
        return;
    };
    let holes: Vec<_> = dims
        .iter()
        .enumerate()
        .filter_map(|(axis, dim)| {
            let resolved = checker.resolve_index(*dim);
            matches!(checker.types.get_index(resolved), IndexExpr::Infer(_)).then_some(axis)
        })
        .collect();
    let [hole_axis] = holes.as_slice() else {
        return;
    };
    let mut known_product = 1_u64;
    for (axis, dim) in dims.iter().enumerate() {
        if axis == *hole_axis {
            continue;
        }
        let resolved_dim = checker.resolve_index(*dim);
        let Ok(Some(extent)) = radix_types::evaluate_index_dimension(resolved_dim, checker.types)
        else {
            return;
        };
        let Some(product) = known_product.checked_mul(extent) else {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
                span,
            );
            return;
        };
        known_product = product;
    }
    if known_product == 0 {
        return;
    }
    if !element_count.is_multiple_of(known_product) {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
            span,
        );
        return;
    }
    let inferred = element_count / known_product;
    let inferred = checker.types.intern_index(IndexExpr::Literal(inferred));
    checker.constrain_index_equal(dims[*hole_axis], inferred, span);
}

/// Multiply evaluable tensor dimensions with checked `u64` arithmetic.
/// Unknown shapes, unevaluable dimensions, and overflow return `None`; an empty
/// shape tuple has the empty-product count one. This helper emits no diagnostics.
fn static_tensor_element_count(checker: &mut TypeChecker<'_>, ty: TypeId) -> Option<u64> {
    let shape = tensor_shape_id(checker, ty)?;
    let shape = checker.resolve_index(shape);
    let dims = match checker.types.get_index(shape).clone() {
        IndexExpr::Tuple(dims) => dims,
        IndexExpr::Literal(_) => vec![shape],
        _ => return None,
    };
    dims.into_iter().try_fold(1_u64, |count, dim| {
        let resolved_dim = checker.resolve_index(dim);
        let extent = radix_types::evaluate_index_dimension(resolved_dim, checker.types).ok()??;
        count.checked_mul(extent)
    })
}

/// Count expression-only list elements, or recover an immutable binding's recorded count.
/// Spread/inference elements and other expression forms have no static count here.
///
/// A mutable binding's entry is only its initializer's count: a later store or call may
/// have changed the live length, so it is never read, directly or by copying it into
/// another binding. An immutable binding gets an entry only from a literal or another
/// immutable binding, and deep `const` refuses writable sharing of that list, so its
/// count stays exact without any invalidation.
fn static_collection_length(checker: &TypeChecker<'_>, expr: &HirExpression) -> Option<u64> {
    match &expr.kind {
        HirExpressionKind::Array(elements)
            if elements
                .iter()
                .all(|element| matches!(element, HirArrayElement::Expr(_))) =>
        {
            u64::try_from(elements.len()).ok()
        }
        HirExpressionKind::Path(def_id) if !checker.path_binding_is_mutable(expr) => checker
            .const_values
            .static_collection_lengths
            .get(def_id)
            .copied(),
        _ => None,
    }
}

/// The evidence source behind an `InRange` classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InRangeEvidence {
    /// Every coordinate folded to a compile-time literal.
    Literal,
    /// At least one coordinate is a declared ranged cell proven in range by
    /// `index_containment`.
    DeclaredCell,
}

/// Whether one index component provably lies inside an exclusive extent.
#[derive(Debug, Clone, PartialEq, Eq)]
#[doc(hidden)]
pub enum Containment {
    /// The component provably stays in `[0, extent)`; the field records what
    /// proved it, so a declared-cell proof can keep an authored handler typed.
    Contained(ContainmentSource),
    /// The component provably leaves `[0, extent)`. For a literal `hi` carries
    /// the same value; for a symbolic range `hi` and `extent` may be `None`
    /// when the low end alone proves out-of-range (`lo < 0`).
    NotContained {
        lo: i128,
        hi: Option<i128>,
        extent: Option<u64>,
        source: ContainmentSource,
    },
    /// No static evidence; the ordinary runtime contract applies.
    Unknown,
}

/// What proved a `Contained` or `NotContained` verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub enum ContainmentSource {
    /// A compile-time folded integer value.
    Literal,
    /// The declared range of a ranged integer cell.
    DeclaredCell,
}

/// One folded literal against an exclusive extent: contained iff `0 ≼ value < extent`.
fn literal_containment(value: i128, extent: u64) -> Containment {
    if value >= 0 && u128::try_from(value).is_ok_and(|v| v < u128::from(extent)) {
        Containment::Contained(ContainmentSource::Literal)
    } else {
        Containment::NotContained {
            lo: value,
            hi: Some(value),
            extent: Some(extent),
            source: ContainmentSource::Literal,
        }
    }
}

/// Compare a declared cell interval with an exclusive extent by endpoint kind.
/// Inclusive literal ends against a literal extent decide numerically; a strict
/// axis high end is contained only by the identical axis with a nonnegative
/// literal low end. Any range with a negative literal low end (`lo < 0`) is
/// `NotContained`, even against a symbolic extent. Every other symbolic shape
/// is `Unknown`.
#[doc(hidden)]
pub fn declared_range_containment(range: &IntRange, extent: &BoundKey) -> Containment {
    let (Some(lo), Some(hi)) = (&range.lo, &range.hi) else {
        return Containment::Unknown;
    };
    if lo.strict {
        return Containment::Unknown;
    }
    match (&hi.key, hi.strict, extent) {
        (BoundKey::Const(hi_value), false, BoundKey::Const(extent_value)) => {
            let Ok(extent) = u64::try_from(*extent_value) else {
                return Containment::Unknown;
            };
            let BoundKey::Const(lo_value) = lo.key else {
                return Containment::Unknown;
            };
            if lo_value >= 0 && *hi_value < i128::from(extent) {
                Containment::Contained(ContainmentSource::DeclaredCell)
            } else {
                Containment::NotContained {
                    lo: lo_value,
                    hi: Some(*hi_value),
                    extent: Some(extent),
                    source: ContainmentSource::DeclaredCell,
                }
            }
        }
        (BoundKey::Axis(axis), true, BoundKey::Axis(extent_axis)) if axis == extent_axis => {
            let BoundKey::Const(lo_value) = lo.key else {
                return Containment::Unknown;
            };
            if lo_value >= 0 {
                Containment::Contained(ContainmentSource::DeclaredCell)
            } else {
                Containment::NotContained {
                    lo: lo_value,
                    hi: None,
                    extent: None,
                    source: ContainmentSource::DeclaredCell,
                }
            }
        }
        _ => {
            if let BoundKey::Const(lo_value) = lo.key
                && lo_value < 0
            {
                let hi_opt = match hi.key {
                    BoundKey::Const(h) if !hi.strict => Some(h),
                    _ => None,
                };
                return Containment::NotContained {
                    lo: lo_value,
                    hi: hi_opt,
                    extent: None,
                    source: ContainmentSource::DeclaredCell,
                };
            }
            Containment::Unknown
        }
    }
}

/// Read the containment evidence for one index component against one exclusive
/// extent, in a fixed order: a folded literal decides numerically (and a negative
/// literal is `NotContained` even against a symbolic extent); otherwise a
/// declared ranged cell decides by its endpoint kinds; anything else is
/// `Unknown`. This is the single reader of literal, window-end and ranged-cell
/// index evidence: `classify_static_index_range`, `component_proven` and
/// `warn_unproven_kernel_index` route through it, and no caller re-derives a
/// verdict this helper can give.
pub(super) fn index_containment(
    checker: &TypeChecker<'_>,
    component: &HirExpression,
    extent: &BoundKey,
) -> Containment {
    if let Some(value) = static_index_value(checker, component) {
        if let BoundKey::Const(extent_value) = extent
            && let Ok(extent) = u64::try_from(*extent_value)
        {
            return literal_containment(value, extent);
        }
        if value < 0 {
            return Containment::NotContained {
                lo: value,
                hi: Some(value),
                extent: None,
                source: ContainmentSource::Literal,
            };
        }
        return Containment::Unknown;
    }
    let HirExpressionKind::Path(def_id) = &component.kind else {
        return Containment::Unknown;
    };
    let Some(binding) = checker.lookup_binding(*def_id) else {
        return Containment::Unknown;
    };
    let Some(range) = checker.declared_cell_bounds(binding.ty) else {
        return Containment::Unknown;
    };
    declared_range_containment(&range, extent)
}

/// What the static coordinate comparison establishes, without emitting diagnostics.
///
/// This is not a general access-validity token: callers must establish index typing,
/// rank, and range validity separately. It carries no HIR access identity and does not
/// insert a runtime bounds-check-elimination proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum StaticIndexRange {
    /// No comparison result (for example a runtime index, symbolic extent, or rank mismatch).
    Unknown,
    /// All compared coordinates lie within their extents.
    ///
    /// A direct tensor range checks only start and effective last endpoint, not ordering
    /// or step validity. An empty coordinate/bound pair passes vacuously, including when
    /// the bound extractor returned no usable shape; this alone does not establish rank.
    /// The evidence field records what proved containment: folded literals, or a
    /// declared ranged cell whose range `index_containment` read.
    InRange { evidence: InRangeEvidence },
    /// A recognized coordinate or slice window contradicts a static bound.
    OutOfRange {
        /// Diagnostic coordinates; slices use start and effective last endpoint.
        indices: Vec<i128>,
        /// Exclusive upper bound of the failing axis, measured in elements.
        bound: u64,
        /// Zero-based receiver axis; the generic coordinate scan reports the first failure.
        axis: usize,
    },
    /// A declared ranged cell's static range is not contained in `0 ‥ bound`.
    RangeNotContained {
        /// Formatted inclusive range `lo…hi`.
        range: String,
        /// Exclusive upper bound of the failing axis as diagnostic text: a literal
        /// extent in elements, or the rendered symbolic axis term.
        bound: String,
        /// Zero-based receiver axis; the generic coordinate scan reports the first failure.
        axis: usize,
    },
}

/// Classify a tensor axis-zero slice against a literal receiver extent.
///
/// A proof requires literal start/end bounds, a known axis-zero extent, and (when
/// supplied) a positive literal step. Unknown evidence retains the ordinary
/// failable-call requirement; contradicted windows also retain that requirement
/// so a handler can receive the requested bounds instead of a static rejection.
pub(super) fn classify_static_tensor_slice(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    args: &[radix_hir::HirCallArg],
) -> StaticIndexRange {
    let resolved = checker.resolve_inferred_type(receiver_ty);
    let (_, payload) = checker.types.peel_access_marker(resolved);
    let Type::Tensor(_, shape) = checker.types.get(payload).clone() else {
        return StaticIndexRange::Unknown;
    };
    let Some(bound) = static_tensor_bounds(checker, shape).first().copied() else {
        return StaticIndexRange::Unknown;
    };
    let (Some(start_arg), Some(end_arg)) = (args.first(), args.get(1)) else {
        return StaticIndexRange::Unknown;
    };
    if args
        .get(2)
        .is_some_and(|arg| static_signed_number_literal(&arg.expr).is_none_or(|step| step <= 0))
    {
        return StaticIndexRange::Unknown;
    }
    let (Some(start), Some(end)) = (
        static_signed_number_literal(&start_arg.expr),
        static_signed_number_literal(&end_arg.expr),
    ) else {
        return StaticIndexRange::Unknown;
    };
    if start < 0 || start > end || u128::try_from(end).map_or(true, |end| end > u128::from(bound)) {
        return StaticIndexRange::OutOfRange {
            indices: vec![start, end],
            bound,
            axis: 0,
        };
    }
    StaticIndexRange::InRange {
        evidence: InRangeEvidence::Literal,
    }
}

/// One receiver axis extent as the static index classifier sees it.
///
/// A literal extent compares numerically. A symbolic extent compares by structural
/// identity through `index_containment` and keeps its rendered term for a diagnostic's
/// `bound` argument; the two are never interchangeable.
#[derive(Clone)]
enum AxisExtent {
    /// A folded literal extent, exclusive.
    Literal(u64),
    /// A nonliteral extent keyed for identity comparison, with its rendered term.
    Symbolic { key: BoundKey, text: String },
}

/// Extract one extent per tensor/matrix axis, keeping symbolic axes.
///
/// Resolves the outer shape only. Each axis becomes a literal extent, a symbolic key
/// with its rendered term, or `None` when the term has no comparable identity or a
/// symbolic axis has no interner to render. An empty vector means the shape has no
/// per-axis extents at all (a whole-shape hole, affine, or runtime term), which leaves
/// the caller's rank comparison unavailable.
fn static_tensor_axis_extents(
    checker: &mut TypeChecker<'_>,
    shape: IndexId,
) -> Vec<Option<AxisExtent>> {
    let shape = checker.resolve_index(shape);
    let dims = match checker.types.get_index(shape).clone() {
        IndexExpr::Tuple(dims) => dims,
        IndexExpr::Literal(_) => vec![shape],
        _ => return Vec::new(),
    };
    dims.into_iter()
        .map(|dim| {
            let dim = checker.resolve_index(dim);
            if let IndexExpr::Literal(value) = checker.types.get_index(dim) {
                return Some(AxisExtent::Literal(*value));
            }
            let key = super::flow_range::axis_bound(checker.types, &mut checker.index_infer, dim)?;
            match key {
                BoundKey::Const(value) => u64::try_from(value).ok().map(AxisExtent::Literal),
                key @ BoundKey::Axis(_) => {
                    let text = crate::shape::format_figura(dim, checker.types, checker.interner?);
                    Some(AxisExtent::Symbolic { key, text })
                }
                BoundKey::LiveLength { .. } | BoundKey::Binding(_) => None,
            }
        })
        .collect()
}

/// Render a `RangeNotContained` range as an inclusive `lo…hi` with `∞` for an open end.
fn format_contained_range(lo: i128, hi: Option<i128>) -> String {
    hi.map_or_else(|| format!("{lo}…∞"), |hi| format!("{lo}…{hi}"))
}

/// Classify constant coordinates against literal bounded-container or tensor extents.
///
/// Resolves the receiver and peels access markers. Scalar/coordinate-list indices
/// may fold expressions over recorded module constants or compile-time locals;
/// runtime bindings are excluded even if their current value is known. Unsupported
/// expressions and coordinate-rank mismatches yield `Unknown`, not a diagnostic.
/// Bounded-container capacities must resolve to literals. Tensor/matrix bounds keep
/// one extent per axis, literal or symbolic (`static_tensor_axis_extents`); an empty
/// coordinate list then compares equal in length to that unavailable bound list. A
/// symbolic extent compares by axis identity, so only a witness-ended declared cell
/// decides against it: a negative literal low end is `NotContained` whatever the
/// extent, while a positive one or any other shape stays `Unknown`. A folded literal
/// index against a symbolic extent also stays `Unknown` because the bound has no
/// numeric value for the out-of-bounds diagnostic. A bracket slot list on any
/// nonliteral extent stays `Unknown`: the slot-list checker owns that evidence.
///
/// A direct range is special-cased only for rank-one tensors: signed literal
/// endpoints are checked as start and exclusive-end-minus-one, inclusive end becomes
/// a saturating exclusive end, and ordering and step are ignored. `InRange` on that
/// path is not full slice validation. In particular, this endpoint test does not
/// treat an empty window specially. The function emits nothing; `intrinsics` uses
/// its result for failable-call admission, while bracket callers own error reporting.
pub(super) fn classify_static_index_range(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    index: &HirExpression,
) -> StaticIndexRange {
    let resolved = checker.resolve_inferred_type(receiver_ty);
    let (_, payload) = checker.types.peel_access_marker(resolved);
    let receiver = checker.types.get(payload).clone();
    let is_tensor = matches!(receiver, Type::Tensor(..));
    let is_bounded_text = matches!(
        receiver,
        Type::BoundedString { .. } | Type::BoundedAscii { .. }
    );
    let bounds = match receiver {
        Type::BoundedArray { capacity, .. }
        | Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity } => {
            let capacity = checker.resolve_index(capacity);
            let IndexExpr::Literal(value) = checker.types.get_index(capacity) else {
                return StaticIndexRange::Unknown;
            };
            vec![Some(AxisExtent::Literal(*value))]
        }
        Type::Bits(width) => {
            let Some(word_count) = width.word_count() else {
                return StaticIndexRange::Unknown;
            };
            vec![Some(AxisExtent::Literal(u64::from(word_count)))]
        }
        Type::Pages { count } => {
            let count = checker.resolve_index(count);
            let IndexExpr::Literal(value) = checker.types.get_index(count) else {
                return StaticIndexRange::Unknown;
            };
            let Some(blocks) = value.checked_mul(32) else {
                return StaticIndexRange::Unknown;
            };
            vec![Some(AxisExtent::Literal(blocks))]
        }
        Type::Tensor(_, shape) | Type::Matrix(_, shape) => {
            static_tensor_axis_extents(checker, shape)
        }
        _ => return StaticIndexRange::Unknown,
    };
    if (is_tensor || is_bounded_text)
        && let [Some(AxisExtent::Literal(bound))] = bounds.as_slice()
        && let HirExpressionKind::Range {
            start,
            end,
            step: _,
            kind,
            ..
        } = &index.kind
    {
        let Some(start) = static_signed_number_literal(start) else {
            return StaticIndexRange::Unknown;
        };
        let Some(end) = static_signed_number_literal(end) else {
            return StaticIndexRange::Unknown;
        };
        let bound = *bound;
        let end_eff = if *kind == HirRangeKind::Inclusive {
            end.saturating_add(1)
        } else {
            end
        };
        if is_bounded_text {
            let in_bounds =
                start >= 0 && start <= end_eff && i128::try_from(bound).is_ok_and(|b| end_eff <= b);
            if !in_bounds {
                return StaticIndexRange::OutOfRange {
                    indices: vec![start, end_eff],
                    bound,
                    axis: 0,
                };
            }
            return StaticIndexRange::InRange {
                evidence: InRangeEvidence::Literal,
            };
        }
        let last = end_eff.saturating_sub(1);
        let start_contained =
            matches!(literal_containment(start, bound), Containment::Contained(_));
        let last_contained = matches!(literal_containment(last, bound), Containment::Contained(_));
        if !start_contained || !last_contained {
            return StaticIndexRange::OutOfRange {
                indices: vec![start, last],
                bound,
                axis: 0,
            };
        }
        return StaticIndexRange::InRange {
            evidence: InRangeEvidence::Literal,
        };
    }
    let components: Option<Vec<&HirExpression>> = match &index.kind {
        HirExpressionKind::Array(elements) => elements
            .iter()
            .map(|element| match element {
                HirArrayElement::Expr(inner) => Some(inner),
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => None,
            })
            .collect(),
        _ => Some(vec![index]),
    };
    let Some(components) = components else {
        return StaticIndexRange::Unknown;
    };
    if components.len() != bounds.len() {
        return StaticIndexRange::Unknown;
    }
    // `static_index_values` supplies the full literal coordinate list when every
    // component is static; when a single literal component misses beside a
    // ranged cell or runtime coordinate, report that failing literal component
    // rather than folding the whole multi-axis index to `Unknown`.
    let values = static_index_values(checker, index);
    // A bracket slot list (`[[…]]`) routes through the slot-list checker, which owns
    // its own literal-only bounds. Keep this reader's all-literal-or-`Unknown` answer
    // for it so a symbolic axis never replaces that path's advisory warning with a
    // verdict only the direct-coordinate path reports.
    if matches!(index.kind, HirExpressionKind::Array(_))
        && bounds
            .iter()
            .any(|extent| !matches!(extent, Some(AxisExtent::Literal(_))))
    {
        return StaticIndexRange::Unknown;
    }
    let mut cell_proven = false;
    let mut saw_unknown = false;
    for (axis, (component, extent)) in components.iter().zip(bounds.iter()).enumerate() {
        let Some(extent) = extent else {
            saw_unknown = true;
            continue;
        };
        let key = match extent {
            AxisExtent::Literal(bound) => BoundKey::Const(i128::from(*bound)),
            AxisExtent::Symbolic { key, .. } => key.clone(),
        };
        match index_containment(checker, component, &key) {
            Containment::Contained(source) => {
                cell_proven |= source == ContainmentSource::DeclaredCell;
            }
            Containment::NotContained { lo, hi, source, .. } => match extent {
                AxisExtent::Literal(bound) => {
                    if let Some(indices) = values {
                        return StaticIndexRange::OutOfRange {
                            indices,
                            bound: *bound,
                            axis,
                        };
                    }
                    if source == ContainmentSource::Literal {
                        return StaticIndexRange::OutOfRange {
                            indices: vec![lo],
                            bound: *bound,
                            axis,
                        };
                    }
                    return StaticIndexRange::RangeNotContained {
                        range: format_contained_range(lo, hi),
                        bound: bound.to_string(),
                        axis,
                    };
                }
                // A symbolic extent has no numeric value for the bounds diagnostic, so
                // only a declared cell's named range is reported; a folded literal index
                // stays `Unknown` and keeps the ordinary runtime contract.
                AxisExtent::Symbolic { text, .. } => {
                    if source != ContainmentSource::DeclaredCell {
                        saw_unknown = true;
                        continue;
                    }
                    return StaticIndexRange::RangeNotContained {
                        range: format_contained_range(lo, hi),
                        bound: text.clone(),
                        axis,
                    };
                }
            },
            Containment::Unknown => {
                saw_unknown = true;
            }
        }
    }
    if saw_unknown {
        return StaticIndexRange::Unknown;
    }
    StaticIndexRange::InRange {
        evidence: if cell_proven {
            InRangeEvidence::DeclaredCell
        } else {
            InRangeEvidence::Literal
        },
    }
}

/// Append one incompatible-operand diagnostic for an `OutOfRange` or `RangeNotContained` proof.
///
/// Uses the index expression's span and named `index`/`range`, `bound`, and zero-based
/// `axis` arguments. `Unknown` and `InRange` are silent; the expression is not
/// rechecked and the range must describe this receiver/index pair.
pub(super) fn report_static_index_oob(
    checker: &mut TypeChecker<'_>,
    index: &HirExpression,
    range: &StaticIndexRange,
) {
    match range {
        StaticIndexRange::OutOfRange {
            indices,
            bound,
            axis,
        } => {
            checker.invalid_operand_types_with_args(
                radix_diagnostics::DiagnosticId::IndexProvablyOutOfBounds,
                index.span,
                &[
                    ("index", format_static_index(indices)),
                    ("bound", bound.to_string()),
                    ("axis", axis.to_string()),
                ],
            );
        }
        StaticIndexRange::RangeNotContained { range, bound, axis } => {
            checker.invalid_operand_types_with_args(
                radix_diagnostics::DiagnosticId::IndexRangeNotContained,
                index.span,
                &[
                    ("range", range.clone()),
                    ("bound", bound.clone()),
                    ("axis", axis.to_string()),
                ],
            );
        }
        StaticIndexRange::Unknown | StaticIndexRange::InRange { .. } => {}
    }
}

/// Classify and report a constant index contradicting a literal static bound.
///
/// Assumes ordinary index typing has already been handled. Unknown evidence is
/// silent; any proven failure uses the index span. Does not change the expression's
/// type or return an error sentinel, so callers must retain checker diagnostics.
pub(super) fn reject_static_bounded_index_oob(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    index: &HirExpression,
) {
    let range = classify_static_index_range(checker, receiver_ty, index);
    report_static_index_oob(checker, index, &range);
}

/// Diagnose a constant leading-axis tensor index without treating it as a
/// complete coordinate. Matrices and coordinate-list indices use their own rules.
pub(super) fn reject_tensor_leading_index_oob(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    index: &HirExpression,
) {
    let resolved = checker.resolve_inferred_type(receiver_ty);
    let (_, payload) = checker.types.peel_access_marker(resolved);
    let Type::Tensor(_, shape) = checker.types.get(payload).clone() else {
        return;
    };
    let shape = checker.resolve_index(shape);
    let IndexExpr::Tuple(dims) = checker.types.get_index(shape).clone() else {
        return;
    };
    if dims.len() < 2 {
        return;
    }
    let Some(value) = crate::passes::const_int_value(index) else {
        return;
    };
    let first = checker.resolve_index(dims[0]);
    let IndexExpr::Literal(bound) = checker.types.get_index(first) else {
        return;
    };
    let bound = *bound;
    if value < 0 || u128::try_from(value).map_or(true, |n| n >= u128::from(bound)) {
        report_static_index_oob(
            checker,
            index,
            &StaticIndexRange::OutOfRange {
                indices: vec![value],
                bound,
                axis: 0,
            },
        );
    }
}

/// Check one bracket index expression at the tensor index boundary.
///
/// Exact host arithmetic over index operands widens past `i64` (for example
/// `j + 1` is `signed[128]`), but a bracket slot is an `i64` position. A computed
/// wide signed result is narrowed with the same checked store a narrow assignment
/// uses, so the slot keeps the index type the boundary admits while an overflowing
/// value still traps at runtime. A range binder derived from computed bounds
/// has the same widened type and uses the same checked store; unrelated wide
/// variables remain invalid. An already-admitted index scalar is unchanged.
pub(super) fn check_index_scalar_expr(
    checker: &mut TypeChecker<'_>,
    expr: &mut HirExpression,
) -> TypeId {
    let ty = checker.check_expr(expr);
    let resolved = checker.resolve_inferred_type(ty);
    if checker.is_index_scalar(resolved) {
        return ty;
    }
    let computed = matches!(
        &expr.kind,
        HirExpressionKind::Binary(..) | HirExpressionKind::Unary(..)
    ) || matches!(&expr.kind, HirExpressionKind::Path(id) if checker.loop_facts.computed_range_binders.contains(id));
    if computed
        && matches!(
            checker.types.get(resolved),
            Type::SizedNumeric(Primitive::Int, width) if width.is_signed_int() && width.is_wide_int()
        )
    {
        let number = checker.number_type();
        return checker.wrap_implicit_store(
            expr,
            ty,
            number,
            StoreSite::new(HirStoreKind::Element),
        );
    }
    ty
}

/// Check a two-axis matrix bracket list whose range slots retain their axes.
/// Integer slots select coordinates; two ranges produce a matrix block, while
/// one range produces a row or column vector.
///
/// `access` supplies the matrix element and shape and routes lists with a range
/// or invalid non-expression slot here. Exactly two expression slots and at least one
/// range are the intended entry form; two scalar slots use the ordinary index checker.
/// This helper checks slot types and annotates the list with capacity two before
/// returning, except on an early structural rejection.
///
/// Retained lengths require signed literal endpoints and positive literal/default
/// steps. Bounds checks additionally require `literal_matrix_shape` to read both raw
/// axes as literals fitting `u8`; no shape substitution is performed here. A retained
/// length can therefore be computed even when receiver bounds are unavailable.
/// Proven bounds failures and missing retained extents return `error_type`; scalar-type
/// diagnostics can coexist with a computed result. `_receiver_ty` is unused.
pub(super) fn check_matrix_bracket_slot_list_index(
    checker: &mut TypeChecker<'_>,
    _receiver_ty: TypeId,
    elem: TypeId,
    shape: IndexId,
    index: &mut HirExpression,
) -> TypeId {
    let HirExpressionKind::Array(elements) = &mut index.kind else {
        return checker.error_type;
    };
    if elements.len() != 2
        || elements.iter().any(|element| {
            matches!(
                element,
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_)
            )
        })
    {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
            index.span,
        );
        return checker.error_type;
    }

    let matrix_bounds = crate::literal_matrix_shape(shape, checker.types)
        .map(|(rows, columns)| [u64::from(rows), u64::from(columns)]);
    let mut range_axes = [false; 2];
    let mut kept_extents = [None; 2];
    let mut missing_static_bounds = false;
    let mut static_oob = Vec::new();
    let mut index_elem_ty: Option<TypeId> = None;

    for (axis, element) in elements.iter_mut().enumerate() {
        // Non-expression slots were rejected above with the tensor-index
        // diagnostic, so they carry no axis to check here.
        let HirArrayElement::Expr(slot) = element else {
            continue;
        };
        if let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &mut slot.kind
        {
            range_axes[axis] = true;
            let range_kind = *kind;
            for part in [start.as_mut(), end.as_mut()] {
                let ty = check_index_scalar_expr(checker, part);
                index_elem_ty = Some(match index_elem_ty {
                    None => ty,
                    Some(existing) => checker.array_common_type(existing, ty, part.span),
                });
                if !checker.is_index_scalar(checker.resolve_inferred_type(ty)) {
                    checker.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::TensorBracketSlotIntegerOrRange,
                        part.span,
                    );
                }
            }
            if let Some(step_expr) = step {
                let step_ty = checker.with_intervallum_direct_step(|tc| tc.check_expr(step_expr));
                if !checker.is_index_scalar(checker.resolve_inferred_type(step_ty)) {
                    checker.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::TensorBracketSlotIntegerOrRange,
                        step_expr.span,
                    );
                }
            }

            // Range coordinates are also encoded as u8 in lowering. For a nonempty
            // ascending range with a positive step, first/last enumerated coordinates cover all.
            if let (Some(range_start), Some(range_end)) = (
                super::integer_range::const_int_value(start),
                super::integer_range::const_int_value(end),
            ) {
                let range_step = step
                    .as_deref()
                    .map_or(Some(1), super::integer_range::const_int_value);
                if let Some(range_step) = range_step.filter(|value| *value > 0) {
                    let nonempty = if range_kind == HirRangeKind::Inclusive {
                        range_start <= range_end
                    } else {
                        range_start < range_end
                    };
                    if nonempty
                        && let Some(last) = range_end
                            .checked_sub(i128::from(range_kind != HirRangeKind::Inclusive))
                            .and_then(|limit| limit.checked_sub(range_start))
                            .map(|distance| (distance / range_step) * range_step)
                            .and_then(|offset| range_start.checked_add(offset))
                        && (u8::try_from(range_start).is_err() || u8::try_from(last).is_err())
                    {
                        checker.invalid_operand_types_with_args(
                            radix_diagnostics::DiagnosticId::MatrixBracketCoordinateUnrepresentable,
                            slot.span,
                            &[(
                                "issue",
                                "matrix_bracket_coordinate_unrepresentable".to_owned(),
                            )],
                        );
                    }
                }
            }
            let static_step = step
                .as_deref()
                .map_or(Some(1), static_signed_number_literal);
            let literal_window = static_signed_number_literal(start)
                .zip(static_signed_number_literal(end))
                .zip(static_step);
            let Some(((start_value, end_value), step_value)) = literal_window else {
                missing_static_bounds = true;
                continue;
            };
            let Some(end_eff) = (if range_kind == HirRangeKind::Inclusive {
                end_value.checked_add(1)
            } else {
                Some(end_value)
            }) else {
                missing_static_bounds = true;
                continue;
            };

            if let Some(bound) = matrix_bounds.map(|bounds| bounds[axis]) {
                if start_value < 0
                    || end_eff < 0
                    || start_value > end_eff
                    || u128::try_from(end_eff).map_or(true, |end| end > u128::from(bound))
                    || step_value <= 0
                {
                    static_oob.push((vec![start_value, end_eff.saturating_sub(1)], bound, axis));
                }
            } else if step_value <= 0 {
                missing_static_bounds = true;
            }

            if step_value > 0
                && start_value <= end_eff
                && let Some(distance) = end_eff.checked_sub(start_value)
            {
                let extent = distance / step_value + i128::from(distance % step_value != 0);
                if let Ok(extent) = u64::try_from(extent) {
                    kept_extents[axis] =
                        Some(checker.types.intern_index(IndexExpr::Literal(extent)));
                }
            }
        } else {
            let slot_ty = check_index_scalar_expr(checker, slot);
            index_elem_ty = Some(match index_elem_ty {
                None => slot_ty,
                Some(existing) => checker.array_common_type(existing, slot_ty, slot.span),
            });
            if !checker.is_index_scalar(checker.resolve_inferred_type(slot_ty)) {
                checker.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorBracketSlotIntegerOrRange,
                    slot.span,
                );
            }
            // MatrixCell projections encode coordinates as u8, even when a generic
            // matrix shape has not yet supplied a bound for this axis.
            if let Some(value) = super::integer_range::const_int_value(slot)
                && u8::try_from(value).is_err()
            {
                checker.invalid_operand_types_with_args(
                    radix_diagnostics::DiagnosticId::MatrixBracketCoordinateUnrepresentable,
                    slot.span,
                    &[(
                        "issue",
                        "matrix_bracket_coordinate_unrepresentable".to_owned(),
                    )],
                );
            }
            if let (Some(bounds), Some(value)) = (matrix_bounds, static_signed_number_literal(slot))
                && (value < 0
                    || u128::try_from(value)
                        .map_or(true, |value| value >= u128::from(bounds[axis])))
            {
                static_oob.push((vec![value], bounds[axis], axis));
            }
        }
    }

    let has_static_oob = !static_oob.is_empty();
    for (indices, bound, axis) in static_oob {
        report_static_index_oob(
            checker,
            index,
            &StaticIndexRange::OutOfRange {
                indices,
                bound,
                axis,
            },
        );
    }
    // The bracket list lowers as a single coordinate list; retain its typed
    // list annotation even though range expressions are handled axis-wise.
    let index_elem = index_elem_ty.unwrap_or_else(|| checker.types.primitive(Primitive::Int));
    let capacity = checker.types.intern_index(IndexExpr::Literal(2));
    index.ty = Some(checker.types.bounded_array(index_elem, capacity));

    if missing_static_bounds {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::BracketRangeStaticBoundsRequired,
            index.span,
        );
        return checker.error_type;
    }
    if has_static_oob {
        return checker.error_type;
    }
    if range_axes[0] && range_axes[1] {
        let (Some(rows), Some(columns)) = (kept_extents[0], kept_extents[1]) else {
            checker.invalid_operand_types(
                radix_diagnostics::DiagnosticId::BracketRangeStaticBoundsRequired,
                index.span,
            );
            return checker.error_type;
        };
        let result_shape = checker
            .types
            .intern_index(IndexExpr::Tuple(vec![rows, columns]));
        checker.types.matrix_with_shape(elem, result_shape)
    } else if range_axes[0] {
        let Some(width) = kept_extents[0] else {
            checker.invalid_operand_types(
                radix_diagnostics::DiagnosticId::BracketRangeStaticBoundsRequired,
                index.span,
            );
            return checker.error_type;
        };
        checker.types.vector_with_width(elem, width)
    } else {
        let Some(width) = kept_extents[1] else {
            checker.invalid_operand_types(
                radix_diagnostics::DiagnosticId::BracketRangeStaticBoundsRequired,
                index.span,
            );
            return checker.error_type;
        };
        checker.types.vector_with_width(elem, width)
    }
}

/// Check a bracket list whose elements independently retain or drop tensor axes.
/// Integer slots select coordinates; range slots slice and retain their axis.
///
/// The caller supplies the tensor's element and shape; this function checks slot
/// expressions and sets the coordinate list's bounded-array type. A known tuple
/// rank must match the slot count. Spreads, holes, or rank mismatch diagnose and
/// recover with a fresh tensor shape before checking individual slots.
///
/// All-scalar slots return `elem`. Retained ranges produce an axis-ordered tensor
/// shape only when both the entire receiver bound list and each retained range are
/// literal; one unavailable bound discards all static bounds, not merely that axis.
/// Otherwise the result has a fresh whole-shape hole, not a tuple of per-axis holes.
/// Slot bounds use signed literals rather than the generic constant-expression folder.
/// Proven bounds failures append errors but do not force an error-type return, so
/// diagnostics remain authoritative even when a concrete result shape is available.
pub(super) fn check_tensor_bracket_slot_list_index(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    elem: TypeId,
    shape: IndexId,
    index: &mut HirExpression,
) -> TypeId {
    let HirExpressionKind::Array(elements) = &mut index.kind else {
        return tensor_with_fresh_shape(checker, elem);
    };
    if elements.iter().any(|element| {
        matches!(
            element,
            HirArrayElement::Spread(_) | HirArrayElement::Infer(_)
        )
    }) {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
            index.span,
        );
        return tensor_with_fresh_shape(checker, elem);
    }

    let slots_len = elements.len();
    let resolved_shape = checker.resolve_index(shape);
    if matches!(
        checker.types.get_index(resolved_shape),
        IndexExpr::Tuple(dims) if dims.len() != slots_len
    ) {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
            index.span,
        );
        return tensor_with_fresh_shape(checker, elem);
    }

    let static_bounds = static_tensor_bounds(checker, shape);
    let axis_bounds = checker.axis_bounds(shape);
    let mut ranged_oob = Vec::new();
    let mut has_range = false;
    let mut all_kept_extents_static = true;
    let mut kept_extents = Vec::new();
    let mut static_oob = Vec::new();
    let mut index_elem_ty: Option<TypeId> = None;
    for (axis, element) in elements.iter_mut().enumerate() {
        let HirArrayElement::Expr(slot) = element else {
            continue;
        };
        if let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &mut slot.kind
        {
            has_range = true;
            let range_kind = *kind;
            for part in [start.as_mut(), end.as_mut()] {
                let ty = check_index_scalar_expr(checker, part);
                index_elem_ty = Some(match index_elem_ty {
                    None => ty,
                    Some(existing) => checker.array_common_type(existing, ty, part.span),
                });
                if !checker.is_index_scalar(checker.resolve_inferred_type(ty)) {
                    checker.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::TensorBracketSlotIntegerOrRange,
                        part.span,
                    );
                }
            }
            if let Some(step_expr) = step {
                let step_ty = checker.with_intervallum_direct_step(|tc| tc.check_expr(step_expr));
                if !checker.is_index_scalar(checker.resolve_inferred_type(step_ty)) {
                    checker.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::TensorBracketSlotIntegerOrRange,
                        step_expr.span,
                    );
                }
            }

            let static_step = step
                .as_deref()
                .map_or(Some(1), static_signed_number_literal);
            let literal_window = static_signed_number_literal(start)
                .zip(static_signed_number_literal(end))
                .zip(static_step);
            if let (Some(bound), Some(((start_value, end_value), step_value))) =
                (static_bounds.get(axis).copied(), literal_window)
            {
                let end_eff = if range_kind == HirRangeKind::Inclusive {
                    end_value.checked_add(1)
                } else {
                    Some(end_value)
                };
                if let Some(end_eff) = end_eff {
                    let out_of_range = start_value < 0
                        || end_eff < 0
                        || start_value > end_eff
                        || u128::try_from(end_eff).map_or(true, |end| end > u128::from(bound))
                        || step_value <= 0;
                    if out_of_range {
                        static_oob.push((
                            vec![start_value, end_eff.saturating_sub(1)],
                            bound,
                            axis,
                        ));
                    }
                    if step_value > 0
                        && start_value <= end_eff
                        && let Some(distance) = end_eff.checked_sub(start_value)
                    {
                        let extent = distance / step_value + i128::from(distance % step_value != 0);
                        if let Ok(extent) = u64::try_from(extent) {
                            kept_extents
                                .push(checker.types.intern_index(IndexExpr::Literal(extent)));
                        } else {
                            all_kept_extents_static = false;
                        }
                    } else {
                        all_kept_extents_static = false;
                    }
                } else {
                    static_oob.push((vec![start_value, end_value], bound, axis));
                    all_kept_extents_static = false;
                }
            } else {
                all_kept_extents_static = false;
            }
        } else {
            let slot_ty = check_index_scalar_expr(checker, slot);
            index_elem_ty = Some(match index_elem_ty {
                None => slot_ty,
                Some(existing) => checker.array_common_type(existing, slot_ty, slot.span),
            });
            if !checker.is_index_scalar(checker.resolve_inferred_type(slot_ty)) {
                checker.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::TensorBracketSlotIntegerOrRange,
                    slot.span,
                );
            }
            if let Some(Some(bound)) = axis_bounds.as_ref().and_then(|bounds| bounds.get(axis))
                && let Containment::NotContained {
                    lo,
                    hi,
                    source: ContainmentSource::DeclaredCell,
                    ..
                } = index_containment(checker, slot, bound)
            {
                let range = hi.map_or_else(|| format!("{lo}…∞"), |hi| format!("{lo}…{hi}"));
                let bound = match bound {
                    BoundKey::Const(value) => value.to_string(),
                    BoundKey::Axis(AxisIdentity::Param(name)) => checker
                        .interner
                        .map_or_else(|| "symbolic".to_string(), |i| i.resolve(*name).to_string()),
                    _ => "symbolic".to_string(),
                };
                ranged_oob.push(StaticIndexRange::RangeNotContained { range, bound, axis });
            }
            if let (Some(bound), Some(value)) = (
                static_bounds.get(axis).copied(),
                static_signed_number_literal(slot),
            ) && (value < 0 || u128::try_from(value).map_or(true, |v| v >= u128::from(bound)))
            {
                static_oob.push((vec![value], bound, axis));
            }
        }
    }

    for (indices, bound, axis) in static_oob {
        report_static_index_oob(
            checker,
            index,
            &StaticIndexRange::OutOfRange {
                indices,
                bound,
                axis,
            },
        );
    }
    for range in ranged_oob {
        report_static_index_oob(checker, index, &range);
    }
    if has_range && checker.body.posture.is_nucleum_entry() {
        check_kernel_slice_slots(checker, shape, index);
    }
    // Slot-wise checking bypasses the ordinary array-literal checker, but MIR still
    // consumes this bracket list as one `lista` value. Preserve a list annotation from
    // scalar slots and range endpoints; steps are checked independently above. The
    // empty list has no such element evidence, so use the integer-index scalar then.
    let index_elem = index_elem_ty.unwrap_or_else(|| checker.types.primitive(Primitive::Int));
    let capacity = checker
        .types
        .intern_index(IndexExpr::Literal(slots_len as u64));
    index.ty = Some(checker.types.bounded_array(index_elem, capacity));
    if !has_range {
        warn_unproven_kernel_index(checker, receiver_ty, index);
        return elem;
    }
    if all_kept_extents_static && !kept_extents.is_empty() {
        let result_shape = checker.types.intern_index(IndexExpr::Tuple(kept_extents));
        return checker.types.tensor_with_shape(elem, result_shape);
    }
    // WHY: dynamic range bounds leave the retained axes' extents unknown;
    // preserve the tensor family with a fresh shape hole rather than guessing.
    tensor_with_fresh_shape(checker, elem)
}

/// Literal bounds of a tensor shape, or `None` when any axis is not literal.
fn static_shape_bounds(checker: &mut TypeChecker<'_>, shape: IndexId) -> Option<Vec<u64>> {
    let shape = checker.resolve_index(shape);
    match checker.types.get_index(shape).clone() {
        IndexExpr::Literal(value) => Some(vec![value]),
        IndexExpr::Tuple(dims) => dims
            .into_iter()
            .map(|dim| match checker.types.get_index(dim) {
                IndexExpr::Literal(value) => Some(*value),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// Whether a bracket index contains a range slot.
fn index_contains_range(index: &HirExpression) -> bool {
    match &index.kind {
        HirExpressionKind::Range { .. } => true,
        HirExpressionKind::Array(elements) => elements.iter().any(|element| {
            matches!(
                element,
                HirArrayElement::Expr(expr)
                    if matches!(expr.kind, HirExpressionKind::Range { ..})
            )
        }),
        _ => false,
    }
}

/// Whether every component of a bracket index is a compile-time value.
fn index_is_all_static(checker: &TypeChecker<'_>, index: &HirExpression) -> bool {
    static_index_values(checker, index).is_some()
}

/// Whether a literal window can be represented by the kernel slice lowering view.
fn kernel_slice_window_admitted(
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
) -> bool {
    static_signed_number_literal(start)
        .and_then(|value| i64::try_from(value).ok())
        .is_some()
        && static_signed_number_literal(end).is_some()
        && step.is_none_or(|step| {
            static_signed_number_literal(step)
                .and_then(|value| i64::try_from(value).ok())
                .is_some_and(|value| value > 0)
        })
}

/// Whether a kernel range bracket is fully proven: every base axis has a
/// literal extent, every kept slot has literal bounds and step, and every
/// dropped slot is a literal or proven against its own axis.
fn kernel_slice_index_admitted(
    checker: &mut TypeChecker<'_>,
    shape: IndexId,
    index: &HirExpression,
) -> bool {
    let HirExpressionKind::Array(slots) = &index.kind else {
        return false;
    };
    let Some(bounds) = static_shape_bounds(checker, shape) else {
        return false;
    };
    if slots.len() != bounds.len() {
        return false;
    }
    let axis_bounds = checker.axis_bounds(shape);
    for (axis, slot) in slots.iter().enumerate() {
        let HirArrayElement::Expr(slot) = slot else {
            return false;
        };
        match &slot.kind {
            HirExpressionKind::Range {
                start, end, step, ..
            } => {
                if !kernel_slice_window_admitted(start, end, step.as_deref()) {
                    return false;
                }
            }
            _ => {
                if static_signed_number_literal(slot).is_some() {
                    continue;
                }
                let Some(Some(bound)) = axis_bounds.as_ref().and_then(|bounds| bounds.get(axis))
                else {
                    return false;
                };
                if !checker.component_proven(slot, bound) {
                    return false;
                }
            }
        }
    }
    true
}

/// Report the first unproven part of a kernel range bracket.
fn check_kernel_slice_slots(checker: &mut TypeChecker<'_>, shape: IndexId, index: &HirExpression) {
    let HirExpressionKind::Array(slots) = &index.kind else {
        return;
    };
    let Some(bounds) = static_shape_bounds(checker, shape) else {
        checker.error_id_with_args(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::KernelSliceUnprovenTypeMismatch,
            index.span,
            &[("slot", "base axis".to_owned())],
        );
        return;
    };
    let axis_bounds = checker.axis_bounds(shape);
    for (axis, slot) in slots.iter().enumerate() {
        let HirArrayElement::Expr(slot) = slot else {
            checker.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::KernelSliceUnprovenTypeMismatch,
                index.span,
                &[("slot", format!("slot {axis}"))],
            );
            return;
        };
        let proven = match &slot.kind {
            HirExpressionKind::Range {
                start, end, step, ..
            } => kernel_slice_window_admitted(start, end, step.as_deref()),
            _ => {
                static_signed_number_literal(slot).is_some()
                    || axis_bounds
                        .as_ref()
                        .and_then(|bounds| bounds.get(axis))
                        .and_then(Option::as_ref)
                        .is_some_and(|bound| checker.component_proven(slot, bound))
            }
        };
        if !proven {
            checker.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::KernelSliceUnprovenTypeMismatch,
                slot.span,
                &[("slot", format!("slot {axis}"))],
            );
            return;
        }
    }
    if slots.len() != bounds.len() {
        checker.error_id_with_args(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::KernelSliceUnprovenTypeMismatch,
            index.span,
            &[("slot", "base rank".to_owned())],
        );
    }
}

/// Record a kernel-local binding whose initializer is an admitted tensor range
/// bracket. A `mut` binding or an unadmitted shape is refused by name.
pub(super) fn record_kernel_slice_binding(
    checker: &mut TypeChecker<'_>,
    def_id: DefId,
    mutable: bool,
    init: Option<&HirExpression>,
) {
    if !checker.body.posture.is_nucleum_entry() {
        return;
    }
    let Some(init) = init else {
        return;
    };
    let HirExpressionKind::Index(base, index) = &init.kind else {
        return;
    };
    if !index_contains_range(index) {
        return;
    }
    let Some(base_ty) = base.ty else {
        return;
    };
    if !crate::tensor_bracket::is_coordinate_bracket_receiver(checker.types, base_ty) {
        return;
    }
    if mutable {
        checker.error_id_with_args(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::KernelSliceUnprovenTypeMismatch,
            init.span,
            &[("slot", "mut binding".to_owned())],
        );
        return;
    }
    let Some(shape) = tensor_shape_of_type(checker, base_ty) else {
        return;
    };
    if kernel_slice_index_admitted(checker, shape, index) {
        checker.access_state.kernel_slice_bindings.insert(def_id);
    }
}

/// The tensor shape of a receiver type after peeling access markers.
fn tensor_shape_of_type(checker: &mut TypeChecker<'_>, ty: TypeId) -> Option<IndexId> {
    let resolved = checker.resolve_inferred_type(ty);
    let (_, payload) = checker.types.peel_access_marker(resolved);
    match checker.types.get(payload) {
        Type::Tensor(_, shape) => Some(*shape),
        _ => None,
    }
}

/// Require an access through a kernel slice binding to be a proven element read
/// or store. Every other use of the binding is refused by name.
pub(super) fn check_kernel_slice_access(
    checker: &mut TypeChecker<'_>,
    object: &HirExpression,
    index: &HirExpression,
) {
    let HirExpressionKind::Path(def_id) = &object.kind else {
        return;
    };
    if !checker.access_state.kernel_slice_bindings.contains(def_id) {
        return;
    }
    if index_contains_range(index) {
        checker.error_id_with_args(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::KernelSliceUnprovenTypeMismatch,
            index.span,
            &[("slot", "re-slice".to_owned())],
        );
        return;
    }
    if index_is_all_static(checker, index) || checker.kernel_slice_access_proven(object, index) {
        return;
    }
    checker.error_id_with_args(
        SemanticErrorKind::TypeMismatch,
        radix_diagnostics::DiagnosticId::KernelSliceUnprovenTypeMismatch,
        index.span,
        &[("slot", "access".to_owned())],
    );
}

/// Check a direct rank-one tensor range, retaining the tensor family.
///
/// The caller supplies a tensor receiver's element and shape. A known tuple rank
/// other than one is diagnosed; an unknown rank proceeds without guessing. Bounds
/// and an optional step must type as integer scalars. Literal unsigned endpoints,
/// a literal/default step, and a literal receiver extent can determine the output
/// length; otherwise recovery returns a fresh shape hole. Static endpoint checking
/// runs independently of length inference and may emit an out-of-bounds error
/// without changing the returned tensor type. Non-range input also returns a fresh
/// shape without a new diagnostic; `access` normally guarantees the range form.
pub(super) fn check_tensor_bracket_range_index(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    elem: TypeId,
    shape: IndexId,
    index: &mut HirExpression,
) -> TypeId {
    let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &mut index.kind
    else {
        return tensor_with_fresh_shape(checker, elem);
    };
    let range_kind = *kind;
    // WHY: a scalar range indexes one axis, so a statically-known rank other
    // than one is the same rank decline a scalar index reports. A bare
    // `Literal` shape is rank 1; anything else (param, runtime, hole) is an
    // unknown rank and proceeds rather than guessing.
    let resolved_shape = checker.resolve_index(shape);
    if matches!(
        checker.types.get_index(resolved_shape),
        IndexExpr::Tuple(dims) if dims.len() != 1
    ) {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorScalarIndexRank,
            index.span,
        );
        return tensor_with_fresh_shape(checker, elem);
    }
    let start_ty = checker.check_expr(start);
    let start_ty = checker.resolve_inferred_type(start_ty);
    if !checker.is_index_scalar(start_ty) {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorBracketIndexIntegerOrList,
            start.span,
        );
    }
    let end_ty = checker.check_expr(end);
    let end_ty = checker.resolve_inferred_type(end_ty);
    if !checker.is_index_scalar(end_ty) {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorBracketIndexIntegerOrList,
            end.span,
        );
    }
    if let Some(step_expr) = step {
        // WHY: the step of an `intervallum` here is a direct step by
        // construction, so the flag admits it the same way the range
        // expression does.
        let step_ty = checker.with_intervallum_direct_step(|tc| tc.check_expr(step_expr));
        let step_ty = checker.resolve_inferred_type(step_ty);
        if !checker.is_index_scalar(step_ty) {
            checker.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorBracketIndexIntegerOrList,
                step_expr.span,
            );
        }
    }
    // WHY: a static result shape needs every part of the range static -- a
    // non-literal bound or step leaves the sliced length unknown, so the shape
    // stays a fresh hole, the same posture `sectio` takes.
    let static_step: Option<u64> = match step.as_deref() {
        Some(step_expr) => static_number_literal(step_expr),
        None => Some(1),
    };
    let literal_extent = static_tensor_bounds(checker, shape).first().copied();
    let bounds = static_number_literal(start).zip(static_number_literal(end));
    if literal_extent.is_some()
        && let (Some((start, end)), Some(step_value)) = (bounds, static_step)
    {
        let end_eff = if range_kind == HirRangeKind::Inclusive {
            end.saturating_add(1)
        } else {
            end
        };
        if let Some(output) = sectio_axis0_shape(checker, shape, start, end_eff, step_value) {
            // WHY: the slice shape only says how long the window is; it does
            // not say the window lies inside the extent, so the static
            // out-of-range proof still runs on this path.
            let result = checker.types.tensor_with_shape(elem, output);
            reject_static_bounded_index_oob(checker, receiver_ty, index);
            return result;
        }
    }
    let result = tensor_with_fresh_shape(checker, elem);
    reject_static_bounded_index_oob(checker, receiver_ty, index);
    result
}

/// Check a register-vector range with a statically computed result width.
///
/// The caller supplies the vector's element and width and a range expression.
/// Endpoints and optional step are checked as integer scalars, then must be
/// unsigned literal values (default step one). `literal_vector_width` must extract
/// a concrete width fitting `u8`, including supported affine/exact-division terms or a
/// singleton tuple; this call does not first resolve width-hole substitutions.
/// Non-range input or missing static data returns `error_type`, with a named
/// static-bounds diagnostic for the latter. Reversed/out-of-width windows and
/// zero step report the shared out-of-bounds issue and return `error_type`.
/// Otherwise the result is a vector of the ceiling-divided window length;
/// integer-type diagnostics do not themselves suppress that result.
pub(super) fn check_vector_bracket_range_index(
    checker: &mut TypeChecker<'_>,
    elem: TypeId,
    width: IndexId,
    index: &mut HirExpression,
) -> TypeId {
    let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &mut index.kind
    else {
        return checker.error_type;
    };
    let range_kind = *kind;
    let start_ty = checker.check_expr(start);
    let start_ty = checker.resolve_inferred_type(start_ty);
    if !checker.is_index_scalar(start_ty) {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorBracketIndexIntegerOrList,
            start.span,
        );
    }
    let end_ty = checker.check_expr(end);
    let end_ty = checker.resolve_inferred_type(end_ty);
    if !checker.is_index_scalar(end_ty) {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::TensorBracketIndexIntegerOrList,
            end.span,
        );
    }
    if let Some(step_expr) = step {
        // WHY: the step of an `intervallum` here is a direct step by
        // construction, so the flag admits it the same way the range
        // expression does.
        let step_ty = checker.with_intervallum_direct_step(|tc| tc.check_expr(step_expr));
        let step_ty = checker.resolve_inferred_type(step_ty);
        if !checker.is_index_scalar(step_ty) {
            checker.invalid_operand_types(
                radix_diagnostics::DiagnosticId::TensorBracketIndexIntegerOrList,
                step_expr.span,
            );
        }
    }
    // WHY: a register vector slice keeps the vector family at a computed
    // width, so every part of the range must be static; a non-literal bound or
    // step is a decline, not a shape hole.
    let static_step: Option<u64> = match step.as_deref() {
        Some(step_expr) => static_number_literal(step_expr),
        None => Some(1),
    };
    let static_width = crate::literal_vector_width(width, checker.types).map(u64::from);
    let bounds = static_number_literal(start).zip(static_number_literal(end));
    let (Some(width_value), Some((start_value, end_value)), Some(step_value)) =
        (static_width, bounds, static_step)
    else {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::BracketRangeStaticBoundsRequired,
            index.span,
        );
        return checker.error_type;
    };
    let end_eff = if range_kind == HirRangeKind::Inclusive {
        end_value.saturating_add(1)
    } else {
        end_value
    };
    // WHY: the static bound proof uses the same OutOfRange form as
    // `classify_static_index_range`, so `index_provably_out_of_bounds` carries
    // the same `index`/`bound`/`axis` arguments here. A literal step of 0 is
    // equally unusable and reports through the same issue.
    if start_value > end_eff || end_eff > width_value || step_value == 0 {
        report_static_index_oob(
            checker,
            index,
            &StaticIndexRange::OutOfRange {
                indices: vec![
                    i128::from(start_value),
                    i128::from(end_eff.saturating_sub(1)),
                ],
                bound: width_value,
                axis: 0,
            },
        );
        return checker.error_type;
    }
    let sliced = (end_eff - start_value).div_ceil(step_value);
    let sliced_width = checker.types.intern_index(IndexExpr::Literal(sliced));
    checker.types.vector_with_width(elem, sliced_width)
}

/// Resolve tensor or matrix axes after peeling access markers.
///
/// Tuple dimensions are individually resolved; a bare literal shape is one axis.
/// Other whole-shape forms and other type families return `None`. An empty tuple
/// yields `Some` with no axes, distinct from an unavailable shape.
fn tensor_axis_extents(checker: &mut TypeChecker<'_>, ty: TypeId) -> Option<Vec<IndexExpr>> {
    let resolved = checker.resolve_inferred_type(ty);
    let (_, payload) = checker.types.peel_access_marker(resolved);
    let (Type::Tensor(_, shape) | Type::Matrix(_, shape)) = checker.types.get(payload).clone()
    else {
        return None;
    };
    let shape = checker.resolve_index(shape);
    let dims = match checker.types.get_index(shape).clone() {
        IndexExpr::Tuple(dims) => dims,
        IndexExpr::Literal(_) => vec![shape],
        _ => return None,
    };
    Some(
        dims.into_iter()
            .map(|dim| {
                let dim = checker.resolve_index(dim);
                checker.types.get_index(dim).clone()
            })
            .collect(),
    )
}

/// Return axis bounds in the range-flow engine's identity space.
///
/// Dynamic components need an exact symbolic bound, not rendered extent equality.
/// `None` overall means rank is unavailable or the type is not tensor/matrix;
/// `None` at one axis means that extent supplies no bound key. An empty tuple
/// gives `Some` of an empty vector, and resolving keys may intern index terms.
fn tensor_axis_bounds(checker: &mut TypeChecker<'_>, ty: TypeId) -> Option<Vec<Option<BoundKey>>> {
    let resolved = checker.resolve_inferred_type(ty);
    let (_, payload) = checker.types.peel_access_marker(resolved);
    let (Type::Tensor(_, shape) | Type::Matrix(_, shape)) = checker.types.get(payload).clone()
    else {
        return None;
    };
    checker.axis_bounds(shape)
}

/// An extent that names one definite size, so equality of two such extents
/// is a proof (an unsolved hole or an unspecified shape proves nothing).
fn is_definite_extent(extent: &IndexExpr) -> bool {
    !matches!(extent, IndexExpr::Infer(_) | IndexExpr::Unspecified)
}

/// Type host `apud` coordinate binders over tensor/matrix axes with definite extents
/// as `trapping<int, 0 ‥ E>` (`RangedInt` for static positive extents, `WitnessRangedInt`
/// for symbolic extents). Non-tensor/matrix iterables, rank mismatches, unspecified/inferred
/// axes, and zero-length axes retain `fallback` (`int`).
///
/// On TypeScript (issue 2607) and Go (issue 2658) the range is erased and the binder keeps
/// `fallback`: those targets have no ranged-store lowering, so a `RangedInt` cell in the arena
/// is refused by name before the emitter runs. The binder's range is loop-proven `0 ‥ E`, so
/// the erasure preserves behavior; the loop-provenance facts (`dimension_binders`,
/// `seed_coordinates` intervals keyed by the binder definition) still prove every index the
/// range did. Other targets without a ranged store keep the by-name refusal until each is
/// verified against its own suite. The driver selects the erasing targets through
/// `PassConfig::erase_coordinate_ranges`; this pass never names them.
pub(super) fn host_coordinate_types(
    checker: &mut TypeChecker<'_>,
    dispatch_ty: TypeId,
    fallback: TypeId,
    count: usize,
) -> Option<Vec<TypeId>> {
    if checker.config.erase_coordinate_ranges {
        return None;
    }
    let resolved = checker.resolve_inferred_type(dispatch_ty);
    let (_, payload) = checker.types.peel_access_marker(resolved);
    let (Type::Tensor(_, shape) | Type::Matrix(_, shape)) = checker.types.get(payload).clone()
    else {
        return None;
    };
    let shape = checker.resolve_index(shape);
    let dims = match checker.types.get_index(shape).clone() {
        IndexExpr::Tuple(dims) => dims,
        IndexExpr::Literal(_) => vec![shape],
        _ => return None,
    };
    if dims.len() != count {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for dim_id in dims {
        let dim_id = checker.resolve_index(dim_id);
        let dim = checker.types.get_index(dim_id).clone();
        if !is_definite_extent(&dim) || matches!(dim, IndexExpr::LengthRange { .. }) {
            out.push(fallback);
            continue;
        }
        let coord_ty = match radix_types::evaluate_index_dimension(dim_id, checker.types) {
            Ok(Some(0)) | Err(_) => fallback,
            Ok(Some(n)) => {
                let hi = i128::from(n) - 1;
                if hi <= i128::from(i64::MAX) {
                    checker.types.ranged_int(
                        radix_types::IntPolicy::Trapping,
                        radix_types::NumericWidth::I64,
                        0,
                        hi,
                    )
                } else {
                    fallback
                }
            }
            Ok(None) => {
                let zero = checker.types.intern_index(IndexExpr::Literal(0));
                let hi = checker.types.intern_index(IndexExpr::Affine {
                    base: dim_id,
                    offset: -1,
                });
                checker.types.witness_ranged_int(
                    radix_types::IntPolicy::Trapping,
                    radix_types::NumericWidth::I64,
                    zero,
                    hi,
                )
            }
        };
        out.push(coord_ty);
    }
    Some(out)
}

/// Record the extent each `apud` coordinate binder of a kernel tensor iteration
/// walks, so indexing by that binder can use same-position extent equality.
///
/// Only needed inside `nucleum` entries where coordinate binders still use `i32`
/// rather than a ranged type; host binders carry their range in their type.
/// A partial bind names a sub-range of the axes: see [`PartialBind`].
pub(super) fn record_coordinate_binder_extents(
    checker: &mut TypeChecker<'_>,
    iterable_ty: TypeId,
    coordinates: &[(DefId, radix_lexer::Symbol)],
) {
    record_partial_coordinate_binder_extents(checker, iterable_ty, coordinates, PartialBind::Whole);
}

/// As [`record_coordinate_binder_extents`], for a bind that names part of the
/// axes of a ranked tensor.
pub(super) fn record_partial_coordinate_binder_extents(
    checker: &mut TypeChecker<'_>,
    iterable_ty: TypeId,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    partial: PartialBind,
) {
    if !checker.body.posture.is_nucleum_entry() {
        return;
    }
    let Some(extents) = tensor_axis_extents(checker, iterable_ty) else {
        return;
    };
    let Some(skip) = partial.skip(extents.len(), coordinates.len()) else {
        return;
    };
    for ((def_id, _), extent) in coordinates.iter().zip(&extents[skip..]) {
        if is_definite_extent(extent) {
            let id = checker.types.intern_index(extent.clone());
            checker
                .loop_facts
                .coordinate_binder_extents
                .insert(*def_id, id);
        }
    }
}

/// Which source axes an `apud` bind names over a ranked tensor.
#[derive(Clone, Copy)]
pub(super) enum PartialBind {
    /// The bind names every axis; one that does not names none.
    Whole,
    /// A strict-prefix `thread group` head names the leading axes `[0,G)`.
    Prefix,
    /// An inner bind over the group's own source names the trailing axes `[G,R)`.
    Suffix,
}

impl PartialBind {
    /// The first axis the bind names: `None` when `count` exceeds the tensor's
    /// rank, or a whole bind does not name every axis.
    pub(super) fn skip(&self, rank: usize, count: usize) -> Option<usize> {
        match self {
            Self::Whole if rank != count => None,
            Self::Whole | Self::Prefix => Some(0),
            Self::Suffix => rank.checked_sub(count),
        }
    }
}

/// Warn when `t[i]` inside a kernel indexes a tensor with an index the
/// checker cannot prove in range using current interval facts, literals, or coordinate binders.
///
/// A component is proven when it is an in-range literal, its interval proves
/// both `0 ≼ index` and `index <` that axis, or an `apud` coordinate binder of
/// a tensor iteration has the same extent on that axis. Compile-time expressions
/// accepted by the static classifier also count as proven. Other expressions
/// count only when their current interval proves both inequalities; an unbounded
/// parameter or runtime local remains unproven. Tensor and matrix receivers are
/// considered only in a kernel entry; other contexts are silent. Unavailable outer
/// rank is also silent because there are no axes to compare. A decisive static
/// classification suppresses the warning, including an out-of-range result that the
/// caller must report as an error. This diagnostic does not itself create a runtime
/// proof; `flow_range_index` independently records accesses that lowering may trust.
/// Silent in a kernel whose `unsafe` tier drops the index checks the checker
/// cannot prove: nothing stays checked there, so the advisory would name a
/// compare the backend does not emit.
///
/// Never an error.
pub(super) fn warn_unproven_kernel_index(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    index: &HirExpression,
) {
    if !checker.body.posture.is_nucleum_entry() || checker.body.posture.allows_unchecked_indexing()
    {
        return;
    }
    let Some(extents) = tensor_axis_extents(checker, receiver_ty) else {
        return;
    };
    // A decisive static classification needs no advisory warning: in-range is
    // proven, and out-of-range belongs to the caller's error-reporting path.
    if !matches!(
        classify_static_index_range(checker, receiver_ty, index),
        StaticIndexRange::Unknown
    ) {
        return;
    }
    let Some(axis_bounds) = tensor_axis_bounds(checker, receiver_ty) else {
        return warn_kernel_index(checker, index.span);
    };
    if axis_bounds.len() != extents.len() {
        return warn_kernel_index(checker, index.span);
    }
    let components: Vec<&HirExpression> = match &index.kind {
        HirExpressionKind::Array(elements) => {
            let mut parts = Vec::with_capacity(elements.len());
            for element in elements {
                let HirArrayElement::Expr(inner) = element else {
                    return warn_kernel_index(checker, index.span);
                };
                parts.push(inner);
            }
            parts
        }
        _ => vec![index],
    };
    if components.len() != extents.len() {
        return warn_kernel_index(checker, index.span);
    }
    let proven =
        components
            .iter()
            .zip(&extents)
            .zip(&axis_bounds)
            .all(|((component, extent), bound)| {
                // The shared containment reader owns the static verdict; only a
                // literal extent supplies a comparable bound here.
                if let IndexExpr::Literal(extent_value) = extent {
                    match index_containment(
                        checker,
                        component,
                        &BoundKey::Const(i128::from(*extent_value)),
                    ) {
                        Containment::Contained(_) => return true,
                        Containment::NotContained { .. } => return false,
                        Containment::Unknown => {}
                    }
                }
                if bound
                    .as_ref()
                    .is_some_and(|bound| checker.component_proven(component, bound))
                {
                    return true;
                }
                let HirExpressionKind::Path(def_id) = &component.kind else {
                    return false;
                };
                let Some(binder_extent) = checker
                    .loop_facts
                    .coordinate_binder_extents
                    .get(def_id)
                    .copied()
                else {
                    return false;
                };
                is_definite_extent(extent) && checker.types.get_index(binder_extent) == extent
            });
    if !proven {
        warn_kernel_index(checker, index.span);
    }
}

/// Append the advisory diagnostic without promoting uncertain bounds to an error.
fn warn_kernel_index(checker: &mut TypeChecker<'_>, span: Span) {
    checker.errors.push(SemanticError::from_id(
        radix_diagnostics::DiagnosticId::UnprovenKernelIndex,
        SemanticErrorKind::Warning(crate::WarningKind::UnprovenKernelIndex),
        span,
    ));
}

/// Diagnose a constant lane outside a register vector's resolved literal width.
///
/// Ordinary integer-index typing belongs to `access`. This helper peels access
/// markers and uses the shared constant-expression evaluator, not binding lookup.
/// Non-vector receivers, nonconstant indices, and symbolic widths are silent and
/// remain for later validation/runtime checks. A proven failure appends the shared
/// bounds diagnostic at the index span; no HIR or return type is changed.
pub(super) fn check_vector_lane_index(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    index: &HirExpression,
) {
    let resolved = checker.resolve_inferred_type(receiver_ty);
    let (_, payload) = checker.types.peel_access_marker(resolved);
    let Type::Vector(_, width) = checker.types.get(payload).clone() else {
        return;
    };
    let Some(lane) = crate::passes::const_int_value(index) else {
        return;
    };
    let width = checker.resolve_index(width);
    let IndexExpr::Literal(bound) = checker.types.get_index(width) else {
        return;
    };
    let bound = *bound;
    if lane < 0 || u128::try_from(lane).map_or(true, |lane| lane >= u128::from(bound)) {
        checker.invalid_operand_types_with_args(
            radix_diagnostics::DiagnosticId::IndexProvablyOutOfBounds,
            index.span,
            &[
                ("index", lane.to_string()),
                ("bound", bound.to_string()),
                ("axis", "0".to_owned()),
            ],
        );
    }
}

/// Extract a literal axis-bound vector, or an empty vector when unavailable.
///
/// Resolves the outer shape only: tuple children must already be literal nodes.
/// One nonliteral child discards all bounds rather than proving a partial prefix.
/// A bare literal is rank one; an empty tuple also yields an empty vector.
fn static_tensor_bounds(checker: &mut TypeChecker<'_>, shape: IndexId) -> Vec<u64> {
    let shape = checker.resolve_index(shape);
    match checker.types.get_index(shape).clone() {
        IndexExpr::Literal(value) => vec![value],
        IndexExpr::Tuple(dims) => dims
            .into_iter()
            .map(|dim| match checker.types.get_index(dim) {
                IndexExpr::Literal(value) => Some(*value),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default(),
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => Vec::new(),
    }
}

/// The compile-time value of each index component: a literal, or a name or
/// expression that folds to a compile-time integer (a module constant, a
/// local `const T K = e`, `K + 1`). A constant index is proven or refused
/// exactly like the literal it stands for; a run-time binding (`let`) stays a
/// run-time index even when its initializer is a literal. Coordinate arrays preserve
/// source order and must fold completely; spreads, inference slots, or one unknown
/// component return `None`. An empty array yields `Some` of an empty vector, whereas
/// a scalar expression yields a singleton vector on success.
fn static_index_values(checker: &TypeChecker<'_>, expr: &HirExpression) -> Option<Vec<i128>> {
    match &expr.kind {
        HirExpressionKind::Array(elements) => elements
            .iter()
            .map(|element| match element {
                HirArrayElement::Expr(inner) => static_index_value(checker, inner),
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => None,
            })
            .collect(),
        _ => Some(vec![static_index_value(checker, expr)?]),
    }
}

/// Fold only names admitted as compile-time bindings, even though the recorded
/// integer-value map can also contain facts about runtime locals. `None` means
/// either that provenance check or the integer evaluator could not prove a value.
fn static_index_value(checker: &TypeChecker<'_>, expr: &HirExpression) -> Option<i128> {
    if !super::integer_range::names_only_compile_time_values(checker, expr) {
        return None;
    }
    super::integer_range::const_int_value_resolved(expr, &checker.const_values.const_int_values)
}

/// Read unsigned integer literals with any chain of unary negations into `i128`.
/// Unlike index folding, this excludes named constants and binary arithmetic.
fn static_signed_number_literal(expr: &HirExpression) -> Option<i128> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(i128::from(*value)),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
            static_signed_number_literal(inner)?.checked_neg()
        }
        _ => None,
    }
}

/// Render one coordinate as a scalar and all other counts as bracketed lists.
/// This is a diagnostic argument, not source re-emission or a portable encoding.
fn format_static_index(indices: &[i128]) -> String {
    if indices.len() == 1 {
        return indices[0].to_string();
    }
    let values = indices.iter().map(ToString::to_string).collect::<Vec<_>>();
    format!("[{}]", values.join(", "))
}

/// Read exactly an unsigned HIR integer-literal node; all other forms are unknown.
pub(super) fn static_number_literal(expr: &HirExpression) -> Option<u64> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(*value),
        _ => None,
    }
}

/// Intern literal shape tuples or reuse a named binding's stored shape witness.
///
/// Spread/inference slots, negative or computed values, and other expression forms
/// return `None`; empty literal lists produce empty tuples. Extracting a path only
/// consults `shape_witnesses`, without rechecking the binding's current type or value.
/// Successful prefix allocations remain if a later list element is unsupported.
/// Runtime-expression IDs are deliberately excluded from these initializer witnesses.
fn static_number_list_index(
    checker: &mut TypeChecker<'_>,
    expr: &HirExpression,
) -> Option<IndexId> {
    match &expr.kind {
        HirExpressionKind::Array(elements) => {
            let mut dims = Vec::with_capacity(elements.len());
            for element in elements {
                let HirArrayElement::Expr(inner) = element else {
                    return None;
                };
                dims.push(
                    checker
                        .types
                        .intern_index(IndexExpr::Literal(static_number_literal(inner)?)),
                );
            }
            Some(checker.types.intern_index(IndexExpr::Tuple(dims)))
        }
        HirExpressionKind::Path(def_id) if !checker.path_binding_is_mutable(expr) => {
            checker.const_values.shape_witnesses.get(def_id).copied()
        }
        _ => None,
    }
}

/// Relate an explicit expansion target to a checked tensor receiver.
///
/// Extract the shape-list witness and constrain the result to it before looking
/// for an ordered injection of source axes into target axes. Known singletons may
/// stretch; unknown dimensions remain potential runtime matches. Missing shape
/// evidence is silent, while non-tuple shapes or no compatible mapping diagnose.
/// Mapping failure does not roll back the result/target equality already added.
/// A mapped target hole takes the source extent, using receiver-expression/axis
/// identity when the source itself has no definite extent. Inserted axes consume
/// no source dimension; matching equal axes are related without forcing a stretch
/// to be equal. The selected map minimizes stretches, then favors rightmost axes.
fn constrain_expanded_result_shape(
    checker: &mut TypeChecker<'_>,
    receiver: &HirExpression,
    receiver_ty: TypeId,
    result_shape: IndexId,
    target_expr: &HirExpression,
    span: Span,
) {
    let Some(source_shape) = tensor_shape_id(checker, receiver_ty) else {
        return;
    };
    let Some(target_shape) = shape_list_index(checker, target_expr) else {
        return;
    };
    checker.constrain_index_equal(result_shape, target_shape, span);

    let source_shape = checker.resolve_index(source_shape);
    let target_shape = checker.resolve_index(target_shape);
    let (IndexExpr::Tuple(source_dims), IndexExpr::Tuple(target_dims)) = (
        checker.types.get_index(source_shape).clone(),
        checker.types.get_index(target_shape).clone(),
    ) else {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
            span,
        );
        return;
    };
    let Some(mapping) = best_expanded_axis_mapping(checker, &source_dims, &target_dims) else {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
            span,
        );
        return;
    };
    for (source_axis, source, target, stretched) in mapping {
        let target_resolved = checker.resolve_index(target);
        if matches!(
            checker.types.get_index(target_resolved),
            IndexExpr::Infer(_)
        ) {
            let source = checker.resolve_index(source);
            let source_term = checker.types.get_index(source).clone();
            let source_extent =
                if matches!(source_term, IndexExpr::Infer(_) | IndexExpr::Unspecified) {
                    checker.runtime_expression_axis(
                        receiver.id,
                        &[],
                        u32::try_from(source_axis).unwrap_or(u32::MAX),
                    )
                } else {
                    source
                };
            checker.constrain_index_equal(target, source_extent, span);
        } else if !stretched && dimensions_provably_equal(checker, source, target) {
            checker.constrain_index_equal(source, target, span);
        }
    }
}

/// Compare resolved dimension identity or equal literal/parameter/runtime terms.
/// Does not solve holes, normalize affine expressions, or add a constraint.
fn dimensions_provably_equal(checker: &mut TypeChecker<'_>, left: IndexId, right: IndexId) -> bool {
    let left = checker.resolve_index(left);
    let right = checker.resolve_index(right);
    left == right
        || matches!(
            (checker.types.get_index(left), checker.types.get_index(right)),
            (IndexExpr::Literal(a), IndexExpr::Literal(b)) if a == b
        )
        || matches!(
            (checker.types.get_index(left), checker.types.get_index(right)),
            (IndexExpr::Param(a), IndexExpr::Param(b)) if a == b
        )
        || matches!(
            (checker.types.get_index(left), checker.types.get_index(right)),
            (IndexExpr::Runtime(a), IndexExpr::Runtime(b)) if a == b
        )
}

/// One chosen source axis: (source axis, source index, target index, target axis, stretched).
type PickedAxis = (usize, IndexId, IndexId, usize, bool);

/// Best candidate so far: (stretch count, target axes, picks).
type BestAxisMapping = (usize, Vec<usize>, Vec<PickedAxis>);

/// Source-axis to target-axis choices, ranked by stretch count and then by
/// rightmost target positions. Inference, runtime, parameter, affine, and division
/// terms are potential runtime matches, not static equality proofs. Incompatible
/// definite dimensions fail unless a source singleton can stretch. `None` means
/// no ordered injection was found, including source rank greater than target rank;
/// an empty source succeeds with an empty mapping. Each returned row contains source
/// axis, source index, target index, and whether a singleton stretch was selected;
/// rows stay in source-axis order. Target positions participate in tie-breaking but
/// are omitted from the result. The search enumerates candidates and does not itself
/// emit diagnostics or equate dimensions.
fn best_expanded_axis_mapping(
    checker: &mut TypeChecker<'_>,
    source: &[IndexId],
    target: &[IndexId],
) -> Option<Vec<(usize, IndexId, IndexId, bool)>> {
    // Enumerate increasing target positions so inserted target axes do not
    // consume source axes. Retain the full target-position vector for tie-breaking;
    // choosing the first compatible position greedily could miss a better mapping.
    fn visit(
        checker: &mut TypeChecker<'_>,
        source: &[IndexId],
        target: &[IndexId],
        source_axis: usize,
        target_start: usize,
        picked: &mut Vec<PickedAxis>,
        best: &mut Option<BestAxisMapping>,
    ) {
        if source_axis == source.len() {
            let target_axes = picked
                .iter()
                .map(|(_, _, _, target_axis, _)| *target_axis)
                .collect::<Vec<_>>();
            let stretches = picked
                .iter()
                .filter(|(_, _, _, _, stretched)| *stretched)
                .count();
            let candidate = (stretches, target_axes, picked.clone());
            let is_better = best.as_ref().is_none_or(|current| {
                candidate.0 < current.0 || (candidate.0 == current.0 && candidate.1 > current.1)
            });
            if is_better {
                *best = Some(candidate);
            }
            return;
        }
        let remaining = source.len() - source_axis;
        if target.len().saturating_sub(target_start) < remaining {
            return;
        }
        let source_id = source[source_axis];
        let source_resolved = checker.resolve_index(source_id);
        let source_term = checker.types.get_index(source_resolved).clone();
        for target_axis in target_start..=target.len() - remaining {
            let target_id = target[target_axis];
            let target_resolved = checker.resolve_index(target_id);
            let target_term = checker.types.get_index(target_resolved).clone();
            let exact = dimensions_provably_equal(checker, source_id, target_id);
            let stretched = !exact
                && matches!(&source_term, IndexExpr::Literal(1))
                && !matches!(&target_term, IndexExpr::Literal(1));
            let unresolved = matches!(
                (&source_term, &target_term),
                (
                    IndexExpr::Infer(_)
                        | IndexExpr::Runtime(_)
                        | IndexExpr::Param(_)
                        | IndexExpr::Affine { .. }
                        | IndexExpr::Divide { .. },
                    _
                ) | (
                    _,
                    IndexExpr::Infer(_)
                        | IndexExpr::Runtime(_)
                        | IndexExpr::Param(_)
                        | IndexExpr::Affine { .. }
                        | IndexExpr::Divide { .. }
                )
            );
            if !exact && !stretched && !unresolved {
                continue;
            }
            picked.push((source_axis, source_id, target_id, target_axis, stretched));
            visit(
                checker,
                source,
                target,
                source_axis + 1,
                target_axis + 1,
                picked,
                best,
            );
            picked.pop();
        }
    }

    if source.len() > target.len() {
        return None;
    }
    let mut picks = Vec::with_capacity(source.len());
    let mut best = None;
    visit(checker, source, target, 0, 0, &mut picks, &mut best);
    best.map(|(_, _, picks)| {
        picks
            .into_iter()
            .map(|(source_axis, source, target, _, stretched)| {
                (source_axis, source, target, stretched)
            })
            .collect()
    })
}

/// Preserve the strongest available identity for a checked scalar shape term.
///
/// Recognizes nonnegative literals, exact division by a positive literal, and
/// affine literal offsets before falling back to parameter, scalar-binding, or
/// expression-local runtime identity. Invalid recognized constant/affine/division
/// terms return `None`; other integer expressions use runtime expression identity.
/// The fallback requires an analyzed integer type. New terms are interned in this
/// checker's index arena. A scalar binding uses its `DefId`; an otherwise unrecognized
/// integer expression uses its `HirId`, so numerically equal expressions need not have
/// equal extent identities. Failure returns no term or diagnostic and does not roll
/// back terms already interned while examining an arithmetic prefix.
fn index_term_for_shape_expression(
    checker: &mut TypeChecker<'_>,
    expr: &HirExpression,
) -> Option<IndexId> {
    if let Some(value) = static_signed_number_literal(expr) {
        let value = u64::try_from(value).ok()?;
        return Some(checker.types.intern_index(IndexExpr::Literal(value)));
    }
    if let HirExpressionKind::Binary(HirBinOp::Div, numerator, divisor) = &expr.kind
        && let Some(divisor) = static_signed_number_literal(divisor)
    {
        let divisor = u64::try_from(divisor).ok().filter(|divisor| *divisor > 0)?;
        let numerator = index_term_for_shape_expression(checker, numerator)?;
        return radix_types::divide_index_exact(checker.types, numerator, divisor).ok();
    }
    let mut offset = 0_i128;
    let base = flatten_shape_affine_expression(expr, &mut offset);
    if !std::ptr::eq(base, expr) {
        let base = index_term_for_shape_expression(checker, base)?;
        let term = radix_types::compose_index_affine_constant(checker.types, base, offset).ok()?;
        return match radix_types::evaluate_index_dimension(term, checker.types) {
            Ok(Some(value)) => Some(checker.types.intern_index(IndexExpr::Literal(value))),
            Ok(None) => Some(term),
            Err(_) => None,
        };
    }
    if let HirExpressionKind::Path(def_id) = &expr.kind {
        if let Some(symbol) = checker.resolver.get_symbol(*def_id)
            && let Some(ty) = symbol.ty
            && let Type::Param(param) = checker.types.get(ty)
        {
            return Some(checker.types.intern_index(IndexExpr::Param(*param)));
        }
        if let Some(binding) = checker.lookup_binding(*def_id) {
            let ty = checker.resolve_inferred_type(binding.ty);
            // A declared size witness keeps its binding identity here even
            // when its carrier is bare `unsigned`, matching the annotation
            // figura lowering for the same declaration.
            if checker.is_index_scalar(ty) || checker.is_unsigned_size_witness(*def_id, ty) {
                // The same scalar binding can occur in both a tensor type
                // annotation and a constructor shape list. Preserve its
                // binding identity so the constructor result witnesses the
                // annotation exactly; an expression-local identity would
                // make these equal values appear to have unrelated extents.
                let source = radix_types::RuntimeExtentId::ScalarBinding(*def_id);
                return Some(checker.types.intern_index(IndexExpr::Runtime(source)));
            }
        }
    }
    let ty = expr.ty?;
    if !checker.is_index_scalar(checker.resolve_inferred_type(ty)) {
        return None;
    }
    let runtime = radix_types::RuntimeExtentId::ScalarExpression {
        expression: expr.id.0,
    };
    Some(checker.types.intern_index(IndexExpr::Runtime(runtime)))
}

/// Flatten a chain of addition/subtraction by signed integer literals, just
/// as type-position Figura lowering does. Other binary forms remain one
/// expression and use the scalar-expression fallback in the caller. Overflow
/// stops flattening at the remaining base; `offset` retains the accumulated suffix.
fn flatten_shape_affine_expression<'a>(
    expr: &'a HirExpression,
    offset: &mut i128,
) -> &'a HirExpression {
    match &expr.kind {
        HirExpressionKind::Binary(HirBinOp::Add, value, amount) => {
            if let Some(amount) = static_signed_number_literal(amount)
                && let Some(total) = offset.checked_add(amount)
            {
                *offset = total;
                return flatten_shape_affine_expression(value, offset);
            }
            if let Some(literal) = static_signed_number_literal(value)
                && let Some(total) = offset.checked_add(literal)
            {
                *offset = total;
                return flatten_shape_affine_expression(amount, offset);
            }
            expr
        }
        HirExpressionKind::Binary(HirBinOp::Sub, value, amount) => {
            if let Some(amount) = static_signed_number_literal(amount)
                && let Some(total) = offset.checked_sub(amount)
            {
                *offset = total;
                return flatten_shape_affine_expression(value, offset);
            }
            expr
        }
        _ => expr,
    }
}

/// Shape arguments may contain source holes and runtime extents. Keep the
/// literal-only `static_number_list_index` for initializer witnesses, where an
/// expression-local runtime ID must not outlive its evaluation boundary. Array
/// slots may be checked integer expressions or fresh inference holes; spreads and
/// unsupported expressions return `None`. Named lists require a stored witness.
/// Empty arrays produce rank-zero tuples. A failed later slot does not undo earlier
/// interning or fresh-hole allocation, and this extractor emits no diagnostic itself.
fn shape_list_index(checker: &mut TypeChecker<'_>, expr: &HirExpression) -> Option<IndexId> {
    match &expr.kind {
        HirExpressionKind::Array(elements) => {
            let mut dims = Vec::with_capacity(elements.len());
            for element in elements {
                let dim = match element {
                    HirArrayElement::Expr(inner) => {
                        index_term_for_shape_expression(checker, inner)?
                    }
                    HirArrayElement::Infer(_) => checker.fresh_index_hole(),
                    HirArrayElement::Spread(_) => return None,
                };
                dims.push(dim);
            }
            Some(checker.types.intern_index(IndexExpr::Tuple(dims)))
        }
        HirExpressionKind::Path(def_id) if !checker.path_binding_is_mutable(expr) => {
            checker.const_values.shape_witnesses.get(def_id).copied()
        }
        HirExpressionKind::MethodCall(receiver, method, type_args, args, conversion)
            if args.is_empty() && type_args.is_empty() && conversion.is_none() =>
        {
            let receiver_ty = receiver.ty?;
            let shape = tensor_shape_id(checker, receiver_ty)?;
            let interner = checker.interner?;
            let surface = interner.resolve(*method);
            let canonical = checker
                .config
                .locale_pack
                .and_then(|pack| {
                    pack.intrinsic_canonical(radix_intrinsics::IntrinsicReceiver::Tensor, surface)
                        .or_else(|| {
                            pack.deprecated_intrinsic(
                                radix_intrinsics::IntrinsicReceiver::Tensor,
                                surface,
                            )
                            .map(|matched| matched.key)
                        })
                })
                .unwrap_or(surface);
            if IntrinsicId::from_canonical_key(canonical) == Some(IntrinsicId::Shape) {
                return Some(shape);
            }
            let resolved = checker.resolve_inferred_type(receiver_ty);
            let (_, payload_ty) = checker.types.peel_access_marker(resolved);
            radix_intrinsics::lookup_method_for_type_id(payload_ty, checker.types, canonical, 0)
                .filter(|entry| {
                    entry.receiver == radix_intrinsics::IntrinsicReceiver::Tensor
                        && entry.faber_name == IntrinsicId::Shape.canonical_key()
                })
                .map(|_| shape)
        }
        _ => None,
    }
}

/// Compute axis-zero slice length while retaining the trailing dimension IDs.
///
/// `start` and exclusive `end` are unsigned values; `step` must be positive.
/// Resolves the outer input shape as a tuple or bare literal, but does not require
/// literal trailing extents or check the window against the input extent. Returns
/// `None` for reversed bounds, zero step, empty rank, or unknown rank. Equal bounds
/// yield a zero first extent. Successful output is always a tuple shape.
fn sectio_axis0_shape(
    checker: &mut TypeChecker<'_>,
    input_shape: IndexId,
    start: u64,
    end: u64,
    step: u64,
) -> Option<IndexId> {
    if end < start || step == 0 {
        return None;
    }
    let resolved = checker.resolve_index(input_shape);
    let dims = match checker.types.get_index(resolved).clone() {
        IndexExpr::Tuple(dims) => dims,
        // WHY: axis reductions keep the surviving dim as the result shape
        // itself (`reduction.rs` returns `dims[only]`), so a reduced tensor's
        // rank-1 shape is a `Literal` rather than a singleton tuple. Read it as
        // the one-element dim list it means, as the element-count solver does.
        IndexExpr::Literal(_) => vec![resolved],
        _ => return None,
    };
    if dims.is_empty() {
        return None;
    }
    let distance = end - start;
    let sliced = distance.div_ceil(step);
    let mut output = vec![checker.types.intern_index(IndexExpr::Literal(sliced))];
    output.extend_from_slice(&dims[1..]);
    Some(checker.types.intern_index(IndexExpr::Tuple(output)))
}
