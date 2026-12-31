//! Typed GEMM epilogue recognized from the statements that follow a matrix product.
//!
//! A product whose output is read exactly once, by the first statement after it, and whose
//! chain ends in a pointwise bias, SiLU, paired gate/up (SwiGLU or GLU) product or scaled
//! residual add is not materialized: the chain is carried as a [`GemmEpilogue`] and applied to
//! the cooperative accumulator tile before its store. Recognition fails closed: an intermediate
//! with another consumer, a layout the fragment row lacks, or an in-place residual accumulate
//! under deterministic execution returns `None` and the statements lower as they stand.
//!
//! SiLU and sigmoid are ordinary calls to the `silu` and `sigmoid` definitions, so the caller
//! supplies their identities in [`EpilogueCalls]`.

use handroll::FxHashMap;
use radix_kir::build::expr::{lit_f32, lit_u32};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::{
    Access, Determinism, FragmentSpec, KernelTier, Launch, Program, ScalarType, Size, Target,
};
use radix_mir_core::{
    MirAggregateFields, MirAggregateItem, MirBinOp, MirCallee, MirCollectionOp, MirConstant,
    MirIntrinsic, MirOperand, MirOptionOp, MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall,
    MirScalarLayout, MirStatement, MirStatementKind, MirValueId, MirValueKind,
};
use radix_types::DefId;

/// How a paired gate/up epilogue obtains its two weight halves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairedWeightForm {
    /// Two separate products (`X @ W_gate`, `X @ W_up`) sharing the `X` tile.
    Separate,
    /// One concatenated `[2N, K]` weight matrix split into contiguous `[0..N)` and `[N..2N)` halves.
    Concatenated {
        /// Output column width `N` of each half (the concatenated weight produces `2N`).
        half_width: u64,
    },
}

/// Known static output shape of a concatenated `[2N, K]` product (`[2N]` or `[M, 2N]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConcatenatedShape {
    /// Leading row extent `M` for a rank-2 `[M, 2N]` product, or `None` for rank-1 `[2N]`.
    pub rows: Option<u64>,
    /// Total output column width `2N` of the concatenated product (positive and even).
    pub cols: u64,
}

/// A recognized GEMM epilogue together with the lowering metadata needed to fuse the chain
/// without materializing its intermediates.
#[derive(Debug, Clone, PartialEq)]
pub struct FusedEpilogue {
    /// The typed epilogue attached to the accumulator store.
    pub epilogue: GemmEpilogue,
    /// Final output place written by the fused kernel.
    pub destination: MirPlace,
    /// Number of leading statements from `stmts` absorbed into the fused kernel.
    pub consumed_stmts: usize,
    /// Intermediate places eliminated by fusion (must not be materialized as buffers).
    pub eliminated: Vec<MirPlace>,
    /// For paired SwiGLU/GLU chains, which paired-weight form was recognized.
    pub paired_weights: Option<PairedWeightForm>,
}

/// The definitions recognized as the two gate activations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpilogueCalls {
    /// The `silu` definition.
    pub silu: DefId,
    /// The `sigmoid` definition.
    pub sigmoid: DefId,
}

/// A pointwise chain applied to a GEMM accumulator tile instead of a materialized `[M, N]`.
#[derive(Debug, Clone, PartialEq)]
pub enum GemmEpilogue {
    /// `acc + bias`.
    Bias {
        /// Added to every accumulator element after the contraction.
        bias: MirOperand,
    },
    /// `silu(acc + bias)`: the bias is applied before the activation.
    BiasSilu {
        /// Added before the activation.
        bias: MirOperand,
    },
    /// `silu(acc)`.
    Silu,
    /// `residual[m, n] += scale * acc` in `f32`.
    ScaledResidual {
        /// Pre-existing tensor accumulated into in place.
        residual: MirPlace,
        /// Applied to the product before the accumulate.
        scale: MirOperand,
    },
    /// `silu(a + bias_a) * (b + bias_b)` from two products sharing their left operand.
    PairedSwiGLU {
        /// Bias of the gated product, when the chain has one.
        bias_a: Option<MirOperand>,
        /// Bias of the gating product, when the chain has one.
        bias_b: Option<MirOperand>,
    },
    /// `(a + bias_a) * sigmoid(b + bias_b)`.
    PairedGlu {
        /// Bias of the linear product, when the chain has one.
        bias_a: Option<MirOperand>,
        /// Bias of the gated product, when the chain has one.
        bias_b: Option<MirOperand>,
    },
}

impl GemmEpilogue {
    /// The element text the fused store writes: every epilogue keeps the accumulator's `f32`.
    #[must_use]
    pub const fn store_elem(&self) -> &'static str {
        "float"
    }

    /// Convert to the KIR carrier [`radix_kir::FragEpilogue`] carried by `Stmt::FragStore`.
    /// `operand_place`/`operand_expr` resolve MIR operands already lowered at the tile
    /// origin, `mir_place` resolves the residual place, and `gate` is the paired
    /// product's gating fragment. Any unresolved operand refuses the conversion
    /// (`None`): the caller then lowers the chain unfused.
    #[must_use]
    pub fn to_kir(
        &self,
        operand_place: &dyn Fn(&MirOperand) -> Option<radix_kir::Place>,
        operand_expr: &dyn Fn(&MirOperand) -> Option<radix_kir::Expr>,
        mir_place: &dyn Fn(&MirPlace) -> Option<radix_kir::Place>,
        gate: Option<radix_kir::FragId>,
    ) -> Option<radix_kir::FragEpilogue> {
        let resolve_bias = |op: &MirOperand| operand_place(op);
        let opt_bias = |op: &Option<MirOperand>| -> Option<Option<radix_kir::Place>> {
            match op {
                None => Some(None),
                Some(op) => resolve_bias(op).map(Some),
            }
        };
        Some(match self {
            GemmEpilogue::Bias { bias } => radix_kir::FragEpilogue::Bias {
                place: resolve_bias(bias)?,
            },
            GemmEpilogue::BiasSilu { bias } => radix_kir::FragEpilogue::BiasSilu {
                place: resolve_bias(bias)?,
            },
            GemmEpilogue::Silu => radix_kir::FragEpilogue::Silu,
            GemmEpilogue::ScaledResidual { residual, scale } => {
                radix_kir::FragEpilogue::ScaledResidual {
                    residual: mir_place(residual)?,
                    scale: operand_expr(scale)?,
                }
            }
            GemmEpilogue::PairedSwiGLU { bias_a, bias_b } => {
                radix_kir::FragEpilogue::PairedSwiGLU {
                    gate: gate?,
                    bias_a: opt_bias(bias_a)?,
                    bias_b: opt_bias(bias_b)?,
                }
            }
            GemmEpilogue::PairedGlu { bias_a, bias_b } => radix_kir::FragEpilogue::PairedGlu {
                gate: gate?,
                bias_a: opt_bias(bias_a)?,
                bias_b: opt_bias(bias_b)?,
            },
        })
    }
}

/// Whether a product layout can take a register epilogue on the fragment row.
fn layout_supported(layout: MirScalarLayout) -> bool {
    matches!(layout, MirScalarLayout::F32 | MirScalarLayout::F16)
}

fn place_of(operand: &MirOperand) -> Option<&MirPlace> {
    match operand {
        MirOperand::Place(place) => Some(place),
        _ => None,
    }
}

/// The local a place reads or writes.
fn base(place: &MirPlace) -> MirPlaceBase {
    place.base.clone()
}

/// Whether `operand` reads exactly `target`.
fn reads(operand: &MirOperand, target: &MirPlace) -> bool {
    place_of(operand) == Some(target)
}

fn const_int(operand: &MirOperand) -> Option<i64> {
    match operand {
        MirOperand::Constant(MirConstant::Int(v)) => Some(*v),
        _ => None,
    }
}

fn const_bool(operand: &MirOperand) -> Option<bool> {
    match operand {
        MirOperand::Constant(MirConstant::Bool(v)) => Some(*v),
        _ => None,
    }
}

fn effective_end(end: i64, inclusive: bool) -> Option<i64> {
    if inclusive {
        end.checked_add(1)
    } else {
        Some(end)
    }
}

/// Whether `([start1, end1), [start2, end2))` partitions `[0, 2N)` into two contiguous,
/// equal-width, non-empty halves (in either order). Returns `(first_is_slice1, N)`.
fn validate_half_pair(
    start1: i64,
    end1: i64,
    start2: i64,
    end2: i64,
    cols: Option<u64>,
) -> Option<(bool, u64)> {
    let check = |s_a: i64, e_a: i64, s_b: i64, e_b: i64| -> Option<u64> {
        if s_a != 0 || e_a <= 0 || s_b != e_a || e_b != e_a.checked_mul(2)? {
            return None;
        }
        let half = u64::try_from(e_a).ok()?;
        if let Some(total) = cols
            && half.checked_mul(2)? != total
        {
            return None;
        }
        Some(half)
    };
    if let Some(half) = check(start1, end1, start2, end2) {
        return Some((true, half));
    }
    check(start2, end2, start1, end1).map(|half| (false, half))
}

/// Extract a unit-stride axis-zero `TensorSlice(source, start, end [, 1])`.
fn tensor_slice_1d(stmt: &MirStatement, source: &MirPlace) -> Option<(MirPlace, i64, i64)> {
    let MirStatementKind::RuntimeCall {
        destination: Some(dest),
        call,
    } = &stmt.kind
    else {
        return None;
    };
    if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorSlice)
        || !(call.args.len() == 3 || call.args.len() == 4)
        || !reads(&call.args[0], source)
    {
        return None;
    }
    if call.args.len() == 4 && const_int(&call.args[3]) != Some(1) {
        return None;
    }
    let start = const_int(&call.args[1])?;
    let end = const_int(&call.args[2])?;
    Some((dest.clone(), start, end))
}

/// Extract `(destination, left, right)` of a `TensorMatMul(left, right)` runtime call.
fn matmul_call(stmt: &MirStatement) -> Option<(MirPlace, MirOperand, MirOperand)> {
    let MirStatementKind::RuntimeCall {
        destination: Some(dest),
        call,
    } = &stmt.kind
    else {
        return None;
    };
    if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorMatMul)
        || call.args.len() != 2
    {
        return None;
    }
    Some((dest.clone(), call.args[0].clone(), call.args[1].clone()))
}

/// Extract `(destination, source)` of a `TensorTranspose(source)` runtime call.
fn transpose_call(stmt: &MirStatement) -> Option<(MirPlace, MirOperand)> {
    let MirStatementKind::RuntimeCall {
        destination: Some(dest),
        call,
    } = &stmt.kind
    else {
        return None;
    };
    if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorTranspose)
        || call.args.len() != 1
    {
        return None;
    }
    Some((dest.clone(), call.args[0].clone()))
}

struct ConcatenatedHalves {
    a: MirPlace,
    b: MirPlace,
    half_width: u64,
    next_cursor: usize,
}

/// Recognize two contiguous equal-width half-slices of `product` starting at `stmts[1]`:
/// either two 1D `TensorSlice` calls (rank 1 `[2N]`) or two `TensorSliceNd` calls (rank R
/// `[..., M, 2N]` sliced along the last axis, preceded only by their single-use metadata
/// `Construct` lists).
fn extract_concatenated_halves(
    stmts: &[MirStatement],
    product: &MirPlace,
    shape: Option<ConcatenatedShape>,
) -> Option<ConcatenatedHalves> {
    if uses(stmts, 1, product) != 2 {
        return None;
    }
    // Form 1: two axis-zero `TensorSlice` calls (`[2N]` rank-1 output).
    // A known rank-2 `[M, 2N]` product cannot use axis-0 `TensorSlice` for column halves.
    if !shape.is_some_and(|s| s.rows.is_some())
        && stmts.len() >= 3
        && let Some((d1, s1, e1)) = tensor_slice_1d(&stmts[1], product)
        && let Some((d2, s2, e2)) = tensor_slice_1d(&stmts[2], product)
    {
        let cols = shape.map(|s| s.cols);
        let (first_is_1, half_width) = validate_half_pair(s1, e1, s2, e2, cols)?;
        let ((a, a_idx), (b, b_idx)) = if first_is_1 {
            ((d1, 1), (d2, 2))
        } else {
            ((d2, 2), (d1, 1))
        };
        if a == b || a == *product || b == *product {
            return None;
        }
        if uses(stmts, a_idx + 1, &a) != 1 || uses(stmts, b_idx + 1, &b) != 1 {
            return None;
        }
        return Some(ConcatenatedHalves {
            a,
            b,
            half_width,
            next_cursor: 3,
        });
    }
    // Form 2: two `TensorSliceNd` calls preceded only by their ordered-list `Construct`s.
    extract_concatenated_nd_halves(stmts, product, shape)
}

fn extract_concatenated_nd_halves(
    stmts: &[MirStatement],
    product: &MirPlace,
    shape: Option<ConcatenatedShape>,
) -> Option<ConcatenatedHalves> {
    let mut lists: Vec<(MirPlaceBase, usize, MirPlace, Vec<MirOperand>)> = Vec::new();
    let mut slices: Vec<(usize, MirPlace, &MirRuntimeCall)> = Vec::with_capacity(2);
    for (idx, stmt) in stmts.iter().enumerate().skip(1) {
        match &stmt.kind {
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                if !destination.projections.is_empty() || base(destination) == base(product) {
                    return None;
                }
                let MirAggregateFields::Ordered(items) = &aggregate.fields else {
                    return None;
                };
                let mut ops = Vec::with_capacity(items.len());
                for item in items {
                    let MirAggregateItem::Operand(op) = item else {
                        return None;
                    };
                    if reads(op, product) {
                        return None;
                    }
                    ops.push(op.clone());
                }
                let key = base(destination);
                if lists.iter().any(|(existing, ..)| *existing == key) {
                    return None;
                }
                lists.push((key, idx, destination.clone(), ops));
            }
            MirStatementKind::RuntimeCall {
                destination: Some(dest),
                call,
            } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorSliceNd)
                && call.args.len() == 6
                && reads(&call.args[0], product) =>
            {
                slices.push((idx, dest.clone(), call));
                if slices.len() == 2 {
                    break;
                }
            }
            _ => return None,
        }
    }
    if slices.len() != 2 {
        return None;
    }
    let (idx1, dest1, call1) = slices[0].clone();
    let (idx2, dest2, call2) = slices[1].clone();
    // Every helper Construct collected before the second slice must be consumed solely by
    // the two TensorSliceNd calls (no dead/unrelated constructs, no external readers).
    let mut expected_list_uses = vec![0usize; lists.len()];
    for arg in call1.args[1..6].iter().chain(call2.args[1..6].iter()) {
        let place = place_of(arg)?;
        if !place.projections.is_empty() {
            return None;
        }
        let pos = lists
            .iter()
            .position(|(existing, ..)| *existing == place.base)?;
        expected_list_uses[pos] += 1;
    }
    for ((_, def_idx, place, _), &expected) in lists.iter().zip(&expected_list_uses) {
        if expected == 0 || uses(stmts, def_idx + 1, place) != expected {
            return None;
        }
    }
    let resolve = |op: &MirOperand| -> Option<&[MirOperand]> {
        let place = place_of(op)?;
        lists
            .iter()
            .find(|(existing, ..)| *existing == place.base)
            .map(|(_, _, _, ops)| ops.as_slice())
    };
    let (s1, e1, st1, k1, inc1) = (
        resolve(&call1.args[1])?,
        resolve(&call1.args[2])?,
        resolve(&call1.args[3])?,
        resolve(&call1.args[4])?,
        resolve(&call1.args[5])?,
    );
    let (s2, e2, st2, k2, inc2) = (
        resolve(&call2.args[1])?,
        resolve(&call2.args[2])?,
        resolve(&call2.args[3])?,
        resolve(&call2.args[4])?,
        resolve(&call2.args[5])?,
    );
    let rank = s1.len();
    if rank == 0
        || e1.len() != rank
        || st1.len() != rank
        || k1.len() != rank
        || inc1.len() != rank
        || s2.len() != rank
        || e2.len() != rank
        || st2.len() != rank
        || k2.len() != rank
        || inc2.len() != rank
    {
        return None;
    }
    if let Some(s) = shape {
        match s.rows {
            Some(_) if rank != 2 => return None,
            None if rank != 1 => return None,
            _ => {}
        }
    }
    // Every leading axis must stay kept, unit-strided, starting at 0, with identical bounds.
    for axis in 0..(rank - 1) {
        if const_bool(&k1[axis]) != Some(true)
            || const_bool(&k2[axis]) != Some(true)
            || const_int(&st1[axis]) != Some(1)
            || const_int(&st2[axis]) != Some(1)
            || const_int(&s1[axis]) != Some(0)
            || const_int(&s2[axis]) != Some(0)
            || e1[axis] != e2[axis]
        {
            return None;
        }
        let inc_a = const_bool(&inc1[axis])?;
        let inc_b = const_bool(&inc2[axis])?;
        if inc_a != inc_b {
            return None;
        }
        if let Some(raw_end) = const_int(&e1[axis]) {
            let eff = effective_end(raw_end, inc_a)?;
            if eff <= 0 {
                return None;
            }
            if let Some(expected_rows) = shape.and_then(|s| s.rows)
                && u64::try_from(eff).ok()? != expected_rows
            {
                return None;
            }
        } else if shape.and_then(|s| s.rows).is_some() {
            return None;
        }
    }
    // Last axis (the concatenated 2N output column axis) must partition [0, 2N) into halves.
    let last = rank - 1;
    if const_bool(&k1[last]) != Some(true)
        || const_bool(&k2[last]) != Some(true)
        || const_int(&st1[last]) != Some(1)
        || const_int(&st2[last]) != Some(1)
    {
        return None;
    }
    let start1 = const_int(&s1[last])?;
    let end1 = effective_end(const_int(&e1[last])?, const_bool(&inc1[last])?)?;
    let start2 = const_int(&s2[last])?;
    let end2 = effective_end(const_int(&e2[last])?, const_bool(&inc2[last])?)?;
    let (first_is_1, half_width) =
        validate_half_pair(start1, end1, start2, end2, shape.map(|s| s.cols))?;
    let ((a, a_idx), (b, b_idx)) = if first_is_1 {
        ((dest1, idx1), (dest2, idx2))
    } else {
        ((dest2, idx2), (dest1, idx1))
    };
    if a == b || a == *product || b == *product {
        return None;
    }
    if uses(stmts, a_idx + 1, &a) != 1 || uses(stmts, b_idx + 1, &b) != 1 {
        return None;
    }
    Some(ConcatenatedHalves {
        a,
        b,
        half_width,
        next_cursor: idx2 + 1,
    })
}

/// The destination and argument of a one-argument runtime call.
fn unary_call(stmt: &MirStatement, callee: DefId) -> Option<(MirPlace, MirOperand)> {
    let MirStatementKind::Call {
        destination,
        callee: actual,
        args,
    } = &stmt.kind
    else {
        return None;
    };
    let MirCallee::Definition { source, .. } = actual else {
        return None;
    };
    if *source != callee || args.len() != 1 {
        return None;
    }
    Some((destination.clone()?, args[0].clone()))
}

/// The destination and operands of a binary statement.
fn binary(stmt: &MirStatement, op: MirBinOp) -> Option<(MirPlace, MirOperand, MirOperand)> {
    let MirStatementKind::Assign { place, value } = &stmt.kind else {
        return None;
    };
    let MirValueKind::Binary {
        op: actual,
        lhs,
        rhs,
    } = &value.kind
    else {
        return None;
    };
    (*actual == op).then(|| (place.clone(), lhs.clone(), rhs.clone()))
}

/// The `(destination, bias)` of `t = product + bias`.
fn bias_add(stmt: &MirStatement, product: &MirPlace) -> Option<(MirPlace, MirOperand)> {
    let (place, lhs, rhs) = binary(stmt, MirBinOp::Add)?;
    reads(&lhs, product)
        .then(|| (place.clone(), rhs.clone()))
        .or_else(|| reads(&rhs, product).then(|| (place, lhs.clone())))
}

/// The place base written by each Assign in `stmts`, keyed by that Assign's MirValueId.
fn assign_value_bases(stmts: &[MirStatement]) -> FxHashMap<MirValueId, MirPlaceBase> {
    let mut defs = FxHashMap::default();
    for stmt in stmts {
        if let MirStatementKind::Assign { place, value } = &stmt.kind {
            defs.insert(value.id, base(place));
        }
    }
    defs
}

/// How many times a place is written or read through its projections, counting the base
/// slot itself and any index operand read along the projection path.
fn place_uses(
    place: &MirPlace,
    target: &MirPlaceBase,
    defs: &FxHashMap<MirValueId, MirPlaceBase>,
) -> usize {
    let mut count = usize::from(&place.base == target);
    for projection in &place.projections {
        let operand = match projection {
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => operand,
            _ => continue,
        };
        count = count.saturating_add(operand_uses(operand, target, defs));
    }
    count
}

/// How many times `operand` reads the slot behind `target`.
///
/// A `Value` naming an Assign's MirValueId reads the same computed result stored in
/// that Assign's place. Unresolved Value ids contribute `usize::MAX` so the
/// sole-consumer check fails closed.
fn operand_uses(
    operand: &MirOperand,
    target: &MirPlaceBase,
    defs: &FxHashMap<MirValueId, MirPlaceBase>,
) -> usize {
    match operand {
        MirOperand::Place(place) => place_uses(place, target, defs),
        MirOperand::Temp(temp) => usize::from(*target == MirPlaceBase::Temp(*temp)),
        MirOperand::Value(id) => match defs.get(id) {
            Some(defined) => usize::from(defined == target),
            None => usize::MAX,
        },
        MirOperand::Constant(_) => 0,
    }
}

/// How many times the statements from `from` read or write the local behind `place`.
///
/// Fail-closed: every statement and value form that can carry an operand is traversed
/// (`Operand`, `TensorExtent`, `Construct` aggregates, closure environments, option
/// payloads, call callees, `MirOperand::Value`), and any form this count does not
/// understand contributes `usize::MAX`, so `sole` can never pass over an uncounted
/// consumer.
#[allow(unreachable_patterns)] // the wildcard is the fail-closed sentinel for future forms
fn uses(stmts: &[MirStatement], from: usize, place: &MirPlace) -> usize {
    let target = base(place);
    let defs = assign_value_bases(stmts);
    let mentions = |operand: &MirOperand| operand_uses(operand, &target, &defs);
    let mut count = 0usize;
    for stmt in &stmts[from..] {
        match &stmt.kind {
            MirStatementKind::Assign { place, value } => {
                count = count.saturating_add(place_uses(place, &target, &defs));
                count = match &value.kind {
                    MirValueKind::Operand(operand) => count.saturating_add(mentions(operand)),
                    MirValueKind::Unary { operand, .. } => count.saturating_add(mentions(operand)),
                    MirValueKind::Binary { lhs, rhs, .. } => count
                        .saturating_add(mentions(lhs))
                        .saturating_add(mentions(rhs)),
                    MirValueKind::TensorExtent { tensor, .. } => {
                        count.saturating_add(mentions(tensor))
                    }
                    MirValueKind::Closure(closure) => {
                        count.saturating_add(mentions(&closure.environment))
                    }
                    MirValueKind::Option(op) => match op {
                        MirOptionOp::None => count,
                        MirOptionOp::Some(operand)
                        | MirOptionOp::IsNil(operand)
                        | MirOptionOp::IsNotNil(operand) => count.saturating_add(mentions(operand)),
                        MirOptionOp::Unwrap { value, .. } => count.saturating_add(mentions(value)),
                        MirOptionOp::Coalesce { value, fallback } => count
                            .saturating_add(mentions(value))
                            .saturating_add(mentions(fallback)),
                        MirOptionOp::Chain { .. } => usize::MAX,
                    },
                };
            }
            MirStatementKind::Call {
                destination,
                callee,
                args,
            } => {
                count = count.saturating_add(
                    destination
                        .as_ref()
                        .map_or(0, |d| place_uses(d, &target, &defs)),
                );
                count = args
                    .iter()
                    .fold(count, |acc, arg| acc.saturating_add(mentions(arg)));
                count = match callee {
                    MirCallee::Closure(closure) => {
                        count.saturating_add(mentions(&closure.environment))
                    }
                    MirCallee::Value(operand) => count.saturating_add(mentions(operand)),
                    MirCallee::Function(_) | MirCallee::Definition { .. } => count,
                };
            }
            MirStatementKind::RuntimeCall {
                destination,
                call: MirRuntimeCall { args, .. },
            } => {
                count = count.saturating_add(
                    destination
                        .as_ref()
                        .map_or(0, |d| place_uses(d, &target, &defs)),
                );
                count = args
                    .iter()
                    .fold(count, |acc, arg| acc.saturating_add(mentions(arg)));
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                count = count.saturating_add(place_uses(destination, &target, &defs));
                let operands: Vec<&MirOperand> = match &aggregate.fields {
                    MirAggregateFields::Ordered(items) => items
                        .iter()
                        .map(|item| match item {
                            MirAggregateItem::Operand(operand)
                            | MirAggregateItem::Spread(operand) => operand,
                        })
                        .collect(),
                    MirAggregateFields::Named(fields) => {
                        fields.iter().map(|field| &field.value).collect()
                    }
                    MirAggregateFields::Keyed(fields) => fields
                        .iter()
                        .flat_map(|field| [&field.key, &field.value])
                        .collect(),
                };
                count = operands
                    .iter()
                    .fold(count, |acc, op| acc.saturating_add(mentions(op)));
            }
            _ => count = usize::MAX,
        }
    }
    count
}

/// Whether `place` has at most one reader after its definition at index `defined`. A chain's
/// final value is read past the chain (it is the kernel's output or a later statement's
/// operand), so zero readers inside the slice is a complete chain, never a missing one; two is
/// a second consumer and falls back.
fn sole(stmts: &[MirStatement], defined: usize, place: &MirPlace) -> bool {
    uses(stmts, defined + 1, place) <= 1
}

/// Consume `t = product + bias` at `cursor` when it is there; otherwise the product stands
/// unbias (`(product, None)`), leaving the cursor on the next statement.
fn take_bias(
    stmts: &[MirStatement],
    cursor: &mut usize,
    product: &MirPlace,
) -> Option<(MirPlace, Option<MirOperand>)> {
    match stmts.get(*cursor).and_then(|s| bias_add(s, product)) {
        Some((place, bias)) => {
            if !sole(stmts, *cursor, &place) {
                return None;
            }
            *cursor += 1;
            Some((place, Some(bias)))
        }
        None => Some((product.clone(), None)),
    }
}

/// Recognize the paired SwiGLU or GLU tail starting at `stmts[cursor]` over two already-validated
/// sole-consumer halves `(a, b)`.
///
/// Accepts optional `bias_a` and `bias_b` adds in either order, followed by either
/// `s = silu(ta); y = s * tb` (or `tb * s`) for SwiGLU or `g = sigmoid(tb); y = ta * g`
/// (or `g * ta`) for GLU. Returns `(epilogue, destination, consumed_stmts, eliminated_tail)`.
fn recognize_paired_tail(
    stmts: &[MirStatement],
    mut cursor: usize,
    a: &MirPlace,
    b: &MirPlace,
    calls: &EpilogueCalls,
) -> Option<(GemmEpilogue, MirPlace, usize, Vec<MirPlace>)> {
    let mut ta = a.clone();
    let mut tb = b.clone();
    let mut bias_a: Option<MirOperand> = None;
    let mut bias_b: Option<MirOperand> = None;
    let mut eliminated = Vec::new();
    // Accept optional bias adds for `a` and `b` in either order, at most once each.
    for _ in 0..2 {
        let Some(stmt) = stmts.get(cursor) else {
            break;
        };
        if bias_a.is_none()
            && let Some((place, bias)) = bias_add(stmt, a)
        {
            if uses(stmts, cursor + 1, &place) != 1 || place == *a || place == *b || place == tb {
                return None;
            }
            ta = place.clone();
            bias_a = Some(bias);
            eliminated.push(place);
            cursor += 1;
            continue;
        }
        if bias_b.is_none()
            && let Some((place, bias)) = bias_add(stmt, b)
        {
            if uses(stmts, cursor + 1, &place) != 1 || place == *a || place == *b || place == ta {
                return None;
            }
            tb = place.clone();
            bias_b = Some(bias);
            eliminated.push(place);
            cursor += 1;
            continue;
        }
        break;
    }
    if cursor + 1 >= stmts.len() {
        return None;
    }
    let gate = &stmts[cursor];
    let product = &stmts[cursor + 1];
    if let Some((s, arg)) = unary_call(gate, calls.silu) {
        if !reads(&arg, &ta) || uses(stmts, cursor + 1, &s) != 1 {
            return None;
        }
        let (dest, lhs, rhs) = binary(product, MirBinOp::Mul)?;
        let matches =
            (reads(&lhs, &s) && reads(&rhs, &tb)) || (reads(&lhs, &tb) && reads(&rhs, &s));
        if !matches {
            return None;
        }
        eliminated.push(s);
        return Some((
            GemmEpilogue::PairedSwiGLU { bias_a, bias_b },
            dest,
            cursor + 2,
            eliminated,
        ));
    }
    let (g, arg) = unary_call(gate, calls.sigmoid)?;
    if !reads(&arg, &tb) || uses(stmts, cursor + 1, &g) != 1 {
        return None;
    }
    let (dest, lhs, rhs) = binary(product, MirBinOp::Mul)?;
    let matches = (reads(&lhs, &ta) && reads(&rhs, &g)) || (reads(&lhs, &g) && reads(&rhs, &ta));
    if !matches {
        return None;
    }
    eliminated.push(g);
    Some((
        GemmEpilogue::PairedGlu { bias_a, bias_b },
        dest,
        cursor + 2,
        eliminated,
    ))
}

/// Recognize the epilogue of one product in the statements that follow it, returning the full
/// [`FusedEpilogue`] metadata (output destination, consumed statements, eliminated intermediates,
/// and paired-weight form when a concatenated `[2N, K]` product is split into gate/up halves).
#[must_use]
pub fn recognize_chain(
    stmts: &[MirStatement],
    product: &MirPlace,
    layout: MirScalarLayout,
    deterministic: bool,
    calls: &EpilogueCalls,
) -> Option<FusedEpilogue> {
    if !layout_supported(layout) || stmts.len() < 2 {
        return None;
    }
    // Concatenated `[2N, K]` product split into two contiguous halves feeding SwiGLU/GLU.
    if uses(stmts, 1, product) == 2 {
        return recognize_concatenated_chain(stmts, product, None, layout, deterministic, calls);
    }
    if !sole(stmts, 0, product) {
        return None;
    }
    let mut cursor = 1;
    // silu(product)
    if let Some((dest, arg)) = unary_call(&stmts[1], calls.silu) {
        return reads(&arg, product).then(|| FusedEpilogue {
            epilogue: GemmEpilogue::Silu,
            destination: dest,
            consumed_stmts: 2,
            eliminated: vec![product.clone()],
            paired_weights: None,
        });
    }
    // residual = residual + (scale * product)
    if let Some((scaled, lhs, rhs)) = binary(&stmts[1], MirBinOp::Mul) {
        let scale = if reads(&lhs, product) {
            rhs.clone()
        } else if reads(&rhs, product) {
            lhs.clone()
        } else {
            return None;
        };
        if !sole(stmts, 1, &scaled) {
            return None;
        }
        let (residual, add_lhs, add_rhs) = binary(stmts.get(2)?, MirBinOp::Add)?;
        let reads_residual = reads(&add_lhs, &residual) || reads(&add_rhs, &residual);
        let reads_scaled = reads(&add_lhs, &scaled) || reads(&add_rhs, &scaled);
        if !(reads_residual && reads_scaled) || reads(&scale, &residual) {
            return None;
        }
        return (!deterministic).then(|| FusedEpilogue {
            epilogue: GemmEpilogue::ScaledResidual {
                residual: residual.clone(),
                scale,
            },
            destination: residual,
            consumed_stmts: 3,
            eliminated: vec![product.clone(), scaled],
            paired_weights: None,
        });
    }
    let (biased, bias) = take_bias(stmts, &mut cursor, product)?;
    if let Some(bias) = bias {
        let activated = stmts.get(cursor).and_then(|s| unary_call(s, calls.silu));
        return match activated {
            Some((dest, arg)) if reads(&arg, &biased) => Some(FusedEpilogue {
                epilogue: GemmEpilogue::BiasSilu { bias },
                destination: dest,
                consumed_stmts: cursor + 1,
                eliminated: vec![product.clone(), biased],
                paired_weights: None,
            }),
            _ => Some(FusedEpilogue {
                epilogue: GemmEpilogue::Bias { bias },
                destination: biased,
                consumed_stmts: cursor,
                eliminated: vec![product.clone()],
                paired_weights: None,
            }),
        };
    }
    None
}

/// Recognize the epilogue of one product in the statements that follow it.
///
/// `stmts` are the block's statements from the product's own statement onward, `product` the
/// place it wrote and `layout` its element layout. Pointwise and scaled-residual chains require
/// a single reader of `product`; a concatenated `[2N, K]` product requires exactly two readers
/// that partition it into contiguous equal-width `[0..N)` and `[N..2N)` halves feeding paired
/// SwiGLU or GLU. Under `deterministic`, in-place residual accumulation and paired products
/// are refused.
#[must_use]
pub fn recognize(
    stmts: &[MirStatement],
    product: &MirPlace,
    layout: MirScalarLayout,
    deterministic: bool,
    calls: &EpilogueCalls,
) -> Option<GemmEpilogue> {
    recognize_chain(stmts, product, layout, deterministic, calls).map(|fused| fused.epilogue)
}

/// Recognize a paired SwiGLU or GLU epilogue over one concatenated `[2N, K]` product whose
/// output is split into contiguous `[0..N)` and `[N..2N)` halves, optionally checking the
/// product's static `[rows, cols]` shape.
///
/// Refused under `deterministic`, on unsupported layouts, when `product` or any half/intermediate
/// has another consumer, or when the slice bounds/axes do not partition `shape`.
#[must_use]
pub fn recognize_concatenated_chain(
    stmts: &[MirStatement],
    product: &MirPlace,
    shape: Option<ConcatenatedShape>,
    layout: MirScalarLayout,
    deterministic: bool,
    calls: &EpilogueCalls,
) -> Option<FusedEpilogue> {
    if !layout_supported(layout) || deterministic || stmts.len() < 4 {
        return None;
    }
    if let Some(s) = shape
        && (s.cols == 0 || !s.cols.is_multiple_of(2))
    {
        return None;
    }
    let halves = extract_concatenated_halves(stmts, product, shape)?;
    let (epilogue, destination, consumed_stmts, tail_eliminated) =
        recognize_paired_tail(stmts, halves.next_cursor, &halves.a, &halves.b, calls)?;
    let mut eliminated = vec![product.clone(), halves.a, halves.b];
    eliminated.extend(tail_eliminated);
    Some(FusedEpilogue {
        epilogue,
        destination,
        consumed_stmts,
        eliminated,
        paired_weights: Some(PairedWeightForm::Concatenated {
            half_width: halves.half_width,
        }),
    })
}

/// Recognize a paired gate/up chain over two distinct products `a` and `b` that share their
/// left operand, returning the full [`FusedEpilogue`] lowering metadata.
#[must_use]
pub fn recognize_paired_chain(
    stmts: &[MirStatement],
    a: &MirPlace,
    b: &MirPlace,
    layout: MirScalarLayout,
    deterministic: bool,
    calls: &EpilogueCalls,
) -> Option<FusedEpilogue> {
    if !layout_supported(layout) || deterministic || stmts.len() < 3 || a == b {
        return None;
    }
    if uses(stmts, 1, a) != 1 || uses(stmts, 1, b) != 1 {
        return None;
    }
    let (epilogue, destination, consumed_stmts, tail_eliminated) =
        recognize_paired_tail(stmts, 1, a, b, calls)?;
    let mut eliminated = vec![a.clone(), b.clone()];
    eliminated.extend(tail_eliminated);
    Some(FusedEpilogue {
        epilogue,
        destination,
        consumed_stmts,
        eliminated,
        paired_weights: Some(PairedWeightForm::Separate),
    })
}

/// Recognize a paired gate/up chain over two products `a` and `b` that share their left operand.
///
/// The chain is `ta = a (+ bias_a)?; tb = b (+ bias_b)?; s = silu(ta); y = s * tb` (SwiGLU) or
/// `g = sigmoid(tb); y = ta * g` (GLU); each product and intermediate is read once. Paired
/// products are refused under `deterministic`: the two contractions interleave.
#[must_use]
pub fn recognize_paired(
    stmts: &[MirStatement],
    a: &MirPlace,
    b: &MirPlace,
    layout: MirScalarLayout,
    deterministic: bool,
    calls: &EpilogueCalls,
) -> Option<GemmEpilogue> {
    recognize_paired_chain(stmts, a, b, layout, deterministic, calls).map(|fused| fused.epilogue)
}

/// Recognize a full MIR matmul-epilogue block starting at `stmts[0]`:
///
/// - Two `TensorMatMul` calls sharing their left operand `X` (separate `W_gate`, `W_up`) followed
///   by a paired SwiGLU/GLU epilogue (`PairedWeightForm::Separate`);
/// - Pre-sliced concatenated `[2N, K]` weights (`w_gate = TensorSlice(W, 0, N)`,
///   `w_up = TensorSlice(W, N, 2N)`, with optional `TensorTranspose`) feeding two `TensorMatMul`
///   calls sharing `X` (`PairedWeightForm::Concatenated`);
/// - One `TensorMatMul` call followed by bias, bias+SiLU, SiLU, scaled residual, or concatenated
///   `[2N, K]` output slices feeding SwiGLU/GLU.
#[must_use]
pub fn recognize_matmul_block(
    stmts: &[MirStatement],
    layout: MirScalarLayout,
    deterministic: bool,
    calls: &EpilogueCalls,
) -> Option<FusedEpilogue> {
    if !layout_supported(layout) || stmts.is_empty() {
        return None;
    }
    // Pattern 1: pre-sliced concatenated `[2N, K]` weight `W` -> optional transposes -> two matmuls sharing `X`.
    if !deterministic
        && stmts.len() >= 6
        && let Some((w_first_src, half_width, w_a, w_b, mut cursor, mut pre_eliminated)) =
            extract_presliced_weight_halves(stmts)
    {
        // Optional pair of transposes on `w_a` and `w_b` (`[N, K] -> [K, N]`).
        let mut mat_w_a = w_a.clone();
        let mut mat_w_b = w_b.clone();
        if let Some((t_a, src_a)) = stmts.get(cursor).and_then(transpose_call)
            && let Some((t_b, src_b)) = stmts.get(cursor + 1).and_then(transpose_call)
            && reads(&src_a, &w_a)
            && reads(&src_b, &w_b)
            && uses(stmts, cursor + 1, &t_a) == 1
            && uses(stmts, cursor + 2, &t_b) == 1
        {
            pre_eliminated.push(t_a.clone());
            pre_eliminated.push(t_b.clone());
            mat_w_a = t_a;
            mat_w_b = t_b;
            cursor += 2;
        }
        let (a, lhs_a, rhs_a) = stmts.get(cursor).and_then(matmul_call)?;
        let (b, lhs_b, rhs_b) = stmts.get(cursor + 1).and_then(matmul_call)?;
        if lhs_a != lhs_b
            || !reads(&rhs_a, &mat_w_a)
            || !reads(&rhs_b, &mat_w_b)
            || reads(&lhs_a, &w_first_src)
            || a == b
            || uses(stmts, cursor + 1, &a) != 1
            || uses(stmts, cursor + 2, &b) != 1
        {
            return None;
        }
        let (epilogue, destination, consumed_stmts, tail_eliminated) =
            recognize_paired_tail(stmts, cursor + 2, &a, &b, calls)?;
        pre_eliminated.push(a);
        pre_eliminated.push(b);
        pre_eliminated.extend(tail_eliminated);
        return Some(FusedEpilogue {
            epilogue,
            destination,
            consumed_stmts,
            eliminated: pre_eliminated,
            paired_weights: Some(PairedWeightForm::Concatenated { half_width }),
        });
    }
    // Pattern 2: two `TensorMatMul` calls sharing their left operand `X`.
    if let Some((a, lhs_a, _)) = matmul_call(&stmts[0])
        && let Some((b, lhs_b, _)) = stmts.get(1).and_then(matmul_call)
    {
        // `b` must share `X` and must not read `a` (no data dependency between paired products).
        if lhs_a != lhs_b || a == b || uses(stmts, 1, &a) != 1 {
            return None;
        }
        let mut fused = recognize_paired_chain(&stmts[1..], &a, &b, layout, deterministic, calls)?;
        // `stmts[0]` (`a = matmul(...)`) is also absorbed into the fused launch.
        fused.consumed_stmts += 1;
        return Some(fused);
    }
    // Pattern 3: single `TensorMatMul` followed by pointwise, residual, or output-split concatenated chain.
    let (product, _, _) = matmul_call(&stmts[0])?;
    recognize_chain(stmts, &product, layout, deterministic, calls)
}

fn extract_presliced_weight_halves(
    stmts: &[MirStatement],
) -> Option<(MirPlace, u64, MirPlace, MirPlace, usize, Vec<MirPlace>)> {
    let MirStatementKind::RuntimeCall { call, .. } = &stmts[0].kind else {
        return None;
    };
    if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorSlice) {
        return None;
    }
    let weight = place_of(call.args.first()?)?.clone();
    let (d1, s1, e1) = tensor_slice_1d(&stmts[0], &weight)?;
    let (d2, s2, e2) = tensor_slice_1d(stmts.get(1)?, &weight)?;
    let (first_is_1, half_width) = validate_half_pair(s1, e1, s2, e2, None)?;
    let ((w_a, a_idx), (w_b, b_idx)) = if first_is_1 {
        ((d1, 0), (d2, 1))
    } else {
        ((d2, 1), (d1, 0))
    };
    if w_a == w_b || w_a == weight || w_b == weight {
        return None;
    }
    if uses(stmts, a_idx + 1, &w_a) != 1 || uses(stmts, b_idx + 1, &w_b) != 1 {
        return None;
    }
    Some((
        weight,
        half_width,
        w_a.clone(),
        w_b.clone(),
        2,
        vec![w_a, w_b],
    ))
}

/// Lower a recognized [`FusedEpilogue`] to a single-stage KIR [`Program`] on a target with a
/// native `f32` fragment row (such as Metal `8x8x8`), applying the epilogue directly on the
/// accumulator fragment(s) with no intermediate `[M, N]` or `[M, 2N]` buffer materialization.
///
/// Returns `None` if the target has no `f32` fragment row at `tier`, if `determinism` is
/// [`Determinism::Deterministic`] for a paired or scaled-residual epilogue, or if the epilogue
/// cannot convert to KIR.
#[must_use]
pub fn lower_fused_gemm_tile(
    name: &str,
    fused: &FusedEpilogue,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    scale_literal: f32,
) -> Option<Program> {
    let entry = target.fragment(ScalarType::F32, tier)?;
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape: entry.shape,
    };
    let is_paired = matches!(
        fused.epilogue,
        GemmEpilogue::PairedSwiGLU { .. } | GemmEpilogue::PairedGlu { .. }
    );
    let is_residual = matches!(fused.epilogue, GemmEpilogue::ScaledResidual { .. });
    if determinism == Determinism::Deterministic && (is_paired || is_residual) {
        return None;
    }
    let tile_n = u32::from(spec.shape.n);
    let tile_k = u32::from(spec.shape.k);
    let mut kb = KernelBuilder::new(name);
    let x = kb.buffer("x", ScalarType::F32, Access::Read);
    let a_frag = kb.frag_load(spec, x.at(lit_u32(0)), lit_u32(tile_k), false);
    let acc = kb.frag_fill(spec, lit_f32(0.0));
    let (gate, out_pitch) = match fused.paired_weights {
        Some(PairedWeightForm::Separate) => {
            let w_gate = kb.buffer("w_gate", ScalarType::F32, Access::Read);
            let w_up = kb.buffer("w_up", ScalarType::F32, Access::Read);
            let b_gate = kb.frag_load(spec, w_gate.at(lit_u32(0)), lit_u32(tile_n), false);
            let b_up = kb.frag_load(spec, w_up.at(lit_u32(0)), lit_u32(tile_n), false);
            let gate_acc = kb.frag_fill(spec, lit_f32(0.0));
            kb.tile_mma(spec, a_frag, b_gate, acc);
            kb.tile_mma(spec, a_frag, b_up, gate_acc);
            (Some(gate_acc), tile_n)
        }
        Some(PairedWeightForm::Concatenated { half_width }) => {
            let half = u32::try_from(half_width).ok()?;
            let concat_pitch = half.checked_mul(2)?;
            let w_concat = kb.buffer("w_concat", ScalarType::F32, Access::Read);
            let b_gate = kb.frag_load(spec, w_concat.at(lit_u32(0)), lit_u32(concat_pitch), false);
            let b_up = kb.frag_load(
                spec,
                w_concat.at(lit_u32(half)),
                lit_u32(concat_pitch),
                false,
            );
            let gate_acc = kb.frag_fill(spec, lit_f32(0.0));
            kb.tile_mma(spec, a_frag, b_gate, acc);
            kb.tile_mma(spec, a_frag, b_up, gate_acc);
            (Some(gate_acc), half.max(tile_n))
        }
        None => {
            let w = kb.buffer("w", ScalarType::F32, Access::Read);
            let b_frag = kb.frag_load(spec, w.at(lit_u32(0)), lit_u32(tile_n), false);
            kb.tile_mma(spec, a_frag, b_frag, acc);
            (None, tile_n)
        }
    };
    let (out_place, kir_epilogue) = match &fused.epilogue {
        GemmEpilogue::Bias { .. } | GemmEpilogue::BiasSilu { .. } => {
            let bias = kb.buffer("bias", ScalarType::F32, Access::Read);
            let out = kb.buffer("out", ScalarType::F32, Access::Write);
            let ep = fused.epilogue.to_kir(
                &|_| Some(bias.at(lit_u32(0))),
                &|_| None,
                &|_| None,
                None,
            )?;
            (out.at(lit_u32(0)), ep)
        }
        GemmEpilogue::Silu => {
            let out = kb.buffer("out", ScalarType::F32, Access::Write);
            let ep = fused
                .epilogue
                .to_kir(&|_| None, &|_| None, &|_| None, None)?;
            (out.at(lit_u32(0)), ep)
        }
        GemmEpilogue::ScaledResidual { .. } => {
            let residual = kb.buffer("residual", ScalarType::F32, Access::ReadWrite);
            let ep = fused.epilogue.to_kir(
                &|_| None,
                &|_| Some(lit_f32(scale_literal)),
                &|_| Some(residual.at(lit_u32(0))),
                None,
            )?;
            (residual.at(lit_u32(0)), ep)
        }
        GemmEpilogue::PairedSwiGLU { bias_a, bias_b }
        | GemmEpilogue::PairedGlu { bias_a, bias_b } => {
            let ba_buf = bias_a.as_ref().map(|op| {
                (
                    op.clone(),
                    kb.buffer("bias_a", ScalarType::F32, Access::Read),
                )
            });
            let bb_buf = match (bias_a, bias_b) {
                (Some(a), Some(b)) if a == b => ba_buf.clone(),
                (_, Some(op)) => Some((
                    op.clone(),
                    kb.buffer("bias_b", ScalarType::F32, Access::Read),
                )),
                (_, None) => None,
            };
            let out = kb.buffer("out", ScalarType::F32, Access::Write);
            let ep = fused.epilogue.to_kir(
                &|op| {
                    if let Some((expected, buf)) = &ba_buf
                        && op == expected
                    {
                        return Some(buf.at(lit_u32(0)));
                    }
                    if let Some((expected, buf)) = &bb_buf
                        && op == expected
                    {
                        return Some(buf.at(lit_u32(0)));
                    }
                    None
                },
                &|_| None,
                &|_| None,
                gate,
            )?;
            (out.at(lit_u32(0)), ep)
        }
    };
    kb.frag_store_epilogue(acc, out_place, lit_u32(out_pitch), kir_epilogue);
    let mut program = ProgramBuilder::new(name, target, tier);
    program.determinism(determinism);
    program.stage(
        kb.finish(),
        Launch::linear(Size::lit(u64::from(target.subgroup_width)), Size::lit(1)),
    );
    Some(program.build())
}
