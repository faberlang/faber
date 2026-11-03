//! Loop-source recognition and Lean source for structural unroll correspondence.
//!
//! The report collector supplies an `Itera` head from HIR with its matching type/index arena.
//! This file reconstructs literal range values or flat indices for selected static arrays and
//! tensors. It does not read a record produced by the unroller, inspect a loop body, rewrite HIR,
//! or repeat the pass's cumulative/nested budget, mask, and purity checks. A recognized source
//! therefore identifies a structural candidate, not proof that the pass accepted that loop.
//!
//! The Lean model uses integer lane lists, one abstract statement per lane, and an arbitrary
//! aborting step function. It states correspondence of that abstract source loop and the spliced
//! sequence in source/failure order. It does not relate numeric loop bodies or emitted machine
//! code. The per-record theorem specializes equality at a `Nat` accumulator initialized to zero;
//! lane-list equality also appears as a separate generic theorem in the prelude.
//!
//! `report` packages route facts, and `lean_checker` assembles/checks the generated source. Here,
//! source declines return `None` without diagnostics and emitters return unchecked strings. There
//! is no I/O, tool execution, or mutation of input arenas. Recognition allocates lane vectors;
//! the tensor path currently materializes its vector before testing the lane budget, so that
//! budget is not an allocation guard. Invalid arena IDs and an empty tensor tuple shape can
//! panic; callers must not infer a total fail-closed validator from this optional result.

use crate::hir::{HirExpression, HirExpressionKind, HirIteraMode, HirLiteral, HirRangeKind, HirUnOp};
use crate::semantic::passes::air_unroll::UNROLL_BUDGET;
use crate::semantic::{IndexExpr, Type, TypeTable};

/// Loop-source family modeled by the unroll theorem generator.
///
/// A route identifies how lane values were reconstructed, not whether the semantic pass
/// approved the loop body or its function-wide expansion charge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnrollRoute {
    /// `itera ab` over a concrete literal interval. Lanes are the enumerated
    /// range values in source order.
    Ab,
    /// `itera ex` over a statically shaped source (bounded array or tensor).
    /// Lanes are flat indices `0..count` in source order, excluding `count`; multidimensional
    /// coordinates are abstracted away using the pass's row-major enumeration order.
    Ex,
}

/// Reconstructed source-route facts for one recognized loop head.
///
/// These facts do not carry body admission, cumulative budget consumption, or a checked proof.
/// An empty `lanes` vector is a valid zero-iteration source, not a declined recognition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnrollRouteFacts {
    /// Which source family determines the lane sequence: literal interval or static collection.
    pub route: UnrollRoute,
    /// Literal interval values for `Ab`, flat indices for `Ex`, always in source order.
    /// An empty vector represents no iterations; there is no sentinel lane.
    pub lanes: Vec<i64>,
}

/// Reconstruct a lane sequence for a supported loop source within the standalone lane limit.
///
/// `source` and all referenced type/index IDs must come from `types`' analyzed module.
/// `coordinates` is the number of coordinate binders, not the rank or flat lane count. `Ab`
/// accepts literal intervals and ignores `coordinates`. `Ex` peels aliases and one access
/// wrapper, then accepts a full bounded-array literal or a tensor with literal dimensions.
/// Tensor coordinate-free recognition requires rank one; coordinate-bearing tensor recognition
/// requires binder count equal to rank. The bounded-array branch does not check binder count.
///
/// `Some` owns the reconstructed values, including an empty vector for a zero-iteration source.
/// `None` covers `De`, unsupported syntax, unknown types/shapes, non-full array literals, tensor
/// rank mismatches, nonpositive strides, integer/count overflow, and a lane count above
/// `UNROLL_BUDGET`. No constant folder, body admission, or cumulative/nested budget is consulted.
/// A decline carries no diagnostic and the report collector creates no obligation for it.
///
/// # Panics
///
/// Out-of-bounds type/index IDs panic in arena lookup; traversed alias chains must be acyclic.
/// Coordinate-free recognition of a tensor with an empty tuple shape currently indexes an empty
/// dimension vector and panics. Tensor lane allocation precedes the budget check and can demand
/// memory proportional to the full static count, even for a source that will later decline.
#[must_use]
pub fn unroll_route_facts(
    mode: HirIteraMode,
    coordinates: usize,
    source: &HirExpression,
    types: &TypeTable,
) -> Option<UnrollRouteFacts> {
    match mode {
        HirIteraMode::Ab => {
            let lanes = concrete_interval_values(source)?;
            within_budget(lanes.len()).then_some(UnrollRouteFacts { route: UnrollRoute::Ab, lanes })
        }
        HirIteraMode::Ex => {
            let count = i64::try_from(static_lane_count(coordinates, source, types)?).ok()?;
            let lanes: Vec<i64> = (0..count).collect();
            within_budget(lanes.len()).then_some(UnrollRouteFacts { route: UnrollRoute::Ex, lanes })
        }
        HirIteraMode::De => None,
    }
}

/// Bound a single recognized lane list by the pass's shared limit constant.
/// This does not account for preceding loops or multiplication by enclosing copy counts, which
/// the actual unroller charges against its per-function budget.
fn within_budget(lane_count: usize) -> bool {
    lane_count <= UNROLL_BUDGET
}

/// Enumerate a literal interval with positive stride and direction chosen from its bounds.
///
/// Empty intervals succeed. Checked stepping can decline even after an inclusive endpoint has
/// been appended, because the next step is still computed. Oversized ranges stop with `None`
/// after a bounded prefix; the final `within_budget` also rejects a completed over-limit list.
/// Bounds and stride are literals or directly negated literals, not folded expressions.
fn concrete_interval_values(source: &HirExpression) -> Option<Vec<i64>> {
    let HirExpressionKind::Intervallum { start, end, step, kind } = &source.kind else {
        return None;
    };
    let start = literal_i64(start)?;
    let end = literal_i64(end)?;
    let stride = match step {
        Some(step) => literal_i64(step)?,
        None => 1,
    };
    // The step is a positive stride; the bounds pick the direction.
    if stride <= 0 {
        return None;
    }
    let step = if start <= end { stride } else { -stride };
    let mut values = Vec::new();
    let mut current = start;
    while range_holds(current, end, step, *kind) {
        if values.len() > UNROLL_BUDGET {
            return None;
        }
        values.push(current);
        current = current.checked_add(step)?;
    }
    Some(values)
}

/// Whether `current` is still inside the half-open or closed interval ended
/// by `end`, honoring the direction picked from the bounds.
fn range_holds(current: i64, end: i64, step: i64, kind: HirRangeKind) -> bool {
    match kind {
        HirRangeKind::Exclusive if step > 0 => current < end,
        HirRangeKind::Exclusive => current > end,
        HirRangeKind::Inclusive if step > 0 => current <= end,
        HirRangeKind::Inclusive => current >= end,
    }
}

/// Read an integer literal or one direct negation, without constant evaluation.
/// The unsigned magnitude must fit `i64` before negation, so the minimum signed value's
/// magnitude is not recognized through this route. Every other shape returns `None`.
fn literal_i64(expr: &HirExpression) -> Option<i64> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => i64::try_from(*value).ok(),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Int(value)) => i64::try_from(*value).ok().map(|n| -n),
            _ => None,
        },
        _ => None,
    }
}

/// Resolve a full literal bounded array or a tensor's literal shape to a flat lane count.
///
/// The array branch ignores coordinate arity and requires literal length equal to capacity;
/// it does not consult the pass's broader same-block immutable-length facts. Tensor coordinate
/// rules are checked here and dimensions are multiplied with overflow checking. Aliases and
/// one access marker are peeled by the type table. No budget or allocation bound is applied by
/// this helper; missing/unsupported facts return `None`, not an inferred extent.
fn static_lane_count(coordinates: usize, source: &HirExpression, types: &TypeTable) -> Option<usize> {
    let ty = source.ty?;
    let (_, ty) = types.peel_access_marker(ty);
    match types.get(ty) {
        Type::BoundedArray { capacity, .. } => {
            let IndexExpr::Literal(capacity) = types.get_index(*capacity) else {
                return None;
            };
            let capacity = usize::try_from(*capacity).ok()?;
            // The pass requires a proven exact length; the recognizer admits
            // the immutable array-literal construction site directly.
            let length = literal_array_length(source)?;
            (length == capacity).then_some(capacity)
        }
        Type::Tensor(_, shape) => {
            let dims: Vec<usize> = match types.get_index(*shape) {
                IndexExpr::Literal(count) => vec![usize::try_from(*count).ok()?],
                IndexExpr::Tuple(dims) => dims
                    .iter()
                    .map(|dim| match types.get_index(*dim) {
                        IndexExpr::Literal(value) => usize::try_from(*value).ok(),
                        _ => None,
                    })
                    .collect::<Option<_>>()?,
                _ => return None,
            };
            if coordinates == 0 {
                // Coordinate-free tensor recognition is limited to rank one; higher-rank
                // coordinates must be explicit so the iteration order is unambiguous.
                (dims.len() == 1).then_some(dims[0])
            } else {
                // Coordinate arity must match rank. Only the flat row-major lane identity
                // enters the proof model, not the tuple of per-axis coordinates.
                (coordinates == dims.len()).then_some(())?;
                dims.iter()
                    .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
            }
        }
        _ => None,
    }
}

/// Length of an array literal with no spread or inference holes: the one
/// construction site whose length is visible without a runtime fact.
fn literal_array_length(source: &HirExpression) -> Option<usize> {
    match &source.kind {
        HirExpressionKind::Array(elements)
            if elements
                .iter()
                .all(|element| matches!(element, crate::hir::HirArrayElement::Expr(_))) =>
        {
            Some(elements.len())
        }
        _ => None,
    }
}

/// Shared Lean declarations used by every generated unroll-equivalence
/// theorem.
///
/// The model carries lane values as `Int` (the pass enumerates `i64` lanes),
/// a per-lane binding block, and an aborting step function. Evaluation is
/// structural: it consumes lane identities and threads an arbitrary step's result without
/// implementing the numeric source body. Include this prelude before emitted loop theorems;
/// obtaining the string does not check it with Lean or connect it to a compiler transformation.
pub const UNROLL_PROOF_PRELUDE: &str = r"-- Machine-checked structural evidence for the AIR unroll route.
-- Structural only: lane sequences, splice order, and failure order. No
-- float type, no numeric-body semantics, no execution claim.

/-- Failure token: a lane aborts the whole form. -/
inductive LaneFailure where
  | abort : Int → LaneFailure

/-- One emitted straight-line statement: the lane's bound constants plus the
specialized body, collapsed to the lane value it carries. -/
inductive UnrollStmt where
  | lane : Int → UnrollStmt

def UnrollStmt.laneValue : UnrollStmt → Int
  | .lane value => value

/-- One lane step: consume the accumulator, continue or abort. -/
abbrev UnrollStep (α : Type u) := Int → α → Except LaneFailure α

/-- Source loop: consume the lane sequence in source order; the first
failing lane aborts the whole loop. -/
def sourceLaneLoop (step : UnrollStep α) : List Int → α → Except LaneFailure α
  | [], acc => .ok acc
  | lane :: rest, acc =>
      match step lane acc with
      | .ok acc' => sourceLaneLoop step rest acc'
      | .error e => .error e

/-- The binding block the unroll emits for one lane. -/
def laneBinding (lane : Int) : List UnrollStmt := [UnrollStmt.lane lane]

/-- The emitted form: one binding block per lane, spliced in source order. -/
def unrolledStraightLine : List Int → List UnrollStmt
  | [] => []
  | lane :: rest => laneBinding lane ++ unrolledStraightLine rest

/-- Sequential evaluation of the spliced straight-line bindings. -/
def evalUnrolled (step : UnrollStep α) : List UnrollStmt → α → Except LaneFailure α
  | [], acc => .ok acc
  | .lane lane :: rest, acc =>
      match step lane acc with
      | .ok acc' => evalUnrolled step rest acc'
      | .error e => .error e

def isAbort (result : Except LaneFailure α) : Bool :=
  match result with
  | .ok _ => false
  | .error _ => true

theorem evalUnrolled_append (step : UnrollStep α) (xs ys : List UnrollStmt) (acc : α) :
    evalUnrolled step (xs ++ ys) acc =
      (evalUnrolled step xs acc).bind (evalUnrolled step ys) := by
  induction xs generalizing acc with
  | nil => simp [evalUnrolled, Except.bind]
  | cons x xs ih =>
      cases x with
      | lane l =>
        simp only [List.cons_append, evalUnrolled]
        split
        · next acc' h => rw [ih acc']
        · next e h => simp [Except.bind]

/-- Lane-sequence equivalence: the lane constants carried by the emitted
straight-line bindings enumerate exactly the source lane sequence, in
source order. -/
theorem unrolledLanesMatchSource (lanes : List Int) :
    (unrolledStraightLine lanes).map UnrollStmt.laneValue = lanes := by
  induction lanes with
  | nil => rfl
  | cons lane rest ih =>
      simp [unrolledStraightLine, laneBinding, UnrollStmt.laneValue, ih]

/-- Source-order preservation: evaluating the spliced straight-line bindings
consumes the same lane sequence, varia the same order, with the same
accumulator chain as the source loop. -/
theorem unrollEvaluationPreservesSourceOrder (step : UnrollStep α) (lanes : List Int) (acc : α) :
    evalUnrolled step (unrolledStraightLine lanes) acc = sourceLaneLoop step lanes acc := by
  induction lanes generalizing acc with
  | nil => rfl
  | cons lane rest ih =>
      simp only [unrolledStraightLine, sourceLaneLoop]
      rw [evalUnrolled_append]
      simp only [evalUnrolled, laneBinding]
      split
      · next acc' h => exact ih acc'
      · next e h => rfl

/-- Failure-behavior preservation: the emitted straight-line form aborts
exactly when the source loop aborts, with the identical failure value
(the first failing lane). -/
theorem unrollFailureBehaviorPreserved (step : UnrollStep α) (lanes : List Int) (acc : α) :
    isAbort (evalUnrolled step (unrolledStraightLine lanes) acc) =
      isAbort (sourceLaneLoop step lanes acc) := by
  rw [unrollEvaluationPreservesSourceOrder]
";

/// Emit source/failure-order equality for the supplied concrete lane list.
///
/// The generated theorem uses a `Nat` accumulator starting at zero and quantifies an arbitrary
/// aborting step. It instantiates evaluation equality and abort-status equality; the prelude's
/// separate lane-list theorem is not included as a conjunct. Negative lane values and an empty
/// list are rendered as supplied, with no route or budget check.
///
/// The caller must provide a valid, fresh Lean declaration name and include
/// `UNROLL_PROOF_PRELUDE`. `name` is interpolated verbatim without validation. This returns
/// unchecked Lean source, not a proof result, and never launches the checker.
#[must_use]
pub fn emit_unroll_equivalence_theorem(name: &str, lanes: &[i64]) -> String {
    let lane_list = lanes
        .iter()
        .map(std::string::ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "theorem {name} (step : Int → Nat → Except LaneFailure Nat) :\n\
    evalUnrolled step (unrolledStraightLine [{lane_list}]) 0 =\n\
      sourceLaneLoop step [{lane_list}] 0 ∧\n\
    isAbort (evalUnrolled step (unrolledStraightLine [{lane_list}]) 0) =\n\
      isAbort (sourceLaneLoop step [{lane_list}] 0) :=\n\
  ⟨unrollEvaluationPreservesSourceOrder step [{lane_list}] 0,\n\
   by rw [unrollEvaluationPreservesSourceOrder step [{lane_list}] 0]⟩\n"
    )
}

#[cfg(test)]
#[path = "air_unroll_proof_test.rs"]
mod tests;
