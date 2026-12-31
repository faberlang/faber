//! Lane-wise register arithmetic, comparisons, logic, extrema, and masked selection.
//!
//! Binary/unary lowering in `lower.rs`, method dispatch in `runtime.rs`, and expression-valued
//! conditionals in `control.rs` call these builders with analyzed HIR and its matching type arena.
//! Analysis must already establish operator legality, boolean masks, compatible element types, and
//! matching register kinds/shapes; local operand classification is not a second typechecker.
//! Types and shape indexes must belong to that arena, with acyclic aliases; operand storage and
//! result temporaries belong to the current function. Tensor lifting lives in `tensor_lift.rs`;
//! register-register addition/subtraction and glyph products retain their dispatch in `runtime.rs`,
//! whose matrix arithmetic also reuses the lane sink and cell builder defined here.
//!
//! Vectors emit deferred `MirVectorOp` calls with lane-readable operands. The enclosing lowerer
//! expands those calls through `radix_mir::vector_expand` once widths are concrete, before
//! executable MIR validation; emitting a call here does not prove that its width can expand.
//! Matrices require literal dimensions no larger than four here and emit row-major scalar cells
//! immediately. Binary cells share `radix_mir::lane_op::LaneOp` with vector expansion; integer
//! result lanes apply the shared store conversion when requested, rather than a separate arithmetic
//! model. Completed results occupy fresh storage. Operands are lowered eagerly, including both
//! branches of a masked select; selection controls the chosen lanes, not branch evaluation.
//!
//! Specialization probes distinguish not applicable (`None`), success (`Some(Ok(value))`), and
//! applicable but failed (`Some(Err(_))`). Failures can record
//! `MirError`s, but missing assumed metadata sometimes fails without a diagnostic. Emission is not
//! transactional: callers must abandon a failed lowering, not try another route after an inner
//! failure. An open emission frontier is required. These routines mutate the current function's
//! storage, statements, diagnostics, and matrix-select blocks; final validation belongs to
//! `lower.rs`. No runtime call is executed, no diagnostic is rendered, and no files or processes
//! are accessed.

use super::runtime::matrix_cell_operand;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;
use radix_mir::lane_op::{LaneSink, lane_conversion, stored_lane};

/// Whether a mapped binary operator uses the same-kind register/register route here.
///
/// True division, comparisons, and boolean logic pair registers. Other mapped arithmetic still
/// supports register/scalar lifts, but register/register forms must continue through normal
/// dispatch. Returning `false` leaves the caller's operator-specific routes available rather than
/// treating every register pair as a lane-wise operation.
fn pairs_registers(lane: MirLaneOp) -> bool {
    matches!(
        lane,
        MirLaneOp::TrueDiv
            | MirLaneOp::Lt
            | MirLaneOp::Gt
            | MirLaneOp::LtEq
            | MirLaneOp::GtEq
            | MirLaneOp::Eq
            | MirLaneOp::NotEq
            | MirLaneOp::And
            | MirLaneOp::Or
    )
}

/// Type-family classification used to select a register-lowering route.
///
/// This records neither element type nor shape equality; callers retain those analyzed facts.
/// It is a dispatch classification, not a classification of all scalar language types: only the
/// explicit primitive and sized-numeric cases in `lift_operand` become `Scalar`.
#[derive(PartialEq, Eq)]
pub(super) enum LiftOperand {
    /// A register vector after peeling aliases and one access marker.
    Vector,
    /// A register matrix after peeling aliases and one access marker.
    Matrix,
    /// A `numerus`, `fractus`, or `bivalens` primitive, or any `SizedNumeric` type.
    Scalar,
    /// A missing expression type or any type outside the recognized families.
    ///
    /// This includes nullable registers; classification never asserts or unwraps their payloads.
    Other,
}

/// An already-lowered operand reused across the cells of a matrix result.
///
/// Storage belongs to the current function; scalar operands must remain usable wherever cells are
/// emitted, including across joins in a matrix select. Construction does not recheck element
/// compatibility or matrix dimensions. These variants retain operands, not snapshots: a place can
/// still refer to mutable source storage.
pub(super) enum LaneSource {
    /// Matrix storage read through `MatrixCell` projections at each requested row and column.
    ///
    /// The place may already have projections; requested cell coordinates are appended to them.
    Cells(MirPlace),
    /// One readable operand broadcast to every cell, without reevaluating its HIR expression.
    Scalar(MirOperand),
}

/// Adapter that emits the shared scalar lane rules into a function builder.
///
/// `LaneSink` operations allocate typed result temporaries and append assignments or runtime calls
/// at the builder's current CFG frontier; they do not execute arithmetic during compilation.
/// Supplied operand and result types must agree with the builder's type arena. The sink uses the
/// shared lane rule's requested types without independently inferring or checking them.
pub(super) struct MatrixLanes<'a, 'b> {
    /// Builder receiving lane statements; its current block must permit emission.
    ///
    /// Borrowed for the sink's lifetime so all lane temporaries belong to the same function.
    pub(super) builder: &'a mut FunctionBuilder<'b>,
    /// Source span attached to every generated lane statement and runtime call.
    pub(super) span: Span,
}

impl LaneSink for MatrixLanes<'_, '_> {
    /// Emit a scalar binary computation without introducing a separate register arithmetic rule.
    fn lane_binary(&mut self, op: MirBinOp, lhs: MirOperand, rhs: MirOperand, ty: MirType) -> MirOperand {
        self.builder
            .assign_temp(MirValueKind::Binary { op, lhs, rhs }, ty, self.span)
    }

    /// Materialize a cell operand when a shared lane rule needs a typed value rather than a place.
    fn lane_read(&mut self, operand: MirOperand, ty: MirType) -> MirOperand {
        self.builder
            .assign_temp(MirValueKind::Operand(operand), ty, self.span)
    }

    /// Preserve the checked-store site on a lane conversion; `None` means ordinary conversion.
    fn lane_convert(
        &mut self,
        value: MirOperand,
        source: MirType,
        target: MirType,
        store: Option<radix_hir::HirStoreSite>,
    ) -> MirOperand {
        self.builder.runtime_call_value(
            MirIntrinsic::Convert(lane_conversion(source, target, store)),
            vec![value],
            target,
            self.span,
        )
    }

    /// Emit a scalar runtime intrinsic with a fresh destination under the shared source span.
    fn lane_call(&mut self, intrinsic: MirIntrinsic, args: Vec<MirOperand>, ty: MirType) -> MirOperand {
        self.builder
            .runtime_call_value(intrinsic, args, ty, self.span)
    }
}

impl FunctionBuilder<'_> {
    /// Classify an analyzed operand after peeling aliases and one access-marker wrapper.
    ///
    /// Missing types and unrecognized carriers return `LiftOperand::Other` without diagnostics.
    /// Nullable carriers are not unwrapped. This does not check whether a particular operator is
    /// legal for the element type or whether two register shapes match.
    pub(super) fn lift_operand(&self, expr: &HirExpression) -> LiftOperand {
        let Some(ty) = expr.ty else {
            return LiftOperand::Other;
        };
        let payload = self.types.peel_access_marker(ty).1;
        match self.normalized_type(payload) {
            Type::Vector(..) => LiftOperand::Vector,
            Type::Matrix(..) => LiftOperand::Matrix,
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float | Primitive::Bool)
            | Type::SizedNumeric(..) => LiftOperand::Scalar,
            _ => LiftOperand::Other,
        }
    }

    /// Get a register's element type or, for any other carrier, its access-peeled semantic type.
    ///
    /// A missing expression type returns `None` without a diagnostic. Callers establish that a
    /// non-register carrier really is a scalar admissible for their lane operation.
    fn lift_lane_ty(&self, expr: &HirExpression) -> Option<MirType> {
        let ty = expr.ty?;
        let payload = self.types.peel_access_marker(ty).1;
        Some(match self.normalized_type(payload) {
            Type::Vector(element, _) | Type::Matrix(element, _) => MirType::semantic(*element),
            _ => MirType::semantic(payload),
        })
    }

    /// Try binary register lifting before the caller's scalar and register-product fallbacks.
    ///
    /// Mapped operators accept register/scalar operands on either side. Only `pairs_registers`
    /// operators take two vectors or two matrices here; mixed register kinds never match. Operand
    /// legality, boolean element types, and same-shape pairing must already be checked in HIR.
    /// Vector calls defer lane expansion; matrices immediately emit scalar cells and an aggregate.
    ///
    /// # Errors
    ///
    /// Outer `None` means an unmapped operator or unmatched operand pair, so the caller may
    /// continue dispatch. `Some(Err(_))` means a recognized lift failed and must not fall through;
    /// `Some(Ok(value))` is the lowered result. Errors can include missing result/operand metadata
    /// or unsupported matrix shape; an unmatched pair is rejected before either operand is lowered.
    pub(super) fn lower_register_lift_binary(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> LoweringProbe<MirOperand> {
        // Register comparisons produce a boolean mask, not one aggregate equality result. Keep
        // equality in the lane dispatcher rather than falling through to whole-value comparison.
        let lane = match op {
            HirBinOp::Add => MirLaneOp::Add,
            HirBinOp::Sub => MirLaneOp::Sub,
            HirBinOp::Mul => MirLaneOp::Mul,
            HirBinOp::Div => MirLaneOp::Div,
            HirBinOp::Mod => MirLaneOp::Mod,
            HirBinOp::TrueDiv => MirLaneOp::TrueDiv,
            HirBinOp::Lt => MirLaneOp::Lt,
            HirBinOp::Gt => MirLaneOp::Gt,
            HirBinOp::LtEq => MirLaneOp::LtEq,
            HirBinOp::GtEq => MirLaneOp::GtEq,
            HirBinOp::And => MirLaneOp::And,
            HirBinOp::Or => MirLaneOp::Or,
            _ => return None,
        };
        let pairs = pairs_registers(lane);
        match (self.lift_operand(lhs), self.lift_operand(rhs)) {
            (LiftOperand::Vector, LiftOperand::Scalar) => Some(
                self.lower_vector_lift(lane, (lhs, rhs), false, expr)
                    .ok_or(LoweringFailure),
            ),
            (LiftOperand::Scalar, LiftOperand::Vector) => Some(
                self.lower_vector_lift(lane, (rhs, lhs), true, expr)
                    .ok_or(LoweringFailure),
            ),
            (LiftOperand::Vector, LiftOperand::Vector) if pairs => Some(
                self.lower_vector_pair(lane, lhs, rhs, expr)
                    .ok_or(LoweringFailure),
            ),
            (LiftOperand::Matrix, LiftOperand::Scalar) | (LiftOperand::Scalar, LiftOperand::Matrix) => Some(
                self.lower_matrix_lift(lane, lhs, rhs, expr)
                    .ok_or(LoweringFailure),
            ),
            (LiftOperand::Matrix, LiftOperand::Matrix) if pairs => Some(
                self.lower_matrix_lift(lane, lhs, rhs, expr)
                    .ok_or(LoweringFailure),
            ),
            _ => None,
        }
    }

    /// Try lane-wise `maximus`/`minimus` method lowering on a register receiver.
    ///
    /// `method_name` is the resolved method spelling. The caller supplies exactly one argument and
    /// an analyzed result expression. The peer may be a scalar or the same register kind; analysis
    /// must establish shape equality and compatible element types. Other names or pairs return
    /// outer `None`, permitting ordinary method dispatch.
    ///
    /// # Errors
    ///
    /// `Some(Err(_))` stops dispatch after an applicable lift fails to lower operands, types, or
    /// matrix shape; it does not guarantee that a new diagnostic was recorded.
    pub(super) fn lower_register_extremum(
        &mut self,
        receiver: &HirExpression,
        method_name: &str,
        arg: &HirExpression,
        expr: &HirExpression,
    ) -> LoweringProbe<MirOperand> {
        let lane = match method_name {
            "maximus" => MirLaneOp::Max,
            "minimus" => MirLaneOp::Min,
            "eq" => MirLaneOp::Eq,
            "neq" => MirLaneOp::NotEq,
            _ => return None,
        };
        let receiver_kind = self.lift_operand(receiver);
        let arg_kind = self.lift_operand(arg);
        match (receiver_kind, arg_kind) {
            (LiftOperand::Vector, LiftOperand::Scalar) => Some(
                self.lower_vector_lift(lane, (receiver, arg), false, expr)
                    .ok_or(LoweringFailure),
            ),
            (LiftOperand::Vector, LiftOperand::Vector) => Some(
                self.lower_vector_pair(lane, receiver, arg, expr)
                    .ok_or(LoweringFailure),
            ),
            (LiftOperand::Matrix, LiftOperand::Scalar | LiftOperand::Matrix) => Some(
                self.lower_matrix_lift(lane, receiver, arg, expr)
                    .ok_or(LoweringFailure),
            ),
            _ => None,
        }
    }

    /// Try unary register negation as deferred vector work or immediate matrix cells.
    ///
    /// The operand and result types must already describe legal negation with matching shape.
    /// Integer lane-store checking follows the result expression via `register_lanes_are_checked`.
    ///
    /// # Errors
    ///
    /// Outer `None` means a non-register operand. `Some(Err(_))` means a recognized register failed
    /// operand, result-type, or matrix-shape lowering; the caller must not use a scalar fallback.
    pub(super) fn lower_register_negate(
        &mut self,
        operand: &HirExpression,
        expr: &HirExpression,
    ) -> LoweringProbe<MirOperand> {
        match self.lift_operand(operand) {
            LiftOperand::Vector => {
                let Some(value) = self.lower_expr_value(operand) else {
                    return Some(Err(LoweringFailure));
                };
                let checked = self.register_lanes_are_checked(expr);
                Some(
                    self.vector_lift_call(MirVectorOp::Negate { checked }, vec![(value, operand)], expr)
                        .ok_or(LoweringFailure),
                )
            }
            LiftOperand::Matrix => Some(
                self.lower_matrix_unary(MirUnOp::Neg, operand, expr)
                    .ok_or(LoweringFailure),
            ),
            _ => None,
        }
    }

    /// Try lane-wise `non` as deferred vector work or immediate matrix cells.
    ///
    /// Analysis must establish a boolean register operand and a compatible boolean result; only the
    /// register family is tested here, not its element type. The result is a new boolean register,
    /// not one scalar truth value obtained by reducing the operand's lanes.
    ///
    /// # Errors
    ///
    /// Outer `None` means a non-register operand. `Some(Err(_))` means an applicable lift failed
    /// during operand, result-type, or matrix-shape lowering and must stop dispatch.
    pub(super) fn lower_register_not(
        &mut self,
        operand: &HirExpression,
        expr: &HirExpression,
    ) -> LoweringProbe<MirOperand> {
        match self.lift_operand(operand) {
            LiftOperand::Vector => {
                let Some(value) = self.lower_expr_value(operand) else {
                    return Some(Err(LoweringFailure));
                };
                Some(
                    self.vector_lift_call(MirVectorOp::Not, vec![(value, operand)], expr)
                        .ok_or(LoweringFailure),
                )
            }
            LiftOperand::Matrix => Some(
                self.lower_matrix_unary(MirUnOp::Not, operand, expr)
                    .ok_or(LoweringFailure),
            ),
            _ => None,
        }
    }

    /// Whether this result register needs a checked integer element-store conversion per lane.
    ///
    /// Host vectors/matrices delegate their element type to `is_integer_store_slot`: ordinary
    /// `numerus`, ranged integers, modular/saturating words, and sized integers with a finite range
    /// request a store conversion. Unbounded integers, floats, and booleans do not. The conversion
    /// preserves the slot's own policy; the flag is not a separate instruction to trap or wrap.
    /// Device lowering returns `false` so its arithmetic path retains responsibility for checks.
    /// Missing expression types and non-register results also return `false` without a diagnostic.
    pub(super) fn register_lanes_are_checked(&self, expr: &HirExpression) -> bool {
        if self.is_device_lowering() {
            return false;
        }
        let Some(ty) = expr.ty else {
            return false;
        };
        let payload = self.types.peel_access_marker(ty).1;
        let (Type::Vector(element, _) | Type::Matrix(element, _)) = self.normalized_type(payload) else {
            return false;
        };
        self.is_integer_store_slot(MirType::semantic(*element))
    }

    /// Emit `ElementwiseScalar` with arguments in `(vector, scalar)` storage order.
    ///
    /// `scalar_first` preserves source operand order both during HIR lowering and in the deferred
    /// noncommutative lane operation. It does not change the runtime call's canonical argument
    /// order.
    fn lower_vector_lift(
        &mut self,
        op: MirLaneOp,
        (vector, scalar): (&HirExpression, &HirExpression),
        scalar_first: bool,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        // Canonical call order differs from source order when the scalar is on the left. Lower
        // HIR in source order while retaining the flag needed for noncommutative lane arithmetic.
        let (vector_value, scalar_value) = if scalar_first {
            let scalar_value = self.lower_expr_value(scalar)?;
            (self.lower_expr_value(vector)?, scalar_value)
        } else {
            let vector_value = self.lower_expr_value(vector)?;
            (vector_value, self.lower_expr_value(scalar)?)
        };
        let checked = self.register_lanes_are_checked(expr);
        self.vector_lift_call(
            MirVectorOp::ElementwiseScalar { op, scalar_first, checked },
            vec![(vector_value, vector), (scalar_value, scalar)],
            expr,
        )
    }

    /// Lower the left vector before the right and emit deferred same-shape `Elementwise` work.
    ///
    /// Shape and element legality come from analysis; this helper does not compare vector widths.
    fn lower_vector_pair(
        &mut self,
        op: MirLaneOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let lhs_value = self.lower_expr_value(lhs)?;
        let rhs_value = self.lower_expr_value(rhs)?;
        let checked = self.register_lanes_are_checked(expr);
        self.vector_lift_call(
            MirVectorOp::Elementwise { op, checked },
            vec![(lhs_value, lhs), (rhs_value, rhs)],
            expr,
        )
    }

    /// Emit a deferred vector intrinsic after making each operand readable by the vector expander.
    ///
    /// Projected places, values, and constants are copied into typed temps; plain places and temps
    /// pass through. Operand order is already canonical for `op`. The source HIR type labels each
    /// materialization, falling back to the result type if absent. The result type itself is
    /// required through `expr_ty`, which diagnoses absence and returns `None`. Materialization is
    /// needed because the expander recovers operand types from storage declarations, not from HIR
    /// or a projected place's result type. This helper does not test literal widths or lane counts.
    fn vector_lift_call(
        &mut self,
        op: MirVectorOp,
        operands: Vec<(MirOperand, &HirExpression)>,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let result_ty = self.expr_ty(expr)?;
        let mut args = Vec::with_capacity(operands.len());
        for (operand, source) in operands {
            let ty = source.ty.map_or(result_ty, MirType::semantic);
            args.push(self.vector_operand_place(operand, ty, source.span));
        }
        Some(self.runtime_call_value(MirIntrinsic::VectorOp(op), args, result_ty, expr.span))
    }

    /// Get the result matrix's element and literal row/column counts for immediate unrolling.
    ///
    /// A missing HIR result type returns `None` silently; other shape failures follow
    /// `matrix_shape_of`.
    fn matrix_lift_shape(&mut self, expr: &HirExpression) -> Option<(TypeId, u8, u8)> {
        self.matrix_shape_of(expr.ty?, expr.span)
    }

    /// Resolve a matrix type after peeling aliases/access and require literal dimensions at most
    /// four.
    ///
    /// Non-matrix types return `None` silently. Shapes other than a pair of direct literals fitting
    /// `u8`, and either dimension above four, record an unsupported diagnostic. Constant index
    /// expressions are not evaluated by this query. This adds no lower-bound check on dimensions;
    /// callers rely on analyzed shape validity. The tuple is `(element type, rows, columns)` in
    /// this type arena.
    fn matrix_shape_of(&mut self, ty: TypeId, span: Span) -> Option<(TypeId, u8, u8)> {
        let payload = self.types.peel_access_marker(ty).1;
        let Type::Matrix(element, shape) = self.normalized_type(payload).clone() else {
            return None;
        };
        let Some((rows, columns)) = radix_semantic_core::literal_matrix_shape(shape, self.types) else {
            self.errors.push(MirError::not_yet(
                span,
                "matrix lift with non-literal shape before MIR lowering",
            ));
            return None;
        };
        if rows > 4 || columns > 4 {
            self.errors
                .push(MirError::not_yet(span, "matrix lift exceeds 4x4 CPU subset"));
            return None;
        }
        Some((element, rows, columns))
    }

    /// Whether a condition belongs to a register family rather than scalar conditional lowering.
    ///
    /// This is only a family test: boolean elements and branch compatibility must already be
    /// checked. Missing or non-register types return `false` without diagnostics.
    pub(super) fn is_register_select(&self, cond: &HirExpression) -> bool {
        matches!(self.lift_operand(cond), LiftOperand::Vector | LiftOperand::Matrix)
    }

    /// Write an eager lane-wise select into an existing destination of analyzed result type `ty`.
    ///
    /// The caller must supply a boolean vector/matrix mask, two statement-free blocks with tail
    /// expressions, and scalar or same-kind/same-shape branches. Semantic `check_tensor_select`
    /// establishes those facts; this helper only checks that both tails exist. It lowers mask, then
    /// value, and else value before selection, so branch-expression effects are eager. Vectors
    /// defer to `MirVectorOp::Select`; matrices emit per-cell branches and leave the builder at the
    /// last join. The final result is assigned to `destination` after selection completes, so the
    /// destination may alias a source without being overwritten partway through cell selection.
    /// `ty` must match that destination and the analyzed branch join; it is not inferred here.
    ///
    /// # Errors
    ///
    /// Returns `None` on missing branch values (with a diagnostic), operand/type failure, or an
    /// unsupported matrix result shape. Branch statements are not traversed, even on malformed HIR.
    pub(super) fn lower_register_select(
        &mut self,
        cond: &HirExpression,
        (then_block, else_block): (&HirBlock, &HirBlock),
        destination: MirPlace,
        ty: MirType,
        span: Span,
    ) -> Option<()> {
        let (Some(then_value), Some(else_value)) = (then_block.expr.as_deref(), else_block.expr.as_deref()) else {
            self.errors.push(MirError::unsupported(
                span,
                "register select branch without a value before MIR lowering",
            ));
            return None;
        };
        let value = if self.lift_operand(cond) == LiftOperand::Vector {
            let mask = self.lower_expr_value(cond)?;
            let then_operand = self.lower_expr_value(then_value)?;
            let else_operand = self.lower_expr_value(else_value)?;
            let mut args = Vec::with_capacity(3);
            for (operand, source) in [(mask, cond), (then_operand, then_value), (else_operand, else_value)] {
                let operand_ty = source.ty.map_or(ty, MirType::semantic);
                args.push(self.vector_operand_place(operand, operand_ty, source.span));
            }
            self.runtime_call_value(MirIntrinsic::VectorOp(MirVectorOp::Select), args, ty, span)
        } else {
            self.lower_matrix_select(cond, (then_value, else_value), ty, span)?
        };
        self.assign(destination, value, ty, span);
        Some(())
    }

    /// Build an eager matrix select in row-major cell order, broadcasting scalar branches.
    ///
    /// Resolves result shape, then lowers mask/then/else sources before creating any cell branch.
    /// Each cell writes one shared result temp along both edges and joins before the next cell.
    /// Analysis must supply a matrix mask and compatible sources; a non-matrix mask returns `None`.
    /// The per-cell branches choose between already-lowered sources, so they do not make either
    /// HIR branch lazy. A zero-sized result performs no cell reads and constructs an empty matrix.
    fn lower_matrix_select(
        &mut self,
        cond: &HirExpression,
        (then_value, else_value): (&HirExpression, &HirExpression),
        ty: MirType,
        span: Span,
    ) -> Option<MirOperand> {
        let (element, rows, columns) = self.matrix_shape_of(ty.semantic_id(), span)?;
        let element = MirType::semantic(element);
        let mask_ty = self.lift_lane_ty(cond)?;
        let LaneSource::Cells(mask) = self.matrix_lift_source(cond)? else {
            return None;
        };
        let then_source = self.matrix_lift_source(then_value)?;
        let else_source = self.matrix_lift_source(else_value)?;
        let cell = |source: &LaneSource, row: u8, column: u8| match source {
            LaneSource::Cells(place) => matrix_cell_operand(place, row, column),
            LaneSource::Scalar(value) => value.clone(),
        };
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for row in 0..rows {
            for column in 0..columns {
                // Both edges write a temp because the aggregate is constructed after all cell
                // joins; block-local value IDs cannot carry a selected value across those edges.
                let result = self.push_temp(element, span);
                let result_place = MirPlace::temp(result);
                let condition =
                    self.assign_temp(MirValueKind::Operand(matrix_cell_operand(&mask, row, column)), mask_ty, span);
                let then_id = self.fresh_block(span);
                let else_id = self.fresh_block(span);
                let join_id = self.fresh_block(span);
                self.terminate_current(
                    MirTerminatorKind::Branch { condition, then_block: then_id, else_block: else_id },
                    span,
                );
                for (arm_id, source) in [(then_id, &then_source), (else_id, &else_source)] {
                    self.switch_to(arm_id);
                    self.assign(result_place.clone(), cell(source, row, column), element, span);
                    self.terminate_current(MirTerminatorKind::Goto(join_id), span);
                }
                self.switch_to(join_id);
                fields.push(MirAggregateItem::Operand(MirOperand::Temp(result)));
            }
        }
        Some(self.construct_temp(MirAggregateKind::Matrix, MirAggregateFields::Ordered(fields), ty, span))
    }

    /// Lower a HIR source once and retain matrix storage or a broadcast operand for repeated reads.
    ///
    /// Matrices use `value_base_place`, preserving an existing place or temp and materializing
    /// other values. Every non-matrix is treated as scalar here; the caller must establish its
    /// legality. Missing matrix type metadata or failed expression lowering returns `None`.
    /// Lowering the HIR once does not guarantee a scalar copy: place operands remain place reads.
    fn matrix_lift_source(&mut self, operand: &HirExpression) -> Option<LaneSource> {
        let value = self.lower_expr_value(operand)?;
        if self.lift_operand(operand) == LiftOperand::Matrix {
            let ty = MirType::semantic(operand.ty?);
            return Some(LaneSource::Cells(self.value_base_place(value, ty, operand.span)));
        }
        Some(LaneSource::Scalar(value))
    }

    /// Build a fresh matrix for a binary lane operation over matrices and/or broadcast scalars.
    ///
    /// The result's literal dimensions bound unrolling. Sources lower left to right, then `LaneOp`
    /// receives their element/scalar types and the result element's checked-store policy. Operand
    /// shape compatibility is assumed; no source dimensions are compared here.
    fn lower_matrix_lift(
        &mut self,
        op: MirLaneOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let (element, rows, columns) = self.matrix_lift_shape(expr)?;
        // The source order of evaluation is kept: the left operand first.
        let lhs_source = self.matrix_lift_source(lhs)?;
        let rhs_source = self.matrix_lift_source(rhs)?;
        let result_ty = self.expr_ty(expr)?;
        let lane_op = LaneOp {
            op,
            checked: self.register_lanes_are_checked(expr),
            lane_tys: (self.lift_lane_ty(lhs)?, self.lift_lane_ty(rhs)?),
            element: MirType::semantic(element),
            types: self.types,
        };
        Some(self.matrix_lane_cells(&lane_op, (rows, columns), (&lhs_source, &rhs_source), result_ty, expr.span))
    }

    /// Build a new row-major matrix for negation or boolean `non` over a matrix source.
    ///
    /// Each scalar unary result is passed through `stored_lane` under the result element type;
    /// integer results therefore retain the same checked-store policy as binary lane operations.
    /// No binary `LaneOp` is needed: negation and boolean `non` are already scalar MIR unary kinds.
    /// Returns `None` for a failed shape/source/type lookup or a non-matrix source.
    fn lower_matrix_unary(&mut self, op: MirUnOp, operand: &HirExpression, expr: &HirExpression) -> Option<MirOperand> {
        let (element, rows, columns) = self.matrix_lift_shape(expr)?;
        let source = self.matrix_lift_source(operand)?;
        let LaneSource::Cells(place) = source else {
            return None;
        };
        let element = MirType::semantic(element);
        let checked = self.register_lanes_are_checked(expr);
        let result_ty = self.expr_ty(expr)?;
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for row in 0..rows {
            for column in 0..columns {
                let cell = matrix_cell_operand(&place, row, column);
                let value = self.assign_temp(MirValueKind::Unary { op, operand: cell }, element, expr.span);
                let mut lanes = MatrixLanes { builder: self, span: expr.span };
                fields.push(MirAggregateItem::Operand(stored_lane(&mut lanes, value, element, checked)));
            }
        }
        Some(self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(fields),
            result_ty,
            expr.span,
        ))
    }

    /// Build a new row-major matrix by applying `.ldexp(k)` to each cell.
    ///
    /// Both the receiver matrix and the exponent (either a scalar integer or an equal-shape
    /// integer matrix) are lowered once in left-to-right source order before per-cell emission.
    pub(super) fn lower_matrix_ldexp(
        &mut self,
        receiver: &HirExpression,
        exponent: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let (element, rows, columns) = self.matrix_lift_shape(expr)?;
        let LaneSource::Cells(place) = self.matrix_lift_source(receiver)? else {
            return None;
        };
        let exp_source = self.matrix_lift_source(exponent)?;
        let element = MirType::semantic(element);
        let result_ty = self.expr_ty(expr)?;
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for row in 0..rows {
            for column in 0..columns {
                let cell = matrix_cell_operand(&place, row, column);
                let exp_cell = match &exp_source {
                    LaneSource::Cells(exp_place) => matrix_cell_operand(exp_place, row, column),
                    LaneSource::Scalar(scalar) => scalar.clone(),
                };
                let mut lanes = MatrixLanes { builder: self, span: expr.span };
                let value =
                    lanes.lane_call(MirIntrinsic::Collection(MirCollectionOp::Ldexp), vec![cell, exp_cell], element);
                fields.push(MirAggregateItem::Operand(value));
            }
        }
        Some(self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(fields),
            result_ty,
            expr.span,
        ))
    }

    /// Build a new row-major matrix by applying fused `.fma(b, c)` to each cell.
    ///
    /// All three matrices are lowered once in left-to-right source order before per-cell emission,
    /// preserving `MirCollectionOp::Fma` per cell without expanding to separate multiply and add.
    pub(super) fn lower_matrix_fma(
        &mut self,
        receiver: &HirExpression,
        mul: &HirExpression,
        add: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let (element, rows, columns) = self.matrix_lift_shape(expr)?;
        let LaneSource::Cells(a_place) = self.matrix_lift_source(receiver)? else {
            return None;
        };
        let LaneSource::Cells(b_place) = self.matrix_lift_source(mul)? else {
            return None;
        };
        let LaneSource::Cells(c_place) = self.matrix_lift_source(add)? else {
            return None;
        };
        let element = MirType::semantic(element);
        let result_ty = self.expr_ty(expr)?;
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for row in 0..rows {
            for column in 0..columns {
                let a_cell = matrix_cell_operand(&a_place, row, column);
                let b_cell = matrix_cell_operand(&b_place, row, column);
                let c_cell = matrix_cell_operand(&c_place, row, column);
                let mut lanes = MatrixLanes { builder: self, span: expr.span };
                let value = lanes.lane_call(
                    MirIntrinsic::Collection(MirCollectionOp::Fma),
                    vec![a_cell, b_cell, c_cell],
                    element,
                );
                fields.push(MirAggregateItem::Operand(value));
            }
        }
        Some(self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(fields),
            result_ty,
            expr.span,
        ))
    }

    /// Build a new row-major matrix by applying one cataloged unary math function to each cell.
    ///
    /// The result shape bounds the unrolling and the receiver is read once as matrix storage.
    /// Each cell reaches the same scalar collection call tensor lifting uses: `Abs` lifts as
    /// `Absolute`, which keeps integer cells exact, and every other function lifts as
    /// `ScalarMath` of itself, which analysis has already restricted to float elements. Each
    /// cell is typed as the result element; `|x|` fits the refined width, so no checked store
    /// is needed.
    /// Returns `None` for a failed shape/source/type lookup or a non-matrix receiver.
    pub(super) fn lower_matrix_math(
        &mut self,
        function: MirMathFunction,
        receiver: &HirExpression,
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let (element, rows, columns) = self.matrix_lift_shape(expr)?;
        let LaneSource::Cells(place) = self.matrix_lift_source(receiver)? else {
            return None;
        };
        let element = MirType::semantic(element);
        let result_ty = self.expr_ty(expr)?;
        let op = match function {
            MirMathFunction::Abs => MirCollectionOp::Absolute,
            other => MirCollectionOp::ScalarMath(other),
        };
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for row in 0..rows {
            for column in 0..columns {
                let cell = matrix_cell_operand(&place, row, column);
                let mut lanes = MatrixLanes { builder: self, span: expr.span };
                let value = lanes.lane_call(MirIntrinsic::Collection(op), vec![cell], element);
                fields.push(MirAggregateItem::Operand(value));
            }
        }
        Some(self.construct_temp(
            MirAggregateKind::Matrix,
            MirAggregateFields::Ordered(fields),
            result_ty,
            expr.span,
        ))
    }

    /// Apply the shared binary lane rule to two sources and construct one row-major matrix temp.
    ///
    /// The caller supplies compatible source storage, `(rows, columns)`, and `matrix_ty` in the
    /// same type arena as `lane_op`. Dimensions and result type must agree, and all requested
    /// source cells must exist; this helper validates neither those facts nor the four-element axis
    /// limit. A scalar source reuses one operand for every cell. A zero dimension emits an empty
    /// aggregate.
    ///
    /// Statements and calls are appended at the current builder frontier. `lane_op.apply` owns
    /// scalar arithmetic/conversions and checked stores; this routine only enumerates and assembles
    /// cells. It returns the fresh aggregate operand, leaving final validation to the enclosing
    /// phase. Both lifted binary expressions and ordinary matrix arithmetic in `runtime.rs` reuse
    /// this builder to keep lane conversion and row-major assembly in one implementation.
    pub(super) fn matrix_lane_cells(
        &mut self,
        lane_op: &LaneOp<'_>,
        (rows, columns): (u8, u8),
        (lhs, rhs): (&LaneSource, &LaneSource),
        matrix_ty: MirType,
        span: Span,
    ) -> MirOperand {
        let cell = |source: &LaneSource, row: u8, column: u8| match source {
            LaneSource::Cells(place) => matrix_cell_operand(place, row, column),
            LaneSource::Scalar(value) => value.clone(),
        };
        let mut fields = Vec::with_capacity(usize::from(rows) * usize::from(columns));
        for row in 0..rows {
            for column in 0..columns {
                let mut lanes = MatrixLanes { builder: self, span };
                let value = lane_op.apply(&mut lanes, cell(lhs, row, column), cell(rhs, row, column));
                fields.push(MirAggregateItem::Operand(value));
            }
        }
        self.construct_temp(MirAggregateKind::Matrix, MirAggregateFields::Ordered(fields), matrix_ty, span)
    }
}
