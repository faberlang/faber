//! Expand floating `potentia` into scalar MIR arithmetic and control flow.
//!
//! Numeric method dispatch in `runtime.rs` selects this path for float-family receivers;
//! integer powers are lowered there separately. Input is a typed receiver, one typed
//! exponent argument, and the result expression, using the builder's coherent type arena.
//! The receiver is lowered before the exponent, once each, before any special-case branch
//! or helper call.
//!
//! Host functions outline the power CFG into a cached infallible synthetic helper keyed by
//! float `MirType` (`SyntheticHelperKey::FloatPow`), keeping callers small when `power()` is
//! invoked repeatedly. Device/kernel functions expand inline so GPU/device executors retain
//! in-kernel semantics without emitting helper calls.
//!
//! MIR has no scalar `pow` operation. This module emits IEEE-style special cases for NaN,
//! infinities, signed zero, and negative bases, then uses repeated squaring for small
//! integral exponents, `Sqrt` for one half, or `Exp(y * Log(abs(x)))` otherwise. All result
//! paths assign a shared temp before jumping to its join; loop-carried values use mutable
//! locals rather than block-local value IDs. Helpers assume an open insertion block.
//!
//! Missing result types record `MirError`s; wrong argument arity and failed child lowering
//! return `None`. Arity/type compatibility is expected to have been checked by method
//! admission, not repaired here. Building the CFG mutates only the function builder;
//! no host math call, I/O, or emitted program execution occurs during lowering.
//!
//! The guards keep `Log` on finite positive bases and avoid overflowing the runner's
//! `Exp`, which rejects non-finite results: large positive arguments are split so the
//! final multiply can produce infinity instead. Thresholds are fixed f64 constants,
//! not derived from the semantic result width. Repeated squaring still uses floating
//! operations and the transcendental path is not a correctly-rounded `pow` implementation;
//! uniform error bounds and cross-backend rounding are not verified. Each intermediate
//! arithmetic result carries the analyzed floating type, so narrow-width rounding can affect
//! path selection and accuracy. Kernel functions retain their analyzed carrier in both host and
//! device lowering, so the interpreter/reference route and device executors use the same power
//! path. Ordinary host functions may use binary64 intermediates and round their result once to the
//! receiver type. General powers still do not claim correctly-rounded results. `lower.rs` validates
//! the produced MIR before it reaches interpreter, image, or native consumers.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;
use radix_hir::HirCallArg;

/// Maximum integral exponent magnitude admitted to repeated squaring.
///
/// This bounds the loop and avoids routing small integer powers through `Log`/`Exp`;
/// it is a path-selection cutoff, not a proof of exact rounding.
const EXACT_EXPONENT_BOUND: f64 = 64.0;

/// Conservative f64 cutoff for direct `Exp(t)`, where `t = y * ln(x)`.
///
/// Above it, splitting moves any overflow to a multiply rather than the checked `Exp`.
const EXP_SPLIT_THRESHOLD: f64 = 709.0;

/// Upper cutoff for the split path: above it, emit infinity without calling `Exp`.
///
/// Twice the direct cutoff keeps the half-argument within the same conservative bound.
const EXP_OVERFLOW_THRESHOLD: f64 = 1418.0;

/// Shared destinations and semantic types for all paths of one power expression.
///
/// Copying this frame does not allocate a new result: every branch writes the same temp
/// before reaching `join`. Storage/block IDs belong to the current function; semantic
/// types refer to the builder's matching type arena.
#[derive(Clone, Copy)]
struct PowFrame {
    /// Analyzed floating result type used for arithmetic and the shared destination.
    ty: MirType,
    /// Boolean carrier for scalar branch conditions.
    bool_ty: MirType,
    /// Original power expression's diagnostic span, reused by synthetic operations.
    span: Span,
    /// Temp assigned by every normally completing result path.
    result: MirTempId,
    /// Continuation selected after all special-case and magnitude paths are emitted.
    join: MirBlockId,
}

/// Preserve an f64 constant payload, including signed zero, infinities, and NaN.
///
/// The surrounding MIR operation supplies its semantic floating type.
fn float(value: f64) -> MirOperand {
    MirOperand::Constant(MirConstant::Float(value))
}

/// Maximum integral exponent magnitude specialized on the inline device path.
const MAX_SPECIALIZED_EXPONENT: i32 = 64;

/// Convert a finite integral float literal in `[-64, 64]` to `i32`.
fn const_f64_integral_exponent(value: f64) -> Option<i32> {
    if !value.is_finite()
        || value.fract() != 0.0
        || !(-f64::from(MAX_SPECIALIZED_EXPONENT)..=f64::from(MAX_SPECIALIZED_EXPONENT)).contains(&value)
    {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "value is verified finite, integral, and in -64.0..=64.0"
    )]
    Some(value as i32)
}

/// Extract an exact small integral exponent (`|n| <= 64`) from a pure constant HIR
/// exponent expression without emitting dead exponent temps on the device path.
fn const_hir_integral_exponent(expr: &HirExpression) -> Option<i32> {
    match &expr.kind {
        HirExpressionKind::Marked { expr: inner, .. } | HirExpressionKind::Widen { operand: inner, .. } => {
            const_hir_integral_exponent(inner)
        }
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
            const_hir_integral_exponent(inner).and_then(|n| n.checked_neg())
        }
        HirExpressionKind::Literal(HirLiteral::Int(value) | HirLiteral::IntText { value, .. }) => i32::try_from(*value)
            .ok()
            .filter(|n| *n <= MAX_SPECIALIZED_EXPONENT),
        HirExpressionKind::Literal(HirLiteral::Float(value) | HirLiteral::FloatText { value, .. }) => {
            const_f64_integral_exponent(*value)
        }
        _ => None,
    }
}

impl FunctionBuilder<'_> {
    /// Lower a scalar floating power, outlining host calls into a cached synthetic helper.
    ///
    /// Requires an open insertion block, one exponent argument, and the analyzed floating
    /// result type on `expr`; operand compatibility is the caller's responsibility. On success,
    /// both operands are lowered once in source order before any branch or call. Host bodies
    /// (`self.device.role.is_none()`) emit a single call to the cached `(ty, ty) -> ty` helper;
    /// device/kernel bodies expand inline at the call site, specializing constant integral
    /// exponents in `[-64, 64]` into acyclic MIR so term lowering remains loop-free.
    ///
    /// # Errors
    ///
    /// Wrong arity returns `None` without a diagnostic; missing result type records a
    /// missing-type error. Child lowering can also return `None` after partially mutating the
    /// builder. There is no rollback, and emitted construction errors can accompany `Some`.
    pub(super) fn lower_fractus_potentia(
        &mut self,
        receiver: &HirExpression,
        args: &[HirCallArg],
        expr: &HirExpression,
    ) -> Option<MirOperand> {
        let ty = self.expr_ty(expr)?;
        let [arg] = args else {
            return None;
        };
        let x = self.lower_expr_value(receiver)?;
        let span = expr.span;
        if self.device.role.is_none() {
            let y = self.lower_expr_value(&arg.expr)?;
            let helper = self.push_float_pow_helper(ty, span);
            return self.emit_call(MirCallee::Function(helper), vec![x, y], ty, span);
        }
        if let Some(n) = const_hir_integral_exponent(&arg.expr) {
            return Some(self.lower_fractus_potentia_const(x, n, ty, span));
        }
        let y = self.lower_expr_value(&arg.expr)?;
        if let MirOperand::Constant(MirConstant::Float(value)) = &y
            && let Some(n) = const_f64_integral_exponent(*value)
        {
            return Some(self.lower_fractus_potentia_const(x, n, ty, span));
        }
        Some(self.lower_fractus_potentia_body(x, y, ty, span))
    }

    /// Lower a device/inline scalar floating power with a known constant integral exponent
    /// in `[-64, 64]` into acyclic MIR strictly equivalent to `lower_fractus_potentia_body`.
    fn lower_fractus_potentia_const(&mut self, x: MirOperand, n: i32, ty: MirType, span: Span) -> MirOperand {
        match n {
            0 => self.assign_temp(MirValueKind::Operand(float(1.0)), ty, span),
            1 => x,
            -1 => self.binary_temp(MirBinOp::Div, float(1.0), x, ty, span),
            2..=MAX_SPECIALIZED_EXPONENT =>
            {
                #[expect(clippy::cast_sign_loss, reason = "n is matched in 2..=64")]
                self.lower_unrolled_positive_pow(x, n as u32, ty, span)
            }
            -64..=-2 =>
            {
                #[expect(clippy::cast_sign_loss, reason = "n is matched in -64..=-2")]
                self.lower_fractus_potentia_const_negative(x, (-n) as u32, ty, span)
            }
            _ => self.lower_fractus_potentia_body(x, float(f64::from(n)), ty, span),
        }
    }

    /// Emit straight-line unrolled binary exponentiation matching `lower_positive_pow`'s
    /// exact multiplication order for `2 <= count <= 64`.
    fn lower_unrolled_positive_pow(&mut self, x: MirOperand, mut count: u32, ty: MirType, span: Span) -> MirOperand {
        debug_assert!((2..=64).contains(&count));
        let mut acc: Option<MirOperand> = None;
        let mut base = x;
        while count > 0 {
            if count % 2 != 0 {
                acc = Some(match acc {
                    None => base.clone(),
                    Some(prev) => self.binary_temp(MirBinOp::Mul, prev, base.clone(), ty, span),
                });
            }
            count /= 2;
            if count > 0 {
                base = self.binary_temp(MirBinOp::Mul, base.clone(), base, ty, span);
            }
        }
        acc.expect("count >= 2 always assigns accumulator")
    }

    /// Lower a negative constant integral exponent `-64 <= -m <= -2` without loops while
    /// preserving `lower_fractus_potentia_body`'s IEEE rules and subnormal overflow fallback.
    fn lower_fractus_potentia_const_negative(&mut self, x: MirOperand, m: u32, ty: MirType, span: Span) -> MirOperand {
        let frame = PowFrame {
            ty,
            bool_ty: MirType::semantic(self.types.primitive(Primitive::Bool)),
            span,
            result: self.push_temp(ty, span),
            join: self.fresh_block(span),
        };
        let odd = m % 2 != 0;

        let x_ordered = self.pow_bool(MirBinOp::Eq, x.clone(), x.clone(), frame);
        self.pow_unless(x_ordered, frame, |this, _| this.pow_return(float(f64::NAN), frame));

        let x_zero = self.pow_bool(MirBinOp::Eq, x.clone(), float(0.0), frame);
        self.pow_when(x_zero, frame, |this, _| {
            if odd {
                let reciprocal = this.binary_temp(MirBinOp::Div, float(1.0), x.clone(), ty, span);
                this.pow_return(reciprocal, frame);
            } else {
                this.pow_return(float(f64::INFINITY), frame);
            }
        });

        let x_pos_inf = self.pow_bool(MirBinOp::Eq, x.clone(), float(f64::INFINITY), frame);
        let x_neg_inf = self.pow_bool(MirBinOp::Eq, x.clone(), float(f64::NEG_INFINITY), frame);
        let x_inf = self.pow_bool(MirBinOp::Or, x_pos_inf, x_neg_inf, frame);
        self.pow_when(x_inf, frame, |this, _| {
            if odd {
                let reciprocal = this.binary_temp(MirBinOp::Div, float(1.0), x.clone(), ty, span);
                this.pow_return(reciprocal, frame);
            } else {
                this.pow_return(float(0.0), frame);
            }
        });

        let x_negative = self.pow_bool(MirBinOp::Lt, x.clone(), float(0.0), frame);
        let abs_x_place = self.pow_local(x.clone(), frame);
        self.pow_when(x_negative.clone(), frame, |this, next| {
            let negated = this.assign_temp(MirValueKind::Unary { op: MirUnOp::Neg, operand: x.clone() }, ty, span);
            this.assign(abs_x_place.clone(), negated, ty, span);
            this.terminate_current(MirTerminatorKind::Goto(next), span);
        });
        let abs_x = MirOperand::Place(abs_x_place);
        let raised = self.lower_unrolled_positive_pow(abs_x.clone(), m, ty, span);
        let overflowed = self.pow_bool(MirBinOp::Eq, raised.clone(), float(f64::INFINITY), frame);

        let mag_place = self.pow_local(float(0.0), frame);
        let overflow_block = self.fresh_block(span);
        let invert_block = self.fresh_block(span);
        let after_mag = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: overflowed, then_block: overflow_block, else_block: invert_block },
            span,
        );

        self.switch_to(overflow_block);
        self.lower_transcendental_pow(abs_x, float(-f64::from(m)), false, mag_place.clone(), after_mag, frame);

        self.switch_to(invert_block);
        let inverse = self.binary_temp(MirBinOp::Div, float(1.0), raised, ty, span);
        self.assign(mag_place.clone(), inverse, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(after_mag), span);

        self.switch_to(after_mag);
        let mag = MirOperand::Place(mag_place);
        if odd {
            let negated = self.assign_temp(MirValueKind::Unary { op: MirUnOp::Neg, operand: mag.clone() }, ty, span);
            self.pow_select(x_negative, negated, mag, frame);
        } else {
            self.pow_return(mag, frame);
        }

        self.switch_to(frame.join);
        MirOperand::Temp(frame.result)
    }

    /// Cache an infallible host floating-point power helper `(ty, ty) -> ty`.
    fn push_float_pow_helper(&mut self, ty: MirType, span: Span) -> MirFunctionId {
        let key = SyntheticHelperKey::FloatPow { ty };
        if let Some(&id) = self.synthetics.helpers.get(&key) {
            return id;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "MirFunctionId is u32 by design; synthetic function count is bounded by u32::MAX"
        )]
        let id = MirFunctionId(self.signature.parent_function_id.0 + 1 + self.synthetics.functions.len() as u32);
        let mut nested = FunctionBuilder::for_function(
            self.types,
            None,
            Self::clone_context(&self.context),
            id,
            self.device.role,
            None,
        );
        let lhs_local = nested.next_local_id();
        nested
            .storage
            .params
            .push(MirParam { local: lhs_local, name: None, ty, mode: MirParamMode::Owned, span });
        nested
            .storage
            .locals
            .push(MirLocalDecl { id: lhs_local, name: None, ty, mutable: false, span });
        let rhs_local = nested.next_local_id();
        nested
            .storage
            .params
            .push(MirParam { local: rhs_local, name: None, ty, mode: MirParamMode::Owned, span });
        nested
            .storage
            .locals
            .push(MirLocalDecl { id: rhs_local, name: None, ty, mutable: false, span });
        let lhs = MirOperand::Place(MirPlace::local(lhs_local));
        let rhs = MirOperand::Place(MirPlace::local(rhs_local));

        let entry = nested.fresh_block(span);
        nested.switch_to(entry);
        let result = nested.lower_fractus_potentia_body(lhs, rhs, ty, span);
        nested.terminate_current(MirTerminatorKind::Return(Some(result)), span);

        debug_assert!(nested.synthetics.functions.is_empty());
        debug_assert!(nested.closures.environments.is_empty());
        let blocks = nested.finish_blocks();
        self.errors.extend(nested.errors);
        self.synthetics.functions.push(MirFunction {
            id,
            source: None,
            name: None,
            params: nested.storage.params,
            locals: nested.storage.locals,
            temps: nested.temps,
            blocks,
            return_ty: ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        });
        self.synthetics.helpers.insert(key, id);
        id
    }

    /// Expand a scalar floating power body for already-lowered operands and return its result temp.
    ///
    /// Every completing branch assigns the shared result temp before jumping to `frame.join`,
    /// which is left open. Floating special cases are handled before entering the finite
    /// positive-base core; no claim of correctly-rounded general powers is made.
    fn lower_fractus_potentia_body(&mut self, x: MirOperand, y: MirOperand, ty: MirType, span: Span) -> MirOperand {
        let frame = PowFrame {
            ty,
            bool_ty: MirType::semantic(self.types.primitive(Primitive::Bool)),
            span,
            result: self.push_temp(ty, span),
            join: self.fresh_block(span),
        };

        // These identities must precede NaN propagation: either can define a result even
        // when the other operand is NaN. Operand effects have already been emitted.
        let y_zero = self.pow_bool(MirBinOp::Eq, y.clone(), float(0.0), frame);
        self.pow_when(y_zero, frame, |this, _| this.pow_return(float(1.0), frame));
        let x_one = self.pow_bool(MirBinOp::Eq, x.clone(), float(1.0), frame);
        self.pow_when(x_one, frame, |this, _| this.pow_return(float(1.0), frame));

        // After the two identities, unordered operands yield NaN. Self-equality is the
        // scalar NaN test available without introducing a new MIR operation.
        let x_ordered = self.pow_bool(MirBinOp::Eq, x.clone(), x.clone(), frame);
        let y_ordered = self.pow_bool(MirBinOp::Eq, y.clone(), y.clone(), frame);
        let ordered = self.pow_bool(MirBinOp::And, x_ordered, y_ordered, frame);
        self.pow_unless(ordered, frame, |this, _| this.pow_return(float(f64::NAN), frame));

        // y = ±∞: (-1)^±∞ = 1; otherwise ∞ or 0 by |x| > 1 against the sign of y.
        let y_pos_inf = self.pow_bool(MirBinOp::Eq, y.clone(), float(f64::INFINITY), frame);
        let y_neg_inf = self.pow_bool(MirBinOp::Eq, y.clone(), float(f64::NEG_INFINITY), frame);
        let y_inf = self.pow_bool(MirBinOp::Or, y_pos_inf.clone(), y_neg_inf.clone(), frame);
        let x_minus_one = self.pow_bool(MirBinOp::Eq, x.clone(), float(-1.0), frame);
        let unit_inf = self.pow_bool(MirBinOp::And, y_inf, x_minus_one, frame);
        self.pow_when(unit_inf, frame, |this, _| this.pow_return(float(1.0), frame));
        let x_above = self.pow_bool(MirBinOp::Gt, x.clone(), float(1.0), frame);
        let x_below = self.pow_bool(MirBinOp::Lt, x.clone(), float(-1.0), frame);
        let x_big = self.pow_bool(MirBinOp::Or, x_above, x_below, frame);
        self.pow_when(y_pos_inf, frame, |this, _| {
            this.pow_select(x_big.clone(), float(f64::INFINITY), float(0.0), frame);
        });
        self.pow_when(y_neg_inf, frame, |this, _| {
            this.pow_select(x_big, float(0.0), float(f64::INFINITY), frame);
        });

        // Removing infinite/NaN exponents before remainder makes the integral/parity
        // tests meaningful; fractional exponents must never count as odd integers.
        let whole_rem = self.binary_temp(MirBinOp::Mod, y.clone(), float(1.0), ty, span);
        let y_integral = self.pow_bool(MirBinOp::Eq, whole_rem.clone(), float(0.0), frame);
        let parity_rem = self.binary_temp(MirBinOp::Mod, y.clone(), float(2.0), ty, span);
        let parity_set = self.pow_bool(MirBinOp::NotEq, parity_rem, float(0.0), frame);
        let y_odd = self.pow_bool(MirBinOp::And, y_integral.clone(), parity_set, frame);
        let y_negative = self.pow_bool(MirBinOp::Lt, y.clone(), float(0.0), frame);
        // 1/x carries the sign of a zero or infinite base into its pole or zero.
        let reciprocal = self.binary_temp(MirBinOp::Div, float(1.0), x.clone(), ty, span);

        // x = ±0: y < 0 → odd ? 1/x (±∞) : ∞;  y > 0 → odd ? x (±0) : 0.
        let x_zero = self.pow_bool(MirBinOp::Eq, x.clone(), float(0.0), frame);
        self.pow_when(x_zero, frame, |this, _| {
            this.pow_when(y_negative.clone(), frame, |this, _| {
                this.pow_select(y_odd.clone(), reciprocal.clone(), float(f64::INFINITY), frame);
            });
            this.pow_select(y_odd.clone(), x.clone(), float(0.0), frame);
        });

        // x = ±∞: y < 0 → odd ? 1/x (±0) : 0;  y > 0 → odd ? x (±∞) : ∞.
        let x_pos_inf = self.pow_bool(MirBinOp::Eq, x.clone(), float(f64::INFINITY), frame);
        let x_neg_inf = self.pow_bool(MirBinOp::Eq, x.clone(), float(f64::NEG_INFINITY), frame);
        let x_inf = self.pow_bool(MirBinOp::Or, x_pos_inf, x_neg_inf, frame);
        self.pow_when(x_inf, frame, |this, _| {
            this.pow_when(y_negative.clone(), frame, |this, _| {
                this.pow_select(y_odd.clone(), reciprocal.clone(), float(0.0), frame);
            });
            this.pow_select(y_odd.clone(), x.clone(), float(f64::INFINITY), frame);
        });

        // Finite x < 0: NaN for non-integral y; odd y negates |x|^y.
        let x_negative = self.pow_bool(MirBinOp::Lt, x.clone(), float(0.0), frame);
        self.pow_when(x_negative, frame, |this, _| {
            let y_fractional = this.pow_bool(MirBinOp::NotEq, whole_rem.clone(), float(0.0), frame);
            this.pow_when(y_fractional, frame, |this, _| this.pow_return(float(f64::NAN), frame));
            let magnitude_base =
                this.assign_temp(MirValueKind::Unary { op: MirUnOp::Neg, operand: x.clone() }, ty, span);
            let magnitude =
                this.lower_positive_pow(magnitude_base, y.clone(), y_integral.clone(), y_negative.clone(), frame);
            let negated =
                this.assign_temp(MirValueKind::Unary { op: MirUnOp::Neg, operand: magnitude.clone() }, ty, span);
            this.pow_select(y_odd.clone(), negated, magnitude, frame);
        });

        let magnitude = self.lower_positive_pow(x, y, y_integral, y_negative, frame);
        self.pow_return(magnitude, frame);

        self.switch_to(frame.join);
        MirOperand::Temp(frame.result)
    }

    /// Compute the magnitude `a^y` for finite `a > 0` and finite nonzero `y`.
    ///
    /// `y_integral` and `y_negative` must describe that same exponent and remain readable
    /// across emitted blocks. Returns a temp assigned on all paths to a fresh local join,
    /// leaving that join open; the caller applies any negative-base sign and writes the
    /// outer frame's result. This helper does not terminate at `frame.join`. `frame.ty` must
    /// be the same floating carrier as the operands; no integer exponent conversion occurs.
    /// The finite/positive preconditions are enforced by the caller's earlier guards, not here.
    fn lower_positive_pow(
        &mut self,
        a: MirOperand,
        y: MirOperand,
        y_integral: MirOperand,
        y_negative: MirOperand,
        frame: PowFrame,
    ) -> MirOperand {
        let PowFrame { ty, span, .. } = frame;
        let out = self.push_temp(ty, span);
        let out_place = MirPlace::temp(out);
        let done = self.fresh_block(span);
        let exact = self.fresh_block(span);
        let transcendental = self.fresh_block(span);

        let not_above = self.pow_bool(MirBinOp::LtEq, y.clone(), float(EXACT_EXPONENT_BOUND), frame);
        let not_below = self.pow_bool(MirBinOp::GtEq, y.clone(), float(-EXACT_EXPONENT_BOUND), frame);
        let bounded = self.pow_bool(MirBinOp::And, not_above, not_below, frame);
        let small = self.pow_bool(MirBinOp::And, y_integral, bounded, frame);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: small, then_block: exact, else_block: transcendental },
            span,
        );

        // Repeated squaring avoids transcendental error for small integer powers.
        // Mutable locals carry accumulator/base/count around the loop's back edge.
        self.switch_to(exact);
        let accumulator = self.pow_local(float(1.0), frame);
        let base = self.pow_local(a.clone(), frame);
        let count = self.pow_local(y.clone(), frame);
        self.pow_when(y_negative.clone(), frame, |this, next| {
            let flipped = this.assign_temp(MirValueKind::Unary { op: MirUnOp::Neg, operand: y.clone() }, ty, span);
            this.assign(count.clone(), flipped, ty, span);
            this.terminate_current(MirTerminatorKind::Goto(next), span);
        });
        let loop_check = self.fresh_block(span);
        let body = self.fresh_block(span);
        let square = self.fresh_block(span);
        let finish = self.fresh_block(span);
        self.terminate_current(MirTerminatorKind::Goto(loop_check), span);

        self.switch_to(loop_check);
        let remaining = self.pow_bool(MirBinOp::Gt, MirOperand::Place(count.clone()), float(0.0), frame);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: remaining, then_block: body, else_block: finish },
            span,
        );

        self.switch_to(body);
        let bit = self.binary_temp(MirBinOp::Mod, MirOperand::Place(count.clone()), float(2.0), ty, span);
        let odd = self.pow_bool(MirBinOp::NotEq, bit.clone(), float(0.0), frame);
        self.pow_when(odd, frame, |this, next| {
            let product = this.binary_temp(
                MirBinOp::Mul,
                MirOperand::Place(accumulator.clone()),
                MirOperand::Place(base.clone()),
                ty,
                span,
            );
            this.assign(accumulator.clone(), product, ty, span);
            this.terminate_current(MirTerminatorKind::Goto(next), span);
        });
        let even = self.binary_temp(MirBinOp::Sub, MirOperand::Place(count.clone()), bit, ty, span);
        let half = self.binary_temp(MirBinOp::Div, even, float(2.0), ty, span);
        self.assign(count.clone(), half, ty, span);
        let more = self.pow_bool(MirBinOp::Gt, MirOperand::Place(count.clone()), float(0.0), frame);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: more, then_block: square, else_block: loop_check },
            span,
        );

        // Skipping the last unused square avoids overflow unrelated to the answer.
        self.switch_to(square);
        let squared = self.binary_temp(
            MirBinOp::Mul,
            MirOperand::Place(base.clone()),
            MirOperand::Place(base.clone()),
            ty,
            span,
        );
        self.assign(base, squared, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(loop_check), span);

        // Negative y takes the reciprocal; an overflowed |x|^n whose reciprocal
        // is subnormal falls through to the transcendental path instead of 0.
        self.switch_to(finish);
        let raised = MirOperand::Place(accumulator);
        let positive = self.fresh_block(span);
        let negative = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: y_negative, then_block: negative, else_block: positive },
            span,
        );
        self.switch_to(positive);
        self.assign(out_place.clone(), raised.clone(), ty, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(negative);
        let overflowed = self.pow_bool(MirBinOp::Eq, raised.clone(), float(f64::INFINITY), frame);
        let invert = self.fresh_block(span);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: overflowed, then_block: transcendental, else_block: invert },
            span,
        );
        self.switch_to(invert);
        let inverse = self.binary_temp(MirBinOp::Div, float(1.0), raised, ty, span);
        self.assign(out_place.clone(), inverse, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);

        // The half-power uses the dedicated square-root operation rather than an
        // approximation through logarithms. Other exponents need the guarded Exp path.
        self.switch_to(transcendental);
        self.lower_transcendental_pow(a, y, true, out_place, done, frame);

        self.switch_to(done);
        MirOperand::Temp(out)
    }

    /// Lower the guarded `Sqrt` / `Exp(y * Log(a))` path into `out_place`, terminating at `done`.
    fn lower_transcendental_pow(
        &mut self,
        a: MirOperand,
        y: MirOperand,
        allow_half_sqrt: bool,
        out_place: MirPlace,
        done: MirBlockId,
        frame: PowFrame,
    ) {
        let PowFrame { ty, span, .. } = frame;
        if allow_half_sqrt {
            let y_half = self.pow_bool(MirBinOp::Eq, y.clone(), float(0.5), frame);
            self.pow_when(y_half, frame, |this, _| {
                let root = this.assign_temp(MirValueKind::Unary { op: MirUnOp::Sqrt, operand: a.clone() }, ty, span);
                this.assign(out_place.clone(), root, ty, span);
                this.terminate_current(MirTerminatorKind::Goto(done), span);
            });
        }
        // Kernel bodies use the same narrow-power path in host/reference and device execution;
        // only ordinary host functions widen narrow transcendental powers to binary64.
        let widened = self.device.role.is_none() && self.pow_uses_narrow_float(ty);
        let calculation_ty = if widened {
            MirType::semantic(self.types.primitive(Primitive::Float))
        } else {
            ty
        };
        let widened_base = if widened {
            self.pow_convert(a.clone(), ty, calculation_ty, span)
        } else {
            a
        };
        let widened_exponent = if widened {
            self.pow_convert(y.clone(), ty, calculation_ty, span)
        } else {
            y
        };

        let log = self.assign_temp(
            MirValueKind::Unary { op: MirUnOp::Log, operand: widened_base },
            calculation_ty,
            span,
        );
        let t = self.binary_temp(MirBinOp::Mul, widened_exponent, log, calculation_ty, span);
        let direct = self.fresh_block(span);
        let large = self.fresh_block(span);
        let split = self.fresh_block(span);
        let overflow = self.fresh_block(span);
        let may_overflow = self.pow_bool(MirBinOp::Gt, t.clone(), float(EXP_SPLIT_THRESHOLD), frame);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: may_overflow, then_block: large, else_block: direct },
            span,
        );
        self.switch_to(direct);
        let raised = self.assign_temp(
            MirValueKind::Unary { op: MirUnOp::Exp, operand: t.clone() },
            calculation_ty,
            span,
        );
        let rounded = self.pow_convert(raised, calculation_ty, ty, span);
        self.assign(out_place.clone(), rounded, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(large);
        let overflows = self.pow_bool(MirBinOp::Gt, t.clone(), float(EXP_OVERFLOW_THRESHOLD), frame);
        self.terminate_current(
            MirTerminatorKind::Branch { condition: overflows, then_block: overflow, else_block: split },
            span,
        );
        self.switch_to(overflow);
        self.assign(out_place.clone(), float(f64::INFINITY), ty, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
        self.switch_to(split);
        let half_t = self.binary_temp(MirBinOp::Mul, t, float(0.5), calculation_ty, span);
        let root = self.assign_temp(MirValueKind::Unary { op: MirUnOp::Exp, operand: half_t }, calculation_ty, span);
        let squared = self.binary_temp(MirBinOp::Mul, root.clone(), root, calculation_ty, span);
        let rounded = self.pow_convert(squared, calculation_ty, ty, span);
        self.assign(out_place, rounded, ty, span);
        self.terminate_current(MirTerminatorKind::Goto(done), span);
    }

    /// Whether the analyzed result carrier has less precision than binary64.
    fn pow_uses_narrow_float(&self, ty: MirType) -> bool {
        matches!(
            self.normalized_type(ty.semantic_id()),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32)
                | Type::PolicyFloat(_, NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32)
                | Type::RangedFloat { width: NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32, .. }
        )
    }

    /// Convert one power-path operand between its explicit MIR carriers.
    ///
    /// Equal carriers pass through without introducing a conversion call. In particular, the
    /// host narrow-float path widens its inputs and narrows only the completed transcendental result.
    fn pow_convert(&mut self, value: MirOperand, source_ty: MirType, target_ty: MirType, span: Span) -> MirOperand {
        if source_ty == target_ty {
            return value;
        }
        self.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty,
                target_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![value],
            target_ty,
            span,
        )
    }

    /// Emit a binary condition with the frame's boolean result carrier.
    ///
    /// Operands must be readable at the insertion point and valid for `op`.
    fn pow_bool(&mut self, op: MirBinOp, lhs: MirOperand, rhs: MirOperand, frame: PowFrame) -> MirOperand {
        self.binary_temp(op, lhs, rhs, frame.bool_ty, frame.span)
    }

    /// Allocate and initialize a mutable, unnamed floating local for a loop-carried value.
    ///
    /// A place, unlike a block-local value ID, can be read after a back edge.
    fn pow_local(&mut self, initial: MirOperand, frame: PowFrame) -> MirPlace {
        let id = self.next_local_id();
        self.storage
            .locals
            .push(MirLocalDecl { id, name: None, ty: frame.ty, mutable: true, span: frame.span });
        let place = MirPlace::local(id);
        self.assign(place.clone(), initial, frame.ty, frame.span);
        place
    }

    /// Assign the shared result and terminate the open block with a jump to `frame.join`.
    ///
    /// The caller must not append to this path until it selects another open block.
    fn pow_return(&mut self, value: MirOperand, frame: PowFrame) {
        self.assign(MirPlace::temp(frame.result), value, frame.ty, frame.span);
        self.terminate_current(MirTerminatorKind::Goto(frame.join), frame.span);
    }

    /// Emit two completing result paths, selected by a boolean `condition`.
    ///
    /// The supplied operands must already be readable in both successor blocks; this
    /// helper does not lazily evaluate expressions. Both paths end at `frame.join` and
    /// the insertion point remains the terminated false block, not the join.
    fn pow_select(&mut self, condition: MirOperand, when_true: MirOperand, when_false: MirOperand, frame: PowFrame) {
        let then_block = self.fresh_block(frame.span);
        let else_block = self.fresh_block(frame.span);
        self.terminate_current(MirTerminatorKind::Branch { condition, then_block, else_block }, frame.span);
        self.switch_to(then_block);
        self.pow_return(when_true, frame);
        self.switch_to(else_block);
        self.pow_return(when_false, frame);
    }

    /// Run `body` when `condition` holds, then continue lowering on the
    /// fall-through edge. `body` must terminate its block — by returning a
    /// result or by jumping to the fall-through block it is handed.
    fn pow_when(&mut self, condition: MirOperand, frame: PowFrame, body: impl FnOnce(&mut Self, MirBlockId)) {
        self.pow_branch(condition, true, frame, body);
    }

    /// Run `body` when `condition` fails, then select the open fall-through block.
    ///
    /// As with `pow_when`, the callback must terminate its path, either at the result
    /// join or at the supplied fall-through block.
    fn pow_unless(&mut self, condition: MirOperand, frame: PowFrame, body: impl FnOnce(&mut Self, MirBlockId)) {
        self.pow_branch(condition, false, frame, body);
    }

    /// Emit a conditional callback arm and resume construction on its opposite edge.
    ///
    /// The insertion block must be open and `condition` Boolean. `on` selects which truth
    /// value enters `body`. The callback owns termination of that arm; switching to `next`
    /// afterward does not insert a missing edge for it. Nested callbacks may emit more blocks,
    /// but the callback still must seal its final active path before returning.
    fn pow_branch(
        &mut self,
        condition: MirOperand,
        on: bool,
        frame: PowFrame,
        body: impl FnOnce(&mut Self, MirBlockId),
    ) {
        let hit = self.fresh_block(frame.span);
        let next = self.fresh_block(frame.span);
        let (then_block, else_block) = if on { (hit, next) } else { (next, hit) };
        self.terminate_current(MirTerminatorKind::Branch { condition, then_block, else_block }, frame.span);
        self.switch_to(hit);
        body(self, next);
        self.switch_to(next);
    }
}

#[cfg(test)]
#[path = "fractus_potentia_test.rs"]
mod tests;
