//! Exact integer folding and range-based result typing during HIR typechecking.
//!
//! `ops.rs`, branch/aggregate joins, intrinsic checking, and `store.rs` supply HIR
//! expressions and types from the same analysis. Checked-operand queries require types
//! from this checker's arena; syntactic folds need neither `expr.ty` nor a resolver.
//! This module owns expression traversal and type selection, while
//! `radix_types::numeric_range` owns inclusive `i128` interval arithmetic. Flow-sensitive
//! refinements live in the `flow_range` modules, not in these declared-width estimates.
//!
//! Exact syntactic constants participate by value, ignoring their provisional HIR type.
//! Folding uses `Magnus` with an `i128` fast path and a binary-result bit budget. Ordinary
//! folds never follow bindings; `const_int_value_resolved` instead accepts a map of
//! already stored immutable integer values keyed by this analysis's definition IDs.
//! Integer slots can shape constant-only expressions. Typed `inf` operands are handled
//! before bounded arithmetic because `inf` has no finite declared interval.
//!
//! Ordered inclusive intervals are assumed by the shared range helpers. Their endpoints
//! saturate in `i128`, and some operations use fixed cap estimates rather than mathematical
//! bounds. Result types choose the smallest width up to the signed/unsigned 64-bit cap;
//! that type need not contain the full expression interval. `value_range` reconstructs
//! intermediates for store checks instead of trusting a capped expression type alone.
//! Device functions generally bypass host widening; interval-endpoint joins do not.
//!
//! Pure folds return `None` for unsupported or unavailable results without diagnostics.
//! Checker methods can annotate operand HIR, intern types, update inference, and append
//! structured errors. Optional typing results distinguish caller fallback (`None`) from
//! handled rejection (`Some(error_type)`); diagnostics remain authoritative for validity.
//! No files are read and no processes are launched. `numeric_twin.rs` coordinates word
//! admission, `store.rs` owns checked stores, `convert.rs` owns explicit conversions, and
//! `finalize.rs` resolves the remaining checker-local type facts.

use super::ops::IntFamily;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_types::Magnus;
use radix_types::big_literal::parse_big_literal;
use radix_types::numeric_range::{self as range, ExactRange, IntRange};

/// Bit-length budget for bignum binary constant folds (one mebibit).
///
/// A declined fold returns `None`; callers then use their nonconstant typing path.
/// This is a compiler work limit, not the runtime range of `inf`, and does not limit
/// literal parsing or unary folding. Multiplication/left shift preflight allocation;
/// other bignum binary results are tested after construction.
const FOLD_CEILING_BITS: u64 = 1 << 20;

/// Evaluate a supported literal-only integer expression to an owned exact value.
///
/// Accepts `Int`/`BigInt` literals, unary negation/complement, and binary addition,
/// subtraction, multiplication, floor division/remainder, bitwise AND/OR/XOR, and shifts.
/// Floor remainder follows the divisor's sign; bitwise operations and right shift use
/// signed, infinite-two's-complement behavior. Names, calls, conversions, and other HIR
/// shapes are not evaluated, even if another analysis knows their value. The HIR need
/// not be typed, and its type annotations do not affect the result.
///
/// `Some` is exact: checked `i128` arithmetic falls back to `Magnus` rather than wrapping
/// or saturating. `None` means an unsupported shape/operator, invalid big-literal text,
/// zero divisor, negative shift count, unrepresentable left-shift count, or declined
/// bignum binary fold. Binary results have a one-mebibit ceiling; literals and unary
/// operations have no such ceiling. This is not a total traversal or allocation budget.
/// No diagnostic is emitted, no HIR is changed, and no result is cached.
#[must_use]
pub fn const_int_exact(expr: &HirExpression) -> Option<Magnus> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(Magnus::from_u64(*value)),
        HirExpressionKind::Literal(HirLiteral::BigInt(digits)) => parse_big_literal(digits),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => Some(-const_int_exact(inner)?),
        HirExpressionKind::Unary(radix_hir::HirUnOp::BitNot, inner) => {
            Some(const_int_exact(inner)?.bit_not())
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            fold_const_binary(*op, &const_int_exact(lhs)?, &const_int_exact(rhs)?)
        }
        _ => None,
    }
}

/// Guard names in the path/unary/binary forms supported by integer folding.
/// Other forms pass this guard but must still be accepted by the evaluator;
/// this is not a general-purpose traversal of every name an expression can read.
pub(super) fn names_only_compile_time_values(
    checker: &TypeChecker<'_>,
    expr: &HirExpression,
) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => {
            checker.const_values.module_const_ints.contains(def_id)
                || checker.const_values.compile_time_locals.contains(def_id)
        }
        HirExpressionKind::Unary(_, inner) => names_only_compile_time_values(checker, inner),
        HirExpressionKind::Binary(_, lhs, rhs) => {
            names_only_compile_time_values(checker, lhs)
                && names_only_compile_time_values(checker, rhs)
        }
        _ => true,
    }
}

/// Fold named compile-time facts using their recorded post-store values.
/// Named leaves are limited to values recorded as i128; intermediate arithmetic
/// uses the same exact, budgeted Magnus fold as literal expressions.
pub(super) fn const_int_exact_named(
    checker: &TypeChecker<'_>,
    expr: &HirExpression,
) -> Option<Magnus> {
    match &expr.kind {
        HirExpressionKind::Path(id) => {
            if !names_only_compile_time_values(checker, expr) {
                return None;
            }
            Some(Magnus::from_i128(
                *checker.const_values.const_int_values.get(id)?,
            ))
        }
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
            Some(-const_int_exact_named(checker, inner)?)
        }
        HirExpressionKind::Unary(radix_hir::HirUnOp::BitNot, inner) => {
            Some(const_int_exact_named(checker, inner)?.bit_not())
        }
        HirExpressionKind::Binary(op, lhs, rhs) => fold_const_binary(
            *op,
            &const_int_exact_named(checker, lhs)?,
            &const_int_exact_named(checker, rhs)?,
        ),
        _ => const_int_exact(expr),
    }
}

/// Return a supported syntactic integer constant only when its exact value fits `i128`.
///
/// Uses the same grammar, fold budget, and no-diagnostic policy as [`const_int_exact`].
/// `None` also includes a successfully folded value outside `i128`; it does not
/// distinguish an oversized constant from an unsupported or failed fold.
#[must_use]
pub fn const_int_value(expr: &HirExpression) -> Option<i128> {
    const_int_exact(expr)?.to_i128()
}

/// Test whether [`const_int_exact`] can currently fold this HIR expression.
///
/// This performs the fold, including its allocation/work budget; it is not merely a
/// syntax classification or a check of `expr.ty`. `false` includes unsupported and
/// declined folds, not just runtime-dependent values. No HIR or checker state changes.
#[must_use]
pub fn is_const_int(expr: &HirExpression) -> bool {
    const_int_exact(expr).is_some()
}

/// Fold an `i128` integer expression using recorded named constant values as leaves.
///
/// `values` must use the same analysis's `DefId`s and contain post-store immutable
/// integer values, not raw initializers or mutable bindings. A `Path` reads only that
/// map; no resolver lookup or initializer recursion is performed. All other accepted
/// shapes follow the literal/operator grammar of `const_int_exact`.
///
/// Unlike that bignum fold, operator evaluation here stays on the `i128` fast path.
/// `None` includes missing names, unsupported nodes/operators, checked intermediate
/// overflow, zero divisors, and shift counts outside that path's limits (left: 0..100;
/// right: 0..127, both upper limits exclusive). A representable remainder may still be
/// declined if the intermediate divisor-times-quotient overflows. The map and HIR are
/// not mutated and failure emits no diagnostic.
#[must_use]
pub(crate) fn const_int_value_resolved(
    expr: &HirExpression,
    values: &handroll::FxHashMap<radix_types::DefId, i128>,
) -> Option<i128> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => values.get(def_id).copied(),
        HirExpressionKind::Literal(HirLiteral::Int(value)) => i128::from(*value).into(),
        HirExpressionKind::Literal(HirLiteral::BigInt(_)) => const_int_value(expr),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
            const_int_value_resolved(inner, values)?.checked_neg()
        }
        HirExpressionKind::Unary(radix_hir::HirUnOp::BitNot, inner) => {
            Some(!const_int_value_resolved(inner, values)?)
        }
        HirExpressionKind::Binary(op, lhs, rhs) => fold_const_i128(
            *op,
            const_int_value_resolved(lhs, values)?,
            const_int_value_resolved(rhs, values)?,
        ),
        _ => None,
    }
}

/// Divide with floor rounding, correcting Rust's truncation when signs differ.
///
/// `None` covers zero divisors and `i128::MIN / -1`. The checked division precedes
/// remainder so neither exceptional division can reach an unchecked remainder.
fn floor_div(a: i128, b: i128) -> Option<i128> {
    // Floor rounding, rather than Rust's truncation toward zero, makes a nonzero
    // remainder follow the divisor's sign when later reconstructed as a - b*q.
    let q = a.checked_div(b)?;
    Some(if a % b != 0 && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    })
}

/// Try a checked small-integer fold without allocating a bignum.
///
/// `None` means unsupported operator, overflow, invalid division, or a shift count
/// outside this fast path's limits. Counts are restricted before evaluating Rust shifts;
/// left shift also checks multiplication so shifted-out value bits are not silently lost.
/// `fold_const_binary` can retry on `Magnus`, but `const_int_value_resolved` deliberately
/// treats `None` as an unavailable fold.
fn fold_const_i128(op: HirBinOp, a: i128, b: i128) -> Option<i128> {
    match op {
        HirBinOp::Add => a.checked_add(b),
        HirBinOp::Sub => a.checked_sub(b),
        HirBinOp::Mul => a.checked_mul(b),
        HirBinOp::Div => floor_div(a, b),
        HirBinOp::Mod => Some(a - b.checked_mul(floor_div(a, b)?)?),
        HirBinOp::BitAnd => Some(a & b),
        HirBinOp::BitOr => Some(a | b),
        HirBinOp::BitXor => Some(a ^ b),
        HirBinOp::Shl => {
            let n = u32::try_from(b).ok().filter(|n| *n < 100)?;
            a.checked_mul(1_i128 << n)
        }
        HirBinOp::Shr => {
            let n = u32::try_from(b).ok().filter(|n| *n < 127)?;
            Some(a >> n)
        }
        _ => None,
    }
}

/// Fold an integer operator exactly, retrying small-path failures on `Magnus`.
///
/// Multiplication and left shift check the bit budget before constructing a large
/// result; all bignum binary results are checked against it afterward. Unsupported
/// operators and bignum arithmetic errors return `None` without diagnostics. A left
/// shift requires a count representable as `u64`; a large right shift can collapse
/// to zero or minus one without constructing a correspondingly large integer.
pub(in crate::passes) fn fold_const_binary(op: HirBinOp, a: &Magnus, b: &Magnus) -> Option<Magnus> {
    if let (Some(x), Some(y)) = (a.to_i128(), b.to_i128())
        && let Some(folded) = fold_const_i128(op, x, y)
    {
        return Some(Magnus::from_i128(folded));
    }
    // A failed small fold is not necessarily an invalid source operation: an
    // overflowed intermediate or a large nonnegative shift can still fold exactly.
    let folded = match op {
        HirBinOp::Add => a + b,
        HirBinOp::Sub => a - b,
        HirBinOp::Mul => a.mul_within(b, FOLD_CEILING_BITS).ok()?,
        HirBinOp::Div => a.div_floor(b).ok()?,
        HirBinOp::Mod => a.mod_floor(b).ok()?,
        HirBinOp::BitAnd => a.bit_and(b),
        HirBinOp::BitOr => a.bit_or(b),
        HirBinOp::BitXor => a.bit_xor(b),
        HirBinOp::Shl => a.shl_within(b.to_u64()?, FOLD_CEILING_BITS).ok()?,
        HirBinOp::Shr => a.shr_by(b).ok()?,
        _ => return None,
    };
    (!folded.exceeds_ceiling(FOLD_CEILING_BITS)).then_some(folded)
}

/// How an operand contributes to integer typing, not a stored HIR classification.
///
/// Classification tries syntactic folding first, so even an annotated constant can
/// contribute a singleton instead of its provisional declared width.
#[derive(Clone)]
enum Operand {
    /// Foldable integer expression with its exact arbitrary-precision value.
    Const(Magnus),
    /// Declared participating integer width, including policy words outside word rings.
    Plain(NumericWidth),
    /// A trapping ranged cell with its declared interval and the width it refines.
    ///
    /// The interval, not the raw width, is what the cell's value can hold: a host
    /// `apud` coordinate is `trapping<i64, 0 .. E>`, so `i + 1` stays in `0 .. E`
    /// instead of covering the whole `i64` range.
    Narrowed(NumericWidth, ExactRange),
    /// Operand outside integer range typing, such as a float, decimal, or unresolved type.
    Other,
}

/// Classify a syntactic integer constant at any size, ignoring its HIR type.
fn const_operand(expr: &HirExpression) -> Option<Operand> {
    const_int_exact(expr).map(Operand::Const)
}

/// What an expected type means for a constant-only expression.
enum ConstSlot {
    /// An integer slot: the constant takes its type.
    Integer(TypeId),
    /// A float slot: the constant takes its type after an exactness check.
    Float(TypeId),
    /// A word or decimal slot retains its own family-specific shaping.
    Legacy,
    /// No usable numeric hint: the constant defaults to bare `numerus`.
    Default,
}

impl TypeChecker<'_> {
    /// Resolve the width of a plain integer, including trapping ranged cells and `inf`.
    ///
    /// Peels substitutions, aliases, and outer access markers. `None` excludes policy
    /// words, decimals, floats, holes, and non-numerics. Ranged cells contribute their
    /// declared width, not their refined bounds. `NumericWidth::Inf` is recognized but
    /// its `integer_range()` is `None`, so consumers must handle it separately.
    fn plain_int_width(&self, ty: TypeId) -> Option<NumericWidth> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, resolved) = self.types.peel_access_marker(resolved);
        radix_types::numeric_width::numerus_integer_width(self.types, resolved)
    }

    /// Compute the recorded immutable integer value after applying a declared store policy.
    ///
    /// `declared == None` retains the raw `i128` value. A plain bounded integer must hold
    /// the value, a modular word reduces it to its signed/unsigned ring, and a saturating
    /// word clamps it. Ranged integer cells apply their policy to their explicit bounds.
    /// Returns `None` for unsupported cells (including `inf`, floats, and decimals) or a
    /// trapping value outside its slot. The caller supplies an arena-local declared type
    /// and records only immutable definitions; this helper does not enforce immutability.
    ///
    /// Named-axis/extent consumers must see the stored value: a modular `u8` initialized
    /// with 256 holds zero, not 256. No map entry or HIR is modified here. Wrapping
    /// formulas use ordinary `i128` intermediates, not the bignum constant-fold path.
    ///
    /// # Panics
    ///
    /// With overflow checks enabled, a wrapping formula can panic when `value - lo`
    /// exceeds `i128`, even if the final stored residue would fit the declared width.
    /// Ranged bounds are assumed to be valid, ordered bounds from type lowering.
    pub(crate) fn stored_const_int(&self, declared: Option<TypeId>, value: i128) -> Option<i128> {
        let Some(declared) = declared else {
            return Some(value);
        };
        let mut ty = self.resolve_inferred_type(declared);
        ty = self.types.peel_access_marker(ty).1;
        while let Type::Alias(_, inner) = self.types.get(ty) {
            ty = self.resolve_inferred_type(*inner);
        }
        let within = |(lo, hi): IntRange| (lo..=hi).contains(&value).then_some(value);
        match self.types.get(ty) {
            Type::Primitive(Primitive::Int | Primitive::Signed) => {
                within((i128::from(i64::MIN), i128::from(i64::MAX)))
            }
            Type::Primitive(Primitive::Unsigned) => within((0, i128::from(u64::MAX))),
            Type::SizedNumeric(Primitive::Int, width) => within(width.integer_range()?),
            Type::ModularWord(width) => {
                // The word is the ring of 2^bits values starting at the
                // range's floor, so signed words reinterpret the residue.
                let (lo, hi) = width.integer_range()?;
                Some(radix_types::IntPolicy::wrap_range(value, lo, hi))
            }
            Type::SaturatingWord(width) => {
                let (lo, hi) = width.integer_range()?;
                Some(value.clamp(lo, hi))
            }
            // A ranged cell applies its policy to the range once, at the store.
            Type::RangedInt { policy, lo, hi, .. } => Some(match policy {
                radix_types::IntPolicy::Trapping => within((*lo, *hi))?,
                radix_types::IntPolicy::Wrapping => {
                    radix_types::IntPolicy::wrap_range(value, *lo, *hi)
                }
                radix_types::IntPolicy::Saturating => value.clamp(*lo, *hi),
            }),
            _ => None,
        }
    }

    /// Declared width of an integer that takes part in the range rule.
    ///
    /// Extends `plain_int_width` to wrapping/saturating integer words and ranged cells.
    /// The width, not a cell's explicit bounds, determines expression arithmetic;
    /// reduction or clamping is applied at a store. `None` delegates other families
    /// to their own rules. Recognition alone does not authorize a mixed-policy join.
    fn range_int_width(&self, ty: TypeId) -> Option<NumericWidth> {
        self.plain_int_width(ty).or_else(|| {
            let shape = self.numeric_shape(self.resolve_inferred_type(ty))?;
            shape.width.filter(|_| {
                matches!(shape.family, IntFamily::Saturating | IntFamily::Modular)
                    && shape.prim == Primitive::Int
            })
        })
    }

    /// Whether host integer expressions preserve exact mathematical intervals
    /// across chained operators instead of re-reading each subexpression's
    /// power-of-two container width.
    pub(super) fn exact_host_intervals(&self) -> bool {
        !self.body.posture.is_device_function()
            && matches!(
                self.config.target.int_width_admission(),
                IntWidthAdmission::All
                    | IntWidthAdmission::UpTo128AndInferredWide
                    | IntWidthAdmission::NativeAndWide
                    | IntWidthAdmission::NativeAndInferredWide
                    | IntWidthAdmission::NativeAndExactInferred128
            )
    }

    pub(super) fn exact_host_integers(&self) -> bool {
        !self.body.posture.is_device_function()
            && self.config.target.int_width_admission()
                == IntWidthAdmission::NativeAndExactInferred128
    }

    // A positive interval derived from signed operands can use the signed
    // carrier when its actual bounds fit, even if the generic interval rule
    // selects an unsigned container of the same bit width.
    fn exact_host_width(&self, width: NumericWidth, range: &ExactRange) -> NumericWidth {
        if self.exact_host_integers()
            && width == NumericWidth::UnsignedBits(128)
            && range.to_int_range().is_some()
        {
            NumericWidth::SignedBits(128)
        } else {
            width
        }
    }

    fn exact_host_operand(&self, mut expr: &HirExpression) -> Option<ExactRange> {
        // A trapping store preserves the input on its successful path. In
        // particular, a redundant same-width check on an inferred binding
        // must not discard its initializer interval.
        while let HirExpressionKind::Conversion {
            source,
            target: radix_hir::HirConversionTarget::Type(slot),
            implicit: Some(_),
            ..
        } = &expr.kind
        {
            if !self
                .plain_int_width(*slot)
                .is_some_and(NumericWidth::is_wide_int)
            {
                break;
            }
            expr = source;
        }
        if let Some(range) = self.store_state.exact_host_exprs.get(&expr.id) {
            return Some(range.clone());
        }
        if let HirExpressionKind::Path(def) = expr.kind
            && let Some(range) = self.store_state.exact_host_locals.get(&def)
        {
            return Some(range.clone());
        }
        Self::operand_range(&self.classify_operand(expr, expr.ty?))
    }

    /// Record flow-refined constant integer bounds for `expr.id` without altering
    /// `exact_host_exprs` or typechecking width inference.
    ///
    /// Intersects normalized finite constant endpoints from `range_of_expr` with
    /// the declared integer type's finite `[min, max]` bounds, failing closed on
    /// empty/contradictory intervals or unbounded (`inf`) widths. Keyed strictly
    /// by per-read expression `HirId` (never `DefId`) so mutable bindings refined
    /// inside guards stay sound and never leak past mutations or out of branches.
    fn record_flow_expr_range(&mut self, expr: &mut HirExpression, synthesized: TypeId) {
        let resolved_ty = self.resolve_inferred_type(synthesized);
        if !self.is_integer(resolved_ty) {
            return;
        }
        let Some(shape) = self.numeric_shape(resolved_ty) else {
            return;
        };
        let Some(width) = shape.width.filter(|w| !w.is_decimal()) else {
            return;
        };
        let Some((decl_lo, decl_hi)) = width.integer_bounds_magnus() else {
            return;
        };
        // `finish_expr_check` has not annotated `expr.ty` yet so `expr.id` is still
        // the authored node (before implicit store conversions wrap it).
        let saved_ty = expr.ty.replace(resolved_ty);
        let range = self.range_of_expr(expr);
        expr.ty = saved_ty;
        let flow_lo = super::flow_range_produce::lo_const(&range).map(Magnus::from_i128);
        let flow_hi = range
            .ceilings()
            .filter_map(|endpoint| match endpoint.key {
                super::flow_range::BoundKey::Const(value) => Some(value),
                _ => None,
            })
            .min()
            .map(Magnus::from_i128);
        if flow_lo.is_none() && flow_hi.is_none() {
            return;
        }
        let lo = match flow_lo {
            Some(bound) if bound > decl_lo => bound,
            _ => decl_lo.clone(),
        };
        let hi = match flow_hi {
            Some(bound) if bound < decl_hi => bound,
            _ => decl_hi.clone(),
        };
        // Fail closed on contradictory/empty intervals (e.g. unreachable branches).
        if lo > hi {
            return;
        }
        let is_tighter = lo > decl_lo || hi < decl_hi;
        let is_ranged_cell = matches!(expr.kind, HirExpressionKind::Path(_))
            && self.declared_cell_bounds(resolved_ty).is_some();
        if is_tighter || is_ranged_cell {
            self.store_state
                .flow_expr_ranges
                .insert(expr.id, ExactRange { lo, hi });
        }
    }

    pub(super) fn record_exact_host_expr(&mut self, expr: &mut HirExpression, ty: TypeId) {
        self.record_flow_expr_range(expr, ty);
        if !self.exact_host_intervals() {
            return;
        }
        let Some(declared_width) = self.plain_int_width(ty) else {
            return;
        };
        let range = match &expr.kind {
            HirExpressionKind::Binary(op, l, r) => self
                .exact_host_operand(l)
                .zip(self.exact_host_operand(r))
                .and_then(|(l, r)| match op {
                    HirBinOp::BitAnd => Some(l.bit_and(&r)),
                    HirBinOp::BitOr | HirBinOp::BitXor => Some(l.hull(&r)),
                    HirBinOp::Shr => Some(l),
                    _ => Self::scalar_binary_range(*op, &l, &r),
                }),
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, operand) => {
                self.exact_host_operand(operand).map(|r| r.neg())
            }
            HirExpressionKind::Unary(radix_hir::HirUnOp::BitNot, operand) => {
                self.exact_host_operand(operand).map(|r| r.bit_not())
            }
            HirExpressionKind::MethodCall(receiver, name, _, args, _) => {
                self.exact_host_method_range(receiver, *name, args)
            }
            _ => None,
        };
        // Avoid recording a narrower exact interval when a trapping ranged cell
        // pinned the expression type to its wider declared width (`i + 1` over
        // `trapping<i64, 0..E>` stays `i64` rather than shrinking downstream).
        // On `NativeAndInferredWide` targets, `width_type` collapses wide
        // inferred results back to `I64`, so `declared_bits <= range_bits`
        // remains true there while still blocking ranged-cell shrinkage.
        if let Some(range) = range {
            let preserves_declared = match (
                declared_width.int_bit_width(),
                range.smallest_width().int_bit_width(),
            ) {
                (Some(declared_bits), Some(range_bits)) => declared_bits <= range_bits,
                (_, None) => true,
                (None, Some(_)) => false,
            };
            if preserves_declared {
                self.store_state.exact_host_exprs.insert(expr.id, range);
            }
        }
    }

    fn exact_host_method_range(
        &mut self,
        receiver: &HirExpression,
        name: Symbol,
        args: &[radix_hir::HirCallArg],
    ) -> Option<ExactRange> {
        let id = radix_intrinsics::IntrinsicId::from_canonical_key(self.interner?.resolve(name))?;
        let carrier = self.value_carrier_type(receiver.ty?);
        self.plain_int_width(carrier)?;
        let base = self.exact_host_operand(receiver)?;
        match id {
            radix_intrinsics::IntrinsicId::Abs if args.is_empty() => Some(base.abs()),
            radix_intrinsics::IntrinsicId::Power if args.len() == 1 => {
                match const_int_value(&args[0].expr) {
                    Some(exponent) if (0..=range::MAX_CONST_EXPONENT).contains(&exponent) => {
                        base.pow_const(exponent)
                    }
                    _ => Some(base.pow_unbounded()),
                }
            }
            radix_intrinsics::IntrinsicId::ShiftedLeft if args.len() == 1 => {
                base.shl(&Self::method_arg_range(&base, args))
            }
            radix_intrinsics::IntrinsicId::Divided if args.len() == 1 => {
                Some(base.floor_div(&Self::method_arg_range(&base, args)))
            }
            _ => None,
        }
    }

    pub(super) fn record_exact_host_local(&mut self, def: DefId, init: &HirExpression, ty: TypeId) {
        if self.exact_host_intervals()
            && self
                .plain_int_width(ty)
                .is_some_and(NumericWidth::is_wide_int)
            && let Some(range) = self.exact_host_operand(init)
        {
            self.store_state.exact_host_locals.insert(def, range);
        }
    }

    /// Intern the plain integer type for `width`, canonicalizing `I64` to bare `numerus`.
    ///
    /// Callers supply an integer width (including `Inf`), not a float or decimal width.
    /// Returns an ID in this checker's arena and does not validate that precondition.
    ///
    /// A checked-carrier text target declares an inferred arithmetic result in its
    /// native width instead: every operation traps on overflow, so the exact
    /// interval is a checking fact (stores reconstruct it through `value_range`),
    /// not a declared carrier. Exact-carrier targets retain the width, including
    /// unsupported widths so codegen can refuse them by name.
    /// Targets without a carrier keep the exact width so
    /// `reject_wide_int_type` still refuses them by name, and execution and
    /// artifact targets keep the exact width so wide values stay exactly typed.
    pub(super) fn width_type(&mut self, width: NumericWidth) -> TypeId {
        if width == NumericWidth::I64 {
            self.number_type()
        } else if width.is_wide_int()
            && !self.body.preserve_wide_integers
            && !self.config.target.preserves_inferred_wide_int()
            && self.config.target.int_width_admission() == IntWidthAdmission::NativeAndInferredWide
        {
            // The native carrier is the plain integer primitive: a distinct sized
            // identity would read as a non-default width to consumers matching
            // `Type::Primitive` (the host-lane scalar admission among them).
            self.number_type()
        } else {
            // Inferred, not authored: the exact interval may exceed 64 bits.
            // Targets still need a carrier that represents the entire interval.
            self.types.inferred_int(width)
        }
    }

    /// Classify an expected type for constant-only expression typing.
    ///
    /// No expectation or a non-numeric shape means default integer typing. Word/decimal
    /// families retain their own shaping; a plain float requests an exactness check.
    /// The selected payload type is obtained through `numeric_expected_type`.
    fn const_slot(&self, expected: Option<TypeId>) -> ConstSlot {
        let Some(expected) = expected else {
            return ConstSlot::Default;
        };
        let expected = self.resolve_inferred_type(expected);
        let Some(shape) = self.numeric_shape(expected) else {
            return ConstSlot::Default;
        };
        let ty = self.numeric_expected_type(expected);
        if !matches!(shape.family, IntFamily::Plain | IntFamily::FloatParam(_))
            || shape.is_decimal()
        {
            return ConstSlot::Legacy;
        }
        if shape.prim == Primitive::Float {
            return ConstSlot::Float(ty);
        }
        ConstSlot::Integer(ty)
    }

    /// Tell operand checking to retain word/decimal shaping for a constant-only pair.
    ///
    /// `None` or a non-numeric expected type is not such a hint. This query does not
    /// evaluate the operands, bind holes, or diagnose unsupported destinations.
    pub(super) fn const_pair_is_legacy(&self, expected: Option<TypeId>) -> bool {
        matches!(self.const_slot(expected), ConstSlot::Legacy)
    }

    /// Type a syntactic integer constant without forcing it to a bounded peer's width.
    ///
    /// The caller has identified a constant expression. Wide positive `Int` literals
    /// receive a `u64` hint; larger non-small-literal folds receive `inf` so the eventual
    /// join or store, rather than an intermediate literal, can judge the exact value.
    /// Small literals and directly negated small literals retain normal literal checks.
    /// Delegates to expression checking, which annotates HIR and can append diagnostics.
    pub(super) fn check_const_operand(&mut self, expr: &mut HirExpression) -> TypeId {
        let wide = matches!(
            &expr.kind,
            HirExpressionKind::Literal(HirLiteral::Int(value)) if i64::try_from(*value).is_err()
        );
        if wide {
            let u64_ty = self.types.sized_numeric(Primitive::Int, NumericWidth::U64);
            return self.check_expr_with_expected(expr, Some(u64_ty));
        }
        // A constant is untyped and exact, so one beyond every
        // 64-bit integer (`18446744073709551616`, `2 ⇐ 200`) is checked as an
        // `inf` here and judged where it lands (`constant_expression_type`,
        // the store and the range rule), never by its own literal.
        // A (negated) `u64`-sized literal keeps the literal rule's own error.
        let plain_literal = match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(_)) => true,
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
                matches!(inner.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
            }
            _ => false,
        };
        if !plain_literal
            && const_int_exact(expr).is_some_and(|value| !Self::fits_container_value(&value))
        {
            let hint = if self.exact_host_integers()
                && const_int_exact(expr).is_some_and(|v| v.to_i128().is_some())
            {
                self.width_type(NumericWidth::SignedBits(128))
            } else {
                self.inf_type()
            };
            return self.check_expr_with_expected(expr, Some(hint));
        }
        self.check_expr(expr)
    }

    /// Check a comparison operand, preserving host integer constants as exact values.
    ///
    /// Host foldable integer expressions use `check_const_operand`, allowing the peer
    /// comparison rules to judge their value. Other expressions and device functions
    /// use ordinary checking. Returns the checked type and may annotate HIR or diagnose.
    pub(super) fn check_comparison_operand(&mut self, expr: &mut HirExpression) -> TypeId {
        if !self.body.posture.is_device_function() && is_const_int(expr) {
            return self.check_const_operand(expr);
        }
        self.check_expr(expr)
    }

    /// Check a known constant operand after the peer's type has been established.
    ///
    /// Plain bounded peers generally leave it unshaped for value-based joining. An `inf`
    /// peer supplies `inf`; float or policy peers supply their numeric payload hint unless
    /// a word-ring exception applies. An unresolved monomorphic peer uses literal hints
    /// from the peer or `expected` (`None` means no outer hint). Error/non-numeric peers
    /// leave the constant independent. Expression checking annotates HIR and may diagnose.
    pub(super) fn check_const_beside(
        &mut self,
        expr: &mut HirExpression,
        peer: TypeId,
        expected: Option<TypeId>,
    ) -> TypeId {
        let resolved = self.resolve_inferred_type(peer);
        if self.is_infer(resolved) {
            let hint = self
                .literal_numeric_expected_from_peer(expr, peer)
                .or_else(|| self.literal_numeric_expected(expr, expected));
            return self.check_expr_with_expected(expr, hint);
        }
        if self.is_inf_type(resolved) {
            // An untyped constant beside an `inf` joins by exact
            // value, whatever its size.
            return self.check_expr_with_expected(expr, Some(resolved));
        }
        if resolved == self.error_type
            || (self.range_int_width(resolved).is_some()
                && !self.constant_joins_word_ring(expr, resolved))
            || self.numeric_shape(resolved).is_none()
        {
            return self.check_const_operand(expr);
        }
        let hint = self.numeric_expected_type(resolved);
        self.check_expr_with_expected(expr, Some(hint))
    }

    /// Prefer a foldable constant's value over its provisional HIR type, else use its width.
    ///
    /// Policy words can participate by width outside a word-ring expression. `Other`
    /// signals that this operand needs the caller's non-range numeric-family rules.
    fn classify_operand(&self, expr: &HirExpression, ty: TypeId) -> Operand {
        if let Some(operand) = const_operand(expr) {
            return operand;
        }
        if let Some(narrowed) = self.ranged_cell_operand(ty) {
            return narrowed;
        }
        self.range_int_width(ty)
            .map_or(Operand::Other, Operand::Plain)
    }

    /// Classify a trapping ranged cell by the interval its declared type pins.
    ///
    /// A `RangedInt` carries literal `i128` bounds; a `WitnessRangedInt` carries index
    /// expressions, admitted only when both evaluate to a literal extent. Any other
    /// cell, including a symbolic witness, keeps the plain declared-width range.
    fn ranged_cell_operand(&self, ty: TypeId) -> Option<Operand> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, resolved) = self.types.peel_access_marker(resolved);
        if let Some((radix_types::IntPolicy::Trapping, width, lo, hi)) =
            self.types.ranged_int_parts(resolved)
        {
            return Some(Operand::Narrowed(
                width,
                ExactRange {
                    lo: Magnus::from_i128(lo),
                    hi: Magnus::from_i128(hi),
                },
            ));
        }
        let (radix_types::IntPolicy::Trapping, width, lo, hi) =
            self.types.witness_ranged_parts(resolved)?
        else {
            return None;
        };
        let lo = radix_types::evaluate_index_dimension(lo, self.types)
            .ok()?
            .map(Magnus::from_u64)?;
        let hi = radix_types::evaluate_index_dimension(hi, self.types)
            .ok()?
            .map(Magnus::from_u64)?;
        Some(Operand::Narrowed(width, ExactRange { lo, hi }))
    }

    /// Return `inf` before bounded arithmetic if either operand is a typed `inf` width.
    fn inf_join(&mut self, l: &Operand, r: &Operand) -> Option<TypeId> {
        let is_inf = |operand: &Operand| matches!(operand, Operand::Plain(NumericWidth::Inf));
        (is_inf(l) || is_inf(r)).then(|| self.inf_type())
    }

    /// Intern the unbounded plain integer in this checker's type arena.
    pub(super) fn inf_type(&mut self) -> TypeId {
        self.width_type(NumericWidth::Inf)
    }

    /// Append the named integer-constant range error at `span`, without changing HIR.
    pub(super) fn number_literal_out_of_range(&mut self, span: radix_lexer::Span) {
        self.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::IntLiteralOutOfRange,
            span,
        );
    }

    /// Return a singleton constant interval or a bounded declared-width exact interval.
    ///
    /// `Other` and `Plain(Inf)` have no finite interval and return `None`.
    fn operand_range(operand: &Operand) -> Option<ExactRange> {
        match operand {
            Operand::Const(value) => Some(ExactRange::singleton(value.clone())),
            Operand::Plain(width) => ExactRange::from_width(*width),
            Operand::Narrowed(_, range) => Some(range.clone()),
            Operand::Other => None,
        }
    }

    /// Use a constant's singleton range when supplied, otherwise the declared width.
    fn width_or_const_range(width: NumericWidth, konst: Option<i128>) -> Option<ExactRange> {
        konst.map_or_else(
            || ExactRange::from_width(width),
            |value| Some(ExactRange::singleton(Magnus::from_i128(value))),
        )
    }

    /// Choose a constant-only result from its slot or the default bare integer type.
    ///
    /// `None` means word/decimal shaping belongs to the caller. Integer slots return
    /// their type without a fit check here; float slots check a supplied exact value.
    /// Without a slot, values outside the combined 64-bit range diagnose and return
    /// `Some(error_type)`. A missing fold value skips value checks, not type selection;
    /// later store validation still owns whether the value can land in the slot.
    fn constant_expression_type(
        &mut self,
        value: Option<Magnus>,
        expected: Option<TypeId>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        match self.const_slot(expected) {
            ConstSlot::Legacy => None,
            ConstSlot::Integer(ty) => Some(ty),
            ConstSlot::Float(ty) => {
                if value.is_some_and(|v| !self.check_float_exact_constant(ty, &v, span)) {
                    return Some(self.error_type);
                }
                Some(ty)
            }
            ConstSlot::Default => {
                // A lone constant defaults to `int`, so it must
                // fit a 64-bit integer; only an `inf` slot holds more.
                if value.is_some_and(|v| !Self::fits_container_value(&v)) {
                    self.number_literal_out_of_range(span);
                    return Some(self.error_type);
                }
                Some(self.number_type())
            }
        }
    }

    /// Test exact membership in the combined bounded range `[-2^63, 2^64 - 1]`.
    ///
    /// This is not membership in one particular type: a positive value above `i64::MAX`
    /// may pass because `u64` holds it. Values outside `i128` necessarily return `false`.
    pub(super) fn fits_container_value(value: &Magnus) -> bool {
        value
            .to_i128()
            .is_some_and(|v| range::fits_container((v, v)))
    }

    /// Read the admitted binary float width(s) for a resolved float slot.
    ///
    /// Concrete sized/policy/ranged floats yield their single width; bare `fractus`
    /// defaults to `F64`; `float`-constrained generic parameters (`FloatParam`) return
    /// all admitted binary float widths (`f16`..`f64`) so constants are checked
    /// against every instantiation.
    fn float_slot_widths(&self, float_ty: TypeId) -> &'static [NumericWidth] {
        const F16: &[NumericWidth] = &[NumericWidth::F16];
        const BF16: &[NumericWidth] = &[NumericWidth::BF16];
        const F32: &[NumericWidth] = &[NumericWidth::F32];
        const F64: &[NumericWidth] = &[NumericWidth::F64];
        const ALL_BINARY_FLOATS: &[NumericWidth] = &[
            NumericWidth::F16,
            NumericWidth::BF16,
            NumericWidth::F32,
            NumericWidth::F64,
        ];
        match self.types.get(self.resolve_inferred_type(float_ty)) {
            Type::SizedNumeric(Primitive::Float, width)
            | Type::PolicyFloat(_, width)
            | Type::RangedFloat { width, .. } => match width {
                NumericWidth::F16 => F16,
                NumericWidth::BF16 => BF16,
                NumericWidth::F32 => F32,
                _ => F64,
            },
            Type::Param(sym) if self.is_float_param_symbol(*sym) => ALL_BINARY_FLOATS,
            _ => F64,
        }
    }

    /// Check an `i128` constant's range and exact representability in a known float slot.
    ///
    /// Reports a `TypeMismatch` at `span` and returns `false` on overflow or loss of
    /// integer precision; otherwise returns `true`. Overflow takes diagnostic precedence
    /// over inexactness. Does not perform a conversion or change the expression type.
    #[allow(clippy::cast_precision_loss)] // WHY: this approximation is used only for range checking; exactness is checked separately.
    pub(super) fn check_float_integer_constant(
        &mut self,
        float_ty: TypeId,
        value: i128,
        span: radix_lexer::Span,
    ) -> bool {
        let widths = self.float_slot_widths(float_ty);
        let issue = if widths
            .iter()
            .any(|&width| radix_types::float_overflows(width, value as f64))
        {
            radix_diagnostics::DiagnosticId::FloatConstantOutOfRange
        } else if widths
            .iter()
            .any(|&width| !radix_types::float_holds_integer(width, value))
        {
            radix_diagnostics::DiagnosticId::FloatConstantInexact
        } else {
            return true;
        };
        self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
        false
    }

    /// Check a constant of any size when implicit float shaping requests exactness.
    ///
    /// Values fitting `i128` use `check_float_integer_constant`. Larger values are checked
    /// against the slot's finite range using their `f64` approximation, then round-tripped
    /// through `Magnus::from_f64` for exactness. That larger-value branch tests the `f64`
    /// round trip, not the destination's significand precision for `f16`, `bf16`, or `f32`.
    ///
    /// Failure appends an overflow/inexactness `TypeMismatch` at `span` and returns
    /// `false`; success returns `true`. No HIR conversion is constructed here.
    pub(super) fn check_float_exact_constant(
        &mut self,
        float_ty: TypeId,
        value: &Magnus,
        span: radix_lexer::Span,
    ) -> bool {
        if let Some(small) = value.to_i128() {
            return self.check_float_integer_constant(float_ty, small, span);
        }
        let widths = self.float_slot_widths(float_ty);
        let approx = value.to_f64();
        let issue = if widths
            .iter()
            .any(|&width| Self::float_constant_overflows(width, approx))
        {
            radix_diagnostics::DiagnosticId::FloatConstantOutOfRange
        } else if Magnus::from_f64(approx).ok().as_ref() != Some(value) {
            radix_diagnostics::DiagnosticId::FloatConstantInexact
        } else {
            return true;
        };
        self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
        false
    }

    /// Reject an integer constant explicitly converted beyond a float slot's finite range.
    ///
    /// Explicit conversion may round, so this does not impose implicit shaping's
    /// exactness test. `true` also means not applicable: the target is not a recognized
    /// float slot or the source cannot be folded. Otherwise overflow reports at `span`
    /// and returns `false`. The conversion node itself is owned by `convert.rs`.
    pub(super) fn check_float_conversion_constant(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        let Some(float_ty) = self.expected_float_slot_type(Some(target)) else {
            return true;
        };
        let Some(value) = const_int_exact(source) else {
            return true;
        };
        let widths = self.float_slot_widths(float_ty);
        if widths
            .iter()
            .any(|&width| Self::float_constant_overflows(width, value.to_f64()))
        {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::FloatConstantOutOfRange,
                span,
            );
            return false;
        }
        true
    }

    /// Whether an integer constant's nearest `f64` (infinite beyond `f64`'s own
    /// range) lies outside the finite range of `width`.
    fn float_constant_overflows(width: NumericWidth, approx: f64) -> bool {
        approx.is_infinite() || radix_types::float_overflows(width, approx)
    }

    /// Check a written float using the selected width's finite overflow threshold.
    ///
    /// The caller supplies a known float slot and the parsed `f64` literal value.
    /// Delegates to `radix_types::float_overflows`; a failing check reports at `span`
    /// and returns `false`, otherwise `true`. This helper adds no separate non-finite
    /// test or precision check and does not round or rewrite the literal.
    pub(super) fn check_float_literal_range(
        &mut self,
        float_ty: TypeId,
        value: f64,
        span: radix_lexer::Span,
    ) -> bool {
        let widths = self.float_slot_widths(float_ty);
        if widths
            .iter()
            .any(|&width| radix_types::float_overflows(width, value))
        {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::FloatConstantOutOfRange,
                span,
            );
            return false;
        }
        true
    }

    /// Reject a foldable negative count for left/right shift, returning whether it diagnosed.
    ///
    /// Reports at the count's span. Non-shift operators and unavailable/nonnegative folds
    /// return `false`; a runtime count's sign must be enforced outside this static check.
    pub(super) fn reject_negative_shift_count(
        &mut self,
        op: HirBinOp,
        count: &HirExpression,
    ) -> bool {
        if !matches!(op, HirBinOp::Shl | HirBinOp::Shr)
            || !const_int_exact(count).is_some_and(|n| n.is_negative())
        {
            return false;
        }
        self.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::ShiftCountNegative,
            count.span,
        );
        true
    }

    /// Reject a foldable negative exponent for the numeric integer `power` intrinsic.
    ///
    /// Only the first argument is inspected; method resolution and arity checking belong
    /// to the caller. A float receiver, other intrinsic, or unavailable/nonnegative fold
    /// returns `false`. A rejection appends the named error at the exponent's span and
    /// returns `true`; this helper does not establish a runtime exponent's sign.
    pub(super) fn reject_negative_potentia_exponent(
        &mut self,
        entry: &radix_intrinsics::MethodIntrinsic,
        receiver_ty: TypeId,
        args: &[radix_hir::HirCallArg],
    ) -> bool {
        if radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name)
            != Some(radix_intrinsics::IntrinsicId::Power)
            || !matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Numeric)
            || !self.is_integer(receiver_ty)
        {
            return false;
        }
        let Some(exponent) = args
            .first()
            .filter(|arg| const_int_exact(&arg.expr).is_some_and(|n| n.is_negative()))
        else {
            return false;
        };
        self.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::PowerExponentNegative,
            exponent.expr.span,
        );
        true
    }

    /// Select a host scalar result type for integer `+`, `-`, `*`, floor division/remainder.
    ///
    /// Operands must already be checked and their types belong to this checker; the
    /// caller supplies one of the listed arithmetic operators. `expected == None` means
    /// no result-slot hint. `None` delegates unsupported families, word rings, open/error
    /// types, or device functions to the caller. `Some(error_type)` means a handled join
    /// failed and has emitted a diagnostic at `span` or an offending constant's span.
    ///
    /// The `inf` join precedes bounded range typing; constants alone use the optional slot
    /// hint, and constants beside bounded values must fit the combined 64-bit range.
    /// Other results select a width from declared ranges, capped at 64 bits rather than
    /// proving the actual expression value fits that type. Store checks remain necessary.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn arithmetic_range_type(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        expected: Option<TypeId>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if self.in_word_ring(lhs, &[lhs_ty, rhs_ty])
            && let Some(&word) = self.store_state.word_ring.get(&lhs.id)
            && self.types.equals(self.resolve_inferred_type(lhs_ty), word)
            && self.types.equals(self.resolve_inferred_type(rhs_ty), word)
        {
            return None;
        }
        let (l, r) = self.range_operands(lhs, rhs, lhs_ty, rhs_ty)?;
        // Unbounded integer arithmetic joins by value regardless of source policy.
        if let Some(inf) = self.inf_join(&l, &r) {
            return Some(inf);
        }
        if Self::both_constant(&l, &r) {
            return self.constant_expression_type(
                Self::fold_constants(op, lhs, rhs),
                expected,
                span,
            );
        }
        let operand = |expr, classified| {
            if self.exact_host_intervals() {
                self.exact_host_operand(expr)
                    .or_else(|| Self::operand_range(classified))
            } else {
                Self::operand_range(classified)
            }
        };
        let (a, b) = (operand(lhs, &l)?, operand(rhs, &r)?);
        // `mul` refuses past `MAX_STATIC_BIT_WIDTH` instead of capping.
        let Some(result) = Self::scalar_binary_range(op, &a, &b) else {
            return (op == HirBinOp::Mul).then(|| self.inf_type());
        };
        let width = Self::declared_or_smallest_width(&result, &l, &r);
        Some(self.width_type(self.exact_host_width(width, &result)))
    }

    /// Choose the result width for an exact operand interval.
    ///
    /// A trapping ranged cell computes as the plain width it refines (ruling 51):
    /// when the exact result interval still fits that declared width, the result
    /// keeps it instead of shrinking to the narrowest container. `i + 1` over a
    /// host `apud` coordinate therefore stays `numerus`, not an `i8` that cannot
    /// address a tensor. A result past the declared width uses the smallest
    /// container that holds the interval, as every other operand pair does.
    fn declared_or_smallest_width(result: &ExactRange, l: &Operand, r: &Operand) -> NumericWidth {
        let declared = [l, r]
            .into_iter()
            .filter_map(|operand| match operand {
                Operand::Narrowed(width, _) => Some(*width),
                _ => None,
            })
            .max_by_key(|width| width.int_bit_width());
        if let Some(width) = declared
            && let Some((lo, hi)) = width.integer_bounds_magnus()
            && result.lo >= lo
            && result.hi <= hi
        {
            return width;
        }
        result.smallest_width()
    }

    /// Recognize pairs of exact constant classes, including values beyond `i128`.
    fn both_constant(l: &Operand, r: &Operand) -> bool {
        matches!(l, Operand::Const(_)) && matches!(r, Operand::Const(_))
    }

    /// Fold a constant-only binary pair, with the same decline cases as `const_int_exact`.
    fn fold_constants(op: HirBinOp, lhs: &HirExpression, rhs: &HirExpression) -> Option<Magnus> {
        fold_const_binary(op, &const_int_exact(lhs)?, &const_int_exact(rhs)?)
    }

    /// Compute an exact interval for scalar arithmetic or left shift.
    fn scalar_binary_range(op: HirBinOp, a: &ExactRange, b: &ExactRange) -> Option<ExactRange> {
        Some(match op {
            HirBinOp::Add => a.add(b),
            HirBinOp::Sub => a.sub(b),
            HirBinOp::Mul => a.mul(b)?,
            HirBinOp::Div => a.floor_div(b),
            HirBinOp::Mod => a.floor_rem(b),
            HirBinOp::Shl => return a.shl(b),
            _ => return None,
        })
    }

    /// Refine a resolved `absolutum`/`potentia`/`sinistrata`/`divisa` intrinsic's registry
    /// result by integer range.
    ///
    /// Inputs are checked receiver/argument types from this arena; `result` is the
    /// registry's fallback type. Host plain bounded integers use their declared interval;
    /// float, decimal, policy-word, unbounded, device, or unrelated receivers keep the
    /// fallback. Tensor absolute value has a separate element-width path below.
    ///
    /// A constant exponent in the range helper's supported domain computes a power
    /// interval; all other exponents use the sign-sensitive 64-bit cap. Negative constant
    /// exponents must be rejected separately. The value-form shift and division twins are
    /// not normalized to `HirBinOp` (they stay failable method calls), so this helper gives
    /// them the binary operator's interval estimate: the widened result type makes the
    /// store insert its checked narrowing node instead of trusting the receiver's width.
    /// This helper interns result types but neither diagnoses nor inserts a store check.
    pub(super) fn integer_method_range_type(
        &mut self,
        entry: &radix_intrinsics::MethodIntrinsic,
        receiver: &HirExpression,
        receiver_ty: TypeId,
        args: &[radix_hir::HirCallArg],
        result: TypeId,
    ) -> TypeId {
        if radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name)
            == Some(radix_intrinsics::IntrinsicId::Abs)
            && matches!(
                entry.receiver,
                radix_intrinsics::IntrinsicReceiver::Tensor
                    | radix_intrinsics::IntrinsicReceiver::Vector
                    | radix_intrinsics::IntrinsicReceiver::Matrix
            )
            && !self.body.posture.is_device_function()
        {
            return self.tensor_abs_range_type(receiver_ty, result);
        }
        if !matches!(
            radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name),
            Some(
                radix_intrinsics::IntrinsicId::Abs
                    | radix_intrinsics::IntrinsicId::Power
                    | radix_intrinsics::IntrinsicId::ShiftedLeft
                    | radix_intrinsics::IntrinsicId::Divided
            )
        ) || !matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Numeric)
            || self.body.posture.is_device_function()
        {
            return result;
        }
        let carrier = self.value_carrier_type(receiver_ty);
        let Some(base) = self
            .plain_int_width(carrier)
            .and_then(ExactRange::from_width)
        else {
            return result;
        };
        let base = if self.exact_host_intervals() {
            self.exact_host_operand(receiver).unwrap_or(base)
        } else {
            base
        };
        let range = match radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name) {
            Some(radix_intrinsics::IntrinsicId::Abs) => base.abs(),
            Some(radix_intrinsics::IntrinsicId::Power) => {
                match args.first().and_then(|arg| const_int_value(&arg.expr)) {
                    Some(exponent) if (0..=range::MAX_CONST_EXPONENT).contains(&exponent) => {
                        match base.pow_const(exponent) {
                            Some(exact) => exact,
                            // Past `MAX_STATIC_BIT_WIDTH`: unbounded, like the shift twin.
                            None => return self.inf_type(),
                        }
                    }
                    _ => base.pow_unbounded(),
                }
            }
            // The failable value twins of `<<` and `/`: exact-carrier computation
            // with the store checking the slot, like the `HirBinOp` twins.
            Some(radix_intrinsics::IntrinsicId::ShiftedLeft) => {
                let Some(shifted) = base.shl(&Self::method_arg_range(&base, args)) else {
                    return self.inf_type();
                };
                shifted
            }
            Some(radix_intrinsics::IntrinsicId::Divided) => {
                base.floor_div(&Self::method_arg_range(&base, args))
            }
            // The gate above admits only the four refined names.
            _ => return result,
        };
        self.width_type(self.exact_host_width(range.smallest_width(), &range))
    }

    /// The interval of a scalar method's first integer argument for result typing.
    fn method_arg_range(base: &ExactRange, args: &[radix_hir::HirCallArg]) -> ExactRange {
        match args.first().and_then(|arg| const_int_exact(&arg.expr)) {
            Some(value) => ExactRange::singleton(value),
            None => base.clone(),
        }
    }

    /// Refine an absolute value by the scalar bounded-integer element interval.
    ///
    /// Preserves shape identity across tensor, vector and matrix carriers and
    /// selects the smallest width for `abs(element)`; policy, float, decimal,
    /// unbounded, and unrelated carriers retain `result`. The caller excludes
    /// device functions before entering this host-only refinement.
    fn tensor_abs_range_type(&mut self, receiver_ty: TypeId, result: TypeId) -> TypeId {
        let carrier = self.value_carrier_type(receiver_ty);
        let (_, mut payload) = self.types.peel_access_marker(carrier);
        while let Type::Alias(_, inner) = self.types.get(payload) {
            payload = *inner;
        }
        let element = match self.types.get(payload) {
            Type::Tensor(element, shape) => {
                let shape = *shape;
                self.abs_element_type(*element)
                    .map(|element| self.types.tensor_with_shape(element, shape))
            }
            Type::Vector(element, width) => {
                let width = *width;
                self.abs_element_type(*element)
                    .map(|element| self.types.vector_with_width(element, width))
            }
            Type::Matrix(element, shape) => {
                let shape = *shape;
                self.abs_element_type(*element)
                    .map(|element| self.types.matrix_with_shape(element, shape))
            }
            _ => None,
        };
        element.unwrap_or(result)
    }

    /// The smallest-width carrier of `abs(element)`, or `None` when the element
    /// is not a plain bounded integer (float, decimal, policy, unbounded).
    fn abs_element_type(&mut self, element: TypeId) -> Option<TypeId> {
        let base = self
            .plain_int_width(element)
            .and_then(ExactRange::from_width)?;
        Some(self.width_type(base.abs().smallest_width()))
    }

    /// Test whether a nonconstant host expression's interval overflows `width`.
    pub(super) fn exceeds_width(
        &self,
        expr: &HirExpression,
        ty: TypeId,
        width: NumericWidth,
    ) -> bool {
        if self.body.posture.is_device_function() || is_const_int(expr) {
            return false;
        }
        let Some((lo, hi)) = width.integer_bounds_magnus() else {
            return false;
        };
        self.value_range(expr, Some(ty))
            .is_some_and(|range| range.lo < lo || range.hi > hi)
    }

    /// Recover a host integer expression's interval without truncating it to its type width.
    pub(super) fn value_range(
        &self,
        expr: &HirExpression,
        ty: Option<TypeId>,
    ) -> Option<ExactRange> {
        if let Some(value) = const_int_exact(expr) {
            return Some(ExactRange::singleton(value));
        }
        let ty = ty.or(expr.ty)?;
        let leaf = || Self::operand_range(&self.classify_operand(expr, ty));
        match &expr.kind {
            HirExpressionKind::Reduction { .. }
            | HirExpressionKind::CarriedReduce { .. }
            | HirExpressionKind::Scan { .. } => Some(self.cap_or_declared(ty)),
            HirExpressionKind::Binary(op, lhs, rhs) => Self::binary_value_range(
                *op,
                &self.value_range(lhs, None)?,
                &self.value_range(rhs, None)?,
            ),
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, operand) => {
                self.value_range(operand, None).map(|r| r.neg())
            }
            HirExpressionKind::Unary(radix_hir::HirUnOp::BitNot, operand) => {
                self.value_range(operand, None).map(|r| r.bit_not())
            }
            HirExpressionKind::MethodCall(receiver, name, _, args, _) => self
                .method_value_range(receiver, *name, args, ty)
                .or_else(leaf),
            HirExpressionKind::Block(block) => self.block_value_range(block).or_else(leaf),
            HirExpressionKind::If {
                then_block,
                else_block,
                ..
            } => {
                let branches = std::iter::once(then_block).chain(else_block.as_ref());
                Self::hull_of(branches.map(|block| self.block_value_range(block))).or_else(leaf)
            }
            HirExpressionKind::Match { arms, .. } => {
                Self::hull_of(arms.iter().map(|arm| self.value_range(&arm.body, None)))
                    .or_else(leaf)
            }
            HirExpressionKind::PolicyDispatch { arms, .. } => {
                Self::hull_of(arms.iter().map(|arm| self.value_range(&arm.body, None)))
                    .or_else(leaf)
            }
            _ => leaf(),
        }
    }

    /// Combine branch intervals; an empty iterator or any unavailable branch returns `None`.
    fn hull_of(branches: impl Iterator<Item = Option<ExactRange>>) -> Option<ExactRange> {
        let mut hull: Option<ExactRange> = None;
        for branch in branches {
            let branch = branch?;
            hull = Some(hull.map_or(branch.clone(), |seen| seen.hull(&branch)));
        }
        hull
    }

    /// Query a block tail's value interval; a statement-only block has no interval here.
    fn block_value_range(&self, block: &radix_hir::HirBlock) -> Option<ExactRange> {
        self.value_range(block.expr.as_deref()?, None)
    }

    /// Use the combined 64-bit value range for an unknown capped result, else its width.
    fn cap_or_declared(&self, ty: TypeId) -> ExactRange {
        let anywhere = ExactRange::from_int_range((i128::from(i64::MIN), i128::from(u64::MAX)));
        match self.plain_int_width(ty) {
            Some(NumericWidth::I64) | None => anywhere,
            Some(width) => ExactRange::from_width(width).unwrap_or(anywhere),
        }
    }

    /// Bound a supported binary value computation over ordered inclusive input intervals.
    pub(super) fn binary_value_range(
        op: HirBinOp,
        a: &ExactRange,
        b: &ExactRange,
    ) -> Option<ExactRange> {
        if let Some(result) = Self::scalar_binary_range(op, a, b) {
            return Some(result);
        }
        match op {
            HirBinOp::BitAnd => Some(a.bit_and(b)),
            HirBinOp::BitOr | HirBinOp::BitXor => {
                let joined = a.hull(b);
                let width = joined.smallest_width();
                Some(ExactRange::from_width(width).unwrap_or(joined))
            }
            HirBinOp::Shr => Some(a.shr()),
            _ => None,
        }
    }

    /// Recover bounds for list/tensor `summa` or an `i64`-capped integer `potentia`.
    fn method_value_range(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        args: &[radix_hir::HirCallArg],
        ty: TypeId,
    ) -> Option<ExactRange> {
        let name = radix_intrinsics::IntrinsicId::from_canonical_key(self.interner?.resolve(name));
        if name == Some(radix_intrinsics::IntrinsicId::Sum) && args.is_empty() {
            let peeled = self
                .types
                .peel_access_marker(self.resolve_inferred_type(receiver.ty?))
                .1;
            return matches!(self.types.get(peeled), Type::Array(_) | Type::Tensor(..))
                .then(|| self.cap_or_declared(ty));
        }
        if name != Some(radix_intrinsics::IntrinsicId::Power)
            || args.len() != 1
            || self.plain_int_width(ty)? != NumericWidth::I64
        {
            return None;
        }
        let base = self.value_range(receiver, None)?;
        Some(match const_int_value(&args[0].expr) {
            Some(exponent) if (0..=range::MAX_CONST_EXPONENT).contains(&exponent) => {
                base.pow_const(exponent)?
            }
            _ => base.pow_unbounded(),
        })
    }

    /// Select the result of `TrueDiv` (`÷`) for checked scalar operands.
    ///
    /// Recognized integer-range pairs produce `f32` only when there is a typed narrow
    /// operand, all typed widths are 8/16-bit, and all constant values fit such a width;
    /// all other integer pairs produce bare `fractus` (`f64`). Two constants alone also
    /// default to `f64`. This width rule does not guarantee exact representation of every
    /// 64-bit integer or every quotient.
    ///
    /// Other pairs first use numeric-family checking; noninteger results pass through,
    /// while word/device integer cases use declared widths plus constant values. Returns
    /// a type from this arena and may retain diagnostics from family checking. Divisor
    /// validity and the actual division operation are not evaluated here.
    pub(super) fn true_division_type(
        &mut self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        if let Some((l, r)) = self.range_operands(lhs, rhs, lhs_ty, rhs_ty) {
            return self.division_float_type(&[l, r]);
        }
        let joined = self.numeric_arithmetic_bin(lhs_ty, rhs_ty, span);
        let resolved = self.resolve_inferred_type(joined);
        let integer = self
            .numeric_shape(resolved)
            .is_some_and(|shape| shape.prim == Primitive::Int && !shape.is_decimal());
        if !integer {
            return joined;
        }
        // Words and device functions: the declared widths decide; a constant
        // operand joins by value.
        let operands: Vec<Operand> = [(lhs, lhs_ty), (rhs, rhs_ty)]
            .iter()
            .map(|(expr, ty)| match const_operand(expr) {
                Some(operand) => operand,
                None => self
                    .numeric_shape(self.resolve_inferred_type(*ty))
                    .and_then(|shape| shape.width)
                    .map_or(Operand::Plain(NumericWidth::I64), Operand::Plain),
            })
            .collect();
        self.division_float_type(&operands)
    }

    /// Choose `f32` for an all-narrow integer pair with a typed operand, otherwise `f64`.
    ///
    /// `Inf`, `Big`, and constants outside 8/16-bit ranges prevent the narrow result.
    /// An empty or constant-only operand list also defaults to `f64`.
    fn division_float_type(&mut self, operands: &[Operand]) -> TypeId {
        let narrow = |width: NumericWidth| width.int_bit_width().is_some_and(|bits| bits <= 16);
        let typed: Vec<NumericWidth> = operands
            .iter()
            .filter_map(|operand| match operand {
                Operand::Plain(width) | Operand::Narrowed(width, _) => Some(*width),
                _ => None,
            })
            .collect();
        // Constants join by value: they widen the result only past 16 bits.
        let constants_fit = operands.iter().all(|operand| match operand {
            Operand::Const(value) => narrow(range::smallest_width_exact(value, value)),
            _ => true,
        });
        if !typed.is_empty() && typed.iter().all(|width| narrow(*width)) && constants_fit {
            self.types
                .sized_numeric(Primitive::Float, NumericWidth::F32)
        } else {
            self.float_type()
        }
    }

    /// Select a host integer result type for AND, OR, XOR, and arithmetic shifts.
    ///
    /// A destination ring whose operand pair already matches its word keeps
    /// that word, so the store reduces each step like arithmetic does.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bitwise_range_type(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        expected: Option<TypeId>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if self.in_word_ring(lhs, &[lhs_ty, rhs_ty])
            && let Some(&word) = self.store_state.word_ring.get(&lhs.id)
            && self.types.equals(self.resolve_inferred_type(lhs_ty), word)
            && self.types.equals(self.resolve_inferred_type(rhs_ty), word)
        {
            return Some(word);
        }
        let (l, r) = self.range_operands(lhs, rhs, lhs_ty, rhs_ty)?;
        if let Some(inf) = self.inf_join(&l, &r) {
            return Some(inf);
        }
        if Self::both_constant(&l, &r) {
            return self.constant_expression_type(
                Self::fold_constants(op, lhs, rhs),
                expected,
                span,
            );
        }
        let operand = |expr, classified| {
            if self.exact_host_intervals() {
                self.exact_host_operand(expr)
                    .or_else(|| Self::operand_range(classified))
            } else {
                Self::operand_range(classified)
            }
        };
        let (a, b) = (operand(lhs, &l)?, operand(rhs, &r)?);
        let result = match op {
            HirBinOp::BitAnd => a.bit_and(&b),
            HirBinOp::BitOr | HirBinOp::BitXor => a.hull(&b),
            HirBinOp::Shl => {
                let Some(shifted) = a.shl(&b) else {
                    return Some(self.inf_type());
                };
                shifted
            }
            HirBinOp::Shr => a,
            _ => return None,
        };
        let width = Self::declared_or_smallest_width(&result, &l, &r);
        Some(self.width_type(width))
    }

    /// Classify a checked host pair only when both can participate in integer range typing.
    fn range_operands(
        &self,
        lhs: &HirExpression,
        rhs: &HirExpression,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
    ) -> Option<(Operand, Operand)> {
        if self.body.posture.is_device_function() {
            return None;
        }
        for ty in [lhs_ty, rhs_ty] {
            let resolved = self.resolve_inferred_type(ty);
            if resolved == self.error_type || self.is_infer(resolved) {
                return None;
            }
        }
        let l = self.classify_operand(lhs, lhs_ty);
        let r = self.classify_operand(rhs, rhs_ty);
        if matches!(l, Operand::Other) || matches!(r, Operand::Other) {
            return None;
        }
        Some((l, r))
    }

    /// Select a range type for nonconstant host integer negation or bitwise complement.
    pub(super) fn unary_range_type(
        &mut self,
        op: radix_hir::HirUnOp,
        operand: &HirExpression,
        operand_ty: TypeId,
    ) -> Option<TypeId> {
        if self.body.posture.is_device_function()
            || is_const_int(operand)
            || self.in_word_ring(operand, &[operand_ty])
        {
            return None;
        }
        let width = self.range_int_width(operand_ty)?;
        if width == NumericWidth::Inf {
            return match op {
                radix_hir::HirUnOp::Neg | radix_hir::HirUnOp::BitNot => Some(self.inf_type()),
                radix_hir::HirUnOp::Not => None,
            };
        }
        let a = if self.exact_host_intervals() {
            self.exact_host_operand(operand)
                .or_else(|| ExactRange::from_width(width))?
        } else {
            ExactRange::from_width(width)?
        };
        let result = match op {
            radix_hir::HirUnOp::Neg => a.neg(),
            radix_hir::HirUnOp::BitNot => a.bit_not(),
            radix_hir::HirUnOp::Not => return None,
        };
        Some(self.width_type(self.exact_host_width(result.smallest_width(), &result)))
    }

    /// Join two plain integer branch/element types by their declared-width intervals.
    pub(super) fn integer_hull_type(
        &mut self,
        a: TypeId,
        b: TypeId,
        _span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let (wa, wb) = (self.plain_int_width(a)?, self.plain_int_width(b)?);
        if wa == NumericWidth::Inf || wb == NumericWidth::Inf {
            return Some(self.inf_type());
        }
        let joined = ExactRange::from_width(wa)?.hull(&ExactRange::from_width(wb)?);
        Some(self.join_range_type(&joined))
    }

    /// Join integer operand ranges for an elementwise result's element type.
    pub(super) fn integer_operand_join(
        &mut self,
        a: (TypeId, Option<i128>),
        b: (TypeId, Option<i128>),
        _span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if self.body.posture.is_device_function() {
            return None;
        }
        // Both sides must be integers even where a constant supplies the range.
        let (wa, wb) = (self.plain_int_width(a.0)?, self.plain_int_width(b.0)?);
        if wa == NumericWidth::Inf || wb == NumericWidth::Inf {
            return Some(self.inf_type());
        }
        let joined =
            Self::width_or_const_range(wa, a.1)?.hull(&Self::width_or_const_range(wb, b.1)?);
        Some(self.join_range_type(&joined))
    }

    /// Apply scalar arithmetic range typing to a lifted integer operation's element type.
    pub(super) fn integer_arith_element_type(
        &mut self,
        op: HirBinOp,
        l: (TypeId, Option<i128>),
        r: (TypeId, Option<i128>),
        _span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if self.body.posture.is_device_function() {
            return None;
        }
        let (wa, wb) = (self.plain_int_width(l.0)?, self.plain_int_width(r.0)?);
        if wa == NumericWidth::Inf || wb == NumericWidth::Inf {
            return Some(self.inf_type());
        }
        let (a, b) = (
            Self::width_or_const_range(wa, l.1)?,
            Self::width_or_const_range(wb, r.1)?,
        );
        // `shl` and `mul` refuse past `MAX_STATIC_BIT_WIDTH` instead of capping; widen
        // the intermediate to unbounded `inf` so the store checks the narrowed slot.
        if matches!(op, HirBinOp::Shl | HirBinOp::Mul) {
            let result = if op == HirBinOp::Shl {
                a.shl(&b)
            } else {
                a.mul(&b)
            };
            return Some(match result {
                Some(exact) => self.width_type(exact.smallest_width()),
                None => self.inf_type(),
            });
        }
        let result = Self::scalar_binary_range(op, &a, &b)?;
        Some(self.width_type(result.smallest_width()))
    }

    /// Select the smallest power-of-two integer width containing `joined`.
    fn join_range_type(&mut self, joined: &ExactRange) -> TypeId {
        self.width_type(joined.smallest_width())
    }

    /// Return a singleton interval for a foldable `i128` branch/element constant.
    pub(super) fn const_join_range(expr: &HirExpression) -> Option<IntRange> {
        const_int_value(expr).map(|value| (value, value))
    }

    /// Join branch/element types with optional exact constant intervals.
    pub(super) fn common_type_with_consts(
        &mut self,
        a: (TypeId, Option<IntRange>),
        b: (TypeId, Option<IntRange>),
        span: radix_lexer::Span,
    ) -> TypeId {
        let (typed, konst) = match (a.1, b.1) {
            (None, Some(range)) => (a.0, range),
            (Some(range), None) => (b.0, range),
            _ => return self.common_type(a.0, b.0, span),
        };
        let Some(width) = self
            .plain_int_width(typed)
            .filter(|_| !self.body.posture.is_device_function())
        else {
            return self.common_type(a.0, b.0, span);
        };
        if width == NumericWidth::Inf {
            // A constant beside an `inf` joins by exact value.
            return self.inf_type();
        }
        if width != NumericWidth::U64 && !width.is_wide_int() && konst.1 <= i128::from(i64::MAX) {
            return self.common_type(a.0, b.0, span);
        }
        let Some(typed_range) = ExactRange::from_width(width) else {
            return self.common_type(a.0, b.0, span);
        };
        let joined = typed_range.hull(&ExactRange::from_int_range(konst));
        self.join_range_type(&joined)
    }

    /// Join checked plain integer endpoints by width or singleton constant value.
    pub(super) fn join_intervallum_bounds(
        &mut self,
        start: (&HirExpression, TypeId),
        end: (&HirExpression, TypeId),
        _span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let side = |this: &Self, (expr, ty): (&HirExpression, TypeId)| {
            let width = this.plain_int_width(ty)?;
            Some((width, const_int_value(expr)))
        };
        let (start_width, start_const) = side(self, start)?;
        let (end_width, end_const) = side(self, end)?;
        if start_const.is_none() || end_const.is_none() {
            // A nonconstant `inf` endpoint gives the loop binder an `inf` type.
            if start_width == NumericWidth::Inf || end_width == NumericWidth::Inf {
                return Some(self.inf_type());
            }
        }
        if start_const.is_some() && end_const.is_some() {
            return None;
        }
        let joined = Self::width_or_const_range(start_width, start_const)?
            .hull(&Self::width_or_const_range(end_width, end_const)?);
        if self.exact_host_integers()
            && self.intervallum_mode.allows_direct_step()
            && joined.smallest_width() == NumericWidth::SignedBits(128)
        {
            // Endpoints retain their own exact types. A direct host walk still
            // delivers into its native binder, not into the sentinel carrier.
            return Some(self.number_type());
        }
        Some(self.join_range_type(&joined))
    }

    /// Choose a sign-sensitive integer reduction total width (at least 64 bits, never narrower
    /// than `elem`).
    pub(super) fn sum_result_type(&mut self, elem: TypeId) -> TypeId {
        if self.body.posture.is_device_function() {
            return elem;
        }
        let Some(width) = self.range_int_width(elem).filter(|w| w.is_fixed_int()) else {
            return elem;
        };
        if width.is_wide_int() {
            return self.width_type(width);
        }
        self.width_type(if width.is_signed_int() {
            NumericWidth::I64
        } else {
            NumericWidth::U64
        })
    }

    /// Filter an outer type hint so a nonconstant operand keeps its own integer width.
    ///
    /// An optional slot contributes its member: the operator result is a bare
    /// value that the slot widens at its own store boundary. Devices and constants
    /// otherwise receive `expected` unchanged. Other host operands discard
    /// a monomorphic-hole or participating integer hint, preventing the operand from
    /// binding the result slot before negation/complement can widen the result. `None`
    /// means check the operand without that contextual hint, not an invalid operand.
    pub(super) fn unary_operand_expected(
        &self,
        operand: &HirExpression,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let expected = expected.map(|ty| match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Option(inner) => *inner,
            _ => ty,
        });
        // An open-data destination describes the result store, not the numeric
        // operand. Passing it down would type even `-7` as value before negation.
        if expected.is_some_and(|ty| {
            matches!(
                self.types
                    .get(self.numeric_expected_type(self.resolve_inferred_type(ty))),
                Type::Primitive(Primitive::Value)
            )
        }) {
            return None;
        }
        if self.body.posture.is_device_function() || is_const_int(operand) {
            return expected;
        }
        // A non-constant operand keeps its own type, so a plain integer slot
        // is not handed to it as an expected type: `∼u` (u: `u64`) into an
        // `int` slot is a checked narrowing of the range-typed result, not a
        // mismatch of the operand.
        expected.filter(|ty| {
            let resolved = self.resolve_inferred_type(*ty);
            !self.is_infer(resolved) && self.range_int_width(resolved).is_none()
        })
    }

    /// Filter the slot hint before independently checking value-conditional branches.
    ///
    /// Host monomorphic holes would bind too early, and bounded integer stores must
    /// narrow the joined value rather than pre-shape each branch. Those hints become
    /// `None`; union holes remain open for accumulation. Device contexts preserve the
    /// original hint. This helper does not compute the eventual branch join.
    pub(super) fn branch_expected(&self, expected: Option<TypeId>) -> Option<TypeId> {
        if self.body.posture.is_device_function() {
            return expected;
        }
        expected.filter(|ty| {
            let resolved = self.resolve_inferred_type(*ty);
            // An integer slot is not a hint for the branches: each is typed on
            // its own, the join is the range rule's, and the store into the
            // slot narrows the joined value.
            (!self.is_infer(resolved) || self.infer_union_var_of(resolved).is_some())
                && self.store_int_slot(resolved).is_none()
        })
    }

    /// Allow strict equality to compare one syntactic integer constant by value.
    ///
    /// Exactly one side must fold as a constant, and the other must be a plain integer
    /// (including `inf`) or a modular/saturating integer word. Then different provisional
    /// widths need not fail exact-type equality: a constant outside the peer's range can
    /// simply compare unequal. Both/no constants or other families return `false`.
    /// This exemption neither reduces the constant to the word's ring nor rewrites HIR.
    pub(super) fn equality_constant_exempt(
        &self,
        lhs: &HirExpression,
        lhs_ty: TypeId,
        rhs: &HirExpression,
        rhs_ty: TypeId,
    ) -> bool {
        let other = match (is_const_int(lhs), is_const_int(rhs)) {
            (true, false) => rhs_ty,
            (false, true) => lhs_ty,
            _ => return false,
        };
        self.plain_int_width(other).is_some()
            || self
                .numeric_shape(self.resolve_inferred_type(other))
                .is_some_and(|shape| {
                    shape.prim == Primitive::Int
                        && !shape.is_decimal()
                        && matches!(shape.family, IntFamily::Modular | IntFamily::Saturating)
                })
    }
}

#[cfg(test)]
#[path = "exact_range_retention_test.rs"]
mod exact_range_retention_test;
