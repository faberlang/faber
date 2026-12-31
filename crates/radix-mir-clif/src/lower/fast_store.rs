//! Fused checked-arithmetic fast path for trapping integer stores.
//!
//! Faber integer arithmetic is exact in `[-2^63, 2^64 - 1]`, so ordinary lowering
//! lowers inferred wide intermediates through software limbs and checks and narrows
//! again at the trapping store. When a contiguous chain of
//! single-use pure integer arithmetic temporaries in one basic block feeds directly
//! into a trapping integer store, every intermediate lies in `i64` whenever the
//! native signed `i64` operations do not overflow. Narrow destinations additionally
//! check their bounds before accepting the fast result.
//!
//! This module matches those chains and emits native `I64` overflow-checked
//! instructions (`sadd_overflow`, `ssub_overflow`, `smul_overflow`, arithmetic
//! right shift and mask for positive power-of-two `/` and `%`, and signed
//! division with floor correction for constant or dynamic divisors, and signed extrema)
//! on the hot path. Exact widenings are no-ops; checked conversions guard their
//! own target range, and bounded word conversions apply their wrapping or saturating
//! policy before later steps. Zero divisors, failed conversions and signed division
//! overflow replay the original MIR on the cold path.
//! Narrow trapping-integer remainder temporaries retain their declared range:
//! a speculative result outside that range also selects exact replay.
//! If any operation overflows `i64`, control branches to a cold block that replays
//! the exact original MIR statements so both recoverable intermediates (such as
//! `(i64::MAX + 1) - 1`) and exact arithmetic/store trap diagnostics remain
//! bit-for-bit identical.

use radix_mir_core::visit::{MirVisitor, walk_operand, walk_place, walk_stmt, walk_terminator};

use super::arith::positive_power_of_two_shift;
use super::{
    BlockArg, FunctionLower, InstBuilder, IntCC, Lowered, MirBinOp, MirCollectionOp, MirConstant,
    MirFunction, MirIntrinsic, MirOperand, MirPlace, MirPlaceBase, MirStatement, MirStatementKind,
    MirTempId, MirTerminatorKind, MirUnOp, MirValue, MirValueId, MirValueKind, NumericWidth, Rep,
    Slot, Type, Value, Variable, is_trapping_i64, rep_of, resolve, types,
};
use handroll::{FxHashMap, FxHashSet};
use radix_types::Primitive;

/// Upper bound on how many contiguous arithmetic statements may fuse into one
/// trapping integer store, keeping the lookahead per statement strictly O(1).
const MAX_CHAIN_LEN: usize = 16;

/// Whole-function temporary read/write counts used to prove that every
/// intermediate temporary in a fused store chain is dead outside that chain.
#[derive(Debug, Default)]
pub(crate) struct TempUses {
    reads: FxHashMap<MirTempId, u32>,
    writes: FxHashMap<MirTempId, u32>,
    value_reads: FxHashSet<MirValueId>,
}

impl TempUses {
    /// Scan `function` once using the exhaustive MIR visitor to count all
    /// temporary reads, temporary writes, and direct `MirOperand::Value` uses.
    pub(crate) fn collect(function: &MirFunction) -> Self {
        let mut uses = Self::default();
        for block in &function.blocks {
            for statement in &block.statements {
                uses.count_statement_writes(statement);
                walk_stmt(&mut uses, statement);
            }
            if let MirTerminatorKind::TryCall {
                destination,
                error_place,
                ..
            } = &block.terminator.kind
            {
                if let Some(place) = destination {
                    uses.record_write(place);
                }
                uses.record_write(error_place);
            }
            walk_terminator(&mut uses, &block.terminator);
        }
        uses
    }

    fn record_write(&mut self, place: &MirPlace) {
        if let MirPlaceBase::Temp(temp) = place.base {
            *self.writes.entry(temp).or_insert(0) += 1;
        }
    }

    fn count_statement_writes(&mut self, statement: &MirStatement) {
        let destination = match &statement.kind {
            MirStatementKind::Assign { place, .. }
            | MirStatementKind::Construct {
                destination: place, ..
            } => Some(place),
            MirStatementKind::Call { destination, .. }
            | MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref(),
        };
        if let Some(place) = destination {
            self.record_write(place);
        }
    }

    pub(crate) fn read_count(&self, temp: MirTempId) -> u32 {
        self.reads.get(&temp).copied().unwrap_or(0)
    }

    pub(crate) fn write_count(&self, temp: MirTempId) -> u32 {
        self.writes.get(&temp).copied().unwrap_or(0)
    }

    pub(crate) fn value_is_read(&self, id: MirValueId) -> bool {
        self.value_reads.contains(&id)
    }
}

impl MirVisitor for TempUses {
    fn visit_operand(&mut self, operand: &MirOperand) {
        match operand {
            MirOperand::Temp(temp) => {
                *self.reads.entry(*temp).or_insert(0) += 1;
            }
            MirOperand::Place(place) => {
                if let MirPlaceBase::Temp(temp) = place.base {
                    *self.reads.entry(temp).or_insert(0) += 1;
                }
            }
            MirOperand::Value(id) => {
                self.value_reads.insert(*id);
            }
            MirOperand::Constant(_) => {}
        }
        walk_operand(self, operand);
    }

    fn visit_place(&mut self, place: &MirPlace) {
        walk_place(self, place);
    }
}

/// Wide signed temporaries can use the fast path when all leaves fit i64.
/// On native overflow the original wide MIR is replayed unchanged.
fn is_signed_wide(ty: &Type) -> bool {
    matches!(ty, Type::SizedNumeric(Primitive::Int, NumericWidth::SignedBits(bits)) if *bits > 64)
}

fn source_integer_width(source: &Type) -> Option<NumericWidth> {
    match source {
        Type::ModularWord(width) | Type::SaturatingWord(width) => Some(*width),
        _ => super::trapping_int_width(source),
    }
}

/// A conversion is a no-op on the hot path only if its entire source interval fits
/// the target. A `u64` source may widen to a signed wide target: its upper half
/// selects the exact cold replay before the speculative result is committed.
fn exact_i64_widening(source: &Type, target: &Type) -> bool {
    if source == target {
        return false;
    }
    let Some(source_width) = source_integer_width(source) else {
        return false;
    };
    let Some((low, high)) = source_width.integer_range() else {
        return false;
    };
    if low < i128::from(i64::MIN)
        || (high > i128::from(i64::MAX)
            && !(is_signed_wide(target) && source_width == NumericWidth::U64))
    {
        return false;
    }
    if is_signed_wide(target) {
        return true;
    }
    super::trapping_int_width(target)
        .and_then(NumericWidth::integer_range)
        .is_some_and(|(target_low, target_high)| low >= target_low && high <= target_high)
}

/// A checked integer conversion can speculate on its signed carrier and replay the
/// original conversion on failure, preserving its own failure channel before later work.
fn checked_i64_conversion(source: &Type, target: &Type) -> Option<(i64, i64)> {
    let source_width = source_integer_width(source)?;
    if !is_signed_wide(source) && source_width.integer_range().is_none() {
        return None;
    }
    let target_width = super::trapping_int_width(target)?;
    if target_width.int_bit_width()? > 64 {
        return None;
    }
    let (low, high) = target_width.integer_range()?;
    Some((
        i64::try_from(low).ok()?,
        i64::try_from(high).unwrap_or(i64::MAX),
    ))
}

/// A word conversion's range must fit the signed carrier; full-width unsigned words
/// keep their ordinary lowering because their upper half is not a signed value.
fn word_i64_conversion(source: &Type, target: &Type) -> Option<(NumericWidth, bool)> {
    let source_width = source_integer_width(source)?;
    if !is_signed_wide(source) && source_width.integer_range().is_none() {
        return None;
    }
    let (width, saturating) = match target {
        Type::ModularWord(width) => (*width, false),
        Type::SaturatingWord(width) => (*width, true),
        _ => return None,
    };
    let (low, high) = width.integer_range()?;
    i64::try_from(low).ok()?;
    i64::try_from(high).ok()?;
    (width.int_bit_width()? <= 64).then_some((width, saturating))
}

/// One pure `i64` arithmetic step inside a matched store chain.
enum FastStep<'a> {
    Add {
        dest: MirTempId,
        lhs: &'a MirOperand,
        rhs: &'a MirOperand,
    },
    Sub {
        dest: MirTempId,
        lhs: &'a MirOperand,
        rhs: &'a MirOperand,
    },
    Mul {
        dest: MirTempId,
        lhs: &'a MirOperand,
        rhs: &'a MirOperand,
    },
    DivPow2 {
        dest: MirTempId,
        lhs: &'a MirOperand,
        shift: u32,
    },
    ModPow2 {
        dest: MirTempId,
        lhs: &'a MirOperand,
        shift: u32,
    },
    DivConst {
        dest: MirTempId,
        lhs: &'a MirOperand,
        divisor: i64,
        remainder: bool,
    },
    DivNegConst {
        dest: MirTempId,
        lhs: &'a MirOperand,
        divisor: i64,
        remainder: bool,
    },
    DivDynamic {
        dest: MirTempId,
        lhs: &'a MirOperand,
        rhs: &'a MirOperand,
        remainder: bool,
    },
    Widen {
        dest: MirTempId,
        operand: &'a MirOperand,
    },
    CheckedConvert {
        dest: MirTempId,
        operand: &'a MirOperand,
        low: i64,
        high: i64,
    },
    WordConvert {
        dest: MirTempId,
        operand: &'a MirOperand,
        width: NumericWidth,
        saturating: bool,
    },
    Extremum {
        dest: MirTempId,
        lhs: &'a MirOperand,
        rhs: &'a MirOperand,
        minimum: bool,
    },
    Neg {
        dest: MirTempId,
        operand: &'a MirOperand,
    },
}

impl<'a> FastStep<'a> {
    fn dest(&self) -> MirTempId {
        match self {
            Self::Add { dest, .. }
            | Self::Sub { dest, .. }
            | Self::Mul { dest, .. }
            | Self::DivPow2 { dest, .. }
            | Self::ModPow2 { dest, .. }
            | Self::DivConst { dest, .. }
            | Self::DivNegConst { dest, .. }
            | Self::DivDynamic { dest, .. }
            | Self::Extremum { dest, .. }
            | Self::Widen { dest, .. }
            | Self::CheckedConvert { dest, .. }
            | Self::WordConvert { dest, .. }
            | Self::Neg { dest, .. } => *dest,
        }
    }

    fn for_each_input(&self, mut f: impl FnMut(&'a MirOperand)) {
        match self {
            Self::Add { lhs, rhs, .. }
            | Self::Sub { lhs, rhs, .. }
            | Self::Mul { lhs, rhs, .. }
            | Self::DivDynamic { lhs, rhs, .. }
            | Self::Extremum { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            Self::DivPow2 { lhs, .. }
            | Self::ModPow2 { lhs, .. }
            | Self::DivConst { lhs, .. }
            | Self::DivNegConst { lhs, .. } => f(lhs),
            Self::Neg { operand, .. }
            | Self::Widen { operand, .. }
            | Self::CheckedConvert { operand, .. }
            | Self::WordConvert { operand, .. } => f(operand),
        }
    }
}

/// Matched contiguous slice `statements[start..=store_idx]` feeding one trapping store.
struct FastStoreChain<'a> {
    store_idx: usize,
    dest_var: Variable,
    root_temp: MirTempId,
    bounds: Option<(i64, i64)>,
    steps: Vec<MatchedStep<'a>>,
}

/// A narrow remainder is speculative until its original type's range is checked.
struct MatchedStep<'a> {
    step: FastStep<'a>,
    bounds: Option<(i64, i64)>,
}

/// Extract an unprojected temporary operand, if `operand` names one.
pub(super) fn operand_temp(operand: &MirOperand) -> Option<MirTempId> {
    match operand {
        MirOperand::Temp(temp) => Some(*temp),
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Temp(temp) => Some(temp),
            MirPlaceBase::Local(_) => None,
        },
        _ => None,
    }
}

fn positive_divisor(operand: &MirOperand) -> Option<i64> {
    match operand {
        MirOperand::Constant(MirConstant::Int(value)) if *value > 0 => Some(*value),
        _ => None,
    }
}

/// Classify a pure `i64` arithmetic value into its fast-path step.
fn classify_fast_value(dest: MirTempId, value: &MirValue) -> Option<FastStep<'_>> {
    match &value.kind {
        MirValueKind::Binary { op, lhs, rhs } => match op.without_word_route() {
            MirBinOp::Add => Some(FastStep::Add { dest, lhs, rhs }),
            MirBinOp::Sub => Some(FastStep::Sub { dest, lhs, rhs }),
            MirBinOp::Mul => Some(FastStep::Mul { dest, lhs, rhs }),
            MirBinOp::Div => positive_power_of_two_shift(rhs)
                .map(|shift| FastStep::DivPow2 { dest, lhs, shift })
                .or_else(|| {
                    positive_divisor(rhs).map(|divisor| FastStep::DivConst {
                        dest,
                        lhs,
                        divisor,
                        remainder: false,
                    })
                })
                .or_else(|| match rhs {
                    MirOperand::Constant(MirConstant::Int(divisor)) if *divisor < 0 => Some(FastStep::DivNegConst { dest, lhs, divisor: *divisor, remainder: false }),
                    _ => None,
                })
                .or_else(|| {
                    (!matches!(rhs, MirOperand::Constant(c) if !matches!(c, MirConstant::Int(n) if *n < 0))).then_some(FastStep::DivDynamic {
                        dest,
                        lhs,
                        rhs,
                        remainder: false,
                    })
                }),
            MirBinOp::Mod => positive_power_of_two_shift(rhs)
                .map(|shift| FastStep::ModPow2 { dest, lhs, shift })
                .or_else(|| {
                    positive_divisor(rhs).map(|divisor| FastStep::DivConst {
                        dest,
                        lhs,
                        divisor,
                        remainder: true,
                    })
                })
                .or_else(|| match rhs {
                    MirOperand::Constant(MirConstant::Int(divisor)) if *divisor < 0 => Some(FastStep::DivNegConst { dest, lhs, divisor: *divisor, remainder: true }),
                    _ => None,
                })
                .or_else(|| {
                    (!matches!(rhs, MirOperand::Constant(c) if !matches!(c, MirConstant::Int(n) if *n < 0))).then_some(FastStep::DivDynamic {
                        dest,
                        lhs,
                        rhs,
                        remainder: true,
                    })
                }),
            _ => None,
        },
        MirValueKind::Unary {
            op: MirUnOp::Neg,
            operand,
        } => Some(FastStep::Neg { dest, operand }),
        _ => None,
    }
}

impl FunctionLower<'_, '_> {
    /// Attempt to lower a contiguous carrier-origin arithmetic chain ending in a
    /// trapping integer store at `statements[start..=store_idx]` using native `I64`
    /// overflow-checked ops with an exact cold-block fallback.
    ///
    /// Returns `Ok(Some(store_idx + 1))` when fused, or `Ok(None)` without
    /// emitting any instructions when `start` does not begin a qualifying chain.
    pub(super) fn try_lower_fast_i64_store_chain(
        &mut self,
        statements: &[MirStatement],
        start: usize,
        temp_uses: &TempUses,
    ) -> Lowered<Option<usize>> {
        if self.device.shape_error.is_pending() {
            return Ok(None);
        }
        let Some(chain) = self.match_fast_i64_store_chain(statements, start, temp_uses) else {
            return Ok(None);
        };
        let next_index = chain.store_idx + 1;
        let mut values: FxHashMap<MirTempId, Value> = FxHashMap::default();
        let mut overflow: Option<Value> = None;

        for MatchedStep { step, bounds } in &chain.steps {
            // An unmodified u64 slot is its bit pattern, not a signed value. Speculate
            // only on its lower half; the upper half replays the original wide chain.
            let mut inputs = Vec::new();
            step.for_each_input(|operand| inputs.push(operand));
            for operand in inputs {
                if operand_temp(operand).is_some_and(|temp| values.contains_key(&temp)) {
                    continue;
                }
                if self.u64_sized_operand(operand) {
                    let value = self.fast_chain_operand(operand, &values)?;
                    let upper_half = self
                        .builder
                        .ins()
                        .icmp_imm_s(IntCC::SignedLessThan, value, 0);
                    overflow = Some(match overflow {
                        None => upper_half,
                        Some(previous) => self.builder.ins().bor(previous, upper_half),
                    });
                }
            }
            let (result, step_overflow) = match step {
                FastStep::Add { lhs, rhs, .. } => {
                    let a = self.fast_chain_operand(lhs, &values)?;
                    let b = self.fast_chain_operand(rhs, &values)?;
                    let (v, o) = self.builder.ins().sadd_overflow(a, b);
                    (v, Some(o))
                }
                FastStep::Sub { lhs, rhs, .. } => {
                    let a = self.fast_chain_operand(lhs, &values)?;
                    let b = self.fast_chain_operand(rhs, &values)?;
                    let (v, o) = self.builder.ins().ssub_overflow(a, b);
                    (v, Some(o))
                }
                FastStep::Mul { lhs, rhs, .. } => {
                    let a = self.fast_chain_operand(lhs, &values)?;
                    let b = self.fast_chain_operand(rhs, &values)?;
                    let (v, o) = self.builder.ins().smul_overflow(a, b);
                    (v, Some(o))
                }
                FastStep::DivPow2 { lhs, shift, .. } => {
                    let a = self.fast_chain_operand(lhs, &values)?;
                    (self.builder.ins().sshr_imm_u(a, i64::from(*shift)), None)
                }
                FastStep::ModPow2 { lhs, shift, .. } => {
                    let a = self.fast_chain_operand(lhs, &values)?;
                    let mask = self.builder.ins().iconst(types::I64, (1i64 << *shift) - 1);
                    (self.builder.ins().band(a, mask), None)
                }
                FastStep::DivConst {
                    lhs,
                    divisor,
                    remainder,
                    ..
                } => {
                    let a = self.fast_chain_operand(lhs, &values)?;
                    (
                        self.floor_div_positive_constant(a, *divisor, *remainder)?,
                        None,
                    )
                }
                FastStep::DivNegConst {
                    lhs,
                    divisor,
                    remainder,
                    ..
                } => {
                    let a = self.fast_chain_operand(lhs, &values)?;
                    if *divisor == -1 {
                        if *remainder {
                            (self.builder.ins().iconst(types::I64, 0), None)
                        } else {
                            let zero = self.builder.ins().iconst(types::I64, 0);
                            let (value, overflow) = self.builder.ins().ssub_overflow(zero, a);
                            (value, Some(overflow))
                        }
                    } else if divisor.unsigned_abs().is_power_of_two() {
                        // floor(a / -2^k) = -(a >> k) - ((a & mask) != 0).
                        // The remainder has the divisor's sign, including for MIN.
                        let magnitude = divisor.unsigned_abs();
                        let shift = magnitude.trailing_zeros();
                        let mask = self
                            .builder
                            .ins()
                            .iconst(types::I64, (magnitude - 1) as i64);
                        let low = self.builder.ins().band(a, mask);
                        let nonzero = self.builder.ins().icmp_imm_s(IntCC::NotEqual, low, 0);
                        let result = if *remainder {
                            let b = self.builder.ins().iconst(types::I64, *divisor);
                            let corrected = self.builder.ins().iadd(low, b);
                            self.builder.ins().select(nonzero, corrected, low)
                        } else {
                            let quotient = self.builder.ins().sshr_imm_u(a, i64::from(shift));
                            let zero = self.builder.ins().iconst(types::I64, 0);
                            let negated = self.builder.ins().isub(zero, quotient);
                            let adjust = self.builder.ins().uextend(types::I64, nonzero);
                            self.builder.ins().isub(negated, adjust)
                        };
                        (result, None)
                    } else {
                        let b = self.builder.ins().iconst(types::I64, *divisor);
                        let rest = self.builder.ins().srem(a, b);
                        let positive =
                            self.builder
                                .ins()
                                .icmp_imm_s(IntCC::SignedGreaterThan, rest, 0);
                        let result = if *remainder {
                            let corrected = self.builder.ins().iadd(rest, b);
                            self.builder.ins().select(positive, corrected, rest)
                        } else {
                            let quotient = self.builder.ins().sdiv(a, b);
                            let adjust = self.builder.ins().uextend(types::I64, positive);
                            self.builder.ins().isub(quotient, adjust)
                        };
                        (result, None)
                    }
                }
                FastStep::DivDynamic {
                    lhs,
                    rhs,
                    remainder,
                    ..
                } => {
                    let a = self.fast_chain_operand(lhs, &values)?;
                    let divisor = self.fast_chain_operand(rhs, &values)?;
                    // Speculation must never execute a trapping division, including
                    // when an earlier overflow produced a bogus divisor.
                    let zero = self.builder.ins().icmp_imm_s(IntCC::Equal, divisor, 0);
                    let minus_one = self.builder.ins().icmp_imm_s(IntCC::Equal, divisor, -1);
                    let min = self.builder.ins().icmp_imm_s(IntCC::Equal, a, i64::MIN);
                    let signed_overflow = self.builder.ins().band(minus_one, min);
                    let unsafe_division = self.builder.ins().bor(zero, signed_overflow);
                    let one = self.builder.ins().iconst(types::I64, 1);
                    let b = self.builder.ins().select(unsafe_division, one, divisor);
                    let rest = self.builder.ins().srem(a, b);
                    let nonzero = self.builder.ins().icmp_imm_s(IntCC::NotEqual, rest, 0);
                    let signs = self.builder.ins().bxor(rest, b);
                    let different = self
                        .builder
                        .ins()
                        .icmp_imm_s(IntCC::SignedLessThan, signs, 0);
                    let adjust = self.builder.ins().band(nonzero, different);
                    let result = if *remainder {
                        let corrected = self.builder.ins().iadd(rest, b);
                        self.builder.ins().select(adjust, corrected, rest)
                    } else {
                        let quotient = self.builder.ins().sdiv(a, b);
                        let adjust = self.builder.ins().uextend(types::I64, adjust);
                        self.builder.ins().isub(quotient, adjust)
                    };
                    // MIN % -1 is exactly zero; substituting 1 is safe for
                    // remainder, but MIN / -1 must replay the wide chain.
                    (
                        result,
                        Some(if *remainder { zero } else { unsafe_division }),
                    )
                }
                FastStep::Widen { operand, .. } => {
                    (self.fast_chain_operand(operand, &values)?, None)
                }
                FastStep::CheckedConvert {
                    operand, low, high, ..
                } => {
                    let value = self.fast_chain_operand(operand, &values)?;
                    (value, Some(self.fast_range_violation(value, *low, *high)))
                }
                FastStep::WordConvert {
                    operand,
                    width,
                    saturating,
                    ..
                } => {
                    let value = self.fast_chain_operand(operand, &values)?;
                    let (low, high) = width
                        .integer_range()
                        .ok_or_else(|| super::Decline::new("invalid fused word range"))?;
                    let result = if *saturating {
                        let low = self.builder.ins().iconst(types::I64, low as i64);
                        let high = self.builder.ins().iconst(types::I64, high as i64);
                        let raised = self.builder.ins().smax(value, low);
                        self.builder.ins().smin(raised, high)
                    } else {
                        let bits = width
                            .int_bit_width()
                            .ok_or_else(|| super::Decline::new("invalid fused word width"))?;
                        if bits == 64 {
                            value
                        } else if width.is_signed_int() {
                            let shift = i64::from(64 - bits);
                            let shifted = self.builder.ins().ishl_imm_u(value, shift);
                            self.builder.ins().sshr_imm_u(shifted, shift)
                        } else {
                            self.builder.ins().band_imm_s(value, high as i64)
                        }
                    };
                    (result, None)
                }
                FastStep::Extremum {
                    lhs, rhs, minimum, ..
                } => {
                    let a = self.fast_chain_operand(lhs, &values)?;
                    let b = self.fast_chain_operand(rhs, &values)?;
                    (
                        if *minimum {
                            self.builder.ins().smin(a, b)
                        } else {
                            self.builder.ins().smax(a, b)
                        },
                        None,
                    )
                }
                FastStep::Neg { operand, .. } => {
                    let a = self.fast_chain_operand(operand, &values)?;
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    let (v, o) = self.builder.ins().ssub_overflow(zero, a);
                    (v, Some(o))
                }
            };
            values.insert(step.dest(), result);
            if let Some(flag) = step_overflow {
                overflow = Some(match overflow {
                    None => flag,
                    Some(prev) => self.builder.ins().bor(prev, flag),
                });
            }
            if let Some((low, high)) = bounds {
                let out_of_range = self.fast_range_violation(result, *low, *high);
                overflow = Some(match overflow {
                    None => out_of_range,
                    Some(previous) => self.builder.ins().bor(previous, out_of_range),
                });
            }
        }

        let Some(&fast_result) = values.get(&chain.root_temp) else {
            return Err(super::Decline::new("missing fast store root"));
        };

        if let Some((low, high)) = chain.bounds {
            let out_of_range = self.fast_range_violation(fast_result, low, high);
            overflow = Some(match overflow {
                Some(previous) => self.builder.ins().bor(previous, out_of_range),
                None => out_of_range,
            });
        }

        let Some(overflow_flag) = overflow else {
            // Division/remainder by a positive constant cannot overflow `i64`.
            self.define_slot(chain.dest_var, fast_result);
            return Ok(Some(next_index));
        };

        let cold = self.builder.create_block();
        self.builder.set_cold_block(cold);
        let join = self.builder.create_block();
        self.builder.append_block_param(join, types::I64);
        self.builder.ins().brif(
            overflow_flag,
            cold,
            &[],
            join,
            &[BlockArg::Value(fast_result)],
        );

        self.builder.switch_to_block(cold);
        for statement in &statements[start..=chain.store_idx] {
            self.statement(statement)?;
        }
        let exact_result = self.builder.use_var(chain.dest_var);
        self.builder
            .ins()
            .jump(join, &[BlockArg::Value(exact_result)]);

        self.builder.switch_to_block(join);
        let landed = self.builder.block_params(join)[0];
        self.define_slot(chain.dest_var, landed);
        Ok(Some(next_index))
    }

    fn fast_range_violation(&mut self, value: Value, low: i64, high: i64) -> Value {
        let too_low = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::SignedLessThan, value, low);
        let too_high = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThan, value, high);
        self.builder.ins().bor(too_low, too_high)
    }

    /// Match a contiguous slice `statements[start..=store_idx]` without emitting
    /// any CLIF instructions.
    fn match_fast_i64_store_chain<'a>(
        &self,
        statements: &'a [MirStatement],
        start: usize,
        temp_uses: &TempUses,
    ) -> Option<FastStoreChain<'a>> {
        let mut steps = Vec::new();
        let mut chain_temps: FxHashSet<MirTempId> = FxHashSet::default();
        let mut local_reads: FxHashMap<MirTempId, u32> = FxHashMap::default();
        let limit = statements.len().min(start + MAX_CHAIN_LEN + 1);

        let mut store_match: Option<(usize, Variable, MirTempId, Option<(i64, i64)>)> = None;
        for (offset, statement) in statements[start..limit].iter().enumerate() {
            let stmt_idx = start + offset;
            if let Some((dest_var, root_temp, bounds)) =
                self.match_trapping_integer_store(statement).or_else(|| {
                    self.match_i64_copy_store(statement, temp_uses)
                        .map(|(var, temp)| (var, temp, None))
                })
            {
                if !steps.is_empty() && chain_temps.contains(&root_temp) {
                    *local_reads.entry(root_temp).or_insert(0) += 1;
                    store_match = Some((stmt_idx, dest_var, root_temp, bounds));
                }
                break;
            }
            if steps.len() >= MAX_CHAIN_LEN {
                return None;
            }
            let matched = self.match_fast_step(statement, temp_uses)?;
            let step = &matched.step;
            let dest = step.dest();
            if !chain_temps.insert(dest) {
                return None;
            }
            let mut inputs_ok = true;
            step.for_each_input(|operand| {
                if let Some(temp) = operand_temp(operand)
                    && chain_temps.contains(&temp)
                {
                    *local_reads.entry(temp).or_insert(0) += 1;
                    return;
                }
                if !self.leaf_is_signed_i64(operand) {
                    inputs_ok = false;
                }
            });
            if !inputs_ok {
                return None;
            }
            steps.push(matched);
        }

        let (store_idx, dest_var, root_temp, bounds) = store_match?;
        // Every intermediate temp in the slice must be read strictly inside the slice,
        // guaranteeing no dead side statements and no escaping wide temporaries.
        for temp in &chain_temps {
            let total = temp_uses.read_count(*temp);
            let inside = local_reads.get(temp).copied().unwrap_or(0);
            if total == 0 || total != inside {
                return None;
            }
        }
        Some(FastStoreChain {
            store_idx,
            dest_var,
            root_temp,
            bounds,
            steps,
        })
    }

    /// A same-type copy into a plain local needs no conversion. Only accept an
    /// already narrow root: copying a wide root must retain its checked narrowing.
    fn match_i64_copy_store(
        &self,
        statement: &MirStatement,
        temp_uses: &TempUses,
    ) -> Option<(Variable, MirTempId)> {
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            return None;
        };
        if !matches!(place.base, MirPlaceBase::Local(_))
            || !place.projections.is_empty()
            || temp_uses.value_is_read(value.id)
            || self.int_carriers.is_wide_slot(Self::base_slot(place))
        {
            return None;
        }
        let MirValueKind::Operand(argument) = &value.kind else {
            return None;
        };
        let types = self.state.input.types;
        let target = self.place_type(place).ok()?;
        let source = self.operand_type(argument).ok()?;
        if !is_trapping_i64(resolve(types, target.semantic_id()))
            || target != source
            || value.ty != source
        {
            return None;
        }
        let (variable, rep) = self.place_slot(place).ok()?;
        (rep == Rep::Int).then_some((variable, operand_temp(argument)?))
    }

    /// Match a trapping integer store of a single temporary. The hot path checks the
    /// destination bounds; an out-of-range value replays the exact store for its diagnostic.
    fn match_trapping_integer_store(
        &self,
        statement: &MirStatement,
    ) -> Option<(Variable, MirTempId, Option<(i64, i64)>)> {
        let MirStatementKind::RuntimeCall {
            destination: Some(destination),
            call,
        } = &statement.kind
        else {
            return None;
        };
        let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
            return None;
        };
        let [argument] = call.args.as_slice() else {
            return None;
        };
        if conversion.store.is_none()
            || conversion.recovery.is_some()
            || conversion.recovery_block.is_some()
            || !conversion.params.is_empty()
            || !conversion.struct_defaults.is_empty()
            || call.return_ty != conversion.target_ty
            || self.place_type(destination).ok()? != conversion.target_ty
            || !destination.projections.is_empty()
        {
            return None;
        }
        let types = self.state.input.types;
        let width = super::trapping_int_width(resolve(types, conversion.target_ty.semantic_id()))?;
        let (low, high) = width.integer_range()?;
        let low = i64::try_from(low).ok()?;
        // A hot-path result always fits i64; a positive value beyond it must have
        // overflowed earlier and therefore already selects exact replay.
        let high = i64::try_from(high).unwrap_or(i64::MAX);
        let bounds = (low != i64::MIN || high != i64::MAX).then_some((low, high));
        if rep_of(types, conversion.source_ty) != Ok(Rep::Int)
            && !is_signed_wide(resolve(types, conversion.source_ty.semantic_id()))
        {
            return None;
        }
        let base_slot = Self::base_slot(destination);
        if self.int_carriers.is_wide_slot(base_slot) {
            return None;
        }
        let (dest_var, slot_rep) = self.place_slot(destination).ok()?;
        if slot_rep != Rep::Int {
            return None;
        }
        let root_temp = operand_temp(argument)?;
        Some((dest_var, root_temp, bounds))
    }

    /// Match one signed integer arithmetic assignment to a single-definition temp.
    fn match_fast_step<'a>(
        &self,
        statement: &'a MirStatement,
        temp_uses: &TempUses,
    ) -> Option<MatchedStep<'a>> {
        let (place, ty, step) = match &statement.kind {
            MirStatementKind::Assign { place, value } => {
                if temp_uses.value_is_read(value.id) {
                    return None;
                }
                let MirPlaceBase::Temp(dest) = place.base else {
                    return None;
                };
                (place, value.ty, classify_fast_value(dest, value)?)
            }
            MirStatementKind::RuntimeCall {
                destination: Some(place),
                call,
            } => {
                let MirPlaceBase::Temp(dest) = place.base else {
                    return None;
                };
                let step = match &call.intrinsic {
                    MirIntrinsic::Collection(
                        op @ (MirCollectionOp::Minimum | MirCollectionOp::Maximum),
                    ) => {
                        let [lhs, rhs] = call.args.as_slice() else {
                            return None;
                        };
                        FastStep::Extremum {
                            dest,
                            lhs,
                            rhs,
                            minimum: *op == MirCollectionOp::Minimum,
                        }
                    }
                    MirIntrinsic::Convert(conversion)
                        if conversion.store.is_none()
                            && conversion.recovery.is_none()
                            && conversion.recovery_block.is_none()
                            && conversion.params.is_empty()
                            && conversion.struct_defaults.is_empty()
                            && conversion.target_ty == call.return_ty =>
                    {
                        let [operand] = call.args.as_slice() else {
                            return None;
                        };
                        let source =
                            resolve(self.state.input.types, conversion.source_ty.semantic_id());
                        let target =
                            resolve(self.state.input.types, conversion.target_ty.semantic_id());
                        if exact_i64_widening(source, target) {
                            FastStep::Widen { dest, operand }
                        } else if let Some((width, saturating)) =
                            word_i64_conversion(source, target)
                        {
                            FastStep::WordConvert {
                                dest,
                                operand,
                                width,
                                saturating,
                            }
                        } else {
                            let (low, high) = checked_i64_conversion(source, target)?;
                            FastStep::CheckedConvert {
                                dest,
                                operand,
                                low,
                                high,
                            }
                        }
                    }
                    _ => return None,
                };
                (place, call.return_ty, step)
            }
            _ => return None,
        };
        let MirPlaceBase::Temp(dest) = place.base else {
            return None;
        };
        if !place.projections.is_empty()
            || self.place_type(place).ok()? != ty
            || temp_uses.write_count(dest) != 1
            || temp_uses.read_count(dest) == 0
            || (self.int_carriers.wrapping_width(dest).is_some()
                && !matches!(step, FastStep::WordConvert { .. }))
        {
            return None;
        }
        let types = self.state.input.types;
        let result_type = resolve(types, ty.semantic_id());
        let narrow_remainder = matches!(
            step,
            FastStep::ModPow2 { .. }
                | FastStep::DivConst {
                    remainder: true,
                    ..
                }
                | FastStep::DivNegConst {
                    remainder: true,
                    ..
                }
                | FastStep::DivDynamic {
                    remainder: true,
                    ..
                }
        )
        .then(|| {
            let width = super::trapping_int_width(result_type)?;
            if width.int_bit_width()? >= 64 {
                return None;
            }
            let (low, high) = width.integer_range()?;
            Some((i64::try_from(low).ok()?, i64::try_from(high).ok()?))
        })
        .flatten();
        if !is_trapping_i64(result_type)
            && !is_signed_wide(result_type)
            && narrow_remainder.is_none()
            && !matches!(
                step,
                FastStep::Widen { .. }
                    | FastStep::CheckedConvert { .. }
                    | FastStep::WordConvert { .. }
            )
        {
            return None;
        }
        Some(MatchedStep {
            step,
            bounds: narrow_remainder,
        })
    }

    /// Prove statically that a leaf operand reads an `I64` carrier without traps or
    /// memory loads. The upper half of a trapping u64 is guarded during emission.
    fn leaf_is_signed_i64(&self, operand: &MirOperand) -> bool {
        match operand {
            MirOperand::Constant(MirConstant::Int(_)) => true,
            MirOperand::Temp(temp) => self.slot_is_signed_i64(Slot::Temp(*temp), operand),
            MirOperand::Place(place) if place.projections.is_empty() => {
                if let MirPlaceBase::Local(local) = place.base
                    && self.optional_reads.unwrap_target(local).is_some()
                {
                    return false;
                }
                self.slot_is_signed_i64(Self::base_slot(place), operand)
            }
            _ => false,
        }
    }

    fn slot_is_signed_i64(&self, slot: Slot, operand: &MirOperand) -> bool {
        if self.int_carriers.is_wide_slot(slot) {
            return false;
        }
        let Ok((_, Rep::Int)) = self.slot(slot) else {
            return false;
        };
        if self.u64_word_operand(operand)
            || self.u64_saturating_operand(operand)
            || (self.pattern_param_operand(operand) && !self.u64_sized_operand(operand))
        {
            return false;
        }
        let Ok(ty) = self.operand_type(operand) else {
            return false;
        };
        !matches!(
            resolve(self.state.input.types, ty.semantic_id()),
            Type::RangedInt {
                width: NumericWidth::U64,
                ..
            } | Type::WitnessRangedInt {
                width: NumericWidth::U64,
                ..
            }
        )
    }

    /// Materialize an `I64` CLIF value for an operand inside a matched fast chain.
    fn fast_chain_operand(
        &mut self,
        operand: &MirOperand,
        values: &FxHashMap<MirTempId, Value>,
    ) -> Lowered<Value> {
        if let Some(temp) = operand_temp(operand)
            && let Some(&value) = values.get(&temp)
        {
            return Ok(value);
        }
        match operand {
            MirOperand::Constant(MirConstant::Int(value)) => {
                Ok(self.builder.ins().iconst(types::I64, *value))
            }
            MirOperand::Temp(temp) => {
                let (variable, _) = self.slot(Slot::Temp(*temp))?;
                Ok(self.builder.use_var(variable))
            }
            MirOperand::Place(place) if place.projections.is_empty() => {
                let (variable, _) = self.place_slot(place)?;
                Ok(self.builder.use_var(variable))
            }
            _ => Err(super::Decline::new("unexpected fast store leaf operand")),
        }
    }
}

#[cfg(test)]
#[path = "fast_store_test.rs"]
mod fast_store_test;
