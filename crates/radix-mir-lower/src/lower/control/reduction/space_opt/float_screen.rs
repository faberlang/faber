//! Optional signed fixed-point screening with mathematically conservative enclosures
//! relative to proven Phase 5.2 floating-point evaluations.
//!
//! Fixed-point screening is strictly an internal optimization over an already-proven
//! [`FloatEnclosurePlan`]: it uses a checked power-of-two scale `S = 2^{scale_exp}`, exact
//! floor quantization (`q_k = floor(S * x_k)`), per-score contributing-term accounting
//! (`Q <= S * sum x_k < Q + m`), optional slice centering to fit narrower signed integer
//! carriers (`I32` or `I64`), and outward ULP composition with the source error bounds.
//! Any invalid scale, nonfinite/subnormal term, capacity overflow, or missing source error
//! bound fails closed so direct or Phase 5.2 execution remains completely unaffected.

use super::candidate::ExtremumDirection;
use super::float_contract::{FloatContractionPolicy, FloatTargetKind, FloatWideningMode};
use super::float_enclosure::{
    AdmittedFloatFamily, FloatEnclosurePlan, FloatEnclosureProofLimits, FloatInterval, FloatPruneDecision,
    MAX_DYADIC_SCALE_EXP, MAX_SCORE_SCALE_EXP, outward_from_scaled_i128,
};
use super::layout::{FactorBufferSlice, FactorLayoutConfig, FactorLayoutRequest, FactorTableLayout};
use super::prefix_bounds::{PrefixBoundDecline, PrefixBoundEvaluation, PrefixBoundTable, build_prefix_bound_table};
use super::range_proof::{
    ExactIntRange, ExecutionTargetContract, FactorIntermediateRanges, IntegerRangeProof, ProvenIntWidth,
};
use super::safety::SpaceSafetyReport;
use crate::lower::space::SpaceLoweringDescriptor;
use std::collections::BTreeMap;

/// Maximum supported power-of-two fixed-point screening exponent `S = 2^{scale_exp}`.
#[allow(dead_code)]
pub const MAX_SCREEN_SCALE_EXP: u16 = 30;

/// Maximum cumulative outward ULP widening admitted from Phase 5.2 source error bounds.
#[allow(dead_code)]
pub const MAX_SOURCE_ERROR_ULPS: u64 = 1024;

/// Exact integer ceiling (`2^53`) within which `binary64` integers are exact.
const MAX_EXACT_BINARY64_INT: i128 = 1_i128 << 53;

/// Checked power-of-two screening scale `S = 2^{scale_exp}`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedPointScale {
    scale_exp: u16,
}

#[allow(dead_code)]
impl FixedPointScale {
    /// Construct a checked power-of-two scale `S = 2^{scale_exp}`, rejecting invalid or
    /// excessive exponents before any conversion.
    ///
    /// # Errors
    /// Returns [`FloatScreenDecline::InvalidScale`] when `scale_exp > MAX_SCREEN_SCALE_EXP` or
    /// `1_i128 << scale_exp` overflows.
    pub fn new(scale_exp: u16) -> Result<Self, FloatScreenDecline> {
        if scale_exp > MAX_SCREEN_SCALE_EXP {
            return Err(FloatScreenDecline::InvalidScale { scale_exp });
        }
        let Some(factor) = 1_i128.checked_shl(u32::from(scale_exp)) else {
            return Err(FloatScreenDecline::InvalidScale { scale_exp });
        };
        if factor <= 0 {
            return Err(FloatScreenDecline::InvalidScale { scale_exp });
        }
        Ok(Self { scale_exp })
    }

    /// Power-of-two exponent `scale_exp` where `S = 2^{scale_exp}`.
    #[must_use]
    pub const fn scale_exp(self) -> u16 {
        self.scale_exp
    }

    /// Exact integer scale factor `S = 2^{scale_exp}`.
    #[must_use]
    pub const fn factor_i128(self) -> i128 {
        1_i128 << self.scale_exp
    }
}

/// Optional smaller signed integer carrier width permitted for fixed-point screening.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScreenCarrierWidth {
    I32,
    I64,
}

#[allow(dead_code)]
impl ScreenCarrierWidth {
    /// Convert to [`ProvenIntWidth`].
    #[must_use]
    pub const fn as_proven_width(self) -> ProvenIntWidth {
        match self {
            Self::I32 => ProvenIntWidth::I32,
            Self::I64 => ProvenIntWidth::I64,
        }
    }
}

impl From<ScreenCarrierWidth> for ProvenIntWidth {
    fn from(value: ScreenCarrierWidth) -> Self {
        value.as_proven_width()
    }
}

/// Table rearrangement strategy prior to floor quantization.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScreeningCenteringMode {
    /// Quantize constant, unary slices, and pair slices directly.
    Uncentered,
    /// Shift each unary and pair slice by its exact midpoint offset and fold those offsets
    /// into the constant baseline.
    Centered,
}

/// Configuration for building an optional [`FixedPointScreenPlan`].
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedPointScreenConfig {
    pub scale: FixedPointScale,
    pub carrier_width: ScreenCarrierWidth,
    pub centering: ScreeningCenteringMode,
    pub omit_zero_constant: bool,
}

/// Audit summary recording uncentered vs centered table rearrangement offsets.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScreeningCenteringSummary {
    pub mode: ScreeningCenteringMode,
    pub constant_omitted: bool,
    pub uncentered_constant_scaled: i128,
    pub centered_baseline_scaled: i128,
    pub unary_offsets_scaled: BTreeMap<usize, i128>,
    pub pair_offsets_scaled: BTreeMap<(usize, usize), i128>,
}

/// Structured fail-closed decline when optional fixed-point screening cannot be proven safe.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FloatScreenDecline {
    InvalidScale { scale_exp: u16 },
    NonFiniteOrSubnormalTerm,
    CapacityOverflow,
    MissingSourceErrorBound,
    PolicyMismatch,
    PrefixBoundDeclined(PrefixBoundDecline),
    LayoutMismatch,
    UnsupportedCarrierWidth(ProvenIntWidth),
}

/// Explicit runtime reason a screened query fell back to unknown rather than asserting a bound.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScreenUnknownReason {
    RankMismatch { expected: usize, actual: usize },
    PositionOutOfBounds { axis: usize, position: u64, extent: u64 },
    CellAccessFailed,
    CarrierArithmeticOverflow,
    PrefixEvaluationFailed(PrefixBoundDecline),
    ConversionNonFiniteOrSubnormal,
    DirectionMismatch,
}

/// Conservative screening interval for one complete coordinate point.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub enum ScreenedEvaluation {
    Bounded {
        screened_sum_q: i128,
        interval: FloatInterval,
    },
    Unknown(ScreenUnknownReason),
}

/// Conservative directional screening bound for one prefix `0..split_depth`.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub enum ScreenedPrefixEvaluation {
    LowerBound {
        prefix_bound_q: i128,
        lo: f64,
    },
    UpperBound {
        prefix_bound_q: i128,
        shifted_bound_q: i128,
        hi: f64,
    },
    EmptySuffix,
    Unknown(ScreenUnknownReason),
}

#[allow(dead_code)]
impl ScreenedPrefixEvaluation {
    /// Return the conservative lower endpoint when this evaluation is a `Min` lower bound.
    #[must_use]
    pub const fn lo(&self) -> Option<f64> {
        match self {
            Self::LowerBound { lo, .. } => Some(*lo),
            Self::UpperBound { .. } | Self::EmptySuffix | Self::Unknown(_) => None,
        }
    }

    /// Return the conservative upper endpoint when this evaluation is a `Max` upper bound.
    #[must_use]
    pub const fn hi(&self) -> Option<f64> {
        match self {
            Self::UpperBound { hi, .. } => Some(*hi),
            Self::LowerBound { .. } | Self::EmptySuffix | Self::Unknown(_) => None,
        }
    }
}

const fn is_normal_or_zero(value: f64) -> bool {
    value.is_finite() && (value == 0.0 || !value.is_subnormal())
}

fn shift_i128_left_checked(value: i128, shift: u32) -> Result<i128, FloatScreenDecline> {
    if value == 0 || shift == 0 {
        return Ok(value);
    }
    let abs = value.unsigned_abs();
    let bit_len = 128 - abs.leading_zeros();
    if bit_len.saturating_add(shift) > 127 {
        if value < 0 && abs.is_power_of_two() && (bit_len - 1).saturating_add(shift) == 127 {
            return Ok(i128::MIN);
        }
        return Err(FloatScreenDecline::CapacityOverflow);
    }
    let mag = i128::try_from(abs << shift).map_err(|_| FloatScreenDecline::CapacityOverflow)?;
    Ok(if value < 0 { -mag } else { mag })
}

/// Compute exact mathematical `floor(S * v)` for `v = v_scaled * 2^{-score_scale_exp}` and
/// checked scale `S = 2^{scale.scale_exp()}`.
///
/// Uses exact Euclidean floor division (never truncation toward zero) so
/// `q <= S * v < q + 1` holds for positive, negative, and grid-edge inputs alike.
///
/// # Errors
/// Returns [`FloatScreenDecline::InvalidScale`] for an invalid scale or
/// [`FloatScreenDecline::CapacityOverflow`] when upscaling overflows `i128`.
#[allow(dead_code)]
pub fn quantize_floor_exact_scaled(
    v_scaled: i128,
    score_scale_exp: u16,
    scale: FixedPointScale,
) -> Result<i128, FloatScreenDecline> {
    let checked_scale = FixedPointScale::new(scale.scale_exp())?;
    let screen_scale_exp = checked_scale.scale_exp();
    if screen_scale_exp >= score_scale_exp {
        return shift_i128_left_checked(v_scaled, u32::from(screen_scale_exp - score_scale_exp));
    }
    let shift = u32::from(score_scale_exp - screen_scale_exp);
    if shift >= 127 {
        return Ok(if v_scaled >= 0 { 0 } else { -1 });
    }
    Ok(v_scaled.div_euclid(1_i128 << shift))
}

/// Compute exact mathematical `floor(S * value)` from IEEE-754 `binary64` bits without lossy
/// float multiplication or truncation toward zero.
///
/// # Errors
/// Returns [`FloatScreenDecline::InvalidScale`] for an invalid scale,
/// [`FloatScreenDecline::NonFiniteOrSubnormalTerm`] for `NaN`, `±inf`, or subnormals prior to any
/// cast, or [`FloatScreenDecline::CapacityOverflow`] when `floor(S * value)` exceeds `i128`.
#[allow(dead_code)]
pub fn quantize_floor_f64(value: f64, scale: FixedPointScale) -> Result<i128, FloatScreenDecline> {
    let checked_scale = FixedPointScale::new(scale.scale_exp())?;
    if !is_normal_or_zero(value) {
        return Err(FloatScreenDecline::NonFiniteOrSubnormalTerm);
    }
    if value == 0.0 {
        return Ok(0);
    }

    let bits = value.to_bits();
    let negative = (bits >> 63) != 0;
    let biased_exp = (bits >> 52) & 0x7ff;
    let unbiased_exp = i32::try_from(biased_exp).map_err(|_| FloatScreenDecline::NonFiniteOrSubnormalTerm)? - 1023;
    let mant = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1));
    let tz = mant.trailing_zeros();
    let odd_mant = mant >> tz;
    let tz_i32 = i32::try_from(tz).map_err(|_| FloatScreenDecline::CapacityOverflow)?;
    let exp2 = (unbiased_exp - 52)
        .checked_add(tz_i32)
        .and_then(|v| v.checked_add(i32::from(checked_scale.scale_exp())))
        .ok_or(FloatScreenDecline::CapacityOverflow)?;

    if exp2 >= 0 {
        let shift = u32::try_from(exp2).map_err(|_| FloatScreenDecline::CapacityOverflow)?;
        let odd_bits = 64 - odd_mant.leading_zeros();
        if odd_bits.saturating_add(shift) > 127 {
            if negative && odd_mant == 1 && shift == 127 {
                return Ok(i128::MIN);
            }
            return Err(FloatScreenDecline::CapacityOverflow);
        }
        let mag = i128::from(odd_mant) << shift;
        return Ok(if negative { -mag } else { mag });
    }

    let rshift = u32::try_from(-exp2).map_err(|_| FloatScreenDecline::CapacityOverflow)?;
    if rshift >= 53 {
        return Ok(if negative { -1 } else { 0 });
    }
    let quo = i128::from(odd_mant >> rshift);
    let rem_nonzero = (odd_mant & ((1_u64 << rshift) - 1)) != 0;
    if negative && rem_nonzero {
        quo.checked_add(1)
            .and_then(i128::checked_neg)
            .ok_or(FloatScreenDecline::CapacityOverflow)
    } else {
        Ok(if negative { -quo } else { quo })
    }
}

/// Compute the per-score contributing term count `m` for `layout`:
/// `m = (!constant_omitted as u64) + layout.unary.len() + layout.pairs.len()`.
///
/// Distinct from `layout.logical_cell_count`, which counts total table entries across all extents.
///
/// # Errors
/// Returns [`FloatScreenDecline::CapacityOverflow`] if `u64` addition overflows.
#[allow(dead_code)]
pub fn contributing_terms_per_score(
    layout: &FactorTableLayout,
    constant_omitted: bool,
) -> Result<u64, FloatScreenDecline> {
    let const_term = u64::from(!constant_omitted);
    let unary_terms = u64::try_from(layout.unary.len()).map_err(|_| FloatScreenDecline::CapacityOverflow)?;
    let pair_terms = u64::try_from(layout.pairs.len()).map_err(|_| FloatScreenDecline::CapacityOverflow)?;
    const_term
        .checked_add(unary_terms)
        .and_then(|s| s.checked_add(pair_terms))
        .ok_or(FloatScreenDecline::CapacityOverflow)
}

fn step_outward_ulps(value: f64, ulps: u64, downward: bool) -> Option<f64> {
    if !is_normal_or_zero(value) || ulps > MAX_SOURCE_ERROR_ULPS {
        return None;
    }
    let mut cur = value;
    for _ in 0..ulps {
        cur = if downward { cur.next_down() } else { cur.next_up() };
        if !is_normal_or_zero(cur) {
            return None;
        }
    }
    Some(cur)
}

/// Expand `iv` outward by `ulps` steps of `next_down` on `lo` and `next_up` on `hi`, returning
/// `None` if `iv` or any stepped endpoint is nonfinite or subnormal or `ulps > MAX_SOURCE_ERROR_ULPS`.
#[allow(dead_code)]
#[must_use]
pub fn expand_interval_outward_ulps(iv: FloatInterval, ulps: u64) -> Option<FloatInterval> {
    if !is_normal_or_zero(iv.lo) || !is_normal_or_zero(iv.hi) || iv.lo > iv.hi {
        return None;
    }
    let lo = step_outward_ulps(iv.lo, ulps, true)?;
    let hi = step_outward_ulps(iv.hi, ulps, false)?;
    FloatInterval::new(lo, hi)
}

struct ValidatedSourceBounds {
    limits: FloatEnclosureProofLimits,
    point_error_ulps: u64,
    prefix_error_ulps: u64,
}

fn validate_source_limits(source_plan: &FloatEnclosurePlan) -> Result<ValidatedSourceBounds, FloatScreenDecline> {
    let l = &source_plan.limits;
    if !matches!(l.policy.target, FloatTargetKind::HostClif)
        || l.policy.is_device_callable
        || l.policy.default_contraction != FloatContractionPolicy::ExplicitFmaOnly
        || matches!(l.policy.widening, FloatWideningMode::PolicyFloatUnwidened(_))
        || l.policy.comparison.direction != source_plan.direction()
    {
        return Err(FloatScreenDecline::PolicyMismatch);
    }
    let family_ok = match l.family {
        AdmittedFloatFamily::ExactIntegralBinary64 => l.input_scale_exp == 0 && l.score_scale_exp == 0,
        AdmittedFloatFamily::ExactScaledDyadicBinary64 { input_scale_exp, score_scale_exp } => {
            input_scale_exp == l.input_scale_exp && score_scale_exp == l.score_scale_exp
        }
    };
    if !family_ok
        || l.input_scale_exp > MAX_DYADIC_SCALE_EXP
        || l.score_scale_exp > MAX_SCORE_SCALE_EXP
        || !(0..=MAX_EXACT_BINARY64_INT).contains(&l.max_direct_intermediate_abs)
        || l.max_factored_intermediate_abs < 0
        || (l.max_factored_intermediate_abs > MAX_EXACT_BINARY64_INT && l.conversion_error_units == 0)
    {
        return Err(FloatScreenDecline::MissingSourceErrorBound);
    }

    let point_error_ulps = l
        .table_construction_error_units
        .checked_add(l.summation_error_units)
        .ok_or(FloatScreenDecline::MissingSourceErrorBound)?;
    let prefix_error_ulps = point_error_ulps
        .checked_add(l.bound_evaluation_error_units)
        .ok_or(FloatScreenDecline::MissingSourceErrorBound)?;
    // Validate cumulative budget including conversion_error_units against overflow/ceiling,
    // while not double-counting conversion_error_units because outward_from_scaled_i128
    // already converts i128 -> f64 outward.
    let total_with_conv = prefix_error_ulps
        .checked_add(l.conversion_error_units)
        .ok_or(FloatScreenDecline::MissingSourceErrorBound)?;
    if total_with_conv > MAX_SOURCE_ERROR_ULPS {
        return Err(FloatScreenDecline::MissingSourceErrorBound);
    }
    Ok(ValidatedSourceBounds { limits: l.clone(), point_error_ulps, prefix_error_ulps })
}

fn slice_ok(s: &FactorBufferSlice, exp_len: u64, total: u64) -> bool {
    s.len_cells == exp_len
        && s.offset_cells
            .checked_add(s.len_cells)
            .is_some_and(|e| e <= total)
}

fn validate_layout_and_cells(
    layout: &FactorTableLayout,
    cells: &[i128],
    descriptor: &SpaceLoweringDescriptor,
) -> Result<(), FloatScreenDecline> {
    let extents = descriptor.extents();
    let total = layout.logical_cell_count;
    let actual_cells = u64::try_from(cells.len()).map_err(|_| FloatScreenDecline::LayoutMismatch)?;
    if actual_cells != total || layout.extents != extents || !slice_ok(&layout.constant, 1, total) {
        return Err(FloatScreenDecline::LayoutMismatch);
    }
    for (&axis, s) in &layout.unary {
        let Some(&exp_ext) = extents.get(axis) else {
            return Err(FloatScreenDecline::LayoutMismatch);
        };
        if s.axis_index != axis || s.extent != exp_ext || !slice_ok(&s.slice, exp_ext, total) {
            return Err(FloatScreenDecline::LayoutMismatch);
        }
    }
    for (&(l, r), s) in &layout.pairs {
        let exp_cells = extents
            .get(l)
            .and_then(|&le| extents.get(r).and_then(|&re| le.checked_mul(re)))
            .ok_or(FloatScreenDecline::LayoutMismatch)?;
        if l >= r
            || s.left_axis != l
            || s.right_axis != r
            || s.left_extent != extents[l]
            || s.right_extent != extents[r]
            || !slice_ok(&s.slice, exp_cells, total)
        {
            return Err(FloatScreenDecline::LayoutMismatch);
        }
    }
    Ok(())
}

fn read_cell(cells: &[i128], idx_u64: u64) -> Result<i128, FloatScreenDecline> {
    let idx = usize::try_from(idx_u64).map_err(|_| FloatScreenDecline::LayoutMismatch)?;
    cells
        .get(idx)
        .copied()
        .ok_or(FloatScreenDecline::LayoutMismatch)
}

fn extract_scaled_slices(
    layout: &FactorTableLayout,
    cells: &[i128],
) -> Result<(i128, BTreeMap<usize, Vec<i128>>, BTreeMap<(usize, usize), Vec<i128>>), FloatScreenDecline> {
    let constant = read_cell(cells, layout.constant.offset_cells)?;
    let mut unary = BTreeMap::new();
    for (&axis, slice) in &layout.unary {
        let mut vals =
            Vec::with_capacity(usize::try_from(slice.extent).map_err(|_| FloatScreenDecline::LayoutMismatch)?);
        for pos in 0..slice.extent {
            let idx = layout
                .unary_cell_index(axis, pos)
                .map_err(|_| FloatScreenDecline::LayoutMismatch)?;
            vals.push(read_cell(cells, idx)?);
        }
        unary.insert(axis, vals);
    }
    let mut pairs = BTreeMap::new();
    for (&(left, right), slice) in &layout.pairs {
        let cap = usize::try_from(slice.slice.len_cells).map_err(|_| FloatScreenDecline::LayoutMismatch)?;
        let mut vals = Vec::with_capacity(cap);
        for pl in 0..slice.left_extent {
            for pr in 0..slice.right_extent {
                let idx = layout
                    .pair_cell_index(left, pl, right, pr)
                    .map_err(|_| FloatScreenDecline::LayoutMismatch)?;
                vals.push(read_cell(cells, idx)?);
            }
        }
        pairs.insert((left, right), vals);
    }
    Ok((constant, unary, pairs))
}

fn slice_range_opt(vals: &[i128]) -> Option<ExactIntRange> {
    let mut range: Option<ExactIntRange> = None;
    for &v in vals {
        let sr = ExactIntRange::singleton(v);
        range = Some(match range {
            None => sr,
            Some(r) => ExactIntRange::hull(r, sr),
        });
    }
    range
}

fn exact_slice_midpoint(vals: &[i128]) -> i128 {
    slice_range_opt(vals).map_or(0, |r| (r.lo >> 1) + (r.hi >> 1) + (r.lo & r.hi & 1))
}

fn center_slice_map<K: Ord + Copy>(
    mode: ScreeningCenteringMode,
    src: &BTreeMap<K, Vec<i128>>,
    baseline: &mut i128,
    offsets: &mut BTreeMap<K, i128>,
) -> Result<BTreeMap<K, Vec<i128>>, FloatScreenDecline> {
    let mut out = BTreeMap::new();
    for (&key, vals) in src {
        match mode {
            ScreeningCenteringMode::Uncentered => {
                out.insert(key, vals.clone());
            }
            ScreeningCenteringMode::Centered => {
                let offset = exact_slice_midpoint(vals);
                offsets.insert(key, offset);
                *baseline = baseline
                    .checked_add(offset)
                    .ok_or(FloatScreenDecline::CapacityOverflow)?;
                let shifted = vals
                    .iter()
                    .map(|&v| {
                        v.checked_sub(offset)
                            .ok_or(FloatScreenDecline::CapacityOverflow)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                out.insert(key, shifted);
            }
        }
    }
    Ok(out)
}

fn quantize_slice_map<K: Ord + Copy>(
    src: &BTreeMap<K, Vec<i128>>,
    score_scale_exp: u16,
    scale: FixedPointScale,
    carrier_width: ProvenIntWidth,
) -> Result<(BTreeMap<K, Vec<i128>>, BTreeMap<K, ExactIntRange>), FloatScreenDecline> {
    let (mut q_map, mut r_map) = (BTreeMap::new(), BTreeMap::new());
    for (&key, vals) in src {
        let q_vals = vals
            .iter()
            .map(|&v| {
                let q = quantize_floor_exact_scaled(v, score_scale_exp, scale)?;
                check_fits_width(carrier_width, ExactIntRange::singleton(q))?;
                Ok(q)
            })
            .collect::<Result<Vec<_>, _>>()?;
        r_map.insert(key, slice_range_opt(&q_vals).unwrap_or_else(|| ExactIntRange::singleton(0)));
        q_map.insert(key, q_vals);
    }
    Ok((q_map, r_map))
}

fn check_fits_width(width: ProvenIntWidth, range: ExactIntRange) -> Result<(), FloatScreenDecline> {
    if width.fits(range) {
        Ok(())
    } else {
        Err(FloatScreenDecline::CapacityOverflow)
    }
}

fn map_prefix_decline(decline: PrefixBoundDecline) -> FloatScreenDecline {
    match decline {
        PrefixBoundDecline::AccumulatorRangeExceeded { .. } | PrefixBoundDecline::AccumulatorOverflow => {
            FloatScreenDecline::CapacityOverflow
        }
        other => FloatScreenDecline::PrefixBoundDeclined(other),
    }
}

fn set_cell(cells: &mut [i128], idx_u64: u64, val: i128) -> Result<(), FloatScreenDecline> {
    let idx = usize::try_from(idx_u64).map_err(|_| FloatScreenDecline::CapacityOverflow)?;
    *cells
        .get_mut(idx)
        .ok_or(FloatScreenDecline::LayoutMismatch)? = val;
    Ok(())
}

fn materialize_screened_cells(
    layout: &FactorTableLayout,
    q_const: i128,
    q_unary: &BTreeMap<usize, Vec<i128>>,
    q_pairs: &BTreeMap<(usize, usize), Vec<i128>>,
) -> Result<Vec<i128>, FloatScreenDecline> {
    let total_cells = usize::try_from(layout.logical_cell_count).map_err(|_| FloatScreenDecline::CapacityOverflow)?;
    let mut cells = vec![0_i128; total_cells];
    set_cell(&mut cells, layout.constant.offset_cells, q_const)?;

    for (&axis, q_vals) in q_unary {
        for (pos, &val) in q_vals.iter().enumerate() {
            let pos_u64 = u64::try_from(pos).map_err(|_| FloatScreenDecline::LayoutMismatch)?;
            let idx = layout
                .unary_cell_index(axis, pos_u64)
                .map_err(|_| FloatScreenDecline::LayoutMismatch)?;
            set_cell(&mut cells, idx, val)?;
        }
    }
    for (&(left, right), q_vals) in q_pairs {
        let (left_extent, right_extent) = (layout.extents[left], layout.extents[right]);
        for pl in 0..left_extent {
            for pr in 0..right_extent {
                let local_u64 = pl
                    .checked_mul(right_extent)
                    .and_then(|row| row.checked_add(pr))
                    .ok_or(FloatScreenDecline::CapacityOverflow)?;
                let local = usize::try_from(local_u64).map_err(|_| FloatScreenDecline::LayoutMismatch)?;
                let val = q_vals
                    .get(local)
                    .copied()
                    .ok_or(FloatScreenDecline::LayoutMismatch)?;
                let idx = layout
                    .pair_cell_index(left, pl, right, pr)
                    .map_err(|_| FloatScreenDecline::LayoutMismatch)?;
                set_cell(&mut cells, idx, val)?;
            }
        }
    }
    Ok(cells)
}

/// Optional fixed-point screening plan bound conservatively to a proven Phase 5.2
/// [`FloatEnclosurePlan`].
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub struct FixedPointScreenPlan {
    pub scale: FixedPointScale,
    pub carrier_width: ProvenIntWidth,
    pub centering: ScreeningCenteringSummary,
    pub contributing_terms_per_score: u64,
    pub source_limits: FloatEnclosureProofLimits,
    pub screened_cells: Vec<i128>,
    pub prefix_table: PrefixBoundTable,
    pub point_source_error_ulps: u64,
    pub extra_source_error_ulps: u64,
    layout: FactorTableLayout,
}

#[allow(dead_code)]
impl FixedPointScreenPlan {
    /// Build a proven fixed-point screening plan directly from `source_plan`'s proven layout
    /// and scaled factor cells, failing closed on any invalid scale, capacity overflow, layout
    /// mismatch against `descriptor`, or missing source error bound.
    ///
    /// # Errors
    /// Returns [`FloatScreenDecline`] when any safety, policy, layout, quantization,
    /// rearrangement, or signed-carrier capacity check fails.
    pub fn from_enclosure(
        source_plan: &FloatEnclosurePlan,
        descriptor: &SpaceLoweringDescriptor,
        safety: &SpaceSafetyReport,
        config: FixedPointScreenConfig,
    ) -> Result<Self, FloatScreenDecline> {
        let scale = FixedPointScale::new(config.scale.scale_exp())?;
        let carrier_width = config.carrier_width.as_proven_width();
        if !matches!(carrier_width, ProvenIntWidth::I32 | ProvenIntWidth::I64) {
            return Err(FloatScreenDecline::UnsupportedCarrierWidth(carrier_width));
        }

        let validated = validate_source_limits(source_plan)?;
        let source_layout = source_plan.layout();
        let source_cells = source_plan.cells();
        validate_layout_and_cells(source_layout, source_cells, descriptor)?;

        let (uncentered_constant_scaled, unary_scaled, pair_scaled) =
            extract_scaled_slices(source_layout, source_cells)?;
        let mut baseline_scaled = uncentered_constant_scaled;
        let (mut unary_offsets_scaled, mut pair_offsets_scaled) = (BTreeMap::new(), BTreeMap::new());
        let shifted_unary =
            center_slice_map(config.centering, &unary_scaled, &mut baseline_scaled, &mut unary_offsets_scaled)?;
        let shifted_pairs =
            center_slice_map(config.centering, &pair_scaled, &mut baseline_scaled, &mut pair_offsets_scaled)?;

        let score_scale_exp = validated.limits.score_scale_exp;
        let constant_omitted = config.omit_zero_constant && baseline_scaled == 0;
        let q_const = if constant_omitted {
            0
        } else {
            quantize_floor_exact_scaled(baseline_scaled, score_scale_exp, scale)?
        };
        check_fits_width(carrier_width, ExactIntRange::singleton(q_const))?;

        let (q_unary, unary_ranges) = quantize_slice_map(&shifted_unary, score_scale_exp, scale, carrier_width)?;
        let (q_pairs, pair_ranges) = quantize_slice_map(&shifted_pairs, score_scale_exp, scale, carrier_width)?;
        let contributing_terms = contributing_terms_per_score(source_layout, constant_omitted)?;
        let m_i128 = i128::from(contributing_terms);

        let constant_range = ExactIntRange::singleton(q_const);
        let mut acc_range = constant_range;
        let mut running_total_peak = acc_range;
        let mut table_hull = constant_range;
        for &r in unary_ranges.values().chain(pair_ranges.values()) {
            table_hull = ExactIntRange::hull(table_hull, r);
        }
        let mut overall_hull = table_hull;

        for r in source_layout
            .unary
            .keys()
            .filter_map(|k| unary_ranges.get(k).copied())
            .chain(
                source_layout
                    .pairs
                    .keys()
                    .filter_map(|k| pair_ranges.get(k).copied()),
            )
        {
            acc_range = acc_range
                .checked_add(r)
                .ok_or(FloatScreenDecline::CapacityOverflow)?;
            check_fits_width(carrier_width, acc_range)?;
            running_total_peak = ExactIntRange::hull(running_total_peak, acc_range);
            overall_hull = ExactIntRange::hull(overall_hull, acc_range);
        }
        check_fits_width(
            carrier_width,
            acc_range
                .checked_add(ExactIntRange::singleton(m_i128))
                .ok_or(FloatScreenDecline::CapacityOverflow)?,
        )?;

        let prefix_layout = FactorTableLayout::plan(&FactorLayoutRequest {
            extents: descriptor.extents().to_vec(),
            present_unary_axes: source_layout.unary.keys().copied().collect(),
            present_pairs: source_layout.pairs.keys().copied().collect(),
            config: FactorLayoutConfig::host_i64(u64::MAX),
        })
        .map_err(|_| FloatScreenDecline::LayoutMismatch)?;
        let screened_cells = materialize_screened_cells(&prefix_layout, q_const, &q_unary, &q_pairs)?;

        // PrefixBoundPlan authorizes HostExact at I64/I128; build with HostExact I64 and
        // explicitly verify every prefix-bound intermediate + total_bound (+ m for Max) fits
        // `carrier_width` (including I32).
        let acc_hull = ExactIntRange::hull(overall_hull, running_total_peak);
        if !ProvenIntWidth::I64.fits(table_hull) || !ProvenIntWidth::I64.fits(acc_hull) {
            return Err(FloatScreenDecline::CapacityOverflow);
        }
        let host_i64_proof = IntegerRangeProof {
            authorized_target: ExecutionTargetContract::HostExact,
            table_cell_width: ProvenIntWidth::I64,
            accumulator_width: ProvenIntWidth::I64,
            original_store_proven_equivalent: true,
            ranges: FactorIntermediateRanges {
                constant_range,
                unary_ranges,
                pair_ranges,
                running_total_peak,
                final_score_range: acc_range,
                overall_intermediate_hull: overall_hull,
            },
            preflight: None,
        };
        let prefix_table = build_prefix_bound_table(
            &prefix_layout,
            &screened_cells,
            &host_i64_proof,
            safety,
            descriptor,
            source_plan.split_depth(),
            source_plan.direction(),
        )
        .map_err(map_prefix_decline)?;

        let summary = &prefix_table.plan.range_summary;
        for &r in [
            summary.fixed_cost_range,
            summary.total_bound_range,
            summary.overall_intermediate_hull,
        ]
        .iter()
        .chain(summary.free_axis_contrib_ranges.values())
        {
            check_fits_width(carrier_width, r)?;
        }
        if source_plan.direction() == ExtremumDirection::Max {
            let total_plus_m = summary
                .total_bound_range
                .checked_add(ExactIntRange::singleton(m_i128))
                .ok_or(FloatScreenDecline::CapacityOverflow)?;
            check_fits_width(carrier_width, total_plus_m)?;
        }

        Ok(Self {
            scale,
            carrier_width,
            centering: ScreeningCenteringSummary {
                mode: config.centering,
                constant_omitted,
                uncentered_constant_scaled,
                centered_baseline_scaled: baseline_scaled,
                unary_offsets_scaled,
                pair_offsets_scaled,
            },
            contributing_terms_per_score: contributing_terms,
            source_limits: validated.limits,
            screened_cells,
            prefix_table,
            point_source_error_ulps: validated.point_error_ulps,
            extra_source_error_ulps: validated.prefix_error_ulps,
            layout: prefix_layout,
        })
    }

    /// Extremum direction (`Min` or `Max`) inherited from the source enclosure plan.
    #[must_use]
    pub const fn direction(&self) -> ExtremumDirection {
        self.prefix_table.plan.direction
    }

    /// Configured prefix split depth inherited from the source enclosure plan.
    #[must_use]
    pub const fn split_depth(&self) -> usize {
        self.prefix_table.plan.split_depth
    }

    /// Canonical factor-table layout used for the quantized screening cells.
    #[must_use]
    pub const fn layout(&self) -> &FactorTableLayout {
        &self.layout
    }

    fn check_carrier_scalar(&self, value: i128) -> Option<i128> {
        self.carrier_width
            .fits(ExactIntRange::singleton(value))
            .then_some(value)
    }

    fn checked_accumulate_cell(&self, acc: i128, cell_idx_u64: u64) -> Result<i128, ScreenUnknownReason> {
        let cell_idx = usize::try_from(cell_idx_u64).map_err(|_| ScreenUnknownReason::CellAccessFailed)?;
        let &val = self
            .screened_cells
            .get(cell_idx)
            .ok_or(ScreenUnknownReason::CellAccessFailed)?;
        acc.checked_add(val)
            .and_then(|s| self.check_carrier_scalar(s))
            .ok_or(ScreenUnknownReason::CarrierArithmeticOverflow)
    }

    fn checked_point_sum(&self, axis_indices: &[u64]) -> Result<i128, ScreenUnknownReason> {
        let rank = self.layout.extents.len();
        if axis_indices.len() != rank {
            return Err(ScreenUnknownReason::RankMismatch { expected: rank, actual: axis_indices.len() });
        }
        for (axis, &pos) in axis_indices.iter().enumerate() {
            let extent = self.layout.extents[axis];
            if pos >= extent {
                return Err(ScreenUnknownReason::PositionOutOfBounds { axis, position: pos, extent });
            }
        }
        let mut acc = self.checked_accumulate_cell(0, self.layout.constant.offset_cells)?;
        for &axis in self.layout.unary.keys() {
            let idx = self
                .layout
                .unary_cell_index(axis, axis_indices[axis])
                .map_err(|_| ScreenUnknownReason::CellAccessFailed)?;
            acc = self.checked_accumulate_cell(acc, idx)?;
        }
        for &(left, right) in self.layout.pairs.keys() {
            let idx = self
                .layout
                .pair_cell_index(left, axis_indices[left], right, axis_indices[right])
                .map_err(|_| ScreenUnknownReason::CellAccessFailed)?;
            acc = self.checked_accumulate_cell(acc, idx)?;
        }
        Ok(acc)
    }

    /// Screen one complete coordinate point, returning `[lo, hi]` conservatively enclosing
    /// `score(axis_indices)` after both floor quantization slack `[Q, Q + m)` and
    /// `point_source_error_ulps`.
    #[must_use]
    pub fn screen_point(&self, axis_indices: &[u64]) -> ScreenedEvaluation {
        let acc = match self.checked_point_sum(axis_indices) {
            Ok(v) => v,
            Err(reason) => return ScreenedEvaluation::Unknown(reason),
        };
        let Some(q_hi) = acc
            .checked_add(i128::from(self.contributing_terms_per_score))
            .and_then(|s| self.check_carrier_scalar(s))
        else {
            return ScreenedEvaluation::Unknown(ScreenUnknownReason::CarrierArithmeticOverflow);
        };
        let scale_exp = self.scale.scale_exp();
        let (Some(lo_iv), Some(hi_iv)) = (
            outward_from_scaled_i128(acc, scale_exp),
            outward_from_scaled_i128(q_hi, scale_exp),
        ) else {
            return ScreenedEvaluation::Unknown(ScreenUnknownReason::ConversionNonFiniteOrSubnormal);
        };
        match FloatInterval::new(lo_iv.lo, hi_iv.hi)
            .and_then(|b| expand_interval_outward_ulps(b, self.point_source_error_ulps))
        {
            Some(interval) => ScreenedEvaluation::Bounded { screened_sum_q: acc, interval },
            None => ScreenedEvaluation::Unknown(ScreenUnknownReason::ConversionNonFiniteOrSubnormal),
        }
    }

    /// Evaluate the conservative directional prefix bound for `prefix_indices[0..split_depth]`,
    /// folding quantization slack (`+ m` on `Max`) and `extra_source_error_ulps` into the outward
    /// endpoint.
    #[must_use]
    pub fn screen_prefix(&self, prefix_indices: &[u64]) -> ScreenedPrefixEvaluation {
        let bd = match self.prefix_table.evaluate_prefix_bound(prefix_indices) {
            Ok(PrefixBoundEvaluation::EmptySuffix) => return ScreenedPrefixEvaluation::EmptySuffix,
            Ok(PrefixBoundEvaluation::Bounded(bd)) => bd,
            Err(decline) => {
                return ScreenedPrefixEvaluation::Unknown(ScreenUnknownReason::PrefixEvaluationFailed(decline));
            }
        };
        if bd.direction != self.direction() {
            return ScreenedPrefixEvaluation::Unknown(ScreenUnknownReason::DirectionMismatch);
        }
        if self.check_carrier_scalar(bd.fixed_cost).is_none()
            || bd
                .free_axis_bounds
                .iter()
                .any(|&(_, b)| self.check_carrier_scalar(b).is_none())
            || self.check_carrier_scalar(bd.total_bound).is_none()
        {
            return ScreenedPrefixEvaluation::Unknown(ScreenUnknownReason::CarrierArithmeticOverflow);
        }

        let scale_exp = self.scale.scale_exp();
        match bd.direction {
            ExtremumDirection::Min => {
                match outward_from_scaled_i128(bd.total_bound, scale_exp)
                    .and_then(|base| step_outward_ulps(base.lo, self.extra_source_error_ulps, true))
                {
                    Some(lo) => ScreenedPrefixEvaluation::LowerBound { prefix_bound_q: bd.total_bound, lo },
                    None => ScreenedPrefixEvaluation::Unknown(ScreenUnknownReason::ConversionNonFiniteOrSubnormal),
                }
            }
            ExtremumDirection::Max => {
                let Some(q_hi) = bd
                    .total_bound
                    .checked_add(i128::from(self.contributing_terms_per_score))
                    .and_then(|s| self.check_carrier_scalar(s))
                else {
                    return ScreenedPrefixEvaluation::Unknown(ScreenUnknownReason::CarrierArithmeticOverflow);
                };
                match outward_from_scaled_i128(q_hi, scale_exp)
                    .and_then(|base| step_outward_ulps(base.hi, self.extra_source_error_ulps, false))
                {
                    Some(hi) => ScreenedPrefixEvaluation::UpperBound {
                        prefix_bound_q: bd.total_bound,
                        shifted_bound_q: q_hi,
                        hi,
                    },
                    None => ScreenedPrefixEvaluation::Unknown(ScreenUnknownReason::ConversionNonFiniteOrSubnormal),
                }
            }
        }
    }

    /// Decide conservative strict pruning against `incumbent_score` using the screened prefix
    /// endpoint. Equalities, boundary contacts, nonfinite incumbents, and `Unknown` always keep.
    #[must_use]
    pub fn decide_screened_prefix_pruning(
        &self,
        eval: &ScreenedPrefixEvaluation,
        incumbent_score: Option<f64>,
    ) -> FloatPruneDecision {
        let (expected_dir, endpoint, is_strict_elim) = match eval {
            ScreenedPrefixEvaluation::EmptySuffix => return FloatPruneDecision::EmptySuffix,
            ScreenedPrefixEvaluation::Unknown(_) => return FloatPruneDecision::UnknownKeep,
            ScreenedPrefixEvaluation::LowerBound { lo, .. } => {
                (ExtremumDirection::Min, *lo, incumbent_score.is_some_and(|inc| *lo > inc))
            }
            ScreenedPrefixEvaluation::UpperBound { hi, .. } => {
                (ExtremumDirection::Max, *hi, incumbent_score.is_some_and(|inc| *hi < inc))
            }
        };
        if self.direction() != expected_dir || !is_normal_or_zero(endpoint) {
            return FloatPruneDecision::UnknownKeep;
        }
        let Some(incumbent) = incumbent_score else {
            return FloatPruneDecision::Unseeded;
        };
        if !incumbent.is_finite() {
            return FloatPruneDecision::Keep;
        }
        if is_strict_elim {
            FloatPruneDecision::EliminateStrict
        } else {
            FloatPruneDecision::Keep
        }
    }
}
