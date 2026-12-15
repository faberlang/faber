//! Pure runtime contract for fused host block-scaled contractions.
//!
//! Encodes the orientation ABI codes, runtime shape/group validation, and
//! portable fused CPU accumulation loop shared across `radix-mir-clif`,
//! `runtime/clif`, and the `faber` CLIF-JIT host bridge.
//!
//! For each physical weight coordinate `(n, k)` in `[N, K]`, the group index
//! is always `g = k / (K / G)` along physical axis 1 (`K`), including
//! transposed orientations. Weight conversion, scale multiplication, and
//! optional bias addition happen immediately at accumulation time without
//! allocating an intermediate `[N, K]` dequantized float buffer.

/// Sentinel `expected_group_width` passed when `K % G == 0` was proven via a
/// dominating size-parameter quotient rather than a literal extent quotient.
pub const QUOTIENT_GROUP_WIDTH: i64 = -1;

/// Invalid orientation code passed across the scaled-contraction ABI.
pub const ERR_SCALED_CONTRACTION_ORIENTATION: &str = "scaled contraction invalid orientation";
/// Invalid operand rank or incompatible runtime dimensions.
pub const ERR_SCALED_CONTRACTION_SHAPE: &str = "scaled contraction shape mismatch";
/// Invalid group count, non-divisible `K % G`, or mismatched group width.
pub const ERR_SCALED_CONTRACTION_GROUPS: &str = "scaled contraction invalid group dimensions";
/// Unsupported or mismatched operand element representation.
pub const ERR_SCALED_CONTRACTION_ELEMENT_TYPE: &str = "scaled contraction element type";
/// Operand buffer length or output slice length did not cover validated coordinates.
pub const ERR_SCALED_CONTRACTION_BOUNDS: &str = "scaled contraction buffer out of bounds";

/// ABI encoding of the four validated scaled-contraction orientations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i64)]
pub enum ScaledOrientationCode {
    /// `wf ⋅ peer`: `[N, K] ⋅ [K]` or `[N, K] ⋅ [K, P]`; axis 1 (`K`) contracts.
    Left = 0,
    /// `wf⊺ ⋅ peer`: `[N, K]⊺ ⋅ [N]` or `[N, K]⊺ ⋅ [N, P]`; axis 0 (`N`) contracts.
    TransposedLeft = 1,
    /// `peer ⋅ wf⊺`: `[K] ⋅ [N, K]⊺` or `[M, K] ⋅ [N, K]⊺`; axis 1 (`K`) contracts.
    TransposedRight = 2,
    /// `peer ⋅ wf`: `[N] ⋅ [N, K]` or `[M, N] ⋅ [N, K]`; axis 0 (`N`) contracts.
    UntransposedRight = 3,
}

impl ScaledOrientationCode {
    /// Decode an ABI orientation integer.
    pub const fn from_i64(code: i64) -> Option<Self> {
        match code {
            0 => Some(Self::Left),
            1 => Some(Self::TransposedLeft),
            2 => Some(Self::TransposedRight),
            3 => Some(Self::UntransposedRight),
            _ => None,
        }
    }

    /// Encode this orientation for the runtime ABI.
    pub const fn as_i64(self) -> i64 {
        self as i64
    }

    /// Whether the contraction contracts physical weight axis 1 (`K`).
    pub const fn contracts_grouped_axis(self) -> bool {
        matches!(self, Self::Left | Self::TransposedRight)
    }
}

/// Declared floating-point scale and result precision for host execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScaledFloatPrecision {
    /// Binary32 (`f32`): convert weights to `f32`, accumulate in `f64`, round once at store.
    F32,
    /// Binary64 (`f64`): convert weights to `f64`, accumulate and store in `f64`.
    F64,
}

impl ScaledFloatPrecision {
    /// Convert a numeric weight value into the declared scale precision `S`
    /// while carrying it in `f64` for host accumulation.
    #[inline]
    pub fn convert_weight(self, value: f64) -> f64 {
        match self {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "explicit conversion to declared f32 scale element S"
            )]
            Self::F32 => f64::from(value as f32),
            Self::F64 => value,
        }
    }
}

/// Validated runtime geometry of one fused scaled contraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScaledContractionPlan {
    /// Orientation of the scaled weights relative to `⋅`.
    pub orientation: ScaledOrientationCode,
    /// Physical weight row count `N`.
    pub rows: usize,
    /// Physical weight column count `K` (always the grouped axis).
    pub cols: usize,
    /// Validated positive group count `G`.
    pub groups: usize,
    /// Contiguous elements per group (`K / G`; zero only when `K == 0`).
    pub group_width: usize,
    /// True when the peer is rank-1 (GEMV), false when rank-2 (GEMM).
    pub peer_is_vector: bool,
    /// Non-contracted peer extent (`1` for vector, `P` for left GEMM, `M` for right GEMM).
    pub peer_outer: usize,
    /// Leading output extent (or the single vector extent when `out_is_vector` is true).
    pub out_rows: usize,
    /// Trailing output extent (`1` when `out_is_vector` is true).
    pub out_cols: usize,
    /// True when the result is rank-1, false when rank-2.
    pub out_is_vector: bool,
    /// Total output element count (`out_rows * out_cols`).
    pub out_len: usize,
}

fn non_negative_usize(dim: i64, err: &'static str) -> Result<usize, &'static str> {
    usize::try_from(dim).map_err(|_| err)
}

impl ScaledContractionPlan {
    /// Validate runtime shapes, orientation, group divisibility, and optional bias
    /// consistency before any element indexing occurs.
    ///
    /// # Errors
    ///
    /// Returns a static contract error message when any rank, extent, group count,
    /// divisibility check, or overflow guard fails.
    pub fn validate(
        orientation: ScaledOrientationCode,
        weights_shape: &[i64],
        scales_shape: &[i64],
        biases_shape: Option<&[i64]>,
        peer_shape: &[i64],
        groups: i64,
        expected_group_width: i64,
    ) -> Result<Self, &'static str> {
        let [w_rows, w_cols] = weights_shape else {
            return Err(ERR_SCALED_CONTRACTION_SHAPE);
        };
        let [s_rows, s_groups] = scales_shape else {
            return Err(ERR_SCALED_CONTRACTION_SHAPE);
        };
        let rows = non_negative_usize(*w_rows, ERR_SCALED_CONTRACTION_SHAPE)?;
        let cols = non_negative_usize(*w_cols, ERR_SCALED_CONTRACTION_SHAPE)?;
        let scale_rows = non_negative_usize(*s_rows, ERR_SCALED_CONTRACTION_SHAPE)?;
        let scale_groups = non_negative_usize(*s_groups, ERR_SCALED_CONTRACTION_GROUPS)?;
        let declared_groups = non_negative_usize(groups, ERR_SCALED_CONTRACTION_GROUPS)?;
        if declared_groups == 0 || scale_groups != declared_groups {
            return Err(ERR_SCALED_CONTRACTION_GROUPS);
        }
        if scale_rows != rows {
            return Err(ERR_SCALED_CONTRACTION_SHAPE);
        }
        if !cols.is_multiple_of(declared_groups) {
            return Err(ERR_SCALED_CONTRACTION_GROUPS);
        }
        let group_width = cols / declared_groups;
        if expected_group_width != QUOTIENT_GROUP_WIDTH {
            let expected = non_negative_usize(expected_group_width, ERR_SCALED_CONTRACTION_GROUPS)?;
            if expected != group_width {
                return Err(ERR_SCALED_CONTRACTION_GROUPS);
            }
        }
        if let Some(biases) = biases_shape {
            if biases != scales_shape {
                return Err(ERR_SCALED_CONTRACTION_SHAPE);
            }
        }

        let (peer_is_vector, peer_outer, out_rows, out_cols, out_is_vector) = match peer_shape {
            [peer_len] => {
                let peer_len = non_negative_usize(*peer_len, ERR_SCALED_CONTRACTION_SHAPE)?;
                let contracted = if orientation.contracts_grouped_axis() {
                    cols
                } else {
                    rows
                };
                if peer_len != contracted {
                    return Err(ERR_SCALED_CONTRACTION_SHAPE);
                }
                let out_len = if orientation.contracts_grouped_axis() {
                    rows
                } else {
                    cols
                };
                (true, 1, out_len, 1, true)
            }
            [p0, p1] => {
                let p0 = non_negative_usize(*p0, ERR_SCALED_CONTRACTION_SHAPE)?;
                let p1 = non_negative_usize(*p1, ERR_SCALED_CONTRACTION_SHAPE)?;
                match orientation {
                    ScaledOrientationCode::Left => {
                        if p0 != cols {
                            return Err(ERR_SCALED_CONTRACTION_SHAPE);
                        }
                        (false, p1, rows, p1, false)
                    }
                    ScaledOrientationCode::TransposedLeft => {
                        if p0 != rows {
                            return Err(ERR_SCALED_CONTRACTION_SHAPE);
                        }
                        (false, p1, cols, p1, false)
                    }
                    ScaledOrientationCode::TransposedRight => {
                        if p1 != cols {
                            return Err(ERR_SCALED_CONTRACTION_SHAPE);
                        }
                        (false, p0, p0, rows, false)
                    }
                    ScaledOrientationCode::UntransposedRight => {
                        if p1 != rows {
                            return Err(ERR_SCALED_CONTRACTION_SHAPE);
                        }
                        (false, p0, p0, cols, false)
                    }
                }
            }
            _ => return Err(ERR_SCALED_CONTRACTION_SHAPE),
        };

        // Ensure all output extents fit in the `i64` shape carrier and total length does not overflow.
        if i64::try_from(out_rows).is_err() || i64::try_from(out_cols).is_err() {
            return Err(ERR_SCALED_CONTRACTION_SHAPE);
        }
        let out_len = out_rows
            .checked_mul(out_cols)
            .ok_or(ERR_SCALED_CONTRACTION_SHAPE)?;
        if i64::try_from(out_len).is_err() {
            return Err(ERR_SCALED_CONTRACTION_SHAPE);
        }

        Ok(Self {
            orientation,
            rows,
            cols,
            groups: declared_groups,
            group_width,
            peer_is_vector,
            peer_outer,
            out_rows,
            out_cols,
            out_is_vector,
            out_len,
        })
    }

    /// Output tensor shape as `i64` extents (`[d0]` for rank-1, `[d0, d1]` for rank-2).
    pub fn output_shape(&self) -> Vec<i64> {
        let d0 = i64::try_from(self.out_rows).unwrap_or(0);
        if self.out_is_vector {
            vec![d0]
        } else {
            let d1 = i64::try_from(self.out_cols).unwrap_or(0);
            vec![d0, d1]
        }
    }
}

#[inline]
fn fused_factor(
    n: usize,
    k: usize,
    group_width: usize,
    precision: ScaledFloatPrecision,
    read_weight: &mut impl FnMut(usize, usize) -> Option<f64>,
    read_scale: &mut impl FnMut(usize, usize) -> Option<f64>,
    read_bias: &mut Option<impl FnMut(usize, usize) -> Option<f64>>,
) -> Result<f64, &'static str> {
    let group = k / group_width;
    let raw_weight = read_weight(n, k).ok_or(ERR_SCALED_CONTRACTION_BOUNDS)?;
    let weight = precision.convert_weight(raw_weight);
    let scale = read_scale(n, group).ok_or(ERR_SCALED_CONTRACTION_BOUNDS)?;
    let mut factor = weight * scale;
    if let Some(bias_reader) = read_bias.as_mut() {
        let bias = bias_reader(n, group).ok_or(ERR_SCALED_CONTRACTION_BOUNDS)?;
        factor += bias;
    }
    Ok(factor)
}

/// Execute a validated fused scaled contraction directly into `out`.
///
/// `out` must have length `plan.out_len` and is zero-initialized before
/// accumulating in strictly ascending contraction-axis order. Each physical
/// weight element `(n, k)` is converted, scaled, and optionally biased at the
/// point of accumulation; no `[N, K]` dequantized float buffer is allocated.
///
/// For rank-1 peers (`plan.peer_is_vector`), `read_peer` is invoked as
/// `read_peer(index, 0)`. For rank-2 peers, `read_peer(row, col)` receives the
/// peer's `(row, col)` coordinates.
///
/// # Errors
///
/// Returns [`ERR_SCALED_CONTRACTION_BOUNDS`] if `out.len() != plan.out_len` or
/// any operand reader reports an out-of-bounds / unreadable element.
pub fn execute_scaled_contraction_into(
    plan: &ScaledContractionPlan,
    precision: ScaledFloatPrecision,
    out: &mut [f64],
    mut read_weight: impl FnMut(usize, usize) -> Option<f64>,
    mut read_scale: impl FnMut(usize, usize) -> Option<f64>,
    mut read_bias: Option<impl FnMut(usize, usize) -> Option<f64>>,
    mut read_peer: impl FnMut(usize, usize) -> Option<f64>,
) -> Result<(), &'static str> {
    if out.len() != plan.out_len {
        return Err(ERR_SCALED_CONTRACTION_BOUNDS);
    }
    out.fill(0.0);
    if plan.out_len == 0 || plan.rows == 0 || plan.cols == 0 {
        return Ok(());
    }
    let gw = plan.group_width;
    match (plan.orientation, plan.peer_is_vector) {
        (ScaledOrientationCode::Left, true) => {
            for (n, slot) in out.iter_mut().enumerate().take(plan.rows) {
                let mut acc = 0.0_f64;
                for k in 0..plan.cols {
                    let factor = fused_factor(
                        n,
                        k,
                        gw,
                        precision,
                        &mut read_weight,
                        &mut read_scale,
                        &mut read_bias,
                    )?;
                    let rhs = read_peer(k, 0).ok_or(ERR_SCALED_CONTRACTION_BOUNDS)?;
                    acc += factor * rhs;
                }
                *slot = acc;
            }
        }
        (ScaledOrientationCode::Left, false) => {
            let p_dim = plan.peer_outer;
            for n in 0..plan.rows {
                let out_row = n * p_dim;
                for k in 0..plan.cols {
                    let factor = fused_factor(
                        n,
                        k,
                        gw,
                        precision,
                        &mut read_weight,
                        &mut read_scale,
                        &mut read_bias,
                    )?;
                    for p in 0..p_dim {
                        let rhs = read_peer(k, p).ok_or(ERR_SCALED_CONTRACTION_BOUNDS)?;
                        out[out_row + p] += factor * rhs;
                    }
                }
            }
        }
        (ScaledOrientationCode::TransposedLeft, true) => {
            for (k, slot) in out.iter_mut().enumerate().take(plan.cols) {
                let mut acc = 0.0_f64;
                for n in 0..plan.rows {
                    let factor = fused_factor(
                        n,
                        k,
                        gw,
                        precision,
                        &mut read_weight,
                        &mut read_scale,
                        &mut read_bias,
                    )?;
                    let rhs = read_peer(n, 0).ok_or(ERR_SCALED_CONTRACTION_BOUNDS)?;
                    acc += factor * rhs;
                }
                *slot = acc;
            }
        }
        (ScaledOrientationCode::TransposedLeft, false) => {
            let p_dim = plan.peer_outer;
            for k in 0..plan.cols {
                let out_row = k * p_dim;
                for n in 0..plan.rows {
                    let factor = fused_factor(
                        n,
                        k,
                        gw,
                        precision,
                        &mut read_weight,
                        &mut read_scale,
                        &mut read_bias,
                    )?;
                    for p in 0..p_dim {
                        let rhs = read_peer(n, p).ok_or(ERR_SCALED_CONTRACTION_BOUNDS)?;
                        out[out_row + p] += factor * rhs;
                    }
                }
            }
        }
        (ScaledOrientationCode::TransposedRight, true) => {
            for (n, slot) in out.iter_mut().enumerate().take(plan.rows) {
                let mut acc = 0.0_f64;
                for k in 0..plan.cols {
                    let factor = fused_factor(
                        n,
                        k,
                        gw,
                        precision,
                        &mut read_weight,
                        &mut read_scale,
                        &mut read_bias,
                    )?;
                    let lhs = read_peer(k, 0).ok_or(ERR_SCALED_CONTRACTION_BOUNDS)?;
                    acc += lhs * factor;
                }
                *slot = acc;
            }
        }
        (ScaledOrientationCode::TransposedRight, false) => {
            let m_dim = plan.peer_outer;
            let n_dim = plan.rows;
            for n in 0..n_dim {
                for k in 0..plan.cols {
                    let factor = fused_factor(
                        n,
                        k,
                        gw,
                        precision,
                        &mut read_weight,
                        &mut read_scale,
                        &mut read_bias,
                    )?;
                    for m in 0..m_dim {
                        let lhs = read_peer(m, k).ok_or(ERR_SCALED_CONTRACTION_BOUNDS)?;
                        out[m * n_dim + n] += lhs * factor;
                    }
                }
            }
        }
        (ScaledOrientationCode::UntransposedRight, true) => {
            for (k, slot) in out.iter_mut().enumerate().take(plan.cols) {
                let mut acc = 0.0_f64;
                for n in 0..plan.rows {
                    let factor = fused_factor(
                        n,
                        k,
                        gw,
                        precision,
                        &mut read_weight,
                        &mut read_scale,
                        &mut read_bias,
                    )?;
                    let lhs = read_peer(n, 0).ok_or(ERR_SCALED_CONTRACTION_BOUNDS)?;
                    acc += lhs * factor;
                }
                *slot = acc;
            }
        }
        (ScaledOrientationCode::UntransposedRight, false) => {
            let m_dim = plan.peer_outer;
            let k_dim = plan.cols;
            for n in 0..plan.rows {
                for k in 0..k_dim {
                    let factor = fused_factor(
                        n,
                        k,
                        gw,
                        precision,
                        &mut read_weight,
                        &mut read_scale,
                        &mut read_bias,
                    )?;
                    for m in 0..m_dim {
                        let lhs = read_peer(m, n).ok_or(ERR_SCALED_CONTRACTION_BOUNDS)?;
                        out[m * k_dim + k] += lhs * factor;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "scaled_contraction_test.rs"]
mod tests;
