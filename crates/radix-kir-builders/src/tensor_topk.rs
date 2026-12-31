//! Tensor top-k selection through KIR: one worker per independent slice writing
//! ordered values and `u32` axis-local indices, or only indices for argsort.
//!
//! Each worker computes one `[outer_idx, :, inner_idx]` slice of length `N` and
//! selects `K` distinct axis positions using repeated extremum selection over the
//! strict total order `(value, source_index)`:
//! - Numeric candidates outrank NaNs in both directions.
//! - Numeric candidates compare by `descending` (`>` vs `<`).
//! - Equal numeric candidates (including `-0.0` vs `+0.0`) favor the smaller index.
//! - Two NaNs favor the smaller index.
//!
//! Validity is tracked with explicit booleans (`has_prev`, `has_best`) and never
//! with value sentinels (`±inf`, `MIN`, `NaN`). Because `(value, source_index)` is
//! a strict total order, step `s > 0` excludes every prior winner by testing
//! `better(prev_val, prev_idx, cand_val, j)` without reading back from write-only
//! output storage or allocating per-slice scratch buffers.
//!
//! When `k == 0` or the slice count is literally zero, [`build`] returns `Ok(None)`
//! so no selection kernel is dispatched.

use crate::LowerError;
use crate::row_stats::size_expr;
use radix_kir::build::expr::{
    add, and, bit_xor, convert, div, eq, group_x, gt, lit_bool, lit_float, lit_int, lit_u32,
    lit_u64, lt, mul, ne, not, or, rem, select, subgroup_shuffle, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::ArithOp;
use radix_kir::{
    Access, Determinism, Expr, Feature, KernelTier, Launch, Program, ScalarType, Size, SpanReason,
    StageSpan, Target,
};

/// One parameter of a top-k KIR kernel, in binding order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TopkParam {
    /// Read-only input tensor buffer.
    Input(String, ScalarType),
    /// Primary write-only output buffer carrying selected values (`elem`).
    ValuesOut(String, ScalarType),
    /// Extra write-only output buffer carrying zero-based `u32` axis-local indices.
    IndicesOut(String),
    /// Runtime extent parameter bound by the dispatcher for symbolic unselected dimensions.
    Extent { buffer: String, axis: u8 },
}

/// Complete backend-neutral specification for building a tensor top-k KIR program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopkSpec {
    pub name: String,
    /// Product of dimensions strictly before `axis` (literal or runtime `Size`).
    pub outer: Size,
    /// Selected axis extent `N`.
    pub width: u64,
    /// Product of dimensions strictly after `axis` (literal or runtime `Size`).
    pub inner: Size,
    /// Number of selected elements `K` (`0 <= K <= width`).
    pub k: u64,
    /// Runtime selected extent for full-axis ordering; absent for static selection.
    pub runtime_width: Option<Size>,
    /// `true` for descending, `false` for ascending.
    pub descending: bool,
    /// Element scalar type of `input` and `values_out`.
    pub elem: ScalarType,
    /// Parameters in binding order.
    pub params: Vec<TopkParam>,
    pub determinism: Determinism,
}

// A u32 coordinate can name the last element of an axis of length 2^32,
// although that length cannot be represented as a u32 exclusive loop bound.
fn for_coordinates(
    k: &mut KernelBuilder,
    count: u64,
    mut body: impl FnMut(&mut KernelBuilder, Expr),
) {
    let bound = u32::try_from(count).unwrap_or(u32::MAX);
    k.for_range(lit_u32(0), lit_u32(bound), Size::lit(1), |k, i| body(k, i));
    if count > u64::from(u32::MAX) {
        body(k, lit_u32(u32::MAX));
    }
}

fn zero_literal(elem: ScalarType) -> Option<Expr> {
    Some(match elem {
        ScalarType::F32 | ScalarType::F64 => lit_float(elem, 0.0),
        ScalarType::I8
        | ScalarType::I16
        | ScalarType::I32
        | ScalarType::I64
        | ScalarType::U8
        | ScalarType::U16
        | ScalarType::U32
        | ScalarType::U64 => lit_int(elem, 0),
        _ => return None,
    })
}

fn is_float_scalar(elem: ScalarType) -> bool {
    matches!(elem, ScalarType::F32 | ScalarType::F64)
}

/// Build the strict total order predicate `(a_val, a_idx) beats (b_val, b_idx)`.
fn better_expr(
    elem: ScalarType,
    descending: bool,
    a_val: Expr,
    a_idx: Expr,
    b_val: Expr,
    b_idx: Expr,
) -> Expr {
    let dir_cmp = if descending {
        gt(a_val.clone(), b_val.clone())
    } else {
        lt(a_val.clone(), b_val.clone())
    };
    let tie = and(
        eq(a_val.clone(), b_val.clone()),
        lt(a_idx.clone(), b_idx.clone()),
    );
    if is_float_scalar(elem) {
        let a_nan = ne(a_val.clone(), a_val);
        let b_nan = ne(b_val.clone(), b_val);
        let num_beats_nan = and(not(a_nan.clone()), b_nan.clone());
        let both_nan_tie = and(and(a_nan.clone(), b_nan.clone()), lt(a_idx, b_idx));
        let both_num = and(not(a_nan), not(b_nan));
        or(
            num_beats_nan,
            or(both_nan_tie, and(both_num, or(dir_cmp, tie))),
        )
    } else {
        or(dir_cmp, tie)
    }
}

/// Maximum `K` for subgroup-parallel top-k selection (`K` butterfly shuffle rounds).
const SUBGROUP_TOPK_MAX_K: u64 = 64;

/// Whether `spec` on `target` should execute one subgroup per slice with
/// butterfly xor-shuffle reductions instead of a single serial lane per slice.
fn use_subgroup_topk(spec: &TopkSpec, target: &Target) -> bool {
    let w = target.subgroup_width;
    w > 1
        && w.is_power_of_two()
        && w <= target.max_workgroup
        && target.supports(Feature::SubgroupShuffle)
        && spec.runtime_width.is_none()
        && spec.k > 0
        && spec.k <= SUBGROUP_TOPK_MAX_K
        && spec.width >= u64::from(w)
        && spec.width <= u64::from(u32::MAX)
}

/// Build the KIR selection program for `spec`.
///
/// Returns `Ok(None)` when `spec.k == 0` or the output volume is statically zero so
/// callers produce the shaped empty pair without dispatching a selection kernel.
///
/// # Errors
///
/// Returns [`LowerError::Shape`] if the element type is unsupported, `k > width`,
/// `width - 1 > u32::MAX`, the parameters omit input/values/indices buffers, or
/// the launch exceeds target limits.
pub fn build(
    spec: &TopkSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Option<Program>, LowerError> {
    build_ordering(spec, target, tier, false)
}

/// Build the same selection ordering with only an indices output.
#[doc(hidden)]
pub fn build_indices_only(
    spec: &TopkSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Option<Program>, LowerError> {
    build_ordering(spec, target, tier, true)
}

fn build_ordering(
    spec: &TopkSpec,
    target: &Target,
    tier: KernelTier,
    indices_only: bool,
) -> Result<Option<Program>, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    };
    let Some(zero_val) = zero_literal(spec.elem) else {
        return Err(shape("unsupported tensor topk scalar element type"));
    };
    if spec.k > spec.width {
        return Err(shape("tensor topk k exceeds selected axis extent"));
    }
    if spec.k > 0 && (spec.width == 0 || spec.width - 1 > u64::from(u32::MAX)) {
        return Err(shape("tensor topk selected axis coordinate exceeds u32"));
    }
    if target.max_workgroup < 1 {
        return Err(shape("target workgroup limit is zero"));
    }
    // Check bindings before zero-volume early exit so malformed specs always fail.
    let mut input_param = None;
    let mut values_param = None;
    let mut indices_param = None;
    for param in &spec.params {
        match param {
            TopkParam::Input(name, ty) => {
                if *ty != spec.elem || input_param.replace(name.as_str()).is_some() {
                    return Err(shape("tensor topk input buffer mismatch"));
                }
            }
            TopkParam::ValuesOut(name, ty) => {
                if *ty != spec.elem || values_param.replace(name.as_str()).is_some() {
                    return Err(shape("tensor topk values output buffer mismatch"));
                }
            }
            TopkParam::IndicesOut(name) => {
                if indices_param.replace(name.as_str()).is_some() {
                    return Err(shape("tensor topk indices output buffer mismatch"));
                }
            }
            TopkParam::Extent { .. } => {}
        }
    }
    if input_param.is_none() || indices_param.is_none() || values_param.is_some() == indices_only {
        return Err(shape(if indices_only {
            "tensor argsort requires input and indices buffers"
        } else {
            "tensor topk requires input, values, and indices buffers"
        }));
    }

    // Zero k or statically zero outer/inner produces the shaped empty pair without dispatch.
    if (spec.k == 0 && spec.runtime_width.is_none())
        || spec.outer == Size::lit(0)
        || spec.inner == Size::lit(0)
    {
        return Ok(None);
    }

    let (slices, lit_slices) = match (&spec.outer, &spec.inner) {
        (Size::Literal(a), Size::Literal(b)) => {
            let prod = a
                .checked_mul(*b)
                .ok_or_else(|| shape("tensor topk slice count overflows u64"))?;
            (Size::lit(prod), Some(prod))
        }
        (Size::Literal(1), other) | (other, Size::Literal(1)) => (other.clone(), None),
        _ => (
            Size::Mul(Box::new(spec.outer.clone()), Box::new(spec.inner.clone())),
            None,
        ),
    };
    if let Some(lit_slices) = lit_slices {
        if lit_slices == 0 {
            return Ok(None);
        }
        if lit_slices > target.max_grid[0] {
            return Err(shape("tensor topk slice count exceeds target grid limit"));
        }
    }

    let kernel_name = format!("{}.select", spec.name);
    let mut k = KernelBuilder::new(&kernel_name);
    let mut input_buf = None;
    let mut values_buf = None;
    let mut indices_buf = None;
    for param in &spec.params {
        match param {
            TopkParam::Input(name, ty) => {
                input_buf = Some(k.buffer(name, *ty, Access::Read));
            }
            TopkParam::ValuesOut(name, ty) => {
                values_buf = Some(k.buffer(name, *ty, Access::Write));
            }
            TopkParam::IndicesOut(name) => {
                indices_buf = Some(k.buffer(name, ScalarType::U32, Access::Write));
            }
            TopkParam::Extent { buffer, axis } => {
                k.extent(buffer, *axis);
            }
        }
    }
    let input = input_buf.ok_or_else(|| shape("missing input buffer"))?;
    let indices_out = indices_buf.ok_or_else(|| shape("missing indices buffer"))?;

    let inner64 = {
        let expr = size_expr(&mut k, &spec.inner)?;
        k.bind(convert(expr, ScalarType::U64))
    };
    let slices64 = {
        let expr = size_expr(&mut k, &slices)?;
        k.bind(convert(expr, ScalarType::U64))
    };
    let runtime_width = spec
        .runtime_width
        .as_ref()
        .map(|size| size_expr(&mut k, size))
        .transpose()?;
    let width64 = runtime_width.as_ref().map_or_else(
        || lit_u64(spec.width),
        |w| convert(w.clone(), ScalarType::U64),
    );
    let count64 = runtime_width
        .as_ref()
        .map_or_else(|| lit_u64(spec.k), |w| convert(w.clone(), ScalarType::U64));
    let subgroup_parallel = use_subgroup_topk(spec, target);
    let subgroup_w = target.subgroup_width;
    let slice64 = k.bind(convert(group_x(), ScalarType::U64));
    let in_bounds = lt(slice64.clone(), slices64);
    k.if_then(in_bounds, |k| {
        let (src_base, dst_base) = if spec.inner == Size::Literal(1) {
            (
                k.bind(mul(slice64.clone(), width64)),
                k.bind(mul(slice64, count64)),
            )
        } else {
            let outer_idx = k.bind(div(slice64.clone(), inner64.clone()));
            let inner_idx = k.bind(rem(slice64, inner64.clone()));
            let src_outer_stride = k.bind(mul(width64, inner64.clone()));
            let dst_outer_stride = k.bind(mul(count64, inner64.clone()));
            (
                k.bind(add(
                    mul(outer_idx.clone(), src_outer_stride),
                    inner_idx.clone(),
                )),
                k.bind(add(mul(outer_idx, dst_outer_stride), inner_idx)),
            )
        };

        let has_prev = k.var(ScalarType::Bool, lit_bool(false));
        let prev_val = k.var(spec.elem, zero_val.clone());
        let prev_idx = k.var(ScalarType::U32, lit_u32(0));

        if subgroup_parallel {
            let lane = k.bind(thread_x());
            let is_lane0 = eq(lane.clone(), lit_u32(0));
            let n_iters = spec.width.div_ceil(u64::from(subgroup_w));
            let width_u64 = lit_u64(spec.width);
            let stride_u64 = lit_u64(u64::from(subgroup_w));

            for_coordinates(k, spec.k, |k, step| {
                let has_best = k.var(ScalarType::U32, lit_u32(0));
                let best_val = k.var(spec.elem, zero_val.clone());
                let best_idx = k.var(ScalarType::U32, lit_u32(0));

                for_coordinates(k, n_iters, |k, iter| {
                    let j64 = k.bind(add(
                        convert(lane.clone(), ScalarType::U64),
                        mul(convert(iter, ScalarType::U64), stride_u64.clone()),
                    ));
                    k.if_then(lt(j64.clone(), width_u64.clone()), |k| {
                        let j = k.bind(convert(j64, ScalarType::U32));
                        let src_off = Expr::arith(
                            ArithOp::WrapAdd,
                            src_base.clone(),
                            mul(convert(j.clone(), ScalarType::U64), inner64.clone()),
                        );
                        let cand_val = k.bind(input.load(src_off));
                        let after_prev = better_expr(
                            spec.elem,
                            spec.descending,
                            prev_val.get(),
                            prev_idx.get(),
                            cand_val.clone(),
                            j.clone(),
                        );
                        let eligible = or(not(has_prev.get()), after_prev);
                        k.if_then(eligible, |k| {
                            let beats_best = better_expr(
                                spec.elem,
                                spec.descending,
                                cand_val.clone(),
                                j.clone(),
                                best_val.get(),
                                best_idx.get(),
                            );
                            let take = or(eq(has_best.get(), lit_u32(0)), beats_best);
                            k.if_then(take, |k| {
                                k.assign(best_val, cand_val);
                                k.assign(best_idx, j);
                                k.assign(has_best, lit_u32(1));
                            });
                        });
                    });
                });

                // Butterfly xor-shuffle reduction under subgroup-uniform control:
                // every lane converges to the exact global winner for `step`.
                let mut delta = subgroup_w / 2;
                while delta >= 1 {
                    let peer_lane = k.bind(bit_xor(lane.clone(), lit_u32(delta)));
                    let peer_has = k.bind(subgroup_shuffle(has_best.get(), peer_lane.clone()));
                    let peer_val = k.bind(subgroup_shuffle(best_val.get(), peer_lane.clone()));
                    let peer_idx = k.bind(subgroup_shuffle(best_idx.get(), peer_lane));
                    let peer_ok = ne(peer_has, lit_u32(0));
                    let self_ok = ne(has_best.get(), lit_u32(0));
                    let peer_beats = better_expr(
                        spec.elem,
                        spec.descending,
                        peer_val.clone(),
                        peer_idx.clone(),
                        best_val.get(),
                        best_idx.get(),
                    );
                    let take_peer = k.bind(and(peer_ok, or(not(self_ok), peer_beats)));
                    k.assign(
                        best_val,
                        select(take_peer.clone(), peer_val, best_val.get()),
                    );
                    k.assign(
                        best_idx,
                        select(take_peer.clone(), peer_idx, best_idx.get()),
                    );
                    k.assign(has_best, select(take_peer, lit_u32(1), has_best.get()));
                    delta /= 2;
                }

                k.if_then(is_lane0.clone(), |k| {
                    let dst_off = Expr::arith(
                        ArithOp::WrapAdd,
                        dst_base.clone(),
                        mul(convert(step, ScalarType::U64), inner64.clone()),
                    );
                    if let Some(values_out) = &values_buf {
                        k.store(values_out.at(dst_off.clone()), best_val.get());
                    }
                    k.store(indices_out.at(dst_off), best_idx.get());
                });
                k.assign(prev_val, best_val.get());
                k.assign(prev_idx, best_idx.get());
                k.assign(has_prev, lit_bool(true));
            });
        } else {
            let order_step = |k: &mut KernelBuilder, step: Expr| {
                let has_best = k.var(ScalarType::Bool, lit_bool(false));
                let best_val = k.var(spec.elem, zero_val.clone());
                let best_idx = k.var(ScalarType::U32, lit_u32(0));

                let scan = |k: &mut KernelBuilder, j: Expr| {
                    let src_off = Expr::arith(
                        ArithOp::WrapAdd,
                        src_base.clone(),
                        mul(convert(j.clone(), ScalarType::U64), inner64.clone()),
                    );
                    let cand_val = k.bind(input.load(src_off));
                    let after_prev = better_expr(
                        spec.elem,
                        spec.descending,
                        prev_val.get(),
                        prev_idx.get(),
                        cand_val.clone(),
                        j.clone(),
                    );
                    let eligible = or(not(has_prev.get()), after_prev);
                    k.if_then(eligible, |k| {
                        let beats_best = better_expr(
                            spec.elem,
                            spec.descending,
                            cand_val.clone(),
                            j.clone(),
                            best_val.get(),
                            best_idx.get(),
                        );
                        let take = or(not(has_best.get()), beats_best);
                        k.if_then(take, |k| {
                            k.assign(best_val, cand_val);
                            k.assign(best_idx, j);
                            k.assign(has_best, lit_bool(true));
                        });
                    });
                };
                if let Some(width) = &runtime_width {
                    k.for_range(lit_u32(0), width.clone(), Size::lit(1), scan);
                } else {
                    for_coordinates(k, spec.width, scan);
                }

                let dst_off = Expr::arith(
                    ArithOp::WrapAdd,
                    dst_base.clone(),
                    mul(convert(step, ScalarType::U64), inner64.clone()),
                );
                if let Some(values_out) = &values_buf {
                    k.store(values_out.at(dst_off.clone()), best_val.get());
                }
                k.store(indices_out.at(dst_off), best_idx.get());
                k.assign(prev_val, best_val.get());
                k.assign(prev_idx, best_idx.get());
                k.assign(has_prev, lit_bool(true));
            };
            if let Some(width) = &runtime_width {
                k.for_range(lit_u32(0), width.clone(), Size::lit(1), order_step);
            } else {
                for_coordinates(k, spec.k, order_step);
            }
        }
    });

    let launch_lanes = if subgroup_parallel {
        u64::from(subgroup_w)
    } else {
        1
    };
    let mut p = ProgramBuilder::new(&spec.name, target, tier);
    p.determinism(spec.determinism);
    p.stage(k.finish(), Launch::linear(Size::lit(launch_lanes), slices));
    p.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    Ok(Some(p.build()))
}
