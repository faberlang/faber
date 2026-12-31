//! Attention through KIR: head-batched causal attention with grouped query
//! heads (GQA) and an optional valid-prefix cursor, fused as one streaming
//! softmax.
//!
//! # The form
//!
//! The kernel computes, for every query row `r` and query head `h`, the
//! softmax-weighted sum of the value rows of the tokens it may read, and
//! writes it sequence-major, `out[r, h * D + d]` (`D` the head width), so the
//! output is exactly the output projection's `[rows, hidden]` input.
//!
//! * Query head `h` reads KV head `g = h / q_per_kv` (the GQA share).
//! * Q is `[kv_heads, q_per_kv, rows, D]`; K and V are `[kv_heads, T, D]`
//!   where `T` is the token stride (the sequence for the live form, the
//!   cache capacity for the prefix form).
//! * **Causal (live) form:** row `r` reads tokens `[0, r + 1)`.
//! * **Prefix form:** a `u32[4]` cursor buffer holds `(position,
//!   valid_len_after, query_rows, epoch)`. Row `r` reads tokens
//!   `[0, min(position + r + 1, valid_len_after, T))`, and a row at or past
//!   either row count reads none and writes zeros. Tokens at or past the
//!   valid length, and the unused capacity, are never read.
//!
//! Scores are `scale * dot(q, k)`.
//!
//! # The serial law
//!
//! The token loop is a [`SerialLaw::StreamingSoftmax`] loop: tokens are
//! consumed once, in ascending order, with a running maximum `m`, running
//! denominator `s` and one accumulator per owned output element:
//!
//! ```text
//! m' = max(m, score)            (a NaN score leaves m unchanged, as fmax does)
//! z  = 0 if m' is -inf else m'  (so a -inf score weighs nothing)
//! a  = exp(m - z)               (the rescale of everything seen so far)
//! p  = exp(score - z)
//! s  = s * a + p
//! acc = acc * a + p * v[token, d]
//! ```
//!
//! For a finite `m` when `score <= m`, the rescale is skipped: `a` is
//! exactly one. Infinite maxima retain the original recurrence, including its
//! NaN behavior for positive infinity.
//!
//! The output is `acc * (1 / s)` (zero when the row reads no tokens).
//! The reciprocal is computed once, so rounding can differ from `acc / s`. The law is
//! not a fold: it is order sensitive, so it is written with `Var`, `For` and
//! `Math` and named on its loop; the oracle runs it as written in exact mode
//! and evaluates the same recurrence in `f64` in reference mode, which is the
//! two-pass softmax's value up to `f64` rounding.
//!
//! # The body
//!
//! Unpacked form (targets without a subgroup broadcast and shuffle, and
//! uniform-control targets): one workgroup is one subgroup and owns one
//! `(row, head)` pair, so every control decision (the token bound included)
//! is workgroup-uniform and the per-token dot product may be a subgroup-scope
//! [`Fold`](radix_kir::Fold): lane `l` holds the elements `d = l, l + W, ...`
//! of the head (`W` the subgroup width), the dot is a `Sum` fold in the
//! defined order of `W` partials (partial `p` folds `d = p, p + W, ...`
//! ascending, then a halving tree), and every lane then holds the score. Each
//! lane owns the output elements `d = l + i * W` and keeps `ceil(D / W)`
//! accumulators; the running maximum and denominator are the same in every
//! lane.
//!
//! Packed form (a GPU target with `SubgroupBroadcast` and `SubgroupShuffle`,
//! subgroup width `W` in `(1, 128)`): a 128-lane workgroup holds `128 / W`
//! subgroups and owns the `(row, head)` pairs `unit * (128 / W) + sub`, with
//! `sub = broadcast(thread_x, 0) / W` — a broadcast whose lane is subgroup
//! uniform is subgroup uniform, so `live`, `row` and the token loop stay
//! subgroup uniform and the shuffle below validates. The pair arithmetic is
//! u64, so a pair count above `2^32` cannot wrap (the dispatcher still
//! refuses a launched grid above `2^32 - 1` by name). The dot is the same
//! `Defined(W)` sum written on the lanes: lane `l` sums its elements
//! `d = l + i * W` ascending from +0.0 into a per-lane partial (each query
//! slot is loaded once, before the loop), then pairs `l ^ step` combine,
//! `step = W/2 .. 1` — the halving tree of the fold order, on the lanes. The
//! bits of the two forms are the same, which the packed-vs-fold oracle byte
//! test pins. The output writes, running maximum and denominator are as in
//! the unpacked form; a workgroup's dead pairs (past the pair count) write
//! nothing.
//!
//! This is not the order of the old Metal body (a serial `d` loop per lane):
//! the dot product's order is an algorithm choice (ruling 2026-11-05), and the
//! result is checked against the `f64` oracle. A chunked form where lane `l`
//! computes the dot of token `chunk + l` and the subgroup broadcasts the
//! chunk's scores needs a subgroup broadcast in the printers; it is not
//! lowered.
//!
//! Positions are `u32` (rows, heads and tokens), flat element offsets are
//! `u64`, and a token end is summed in `u64` before it narrows. The pair
//! count is computed in u64, and the launched grid stays within the
//! dispatcher's `2^32 - 1` refusal, so no launched launch wraps.
//!
//! # Launch and split
//!
//! Unpacked: `rows * heads` workgroups of one subgroup each. Packed: one
//! 128-lane workgroup per `128 / W` pairs, `ceil(pairs / (128 / W))`
//! workgroups. Workgroup `u = first + group` owns the output runs of its
//! pairs, starting at `u * (128 / W) * D` (`hidden = heads * D`, so one
//! `(row, head)` pair is one contiguous run, and a packed workgroup owns
//! `(128 / W)` consecutive runs; a tail workgroup's dead pairs write nothing,
//! and the ascending owned write clips at the output's end). That is the
//! split fact: the workgroups split across partitions through the `units`
//! window, and every stride keeps its whole value.
//!
//! # Not lowered
//!
//! The unfused attention kinds (the projections, `Scores`, the causal
//! `Softmax` over a score tile and the unfused `Context`) are refused by name
//! in [`crate::attention_operands::attention_operands`]; this builder is the fused form.

use crate::LowerError;
use radix_kir::build::expr::{
    add, and, bit_xor, convert, div, eq, group_x, gt, index, lit_f32, lit_i32, lit_u32, lit_u64,
    lt, math1, mul, or, rem, select, sub, subgroup_broadcast, subgroup_shuffle, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{ArithOp, MathFn};
use radix_kir::{
    Access, Determinism, Expr, Feature, FoldOp, FoldOrder, FoldScope, KernelTier, Launch,
    OwnedWrite, Program, ScalarType, SerialLaw, Size, StageSpan, Target, WriteTarget,
};

/// The name of the units window, the `Range` parameter the program reads.
pub const UNIT_WINDOW: &str = "units";

/// The widest head this builder unrolls (accumulators per lane are
/// `ceil(head / subgroup width)`).
pub const MAX_HEAD_DIM: u64 = 1024;

/// A buffer operand: its KIR parameter name and element type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionOperand {
    pub name: String,
    pub elem: ScalarType,
}

impl AttentionOperand {
    pub fn new(name: impl Into<String>, elem: ScalarType) -> Self {
        Self {
            name: name.into(),
            elem,
        }
    }
}

/// The score scale is a literal or an expression over scalar parameters.
#[derive(Debug, Clone, PartialEq)]
pub enum AttentionScale {
    Literal(f32),
    Scalar(String),
    Neg(Box<AttentionScale>),
    Binary(
        radix_mir_core::MirBinOp,
        Box<AttentionScale>,
        Box<AttentionScale>,
    ),
}

fn scale_expression(
    scale: &AttentionScale,
    kernel: &mut KernelBuilder,
    scalars: &mut std::collections::BTreeMap<String, Expr>,
) -> Result<Expr, LowerError> {
    Ok(match scale {
        AttentionScale::Literal(value) => lit_f32(*value),
        AttentionScale::Scalar(name) => scalars
            .entry(name.clone())
            .or_insert_with(|| kernel.scalar(name, ScalarType::F32))
            .clone(),
        AttentionScale::Neg(value) => {
            radix_kir::build::expr::neg(scale_expression(value, kernel, scalars)?)
        }
        AttentionScale::Binary(op, lhs, rhs) => {
            let lhs = scale_expression(lhs, kernel, scalars)?;
            let rhs = scale_expression(rhs, kernel, scalars)?;
            match op {
                radix_mir_core::MirBinOp::Add => add(lhs, rhs),
                radix_mir_core::MirBinOp::Sub => sub(lhs, rhs),
                radix_mir_core::MirBinOp::Mul => mul(lhs, rhs),
                radix_mir_core::MirBinOp::Div => div(lhs, rhs),
                _ => {
                    return Err(LowerError::NotYet {
                        recipe: "an unsupported attention scale operation",
                    });
                }
            }
        }
    })
}

/// A cursor word supplied by value or bound as an i32 kernel parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CursorScalar {
    Literal(i32),
    Binding(String),
}

/// The prefix cursor's source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CursorSource {
    Buffer(AttentionOperand),
    Scalars {
        pos: CursorScalar,
        valid_len: CursorScalar,
    },
}

/// Everything an attention program is built from.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionSpec {
    pub name: String,
    /// Queries, `[kv_heads, q_per_kv, rows, head_dim]`.
    pub q: AttentionOperand,
    /// Keys, `[kv_heads, capacity, head_dim]`.
    pub k: AttentionOperand,
    /// Values, as the keys.
    pub v: AttentionOperand,
    /// The invocation-state cursor (`u32[4]`) of the prefix form; `None` is
    /// the causal live form.
    pub cursor: Option<CursorSource>,
    /// The output, `[rows, kv_heads * q_per_kv * head_dim]`.
    pub out: AttentionOperand,
    pub kv_heads: u64,
    pub q_per_kv: u64,
    pub head_dim: u64,
    /// The score scale (applied to the dot product).
    pub scale: AttentionScale,
    /// The query row count: a literal or an extent of the query buffer.
    pub query_rows: Size,
    /// The token stride of K and V: a literal or an extent of the key buffer.
    pub capacity: Size,
    pub determinism: Determinism,
}

/// The value type an operand of element type `elem` loads as: `bf16` widens
/// to `f32`; `f32` stays; anything else has no fused attention.
fn loaded(elem: ScalarType) -> Result<ScalarType, LowerError> {
    match elem {
        ScalarType::Bf16 | ScalarType::F32 => Ok(ScalarType::F32),
        _ => Err(LowerError::Shape {
            reason: "an attention operand that is not f32 or bf16",
            class: crate::RefusalClass::Impossible,
        }),
    }
}

/// A `Size` as a `u32` expression over the kernel's extents.
fn size_expr(kernel: &mut KernelBuilder, size: &Size) -> Result<Expr, LowerError> {
    Ok(match size {
        Size::Literal(value) => lit_u32(u32::try_from(*value).map_err(|_| LowerError::Shape {
            reason: "an attention extent above 2^32 - 1",
            class: crate::RefusalClass::Impossible,
        })?),
        Size::Extent { buffer, axis } => kernel.extent(buffer, *axis),
        Size::Mul(a, b) => index(mul(size_expr(kernel, a)?, size_expr(kernel, b)?)),
        Size::Add(a, b) => index(add(size_expr(kernel, a)?, size_expr(kernel, b)?)),
        _ => {
            return Err(LowerError::Shape {
                reason: "an attention extent that is not a product of literals and extents",
                class: crate::RefusalClass::Impossible,
            });
        }
    })
}

fn min(a: Expr, b: Expr) -> Expr {
    select(lt(a.clone(), b.clone()), a, b)
}

/// The ordered class list of `spec` on `target`: one program, always.
///
/// # Errors
///
/// As [`build`].
pub fn build_classes(
    spec: &AttentionSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Vec<Program>, LowerError> {
    Ok(vec![build(spec, target, tier)?])
}

/// Build the attention program of `spec` for `target` at `tier`.
///
/// # Errors
///
/// [`LowerError::Shape`] for an operand type that is not `f32` or `bf16`, a
/// cursor that is not `u32`, a zero axis, a head wider than [`MAX_HEAD_DIM`],
/// a non-finite or zero scale, extents the body cannot express, and a target
/// whose subgroup width is not a power of two.
#[allow(
    clippy::too_many_lines,
    reason = "one body, written once for every target"
)]
pub fn build(
    spec: &AttentionSpec,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    };
    if spec.kv_heads == 0 || spec.q_per_kv == 0 || spec.head_dim == 0 {
        return Err(shape("an attention axis of zero"));
    }
    if spec.head_dim > MAX_HEAD_DIM {
        return Err(shape("an attention head wider than 1024"));
    }
    if let AttentionScale::Literal(scale) = spec.scale
        && (!scale.is_finite() || scale == 0.0)
    {
        return Err(shape("an attention scale that is zero or not finite"));
    }
    let width = target.subgroup_width;
    if width == 0 || !width.is_power_of_two() {
        return Err(shape("a subgroup width that is not a power of two"));
    }
    // Packed form: several `(row, head)` pairs share one workgroup (a packed
    // 128-lane workgroup holds `128 / width` subgroups). The per-lane dot
    // needs a subgroup shuffle and the packed `sub` needs a broadcast to stay
    // subgroup-uniform, so targets without them (and uniform-control targets,
    // which cannot vary workgroup-wide control) keep one pair per workgroup.
    let per_group_max = 128 / width;
    let packed = width > 1
        && per_group_max > 1
        && !target.uniform_control_required
        && target.supports(Feature::SubgroupBroadcast)
        && target.supports(Feature::SubgroupShuffle);
    let per_group = if packed { per_group_max } else { 1 };
    for operand in [&spec.q, &spec.k, &spec.v] {
        loaded(operand.elem)?;
    }
    loaded(spec.out.elem)?;
    if let Some(CursorSource::Buffer(cursor)) = &spec.cursor
        && cursor.elem != ScalarType::U32
    {
        return Err(shape("an attention cursor that is not u32"));
    }
    let heads = spec
        .kv_heads
        .checked_mul(spec.q_per_kv)
        .and_then(|heads| u32::try_from(heads).ok())
        .ok_or(shape("an attention head count above 2^32 - 1"))?;
    if u32::try_from(spec.head_dim).is_err() {
        return Err(shape("a head width above 2^32 - 1"));
    }
    let q_per_kv =
        u32::try_from(spec.q_per_kv).map_err(|_| shape("a GQA grouping factor above 2^32 - 1"))?;

    let mut kernel = KernelBuilder::new(&spec.name);
    let qb = kernel.buffer(&spec.q.name, spec.q.elem, Access::Read);
    let kb = kernel.buffer(&spec.k.name, spec.k.elem, Access::Read);
    let vb = kernel.buffer(&spec.v.name, spec.v.elem, Access::Read);
    let cursor_buffer = match &spec.cursor {
        Some(CursorSource::Buffer(cursor)) => {
            Some(kernel.buffer(&cursor.name, cursor.elem, Access::Read))
        }
        _ => None,
    };
    let out = kernel.buffer(&spec.out.name, spec.out.elem, Access::Write);
    let scale = scale_expression(
        &spec.scale,
        &mut kernel,
        &mut std::collections::BTreeMap::new(),
    )?;
    let cursor_scalars = if let Some(CursorSource::Scalars { pos, valid_len }) = &spec.cursor {
        let mut scalar = |value: &CursorScalar| match value {
            CursorScalar::Literal(value) => lit_i32(*value),
            CursorScalar::Binding(name) => kernel.scalar(name, ScalarType::I32),
        };
        let pos_expr = scalar(pos);
        let valid_expr = if pos == valid_len {
            pos_expr.clone()
        } else {
            scalar(valid_len)
        };
        // Signed source values must never become large unsigned buffer indices.
        let nonnegative = |value: Expr| {
            convert(
                select(lt(value.clone(), lit_i32(0)), lit_i32(0), value),
                ScalarType::U32,
            )
        };
        Some((nonnegative(pos_expr), nonnegative(valid_expr)))
    } else {
        None
    };
    let window = kernel.range(UNIT_WINDOW);
    let query_rows = size_expr(&mut kernel, &spec.query_rows)?;
    let capacity = size_expr(&mut kernel, &spec.capacity)?;

    let heads_e = lit_u32(heads);
    let window_lane = |lane| Expr::Extract {
        vector: Box::new(window.clone()),
        lane,
    };
    let u64_of = |value: Expr| convert(value, ScalarType::U64);
    // Packed: the window and `unit` count workgroups; the `(row, head)` pair
    // is `unit * per_group + sub`, computed in u64 so a pair count above
    // 2^32 cannot wrap. `sub = broadcast(thread_x, 0) / width` is
    // subgroup-uniform (uniformity.rs: a broadcast with a subgroup-uniform
    // lane is subgroup-uniform), so `live`, `row` and the token loop stay
    // subgroup-uniform and the shuffle butterfly validates. The dispatcher
    // still refuses the grid above 2^32 - 1 by name.
    let (unit, live, lane, pair) = if packed {
        let pairs = kernel.bind(Expr::arith(
            ArithOp::WrapMul,
            u64_of(query_rows.clone()),
            u64_of(heads_e.clone()),
        ));
        let groups = kernel.bind(index(div(
            add(pairs.clone(), lit_u64(u64::from(per_group - 1))),
            lit_u64(u64::from(per_group)),
        )));
        let unit = kernel.bind(index(add(window_lane(0), group_x())));
        let end = kernel.bind(min(window_lane(1), groups));
        let sub = kernel.bind(div(
            subgroup_broadcast(thread_x(), lit_u32(0)),
            lit_u32(width),
        ));
        let pair = kernel.bind(Expr::arith(
            ArithOp::WrapAdd,
            Expr::arith(
                ArithOp::WrapMul,
                u64_of(unit.clone()),
                lit_u64(u64::from(per_group)),
            ),
            u64_of(sub),
        ));
        let live = kernel.bind(and(lt(unit.clone(), end), lt(pair.clone(), pairs)));
        (
            unit,
            live,
            kernel.bind(rem(thread_x(), lit_u32(width))),
            Some(pair),
        )
    } else {
        let units = kernel.bind(index(mul(query_rows.clone(), heads_e.clone())));
        let unit = kernel.bind(index(add(window_lane(0), group_x())));
        let end = kernel.bind(min(window_lane(1), units));
        let live = kernel.bind(lt(unit.clone(), end));
        (unit, live, kernel.bind(thread_x()), None)
    };
    let slots = u32::try_from(spec.head_dim.div_ceil(u64::from(width)))
        .map_err(|_| shape("an attention head wider than 2^32 - 1"))?;
    let whole = spec.head_dim.is_multiple_of(u64::from(width));
    let hd_u64 = || lit_u64(spec.head_dim);

    kernel.if_then(live, |b| {
        // Packed: the pair names the `(row, head)` unit; it is below `pairs`
        // under `live`, so the u64 division narrows to u32 exactly.
        let (row, head) = if let Some(pair) = &pair {
            (
                b.bind(index(div(pair.clone(), u64_of(heads_e.clone())))),
                b.bind(index(rem(pair.clone(), u64_of(heads_e.clone())))),
            )
        } else {
            (
                b.bind(div(unit.clone(), heads_e.clone())),
                b.bind(rem(unit.clone(), heads_e.clone())),
            )
        };
        let group = b.bind(div(head.clone(), lit_u32(q_per_kv)));
        let ring_mul = |a: Expr, c: Expr| Expr::arith(ArithOp::WrapMul, a, c);
        let ring_add = |a: Expr, c: Expr| Expr::arith(ArithOp::WrapAdd, a, c);
        // The tokens this row reads.
        // WHY: `position` (nonnegative i32 or u32) and `row` (`u32`) sum to at most
        // `2 * u32::MAX + 1 < 2^33 << 2^64`, so `WrapAdd` in `u64` cannot overflow.
        let token_end = if let Some((position, valid_len)) = &cursor_scalars {
            let causal_end = ring_add(
                ring_add(u64_of(position.clone()), u64_of(row.clone())),
                lit_u64(1),
            );
            convert(
                min(
                    min(causal_end, u64_of(valid_len.clone())),
                    u64_of(capacity.clone()),
                ),
                ScalarType::U32,
            )
        } else if let Some(cursor) = &cursor_buffer {
            let position = cursor.load(lit_u32(0));
            let valid_len = cursor.load(lit_u32(1));
            let invocation_rows = cursor.load(lit_u32(2));
            let causal_end = ring_add(ring_add(u64_of(position), u64_of(row.clone())), lit_u64(1));
            let bounded = convert(
                min(min(causal_end, u64_of(valid_len)), u64_of(capacity.clone())),
                ScalarType::U32,
            );
            let readable = and(
                lt(row.clone(), query_rows.clone()),
                lt(row.clone(), invocation_rows),
            );
            select(readable, bounded, lit_u32(0))
        } else {
            convert(
                min(
                    ring_add(u64_of(row.clone()), lit_u64(1)),
                    u64_of(capacity.clone()),
                ),
                ScalarType::U32,
            )
        };
        let token_end = b.bind(token_end);
        // Flat offsets, `u64`: the query row's first element, the KV head's
        // first element, and the (row, head) pair's output run. Each
        // multiplies in the ring word: the operands name element counts of
        // their tensors, so every product is an offset inside the buffer's
        // index domain, below 2^63, where the ring word is exact — and the
        // capability gate asks no wide carrier for it.
        // `head * query_rows + row` in 64 bits: a packed launch admits more
        // than 2^32 pairs, so the u32 product of the row and head counts
        // would wrap and read another head's row.
        let q_row = ring_add(
            ring_mul(u64_of(head.clone()), u64_of(query_rows.clone())),
            u64_of(row.clone()),
        );
        let q_base = b.bind(ring_mul(q_row, hd_u64()));
        let kv_base = b.bind(ring_mul(
            u64_of(group),
            ring_mul(u64_of(capacity.clone()), hd_u64()),
        ));
        let out_base = b.bind(match &pair {
            Some(pair) => ring_mul(u64_of(pair.clone()), hd_u64()),
            None => ring_mul(u64_of(unit.clone()), hd_u64()),
        });

        let m = b.var(ScalarType::F32, lit_f32(f32::NEG_INFINITY));
        let s = b.var(ScalarType::F32, lit_f32(0.0));
        let acc: Vec<_> = (0..slots)
            .map(|_| b.var(ScalarType::F32, lit_f32(0.0)))
            .collect();
        // This lane's output element of slot `i`; a ragged head clamps it in
        // range for the load and guards the store.
        // WHY: `lane < width <= 32` and `i * width < head_dim + width` (`head_dim <= 1024`),
        // so `lane + i * width` in `u64` cannot overflow; binding `slot_offsets` outside the
        // token loop avoids repeating offset additions and conversions inside `valid_len`.
        let element_u64 = |i: u32| {
            ring_add(
                u64_of(lane.clone()),
                lit_u64(u64::from(i) * u64::from(width)),
            )
        };
        let slot_offsets: Vec<_> = (0..slots)
            .map(|i| {
                b.bind(if whole {
                    element_u64(i)
                } else {
                    min(element_u64(i), lit_u64(spec.head_dim - 1))
                })
            })
            .collect();
        let slot_in_bounds: Vec<_> = if whole {
            Vec::new()
        } else {
            (0..slots)
                .map(|i| b.bind(lt(element_u64(i), hd_u64())))
                .collect()
        };
        // Packed: this lane's query slot loads, hoisted out of the token
        // loop. Lane `l` owns the dot's partial `l` (the elements
        // `l + i * width`, the `Defined(width)` partition), so the butterfly
        // below reproduces the fold's halving tree bit for bit: each partial
        // starts from +0.0 and adds its elements ascending, and a ragged
        // tail adds +0.0, which never changes a partial that started at +0.0.
        let q_slots: Vec<_> = slot_offsets
            .iter()
            .map(|offset| b.bind(qb.load(ring_add(q_base.clone(), offset.clone()))))
            .collect();

        b.for_serial(
            SerialLaw::StreamingSoftmax,
            lit_u32(0),
            token_end.clone(),
            |b, token| {
                let token_offset =
                    b.bind(ring_add(kv_base.clone(), ring_mul(u64_of(token), hd_u64())));
                let dot = if packed {
                    // The shuffle butterfly in the `Defined(width)` order:
                    // the per-lane partial sums its elements ascending from
                    // +0.0 (a ragged tail adds a masked zero), then lane
                    // pairs `l ^ step` combine, step `width / 2 .. 1` — the
                    // halving tree of `defined_fold`, on the lanes. The
                    // clamped loads are in bounds even where the select
                    // discards them.
                    let partial = b.var(ScalarType::F32, lit_f32(0.0));
                    for (i, (q, offset)) in q_slots.iter().zip(&slot_offsets).enumerate() {
                        let key = kb.load(ring_add(token_offset.clone(), offset.clone()));
                        let term = if whole {
                            mul(q.clone(), key)
                        } else {
                            select(slot_in_bounds[i].clone(), mul(q.clone(), key), lit_f32(0.0))
                        };
                        b.assign(partial, add(partial.get(), term));
                    }
                    let mut step = width / 2;
                    while step >= 1 {
                        let source = b.bind(bit_xor(lane.clone(), lit_u32(step)));
                        b.assign(
                            partial,
                            add(partial.get(), subgroup_shuffle(partial.get(), source)),
                        );
                        step /= 2;
                    }
                    partial.get()
                } else {
                    b.fold(
                        FoldOp::Sum,
                        ScalarType::F32,
                        FoldScope::Subgroup,
                        FoldOrder::defined(width),
                        Size::lit(spec.head_dim),
                        |d| {
                            // A fold element cannot host a fault: `q_base`,
                            // `token_offset` and `d` name elements of their
                            // tensors, inside the index domain, so each address
                            // sum stays below 2^63 and the ring word is exact.
                            mul(
                                qb.load(ring_add(q_base.clone(), u64_of(d.clone()))),
                                kb.load(ring_add(token_offset.clone(), u64_of(d))),
                            )
                        },
                    )
                };
                let score = b.bind(mul(dot, scale.clone()));
                let next = b.bind(select(gt(score.clone(), m.get()), score.clone(), m.get()));
                // While every score so far is `-inf`, the maximum is `-inf` and
                // `exp(-inf - -inf)` is NaN: rescale against zero instead, so
                // those tokens weigh nothing and a later finite score is not
                // poisoned.
                let shift = b.bind(select(
                    eq(next.clone(), lit_f32(f32::NEG_INFINITY)),
                    lit_f32(0.0),
                    next.clone(),
                ));
                let token_scale = b.bind(math1(MathFn::Exp, sub(score.clone(), shift.clone())));
                // Infinite maxima need the original recurrence: in particular,
                // exp(+inf - +inf) is NaN, not one.
                let rescale = or(
                    gt(score, m.get()),
                    or(
                        eq(m.get(), lit_f32(f32::NEG_INFINITY)),
                        eq(m.get(), lit_f32(f32::INFINITY)),
                    ),
                );
                b.if_else(
                    rescale,
                    |b| {
                        let old_scale = b.bind(math1(MathFn::Exp, sub(m.get(), shift)));
                        b.assign(s, add(mul(s.get(), old_scale.clone()), token_scale.clone()));
                        for (offset, acc) in slot_offsets.iter().zip(&acc) {
                            let value = vb.load(ring_add(token_offset.clone(), offset.clone()));
                            b.assign(
                                *acc,
                                add(
                                    mul(acc.get(), old_scale.clone()),
                                    mul(token_scale.clone(), value),
                                ),
                            );
                        }
                    },
                    |b| {
                        b.assign(s, add(s.get(), token_scale.clone()));
                        for (offset, acc) in slot_offsets.iter().zip(&acc) {
                            let value = vb.load(ring_add(token_offset.clone(), offset.clone()));
                            b.assign(*acc, add(acc.get(), mul(token_scale.clone(), value)));
                        }
                    },
                );
                b.assign(m, next);
            },
        );
        let reads_tokens = lt(lit_u32(0), token_end);
        let inv_s = b.bind(div(lit_f32(1.0), s.get()));
        for (i, acc) in acc.iter().enumerate() {
            let value = select(
                reads_tokens.clone(),
                mul(acc.get(), inv_s.clone()),
                lit_f32(0.0),
            );
            let slot = u32::try_from(i).unwrap_or(0);
            let target = out.at(ring_add(
                out_base.clone(),
                if whole {
                    slot_offsets[i].clone()
                } else {
                    element_u64(slot)
                },
            ));
            if whole {
                b.store(target, value);
            } else {
                b.if_then(slot_in_bounds[i].clone(), |b| {
                    b.store(target, value);
                });
            }
        }
    });

    let out_bytes = u64::from(spec.out.elem.size_bytes());
    let units_size = Size::Mul(
        Box::new(spec.query_rows.clone()),
        Box::new(Size::lit(u64::from(heads))),
    );
    let mut program = ProgramBuilder::new(&spec.name, target, tier);
    program.determinism(spec.determinism);
    program.stage(
        kernel.finish(),
        Launch::linear(
            Size::lit(u64::from(width) * u64::from(per_group)),
            if packed {
                Size::DivCeil(
                    Box::new(units_size.clone()),
                    Box::new(Size::lit(u64::from(per_group))),
                )
            } else {
                units_size.clone()
            },
        ),
    );
    program.span(StageSpan::SplitWorkgroups {
        range: UNIT_WINDOW.to_owned(),
        workgroups_per_unit: 1,
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer(spec.out.name.clone()),
            order: radix_kir::UnitOrder::Ascending,
            // A packed workgroup owns its `per_group` pairs' runs; a tail
            // workgroup's dead pairs write nothing and the ascending order
            // clips at `total_bytes`.
            bytes_per_unit: Size::lit(u64::from(per_group) * spec.head_dim * out_bytes),
            total_bytes: Size::Mul(
                Box::new(units_size),
                Box::new(Size::lit(spec.head_dim * out_bytes)),
            ),
        }],
        reads: Vec::new(),
    });
    Ok(program.build())
}
