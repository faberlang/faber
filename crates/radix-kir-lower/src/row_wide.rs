//! The very-wide row class: several workgroups per row, through the fold's
//! grid stage, with the order of every other class.
//!
//! # The order is the same
//!
//! Every class folds a row in [`ROW_FOLD_PARTIALS`] (128) partials: column
//! `i` joins partial `i mod 128`, each partial folds its columns ascending,
//! and a halving tree combines the partials. A wide row splits that tree
//! without changing a bit. With `W = 128 / subgroup width` slots, slot `s`
//! owns the partials `p` with `p mod W = s`: its columns are `s + W * j`, its
//! sub-partial is `j mod (128 / W)`, and the halving steps from 64 down to `W`
//! combine only partials of one slot, so each slot runs the plain halving tree
//! over its `128 / W` partials. After those steps `part[s]` for `s < W` is
//! slot `s`'s value, and the steps `W / 2` down to 1 are the halving tree over
//! the `W` slot values. A grid stage with `W` slots and a halving combine
//! states exactly this ([`radix_kir::fold`]); the slot folds are subgroup
//! folds of `128 / W` (the subgroup width) partials, and the slot values
//! combine in a `Defined(subgroup width)` fold whose empty partials hold the
//! identity (exact, so the bits are the plain fold's).
//!
//! Two differences from the plain order, both about *equal* values only:
//! the ordered operations break ties by slot-local columns, so a maximum can
//! differ from another class in the sign of a zero (no row formula reads the
//! sign of a zero); and a padded position past the row's end reads column 0,
//! a duplicate of an existing element.
//!
//! # The stages
//!
//! Each global synchronization is a stage boundary. Every stage is `W`
//! workgroups of one subgroup per row (a workgroup computes its slot's share
//! with a subgroup fold, so no barrier runs), and re-derives the statistics
//! of the stages before it by folding their `W` partials from scratch, so the
//! only data crossing a boundary is `rows * W` partials per statistic:
//!
//! * softmax: max, then the sum of `exp(x - max)`, then the write;
//! * causal softmax: the same, with columns above the diagonal masked; its
//!   write visits only columns below `min(width, q + 1)` and zero-fills the
//!   masked columns without loading them or evaluating `exp`;
//! * RMS norm: the sum of squares, then the write;
//! * layer norm: the sum, then the spread (sum of squared deviations), then
//!   the write.
//!
//! Rows are the partition axis as in the other classes: the `rows` window is
//! a range of workgroups, kept together `W` to a row.

use crate::LowerError;
use crate::row_stats::{
    Epsilon, ROW_FOLD_PARTIALS, ROW_WINDOW, RowKind, RowParam, RowStatSpec, computed,
    epsilon_literal, literal, loaded, min, nonzero, size_expr,
};
use radix_kir::build::expr::{
    add, convert, div, eq, index, le, lit_u32, lit_u64, lt, math1, mul, rem, select, sub, thread_x,
};
use radix_kir::build::{BufferRef, KernelBuilder, ProgramBuilder, ScratchRef};
use radix_kir::fold::{GridStage, HalvingTree, SlotOrder};
use radix_kir::ir::{ArithOp, CompareOp, MathFn};
use radix_kir::{
    Access, ClassPredicate, Expr, FoldOp, FoldOrder, FoldScope, KernelTier, Launch, OwnedWrite,
    Program, ScalarType, ScratchInit, Size, StageSpan, Target, TargetKind, WriteTarget,
};

/// Widths at or above this take the wide class. Provisional, and unmeasured:
/// it is set by measurement when the product's row calls move to these
/// programs, and today it admits only rows of a million columns or more.
pub const WIDE_MIN_WIDTH: u64 = 1 << 20;

/// The slots (workgroups) per row on `target`: the plain fold's partial count
/// over the subgroup width, so a slot's fold has exactly one partial per
/// lane.
///
/// # Errors
///
/// [`LowerError::Shape`] for a target that is not Metal, NVPTX or AMDGCN, or
/// whose subgroup width does not divide the partial count into at least two
/// slots.
pub fn slots_per_row(target: &Target) -> Result<u32, LowerError> {
    if !matches!(
        target.kind,
        TargetKind::Metal | TargetKind::Nvptx | TargetKind::Amdgcn(_)
    ) {
        return Err(LowerError::Shape {
            reason: "a wide row class on a target that is not a GPU with a SIMD subgroup",
            class: crate::RefusalClass::Impossible,
        });
    }
    let width = target.subgroup_width;
    if width == 0 || !ROW_FOLD_PARTIALS.is_multiple_of(width) || ROW_FOLD_PARTIALS / width < 2 {
        return Err(LowerError::Shape {
            reason: "a subgroup width that leaves fewer than two slots per wide row",
            class: crate::RefusalClass::Impossible,
        });
    }
    Ok(ROW_FOLD_PARTIALS / width)
}

/// What one stage kernel sees of the row operation.
struct Env {
    compute: ScalarType,
    simd: u32,
    slots: u32,
    input: BufferRef,
    input_ty: ScalarType,
    output: BufferRef,
    residual_rhs: Option<(BufferRef, ScalarType)>,
    residual_output: Option<BufferRef>,
    gamma: Option<(BufferRef, ScalarType)>,
    beta: Option<(BufferRef, ScalarType)>,
    mask: Option<(BufferRef, ScalarType)>,
    epsilon: Option<Expr>,
    width: Expr,
    row: Expr,
    base: Expr,
    slot: Expr,
    q: Option<Expr>,
    kind: RowKind,
}

impl Env {
    /// A byte-free element offset of the row: `base` is bound once per stage
    /// as the row times the width in the exact ring word. A fold element is
    /// one expression and cannot host a fault, and `row * width + column`
    /// names an element of the source's index domain, below 2^63, where the
    /// ring word is exact. The stores share it, because the same offset names
    /// the same element in both positions.
    fn flat(&self, column: Expr) -> Expr {
        Expr::arith(
            ArithOp::WrapAdd,
            self.base.clone(),
            convert(column, ScalarType::U64),
        )
    }

    /// `x[row, column]`, plus an optional fused residual add or masked-softmax mask.
    fn value(&self, column: Expr) -> Expr {
        let at = self.flat(column);
        let x = computed(self.input.load(at.clone()), self.input_ty, self.compute);
        let x = match &self.residual_rhs {
            Some((rhs, ty)) => add(x, computed(rhs.load(at.clone()), *ty, self.compute)),
            None => x,
        };
        match (&self.kind, &self.mask) {
            (RowKind::Softmax { mask: Some(count) }, Some((mask, ty))) => add(
                x,
                computed(mask.load(rem(at, lit_u64(*count))), *ty, self.compute),
            ),
            _ => x,
        }
    }

    fn open(&self, column: Expr) -> Expr {
        match &self.q {
            Some(q) => le(column, q.clone()),
            None => radix_kir::build::expr::lit_bool(true),
        }
    }

    fn lit(&self, value: f32) -> Expr {
        literal(value, self.compute)
    }

    fn defined(&self, grid: bool) -> FoldOrder {
        FoldOrder::Defined {
            partials: self.simd,
            tree: HalvingTree,
            grid: grid.then(|| GridStage {
                partials: Size::lit(u64::from(self.slots)),
                combine: SlotOrder::Halving,
            }),
        }
    }

    /// This slot's fold over its columns `slot + W * j`. A column past the
    /// row's end reads column 0 (a duplicate of an element) or, for a sum,
    /// contributes zero. Keep this traversal: its slot-local ascending
    /// columns preserve the ordered partials' law, independently of the
    /// coalesced output traversal in `write`.
    fn slot_fold(
        &self,
        k: &mut KernelBuilder,
        op: FoldOp,
        width: &Size,
        elem: &dyn Fn(Expr) -> Expr,
    ) -> Expr {
        let count = Size::DivCeil(
            Box::new(width.clone()),
            Box::new(Size::lit(u64::from(self.slots))),
        );
        k.fold(
            op,
            self.compute,
            FoldScope::Subgroup,
            self.defined(true),
            count,
            |j| {
                // The column product multiplies in the ring word: `slots`
                // is a literal and `j` a fold index, so the product names a
                // column of the row, inside the index domain, where the
                // ring word is exact — a fold element cannot host a fault,
                // and the capability gate asks no wide carrier for it.
                let column = index(add(
                    self.slot.clone(),
                    Expr::arith(ArithOp::WrapMul, lit_u32(self.slots), j),
                ));
                let valid = lt(column.clone(), self.width.clone());
                let at = select(valid.clone(), column, lit_u32(0));
                let e = elem(at);
                if op == FoldOp::Sum {
                    select(valid, e, self.lit(0.0))
                } else {
                    e
                }
            },
        )
    }

    /// The statistic of `scratch`'s `W` slot values for this row.
    fn combine(&self, k: &mut KernelBuilder, op: FoldOp, scratch: &ScratchRef) -> Expr {
        let base = index(mul(self.row.clone(), lit_u32(self.slots)));
        k.fold(
            op,
            self.compute,
            FoldScope::Subgroup,
            self.defined(false),
            Size::lit(u64::from(self.slots)),
            |t| scratch.load(index(add(base.clone(), t))),
        )
    }

    /// Lane 0 writes this slot's value.
    fn publish(&self, k: &mut KernelBuilder, scratch: &ScratchRef, value: &Expr) {
        let at = index(add(
            mul(self.row.clone(), lit_u32(self.slots)),
            self.slot.clone(),
        ));
        k.if_then(eq(thread_x(), lit_u32(0)), |k| {
            k.store(scratch.at(at.clone()), value.clone());
        });
    }

    /// Every lane writes this slot's coalesced columns of the output.
    fn write(&self, k: &mut KernelBuilder, y: &dyn Fn(Expr) -> Expr) {
        let m = self.slots * self.simd;
        let step = Size::lit(u64::from(m));
        let bound = self.q.as_ref().map_or_else(
            || self.width.clone(),
            |q| {
                min(
                    self.width.clone(),
                    index(Expr::arith(ArithOp::WrapAdd, q.clone(), lit_u32(1))),
                )
            },
        );
        let offset = index(add(mul(lit_u32(self.simd), self.slot.clone()), thread_x()));
        k.for_range(offset.clone(), bound.clone(), step.clone(), |k, column| {
            let value = y(column.clone());
            k.store(self.output.at(self.flat(column)), value);
        });
        if self.q.is_some() {
            let remainder = rem(bound.clone(), lit_u32(m));
            let offset_in_step = rem(
                Expr::arith(
                    ArithOp::WrapAdd,
                    offset.clone(),
                    Expr::arith(ArithOp::WrapSub, lit_u32(m), remainder),
                ),
                lit_u32(m),
            );
            // Clamping is equivalent to a from >= to loop, while keeping the
            // rounded start representable when width is near u32::MAX.
            let start = index(min(
                Expr::arith(
                    ArithOp::WrapAdd,
                    convert(bound.clone(), ScalarType::U64),
                    convert(offset_in_step, ScalarType::U64),
                ),
                convert(self.width.clone(), ScalarType::U64),
            ));
            k.for_range(start, self.width.clone(), step, |k, column| {
                k.store(self.output.at(self.flat(column)), self.lit(0.0));
            });
        }
    }

    /// Every lane writes this slot's coalesced columns of the normalized output
    /// and, when fused, the residual sum.
    fn write_with_residual(&self, k: &mut KernelBuilder, y: &dyn Fn(Expr, Expr) -> Expr) {
        let Some(res) = &self.residual_output else {
            self.write(k, &|column| y(column.clone(), self.value(column)));
            return;
        };
        let m = self.slots * self.simd;
        let step = Size::lit(u64::from(m));
        let offset = index(add(mul(lit_u32(self.simd), self.slot.clone()), thread_x()));
        k.for_range(offset, self.width.clone(), step, |k, column| {
            let x = self.value(column.clone());
            k.store(res.at(self.flat(column.clone())), x.clone());
            let value = y(column.clone(), x);
            k.store(self.output.at(self.flat(column)), value);
        });
    }
}

/// Build the wide class of `spec` for `target` at `tier`.
///
/// # Errors
///
/// [`LowerError::Shape`] for a parameter list that does not fit the kind and
/// for a target whose subgroup width leaves fewer than two slots.
#[allow(
    clippy::too_many_lines,
    reason = "one stage list per row operation, written once"
)]
pub fn build(spec: &RowStatSpec, target: &Target, tier: KernelTier) -> Result<Program, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let impossible = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Impossible,
    };
    let slots = slots_per_row(target)?;
    let simd = target.subgroup_width;
    let name = format!("{}.wide", spec.name);
    // The compute type: the widest operand value type.
    let mut compute = ScalarType::F32;
    for param in &spec.params {
        if let RowParam::Input(_, elem)
        | RowParam::ResidualRhs(_, elem)
        | RowParam::Gamma(_, elem)
        | RowParam::Beta(_, elem)
        | RowParam::Mask(_, elem)
        | RowParam::Epsilon(_, elem) = param
            && loaded(*elem)? == ScalarType::F64
        {
            compute = ScalarType::F64;
        }
    }
    let partial_bytes = u64::from(compute.size_bytes());
    let scratch_len = Size::Mul(
        Box::new(spec.rows.clone()),
        Box::new(Size::lit(u64::from(slots))),
    );
    let mut program = ProgramBuilder::new(&name, target, tier);
    program.determinism(spec.determinism);
    program.select(ClassPredicate::Compare {
        lhs: spec.width.clone(),
        op: CompareOp::Ge,
        rhs: Size::lit(WIDE_MIN_WIDTH),
    });
    let stats: Vec<&str> = match &spec.kind {
        RowKind::Softmax { .. } | RowKind::CausalSoftmax { .. } => vec!["max", "sum"],
        RowKind::RmsNorm => vec!["sumsq"],
        RowKind::LayerNorm { .. } => vec!["sum", "spread"],
    };
    let scratch: Vec<ScratchRef> = stats
        .iter()
        .map(|stat| program.scratch(stat, compute, scratch_len.clone(), ScratchInit::Undefined))
        .collect();
    let groups = scratch_len.clone();
    let owned_scratch = |stat: &str| OwnedWrite {
        target: WriteTarget::Scratch(stat.to_owned()),
        order: radix_kir::UnitOrder::Ascending,
        bytes_per_unit: Size::lit(u64::from(slots) * partial_bytes),
        total_bytes: Size::Mul(
            Box::new(Size::lit(partial_bytes)),
            Box::new(scratch_len.clone()),
        ),
    };
    // Every stage declares the same parameters, so the dispatcher binds one
    // argument set; `stage_kernel` runs `body` over the row and slot.
    let stage_kernel = |stage: &str,
                        writes_output: bool,
                        body: &dyn Fn(&mut KernelBuilder, &Env) -> Result<(), LowerError>|
     -> Result<radix_kir::Kernel, LowerError> {
        let mut k = KernelBuilder::new(&format!("{name}.{stage}"));
        let (mut input, mut output, mut gamma, mut beta, mut mask) = (None, None, None, None, None);
        let (mut residual_rhs, mut residual_output) = (None, None);
        let mut epsilon_scalar = None;
        for param in &spec.params {
            match param {
                RowParam::Input(n, elem) => {
                    input = Some((k.buffer(n, *elem, Access::Read), *elem));
                }
                RowParam::Output(n, elem) => {
                    loaded(*elem)?;
                    // Only the writing stage declares the output written: a
                    // split owns every buffer a stage may write.
                    let access = if writes_output {
                        Access::Write
                    } else {
                        Access::Read
                    };
                    output = Some((k.buffer(n, *elem, access), n.clone(), *elem));
                }
                RowParam::Gamma(n, elem) => gamma = Some((k.buffer(n, *elem, Access::Read), *elem)),
                RowParam::Beta(n, elem) => beta = Some((k.buffer(n, *elem, Access::Read), *elem)),
                RowParam::Mask(n, elem) => mask = Some((k.buffer(n, *elem, Access::Read), *elem)),
                RowParam::Epsilon(n, elem) => {
                    if *elem == ScalarType::Bf16 {
                        return Err(impossible("a bf16 epsilon scalar (bf16 is storage only)"));
                    }
                    epsilon_scalar = Some((k.scalar(n, *elem), *elem));
                }
                RowParam::ResidualRhs(n, elem) => {
                    if residual_rhs.is_some() {
                        return Err(shape("duplicate residual rhs parameter"));
                    }
                    residual_rhs = Some((k.buffer(n, *elem, Access::Read), *elem));
                }
                RowParam::ResidualOutput(n, elem) => {
                    if residual_output.is_some() {
                        return Err(shape("duplicate residual output parameter"));
                    }
                    loaded(*elem)?;
                    let access = if writes_output {
                        Access::Write
                    } else {
                        Access::Read
                    };
                    residual_output = Some(k.buffer(n, *elem, access));
                }
                RowParam::Extent { buffer, axis } => {
                    k.extent(buffer, *axis);
                }
            }
        }
        let (input, input_elem) = input.ok_or(shape("no input parameter"))?;
        let (output, _, _) = output.ok_or(shape("no output parameter"))?;
        if residual_rhs.is_some() != residual_output.is_some() {
            return Err(shape("residual add requires both rhs and residual output"));
        }
        if residual_rhs.is_some()
            && !matches!(spec.kind, RowKind::RmsNorm | RowKind::LayerNorm { .. })
        {
            return Err(shape("residual add is only supported for normalizations"));
        }
        let widen = |operand: Option<(BufferRef, ScalarType)>| {
            operand
                .map(|(buffer, elem)| loaded(elem).map(|ty| (buffer, ty)))
                .transpose()
        };
        let epsilon = match (&spec.kind, spec.epsilon, epsilon_scalar) {
            (RowKind::RmsNorm | RowKind::LayerNorm { .. }, Some(Epsilon::Literal(value)), None) => {
                Some(epsilon_literal(value, compute))
            }
            (
                RowKind::RmsNorm | RowKind::LayerNorm { .. },
                Some(Epsilon::Dynamic),
                Some((scalar, elem)),
            ) => Some(computed(scalar, loaded(elem)?, compute)),
            (RowKind::Softmax { .. } | RowKind::CausalSoftmax { .. }, None, None) => None,
            _ => return Err(shape("the epsilon does not match the operation")),
        };
        match &spec.kind {
            RowKind::Softmax { mask: count } if count.is_some() != mask.is_some() => {
                return Err(shape("the mask operand does not match the plan"));
            }
            RowKind::Softmax { mask: Some(0) } => {
                return Err(impossible("a softmax mask of no elements"));
            }
            RowKind::RmsNorm if gamma.is_none() || beta.is_some() => {
                return Err(shape("RMS norm takes gamma and no beta"));
            }
            RowKind::LayerNorm {
                gamma: has_gamma,
                beta: has_beta,
            } if *has_gamma != gamma.is_some() || *has_beta != beta.is_some() => {
                return Err(shape("the affine operands do not match the plan"));
            }
            RowKind::Softmax { .. } | RowKind::CausalSoftmax { .. }
                if gamma.is_some() || beta.is_some() =>
            {
                return Err(shape("softmax takes no affine operands"));
            }
            _ => {}
        }
        let window = k.range(ROW_WINDOW);
        let rows = size_expr(&mut k, &spec.rows)?;
        let width = size_expr(&mut k, &spec.width)?;
        let matrix_rows = match &spec.kind {
            RowKind::CausalSoftmax { matrix_rows } => {
                Some(nonzero(size_expr(&mut k, matrix_rows)?))
            }
            _ => None,
        };
        let lane = |n| Expr::Extract {
            vector: Box::new(window.clone()),
            lane: n,
        };
        let total = k.bind(index(mul(rows.clone(), lit_u32(slots))));
        let g = k.bind(index(add(lane(0), radix_kir::build::expr::group_x())));
        let end = k.bind(min(lane(1), total));
        let live = k.bind(lt(g.clone(), end));
        let row = k.bind(div(g.clone(), lit_u32(slots)));
        let base = k.bind(Expr::arith(
            ArithOp::WrapMul,
            convert(row.clone(), ScalarType::U64),
            convert(width.clone(), ScalarType::U64),
        ));
        let slot = k.bind(rem(g, lit_u32(slots)));
        let q = matrix_rows.map(|m| k.bind(rem(row.clone(), m)));
        let env = Env {
            compute,
            simd,
            slots,
            input,
            input_ty: loaded(input_elem)?,
            output,
            residual_rhs: widen(residual_rhs)?,
            residual_output,
            gamma: widen(gamma)?,
            beta: widen(beta)?,
            mask: widen(mask)?,
            epsilon,
            width,
            row,
            base,
            slot,
            q,
            kind: spec.kind.clone(),
        };
        let mut result = Ok(());
        k.if_then(live, |k| {
            // Rows of no columns have nothing to fold or write.
            k.if_then(lt(lit_u32(0), env.width.clone()), |k| {
                result = body(k, &env);
            });
        });
        result?;
        Ok(k.finish())
    };
    let width = spec.width.clone();
    let mut stages: Vec<(String, radix_kir::Kernel, Vec<OwnedWrite>)> = Vec::new();
    let mut add_stage = |stage: &str, kernel: radix_kir::Kernel, owned: OwnedWrite| {
        stages.push((stage.to_owned(), kernel, vec![owned]));
    };
    let output_writes = || -> Result<Vec<OwnedWrite>, LowerError> {
        let mut owned = vec![output_write(spec, &program_output(spec)?)];
        if let Some(residual) = program_residual_output(spec) {
            owned.push(output_write(spec, &residual));
        }
        Ok(owned)
    };
    match &spec.kind {
        RowKind::Softmax { .. } | RowKind::CausalSoftmax { .. } => {
            let (pmax, psum) = (&scratch[0], &scratch[1]);
            let masked = |env: &Env, c: Expr| {
                if env.q.is_some() {
                    select(
                        env.open(c.clone()),
                        env.value(c),
                        env.lit(f32::NEG_INFINITY),
                    )
                } else {
                    env.value(c)
                }
            };
            let shifted =
                |env: &Env, m: &Expr, c: Expr| math1(MathFn::Exp, sub(env.value(c), m.clone()));
            add_stage(
                "max",
                stage_kernel("max", false, &|k, env| {
                    let part = env.slot_fold(k, FoldOp::Max, &width, &|c| masked(env, c));
                    env.publish(k, pmax, &part);
                    Ok(())
                })?,
                owned_scratch("max"),
            );
            add_stage(
                "sum",
                stage_kernel("sum", false, &|k, env| {
                    let m = env.combine(k, FoldOp::Max, pmax);
                    let part = env.slot_fold(k, FoldOp::Sum, &width, &|c| {
                        if env.q.is_some() {
                            select(env.open(c.clone()), shifted(env, &m, c), env.lit(0.0))
                        } else {
                            shifted(env, &m, c)
                        }
                    });
                    env.publish(k, psum, &part);
                    Ok(())
                })?,
                owned_scratch("sum"),
            );
            add_stage(
                "write",
                stage_kernel("write", true, &|k, env| {
                    let m = env.combine(k, FoldOp::Max, pmax);
                    let s = env.combine(k, FoldOp::Sum, psum);
                    let inv_s = k.bind(div(env.lit(1.0), s));
                    env.write(k, &|c| mul(shifted(env, &m, c), inv_s.clone()));
                    Ok(())
                })?,
                output_write(spec, &program_output(spec)?),
            );
        }
        RowKind::RmsNorm => {
            let psumsq = &scratch[0];
            add_stage(
                "sumsq",
                stage_kernel("sumsq", false, &|k, env| {
                    let part = env.slot_fold(k, FoldOp::Sum, &width, &|c| {
                        mul(env.value(c.clone()), env.value(c))
                    });
                    env.publish(k, psumsq, &part);
                    Ok(())
                })?,
                owned_scratch("sumsq"),
            );
            stages.push((
                "write".to_owned(),
                stage_kernel("write", true, &|k, env| {
                    let total = env.combine(k, FoldOp::Sum, psumsq);
                    let mean = k.bind(div(total, convert(env.width.clone(), env.compute)));
                    let eps = env.epsilon.clone().unwrap_or_else(|| env.lit(0.0));
                    let scale = k.bind(div(env.lit(1.0), math1(MathFn::Sqrt, add(mean, eps))));
                    env.write_with_residual(k, &|c, x| {
                        let g = env.gamma.as_ref().map_or_else(
                            || env.lit(1.0),
                            |(buffer, ty)| computed(buffer.load(c), *ty, env.compute),
                        );
                        mul(mul(x, scale.clone()), g)
                    });
                    Ok(())
                })?,
                output_writes()?,
            ));
        }
        RowKind::LayerNorm { .. } => {
            let (psum, pspread) = (&scratch[0], &scratch[1]);
            add_stage(
                "sum",
                stage_kernel("sum", false, &|k, env| {
                    let part = env.slot_fold(k, FoldOp::Sum, &width, &|c| env.value(c));
                    env.publish(k, psum, &part);
                    Ok(())
                })?,
                owned_scratch("sum"),
            );
            add_stage(
                "spread",
                stage_kernel("spread", false, &|k, env| {
                    let total = env.combine(k, FoldOp::Sum, psum);
                    let mean = k.bind(div(total, convert(env.width.clone(), env.compute)));
                    let part = env.slot_fold(k, FoldOp::Sum, &width, &|c| {
                        let d = sub(env.value(c), mean.clone());
                        mul(d.clone(), d)
                    });
                    env.publish(k, pspread, &part);
                    Ok(())
                })?,
                owned_scratch("spread"),
            );
            stages.push((
                "write".to_owned(),
                stage_kernel("write", true, &|k, env| {
                    let total = env.combine(k, FoldOp::Sum, psum);
                    let mean = k.bind(div(total, convert(env.width.clone(), env.compute)));
                    let spread = env.combine(k, FoldOp::Sum, pspread);
                    let var = k.bind(div(spread, convert(env.width.clone(), env.compute)));
                    let eps = env.epsilon.clone().unwrap_or_else(|| env.lit(0.0));
                    let scale = k.bind(div(env.lit(1.0), math1(MathFn::Sqrt, add(var, eps))));
                    env.write_with_residual(k, &|c, x| {
                        let mut y = mul(sub(x, mean.clone()), scale.clone());
                        if let Some((g, ty)) = &env.gamma {
                            y = mul(y, computed(g.load(c.clone()), *ty, env.compute));
                        }
                        if let Some((b, ty)) = &env.beta {
                            y = add(y, computed(b.load(c), *ty, env.compute));
                        }
                        y
                    });
                    Ok(())
                })?,
                output_writes()?,
            ));
        }
    }
    for (_, kernel, owned) in stages {
        program.stage(
            kernel,
            Launch::linear(Size::lit(u64::from(simd)), groups.clone()),
        );
        program.span(StageSpan::SplitWorkgroups {
            range: ROW_WINDOW.to_owned(),
            workgroups_per_unit: slots,
            owned,
            reads: Vec::new(),
        });
    }
    Ok(program.build())
}

/// The output parameter's name and element type.
fn program_output(spec: &RowStatSpec) -> Result<(String, ScalarType), LowerError> {
    spec.params
        .iter()
        .find_map(|param| match param {
            RowParam::Output(name, elem) => Some((name.clone(), *elem)),
            _ => None,
        })
        .ok_or(LowerError::Shape {
            reason: "no output parameter",
            class: crate::RefusalClass::Internal,
        })
}

/// The residual output parameter's name and element type, if fused.
fn program_residual_output(spec: &RowStatSpec) -> Option<(String, ScalarType)> {
    spec.params.iter().find_map(|param| match param {
        RowParam::ResidualOutput(name, elem) => Some((name.clone(), *elem)),
        _ => None,
    })
}

/// What the writing stage owns: each row's output, `W` workgroups to a row.
fn output_write(spec: &RowStatSpec, output: &(String, ScalarType)) -> OwnedWrite {
    let bytes = u64::from(output.1.size_bytes());
    OwnedWrite {
        target: WriteTarget::Buffer(output.0.clone()),
        order: radix_kir::UnitOrder::Ascending,
        bytes_per_unit: Size::Mul(Box::new(Size::lit(bytes)), Box::new(spec.width.clone())),
        total_bytes: Size::Mul(
            Box::new(Size::Mul(
                Box::new(Size::lit(bytes)),
                Box::new(spec.rows.clone()),
            )),
            Box::new(spec.width.clone()),
        ),
    }
}
