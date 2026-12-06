//! Standalone integer-target cross-entropy builders.
//!
//! These building blocks are not connected to language or MIR dispatch.

use crate::{LowerError, RefusalClass};
use radix_kir::build::expr::{
    add, and, convert, eq, ge, group_x, gt, le, lit_f32, lit_i32, lit_u32, lit_u64, lt, math1, mul,
    ne, or, select, sub,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::MathFn;
use radix_kir::{
    Access, Determinism, FAULT_FATAL_ARITHMETIC, FAULT_FATAL_BOUNDS,
    FAULT_FATAL_CROSS_ENTROPY_ZERO_WEIGHT, KernelTier, Launch, Program, ScalarType, SerialLaw,
    Size, SpanReason, StageSpan, Target,
};

/// Validate supplied row weights before any logits or IDs are accessed.
/// The output contains a copy of each valid weight, or implicit unit weights.
/// This standalone stage does not compute the normalization or loss.
pub fn build_validated_weights(
    rows: u32,
    weighted: bool,
    target: &Target,
) -> Result<Program, LowerError> {
    if rows == 0 || u64::from(rows) > target.max_grid[0] || target.max_workgroup < 1 {
        return Err(LowerError::Shape {
            reason: "invalid integer cross-entropy weight dimensions",
            class: RefusalClass::Impossible,
        });
    }
    let mut k = KernelBuilder::new("crux_entropia_int.weights");
    let weights = weighted.then(|| k.buffer("weights", ScalarType::F32, Access::Read));
    let output = k.buffer("output", ScalarType::F32, Access::Write);
    let row = group_x();
    let weight = k.bind(weights.map_or_else(|| lit_f32(1.0), |w| w.load(row.clone())));
    let invalid = or(
        ne(weight.clone(), weight.clone()),
        or(
            lt(weight.clone(), lit_f32(0.0)),
            gt(weight.clone(), lit_f32(f32::MAX)),
        ),
    );
    k.if_else(
        invalid,
        |k| k.fault(FAULT_FATAL_ARITHMETIC, None),
        |k| k.store(output.at(row), weight),
    );
    let mut p = ProgramBuilder::new("crux_entropia_int.weights", target, KernelTier::Default);
    p.determinism(Determinism::Bounded);
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(1), Size::lit(u64::from(rows))),
    );
    p.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    Ok(p.build())
}

/// Build one online-softmax integer-target loss per row. IDs outside
/// `[0, width)` fault; the output is a vector, not a reduced loss.
pub fn build_row_losses(
    rows: u32,
    width: u32,
    id_type: ScalarType,
    target: &Target,
) -> Result<Program, LowerError> {
    build_rows(rows, width, id_type, target, false)
}

/// Build overflow-safe row statistics for a subsequent weighted reduction.
/// The outputs are half of the max-to-target difference and log of the
/// online softmax denominator; neither is a complete row loss. `output` holds
/// half-deltas and `log_s` holds log denominators, both with one element per
/// row. All rows are read and validated: this helper does not support masking.
pub fn build_row_statistics(
    rows: u32,
    width: u32,
    id_type: ScalarType,
    target: &Target,
) -> Result<Program, LowerError> {
    build_rows(rows, width, id_type, target, true)
}

fn build_rows(
    rows: u32,
    width: u32,
    id_type: ScalarType,
    target: &Target,
    statistics: bool,
) -> Result<Program, LowerError> {
    if rows == 0
        || width == 0
        || u64::from(rows) > target.max_grid[0]
        || u64::from(rows) * u64::from(width) > i64::MAX as u64
        || target.max_workgroup < 1
        || !matches!(id_type, ScalarType::I32 | ScalarType::U32)
    {
        return Err(LowerError::Shape {
            reason: "invalid integer cross-entropy row dimensions or ID type",
            class: RefusalClass::Impossible,
        });
    }
    let mut k = KernelBuilder::new("crux_entropia_int.rows");
    let logits = k.buffer("logits", ScalarType::F32, Access::Read);
    let ids = k.buffer("ids", id_type, Access::Read);
    let output = k.buffer("output", ScalarType::F32, Access::Write);
    let log_s = if statistics {
        Some(k.buffer("log_s", ScalarType::F32, Access::Write))
    } else {
        None
    };
    let row = group_x();
    let raw_id = k.bind(ids.load(row.clone()));
    let id = k.bind(convert(raw_id.clone(), ScalarType::I64));
    let invalid = or(
        lt(id.clone(), convert(lit_i32(0), ScalarType::I64)),
        ge(id.clone(), convert(lit_u32(width), ScalarType::I64)),
    );
    k.if_else(
        invalid,
        |k| k.fault(FAULT_FATAL_BOUNDS, None),
        |k| {
            let base = k.bind(mul(
                convert(row.clone(), ScalarType::U64),
                lit_u64(u64::from(width)),
            ));
            let m = k.var(ScalarType::F32, lit_f32(f32::NEG_INFINITY));
            let s = k.var(ScalarType::F32, lit_f32(0.0));
            let chosen = k.var(ScalarType::F32, lit_f32(0.0));
            k.for_serial(
                SerialLaw::StreamingSoftmax,
                lit_u32(0),
                lit_u32(width),
                |k, col| {
                    let x = k.bind(
                        logits.load(add(base.clone(), convert(col.clone(), ScalarType::U64))),
                    );
                    k.assign(
                        chosen,
                        select(
                            eq(convert(col, ScalarType::I64), id.clone()),
                            x.clone(),
                            chosen.get(),
                        ),
                    );
                    let next = k.bind(select(gt(x.clone(), m.get()), x.clone(), m.get()));
                    let shift = k.bind(select(
                        eq(next.clone(), lit_f32(f32::NEG_INFINITY)),
                        lit_f32(0.0),
                        next.clone(),
                    ));
                    k.assign(
                        s,
                        add(
                            mul(s.get(), math1(MathFn::Exp, sub(m.get(), shift.clone()))),
                            math1(MathFn::Exp, sub(x, shift)),
                        ),
                    );
                    k.assign(m, next);
                },
            );
            if let Some(log_s) = &log_s {
                k.store(
                    output.at(row.clone()),
                    sub(mul(lit_f32(0.5), m.get()), mul(lit_f32(0.5), chosen.get())),
                );
                k.store(log_s.at(row), math1(MathFn::Log, s.get()));
            } else {
                k.store(
                    output.at(row),
                    add(sub(m.get(), chosen.get()), math1(MathFn::Log, s.get())),
                );
            }
        },
    );
    let mut p = ProgramBuilder::new("crux_entropia_int.rows", target, KernelTier::Default);
    p.determinism(Determinism::Bounded);
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(1), Size::lit(u64::from(rows))),
    );
    p.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    Ok(p.build())
}

/// An ordered buffer binding for the fused integer loss or its VJP.
/// Names identify the corresponding MIR resources; ordering determines the
/// physical kernel argument order. Names must remain distinct after the GPU
/// printers replace non-ASCII-identifier characters with underscores.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntegerCrossEntropyParam {
    Logits(String),
    Ids(String),
    Weights(String),
    Upstream(String),
    Output(String),
}

/// Build a weighted mean integer-target cross-entropy. `output` is a scalar;
/// when `weighted` is false each row has unit weight. An empty or zero-weight
/// batch and a non-finite, negative, or overflowing total weight fault.
pub fn build(
    rows: u32,
    width: u32,
    id_type: ScalarType,
    weighted: bool,
    target: &Target,
) -> Result<Program, LowerError> {
    let mut params = vec![
        IntegerCrossEntropyParam::Logits("logits".into()),
        IntegerCrossEntropyParam::Ids("ids".into()),
    ];
    if weighted {
        params.push(IntegerCrossEntropyParam::Weights("weights".into()));
    }
    params.push(IntegerCrossEntropyParam::Output("output".into()));
    build_bound(rows, width, id_type, &params, target)
}

/// Build the primal with explicitly named buffers in physical argument order.
/// Exactly one logits, IDs, and output binding is required; weights are optional.
pub fn build_bound(
    rows: u32,
    width: u32,
    id_type: ScalarType,
    params: &[IntegerCrossEntropyParam],
    target: &Target,
) -> Result<Program, LowerError> {
    build_fused(rows, width, id_type, params, target, false)
}

/// Build the VJP of the weighted mean. `upstream` is a scalar and `output`
/// has the same shape as `logits`. Masked rows are written as exact zeros.
pub fn build_vjp(
    rows: u32,
    width: u32,
    id_type: ScalarType,
    weighted: bool,
    target: &Target,
) -> Result<Program, LowerError> {
    let mut params = vec![
        IntegerCrossEntropyParam::Logits("logits".into()),
        IntegerCrossEntropyParam::Ids("ids".into()),
    ];
    if weighted {
        params.push(IntegerCrossEntropyParam::Weights("weights".into()));
    }
    params.push(IntegerCrossEntropyParam::Upstream("upstream".into()));
    params.push(IntegerCrossEntropyParam::Output("output".into()));
    build_vjp_bound(rows, width, id_type, &params, target)
}

/// Build the VJP with explicitly named buffers in physical argument order.
/// Its bindings are those of the primal plus exactly one upstream cotangent.
pub fn build_vjp_bound(
    rows: u32,
    width: u32,
    id_type: ScalarType,
    params: &[IntegerCrossEntropyParam],
    target: &Target,
) -> Result<Program, LowerError> {
    build_fused(rows, width, id_type, params, target, true)
}

fn build_fused(
    rows: u32,
    width: u32,
    id_type: ScalarType,
    params: &[IntegerCrossEntropyParam],
    target: &Target,
    vjp: bool,
) -> Result<Program, LowerError> {
    use radix_kir::build::expr::div;
    // Zero classes do not refuse here: every active row's ID is then out of
    // range, and all-zero weights report a zero total before any ID is read.
    if u64::from(rows) * u64::from(width) > i64::MAX as u64
        || target.max_grid[0] < 1
        || target.max_workgroup < 1
        || !matches!(id_type, ScalarType::I32 | ScalarType::U32)
    {
        return Err(LowerError::Shape {
            reason: "invalid integer cross-entropy dimensions or ID type",
            class: RefusalClass::Impossible,
        });
    }
    let mut k = KernelBuilder::new(if vjp {
        "crux_entropia_int.vjp"
    } else {
        "crux_entropia_int.mean"
    });
    let mut logits = None;
    let mut ids = None;
    let mut weights = None;
    let mut upstream = None;
    let mut output = None;
    let mut names = std::collections::HashSet::new();
    let bad_bindings = || LowerError::Shape {
        reason: "invalid integer cross-entropy buffer bindings",
        class: RefusalClass::Impossible,
    };
    for param in params {
        let (name, slot, ty, access) = match param {
            IntegerCrossEntropyParam::Logits(name) => {
                (name, &mut logits, ScalarType::F32, Access::Read)
            }
            IntegerCrossEntropyParam::Ids(name) => (name, &mut ids, id_type, Access::Read),
            IntegerCrossEntropyParam::Weights(name) => {
                (name, &mut weights, ScalarType::F32, Access::Read)
            }
            IntegerCrossEntropyParam::Upstream(name) if vjp => {
                (name, &mut upstream, ScalarType::F32, Access::Read)
            }
            IntegerCrossEntropyParam::Upstream(_) => return Err(bad_bindings()),
            IntegerCrossEntropyParam::Output(name) => {
                (name, &mut output, ScalarType::F32, Access::Write)
            }
        };
        // Metal and LLVM sanitize parameter names the same way. Distinct KIR
        // names that become the same device identifier cannot be bound safely.
        let device_name: String = name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        if name.is_empty() || !names.insert(device_name) || slot.is_some() {
            return Err(bad_bindings());
        }
        *slot = Some(k.buffer(name, ty, access));
    }
    let logits = logits.ok_or_else(bad_bindings)?;
    let ids = ids.ok_or_else(bad_bindings)?;
    let output = output.ok_or_else(bad_bindings)?;
    if vjp && upstream.is_none() {
        return Err(bad_bindings());
    }
    let total = k.var(ScalarType::F32, lit_f32(0.0));
    let bad_weight = k.var(ScalarType::U32, lit_u32(0));
    k.for_range(lit_u32(0), lit_u32(rows), Size::lit(1), |k, row| {
        let w = k.bind(
            weights
                .as_ref()
                .map_or_else(|| lit_f32(1.0), |w| w.load(row)),
        );
        let invalid = or(
            ne(w.clone(), w.clone()),
            or(
                lt(w.clone(), lit_f32(0.0)),
                gt(w.clone(), sub(lit_f32(f32::MAX), total.get())),
            ),
        );
        k.if_else(
            invalid,
            |k| k.assign(bad_weight, lit_u32(1)),
            |k| k.assign(total, add(total.get(), w)),
        );
    });
    k.if_else(
        ne(bad_weight.get(), lit_u32(0)),
        |k| k.fault(FAULT_FATAL_ARITHMETIC, None),
        |_| {},
    );
    k.if_else(
        eq(total.get(), lit_f32(0.0)),
        |k| k.fault(FAULT_FATAL_CROSS_ENTROPY_ZERO_WEIGHT, None),
        |k| {
            let loss = k.var(ScalarType::F32, lit_f32(0.0));
            k.for_range(lit_u32(0), lit_u32(rows), Size::lit(1), |k, row| {
                let w = k.bind(
                    weights
                        .as_ref()
                        .map_or_else(|| lit_f32(1.0), |w| w.load(row.clone())),
                );
                let base = k.bind(mul(
                    convert(row.clone(), ScalarType::U64),
                    lit_u64(u64::from(width)),
                ));
                k.if_else(
                    eq(w.clone(), lit_f32(0.0)),
                    |k| {
                        if vjp {
                            k.for_range(lit_u32(0), lit_u32(width), Size::lit(1), |k, col| {
                                k.store(
                                    output.at(add(base.clone(), convert(col, ScalarType::U64))),
                                    lit_f32(0.0),
                                );
                            });
                        }
                    },
                    |k| {
                        let id = k.bind(convert(ids.load(row.clone()), ScalarType::I64));
                        let invalid = or(
                            lt(id.clone(), convert(lit_i32(0), ScalarType::I64)),
                            ge(id.clone(), convert(lit_u32(width), ScalarType::I64)),
                        );
                        k.if_else(
                            invalid,
                            |k| k.fault(FAULT_FATAL_BOUNDS, None),
                            |k| {
                                let m = k.var(ScalarType::F32, lit_f32(f32::NEG_INFINITY));
                                let s = k.var(ScalarType::F32, lit_f32(0.0));
                                // Accumulate non-target exponentials separately: subtracting
                                // the target probability from one loses small gradients.
                                let other = k.var(ScalarType::F32, lit_f32(0.0));
                                let chosen = k.var(ScalarType::F32, lit_f32(0.0));
                                k.for_serial(
                                    SerialLaw::StreamingSoftmax,
                                    lit_u32(0),
                                    lit_u32(width),
                                    |k, col| {
                                        let x = k.bind(logits.load(add(
                                            base.clone(),
                                            convert(col.clone(), ScalarType::U64),
                                        )));
                                        let is_target =
                                            eq(convert(col, ScalarType::I64), id.clone());
                                        k.assign(
                                            chosen,
                                            select(is_target.clone(), x.clone(), chosen.get()),
                                        );
                                        let next = k.bind(select(
                                            gt(x.clone(), m.get()),
                                            x.clone(),
                                            m.get(),
                                        ));
                                        let shift = k.bind(select(
                                            eq(next.clone(), lit_f32(f32::NEG_INFINITY)),
                                            lit_f32(0.0),
                                            next.clone(),
                                        ));
                                        let rescale =
                                            k.bind(math1(MathFn::Exp, sub(m.get(), shift.clone())));
                                        let exp_x = k.bind(math1(MathFn::Exp, sub(x, shift)));
                                        k.assign(
                                            other,
                                            add(
                                                mul(other.get(), rescale.clone()),
                                                select(is_target, lit_f32(0.0), exp_x.clone()),
                                            ),
                                        );
                                        k.assign(s, add(mul(s.get(), rescale), exp_x));
                                        k.assign(m, next);
                                    },
                                );
                                let scale = k.bind(div(w.clone(), total.get()));
                                if let Some(upstream) = &upstream {
                                    let upstream = upstream.load(lit_u32(0));
                                    k.for_range(
                                        lit_u32(0),
                                        lit_u32(width),
                                        Size::lit(1),
                                        |k, col| {
                                            let offset = add(
                                                base.clone(),
                                                convert(col.clone(), ScalarType::U64),
                                            );
                                            let exponential = math1(
                                                MathFn::Exp,
                                                sub(logits.load(offset.clone()), m.get()),
                                            );
                                            let numerator = k.bind(select(
                                                eq(convert(col, ScalarType::I64), id.clone()),
                                                sub(lit_f32(0.0), other.get()),
                                                exponential,
                                            ));
                                            // When the numerator is at most one, apply
                                            // upstream before dividing by the softmax sum.
                                            // Otherwise a tiny probability can underflow
                                            // even though its final cotangent is representable.
                                            // For larger numerators, divide first to avoid
                                            // overflowing a finite upstream cotangent.
                                            let scaled = select(
                                                and(
                                                    le(
                                                        math1(MathFn::Abs, numerator.clone()),
                                                        lit_f32(1.0),
                                                    ),
                                                    ge(s.get(), lit_f32(1.0)),
                                                ),
                                                div(
                                                    mul(numerator.clone(), upstream.clone()),
                                                    s.get(),
                                                ),
                                                mul(div(numerator, s.get()), upstream),
                                            );
                                            // Applying the upstream gradient before the
                                            // weight normalization keeps a representable
                                            // gradient when w / total underflows.
                                            let contribution = select(
                                                and(
                                                    le(w.clone(), lit_f32(1.0)),
                                                    ge(total.get(), lit_f32(1.0)),
                                                ),
                                                div(mul(scaled.clone(), w.clone()), total.get()),
                                                mul(scaled, scale.clone()),
                                            );
                                            k.store(output.at(offset), contribution);
                                        },
                                    );
                                } else {
                                    let half_delta = sub(
                                        mul(lit_f32(0.5), m.get()),
                                        mul(lit_f32(0.5), chosen.get()),
                                    );
                                    // Multiplying by a small weight first preserves losses when
                                    // w / total underflows. This order cannot overflow when
                                    // w <= 1; for total < 1 normalization is safe instead.
                                    let weighted = |value: radix_kir::ir::Expr| {
                                        select(
                                            and(
                                                le(w.clone(), lit_f32(1.0)),
                                                ge(total.get(), lit_f32(1.0)),
                                            ),
                                            div(mul(value.clone(), w.clone()), total.get()),
                                            mul(value, scale.clone()),
                                        )
                                    };
                                    // log(1 + x) loses precision for tiny x in f32.
                                    // When the target is a maximum, other is precisely x;
                                    // the fourth-order truncation has relative error
                                    // below 2.1e-9 for 0 <= x < 0.01, before f32 rounding.
                                    let log_denom = select(
                                        and(
                                            eq(m.get(), chosen.get()),
                                            lt(other.get(), lit_f32(0.01)),
                                        ),
                                        mul(
                                            other.get(),
                                            add(
                                                lit_f32(1.0),
                                                mul(
                                                    other.get(),
                                                    add(
                                                        lit_f32(-0.5),
                                                        mul(
                                                            other.get(),
                                                            sub(
                                                                lit_f32(1.0 / 3.0),
                                                                mul(lit_f32(0.25), other.get()),
                                                            ),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                        math1(MathFn::Log, s.get()),
                                    );
                                    let contribution = add(
                                        mul(weighted(half_delta), lit_f32(2.0)),
                                        weighted(log_denom),
                                    );
                                    k.assign(loss, add(loss.get(), contribution));
                                }
                            },
                        );
                    },
                );
            });
            if !vjp {
                k.store(output.at(lit_u32(0)), loss.get());
            }
        },
    );
    let mut p = ProgramBuilder::new(
        if vjp {
            "crux_entropia_int.vjp"
        } else {
            "crux_entropia_int.mean"
        },
        target,
        KernelTier::Default,
    );
    p.determinism(Determinism::Bounded);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    Ok(p.build())
}
