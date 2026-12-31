//! Online log-sum-exp and its reverse rule over strided f32 rows.

use crate::LowerError;
use radix_kir::build::expr::{
    add, convert, div, eq, group_x, gt, lit_f32, lit_u32, lit_u64, math1, mul, rem, select, sub,
};
use radix_kir::build::{BufferRef, KernelBuilder, ProgramBuilder};
use radix_kir::ir::{ArithOp, MathFn};
use radix_kir::{
    Access, Determinism, Expr, KernelTier, Launch, Program, ScalarType, SerialLaw, Size,
    SpanReason, StageSpan, Target,
};

/// Build one serial online reduction per contiguous row of f32 values.
/// Empty dimensions and launches exceeding the target grid are refused.
pub fn build(rows: u32, width: u32, target: &Target) -> Result<Program, LowerError> {
    build_strided(rows, width, 1, target)
}

/// Reduce the middle dimension of a contiguous `[outer, width, inner]` tensor.
/// The output has shape `[outer, inner]`.
pub fn build_strided(
    outer: u32,
    width: u32,
    inner: u32,
    target: &Target,
) -> Result<Program, LowerError> {
    build_strided_bound(
        outer,
        width,
        inner,
        &[(Input, "input"), (Output, "output")],
        target,
    )
}

#[doc(hidden)]
pub fn build_strided_bound(
    outer: u32,
    width: u32,
    inner: u32,
    bindings: &[(Role, &str)],
    target: &Target,
) -> Result<Program, LowerError> {
    let rows = outer.checked_mul(inner).ok_or(LowerError::Shape {
        reason: "invalid logsumexp row dimensions",
        class: crate::RefusalClass::Impossible,
    })?;
    if width == 0
        || u64::from(rows) > target.max_grid[0]
        || u64::from(rows) * u64::from(width) > i64::MAX as u64
        || target.max_workgroup < 1
    {
        return Err(LowerError::Shape {
            reason: "invalid logsumexp row dimensions",
            class: crate::RefusalClass::Impossible,
        });
    }
    let mut k = KernelBuilder::new("logsumexp.rows");
    let (input, _, output) = bind_buffers(&mut k, bindings, false)?;
    let row = group_x();
    let row64 = convert(row.clone(), ScalarType::U64);
    let base = k.bind(add(
        mul(
            div(row64.clone(), lit_u64(u64::from(inner.max(1)))),
            lit_u64(u64::from(width) * u64::from(inner)),
        ),
        rem(row64, lit_u64(u64::from(inner.max(1)))),
    ));
    let m = k.var(ScalarType::F32, lit_f32(f32::NEG_INFINITY));
    let s = k.var(ScalarType::F32, lit_f32(0.0));
    let nan = k.var(ScalarType::F32, lit_f32(0.0));
    k.for_serial(
        SerialLaw::StreamingSoftmax,
        lit_u32(0),
        lit_u32(width),
        |k, col| {
            let offset = Expr::arith(
                ArithOp::WrapAdd,
                base.clone(),
                mul(convert(col, ScalarType::U64), lit_u64(u64::from(inner))),
            );
            let x = k.bind(input.load(offset));
            k.assign(
                nan,
                add(
                    nan.get(),
                    select(eq(x.clone(), x.clone()), lit_f32(0.0), x.clone()),
                ),
            );
            let next = k.bind(select(gt(x.clone(), m.get()), x.clone(), m.get()));
            let shift = k.bind(select(
                eq(next.clone(), lit_f32(f32::NEG_INFINITY)),
                lit_f32(0.0),
                next.clone(),
            ));
            let old = math1(MathFn::Exp, sub(m.get(), shift.clone()));
            let new = math1(MathFn::Exp, sub(x, shift));
            k.assign(s, add(mul(s.get(), old), new));
            k.assign(m, next);
        },
    );
    k.store(
        output.at(row),
        add(
            select(
                eq(m.get(), lit_f32(f32::INFINITY)),
                m.get(),
                add(m.get(), math1(MathFn::Log, s.get())),
            ),
            nan.get(),
        ),
    );
    let mut p = ProgramBuilder::new("logsumexp", target, KernelTier::Default);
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

/// Build the VJP over `[outer, width, inner]` from the input and one upstream
/// value per `[outer, inner]` row. Non-finite rows follow IEEE arithmetic.
pub fn build_vjp_strided(
    outer: u32,
    width: u32,
    inner: u32,
    target: &Target,
) -> Result<Program, LowerError> {
    build_vjp_strided_bound(
        outer,
        width,
        inner,
        &[(Input, "input"), (Upstream, "upstream"), (Output, "output")],
        target,
    )
}

#[doc(hidden)]
pub fn build_vjp_strided_bound(
    outer: u32,
    width: u32,
    inner: u32,
    bindings: &[(Role, &str)],
    target: &Target,
) -> Result<Program, LowerError> {
    let rows = outer.checked_mul(inner).ok_or(LowerError::Shape {
        reason: "invalid logsumexp row dimensions",
        class: crate::RefusalClass::Impossible,
    })?;
    if width == 0
        || u64::from(rows) > target.max_grid[0]
        || u64::from(rows) * u64::from(width) > i64::MAX as u64
        || target.max_workgroup < 1
    {
        return Err(LowerError::Shape {
            reason: "invalid logsumexp row dimensions",
            class: crate::RefusalClass::Impossible,
        });
    }
    let mut k = KernelBuilder::new("logsumexp.vjp.rows");
    let (input, Some(upstream), output) = bind_buffers(&mut k, bindings, true)? else {
        return Err(binding_error());
    };
    let row = group_x();
    let row64 = convert(row.clone(), ScalarType::U64);
    let base = k.bind(add(
        mul(
            div(row64.clone(), lit_u64(u64::from(inner.max(1)))),
            lit_u64(u64::from(width) * u64::from(inner)),
        ),
        rem(row64, lit_u64(u64::from(inner.max(1)))),
    ));
    let m = k.var(ScalarType::F32, lit_f32(f32::NEG_INFINITY));
    let s = k.var(ScalarType::F32, lit_f32(0.0));
    k.for_serial(
        SerialLaw::StreamingSoftmax,
        lit_u32(0),
        lit_u32(width),
        |k, col| {
            let offset = Expr::arith(
                ArithOp::WrapAdd,
                base.clone(),
                mul(convert(col, ScalarType::U64), lit_u64(u64::from(inner))),
            );
            let x = k.bind(input.load(offset));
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
    let grad = k.bind(upstream.load(row));
    k.for_range(lit_u32(0), lit_u32(width), Size::lit(1), |k, col| {
        let offset = Expr::arith(
            ArithOp::WrapAdd,
            base.clone(),
            mul(convert(col, ScalarType::U64), lit_u64(u64::from(inner))),
        );
        let x = input.load(offset.clone());
        k.store(
            output.at(offset),
            mul(
                grad.clone(),
                div(math1(MathFn::Exp, sub(x, m.get())), s.get()),
            ),
        );
    });
    let mut p = ProgramBuilder::new("logsumexp.vjp", target, KernelTier::Default);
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

#[derive(Clone, Copy)]
#[doc(hidden)]
pub enum Role {
    Input,
    Upstream,
    Output,
}
use Role::{Input, Output, Upstream};

fn binding_error() -> LowerError {
    LowerError::Shape {
        reason: "invalid logsumexp buffer bindings",
        class: crate::RefusalClass::Impossible,
    }
}

fn bind_buffers(
    kernel: &mut KernelBuilder,
    bindings: &[(Role, &str)],
    vjp: bool,
) -> Result<(BufferRef, Option<BufferRef>, BufferRef), LowerError> {
    let (mut input, mut upstream, mut output) = (None, None, None);
    for &(role, name) in bindings {
        let (slot, access) = match role {
            Input => (&mut input, Access::Read),
            Upstream if vjp => (&mut upstream, Access::Read),
            Upstream => return Err(binding_error()),
            Output => (&mut output, Access::Write),
        };
        if slot.is_some() {
            return Err(binding_error());
        }
        *slot = Some(kernel.buffer(name, ScalarType::F32, access));
    }
    Ok((
        input.ok_or_else(binding_error)?,
        upstream,
        output.ok_or_else(binding_error)?,
    ))
}
