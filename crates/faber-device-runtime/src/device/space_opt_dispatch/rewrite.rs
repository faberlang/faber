//! KIR stage internalization and validation helpers for staged space optimization.

use super::SpaceOptDispatchError;
use radix_kir::capability::Feature;
use radix_kir::ir::{Block, Constant, Expr, Place, Stmt};
use radix_kir::{NamedExtents, Param, Program, Stage, StageWork, Target};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn attach_identity_extents(program: &mut Program) {
    for stage in &program.stages {
        if let Some(kernel) = stage.kernel() {
            for param in &kernel.params {
                if let Param::Extent { buffer, axis } = param
                    && program.extent_map.binding(buffer, *axis).is_none()
                {
                    program.extent_map =
                        std::mem::take(&mut program.extent_map).identity(buffer, *axis);
                }
            }
        }
    }
}

pub(super) fn validate_kir_program(
    program: &Program,
    target: &Target,
) -> Result<(), SpaceOptDispatchError> {
    if let Err(errors) = radix_kir::validate(program, target) {
        let summary = errors
            .into_iter()
            .map(|err| err.to_string())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(SpaceOptDispatchError::KirValidation(summary));
    }
    let legal = radix_kir::legalize(program, target)
        .map_err(|err| SpaceOptDispatchError::KirValidation(format!("legalize failed: {err:?}")))?;
    if target.supports(Feature::WorkgroupBarrier) {
        let extents = NamedExtents::new();
        for (idx, stage) in legal.program().stages.iter().enumerate() {
            let wg_total = stage
                .launch
                .eval(&extents)
                .map(|(wg, _)| wg.iter().copied().product::<u64>())
                .unwrap_or(1);
            if wg_total > 1
                && let StageWork::Kernel(kernel) = &stage.work
                && radix_kir_lower::space_opt_dense::has_fault_before_barrier(&kernel.body)
            {
                return Err(SpaceOptDispatchError::KirValidation(format!(
                    "legalized stage {idx} `{}` has fault before workgroup barrier",
                    stage.name()
                )));
            }
        }
    }
    Ok(())
}

fn rewrite_place(
    place: Place,
    scratch_names: &BTreeSet<&str>,
    scalars: &BTreeMap<&str, Constant>,
) -> Place {
    match place {
        Place::Buffer { param, index } => {
            let new_idx = Box::new(rewrite_expr(*index, scratch_names, scalars));
            if scratch_names.contains(param.as_str()) {
                Place::Scratch {
                    name: param,
                    index: new_idx,
                }
            } else {
                Place::Buffer {
                    param,
                    index: new_idx,
                }
            }
        }
        Place::Shared { array, index } => Place::Shared {
            array,
            index: Box::new(rewrite_expr(*index, scratch_names, scalars)),
        },
        Place::Private { array, index } => Place::Private {
            array,
            index: Box::new(rewrite_expr(*index, scratch_names, scalars)),
        },
        Place::Scratch { name, index } => Place::Scratch {
            name,
            index: Box::new(rewrite_expr(*index, scratch_names, scalars)),
        },
    }
}

fn rewrite_expr(
    expr: Expr,
    scratch_names: &BTreeSet<&str>,
    scalars: &BTreeMap<&str, Constant>,
) -> Expr {
    match expr {
        Expr::ScalarOf(ref name) => match scalars.get(name.as_str()) {
            Some(c) => Expr::Const(*c),
            None => expr,
        },
        Expr::Load { from, width, align } => Expr::Load {
            from: rewrite_place(from, scratch_names, scalars),
            width,
            align,
        },
        Expr::PackedLoad { from, width, align } => Expr::PackedLoad {
            from: rewrite_place(from, scratch_names, scalars),
            width,
            align,
        },
        Expr::Unary(op, inner) => {
            Expr::Unary(op, Box::new(rewrite_expr(*inner, scratch_names, scalars)))
        }
        Expr::Arith(op, l, r) => Expr::Arith(
            op,
            Box::new(rewrite_expr(*l, scratch_names, scalars)),
            Box::new(rewrite_expr(*r, scratch_names, scalars)),
        ),
        Expr::Compare(op, l, r) => Expr::Compare(
            op,
            Box::new(rewrite_expr(*l, scratch_names, scalars)),
            Box::new(rewrite_expr(*r, scratch_names, scalars)),
        ),
        Expr::Select {
            cond,
            then,
            otherwise,
        } => Expr::Select {
            cond: Box::new(rewrite_expr(*cond, scratch_names, scalars)),
            then: Box::new(rewrite_expr(*then, scratch_names, scalars)),
            otherwise: Box::new(rewrite_expr(*otherwise, scratch_names, scalars)),
        },
        Expr::Convert {
            value,
            to,
            policy,
            rounding,
        } => Expr::Convert {
            value: Box::new(rewrite_expr(*value, scratch_names, scalars)),
            to,
            policy,
            rounding,
        },
        Expr::Math { func, args } => Expr::Math {
            func,
            args: args
                .into_iter()
                .map(|a| rewrite_expr(a, scratch_names, scalars))
                .collect(),
        },
        Expr::Decimal { op, args } => Expr::Decimal {
            op,
            args: args
                .into_iter()
                .map(|a| rewrite_expr(a, scratch_names, scalars))
                .collect(),
        },
        Expr::Fma(a, b, c) => Expr::Fma(
            Box::new(rewrite_expr(*a, scratch_names, scalars)),
            Box::new(rewrite_expr(*b, scratch_names, scalars)),
            Box::new(rewrite_expr(*c, scratch_names, scalars)),
        ),
        Expr::Dot { a, b, width, order } => Expr::Dot {
            a: Box::new(rewrite_expr(*a, scratch_names, scalars)),
            b: Box::new(rewrite_expr(*b, scratch_names, scalars)),
            width,
            order,
        },
        Expr::MulHi(a, b) => Expr::MulHi(
            Box::new(rewrite_expr(*a, scratch_names, scalars)),
            Box::new(rewrite_expr(*b, scratch_names, scalars)),
        ),
        Expr::Word { op, carrier, a, b } => Expr::Word {
            op,
            carrier,
            a: Box::new(rewrite_expr(*a, scratch_names, scalars)),
            b: Box::new(rewrite_expr(*b, scratch_names, scalars)),
        },
        Expr::Overflows { op, carrier, a, b } => Expr::Overflows {
            op,
            carrier,
            a: Box::new(rewrite_expr(*a, scratch_names, scalars)),
            b: Box::new(rewrite_expr(*b, scratch_names, scalars)),
        },
        Expr::IntDot {
            a,
            b,
            acc,
            a_signed,
            b_signed,
        } => Expr::IntDot {
            a: Box::new(rewrite_expr(*a, scratch_names, scalars)),
            b: Box::new(rewrite_expr(*b, scratch_names, scalars)),
            acc: Box::new(rewrite_expr(*acc, scratch_names, scalars)),
            a_signed,
            b_signed,
        },
        Expr::SubgroupBroadcast { value, lane } => Expr::SubgroupBroadcast {
            value: Box::new(rewrite_expr(*value, scratch_names, scalars)),
            lane: Box::new(rewrite_expr(*lane, scratch_names, scalars)),
        },
        Expr::SubgroupShuffle { value, src_lane } => Expr::SubgroupShuffle {
            value: Box::new(rewrite_expr(*value, scratch_names, scalars)),
            src_lane: Box::new(rewrite_expr(*src_lane, scratch_names, scalars)),
        },
        Expr::WorkgroupBroadcast { value } => Expr::WorkgroupBroadcast {
            value: Box::new(rewrite_expr(*value, scratch_names, scalars)),
        },
        Expr::Bitcast { value, to } => Expr::Bitcast {
            value: Box::new(rewrite_expr(*value, scratch_names, scalars)),
            to,
        },
        Expr::FloatFromBits { bits, format } => Expr::FloatFromBits {
            bits: Box::new(rewrite_expr(*bits, scratch_names, scalars)),
            format,
        },
        Expr::FloatToBits { value, format } => Expr::FloatToBits {
            value: Box::new(rewrite_expr(*value, scratch_names, scalars)),
            format,
        },
        Expr::Pack { lanes } => Expr::Pack {
            lanes: lanes
                .into_iter()
                .map(|e| rewrite_expr(e, scratch_names, scalars))
                .collect(),
        },
        Expr::Extract { vector, lane } => Expr::Extract {
            vector: Box::new(rewrite_expr(*vector, scratch_names, scalars)),
            lane,
        },
        other => other,
    }
}

fn rewrite_block(
    block: Block,
    scratch_names: &BTreeSet<&str>,
    scalars: &BTreeMap<&str, Constant>,
) -> Block {
    block
        .into_iter()
        .map(|stmt| match stmt {
            Stmt::Let { var, value } => Stmt::Let {
                var,
                value: rewrite_expr(value, scratch_names, scalars),
            },
            Stmt::Assign { var, value } => Stmt::Assign {
                var,
                value: rewrite_expr(value, scratch_names, scalars),
            },
            Stmt::Store {
                target,
                value,
                width,
                policy,
                align,
            } => Stmt::Store {
                target: rewrite_place(target, scratch_names, scalars),
                value: rewrite_expr(value, scratch_names, scalars),
                width,
                policy,
                align,
            },
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => Stmt::If {
                cond: rewrite_expr(cond, scratch_names, scalars),
                then_block: rewrite_block(then_block, scratch_names, scalars),
                else_block: rewrite_block(else_block, scratch_names, scalars),
            },
            Stmt::For {
                var,
                from,
                to,
                step,
                law,
                body,
            } => Stmt::For {
                var,
                from: rewrite_expr(from, scratch_names, scalars),
                to: rewrite_expr(to, scratch_names, scalars),
                step,
                law,
                body: rewrite_block(body, scratch_names, scalars),
            },
            Stmt::Loop { body } => Stmt::Loop {
                body: rewrite_block(body, scratch_names, scalars),
            },
            Stmt::Atomic {
                op,
                target,
                value,
                expected,
                scope,
                order,
                result,
            } => Stmt::Atomic {
                op,
                target: rewrite_place(target, scratch_names, scalars),
                value: rewrite_expr(value, scratch_names, scalars),
                expected: expected.map(|e| rewrite_expr(e, scratch_names, scalars)),
                scope,
                order,
                result,
            },
            Stmt::Fault(mut record) => {
                record.detail = record
                    .detail
                    .map(|e| rewrite_expr(e, scratch_names, scalars));
                Stmt::Fault(record)
            }
            other => other,
        })
        .collect()
}

pub(super) fn internalize_stage(
    mut stage: Stage,
    new_name: String,
    scratch_names: &BTreeSet<&str>,
    scalars: &BTreeMap<&str, Constant>,
) -> Stage {
    if let StageWork::Kernel(ref mut kernel) = stage.work {
        kernel.name = new_name;
        kernel.params.retain(|param| match param {
            Param::Buffer { name, .. } => !scratch_names.contains(name.as_str()),
            Param::Scalar { name, .. } => !scalars.contains_key(name.as_str()),
            _ => true,
        });
        kernel.signature = kernel.params.clone();
        kernel.assumptions = kernel
            .assumptions
            .drain(..)
            .map(|expr| rewrite_expr(expr, scratch_names, scalars))
            .collect();
        let body = std::mem::take(&mut kernel.body);
        kernel.body = rewrite_block(body, scratch_names, scalars);
    }
    stage
}
