//! Composition of a grid fold and the remaining single-lane kernel body.

use crate::grid_recipe::{GridOperands, grid_spec};
use crate::lane::{LaneKernel, ReducedRead, single_lane_stage};
use crate::{LowerError, grid_reduce::build_into_with_tier};
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr::lit_f32};
use radix_kir::ir::ArithOp;
use radix_kir::param::Access;
use radix_kir::program::StageWork;
use radix_kir::{
    Determinism, KernelTier, Program, ScalarType, SpanReason, StageSpan, Target, TargetKind,
};
use radix_mir::{
    MirFunction, MirIntrinsic, MirKernelSignature, MirLocalId, MirParamMode, MirReduceOp,
    MirStatementKind, MirTerminatorKind,
};
use std::collections::{BTreeMap, BTreeSet};

fn not_yet(recipe: &'static str) -> LowerError {
    LowerError::NotYet { recipe }
}

/// Whether the tail body reads a kernel lane builtin or carries a second reduction.
fn tail_lane_refusal(
    function: &MirFunction,
    signature: &MirKernelSignature,
    nested_workgroup: Option<u32>,
    reduced_at: (usize, usize),
) -> Option<&'static str> {
    if nested_workgroup.is_some() {
        return Some("a grid reduction tail with its own lane loop");
    }
    let lane_locals: BTreeSet<MirLocalId> = function
        .params
        .iter()
        .filter(|param| param.mode == MirParamMode::Lane)
        .map(|param| param.local)
        .chain(signature.builtin_inputs.iter().map(|input| input.local))
        .collect();
    if !lane_locals.is_empty() {
        let read = radix_mir::read_analysis::function_read_locals(function);
        if lane_locals.iter().any(|local| read.contains(local)) {
            return Some("a grid reduction tail with its own lane loop");
        }
    }
    for (block_index, block) in function.blocks.iter().enumerate() {
        for (stmt_index, statement) in block.statements.iter().enumerate() {
            if (block_index, stmt_index) == reduced_at {
                continue;
            }
            if matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::ThreadReduce(_))
            ) {
                return Some("a grid reduction tail with its own lane loop");
            }
        }
    }
    None
}

/// Lower the fold first, then the kernel body that consumes its result.
pub fn lower_reduce_tail(
    kernel: &LaneKernel<'_>,
    operands: &GridOperands,
    reduced_at: (usize, usize),
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Vec<Program>, LowerError> {
    if kernel
        .function
        .blocks
        .iter()
        .any(|block| matches!(block.terminator.kind, MirTerminatorKind::Return(Some(_))))
    {
        return Err(not_yet(
            "a grid reduction followed by more body that returns a value",
        ));
    }
    if operands.group.is_some() || matches!(operands.op, MirReduceOp::ArgMax | MirReduceOp::ArgMin)
    {
        return Err(not_yet(
            "a grouped or arg grid reduction followed by more body",
        ));
    }
    if let Some(reason) = tail_lane_refusal(
        kernel.function,
        kernel.signature,
        kernel.nested_workgroup,
        reduced_at,
    ) {
        return Err(not_yet(reason));
    }
    let spec = grid_spec(kernel.name, operands, elems, determinism, target)?;
    let scalar = operands
        .term
        .as_ref()
        .map_or_else(
            || {
                operands
                    .source
                    .and_then(|source| elems.get(&source).copied())
            },
            |term| Some(term.stage.value_scalar),
        )
        .ok_or(LowerError::Shape {
            reason: "a reduction operand whose element type is not known",
            class: crate::RefusalClass::Internal,
        })?;
    let scalar = match scalar {
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => ScalarType::I64,
        ScalarType::U8 | ScalarType::U16 | ScalarType::U32 | ScalarType::U64 => ScalarType::U64,
        value => value,
    };
    let mut builder = ProgramBuilder::new(kernel.name, target, tier);
    builder.determinism(determinism);
    build_into_with_tier(&spec, &mut builder, target, tier)?;
    let (tail, launch) = single_lane_stage(
        kernel,
        ReducedRead {
            at: reduced_at,
            scalar,
        },
        target,
        tier,
        determinism,
    )?;
    builder.stage(tail, launch);
    builder.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    let program = builder.build();
    radix_kir::validate(&program, target)
        .map_err(|_| not_yet("a grid reduction tail program rejected by KIR validation"))?;
    Ok(vec![program])
}

/// A literal scalar operation applied to the one-element output of a reduction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalarTailOp {
    Add { constant: f32, left: bool },
    Sub { constant: f32, left: bool },
    Mul { constant: f32, left: bool },
    Div { constant: f32, left: bool },
}

/// Append a validated scalar consumer stage to a scalar reduction program.
///
/// The reduction writes `b<output>` first; the one-lane tail reads and replaces
/// that same scalar. Only literal arithmetic is represented here, so callers
/// must validate the source dataflow before invoking this builder.
pub(crate) fn append_scalar_tail(
    mut program: Program,
    output: u32,
    operation: ScalarTailOp,
    target: &Target,
) -> Result<Program, LowerError> {
    if target.kind == TargetKind::Wgsl {
        return Err(not_yet("a scalar reduction tail on WGSL"));
    }
    let mut builder = ProgramBuilder::new(&program.name, target, program.tier);
    builder.determinism(program.determinism);
    for scratch in &program.scratch {
        builder.scratch(
            &scratch.name,
            scratch.elem.clone(),
            scratch.len.clone(),
            scratch.init,
        );
    }
    for stage in program.stages.drain(..) {
        let StageWork::Kernel(kernel) = stage.work else {
            return Err(not_yet("a scalar reduction tail after a routine stage"));
        };
        builder.stage(kernel, stage.launch);
        builder.span(stage.span);
    }

    let mut tail = KernelBuilder::new(&format!("{}.tail", program.name));
    let buffer = tail.buffer(&format!("b{output}"), ScalarType::F32, Access::ReadWrite);
    let input = buffer.load(radix_kir::build::expr::lit_u32(0));
    let (op, constant, left) = match operation {
        ScalarTailOp::Add { constant, left } => (ArithOp::Add, constant, left),
        ScalarTailOp::Sub { constant, left } => (ArithOp::Sub, constant, left),
        ScalarTailOp::Mul { constant, left } => (ArithOp::Mul, constant, left),
        ScalarTailOp::Div { constant, left } => (ArithOp::Div, constant, left),
    };
    let literal = lit_f32(constant);
    let value = if left {
        radix_kir::Expr::arith(op, literal, input)
    } else {
        radix_kir::Expr::arith(op, input, literal)
    };
    tail.store(buffer.at(radix_kir::build::expr::lit_u32(0)), value);
    builder.stage(
        tail.finish(),
        radix_kir::Launch::linear(radix_kir::Size::lit(1), radix_kir::Size::lit(1)),
    );
    builder.span(StageSpan::First {
        reason: SpanReason::Staged,
    });
    let program = builder.build();
    radix_kir::validate(&program, target)
        .map_err(|_| not_yet("a scalar reduction tail program rejected by KIR validation"))?;
    Ok(program)
}
