//! The axis reduction through KIR: a body of tensor operations around one
//! `sum_axis`, lowered from hand-built MIR over a small three-axis tensor and
//! run on the independent oracle (and, ignored, on a physical Metal device).
//!
//! Every axis of a `[2, 3, 4]` tensor is reduced, with the reduction alone, with
//! a computed operand ahead of it, with a tail that broadcasts it back with
//! `tensor_fill`, and with both. The values are small integers, so every sum is
//! exact and the expected bits are the closed form. A second group reads a
//! reduced-shape or row-shaped tensor parameter in an elementwise kernel, which
//! `tensor_fill` repeats by the language's rule: a shape that begins the
//! result's is a per-row value; any other is a block that cycles.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "test arithmetic over small shapes"
)]
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use radix_kir::{Determinism, KernelTier, Program, Target};
use radix_kir_lower::kernel_plan::{AxisReductionPlan, CollectionKernelPlan, ReduceOp};
use radix_kir_lower::lane::{LaneKernel, lower_tensor_kernel};
use radix_kir_lower::{LowerError, RefusalClass};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_lexer::Span;
use radix_mir::abi::ReducedProjection;
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId,
    MirIntrinsic, MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess,
    MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId,
    MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId, TypeTable};

const DIMS: [u64; 3] = [2, 3, 4];
const FULL: usize = 24;

/// What surrounds the reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Chain {
    /// `s = sum_axis(x)`.
    Pure,
    /// `s = sum_axis(x)`, `y = x - fill(x, s)`.
    Tail,
    /// `q = x * x`, `s = sum_axis(q)`.
    Operand,
    /// `q = x * x`, `s = sum_axis(q)`, `y = x * fill(x, s)`.
    OperandTail,
}

struct Tensors {
    table: TypeTable,
    f32_ty: TypeId,
}

impl Tensors {
    fn new() -> Self {
        let mut table = TypeTable::new();
        let f32_ty = table.sized_numeric(Primitive::Float, NumericWidth::F32);
        Self { table, f32_ty }
    }

    fn cell(&self) -> MirType {
        MirType::semantic(self.f32_ty)
    }

    fn tensor(&mut self, dims: &[u64]) -> MirType {
        let ids: Vec<_> = dims
            .iter()
            .map(|d| self.table.intern_index(IndexExpr::Literal(*d)))
            .collect();
        let shape = if let [only] = ids.as_slice() {
            *only
        } else {
            self.table.intern_index(IndexExpr::Tuple(ids))
        };
        MirType::semantic(self.table.tensor_with_shape(self.f32_ty, shape))
    }
}

fn local(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(id)))
}

fn call(destination: u32, op: MirCollectionOp, args: Vec<MirOperand>, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(destination))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args,
                return_ty: ty,
            },
        },
        span: Span::default(),
    }
}

/// `destination = source / by`: arithmetic on a reduction's result.
fn assign(destination: u32, source: MirOperand, by: f64, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(destination)),
            value: MirValue {
                id: MirValueId(destination),
                kind: MirValueKind::Binary {
                    op: MirBinOp::Div,
                    lhs: source,
                    rhs: MirOperand::Constant(MirConstant::Float(by)),
                },
                ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

fn resource(
    binding: u32,
    role: MirKernelResourceRole,
    access: MirKernelResourceAccess,
    local: u32,
    ty: MirType,
    count: usize,
    reduced: Option<ReducedProjection>,
) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: ty,
        element_count: count as u64,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: reduced,
        class_origin: None,
    }
}

/// The kernel `chain` over a `[2, 3, 4]` tensor, reducing `axis`.
fn lowered(chain: Chain, axis: usize, target: &Target) -> Program {
    lowered_dims(chain, axis, target, &DIMS)
}

fn lowered_dims(chain: Chain, axis: usize, target: &Target, dims: &[u64]) -> Program {
    lowered_dims_with_determinism(chain, axis, target, dims, Determinism::Bounded)
}

fn lowered_dims_with_determinism(
    chain: Chain,
    axis: usize,
    target: &Target,
    dims: &[u64],
    determinism: Determinism,
) -> Program {
    let full = dims.iter().product::<u64>() as usize;
    let mut t = Tensors::new();
    let full_ty = t.tensor(dims);
    let kept: Vec<u64> = (0..dims.len())
        .filter(|a| *a != axis)
        .map(|a| dims[a])
        .collect();
    let reduced_ty = t.tensor(&kept);
    let cell = t.cell();
    let reduced_count: usize = kept.iter().product::<u64>() as usize;
    let inner: u64 = dims[axis + 1..].iter().product();
    let projection = ReducedProjection {
        axis_extent: dims[axis],
        inner_stride: inner,
    };
    let axis_const = MirOperand::Constant(MirConstant::Int(axis as i64));
    let sum = |source: u32, destination: u32| {
        call(
            destination,
            MirCollectionOp::TensorSumAxis,
            vec![local(source), axis_const.clone()],
            reduced_ty,
        )
    };
    // The locals after the parameter, by chain: (declared locals, the
    // reduction's local, the tail's result).
    let (statements, locals, sum_local, tail_local): (
        Vec<MirStatement>,
        Vec<(u32, MirType)>,
        u32,
        Option<u32>,
    ) = match chain {
        Chain::Pure => (vec![sum(0, 1)], vec![(1, reduced_ty)], 1, None),
        Chain::Tail => (
            vec![
                sum(0, 1),
                call(
                    2,
                    MirCollectionOp::TensorFill,
                    vec![local(0), local(1)],
                    full_ty,
                ),
                call(
                    3,
                    MirCollectionOp::TensorSub,
                    vec![local(0), local(2)],
                    full_ty,
                ),
            ],
            vec![(1, reduced_ty), (2, full_ty), (3, full_ty)],
            1,
            Some(3),
        ),
        Chain::Operand => (
            vec![
                call(
                    1,
                    MirCollectionOp::TensorMul,
                    vec![local(0), local(0)],
                    full_ty,
                ),
                sum(1, 2),
            ],
            vec![(1, full_ty), (2, reduced_ty)],
            2,
            None,
        ),
        Chain::OperandTail => (
            vec![
                call(
                    1,
                    MirCollectionOp::TensorMul,
                    vec![local(0), local(0)],
                    full_ty,
                ),
                sum(1, 2),
                call(
                    3,
                    MirCollectionOp::TensorFill,
                    vec![local(0), local(2)],
                    full_ty,
                ),
                call(
                    4,
                    MirCollectionOp::TensorMul,
                    vec![local(0), local(3)],
                    full_ty,
                ),
            ],
            vec![(1, full_ty), (2, reduced_ty), (3, full_ty), (4, full_ty)],
            2,
            Some(4),
        ),
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: full_ty,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }],
        locals: locals
            .iter()
            .map(|(id, ty)| MirLocal {
                id: MirLocalId(*id),
                name: None,
                ty: *ty,
                mutable: false,
                span: Span::default(),
            })
            .collect(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: full_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    use MirKernelResourceAccess::{Read, Write};
    use MirKernelResourceRole::{Input, Output as Out};
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(0, Input, Read, 0, cell, full, None),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            Out,
            Write,
            sum_local,
            cell,
            reduced_count,
            Some(projection),
        ),
        extra_outputs: tail_local
            .map(|local| vec![resource(2, Out, Write, local, cell, full, None)])
            .unwrap_or_default(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: full as u64,
            y: 1,
            z: 1,
        },
    };
    let context = MirValidationContext::new(&t.table);
    let plan = CollectionKernelPlan::AxisReduction(AxisReductionPlan {
        op: ReduceOp::Sum,
        axis: axis as u64,
        projection,
    });
    lower_tensor_kernel(
        &LaneKernel {
            name: "axis",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 0,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        },
        &plan,
        target,
        KernelTier::Default,
        determinism,
    )
    .unwrap_or_else(|e| panic!("{chain:?} axis {axis}: {e}"))
}

/// Small integers, so every sum and product here is exact in `f32`.
fn input() -> Vec<f32> {
    (0..FULL).map(|i| ((i * 7 + 3) % 11) as f32 - 5.0).collect()
}

fn memory(values: &[f32], reduced: usize) -> Memory {
    Memory::new()
        .with_buffer("b0", Buffer::from_f32(values))
        .with_buffer("b1", Buffer::zeroed(radix_kir::ScalarType::F32, reduced))
        .with_buffer("b2", Buffer::zeroed(radix_kir::ScalarType::F32, FULL))
}

/// The reduced cell of position `p` of the `[2, 3, 4]` tensor.
fn cell_of(p: usize, axis: usize) -> usize {
    let coordinates = [p / 12, (p / 4) % 3, p % 4];
    let mut cell = 0;
    for (a, c) in coordinates.iter().enumerate() {
        if a != axis {
            cell = cell * DIMS[a] as usize + c;
        }
    }
    cell
}

fn reduce(values: &[f32], axis: usize) -> Vec<f32> {
    let reduced = FULL / DIMS[axis] as usize;
    let mut sums = vec![0.0; reduced];
    for (p, v) in values.iter().enumerate() {
        sums[cell_of(p, axis)] += v;
    }
    sums
}

#[test]
fn every_axis_of_a_three_axis_tensor_reduces_with_and_without_its_chain() {
    for chain in [Chain::Pure, Chain::Tail, Chain::Operand, Chain::OperandTail] {
        for axis in 0..3 {
            let p = lowered(chain, axis, &Target::metal());
            let x = input();
            let reduced = FULL / DIMS[axis] as usize;
            let mut m = memory(&x, reduced);
            run(&p, &mut m).unwrap_or_else(|e| panic!("{chain:?} axis {axis}: {e}"));
            let operand: Vec<f32> = match chain {
                Chain::Operand | Chain::OperandTail => x.iter().map(|v| v * v).collect(),
                _ => x.clone(),
            };
            let sums = reduce(&operand, axis);
            assert_eq!(
                m.buffer("b1").unwrap().f32s(),
                sums,
                "{chain:?} axis {axis}: sums"
            );
            let want: Option<Vec<f32>> = match chain {
                Chain::Tail => Some((0..FULL).map(|p| x[p] - sums[cell_of(p, axis)]).collect()),
                Chain::OperandTail => {
                    Some((0..FULL).map(|p| x[p] * sums[cell_of(p, axis)]).collect())
                }
                _ => None,
            };
            if let Some(want) = want {
                assert_eq!(
                    m.buffer("b2").unwrap().f32s(),
                    want,
                    "{chain:?} axis {axis}: tail"
                );
            }
        }
    }
}

#[test]
fn the_stages_are_the_operand_the_reduce_and_the_tail() {
    let names = |chain, axis| -> Vec<String> {
        lowered(chain, axis, &Target::metal())
            .stages
            .iter()
            .map(|s| s.name().to_owned())
            .collect()
    };
    assert_eq!(names(Chain::Pure, 1), ["axis.reduce"]);
    assert_eq!(names(Chain::Tail, 1), ["axis.reduce", "axis.tail"]);
    assert_eq!(names(Chain::Operand, 2), ["axis.operand", "axis.reduce"]);
    assert_eq!(
        names(Chain::OperandTail, 0),
        ["axis.operand", "axis.reduce", "axis.tail"]
    );
    // A workgroup owns each reduced cell, independently of axis position.
    // Operand and tail stages instead cover the complete input domain.
    for axis in 0..3 {
        let reduced = FULL as u64 / DIMS[axis];
        let pure = lowered(Chain::Pure, axis, &Target::metal());
        assert_eq!(pure.stages[0].launch.grid[0], radix_kir::Size::lit(reduced));
        assert_eq!(
            pure.stages[0].launch.workgroup[0],
            radix_kir::Size::lit(128)
        );
        let composed = lowered(Chain::OperandTail, axis, &Target::metal());
        for stage in [&composed.stages[0], &composed.stages[2]] {
            let width = stage.launch.workgroup[0].literal().unwrap().unwrap();
            assert_eq!(
                stage.launch.grid[0].literal().unwrap().unwrap(),
                (FULL as u64).div_ceil(width)
            );
        }
        assert_eq!(
            composed.stages[1].launch.grid[0],
            radix_kir::Size::lit(reduced)
        );
    }
}

#[test]
fn every_chain_validates_and_prints_on_metal() {
    for chain in [Chain::Pure, Chain::Tail, Chain::Operand, Chain::OperandTail] {
        for axis in 0..3 {
            let target = Target::metal();
            let p = lowered(chain, axis, &target);
            radix_kir::validate(&p, &target).unwrap_or_else(|e| panic!("{chain:?} {axis}: {e:?}"));
        }
    }
}

// ---------------------------------------------------------------------------
// Composed bodies: the reduction's result computed on, at the reduced shape
// ---------------------------------------------------------------------------

/// What a kernel computes on the reduction's result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Composed {
    /// `s = sum_axis(x)`, `m = s / extent`.
    Mean,
    /// `q = x * x`, `s = sum_axis(q)`, `m = s / extent`.
    MeanOfSquares,
    /// `s = sum_axis(x)`, then `s = s / extent` writes the destination again.
    MeanInPlace,
    /// Two reductions in one kernel.
    TwoReductions,
}

impl Composed {
    /// The local the composed reduced result lands in.
    fn mean_local(self) -> u32 {
        match self {
            Self::Mean | Self::TwoReductions => 2,
            Self::MeanOfSquares => 3,
            Self::MeanInPlace => 1,
        }
    }
}

/// The kernel `body` over a `[2, 3, 4]` tensor; `results` names each output's
/// source local and cell count. The reduction's operand is a parameter.
fn composed(
    body: Composed,
    axis: usize,
    results: &[(u32, usize)],
    target: &Target,
) -> Result<Program, LowerError> {
    composed_dims(body, axis, results, target, &DIMS)
}

fn composed_dims(
    body: Composed,
    axis: usize,
    results: &[(u32, usize)],
    target: &Target,
    dims: &[u64],
) -> Result<Program, LowerError> {
    let full = dims.iter().product::<u64>() as usize;
    let mut t = Tensors::new();
    let full_ty = t.tensor(dims);
    let kept: Vec<u64> = (0..dims.len())
        .filter(|a| *a != axis)
        .map(|a| dims[a])
        .collect();
    let reduced_ty = t.tensor(&kept);
    let cell = t.cell();
    let reduced_count: usize = kept.iter().product::<u64>() as usize;
    let inner: u64 = dims[axis + 1..].iter().product();
    let projection = ReducedProjection {
        axis_extent: dims[axis],
        inner_stride: inner,
    };
    let axis_const = MirOperand::Constant(MirConstant::Int(axis as i64));
    let sum = |source: u32, destination: u32| {
        call(
            destination,
            MirCollectionOp::TensorSumAxis,
            vec![local(source), axis_const.clone()],
            reduced_ty,
        )
    };
    let mean = |destination: u32, source: u32| {
        assign(
            destination,
            local(source),
            f64::from(u32::try_from(dims[axis]).unwrap()),
            reduced_ty,
        )
    };
    let (statements, locals): (Vec<MirStatement>, Vec<(u32, MirType)>) = match body {
        Composed::Mean => (
            vec![sum(0, 1), mean(2, 1)],
            vec![(1, reduced_ty), (2, reduced_ty)],
        ),
        Composed::MeanOfSquares => (
            vec![
                call(
                    1,
                    MirCollectionOp::TensorMul,
                    vec![local(0), local(0)],
                    full_ty,
                ),
                sum(1, 2),
                mean(3, 2),
            ],
            vec![(1, full_ty), (2, reduced_ty), (3, reduced_ty)],
        ),
        Composed::MeanInPlace => (vec![sum(0, 1), mean(1, 1)], vec![(1, reduced_ty)]),
        Composed::TwoReductions => (
            vec![sum(0, 1), sum(0, 2)],
            vec![(1, reduced_ty), (2, reduced_ty)],
        ),
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: full_ty,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }],
        locals: locals
            .iter()
            .map(|(id, ty)| MirLocal {
                id: MirLocalId(*id),
                name: None,
                ty: *ty,
                mutable: false,
                span: Span::default(),
            })
            .collect(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: full_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    use MirKernelResourceAccess::{Read, Write};
    use MirKernelResourceRole::{Input, Output as Out};
    let output = |binding: u32, (out_local, count): &(u32, usize)| {
        resource(
            binding,
            Out,
            Write,
            *out_local,
            cell,
            *count,
            (*count == reduced_count).then_some(projection),
        )
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(0, Input, Read, 0, cell, full, None),
        extra_inputs: Vec::new(),
        output: output(1, &results[0]),
        extra_outputs: results[1..]
            .iter()
            .enumerate()
            .map(|(n, r)| output(u32::try_from(n + 2).unwrap(), r))
            .collect(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: full as u64,
            y: 1,
            z: 1,
        },
    };
    let context = MirValidationContext::new(&t.table);
    lower_tensor_kernel(
        &LaneKernel {
            name: "composed",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 0,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        },
        &CollectionKernelPlan::AxisReduction(AxisReductionPlan {
            op: ReduceOp::Sum,
            axis: axis as u64,
            projection,
        }),
        target,
        KernelTier::Default,
        Determinism::Bounded,
    )
}

/// Every result buffer zeroed to its own count, b0 holding the input.
fn buffers(counts: &[usize]) -> Memory {
    let mut m = Memory::new().with_buffer("b0", Buffer::from_f32(&input()));
    for (n, count) in counts.iter().enumerate() {
        m = m.with_buffer(
            &format!("b{}", n + 1),
            Buffer::zeroed(radix_kir::ScalarType::F32, *count),
        );
    }
    m
}

/// The reduction's sum per cell, divided by the removed axis's extent.
fn means(values: &[f32], axis: usize) -> Vec<f32> {
    let extent = DIMS[axis] as f32;
    reduce(values, axis).iter().map(|s| s / extent).collect()
}

#[test]
fn reduced_tail_stores_have_one_axis_zero_owner_and_full_stores_remain_unconditional() {
    use radix_kir::build::expr;
    use radix_kir::{Expr, Place, Stmt, program::StageWork};

    for axis in 0..3 {
        let reduced = FULL / DIMS[axis] as usize;
        let p = composed(Composed::Mean, axis, &[(2, reduced)], &Target::metal()).unwrap();
        let StageWork::Kernel(tail) = &p.stages.last().unwrap().work else {
            panic!("kernel")
        };
        let Stmt::Let { var, .. } = &tail.body[0] else {
            panic!("lane")
        };
        let inner = DIMS[axis + 1..].iter().product::<u64>() as u32;
        let guard = expr::eq(
            expr::rem(
                expr::div(Expr::Var(*var), expr::lit_u32(inner)),
                expr::lit_u32(DIMS[axis] as u32),
            ),
            expr::lit_u32(0),
        );
        let stores: Vec<_> = tail.body.iter().filter(|stmt| matches!(stmt,
            Stmt::If { cond, then_block, else_block } if *cond == guard && else_block.is_empty()
                && matches!(then_block.as_slice(), [Stmt::Store { target: Place::Buffer { param, .. }, .. }] if param == "b1")
        )).collect();
        assert_eq!(stores.len(), 1, "axis {axis}");
        for cell in 0..reduced {
            assert_eq!(
                (0..FULL)
                    .filter(|&lane| cell_of(lane, axis) == cell
                        && (lane / inner as usize) % DIMS[axis] as usize == 0)
                    .count(),
                1
            );
        }
        let p = lowered(Chain::Tail, axis, &Target::metal());
        let StageWork::Kernel(tail) = &p.stages.last().unwrap().work else {
            panic!("kernel")
        };
        assert!(tail.body.iter().any(|stmt| matches!(stmt, Stmt::Store { target: Place::Buffer { param, .. }, .. } if param == "b2")), "axis {axis}");
    }
}

#[test]
fn a_computed_mean_is_the_reductions_value_over_the_extent() {
    for axis in 0..3 {
        let reduced = FULL / DIMS[axis] as usize;
        let p = composed(Composed::Mean, axis, &[(2, reduced)], &Target::metal())
            .unwrap_or_else(|e| panic!("axis {axis}: {e}"));
        let mut m = buffers(&[reduced]);
        run(&p, &mut m).unwrap_or_else(|e| panic!("axis {axis}: {e}"));
        assert_eq!(
            m.buffer("b1").unwrap().f32s(),
            means(&input(), axis),
            "axis {axis}: means"
        );
    }
}

#[test]
fn a_mean_of_squares_stages_the_operand_the_fold_and_the_tail() {
    for axis in 0..3 {
        let reduced = FULL / DIMS[axis] as usize;
        let p = composed(
            Composed::MeanOfSquares,
            axis,
            &[(3, reduced)],
            &Target::metal(),
        )
        .unwrap_or_else(|e| panic!("axis {axis}: {e}"));
        let names: Vec<String> = p.stages.iter().map(|s| s.name().to_owned()).collect();
        assert_eq!(
            names,
            ["composed.operand", "composed.reduce", "composed.tail"],
            "axis {axis}"
        );
        let mut m = buffers(&[reduced]);
        run(&p, &mut m).unwrap_or_else(|e| panic!("axis {axis}: {e}"));
        let squared: Vec<f32> = input().iter().map(|v| v * v).collect();
        assert_eq!(
            m.buffer("b1").unwrap().f32s(),
            means(&squared, axis),
            "axis {axis}: mean squares"
        );
    }
}

#[test]
fn a_kernel_returns_the_folds_sum_and_the_tails_mean() {
    for axis in 0..3 {
        let reduced = FULL / DIMS[axis] as usize;
        let p = composed(
            Composed::Mean,
            axis,
            &[(1, reduced), (2, reduced)],
            &Target::metal(),
        )
        .unwrap_or_else(|e| panic!("axis {axis}: {e}"));
        let mut m = buffers(&[reduced, reduced]);
        run(&p, &mut m).unwrap_or_else(|e| panic!("axis {axis}: {e}"));
        let x = input();
        assert_eq!(
            m.buffer("b1").unwrap().f32s(),
            reduce(&x, axis),
            "axis {axis}: sums"
        );
        assert_eq!(
            m.buffer("b2").unwrap().f32s(),
            means(&x, axis),
            "axis {axis}: means"
        );
    }
}

#[test]
fn a_destination_written_again_after_the_call_is_the_tails_result() {
    for axis in 0..3 {
        let reduced = FULL / DIMS[axis] as usize;
        let p = composed(
            Composed::MeanInPlace,
            axis,
            &[(1, reduced)],
            &Target::metal(),
        )
        .unwrap_or_else(|e| panic!("axis {axis}: {e}"));
        let mut m = buffers(&[reduced]);
        run(&p, &mut m).unwrap_or_else(|e| panic!("axis {axis}: {e}"));
        let x = input();
        // The output holds the mean the body wrote into the destination,
        // not the sum the fold stage stored there first.
        assert_ne!(
            m.buffer("b1").unwrap().f32s(),
            reduce(&x, axis),
            "axis {axis}"
        );
        assert_eq!(
            m.buffer("b1").unwrap().f32s(),
            means(&x, axis),
            "axis {axis}"
        );
    }
}

#[test]
fn every_composed_kernel_validates_and_prints_on_metal() {
    for body in [
        Composed::Mean,
        Composed::MeanOfSquares,
        Composed::MeanInPlace,
    ] {
        for axis in 0..3 {
            let reduced = FULL / DIMS[axis] as usize;
            let target = Target::metal();
            let p = composed(body, axis, &[(body.mean_local(), reduced)], &target)
                .unwrap_or_else(|e| panic!("{body:?} axis {axis}: {e}"));
            radix_kir::validate(&p, &target)
                .unwrap_or_else(|e| panic!("{body:?} axis {axis}: {e:?}"));
        }
    }
}

#[test]
fn composed_refusals_are_named() {
    let named = |e: LowerError, form: &str, class: RefusalClass| {
        assert_eq!(e.class(), class, "{e}");
        assert!(e.to_string().contains(form), "{e}");
    };
    // A result of neither the full nor the reduced shape.
    let e = composed(Composed::Mean, 1, &[(2, 5)], &Target::metal()).unwrap_err();
    named(
        e,
        "a result of neither the full nor the reduced shape",
        RefusalClass::NotYet,
    );
    // Two reductions in one kernel stay refused.
    let reduced = FULL / DIMS[1] as usize;
    let e = composed(
        Composed::TwoReductions,
        1,
        &[(2, reduced)],
        &Target::metal(),
    )
    .unwrap_err();
    named(
        e,
        "a kernel with more than one axis reduction",
        RefusalClass::NotYet,
    );
    // The reduction's own local at another shape is a broken invariant.
    let e = composed(Composed::Mean, 1, &[(1, 7)], &Target::metal()).unwrap_err();
    named(
        e,
        "an axis reduction whose result is not of the reduced shape",
        RefusalClass::Internal,
    );
}

#[test]
fn column_tiles_preserve_defined_order_and_fallback() {
    for (dims, axis, chain, tiled) in [
        (&[256, 960][..], 0, Chain::Pure, true),
        (&[257, 961][..], 0, Chain::Pure, true),
        (&[129, 961][..], 0, Chain::OperandTail, true),
        (&[2, 256, 480][..], 1, Chain::Pure, false),
        (&[256, 64][..], 0, Chain::Pure, false),
        (&[64, 256][..], 1, Chain::Pure, false),
    ] {
        let target = Target::metal();
        let p = lowered_dims(chain, axis, &target, dims);
        let stage = p.stages[usize::from(chain != Chain::Pure)]
            .kernel()
            .unwrap();
        assert_eq!(!stage.shared.is_empty(), tiled);
        if tiled {
            assert_eq!(
                p.stages[usize::from(chain != Chain::Pure)].launch,
                radix_kir::Launch::linear(
                    radix_kir::Size::lit(256),
                    radix_kir::Size::lit(dims[1].div_ceil(32))
                )
            );
        }
        radix_kir::validate(&p, &target).unwrap();
        let count = dims.iter().product::<u64>() as usize;
        let extent = dims[axis] as usize;
        let inner = dims[axis + 1..].iter().product::<u64>() as usize;
        let reduced = count / extent;
        let input: Vec<f32> = (0..count)
            .map(|i| match (i / inner) % 4 {
                0 => 1.0e10,
                1 => 1.0,
                2 => -1.0e10,
                _ => (i % 17) as f32,
            })
            .collect();
        let mut m = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer("b1", Buffer::zeroed(radix_kir::ScalarType::F32, reduced))
            .with_buffer("b2", Buffer::zeroed(radix_kir::ScalarType::F32, count));
        run(&p, &mut m).unwrap();
        let actual = m.buffer("b1").unwrap().f32s();
        for cell in 0..reduced {
            let values: Vec<f32> = (0..extent)
                .map(|j| {
                    let v = input[(cell / inner * extent + j) * inner + cell % inner];
                    if chain == Chain::Pure { v } else { v * v }
                })
                .collect();
            let expected =
                radix_kir::fold::defined_fold(radix_kir::FoldOp::Sum, &values, 128).unwrap();
            if dims == [257, 961] && cell == 0 {
                let serial = values.iter().copied().fold(0.0_f32, |sum, v| sum + v);
                assert_ne!(
                    serial.to_bits(),
                    expected.to_bits(),
                    "fixture must detect reassociation"
                );
            }
            assert_eq!(
                actual[cell].to_bits(),
                expected.to_bits(),
                "dims {dims:?}, cell {cell}"
            );
        }
        if chain == Chain::OperandTail {
            let tail = m.buffer("b2").unwrap().f32s();
            for i in 0..count {
                let cell = i / (extent * inner) * inner + i % inner;
                assert_eq!(tail[i].to_bits(), (input[i] * actual[cell]).to_bits());
            }
        }
    }
    let mut limited = Target::metal();
    limited.shared_bytes = 4096;
    let fallback = lowered_dims(Chain::Pure, 0, &limited, &[256, 960]);
    assert!(fallback.stages[0].kernel().unwrap().shared.is_empty());
    radix_kir::validate(&fallback, &limited).unwrap();
    let mut limited = Target::metal();
    limited.max_workgroup = 128;
    let fallback = lowered_dims(Chain::Pure, 0, &limited, &[256, 960]);
    assert!(fallback.stages[0].kernel().unwrap().shared.is_empty());
    radix_kir::validate(&fallback, &limited).unwrap();
    let cpu = lowered_dims(Chain::Pure, 0, &Target::cranelift(), &[256, 960]);
    assert!(cpu.stages[0].kernel().unwrap().shared.is_empty());
    radix_kir::validate(&cpu, &Target::cranelift()).unwrap();
}

#[test]
fn column_tiles_feed_rewritten_reduced_result() {
    let target = Target::metal();
    let p = composed_dims(Composed::MeanInPlace, 0, &[(1, 961)], &target, &[257, 961]).unwrap();
    assert!(!p.stages[0].kernel().unwrap().shared.is_empty());
    radix_kir::validate(&p, &target).unwrap();
    let input: Vec<f32> = (0..257 * 961).map(|i| (i % 13) as f32 - 6.0).collect();
    let mut mem = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b1", Buffer::zeroed(radix_kir::ScalarType::F32, 961));
    run(&p, &mut mem).unwrap();
    let values = mem.buffer("b1").unwrap().f32s();
    for col in 0..961 {
        let terms: Vec<f32> = (0..257).map(|row| input[row * 961 + col]).collect();
        let expected =
            radix_kir::fold::defined_fold(radix_kir::FoldOp::Sum, &terms, 128).unwrap() / 257.0;
        assert_eq!(values[col].to_bits(), expected.to_bits(), "column {col}");
    }
}

// ---------------------------------------------------------------------------
// Row-shaped and block-shaped operands of an elementwise kernel
// ---------------------------------------------------------------------------

/// `y = x - fill(x, v)` over `x` of `dims`, `v` of `fill_dims`.
fn fill_kernel(dims: &[u64], fill_dims: &[u64]) -> Program {
    let mut t = Tensors::new();
    let x_ty = t.tensor(dims);
    let v_ty = t.tensor(fill_dims);
    let cell = t.cell();
    let count: u64 = dims.iter().product();
    let fill_count: u64 = fill_dims.iter().product();
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: x_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: v_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: [(2, x_ty), (3, x_ty)]
            .iter()
            .map(|(id, ty)| MirLocal {
                id: MirLocalId(*id),
                name: None,
                ty: *ty,
                mutable: false,
                span: Span::default(),
            })
            .collect(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                call(
                    2,
                    MirCollectionOp::TensorFill,
                    vec![local(0), local(1)],
                    x_ty,
                ),
                call(
                    3,
                    MirCollectionOp::TensorSub,
                    vec![local(0), local(2)],
                    x_ty,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: x_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    use MirKernelResourceAccess::{Read, Write};
    use MirKernelResourceRole::{Input, Output as Out};
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(0, Input, Read, 0, cell, count as usize, None),
        extra_inputs: vec![resource(1, Input, Read, 1, cell, fill_count as usize, None)],
        output: resource(2, Out, Write, 3, cell, count as usize, None),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: count,
            y: 1,
            z: 1,
        },
    };
    let context = MirValidationContext::new(&t.table);
    lower_tensor_kernel(
        &LaneKernel {
            name: "fill",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 0,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        },
        &CollectionKernelPlan::Elementwise,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|e| panic!("{dims:?} {fill_dims:?}: {e}"))
}

fn run_fill(dims: &[u64], fill_dims: &[u64]) -> Vec<f32> {
    let count: usize = dims.iter().product::<u64>() as usize;
    let fill_count: usize = fill_dims.iter().product::<u64>() as usize;
    let x: Vec<f32> = (0..count).map(|i| i as f32).collect();
    let v: Vec<f32> = (0..fill_count).map(|i| 100.0 * (i + 1) as f32).collect();
    let mut m = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&x))
        .with_buffer("b1", Buffer::from_f32(&v))
        .with_buffer("b2", Buffer::zeroed(radix_kir::ScalarType::F32, count));
    run(&fill_kernel(dims, fill_dims), &mut m).unwrap();
    m.buffer("b2").unwrap().f32s()
}

#[test]
fn a_per_row_value_is_repeated_across_the_row_and_a_block_cycles() {
    // `[3]` against `[3, 4]` begins the shape: each value fills a row.
    let got = run_fill(&[3, 4], &[3]);
    let want: Vec<f32> = (0..12)
        .map(|i| i as f32 - 100.0 * ((i / 4) + 1) as f32)
        .collect();
    assert_eq!(got, want, "a row value");
    // `[4]` against `[3, 4]` ends it: the block cycles.
    let got = run_fill(&[3, 4], &[4]);
    let want: Vec<f32> = (0..12)
        .map(|i| i as f32 - 100.0 * ((i % 4) + 1) as f32)
        .collect();
    assert_eq!(got, want, "a block");
    // `[2, 3]` against `[2, 3, 4]` begins it.
    let got = run_fill(&[2, 3, 4], &[2, 3]);
    let want: Vec<f32> = (0..24)
        .map(|i| i as f32 - 100.0 * ((i / 4) + 1) as f32)
        .collect();
    assert_eq!(got, want, "a leading block of axes");
}

#[test]
fn a_shape_that_is_both_a_row_and_a_block_is_refused_not_guessed() {
    // `[4]` against `[4, 4]` begins and ends the result's shape.
    let result = std::panic::catch_unwind(|| fill_kernel(&[4, 4], &[4]));
    let message = match result {
        Err(payload) => payload
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default(),
        Ok(_) => String::new(),
    };
    assert!(message.contains("both a row and a block"), "{message:?}");
}
