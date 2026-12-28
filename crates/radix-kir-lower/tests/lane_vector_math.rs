//! Vector absolute value in a lane kernel: the `MirVectorOp::Math(Abs)`
//! statement expands per lane, and each lane's `Collection(Absolute)` call
//! lowers through the scalar `absolute` path — one F32 `MathFn::Abs` per lane
//! and no extremum, with the result vector reassembled from the lanes.
#![allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::ir::MathFn;
use radix_kir::{Determinism, Expr, KernelTier, Program, ScalarType, Stmt, Target};
use radix_kir_lower::lane::{LaneKernel, lower_single_lane_kernel};
use radix_kir_oracle::run as oracle_run;
use radix_kir_oracle::{Buffer, Memory};
use radix_lexer::Span;
use radix_mir::vector_expand::expand_vector_ops;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirFunction, MirFunctionId, MirIntrinsic, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase,
    MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirValidationContext, MirValue, MirValueId, MirValueKind,
    MirVectorOp, MirWorkgroupSize, checked_sites,
};
use radix_types::{IndexExpr, MirMathFunction, NumericWidth, Primitive};

/// The width of the lifted vector.
const LANES: u64 = 3;

/// A lane kernel computing `out[i] = |v[i]|`: the body builds a
/// `vector<f32, 3>` from three input cells, applies one `Math(Abs)` vector
/// operation, then stores each result lane to its output cell. The input is
/// either assembled from tensor cells or passed as a packed vector parameter.
fn abs_kernel(by_value: bool) -> Program {
    let mut types = Types::new();
    let f32_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let width = types.table.intern_index(IndexExpr::Literal(LANES));
    let vector = types.table.vector_with_width(f32_ty, width);
    let out_tensor = types.tensor(f32_ty);
    let vector_mir = mir(vector);

    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir(ty),
        mode: MirParamMode::Owned,
        span: Span::default(),
    };
    let vector_input = MirPlace::temp(MirTempId(0));
    let vector_result = MirPlace::local(MirLocalId(2));
    let lane_read = |lane: u64| {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(2)),
            projections: vec![MirProjection::VectorLane(
                u8::try_from(lane).expect("three lanes"),
            )],
        })
    };
    let mut statements = vec![
        // The lane storage the math lifts over: lanes 0..3 of the input cells.
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: vector_input.clone(),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Vector,
                    ty: vector_mir,
                    fields: MirAggregateFields::Ordered(
                        (0..LANES)
                            .map(|lane| {
                                MirAggregateItem::Operand(cell_operand(
                                    INPUT,
                                    i64::try_from(lane).expect("three lanes"),
                                ))
                            })
                            .collect(),
                    ),
                },
            },
            span: Span::default(),
        },
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(vector_result.clone()),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::VectorOp(MirVectorOp::Math(MirMathFunction::Abs)),
                    args: vec![MirOperand::Place(vector_input)],
                    return_ty: vector_mir,
                },
            },
            span: Span::default(),
        },
    ];
    if by_value {
        statements.remove(0);
        if let MirStatementKind::RuntimeCall { call, .. } = &mut statements[0].kind {
            call.args[0] = MirOperand::Place(MirPlace::local(MirLocalId(INPUT)));
        }
    }
    for lane in 0..LANES {
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: cell(OUTPUT, i64::try_from(lane).expect("three lanes")),
                value: MirValue {
                    id: MirValueId(u32::try_from(lane).expect("three lanes")),
                    kind: MirValueKind::Operand(lane_read(lane)),
                    ty: mir(f32_ty),
                    span: Span::default(),
                },
            },
            span: Span::default(),
        });
    }
    let mut function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            param(INPUT, if by_value { vector } else { out_tensor }),
            param(OUTPUT, out_tensor),
        ],
        locals: vec![MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: vector_mir,
            mutable: true,
            span: Span::default(),
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: vector_mir,
            span: Span::default(),
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: mir(types.table.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };

    if by_value {
        function.locals.push(MirLocal {
            id: MirLocalId(INPUT),
            name: None,
            ty: vector_mir,
            mutable: false,
            span: Span::default(),
        });
    }
    let errors = expand_vector_ops(&types.table, &mut function);
    assert!(errors.is_empty(), "the vector abs expands: {errors:?}");
    assert!(
        function.blocks[0]
            .statements
            .iter()
            .all(|statement| !matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::VectorOp(_))
            )),
        "expansion leaves no vector operation"
    );

    let resource = |binding, role, access, local, element, count| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir(element),
        element_count: count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            INPUT,
            if by_value { vector } else { f32_ty },
            if by_value { 1 } else { CELLS },
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            OUTPUT,
            f32_ty,
            CELLS,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = MirValidationContext::new(&types.table);
    let recoverable: Vec<(u32, String)> = Vec::new();
    let sites = checked_sites(&function, &types.table);
    let slots: Vec<u32> = (0..u32::try_from(sites.len()).expect("few sites"))
        .map(|i| 100 + i)
        .collect();
    let kernel = LaneKernel {
        name: "k",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &recoverable,
        checked_slots: &slots,
    };
    lower_single_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap_or_else(|error| panic!("the kernel does not lower: {error:?}"))
}

/// Every `Math` expression of the program: the lane body's scalar functions.
fn math_functions(program: &Program) -> Vec<MathFn> {
    let mut functions = Vec::new();
    fn walk_expr(expr: &Expr, functions: &mut Vec<MathFn>) {
        match expr {
            Expr::Math { func, args } => {
                functions.push(*func);
                for arg in args {
                    walk_expr(arg, functions);
                }
            }
            Expr::Unary(_, value) | Expr::Convert { value, .. } => walk_expr(value, functions),
            Expr::Arith(_, lhs, rhs)
            | Expr::Fma(lhs, _, rhs)
            | Expr::Compare(_, lhs, rhs)
            | Expr::MulHi(lhs, rhs) => {
                walk_expr(lhs, functions);
                walk_expr(rhs, functions);
            }
            Expr::Select {
                cond,
                then,
                otherwise,
            } => {
                walk_expr(cond, functions);
                walk_expr(then, functions);
                walk_expr(otherwise, functions);
            }
            _ => {}
        }
    }
    fn walk_block(block: &[Stmt], functions: &mut Vec<MathFn>) {
        for stmt in block {
            match stmt {
                Stmt::Let { value, .. } | Stmt::Store { value, .. } => {
                    walk_expr(value, functions);
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    walk_block(then_block, functions);
                    walk_block(else_block, functions);
                }
                Stmt::For { body, .. } | Stmt::Loop { body } => walk_block(body, functions),
                _ => {}
            }
        }
    }
    for stage in &program.stages {
        walk_block(&stage.kernel().expect("kernel stage").body, &mut functions);
    }
    functions
}

#[test]
fn vector_abs_lowers_to_one_f32_abs_per_lane() {
    let program = abs_kernel(false);
    let functions = math_functions(&program);
    assert_eq!(
        functions,
        vec![MathFn::Abs; usize::try_from(LANES).expect("three lanes")],
        "one F32 absolute per lane, no other scalar math (no extremum, no min/max)"
    );
}

#[test]
fn vector_abs_computes_each_lane() {
    let program = abs_kernel(false);
    let bits = |value: f32| i64::from(value.to_bits() as i32);
    let input: Vec<i64> = [-1.5_f32, 2.5, -3.5].iter().map(|v| bits(*v)).collect();
    let mut bytes = Vec::new();
    for value in &input {
        bytes.extend_from_slice(&value.to_le_bytes()[..4]);
    }
    bytes.resize(4 * LANES as usize, 0);
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_bytes(ScalarType::F32, bytes))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, CELLS as usize));
    let execution = oracle_run(&program, &mut memory).expect("oracle run");
    assert_eq!(execution.fault, None, "no fault on an in-domain run");
    let out = memory
        .buffer("b1")
        .expect("output buffer")
        .bytes()
        .chunks(4)
        .map(|chunk| {
            let mut word = [0_u8; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            f32::from_bits(u32::from_le_bytes(word))
        })
        .collect::<Vec<f32>>();
    assert_eq!(&out[..3], &[1.5, 2.5, 3.5], "each lane absolute");
}

#[test]
fn single_lane_vector_parameter_executes_native() {
    let program = abs_kernel(true);
    let stage = radix_kir_clif::kir::compile_lane_stage(&program, &Target::cranelift(), 0)
        .expect("compile");
    let input = [-1.5_f32, 2.5, -3.5];
    let mut output = [0.0_f32; CELLS as usize];
    let rows = [
        radix_kir_clif::abi::PackedArgRepr {
            read: input.as_ptr().cast(),
            scratch: std::ptr::null_mut(),
            len: 12,
            element: 0,
        },
        radix_kir_clif::abi::PackedArgRepr {
            read: output.as_ptr().cast(),
            scratch: output.as_mut_ptr().cast(),
            len: output.len() * 4,
            element: 4,
        },
    ];
    let mut status = [u32::MAX; 4];
    // SAFETY: the packed vector and disjoint writable output remain live for the call.
    unsafe { (stage.entry())(0, 1, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    assert_eq!(
        status[radix_kir_clif::abi::STATUS_KIND],
        radix_kir_clif::abi::STATUS_OK
    );
    assert_eq!(&output[..3], &[1.5, 2.5, 3.5]);
}
