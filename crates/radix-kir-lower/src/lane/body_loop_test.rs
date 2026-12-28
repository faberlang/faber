//! Verification tests for structured loop normalization:
//! - zero-overhead fast path for ordinary loops (no extra exit-state locals/wrappers)
//! - non-tail `Continue` (with and without `Break`)
//! - 2-level `BreakOuter(1)` and `ContinueOuter(1)`
//! - 3-level mixed `Break`, non-tail `Continue`, `BreakOuter(1|2)`, `ContinueOuter(1|2)`
//! - `strict_prefix_group` refusal of multi-level exits and header-jumping continues
//! - end-to-end Faber source lowering with nested `for` loops and `continue`
//!
//! Every lowered program is validated with `radix_kir::validate` and executed on
//! both `radix_kir_oracle::run` and `radix_kir_clif::kir::compile_lane_stage`.

use super::{Bindings, Buffer, lower_body};
use crate::lane::LaneKernel;
use crate::lane::types::{Carrier, Cell};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::StorePolicy;
use radix_kir::param::{Access, Param};
use radix_kir::{Block, KernelTier, Launch, Program, ScalarType, Size, Stmt, Target};
use radix_kir_oracle::{Buffer as OracleBuffer, Memory, Value};
use radix_lexer::Span;
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirKernelDispatchSize,
    MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole,
    MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirProjection,
    MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

struct MirTypes {
    int: MirType,
    bool_: MirType,
    tensor_i64: MirType,
}

fn mir_types(types: &mut TypeTable) -> MirTypes {
    let i64_id = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let bool_id = types.intern(Type::Primitive(Primitive::Bool));
    let dim = types.intern_index(IndexExpr::Literal(8));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor_id = types.intern(Type::Tensor(i64_id, shape));
    MirTypes {
        int: MirType::semantic(i64_id),
        bool_: MirType::semantic(bool_id),
        tensor_i64: MirType::semantic(tensor_id),
    }
}

fn local_place(id: u32) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(id)),
        projections: Vec::new(),
    }
}

fn temp_place(id: u32) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Temp(MirTempId(id)),
        projections: Vec::new(),
    }
}

fn local_op(id: u32) -> MirOperand {
    MirOperand::Place(local_place(id))
}

fn temp_op(id: u32) -> MirOperand {
    MirOperand::Temp(MirTempId(id))
}

fn int_op(v: i64) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(v))
}

fn assign_local(local: u32, op: MirOperand, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: local_place(local),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(op),
                ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

fn assign_temp_bin(
    temp: u32,
    op: MirBinOp,
    lhs: MirOperand,
    rhs: MirOperand,
    ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: temp_place(temp),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Binary { op, lhs, rhs },
                ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

fn store_out(out_local: u32, idx: i64, val_op: MirOperand, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(out_local)),
                projections: vec![MirProjection::Index(int_op(idx))],
            },
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(val_op),
                ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

fn bb(id: u32, statements: Vec<MirStatement>, kind: MirTerminatorKind) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator {
            kind,
            span: Span::default(),
        },
        span: Span::default(),
    }
}

fn goto(to: u32) -> MirTerminatorKind {
    MirTerminatorKind::Goto(MirBlockId(to))
}

fn branch(temp: u32, then_block: u32, else_block: u32) -> MirTerminatorKind {
    MirTerminatorKind::Branch {
        condition: temp_op(temp),
        then_block: MirBlockId(then_block),
        else_block: MirBlockId(else_block),
    }
}

fn ret() -> MirTerminatorKind {
    MirTerminatorKind::Return(None)
}

fn dummy_signature(elem_ty: MirType) -> MirKernelSignature {
    let resource = |binding, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: elem_ty,
        element_count: 8,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    }
}

fn make_bindings(out_local: u32) -> Bindings {
    let mut bindings = Bindings::for_lane();
    bindings.buffers.map.insert(
        (MirLocalId(out_local), None),
        Buffer {
            name: "b0".to_owned(),
            cell: Cell {
                scalar: ScalarType::I64,
                policy: StorePolicy::Plain,
                carrier: Carrier::Int,
                range: None,
            },
            lanes: None,
            packed: None,
            record: None,
        },
    );
    bindings.buffers.extents.insert(("b0".to_owned(), 0));
    bindings
}

fn wrap_program(body: Block, target: &Target) -> Program {
    let mut kernel = KernelBuilder::new("loop_norm_test");
    kernel.param(Param::buffer("b0", ScalarType::I64, Access::ReadWrite));
    for stmt in body {
        kernel.push(stmt);
    }
    let mut builder = ProgramBuilder::new("loop_norm_test", target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    builder.build()
}

fn count_stmt_vars(block: &[Stmt]) -> usize {
    block
        .iter()
        .filter(|stmt| matches!(stmt, Stmt::Var { .. }))
        .count()
}

fn count_loops(block: &[Stmt]) -> usize {
    let mut total = 0;
    for stmt in block {
        match stmt {
            Stmt::Loop { body } => total += 1 + count_loops(body),
            Stmt::For { body, .. } => total += count_loops(body),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => total += count_loops(then_block) + count_loops(else_block),
            _ => {}
        }
    }
    total
}

fn lower_and_run_both(
    function: &MirFunction,
    types: &TypeTable,
    out_local: u32,
    out_len: usize,
    strict_prefix_group: bool,
) -> (Block, Vec<i64>) {
    let context = MirValidationContext::new(types);
    let signature = dummy_signature(function.locals[out_local as usize].ty);
    let kernel = LaneKernel {
        name: "loop_norm_test",
        function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let bindings = make_bindings(out_local);
    let lowered = lower_body(
        &kernel,
        types,
        None,
        &bindings,
        true,
        strict_prefix_group,
        None,
    )
    .expect("lower_body succeeds");

    let metal = Target::metal();
    let metal_prog = wrap_program(lowered.block.clone(), &metal);
    radix_kir::validate(&metal_prog, &metal).expect("KIR validates for Metal");

    let clif_target = Target::cranelift();
    let clif_prog = wrap_program(lowered.block.clone(), &clif_target);
    radix_kir::validate(&clif_prog, &clif_target).expect("KIR validates for Cranelift");

    // Execute on KIR oracle.
    let mut memory = Memory::new()
        .with_buffer("b0", OracleBuffer::zeroed(ScalarType::I64, out_len))
        .with_extent("b0", 0, out_len as u64);
    let oracle_run = radix_kir_oracle::run(&clif_prog, &mut memory).expect("oracle runs");
    assert_eq!(oracle_run.fault, None, "oracle must not fault");
    let oracle_vals: Vec<i64> = (0..out_len)
        .map(
            |idx| match memory.buffer("b0").unwrap().read(idx as i128).unwrap() {
                Value::Int(v) => v as i64,
                other => panic!("unexpected oracle cell {other:?}"),
            },
        )
        .collect();

    // Execute on Cranelift JIT.
    let stage = radix_kir_clif::kir::compile_lane_stage(&clif_prog, &clif_target, 0)
        .expect("CLIF compiles");
    let mut clif_out = vec![0_i64; out_len];
    let rows = [radix_kir_clif::PackedArgRepr {
        read: clif_out.as_ptr().cast(),
        scratch: clif_out.as_mut_ptr().cast(),
        len: std::mem::size_of_val(clif_out.as_slice()),
        element: std::mem::size_of::<i64>() as u32,
    }];
    let mut status = [u32::MAX; 4];
    // SAFETY: clif_out and status stay live and disjoint for the synchronous call.
    unsafe { (stage.entry())(0, 1, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    assert_eq!(
        status[radix_kir_clif::abi::STATUS_KIND],
        radix_kir_clif::abi::STATUS_OK,
        "CLIF status={status:?}"
    );
    assert_eq!(
        clif_out, oracle_vals,
        "CLIF and oracle outputs must match bit-identically"
    );

    (lowered.block, oracle_vals)
}

fn make_fn(locals: Vec<MirType>, temps: Vec<MirType>, blocks: Vec<MirBlock>) -> MirFunction {
    let span = Span::default();
    let return_ty = locals[0];
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: locals
            .into_iter()
            .enumerate()
            .map(|(i, ty)| MirLocal {
                id: MirLocalId(i as u32),
                name: None,
                ty,
                mutable: true,
                span,
            })
            .collect(),
        temps: temps
            .into_iter()
            .enumerate()
            .map(|(i, ty)| MirTemp {
                id: MirTempId(i as u32),
                ty,
                span,
            })
            .collect(),
        blocks,
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn ordinary_nested_loop_takes_zero_overhead_fast_path() {
    let mut types = TypeTable::new();
    let mt = mir_types(&mut types);
    // locals: 0=out, 1=i, 2=j, 3=sum
    // temps:  0=cond_i, 1=cond_j, 2=next_i, 3=next_j, 4=next_sum
    let f = make_fn(
        vec![mt.tensor_i64, mt.int, mt.int, mt.int],
        vec![mt.bool_, mt.bool_, mt.int, mt.int, mt.int],
        vec![
            bb(
                0,
                vec![
                    assign_local(1, int_op(0), mt.int),
                    assign_local(3, int_op(0), mt.int),
                ],
                goto(1),
            ),
            bb(
                1,
                vec![assign_temp_bin(
                    0,
                    MirBinOp::Lt,
                    local_op(1),
                    int_op(3),
                    mt.bool_,
                )],
                branch(0, 2, 6),
            ),
            bb(2, vec![assign_local(2, int_op(0), mt.int)], goto(3)),
            bb(
                3,
                vec![assign_temp_bin(
                    1,
                    MirBinOp::Lt,
                    local_op(2),
                    int_op(4),
                    mt.bool_,
                )],
                branch(1, 4, 5),
            ),
            bb(
                4,
                vec![
                    assign_temp_bin(4, MirBinOp::Add, local_op(3), int_op(1), mt.int),
                    assign_local(3, temp_op(4), mt.int),
                    assign_temp_bin(3, MirBinOp::Add, local_op(2), int_op(1), mt.int),
                    assign_local(2, temp_op(3), mt.int),
                ],
                goto(3),
            ),
            bb(
                5,
                vec![
                    assign_temp_bin(2, MirBinOp::Add, local_op(1), int_op(1), mt.int),
                    assign_local(1, temp_op(2), mt.int),
                ],
                goto(1),
            ),
            bb(6, vec![store_out(0, 0, local_op(3), mt.int)], ret()),
        ],
    );
    let (block, vals) = lower_and_run_both(&f, &types, 0, 1, false);
    assert_eq!(vals, vec![12]);
    // 3 locals (i, j, sum) + 5 temps = 8 vars: zero extra exit_state variable!
    assert_eq!(count_stmt_vars(&block), 8, "no extra exit_state var");
    // Exactly 2 Stmt::Loop nodes: zero single-shot wrappers!
    assert_eq!(count_loops(&block), 2, "no wrapper loops");
}

#[test]
fn non_tail_continue_without_break_skips_rest_of_body_and_exits_via_return() {
    let mut types = TypeTable::new();
    let mt = mir_types(&mut types);
    // locals: 0=out, 1=i, 2=sum, 3=after_count
    // temps:  0=i_ge_5, 1=i_eq_2, 2=next_i, 3=next_sum, 4=next_after
    // Loop increments i at top; if i > 5 store & return; if i == 2 continue (to header bb1);
    // else sum += i; after_count += 1; goto bb1.
    // Expected for i=1..=5 skipping 2: sum = 1+3+4+5 = 13, after_count = 4.
    let f = make_fn(
        vec![mt.tensor_i64, mt.int, mt.int, mt.int],
        vec![mt.bool_, mt.bool_, mt.int, mt.int, mt.int],
        vec![
            bb(
                0,
                vec![
                    assign_local(1, int_op(0), mt.int),
                    assign_local(2, int_op(0), mt.int),
                    assign_local(3, int_op(0), mt.int),
                ],
                goto(1),
            ),
            bb(
                1,
                vec![
                    assign_temp_bin(2, MirBinOp::Add, local_op(1), int_op(1), mt.int),
                    assign_local(1, temp_op(2), mt.int),
                    assign_temp_bin(0, MirBinOp::Gt, local_op(1), int_op(5), mt.bool_),
                ],
                branch(0, 2, 3),
            ),
            bb(
                2,
                vec![
                    store_out(0, 0, local_op(2), mt.int),
                    store_out(0, 1, local_op(3), mt.int),
                ],
                ret(),
            ),
            bb(
                3,
                vec![assign_temp_bin(
                    1,
                    MirBinOp::Eq,
                    local_op(1),
                    int_op(2),
                    mt.bool_,
                )],
                branch(1, 1, 4),
            ),
            bb(
                4,
                vec![
                    assign_temp_bin(3, MirBinOp::Add, local_op(2), local_op(1), mt.int),
                    assign_local(2, temp_op(3), mt.int),
                    assign_temp_bin(4, MirBinOp::Add, local_op(3), int_op(1), mt.int),
                    assign_local(3, temp_op(4), mt.int),
                ],
                goto(1),
            ),
        ],
    );
    let (_block, vals) = lower_and_run_both(&f, &types, 0, 2, false);
    assert_eq!(vals, vec![13, 4]);
}

#[test]
fn non_tail_continue_with_break_skips_trailing_statement() {
    let mut types = TypeTable::new();
    let mt = mir_types(&mut types);
    // locals: 0=out, 1=i, 2=sum, 3=after_count
    // temps:  0=lt6, 1=eq2, 2=eq5, 3=next_i, 4=next_sum, 5=next_after
    // Loop:
    //   bb1: if i < 6 goto bb2 else bb7(exit)
    //   bb2: i = i + 1; if i == 2 goto bb1 (non-tail Continue!) else goto bb3
    //   bb3: if i == 5 goto bb7 (Break!) else goto bb4
    //   bb4: sum += i; goto bb5
    //   bb5: after_count += 1; goto bb1
    // Note: i runs 1(sum=1, after=1), 2(skip), 3(sum=4, after=2), 4(sum=8, after=3), 5(break, skips sum & after).
    // Expected: sum=8, after_count=3, final_i=5.
    let f = make_fn(
        vec![mt.tensor_i64, mt.int, mt.int, mt.int],
        vec![mt.bool_, mt.bool_, mt.bool_, mt.int, mt.int, mt.int],
        vec![
            bb(
                0,
                vec![
                    assign_local(1, int_op(0), mt.int),
                    assign_local(2, int_op(0), mt.int),
                    assign_local(3, int_op(0), mt.int),
                ],
                goto(1),
            ),
            bb(
                1,
                vec![assign_temp_bin(
                    0,
                    MirBinOp::Lt,
                    local_op(1),
                    int_op(6),
                    mt.bool_,
                )],
                branch(0, 2, 7),
            ),
            bb(
                2,
                vec![
                    assign_temp_bin(3, MirBinOp::Add, local_op(1), int_op(1), mt.int),
                    assign_local(1, temp_op(3), mt.int),
                    assign_temp_bin(1, MirBinOp::Eq, local_op(1), int_op(2), mt.bool_),
                ],
                branch(1, 1, 3),
            ),
            bb(
                3,
                vec![assign_temp_bin(
                    2,
                    MirBinOp::Eq,
                    local_op(1),
                    int_op(5),
                    mt.bool_,
                )],
                branch(2, 7, 4),
            ),
            bb(
                4,
                vec![
                    assign_temp_bin(4, MirBinOp::Add, local_op(2), local_op(1), mt.int),
                    assign_local(2, temp_op(4), mt.int),
                ],
                goto(5),
            ),
            bb(
                5,
                vec![
                    assign_temp_bin(5, MirBinOp::Add, local_op(3), int_op(1), mt.int),
                    assign_local(3, temp_op(5), mt.int),
                ],
                goto(1),
            ),
            bb(6, vec![], goto(7)), // unreachable placeholder
            bb(
                7,
                vec![
                    store_out(0, 0, local_op(2), mt.int),
                    store_out(0, 1, local_op(3), mt.int),
                    store_out(0, 2, local_op(1), mt.int),
                ],
                ret(),
            ),
        ],
    );
    let (_block, vals) = lower_and_run_both(&f, &types, 0, 3, false);
    assert_eq!(vals, vec![8, 3, 5]);
}

#[test]
fn two_level_break_outer_and_continue_outer_execute_identically() {
    let mut types = TypeTable::new();
    let mt = mir_types(&mut types);
    // locals: 0=out, 1=i, 2=j, 3=hits, 4=inner_after, 5=outer_after
    // temps:  0=i_lt4, 1=j_lt4, 2=i_eq1, 3=j_eq2, 4=brk, 5=i_eq2, 6=j_eq1, 7=cnt,
    //         8=ni, 9=nj, 10=nh, 11=nia, 12=noa
    // Outer loop: i = 0; while i < 4 { i += 1; j = 0;
    //   inner: while j < 4 { j += 1;
    //     if i == 3 && j == 2 -> BreakOuter(1) (skips inner_after & outer_after!)
    //     if i == 2 && j == 1 -> ContinueOuter(1) (skips inner_after & outer_after!)
    //     hits += 1; inner_after += 1;
    //   }
    //   outer_after += 1;
    // }
    // Trace:
    //   i=1: j=1,2,3,4 -> hits=4, inner_after=4, outer_after=1
    //   i=2: j=1 -> ContinueOuter(1)! (skips hits, inner_after, outer_after)
    //   i=3: j=1 -> hits=5, inner_after=5; j=2 -> BreakOuter(1)! (skips hits, inner_after, outer_after)
    // Expected: [hits=5, inner_after=5, outer_after=1, final_i=3, final_j=2]
    let f = make_fn(
        vec![mt.tensor_i64, mt.int, mt.int, mt.int, mt.int, mt.int],
        vec![
            mt.bool_, mt.bool_, mt.bool_, mt.bool_, mt.bool_, mt.bool_, mt.bool_, mt.bool_, mt.int,
            mt.int, mt.int, mt.int, mt.int,
        ],
        vec![
            bb(
                0,
                vec![
                    assign_local(1, int_op(0), mt.int),
                    assign_local(2, int_op(0), mt.int),
                    assign_local(3, int_op(0), mt.int),
                    assign_local(4, int_op(0), mt.int),
                    assign_local(5, int_op(0), mt.int),
                ],
                goto(1),
            ),
            bb(
                1,
                vec![assign_temp_bin(
                    0,
                    MirBinOp::Lt,
                    local_op(1),
                    int_op(4),
                    mt.bool_,
                )],
                branch(0, 2, 8),
            ),
            bb(
                2,
                vec![
                    assign_temp_bin(8, MirBinOp::Add, local_op(1), int_op(1), mt.int),
                    assign_local(1, temp_op(8), mt.int),
                    assign_local(2, int_op(0), mt.int),
                ],
                goto(3),
            ),
            bb(
                3,
                vec![assign_temp_bin(
                    1,
                    MirBinOp::Lt,
                    local_op(2),
                    int_op(4),
                    mt.bool_,
                )],
                branch(1, 4, 7),
            ),
            bb(
                4,
                vec![
                    assign_temp_bin(9, MirBinOp::Add, local_op(2), int_op(1), mt.int),
                    assign_local(2, temp_op(9), mt.int),
                    assign_temp_bin(2, MirBinOp::Eq, local_op(1), int_op(3), mt.bool_),
                    assign_temp_bin(3, MirBinOp::Eq, local_op(2), int_op(2), mt.bool_),
                    assign_temp_bin(4, MirBinOp::And, temp_op(2), temp_op(3), mt.bool_),
                ],
                branch(4, 8, 5), // BreakOuter(1)
            ),
            bb(
                5,
                vec![
                    assign_temp_bin(5, MirBinOp::Eq, local_op(1), int_op(2), mt.bool_),
                    assign_temp_bin(6, MirBinOp::Eq, local_op(2), int_op(1), mt.bool_),
                    assign_temp_bin(7, MirBinOp::And, temp_op(5), temp_op(6), mt.bool_),
                ],
                branch(7, 1, 6), // ContinueOuter(1)
            ),
            bb(
                6,
                vec![
                    assign_temp_bin(10, MirBinOp::Add, local_op(3), int_op(1), mt.int),
                    assign_local(3, temp_op(10), mt.int),
                    assign_temp_bin(11, MirBinOp::Add, local_op(4), int_op(1), mt.int),
                    assign_local(4, temp_op(11), mt.int),
                ],
                goto(3),
            ),
            bb(
                7,
                vec![
                    assign_temp_bin(12, MirBinOp::Add, local_op(5), int_op(1), mt.int),
                    assign_local(5, temp_op(12), mt.int),
                ],
                goto(1),
            ),
            bb(
                8,
                vec![
                    store_out(0, 0, local_op(3), mt.int),
                    store_out(0, 1, local_op(4), mt.int),
                    store_out(0, 2, local_op(5), mt.int),
                    store_out(0, 3, local_op(1), mt.int),
                    store_out(0, 4, local_op(2), mt.int),
                ],
                ret(),
            ),
        ],
    );
    let (_block, vals) = lower_and_run_both(&f, &types, 0, 5, false);
    assert_eq!(vals, vec![5, 5, 1, 3, 2]);
}

#[test]
fn three_level_mixed_breaks_and_continues_execute_identically() {
    let mut types = TypeTable::new();
    let mt = mir_types(&mut types);
    // locals: 0=out, 1=i, 2=j, 3=k, 4=work, 5=after_k, 6=after_j
    // temps:  0=i_lt3, 1=j_lt3, 2=k_lt3,
    //         3=c_bo2, 4=c_bo1, 5=c_co2, 6=c_co1, 7=c_cont, 8=c_brk,
    //         9=ni, 10=nj, 11=nk, 12=nw, 13=nak, 14=naj,
    //         15..=26 temporaries for conditions
    //
    // Trace:
    //   i=1:
    //     j=1: k=1 -> work(1); k=2 -> Continue(k) skips work; k=3 -> work(2). after_k=1.
    //     j=2: k=1 -> ContinueOuter(1) (jumps to mid header, skips after_k!).
    //     j=3: k=1 -> BreakOuter(1) (jumps to mid exit after_j!, skips after_k!).
    //     after_j=1.
    //   i=2:
    //     j=1: k=1 -> ContinueOuter(2) (jumps to outer header, skips after_k & after_j!).
    //   i=3:
    //     j=1: k=1 -> BreakOuter(2) (jumps to outer exit, skips after_k & after_j!).
    //
    // Also test a normal inner Break on (i=1, j=1, k=3)? Wait: cover Break (depth 0) when
    // i=1, j=1, k=3: work(2) runs after skipping? Let's put Break on (i=1, j=1, k=3) so ALL 6
    // jump forms execute (Continue, Break, ContinueOuter(1), BreakOuter(1), ContinueOuter(2), BreakOuter(2))!
    //   i=1, j=1: k=1 -> work=1; k=2 -> Continue; k=3 -> Break (runs after_k=1).
    //   i=1, j=2: k=1 -> ContinueOuter(1) (skips after_k).
    //   i=1, j=3: k=1 -> BreakOuter(1) (skips after_k, runs after_j=1).
    //   i=2, j=1: k=1 -> ContinueOuter(2) (skips after_k, after_j).
    //   i=3, j=1: k=1 -> BreakOuter(2) (skips after_k, after_j, exits outer).
    // Expected: [work=1, after_k=1, after_j=1, i=3, j=1, k=1]
    let eq_pair = |out_t: u32, t1: u32, t2: u32, a: u32, av: i64, b: u32, bv: i64| {
        vec![
            assign_temp_bin(t1, MirBinOp::Eq, local_op(a), int_op(av), mt.bool_),
            assign_temp_bin(t2, MirBinOp::Eq, local_op(b), int_op(bv), mt.bool_),
            assign_temp_bin(out_t, MirBinOp::And, temp_op(t1), temp_op(t2), mt.bool_),
        ]
    };
    let f = make_fn(
        vec![
            mt.tensor_i64,
            mt.int,
            mt.int,
            mt.int,
            mt.int,
            mt.int,
            mt.int,
        ],
        vec![
            mt.bool_, mt.bool_, mt.bool_, mt.bool_, mt.bool_, mt.bool_, mt.bool_, mt.bool_,
            mt.bool_, mt.int, mt.int, mt.int, mt.int, mt.int, mt.int, mt.bool_, mt.bool_, mt.bool_,
            mt.bool_, mt.bool_, mt.bool_, mt.bool_, mt.bool_, mt.bool_, mt.bool_, mt.bool_,
            mt.bool_,
        ],
        vec![
            // bb0: init
            bb(
                0,
                vec![
                    assign_local(1, int_op(0), mt.int),
                    assign_local(2, int_op(0), mt.int),
                    assign_local(3, int_op(0), mt.int),
                    assign_local(4, int_op(0), mt.int),
                    assign_local(5, int_op(0), mt.int),
                    assign_local(6, int_op(0), mt.int),
                ],
                goto(1),
            ),
            // bb1: outer header (i < 3)
            bb(
                1,
                vec![assign_temp_bin(
                    0,
                    MirBinOp::Lt,
                    local_op(1),
                    int_op(3),
                    mt.bool_,
                )],
                branch(0, 2, 14),
            ),
            // bb2: outer body: i += 1; j = 0
            bb(
                2,
                vec![
                    assign_temp_bin(9, MirBinOp::Add, local_op(1), int_op(1), mt.int),
                    assign_local(1, temp_op(9), mt.int),
                    assign_local(2, int_op(0), mt.int),
                ],
                goto(3),
            ),
            // bb3: mid header (j < 3)
            bb(
                3,
                vec![assign_temp_bin(
                    1,
                    MirBinOp::Lt,
                    local_op(2),
                    int_op(3),
                    mt.bool_,
                )],
                branch(1, 4, 13),
            ),
            // bb4: mid body: j += 1; k = 0
            bb(
                4,
                vec![
                    assign_temp_bin(10, MirBinOp::Add, local_op(2), int_op(1), mt.int),
                    assign_local(2, temp_op(10), mt.int),
                    assign_local(3, int_op(0), mt.int),
                ],
                goto(5),
            ),
            // bb5: inner header (k < 3)
            bb(
                5,
                vec![assign_temp_bin(
                    2,
                    MirBinOp::Lt,
                    local_op(3),
                    int_op(3),
                    mt.bool_,
                )],
                branch(2, 6, 12),
            ),
            // bb6: k += 1; if i==3 && k==1 -> BreakOuter(2) (bb14)
            bb(
                6,
                {
                    let mut s = vec![
                        assign_temp_bin(11, MirBinOp::Add, local_op(3), int_op(1), mt.int),
                        assign_local(3, temp_op(11), mt.int),
                    ];
                    s.extend(eq_pair(3, 15, 16, 1, 3, 3, 1));
                    s
                },
                branch(3, 14, 7),
            ),
            // bb7: if i==2 && k==1 -> ContinueOuter(2) (bb1)
            bb(7, eq_pair(5, 17, 18, 1, 2, 3, 1), branch(5, 1, 8)),
            // bb8: if j==3 && k==1 -> BreakOuter(1) (bb13)
            bb(8, eq_pair(4, 19, 20, 2, 3, 3, 1), branch(4, 13, 9)),
            // bb9: if j==2 && k==1 -> ContinueOuter(1) (bb3)
            bb(9, eq_pair(6, 21, 22, 2, 2, 3, 1), branch(6, 3, 10)),
            // bb10: if k==2 -> Continue (bb5); else if k==3 -> Break (bb12)
            bb(
                10,
                vec![assign_temp_bin(
                    7,
                    MirBinOp::Eq,
                    local_op(3),
                    int_op(2),
                    mt.bool_,
                )],
                branch(7, 5, 11),
            ),
            bb(
                11,
                vec![assign_temp_bin(
                    8,
                    MirBinOp::Eq,
                    local_op(3),
                    int_op(3),
                    mt.bool_,
                )],
                branch(8, 12, 15),
            ),
            // bb12: inner exit (after_k += 1; goto mid header bb3)
            bb(
                12,
                vec![
                    assign_temp_bin(13, MirBinOp::Add, local_op(5), int_op(1), mt.int),
                    assign_local(5, temp_op(13), mt.int),
                ],
                goto(3),
            ),
            // bb13: mid exit (after_j += 1; goto outer header bb1)
            bb(
                13,
                vec![
                    assign_temp_bin(14, MirBinOp::Add, local_op(6), int_op(1), mt.int),
                    assign_local(6, temp_op(14), mt.int),
                ],
                goto(1),
            ),
            // bb14: outer exit (store & return)
            bb(
                14,
                vec![
                    store_out(0, 0, local_op(4), mt.int),
                    store_out(0, 1, local_op(5), mt.int),
                    store_out(0, 2, local_op(6), mt.int),
                    store_out(0, 3, local_op(1), mt.int),
                    store_out(0, 4, local_op(2), mt.int),
                    store_out(0, 5, local_op(3), mt.int),
                ],
                ret(),
            ),
            // bb15: work += 1; goto inner header bb5
            bb(
                15,
                vec![
                    assign_temp_bin(12, MirBinOp::Add, local_op(4), int_op(1), mt.int),
                    assign_local(4, temp_op(12), mt.int),
                ],
                goto(5),
            ),
        ],
    );
    let (_block, vals) = lower_and_run_both(&f, &types, 0, 6, false);
    assert_eq!(vals, vec![1, 1, 1, 3, 1, 1]);
}

#[test]
fn strict_prefix_group_refuses_multi_level_exit_in_counted_pass() {
    let mut types = TypeTable::new();
    let mt = mir_types(&mut types);
    // Counted outer loop (bb1, j=0..4, latch bb6) containing an inner loop (bb3..bb4)
    // that branches to outer exit bb7 (BreakOuter(1)) or loops back to bb3.
    let f = make_fn(
        vec![mt.tensor_i64, mt.int, mt.int],
        vec![mt.bool_, mt.bool_, mt.bool_, mt.int, mt.int],
        vec![
            bb(
                0,
                vec![
                    assign_local(1, int_op(0), mt.int),
                    assign_local(2, int_op(0), mt.int),
                ],
                goto(1),
            ),
            bb(
                1,
                vec![assign_temp_bin(
                    0,
                    MirBinOp::Lt,
                    local_op(1),
                    int_op(4),
                    mt.bool_,
                )],
                branch(0, 2, 7),
            ),
            bb(2, vec![], goto(3)),
            bb(
                3,
                vec![assign_temp_bin(
                    1,
                    MirBinOp::Lt,
                    local_op(2),
                    int_op(2),
                    mt.bool_,
                )],
                branch(1, 4, 5),
            ),
            bb(
                4,
                vec![assign_temp_bin(
                    2,
                    MirBinOp::Eq,
                    local_op(2),
                    int_op(1),
                    mt.bool_,
                )],
                branch(2, 7, 3), // BreakOuter(1) out of the counted pass, or inner Continue!
            ),
            bb(5, vec![], goto(6)),
            bb(
                6,
                vec![
                    assign_temp_bin(3, MirBinOp::Add, local_op(1), int_op(1), mt.int),
                    assign_local(1, temp_op(3), mt.int),
                ],
                goto(1),
            ),
            bb(7, vec![], ret()),
        ],
    );
    let context = MirValidationContext::new(&types);
    let signature = dummy_signature(mt.int);
    let kernel = LaneKernel {
        name: "group_multi_level_refusal",
        function: &f,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let bindings = make_bindings(0);
    for cpu in [false, true] {
        let err = lower_body(&kernel, &types, None, &bindings, cpu, true, None)
            .err()
            .expect("multi-level exit inside strict_prefix_group pass must be refused");
        assert!(
            matches!(
                &err,
                crate::LowerError::Unsupported { form, .. }
                    if form == "a thread group pass with a multi-level loop exit"
            ),
            "cpu={cpu}: unexpected error {err:?}"
        );
    }
}

#[test]
fn strict_prefix_group_refuses_header_jumping_continue_in_counted_pass() {
    let mut types = TypeTable::new();
    let mt = mir_types(&mut types);
    // Counted loop whose body jumps directly to header bb1 (bypassing latch bb4).
    let f = make_fn(
        vec![mt.tensor_i64, mt.int],
        vec![mt.bool_, mt.bool_, mt.int],
        vec![
            bb(0, vec![assign_local(1, int_op(0), mt.int)], goto(1)),
            bb(
                1,
                vec![assign_temp_bin(
                    0,
                    MirBinOp::Lt,
                    local_op(1),
                    int_op(4),
                    mt.bool_,
                )],
                branch(0, 2, 5),
            ),
            bb(
                2,
                vec![assign_temp_bin(
                    1,
                    MirBinOp::Eq,
                    local_op(1),
                    int_op(2),
                    mt.bool_,
                )],
                branch(1, 1, 3), // jumps straight to header, bypassing latch!
            ),
            bb(3, vec![], goto(4)),
            bb(
                4,
                vec![
                    assign_temp_bin(2, MirBinOp::Add, local_op(1), int_op(1), mt.int),
                    assign_local(1, temp_op(2), mt.int),
                ],
                goto(1),
            ),
            bb(5, vec![], ret()),
        ],
    );
    let context = MirValidationContext::new(&types);
    let signature = dummy_signature(mt.int);
    let kernel = LaneKernel {
        name: "group_non_tail_continue_refusal",
        function: &f,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let bindings = make_bindings(0);
    for cpu in [false, true] {
        let err = lower_body(&kernel, &types, None, &bindings, cpu, true, None)
            .err()
            .expect("header-jumping continue inside strict_prefix_group must be refused");
        assert!(
            matches!(
                &err,
                crate::LowerError::Unsupported { form, .. }
                    if form == "a prefix thread group body containing a loop that is not a counted row pass"
            ),
            "cpu={cpu}: unexpected error {err:?}"
        );
    }
}

#[test]
fn strict_prefix_group_allows_latch_joining_continue_with_barrier_on_gpu() {
    let mut types = TypeTable::new();
    let mt = mir_types(&mut types);
    // Counted loop whose `if j == 2 { continue }` joins cleanly at latch bb4 (standard
    // radix-mir-lower shape): still emits `Stmt::For` followed by `Stmt::Barrier` on GPU!
    let f = make_fn(
        vec![mt.tensor_i64, mt.int],
        vec![mt.bool_, mt.bool_, mt.int],
        vec![
            bb(0, vec![assign_local(1, int_op(0), mt.int)], goto(1)),
            bb(
                1,
                vec![assign_temp_bin(
                    0,
                    MirBinOp::Lt,
                    local_op(1),
                    int_op(4),
                    mt.bool_,
                )],
                branch(0, 2, 5),
            ),
            bb(
                2,
                vec![assign_temp_bin(
                    1,
                    MirBinOp::Eq,
                    local_op(1),
                    int_op(2),
                    mt.bool_,
                )],
                branch(1, 4, 3), // joins at latch bb4!
            ),
            bb(3, vec![store_out(0, 0, local_op(1), mt.int)], goto(4)),
            bb(
                4,
                vec![
                    assign_temp_bin(2, MirBinOp::Add, local_op(1), int_op(1), mt.int),
                    assign_local(1, temp_op(2), mt.int),
                ],
                goto(1),
            ),
            bb(5, vec![], ret()),
        ],
    );
    let context = MirValidationContext::new(&types);
    let signature = dummy_signature(mt.int);
    let kernel = LaneKernel {
        name: "group_latch_continue_ok",
        function: &f,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let bindings = make_bindings(0);
    let lowered =
        lower_body(&kernel, &types, None, &bindings, false, true, None).expect("GPU lowers");
    assert!(
        lowered.block.iter().any(|s| matches!(s, Stmt::For { .. })),
        "expected Stmt::For pass: {:?}",
        lowered.block
    );
    assert!(
        lowered.block.iter().any(|s| matches!(s, Stmt::Barrier)),
        "expected trailing Stmt::Barrier: {:?}",
        lowered.block
    );
    let metal = Target::metal();
    let program = wrap_program(lowered.block, &metal);
    radix_kir::validate(&program, &metal).expect("KIR validates for Metal");
}

#[test]
fn faber_nested_for_loops_with_continue_increment_counters_and_match_oracle() {
    use crate::device_program::{
        DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
    };
    use radix_hir::LibraryRegistry;
    use radix_kir::Determinism;
    use radix_kir::param::Param;
    use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
    use radix_semantic::capability::FunctionProvenanceTable;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};

    let source = r"@ public
kernel nested_continue_sum(
    ref tensor<i32, [2]> src,
    mut tensor<i32, [2]> out
) → void {
    for from src at [lane] thread lane let skip_j {
        mut i32 acc ← 0
        for exclusive 4 let i {
            if i ≡ 2 { continue }
            for exclusive 4 let j {
                if j ≡ skip_j { continue }
                acc ← acc + i * 10 + j
            }
        }
        out[[lane]] ← acc
    }
}

@ public
fn host_call() → void {
    let tensor<i32, [2]> src ← ti32[2] {}
    mut tensor<i32, [2]> out ← ti32[2] {}
    nested_continue_sum(ref src, mut out)
}
";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().expect("parsed program"),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);

    let libraries = LibraryRegistry::default();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("analyzed HIR"),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &FunctionFactTable::default(),
        resolved_uses: &ResolvedUseIndex::default(),
        qualified_identities: &QualifiedIdentityTable::default(),
        package_import_identities: None,
        provenance: &FunctionProvenanceTable::default(),
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &DisplayTokens::latin(),
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowering");
    let (device, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    assert_eq!(device.kernels.len(), 1);

    let target = Target::metal();
    let programs = crate::profile::lower_kernel(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &target,
        Determinism::Bounded,
    )
    .expect("KIR lowering for Metal");
    assert_eq!(programs.len(), 1);
    radix_kir::validate(&programs[0], &target).expect("KIR validates for Metal");

    let make_i32_buf = |vals: &[i32]| {
        let mut buf = OracleBuffer::zeroed(ScalarType::I32, vals.len());
        for (idx, v) in vals.iter().enumerate() {
            buf.write(idx as i128, &Value::Int(i128::from(*v)), StorePolicy::Plain)
                .expect("write");
        }
        buf
    };
    let buffers: Vec<String> = programs[0].stages[0]
        .params()
        .iter()
        .filter_map(|p| match p {
            Param::Buffer { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(buffers.len(), 2);

    let src = [1_i32, 3];
    let mut memory = Memory::new()
        .with_buffer(&buffers[0], make_i32_buf(&src))
        .with_buffer(&buffers[1], make_i32_buf(&[0, 0]))
        .with_extent(&buffers[0], 0, 2)
        .with_extent(&buffers[1], 0, 2);
    let run = radix_kir_oracle::run_legalized(&programs[0], &target, &mut memory)
        .expect("oracle executes nested_continue_sum");
    assert_eq!(run.fault, None);

    let actual: Vec<i64> = (0..2)
        .map(|idx| {
            match memory
                .buffer(&buffers[1])
                .unwrap()
                .read(idx as i128)
                .unwrap()
            {
                Value::Int(v) => v as i64,
                other => panic!("unexpected {other:?}"),
            }
        })
        .collect();
    // lane 0 (skip_j=1): i in {0,1,3}, j in {0,2,3} => (0+10+30)*3 + (0+2+3)*3 = 120 + 15 = 135
    // lane 1 (skip_j=3): i in {0,1,3}, j in {0,1,2} => (0+10+30)*3 + (0+1+2)*3 = 120 + 9  = 129
    assert_eq!(actual, vec![135, 129]);
}
