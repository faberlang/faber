use super::cleanup_function;
use crate::{LowerConfig, lower_program, lower_program_with_config};
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{
    AlignFact, Block, BlockHint, BlockId, CallConv, Constant, ConvertOp, FuncId, Function, Inst,
    IntBinOp, MemFlags, Op, Program, RoundingMode, Sig, SlotId, SlotKind, StackSlot, SwitchCase,
    Term, Ty, ValId, validate,
};
use radix_lir_oracle::{NoopHost, Outcome, run};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirFunctionIntRanges,
    MirIntRange, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProgram,
    MirStatement, MirStatementKind, MirSwitchCase, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId, MirValueKind,
    ValidatedMir,
};
use radix_types::{NumericWidth, Primitive, TypeTable};

fn wrap_program(func: Function) -> Program {
    Program {
        name: "test".to_string(),
        functions: vec![func],
        imports: vec![],
        data: vec![],
        entries: vec![],
    }
}

fn empty_block(id: u32, term: Term) -> Block {
    Block {
        id: BlockId(id),
        hint: BlockHint::Normal,
        params: vec![],
        insts: vec![],
        term,
    }
}

fn jump(target: u32) -> Term {
    Term::Jump {
        target: BlockId(target),
        args: vec![],
    }
}

fn ret_const_block(id: u32, val_id: u32, n: i64) -> Block {
    Block {
        id: BlockId(id),
        hint: BlockHint::Normal,
        params: vec![],
        insts: vec![Inst {
            results: vec![(ValId(val_id), Ty::I64)],
            op: Op::Const(Constant::I64(n)),
        }],
        term: Term::Return {
            vals: vec![ValId(val_id)],
        },
    }
}

fn make_fn(params: Vec<Ty>, rets: Vec<Ty>, blocks: Vec<Block>) -> Function {
    Function {
        id: FuncId(0),
        name: "f".to_string(),
        sig: Sig {
            cc: CallConv::FaberFast,
            params,
            rets,
        },
        section: None,
        slots: vec![],
        blocks,
    }
}

fn block_ids(func: &Function) -> Vec<u32> {
    func.blocks.iter().map(|b| b.id.0).collect()
}

fn count_empty_trampolines(func: &Function) -> usize {
    func.blocks
        .iter()
        .filter(|b| {
            b.id != BlockId(0)
                && b.params.is_empty()
                && b.insts.is_empty()
                && matches!(b.term, Term::Jump { target, ref args } if args.is_empty() && target != b.id)
        })
        .count()
}

#[test]
fn folds_single_and_multihop_trampolines_across_jump_branch_switch() {
    let mut func = make_fn(
        vec![Ty::I64],
        vec![Ty::I64],
        vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I64)],
                insts: vec![],
                term: Term::Switch {
                    val: ValId(0),
                    cases: vec![
                        SwitchCase {
                            value: 0,
                            target: BlockId(10),
                            args: vec![],
                        },
                        SwitchCase {
                            value: 1,
                            target: BlockId(5),
                            args: vec![],
                        },
                    ],
                    default_bb: BlockId(12),
                    default_args: vec![],
                },
            },
            // Multi-hop chain: bb10 -> bb4 -> bb3
            empty_block(10, jump(4)),
            empty_block(4, jump(3)),
            ret_const_block(3, 1, 100),
            // Branch whose arms go through single- and multi-hop trampolines
            Block {
                id: BlockId(5),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![Inst {
                    results: vec![(ValId(2), Ty::I8)],
                    op: Op::Const(Constant::I8(1)),
                }],
                term: Term::Branch {
                    cond: ValId(2),
                    then_bb: BlockId(6),
                    then_args: vec![],
                    else_bb: BlockId(12),
                    else_args: vec![],
                },
            },
            empty_block(6, jump(7)),
            ret_const_block(7, 3, 200),
            // Multi-hop default chain: bb12 -> bb8 -> bb9
            empty_block(12, jump(8)),
            empty_block(8, jump(9)),
            ret_const_block(9, 4, 300),
        ],
    );

    cleanup_function(&mut func);

    assert_eq!(block_ids(&func), vec![0, 3, 5, 7, 9]);
    assert_eq!(count_empty_trampolines(&func), 0);
    assert_eq!(
        func.blocks[0].term,
        Term::Switch {
            val: ValId(0),
            cases: vec![
                SwitchCase {
                    value: 0,
                    target: BlockId(3),
                    args: vec![],
                },
                SwitchCase {
                    value: 1,
                    target: BlockId(5),
                    args: vec![],
                },
            ],
            default_bb: BlockId(9),
            default_args: vec![],
        }
    );
    let bb5 = func.blocks.iter().find(|b| b.id == BlockId(5)).unwrap();
    assert_eq!(
        bb5.term,
        Term::Branch {
            cond: ValId(2),
            then_bb: BlockId(7),
            then_args: vec![],
            else_bb: BlockId(9),
            else_args: vec![],
        }
    );

    let program = wrap_program(func);
    let validated = validate(&program).expect("cleaned program validates");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I64(0)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(100)]))
    );
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I64(1)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(200)]))
    );
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I64(9)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(300)]))
    );
}

#[test]
fn empty_jump_cycle_and_self_loop_terminate_and_validate() {
    let mut cycle_fn = make_fn(
        vec![],
        vec![],
        vec![
            empty_block(0, jump(1)),
            empty_block(1, jump(2)),
            empty_block(2, jump(1)),
        ],
    );

    cleanup_function(&mut cycle_fn);
    assert_eq!(block_ids(&cycle_fn), vec![0, 1, 2]);
    assert!(validate(&wrap_program(cycle_fn)).is_ok());

    let mut stem_into_cycle = make_fn(
        vec![],
        vec![],
        vec![
            empty_block(0, jump(1)),
            empty_block(1, jump(2)),
            empty_block(2, jump(3)),
            empty_block(3, jump(2)),
        ],
    );

    cleanup_function(&mut stem_into_cycle);
    assert_eq!(block_ids(&stem_into_cycle), vec![0, 2, 3]);
    assert_eq!(stem_into_cycle.blocks[0].term, jump(2));
    assert!(validate(&wrap_program(stem_into_cycle)).is_ok());

    let mut self_loop = make_fn(
        vec![],
        vec![],
        vec![empty_block(0, jump(1)), empty_block(1, jump(1))],
    );
    cleanup_function(&mut self_loop);
    assert_eq!(block_ids(&self_loop), vec![0, 1]);
    assert!(validate(&wrap_program(self_loop)).is_ok());
}

#[test]
fn preserves_entry_block_even_when_empty_jump() {
    let mut func = make_fn(
        vec![],
        vec![Ty::I64],
        vec![
            empty_block(0, jump(1)),
            empty_block(1, jump(2)),
            ret_const_block(2, 0, 42),
        ],
    );

    cleanup_function(&mut func);
    assert_eq!(block_ids(&func), vec![0, 2]);
    assert_eq!(func.blocks[0].term, jump(2));

    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(42)]))
    );
}

#[test]
fn preserves_blocks_with_params_and_edges_with_args() {
    let mut func = make_fn(
        vec![Ty::I64],
        vec![Ty::I64],
        vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I64)],
                insts: vec![],
                term: Term::Jump {
                    target: BlockId(1),
                    args: vec![ValId(0)],
                },
            },
            // Has a param: must NOT be folded even though insts is empty.
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![(ValId(1), Ty::I64)],
                insts: vec![],
                term: Term::Jump {
                    target: BlockId(2),
                    args: vec![ValId(1)],
                },
            },
            Block {
                id: BlockId(2),
                hint: BlockHint::Normal,
                params: vec![(ValId(2), Ty::I64)],
                insts: vec![],
                term: Term::Return {
                    vals: vec![ValId(2)],
                },
            },
        ],
    );

    cleanup_function(&mut func);
    assert_eq!(block_ids(&func), vec![0, 1, 2]);

    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I64(77)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(77)]))
    );
}

#[test]
fn does_not_rewrite_non_empty_edge_args_into_trampoline() {
    let mut func = make_fn(
        vec![Ty::I64],
        vec![Ty::I64],
        vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I64)],
                insts: vec![],
                term: Term::Jump {
                    target: BlockId(1),
                    args: vec![ValId(0)],
                },
            },
            empty_block(1, jump(2)),
            ret_const_block(2, 1, 7),
        ],
    );

    cleanup_function(&mut func);
    // Edge bb0 -> bb1 has non-empty args, so bb0 is not rewritten and bb1 stays reachable.
    assert_eq!(
        func.blocks[0].term,
        Term::Jump {
            target: BlockId(1),
            args: vec![ValId(0)],
        }
    );
    assert_eq!(block_ids(&func), vec![0, 1, 2]);
}

#[test]
fn prunes_unreachable_blocks_and_dead_cycles() {
    let mut func = make_fn(
        vec![],
        vec![Ty::I64],
        vec![
            ret_const_block(0, 0, 11),
            ret_const_block(1, 1, 22),
            empty_block(2, jump(3)),
            empty_block(3, jump(2)),
            Block {
                id: BlockId(4),
                hint: BlockHint::Cold,
                params: vec![],
                insts: vec![],
                term: Term::Unreachable,
            },
        ],
    );

    cleanup_function(&mut func);
    assert_eq!(block_ids(&func), vec![0]);

    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(11)]))
    );
}

#[test]
fn leaves_function_without_bb0_unchanged() {
    let mut func = make_fn(
        vec![],
        vec![Ty::I64],
        vec![ret_const_block(1, 0, 5), ret_const_block(2, 1, 6)],
    );

    cleanup_function(&mut func);
    assert_eq!(block_ids(&func), vec![1, 2]);
}

#[test]
fn lowered_mir_with_empty_join_chains_has_zero_trampolines_and_matches_oracle() {
    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();

    let mir_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: int_ty,
            mutable: true,
            span,
        }],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Switch {
                        value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        cases: vec![MirSwitchCase {
                            value: MirConstant::Int(1),
                            target: MirBlockId(1),
                        }],
                        default: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(10))),
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(3)),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(20))),
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(4)),
                    span,
                },
                span,
            },
            // Empty 2-hop join chain: bb3 -> bb4 -> bb5
            MirBlock {
                id: MirBlockId(3),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(4)),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(4),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(5)),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(5),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span,
                },
                span,
            },
            // Dead unreachable MIR block
            MirBlock {
                id: MirBlockId(6),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Unreachable,
                    span,
                },
                span,
            },
        ],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let mir = MirProgram {
        functions: vec![mir_fn],
    };
    let ctx = MirValidationContext::new(&types);
    let validated_mir = ValidatedMir::new(mir, ctx).expect("valid mir");
    let lir = lower_program(&validated_mir).expect("lower to lir");
    let func = &lir.functions[0];
    assert_eq!(count_empty_trampolines(func), 0);

    let validated = validate(&lir).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(
            &validated,
            FuncId(0),
            &[Scalar::I64(0), Scalar::I64(1)],
            &mut host
        ),
        Ok(Outcome::Returned(vec![Scalar::I64(10)]))
    );
    assert_eq!(
        run(
            &validated,
            FuncId(0),
            &[Scalar::I64(0), Scalar::I64(99)],
            &mut host
        ),
        Ok(Outcome::Returned(vec![Scalar::I64(20)]))
    );
}

fn local_slot(id: u32, size: u32, align: u32) -> StackSlot {
    StackSlot {
        id: SlotId(id),
        size,
        align,
        kind: SlotKind::Local,
    }
}

fn make_fn_with_slots(
    params: Vec<Ty>,
    rets: Vec<Ty>,
    slots: Vec<StackSlot>,
    blocks: Vec<Block>,
) -> Function {
    Function {
        id: FuncId(0),
        name: "f".to_string(),
        sig: Sig {
            cc: CallConv::FaberFast,
            params,
            rets,
        },
        section: None,
        slots,
        blocks,
    }
}

fn count_stores(func: &Function) -> usize {
    func.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.op, Op::Store { .. }))
        .count()
}

fn count_loads(func: &Function) -> usize {
    func.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.op, Op::Load { .. }))
        .count()
}

fn count_stack_addrs(func: &Function) -> usize {
    func.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.op, Op::StackAddr(_)))
        .count()
}

#[test]
fn forwards_intra_block_store_to_load_and_cross_block_use() {
    let mut func = make_fn_with_slots(
        vec![Ty::I64],
        vec![Ty::I64],
        vec![local_slot(0, 8, 8)],
        vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I64)],
                insts: vec![
                    Inst {
                        results: vec![(ValId(1), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(1),
                            offset: 0,
                            val: ValId(0),
                            flags: MemFlags::natural(),
                        },
                    },
                    // Second StackAddr used only by the folded load; must be dropped as dead.
                    Inst {
                        results: vec![(ValId(2), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![(ValId(3), Ty::I64)],
                        op: Op::Load {
                            addr: ValId(2),
                            offset: 0,
                            ty: Ty::I64,
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: jump(1),
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![],
                term: Term::Return {
                    vals: vec![ValId(3)],
                },
            },
        ],
    );

    cleanup_function(&mut func);

    assert_eq!(count_loads(&func), 0);
    assert_eq!(count_stores(&func), 0);
    assert_eq!(count_stack_addrs(&func), 0);
    assert!(func.slots.is_empty());
    assert_eq!(
        func.blocks[1].term,
        Term::Return {
            vals: vec![ValId(0)],
        }
    );

    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I64(42)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(42)]))
    );
}

#[test]
fn forwards_chained_store_load_across_non_overlapping_offsets() {
    let mut func = make_fn_with_slots(
        vec![Ty::I64],
        vec![Ty::I64],
        vec![local_slot(0, 16, 8)],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: vec![
                Inst {
                    results: vec![(ValId(1), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(1),
                        offset: 0,
                        val: ValId(0),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(2), Ty::I64)],
                    op: Op::Load {
                        addr: ValId(1),
                        offset: 0,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(1),
                        offset: 8,
                        val: ValId(2),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(3), Ty::I64)],
                    op: Op::Load {
                        addr: ValId(1),
                        offset: 8,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(4), Ty::I64)],
                    op: Op::Load {
                        addr: ValId(1),
                        offset: 0,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(5), Ty::I64)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: ValId(3),
                        rhs: ValId(4),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(5)],
            },
        }],
    );

    cleanup_function(&mut func);

    assert_eq!(count_loads(&func), 0);
    assert_eq!(count_stores(&func), 0);
    assert_eq!(count_stack_addrs(&func), 0);
    assert!(func.slots.is_empty());
    let add_inst = func.blocks[0]
        .insts
        .iter()
        .find(|i| matches!(i.op, Op::IntBin { .. }))
        .expect("add inst kept");
    assert_eq!(
        add_inst.op,
        Op::IntBin {
            op: IntBinOp::Add,
            lhs: ValId(0),
            rhs: ValId(0),
        }
    );

    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I64(21)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(42)]))
    );
}

#[test]
fn invalidates_tracked_store_on_overlapping_partial_offset_store() {
    let mut func = make_fn_with_slots(
        vec![],
        vec![Ty::I64],
        vec![local_slot(0, 8, 8)],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![],
            insts: vec![
                Inst {
                    results: vec![(ValId(0), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                Inst {
                    results: vec![(ValId(1), Ty::I64)],
                    op: Op::Const(Constant::I64(0x0000_0000_1122_3344)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(0),
                        offset: 0,
                        val: ValId(1),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(2), Ty::I32)],
                    op: Op::Const(Constant::I32(0x0000_0001)),
                },
                // Overlaps bytes [4, 8) of the [0, 8) i64 store above.
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(0),
                        offset: 4,
                        val: ValId(2),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(3), Ty::I64)],
                    op: Op::Load {
                        addr: ValId(0),
                        offset: 0,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(3)],
            },
        }],
    );

    cleanup_function(&mut func);

    assert_eq!(count_loads(&func), 1);
    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(0x0000_0001_1122_3344)]))
    );
}

#[test]
fn invalidates_smaller_store_when_wider_store_covers_it() {
    let mut func = make_fn_with_slots(
        vec![],
        vec![Ty::I32],
        vec![local_slot(0, 8, 8)],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![],
            insts: vec![
                Inst {
                    results: vec![(ValId(0), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                Inst {
                    results: vec![(ValId(1), Ty::I32)],
                    op: Op::Const(Constant::I32(0x1111_1111)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(0),
                        offset: 4,
                        val: ValId(1),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(2), Ty::I64)],
                    op: Op::Const(Constant::I64(0x0000_0002_0000_0000)),
                },
                // Wider store at [0, 8) overwrites the earlier [4, 8) store.
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(0),
                        offset: 0,
                        val: ValId(2),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(3), Ty::I32)],
                    op: Op::Load {
                        addr: ValId(0),
                        offset: 4,
                        ty: Ty::I32,
                        flags: MemFlags::natural(),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(3)],
            },
        }],
    );

    cleanup_function(&mut func);

    assert_eq!(count_loads(&func), 1);
    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I32(2)]))
    );
}

#[test]
fn does_not_forward_mismatched_load_type() {
    let mut func = make_fn_with_slots(
        vec![Ty::I64],
        vec![Ty::I32],
        vec![local_slot(0, 8, 8)],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: vec![
                Inst {
                    results: vec![(ValId(1), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(1),
                        offset: 0,
                        val: ValId(0),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(2), Ty::I32)],
                    op: Op::Load {
                        addr: ValId(1),
                        offset: 0,
                        ty: Ty::I32,
                        flags: MemFlags::natural(),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(2)],
            },
        }],
    );

    cleanup_function(&mut func);

    assert_eq!(count_loads(&func), 1);
    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(
            &validated,
            FuncId(0),
            &[Scalar::I64(0x0000_0001_0000_007F)],
            &mut host
        ),
        Ok(Outcome::Returned(vec![Scalar::I32(0x7F)]))
    );
}

#[test]
fn does_not_forward_volatile_load_or_store() {
    for (store_vol, load_vol) in [(true, false), (false, true), (true, true)] {
        let store_flags = if store_vol {
            MemFlags::volatile(AlignFact::Natural)
        } else {
            MemFlags::natural()
        };
        let load_flags = if load_vol {
            MemFlags::volatile(AlignFact::Natural)
        } else {
            MemFlags::natural()
        };
        let mut func = make_fn_with_slots(
            vec![Ty::I64],
            vec![Ty::I64],
            vec![local_slot(0, 8, 8)],
            vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I64)],
                insts: vec![
                    Inst {
                        results: vec![(ValId(1), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(1),
                            offset: 0,
                            val: ValId(0),
                            flags: store_flags,
                        },
                    },
                    Inst {
                        results: vec![(ValId(2), Ty::I64)],
                        op: Op::Load {
                            addr: ValId(1),
                            offset: 0,
                            ty: Ty::I64,
                            flags: load_flags,
                        },
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(2)],
                },
            }],
        );

        cleanup_function(&mut func);
        assert_eq!(count_loads(&func), 1);
        assert!(validate(&wrap_program(func)).is_ok());
    }
}

#[test]
fn does_not_forward_escaping_slot_stored_to_memory_block_arg_or_out_param() {
    // Escapes by being stored as a value into another slot.
    let mut stored_addr = make_fn_with_slots(
        vec![Ty::I64],
        vec![Ty::I64],
        vec![local_slot(0, 8, 8), local_slot(1, 8, 8)],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: vec![
                Inst {
                    results: vec![(ValId(1), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                Inst {
                    results: vec![(ValId(2), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(1)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(2),
                        offset: 0,
                        val: ValId(1),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(1),
                        offset: 0,
                        val: ValId(0),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(3), Ty::I64)],
                    op: Op::Load {
                        addr: ValId(1),
                        offset: 0,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(3)],
            },
        }],
    );
    cleanup_function(&mut stored_addr);
    assert_eq!(count_loads(&stored_addr), 1);
    assert!(validate(&wrap_program(stored_addr)).is_ok());

    // Escapes by being passed as a block argument.
    let mut block_arg = make_fn_with_slots(
        vec![Ty::I64],
        vec![Ty::I64],
        vec![local_slot(0, 8, 8)],
        vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I64)],
                insts: vec![
                    Inst {
                        results: vec![(ValId(1), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(1),
                            offset: 0,
                            val: ValId(0),
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(2), Ty::I64)],
                        op: Op::Load {
                            addr: ValId(1),
                            offset: 0,
                            ty: Ty::I64,
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: Term::Jump {
                    target: BlockId(1),
                    args: vec![ValId(1), ValId(2)],
                },
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![(ValId(3), Ty::Ptr), (ValId(4), Ty::I64)],
                insts: vec![],
                term: Term::Return {
                    vals: vec![ValId(4)],
                },
            },
        ],
    );
    cleanup_function(&mut block_arg);
    assert_eq!(count_loads(&block_arg), 1);
    assert!(validate(&wrap_program(block_arg)).is_ok());

    // OutParam slots are never forwarded.
    let mut out_param = make_fn_with_slots(
        vec![Ty::I64],
        vec![Ty::I64],
        vec![StackSlot {
            id: SlotId(0),
            size: 8,
            align: 8,
            kind: SlotKind::OutParam,
        }],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: vec![
                Inst {
                    results: vec![(ValId(1), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(1),
                        offset: 0,
                        val: ValId(0),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(2), Ty::I64)],
                    op: Op::Load {
                        addr: ValId(1),
                        offset: 0,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(2)],
            },
        }],
    );
    cleanup_function(&mut out_param);
    assert_eq!(count_loads(&out_param), 1);
    assert!(validate(&wrap_program(out_param)).is_ok());
}

#[test]
fn forwards_across_call_for_non_escaping_slot_but_not_for_escaping_slot() {
    let mut caller = make_fn_with_slots(
        vec![],
        vec![Ty::I64],
        vec![local_slot(0, 8, 8), local_slot(1, 8, 8)],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![],
            insts: vec![
                // s0: non-escaping local slot; s1: escaping local slot passed to clobber().
                Inst {
                    results: vec![(ValId(0), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                Inst {
                    results: vec![(ValId(1), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(1)),
                },
                Inst {
                    results: vec![(ValId(2), Ty::I64)],
                    op: Op::Const(Constant::I64(10)),
                },
                Inst {
                    results: vec![(ValId(3), Ty::I64)],
                    op: Op::Const(Constant::I64(20)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(0),
                        offset: 0,
                        val: ValId(2),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(1),
                        offset: 0,
                        val: ValId(3),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![],
                    op: Op::Call {
                        func: FuncId(1),
                        args: vec![ValId(1)],
                    },
                },
                // Load from s0 must forward to ValId(2) (10).
                Inst {
                    results: vec![(ValId(4), Ty::I64)],
                    op: Op::Load {
                        addr: ValId(0),
                        offset: 0,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                },
                // Load from s1 must stay (clobber overwrote it with 999).
                Inst {
                    results: vec![(ValId(5), Ty::I64)],
                    op: Op::Load {
                        addr: ValId(1),
                        offset: 0,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(6), Ty::I64)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: ValId(4),
                        rhs: ValId(5),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(6)],
            },
        }],
    );

    let clobber = Function {
        id: FuncId(1),
        name: "clobber".to_string(),
        sig: Sig {
            cc: CallConv::FaberFast,
            params: vec![Ty::Ptr],
            rets: vec![],
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::Ptr)],
            insts: vec![
                Inst {
                    results: vec![(ValId(1), Ty::I64)],
                    op: Op::Const(Constant::I64(999)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(0),
                        offset: 0,
                        val: ValId(1),
                        flags: MemFlags::natural(),
                    },
                },
            ],
            term: Term::Return { vals: vec![] },
        }],
    };

    cleanup_function(&mut caller);

    assert_eq!(count_loads(&caller), 1);
    let add_inst = caller.blocks[0]
        .insts
        .iter()
        .find(|i| matches!(i.op, Op::IntBin { .. }))
        .expect("add inst kept");
    assert_eq!(
        add_inst.op,
        Op::IntBin {
            op: IntBinOp::Add,
            lhs: ValId(2),
            rhs: ValId(5),
        }
    );

    let program = Program {
        name: "test".to_string(),
        functions: vec![caller, clobber],
        imports: vec![],
        data: vec![],
        entries: vec![],
    };
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(1009)]))
    );
}

#[test]
fn does_not_forward_across_basic_block_boundary() {
    let mut func = make_fn_with_slots(
        vec![Ty::I64],
        vec![Ty::I64],
        vec![local_slot(0, 8, 8)],
        vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I64)],
                insts: vec![
                    Inst {
                        results: vec![(ValId(1), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(1),
                            offset: 0,
                            val: ValId(0),
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: jump(1),
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![Inst {
                    results: vec![(ValId(2), Ty::I64)],
                    op: Op::Load {
                        addr: ValId(1),
                        offset: 0,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                }],
                term: Term::Return {
                    vals: vec![ValId(2)],
                },
            },
        ],
    );

    cleanup_function(&mut func);

    assert_eq!(count_loads(&func), 1);
    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I64(55)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(55)]))
    );
}

#[test]
fn drops_overwritten_intra_block_store_before_remaining_load() {
    let mut func = make_fn_with_slots(
        vec![Ty::I64, Ty::I64],
        vec![Ty::I32],
        vec![local_slot(0, 8, 8)],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64), (ValId(1), Ty::I64)],
            insts: vec![
                Inst {
                    results: vec![(ValId(2), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                // Overwritten by the next i64 store at +0 with no intervening load.
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(2),
                        offset: 0,
                        val: ValId(0),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(2),
                        offset: 0,
                        val: ValId(1),
                        flags: MemFlags::natural(),
                    },
                },
                // Mismatched type (i32 vs i64) prevents forwarding, so the live store & slot stay.
                Inst {
                    results: vec![(ValId(3), Ty::I32)],
                    op: Op::Load {
                        addr: ValId(2),
                        offset: 0,
                        ty: Ty::I32,
                        flags: MemFlags::natural(),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(3)],
            },
        }],
    );

    cleanup_function(&mut func);

    assert_eq!(count_stores(&func), 1);
    assert_eq!(count_loads(&func), 1);
    assert_eq!(count_stack_addrs(&func), 1);
    assert_eq!(func.slots.len(), 1);
    let kept_store = func.blocks[0]
        .insts
        .iter()
        .find_map(|i| match i.op {
            Op::Store { val, .. } => Some(val),
            _ => None,
        })
        .expect("second store kept");
    assert_eq!(kept_store, ValId(1));

    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(
            &validated,
            FuncId(0),
            &[Scalar::I64(0x1111), Scalar::I64(0x0000_0001_2222_3333)],
            &mut host
        ),
        Ok(Outcome::Returned(vec![Scalar::I32(0x2222_3333)]))
    );
}

#[test]
fn drops_store_fully_covered_by_adjacent_sub_stores() {
    let mut func = make_fn_with_slots(
        vec![],
        vec![Ty::I64],
        vec![local_slot(0, 8, 8)],
        vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    Inst {
                        results: vec![(ValId(0), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![(ValId(1), Ty::I64)],
                        op: Op::Const(Constant::I64(0x7777_7777_7777_7777)),
                    },
                    // Fully covered by the two i32 stores at +0 and +4 below.
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(0),
                            offset: 0,
                            val: ValId(1),
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(2), Ty::I32)],
                        op: Op::Const(Constant::I32(0x1234_5678)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(0),
                            offset: 0,
                            val: ValId(2),
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(3), Ty::I32)],
                        op: Op::Const(Constant::I32(0x0000_0009)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(0),
                            offset: 4,
                            val: ValId(3),
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: jump(1),
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![Inst {
                    results: vec![(ValId(4), Ty::I64)],
                    op: Op::Load {
                        addr: ValId(0),
                        offset: 0,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                }],
                term: Term::Return {
                    vals: vec![ValId(4)],
                },
            },
        ],
    );

    cleanup_function(&mut func);

    assert_eq!(count_stores(&func), 2);
    assert_eq!(count_loads(&func), 1);
    assert_eq!(func.slots.len(), 1);
    let stored_vals: Vec<ValId> = func.blocks[0]
        .insts
        .iter()
        .filter_map(|i| match i.op {
            Op::Store { val, .. } => Some(val),
            _ => None,
        })
        .collect();
    assert_eq!(stored_vals, vec![ValId(2), ValId(3)]);

    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(0x0000_0009_1234_5678)]))
    );
}

#[test]
fn intervening_overlapping_load_keeps_earlier_store() {
    let mut func = make_fn_with_slots(
        vec![Ty::I64, Ty::I64],
        vec![Ty::I64],
        vec![local_slot(0, 8, 8)],
        vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I64), (ValId(1), Ty::I64)],
                insts: vec![
                    Inst {
                        results: vec![(ValId(2), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(2),
                            offset: 0,
                            val: ValId(0),
                            flags: MemFlags::natural(),
                        },
                    },
                    // Intervening load observes bytes [0, 4) of ValId(0).
                    Inst {
                        results: vec![(ValId(3), Ty::I32)],
                        op: Op::Load {
                            addr: ValId(2),
                            offset: 0,
                            ty: Ty::I32,
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(2),
                            offset: 0,
                            val: ValId(1),
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: jump(1),
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    Inst {
                        results: vec![(ValId(4), Ty::I64)],
                        op: Op::Load {
                            addr: ValId(2),
                            offset: 0,
                            ty: Ty::I64,
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(5), Ty::I64)],
                        op: Op::Convert {
                            op: radix_lir::ConvertOp::SExt,
                            src: ValId(3),
                            dst: Ty::I64,
                        },
                    },
                    Inst {
                        results: vec![(ValId(6), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(4),
                            rhs: ValId(5),
                        },
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(6)],
                },
            },
        ],
    );

    cleanup_function(&mut func);

    assert_eq!(count_stores(&func), 2);
    assert_eq!(count_loads(&func), 2);
    assert_eq!(func.slots.len(), 1);

    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(
            &validated,
            FuncId(0),
            &[Scalar::I64(10), Scalar::I64(32)],
            &mut host
        ),
        Ok(Outcome::Returned(vec![Scalar::I64(42)]))
    );
}

#[test]
fn partial_offset_overwrite_keeps_wider_store_when_tail_is_read() {
    // store i64 at +0, store i32 at +0, then read i32 at +4:
    // bytes [4, 8) are still live from the wider i64 store, so it must stay.
    let mut func = make_fn_with_slots(
        vec![],
        vec![Ty::I32],
        vec![local_slot(0, 8, 8)],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![],
            insts: vec![
                Inst {
                    results: vec![(ValId(0), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                Inst {
                    results: vec![(ValId(1), Ty::I64)],
                    op: Op::Const(Constant::I64(0x0000_002A_1122_3344)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(0),
                        offset: 0,
                        val: ValId(1),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(2), Ty::I32)],
                    op: Op::Const(Constant::I32(0x0000_00FF)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(0),
                        offset: 0,
                        val: ValId(2),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(3), Ty::I32)],
                    op: Op::Load {
                        addr: ValId(0),
                        offset: 4,
                        ty: Ty::I32,
                        flags: MemFlags::natural(),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(3)],
            },
        }],
    );

    cleanup_function(&mut func);

    assert_eq!(count_stores(&func), 2);
    assert_eq!(count_loads(&func), 1);
    assert_eq!(func.slots.len(), 1);

    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I32(0x2A)]))
    );
}

#[test]
fn partial_load_subtracts_only_read_range_from_covered_intervals() {
    // store i64 v1 at +0; store i32 v2 at +0; load i32 at +4; store i64 v3 at +0;
    // bb1 loads i64 at +0. v2 ([0, 4)) is dead and dropped; v1 ([4, 8)) stays.
    let mut func = make_fn_with_slots(
        vec![],
        vec![Ty::I64],
        vec![local_slot(0, 8, 8)],
        vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    Inst {
                        results: vec![(ValId(0), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![(ValId(1), Ty::I64)],
                        op: Op::Const(Constant::I64(0x0000_000A_1111_1111)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(0),
                            offset: 0,
                            val: ValId(1),
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(2), Ty::I32)],
                        op: Op::Const(Constant::I32(0x2222_2222)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(0),
                            offset: 0,
                            val: ValId(2),
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(3), Ty::I32)],
                        op: Op::Load {
                            addr: ValId(0),
                            offset: 4,
                            ty: Ty::I32,
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(4), Ty::I64)],
                        op: Op::Const(Constant::I64(32)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(0),
                            offset: 0,
                            val: ValId(4),
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: jump(1),
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    Inst {
                        results: vec![(ValId(5), Ty::I64)],
                        op: Op::Load {
                            addr: ValId(0),
                            offset: 0,
                            ty: Ty::I64,
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(6), Ty::I64)],
                        op: Op::Convert {
                            op: radix_lir::ConvertOp::SExt,
                            src: ValId(3),
                            dst: Ty::I64,
                        },
                    },
                    Inst {
                        results: vec![(ValId(7), Ty::I64)],
                        op: Op::IntBin {
                            op: IntBinOp::Add,
                            lhs: ValId(5),
                            rhs: ValId(6),
                        },
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(7)],
                },
            },
        ],
    );

    cleanup_function(&mut func);

    let stored_vals: Vec<ValId> = func.blocks[0]
        .insts
        .iter()
        .filter_map(|i| match i.op {
            Op::Store { val, .. } => Some(val),
            _ => None,
        })
        .collect();
    assert_eq!(stored_vals, vec![ValId(1), ValId(4)]);

    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(42)]))
    );
}

#[test]
fn forwarded_load_between_stores_drops_both_dead_stores_and_slot() {
    let mut func = make_fn_with_slots(
        vec![Ty::I64, Ty::I64],
        vec![Ty::I64],
        vec![local_slot(0, 8, 8)],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64), (ValId(1), Ty::I64)],
            insts: vec![
                Inst {
                    results: vec![(ValId(2), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(2),
                        offset: 0,
                        val: ValId(0),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(3), Ty::I64)],
                    op: Op::Load {
                        addr: ValId(2),
                        offset: 0,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(2),
                        offset: 0,
                        val: ValId(1),
                        flags: MemFlags::natural(),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(3)],
            },
        }],
    );

    cleanup_function(&mut func);

    assert_eq!(count_loads(&func), 0);
    assert_eq!(count_stores(&func), 0);
    assert_eq!(count_stack_addrs(&func), 0);
    assert!(func.slots.is_empty());

    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(
            &validated,
            FuncId(0),
            &[Scalar::I64(42), Scalar::I64(99)],
            &mut host
        ),
        Ok(Outcome::Returned(vec![Scalar::I64(42)]))
    );
}

#[test]
fn eliminates_write_only_local_slots_leaving_sparse_slot_ids() {
    let mut func = make_fn_with_slots(
        vec![Ty::I64],
        vec![Ty::I64],
        vec![
            local_slot(0, 8, 8),
            local_slot(1, 8, 8),
            local_slot(2, 8, 8),
        ],
        vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I64)],
                insts: vec![
                    // s0 is write-only across bb0 and bb1.
                    Inst {
                        results: vec![(ValId(1), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(0)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(1),
                            offset: 0,
                            val: ValId(0),
                            flags: MemFlags::natural(),
                        },
                    },
                    // s1 is written in bb0 and read in bb1 (must remain).
                    Inst {
                        results: vec![(ValId(2), Ty::Ptr)],
                        op: Op::StackAddr(SlotId(1)),
                    },
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(2),
                            offset: 0,
                            val: ValId(0),
                            flags: MemFlags::natural(),
                        },
                    },
                    // s2 is completely unreferenced (must be pruned).
                ],
                term: jump(1),
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    Inst {
                        results: vec![],
                        op: Op::Store {
                            addr: ValId(1),
                            offset: 0,
                            val: ValId(0),
                            flags: MemFlags::natural(),
                        },
                    },
                    Inst {
                        results: vec![(ValId(3), Ty::I64)],
                        op: Op::Load {
                            addr: ValId(2),
                            offset: 0,
                            ty: Ty::I64,
                            flags: MemFlags::natural(),
                        },
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(3)],
                },
            },
        ],
    );

    cleanup_function(&mut func);

    let remaining: Vec<SlotId> = func.slots.iter().map(|s| s.id).collect();
    assert_eq!(remaining, vec![SlotId(1)]);
    assert_eq!(count_stores(&func), 1);
    assert_eq!(count_loads(&func), 1);
    assert_eq!(count_stack_addrs(&func), 1);

    let program = wrap_program(func);
    let validated = validate(&program).expect("sparse SlotId validates");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I64(77)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(77)]))
    );
}

#[test]
fn preserves_escaping_out_param_and_volatile_write_only_slots() {
    // 1. Escaping local slot stored as a pointer value into another slot.
    let mut escaping = make_fn_with_slots(
        vec![Ty::I64],
        vec![],
        vec![local_slot(0, 8, 8), local_slot(1, 8, 8)],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: vec![
                Inst {
                    results: vec![(ValId(1), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                Inst {
                    results: vec![(ValId(2), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(1)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(1),
                        offset: 0,
                        val: ValId(0),
                        flags: MemFlags::natural(),
                    },
                },
                // s0 escapes because its address is stored into s1; s1 itself is write-only.
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(2),
                        offset: 0,
                        val: ValId(1),
                        flags: MemFlags::natural(),
                    },
                },
            ],
            term: Term::Return { vals: vec![] },
        }],
    );
    cleanup_function(&mut escaping);
    // s1 is non-escaping and write-only, so its store and slot are pruned.
    // s0 was already marked escaping (its address was stored into s1), so it stays.
    let remaining: Vec<SlotId> = escaping.slots.iter().map(|s| s.id).collect();
    assert_eq!(remaining, vec![SlotId(0)]);
    assert_eq!(count_stores(&escaping), 1);
    assert_eq!(count_stack_addrs(&escaping), 1);
    assert!(validate(&wrap_program(escaping)).is_ok());

    // 2. Write-only OutParam slot is never dropped or pruned.
    let mut out_param = make_fn_with_slots(
        vec![Ty::I64],
        vec![],
        vec![StackSlot {
            id: SlotId(0),
            size: 8,
            align: 8,
            kind: SlotKind::OutParam,
        }],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: vec![
                Inst {
                    results: vec![(ValId(1), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(1),
                        offset: 0,
                        val: ValId(0),
                        flags: MemFlags::natural(),
                    },
                },
            ],
            term: Term::Return { vals: vec![] },
        }],
    );
    cleanup_function(&mut out_param);
    assert_eq!(out_param.slots.len(), 1);
    assert_eq!(count_stores(&out_param), 1);
    assert_eq!(count_stack_addrs(&out_param), 1);
    assert!(validate(&wrap_program(out_param)).is_ok());

    // 3. Volatile store to a local slot preserves the store, StackAddr, and slot.
    let mut volatile = make_fn_with_slots(
        vec![Ty::I64],
        vec![],
        vec![local_slot(0, 8, 8)],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: vec![
                Inst {
                    results: vec![(ValId(1), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(1),
                        offset: 0,
                        val: ValId(0),
                        flags: MemFlags::volatile(AlignFact::Natural),
                    },
                },
            ],
            term: Term::Return { vals: vec![] },
        }],
    );
    cleanup_function(&mut volatile);
    assert_eq!(volatile.slots.len(), 1);
    assert_eq!(count_stores(&volatile), 1);
    assert_eq!(count_stack_addrs(&volatile), 1);
    assert!(validate(&wrap_program(volatile)).is_ok());
}

fn collect_converts(func: &Function) -> Vec<(ConvertOp, ValId, Ty)> {
    func.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|inst| match inst.op {
            Op::Convert { op, src, dst } => Some((op, src, dst)),
            _ => None,
        })
        .collect()
}

fn convert_inst(res: u32, op: ConvertOp, src: u32, dst: Ty) -> Inst {
    Inst {
        results: vec![(ValId(res), dst)],
        op: Op::Convert {
            op,
            src: ValId(src),
            dst,
        },
    }
}

#[test]
fn folds_sext_and_zext_trunc_round_trips_to_direct_value() {
    for (ext_op, test_vals) in [
        (ConvertOp::SExt, vec![-42_i64, 0, i64::MIN, i64::MAX]),
        (ConvertOp::ZExt, vec![-1_i64, 0, 42, i64::MIN, i64::MAX]),
    ] {
        let mut func = make_fn(
            vec![Ty::I64],
            vec![Ty::I64],
            vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I64)],
                insts: vec![
                    convert_inst(1, ext_op, 0, Ty::I128),
                    convert_inst(2, ConvertOp::Trunc, 1, Ty::I64),
                ],
                term: Term::Return {
                    vals: vec![ValId(2)],
                },
            }],
        );

        cleanup_function(&mut func);

        assert!(
            collect_converts(&func).is_empty(),
            "expected {ext_op:?} -> Trunc round-trip to collapse completely"
        );
        assert!(func.blocks[0].insts.is_empty());
        assert_eq!(
            func.blocks[0].term,
            Term::Return {
                vals: vec![ValId(0)],
            }
        );

        let program = wrap_program(func);
        let validated = validate(&program).expect("valid lir");
        let mut host = NoopHost;
        for val in test_vals {
            assert_eq!(
                run(&validated, FuncId(0), &[Scalar::I64(val)], &mut host),
                Ok(Outcome::Returned(vec![Scalar::I64(val)]))
            );
        }
    }
}

#[test]
fn folds_extend_trunc_narrowing_and_partial_widening() {
    // 1. i64 -> sext i128 -> trunc i32 collapses to trunc i32
    let mut sext_narrow = make_fn(
        vec![Ty::I64],
        vec![Ty::I32],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: vec![
                convert_inst(1, ConvertOp::SExt, 0, Ty::I128),
                convert_inst(2, ConvertOp::Trunc, 1, Ty::I32),
            ],
            term: Term::Return {
                vals: vec![ValId(2)],
            },
        }],
    );
    cleanup_function(&mut sext_narrow);
    assert_eq!(
        collect_converts(&sext_narrow),
        vec![(ConvertOp::Trunc, ValId(0), Ty::I32)]
    );
    let program = wrap_program(sext_narrow);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    for x in [-1_i64, 0, 0x1_0000_002A_i64, i64::MIN] {
        assert_eq!(
            run(&validated, FuncId(0), &[Scalar::I64(x)], &mut host),
            Ok(Outcome::Returned(vec![Scalar::I32(x as i32)]))
        );
    }

    // 2. i32 -> sext i128 -> trunc i64 collapses to sext i64
    let mut sext_partial = make_fn(
        vec![Ty::I32],
        vec![Ty::I64],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I32)],
            insts: vec![
                convert_inst(1, ConvertOp::SExt, 0, Ty::I128),
                convert_inst(2, ConvertOp::Trunc, 1, Ty::I64),
            ],
            term: Term::Return {
                vals: vec![ValId(2)],
            },
        }],
    );
    cleanup_function(&mut sext_partial);
    assert_eq!(
        collect_converts(&sext_partial),
        vec![(ConvertOp::SExt, ValId(0), Ty::I64)]
    );
    let program = wrap_program(sext_partial);
    let validated = validate(&program).expect("valid lir");
    for x in [-5_i32, 0, i32::MIN, i32::MAX] {
        assert_eq!(
            run(&validated, FuncId(0), &[Scalar::I32(x)], &mut host),
            Ok(Outcome::Returned(vec![Scalar::I64(i64::from(x))]))
        );
    }

    // 3. i32 -> zext i128 -> trunc i64 collapses to zext i64
    let mut zext_partial = make_fn(
        vec![Ty::I32],
        vec![Ty::I64],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I32)],
            insts: vec![
                convert_inst(1, ConvertOp::ZExt, 0, Ty::I128),
                convert_inst(2, ConvertOp::Trunc, 1, Ty::I64),
            ],
            term: Term::Return {
                vals: vec![ValId(2)],
            },
        }],
    );
    cleanup_function(&mut zext_partial);
    assert_eq!(
        collect_converts(&zext_partial),
        vec![(ConvertOp::ZExt, ValId(0), Ty::I64)]
    );
    let program = wrap_program(zext_partial);
    let validated = validate(&program).expect("valid lir");
    for x in [-1_i32, 0, i32::MIN, 42] {
        assert_eq!(
            run(&validated, FuncId(0), &[Scalar::I32(x)], &mut host),
            Ok(Outcome::Returned(vec![Scalar::I64(i64::from(
                x.cast_unsigned()
            ))]))
        );
    }
}

#[test]
fn folds_identity_nested_trunc_and_same_sign_extend_chains() {
    let mut host = NoopHost;

    // 1. Same-width identities (sext/zext/trunc i64 -> i64) are folded away and validate.
    for op in [ConvertOp::SExt, ConvertOp::ZExt, ConvertOp::Trunc] {
        let mut func = make_fn(
            vec![Ty::I64],
            vec![Ty::I64],
            vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I64)],
                insts: vec![convert_inst(1, op, 0, Ty::I64)],
                term: Term::Return {
                    vals: vec![ValId(1)],
                },
            }],
        );
        cleanup_function(&mut func);
        assert!(collect_converts(&func).is_empty());
        assert_eq!(
            func.blocks[0].term,
            Term::Return {
                vals: vec![ValId(0)],
            }
        );
        let program = wrap_program(func);
        let validated = validate(&program).expect("valid lir");
        assert_eq!(
            run(&validated, FuncId(0), &[Scalar::I64(-99)], &mut host),
            Ok(Outcome::Returned(vec![Scalar::I64(-99)]))
        );
    }

    // 2. Nested trunc: i64 -> trunc i32 -> trunc i8 => trunc i8
    let mut nested_trunc = make_fn(
        vec![Ty::I64],
        vec![Ty::I8],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: vec![
                convert_inst(1, ConvertOp::Trunc, 0, Ty::I32),
                convert_inst(2, ConvertOp::Trunc, 1, Ty::I8),
            ],
            term: Term::Return {
                vals: vec![ValId(2)],
            },
        }],
    );
    cleanup_function(&mut nested_trunc);
    assert_eq!(
        collect_converts(&nested_trunc),
        vec![(ConvertOp::Trunc, ValId(0), Ty::I8)]
    );
    let program = wrap_program(nested_trunc);
    let validated = validate(&program).expect("valid lir");
    assert_eq!(
        run(
            &validated,
            FuncId(0),
            &[Scalar::I64(0x1234_5678_9ABC_DEF5u64.cast_signed())],
            &mut host
        ),
        Ok(Outcome::Returned(vec![Scalar::I8(0xF5u8.cast_signed())]))
    );

    // 3. Same-sign extend: i8 -> sext i32 -> sext i128 => sext i128
    let mut nested_sext = make_fn(
        vec![Ty::I8],
        vec![Ty::I128],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I8)],
            insts: vec![
                convert_inst(1, ConvertOp::SExt, 0, Ty::I32),
                convert_inst(2, ConvertOp::SExt, 1, Ty::I128),
            ],
            term: Term::Return {
                vals: vec![ValId(2)],
            },
        }],
    );
    cleanup_function(&mut nested_sext);
    assert_eq!(
        collect_converts(&nested_sext),
        vec![(ConvertOp::SExt, ValId(0), Ty::I128)]
    );
    let program = wrap_program(nested_sext);
    let validated = validate(&program).expect("valid lir");
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I8(-5)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I128(-5)]))
    );

    // 4. Same-sign extend: i8 -> zext i32 -> zext i128 => zext i128
    let mut nested_zext = make_fn(
        vec![Ty::I8],
        vec![Ty::I128],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I8)],
            insts: vec![
                convert_inst(1, ConvertOp::ZExt, 0, Ty::I32),
                convert_inst(2, ConvertOp::ZExt, 1, Ty::I128),
            ],
            term: Term::Return {
                vals: vec![ValId(2)],
            },
        }],
    );
    cleanup_function(&mut nested_zext);
    assert_eq!(
        collect_converts(&nested_zext),
        vec![(ConvertOp::ZExt, ValId(0), Ty::I128)]
    );
    let program = wrap_program(nested_zext);
    let validated = validate(&program).expect("valid lir");
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I8(-5)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I128(0xFB)]))
    );

    // 5. Multi-step cross-block chain: sext i64 -> sext i128 -> trunc i32 collapses to x.
    let mut chain = make_fn(
        vec![Ty::I32],
        vec![Ty::I32],
        vec![
            Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I32)],
                insts: vec![convert_inst(1, ConvertOp::SExt, 0, Ty::I64)],
                term: jump(1),
            },
            Block {
                id: BlockId(1),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    convert_inst(2, ConvertOp::SExt, 1, Ty::I128),
                    convert_inst(3, ConvertOp::Trunc, 2, Ty::I32),
                ],
                term: Term::Return {
                    vals: vec![ValId(3)],
                },
            },
        ],
    );
    cleanup_function(&mut chain);
    assert!(collect_converts(&chain).is_empty());
    assert_eq!(
        chain.blocks[1].term,
        Term::Return {
            vals: vec![ValId(0)],
        }
    );
    let program = wrap_program(chain);
    let validated = validate(&program).expect("valid lir");
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I32(-1234)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I32(-1234)]))
    );
}

#[test]
fn does_not_fold_mixed_sign_extends_or_ext_of_trunc_or_drop_trapping_converts() {
    let mut host = NoopHost;

    // 1. zext(sext(x: i8) -> i32) -> i64 must NOT fold: for -1, result is 0x0000_0000_FFFF_FFFF.
    let mut zext_of_sext = make_fn(
        vec![Ty::I8],
        vec![Ty::I64],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I8)],
            insts: vec![
                convert_inst(1, ConvertOp::SExt, 0, Ty::I32),
                convert_inst(2, ConvertOp::ZExt, 1, Ty::I64),
            ],
            term: Term::Return {
                vals: vec![ValId(2)],
            },
        }],
    );
    cleanup_function(&mut zext_of_sext);
    assert_eq!(
        collect_converts(&zext_of_sext),
        vec![
            (ConvertOp::SExt, ValId(0), Ty::I32),
            (ConvertOp::ZExt, ValId(1), Ty::I64),
        ]
    );
    let program = wrap_program(zext_of_sext);
    let validated = validate(&program).expect("valid lir");
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I8(-1)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(0x0000_0000_FFFF_FFFF)]))
    );

    // 2. sext(zext(x: i8) -> i32) -> i64 must NOT fold: for -1, result is 0xFF (not -1).
    let mut sext_of_zext = make_fn(
        vec![Ty::I8],
        vec![Ty::I64],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I8)],
            insts: vec![
                convert_inst(1, ConvertOp::ZExt, 0, Ty::I32),
                convert_inst(2, ConvertOp::SExt, 1, Ty::I64),
            ],
            term: Term::Return {
                vals: vec![ValId(2)],
            },
        }],
    );
    cleanup_function(&mut sext_of_zext);
    assert_eq!(
        collect_converts(&sext_of_zext),
        vec![
            (ConvertOp::ZExt, ValId(0), Ty::I32),
            (ConvertOp::SExt, ValId(1), Ty::I64),
        ]
    );
    let program = wrap_program(sext_of_zext);
    let validated = validate(&program).expect("valid lir");
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I8(-1)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(0xFF)]))
    );

    // 3. sext(trunc(x: i64) -> i32) -> i64 must NOT fold: truncates upper 32 bits then sign-extends.
    let mut sext_of_trunc = make_fn(
        vec![Ty::I64],
        vec![Ty::I64],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: vec![
                convert_inst(1, ConvertOp::Trunc, 0, Ty::I32),
                convert_inst(2, ConvertOp::SExt, 1, Ty::I64),
            ],
            term: Term::Return {
                vals: vec![ValId(2)],
            },
        }],
    );
    cleanup_function(&mut sext_of_trunc);
    assert_eq!(
        collect_converts(&sext_of_trunc),
        vec![
            (ConvertOp::Trunc, ValId(0), Ty::I32),
            (ConvertOp::SExt, ValId(1), Ty::I64),
        ]
    );
    let program = wrap_program(sext_of_trunc);
    let validated = validate(&program).expect("valid lir");
    assert_eq!(
        run(
            &validated,
            FuncId(0),
            &[Scalar::I64(0x0000_0001_FFFF_FFFF)],
            &mut host
        ),
        Ok(Outcome::Returned(vec![Scalar::I64(-1)]))
    );

    // 4. Unused FloatToSInt (may trap on NaN/overflow) and Bitcast must NOT be dropped by DCE.
    let mut trapping_and_bitcast = make_fn(
        vec![Ty::F64],
        vec![Ty::I64],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::F64)],
            insts: vec![
                convert_inst(
                    1,
                    ConvertOp::FloatToSInt(RoundingMode::HalfEven),
                    0,
                    Ty::I64,
                ),
                convert_inst(2, ConvertOp::Bitcast, 0, Ty::I64),
                Inst {
                    results: vec![(ValId(3), Ty::I64)],
                    op: Op::Const(Constant::I64(7)),
                },
            ],
            term: Term::Return {
                vals: vec![ValId(3)],
            },
        }],
    );
    cleanup_function(&mut trapping_and_bitcast);
    assert_eq!(
        collect_converts(&trapping_and_bitcast),
        vec![
            (
                ConvertOp::FloatToSInt(RoundingMode::HalfEven),
                ValId(0),
                Ty::I64
            ),
            (ConvertOp::Bitcast, ValId(0), Ty::I64),
        ]
    );
    let program = wrap_program(trapping_and_bitcast);
    let validated = validate(&program).expect("valid lir");
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::F64(f64::NAN)], &mut host),
        Ok(Outcome::Trapped {
            kind: radix_lir::TrapKind::ConversionFailed,
            site: 0,
        })
    );
}

#[test]
fn preserves_live_outer_sext_when_it_has_multiple_uses() {
    let mut func = make_fn(
        vec![Ty::I64],
        vec![Ty::I64, Ty::I128],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: vec![
                convert_inst(1, ConvertOp::SExt, 0, Ty::I128),
                convert_inst(2, ConvertOp::Trunc, 1, Ty::I64),
                Inst {
                    results: vec![(ValId(3), Ty::I128)],
                    op: Op::Const(Constant::I128(1)),
                },
                Inst {
                    results: vec![(ValId(4), Ty::I128)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: ValId(1),
                        rhs: ValId(3),
                    },
                },
            ],
            term: Term::Return {
                vals: vec![ValId(2), ValId(4)],
            },
        }],
    );

    cleanup_function(&mut func);

    // `trunc` is removed and return's first value is rewritten to `ValId(0)`,
    // while `sext` (`ValId(1)`) remains alive for the i128 addition.
    assert_eq!(
        collect_converts(&func),
        vec![(ConvertOp::SExt, ValId(0), Ty::I128)]
    );
    assert_eq!(
        func.blocks[0].term,
        Term::Return {
            vals: vec![ValId(0), ValId(4)],
        }
    );

    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I64(-10)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(-10), Scalar::I128(-9)]))
    );
}

#[test]
fn folds_forwarded_local_store_sext_trunc_and_prunes_16_byte_slot() {
    let mut func = make_fn_with_slots(
        vec![Ty::I64],
        vec![Ty::I64],
        vec![local_slot(0, 16, 16)],
        vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I64)],
            insts: vec![
                convert_inst(1, ConvertOp::SExt, 0, Ty::I128),
                Inst {
                    results: vec![(ValId(2), Ty::Ptr)],
                    op: Op::StackAddr(SlotId(0)),
                },
                Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: ValId(2),
                        offset: 0,
                        val: ValId(1),
                        flags: MemFlags::natural(),
                    },
                },
                Inst {
                    results: vec![(ValId(3), Ty::I128)],
                    op: Op::Load {
                        addr: ValId(2),
                        offset: 0,
                        ty: Ty::I128,
                        flags: MemFlags::natural(),
                    },
                },
                convert_inst(4, ConvertOp::Trunc, 3, Ty::I64),
            ],
            term: Term::Return {
                vals: vec![ValId(4)],
            },
        }],
    );

    cleanup_function(&mut func);

    assert!(func.slots.is_empty());
    assert_eq!(count_stores(&func), 0);
    assert_eq!(count_loads(&func), 0);
    assert_eq!(count_stack_addrs(&func), 0);
    assert!(collect_converts(&func).is_empty());
    assert!(func.blocks[0].insts.is_empty());
    assert_eq!(
        func.blocks[0].term,
        Term::Return {
            vals: vec![ValId(0)],
        }
    );

    let program = wrap_program(func);
    let validated = validate(&program).expect("valid lir");
    let mut host = NoopHost;
    assert_eq!(
        run(&validated, FuncId(0), &[Scalar::I64(-777)], &mut host),
        Ok(Outcome::Returned(vec![Scalar::I64(-777)]))
    );
}

#[test]
fn guarded_div_lowering_eliminates_sext_trunc_round_trip_and_i128_slot() {
    let mut types = TypeTable::new();
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let i128_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    let span = Span::default();
    let mut interner = Interner::new();

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(interner.intern("guarded_div")),
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: i64_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: i64_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: i64_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i64_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: i64_ty,
                mutable: true,
                span,
            },
        ],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: i128_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Div,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            },
                            ty: i128_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                            ty: i64_ty,
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span,
            },
            span,
        }],
        return_ty: i64_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let mir = MirProgram {
        functions: vec![func],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    let mut fn_ranges = MirFunctionIntRanges::default();
    fn_ranges.locals.insert(
        MirLocalId(1),
        MirIntRange {
            min: 1,
            max: i128::from(i64::MAX),
        },
    );
    fn_ranges.temps.insert(
        MirTempId(0),
        MirIntRange {
            min: i128::from(i64::MIN),
            max: i128::from(i64::MAX),
        },
    );
    ctx.proven_int_ranges.insert(MirFunctionId(0), fn_ranges);

    let validated_mir = ValidatedMir::new(mir, ctx).expect("valid mir");
    let lir = lower_program_with_config(&validated_mir, LowerConfig::canonical())
        .expect("lower guarded_div to lir");
    let lir_fn = &lir.functions[0];

    assert!(
        collect_converts(lir_fn).is_empty(),
        "expected zero sext/trunc round-trip converts, got: {:?}",
        collect_converts(lir_fn)
    );
    assert!(
        !lir_fn.slots.iter().any(|s| s.size >= 16),
        "expected zero 16-byte i128 stack slots, got: {:?}",
        lir_fn.slots
    );
    assert_eq!(count_stores(lir_fn), 0);
    assert_eq!(count_loads(lir_fn), 0);

    let div_tys: Vec<Ty> = lir_fn
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|inst| match inst.op {
            Op::IntBin {
                op: IntBinOp::SDivFloor,
                ..
            } => inst.results.first().map(|(_, ty)| *ty),
            _ => None,
        })
        .collect();
    assert_eq!(div_tys, vec![Ty::I64]);

    let validated = validate(&lir).expect("valid lir");
    let mut host = NoopHost;
    for (a, b) in [(-7_i64, 3_i64), (i64::MIN, 2), (42, 7), (0, 5)] {
        assert_eq!(
            run(
                &validated,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::I64(a), Scalar::I64(b)],
                &mut host
            ),
            Ok(Outcome::Returned(vec![Scalar::I64(a.div_euclid(b))]))
        );
    }
}
