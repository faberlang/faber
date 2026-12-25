use super::cleanup_function;
use crate::lower_program;
use radix_lexer::Span;
use radix_lir::semantics::Scalar;
use radix_lir::{
    Block, BlockHint, BlockId, CallConv, Constant, FuncId, Function, Inst, Op, Program, Sig,
    SwitchCase, Term, Ty, ValId, validate,
};
use radix_lir_oracle::{NoopHost, Outcome, run};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirStatement, MirStatementKind,
    MirSwitchCase, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::{Primitive, TypeTable};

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
