//! Tests for flow-sensitive elision of redundant `VariantField` runtime tag checks (#2575).

use crate::*;
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir_oracle::{NoopHost, Outcome, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirCallee,
    MirInterner, MirIntrinsic, MirLocal, MirParam, MirParamMode, MirPlace, MirProgram,
    MirProjection, MirRuntimeCall, MirStatement, MirSwitchCase, MirTerminator, MirTypeCheckOp,
    MirValidationContext,
};

fn span() -> Span {
    Span::default()
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: span(),
    }
}

fn block(id: u32, statements: Vec<MirStatement>, terminator: MirTerminator) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator,
        span: span(),
    }
}

fn place(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn assign(dst: MirPlace, value: MirValue) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign { place: dst, value },
        span: span(),
    }
}

fn ret(id: u32) -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(id)))),
        span: span(),
    }
}

fn i64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)))
}

fn bool_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)))
}

fn val_op(id: u32, kind: MirValueKind, ty: MirType) -> MirValue {
    MirValue {
        id: MirValueId(id),
        kind,
        ty,
        span: span(),
    }
}

fn type_check_stmt(
    dst: MirPlace,
    arg: MirOperand,
    target_ty: MirType,
    positive: bool,
    b_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(dst),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
                    ty: target_ty,
                    positive,
                }),
                args: vec![arg],
                return_ty: b_ty,
            },
        },
        span: span(),
    }
}

fn variant_field_place(local_id: u32, variant: DefId, field: radix_lexer::Symbol) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(local_id)),
        projections: vec![MirProjection::VariantField { variant, field }],
    }
}

struct ExprFixture {
    interner: Interner,
    types: TypeTable,
    i64_t: MirType,
    bool_t: MirType,
    expr_def: DefId,
    num_def: DefId,
    add_def: DefId,
    mul_def: DefId,
    expr_ty: MirType,
    num_ty: MirType,
    add_ty: MirType,
    mul_ty: MirType,
    sym_value: radix_lexer::Symbol,
    sym_left: radix_lexer::Symbol,
    sym_right: radix_lexer::Symbol,
}

impl ExprFixture {
    fn new() -> Self {
        let mut interner = Interner::new();
        let sym_value = interner.intern("value");
        let sym_left = interner.intern("left");
        let sym_right = interner.intern("right");

        let mut types = TypeTable::new();
        let i64_t = i64_ty(&mut types);
        let bool_t = bool_ty(&mut types);

        let expr_def = DefId(10);
        let num_def = DefId(11);
        let add_def = DefId(12);
        let mul_def = DefId(13);

        let expr_ty = MirType::semantic(types.intern(Type::Enum(expr_def)));
        let num_ty = MirType::semantic(types.intern(Type::Struct(num_def)));
        let add_ty = MirType::semantic(types.intern(Type::Struct(add_def)));
        let mul_ty = MirType::semantic(types.intern(Type::Struct(mul_def)));

        Self {
            interner,
            types,
            i64_t,
            bool_t,
            expr_def,
            num_def,
            add_def,
            mul_def,
            expr_ty,
            num_ty,
            add_ty,
            mul_ty,
            sym_value,
            sym_left,
            sym_right,
        }
    }

    fn ctx(&self) -> MirValidationContext<'_> {
        let mut ctx = MirValidationContext::new(&self.types);
        ctx.interner = MirInterner::Borrowed(&self.interner);
        ctx.enum_variants.insert(
            self.expr_def,
            vec![self.num_def, self.add_def, self.mul_def],
        );
        ctx.variant_parents.insert(self.num_def, self.expr_def);
        ctx.variant_parents.insert(self.add_def, self.expr_def);
        ctx.variant_parents.insert(self.mul_def, self.expr_def);
        ctx.variant_field_order
            .insert(self.num_def, vec![self.sym_value]);
        ctx.variant_field_order
            .insert(self.add_def, vec![self.sym_left, self.sym_right]);
        ctx.variant_field_order
            .insert(self.mul_def, vec![self.sym_left, self.sym_right]);
        ctx.variant_fields.insert(
            self.num_def,
            [(self.sym_value, self.i64_t)].into_iter().collect(),
        );
        ctx.variant_fields.insert(
            self.add_def,
            [(self.sym_left, self.i64_t), (self.sym_right, self.i64_t)]
                .into_iter()
                .collect(),
        );
        ctx.variant_fields.insert(
            self.mul_def,
            [(self.sym_left, self.i64_t), (self.sym_right, self.i64_t)]
                .into_iter()
                .collect(),
        );
        ctx
    }

    fn construct_variant(&self, dst: u32, variant: DefId, args: Vec<MirOperand>) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: place(dst),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::EnumVariant(variant),
                    fields: MirAggregateFields::Ordered(
                        args.into_iter().map(MirAggregateItem::Operand).collect(),
                    ),
                    ty: self.expr_ty,
                },
            },
            span: span(),
        }
    }

    fn expr_fn(&self, extra_locals: Vec<MirLocal>, mut extra_blocks: Vec<MirBlock>) -> MirFunction {
        let mut blocks = vec![
            block(
                0,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Switch {
                        value: MirOperand::Place(place(0)),
                        cases: vec![
                            MirSwitchCase {
                                value: MirConstant::Int(0),
                                target: MirBlockId(1),
                            },
                            MirSwitchCase {
                                value: MirConstant::Int(1),
                                target: MirBlockId(2),
                            },
                        ],
                        default: MirBlockId(3),
                    },
                    span: span(),
                },
            ),
            block(
                1,
                vec![self.construct_variant(3, self.num_def, vec![MirOperand::Place(place(1))])],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(4)),
                    span: span(),
                },
            ),
            block(
                2,
                vec![self.construct_variant(
                    3,
                    self.add_def,
                    vec![MirOperand::Place(place(1)), MirOperand::Place(place(2))],
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(4)),
                    span: span(),
                },
            ),
            block(
                3,
                vec![self.construct_variant(
                    3,
                    self.mul_def,
                    vec![MirOperand::Place(place(1)), MirOperand::Place(place(2))],
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(4)),
                    span: span(),
                },
            ),
        ];
        blocks.append(&mut extra_blocks);

        let mut locals = vec![
            local(0, self.i64_t),
            local(1, self.i64_t),
            local(2, self.i64_t),
            local(3, self.expr_ty),
        ];
        locals.extend(extra_locals);

        MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: (0..3)
                .map(|i| MirParam {
                    local: MirLocalId(i),
                    name: None,
                    ty: self.i64_t,
                    mode: MirParamMode::Owned,
                    span: span(),
                })
                .collect(),
            locals,
            temps: vec![],
            blocks,
            return_ty: self.i64_t,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }
    }
}

fn count_program_logic_traps(func: &Function) -> usize {
    func.blocks
        .iter()
        .filter(|b| {
            matches!(
                b.term,
                Term::Trap {
                    kind: TrapKind::ProgramLogic,
                    ..
                }
            )
        })
        .count()
}

fn count_i32_loads(func: &Function) -> usize {
    func.blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|inst| matches!(inst.op, Op::Load { ty: Ty::I32, .. }))
        .count()
}

fn assert_trapped_program_logic(out: &Outcome) {
    assert!(
        matches!(
            out,
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                ..
            }
        ),
        "expected TrapKind::ProgramLogic, got {out:?}"
    );
}

fn lower_and_run(
    prog: MirProgram,
    ctx: MirValidationContext<'_>,
    fn_idx: u32,
    args: &[i64],
) -> (Function, Outcome) {
    let validated = ValidatedMir::new(prog, ctx).expect("valid MIR");
    let text = lower_to_sexp(&validated).expect("lower_to_sexp");
    let body = text.strip_prefix("+++ sexp lir\n").expect("sexp header");
    let lir = sexp::decode(body).expect("decode sexp");
    let checked = validate(&lir).expect("validate LIR");
    let func = lir.functions[fn_idx as usize].clone();
    let mut lir_args = Vec::with_capacity(args.len() + 1);
    lir_args.push(Scalar::Ptr(0));
    lir_args.extend(args.iter().map(|&n| Scalar::I64(n)));
    let mut host = NoopHost;
    let out = run(&checked, FuncId(fn_idx), &lir_args, &mut host).expect("oracle run");
    (func, out)
}

#[test]
fn match_arms_elide_all_redundant_variant_tag_checks() {
    let f = ExprFixture::new();
    let func = f.expr_fn(
        vec![local(4, f.bool_t), local(5, f.i64_t)],
        vec![
            block(
                4,
                vec![type_check_stmt(
                    place(4),
                    MirOperand::Place(place(3)),
                    f.num_ty,
                    true,
                    f.bool_t,
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(4)),
                        then_block: MirBlockId(5),
                        else_block: MirBlockId(6),
                    },
                    span: span(),
                },
            ),
            block(
                5,
                vec![assign(
                    place(5),
                    val_op(
                        0,
                        MirValueKind::Operand(MirOperand::Place(variant_field_place(
                            3,
                            f.num_def,
                            f.sym_value,
                        ))),
                        f.i64_t,
                    ),
                )],
                ret(5),
            ),
            block(
                6,
                vec![type_check_stmt(
                    place(4),
                    MirOperand::Place(place(3)),
                    f.add_ty,
                    true,
                    f.bool_t,
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(4)),
                        then_block: MirBlockId(7),
                        else_block: MirBlockId(8),
                    },
                    span: span(),
                },
            ),
            block(
                7,
                vec![assign(
                    place(5),
                    val_op(
                        1,
                        MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(variant_field_place(3, f.add_def, f.sym_left)),
                            rhs: MirOperand::Place(variant_field_place(3, f.add_def, f.sym_right)),
                        },
                        f.i64_t,
                    ),
                )],
                ret(5),
            ),
            block(
                8,
                vec![type_check_stmt(
                    place(4),
                    MirOperand::Place(place(3)),
                    f.mul_ty,
                    true,
                    f.bool_t,
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(4)),
                        then_block: MirBlockId(9),
                        else_block: MirBlockId(10),
                    },
                    span: span(),
                },
            ),
            block(
                9,
                vec![assign(
                    place(5),
                    val_op(
                        2,
                        MirValueKind::Binary {
                            op: MirBinOp::Mul,
                            lhs: MirOperand::Place(variant_field_place(3, f.mul_def, f.sym_left)),
                            rhs: MirOperand::Place(variant_field_place(3, f.mul_def, f.sym_right)),
                        },
                        f.i64_t,
                    ),
                )],
                ret(5),
            ),
            block(
                10,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Unreachable,
                    span: span(),
                },
            ),
        ],
    );
    let prog = MirProgram {
        functions: vec![func],
    };
    let (lir_fn, out_num) = lower_and_run(prog.clone(), f.ctx(), 0, &[0, 42, 0]);
    assert_eq!(out_num, Outcome::Returned(vec![Scalar::I64(42)]));
    assert_eq!(count_program_logic_traps(&lir_fn), 0);
    assert_eq!(count_i32_loads(&lir_fn), 3);

    let (_, out_add) = lower_and_run(prog.clone(), f.ctx(), 0, &[1, 10, 32]);
    assert_eq!(out_add, Outcome::Returned(vec![Scalar::I64(42)]));
    let (_, out_mul) = lower_and_run(prog, f.ctx(), 0, &[2, 6, 7]);
    assert_eq!(out_mul, Outcome::Returned(vec![Scalar::I64(42)]));
}

#[test]
fn negated_type_check_seeds_else_branch() {
    let f = ExprFixture::new();
    let func = f.expr_fn(
        vec![local(4, f.bool_t), local(5, f.i64_t)],
        vec![
            block(
                4,
                vec![type_check_stmt(
                    place(4),
                    MirOperand::Place(place(3)),
                    f.add_ty,
                    false,
                    f.bool_t,
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(4)),
                        then_block: MirBlockId(5),
                        else_block: MirBlockId(6),
                    },
                    span: span(),
                },
            ),
            block(
                5,
                vec![assign(
                    place(5),
                    val_op(
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-1))),
                        f.i64_t,
                    ),
                )],
                ret(5),
            ),
            block(
                6,
                vec![assign(
                    place(5),
                    val_op(
                        1,
                        MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(variant_field_place(3, f.add_def, f.sym_left)),
                            rhs: MirOperand::Place(variant_field_place(3, f.add_def, f.sym_right)),
                        },
                        f.i64_t,
                    ),
                )],
                ret(5),
            ),
        ],
    );
    let prog = MirProgram {
        functions: vec![func],
    };
    let (lir_fn, out_add) = lower_and_run(prog.clone(), f.ctx(), 0, &[1, 12, 30]);
    assert_eq!(out_add, Outcome::Returned(vec![Scalar::I64(42)]));
    assert_eq!(count_program_logic_traps(&lir_fn), 0);
    let (_, out_num) = lower_and_run(prog, f.ctx(), 0, &[0, 99, 0]);
    assert_eq!(out_num, Outcome::Returned(vec![Scalar::I64(-1)]));
}

#[test]
fn unchecked_variant_field_keeps_one_guard_and_elides_second() {
    let f = ExprFixture::new();
    let func = f.expr_fn(
        vec![local(4, f.i64_t)],
        vec![block(
            4,
            vec![assign(
                place(4),
                val_op(
                    0,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(variant_field_place(3, f.add_def, f.sym_left)),
                        rhs: MirOperand::Place(variant_field_place(3, f.add_def, f.sym_right)),
                    },
                    f.i64_t,
                ),
            )],
            ret(4),
        )],
    );
    let prog = MirProgram {
        functions: vec![func],
    };
    let (lir_fn, out_add) = lower_and_run(prog.clone(), f.ctx(), 0, &[1, 10, 32]);
    assert_eq!(out_add, Outcome::Returned(vec![Scalar::I64(42)]));
    assert_eq!(count_program_logic_traps(&lir_fn), 1);
    let (_, out_num) = lower_and_run(prog, f.ctx(), 0, &[0, 99, 0]);
    assert_trapped_program_logic(&out_num);
}

#[test]
fn reassigning_enum_local_invalidates_proven_variant() {
    let f = ExprFixture::new();
    let func = f.expr_fn(
        vec![local(4, f.bool_t), local(5, f.i64_t)],
        vec![
            block(
                4,
                vec![type_check_stmt(
                    place(4),
                    MirOperand::Place(place(3)),
                    f.add_ty,
                    true,
                    f.bool_t,
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(4)),
                        then_block: MirBlockId(5),
                        else_block: MirBlockId(6),
                    },
                    span: span(),
                },
            ),
            block(
                5,
                vec![
                    assign(
                        place(5),
                        val_op(
                            0,
                            MirValueKind::Operand(MirOperand::Place(variant_field_place(
                                3, f.add_def, f.sym_left,
                            ))),
                            f.i64_t,
                        ),
                    ),
                    f.construct_variant(
                        3,
                        f.num_def,
                        vec![MirOperand::Constant(MirConstant::Int(7))],
                    ),
                    assign(
                        place(5),
                        val_op(
                            1,
                            MirValueKind::Operand(MirOperand::Place(variant_field_place(
                                3,
                                f.add_def,
                                f.sym_right,
                            ))),
                            f.i64_t,
                        ),
                    ),
                ],
                ret(5),
            ),
            block(
                6,
                vec![assign(
                    place(5),
                    val_op(
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                        f.i64_t,
                    ),
                )],
                ret(5),
            ),
        ],
    );
    let prog = MirProgram {
        functions: vec![func],
    };
    let (lir_fn, out_add) = lower_and_run(prog, f.ctx(), 0, &[1, 10, 32]);
    assert_eq!(count_program_logic_traps(&lir_fn), 1);
    assert_trapped_program_logic(&out_add);
}

#[test]
fn multi_predecessor_join_keeps_variant_tag_guard() {
    let f = ExprFixture::new();
    let func = f.expr_fn(
        vec![local(4, f.bool_t), local(5, f.i64_t)],
        vec![
            block(
                4,
                vec![type_check_stmt(
                    place(4),
                    MirOperand::Place(place(3)),
                    f.add_ty,
                    true,
                    f.bool_t,
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(4)),
                        then_block: MirBlockId(5),
                        else_block: MirBlockId(6),
                    },
                    span: span(),
                },
            ),
            block(
                5,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(7)),
                    span: span(),
                },
            ),
            block(
                6,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(7)),
                    span: span(),
                },
            ),
            block(
                7,
                vec![assign(
                    place(5),
                    val_op(
                        0,
                        MirValueKind::Operand(MirOperand::Place(variant_field_place(
                            3, f.add_def, f.sym_left,
                        ))),
                        f.i64_t,
                    ),
                )],
                ret(5),
            ),
        ],
    );
    let prog = MirProgram {
        functions: vec![func],
    };
    let (lir_fn, out_add) = lower_and_run(prog.clone(), f.ctx(), 0, &[1, 17, 25]);
    assert_eq!(count_program_logic_traps(&lir_fn), 1);
    assert_eq!(out_add, Outcome::Returned(vec![Scalar::I64(17)]));
    let (_, out_num) = lower_and_run(prog, f.ctx(), 0, &[0, 99, 0]);
    assert_trapped_program_logic(&out_num);
}

#[test]
fn mutation_between_type_check_and_branch_does_not_seed_arm() {
    let f = ExprFixture::new();
    let func = f.expr_fn(
        vec![local(4, f.bool_t), local(5, f.i64_t)],
        vec![
            block(
                4,
                vec![
                    type_check_stmt(
                        place(4),
                        MirOperand::Place(place(3)),
                        f.add_ty,
                        true,
                        f.bool_t,
                    ),
                    f.construct_variant(
                        3,
                        f.num_def,
                        vec![MirOperand::Constant(MirConstant::Int(5))],
                    ),
                ],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(4)),
                        then_block: MirBlockId(5),
                        else_block: MirBlockId(6),
                    },
                    span: span(),
                },
            ),
            block(
                5,
                vec![assign(
                    place(5),
                    val_op(
                        0,
                        MirValueKind::Operand(MirOperand::Place(variant_field_place(
                            3, f.add_def, f.sym_left,
                        ))),
                        f.i64_t,
                    ),
                )],
                ret(5),
            ),
            block(
                6,
                vec![assign(
                    place(5),
                    val_op(
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                        f.i64_t,
                    ),
                )],
                ret(5),
            ),
        ],
    );
    let prog = MirProgram {
        functions: vec![func],
    };
    let (lir_fn, out_add) = lower_and_run(prog, f.ctx(), 0, &[1, 10, 32]);
    assert_eq!(count_program_logic_traps(&lir_fn), 1);
    assert_trapped_program_logic(&out_add);
}

#[test]
fn branch_with_same_then_and_else_target_does_not_seed() {
    let f = ExprFixture::new();
    let func = f.expr_fn(
        vec![local(4, f.bool_t), local(5, f.i64_t)],
        vec![
            block(
                4,
                vec![type_check_stmt(
                    place(4),
                    MirOperand::Place(place(3)),
                    f.add_ty,
                    true,
                    f.bool_t,
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(4)),
                        then_block: MirBlockId(5),
                        else_block: MirBlockId(5),
                    },
                    span: span(),
                },
            ),
            block(
                5,
                vec![assign(
                    place(5),
                    val_op(
                        0,
                        MirValueKind::Operand(MirOperand::Place(variant_field_place(
                            3, f.add_def, f.sym_left,
                        ))),
                        f.i64_t,
                    ),
                )],
                ret(5),
            ),
        ],
    );
    let prog = MirProgram {
        functions: vec![func],
    };
    let (lir_fn, out_num) = lower_and_run(prog, f.ctx(), 0, &[0, 99, 0]);
    assert_eq!(count_program_logic_traps(&lir_fn), 1);
    assert_trapped_program_logic(&out_num);
}

#[test]
fn mut_ref_call_invalidates_proven_variant() {
    let f = ExprFixture::new();
    let void_ty = MirType::semantic(f.types.primitive(Primitive::Void));
    let main_fn = f.expr_fn(
        vec![local(4, f.bool_t), local(5, f.i64_t)],
        vec![
            block(
                4,
                vec![type_check_stmt(
                    place(4),
                    MirOperand::Place(place(3)),
                    f.add_ty,
                    true,
                    f.bool_t,
                )],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(4)),
                        then_block: MirBlockId(5),
                        else_block: MirBlockId(6),
                    },
                    span: span(),
                },
            ),
            block(
                5,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: None,
                            callee: MirCallee::Function(MirFunctionId(1)),
                            args: vec![MirOperand::Place(place(3))],
                        },
                        span: span(),
                    },
                    assign(
                        place(5),
                        val_op(
                            0,
                            MirValueKind::Operand(MirOperand::Place(variant_field_place(
                                3, f.add_def, f.sym_left,
                            ))),
                            f.i64_t,
                        ),
                    ),
                ],
                ret(5),
            ),
            block(
                6,
                vec![assign(
                    place(5),
                    val_op(
                        0,
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                        f.i64_t,
                    ),
                )],
                ret(5),
            ),
        ],
    );
    let clobber_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: f.expr_ty,
            mode: MirParamMode::MutRef,
            span: span(),
        }],
        locals: vec![local(0, f.expr_ty)],
        temps: vec![],
        blocks: vec![block(
            0,
            vec![f.construct_variant(
                0,
                f.num_def,
                vec![MirOperand::Constant(MirConstant::Int(0))],
            )],
            MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
        )],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let prog = MirProgram {
        functions: vec![main_fn, clobber_fn],
    };
    let (lir_fn, out_add) = lower_and_run(prog, f.ctx(), 0, &[1, 10, 32]);
    assert_eq!(count_program_logic_traps(&lir_fn), 1);
    assert_trapped_program_logic(&out_add);
}
