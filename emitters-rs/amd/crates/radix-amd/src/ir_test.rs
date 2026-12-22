use crate::{ir::*, reg::*, sexp, target::TargetProfile, verify};

pub(super) fn scalar() -> Type {
    Type::Reg {
        bank: Bank::Scalar,
        width: 1,
    }
}
pub(super) fn v(id: u32, ty: Type, access: Access) -> Operand {
    Operand::virtual_reg(id, ty, access)
}
pub(super) fn edge(target: u32, args: Vec<Operand>) -> Edge {
    Edge {
        target: BlockId(target),
        args,
    }
}
pub(super) fn block(
    id: u32,
    params: Vec<Param>,
    instructions: Vec<Inst>,
    terminator: Terminator,
) -> Block {
    Block {
        id: BlockId(id),
        params,
        instructions,
        terminator: Some(terminator),
    }
}
pub(super) fn fixture(profile: TargetProfile) -> Module {
    let mask = Type::LaneMask {
        words: profile.wave.mask_words(),
    };
    Module {
        stage: Stage::Virtual,
        profile,
        kernels: vec![Kernel {
            name: "kernel".into(),
            blocks: vec![
                block(
                    0,
                    vec![
                        Param {
                            reg: Register::Virtual(VReg(0)),
                            ty: scalar(),
                        },
                        Param {
                            reg: Register::Virtual(VReg(1)),
                            ty: mask,
                        },
                    ],
                    vec![
                        Inst {
                            op: Op::Arithmetic(Arithmetic::Add),
                            operands: vec![
                                v(2, scalar(), Access::Def),
                                v(0, scalar(), Access::Use),
                            ],
                        },
                        Inst {
                            op: Op::Memory {
                                space: AddressSpace::Global,
                                effect: MemoryEffect::Read,
                            },
                            operands: vec![v(2, scalar(), Access::Use)],
                        },
                        Inst {
                            op: Op::Wait {
                                completion: Completion::Loads,
                                space: AddressSpace::Global,
                            },
                            operands: vec![],
                        },
                    ],
                    Terminator::Branch(edge(
                        1,
                        vec![v(2, scalar(), Access::Use), v(1, mask, Access::Use)],
                    )),
                ),
                block(
                    1,
                    vec![
                        Param {
                            reg: Register::Virtual(VReg(3)),
                            ty: scalar(),
                        },
                        Param {
                            reg: Register::Virtual(VReg(4)),
                            ty: mask,
                        },
                    ],
                    vec![],
                    Terminator::Return,
                ),
            ],
        }],
    }
}
#[test]
fn sexp_valid_cfg_and_golden() {
    for (p, golden, straight_golden) in [
        (
            TargetProfile::gfx942(),
            include_str!("golden64.sexp"),
            include_str!("straight64.sexp"),
        ),
        (
            TargetProfile::wave32(),
            include_str!("golden32.sexp"),
            include_str!("straight32.sexp"),
        ),
    ] {
        let m = fixture(p);
        verify::verify(&m).unwrap();
        assert_eq!(sexp::dump(&m), golden);
        let mut straight = m.clone();
        straight.kernels[0].blocks.truncate(1);
        straight.kernels[0].blocks[0].terminator = Some(Terminator::Return);
        verify::verify(&straight).unwrap();
        assert_eq!(sexp::dump(&straight), straight_golden);
    }
}
pub(super) fn rejected(m: &Module, kind: &str) {
    assert_eq!(verify::verify(m).unwrap_err().kind, kind);
}
#[test]
fn verify_invalid_constraints_and_cfg() {
    let base = fixture(TargetProfile::wave32());
    let mut m = base.clone();
    m.kernels[0].blocks[0].params[0].ty = Type::Reg {
        bank: Bank::Accum,
        width: 1,
    };
    rejected(&m, "bank-unavailable");
    let mut m = base.clone();
    m.kernels[0].blocks[0].params[1].ty = Type::LaneMask { words: 2 };
    rejected(&m, "mask-width");
    let mut m = base.clone();
    m.kernels[0].blocks[0].instructions[0].operands[0].fixed = Some(PReg::General {
        bank: Bank::Scalar,
        index: 1,
        width: 2,
    });
    m.kernels[0].blocks[0].instructions[0].operands[0].ty = Type::Reg {
        bank: Bank::Scalar,
        width: 2,
    };
    rejected(&m, "tuple-alignment");
    let mut m = base.clone();
    m.kernels[0].blocks[0].terminator = Some(Terminator::BranchIf {
        condition: v(1, Type::LaneMask { words: 1 }, Access::Use),
        then_edge: edge(
            1,
            vec![
                v(2, scalar(), Access::Use),
                v(1, Type::LaneMask { words: 1 }, Access::Use),
            ],
        ),
        else_edge: edge(
            1,
            vec![
                v(2, scalar(), Access::Use),
                v(1, Type::LaneMask { words: 1 }, Access::Use),
            ],
        ),
    });
    rejected(&m, "branch-condition");
    let mut m = base.clone();
    if let Some(Terminator::Branch(e)) = &mut m.kernels[0].blocks[0].terminator {
        e.args.pop();
    }
    rejected(&m, "edge-arity");
    let mut m = base.clone();
    if let Some(Terminator::Branch(e)) = &mut m.kernels[0].blocks[0].terminator {
        e.args[0].ty = Type::ScalarBool;
    }
    rejected(&m, "edge-type");
    let mut m = base.clone();
    m.kernels[0].blocks[0].instructions[0].operands[1].reg = Register::Virtual(VReg(99));
    rejected(&m, "undefined-vreg");
    let mut m = base.clone();
    m.kernels[0].blocks[0].terminator = None;
    rejected(&m, "missing-terminator");
}
#[test]
fn verify_dominance_and_physical_constraints() {
    let mut m = fixture(TargetProfile::gfx942());
    m.kernels[0].blocks[0].instructions[0].operands[1] = v(2, scalar(), Access::Use);
    rejected(&m, "dominance");
    let mut m = fixture(TargetProfile::gfx942());
    let o = &mut m.kernels[0].blocks[0].instructions[0].operands[1];
    o.reg = Register::Physical(PReg::Special(Special::Scc));
    rejected(&m, "special-register");
    let mut m = fixture(TargetProfile::gfx942());
    let o = &mut m.kernels[0].blocks[0].instructions[0].operands[1];
    o.fixed = Some(PReg::General {
        bank: Bank::Scalar,
        index: 0,
        width: 1,
    });
    o.tied = Some(0);
    o.implicit = true;
    rejected(&m, "implicit-register");
}

#[test]
fn verify_loop_mask_and_allocated_registers() {
    for p in [TargetProfile::gfx942(), TargetProfile::wave32()] {
        let mask = Type::LaneMask {
            words: p.wave.mask_words(),
        };
        let mut exec = Operand {
            reg: Register::Physical(PReg::Special(Special::Exec)),
            ty: mask,
            access: Access::Use,
            fixed: None,
            tied: None,
            implicit: true,
        };
        let save = Inst {
            op: Op::SaveExec,
            operands: vec![v(1, mask, Access::Def), exec.clone()],
        };
        exec.access = Access::Def;
        let restore = Inst {
            op: Op::RestoreExec,
            operands: vec![exec, v(2, mask, Access::Use)],
        };
        let mut m = Module {
            stage: Stage::Virtual,
            profile: p,
            kernels: vec![Kernel {
                name: "loop".into(),
                blocks: vec![
                    block(
                        0,
                        vec![],
                        vec![save],
                        Terminator::Branch(edge(1, vec![v(1, mask, Access::Use)])),
                    ),
                    block(
                        1,
                        vec![Param {
                            reg: Register::Virtual(VReg(2)),
                            ty: mask,
                        }],
                        vec![restore],
                        Terminator::BranchExecZero {
                            zero: edge(2, vec![]),
                            nonzero: edge(1, vec![v(2, mask, Access::Use)]),
                        },
                    ),
                    block(2, vec![], vec![], Terminator::Return),
                ],
            }],
        };
        verify::verify(&m).unwrap();
        let dump = sexp::dump(&m);
        assert!(dump.contains("(Use Exec (lane-mask "));
        assert!(dump.contains(" implicit)"));
        m.kernels[0].blocks[0].instructions[0].operands[1].ty = Type::ScalarBool;
        rejected(&m, "special-register");
    }
    let mut m = fixture(TargetProfile::gfx942());
    let inst = &mut m.kernels[0].blocks[0].instructions[0];
    let r = PReg::General {
        bank: Bank::Accum,
        index: 4,
        width: 4,
    };
    let t = Type::Reg {
        bank: Bank::Accum,
        width: 4,
    };
    inst.operands = vec![
        Operand {
            reg: Register::Physical(r),
            ty: t,
            access: Access::Def,
            fixed: Some(r),
            tied: Some(1),
            implicit: false,
        },
        Operand {
            reg: Register::Physical(r),
            ty: t,
            access: Access::Use,
            fixed: None,
            tied: Some(0),
            implicit: false,
        },
    ];
    // The branch used the old virtual definition; replace it with a physical value.
    if let Some(Terminator::Branch(e)) = &mut m.kernels[0].blocks[0].terminator {
        e.args[0] = Operand {
            reg: Register::Physical(PReg::General {
                bank: Bank::Scalar,
                index: 0,
                width: 1,
            }),
            ty: scalar(),
            access: Access::Use,
            fixed: None,
            tied: None,
            implicit: false,
        };
    }
    m.kernels[0].blocks[0].instructions[1].operands.clear();
    verify::verify(&m).unwrap();
    let dump = sexp::dump(&m);
    assert!(dump.contains("(fixed (Accum 4 4)) (tied 1)"));
    m.kernels[0].blocks[0].instructions[0].operands[1].reg = Register::Physical(PReg::General {
        bank: Bank::Accum,
        index: 8,
        width: 4,
    });
    rejected(&m, "tied-operand");
}

#[test]
fn verify_joins_require_dominance_and_valid_specials() {
    let cond = Type::ScalarBool;
    let mut m = Module {
        stage: Stage::Virtual,
        profile: TargetProfile::gfx942(),
        kernels: vec![Kernel {
            name: "diamond".into(),
            blocks: vec![
                block(
                    0,
                    vec![Param {
                        reg: Register::Virtual(VReg(0)),
                        ty: cond,
                    }],
                    vec![],
                    Terminator::BranchIf {
                        condition: v(0, cond, Access::Use),
                        then_edge: edge(1, vec![]),
                        else_edge: edge(2, vec![]),
                    },
                ),
                block(
                    1,
                    vec![],
                    vec![Inst {
                        op: Op::Constant(7),
                        operands: vec![v(1, scalar(), Access::Def)],
                    }],
                    Terminator::Branch(edge(3, vec![])),
                ),
                block(2, vec![], vec![], Terminator::Branch(edge(3, vec![]))),
                block(
                    3,
                    vec![],
                    vec![Inst {
                        op: Op::Arithmetic(Arithmetic::Add),
                        operands: vec![v(1, scalar(), Access::Use)],
                    }],
                    Terminator::Return,
                ),
            ],
        }],
    };
    rejected(&m, "dominance");
    m.kernels[0].blocks[3].instructions.clear();
    verify::verify(&m).unwrap();
    m.kernels[0].blocks[0].params[0].ty = Type::LaneMask { words: 1 };
    rejected(&m, "mask-width");
    let mut m = fixture(TargetProfile::gfx942());
    m.profile.special.exec = false;
    m.kernels[0].blocks[1].terminator = Some(Terminator::BranchExecZero {
        zero: edge(
            1,
            vec![
                v(3, scalar(), Access::Use),
                v(4, Type::LaneMask { words: 2 }, Access::Use),
            ],
        ),
        nonzero: edge(
            1,
            vec![
                v(3, scalar(), Access::Use),
                v(4, Type::LaneMask { words: 2 }, Access::Use),
            ],
        ),
    });
    rejected(&m, "special-register");
}
