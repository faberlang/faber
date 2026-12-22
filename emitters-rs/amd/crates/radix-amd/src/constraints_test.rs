use crate::ir_test::{block, edge, rejected, v};
use crate::{ir::*, reg::*, target::TargetProfile, verify};

fn exec(ty: Type, access: Access) -> Operand {
    Operand {
        reg: Register::Physical(PReg::Special(Special::Exec)),
        ty,
        access,
        fixed: None,
        tied: None,
        implicit: true,
    }
}
fn program(profile: TargetProfile) -> Module {
    let ty = Type::LaneMask {
        words: profile.wave.mask_words(),
    };
    Module {
        stage: Stage::Virtual,
        profile,
        kernels: vec![Kernel {
            name: "mask".into(),
            blocks: vec![block(
                0,
                vec![Param {
                    reg: Register::Virtual(VReg(0)),
                    ty,
                }],
                vec![Inst {
                    op: Op::SaveExec,
                    operands: vec![v(1, ty, Access::Def), exec(ty, Access::Use)],
                }],
                Terminator::Return,
            )],
        }],
    }
}

#[test]
fn verify_exec_effective_constraints_both_widths() {
    for profile in [TargetProfile::wave32(), TargetProfile::gfx942()] {
        let base = program(profile);
        let ty = base.kernels[0].blocks[0].params[0].ty;
        let special = PReg::Special(Special::Exec);
        // Direct fixed definition.
        let mut m = base.clone();
        m.kernels[0].blocks[0].instructions[0].operands[0].fixed = Some(special);
        rejected(&m, "special-register-role");
        // The use is virtual, well-typed, defined by the entry parameter and tied to the def.
        let mut m = base.clone();
        let ops = &mut m.kernels[0].blocks[0].instructions[0].operands;
        ops.push(v(0, ty, Access::Use));
        ops[0].tied = Some(2);
        ops[2].fixed = Some(special);
        rejected(&m, "special-register-role");
        // The location flows through SSA identity from another occurrence.
        let mut m = base.clone();
        m.kernels[0].blocks[0].instructions[0]
            .operands
            .push(v(0, ty, Access::Use));
        m.kernels[0].blocks[0].instructions[0].operands[0].tied = Some(2);
        let mut use0 = v(0, ty, Access::Use);
        use0.fixed = Some(special);
        m.kernels[0].blocks[0].instructions.push(Inst {
            op: Op::Selected("consumer".into()),
            operands: vec![use0],
        });
        rejected(&m, "special-register-role");
        // Two ties in different instructions connect three SSA values.
        let mut m = base.clone();
        m.kernels[0].blocks[0].instructions[0]
            .operands
            .push(v(0, ty, Access::Use));
        m.kernels[0].blocks[0].instructions[0].operands[0].tied = Some(2);
        let mut other_def = v(3, ty, Access::Def);
        other_def.tied = Some(1);
        other_def.fixed = Some(special);
        m.kernels[0].blocks[0].instructions.push(Inst {
            op: Op::Selected("tied".into()),
            operands: vec![other_def, v(0, ty, Access::Use)],
        });
        rejected(&m, "special-register-role");
        // A well-formed SaveExec acquires Exec through a separate tied instruction.
        let mut m = base.clone();
        let mut def = v(3, ty, Access::Def);
        def.tied = Some(1);
        m.kernels[0].blocks[0].instructions.push(Inst {
            op: Op::Selected("tied".into()),
            operands: vec![def, v(1, ty, Access::Use)],
        });
        let mut input = v(3, ty, Access::Use);
        input.fixed = Some(special);
        m.kernels[0].blocks[0].instructions.push(Inst {
            op: Op::Selected("consumer".into()),
            operands: vec![input],
        });
        rejected(&m, "special-register-role");
        // Direct tie to the implicit machine-state effect.
        let mut m = base.clone();
        m.kernels[0].blocks[0].instructions[0].operands[0].tied = Some(1);
        rejected(&m, "special-register-role");
        let mut m = base.clone();
        let mut input = v(0, ty, Access::Use);
        input.fixed = Some(special);
        m.kernels[0].blocks[0].instructions = vec![Inst {
            op: Op::RestoreExec,
            operands: vec![input, exec(ty, Access::Def)],
        }];
        rejected(&m, "special-register-role");
        let mut m = base.clone();
        let mut input = v(0, ty, Access::Use);
        input.tied = Some(1);
        m.kernels[0].blocks[0].instructions = vec![Inst {
            op: Op::RestoreExec,
            operands: vec![input, exec(ty, Access::Def)],
        }];
        rejected(&m, "special-register-role");
        // Tied ordinary tuples are valid, but conflicting fixed locations are not.
        let mut m = base;
        let words = match ty {
            Type::LaneMask { words } => words,
            _ => unreachable!(),
        };
        let loc = PReg::General {
            bank: Bank::Scalar,
            index: 0,
            width: words,
        };
        let inst = &mut m.kernels[0].blocks[0].instructions[0];
        inst.op = Op::MaskAnd;
        inst.operands = vec![
            v(1, ty, Access::Def),
            v(0, ty, Access::Use),
            v(0, ty, Access::Use),
        ];
        let ops = &mut inst.operands;
        ops[0].tied = Some(2);
        ops[0].fixed = Some(loc);
        ops[2].fixed = Some(loc);
        verify::verify(&m).unwrap();
        m.kernels[0].blocks[0].instructions[0].operands[2].fixed = Some(PReg::General {
            bank: Bank::Scalar,
            index: u16::from(words),
            width: words,
        });
        rejected(&m, "tied-operand");
    }
}

#[test]
fn verify_stage_reachability_order_and_edges() {
    let mut m = program(TargetProfile::wave32());
    m.stage = Stage::Physical;
    rejected(&m, "physical-vreg");
    m.stage = Stage::Virtual;
    m.kernels[0]
        .blocks
        .push(block(1, vec![], vec![], Terminator::Return));
    rejected(&m, "unreachable-block");
    m.kernels[0].blocks[0].terminator = Some(Terminator::Branch(edge(1, vec![])));
    verify::verify(&m).unwrap();
    let ty = m.kernels[0].blocks[0].params[0].ty;
    m.kernels[0].blocks[0].instructions.insert(
        0,
        Inst {
            op: Op::Selected("early".into()),
            operands: vec![v(1, ty, Access::Use)],
        },
    );
    rejected(&m, "dominance");
}

#[test]
fn sexp_typed_loop_goldens() {
    for (profile, golden) in [
        (TargetProfile::wave32(), include_str!("loop32.sexp")),
        (TargetProfile::gfx942(), include_str!("loop64.sexp")),
    ] {
        let ty = Type::LaneMask {
            words: profile.wave.mask_words(),
        };
        let m = Module {
            stage: Stage::Virtual,
            profile,
            kernels: vec![Kernel {
                name: "loop".into(),
                blocks: vec![
                    block(
                        0,
                        vec![Param {
                            reg: Register::Virtual(VReg(0)),
                            ty,
                        }],
                        vec![],
                        Terminator::Branch(edge(1, vec![v(0, ty, Access::Use)])),
                    ),
                    block(
                        1,
                        vec![Param {
                            reg: Register::Virtual(VReg(1)),
                            ty,
                        }],
                        vec![],
                        Terminator::BranchExecZero {
                            zero: edge(2, vec![]),
                            nonzero: edge(1, vec![v(1, ty, Access::Use)]),
                        },
                    ),
                    block(2, vec![], vec![], Terminator::Return),
                ],
            }],
        };
        verify::verify(&m).unwrap();
        assert_eq!(crate::sexp::dump(&m), golden);
    }
}

#[test]
fn verify_resolved_edge_locations_and_invalid_ties() {
    let mut m = program(TargetProfile::gfx942());
    let ty = m.kernels[0].blocks[0].params[0].ty;
    let r0 = PReg::General {
        bank: Bank::Scalar,
        index: 0,
        width: 2,
    };
    let r2 = PReg::General {
        bank: Bank::Scalar,
        index: 2,
        width: 2,
    };
    let mut constrained = v(0, ty, Access::Use);
    constrained.fixed = Some(r0);
    m.kernels[0].blocks[0].instructions.push(Inst {
        op: Op::Selected("use".into()),
        operands: vec![constrained],
    });
    let mut arg = v(0, ty, Access::Use);
    arg.fixed = Some(r2);
    m.kernels[0].blocks[0].terminator = Some(Terminator::Branch(edge(1, vec![arg])));
    m.kernels[0].blocks.push(block(
        1,
        vec![Param {
            reg: Register::Virtual(VReg(2)),
            ty,
        }],
        vec![],
        Terminator::Return,
    ));
    rejected(&m, "tied-operand");
    // An edge transfers a value, not a location constraint on its destination.
    if let Some(Terminator::Branch(e)) = &mut m.kernels[0].blocks[0].terminator {
        e.args[0].fixed = Some(r0);
    }
    let mut dest = v(2, ty, Access::Use);
    dest.fixed = Some(r2);
    m.kernels[0].blocks[1].instructions.push(Inst {
        op: Op::Selected("use".into()),
        operands: vec![dest],
    });
    verify::verify(&m).unwrap();
    m.kernels[0].blocks[0].instructions[0].operands[0].tied = Some(42);
    rejected(&m, "tied-operand");
    m.kernels[0].blocks[0].instructions[0].operands[0].tied = Some(0);
    rejected(&m, "tied-operand");
}

#[test]
fn verify_physical_reuse_and_special_roles() {
    let ty = Type::Reg {
        bank: Bank::Scalar,
        width: 1,
    };
    let r = PReg::General {
        bank: Bank::Scalar,
        index: 0,
        width: 1,
    };
    let physical = |access| Operand {
        reg: Register::Physical(r),
        ty,
        access,
        fixed: None,
        tied: None,
        implicit: false,
    };
    let mut m = Module {
        stage: Stage::Physical,
        profile: TargetProfile::gfx942(),
        kernels: vec![Kernel {
            name: "reuse".into(),
            blocks: vec![block(
                0,
                vec![],
                vec![
                    Inst {
                        op: Op::Constant(1),
                        operands: vec![physical(Access::Def)],
                    },
                    Inst {
                        op: Op::Constant(2),
                        operands: vec![physical(Access::Def)],
                    },
                    Inst {
                        op: Op::Selected("rmw".into()),
                        operands: vec![physical(Access::UseDef)],
                    },
                ],
                Terminator::Return,
            )],
        }],
    };
    verify::verify(&m).unwrap();
    m.kernels[0].blocks[0].instructions[2].operands[0].reg =
        Register::Physical(PReg::Special(Special::M0));
    rejected(&m, "special-register-role");
}

#[test]
fn verify_scc_branch_condition() {
    let mut m = program(TargetProfile::wave32());
    let scc = Operand {
        reg: Register::Physical(PReg::Special(Special::Scc)),
        ty: Type::ScalarBool,
        access: Access::Use,
        fixed: None,
        tied: None,
        implicit: true,
    };
    m.kernels[0].blocks[0].terminator = Some(Terminator::BranchIf {
        condition: scc,
        then_edge: edge(1, vec![]),
        else_edge: edge(1, vec![]),
    });
    m.kernels[0]
        .blocks
        .push(block(1, vec![], vec![], Terminator::Return));
    verify::verify(&m).unwrap();
    m.profile.special.scc = false;
    rejected(&m, "special-register");
}

#[test]
fn verify_profile_pool_and_resolved_tuple_bounds() {
    use crate::target::AccumAlias;
    let mut m = program(TargetProfile::gfx942());
    let accum = m.profile.accum.as_ref().unwrap();
    assert_eq!(accum.bank.count, 256);
    assert_eq!(accum.bank.granule, 8);
    assert_eq!(
        accum.alias,
        AccumAlias::SharedPool {
            offset_alignment: 4,
            minimum_offset: 4,
            ceiling: 512
        }
    );
    assert_eq!(m.profile.sgpr.count, 102);
    assert_eq!(m.profile.vgpr.granule, 8);
    m.profile.accum.as_mut().unwrap().alias = AccumAlias::SharedPool {
        offset_alignment: 4,
        minimum_offset: 4,
        ceiling: 511,
    };
    rejected(&m, "target-profile");
    let mut m = program(TargetProfile::gfx942());
    let ops = &mut m.kernels[0].blocks[0].instructions[0].operands;
    ops.push(v(0, Type::LaneMask { words: 2 }, Access::Use));
    ops[0].tied = Some(2);
    ops[2].fixed = Some(PReg::General {
        bank: Bank::Scalar,
        index: 1,
        width: 2,
    });
    rejected(&m, "tuple-alignment");
    let mut m = program(TargetProfile::gfx942());
    m.kernels[0].blocks[0].instructions[0].operands[0].fixed = Some(PReg::General {
        bank: Bank::Scalar,
        index: 102,
        width: 2,
    });
    rejected(&m, "register-range");
}

#[test]
fn verify_virtual_usedef_and_loop_backedge_type() {
    let mut m = program(TargetProfile::wave32());
    let ty = m.kernels[0].blocks[0].params[0].ty;
    m.kernels[0].blocks[0].instructions.push(Inst {
        op: Op::Selected("rmw".into()),
        operands: vec![v(0, ty, Access::UseDef)],
    });
    rejected(&m, "virtual-usedef");
    m.kernels[0].blocks[0].instructions.pop();
    m.kernels[0].blocks[0].terminator =
        Some(Terminator::Branch(edge(1, vec![v(0, ty, Access::Use)])));
    m.kernels[0].blocks.push(block(
        1,
        vec![Param {
            reg: Register::Virtual(VReg(2)),
            ty,
        }],
        vec![],
        Terminator::Branch(edge(1, vec![v(2, ty, Access::Use)])),
    ));
    verify::verify(&m).unwrap();
    if let Some(Terminator::Branch(e)) = &mut m.kernels[0].blocks[1].terminator {
        e.args[0].ty = Type::ScalarBool;
    }
    rejected(&m, "edge-type");
}

#[test]
fn verify_semantic_mask_operand_shapes() {
    for profile in [TargetProfile::wave32(), TargetProfile::gfx942()] {
        let ty = Type::LaneMask {
            words: profile.wave.mask_words(),
        };
        let ordinary = |access| Operand {
            reg: Register::Physical(PReg::General {
                bank: Bank::Scalar,
                index: 0,
                width: profile.wave.mask_words(),
            }),
            ty,
            access,
            fixed: None,
            tied: None,
            implicit: false,
        };
        let cases = [
            (
                Op::SaveExec,
                vec![ordinary(Access::Def), exec(ty, Access::Use)],
            ),
            (
                Op::RestoreExec,
                vec![ordinary(Access::Use), exec(ty, Access::Def)],
            ),
            (
                Op::MaskAnd,
                vec![
                    ordinary(Access::Def),
                    ordinary(Access::Use),
                    ordinary(Access::Use),
                ],
            ),
            (
                Op::MaskAndNot,
                vec![
                    ordinary(Access::Def),
                    ordinary(Access::Use),
                    ordinary(Access::Use),
                ],
            ),
        ];
        for (op, operands) in cases {
            let mut m = program(profile.clone());
            m.stage = Stage::Physical;
            m.kernels[0].blocks[0].params.clear();
            m.kernels[0].blocks[0].instructions = vec![Inst { op, operands }];
            verify::verify(&m).unwrap();
            for i in 0..m.kernels[0].blocks[0].instructions[0].operands.len() {
                let mut missing = m.clone();
                missing.kernels[0].blocks[0].instructions[0]
                    .operands
                    .remove(i);
                rejected(&missing, "mask-operands");
            }
            for access in [Access::Use, Access::Def, Access::UseDef] {
                let mut extra = m.clone();
                extra.kernels[0].blocks[0].instructions[0]
                    .operands
                    .push(ordinary(access));
                rejected(&extra, "mask-operands");
            }
            let mut wrong_role = m.clone();
            wrong_role.kernels[0].blocks[0].instructions[0].operands[0].access = Access::UseDef;
            rejected(&wrong_role, "mask-operands");
        }
    }
}
