use crate::ir_test::{block, edge, fixture, rejected, scalar};
use crate::{ir::*, reg::*, sexp, target::TargetProfile, verify};

#[test]
fn sexp_physical_cfg_and_effect_dump() {
    let r = PReg::General {
        bank: Bank::Scalar,
        index: 2,
        width: 1,
    };
    let arg = Operand {
        reg: Register::Physical(r),
        ty: scalar(),
        access: Access::Use,
        fixed: Some(r),
        tied: None,
        implicit: false,
    };
    let m = Module {
        stage: Stage::Physical,
        profile: TargetProfile::gfx942(),
        kernels: vec![Kernel {
            name: "physical".into(),
            blocks: vec![
                block(
                    0,
                    vec![Param {
                        reg: Register::Physical(r),
                        ty: scalar(),
                    }],
                    vec![
                        Inst {
                            op: Op::Address(AddressSpace::Private),
                            operands: vec![arg.clone()],
                        },
                        Inst {
                            op: Op::Memory {
                                space: AddressSpace::Lds,
                                effect: MemoryEffect::Write,
                            },
                            operands: vec![arg.clone()],
                        },
                        Inst {
                            op: Op::Wait {
                                completion: Completion::Stores,
                                space: AddressSpace::Lds,
                            },
                            operands: vec![],
                        },
                        Inst {
                            op: Op::Fence {
                                scope: Scope::Workgroup,
                                effect: MemoryEffect::ReadWrite,
                                order: MemoryOrder::AcquireRelease,
                            },
                            operands: vec![],
                        },
                        Inst {
                            op: Op::WorkgroupBarrier,
                            operands: vec![],
                        },
                    ],
                    Terminator::Branch(edge(1, vec![arg])),
                ),
                block(
                    1,
                    vec![Param {
                        reg: Register::Physical(r),
                        ty: scalar(),
                    }],
                    vec![],
                    Terminator::Return,
                ),
            ],
        }],
    };
    verify::verify(&m).unwrap();
    assert_eq!(sexp::dump(&m), include_str!("physical.sexp"));
}

#[test]
fn verify_rejects_bad_profile_and_cross_fixed_tie() {
    let mut m = fixture(TargetProfile::gfx942());
    m.profile.tuple_widths = &[1, 2, 3];
    rejected(&m, "target-profile");
    let mut m = fixture(TargetProfile::gfx942());
    let op = &mut m.kernels[0].blocks[0].instructions[0].operands;
    op[0].fixed = Some(PReg::General {
        bank: Bank::Scalar,
        index: 0,
        width: 1,
    });
    op[0].tied = Some(1);
    op[1].reg = Register::Physical(PReg::General {
        bank: Bank::Scalar,
        index: 1,
        width: 1,
    });
    rejected(&m, "tied-operand");
}

#[test]
fn sexp_annotations_golden() {
    let r = PReg::General {
        bank: Bank::Vector,
        index: 0,
        width: 1,
    };
    let ty = Type::Reg {
        bank: Bank::Vector,
        width: 1,
    };
    let implicit = |s, ty, access| Operand {
        reg: Register::Physical(PReg::Special(s)),
        ty,
        access,
        fixed: None,
        tied: None,
        implicit: true,
    };
    let m = Module {
        stage: Stage::Physical,
        profile: TargetProfile::gfx942(),
        kernels: vec![Kernel {
            name: "annotations".into(),
            blocks: vec![block(
                0,
                vec![],
                vec![Inst {
                    op: Op::Selected("example".into()),
                    operands: vec![
                        Operand {
                            reg: Register::Physical(r),
                            ty,
                            access: Access::Def,
                            fixed: Some(r),
                            tied: Some(1),
                            implicit: false,
                        },
                        Operand {
                            reg: Register::Physical(r),
                            ty,
                            access: Access::Use,
                            fixed: None,
                            tied: Some(0),
                            implicit: false,
                        },
                        implicit(Special::Exec, Type::LaneMask { words: 2 }, Access::Use),
                        implicit(Special::Vcc, Type::LaneMask { words: 2 }, Access::Def),
                        implicit(Special::Scc, Type::ScalarBool, Access::Def),
                    ],
                }],
                Terminator::Return,
            )],
        }],
    };
    verify::verify(&m).unwrap();
    assert_eq!(sexp::dump(&m), include_str!("annotations.sexp"));
}

#[test]
fn verify_mask_ops_reject_scalar_booleans_and_missing_exec() {
    let mut m = fixture(TargetProfile::wave32());
    let scc = Operand {
        reg: Register::Physical(PReg::Special(Special::Scc)),
        ty: Type::ScalarBool,
        access: Access::Use,
        fixed: None,
        tied: None,
        implicit: true,
    };
    m.kernels[0].blocks[0].instructions.push(Inst {
        op: Op::MaskAnd,
        operands: vec![scc],
    });
    rejected(&m, "mask-type");
    m.kernels[0].blocks[0].instructions.pop();
    m.kernels[0].blocks[0].instructions.push(Inst {
        op: Op::SaveExec,
        operands: vec![],
    });
    rejected(&m, "mask-operands");
}
