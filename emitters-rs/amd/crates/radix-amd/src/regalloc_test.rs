use crate::ir::*;
use crate::ir_test::{block, scalar, v};
use crate::reg::{Access::*, Bank::*, *};
use crate::regalloc::{AllocError, Allocation, RegisterUsage, allocate};
use crate::target::TargetProfile;
use crate::{sexp, verify_phys};

pub(super) fn tuple(bank: Bank, width: u8) -> Type {
    Type::Reg { bank, width }
}
pub(super) fn preg(bank: Bank, index: u16, width: u8) -> PReg {
    PReg::General { bank, index, width }
}
pub(super) fn r(bank: Bank, index: u16, width: u8) -> Register {
    Register::Physical(preg(bank, index, width))
}
pub(super) fn pin(bank: Bank, index: u16, width: u8) -> Param {
    Param {
        reg: r(bank, index, width),
        ty: tuple(bank, width),
    }
}
pub(super) fn param(id: u32, ty: Type) -> Param {
    Param {
        reg: Register::Virtual(VReg(id)),
        ty,
    }
}
pub(super) fn use_pin(param: &Param) -> Operand {
    Operand {
        reg: param.reg,
        ty: param.ty,
        access: Use,
        fixed: None,
        tied: None,
        implicit: false,
    }
}
pub(super) fn selected(name: &str, operands: Vec<Operand>) -> Inst {
    Inst {
        op: Op::Selected(name.into()),
        operands,
    }
}
pub(super) fn program(
    profile: TargetProfile,
    params: Vec<Param>,
    instructions: Vec<Inst>,
) -> Module {
    Module {
        stage: Stage::Virtual,
        profile,
        kernels: vec![Kernel {
            name: "allocate".into(),
            blocks: vec![block(0, params, instructions, Terminator::Return)],
        }],
    }
}
pub(super) fn first(module: &Module) -> &Block {
    &module.kernels[0].blocks[0]
}
pub(super) fn first_mut(module: &mut Module) -> &mut Block {
    &mut module.kernels[0].blocks[0]
}
pub(super) fn verified(a: &Allocation) {
    verify_phys::verify(&a.legalized, &a.physical, &a.usage).unwrap();
}

#[test]
fn aligned_pair_quad_and_accum_with_stable_before_after_dumps() {
    let s4 = tuple(Scalar, 4);
    let v2 = tuple(Vector, 2);
    let a4 = tuple(Accum, 4);
    let m = program(
        TargetProfile::gfx942(),
        vec![pin(Scalar, 7, 1), param(0, v2)],
        vec![
            selected("quad", vec![v(1, s4, Def)]),
            selected("accum", vec![v(2, a4, Def)]),
            selected("consume", vec![v(0, v2, Use), v(1, s4, Use), v(2, a4, Use)]),
        ],
    );
    let a = allocate(&m).unwrap();
    verified(&a);
    assert_eq!(a, allocate(&m).unwrap());
    assert_eq!(
        a.usage,
        [RegisterUsage {
            sgprs: 8,
            vgprs: 2,
            agprs: 4
        }]
    );
    assert_eq!(sexp::dump(&m), include_str!("allocation-virtual.sexp"));
    assert_eq!(
        sexp::dump(&a.physical),
        include_str!("allocation-physical.sexp")
    );
}

#[test]
fn first_fit_accounts_for_alignment_holes_and_abi_live_ins() {
    for p in [TargetProfile::gfx942(), TargetProfile::wave32()] {
        let s = pin(Scalar, 1, 1);
        let vec = pin(Vector, 1, 1);
        let a = allocate(&program(
            p,
            vec![s.clone(), vec.clone()],
            vec![
                selected(
                    "quads",
                    vec![v(0, tuple(Scalar, 4), Def), v(1, tuple(Vector, 2), Def)],
                ),
                selected("consume", vec![use_pin(&s), use_pin(&vec)]),
            ],
        ))
        .unwrap();
        let b = first(&a.physical);
        assert_eq!(b.params, [s, vec]);
        assert_eq!(b.instructions[0].operands[0].reg, r(Scalar, 4, 4));
        assert_eq!(b.instructions[0].operands[1].reg, r(Vector, 2, 2));
        assert_eq!(
            a.usage,
            [RegisterUsage {
                sgprs: 8,
                vgprs: 4,
                agprs: 0
            }]
        );
    }
}

#[test]
fn reserves_future_precolors_and_reuses_dying_inputs() {
    let abi = pin(Scalar, 0, 1);
    let mut future = v(2, scalar(), Def);
    future.fixed = Some(preg(Scalar, 1, 1));
    let mut precolored_input = v(0, scalar(), Use);
    precolored_input.fixed = Some(preg(Scalar, 3, 1));
    let a = allocate(&program(
        TargetProfile::wave32(),
        vec![abi.clone(), param(0, scalar())],
        vec![
            selected("temporary", vec![v(1, scalar(), Def)]),
            selected("precolored", vec![future]),
            selected(
                "consume",
                vec![
                    use_pin(&abi),
                    precolored_input,
                    v(1, scalar(), Use),
                    v(2, scalar(), Use),
                    v(3, scalar(), Def),
                ],
            ),
        ],
    ))
    .unwrap();
    let b = first(&a.physical);
    assert_eq!(b.params, [abi, pin(Scalar, 3, 1)]);
    assert_eq!(b.instructions[0].operands[0].reg, r(Scalar, 2, 1));
    assert_eq!(b.instructions[1].operands[0].reg, r(Scalar, 1, 1));
    assert_eq!(b.instructions[2].operands[4].reg, r(Scalar, 0, 1));
    assert_eq!(a.usage[0].sgprs, 4);
}

#[test]
fn tied_chain_propagates_precolor_and_cannot_destroy_a_live_input() {
    let ty = tuple(Vector, 2);
    let mut def1 = v(1, ty, Def);
    def1.tied = Some(1);
    let mut use1 = v(1, ty, Use);
    use1.tied = Some(0);
    let mut use2 = v(2, ty, Use);
    use2.fixed = Some(preg(Vector, 6, 2));
    let mut m = program(
        TargetProfile::gfx942(),
        vec![param(0, ty)],
        vec![
            selected("v_two_address", vec![def1, v(0, ty, Use)]),
            selected("v_two_address", vec![v(2, ty, Def), use1]),
            selected("consume", vec![use2]),
        ],
    );
    let a = allocate(&m).unwrap();
    let b = first(&a.physical);
    assert_eq!(b.params[0].reg, r(Vector, 6, 2));
    for op in b.instructions.iter().flat_map(|i| &i.operands) {
        assert_eq!(op.reg, r(Vector, 6, 2));
    }
    assert_eq!(a.usage[0].vgprs, 8);
    first_mut(&mut m).instructions[2]
        .operands
        .push(v(0, ty, Use));
    assert!(matches!(allocate(&m), Err(AllocError::InvalidIr(e)) if e.kind == "overlapping-tie"));
}

#[test]
fn fragmented_budget_refuses_whole_tuple_on_both_profiles() {
    for mut p in [TargetProfile::gfx942(), TargetProfile::wave32()] {
        p.vgpr.count = 8;
        let x = pin(Vector, 1, 1);
        let y = pin(Vector, 5, 1);
        let m = program(
            p,
            vec![x.clone(), y.clone()],
            vec![
                selected("quad", vec![v(0, tuple(Vector, 4), Def)]),
                selected("consume", vec![use_pin(&x), use_pin(&y)]),
            ],
        );
        // Six units are free but neither aligned quad fits.
        assert_eq!(
            allocate(&m),
            Err(AllocError::OutOfRegisters {
                bank: Vector,
                width: 4
            })
        );
    }
}

#[test]
fn wide_tuples_and_optional_accum_respect_bank_budgets() {
    let ty = tuple(Accum, 16);
    let abi = pin(Accum, 0, 8);
    let mut m = program(
        TargetProfile::gfx942(),
        vec![abi.clone()],
        vec![
            selected("wide", vec![v(0, ty, Def)]),
            selected("consume", vec![use_pin(&abi)]),
        ],
    );
    let a = allocate(&m).unwrap();
    assert_eq!(
        first(&a.physical).instructions[0].operands[0].reg,
        r(Accum, 16, 16)
    );
    assert_eq!(a.usage[0].agprs, 32);
    m.profile.accum.as_mut().unwrap().bank.count = 16;
    assert_eq!(
        allocate(&m),
        Err(AllocError::OutOfRegisters {
            bank: Accum,
            width: 16
        })
    );
    m.profile = TargetProfile::wave32();
    assert!(matches!(allocate(&m), Err(AllocError::InvalidIr(e)) if e.kind == "bank-unavailable"));
}

#[test]
fn implicit_effects_have_independent_lifetimes_and_clobbers() {
    for p in [TargetProfile::gfx942(), TargetProfile::wave32()] {
        let words = p.wave.mask_words();
        let ty = Type::LaneMask { words };
        let special = |s, access| Operand {
            reg: Register::Physical(PReg::Special(s)),
            ty: if s == Special::Scc {
                Type::ScalarBool
            } else {
                ty
            },
            access,
            fixed: None,
            tied: None,
            implicit: true,
        };
        let mut m = program(
            p,
            vec![],
            vec![
                Inst {
                    op: Op::SaveExec,
                    operands: vec![v(0, ty, Def), special(Special::Exec, Use)],
                },
                selected(
                    "v_compare",
                    vec![special(Special::Exec, Use), special(Special::Vcc, Def)],
                ),
                selected("s_compare", vec![special(Special::Scc, Def)]),
                selected(
                    "effects",
                    vec![special(Special::Vcc, UseDef), special(Special::Scc, Use)],
                ),
                Inst {
                    op: Op::RestoreExec,
                    operands: vec![v(0, ty, Use), special(Special::Exec, Def)],
                },
                selected(
                    "effects",
                    vec![special(Special::Exec, Use), special(Special::Vcc, Use)],
                ),
            ],
        );
        let a = allocate(&m).unwrap();
        assert_eq!(
            a.usage,
            [RegisterUsage {
                sgprs: u16::from(words),
                vgprs: 0,
                agprs: 0
            }]
        );
        let b = first(&a.physical);
        assert_eq!(b.instructions[0].operands[0].reg, r(Scalar, 0, words));
        assert_eq!(b.instructions[1..4], first(&m).instructions[1..4]);
        first_mut(&mut m).instructions[1]
            .operands
            .push(special(Special::Vcc, Def));
        assert!(matches!(allocate(&m), Err(AllocError::InvalidIr(e)) if e.kind == "fixed-overlap"));
    }
}

#[test]
fn allocates_an_empty_self_loop_and_refuses_undeclared_physical_reads() {
    let mut m = program(TargetProfile::wave32(), vec![], vec![]);
    first_mut(&mut m).terminator = Some(Terminator::Branch(crate::ir_test::edge(0, vec![])));
    verified(&allocate(&m).unwrap());
    first_mut(&mut m).terminator = Some(Terminator::Return);
    first_mut(&mut m)
        .instructions
        .push(selected("consume", vec![use_pin(&pin(Scalar, 0, 1))]));
    assert!(
        matches!(allocate(&m), Err(AllocError::InvalidIr(e)) if e.kind == "undefined-physical")
    );
}

#[test]
fn physical_rmw_and_tie_keep_abi_tuple_with_a_single_pair_budget() {
    let mut p = TargetProfile::wave32();
    p.vgpr.count = 2;
    p.vgpr.granule = 1;
    let abi = pin(Vector, 0, 2);
    let mut rmw = use_pin(&abi);
    rmw.access = UseDef;
    let mut def = v(0, abi.ty, Def);
    def.tied = Some(1);
    let a = allocate(&program(
        p,
        vec![abi.clone()],
        vec![
            selected("rmw", vec![rmw]),
            selected("tied", vec![def, use_pin(&abi)]),
            selected("consume", vec![v(0, abi.ty, Use)]),
        ],
    ))
    .unwrap();
    assert!(
        first(&a.physical)
            .instructions
            .iter()
            .flat_map(|i| &i.operands)
            .all(|o| o.reg == abi.reg)
    );
    assert_eq!(a.usage[0].vgprs, 2);
}

#[test]
fn full_budget_refuses_a_new_value_without_a_spill() {
    let mut p = TargetProfile::wave32();
    p.vgpr.count = 2;
    p.vgpr.granule = 1;
    let v2 = tuple(Vector, 2);
    let m = program(
        p,
        vec![param(0, v2)],
        vec![
            selected("define", vec![v(1, tuple(Vector, 1), Def)]),
            selected("consume", vec![v(0, v2, Use)]),
        ],
    );
    assert_eq!(
        allocate(&m),
        Err(AllocError::OutOfRegisters {
            bank: Vector,
            width: 1
        })
    );
}

#[test]
fn precolored_subtuple_reads_reserve_only_live_units() {
    for profile in [TargetProfile::gfx942(), TargetProfile::wave32()] {
        let a = allocate(&program(
            profile,
            vec![pin(Scalar, 0, 4)],
            vec![
                selected("temporary", vec![v(0, scalar(), Def)]),
                selected(
                    "consume",
                    vec![use_pin(&pin(Scalar, 0, 1)), v(0, scalar(), Use)],
                ),
            ],
        ))
        .unwrap();
        assert_eq!(
            first(&a.physical).instructions[0].operands[0].reg,
            r(Scalar, 1, 1)
        );
        assert_eq!(a.usage[0].sgprs, 4);
    }
}

#[test]
fn partial_precolored_update_preserves_other_units_and_wide_ties() {
    let abi = pin(Scalar, 0, 4);
    let mut update = use_pin(&pin(Scalar, 0, 1));
    update.access = UseDef;
    let mut def = v(0, abi.ty, Def);
    def.tied = Some(1);
    let a = allocate(&program(
        TargetProfile::wave32(),
        vec![abi.clone()],
        vec![
            selected("update", vec![update]),
            selected("temporary", vec![v(1, scalar(), Def)]),
            selected("tied", vec![def, use_pin(&abi)]),
            selected("consume", vec![v(0, abi.ty, Use)]),
        ],
    ))
    .unwrap();
    let b = first(&a.physical);
    assert_eq!(b.instructions[1].operands[0].reg, r(Scalar, 4, 1));
    assert_eq!(b.instructions[2].operands[0].reg, abi.reg);
    assert_eq!(a.usage[0].sgprs, 5);
}
