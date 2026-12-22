use crate::ir::{Inst, Op};
use crate::ir_test::{scalar, v};
use crate::legalize::legalize;
use crate::reg::{Access::*, Bank::*, *};
use crate::regalloc::allocate;
use crate::regalloc_test::{first, first_mut, param, preg, program, selected, tuple, verified};
use crate::target::TargetProfile;

pub(super) fn literal(bits: u32) -> Operand {
    Operand {
        reg: Register::Literal(bits),
        ty: scalar(),
        access: Use,
        fixed: None,
        tied: None,
        implicit: false,
    }
}

#[test]
fn moves_excess_sgpr_inline_and_literal_sources_before_valu() {
    for p in [TargetProfile::gfx942(), TargetProfile::wave32()] {
        let dst = v(3, tuple(Vector, 1), Def);
        let sources = [
            v(0, scalar(), Use),
            v(u32::MAX, scalar(), Use),
            literal(1),
            literal(0x1234_5678),
        ];
        let m = program(
            p,
            vec![param(0, scalar()), param(u32::MAX, scalar())],
            vec![selected(
                "v_multiple_sources",
                [vec![dst.clone()], sources.to_vec()].concat(),
            )],
        );
        let l = legalize(&m).unwrap();
        assert_eq!(legalize(&l).unwrap(), l);
        assert_eq!(first(&m).instructions.len(), 1);
        let insts = &first(&l).instructions;
        assert_eq!(insts.len(), 4);
        for (i, (copy, source)) in insts[..3].iter().zip(&sources[1..]).enumerate() {
            assert_eq!(copy.op, Op::VMov);
            assert_eq!(&copy.operands[1], source);
            let effect = &copy.operands[2];
            assert_eq!(effect.reg, Register::Physical(PReg::Special(Special::Exec)));
            assert_eq!(
                effect.ty,
                Type::LaneMask {
                    words: l.profile.wave.mask_words()
                }
            );
            assert_eq!(effect.access, Use);
            assert!(effect.implicit);
            let dst = &copy.operands[0];
            assert_eq!(dst.ty, tuple(Vector, 1));
            assert_eq!(dst.access, Def);
            let mut consumer = dst.clone();
            consumer.access = Use;
            assert_eq!(insts[3].operands[2 + i], consumer);
        }
        assert_eq!(insts[3].operands[..2], [dst, sources[0].clone()]);
        let a = allocate(&m).unwrap();
        assert_eq!(a.legalized, l);
        assert_eq!(a.usage[0].vgprs, 3);
        verified(&a);
    }
}

#[test]
fn arithmetic_with_vector_result_materializes_whole_scalar_tuple() {
    let v2 = tuple(Vector, 2);
    let s2 = tuple(Scalar, 2);
    let m = program(
        TargetProfile::wave32(),
        vec![param(0, s2), param(1, s2)],
        vec![Inst {
            op: Op::Arithmetic(crate::ir::Arithmetic::Add),
            operands: vec![v(2, v2, Def), v(0, s2, Use), v(1, s2, Use)],
        }],
    );
    let a = allocate(&m).unwrap();
    let insts = &first(&a.physical).instructions;
    assert_eq!(insts[0].op, Op::VMov);
    assert_eq!(insts[0].operands[0].ty, v2);
    assert_eq!(insts[0].operands[1].ty, s2);
    assert_eq!(insts[0].operands[0].reg, insts[1].operands[2].reg);
    assert_eq!(a.usage[0].vgprs, 2);
}

#[test]
fn keeps_tied_and_fixed_sources_before_movable_sources() {
    let mut def = v(1, scalar(), Def);
    def.tied = Some(2);
    let mut input = v(0, scalar(), Use);
    input.fixed = Some(preg(Scalar, 4, 1));
    let mut m = program(
        TargetProfile::gfx942(),
        vec![param(0, scalar())],
        vec![selected(
            "v_tied",
            vec![def.clone(), literal(7), input.clone()],
        )],
    );
    let a = allocate(&m).unwrap();
    let insts = &first(&a.legalized).instructions;
    assert_eq!(insts[0].op, Op::VMov);
    assert_eq!(insts[0].operands[1], literal(7));
    assert_eq!(insts[1].operands[0], def);
    assert_eq!(insts[1].operands[2], input);
    // Another mandatory scalar source cannot be copied away.
    first_mut(&mut m).params.push(param(2, scalar()));
    let mut constrained = v(2, scalar(), Use);
    constrained.fixed = Some(preg(Scalar, 5, 1));
    first_mut(&mut m).instructions[0].operands.push(constrained);
    assert_eq!(legalize(&m).unwrap_err().kind, "valu-ports");
}

#[test]
fn refuses_if_the_required_copy_cannot_be_encoded() {
    let mut m = program(
        TargetProfile::wave32(),
        vec![],
        vec![selected(
            "v_immediates",
            vec![v(0, tuple(Vector, 1), Def), literal(1), literal(2)],
        )],
    );
    m.profile.special.exec = false;
    assert_eq!(legalize(&m).unwrap_err().kind, "valu-ports");
    m.profile.special.exec = true;
    m.profile.valu_literal_ports = 0;
    assert_eq!(legalize(&m).unwrap_err().kind, "valu-ports");
}

#[test]
fn rejects_literal_definitions_ties_and_live_ins() {
    let mut m = program(
        TargetProfile::wave32(),
        vec![],
        vec![selected("v_literal", vec![v(0, scalar(), Def), literal(9)])],
    );
    let mut bad = m.clone();
    first_mut(&mut bad).instructions[0].operands[1].access = Def;
    assert_eq!(legalize(&bad).unwrap_err().kind, "literal-operand");
    let mut bad = m.clone();
    first_mut(&mut bad).instructions[0].operands[0].tied = Some(1);
    assert_eq!(legalize(&bad).unwrap_err().kind, "tied-operand");
    first_mut(&mut m).params.push(crate::ir::Param {
        reg: literal(9).reg,
        ty: scalar(),
    });
    assert_eq!(legalize(&m).unwrap_err().kind, "literal-parameter");
}
