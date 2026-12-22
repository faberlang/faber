use crate::encode::encode;
use crate::hazards::insert_waits;
use crate::inst::{GlobalAddress, Inst, ScalarLoadDst, SgprPair, Vgpr, WaitCnt};

#[test]
fn drains_memory_before_reuse_and_end() {
    let address = GlobalAddress::ScalarBase {
        base: SgprPair(0),
        offset: Vgpr(0),
    };
    let scalar = Inst::ScalarLoad {
        dst: ScalarLoadDst::Dwordx2(SgprPair(2)),
        base: SgprPair(0),
        offset: 0,
    };
    let load = Inst::GlobalLoad {
        dst: Vgpr(1),
        address,
        offset: 0,
    };
    let store = Inst::GlobalStore {
        src: Vgpr(1),
        address,
        offset: 0,
    };
    let lgkm = Inst::WaitCnt(WaitCnt {
        vmcnt: 63,
        lgkmcnt: 0,
        expcnt: 7,
    });
    let vm = Inst::WaitCnt(WaitCnt {
        vmcnt: 0,
        lgkmcnt: 15,
        expcnt: 7,
    });
    let result = insert_waits(&[scalar, load, store, load, Inst::EndPgm]);
    assert_eq!(
        result,
        [scalar, lgkm, load, vm, store, vm, load, vm, Inst::EndPgm]
    );
    assert_eq!(encode(lgkm).unwrap(), [0x7f, 0xc0, 0x8c, 0xbf]);
    assert_eq!(encode(vm).unwrap(), [0x70, 0x0f, 0x8c, 0xbf]);
    for instruction in result {
        encode(instruction).unwrap();
    }
}

#[test]
fn rejects_unestablished_post_allocation_sequences() {
    use crate::hazards::prepare;
    use crate::inst::{ScalarSource, VectorOp, VectorSource};
    let carry = Inst::VectorAlu32 {
        op: VectorOp::AddCoU32,
        dst: Vgpr(1),
        src0: VectorSource::Scalar(ScalarSource::Inline(0)),
        src1: Vgpr(2),
    };
    assert!(prepare(&[carry, Inst::EndPgm]).is_err());
    assert!(prepare(&[Inst::EndPgm, Inst::EndPgm]).is_err());
    assert!(prepare(&[]).is_err());
    assert_eq!(prepare(&[Inst::EndPgm]).unwrap(), [Inst::EndPgm]);
    let quad = Inst::ScalarLoad {
        dst: ScalarLoadDst::Dwordx4(crate::inst::SgprQuad(4)),
        base: SgprPair(0),
        offset: 0,
    };
    let prepared = prepare(&[quad, Inst::EndPgm]).unwrap();
    assert!(matches!(
        prepared.as_slice(),
        [
            Inst::ScalarLoad { .. },
            Inst::WaitCnt(WaitCnt { lgkmcnt: 0, .. }),
            Inst::EndPgm
        ]
    ));
}

#[test]
fn valu_carry_to_vmem_scalar_base_waits_five_states() {
    use crate::hazards::prepare;
    use crate::inst::{Carry, VectorOp64, VectorSource};
    let producer = Inst::VectorAlu64 {
        op: VectorOp64::AddCoU32 {
            carry_out: Carry::Pair(SgprPair(4)),
        },
        dst: Vgpr(1),
        src0: VectorSource::Vgpr(Vgpr(2)),
        src1: Vgpr(3),
    };
    let load = Inst::GlobalLoad {
        dst: Vgpr(5),
        address: GlobalAddress::ScalarBase {
            base: SgprPair(4),
            offset: Vgpr(1),
        },
        offset: 0,
    };
    let result = prepare(&[producer, load, Inst::EndPgm]).unwrap();
    assert!(matches!(
        result.as_slice(),
        [_, Inst::Nop(4), _, Inst::WaitCnt(_), Inst::EndPgm]
    ));
    assert_eq!(encode(Inst::Nop(4)).unwrap(), [4, 0, 0x80, 0xbf]);
    for inst in result {
        encode(inst).unwrap();
    }
    assert!(prepare(&[producer, Inst::EndPgm]).is_err());
    let unrelated = Inst::GlobalLoad {
        dst: Vgpr(5),
        address: GlobalAddress::ScalarBase {
            base: SgprPair(6),
            offset: Vgpr(1),
        },
        offset: 0,
    };
    assert!(prepare(&[producer, unrelated, Inst::EndPgm]).is_err());
}

#[test]
fn valu_vcc_carry_chain_waits_two_states() {
    use crate::hazards::prepare;
    use crate::inst::{VectorOp, VectorSource};
    let producer = Inst::VectorAlu32 {
        op: VectorOp::AddCoU32,
        dst: Vgpr(1),
        src0: VectorSource::Vgpr(Vgpr(2)),
        src1: Vgpr(3),
    };
    let consumer = Inst::VectorAlu32 {
        op: VectorOp::AddcCoU32,
        dst: Vgpr(4),
        src0: VectorSource::Vgpr(Vgpr(5)),
        src1: Vgpr(6),
    };
    let result = prepare(&[producer, consumer, Inst::EndPgm]).unwrap();
    assert_eq!(result, [producer, Inst::Nop(1), consumer, Inst::EndPgm]);
    for inst in result {
        encode(inst).unwrap();
    }
    assert_eq!(
        prepare(&[producer, Inst::EndPgm]).unwrap(),
        [producer, Inst::Nop(1), Inst::EndPgm]
    );
    assert!(prepare(&[consumer, Inst::EndPgm]).is_err());
}

#[test]
fn vcc_carry_delays_apply_to_mixed_e32_e64_pairs() {
    use crate::hazards::prepare;
    use crate::inst::{Carry, VectorOp, VectorOp64, VectorSource};
    let producer = Inst::VectorAlu64 {
        op: VectorOp64::AddCoU32 {
            carry_out: Carry::Vcc,
        },
        dst: Vgpr(1),
        src0: VectorSource::Vgpr(Vgpr(2)),
        src1: Vgpr(3),
    };
    let consumer = Inst::VectorAlu32 {
        op: VectorOp::AddcCoU32,
        dst: Vgpr(4),
        src0: VectorSource::Vgpr(Vgpr(5)),
        src1: Vgpr(6),
    };
    assert_eq!(
        prepare(&[producer, consumer, Inst::EndPgm]).unwrap(),
        [producer, Inst::Nop(1), consumer, Inst::EndPgm]
    );
    let other_producer = Inst::VectorAlu32 {
        op: VectorOp::AddCoU32,
        dst: Vgpr(1),
        src0: VectorSource::Vgpr(Vgpr(2)),
        src1: Vgpr(3),
    };
    let other_consumer = Inst::VectorAlu64 {
        op: VectorOp64::AddcCoU32 {
            carry_out: Carry::Vcc,
            carry_in: Carry::Vcc,
        },
        dst: Vgpr(4),
        src0: VectorSource::Vgpr(Vgpr(5)),
        src1: Vgpr(6),
    };
    let result = prepare(&[other_producer, other_consumer, Inst::EndPgm]).unwrap();
    assert_eq!(
        result,
        [other_producer, Inst::Nop(1), other_consumer, Inst::EndPgm]
    );
    for inst in result {
        encode(inst).unwrap();
    }
    assert!(prepare(&[other_consumer, Inst::EndPgm]).is_err());
}

#[test]
fn vector_address_carry_chain_delays_each_vcc_read() {
    use crate::hazards::prepare;
    use crate::inst::{ScalarSource, VectorOp, VectorSource};
    // SALU SGPR words moved to VGPRs, then a 64-bit add whose carry crosses
    // an explicit low-word carry, and a VMEM reading the VGPR pair address.
    let word = |dst, src| Inst::MovB32 {
        dst: crate::inst::Sgpr(dst),
        src: ScalarSource::Sgpr(crate::inst::Sgpr(src)),
    };
    let moved = |dst, src| Inst::VectorMov {
        dst: Vgpr(dst),
        src: VectorSource::Scalar(ScalarSource::Sgpr(crate::inst::Sgpr(src))),
    };
    let producer = Inst::VectorAlu32 {
        op: VectorOp::AddCoU32,
        dst: Vgpr(2),
        src0: VectorSource::Vgpr(Vgpr(0)),
        src1: Vgpr(2),
    };
    let consumer = Inst::VectorAlu32 {
        op: VectorOp::AddcCoU32,
        dst: Vgpr(3),
        src0: VectorSource::Vgpr(Vgpr(1)),
        src1: Vgpr(4),
    };
    let shift = Inst::VectorAlu32 {
        op: VectorOp::LshrRevB32,
        dst: Vgpr(4),
        src0: VectorSource::Scalar(ScalarSource::Inline(9)),
        src1: Vgpr(0),
    };
    let load = Inst::GlobalLoad {
        dst: Vgpr(5),
        address: GlobalAddress::Vector(crate::inst::VgprPair(2)),
        offset: 0,
    };
    let store = Inst::GlobalStore {
        src: Vgpr(5),
        address: GlobalAddress::Vector(crate::inst::VgprPair(2)),
        offset: 0,
    };
    let sequence = [
        word(6, 0),
        moved(0, 6),
        moved(1, 7),
        producer,
        shift,
        consumer,
        load,
        store,
        Inst::EndPgm,
    ];
    // The shift between producer and consumer leaves the VCC read undelayed.
    assert_eq!(
        prepare(&sequence),
        Err("unestablished physical hazard sequence")
    );
    let valid = [
        word(6, 0),
        moved(0, 6),
        moved(1, 7),
        producer,
        consumer,
        shift,
        load,
        store,
        Inst::EndPgm,
    ];
    let result = prepare(&valid).unwrap();
    assert!(matches!(
        result.as_slice(),
        [
            Inst::MovB32 { .. },
            Inst::VectorMov {
                src: VectorSource::Scalar(ScalarSource::Sgpr(_)),
                ..
            },
            Inst::VectorMov { .. },
            Inst::VectorAlu32 {
                op: VectorOp::AddCoU32,
                ..
            },
            Inst::Nop(1),
            Inst::VectorAlu32 {
                op: VectorOp::AddcCoU32,
                ..
            },
            Inst::VectorAlu32 {
                op: VectorOp::LshrRevB32,
                ..
            },
            Inst::GlobalLoad {
                address: GlobalAddress::Vector(_),
                ..
            },
            Inst::WaitCnt(WaitCnt { vmcnt: 0, .. }),
            Inst::GlobalStore {
                address: GlobalAddress::Vector(_),
                ..
            },
            Inst::WaitCnt(WaitCnt { vmcnt: 0, .. }),
            Inst::EndPgm
        ]
    ));
    for inst in result {
        encode(inst).unwrap();
    }
    // Other scalar sources on the SGPR-to-VGPR move remain unestablished.
    let special = [
        Inst::VectorMov {
            dst: Vgpr(0),
            src: VectorSource::Scalar(ScalarSource::Exec),
        },
        Inst::EndPgm,
    ];
    assert!(prepare(&special).is_err());
}
