use super::*;
use crate::inst::WaitCnt;
use ScalarSource::{Inline, Literal, Sgpr as R};

#[test]
fn llvm_gfx942_reference_bytes() {
    let cases: &[(Inst, &[u8])] = &[
        (Inst::EndPgm, &[0, 0, 0x81, 0xbf]),
        (Inst::Nop(0), &[0, 0, 0x80, 0xbf]),
        (
            Inst::WaitCnt(WaitCnt {
                vmcnt: 0,
                lgkmcnt: 15,
                expcnt: 7,
            }),
            &[0x70, 0x0f, 0x8c, 0xbf],
        ),
        (
            Inst::WaitCnt(WaitCnt {
                vmcnt: 63,
                lgkmcnt: 0,
                expcnt: 7,
            }),
            &[0x7f, 0xc0, 0x8c, 0xbf],
        ),
        (
            Inst::WaitCnt(WaitCnt {
                vmcnt: 63,
                lgkmcnt: 15,
                expcnt: 7,
            }),
            &[0x7f, 0xcf, 0x8c, 0xbf],
        ),
        (
            Inst::MovB32 {
                dst: Sgpr(0),
                src: R(Sgpr(1)),
            },
            &[1, 0, 0x80, 0xbe],
        ),
        (
            Inst::MovB32 {
                dst: Sgpr(101),
                src: Literal(0x12345678),
            },
            &[0xff, 0, 0xe5, 0xbe, 0x78, 0x56, 0x34, 0x12],
        ),
        (
            Inst::AddU32 {
                dst: Sgpr(2),
                src0: R(Sgpr(3)),
                src1: R(Sgpr(4)),
            },
            &[3, 4, 2, 0x80],
        ),
        (
            Inst::AddcU32 {
                dst: Sgpr(2),
                src0: R(Sgpr(3)),
                src1: R(Sgpr(4)),
            },
            &[3, 4, 2, 0x82],
        ),
        (
            Inst::LshlB32 {
                dst: Sgpr(2),
                src0: R(Sgpr(3)),
                src1: R(Sgpr(4)),
            },
            &[3, 4, 2, 0x8e],
        ),
    ];
    for (inst, expected) in cases {
        assert_eq!(encode(*inst).unwrap(), *expected);
    }
}

#[test]
fn rejects_invalid_operands() {
    assert_eq!(
        encode(Inst::MovB32 {
            dst: Sgpr(102),
            src: Inline(0)
        }),
        Err(EncodeError::RegisterOutOfRange(102))
    );
    assert_eq!(
        encode(Inst::MovB32 {
            dst: Sgpr(0),
            src: Inline(-17)
        }),
        Err(EncodeError::InlineOutOfRange(-17))
    );
    assert_eq!(
        encode(Inst::MovB32 {
            dst: Sgpr(0),
            src: Inline(65)
        }),
        Err(EncodeError::InlineOutOfRange(65))
    );
    assert_eq!(
        encode(Inst::AddU32 {
            dst: Sgpr(0),
            src0: Literal(1),
            src1: Literal(2)
        }),
        Err(EncodeError::MultipleLiterals)
    );
    assert_eq!(
        encode(Inst::WaitCnt(WaitCnt {
            vmcnt: 64,
            lgkmcnt: 0,
            expcnt: 0
        })),
        Err(EncodeError::WaitCountOutOfRange)
    );
    assert_eq!(
        encode(Inst::WaitCnt(WaitCnt {
            vmcnt: 0,
            lgkmcnt: 16,
            expcnt: 0
        })),
        Err(EncodeError::WaitCountOutOfRange)
    );
    assert_eq!(
        encode(Inst::WaitCnt(WaitCnt {
            vmcnt: 0,
            lgkmcnt: 0,
            expcnt: 8
        })),
        Err(EncodeError::WaitCountOutOfRange)
    );
}

#[test]
fn memory_reference_and_bounds() {
    use crate::inst::{
        GlobalAddress as A, ScalarLoadDst as D, SgprPair as P, SgprQuad as Q, Vgpr as V,
        VgprPair as VP,
    };
    let cases: &[(Inst, &[u8])] = &[
        (
            Inst::ScalarLoad {
                dst: D::Dword(Sgpr(0)),
                base: P(2),
                offset: 0,
            },
            &[1, 0, 2, 0xc0, 0, 0, 0, 0],
        ),
        (
            Inst::ScalarLoad {
                dst: D::Dwordx2(P(0)),
                base: P(2),
                offset: 4,
            },
            &[1, 0, 6, 0xc0, 4, 0, 0, 0],
        ),
        (
            Inst::ScalarLoad {
                dst: D::Dwordx4(Q(0)),
                base: P(2),
                offset: 8,
            },
            &[1, 0, 10, 0xc0, 8, 0, 0, 0],
        ),
        (
            Inst::ScalarLoad {
                dst: D::Dword(Sgpr(5)),
                base: P(8),
                offset: -1,
            },
            &[0x44, 1, 2, 0xc0, 0xff, 0xff, 0x1f, 0],
        ),
        (
            Inst::GlobalLoad {
                dst: V(9),
                address: A::ScalarBase {
                    base: P(8),
                    offset: V(5),
                },
                offset: -4096,
            },
            &[0, 0x90, 0x50, 0xdc, 5, 0, 8, 9],
        ),
        (
            Inst::GlobalLoad {
                dst: V(0),
                address: A::Vector(VP(2)),
                offset: 0,
            },
            &[0, 0x80, 0x50, 0xdc, 2, 0, 0x7f, 0],
        ),
        (
            Inst::GlobalStore {
                src: V(0),
                address: A::ScalarBase {
                    base: P(2),
                    offset: V(1),
                },
                offset: 0,
            },
            &[0, 0x80, 0x70, 0xdc, 1, 0, 2, 0],
        ),
        (
            Inst::GlobalStore {
                src: V(7),
                address: A::Vector(VP(2)),
                offset: 4095,
            },
            &[0xff, 0x8f, 0x70, 0xdc, 2, 7, 0x7f, 0],
        ),
    ];
    for (inst, expected) in cases {
        assert_eq!(encode(*inst).unwrap(), *expected);
    }
    assert!(matches!(
        encode(Inst::ScalarLoad {
            dst: D::Dwordx4(Q(2)),
            base: P(0),
            offset: 0
        }),
        Err(EncodeError::MisalignedRegister(2))
    ));
    assert!(matches!(
        encode(Inst::ScalarLoad {
            dst: D::Dwordx2(P(100)),
            base: P(1),
            offset: 0
        }),
        Err(EncodeError::MisalignedRegister(1))
    ));
    assert!(matches!(
        encode(Inst::ScalarLoad {
            dst: D::Dword(Sgpr(0)),
            base: P(0),
            offset: 1048576
        }),
        Err(EncodeError::OffsetOutOfRange(_))
    ));
    assert!(matches!(
        encode(Inst::GlobalLoad {
            dst: V(0),
            address: A::Vector(VP(255)),
            offset: 0
        }),
        Err(EncodeError::MisalignedRegister(255))
    ));
    assert!(matches!(
        encode(Inst::GlobalLoad {
            dst: V(0),
            address: A::Vector(VP(0)),
            offset: -4097
        }),
        Err(EncodeError::OffsetOutOfRange(_))
    ));
}

#[test]
fn vector_reference_and_rejections() {
    use crate::inst::{
        Carry, SgprPair, VectorOp as Op, VectorOp64 as Op64, VectorSource as S, Vgpr as V,
    };
    let cases: &[(Inst, &[u8])] = &[
        (
            Inst::VectorMov {
                dst: V(2),
                src: S::Vgpr(V(3)),
            },
            &[3, 3, 4, 0x7e],
        ),
        (
            Inst::VectorAlu32 {
                op: Op::LshlRevB32,
                dst: V(2),
                src0: S::Vgpr(V(3)),
                src1: V(4),
            },
            &[3, 9, 4, 0x24],
        ),
        (
            Inst::VectorAlu32 {
                op: Op::AddCoU32,
                dst: V(2),
                src0: S::Vgpr(V(3)),
                src1: V(4),
            },
            &[3, 9, 4, 0x32],
        ),
        (
            Inst::VectorAlu32 {
                op: Op::AddcCoU32,
                dst: V(2),
                src0: S::Vgpr(V(3)),
                src1: V(4),
            },
            &[3, 9, 4, 0x38],
        ),
        (
            Inst::VectorAlu32 {
                op: Op::AddF32,
                dst: V(2),
                src0: S::Vgpr(V(3)),
                src1: V(4),
            },
            &[3, 9, 4, 2],
        ),
        (
            Inst::VectorAlu64 {
                op: Op64::AddF32,
                dst: V(2),
                src0: S::Vgpr(V(3)),
                src1: V(4),
            },
            &[2, 0, 1, 0xd1, 3, 9, 2, 0],
        ),
        (
            Inst::VectorAlu64 {
                op: Op64::AddCoU32 {
                    carry_out: Carry::Pair(SgprPair(4)),
                },
                dst: V(2),
                src0: S::Vgpr(V(3)),
                src1: V(4),
            },
            &[2, 4, 0x19, 0xd1, 3, 9, 2, 0],
        ),
        (
            Inst::VectorAlu64 {
                op: Op64::AddcCoU32 {
                    carry_out: Carry::Pair(SgprPair(4)),
                    carry_in: Carry::Pair(SgprPair(6)),
                },
                dst: V(2),
                src0: S::Vgpr(V(3)),
                src1: V(4),
            },
            &[2, 4, 0x1c, 0xd1, 3, 9, 0x1a, 0],
        ),
    ];
    for (inst, expected) in cases {
        assert_eq!(encode(*inst).unwrap(), *expected);
    }
    assert_eq!(
        encode(Inst::VectorAlu64 {
            op: Op64::AddF32,
            dst: V(0),
            src0: S::Scalar(Literal(2)),
            src1: V(0)
        }),
        Err(EncodeError::LiteralNotAllowed)
    );
    assert_eq!(
        encode(Inst::VectorAlu32 {
            op: Op::AddcCoU32,
            dst: V(0),
            src0: S::Scalar(R(Sgpr(0))),
            src1: V(0)
        }),
        Err(EncodeError::ConstantBusConflict)
    );
    assert_eq!(
        encode(Inst::VectorAlu64 {
            op: Op64::AddCoU32 {
                carry_out: Carry::Pair(SgprPair(3))
            },
            dst: V(0),
            src0: S::Vgpr(V(0)),
            src1: V(0)
        }),
        Err(EncodeError::MisalignedRegister(3))
    );
}

#[test]
fn vector_literal_and_inline_reference() {
    use crate::inst::{
        Carry, SgprPair, VectorOp as Op, VectorOp64 as Op64, VectorSource as S, Vgpr as V,
    };
    assert_eq!(
        encode(Inst::VectorMov {
            dst: V(2),
            src: S::Scalar(Literal(0x12345678))
        })
        .unwrap(),
        [0xff, 2, 4, 0x7e, 0x78, 0x56, 0x34, 0x12]
    );
    assert_eq!(
        encode(Inst::VectorAlu32 {
            op: Op::AddF32,
            dst: V(2),
            src0: S::Scalar(Literal(0x12345678)),
            src1: V(4)
        })
        .unwrap(),
        [0xff, 8, 4, 2, 0x78, 0x56, 0x34, 0x12]
    );
    assert_eq!(
        encode(Inst::VectorAlu32 {
            op: Op::AddcCoU32,
            dst: V(2),
            src0: S::Scalar(Inline(1)),
            src1: V(4)
        })
        .unwrap(),
        [0x81, 8, 4, 0x38]
    );
    assert_eq!(
        encode(Inst::VectorAlu64 {
            op: Op64::AddcCoU32 {
                carry_out: Carry::Pair(SgprPair(4)),
                carry_in: Carry::Pair(SgprPair(6))
            },
            dst: V(2),
            src0: S::Scalar(Inline(1)),
            src1: V(4)
        })
        .unwrap(),
        [2, 4, 0x1c, 0xd1, 0x81, 8, 0x1a, 0]
    );
}

#[test]
fn inline_float_constants() {
    for (bits, code) in [
        (0x3f000000, 240),
        (0xbf000000, 241),
        (0x3f800000, 242),
        (0xbf800000, 243),
        (0x40000000, 244),
        (0xc0000000, 245),
        (0x40800000, 246),
        (0xc0800000, 247),
        (0x3e22f983, 248),
    ] {
        assert_eq!(
            encode(Inst::MovB32 {
                dst: Sgpr(0),
                src: ScalarSource::InlineFloat(bits)
            })
            .unwrap(),
            [code, 0, 0x80, 0xbe]
        );
    }
    assert_eq!(
        encode(Inst::MovB32 {
            dst: Sgpr(0),
            src: ScalarSource::InlineFloat(0)
        }),
        Err(EncodeError::UnsupportedInlineFloat(0))
    );
}

#[test]
fn scalar_memory_offset_edges() {
    use crate::inst::{ScalarLoadDst, SgprPair};
    for (offset, expected) in [
        (-1048576, [0, 0, 0x10, 0]),
        (1048575, [0xff, 0xff, 0x0f, 0]),
    ] {
        let bytes = encode(Inst::ScalarLoad {
            dst: ScalarLoadDst::Dword(Sgpr(0)),
            base: SgprPair(2),
            offset,
        })
        .unwrap();
        assert_eq!(
            &bytes,
            &[
                1,
                0,
                2,
                0xc0,
                expected[0],
                expected[1],
                expected[2],
                expected[3]
            ]
        );
    }
    assert_eq!(
        encode(Inst::ScalarLoad {
            dst: ScalarLoadDst::Dword(Sgpr(0)),
            base: SgprPair(2),
            offset: -1048577
        }),
        Err(EncodeError::OffsetOutOfRange(-1048577))
    );
}

#[test]
fn control_and_mask_encodings() {
    use super::{BlockItem, BranchKind, encode_blocks};
    use crate::inst::{ScalarPairDst, VCmpOp, Vgpr, WaitCnt};

    assert_eq!(
        encode(Inst::MovB64 {
            dst: ScalarPairDst::Exec,
            src: ScalarSource::Sgpr(Sgpr(4)),
        })
        .unwrap(),
        (0xbe80_0100_u32 | (0x7e << 16) | 4).to_le_bytes()
    );
    assert_eq!(
        encode(Inst::AndSaveExecB64 {
            dst: ScalarPairDst::Pair(SgprPair(6)),
            src: ScalarSource::Vcc,
        })
        .unwrap(),
        (0xbe80_2400_u32 | (6 << 16) | 0x6a).to_le_bytes()
    );
    assert_eq!(
        encode(Inst::Andn2B64 {
            dst: ScalarPairDst::Exec,
            src0: ScalarSource::Sgpr(Sgpr(6)),
            src1: ScalarSource::Exec,
        })
        .unwrap(),
        (0x8a80_0000_u32 | (0x7e << 16) | (0x7e << 8) | 6).to_le_bytes()
    );
    assert_eq!(
        encode(Inst::OrB64 {
            dst: ScalarPairDst::Pair(SgprPair(8)),
            src0: ScalarSource::Sgpr(Sgpr(8)),
            src1: ScalarSource::Exec,
        })
        .unwrap(),
        (0x8780_0000_u32 | (8 << 16) | (0x7e << 8) | 8).to_le_bytes()
    );
    assert_eq!(
        encode(Inst::VCmp32 {
            op: VCmpOp::LtU32,
            src0: VectorSource::Vgpr(Vgpr(1)),
            src1: Vgpr(2),
        })
        .unwrap(),
        (0x7d92_0000_u32 | (2 << 9) | 257).to_le_bytes()
    );
    assert_eq!(
        encode(Inst::Branch { simm16: 3 }).unwrap(),
        0xbf82_0003_u32.to_le_bytes()
    );
    assert_eq!(
        encode(Inst::CBranchScc0 { simm16: -2 }).unwrap(),
        0xbf84_fffe_u32.to_le_bytes()
    );
    assert_eq!(
        encode(Inst::CBranchScc1 { simm16: 1 }).unwrap(),
        0xbf85_0001_u32.to_le_bytes()
    );
    assert_eq!(
        encode(Inst::CBranchExecz { simm16: 4 }).unwrap(),
        0xbf88_0004_u32.to_le_bytes()
    );

    // Forward and backward branch displacements after literal words, s_waitcnt, and s_nop.
    let blocks = vec![
        vec![BlockItem::Branch {
            kind: BranchKind::Execz,
            target_block: 2,
        }],
        vec![
            BlockItem::Inst(Inst::MovB32 {
                dst: Sgpr(0),
                src: ScalarSource::Literal(0x1234_5678),
            }), // 2 dwords
            BlockItem::Inst(Inst::WaitCnt(WaitCnt {
                vmcnt: 0,
                lgkmcnt: 0,
                expcnt: 0,
            })), // 1 dword
            BlockItem::Inst(Inst::Nop(0)), // 1 dword
            BlockItem::Branch {
                kind: BranchKind::Scc0,
                target_block: 0,
            }, // 1 dword -> backward to block 0
        ],
        vec![BlockItem::Inst(Inst::EndPgm)],
    ];
    let bytes = encode_blocks(&blocks).unwrap();
    // Block 0 branch at dword 0, pc_next = 1, target block 2 at dword 6 -> delta = +5.
    assert_eq!(&bytes[0..4], &0xbf88_0005_u32.to_le_bytes());
    // Block 1 branch at dword 5, pc_next = 6, target block 0 at dword 0 -> delta = -6.
    assert_eq!(&bytes[20..24], &0xbf84_fffa_u32.to_le_bytes());

    // Fail closed on i16 overflow.
    let mut big_block = Vec::with_capacity(32770);
    for _ in 0..32770 {
        big_block.push(BlockItem::Inst(Inst::Nop(0)));
    }
    let overflow_blocks = vec![
        vec![BlockItem::Branch {
            kind: BranchKind::Unconditional,
            target_block: 2,
        }],
        big_block,
        vec![BlockItem::Inst(Inst::EndPgm)],
    ];
    assert!(matches!(
        encode_blocks(&overflow_blocks),
        Err(EncodeError::BranchOutOfRange(_))
    ));
}

#[test]
fn v_cmp32_predicates_match_gfx942_vopc_map() {
    use crate::inst::{VCmpOp, VectorSource, Vgpr};

    // llvm-mc -triple=amdgcn -mcpu=gfx942 ENC_VOPC OP map (VI/CDNA3):
    // u32 0xc9..0xce, i32 0xc1..0xc6, f32 ordered 0x41..0x46; NeF32 is
    // unordered neq (0x4d), matching Faber float != (true on NaN).
    let cases: &[(VCmpOp, u32)] = &[
        (VCmpOp::LtU32, 0x7d92_0000),
        (VCmpOp::EqU32, 0x7d94_0000),
        (VCmpOp::LeU32, 0x7d96_0000),
        (VCmpOp::GtU32, 0x7d98_0000),
        (VCmpOp::NeU32, 0x7d9a_0000),
        (VCmpOp::GeU32, 0x7d9c_0000),
        (VCmpOp::LtI32, 0x7d82_0000),
        (VCmpOp::EqI32, 0x7d84_0000),
        (VCmpOp::LeI32, 0x7d86_0000),
        (VCmpOp::GtI32, 0x7d88_0000),
        (VCmpOp::NeI32, 0x7d8a_0000),
        (VCmpOp::GeI32, 0x7d8c_0000),
        (VCmpOp::LtF32, 0x7c82_0000),
        (VCmpOp::EqF32, 0x7c84_0000),
        (VCmpOp::LeF32, 0x7c86_0000),
        (VCmpOp::GtF32, 0x7c88_0000),
        (VCmpOp::NeF32, 0x7c9a_0000),
        (VCmpOp::GeF32, 0x7c8c_0000),
    ];
    for &(op, opcode) in cases {
        assert_eq!(
            encode(Inst::VCmp32 {
                op,
                src0: VectorSource::Vgpr(Vgpr(1)),
                src1: Vgpr(2),
            })
            .unwrap(),
            (opcode | (2 << 9) | 257).to_le_bytes(),
            "{op:?}"
        );
    }
}
