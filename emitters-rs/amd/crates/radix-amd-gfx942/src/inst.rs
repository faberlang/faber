//! Typed instructions and operands for gfx942.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sgpr(pub u8);

/// An inline signed integer is restricted to the hardware range -16..=64.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarSource {
    Sgpr(Sgpr),
    Inline(i32),
    /// IEEE-754 bit pattern of a supported inline floating-point constant.
    InlineFloat(u32),
    Literal(u32),
    Exec,
    Vcc,
    Scc,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitCnt {
    pub vmcnt: u8,
    pub lgkmcnt: u8,
    pub expcnt: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inst {
    ScalarLoad {
        dst: ScalarLoadDst,
        base: SgprPair,
        offset: i32,
    },
    GlobalLoad {
        dst: Vgpr,
        address: GlobalAddress,
        offset: i32,
    },
    GlobalStore {
        src: Vgpr,
        address: GlobalAddress,
        offset: i32,
    },
    VectorMov {
        dst: Vgpr,
        src: VectorSource,
    },
    VectorAlu32 {
        op: VectorOp,
        dst: Vgpr,
        src0: VectorSource,
        src1: Vgpr,
    },
    VectorAlu64 {
        op: VectorOp64,
        dst: Vgpr,
        src0: VectorSource,
        src1: Vgpr,
    },
    EndPgm,
    Nop(u16),
    WaitCnt(WaitCnt),
    MovB32 {
        dst: Sgpr,
        src: ScalarSource,
    },
    AddU32 {
        dst: Sgpr,
        src0: ScalarSource,
        src1: ScalarSource,
    },
    AddcU32 {
        dst: Sgpr,
        src0: ScalarSource,
        src1: ScalarSource,
    },
    LshlB32 {
        dst: Sgpr,
        src0: ScalarSource,
        src1: ScalarSource,
    },
    MovB64 {
        dst: ScalarPairDst,
        src: ScalarSource,
    },
    AndSaveExecB64 {
        dst: ScalarPairDst,
        src: ScalarSource,
    },
    Andn2B64 {
        dst: ScalarPairDst,
        src0: ScalarSource,
        src1: ScalarSource,
    },
    OrB64 {
        dst: ScalarPairDst,
        src0: ScalarSource,
        src1: ScalarSource,
    },
    VCmp32 {
        op: VCmpOp,
        src0: VectorSource,
        src1: Vgpr,
    },
    Branch {
        simm16: i16,
    },
    CBranchScc0 {
        simm16: i16,
    },
    CBranchScc1 {
        simm16: i16,
    },
    CBranchExecz {
        simm16: i16,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarPairDst {
    Pair(SgprPair),
    Exec,
    Vcc,
}

/// 32-bit `v_cmp_*` predicates. OP values follow the gfx9 / CDNA3 (VI) VOPC
/// map used by `llvm-mc -mcpu=gfx942`, not the SI/CI numbering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VCmpOp {
    EqU32,
    NeU32,
    LtU32,
    LeU32,
    GtU32,
    GeU32,
    EqI32,
    NeI32,
    LtI32,
    LeI32,
    GtI32,
    GeI32,
    EqF32,
    /// Unordered not-equal (`v_cmp_neq_f32`); Faber `!=` is true when either
    /// operand is NaN, matching `lower_compare`'s `v_cmp_ne_f32`.
    NeF32,
    LtF32,
    LeF32,
    GtF32,
    GeF32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SgprPair(pub u8);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SgprQuad(pub u8);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vgpr(pub u8);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VgprPair(pub u8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarLoadDst {
    Dword(Sgpr),
    Dwordx2(SgprPair),
    Dwordx4(SgprQuad),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalAddress {
    ScalarBase { base: SgprPair, offset: Vgpr },
    Vector(VgprPair),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorSource {
    Scalar(ScalarSource),
    Vgpr(Vgpr),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorOp {
    LshlRevB32,
    LshrRevB32,
    AddCoU32,
    AddcCoU32,
    AddF32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carry {
    Pair(SgprPair),
    Vcc,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorOp64 {
    AddF32,
    AddCoU32 { carry_out: Carry },
    AddcCoU32 { carry_out: Carry, carry_in: Carry },
}
