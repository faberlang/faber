use faber_gen_norma::lir::types as d;
use radix_lir as s;

macro_rules! simple {
    ($fn:ident, $src:ident, $dst:ident, $($v:ident),+ $(,)?) => {
        pub(crate) fn $fn(v: s::$src) -> d::$dst {
            match v {
                $(s::$src::$v => d::$dst::$v),+
            }
        }
    };
}

simple!(lane, LaneTy, LaneTy, I8, I16, I32, I64, F32, F64);
simple!(
    round,
    RoundingMode,
    RoundingMode,
    HalfEven,
    Floor,
    Ceil,
    Trunc
);
simple!(
    trap,
    TrapKind,
    TrapKind,
    ProgramLogic,
    StoreOverflow,
    DivisionByZero,
    IndexOutOfBounds,
    ConversionFailed,
    UnhandledError
);

pub(crate) fn ty(v: s::Ty) -> d::Ty {
    match v {
        s::Ty::I8 => d::Ty::I8,
        s::Ty::I16 => d::Ty::I16,
        s::Ty::I32 => d::Ty::I32,
        s::Ty::I64 => d::Ty::I64,
        s::Ty::I128 => d::Ty::I128,
        s::Ty::F32 => d::Ty::F32,
        s::Ty::F64 => d::Ty::F64,
        s::Ty::Ptr => d::Ty::Ptr,
        s::Ty::V128(v) => d::Ty::V128 { lane: lane(v) },
    }
}

pub(crate) fn sig(v: &s::Sig) -> d::Sig {
    d::Sig {
        params: v.params.iter().copied().map(ty).collect(),
        rets: v.rets.iter().copied().map(ty).collect(),
        cc: match v.cc {
            s::CallConv::FaberFast => d::CallConv::FaberFast,
            s::CallConv::PlatformC => d::CallConv::PlatformC,
        },
    }
}

pub(crate) fn flags(v: s::MemFlags) -> d::MemFlags {
    d::MemFlags {
        align: match v.align {
            s::AlignFact::Unaligned => d::AlignFact::Unaligned,
            s::AlignFact::Natural => d::AlignFact::Natural,
            s::AlignFact::Bytes(n) => d::AlignFact::Bytes { n: n.into() },
        },
        volatile: v.volatile,
    }
}
