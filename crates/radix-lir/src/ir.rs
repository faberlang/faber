//! SSA instructions, basic blocks, and terminators for `radix-lir`.
//!
//! LIR uses CFG + SSA with block arguments (Cranelift/MLIR style). Every SSA value
//! ([`ValId`]) is defined at most once within a function—either as a block parameter or
//! as a result of an [`Inst`]. Instructions may produce 0, 1, or 2 results so checked
//! arithmetic (`(val, ovf)`) and multi-return `⇥` calls stay first-class.

use crate::types::{MemFlags, RoundingMode, Sig, TrapKind, Ty};
use serde::{Deserialize, Serialize};

/// Function-local SSA value identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ValId(pub u32);

/// Function-local basic block identifier (`BlockId(0)` is always the entry block).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BlockId(pub u32);

/// Function-local stack slot identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SlotId(pub u32);

/// Program-local internal function identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct FuncId(pub u32);

/// Program-local external `faber-rt-v1` import identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ImportId(pub u32);

/// Program-local read-only data object identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DataId(pub u32);

/// Advisory code-layout hint for a basic block (e.g., cold exact-arithmetic replay blocks).
///
/// Consumer implementation choice: backends may ignore [`Self::Cold`] or reorder blocks
/// freely without altering observable semantics.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub enum BlockHint {
    #[default]
    Normal,
    Cold,
}

impl BlockHint {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Cold => "cold",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "normal" => Some(Self::Normal),
            "cold" => Some(Self::Cold),
            _ => None,
        }
    }
}

/// Typed constant literal.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Constant {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    I128(i128),
    F32(f32),
    F64(f64),
    /// Null pointer literal.
    NullPtr,
}

impl Constant {
    /// Machine type of this constant.
    pub const fn ty(self) -> Ty {
        match self {
            Self::I8(_) => Ty::I8,
            Self::I16(_) => Ty::I16,
            Self::I32(_) => Ty::I32,
            Self::I64(_) => Ty::I64,
            Self::I128(_) => Ty::I128,
            Self::F32(_) => Ty::F32,
            Self::F64(_) => Ty::F64,
            Self::NullPtr => Ty::Ptr,
        }
    }
}

/// Wrapping or exact-machine binary integer operations.
///
/// Signed division and remainder follow Faber's mathematical flooring law
/// (`SDivFloor`, `SRemFloor`), while `UDiv`/`URem` are unsigned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum IntBinOp {
    Add,
    Sub,
    Mul,
    SDivFloor,
    SRemFloor,
    UDiv,
    URem,
}

impl IntBinOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::SDivFloor => "sdiv.floor",
            Self::SRemFloor => "srem.floor",
            Self::UDiv => "udiv",
            Self::URem => "urem",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "add" => Some(Self::Add),
            "sub" => Some(Self::Sub),
            "mul" => Some(Self::Mul),
            "sdiv.floor" => Some(Self::SDivFloor),
            "srem.floor" => Some(Self::SRemFloor),
            "udiv" => Some(Self::UDiv),
            "urem" => Some(Self::URem),
            _ => None,
        }
    }
}

/// Overflow-checked binary integer operations returning `(wrapped_result: T, overflowed: I8)`.
///
/// Primary building block for `fast_store` hot/cold exact-arithmetic lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum IntOvfOp {
    SAddOvf,
    SSubOvf,
    SMulOvf,
    UAddOvf,
    USubOvf,
    UMulOvf,
}

impl IntOvfOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::SAddOvf => "sadd.ovf",
            Self::SSubOvf => "ssub.ovf",
            Self::SMulOvf => "smul.ovf",
            Self::UAddOvf => "uadd.ovf",
            Self::USubOvf => "usub.ovf",
            Self::UMulOvf => "umul.ovf",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "sadd.ovf" => Some(Self::SAddOvf),
            "ssub.ovf" => Some(Self::SSubOvf),
            "smul.ovf" => Some(Self::SMulOvf),
            "uadd.ovf" => Some(Self::UAddOvf),
            "usub.ovf" => Some(Self::USubOvf),
            "umul.ovf" => Some(Self::UMulOvf),
            _ => None,
        }
    }
}

/// Saturating binary integer operations (map to native saturating ops on `AArch64` or cmov on x86-64).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum IntSatOp {
    SAddSat,
    SSubSat,
    UAddSat,
    USubSat,
}

impl IntSatOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::SAddSat => "sadd.sat",
            Self::SSubSat => "ssub.sat",
            Self::UAddSat => "uadd.sat",
            Self::USubSat => "usub.sat",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "sadd.sat" => Some(Self::SAddSat),
            "ssub.sat" => Some(Self::SSubSat),
            "uadd.sat" => Some(Self::UAddSat),
            "usub.sat" => Some(Self::USubSat),
            _ => None,
        }
    }
}

/// IEEE binary floating-point operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FloatBinOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl FloatBinOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "fadd",
            Self::Sub => "fsub",
            Self::Mul => "fmul",
            Self::Div => "fdiv",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "fadd" => Some(Self::Add),
            "fsub" => Some(Self::Sub),
            "fmul" => Some(Self::Mul),
            "fdiv" => Some(Self::Div),
            _ => None,
        }
    }
}

/// Raw-bit operations on integer carriers (`b8`..`b64` and integer shifts).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BitOp {
    And,
    Or,
    Xor,
    Shl,
    LShr,
    AShr,
}

impl BitOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Shl => "shl",
            Self::LShr => "lshr",
            Self::AShr => "ashr",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "and" => Some(Self::And),
            "or" => Some(Self::Or),
            "xor" => Some(Self::Xor),
            "shl" => Some(Self::Shl),
            "lshr" => Some(Self::LShr),
            "ashr" => Some(Self::AShr),
            _ => None,
        }
    }
}

/// Comparison predicate returning an `I8` boolean (`0` or `1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CmpOp {
    Eq,
    Ne,
    SLt,
    SLe,
    SGt,
    SGe,
    ULt,
    ULe,
    UGt,
    UGe,
    FEq,
    FNe,
    FLt,
    FLe,
    FGt,
    FGe,
}

impl CmpOp {
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            Self::FEq | Self::FNe | Self::FLt | Self::FLe | Self::FGt | Self::FGe
        )
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::SLt => "slt",
            Self::SLe => "sle",
            Self::SGt => "sgt",
            Self::SGe => "sge",
            Self::ULt => "ult",
            Self::ULe => "ule",
            Self::UGt => "ugt",
            Self::UGe => "uge",
            Self::FEq => "feq",
            Self::FNe => "fne",
            Self::FLt => "flt",
            Self::FLe => "fle",
            Self::FGt => "fgt",
            Self::FGe => "fge",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "eq" => Some(Self::Eq),
            "ne" => Some(Self::Ne),
            "slt" => Some(Self::SLt),
            "sle" => Some(Self::SLe),
            "sgt" => Some(Self::SGt),
            "sge" => Some(Self::SGe),
            "ult" => Some(Self::ULt),
            "ule" => Some(Self::ULe),
            "ugt" => Some(Self::UGt),
            "uge" => Some(Self::UGe),
            "feq" => Some(Self::FEq),
            "fne" => Some(Self::FNe),
            "flt" => Some(Self::FLt),
            "fle" => Some(Self::FLe),
            "fgt" => Some(Self::FGt),
            "fge" => Some(Self::FGe),
            _ => None,
        }
    }
}

/// Explicit value conversion operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ConvertOp {
    SExt,
    ZExt,
    Trunc,
    SIntToFloat,
    UIntToFloat,
    FloatToSInt(RoundingMode),
    FloatToUInt(RoundingMode),
    FloatPromote,
    FloatDemote,
    Bitcast,
}

/// Memory ordering for atomic operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Ordering {
    Relaxed,
    Acquire,
    Release,
    AcqRel,
    SeqCst,
}

impl Ordering {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Relaxed => "relaxed",
            Self::Acquire => "acquire",
            Self::Release => "release",
            Self::AcqRel => "acq-rel",
            Self::SeqCst => "seq-cst",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "relaxed" => Some(Self::Relaxed),
            "acquire" => Some(Self::Acquire),
            "release" => Some(Self::Release),
            "acq-rel" => Some(Self::AcqRel),
            "seq-cst" => Some(Self::SeqCst),
            _ => None,
        }
    }
}

/// Atomic read-modify-write operations, gated by [`crate::capability::Feature::Atomics`].
///
/// Validator-enforced operand and result shapes (see [`Op::Atomic`]):
/// - [`Self::Load`]: no `val`/`expected`; one integer result.
/// - [`Self::Store`]: `val` required (integer); no `expected`; zero results.
/// - [`Self::Add`] / [`Self::Exchange`]: `val` required; no `expected`; one result matching `val`.
/// - [`Self::CompareExchange`]: `val` and `expected` required (same integer type); one result
///   matching that type (previous memory value).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AtomicOp {
    Load,
    Store,
    Add,
    Exchange,
    CompareExchange,
}

/// One SSA instruction in a basic block.
///
/// `results` has 0, 1, or 2 `(ValId, Ty)` definitions depending on `op`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inst {
    pub results: Vec<(ValId, Ty)>,
    pub op: Op,
}

/// Named LIR operation. No target-specific escape hatch exists. Consumers refuse
/// a named operation absent from their own target via [`crate::capability::report`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Op {
    Const(Constant),
    IntBin {
        op: IntBinOp,
        lhs: ValId,
        rhs: ValId,
    },
    /// Returns `(wrapped_val: T, overflowed: I8)`.
    IntBinOvf {
        op: IntOvfOp,
        lhs: ValId,
        rhs: ValId,
    },
    IntBinSat {
        op: IntSatOp,
        lhs: ValId,
        rhs: ValId,
    },
    FloatBin {
        op: FloatBinOp,
        lhs: ValId,
        rhs: ValId,
    },
    /// Explicit fused multiply-add `a * b + c`, gated by [`crate::capability::Feature::Fma`].
    Fma {
        a: ValId,
        b: ValId,
        c: ValId,
    },
    Bit {
        op: BitOp,
        lhs: ValId,
        rhs: ValId,
    },
    BitNot(ValId),
    Cmp {
        op: CmpOp,
        lhs: ValId,
        rhs: ValId,
    },
    Select {
        cond: ValId,
        when_true: ValId,
        when_false: ValId,
    },
    Convert {
        op: ConvertOp,
        src: ValId,
        dst: Ty,
    },
    /// Address of a function-local stack slot (`-> Ptr`).
    StackAddr(SlotId),
    /// Address of a program-level static data object (`-> Ptr`).
    DataAddr(DataId),
    /// Address of an internal LIR function (`-> Ptr`).
    FuncAddr(FuncId),
    /// Byte pointer arithmetic `base + byte_offset` (`-> Ptr`).
    PtrAdd {
        base: ValId,
        offset: ValId,
    },
    Load {
        addr: ValId,
        offset: i32,
        ty: Ty,
        flags: MemFlags,
    },
    Store {
        addr: ValId,
        offset: i32,
        val: ValId,
        flags: MemFlags,
    },
    /// Standalone memory ordering fence (maps to `dmb`/`mfence`/compiler barrier).
    Fence(Ordering),
    MemCopy {
        dst: ValId,
        src: ValId,
        len: ValId,
    },
    MemZero {
        dst: ValId,
        len: ValId,
    },
    /// Direct call to an internal LIR function (0..=2 results).
    Call {
        func: FuncId,
        args: Vec<ValId>,
    },
    /// Direct call to an external `faber-rt-v1` import (0..=1 results).
    CallImport {
        import: ImportId,
        args: Vec<ValId>,
    },
    /// Indirect call through a function pointer with an explicit call-site signature
    /// (`-> 0..=2 results`; required by WebAssembly `call_indirect` and by validation).
    CallIndirect {
        callee: ValId,
        sig: Sig,
        args: Vec<ValId>,
    },
    /// Atomic memory operation.
    ///
    /// `addr` is always a [`Ty::Ptr`]. Operand optionality and result arity/types follow
    /// [`AtomicOp`]: backends may index `results[0]` only after validation, and must not
    /// assume a second result (cmpxchg returns the previous value alone).
    Atomic {
        op: AtomicOp,
        addr: ValId,
        val: Option<ValId>,
        expected: Option<ValId>,
        ordering: Ordering,
    },
}

/// One branch case of [`Term::Switch`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwitchCase {
    pub value: i64,
    pub target: BlockId,
    pub args: Vec<ValId>,
}

/// Control-flow terminator of a [`Block`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Term {
    Jump {
        target: BlockId,
        args: Vec<ValId>,
    },
    Branch {
        cond: ValId,
        then_bb: BlockId,
        then_args: Vec<ValId>,
        else_bb: BlockId,
        else_args: Vec<ValId>,
    },
    Switch {
        val: ValId,
        cases: Vec<SwitchCase>,
        default_bb: BlockId,
        default_args: Vec<ValId>,
    },
    Return {
        vals: Vec<ValId>,
    },
    /// Terminating Faber trap (maps to `faber_rt_v1_trap` or a hardware trap table).
    Trap {
        kind: TrapKind,
        site: u32,
    },
    Unreachable,
}

/// One basic block in a [`crate::program::Function`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Block {
    pub id: BlockId,
    pub hint: BlockHint,
    pub params: Vec<(ValId, Ty)>,
    pub insts: Vec<Inst>,
    pub term: Term,
}
