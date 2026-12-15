//! Statements, expressions and places: the body language of a kernel.
//!
//! Structured, not SSA. A kernel body is a [`Block`] of [`Stmt`]s. MSL, WGSL
//! and the oracle are structured, and recipe builders are imperative; the LLVM
//! printer keeps allocas promoted to registers, and Cranelift takes structured
//! code through its variable-based builder.
//!
//! * **Every [`Expr`] is pure and every effect is a [`Stmt`].** `Load` is an
//!   expression that reads memory; that does not make it an effect.
//! * **Locals** are numbered by [`VarId`]. `Let` binds an immutable value;
//!   `Var` declares a mutable local that `Assign` writes. Loop variables, fold
//!   results and atomic results are immutable bindings. Scopes are lexical: a
//!   binding is visible after its definition, to the end of its block.
//! * **No unroll node.** Builders unroll. A printer may add loop hints.
//! * **`Break`** leaves the innermost enclosing `Loop`. A counted `For` has no
//!   early exit.
//! * **`Return`** exits the thread. So does `Fault`, which also records a
//!   fault. A barrier reached by only part of a workgroup deadlocks, so the
//!   validator treats a reachable `Return` or `Fault` like a divergent branch
//!   (see [`crate::validate`](mod@crate::validate)).
//! * **Numbers.** Arithmetic is exact "in the ether"; width rules apply only at
//!   a `Store` or a `Convert`, which carry the destination's [`StorePolicy`].
//!   No arithmetic node clamps, wraps or traps.
//! * **`Convert`** states its policy and, for float destinations, its rounding:
//!   `bf16` to `f32` is exact; `f32` to `bf16` rounds as stated.
//! * **`Math`** takes its precision from the program's tier.
//! * **`Dot`** is the deliberate home of a native dot product (MSL `dot`); its
//!   accumulation order is target-defined. A printer without a native dot
//!   writes ascending `Fma`.
//! * **`PackedLoad`, `IntDot` and `FloatFromBits`** are the named operations
//!   of quantized data. A `Packed` buffer is read only through `PackedLoad`,
//!   which returns `1`, `2` or `4` consecutive bytes at a byte offset as one
//!   little-endian `u32` (unaligned offsets allowed); the format's layout is
//!   the builder's, never the IR's. `IntDot` is the exact dot product of four
//!   byte lanes of two `u32` words into an `i32` accumulator. `FloatFromBits`
//!   reads the low 16 bits of a `u32` as an IEEE binary16 or bfloat16 value
//!   and widens it to `f32` exactly.
//! * **`Load` and `Store` widths** are 1, 2 or 4 elements, and both state
//!   their [`AlignFact`]. A width-4 `Load`
//!   with [`AlignFact::Element`] is a packed vector load; a printer never
//!   assumes alignment the fact does not prove. A wide `Load` is bound with
//!   `Let` and its lanes are read with `Extract` of the variable (the lane
//!   lowering's vectorized unit-stride walks); every printer takes that form
//!   for `f32` and `i32` elements. A wide `Store` states the proven alignment
//!   of its effective destination address: a printer writes one vector store
//!   when the fact proves the vector's natural alignment, and one element
//!   store per lane otherwise.
//! * **Escape hatch.** There is no `Intrinsic` or `TargetOp` node. Target
//!   specifics live in a printer, as the lowering of a named operation, and a
//!   printer that cannot lower a name refuses the program by name.

use crate::fold::Fold;
use crate::fragment::{FragId, FragmentSpec};
use crate::param::AlignFact;
use crate::scan::Scan;
use crate::size::Size;
use crate::types::{AccessWidth, Record, ScalarType, Type};

/// A local variable id, unique within a kernel.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct VarId(pub u32);

/// A sequence of statements.
pub type Block = Vec<Stmt>;

/// A grid or workgroup axis.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }
}

/// The memory space a [`Place`] lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MemorySpace {
    /// A bound buffer parameter.
    Global,
    /// Workgroup (threadgroup, `LDS`) memory.
    Shared,
    /// Per-thread arrays.
    Private,
    /// Program-owned device scratch shared by stages.
    Scratch,
}

impl MemorySpace {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Shared => "shared",
            Self::Private => "private",
            Self::Scratch => "scratch",
        }
    }
}

/// An addressable element: a named array and an index expression. The memory
/// space is the variant.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Place {
    /// An element of a buffer parameter.
    Buffer { param: String, index: Box<Expr> },
    /// An element of a kernel's shared array.
    Shared { array: String, index: Box<Expr> },
    /// An element of a kernel's private array (dynamic indexing allowed).
    Private { array: String, index: Box<Expr> },
    /// An element of a program scratch buffer.
    Scratch { name: String, index: Box<Expr> },
}

impl Place {
    pub const fn space(&self) -> MemorySpace {
        match self {
            Self::Buffer { .. } => MemorySpace::Global,
            Self::Shared { .. } => MemorySpace::Shared,
            Self::Private { .. } => MemorySpace::Private,
            Self::Scratch { .. } => MemorySpace::Scratch,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Buffer { param: name, .. }
            | Self::Shared { array: name, .. }
            | Self::Private { array: name, .. }
            | Self::Scratch { name, .. } => name,
        }
    }

    pub fn index(&self) -> &Expr {
        match self {
            Self::Buffer { index, .. }
            | Self::Shared { index, .. }
            | Self::Private { index, .. }
            | Self::Scratch { index, .. } => index,
        }
    }
}

/// Store policy carried by [`StorePolicy::Ranged`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum RangeStorePolicy {
    /// Reduce modulo the declared range (or width).
    Wrapping,
    /// Clamp to the declared range.
    Saturating,
    /// A value outside the declared range is a fault.
    Trapping,
}

/// Base store policy without range bounds, returned by [`StorePolicy::kind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StorePolicyKind {
    Plain,
    Wrapping,
    Saturating,
    Trapping,
}

/// The numeric policy of a store or conversion into a destination type.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum StorePolicy {
    /// The value is already in range (or the destination is a float).
    Plain,
    /// Reduce modulo the destination width.
    Wrapping,
    /// Clamp to the destination's range.
    Saturating,
    /// A value outside the destination's range is a fault.
    Trapping,
    /// Apply a ranged integer policy with inclusive `[lo, hi]` bounds.
    Ranged {
        policy: RangeStorePolicy,
        #[serde(with = "crate::program_codec::int128")]
        lo: i128,
        #[serde(with = "crate::program_codec::int128")]
        hi: i128,
    },
}

impl StorePolicy {
    /// Unwrap [`Self::Ranged`] to the corresponding [`StorePolicyKind`].
    pub const fn kind(self) -> StorePolicyKind {
        match self {
            Self::Plain => StorePolicyKind::Plain,
            Self::Wrapping
            | Self::Ranged {
                policy: RangeStorePolicy::Wrapping,
                ..
            } => StorePolicyKind::Wrapping,
            Self::Saturating
            | Self::Ranged {
                policy: RangeStorePolicy::Saturating,
                ..
            } => StorePolicyKind::Saturating,
            Self::Trapping
            | Self::Ranged {
                policy: RangeStorePolicy::Trapping,
                ..
            } => StorePolicyKind::Trapping,
        }
    }

    /// Unwrap [`Self::Ranged`] to the corresponding un-ranged policy.
    pub const fn base(self) -> Self {
        match self.kind() {
            StorePolicyKind::Plain => Self::Plain,
            StorePolicyKind::Wrapping => Self::Wrapping,
            StorePolicyKind::Saturating => Self::Saturating,
            StorePolicyKind::Trapping => Self::Trapping,
        }
    }

    /// Inclusive `[lo, hi]` bounds when this policy is [`Self::Ranged`].
    pub const fn bounds(self) -> Option<(i128, i128)> {
        match self {
            Self::Ranged { lo, hi, .. } => Some((lo, hi)),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Wrapping => "wrapping",
            Self::Saturating => "saturating",
            Self::Trapping => "trapping",
            Self::Ranged {
                policy: RangeStorePolicy::Wrapping,
                ..
            } => "ranged-wrapping",
            Self::Ranged {
                policy: RangeStorePolicy::Saturating,
                ..
            } => "ranged-saturating",
            Self::Ranged {
                policy: RangeStorePolicy::Trapping,
                ..
            } => "ranged-trapping",
        }
    }
}

/// How a float narrowing conversion rounds.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Rounding {
    NearestEven,
    TowardZero,
}

impl Rounding {
    pub const fn name(self) -> &'static str {
        match self {
            Self::NearestEven => "nearest_even",
            Self::TowardZero => "toward_zero",
        }
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum UnaryOp {
    /// Arithmetic negation.
    Neg,
    /// Boolean not.
    Not,
    /// Bitwise complement (at the operand's width; raw-bits types).
    BitNot,
}

impl UnaryOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::Not => "not",
            Self::BitNot => "bitnot",
        }
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    /// Boolean and.
    And,
    /// Boolean or.
    Or,
    /// Integer addition, subtraction, multiplication and left shift that
    /// reduce their exact result to a two's-complement 64-bit word instead of
    /// leaving the exact range. They are the ring operations of a modular
    /// (`wrapping`) word: reducing at 64 bits and again at the store's width
    /// is the same as reducing once at the store, so they are only used for an
    /// operand whose every use is a store that reduces to at most 64 bits or
    /// another ring operation. A shift by 64 or more gives zero; a negative
    /// count is a fault.
    WrapAdd,
    WrapSub,
    WrapMul,
    WrapShl,
}

impl ArithOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Rem => "rem",
            Self::BitAnd => "bitand",
            Self::BitOr => "bitor",
            Self::BitXor => "bitxor",
            Self::Shl => "shl",
            Self::Shr => "shr",
            Self::And => "and",
            Self::Or => "or",
            Self::WrapAdd => "wrap_add",
            Self::WrapSub => "wrap_sub",
            Self::WrapMul => "wrap_mul",
            Self::WrapShl => "wrap_shl",
        }
    }
}

/// The operations a legal [`Expr::Word`] or [`Expr::Overflows`] may name:
/// the ring operations that reduce at the carrier's width.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum WordOp {
    Add,
    Sub,
    Mul,
    Shl,
}

impl WordOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Shl => "shl",
        }
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum CompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CompareOp {
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }

    /// Apply the comparison to two integers.
    pub fn holds(self, a: u64, b: u64) -> bool {
        match self {
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
        }
    }
}

/// A named math function. Its precision is the program tier's: published-bound
/// at the default tier, fast variants under `relaxed`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum MathFn {
    /// Identity marking the strict expansion of a pointwise float extremum.
    /// PTX and Metal may replace that expansion with native extrema only in
    /// unsafe bounded programs, relaxing NaN and signed-zero behavior.
    PointwiseExtremum,
    Abs,
    Floor,
    Ceil,
    Trunc,
    Sqrt,
    Rsqrt,
    Exp,
    Exp2,
    Log,
    Log2,
    Sin,
    Cos,
    Tanh,
    Erf,
    Pow,
    /// The C `fmod`: the remainder of a truncated division, with the sign of
    /// the dividend, exact for finite operands.
    Fmod,
    /// The quadrant-aware arctangent `atan2(y, x)`, arguments in the order
    /// `(y, x)`: the angle of the point `(x, y)` in `[-pi, pi]`, with the C99
    /// Annex F results for zeros, infinities and NaN.
    Atan2,
    /// The two-operand hypotenuse `hypot(y, x)` in the `(y, x)` argument
    /// order: `sqrt(y*y + x*x)` without intermediate overflow or underflow,
    /// with the libm/C99 Annex F results for infinities, zeros and NaN.
    Hypot,
    /// Single-rounded binary exponent scaling `ldexp(x, k) = x * 2^k` where
    /// `x` is a binary float and `k` is a fixed signed or unsigned integer.
    Ldexp,
    /// Shared circular reduction, returning a two-lane vector in sine, cosine order.
    SinCos,
}

impl MathFn {
    pub const fn name(self) -> &'static str {
        match self {
            Self::PointwiseExtremum => "pointwise_extremum",
            Self::Abs => "abs",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::Trunc => "trunc",
            Self::Sqrt => "sqrt",
            Self::Rsqrt => "rsqrt",
            Self::Exp => "exp",
            Self::Exp2 => "exp2",
            Self::Log => "log",
            Self::Log2 => "log2",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tanh => "tanh",
            Self::Erf => "erf",
            Self::Pow => "pow",
            Self::Fmod => "fmod",
            Self::Atan2 => "atan2",
            Self::Hypot => "hypot",
            Self::Ldexp => "ldexp",
            Self::SinCos => "sincos",
        }
    }

    /// The number of arguments.
    pub const fn arity(self) -> usize {
        match self {
            Self::Pow | Self::Fmod | Self::Atan2 | Self::Hypot | Self::Ldexp => 2,
            _ => 1,
        }
    }
}

/// A literal constant.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Constant {
    Bool(bool),
    Int {
        ty: ScalarType,
        #[serde(with = "crate::program_codec::int128")]
        value: i128,
    },
    Float {
        ty: ScalarType,
        #[serde(with = "crate::program_codec::float64")]
        value: f64,
    },
}

/// The accumulation order of a [`Expr::Dot`]. Only the target-defined order
/// exists, with a stated tolerance rather than an exact order.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum DotOrder {
    Target,
}

/// The 16-bit float format [`Expr::FloatFromBits`] reads.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum FloatBits {
    /// IEEE 754 binary16.
    Half,
    /// bfloat16: the high half of a binary32.
    Brain,
}

impl FloatBits {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Half => "half",
            Self::Brain => "brain",
        }
    }
}

/// An operation on `d64` expression values: [`Type::Decimal128`] operands
/// (a mantissa, the scale it is at and a sticky `bad` flag) and the `i64`
/// stored form of a `d64` cell. The meaning of each operation is the matching
/// function of [`crate::decimal`]. No operation faults: `bad` carries a carrier
/// overflow or a zero divisor to the store, a comparison or a conversion, where
/// the kernel tests it with [`DecimalOp::IsBad`] and takes the fatal
/// arithmetic fault.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum DecimalOp {
    /// A stored `d64` (an `i64` mantissa at scale 8) as an expression value.
    Widen,
    /// An `i64` or `u64` integer as an expression value at scale 8.
    FromInt,
    Add,
    Sub,
    Mul,
    /// Rounds half-even at the larger operand scale; a zero divisor is `bad`.
    Div,
    Neg,
    /// Square root rounded half-even at the operand scale; negative or bad is bad.
    Sqrt,
    /// The ordering of two values, aligned to the larger scale. An operand
    /// whose `bad` flag is set must be tested first: the order of a `bad`
    /// value is unspecified.
    Compare(CompareOp),
    /// Whether the sticky `bad` flag is set.
    IsBad,
    /// The value rounded half-even to scale 8, `bad` when it leaves `i64`
    /// (what a store into a `d64` cell writes).
    Store,
    /// The value rounded to an integer by the mode, `bad` when it leaves the
    /// range of the integer type (`i64` or `u64`).
    ToInt {
        mode: crate::decimal::DecimalRounding,
        to: ScalarType,
    },
    /// The low 64 bits of the mantissa as `i64` or `u64`: the stored word of a
    /// [`Self::Store`] result or the integer of a [`Self::ToInt`] result.
    Mantissa(ScalarType),
}

impl DecimalOp {
    /// The number of operands.
    pub const fn arity(self) -> usize {
        match self {
            Self::Add | Self::Sub | Self::Mul | Self::Div | Self::Compare(_) => 2,
            _ => 1,
        }
    }

    /// The operation's name as the dump prints it.
    pub fn name(self) -> String {
        match self {
            Self::Widen => "widen".to_owned(),
            Self::FromInt => "from_int".to_owned(),
            Self::Add => "add".to_owned(),
            Self::Sub => "sub".to_owned(),
            Self::Mul => "mul".to_owned(),
            Self::Div => "div".to_owned(),
            Self::Neg => "neg".to_owned(),
            Self::Sqrt => "sqrt".to_owned(),
            Self::Compare(op) => format!("compare{}", op.symbol()),
            Self::IsBad => "is_bad".to_owned(),
            Self::Store => "store".to_owned(),
            Self::ToInt { mode, to } => format!("to_int<{to}, {}>", mode.name()),
            Self::Mantissa(to) => format!("mantissa<{to}>"),
        }
    }
}

/// A pure expression.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Expr {
    Const(Constant),
    Var(VarId),
    /// The value of a `Scalar` parameter of a scalar type.
    ScalarOf(String),
    /// A scalar field of a record-typed `Scalar` parameter, read at the
    /// field's byte offset in the packed record the dispatcher binds as one
    /// argument. A record parameter is read only through this form: it is one
    /// argument on every target, whatever its field count.
    FieldOf {
        param: String,
        field: String,
    },
    Unary(UnaryOp, Box<Expr>),
    Arith(ArithOp, Box<Expr>, Box<Expr>),
    /// An explicit fused multiply-add: `a * b + c` with one rounding. Printers
    /// emit a real fused operation. Allowed at every tier. A bounded program's
    /// backend may also contract a plain `a * b + c`; a deterministic
    /// program's printer disables contraction, so only this node fuses. The
    /// multiplicand may be a scalar of the addends' element type, which is one
    /// fused multiply-add per lane with `a` broadcast: four columns of a
    /// product row accumulate through one vector operation.
    Fma(Box<Expr>, Box<Expr>, Box<Expr>),
    Compare(CompareOp, Box<Expr>, Box<Expr>),
    Select {
        cond: Box<Expr>,
        then: Box<Expr>,
        otherwise: Box<Expr>,
    },
    Convert {
        value: Box<Expr>,
        to: ScalarType,
        policy: StorePolicy,
        rounding: Rounding,
    },
    Math {
        func: MathFn,
        args: Vec<Expr>,
    },
    /// Read `width` consecutive elements from `from` (a vector when `width`
    /// is more than one).
    Load {
        from: Place,
        width: AccessWidth,
        align: AlignFact,
    },
    /// Read `width` consecutive bytes of a `Packed` buffer starting at byte
    /// offset `from.index()`, as one little-endian `u32` (byte `i` is bits
    /// `8 * i`; the unread high bytes are zero). `align` states the proven
    /// byte alignment of the access; it may be unaligned. The only read of a
    /// packed buffer.
    PackedLoad {
        from: Place,
        width: AccessWidth,
        align: AlignFact,
    },
    /// `acc + sum over the four byte lanes of a and b` of `a_lane * b_lane`,
    /// exactly, as an `i32`. Each lane is an unsigned byte, or a two's
    /// complement byte when its operand's `signed` flag is set. `a` and `b`
    /// are `u32` words (a packed word, as `PackedLoad` returns); `acc` is an
    /// `i32`. Integer arithmetic is exact, so no order is stated.
    IntDot {
        a: Box<Expr>,
        b: Box<Expr>,
        acc: Box<Expr>,
        a_signed: bool,
        b_signed: bool,
    },
    /// The bits of `value` read as another type of the same size, unchanged:
    /// `f32` and `u32`, `f64` and `u64`, in either direction. A float's NaN
    /// payload and sign of zero are kept. It is the only crossing between a
    /// float and its bit pattern; a raw-bits value lowers to an unsigned
    /// integer and meets a float through it.
    Bitcast {
        value: Box<Expr>,
        to: ScalarType,
    },
    /// The low 16 bits of a `u32` read as a 16-bit float of `format`, widened
    /// to `f32` exactly (a NaN stays a NaN, an infinity an infinity).
    FloatFromBits {
        bits: Box<Expr>,
        format: FloatBits,
    },
    /// An `f32` rounded (nearest-even) to a 16-bit float of `format`, returned
    /// in the low 16 bits of a `u32` (high 16 bits zero).
    FloatToBits {
        value: Box<Expr>,
        format: FloatBits,
    },
    /// One lane of a vector value.
    Extract {
        vector: Box<Expr>,
        lane: u8,
    },
    /// A vector of two or four lanes built from scalar expressions, lane 0
    /// first: the write side of [`Expr::Extract`], and the only computed (not
    /// loaded) vector value. Every lane has the same scalar type; a printer
    /// gathers the lanes into one wide store.
    Pack {
        lanes: Vec<Expr>,
    },
    /// A dot product of two vectors of `width` lanes, in target-defined order.
    Dot {
        a: Box<Expr>,
        b: Box<Expr>,
        width: AccessWidth,
        order: DotOrder,
    },
    /// The high half of a wide integer multiply, for `d64`.
    MulHi(Box<Expr>, Box<Expr>),
    /// The exact result of `a op b` reduced modulo the carrier's width into
    /// [`crate::semantics::word`]'s range: the word of a modular
    /// (`wrapping`) carrier. Legalized KIR only; raw validation refuses it.
    Word {
        op: WordOp,
        carrier: ScalarType,
        a: Box<Expr>,
        b: Box<Expr>,
    },
    /// Whether the exact result of `a op b` leaves the carrier's range:
    /// [`crate::semantics::overflows`], a bool. Legalized KIR only; raw
    /// validation refuses it.
    Overflows {
        op: WordOp,
        carrier: ScalarType,
        a: Box<Expr>,
        b: Box<Expr>,
    },
    /// `d64` arithmetic on [`Type::Decimal128`] values; see [`DecimalOp`].
    Decimal {
        op: DecimalOp,
        args: Vec<Expr>,
    },
    /// The value of `value` in subgroup lane `lane`.
    SubgroupBroadcast {
        value: Box<Expr>,
        lane: Box<Expr>,
    },
    /// The value of `value` in workgroup lane 0, the same in every lane.
    WorkgroupBroadcast {
        value: Box<Expr>,
    },
    /// The value of `value` in lane `src_lane`, per lane.
    SubgroupShuffle {
        value: Box<Expr>,
        src_lane: Box<Expr>,
    },
    ThreadId(Axis),
    GroupId(Axis),
    GroupSize(Axis),
    SubgroupLane,
    SubgroupWidth,
    /// The logical extent named by the `Extent` parameter for `(buffer, axis)`.
    ExtentOf {
        buffer: String,
        axis: u8,
    },
    /// The value bound to a `Range` parameter: the runtime's window, a
    /// two-lane `u32` vector `[first, end)` (lane 0 is `first`, lane 1 is
    /// `end`), the same two little-endian words `radix-device-core`'s
    /// `LaunchSpan` rewrites per partition. Unsplit it is `[0, u32::MAX)`.
    /// A body adds `first` to its grid position, keeps every stride at its
    /// whole value, and does nothing at or past `end`.
    RangeOf(String),
    /// The value bound to a `SlabOrigin` parameter for a buffer: a two-lane
    /// `u64` vector `[origin, stride]` (lane 0 is `origin`, lane 1 is local
    /// row `stride`), bound as 16 little-endian inline bytes. `[0, 0]` means
    /// a replica (global addressing unchanged).
    SlabOriginOf(String),
}

impl Expr {
    pub fn var(id: VarId) -> Self {
        Self::Var(id)
    }

    pub fn f32(value: f64) -> Self {
        Self::Const(Constant::Float {
            ty: ScalarType::F32,
            value,
        })
    }

    pub fn u32(value: u32) -> Self {
        Self::Const(Constant::Int {
            ty: ScalarType::U32,
            value: i128::from(value),
        })
    }

    pub fn arith(op: ArithOp, a: Self, b: Self) -> Self {
        Self::Arith(op, Box::new(a), Box::new(b))
    }

    pub fn compare(op: CompareOp, a: Self, b: Self) -> Self {
        Self::Compare(op, Box::new(a), Box::new(b))
    }

    pub fn load(from: Place, width: AccessWidth, align: AlignFact) -> Self {
        Self::Load { from, width, align }
    }

    pub fn math(func: MathFn, args: Vec<Self>) -> Self {
        Self::Math { func, args }
    }

    /// Whether evaluating this expression reads memory: a load anywhere in
    /// it. A printer whose target faults on a wild address must not evaluate
    /// such an expression ahead of the condition that guards it.
    pub fn reads_memory(&self) -> bool {
        matches!(self, Self::Load { .. } | Self::PackedLoad { .. })
            || self.children().into_iter().any(Self::reads_memory)
    }

    /// The direct sub-expressions, in evaluation order.
    pub fn children(&self) -> Vec<&Self> {
        match self {
            Self::Const(_)
            | Self::Var(_)
            | Self::ScalarOf(_)
            | Self::FieldOf { .. }
            | Self::ThreadId(_)
            | Self::GroupId(_)
            | Self::GroupSize(_)
            | Self::SubgroupLane
            | Self::SubgroupWidth
            | Self::ExtentOf { .. }
            | Self::RangeOf(_)
            | Self::SlabOriginOf(_) => Vec::new(),
            Self::Unary(_, a)
            | Self::Convert { value: a, .. }
            | Self::Bitcast { value: a, .. }
            | Self::FloatFromBits { bits: a, .. }
            | Self::FloatToBits { value: a, .. }
            | Self::Extract { vector: a, .. } => vec![a],
            Self::Pack { lanes } => lanes.iter().collect(),
            Self::Arith(_, a, b)
            | Self::Compare(_, a, b)
            | Self::Dot { a, b, .. }
            | Self::MulHi(a, b)
            | Self::Word {
                op: _,
                carrier: _,
                a,
                b,
            }
            | Self::Overflows {
                op: _,
                carrier: _,
                a,
                b,
            }
            | Self::SubgroupBroadcast { value: a, lane: b }
            | Self::SubgroupShuffle {
                value: a,
                src_lane: b,
            } => vec![a, b],
            Self::WorkgroupBroadcast { value } => vec![value],
            Self::IntDot { a, b, acc: c, .. } => vec![a, b, c],
            Self::Fma(a, b, c)
            | Self::Select {
                cond: a,
                then: b,
                otherwise: c,
            } => vec![a, b, c],
            Self::Math { args, .. } | Self::Decimal { args, .. } => args.iter().collect(),
            Self::Load { from, .. } | Self::PackedLoad { from, .. } => vec![from.index()],
        }
    }
}

/// The operation of an [`Stmt::Atomic`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum AtomicOp {
    Add,
    Min,
    Max,
    And,
    Or,
    Xor,
    Exchange,
    /// Needs an `expected` value.
    CompareExchange,
}

impl AtomicOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Min => "min",
            Self::Max => "max",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Exchange => "exchange",
            Self::CompareExchange => "compare_exchange",
        }
    }
}

/// The reach of an atomic or a fence.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Scope {
    Workgroup,
    Device,
}

impl Scope {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Workgroup => "workgroup",
            Self::Device => "device",
        }
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum MemoryOrder {
    Relaxed,
    Acquire,
    Release,
    AcquireRelease,
}

impl MemoryOrder {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Relaxed => "relaxed",
            Self::Acquire => "acquire",
            Self::Release => "release",
            Self::AcquireRelease => "acq_rel",
        }
    }
}

/// The fault class of an index outside its buffer, as a [`FaultRecord::code`].
///
/// The top bit marks a **fatal class**: the program has no recoverable site
/// for it, so the run ends with the access refusal and a printer states it
/// as such (the Cranelift printer writes the CPU status record's fatal bounds
/// reason; a GPU printer writes the code into the fault record). A code
/// without the top bit is a recoverable site number the host reflected.
pub const FAULT_FATAL_BOUNDS: u32 = 0x8000_0001;

/// The fault class of a failed arithmetic rule (a zero divisor, a store or
/// conversion outside its destination, a domain error of a math function), as
/// a [`FaultRecord::code`]. A fatal class; see [`FAULT_FATAL_BOUNDS`].
pub const FAULT_FATAL_ARITHMETIC: u32 = 0x8000_0002;

/// The fault class of a gather id at or past its table's row count, as a
/// [`FaultRecord::code`]. A fatal class; see [`FAULT_FATAL_BOUNDS`]. The
/// record's detail packs the row extent biased by one in the high half and
/// the offending unsigned id in the low half.
pub const FAULT_FATAL_GATHER_BOUNDS: u32 = 0x8000_0003;

/// The fault class of an out-of-range signed gather id. It uses the same
/// detail layout as [`FAULT_FATAL_GATHER_BOUNDS`], but the low word is
/// decoded as an `i32` so negative ids retain their signed value.
pub const FAULT_FATAL_GATHER_SIGNED_BOUNDS: u32 = 0x8000_0004;

/// Integer cross-entropy has no active row (its weight total is zero).
pub const FAULT_FATAL_CROSS_ENTROPY_ZERO_WEIGHT: u32 = 0x8000_0005;

/// A device fault. `Fault` is a thread exit: on a GPU a compare-exchange loop
/// on the fault record, where the lowest faulting lane wins, and on Cranelift
/// the CPU status record. The record's layout is [`crate::fault_record_layout`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FaultRecord {
    /// The fault class, a runtime-contract code.
    pub code: u32,
    /// An optional detail value stored beside the code (for example the
    /// out-of-range index).
    pub detail: Option<Expr>,
}

/// The law of a serial loop that is neither a fold nor a scan.
///
/// A non-associative serial update (the streaming softmax's running maximum
/// and rescale) cannot be reordered, so it is written with `Var`, `For` and
/// `Math`, and the loop names its law. A loop with a law runs its iterations
/// one at a time in ascending order (its step is one), so the iteration
/// order is the law's definition; the oracle's exact mode runs it as written
/// and its reference mode evaluates the same recurrence in `f64`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum SerialLaw {
    /// The streaming (online) softmax over an ascending token loop: each
    /// iteration reads one score `s`, takes `m' = max(m, s)`, rescales the
    /// running denominator and every accumulator by `exp(m - m')` and adds
    /// `exp(s - m')` (times the token's value, for an accumulator). Starting
    /// from `m = -inf`, the final `acc / denominator` is the softmax-weighted
    /// sum over all tokens. A token is consumed exactly once, in order.
    StreamingSoftmax,
}

impl SerialLaw {
    pub const fn name(self) -> &'static str {
        match self {
            Self::StreamingSoftmax => "streaming-softmax",
        }
    }
}

fn store_alignment_default() -> AlignFact {
    AlignFact::Element
}

/// Adjacent sine/cosine bindings of one local, in either order.
/// Restricting the input to a local avoids duplicating observable loads.
pub fn adjacent_sincos(first: &Stmt, second: &Stmt) -> Option<(VarId, VarId, VarId, bool)> {
    let (
        Stmt::Let {
            var: a,
            value: Expr::Math { func: fa, args: aa },
        },
        Stmt::Let {
            var: b,
            value: Expr::Math { func: fb, args: ab },
        },
    ) = (first, second)
    else {
        return None;
    };
    let sine_first = match (fa, fb) {
        (MathFn::Sin, MathFn::Cos) => true,
        (MathFn::Cos, MathFn::Sin) => false,
        _ => return None,
    };
    if a == b || aa.len() != 1 || aa != ab {
        return None;
    }
    let Expr::Var(input) = aa[0] else {
        return None;
    };
    if input == *a || input == *b {
        return None;
    }
    Some((*a, *b, input, sine_first))
}

/// A statement.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Stmt {
    /// Bind an immutable local.
    Let {
        var: VarId,
        value: Expr,
    },
    /// Declare a mutable local, uninitialized until assigned.
    Var {
        var: VarId,
        ty: Type,
    },
    Assign {
        var: VarId,
        value: Expr,
    },
    /// Write `width` consecutive elements at `target`. `align` states the
    /// proven alignment of the effective destination address; a printer never
    /// assumes alignment the fact does not prove.
    Store {
        target: Place,
        value: Expr,
        width: AccessWidth,
        policy: StorePolicy,
        #[serde(default = "store_alignment_default")]
        align: AlignFact,
    },
    If {
        cond: Expr,
        then_block: Block,
        else_block: Block,
    },
    /// A counted loop over `from..to` in steps of `step`. No early exit.
    /// `law` names the serial law the loop implements, when it is one (see
    /// [`SerialLaw`]); a plain loop states none.
    For {
        var: VarId,
        from: Expr,
        to: Expr,
        step: Size,
        law: Option<SerialLaw>,
        body: Block,
    },
    /// An uncounted loop, left only by `Break` (for example a compare-exchange
    /// retry).
    Loop {
        body: Block,
    },
    Break,
    /// Exit the thread.
    Return,
    /// Wait for the whole workgroup (workgroup memory is visible after it).
    Barrier,
    /// An atomic read-modify-write; `result` binds the old value.
    Atomic {
        op: AtomicOp,
        target: Place,
        value: Expr,
        expected: Option<Expr>,
        scope: Scope,
        order: MemoryOrder,
        result: Option<VarId>,
    },
    Fence {
        scope: Scope,
        order: MemoryOrder,
    },
    Fold(Fold),
    Scan(Scan),
    /// Initialize an accumulator fragment: every element of the tile becomes
    /// `value` (an expression of the fragment's element type). This is how a
    /// product's accumulator starts at zero, so no fragment is read before it
    /// is written.
    FragFill {
        frag: FragId,
        spec: FragmentSpec,
        value: Expr,
    },
    /// Load a matrix fragment from `from` with row pitch `pitch` (in elements).
    FragLoad {
        frag: FragId,
        spec: FragmentSpec,
        from: Place,
        pitch: Expr,
        transpose: bool,
    },
    FragStore {
        frag: FragId,
        to: Place,
        pitch: Expr,
        /// Register-level epilogue applied to the accumulator before the store.
        epilogue: Option<FragEpilogue>,
    },
    /// `acc = a * b + acc` on fragments. Accumulation order is target-defined.
    TileMma {
        spec: FragmentSpec,
        a: FragId,
        b: FragId,
        acc: FragId,
    },
    /// Whole-tile hardware matrix multiply (`C[tile_row.., tile_col..] = A * B`),
    /// lowered e.g. to Metal 4 `mpp::tensor_ops::matmul2d`. Accumulation order is
    /// target-defined.
    Matmul2d {
        tile_m: u16,
        tile_n: u16,
        simdgroups: u8,
        transpose_right: bool,
        elem: ScalarType,
        acc: ScalarType,
        out_elem: ScalarType,
        a: Place,
        b: Place,
        c: Place,
        m: Expr,
        n: Expr,
        k: Expr,
        tile_row: Expr,
        tile_col: Expr,
    },
    Fault(FaultRecord),
}

/// A register-level GEMM epilogue applied to an accumulator fragment before its store.
/// Places are positioned at the tile origin (bias at its first column element,
/// residual at its first element); paired variants name the gating fragment,
/// which shares the accumulator's element distribution.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum FragEpilogue {
    /// `acc + bias`.
    Bias { place: Place },
    /// `silu(acc + bias)`.
    BiasSilu { place: Place },
    /// `silu(acc)`.
    Silu,
    /// `residual[m, n] += scale * acc` in `f32`, read-modify-written in place.
    ScaledResidual { residual: Place, scale: Expr },
    /// `silu(acc + bias_a) * (gate + bias_b)`.
    PairedSwiGLU {
        gate: FragId,
        bias_a: Option<Place>,
        bias_b: Option<Place>,
    },
    /// `(acc + bias_a) * sigmoid(gate + bias_b)`.
    PairedGlu {
        gate: FragId,
        bias_a: Option<Place>,
        bias_b: Option<Place>,
    },
}

impl FragEpilogue {
    /// Places this epilogue reads.
    pub fn places(&self) -> Vec<&Place> {
        match self {
            FragEpilogue::Bias { place } | FragEpilogue::BiasSilu { place } => vec![place],
            FragEpilogue::ScaledResidual { residual, .. } => vec![residual],
            FragEpilogue::PairedSwiGLU { bias_a, bias_b, .. }
            | FragEpilogue::PairedGlu { bias_a, bias_b, .. } => {
                bias_a.iter().chain(bias_b.iter()).collect()
            }
            FragEpilogue::Silu => Vec::new(),
        }
    }
    /// Expressions this epilogue reads.
    pub fn exprs(&self) -> Vec<&Expr> {
        match self {
            FragEpilogue::ScaledResidual { scale, .. } => vec![scale],
            _ => Vec::new(),
        }
    }
    /// Gating fragment of a paired epilogue, if any.
    pub fn gate(&self) -> Option<FragId> {
        match self {
            FragEpilogue::PairedSwiGLU { gate, .. } | FragEpilogue::PairedGlu { gate, .. } => {
                Some(*gate)
            }
            _ => None,
        }
    }
    /// Rewrite places and expressions while preserving gating fragment ids.
    pub fn map_operands(
        self,
        mut place: impl FnMut(Place) -> Place,
        mut expr: impl FnMut(Expr) -> Expr,
    ) -> Self {
        match self {
            FragEpilogue::Bias { place: p } => FragEpilogue::Bias { place: place(p) },
            FragEpilogue::BiasSilu { place: p } => FragEpilogue::BiasSilu { place: place(p) },
            FragEpilogue::Silu => FragEpilogue::Silu,
            FragEpilogue::ScaledResidual { residual, scale } => FragEpilogue::ScaledResidual {
                residual: place(residual),
                scale: expr(scale),
            },
            FragEpilogue::PairedSwiGLU {
                gate,
                bias_a,
                bias_b,
            } => FragEpilogue::PairedSwiGLU {
                gate,
                bias_a: bias_a.map(&mut place),
                bias_b: bias_b.map(&mut place),
            },
            FragEpilogue::PairedGlu {
                gate,
                bias_a,
                bias_b,
            } => FragEpilogue::PairedGlu {
                gate,
                bias_a: bias_a.map(&mut place),
                bias_b: bias_b.map(&mut place),
            },
        }
    }
}

/// The KIR-owned layout of the device fault record: the fault `code`, the
/// faulting `lane` (the lowest faulting lane wins a compare-exchange race),
/// and the `detail` value.
pub fn fault_record_layout() -> Record {
    use crate::types::Field;
    let field = |name: &str, offset, ty| Field {
        name: name.to_owned(),
        offset,
        ty: Type::Scalar(ty),
    };
    Record {
        name: "fault".to_owned(),
        size: 32,
        align: 8,
        fields: vec![
            field("code", 0, ScalarType::U32),
            field("lane", 8, ScalarType::U64),
            field("detail", 16, ScalarType::U64),
        ],
    }
}
