//! Machine-level value types, alignment facts, calling conventions, and trap classes.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Element lane type for a fixed 128-bit SIMD vector ([`Ty::V128`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LaneTy {
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
}

impl LaneTy {
    /// Stable wire name used in `+++ sexp lir` and diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    /// Number of lanes in a 128-bit vector.
    pub const fn lanes_in_128(self) -> u32 {
        match self {
            Self::I8 => 16,
            Self::I16 => 8,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 2,
        }
    }
}

/// Canonical LIR pointer width. Every LIR program uses 8-byte pointers; WASM is not a LIR target.
/// A 4-byte-pointer consumer (e.g. [`crate::target::Target::wasm32`]) narrows at its own lowering.
pub const CANONICAL_PTR_BYTES: u32 = 8;

/// IR v1 register-return cap for [`CallConv::FaberFast`] (`(payload, err_tag)`).
pub const MAX_FAST_RETURNS: usize = 2;

/// Machine scalar or vector type carried in an SSA value, parameter, or return slot.
///
/// Semantic Faber types (`TypeId`, structs, unions, optionals) are already lowered to
/// machine scalars and [`crate::program::StackSlot`] layouts before entering LIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Ty {
    I8,
    I16,
    I32,
    I64,
    I128,
    F32,
    F64,
    /// Canonical pointer: [`CANONICAL_PTR_BYTES`] (8) in LIR. Consumer-side sizing via
    /// [`Ty::byte_size`] with `ptr_bytes = 4` describes a 4-byte-pointer consumer.
    Ptr,
    /// Fixed 128-bit SIMD vector, gated by [`crate::capability::Feature::Simd128`].
    V128(LaneTy),
}

impl Ty {
    /// True for integer scalar types (`I8`..`I128`).
    pub const fn is_int(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::I128
        )
    }

    /// True for IEEE floating-point scalar types (`F32`, `F64`).
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    /// Size in bytes for a consumer with `ptr_bytes` pointer width. Consumer-side ABI helper;
    /// lowering and validation use [`Ty::canonical_byte_size`].
    pub const fn byte_size(self, ptr_bytes: u32) -> u32 {
        match self {
            Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
            Self::I128 | Self::V128(_) => 16,
            Self::Ptr => ptr_bytes,
        }
    }

    /// Canonical (LIR) size in bytes: [`Ty::Ptr`] is [`CANONICAL_PTR_BYTES`].
    pub const fn canonical_byte_size(self) -> u32 {
        self.byte_size(CANONICAL_PTR_BYTES)
    }

    /// Integer type with the bit width of [`Ty::Ptr`] on a consumer with `ptr_bytes`.
    pub const fn ptr_int_ty(ptr_bytes: u32) -> Self {
        match ptr_bytes {
            4 => Self::I32,
            _ => Self::I64,
        }
    }

    /// Bit width of an integer scalar, or `None` for non-integer types.
    pub const fn int_bits(self) -> Option<u32> {
        match self {
            Self::I8 => Some(8),
            Self::I16 => Some(16),
            Self::I32 => Some(32),
            Self::I64 => Some(64),
            Self::I128 => Some(128),
            Self::F32 | Self::F64 | Self::Ptr | Self::V128(_) => None,
        }
    }

    /// Stable name used in diagnostics and S-expressions.
    pub const fn name(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::I128 => "i128",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Ptr => "ptr",
            Self::V128(LaneTy::I8) => "v128.i8",
            Self::V128(LaneTy::I16) => "v128.i16",
            Self::V128(LaneTy::I32) => "v128.i32",
            Self::V128(LaneTy::I64) => "v128.i64",
            Self::V128(LaneTy::F32) => "v128.f32",
            Self::V128(LaneTy::F64) => "v128.f64",
        }
    }

    /// Parse a type name produced by [`Ty::name`].
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "i8" => Some(Self::I8),
            "i16" => Some(Self::I16),
            "i32" => Some(Self::I32),
            "i64" => Some(Self::I64),
            "i128" => Some(Self::I128),
            "f32" => Some(Self::F32),
            "f64" => Some(Self::F64),
            "ptr" => Some(Self::Ptr),
            "v128.i8" => Some(Self::V128(LaneTy::I8)),
            "v128.i16" => Some(Self::V128(LaneTy::I16)),
            "v128.i32" => Some(Self::V128(LaneTy::I32)),
            "v128.i64" => Some(Self::V128(LaneTy::I64)),
            "v128.f32" => Some(Self::V128(LaneTy::F32)),
            "v128.f64" => Some(Self::V128(LaneTy::F64)),
            _ => None,
        }
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Proven byte alignment on a [`crate::ir::Op::Load`] or [`crate::ir::Op::Store`].
///
/// Semantic guarantee: backends must never assume alignment stronger than this fact.
/// [`Self::Bytes`] must be a non-zero power of two (enforced by [`crate::validate`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AlignFact {
    /// Only byte alignment (`1`) is guaranteed; unaligned access must be safe.
    Unaligned,
    /// Naturally aligned to the accessed [`Ty`]'s byte size.
    Natural,
    /// Explicitly proven power-of-two byte alignment.
    Bytes(u32),
}

impl AlignFact {
    /// Effective byte alignment for a load/store of `ty` on a consumer with `ptr_bytes`.
    pub const fn effective_bytes(self, ty: Ty, ptr_bytes: u32) -> u32 {
        match self {
            Self::Unaligned => 1,
            Self::Natural => ty.byte_size(ptr_bytes),
            Self::Bytes(n) => n,
        }
    }
}

/// Memory access attributes carried by [`crate::ir::Op::Load`] and [`crate::ir::Op::Store`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MemFlags {
    pub align: AlignFact,
    /// When `true`, the access targets MMIO or externally observed state and must not be
    /// reordered, coalesced, or elided by optimizations or backends.
    pub volatile: bool,
}

impl MemFlags {
    /// Non-volatile naturally aligned memory access.
    pub const fn natural() -> Self {
        Self {
            align: AlignFact::Natural,
            volatile: false,
        }
    }

    /// Non-volatile byte-aligned memory access.
    pub const fn unaligned() -> Self {
        Self {
            align: AlignFact::Unaligned,
            volatile: false,
        }
    }

    /// Volatile memory access (e.g., MMIO register read/write) with explicit alignment.
    pub const fn volatile(align: AlignFact) -> Self {
        Self {
            align,
            volatile: true,
        }
    }
}

/// Calling convention for an internal function or external `faber-rt-v1` import.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CallConv {
    /// Internal Faber convention (consumer implementation choice for physical register
    /// and stack layout); allows 2-value scalar returns for `⇥` errors.
    FaberFast,
    /// Authored/external platform C ABI obligation (`SysV64`, `AAPCS64`, or `Win64`) for
    /// `faber-rt-v1` imports, FFI boundaries, and C-ABI export shims. One return value.
    PlatformC,
}

impl CallConv {
    pub const fn name(self) -> &'static str {
        match self {
            Self::FaberFast => "fast",
            Self::PlatformC => "c",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "fast" => Some(Self::FaberFast),
            "c" => Some(Self::PlatformC),
            _ => None,
        }
    }

    /// Static return-arity cap: [`MAX_FAST_RETURNS`] for [`Self::FaberFast`], one for [`Self::PlatformC`].
    pub const fn max_returns(self) -> usize {
        match self {
            Self::FaberFast => MAX_FAST_RETURNS,
            Self::PlatformC => 1,
        }
    }
}

/// Function or import call signature.
///
/// In v1, `rets.len() <= 2` for [`CallConv::FaberFast`] (supporting `(payload, err_tag)`
/// register-carried `⇥` returns) and `rets.len() <= 1` for [`CallConv::PlatformC`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Sig {
    pub params: Vec<Ty>,
    pub rets: Vec<Ty>,
    pub cc: CallConv,
}

/// Explicit float-to-integer rounding mode (mirrors Faber's `↦ int via ...`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RoundingMode {
    HalfEven,
    Floor,
    Ceil,
    Trunc,
}

impl RoundingMode {
    pub const fn name(self) -> &'static str {
        match self {
            Self::HalfEven => "half-even",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::Trunc => "trunc",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "half-even" => Some(Self::HalfEven),
            "floor" => Some(Self::Floor),
            "ceil" => Some(Self::Ceil),
            "trunc" => Some(Self::Trunc),
            _ => None,
        }
    }
}

/// Coarse trap classification carried by [`crate::ir::Term::Trap`].
///
/// Mirrors the `radix-runtime-contract` trap categories without coupling `radix-lir`
/// to runtime string formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TrapKind {
    ProgramLogic,
    StoreOverflow,
    DivisionByZero,
    IndexOutOfBounds,
    ConversionFailed,
    UnhandledError,
}

impl TrapKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::ProgramLogic => "program-logic",
            Self::StoreOverflow => "store-overflow",
            Self::DivisionByZero => "div-by-zero",
            Self::IndexOutOfBounds => "index-oob",
            Self::ConversionFailed => "conversion-failed",
            Self::UnhandledError => "unhandled-error",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "program-logic" => Some(Self::ProgramLogic),
            "store-overflow" => Some(Self::StoreOverflow),
            "div-by-zero" => Some(Self::DivisionByZero),
            "index-oob" => Some(Self::IndexOutOfBounds),
            "conversion-failed" => Some(Self::ConversionFailed),
            "unhandled-error" => Some(Self::UnhandledError),
            _ => None,
        }
    }
}
