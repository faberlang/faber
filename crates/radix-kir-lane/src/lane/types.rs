//! The scalar carriers of a user lane kernel and the storage types of its cells.
//!
//! MIR types arrive as semantic types. A **slot** (a local or a temporary) is
//! held in one of four carriers: an exact integer, a `f32`, a `f64` or a flag.
//! A **cell** (an element of a tensor parameter) is a storage type with a
//! numeric store policy: a plain integer cell traps when a stored value leaves
//! its width, a wrapping cell reduces, a saturating cell clamps. Width limits
//! apply at the store and nowhere else.
//!
//! A **vector** (a register vector of two to four lanes of one scalar) is held
//! lane by lane: a vector slot is one scalar slot per lane, and a vector cell
//! of a tensor is `width` consecutive scalar cells of the lane type (the
//! dispatcher's packed layout, with stride `width`; f32×3 is 12 bytes). No KIR vector type is
//! involved, so every printer prints it.
//!
//! A `d64` is two carriers: a stored `d64` (a local, a parameter, a tensor
//! cell) is its `i64` mantissa at scale 8, and a `d64` temporary is a wide
//! decimal expression value ([`Carrier::Wide`], KIR's `Decimal128`) that
//! only a store rounds.
//!
//! Raw bits (`b8`, `b16`, `b32`, `b64`) are held as the unsigned integer
//! carrier ([`Carrier::UInt`]) with a value always below `2^width`: a slot
//! of `b32` is a `u64` variable that never holds more than 32 bits, and a cell
//! is the unsigned scalar of the same width. Every operation on them keeps that
//! invariant at the type's width (see `body::bits`).
//!
//! A non-native integer width (`u1`–`u63`, `i2`–`i63` excluding the native
//! ones, prior work Phase 2) is a scalar fact and a tensor fact. A slot or a
//! standalone scalar parameter occupies its next native KIR width
//! ([`non_native_scalar`]) but is computed as the exact integer it is
//! (every admitted width fits the signed carrier); the exact K-bit range is
//! the store's own check. A tensor of them is bit-packed storage, never a
//! wider cell buffer: the projection lowers it to a `u32` word buffer and
//! `body::packed` decodes each read (see that module).
//!
//! Anything that is none of these is refused by name: `inf`, ranged integers
//! beyond native words in unsupported positions, policy floats of a half
//! float format as slots, vectors with unsupported cell lane/stride
//! combinations and every other type. A policy float holds on the carrier of
//! its width: a slot of `trapping<f32>` or `saturating<f32>` is an [`Carrier::F32`]
//! (a `f64` likewise), and a cell of either policy is a storage scalar whose
//! store policy is the cell's (only `trapping` faults, on a non-finite value;
//! a `saturating` cell evaluates as the bare float). A policy float of a half
//! format stays refused as a slot; as a cell it stores through its half
//! scalar. `f16` and `bf16` are storage-only in KIR (tensor cells and record
//! fields); their lane slots and temporaries use [`Carrier::F32`] (widened on
//! load or bitcast, narrowed on store or conversion). The three OCP formats
//! UE8M0, E4M3FN and E2M1 use [`Carrier::UInt`] slots to retain all encodings;
//! only bitcasts and explicit widening are admitted. A record local is not a
//! slot: it is scalarized into one slot per field by `body::record`, and a
//! record cell or parameter is refused.

use crate::{LowerError, RefusalClass};
use radix_kir::ScalarType;
use radix_kir::ir::{FloatBits, StorePolicy};
use radix_kir::types::Type as KirType;
use radix_mir::{MirType, MirValidationContext};
use radix_types::{
    BitsWidth, FloatPolicy, IntPolicy, NumericWidth, Primitive, Type, TypeId, TypeTable,
};

/// How one scalar slot is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Carrier {
    /// An exact signed integer (KIR `i64`); width rules apply at a store.
    Int,
    /// An unsigned integer (KIR `u64`, exact up to `2^64 - 1`): the 64-bit
    /// unsigned type and raw bits. A narrower unsigned type is [`Self::Int`].
    UInt,
    /// A binary32 value.
    F32,
    /// A binary64 value.
    F64,
    /// A flag.
    Bool,
    /// A stored `d64`: its `i64` mantissa at scale 8.
    D64,
    /// A `d64` expression value (KIR `Decimal128`): a 128-bit mantissa, its
    /// scale and a sticky bad flag, rounded only when it is stored.
    Wide,
}

impl Carrier {
    /// The KIR scalar a variable of this carrier is declared with.
    pub(super) const fn scalar(self) -> ScalarType {
        match self {
            Self::Int => ScalarType::I64,
            Self::UInt => ScalarType::U64,
            Self::F32 => ScalarType::F32,
            Self::F64 => ScalarType::F64,
            Self::Bool => ScalarType::Bool,
            Self::D64 => ScalarType::I64,
            // A wide value has no scalar; its declared type is [`Self::ty`].
            Self::Wide => ScalarType::I64,
        }
    }

    /// The KIR type a variable of this carrier is declared with.
    pub(super) fn ty(self) -> KirType {
        match self {
            Self::Wide => KirType::Decimal128,
            other => KirType::Scalar(other.scalar()),
        }
    }

    /// A `d64`, stored or wide.
    pub(super) const fn is_decimal(self) -> bool {
        matches!(self, Self::D64 | Self::Wide)
    }

    pub(super) const fn is_int(self) -> bool {
        matches!(self, Self::Int | Self::UInt)
    }

    pub(super) const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }
}

/// The storage of one tensor cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Cell {
    /// The element type the KIR buffer is declared with.
    pub scalar: ScalarType,
    /// The policy of a store into the cell.
    pub policy: StorePolicy,
    /// The carrier a load of the cell produces.
    pub carrier: Carrier,
    /// Explicit inclusive range for `RangedInt` tensor cells.
    pub range: Option<(i128, i128)>,
}

/// A feature this crate will never support (language rule, target or ABI limit,
/// or operator ruling).
pub(super) fn impossible(form: impl Into<String>) -> LowerError {
    LowerError::Unsupported {
        form: form.into(),
        class: RefusalClass::Impossible,
    }
}

/// A valid feature this crate has not implemented yet.
pub(super) fn not_yet(form: impl Into<String>) -> LowerError {
    LowerError::Unsupported {
        form: form.into(),
        class: RefusalClass::NotYet,
    }
}

/// An internal consistency error, not a feature refusal.
pub(super) fn internal(form: impl Into<String>) -> LowerError {
    LowerError::Unsupported {
        form: form.into(),
        class: RefusalClass::Internal,
    }
}

/// Follow aliases to the type they name.
pub(super) fn resolve(types: &TypeTable, ty: MirType) -> TypeId {
    resolve_id(types, ty.semantic_id())
}

/// Whether a type is the stored decimal `d64`.
pub(crate) fn is_d64(types: &TypeTable, ty: MirType) -> bool {
    matches!(
        types.get(resolve(types, ty)),
        Type::SizedNumeric(Primitive::Int, NumericWidth::D64)
    )
}

/// The family of values a grid reduction or a scan folds over, taken from the
/// MIR term's type: a plain number, or the stored decimal `d64`, whose fold
/// runs over its `i64` mantissa at one scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceValue {
    /// A plain number: a float or an exact integer.
    Number,
    /// The stored decimal `d64`.
    D64,
}

pub(super) fn resolve_id(types: &TypeTable, mut id: TypeId) -> TypeId {
    while let Type::Alias(_, inner) = types.get(id) {
        id = *inner;
    }
    id
}

/// Whether an integer of `scalar` is held in the unsigned carrier: only the
/// 64-bit unsigned type is. A narrower unsigned value is held as the exact
/// signed integer it is, so a difference below zero is the negative number it
/// is in the ether and the store decides what it becomes.
fn is_unsigned(scalar: ScalarType) -> bool {
    scalar == ScalarType::U64
}

fn int_scalar(width: NumericWidth) -> Option<ScalarType> {
    Some(match width {
        NumericWidth::I8 => ScalarType::I8,
        NumericWidth::I16 => ScalarType::I16,
        NumericWidth::I32 => ScalarType::I32,
        NumericWidth::I64 => ScalarType::I64,
        NumericWidth::U8 => ScalarType::U8,
        NumericWidth::U16 => ScalarType::U16,
        NumericWidth::U32 => ScalarType::U32,
        NumericWidth::U64 => ScalarType::U64,
        _ => return None,
    })
}

/// The admitted non-native packed-integer width of an alias-peeled type
/// (`u1`–`u63`, `i2`–`i63` excluding the native widths), as `(bits, signed)`;
/// `None` for every other type. The lane-side mirror of
/// [`radix_mir::non_native_int_width`], so the lowering classifies an element
/// by its semantic type without going through the layout table.
pub(super) fn non_native_width(types: &TypeTable, ty: MirType) -> Option<(u8, bool)> {
    match types.get(resolve(types, ty)) {
        Type::SizedNumeric(Primitive::Int, width) => radix_mir::non_native_int_width(*width),
        Type::Bits(BitsWidth::Width(bits)) if (1..=63).contains(bits) =>
        {
            #[expect(clippy::cast_possible_truncation, reason = "guarded by (1..=63)")]
            Some((*bits as u8, false))
        }
        _ => None,
    }
}

/// The next native KIR scalar of a non-native integer width (prior work ruling):
/// `1..=8 → U8/I8`, `9..=16 → U16/I16`, `17..=32 → U32/I32`,
/// `33..=63 → U64/I64`. The exact K-bit store policy is a store rule, never
/// this fact.
fn non_native_scalar(bits: u8, signed: bool) -> ScalarType {
    match (signed, bits) {
        (true, 1..=8) => ScalarType::I8,
        (true, 9..=16) => ScalarType::I16,
        (true, 17..=32) => ScalarType::I32,
        (true, _) => ScalarType::I64,
        (false, 1..=8) => ScalarType::U8,
        (false, 9..=16) => ScalarType::U16,
        (false, 17..=32) => ScalarType::U32,
        (false, _) => ScalarType::U64,
    }
}

/// Formats represented by their raw encoding in lane slots.
pub(super) fn param_float_format(
    types: &TypeTable,
    ty: MirType,
) -> Option<radix_types::FloatFormat> {
    match types.get(resolve(types, ty)) {
        Type::SizedNumeric(Primitive::Float, NumericWidth::FloatBits(format))
            if matches!(
                (format.is_signed(), format.exp_bits(), format.mant_bits()),
                (false, 8, 0) | (true, 4, 3) | (true, 2, 1)
            ) =>
        {
            Some(*format)
        }
        _ => None,
    }
}

/// The carrier of a scalar slot of type `ty`.
pub(super) fn carrier(types: &TypeTable, ty: MirType) -> Result<Carrier, LowerError> {
    if param_float_format(types, ty).is_some() {
        return Ok(Carrier::UInt);
    }
    let id = resolve(types, ty);
    match types.get(id) {
        Type::SizedNumeric(Primitive::Int, NumericWidth::D64) => Ok(Carrier::D64),
        Type::Primitive(Primitive::Int | Primitive::Signed) => Ok(Carrier::Int),
        // Size-axis coordinates use the language's unsigned 64-bit value
        // representation. Source-level width legality remains enforced by
        // semantic analysis before this MIR boundary.
        Type::Primitive(Primitive::Unsigned) => Ok(Carrier::UInt),
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => {
            if let Some(scalar) = int_scalar(*width) {
                Ok(if is_unsigned(scalar) {
                    Carrier::UInt
                } else {
                    Carrier::Int
                })
            } else if radix_mir::non_native_int_width(*width).is_some() {
                // A non-native width's slot is the exact integer it is (prior work
                // Phase 2): every admitted width fits the signed carrier
                // (u63 tops at 2^63 - 1), and the K-bit store policy applies
                // at the store.
                Ok(Carrier::Int)
            } else {
                Err(not_yet(format!("a slot of integer width {width:?}")))
            }
        }
        Type::SizedNumeric(
            Primitive::Float,
            NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32,
        ) => Ok(Carrier::F32),
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Ok(Carrier::F64),
        // A policy float holds on the carrier of its width, whatever its
        // policy: both evaluate as the bare float, and only a trapping store
        // checks. A half format stays refused as a slot (the store threshold
        // is not carried here).
        Type::PolicyFloat(_, NumericWidth::F32) => Ok(Carrier::F32),
        Type::PolicyFloat(_, NumericWidth::F64) => Ok(Carrier::F64),
        Type::PolicyFloat(policy, width) => Err(not_yet(format!(
            "a slot of a policy float of a half float format ({policy:?}, {width:?})"
        ))),
        Type::Primitive(Primitive::Bool) => Ok(Carrier::Bool),
        Type::Bits(_) => Ok(Carrier::UInt),
        // A generic kernel is specialized to concrete widths before it reaches
        // the lowering, so a vector arriving here as a scalar has a width that
        // is no literal one to four.
        Type::Vector(_, width) => Err(not_yet(format!(
            "a vector slot used as a scalar, or of a width that is not a literal 1 to 4 ({:?})",
            types.get_index(*width)
        ))),
        other => Err(not_yet(format!("a slot of type {other:?}"))),
    }
}

/// The fixed width of a plain integer type: a sized integer or bare `numerus`
/// (an `i64`). A policy word, a decimal and everything else give `None`.
pub(super) fn plain_int_width(types: &TypeTable, ty: MirType) -> Option<NumericWidth> {
    match types.get(resolve(types, ty)) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some(NumericWidth::I64),
        Type::Primitive(Primitive::Unsigned) => Some(NumericWidth::U64),
        Type::SizedNumeric(Primitive::Int, width) if width.integer_range().is_some() => {
            Some(*width)
        }
        _ => None,
    }
}

/// The range a plain or trapping ranged integer type holds: what a trapping store checks.
pub(super) fn plain_int_range(types: &TypeTable, ty: MirType) -> Option<(i128, i128)> {
    match types.get(resolve(types, ty)) {
        Type::RangedInt {
            policy: IntPolicy::Trapping,
            lo,
            hi,
            ..
        } => Some((*lo, *hi)),
        _ => plain_int_width(types, ty)?.integer_range(),
    }
}

/// Policy and static inclusive bounds for a `RangedInt` type.
pub(super) fn ranged_int_spec(
    types: &TypeTable,
    ty: MirType,
) -> Option<(IntPolicy, NumericWidth, i128, i128)> {
    match types.get(resolve(types, ty)) {
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => Some((*policy, *width, *lo, *hi)),
        _ => None,
    }
}

/// Policy and width for a `WitnessRangedInt` type.
pub(super) fn witness_ranged_int_policy(
    types: &TypeTable,
    ty: MirType,
) -> Option<(IntPolicy, NumericWidth)> {
    match types.get(resolve(types, ty)) {
        Type::WitnessRangedInt { policy, width, .. } => Some((*policy, *width)),
        _ => None,
    }
}

/// The narrow scalar a policy word (`saturating` or `wrapping`) of under 64
/// bits is reduced to at a store.
pub(super) fn narrow_policy_scalar(types: &TypeTable, ty: MirType) -> Option<ScalarType> {
    match types.get(resolve(types, ty)) {
        Type::ModularWord(width) | Type::SaturatingWord(width) => match int_scalar(*width)? {
            ScalarType::I64 | ScalarType::U64 => None,
            narrow => Some(narrow),
        },
        _ => None,
    }
}

/// The width in bits of `ty` when it is raw bits (`b8` to `b64`).
pub(super) fn bits_width(types: &TypeTable, ty: MirType) -> Option<u32> {
    match types.get(resolve(types, ty)) {
        Type::Bits(width) => Some(width.bits()),
        _ => None,
    }
}

/// Whether `ty` is the modular word the slot store reduces.
pub(super) fn modular_width(types: &TypeTable, ty: MirType) -> Option<NumericWidth> {
    match types.get(resolve(types, ty)) {
        Type::ModularWord(width) => Some(*width),
        _ => None,
    }
}

/// Whether `ty` is `f32` arithmetic: the type that rounds every operation to
/// binary32. A policy float is the bare float of its width.
pub(super) fn rounds_f32(types: &TypeTable, ty: MirType) -> bool {
    matches!(
        types.get(resolve(types, ty)),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
            | Type::PolicyFloat(_, NumericWidth::F32)
    )
}

/// The KIR 16-bit float format when `ty` is `f16` or `bf16`.
pub(super) fn half_float_format(types: &TypeTable, ty: MirType) -> Option<FloatBits> {
    match types.get(resolve(types, ty)) {
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16) => Some(FloatBits::Half),
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16) => Some(FloatBits::Brain),
        _ => None,
    }
}

/// The native IEEE carrier (`f32` or `f64`) when `ty` matches hardware `Expr::Fma`
/// precision directly without an extra narrowing rounding step. Narrow formats such as
/// `f16`, `bf16`, and parametric floats return `None` so callers fail closed rather
/// than double-rounding through `f32` or `f64`.
pub(super) fn native_fma_carrier(types: &TypeTable, ty: MirType) -> Option<Carrier> {
    match types.get(resolve(types, ty)) {
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
        | Type::PolicyFloat(_, NumericWidth::F32) => Some(Carrier::F32),
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
        | Type::PolicyFloat(_, NumericWidth::F64) => Some(Carrier::F64),
        _ => None,
    }
}

/// The policy and width of a policy-float type (`trapping<f32>`),
/// alias-peeled. `None` means the resolved type is not a policy float. The
/// lane-side mirror of `radix_mir_values::value::policy_float_cell`.
pub(super) fn policy_float(types: &TypeTable, ty: MirType) -> Option<(FloatPolicy, NumericWidth)> {
    match types.get(resolve(types, ty)) {
        Type::PolicyFloat(policy, width) => Some((*policy, *width)),
        _ => None,
    }
}

/// The KIR scalar a policy float of `width` stores through, when the finite
/// store check is exactly the infinity threshold of the carrier (a `f32` or
/// `f64`); a half format checks at its own narrow threshold, so it gives
/// `None` here.
pub(super) fn policy_float_scalar(width: NumericWidth) -> Option<ScalarType> {
    match width {
        NumericWidth::F32 => Some(ScalarType::F32),
        NumericWidth::F64 => Some(ScalarType::F64),
        _ => None,
    }
}

/// The storage of one tensor cell of element type `ty`.
pub(super) fn cell(types: &TypeTable, ty: MirType) -> Result<Cell, LowerError> {
    let id = resolve(types, ty);
    let int = |width: NumericWidth, policy, range| {
        int_scalar(width)
            .map(|scalar| Cell {
                scalar,
                policy,
                carrier: if is_unsigned(scalar) {
                    Carrier::UInt
                } else {
                    Carrier::Int
                },
                range,
            })
            .ok_or_else(|| not_yet(format!("a cell of integer width {width:?}")))
    };
    let store_policy = |policy: IntPolicy| match policy {
        IntPolicy::Trapping => StorePolicy::Trapping,
        IntPolicy::Wrapping => StorePolicy::Wrapping,
        IntPolicy::Saturating => StorePolicy::Saturating,
    };
    match types.get(id) {
        Type::SizedNumeric(Primitive::Int, NumericWidth::D64) => Ok(Cell {
            scalar: ScalarType::I64,
            policy: StorePolicy::Plain,
            carrier: Carrier::D64,
            range: None,
        }),
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            int(NumericWidth::I64, StorePolicy::Plain, None)
        }
        Type::Primitive(Primitive::Unsigned) => int(NumericWidth::U64, StorePolicy::Plain, None),
        Type::SizedNumeric(Primitive::Int, width) => {
            if let Some(scalar) = int_scalar(*width) {
                Ok(Cell {
                    scalar,
                    policy: StorePolicy::Trapping,
                    carrier: if is_unsigned(scalar) {
                        Carrier::UInt
                    } else {
                        Carrier::Int
                    },
                    range: None,
                })
            } else if let Some((bits, signed)) = radix_mir::non_native_int_width(*width) {
                // A non-native scalar (a standalone parameter, or the store
                // policy fact of a cell the semantic layer refused to pack)
                // occupies its next native KIR width (prior work ruling); the exact
                // K-bit range is the store's check, not the carrier's.
                let scalar = non_native_scalar(bits, signed);
                Ok(Cell {
                    carrier: if is_unsigned(scalar) {
                        Carrier::UInt
                    } else {
                        Carrier::Int
                    },
                    scalar,
                    policy: StorePolicy::Trapping,
                    range: None,
                })
            } else {
                Err(not_yet(format!("a cell of integer width {width:?}")))
            }
        }
        Type::ModularWord(width) => int(*width, StorePolicy::Wrapping, None),
        Type::SaturatingWord(width) => int(*width, StorePolicy::Saturating, None),
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => int(*width, store_policy(*policy), Some((*lo, *hi))),
        Type::WitnessRangedInt { policy, width, .. } => int(*width, store_policy(*policy), None),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Ok(Cell {
            scalar: ScalarType::F32,
            policy: StorePolicy::Plain,
            carrier: Carrier::F32,
            range: None,
        }),
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Ok(Cell {
            scalar: ScalarType::F64,
            policy: StorePolicy::Plain,
            carrier: Carrier::F64,
            range: None,
        }),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16) => Ok(Cell {
            scalar: ScalarType::F16,
            policy: StorePolicy::Plain,
            carrier: Carrier::F32,
            range: None,
        }),
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16) => Ok(Cell {
            scalar: ScalarType::Bf16,
            policy: StorePolicy::Plain,
            carrier: Carrier::F32,
            range: None,
        }),
        // A policy-float cell is the storage scalar of its width. Only a
        // trapping cell faults (on a non-finite value); a saturating cell
        // evaluates as the bare float and is the plain store.
        Type::PolicyFloat(policy, width) => {
            let (scalar, carrier) = match width {
                NumericWidth::F32 => (ScalarType::F32, Carrier::F32),
                NumericWidth::F64 => (ScalarType::F64, Carrier::F64),
                NumericWidth::F16 => (ScalarType::F16, Carrier::F32),
                NumericWidth::BF16 => (ScalarType::Bf16, Carrier::F32),
                other => {
                    return Err(not_yet(format!("a cell of float width {other:?}")));
                }
            };
            Ok(Cell {
                scalar,
                policy: match policy {
                    FloatPolicy::Trapping => StorePolicy::Trapping,
                    FloatPolicy::Saturating => StorePolicy::Plain,
                },
                carrier,
                range: None,
            })
        }
        Type::Primitive(Primitive::Bool) => Ok(Cell {
            scalar: ScalarType::Bool,
            policy: StorePolicy::Plain,
            carrier: Carrier::Bool,
            range: None,
        }),
        // Raw bits are the unsigned cell of their width; a stored value is
        // already below `2^width`, so the wrapping store is the plain cast.
        Type::Bits(width) => Ok(Cell {
            scalar: match width.bits() {
                1..=8 => ScalarType::U8,
                9..=16 => ScalarType::U16,
                17..=32 => ScalarType::U32,
                _ => ScalarType::U64,
            },
            policy: StorePolicy::Wrapping,
            carrier: Carrier::UInt,
            range: None,
        }),
        other => Err(not_yet(format!("a cell of type {other:?}"))),
    }
}

/// A register vector: `width` lanes of the scalar type `element`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct VectorShape {
    /// The lane type.
    pub element: MirType,
    /// The lane count, one to four.
    pub width: u8,
}

/// The shape of `ty` when it is a register vector of a literal width.
pub(super) fn vector_shape(types: &TypeTable, ty: MirType) -> Option<VectorShape> {
    match types.get(resolve(types, ty)) {
        Type::Vector(element, width) => {
            let width = radix_mir::vector_width::literal_vector_width(*width, types)?;
            (1..=4).contains(&width).then_some(VectorShape {
                element: MirType::semantic(*element),
                width,
            })
        }
        _ => None,
    }
}

/// A vector cell of a tensor is packed at `width × lane bytes` (f32×3 is
/// 12 bytes); storage stride is distinct from register ABI alignment.
/// Any other vector width or lane type remains fail-closed by name.
pub(super) fn vector_cell(types: &TypeTable, shape: VectorShape) -> Result<Cell, LowerError> {
    if non_native_width(types, shape.element).is_some() {
        return Err(not_yet(
            "a tensor of vectors of a non-native integer width (packing is a scalar-element fact)",
        ));
    }
    let cell = cell(types, shape.element)?;
    if !matches!(shape.width, 2..=4) || (shape.width == 3 && cell.scalar.size_bytes() != 4) {
        return Err(not_yet(format!(
            "a tensor of {}-lane vectors requires a supported packed device stride (width 3 requires four-byte lanes)",
            shape.width
        )));
    }
    Ok(cell)
}

/// The element type of a tensor type, if `ty` is a tensor.
pub(super) fn tensor_element(context: &MirValidationContext<'_>, ty: MirType) -> Option<MirType> {
    let types = context.types.as_table();
    match types.get(resolve(types, ty)) {
        Type::Tensor(element, _) => Some(MirType::semantic(*element)),
        _ => None,
    }
}
