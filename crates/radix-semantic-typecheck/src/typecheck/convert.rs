//! Typechecking for explicit runtime conversions, static ascriptions, and dereferences.
//!
//! `expr.rs` delegates authored `Conversion`, `Verte`, and `Deref` HIR forms here.
//! This module owns conversion dispatch, cross-family refusals, recovery/channel
//! checks, and target-shaped constructor checks. Specialized bit, character,
//! ordinal, stream, and integer-constant rules live in `bits.rs`,
//! `littera_conversio.rs`, `ordo_conversio.rs`, `sermo_route.rs`, and
//! `integer_range.rs`. Registry enrollment belongs to the resolver and HIR
//! lowering; implicit stores belong to `store.rs`, not this explicit-conversion
//! dispatcher. Shared list-to-tensor admission lives in `lista_tensor_conversio`.
//!
//! Callers supply mutable HIR from the checker's analysis, with resolved
//! definitions and declared types; operand expression types need not be filled
//! yet. All type/index IDs and hint symbols must use the checker's `TypeTable`
//! and interner. Alias and substitution chains must be acyclic. Declaration
//! tables, conversion rows, and the active function/local/trap error sink must
//! already describe the enclosing context; these methods do not establish it.
//!
//! Entry points return a table-local `TypeId`; `expr.rs` records the enclosing
//! expression's type. Checking can annotate or rewrite children, intern types,
//! bind type/index holes, accumulate trap members, and append diagnostics. A
//! conversion's `route` is reset and then records a selected ordinal builtin or
//! registered function; `None` leaves scalar/structural lowering to consumers,
//! not necessarily an error. Stream failure adaptation can also set the
//! expression-scoped `pending_conversion` scratch slot; it is not a durable
//! side table. Shape-witness conversions may rewrite the HIR target itself.
//!
//! A successful type-target `↦` retains the resolved written target identity,
//! including applied aliases, rather than joining source and default types.
//! Ordinary inline defaults have the target type; a padded list-to-tensor
//! snapshot instead checks its default as an element fill. Range-operand
//! conversions return the range or its bound type. `∷` checks a static fact or
//! construction, not the runtime parsing/narrowing contract of `↦`.
//!
//! Refusals append structured diagnostics and recover with the error type or
//! retain a target type to limit cascades. A non-error return alone is not proof
//! of admission: callers must inspect accumulated diagnostics. Mutations are
//! not transactionally rolled back, except for the nominal-refinement trial.
//! These checks perform no file I/O, process execution, or runtime conversion.
//! Finalization in `finalize.rs` resolves checker facts back into HIR; later
//! analyses qualify it for HIR consumers or `radix-mir-lower`. Byte layout,
//! dynamic lengths, and actual conversion failures remain downstream work.

use super::store::StoreSite;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::HirStoreKind;

use crate::lista_tensor_conversio::{
    ListaToTensorError, RectangularListaLiteralError, analyze_rectangular_lista_literal,
    ensure_lista_numerus_type, flat_literal_adopts_tensor_element, literal_item_adopts_element,
    padded_literal_facts, resolve_bounded_lista_padded_shape, validate_lista_to_tensor_source,
};

/// Static ascription (`∷`) and target-shaped construction.
mod ascribe;
/// Bytes-family and register-bridge conversions.
mod bytes;
/// Conversion failure-channel propagation.
mod channel;
/// Collection, tensor, and rectangular-literal conversions.
mod collection;
/// Compact domain-indexed scalar field view conversions (`#4442`).
mod field;

// Stable refusal labels owned by this module. Diagnostics carry an `issue`
// argument for locale rendering and structured assertions; delegated checks
// can also report labels owned by their respective modules.
// The conversion `via` hints are integer-family machinery: radix text parse
// (hex/bin/oct) and endian unpack (be/le) reject decimal targets and sources
// with these named teaching issues instead of a generic mismatch.
// A float or decimal does not become an integer bare; the rounding mode is
// named (`via floor|ceil|half_even|trunc`).

/// Scalar classification for byte refusals and failure-channel predicates.
///
/// `Bytes` includes the primitive and `lista<b8>`; bounded byte carriers are
/// admitted or reclassified by individual rows, not by this enum alone.
/// Non-byte scalar pairings generally reach the fallback after earlier checks.
enum PrimitiveConversionFamily {
    Number,
    Float,
    Bivalens,
    Text,
    Ascii,
    Bytes,
    Regex,
    /// No scalar family: collections, nominals, parameters — the byte rows
    /// do not judge it.
    Other,
}

/// The collection family a type belongs to for the cross-collection rows;
/// `name` gives the diagnostic spelling (the Latin keyword).
#[derive(Copy, Clone, PartialEq, Eq)]
enum CollectionConversionFamily {
    Array,
    Set,
    Map,
    Tensor,
    Cursor,
    Promissum,
}

impl CollectionConversionFamily {
    /// The diagnostic argument spelling of this family (the source keyword,
    /// not the internal name).
    fn name(self) -> &'static str {
        match self {
            Self::Array => "lista",
            Self::Set => "copia",
            Self::Map => "tabula",
            Self::Tensor => "tensor",
            Self::Cursor => "cursor",
            Self::Promissum => "promissum",
        }
    }
}

/// The issue name for a flat `lista ↦ tensor` refusal, or `None` when the
/// error is not this pass's to report (`NonListSource` means the pair never
/// entered the row and checking continues elsewhere).
fn list_to_tensor_issue(error: ListaToTensorError) -> Option<radix_diagnostics::DiagnosticId> {
    match error {
        ListaToTensorError::NonListSource => None,
        ListaToTensorError::NestedList => Some(radix_diagnostics::DiagnosticId::ListToTensorNested),
        ListaToTensorError::ElementMismatch => {
            Some(radix_diagnostics::DiagnosticId::ListToTensorElementMismatch)
        }
        ListaToTensorError::NonNumericElement => {
            Some(radix_diagnostics::DiagnosticId::ListToTensorNotNumeric)
        }
        ListaToTensorError::CapacityMismatch => {
            Some(radix_diagnostics::DiagnosticId::ListToTensorCapacityMismatch)
        }
    }
}

/// Byte width an endian `via be|le` row reads or writes for one scalar of
/// this type: the 2/4/8-byte integer and float widths (the half floats are
/// two bytes) and nothing else (an 8-bit value has no byte order; an unsized
/// number, a policy float and a non-native packed width have no exact row).
fn endian_read_width_bytes(ty: &Type) -> Option<usize> {
    match ty {
        Type::SizedNumeric(Primitive::Int, NumericWidth::I16 | NumericWidth::U16)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F16 | NumericWidth::BF16) => Some(2),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::U32)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Some(4),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I64 | NumericWidth::U64)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some(8),
        // Remaining widths and every other variant have no endian row;
        Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::Array(_)
        | Type::BoundedArray { .. }
        | Type::RangedArray { .. }
        | Type::Queue(_)
        | Type::BoundedQueue { .. }
        | Type::Stack(_)
        | Type::BoundedStack { .. }
        | Type::Heap { .. }
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
        | Type::Map(_, _)
        | Type::Ledger(_, _)
        | Type::Record(_)
        | Type::Set(_)
        | Type::Promise(_)
        | Type::PromiseFailable(_, _)
        | Type::Cursor(_)
        | Type::AsyncCursor(_, _)
        | Type::Tensor(_, _)
        | Type::Vector(_, _)
        | Type::Matrix(_, _)
        | Type::Sparse(_, _)
        | Type::Atomic(_)
        | Type::Range(_, _)
        | Type::SizedNumeric(_, _)
        | Type::Bits(_)
        | Type::Pages { .. }
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SizedInstant(_)
        | Type::Option(_)
        | Type::Ref(_, _)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Alias(_, _)
        | Type::Func(_)
        | Type::Param(_)
        | Type::Applied(_, _)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Union(_)
        | Type::Intersection(_)
        | Type::Tuple(_)
        | Type::Rational
        | Type::Error
        | Type::SymbolicFloat { .. }
        | Type::Complex(_)
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. }
        | Type::Space(_)
        | Type::Point(_)
        | Type::Field { .. } => None,
    }
}

/// Check the known length constraints for an endian scalar read. A window
/// describes the exact live length, while a carrier capacity is only a bound.
pub(super) fn endian_read_length_issue(
    need: usize,
    window: Option<usize>,
    capacity: Option<usize>,
) -> Option<radix_diagnostics::DiagnosticId> {
    match window {
        Some(got) if got != need => Some(radix_diagnostics::DiagnosticId::BytesEndianWidthMismatch),
        _ if capacity.is_some_and(|capacity| capacity < need) => {
            Some(radix_diagnostics::DiagnosticId::BytesEndianWidthMismatch)
        }
        _ => None,
    }
}

/// Judge a scalar endian read using the same length rules for integer and
/// floating-point targets. Unsized integers accept every live byte length.
pub(super) fn endian_scalar_read_issue(
    has_endian: bool,
    unsized_integer: bool,
    width: Option<usize>,
    window: Option<usize>,
    capacity: Option<usize>,
    unspecified_issue: radix_diagnostics::DiagnosticId,
) -> Option<radix_diagnostics::DiagnosticId> {
    if !has_endian {
        return Some(unspecified_issue);
    }
    if unsized_integer {
        return None;
    }
    match width {
        Some(need) => endian_read_length_issue(need, window, capacity),
        None => Some(unspecified_issue),
    }
}

/// Byte width of one element of an `octeti ↦ tensor<E, [..]> via be|le`
/// reinterpretation: the scalar endian row's widths plus the one-byte kinds.
fn bytes_tensor_element_width_bytes(ty: &Type) -> Option<usize> {
    match ty {
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8 | NumericWidth::U8) => Some(1),
        other => endian_read_width_bytes(other),
    }
}

/// Byte width of one numeric list element in the direct bytes bridge. Unlike
/// scalar endian conversions, the one-byte integer types are included: their
/// representation has no byte-order choice. The half floats keep no list row
/// (their exact bit codecs serve the scalar, register and tensor rows only).
fn bytes_list_element_width_bytes(ty: &Type) -> Option<usize> {
    match ty {
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8 | NumericWidth::U8) => Some(1),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16 | NumericWidth::BF16) => None,
        other => bytes_tensor_element_width_bytes(other),
    }
}

/// The value of a syntactic integer literal, folded through a leading minus,
/// or `None` for any other expression shape. Used only to prove a constant
/// fits (or cannot fit) a target at typecheck; it is not general constant
/// folding.
pub fn static_integer_magnitude(source: &HirExpression) -> Option<i128> {
    match &source.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(i128::from(*value)),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(-i128::from(*value)),
            _ => None,
        },
        _ => None,
    }
}

/// The value of a syntactic float literal (decimal or text form), folded
/// through a leading minus, or `None` for any other expression shape.
/// Infinite and NaN literals reach the caller as values, not `None`.
pub fn static_float_magnitude(source: &HirExpression) -> Option<f64> {
    match &source.kind {
        HirExpressionKind::Literal(HirLiteral::Infinity) => Some(f64::INFINITY),
        HirExpressionKind::Literal(HirLiteral::NaN) => Some(f64::NAN),
        HirExpressionKind::Literal(
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
        ) => Some(*value),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Infinity) => Some(f64::NEG_INFINITY),
            HirExpressionKind::Literal(HirLiteral::NaN) => Some(f64::NAN),
            HirExpressionKind::Literal(
                HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
            ) => Some(-*value),
            _ => None,
        },
        _ => None,
    }
}

/// One arithmetic widening family for scalar `∷` ascription facts.
///
/// Ranks order widening within one signedness/policy family, not across all
/// numeric types. `Float { rank: None }` represents a policy float whose width
/// has no widening proof here; bare `bf16` is not classified by `numeric_fact`.
#[derive(Copy, Clone, PartialEq, Eq)]
enum NumericFactFamily {
    /// Trapping signed integers, ranked by width.
    SignedInt {
        /// Bit width, or no proof for a symbolic width.
        rank: Option<u16>,
    },
    /// Trapping unsigned integers; widening to signed needs a strictly higher rank.
    UnsignedInt {
        /// Bit width, or no proof for a symbolic width.
        rank: Option<u16>,
    },
    /// Unsigned wrapping words, kept separate from trapping values for `∷`.
    Modular {
        /// Unsigned carrier rank, independent of the trapping family's policy.
        rank: u16,
    },
    /// Signed wrapping words, with the same width ordering as signed integers.
    ModularSigned {
        /// Signed carrier rank; the enclosing family records wrapping behavior.
        rank: u16,
    },
    /// Signed saturating words; equal width does not imply another policy's family.
    SaturatingSigned {
        /// Signed carrier rank; the enclosing family records saturating behavior.
        rank: u16,
    },
    /// Unsigned saturating words, widened only within this family by `admits`.
    SaturatingUnsigned {
        /// Unsigned carrier rank; the enclosing family records saturating behavior.
        rank: u16,
    },
    /// Floating point; `rank` is `None` for `bf16`, which carries no
    /// exactness proof here.
    Float {
        /// F16/F32/F64 ranks are 0/1/2; `None` supplies no widening proof.
        rank: Option<u8>,
    },
    /// Scaled decimal (`d64`): exact digits, its own family.
    Decimal,
    /// The unbounded `inf` integer: no rank, no range. Every bounded trapping
    /// width flows into it; it flows into nothing bounded.
    Unbounded,
}

impl NumericFactFamily {
    /// Whether every value of the integer-like family `self` converts into
    /// the trapping integer family `other` without a range check failing.
    fn integer_flows_into(self, other: Self) -> bool {
        // Every integer family, words included, converts into `inf` exactly;
        // `inf` converts into `inf` unchanged.
        if other == Self::Unbounded {
            return !matches!(self, Self::Float { .. } | Self::Decimal);
        }
        let (signed_from, rank_from) = match self {
            Self::SignedInt { rank: Some(rank) }
            | Self::ModularSigned { rank }
            | Self::SaturatingSigned { rank } => (true, rank),
            Self::UnsignedInt { rank: Some(rank) }
            | Self::Modular { rank }
            | Self::SaturatingUnsigned { rank } => (false, rank),
            // Rank-less integer families carry no widening proof; float,
            // decimal, and `inf` are not integer families at all.
            Self::SignedInt { rank: None }
            | Self::UnsignedInt { rank: None }
            | Self::Float { .. }
            | Self::Decimal
            | Self::Unbounded => return false,
        };
        match other {
            Self::SignedInt { rank: Some(rank) } => {
                if signed_from {
                    rank_from <= rank
                } else {
                    rank_from < rank
                }
            }
            Self::UnsignedInt { rank: Some(rank) } => !signed_from && rank_from <= rank,
            // Every family pairing is enumerated so a newly added family
            // cannot silently inherit the refusal.
            Self::SignedInt { rank: None } | Self::UnsignedInt { rank: None } => false,
            Self::Modular { .. }
            | Self::ModularSigned { .. }
            | Self::SaturatingSigned { .. }
            | Self::SaturatingUnsigned { .. }
            | Self::Float { .. }
            | Self::Decimal
            // Handled by the early `other == Unbounded` return; kept
            // exhaustive.
            | Self::Unbounded => false,
        }
    }

    /// Whether a value of `self` flows into `other` unchanged.
    fn admits(self, other: Self) -> bool {
        match (self, other) {
            (Self::SignedInt { rank: a }, Self::SignedInt { rank: b })
            | (Self::UnsignedInt { rank: a }, Self::UnsignedInt { rank: b }) => {
                matches!((a, b), (Some(x), Some(y)) if x <= y)
            }
            (Self::Modular { rank: a }, Self::Modular { rank: b })
            | (Self::ModularSigned { rank: a }, Self::ModularSigned { rank: b })
            | (Self::SaturatingSigned { rank: a }, Self::SaturatingSigned { rank: b })
            | (Self::SaturatingUnsigned { rank: a }, Self::SaturatingUnsigned { rank: b }) => {
                a <= b
            }
            (Self::Decimal, Self::Decimal)
            | (
                Self::Unbounded | Self::SignedInt { .. } | Self::UnsignedInt { .. },
                Self::Unbounded,
            ) => true,
            (Self::Float { rank: a }, Self::Float { rank: b }) => {
                matches!((a, b), (Some(x), Some(y)) if x <= y)
            }
            // Every cross-family pairing refuses, enumerated pair by pair so a
            // newly added family cannot silently inherit a verdict here.
            (
                Self::SignedInt { .. },
                Self::UnsignedInt { .. }
                | Self::Modular { .. }
                | Self::ModularSigned { .. }
                | Self::SaturatingSigned { .. }
                | Self::SaturatingUnsigned { .. }
                | Self::Float { .. }
                | Self::Decimal,
            )
            | (
                Self::UnsignedInt { .. },
                Self::SignedInt { .. }
                | Self::Modular { .. }
                | Self::ModularSigned { .. }
                | Self::SaturatingSigned { .. }
                | Self::SaturatingUnsigned { .. }
                | Self::Float { .. }
                | Self::Decimal,
            )
            | (
                Self::Modular { .. },
                Self::SignedInt { .. }
                | Self::UnsignedInt { .. }
                | Self::ModularSigned { .. }
                | Self::SaturatingSigned { .. }
                | Self::SaturatingUnsigned { .. }
                | Self::Float { .. }
                | Self::Decimal
                | Self::Unbounded,
            )
            | (
                Self::ModularSigned { .. },
                Self::SignedInt { .. }
                | Self::UnsignedInt { .. }
                | Self::Modular { .. }
                | Self::SaturatingSigned { .. }
                | Self::SaturatingUnsigned { .. }
                | Self::Float { .. }
                | Self::Decimal
                | Self::Unbounded,
            )
            | (
                Self::SaturatingSigned { .. },
                Self::SignedInt { .. }
                | Self::UnsignedInt { .. }
                | Self::Modular { .. }
                | Self::ModularSigned { .. }
                | Self::SaturatingUnsigned { .. }
                | Self::Float { .. }
                | Self::Decimal
                | Self::Unbounded,
            )
            | (
                Self::SaturatingUnsigned { .. },
                Self::SignedInt { .. }
                | Self::UnsignedInt { .. }
                | Self::Modular { .. }
                | Self::ModularSigned { .. }
                | Self::SaturatingSigned { .. }
                | Self::Float { .. }
                | Self::Decimal
                | Self::Unbounded,
            )
            | (
                Self::Float { .. },
                Self::SignedInt { .. }
                | Self::UnsignedInt { .. }
                | Self::Modular { .. }
                | Self::ModularSigned { .. }
                | Self::SaturatingSigned { .. }
                | Self::SaturatingUnsigned { .. }
                | Self::Decimal
                | Self::Unbounded,
            )
            | (
                Self::Decimal,
                Self::SignedInt { .. }
                | Self::UnsignedInt { .. }
                | Self::Modular { .. }
                | Self::ModularSigned { .. }
                | Self::SaturatingSigned { .. }
                | Self::SaturatingUnsigned { .. }
                | Self::Float { .. }
                | Self::Unbounded,
            )
            | (
                Self::Unbounded,
                Self::SignedInt { .. }
                | Self::UnsignedInt { .. }
                | Self::Modular { .. }
                | Self::ModularSigned { .. }
                | Self::SaturatingSigned { .. }
                | Self::SaturatingUnsigned { .. }
                | Self::Float { .. }
                | Self::Decimal,
            ) => false,
        }
    }
}

/// Lossless-widening rank of a signed integer width (`i2`..`signed[65535]` by bit width);
/// `None` for every other width.
fn signed_width_rank(width: NumericWidth) -> Option<u16> {
    width
        .is_signed_int()
        .then(|| width.int_bit_width())
        .flatten()
}

/// Lossless-widening rank of an unsigned integer width (`u1`..`unsigned[65535]` by bit width);
/// `None` for every other width.
fn unsigned_width_rank(width: NumericWidth) -> Option<u16> {
    width
        .is_unsigned_int()
        .then(|| width.int_bit_width())
        .flatten()
}

/// Lossless-widening rank of a float width (`f16 < f32 < f64`); `None` for
/// `bf16`, which has no exactness proof here, and every other width.
fn float_width_rank(width: NumericWidth) -> Option<u8> {
    match width {
        NumericWidth::F16 => Some(0),
        NumericWidth::F32 => Some(1),
        NumericWidth::F64 => Some(2),
        // Bare `bf16` has no exactness proof here; every non-canonical float,
        // integer, decimal, and unbounded width is not a ranked float either.
        NumericWidth::BF16
        | NumericWidth::I8
        | NumericWidth::I16
        | NumericWidth::I32
        | NumericWidth::I64
        | NumericWidth::SignedBits(_)
        | NumericWidth::U8
        | NumericWidth::U16
        | NumericWidth::U32
        | NumericWidth::U64
        | NumericWidth::UnsignedBits(_)
        | NumericWidth::D64
        | NumericWidth::Inf
        | NumericWidth::FloatBits(_)
        | NumericWidth::DecimalBits(_) => None,
    }
}

/// A scalar numeric type as the `∷` proof law sees it: widening family plus
/// the carrier width for the literal-holds clause.
struct NumericFact {
    /// Signedness, overflow policy, or real-number family used for widening.
    family: NumericFactFamily,
    /// Explicit carrier width for literal checks; `None` for unsized primitives.
    /// Their family rank still represents the default 64-bit carrier.
    width: Option<NumericWidth>,
}

/// Classify supported scalar numerics for ascription and numeric-failure checks.
///
/// `None` means no fact is available, not necessarily a non-numeric type: bare
/// `bf16` also returns `None` because `float_width_rank` excludes it. Policy
/// floats retain an explicit width even when their float rank is absent. Integer
/// policy words keep distinct families; ranged cells use their width and policy,
/// leaving interval containment to the caller.
fn numeric_fact(ty: &Type) -> Option<NumericFact> {
    let fact = |family| NumericFact {
        family,
        width: None,
    };
    match ty {
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            Some(fact(NumericFactFamily::SignedInt { rank: Some(64) }))
        }
        Type::Primitive(Primitive::Unsigned) => {
            Some(fact(NumericFactFamily::UnsignedInt { rank: Some(64) }))
        }
        Type::Primitive(Primitive::Float) => Some(fact(NumericFactFamily::Float { rank: Some(2) })),
        Type::Primitive(Primitive::Decimal) => Some(NumericFact {
            family: NumericFactFamily::Decimal,
            width: Some(NumericWidth::D64),
        }),
        Type::SizedNumeric(_, width) => {
            let family = if width.is_unbounded() {
                NumericFactFamily::Unbounded
            } else if let Some(rank) = signed_width_rank(*width) {
                NumericFactFamily::SignedInt { rank: Some(rank) }
            } else if let Some(rank) = unsigned_width_rank(*width) {
                NumericFactFamily::UnsignedInt { rank: Some(rank) }
            } else if width.is_decimal() {
                NumericFactFamily::Decimal
            } else {
                float_width_rank(*width)
                    .map(|rank| NumericFactFamily::Float { rank: Some(rank) })?
            };
            Some(NumericFact {
                family,
                width: Some(*width),
            })
        }
        Type::ModularWord(width) => {
            let family = if let Some(rank) = signed_width_rank(*width) {
                NumericFactFamily::ModularSigned { rank }
            } else {
                NumericFactFamily::Modular {
                    rank: unsigned_width_rank(*width)?,
                }
            };
            Some(NumericFact {
                family,
                width: Some(*width),
            })
        }
        Type::SaturatingWord(width) => {
            let family = if let Some(rank) = signed_width_rank(*width) {
                NumericFactFamily::SaturatingSigned { rank }
            } else {
                NumericFactFamily::SaturatingUnsigned {
                    rank: unsigned_width_rank(*width)?,
                }
            };
            Some(NumericFact {
                family,
                width: Some(*width),
            })
        }
        // A ranged cell is a value of its width in its policy's family; the
        // range itself is judged where a value is stored into it.
        Type::RangedInt { policy, width, .. } => {
            let family = match policy {
                radix_types::IntPolicy::Trapping => {
                    if let Some(rank) = signed_width_rank(*width) {
                        NumericFactFamily::SignedInt { rank: Some(rank) }
                    } else {
                        NumericFactFamily::UnsignedInt {
                            rank: Some(unsigned_width_rank(*width)?),
                        }
                    }
                }
                radix_types::IntPolicy::Wrapping => {
                    if let Some(rank) = signed_width_rank(*width) {
                        NumericFactFamily::ModularSigned { rank }
                    } else {
                        NumericFactFamily::Modular {
                            rank: unsigned_width_rank(*width)?,
                        }
                    }
                }
                radix_types::IntPolicy::Saturating => {
                    if let Some(rank) = signed_width_rank(*width) {
                        NumericFactFamily::SaturatingSigned { rank }
                    } else {
                        NumericFactFamily::SaturatingUnsigned {
                            rank: unsigned_width_rank(*width)?,
                        }
                    }
                }
            };
            Some(NumericFact {
                family,
                width: Some(*width),
            })
        }
        // A conversion into or out of a float cell is the conversion of the
        // bare float of its width, so the cell is that float here.
        Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } => Some(NumericFact {
            family: NumericFactFamily::Float {
                rank: float_width_rank(*width),
            },
            width: Some(*width),
        }),
        Type::SymbolicSigned { .. } => Some(fact(NumericFactFamily::SignedInt { rank: None })),
        Type::SymbolicUnsigned { .. } => Some(fact(NumericFactFamily::UnsignedInt { rank: None })),
        Type::SymbolicFloat { .. } => Some(NumericFact {
            family: NumericFactFamily::Float { rank: None },
            width: None,
        }),
        // No scalar fact: structured, nominal, and symbolic non-numeric
        // carriers are judged by their own conversion rows.
        Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::Array(_)
        | Type::BoundedArray { .. }
        | Type::RangedArray { .. }
        | Type::Queue(_)
        | Type::BoundedQueue { .. }
        | Type::Stack(_)
        | Type::BoundedStack { .. }
        | Type::Heap { .. }
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
        | Type::Map(_, _)
        | Type::Ledger(_, _)
        | Type::Record(_)
        | Type::Set(_)
        | Type::Promise(_)
        | Type::PromiseFailable(_, _)
        | Type::Cursor(_)
        | Type::AsyncCursor(_, _)
        | Type::Tensor(_, _)
        | Type::Vector(_, _)
        | Type::Matrix(_, _)
        | Type::Sparse(_, _)
        | Type::Atomic(_)
        | Type::Range(_, _)
        | Type::Bits(_)
        | Type::Pages { .. }
        | Type::WitnessRangedInt { .. }
        | Type::SizedInstant(_)
        | Type::Option(_)
        | Type::Ref(_, _)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Alias(_, _)
        | Type::Func(_)
        | Type::Param(_)
        | Type::Applied(_, _)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Union(_)
        | Type::Intersection(_)
        | Type::Tuple(_)
        | Type::Rational
        | Type::Error
        | Type::Complex(_)
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. }
        | Type::Space(_)
        | Type::Point(_)
        | Type::Field { .. } => None,
    }
}

/// Inclusive value range an integer-family width holds; `None` for
/// non-integer widths.
fn integer_width_range(width: NumericWidth) -> Option<(i128, i128)> {
    width.integer_range()
}

/// Whether a float rounded by the `via` mode lies in `lo..=hi`, decided in
/// the exact `i128` domain: converting the bounds to `f64` rounds up for the
/// 64-bit widths (2^63, 2^64), so compare the rounded value after checked
/// integer conversion instead. NaN and infinities never fit. `mode` is the
/// named rounding (`floor`, `ceil`, `half_even`, `trunc`); no hint rounds toward
/// zero, as the runner does.
fn float_rounding_fits(value: f64, mode: Option<&str>, (lo, hi): (i128, i128)) -> bool {
    let rounded = match mode {
        Some("floor") => value.floor(),
        Some("ceil") => value.ceil(),
        Some("half_even") => value.round_ties_even(),
        _ => value.trunc(),
    };
    if !rounded.is_finite() {
        return false;
    }
    let Some(integer) = radix_types::Magnus::from_f64(rounded)
        .ok()
        .and_then(|value| value.to_i128())
    else {
        return false;
    };
    (lo..=hi).contains(&integer)
}

/// Test the literal-holds rule for f64/f32 widths.
///
/// F64 accepts the supplied value unchanged, including non-finite values; F32
/// requires a finite value below its overflow midpoint in magnitude. F16, BF16,
/// and non-float widths return `false`. This is a representability predicate,
/// not an exactness test or a replacement for literal-range diagnostics.
fn float_width_holds(width: NumericWidth, value: f64) -> bool {
    match width {
        NumericWidth::F64 => true,
        NumericWidth::F32 => {
            // The exact overflow midpoint between the largest finite f32 and
            // infinity; values below it round to a finite f32.
            let overflow_midpoint = 2.0_f64.powi(128) - 2.0_f64.powi(103);
            value.is_finite() && value.abs() < overflow_midpoint
        }
        // Only f64 and f32 hold literals through this rule; every other
        // width is enumerated so a new width cannot silently pass.
        NumericWidth::I8
        | NumericWidth::I16
        | NumericWidth::I32
        | NumericWidth::I64
        | NumericWidth::SignedBits(_)
        | NumericWidth::U8
        | NumericWidth::U16
        | NumericWidth::U32
        | NumericWidth::U64
        | NumericWidth::UnsignedBits(_)
        | NumericWidth::F16
        | NumericWidth::BF16
        | NumericWidth::D64
        | NumericWidth::Inf
        | NumericWidth::FloatBits(_)
        | NumericWidth::DecimalBits(_) => false,
    }
}

/// Select the rounding row verdict after source and target classification.
/// A recognized hint on any other pairing is refused, while a real-to-integer
/// conversion requires one. Other hints are handled by their own rows.
pub(super) fn rounding_conversion_issue(
    from_real: bool,
    to_integer: bool,
    has_rounding_hint: bool,
) -> Option<radix_diagnostics::DiagnosticId> {
    match (from_real && to_integer, has_rounding_hint) {
        (true, false) => Some(radix_diagnostics::DiagnosticId::FloatToIntegerRequiresRounding),
        (false, true) => Some(radix_diagnostics::DiagnosticId::ConversionViaUnknownHint),
        _ => None,
    }
}

/// Select the first radix or endian refusal for a decimal target. Other
/// hints are left to their own conversion rows.
pub(super) fn decimal_target_policy_issue<'a>(
    is_decimal_target: bool,
    hints: impl IntoIterator<Item = &'a str>,
) -> Option<radix_diagnostics::DiagnosticId> {
    if !is_decimal_target {
        return None;
    }
    hints.into_iter().find_map(|hint| match hint {
        "hex" | "bin" | "oct" => Some(radix_diagnostics::DiagnosticId::DecimalRadixHintRejected),
        "be" | "le" => Some(radix_diagnostics::DiagnosticId::DecimalEndiannessHintRejected),
        _ => None,
    })
}

/// Select the first ASCII digit-packing radix from conversion policy words.
/// Unrelated policy words do not select a radix.
pub(super) fn ascii_format_policy_radix<'a>(
    hints: impl IntoIterator<Item = &'a str>,
) -> Option<u32> {
    hints.into_iter().find_map(|hint| match hint {
        "hex" => Some(16),
        "bin" => Some(2),
        "oct" => Some(8),
        _ => None,
    })
}

/// Check the literal-dependent part of a bounded ASCII radix pack. The
/// caller handles recovery and resolves the capacity before calling this. A
/// supplied radix must be at least two. A non-literal source or capacity has
/// no static width verdict; a negative literal is refused regardless of capacity.
pub(super) fn ascii_format_pack_const_issue(
    types: &TypeTable,
    source: &HirExpression,
    capacity: radix_types::IndexId,
    radix: Option<u32>,
) -> Option<radix_diagnostics::DiagnosticId> {
    let value = static_integer_magnitude(source)?;
    if value < 0 {
        return Some(radix_diagnostics::DiagnosticId::AsciiPackNegativeSource);
    }
    let IndexExpr::Literal(width) = types.get_index(capacity) else {
        return None;
    };
    let digits = ascii_pack_digit_count(value.unsigned_abs(), radix?);
    (digits > *width).then_some(radix_diagnostics::DiagnosticId::AsciiPackWidthOverflow)
}

/// Count digits needed to write `value` in `radix` (zero takes one digit).
///
/// The caller must supply a radix of at least two; current callers use 2, 8,
/// or 16 from `ascii_format_radix`. Zero would divide by zero for nonzero
/// values, and one would prevent the loop from making progress.
fn ascii_pack_digit_count(value: u128, radix: u32) -> u64 {
    if value == 0 {
        return 1;
    }
    let mut remaining = value;
    let mut digits = 0u64;
    while remaining > 0 {
        remaining /= u128::from(radix);
        digits += 1;
    }
    digits
}

/// Count a syntactic literal-bounded range index after conversion to `usize`.
///
/// Inclusive ends are incremented with checked arithmetic; reversed ranges,
/// negative/unrepresentable bounds, overflow, or non-literal bounds yield
/// `None`. The indexed base's bounds and actual live length are not checked.
fn static_exclusive_range_len(index: &HirExpression) -> Option<usize> {
    let HirExpressionKind::Range {
        start, end, kind, ..
    } = &index.kind
    else {
        return None;
    };
    let HirExpressionKind::Literal(HirLiteral::Int(start)) = start.kind else {
        return None;
    };
    let HirExpressionKind::Literal(HirLiteral::Int(end)) = end.kind else {
        return None;
    };
    let start = usize::try_from(start).ok()?;
    let end = usize::try_from(end).ok()?;
    let end = match kind {
        radix_hir::HirRangeKind::Exclusive => end,
        radix_hir::HirRangeKind::Inclusive => end.checked_add(1)?,
    };
    end.checked_sub(start)
}

/// The issue name for one rectangular-literal refusal. Two errors of the
/// shared analyzer (an absent leaf type, an element mismatch) share the
/// element-mismatch issue: both mean the literal's elements are not the
/// target element's.
fn rectangular_list_literal_issue(
    error: RectangularListaLiteralError,
) -> radix_diagnostics::DiagnosticId {
    match error {
        RectangularListaLiteralError::NonNestedLiteral => {
            radix_diagnostics::DiagnosticId::ListToTensorNested
        }
        RectangularListaLiteralError::NonLiteralTarget => {
            radix_diagnostics::DiagnosticId::RectangularListLiteralTarget
        }
        RectangularListaLiteralError::Ragged => {
            radix_diagnostics::DiagnosticId::RectangularListLiteralRagged
        }
        RectangularListaLiteralError::RowLengthMismatch => {
            radix_diagnostics::DiagnosticId::RectangularListLiteralRowLength
        }
        RectangularListaLiteralError::ShapeMismatch => {
            radix_diagnostics::DiagnosticId::RectangularListLiteralShape
        }
        RectangularListaLiteralError::Spread => {
            radix_diagnostics::DiagnosticId::RectangularListLiteralSpread
        }
        RectangularListaLiteralError::NonLiteralLeaf => {
            radix_diagnostics::DiagnosticId::RectangularListLiteralLeaf
        }
        RectangularListaLiteralError::AbsentLeafType
        | RectangularListaLiteralError::ElementMismatch => {
            radix_diagnostics::DiagnosticId::ListToTensorElementMismatch
        }
    }
}

/// Build, but do not emit, a diagnostic for conversion-registry enrollment conflicts.
///
/// `pair` supplies the ordered source/destination IDs from the registering
/// resolver; the arguments render their numeric arena IDs, not type names.
/// Duplicate rows and attempts to shadow a builtin receive distinct `issue`
/// labels under `DefinitionDuplicate`. The primary span covers both supplied
/// declaration spans, also retained as `first_span` / `second_span` byte ranges.
/// The caller owns reporting; this helper changes neither registry nor checker.
pub fn conversion_registry_conflict_error(
    pair: crate::scope::ConversionPair,
    conflict: crate::scope::ConversionRowConflict,
) -> SemanticError {
    let (id, first_span, second_span) = match conflict {
        crate::scope::ConversionRowConflict::Duplicate {
            first_span,
            second_span,
        } => (
            radix_diagnostics::DiagnosticId::ConversionRegistryDuplicatePair,
            first_span,
            second_span,
        ),
        crate::scope::ConversionRowConflict::BuiltinShadow {
            builtin_span,
            user_span,
        } => (
            radix_diagnostics::DiagnosticId::ConversionRegistryBuiltinShadow,
            builtin_span,
            user_span,
        ),
    };
    let dual_span = first_span.merge(second_span);
    SemanticError::from_id(id, SemanticErrorKind::DefinitionDuplicate, dual_span)
        .with_arg("source", pair.source.0.to_string())
        .with_arg("destination", pair.destination.0.to_string())
        .with_arg(
            "first_span",
            format!("{}..{}", first_span.start, first_span.end),
        )
        .with_arg(
            "second_span",
            format!("{}..{}", second_span.start, second_span.end),
        )
}

impl TypeChecker<'_> {
    /// Check the aggregate boundary independently of the scalar conversion row.
    pub(super) fn validate_shaped_operands(
        &mut self,
        source: TypeId,
        destination: Option<TypeId>,
        element: TypeId,
        span: radix_lexer::Span,
    ) -> Option<(TypeId, TypeId, TypeId)> {
        // A writable place (a `varia` parameter, a field) types as a reference with an
        // access marker; the cast reads and writes the value it carries.
        let source = self.value_carrier_type(
            self.types
                .peel_access_marker(self.resolve_inferred_type(source))
                .1,
        );
        if source == self.error_type {
            return None;
        }
        let (family, source_element, source_shape) = match *self.types.get(source) {
            Type::Tensor(elem, shape) => (0, elem, shape),
            Type::Vector(elem, shape) => (1, elem, shape),
            Type::Matrix(elem, shape) => (2, elem, shape),
            _ => {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ShapedConversionOperandInvalid,
                    span,
                );
                return None;
            }
        };
        // A whole-shape tensor parameter does not establish a rank. A tuple
        // does, even when its individual axes are symbolic.
        let resolved_shape = self.resolve_index(source_shape);
        if family == 0
            && !matches!(
                self.types.get_index(resolved_shape),
                IndexExpr::Tuple(_) | IndexExpr::Literal(_)
            )
        {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::ShapedConversionOperandInvalid,
                span,
            );
            return None;
        }
        let target_element = if let Some(destination) = destination {
            let destination = self.value_carrier_type(
                self.types
                    .peel_access_marker(self.resolve_inferred_type(destination))
                    .1,
            );
            if destination == self.error_type {
                return None;
            }
            let (target_family, elem, target_shape) = match *self.types.get(destination) {
                Type::Tensor(elem, shape) => (0, elem, shape),
                Type::Vector(elem, shape) => (1, elem, shape),
                Type::Matrix(elem, shape) => (2, elem, shape),
                _ => {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::ShapedConversionOperandInvalid,
                        span,
                    );
                    return None;
                }
            };
            if family != target_family {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ShapedConversionFamilyMismatch,
                    span,
                );
                return None;
            }
            if super::lockstep_shape::prove_equal_shapes(self, source_shape, target_shape).is_err()
            {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ShapedConversionShapeMismatch,
                    span,
                );
                return None;
            }
            elem
        } else {
            element
        };
        let source_element = self.value_carrier_type(self.resolve_inferred_type(source_element));
        let target_carrier = self.value_carrier_type(self.resolve_inferred_type(target_element));
        let numeric = |checker: &Self, ty| {
            checker.is_numeric(ty)
                || matches!(checker.types.get(ty), Type::Primitive(Primitive::Decimal))
        };
        let complex_pair = self.types.complex_component(source_element).is_some()
            && self.types.complex_component(target_carrier).is_some();
        if !(complex_pair || numeric(self, source_element) && numeric(self, target_carrier))
            || super::lockstep_shape::prove_equal_shapes(self, source_shape, source_shape).is_err()
        {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::ShapedConversionOperandInvalid,
                span,
            );
            return None;
        }
        let result = match family {
            0 => self.types.tensor_with_shape(target_element, source_shape),
            1 => self.types.vector_with_width(target_element, source_shape),
            _ => self.types.matrix_with_shape(target_element, source_shape),
        };
        Some((source_element, target_element, result))
    }

    /// Reuse the scalar conversion rows for each aggregate element.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_shaped_elements(
        &mut self,
        expr_id: radix_hir::HirId,
        source: &mut HirExpression,
        source_element: TypeId,
        target_element: TypeId,
        params: &[Symbol],
        recovery: Option<&mut HirExpression>,
        is_assign: bool,
        span: radix_lexer::Span,
    ) {
        if self.conversion_has_symbolic_policy(params) {
            self.check_symbolic_policy_conversion(
                expr_id,
                source,
                source_element,
                target_element,
                target_element,
                params,
                recovery,
                is_assign,
                span,
            );
        } else {
            let mut target = target_element;
            let mut route = None;
            self.check_conversion_rows(
                source,
                source_element,
                &mut target,
                target_element,
                params,
                recovery,
                &mut route,
                span,
            );
        }
    }

    /// Check a dereference operand and return the referenced value's type.
    ///
    /// `expr` is the operand, not the enclosing `Deref` node; `span` anchors an
    /// invalid-dereference diagnostic. Operand checking fills its HIR type and
    /// may update inference state. After alias/substitution resolution, either
    /// reference access mode yields its inner type unchanged. Access legality
    /// beyond this type-shape check is not established here.
    ///
    /// # Errors
    ///
    /// A non-reference operand appends `deref_requires_reference` and returns
    /// the checker's error type. Operand diagnostics are retained.
    ///
    /// # Panics
    ///
    /// Invalid type/index IDs in the supplied HIR can panic at arena lookup;
    /// callers must use the checker's own analysis and tables.
    pub fn check_deref(&mut self, expr: &mut HirExpression, span: radix_lexer::Span) -> TypeId {
        let expr_ty = self.check_expr(expr);
        if let Type::Ref(_, inner) = self.types.get(self.resolve_inferred_type(expr_ty)) {
            *inner
        } else {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::DerefRequiresReference,
                span,
            );
            self.error_type
        }
    }

    /// Check an authored runtime conversion (`↦` / `conversio`).
    ///
    /// The source is checked before dispatch, using exact integer-constant
    /// checking outside device functions when applicable. `target` is either a
    /// type from this analysis or a range operand that is checked here. `params`
    /// contains interned `via` names; an empty slice requests no hint. Callers
    /// must supply the enclosing error sink and declaration tables in `self`.
    ///
    /// `recovery: None` requests the row's bare-conversion behavior; `Some` is
    /// an authored inline `⊥` expression. Most accepting rows check it against
    /// the declared target, but padded list-to-tensor snapshots use the element
    /// type as a fill, and some infallible rows reject or ignore recovery.
    /// Refused rows can return before checking the recovery expression.
    ///
    /// `route` is cleared on entry. An ordinal builtin or registered function
    /// can replace it; `None` is normal for scalar and structural conversions.
    /// Registered lookup is direct for the ordered pair, never a composed path.
    /// Type targets normally return their resolved written identity, including
    /// applied aliases; range clamps return the bound or range type instead.
    /// Eligible shape witnesses rewrite `target`, and checking can mutate child
    /// HIR, type/index inference, trap members, and stream-adaptation scratch.
    ///
    /// # Errors
    ///
    /// Unsupported pairs, invalid hints or static bounds, and incompatible
    /// defaults/channels append structured diagnostics. Depending on the row,
    /// recovery returns the error type or retains the target to avoid cascades;
    /// neither a non-error return nor a populated `route` proves admission.
    /// Dynamic lengths and runtime conversion outcomes are not evaluated here.
    ///
    /// # Panics
    ///
    /// Foreign or invalid arena IDs can panic during lookup. HIR IDs, type and
    /// index IDs, and hint symbols must belong to the checker's analysis.
    #[doc(hidden)]
    pub fn check_conversion(
        &mut self,
        source: &mut HirExpression,
        target: &mut HirConversionTarget,
        params: &[Symbol],
        recovery: Option<&mut HirExpression>,
        route: &mut Option<radix_hir::HirConversionRoute>,
        span: radix_lexer::Span,
    ) -> TypeId {
        self.check_conversion_with_id(
            radix_hir::HirId(0),
            source,
            target,
            params,
            recovery,
            route,
            false,
            span,
        )
    }

    /// Check an authored runtime conversion while recording per-expression
    /// policy-parameter verdicts against `expr_id`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_conversion_with_id(
        &mut self,
        expr_id: radix_hir::HirId,
        source: &mut HirExpression,
        target: &mut HirConversionTarget,
        params: &[Symbol],
        recovery: Option<&mut HirExpression>,
        route: &mut Option<radix_hir::HirConversionRoute>,
        is_assign: bool,
        span: radix_lexer::Span,
    ) -> TypeId {
        *route = None;
        // An integer constant is untyped and exact, so a constant beyond every
        // 64-bit type enters the conversion typed `inf`, not as an error.
        let source_ty = if !self.body.posture.is_device_function()
            && super::integer_range::is_const_int(source)
        {
            self.check_const_operand(source)
        } else if let HirExpressionKind::Route { route, opener } = &mut source.kind {
            let route_sym = *route;
            if !self.glyph_ids.contains(&source.id)
                && self.imports.ad_routes.get(&route_sym).is_some_and(|info| {
                    matches!(
                        info.kind,
                        crate::file_interface::RouteHandlerKind::Cursor
                            | crate::file_interface::RouteHandlerKind::AsyncCursor
                    )
                })
            {
                self.check_ad_expr(route_sym, opener.as_deref_mut(), source.span);
                self.ad_route_error(
                    radix_diagnostics::DiagnosticId::CallGeneratorRouteRequiresOpen,
                    route_sym,
                    source.span,
                );
                return self.error_type;
            }
            let ty = self.check_ad_expr(route_sym, opener.as_deref_mut(), source.span);
            source.ty = Some(ty);
            ty
        } else {
            self.check_expr(source)
        };
        let HirConversionTarget::Type(target) = target;
        let target_resolved = self.resolve_inferred_type(*target);
        let (target_marker, target_payload) = self.types.peel_access_marker(target_resolved);
        if target_marker.is_some() && self.is_byte_view_payload(target_payload) {
            // A read-only byte view names source storage and cannot be a
            // conversion destination; the target would need writable storage.
            self.invalid_conversion(radix_diagnostics::DiagnosticId::UnsupportedConversion, span);
            return self.error_type;
        }
        // A byte view reads its payload bytes, so conversions use the same
        // rows as the bounded byte carrier it views.
        let source_ty = self.byte_view_source_type(source_ty);
        // A folded integer constant converted to float must stay within the
        // target's finite range. This is an overflow check, not an exactness
        // requirement: explicit conversion may still round.
        if !self.check_float_conversion_constant(source, target_resolved, span) {
            return self.error_type;
        }
        if let Some(refusal) = self.check_shaped_scalar_firewall(source_ty, target_resolved, span) {
            return refusal;
        }
        if self.conversion_has_symbolic_policy(params) {
            return self.check_symbolic_policy_conversion(
                expr_id,
                source,
                source_ty,
                *target,
                target_resolved,
                params,
                recovery,
                is_assign,
                span,
            );
        }
        self.check_conversion_rows(
            source,
            source_ty,
            target,
            target_resolved,
            params,
            recovery,
            route,
            span,
        )
    }

    /// True when the active error sink would be inferred or accumulated by a
    /// bare failable conversion, making the template's failure channel depend on
    /// an unbounded `<via V>` policy binding.
    fn conversion_sink_is_policy_dependent(&self) -> bool {
        match self.body.error_sink {
            Some(ErrorSink::Trap { .. }) => true,
            Some(ErrorSink::Local(ty)) if self.infer_union_var_of(ty).is_some() => false,
            Some(ErrorSink::Function(ty) | ErrorSink::Local(ty)) => {
                let resolved = self.resolve_inferred_type(ty);
                self.is_infer(resolved) || self.infer_union_var_of(resolved).is_some()
            }
            None => false,
        }
    }

    /// Probe every closed conversion policy word through the real row dispatch
    /// in the template's own context, storing the accepted bitmask on `types`
    /// for specialization to query without duplicating conversion rules.
    #[allow(clippy::too_many_arguments)]
    fn check_symbolic_policy_conversion(
        &mut self,
        expr_id: radix_hir::HirId,
        source: &mut HirExpression,
        source_ty: TypeId,
        target: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        mut recovery: Option<&mut HirExpression>,
        is_assign: bool,
        span: radix_lexer::Span,
    ) -> TypeId {
        if self.types.equals(source_ty, self.error_type)
            || self.types.equals(target_resolved, self.error_type)
        {
            return self.error_type;
        }
        if recovery.is_none() && self.conversion_sink_is_policy_dependent() {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::ConversionViaPolicyParamInferredSink,
                span,
            );
            return target_resolved;
        }
        if let Some(recovery_expr) = recovery.as_deref_mut() {
            self.note_conversion_recovery_checked(recovery_expr, target_resolved);
        }
        let mut allowed_mask: u16 = 0;
        // Probes are otherwise transactional, but a lexical catch must know
        // every possible payload and error edge of its admitted policies.
        let mut caught_error_members = Vec::new();
        let mut caught_throw = false;
        let catch_var = match self.body.error_sink {
            Some(ErrorSink::Local(ty)) => self.infer_union_var_of(ty),
            _ => None,
        };
        let Some(interner) = self.interner else {
            self.types
                .conversion_policy_verdicts
                .insert(expr_id.0, allowed_mask);
            return target_resolved;
        };
        for policy in radix_syntax::ConversionPolicy::ALL {
            let Some(policy_sym) = interner.lookup(policy.keyword_key()) else {
                continue;
            };
            let probe_params: Vec<Symbol> = params
                .iter()
                .map(|param| {
                    if radix_types::parse_explicit_policy(interner.resolve(*param)).is_some() {
                        policy_sym
                    } else {
                        *param
                    }
                })
                .collect();
            let errors_len = self.errors.len();
            let saved_pending_conversion = self.expr_handoff.pending_conversion;
            let saved_failable_calls = self.failable_calls.clone();
            let saved_substitutions = self.infer.substitutions.borrow().clone();
            let saved_union_members = self.infer.union_members.borrow().clone();
            let saved_index_infer = self.index_infer.clone();
            let saved_occurs_cache = self.infer.occurs_cache.clone();
            let saved_canonical_cache = self.infer.canonical_cache.clone();
            let saved_probing =
                std::mem::replace(&mut self.expr_handoff.probing_conversion_policy, true);

            let mut probe_target = target;
            let mut probe_route = None;
            let probe_ty = self.check_conversion_rows(
                source,
                source_ty,
                &mut probe_target,
                target_resolved,
                &probe_params,
                recovery.as_deref_mut(),
                &mut probe_route,
                span,
            );
            let assign_route_rejected = is_assign
                && matches!(
                    probe_route,
                    Some(radix_hir::HirConversionRoute::Enum { .. })
                );
            let probe_ok = !self.errors[errors_len..]
                .iter()
                .any(SemanticError::is_error)
                && !self.types.equals(probe_ty, self.error_type)
                && !assign_route_rejected;

            if probe_ok && let Some(var) = catch_var {
                if let Some(members) = self.infer.union_members.borrow().get(&var) {
                    caught_error_members.extend(members.iter().copied());
                }
                caught_throw |= self.failable_calls.throw_sites.contains(&expr_id);
            }

            self.expr_handoff.probing_conversion_policy = saved_probing;
            self.errors.truncate(errors_len);
            self.expr_handoff.pending_conversion = saved_pending_conversion;
            self.failable_calls = saved_failable_calls;
            *self.infer.substitutions.borrow_mut() = saved_substitutions;
            *self.infer.union_members.borrow_mut() = saved_union_members;
            self.index_infer = saved_index_infer;
            self.infer.occurs_cache = saved_occurs_cache;
            self.infer.canonical_cache = saved_canonical_cache;

            if probe_ok {
                allowed_mask |= policy.bit();
            }
        }
        if let Some(var) = catch_var {
            let mut union_members = self.infer.union_members.borrow_mut();
            if !caught_error_members.is_empty() {
                union_members
                    .entry(var)
                    .or_default()
                    .extend(caught_error_members);
            }
            if caught_throw {
                self.failable_calls.throw_sites.insert(expr_id);
            }
        }
        self.types
            .conversion_policy_verdicts
            .insert(expr_id.0, allowed_mask);
        target_resolved
    }

    /// Reject an unexpected `via` hint on a conversion row that takes no hint.
    pub(super) fn reject_conversion_via_hint_unsupported(
        &mut self,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> TypeId {
        let hint = self
            .interner
            .and_then(|interner| params.first().map(|p| interner.resolve(*p).to_owned()))
            .unwrap_or_default();
        self.errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ConversionViaTargetTakesNoHint,
                SemanticErrorKind::ConversionInvalid,
                span,
            )
            .with_arg("hint", hint),
        );
        self.error_type
    }

    /// Preflight shared by every conversion row: rounding selection for a real
    /// source into an integer target, and refusal of a radix/endian hint on a
    /// direct decimal target.
    ///
    /// `Ok(rounded)` continues the row ladder; `Err(result_ty)` is the row's
    /// settled return.
    fn conversion_row_preflight(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Result<bool, TypeId> {
        // A float or decimal into an integer family names its rounding; a
        // rounding hint on any other pairing is an unknown hint.
        let Ok(rounded) = self.check_rounding_conversion(source_ty, target_resolved, params, span)
        else {
            // The refusal is reported; the declared target keeps the
            // surrounding expression typed instead of cascading mismatches.
            return Err(target_resolved);
        };
        // Any conversion `via` hint aimed at a decimal number target rejects
        // here — radix text parse, endian and unpack are integer-family only.
        if let Some(issue) = self.decimal_target_hint_issue(target_resolved, params) {
            self.invalid_conversion(issue, span);
            return Err(self.error_type);
        }
        Ok(rounded)
    }

    /// Concrete conversion row dispatch shared by direct checks and symbolic-policy probes.
    ///
    /// Families are tried in a fixed order because their rows overlap; each
    /// helper returns `Some` only when it owns the pair, and the tail decides
    /// the shared fallback, hint and failure-channel rules.
    #[allow(clippy::too_many_arguments)]
    fn check_conversion_rows(
        &mut self,
        source: &mut HirExpression,
        source_ty: TypeId,
        target: &mut TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        mut recovery: Option<&mut HirExpression>,
        route: &mut Option<radix_hir::HirConversionRoute>,
        span: radix_lexer::Span,
    ) -> TypeId {
        // Rational text conversions have their own failure policy; they are not
        // numeric widening and must not fall through the scalar conversion table.
        let source_carrier = self.value_carrier_type(self.resolve_inferred_type(source_ty));
        let target_carrier = self.value_carrier_type(target_resolved);
        let json_pair = if matches!(
            self.types.get(source_carrier),
            Type::Primitive(Primitive::Json)
        ) {
            Some(target_carrier)
        } else if matches!(
            self.types.get(target_carrier),
            Type::Primitive(Primitive::Json)
        ) {
            Some(source_carrier)
        } else {
            None
        };
        if json_pair.is_some_and(|ty| {
            crate::numeric_width::contains_rational_with(self.types, ty, &|def| {
                let mut fields: Vec<TypeId> = self
                    .nominals
                    .structs
                    .get(&def)
                    .into_iter()
                    .flat_map(|info| info.fields.values().map(|field| field.ty))
                    .collect();
                for (variant, parent) in &self.variants.variant_parent {
                    if *parent == def {
                        fields.extend(
                            self.variants
                                .variant_fields
                                .get(variant)
                                .into_iter()
                                .flatten()
                                .copied(),
                        );
                    }
                }
                fields
            })
        }) {
            self.invalid_conversion(radix_diagnostics::DiagnosticId::UnsupportedConversion, span);
            return self.error_type;
        }
        let source_rational = matches!(self.types.get(source_carrier), Type::Rational);
        let target_rational = matches!(self.types.get(target_carrier), Type::Rational);
        let source_text = self.is_text(source_carrier) || self.is_ascii(source_carrier);
        let target_text = self.is_text(target_carrier) || self.is_ascii(target_carrier);
        if (source_rational && target_text) || (source_text && target_rational) {
            if !params.is_empty() {
                return self.reject_conversion_via_hint_unsupported(params, span);
            }
            if let Some(recovery) = recovery.as_deref_mut() {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            } else if target_rational {
                self.check_conversion_failure_channel(source_ty, target_resolved, span);
            }
            return target_resolved;
        }
        if let Some(result_ty) = self.check_rational_conversion(
            source_ty,
            target_resolved,
            params,
            recovery.as_deref_mut(),
            span,
        ) {
            return result_ty;
        }
        let rounded = match self.conversion_row_preflight(source_ty, target_resolved, params, span)
        {
            Ok(rounded) => rounded,
            Err(result_ty) => return result_ty,
        };
        if let Some(result_ty) = self.check_scalar_family_rows(
            source,
            source_ty,
            target_resolved,
            params,
            recovery.as_deref_mut(),
            route,
            span,
        ) {
            return result_ty;
        }
        if let Some(result_ty) = self.check_policy_word_row(
            source,
            source_ty,
            target_resolved,
            params,
            recovery.as_deref_mut(),
            rounded,
            span,
        ) {
            if result_ty != self.error_type {
                self.warn_static_fact_lost_conversion(
                    source,
                    target_resolved,
                    params,
                    None,
                    true,
                    span,
                );
            }
            return result_ty;
        }
        // `↦` dispatch is value-transparent through applied aliases — the
        // shape arms below (vector/matrix/tensor materialization) see the
        // substituted builtin carrier, while a successful conversion keeps
        // returning the written target identity.
        let target_carrier = self.value_carrier_type(target_resolved);
        if let Some(result_ty) = self.check_nominal_family_rows(
            source,
            source_ty,
            target_resolved,
            params,
            recovery.as_deref_mut(),
            span,
        ) {
            return result_ty;
        }
        if let Some(result_ty) = self.check_text_family_rows(
            source,
            source_ty,
            target_resolved,
            params,
            recovery.as_deref_mut(),
            span,
        ) {
            return result_ty;
        }
        if let Some(result_ty) = self.check_collection_family_rows(
            source,
            source_ty,
            target_resolved,
            target_carrier,
            params,
            recovery.as_deref_mut(),
            span,
        ) {
            return result_ty;
        }
        if let Some(result_ty) = self.check_compact_field_conversion(
            source_ty,
            target_resolved,
            target_carrier,
            params,
            recovery.as_deref_mut(),
            span,
        ) {
            return result_ty;
        }
        if let Some(result_ty) = self.check_structural_family_rows(
            source,
            source_ty,
            target,
            target_resolved,
            target_carrier,
            params,
            recovery.as_deref_mut(),
            span,
        ) {
            return result_ty;
        }
        if let Some(result_ty) = self.check_record_and_registered_rows(
            source_ty,
            target_resolved,
            params,
            recovery.as_deref_mut(),
            route,
            span,
        ) {
            return result_ty;
        }

        // All specialized checks above handle known conversion paths; anything
        // reaching here must be between scalar-like types or identical types.
        if !self
            .types
            .equals(self.resolve_inferred_type(source_ty), target_resolved)
            && !self.conversion_fallback_allowed(source_ty, target_resolved)
        {
            self.invalid_conversion(radix_diagnostics::DiagnosticId::UnsupportedConversion, span);
            return self.error_type;
        }

        if !rounded
            && !params.is_empty()
            && !self.conversion_has_symbolic_policy(params)
            && !self.conversion_fallback_hint_allowed(source_ty, target_resolved, params)
        {
            let hint = self
                .interner
                .map(|interner| interner.resolve(params[0]).to_owned())
                .unwrap_or_default();
            self.errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ConversionViaTargetTakesNoHint,
                    SemanticErrorKind::ConversionInvalid,
                    span,
                )
                .with_arg("hint", hint),
            );
            return self.error_type;
        }

        if let Some(recovery) = recovery {
            self.note_conversion_recovery_checked(recovery, target_resolved);
            self.warn_static_fact_lost_conversion(
                source,
                target_resolved,
                params,
                Some(recovery),
                route.is_none(),
                span,
            );
        } else {
            self.check_conversion_propagation_channel(source_ty, target_resolved, span);
            if self.numeric_conversion_can_fail(source, source_ty, target_resolved, params)
                || self.tensor_conversion_can_fail(source, source_ty, target_resolved, params)
            {
                let from = self.peel_alias_chain(self.resolve_inferred_type(source_ty));
                let to = self.peel_alias_chain(target_resolved);
                if matches!(
                    numeric_fact(self.types.get(from)),
                    Some(NumericFact {
                        family: NumericFactFamily::Unbounded,
                        ..
                    })
                ) && matches!(
                    numeric_fact(self.types.get(to)),
                    Some(NumericFact {
                        family: NumericFactFamily::Decimal,
                        ..
                    })
                ) || (matches!(
                    self.types.get(to),
                    Type::SizedNumeric(Primitive::Int, NumericWidth::SignedBits(_))
                        | Type::RangedInt {
                            policy: radix_types::IntPolicy::Trapping,
                            width: NumericWidth::SignedBits(_),
                            ..
                        }
                        | Type::WitnessRangedInt {
                            policy: radix_types::IntPolicy::Trapping,
                            width: NumericWidth::SignedBits(_),
                            ..
                        }
                ) && matches!(
                    numeric_fact(self.types.get(from)).map(|fact| fact.family),
                    Some(
                        NumericFactFamily::SignedInt { .. }
                            | NumericFactFamily::UnsignedInt { .. }
                            | NumericFactFamily::Modular { .. }
                            | NumericFactFamily::ModularSigned { .. }
                            | NumericFactFamily::SaturatingSigned { .. }
                            | NumericFactFamily::SaturatingUnsigned { .. }
                    )
                )) {
                    self.check_text_failure_channel(source_ty, target_resolved, span);
                } else {
                    self.check_conversion_failure_channel(source_ty, target_resolved, span);
                }
            }
        }
        target_resolved
    }

    /// Scalar-family rows: pages, words, complex, raw bits, text bits, littera
    /// and ordo. `None` means no row owns the pair.
    #[allow(clippy::too_many_arguments)]
    fn check_scalar_family_rows(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        mut recovery: Option<&mut HirExpression>,
        route: &mut Option<radix_hir::HirConversionRoute>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if let Some(result_ty) = self.check_pages_conversion(
            source_ty,
            target_resolved,
            params,
            recovery.as_deref_mut(),
            span,
        ) {
            return Some(result_ty);
        }
        if let Some(result_ty) = self.check_words_conversion(
            source_ty,
            target_resolved,
            params,
            recovery.as_deref_mut(),
            span,
        ) {
            return Some(result_ty);
        }
        if let Some(result_ty) = self.check_complex_conversion(
            source_ty,
            target_resolved,
            params,
            recovery.as_deref_mut(),
            span,
        ) {
            return Some(result_ty);
        }
        // A `bits B` side is judged once here and per instance after specialization;
        // it precedes the byte-list rows, which would otherwise read `list<B>` as a
        // numeric list.
        if let Some(result_ty) =
            self.check_bits_param_conversion(source_ty, target_resolved, params, span)
        {
            if !self.types.equals(result_ty, self.error_type) {
                self.settle_conversion_result(
                    recovery.as_deref_mut(),
                    source_ty,
                    target_resolved,
                    span,
                );
                // Collect the potential text payload into local inference sinks; a
                // declared channel is checked only after the width is concrete.
                if recovery.is_none()
                    && self.is_symbolic_or_param_bits_type(source_ty)
                    && matches!(
                        self.types.get(self.numeric_expected_type(target_resolved)),
                        Type::Primitive(Primitive::Int | Primitive::Signed)
                    )
                    && self.conversion_sink_is_policy_dependent()
                {
                    self.check_conversion_failure_channel(source_ty, target_resolved, span);
                }
            }
            return Some(result_ty);
        }
        // Direct bytes/list numeric rows take precedence over raw-bits list
        // width diagnostics: their missing endian hint has a row-specific
        // refusal, while raw bits conversions retain their existing rules.
        if let Some(result_ty) =
            self.check_bytes_to_list_conversion(source_ty, target_resolved, params, span)
        {
            if !self.types.equals(result_ty, self.error_type) {
                self.settle_conversion_result(
                    recovery.as_deref_mut(),
                    source_ty,
                    target_resolved,
                    span,
                );
            }
            return Some(result_ty);
        }
        if let Some(result_ty) =
            self.check_numeric_list_to_bytes_conversion(source_ty, target_resolved, params, span)
        {
            return Some(result_ty);
        }
        // Same-width `bN ↔ uN` rows, and the named refusals for every other
        // number pairing.
        if let Some(result_ty) =
            self.check_bits_conversion(source_ty, target_resolved, params, span)
        {
            if !self.types.equals(result_ty, self.error_type) {
                // A zero-extending `bN ↦ int` row is a failable exact conversion
                // from width 64 up; same-width reinterpretations never fail.
                self.settle_conversion_result(
                    recovery.as_deref_mut(),
                    source_ty,
                    target_resolved,
                    span,
                );
                if recovery.is_none()
                    && (self.numeric_conversion_can_fail(
                        source,
                        source_ty,
                        target_resolved,
                        params,
                    ) || (self.is_symbolic_or_param_bits_type(source_ty)
                        && matches!(
                            self.types.get(self.numeric_expected_type(target_resolved)),
                            Type::Primitive(Primitive::Int | Primitive::Signed)
                        )
                        && self.conversion_sink_is_policy_dependent()))
                {
                    self.check_conversion_failure_channel(source_ty, target_resolved, span);
                }
            }
            return Some(result_ty);
        }
        // `lista<bN> ↦ textus` decodes UTF-8/16/32 and `textus ↦ lista<bN>`
        // encodes; `b64` has no text conversion.
        if let Some(result_ty) = self.check_bits_text_conversion(
            source_ty,
            target_resolved,
            params,
            recovery.as_deref_mut(),
            span,
        ) {
            return Some(result_ty);
        }
        // `littera` text rows and the `Code` hint.
        if let Some(result_ty) = self.check_littera_conversion(
            source_ty,
            target_resolved,
            params,
            recovery.as_deref_mut(),
            span,
        ) {
            return Some(result_ty);
        }
        // Built-in `ordo` rows. Pairs outside the three rows fall through to
        // the ordinary rules (and their `unsupported_conversion`).
        if let Some((result_ty, ordo_route)) =
            self.check_ordo_conversion(source_ty, target_resolved, recovery.as_deref_mut(), span)
        {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            *route = ordo_route;
            return Some(result_ty);
        }
        None
    }

    /// Integer conversions into `wrapping<W>` / `saturating<W>` apply the
    /// target policy (reduce mod 2^W / clamp) without a range failure.
    /// Recovery is refused; rounded float sources can still fail on NaN
    /// or infinity and are checked here.
    fn check_policy_word_row(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        recovery: Option<&mut HirExpression>,
        rounded: bool,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !self.is_policy_word(target_resolved) {
            return None;
        }
        if !rounded && !params.is_empty() {
            return Some(self.reject_conversion_via_hint_unsupported(params, span));
        }
        if !rounded && !self.is_policy_word_conversion_source(source_ty) {
            self.invalid_conversion(radix_diagnostics::DiagnosticId::UnsupportedConversion, span);
            return Some(self.error_type);
        }
        if recovery.is_some() {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::WordConversionRecoveryUnsupported,
                span,
            );
        } else if self.float_word_conversion_can_fail(source, source_ty)
            && self.body.error_sink.is_some()
        {
            // A float into a word fails only at NaN and ±∞: an active
            // channel carries the text payload like any other failable
            // numeric `↦`, so a direct `fac`/`cape` infers `textus`
            // instead of the `ignotum` escape.
            self.check_conversion_failure_channel(source_ty, target_resolved, span);
        }
        Some(target_resolved)
    }

    /// Scalar arrows never reinterpret a same-family shaped value. Preserve
    /// the family's shape diagnostics before suggesting a shape-preserving cast.
    fn check_shaped_scalar_firewall(
        &mut self,
        source: TypeId,
        target: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        use radix_diagnostics::DiagnosticId;
        use radix_types::shaped_conversion::{ShapedFamily, parts};
        let source = self.value_carrier_type(self.resolve_inferred_type(source));
        let target = self.value_carrier_type(self.resolve_inferred_type(target));
        let (family, _, from) = parts(self.types, source)?;
        let (to_family, _, to) = parts(self.types, target)?;
        if family != to_family {
            return None;
        }
        match family {
            ShapedFamily::Matrix => {
                return self.check_matrix_element_row(
                    self.types.peel_access_marker(source).1,
                    self.types.peel_access_marker(target).1,
                    span,
                );
            }
            ShapedFamily::Tensor if !self.index_shapes_unify(from, to) => {
                self.invalid_conversion(DiagnosticId::TensorShapeMismatch, span);
            }
            ShapedFamily::Vector
                if super::lockstep_shape::prove_equal_shapes(self, from, to).is_err() =>
            {
                self.invalid_conversion(DiagnosticId::RegisterBridgeWidthMismatch, span);
            }
            _ => self.invalid_conversion(DiagnosticId::MatrixConversionRequiresShapedArrow, span),
        }
        Some(self.error_type)
    }

    /// Matrix element conversions have no scalar-arrow execution route.
    /// Only suggest shaped arrows when equal shapes are established; a
    /// known mismatch must not suggest an operation that preserves shape.
    fn check_matrix_element_row(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let target_carrier = self.value_carrier_type(target_resolved);
        let source_carrier = self.value_carrier_type(source_ty);
        let (Type::Matrix(_, source_shape), Type::Matrix(_, target_shape)) = (
            self.types.get(source_carrier),
            self.types.get(target_carrier),
        ) else {
            return None;
        };
        let source_shape = *source_shape;
        let target_shape = *target_shape;
        let shapes = (
            crate::literal_matrix_shape(source_shape, self.types),
            crate::literal_matrix_shape(target_shape, self.types),
        );
        let axes_mismatch = match (
            self.types.get_index(source_shape),
            self.types.get_index(target_shape),
        ) {
            (IndexExpr::Tuple(a), IndexExpr::Tuple(b)) if a.len() == 2 && b.len() == 2 => {
                a.iter().zip(b).any(|(a, b)| {
                    let values = (
                        radix_types::evaluate_index_dimension(*a, self.types),
                        radix_types::evaluate_index_dimension(*b, self.types),
                    );
                    if let (Ok(Some(a)), Ok(Some(b))) = values {
                        return a != b;
                    }
                    // Exact division by the same positive divisor is injective.
                    // Peel matching divisions before comparing affine offsets.
                    let (mut a, mut b) = (*a, *b);
                    while let (
                        IndexExpr::Divide {
                            numerator: an,
                            divisor: ad,
                        },
                        IndexExpr::Divide {
                            numerator: bn,
                            divisor: bd,
                        },
                    ) = (self.types.get_index(a), self.types.get_index(b))
                    {
                        if *ad == 0 || ad != bd {
                            break;
                        }
                        (a, b) = (*an, *bn);
                    }
                    let (a_base, a_offset) = match self.types.get_index(a) {
                        IndexExpr::Affine { base, offset } => (*base, *offset),
                        _ => (a, 0),
                    };
                    let (b_base, b_offset) = match self.types.get_index(b) {
                        IndexExpr::Affine { base, offset } => (*base, *offset),
                        _ => (b, 0),
                    };
                    a_offset != b_offset && self.types.index_equals(a_base, b_base)
                })
            }
            _ => false,
        };
        let issue = match shapes {
            _ if axes_mismatch => radix_diagnostics::DiagnosticId::MatrixConversionShapeMismatch,
            (Some(_), Some(_)) => {
                radix_diagnostics::DiagnosticId::MatrixConversionRequiresShapedArrow
            }
            _ if self.types.index_equals(source_shape, target_shape) => {
                radix_diagnostics::DiagnosticId::MatrixConversionRequiresShapedArrow
            }
            _ => radix_diagnostics::DiagnosticId::UnsupportedConversion,
        };
        self.invalid_conversion(issue, span);
        Some(self.error_type)
    }

    pub fn is_external_sermo_source(&self, source: &HirExpression) -> bool {
        match &source.kind {
            HirExpressionKind::Route { route, .. } => self
                .imports
                .ad_routes
                .get(route)
                .is_some_and(|info| info.external),
            HirExpressionKind::Path(def_id) => self.external_sermo_locals.contains(def_id),
            _ => false,
        }
    }

    /// Nominal and runtime-carrier rows: JSON genus extraction, sermo and
    /// intervallum materialization, and `value` extraction.
    fn check_nominal_family_rows(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        mut recovery: Option<&mut HirExpression>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if let Some(result_ty) = self.check_json_genus_conversion(source_ty, target_resolved, span)
        {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            self.settle_conversion_result(
                recovery.as_deref_mut(),
                source_ty,
                target_resolved,
                span,
            );
            return Some(result_ty);
        }

        let route_info = match &source.kind {
            HirExpressionKind::Route { route, .. } => self.imports.ad_routes.get(route).copied(),
            _ => None,
        };
        let faber_served = route_info.is_some_and(|info| !info.external);
        let external_route = self.is_external_sermo_source(source);
        if let Some(result_ty) = self.check_sermo_materialize_conversion(
            source_ty,
            target_resolved,
            recovery.is_none(),
            faber_served,
            external_route,
            route_info.and_then(|info| info.error),
            span,
        ) {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            if let Some(recovery) = recovery.as_deref_mut() {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return Some(result_ty);
        }

        if let Some(result_ty) =
            self.check_intervallum_materialize_conversion(source_ty, target_resolved, span)
        {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            if let Some(recovery) = recovery.as_deref_mut() {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return Some(result_ty);
        }

        if let Some(error_ty) = self.check_value_conversion(source_ty, target_resolved, span) {
            return Some(error_ty);
        }
        None
    }

    /// Text and bounded-carrier rows: ASCII digit packing, then the bounded
    /// ascii/text/bytes/list targets and their static length refusals.
    #[allow(clippy::too_many_arguments)]
    fn check_text_family_rows(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        mut recovery: Option<&mut HirExpression>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if let Some(result_ty) = self.check_ascii_format_pack_conversion(
            source,
            source_ty,
            target_resolved,
            params,
            recovery.is_some(),
            span,
        ) {
            if !self.types.equals(result_ty, self.error_type) {
                self.settle_conversion_result(
                    recovery.as_deref_mut(),
                    source_ty,
                    target_resolved,
                    span,
                );
            }
            return Some(result_ty);
        }

        if self.is_bounded_ascii_conversion(source_ty, target_resolved) {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            if let Some(error_ty) =
                self.check_bounded_string_literal_overflow(source, target_resolved, span)
            {
                return Some(error_ty);
            }
            self.settle_conversion_result(
                recovery.as_deref_mut(),
                source_ty,
                target_resolved,
                span,
            );
            return Some(target_resolved);
        }

        if self.is_bounded_text_conversion(source_ty, target_resolved) {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            if let Some(error_ty) =
                self.check_bounded_string_literal_overflow(source, target_resolved, span)
            {
                return Some(error_ty);
            }
            self.settle_conversion_result(
                recovery.as_deref_mut(),
                source_ty,
                target_resolved,
                span,
            );
            return Some(target_resolved);
        }

        if self.is_bounded_bytes_conversion(source_ty, target_resolved) {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            self.settle_conversion_result(
                recovery.as_deref_mut(),
                source_ty,
                target_resolved,
                span,
            );
            return Some(target_resolved);
        }

        if self.is_bounded_list_conversion(source_ty, target_resolved) {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            // A literal source has a statically known length: outside the
            // target's length range it is a compile-time refusal, not a
            // recovery value.
            if let Some(error_ty) =
                self.check_ranged_literal_conversion(source, target_resolved, span)
            {
                return Some(error_ty);
            }
            self.settle_conversion_result(
                recovery.as_deref_mut(),
                source_ty,
                target_resolved,
                span,
            );
            return Some(target_resolved);
        }
        None
    }

    /// Collection and storage rows: padded list→tensor snapshots, regex, text
    /// list crossing, byte/tensor views, and packed word lists.
    #[allow(clippy::too_many_arguments)]
    fn check_collection_family_rows(
        &mut self,
        source: &mut HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        target_carrier: TypeId,
        params: &[Symbol],
        mut recovery: Option<&mut HirExpression>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        // A numeric `lista<T, magnitudo N> ↦ tensor<T, [N]>` is a padded
        // snapshot. The inline `⊥` value names the dead-slot fill (element
        // type `T`), not a target-typed failure recovery — padding always
        // succeeds structurally, and the fill must be a real value, never a
        // read of the carrier's uninitialized slots.
        let padded = resolve_bounded_lista_padded_shape(source_ty, target_resolved, self.types)
            .map(|shape| (shape, false))
            .or_else(|| {
                self.literal_padded_shape(source, source_ty, target_resolved)
                    .map(|shape| (shape, true))
            });
        if let Some(((fill_elem, _bound), literal_adopted)) = padded {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            if literal_adopted {
                let source_resolved = self.resolve_inferred_type(source_ty);
                self.adopt_float_literal_array_element(source, source_resolved, target_resolved);
            }
            // The MIR padded-snapshot arm lowers its shape carrier as
            // `lista<numerus>`; intern it here like the flat path does.
            self.register_list_to_tensor_conversion_prereqs();
            if let Some(recovery) = recovery.as_deref_mut() {
                self.note_conversion_recovery_checked(recovery, fill_elem);
            } else {
                self.check_conversion_propagation_channel(source_ty, target_resolved, span);
            }
            return Some(target_resolved);
        }

        if matches!(
            self.types.get(target_resolved),
            Type::Primitive(Primitive::Regex)
        ) && let Some(error_ty) =
            self.check_regex_conversion(source, source_ty, recovery.is_some(), span)
        {
            return Some(error_ty);
        }

        if let Some(error_ty) =
            self.check_list_to_text_conversion(source_ty, target_resolved, target_carrier, span)
        {
            return Some(error_ty);
        }

        if let Some(error_ty) =
            self.check_text_to_list_conversion(source_ty, target_resolved, target_carrier, span)
        {
            return Some(error_ty);
        }

        if let Some(result_ty) =
            self.check_numeric_to_bounded_bytes_conversion(source_ty, target_resolved, params, span)
        {
            return Some(result_ty);
        }

        if let Some(error_ty) = self.check_rejected_primitive_conversion(
            source,
            source_ty,
            target_resolved,
            params,
            span,
        ) {
            return Some(error_ty);
        }

        if let Some(result_ty) =
            self.check_bytes_to_list_conversion(source_ty, target_resolved, params, span)
        {
            if !self.types.equals(result_ty, self.error_type) {
                self.settle_conversion_result(
                    recovery.as_deref_mut(),
                    source_ty,
                    target_resolved,
                    span,
                );
            }
            return Some(result_ty);
        }

        // `tensor<E, [shape]> ↦ octeti via be|le`: the infallible inverse of
        // the row below (the byte length is product(shape) x width, or 4 x packed words).
        if let Some(result_ty) =
            self.check_tensor_to_bytes_conversion(source_ty, target_resolved, params, span)
        {
            return Some(result_ty);
        }

        if let Some(result_ty) = self.check_bytes_to_tensor_conversion(
            source,
            source_ty,
            target_resolved,
            target_carrier,
            params,
            span,
        ) {
            if !self.types.equals(result_ty, self.error_type) {
                self.settle_conversion_result(
                    recovery.as_deref_mut(),
                    source_ty,
                    target_resolved,
                    span,
                );
            }
            return Some(result_ty);
        }

        // `tensor<uK|iK, [shape]> ↦ list<b32>` and `list<b32> ↦ tensor<uK|iK, [shape]>`:
        // direct row-padded 32-bit packed-word view (no `via` clause).
        if let Some(result_ty) = self.check_packed_tensor_to_words_list_conversion(
            source_ty,
            target_resolved,
            params,
            span,
        ) {
            return Some(result_ty);
        }

        if let Some(result_ty) = self.check_words_list_to_packed_tensor_conversion(
            source,
            source_ty,
            target_resolved,
            target_carrier,
            params,
            span,
        ) {
            if !self.types.equals(result_ty, self.error_type) {
                self.settle_conversion_result(
                    recovery.as_deref_mut(),
                    source_ty,
                    target_resolved,
                    span,
                );
            }
            return Some(result_ty);
        }
        None
    }

    /// Structural rows: truthiness recovery, promissum and sparse boundaries,
    /// family bridges, and list/vector/matrix/register materialization.
    #[allow(clippy::too_many_arguments)]
    fn check_structural_family_rows(
        &mut self,
        source: &mut HirExpression,
        source_ty: TypeId,
        target: &mut TypeId,
        target_resolved: TypeId,
        target_carrier: TypeId,
        params: &[Symbol],
        mut recovery: Option<&mut HirExpression>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if recovery.is_some()
            && self.is_infallible_numeric_truthiness_conversion(source_ty, target_resolved)
        {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::BoolRecoveryUnsupported,
                span,
            );
        }

        if let Some(error_ty) =
            self.check_promissum_conversion_boundary(source_ty, target_resolved, span)
        {
            return Some(error_ty);
        }

        if let Some(error_ty) = self.check_sparse_tensor_conversion(source_ty, target_carrier, span)
        {
            return Some(error_ty);
        }

        // `tensor ↔ vector` and `tensor ↔ matrix` are family crossings, so
        // they always need the explicit `↦` — but the crossing itself is
        // exact. This runs before the literal-shaped list/vector/matrix arms,
        // which would otherwise refuse a tensor source as
        // `list_to_vector_literal_required`.
        if let Some(result_ty) = self.check_collection_family_bridge_conversion(
            source_ty,
            target_resolved,
            recovery.as_deref_mut(),
            span,
        ) {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            return Some(result_ty);
        }

        if let Some(result_ty) =
            self.check_list_to_matrix_conversion(source, source_ty, target_carrier, span)
        {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            if !self.types.equals(result_ty, self.error_type)
                && let Some(recovery) = recovery.as_deref_mut()
            {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return Some(self.conversion_written_identity(
                result_ty,
                target_carrier,
                target_resolved,
            ));
        }

        if let Some(result_ty) =
            self.check_register_conversion(source, source_ty, target_carrier, params, span)
        {
            if !self.types.equals(result_ty, self.error_type)
                && let Some(recovery) = recovery.as_deref_mut()
            {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return Some(self.conversion_written_identity(
                result_ty,
                target_carrier,
                target_resolved,
            ));
        }

        if !matches!(source.kind, HirExpressionKind::Array(_))
            && let Some(result_ty) =
                self.check_bounded_list_to_vector_conversion(source_ty, target_carrier, span)
        {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            if !self.types.equals(result_ty, self.error_type)
                && let Some(recovery) = recovery.as_deref_mut()
            {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return Some(self.conversion_written_identity(
                result_ty,
                target_carrier,
                target_resolved,
            ));
        }

        if let Some(result_ty) =
            self.check_list_to_vector_conversion(source, source_ty, target_carrier, span)
        {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            if !self.types.equals(result_ty, self.error_type)
                && let Some(recovery) = recovery.as_deref_mut()
            {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return Some(self.conversion_written_identity(
                result_ty,
                target_carrier,
                target_resolved,
            ));
        }

        if let Some(witnessed) =
            super::tensor_index::conversion_value_shape_target(self, source_ty, *target)
        {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            // A value-shape target figura (`flat ↦ tensor<f32, shape>`) is
            // authoritative through its binding's shape witness: rewrite the
            // HIR target so check and MIR lowering share the static extents.
            *target = witnessed;
            let target_resolved = self.resolve_inferred_type(*target);
            if let Some(error_ty) =
                self.check_collection_conversion(source, source_ty, target_resolved, span)
            {
                return Some(error_ty);
            }
            self.settle_conversion_result(
                recovery.as_deref_mut(),
                source_ty,
                target_resolved,
                span,
            );
            return Some(target_resolved);
        }

        if let Some(error_ty) =
            self.check_collection_conversion(source, source_ty, target_resolved, span)
        {
            return Some(error_ty);
        }

        if let Some(error_ty) = self.check_tensor_conversion(source_ty, target_carrier, span) {
            return Some(error_ty);
        }
        None
    }

    /// Record reconstruction and registered user conversion rows.
    #[allow(clippy::too_many_arguments)]
    fn check_record_and_registered_rows(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        mut recovery: Option<&mut HirExpression>,
        route: &mut Option<radix_hir::HirConversionRoute>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if self.record_conversion_requires_reconstruction(source_ty, target_resolved) {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            // A record and a genus with exactly the same fields convert field
            // by field in either direction; the lowerers dispatch on the pair.
            if self.record_genus_conversion_is_structural(source_ty, target_resolved) {
                self.check_record_genus_conversion_visibility(source_ty, target_resolved, span);
                self.settle_conversion_result(
                    recovery.as_deref_mut(),
                    source_ty,
                    target_resolved,
                    span,
                );
                return Some(target_resolved);
            }
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::RecordConversionRequiresReconstruction,
                span,
            );
            return Some(self.error_type);
        }

        // A registered user row is the authority for its ordered pair
        // (direct-only lookup — no transitive composition), and the explicit
        // `↦` calls its function. A row whose conversion function declares
        // `⇥ E` makes a bare `↦` failable with that declared channel: it needs
        // a `⊥` default or an active channel that accepts `E`; inline recovery
        // stays target-typed.
        let row = self
            .resolver
            .conversion_row_for(self.resolve_inferred_type(source_ty), target_resolved)?;
        let fn_id = row.fn_def_id?;
        if !params.is_empty() {
            return Some(self.reject_conversion_via_hint_unsupported(params, span));
        }
        let channel = self.callables.functions.get(&fn_id).and_then(|sig| sig.err);
        if let Some(channel) = channel {
            if let Some(recovery) = recovery.as_deref_mut() {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            } else if self.body.error_sink.is_none() {
                if self.reject_unhandled_conversion(source_ty, target_resolved, span) {
                    return Some(self.error_type);
                }
            } else {
                self.check_registered_row_channel(channel, span);
            }
        }
        *route = Some(radix_hir::HirConversionRoute::Function {
            def_id: fn_id,
            failable: channel.is_some(),
        });
        Some(target_resolved)
    }

    /// Map a shape-arm success back to the written conversion target.
    ///
    /// The `↦` shape arms dispatch on the value carrier — an applied alias
    /// target expands to its builtin carrier — so a success that returns the
    /// carrier is the written annotation's own conversion succeeding; the
    /// written identity (alias application included) is the result type.
    fn conversion_written_identity(
        &self,
        result: TypeId,
        carrier: TypeId,
        written: TypeId,
    ) -> TypeId {
        if self.types.equals(result, carrier) {
            written
        } else {
            result
        }
    }

    /// Settle a successful `↦` arm: an inline `⊥` value is checked against the
    /// declared target, while a bare conversion propagates through the active
    /// alternate-exit channel.
    fn settle_conversion_result(
        &mut self,
        recovery: Option<&mut HirExpression>,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) {
        if let Some(recovery) = recovery {
            self.note_conversion_recovery_checked(recovery, target_resolved);
        } else {
            self.check_conversion_propagation_channel(source_ty, target_resolved, span);
        }
    }

    /// Claim `sermo ↦ T` materialization after checking reply and target policy.
    ///
    /// `None` means the source is not a stream. `Some(error_type)` means a
    /// reply mismatch or unsupported target was diagnosed; `Some(target)` can
    /// still accompany a channel diagnostic. `propagates` is true only without
    /// inline recovery; `faber_served` identifies a direct `Ad` source present
    /// in the checker's handler table, selecting a text rather than value
    /// failure payload. The caller checks any inline default.
    fn check_sermo_materialize_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        propagates: bool,
        faber_served: bool,
        external_route: bool,
        external_error: Option<TypeId>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !self.is_sermo_type(source_ty) {
            return None;
        }
        match self.check_typed_sermo_materialize(source_ty, target_resolved, span) {
            Some(false) => return Some(self.error_type),
            Some(true) => {}
            None => {
                if !self.is_sermo_materialize_target(target_resolved) {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::StreamMaterializeTargetUnsupported,
                        span,
                    );
                    return Some(self.error_type);
                }
            }
        }
        if propagates {
            self.check_sermo_failure_channel(
                source_ty,
                target_resolved,
                faber_served,
                external_route,
                external_error,
                span,
            );
        }
        Some(target_resolved)
    }

    /// Whether the type is a `sermo` handle (any backend stream shape),
    /// decided by the `sermo` module's shape table.
    fn is_sermo_type(&self, ty: TypeId) -> bool {
        self.sermo_shape(ty).is_some()
    }

    /// Whether a `sermo ↦ T` materialization supports `T`: scalar primitives,
    /// sized numerics and instants, lists (plain and bounded), and type
    /// parameters. Nominal and shaped types are not materializable targets.
    fn is_sermo_materialize_target(&self, ty: TypeId) -> bool {
        let ty = self.resolve_inferred_type(ty);
        matches!(
            self.types.get(ty),
            Type::Param(_)
                | Type::Primitive(
                    Primitive::Void
                        | Primitive::Value
                        | Primitive::Int
                        | Primitive::Signed
                        | Primitive::Unsigned
                        | Primitive::Float
                        | Primitive::Bool
                        | Primitive::String
                        | Primitive::Ascii
                        | Primitive::Bytes
                        | Primitive::Instant
                )
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
                | Type::SizedInstant(_)
                | Type::Array(_)
                | Type::BoundedArray { .. }
        )
    }

    /// Check range materialization into an unbounded list or tensor.
    ///
    /// Target elements must equal the interval bound type, which must be a
    /// supported runtime integer. `Some(target)` admits that type pairing, not
    /// its runtime count; `Some(error_type)` reports an element/bound refusal.
    /// `None` leaves non-range sources or other target families to later rows.
    fn check_intervallum_materialize_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_intervallum = self.intervallum_type_id(source_ty)?;
        let bound = self.intervallum_bound_type(source_intervallum)?;
        match self.types.get(target_resolved) {
            Type::Array(elem) if self.types.equals(bound, *elem) => {
                if self.check_intervallum_materialize_runtime_bound(bound, span) {
                    Some(target_resolved)
                } else {
                    Some(self.error_type)
                }
            }
            Type::Tensor(elem, _) if self.types.equals(bound, *elem) => {
                if self.check_intervallum_materialize_runtime_bound(bound, span) {
                    Some(target_resolved)
                } else {
                    Some(self.error_type)
                }
            }
            Type::Array(_) => {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::IntervalMaterializeListElementMismatch,
                    span,
                );
                Some(self.error_type)
            }
            Type::Tensor(_, _) => {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::IntervalMaterializeTensorElementMismatch,
                    span,
                );
                Some(self.error_type)
            }
            // Other target families are left to their own conversion rows.
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Heap { .. }
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Record(_)
            | Type::Set(_)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::Sparse(_, _)
            | Type::Atomic(_)
            | Type::Range(_, _)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Option(_)
            | Type::Ref(_, _)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Alias(_, _)
            | Type::Func(_)
            | Type::Param(_)
            | Type::Applied(_, _)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Union(_)
            | Type::Intersection(_)
            | Type::Tuple(_)
            | Type::Rational
            | Type::Error
            | Type::SymbolicFloat { .. }
            | Type::Complex(_)
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Space(_)
            | Type::Point(_)
            | Type::Field { .. } => None,
        }
    }

    /// Refuse an intervallum materialization whose bound is not a runtime
    /// `numerus`: the element values are produced one per iteration, so only
    /// the scalar the runner can count out is a legal element type.
    fn check_intervallum_materialize_runtime_bound(
        &mut self,
        bound: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        if self.is_intervallum_runtime_number_bound(bound) {
            return true;
        }
        self.invalid_operand_types(
            radix_diagnostics::DiagnosticId::IntervalHelperBoundUnsupported,
            span,
        );
        false
    }

    /// Reject unsupported `valor` extraction widths, non-text map keys, and
    /// direct cursor/promise crossings in either direction.
    ///
    /// Returns only `Some(error_type)` on a diagnosed refusal or `None` to
    /// continue; `None` is not a successful extraction or a runtime shape proof.
    fn check_value_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        let source_is_value = matches!(
            self.types.get(source_resolved),
            Type::Primitive(Primitive::Value)
        );
        let target_is_value = matches!(
            self.types.get(target_resolved),
            Type::Primitive(Primitive::Value)
        );

        let issue = if source_is_value {
            match self.types.get(target_resolved) {
                Type::Primitive(Primitive::Regex) => {
                    Some(radix_diagnostics::DiagnosticId::ValorToRegexUnsupported)
                }
                _ if self.value_extraction_contains_unsupported_sized_numeric(target_resolved) => {
                    Some(radix_diagnostics::DiagnosticId::ValorToSizedNumericUnsupported)
                }
                Type::Cursor(_) | Type::AsyncCursor(_, _) => {
                    Some(radix_diagnostics::DiagnosticId::ValorToCursorBoundary)
                }
                Type::Promise(_) | Type::PromiseFailable(_, _) => {
                    Some(radix_diagnostics::DiagnosticId::ValorToPromiseBoundary)
                }
                _ if self.value_extraction_contains_non_text_map_key(target_resolved) => {
                    Some(radix_diagnostics::DiagnosticId::ConversionMapKeyNotString)
                }
                // Every remaining target family is not a value-extraction boundary.
                Type::Primitive(_)
                | Type::TensorEdgePolicy(_)
                | Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::RangedArray { .. }
                | Type::Queue(_)
                | Type::BoundedQueue { .. }
                | Type::Stack(_)
                | Type::BoundedStack { .. }
                | Type::Heap { .. }
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
                | Type::BoundedBytes { .. }
                | Type::Map(_, _)
                | Type::Ledger(_, _)
                | Type::Record(_)
                | Type::Set(_)
                | Type::Tensor(_, _)
                | Type::Vector(_, _)
                | Type::Matrix(_, _)
                | Type::Sparse(_, _)
                | Type::Atomic(_)
                | Type::Range(_, _)
                | Type::SizedNumeric(_, _)
                | Type::Bits(_)
                | Type::Pages { .. }
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt { .. }
                | Type::WitnessRangedInt { .. }
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
                | Type::SizedInstant(_)
                | Type::Option(_)
                | Type::Ref(_, _)
                | Type::Struct(_)
                | Type::Enum(_)
                | Type::Interface(_)
                | Type::Alias(_, _)
                | Type::Func(_)
                | Type::Param(_)
                | Type::Applied(_, _)
                | Type::Infer(_)
                | Type::InferUnion(_)
                | Type::MarkerHole { .. }
                | Type::Union(_)
                | Type::Intersection(_)
                | Type::Tuple(_)
                | Type::Rational
                | Type::Error
                | Type::SymbolicFloat { .. }
                | Type::Complex(_)
                | Type::SymbolicSigned { .. }
                | Type::SymbolicUnsigned { .. }
                | Type::SymbolicBits { .. }
                | Type::SymbolicDecimal { .. }
                | Type::Space(_)
                | Type::Point(_)
                | Type::Field { .. } => None,
            }
        } else if target_is_value {
            match self.types.get(source_resolved) {
                Type::Promise(_) | Type::PromiseFailable(_, _) => {
                    Some(radix_diagnostics::DiagnosticId::PromiseToValorBoundary)
                }
                Type::Cursor(_) | Type::AsyncCursor(_, _) => {
                    Some(radix_diagnostics::DiagnosticId::CursorToValorBoundary)
                }
                _ if self.value_extraction_contains_non_text_map_key(source_resolved) => {
                    Some(radix_diagnostics::DiagnosticId::ConversionMapKeyNotString)
                }
                // Every remaining source family is not a promise or cursor boundary.
                Type::Primitive(_)
                | Type::TensorEdgePolicy(_)
                | Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::RangedArray { .. }
                | Type::Queue(_)
                | Type::BoundedQueue { .. }
                | Type::Stack(_)
                | Type::BoundedStack { .. }
                | Type::Heap { .. }
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
                | Type::BoundedBytes { .. }
                | Type::Map(_, _)
                | Type::Ledger(_, _)
                | Type::Record(_)
                | Type::Set(_)
                | Type::Tensor(_, _)
                | Type::Vector(_, _)
                | Type::Matrix(_, _)
                | Type::Sparse(_, _)
                | Type::Atomic(_)
                | Type::Range(_, _)
                | Type::SizedNumeric(_, _)
                | Type::Bits(_)
                | Type::Pages { .. }
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt { .. }
                | Type::WitnessRangedInt { .. }
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
                | Type::SizedInstant(_)
                | Type::Option(_)
                | Type::Ref(_, _)
                | Type::Struct(_)
                | Type::Enum(_)
                | Type::Interface(_)
                | Type::Alias(_, _)
                | Type::Func(_)
                | Type::Param(_)
                | Type::Applied(_, _)
                | Type::Infer(_)
                | Type::InferUnion(_)
                | Type::MarkerHole { .. }
                | Type::Union(_)
                | Type::Intersection(_)
                | Type::Tuple(_)
                | Type::Rational
                | Type::Error
                | Type::SymbolicFloat { .. }
                | Type::Complex(_)
                | Type::SymbolicSigned { .. }
                | Type::SymbolicUnsigned { .. }
                | Type::SymbolicBits { .. }
                | Type::SymbolicDecimal { .. }
                | Type::Space(_)
                | Type::Point(_)
                | Type::Field { .. } => None,
            }
        } else {
            None
        };

        if let Some(issue) = issue {
            self.invalid_conversion(issue, span);
            return Some(self.error_type);
        }
        None
    }

    /// A `json`-annotated genus converts to and from the `json` primitive;
    /// any other struct paired with `json` is refused by name. `None` when
    /// the pair is not a struct/`json` pairing at all.
    fn check_json_genus_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        match (
            self.types.get(source_resolved),
            self.types.get(target_resolved),
        ) {
            (Type::Struct(def_id), Type::Primitive(Primitive::Json))
            | (Type::Primitive(Primitive::Json), Type::Struct(def_id)) => {
                if self.nominals.json_structs.contains(def_id) {
                    Some(target_resolved)
                } else {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::JsonClassConversionRequiresJsonAnnotation,
                        span,
                    );
                    Some(self.error_type)
                }
            }
            _ => None,
        }
    }

    /// Whether a `valor ↦ T` extraction asks for a sized numeric this
    /// conversion cannot produce. See
    /// `value_extraction_type_needs_missing_width_runtime` for what counts.
    fn value_extraction_contains_unsupported_sized_numeric(&self, target: TypeId) -> bool {
        let mut seen = handroll::FxHashSet::default();
        self.value_extraction_type_needs_missing_width_runtime(target, false, &mut seen)
    }

    /// `valor ↦ tabula<K, V>` needs a text key in both directions: a
    /// conversion never parses keys, so a non-text key anywhere inside the
    /// value being extracted is the same error. The walk follows the same
    /// supported type forms as `value_extraction_type_needs_missing_width_runtime`
    /// so nested `lista<tabula<numerus, V>>` shapes cannot slip through.
    fn value_extraction_contains_non_text_map_key(&self, ty: TypeId) -> bool {
        let mut seen = handroll::FxHashSet::default();
        self.value_extraction_type_has_non_text_map_key(ty, &mut seen)
    }

    /// Walk the supported positions for non-text map keys: map values,
    /// collection/wrapper elements, declared struct fields, union members, and
    /// applied type arguments. A map's key is tested directly, not recursively.
    /// Unmatched forms, including anonymous records and tuples, are not walked.
    /// `seen` guards recursive types; a repeated node adds no new evidence.
    fn value_extraction_type_has_non_text_map_key(
        &self,
        ty: TypeId,
        seen: &mut handroll::FxHashSet<TypeId>,
    ) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        if !seen.insert(resolved) {
            return false;
        }

        match self.types.get(resolved) {
            Type::Map(key, value) => {
                !self.is_text(*key) || self.value_extraction_type_has_non_text_map_key(*value, seen)
            }
            Type::Array(inner)
            | Type::Set(inner)
            | Type::Tensor(inner, _)
            | Type::Sparse(inner, _)
            | Type::Matrix(inner, _)
            | Type::Vector(inner, _)
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Alias(_, inner)
            | Type::Range(inner, _)
            | Type::Atomic(inner) => self.value_extraction_type_has_non_text_map_key(*inner, seen),
            Type::Struct(def_id) => self.nominals.structs.get(def_id).is_some_and(|fields| {
                fields
                    .fields
                    .values()
                    .any(|field| self.value_extraction_type_has_non_text_map_key(field.ty, seen))
            }),
            Type::Union(types) => types
                .iter()
                .any(|ty| self.value_extraction_type_has_non_text_map_key(*ty, seen)),
            Type::Applied(base, args) => {
                self.value_extraction_type_has_non_text_map_key(*base, seen)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => {
                            self.value_extraction_type_has_non_text_map_key(*id, seen)
                        }
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                            false
                        }
                    })
            }
            // Structured and symbolic carriers carry no text map key here.
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Heap { .. }
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::Ledger(_, _)
            | Type::Record(_)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Func(_)
            | Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Intersection(_)
            | Type::Tuple(_)
            | Type::Rational
            | Type::Error
            | Type::SymbolicFloat { .. }
            | Type::Complex(_)
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Space(_)
            | Type::Point(_)
            | Type::Field { .. } => false,
        }
    }

    /// Recursive half of `value_extraction_contains_unsupported_sized_numeric`.
    /// A sized float in a visited position is unsupported; a sized integer
    /// is unsupported once the position sits inside a container whose
    /// elements materialize at runtime (collections and map slots propagate
    /// the flag, struct fields do not — not verified from this file why the
    /// field position is exempt). Unmatched forms, including tuples and
    /// anonymous records, are not traversed. `seen` guards recursive types;
    /// the flag is part of the key because it changes the verdict.
    fn value_extraction_type_needs_missing_width_runtime(
        &self,
        ty: TypeId,
        inside_from_value_runtime: bool,
        seen: &mut handroll::FxHashSet<(TypeId, bool)>,
    ) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        if !seen.insert((resolved, inside_from_value_runtime)) {
            return false;
        }

        match self.types.get(resolved) {
            Type::SizedNumeric(Primitive::Float, _) => true,
            Type::SizedNumeric(Primitive::Int, _) => inside_from_value_runtime,
            Type::Array(inner)
            | Type::Set(inner)
            | Type::Tensor(inner, _)
            | Type::Sparse(inner, _)
            | Type::Matrix(inner, _)
            | Type::Vector(inner, _)
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Alias(_, inner)
            | Type::Range(inner, _)
            | Type::Atomic(inner) => {
                self.value_extraction_type_needs_missing_width_runtime(*inner, true, seen)
            }
            Type::Map(key, value) => {
                self.value_extraction_type_needs_missing_width_runtime(*key, true, seen)
                    || self.value_extraction_type_needs_missing_width_runtime(*value, true, seen)
            }
            Type::Struct(def_id) => self.nominals.structs.get(def_id).is_some_and(|fields| {
                fields.fields.values().any(|field| {
                    self.value_extraction_type_needs_missing_width_runtime(field.ty, false, seen)
                })
            }),
            Type::Union(types) => types.iter().any(|ty| {
                self.value_extraction_type_needs_missing_width_runtime(
                    *ty,
                    inside_from_value_runtime,
                    seen,
                )
            }),
            Type::Applied(base, args) => {
                self.value_extraction_type_needs_missing_width_runtime(
                    *base,
                    inside_from_value_runtime,
                    seen,
                ) || args.iter().any(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => self
                        .value_extraction_type_needs_missing_width_runtime(
                            *id,
                            inside_from_value_runtime,
                            seen,
                        ),
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => false,
                })
            }
            // Unmatched forms, including tuples and anonymous records, are
            // not traversed (see the fn doc); every variant is named so a new
            // one cannot silently inherit the false verdict.
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Heap { .. }
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::Ledger(_, _)
            | Type::Record(_)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Func(_)
            | Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Intersection(_)
            | Type::Tuple(_)
            | Type::Rational
            | Type::Error
            | Type::SymbolicFloat { .. }
            | Type::Complex(_)
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Space(_)
            | Type::Point(_)
            | Type::Field { .. } => false,
        }
    }

    /// The family-level refusals: numeric and bool sources into `octeti`
    /// without a covering endian row, and `octeti` sources into number,
    /// float, or bool without one. Reports the named issue and returns
    /// `Some(error_type)`, or `None` when neither side is the bytes family
    /// or a hint row covers the pair and checking continues.
    fn check_rejected_primitive_conversion(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let target_family = self.bytes_conversion_family(target_resolved);
        let source_family = self.source_bytes_family_for_scalar_read(source_ty, &target_family);
        // Keyed on the target family, with every source family enumerated:
        // a newly added family cannot silently inherit the fallthrough.
        let issue = match target_family {
            PrimitiveConversionFamily::Bytes => {
                // `inf ↦ octeti via be|le` is the one integer row with a
                // total byte form (minimal two's complement).
                match source_family {
                    PrimitiveConversionFamily::Number
                    | PrimitiveConversionFamily::Float
                    | PrimitiveConversionFamily::Bivalens => (!(self.is_inf_type(source_ty)
                        && (self.conversion_has_endian_hint(params)
                            || self.conversion_has_symbolic_policy(params))))
                    .then_some(radix_diagnostics::DiagnosticId::NumericToBytesUnspecified),
                    PrimitiveConversionFamily::Bytes
                    | PrimitiveConversionFamily::Text
                    | PrimitiveConversionFamily::Ascii
                    | PrimitiveConversionFamily::Regex
                    | PrimitiveConversionFamily::Other => None,
                }
            }
            PrimitiveConversionFamily::Number => match source_family {
                PrimitiveConversionFamily::Bytes => {
                    self.bytes_to_number_issue(source, source_ty, target_resolved, params)
                }
                PrimitiveConversionFamily::Number
                | PrimitiveConversionFamily::Float
                | PrimitiveConversionFamily::Bivalens
                | PrimitiveConversionFamily::Text
                | PrimitiveConversionFamily::Ascii
                | PrimitiveConversionFamily::Regex
                | PrimitiveConversionFamily::Other => None,
            },
            PrimitiveConversionFamily::Float => match source_family {
                PrimitiveConversionFamily::Bytes => {
                    self.bytes_to_float_issue(source, source_ty, target_resolved, params)
                }
                PrimitiveConversionFamily::Number
                | PrimitiveConversionFamily::Float
                | PrimitiveConversionFamily::Bivalens
                | PrimitiveConversionFamily::Text
                | PrimitiveConversionFamily::Ascii
                | PrimitiveConversionFamily::Regex
                | PrimitiveConversionFamily::Other => None,
            },
            PrimitiveConversionFamily::Bivalens => match source_family {
                PrimitiveConversionFamily::Bytes => {
                    Some(radix_diagnostics::DiagnosticId::BytesToBoolUnsupported)
                }
                PrimitiveConversionFamily::Number
                | PrimitiveConversionFamily::Float
                | PrimitiveConversionFamily::Bivalens
                | PrimitiveConversionFamily::Text
                | PrimitiveConversionFamily::Ascii
                | PrimitiveConversionFamily::Regex
                | PrimitiveConversionFamily::Other => None,
            },
            PrimitiveConversionFamily::Text
            | PrimitiveConversionFamily::Ascii
            | PrimitiveConversionFamily::Regex
            | PrimitiveConversionFamily::Other => None,
        };

        if let Some(issue) = issue {
            self.invalid_conversion(issue, span);
            return Some(self.error_type);
        }
        None
    }

    /// Check scalar integer byte decoding's hint and statically known length.
    ///
    /// `None` means no static refusal, not a known live length: unknown lengths
    /// remain runtime checks. A hinted `inf` target accepts any byte count;
    /// bounded integer targets require 2/4/8-byte endian widths. A literal or
    /// index window must match exactly, while a bounded carrier's capacity is
    /// only an upper bound and is refused only when too small.
    fn bytes_to_number_issue(
        &self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
    ) -> Option<radix_diagnostics::DiagnosticId> {
        endian_scalar_read_issue(
            self.conversion_has_endian_hint(params) || self.conversion_has_symbolic_policy(params),
            self.is_inf_type(target_resolved),
            endian_read_width_bytes(self.types.get(target_resolved)),
            self.static_bytes_window_len(source),
            self.bounded_bytes_literal_capacity(source_ty),
            radix_diagnostics::DiagnosticId::BytesToIntUnspecified,
        )
    }

    /// Check scalar float byte decoding for an explicit endian hint and f32/f64
    /// width. A known literal/window length must match exactly; a literal
    /// bounded capacity need only be large enough. `None` leaves the live byte
    /// count to runtime, rather than proving that it equals the target width.
    fn bytes_to_float_issue(
        &self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
    ) -> Option<radix_diagnostics::DiagnosticId> {
        endian_scalar_read_issue(
            self.conversion_has_endian_hint(params) || self.conversion_has_symbolic_policy(params),
            false,
            endian_read_width_bytes(self.types.get(target_resolved)),
            self.static_bytes_window_len(source),
            self.bounded_bytes_literal_capacity(source_ty),
            radix_diagnostics::DiagnosticId::BytesToFloatUnspecified,
        )
    }

    /// Literal byte capacity of a bounded `octeti<N>` source. A read whose
    /// target width exceeds the carrier capacity can never succeed: an
    /// `octeti<2>` holds at most two bytes, so `↦ u32` fails closed at
    /// typecheck. A capacity larger than `need` stays accepted (the live
    /// length may equal `need`, checked at run time).
    fn bounded_bytes_literal_capacity(&self, source_ty: TypeId) -> Option<usize> {
        match self.types.get(self.resolve_inferred_type(source_ty)) {
            Type::BoundedBytes { capacity } => match self.types.get_index(*capacity) {
                IndexExpr::Literal(capacity) => usize::try_from(*capacity).ok(),
                _ => None,
            },
            // No other carrier is a bounded byte list.
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Heap { .. }
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Record(_)
            | Type::Set(_)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Tensor(_, _)
            | Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::Sparse(_, _)
            | Type::Atomic(_)
            | Type::Range(_, _)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Option(_)
            | Type::Ref(_, _)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Alias(_, _)
            | Type::Func(_)
            | Type::Param(_)
            | Type::Applied(_, _)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Union(_)
            | Type::Intersection(_)
            | Type::Tuple(_)
            | Type::Rational
            | Type::Error
            | Type::SymbolicFloat { .. }
            | Type::Complex(_)
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Space(_)
            | Type::Point(_)
            | Type::Field { .. } => None,
        }
    }

    /// Whether a `be` clause is among `params` (the record row admits `le` only).
    fn conversion_has_big_endian_hint(&self, params: &[Symbol]) -> bool {
        let Some(interner) = self.interner else {
            return false;
        };
        params.iter().any(|param| interner.resolve(*param) == "be")
    }

    /// Whether the clause is exactly one byte-order hint (`via le` / `via be`).
    ///
    /// One-byte rows accept this clause as an optional no-op; any other hint list on them
    /// stays refused.
    pub(super) fn conversion_is_byte_order_only(&self, params: &[Symbol]) -> bool {
        params.len() == 1 && self.conversion_has_endian_hint(params)
    }

    /// Whether any `via` parameter names `be` or `le`.
    ///
    /// Symbols must come from the checker's interner. An empty slice or absent
    /// interner yields `false`; this membership query does not reject extra or
    /// conflicting hint names, validate width, or emit diagnostics.
    pub(super) fn conversion_has_endian_hint(&self, params: &[Symbol]) -> bool {
        let Some(interner) = self.interner else {
            return false;
        };
        params
            .iter()
            .any(|param| matches!(interner.resolve(*param), "be" | "le"))
    }

    /// Whether any `via` parameter carries an unresolved explicit policy parameter.
    pub(super) fn conversion_has_symbolic_policy(&self, params: &[Symbol]) -> bool {
        self.interner.is_some_and(|interner| {
            params
                .iter()
                .any(|param| radix_types::parse_explicit_policy(interner.resolve(*param)).is_some())
        })
    }

    /// Require explicit rounding for classified real-to-integer conversions.
    ///
    /// A float/decimal fact paired with an integer-family target (`numerus`,
    /// sized integers, `inf`, wrapping/saturating words) needs a recognized
    /// `floor`/`ceil`/`half_even`/`trunc` hint. Missing rounding and rounding on
    /// an inapplicable pair receive different named diagnostics.
    /// `Ok(true)` means a rounding hint was accepted; `Ok(false)` means this
    /// pair does not require rounding and none was supplied. `Err(())` means
    /// the missing/inapplicable hint diagnostic has already been appended.
    /// Recognition depends on `numeric_fact` and the available interner; this
    /// helper does not reject unrelated extra hints.
    pub(super) fn check_rounding_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Result<bool, ()> {
        let hint = self.interner.and_then(|interner| {
            params
                .iter()
                .find_map(|param| match interner.resolve(*param) {
                    "floor" => Some("floor"),
                    "ceil" => Some("ceil"),
                    "half_even" => Some("half_even"),
                    "trunc" => Some("trunc"),
                    _ => None,
                })
        });
        // A marked policy is not a concrete rounding word. Its compatibility is
        // deferred to specialization, but it can satisfy the presence requirement.
        let symbolic_policy = self.conversion_has_symbolic_policy(params);
        let source = self.peel_alias_chain(self.resolve_inferred_type(source_ty));
        let from_real = self.is_float(source)
            || self.is_decimal_param_type(source)
            || matches!(
                numeric_fact(self.types.get(source)).map(|fact| fact.family),
                Some(NumericFactFamily::Float { .. } | NumericFactFamily::Decimal)
            );
        let to_integer = self.is_integer_conversion_operand(target_resolved);
        if symbolic_policy && hint.is_none() && from_real && to_integer {
            return Ok(true);
        }
        match rounding_conversion_issue(from_real, to_integer, hint.is_some()) {
            Some(radix_diagnostics::DiagnosticId::FloatToIntegerRequiresRounding) => {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::FloatToIntegerRequiresRounding,
                    span,
                );
                Err(())
            }
            Some(issue) => {
                self.invalid_conversion_with_args(
                    issue,
                    span,
                    // `rounding_conversion_issue` reports a hint issue only
                    // when a rounding hint is present.
                    &[("hint", hint.unwrap_or_default())],
                );
                Err(())
            }
            None => Ok(from_real && to_integer),
        }
    }

    /// Select the radix/endian refusal for a direct decimal number target.
    ///
    /// Only recognized `hex`/`bin`/`oct` and `be`/`le` spellings are refused;
    /// other hints, an absent interner, or another target produce `None`.
    /// Radix parsing and endian unpacking are integer-family operations here,
    /// not a decimal representation choice.
    fn decimal_target_hint_issue(
        &self,
        target_resolved: TypeId,
        params: &[Symbol],
    ) -> Option<radix_diagnostics::DiagnosticId> {
        let is_decimal_target = matches!(
            self.types.get(target_resolved),
            Type::Primitive(Primitive::Decimal)
                | Type::SizedNumeric(Primitive::Int, _)
                    if matches!(
                        self.types.get(target_resolved),
                        Type::Primitive(Primitive::Decimal)
                    ) || matches!(
                        self.types.get(target_resolved),
                        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
                    )
        ) || self.is_decimal_param_type(target_resolved);
        let interner = self.interner?;
        decimal_target_policy_issue(
            is_decimal_target,
            params.iter().map(|param| interner.resolve(*param)),
        )
    }

    /// Recognize integer digit packing into `ascii<N>` with a radix hint.
    ///
    /// `N` supplies digit capacity, not the format; the first recognized hint
    /// selects radix 2, 8, or 16. Direct decimal and non-integer-family sources
    /// are refused. Without recovery, a syntactic negative/oversized literal
    /// is a static error. With recovery those failures remain runtime outcomes.
    /// A nonnegative integer literal can constrain a capacity hole to its digit
    /// count; runtime sources leave the hole for finalization to diagnose.
    /// `None` means no format hint or a target outside this row.
    fn check_ascii_format_pack_conversion(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        has_recovery: bool,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !self.conversion_has_ascii_format_hint(params) {
            return None;
        }
        // `conversion_has_ascii_format_hint` and `ascii_format_radix` recognize
        // the same three spellings; an absent interner is the only `None` here.
        let Some(radix) = self.ascii_format_radix(params) else {
            return None;
        };
        match self.types.get(target_resolved) {
            Type::BoundedAscii { capacity } => {
                let capacity = *capacity;
                if !matches!(
                    self.primitive_conversion_family(source_ty),
                    PrimitiveConversionFamily::Number
                ) {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::UnsupportedConversion,
                        span,
                    );
                    return Some(self.error_type);
                }
                // `n ↦ ascii<N> via hex` is integer digit packing; a scaled
                // decimal has no radix digits.
                if matches!(
                    self.types.get(self.resolve_inferred_type(source_ty)),
                    Type::Primitive(Primitive::Decimal)
                ) || matches!(
                    self.types.get(self.resolve_inferred_type(source_ty)),
                    Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
                ) || self.is_decimal_param_type(source_ty)
                {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::DecimalRadixHintRejected,
                        span,
                    );
                    return Some(self.error_type);
                }

                // A hole is a const-folding witness, not a runtime capacity
                // inference. A literal number source supplies the digit count
                // through the shared index unifier; a runtime source keeps the
                // hole open so finalization reports the established
                // bounded_capacity_unsolved diagnostic.
                let resolved_capacity = self.resolve_index(capacity);
                if self.is_unresolved_index_hole(resolved_capacity) {
                    if let Some(value) = static_integer_magnitude(source) {
                        if value >= 0 {
                            let digits = ascii_pack_digit_count(value.unsigned_abs(), radix);
                            let witness = self.types.intern_index(IndexExpr::Literal(digits));
                            self.constrain_index_equal(capacity, witness, span);
                        } else if !has_recovery {
                            self.invalid_conversion(
                                radix_diagnostics::DiagnosticId::AsciiPackNegativeSource,
                                span,
                            );
                            return Some(self.error_type);
                        }
                    }
                    return Some(target_resolved);
                }

                if !has_recovery
                    && let Some(issue) = ascii_format_pack_const_issue(
                        self.types,
                        source,
                        resolved_capacity,
                        self.ascii_format_radix(params),
                    )
                {
                    self.invalid_conversion(issue, span);
                    return Some(self.error_type);
                }
                Some(target_resolved)
            }
            Type::Primitive(Primitive::Ascii) => {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::SemanticAsciiFormatHintNotCapacity016,
                    span,
                );
                Some(self.error_type)
            }
            // Other targets do not carry an ASCII pack row.
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Heap { .. }
            | Type::BoundedString { .. }
            | Type::BoundedBytes { .. }
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Record(_)
            | Type::Set(_)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Tensor(_, _)
            | Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::Sparse(_, _)
            | Type::Atomic(_)
            | Type::Range(_, _)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Option(_)
            | Type::Ref(_, _)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Alias(_, _)
            | Type::Func(_)
            | Type::Param(_)
            | Type::Applied(_, _)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Union(_)
            | Type::Intersection(_)
            | Type::Tuple(_)
            | Type::Rational
            | Type::Error
            | Type::SymbolicFloat { .. }
            | Type::Complex(_)
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Space(_)
            | Type::Point(_)
            | Type::Field { .. } => None,
        }
    }

    /// Whether a `hex`/`bin`/`oct` format clause is among the `via` params
    /// (`crate::numeric_width::is_ascii_format_hint` owns the accepted
    /// spellings). With no interner available no hint is seen.
    fn conversion_has_ascii_format_hint(&self, params: &[Symbol]) -> bool {
        let Some(interner) = self.interner else {
            return false;
        };
        params
            .iter()
            .any(|param| crate::numeric_width::is_ascii_format_hint(interner.resolve(*param)))
    }

    /// The radix of the first `hex`/`bin`/`oct` format clause in `params` —
    /// 16, 2, or 8. `None` with no clause or no interner.
    fn ascii_format_radix(&self, params: &[Symbol]) -> Option<u32> {
        let interner = self.interner?;
        ascii_format_policy_radix(params.iter().map(|param| interner.resolve(*param)))
    }

    /// Compile-time window length: a whole byte-list literal, or a constant
    /// `lo‥hi` / `lo…hi` index. Unknown length is a runtime check.
    fn static_bytes_window_len(&self, source: &HirExpression) -> Option<usize> {
        match &source.kind {
            HirExpressionKind::Literal(HirLiteral::Bytes(sym)) => {
                let raw = self.interned_literal_payload(*sym)?;
                radix_lexer::byte_literal::decode_hex_bytes(raw)
                    .ok()
                    .map(|bytes| bytes.len())
            }
            HirExpressionKind::Index(_, index) => static_exclusive_range_len(index),
            _ => None,
        }
    }

    /// Reject a crossing involving exactly one direct `Type::Promissum`.
    ///
    /// Both-promises and neither-promise pairs return `None` for continued
    /// checking. `PromissumFailable` is not classified by this particular guard;
    /// it is recognized separately by the `valor` and collection checks.
    fn check_promissum_conversion_boundary(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        let source_promissum = matches!(self.types.get(source_resolved), Type::Promise(_));
        let target_promissum = matches!(self.types.get(target_resolved), Type::Promise(_));

        let issue = match (source_promissum, target_promissum) {
            (false, true) => Some(radix_diagnostics::DiagnosticId::PromiseTargetBoundary),
            (true, false) => Some(radix_diagnostics::DiagnosticId::PromiseSourceBoundary),
            _ => None,
        };

        if let Some(issue) = issue {
            self.invalid_conversion(issue, span);
            return Some(self.error_type);
        }
        None
    }

    /// Recognize a bounded ASCII bridge, leaving value copying to lowering.
    ///
    /// Covers bounded-to-bounded resizing, bounded-to-bare ASCII/text, and bare
    /// ASCII-to-bounded. It does not prove a live prefix fits the destination;
    /// only literal overflow is checked separately by this dispatcher.
    fn is_bounded_ascii_conversion(&self, source_ty: TypeId, target_ty: TypeId) -> bool {
        matches!(
            (
                self.types.get(self.resolve_inferred_type(source_ty)),
                self.types.get(self.resolve_inferred_type(target_ty)),
            ),
            (Type::BoundedAscii { .. }, Type::BoundedAscii { .. })
                | (
                    Type::BoundedAscii { .. },
                    Type::Primitive(Primitive::Ascii | Primitive::String)
                )
                | (Type::Primitive(Primitive::Ascii), Type::BoundedAscii { .. })
        )
    }

    /// Diagnose literal overflow into the matching bounded string family.
    ///
    /// ASCII literals measure decoded bytes; text literals count Unicode scalar
    /// values, not UTF-8 bytes. Only a matching literal kind, available payload,
    /// and resolved literal capacity permit the static comparison. `None` means
    /// no overflow was established, including missing facts or decode failure;
    /// `Some(error_type)` carries a capacity diagnostic. Other cases remain
    /// subject to their literal diagnostics and runtime carrier checks.
    fn check_bounded_string_literal_overflow(
        &mut self,
        source: &HirExpression,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let HirExpressionKind::Literal(literal) = &source.kind else {
            return None;
        };
        let (sym, ascii) = match literal {
            HirLiteral::Ascii(sym) => (*sym, true),
            HirLiteral::String(sym) => (*sym, false),
            // Only string-like literals carry a bounded-carrier capacity; the
            // remaining literal kinds are enumerated so a new kind cannot
            // silently fall through.
            HirLiteral::Int(_)
            | HirLiteral::IntText { .. }
            | HirLiteral::BigInt(_)
            | HirLiteral::Infinity
            | HirLiteral::NaN
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. }
            | HirLiteral::Bytes(_)
            | HirLiteral::JsonValue(_)
            | HirLiteral::Regex(_, _)
            | HirLiteral::Bool(_)
            | HirLiteral::Nil => return None,
        };
        let target = self.types.get(self.resolve_inferred_type(target_resolved));
        let capacity = match target {
            Type::BoundedAscii { capacity } if ascii => *capacity,
            Type::BoundedString { capacity } if !ascii => *capacity,
            // A guarded arm above falls through when the literal kind differs;
            // every variant is named so a new one is decided here.
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Heap { .. }
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Record(_)
            | Type::Set(_)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Tensor(_, _)
            | Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::Sparse(_, _)
            | Type::Atomic(_)
            | Type::Range(_, _)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Option(_)
            | Type::Ref(_, _)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Alias(_, _)
            | Type::Func(_)
            | Type::Param(_)
            | Type::Applied(_, _)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Union(_)
            | Type::Intersection(_)
            | Type::Tuple(_)
            | Type::Rational
            | Type::Error
            | Type::SymbolicFloat { .. }
            | Type::Complex(_)
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Space(_)
            | Type::Point(_)
            | Type::Field { .. } => return None,
        };
        let resolved_capacity = self.resolve_index(capacity);
        let IndexExpr::Literal(capacity) = self.types.get_index(resolved_capacity) else {
            return None;
        };
        let raw = self.interned_literal_payload(sym)?;
        let decoded_len: u64 = if ascii {
            radix_lexer::ascii_literal::decode_ascii_literal(raw)
                .ok()?
                .len() as u64
        } else {
            radix_lexer::string_literal::decode_textus_literal(raw)
                .chars()
                .count() as u64
        };
        if decoded_len > *capacity {
            let issue = if ascii {
                radix_diagnostics::DiagnosticId::AsciiLiteralTooLong
            } else {
                radix_diagnostics::DiagnosticId::StringLiteralTooLong
            };
            self.invalid_operand_types_with_args(
                issue,
                span,
                &[("capacity", capacity.to_string())],
            );
            return Some(self.error_type);
        }
        if decoded_len < *capacity {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
                span,
            );
            return Some(self.error_type);
        }
        None
    }

    /// The explicit bounded-byte bridges. Bounded → unbounded copies the
    /// initialized prefix; unbounded → bounded keeps `N` for the host carrier
    /// to enforce with a fail-closed overflow when `len > N`.
    fn is_bounded_bytes_conversion(&self, source_ty: TypeId, target_ty: TypeId) -> bool {
        matches!(
            (
                self.types.get(self.resolve_inferred_type(source_ty)),
                self.types.get(self.resolve_inferred_type(target_ty)),
            ),
            (Type::BoundedBytes { .. }, Type::Primitive(Primitive::Bytes))
                | (Type::Primitive(Primitive::Bytes), Type::BoundedBytes { .. })
        )
    }

    /// The explicit bounded-text bridges. Bounded → unbounded copies the
    /// initialized scalar prefix; unbounded → bounded keeps `N` for the host
    /// carrier to enforce with a fail-closed overflow.
    fn is_bounded_text_conversion(&self, source_ty: TypeId, target_ty: TypeId) -> bool {
        matches!(
            (
                self.types.get(self.resolve_inferred_type(source_ty)),
                self.types.get(self.resolve_inferred_type(target_ty)),
            ),
            (
                Type::BoundedString { .. },
                Type::Primitive(Primitive::String)
            ) | (
                Type::Primitive(Primitive::String),
                Type::BoundedString { .. }
            )
        )
    }

    /// `[a, b, c] ↦ list<T, size lo‥hi>`: a list literal's length is known when
    /// nothing is spread into it, so a length outside the target's range is
    /// refused here (`Some(error)`); every other source is checked when the
    /// conversion runs.
    fn check_ranged_literal_conversion(
        &mut self,
        source: &HirExpression,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let target = self.resolve_inferred_type(target_resolved);
        if !matches!(self.types.get(target), Type::RangedArray { .. }) {
            return None;
        }
        let HirExpressionKind::Array(elements) = &source.kind else {
            return None;
        };
        if !elements
            .iter()
            .all(|element| matches!(element, HirArrayElement::Expr(_)))
        {
            return None;
        }
        let checked = self.check_ranged_literal_length(target, elements.len(), span);
        (checked == self.error_type).then_some(checked)
    }

    /// The explicit bounded-list bridges. Bounded → unbounded copies the
    /// initialized prefix; unbounded → bounded keeps `N` for the host carrier
    /// to enforce with a fail-closed overflow.
    fn is_bounded_list_conversion(&self, source_ty: TypeId, target_ty: TypeId) -> bool {
        match (
            self.types.get(self.resolve_inferred_type(source_ty)),
            self.types.get(self.resolve_inferred_type(target_ty)),
        ) {
            (
                Type::BoundedArray { element: from, .. } | Type::RangedArray { element: from, .. },
                Type::Array(to),
            )
            | (
                Type::Array(from),
                Type::BoundedArray { element: to, .. } | Type::RangedArray { element: to, .. },
            ) => self.types.equals(*from, *to),
            // A length range converts to and from the bounded list and to
            // another range: the destination range is checked when the
            // conversion runs.
            (
                Type::BoundedArray { element: from, .. } | Type::RangedArray { element: from, .. },
                Type::RangedArray { element: to, .. },
            )
            | (Type::RangedArray { element: from, .. }, Type::BoundedArray { element: to, .. }) => {
                self.types.equals(*from, *to)
            }
            _ => false,
        }
    }

    /// The byte carrier behind a read-only byte view; other types are returned
    /// unchanged. A view source converts through the same endian decode rows as
    /// the bounded byte list it names.
    fn byte_view_source_type(&self, ty: TypeId) -> TypeId {
        let (marker, payload) = self.types.peel_access_marker(ty);
        if marker.is_some() && self.is_byte_view_payload(payload) {
            payload
        } else {
            ty
        }
    }

    /// Whether `ty` is a bounded or unbounded byte-list payload.
    fn is_byte_view_payload(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Array(element) | Type::BoundedArray { element, .. } => matches!(
                self.types.get(self.resolve_inferred_type(*element)),
                Type::Bits(radix_types::BitsWidth::B8)
            ),
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
            // No other carrier is a byte-list payload.
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Heap { .. }
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Record(_)
            | Type::Set(_)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Tensor(_, _)
            | Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::Sparse(_, _)
            | Type::Atomic(_)
            | Type::Range(_, _)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Option(_)
            | Type::Ref(_, _)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Alias(_, _)
            | Type::Func(_)
            | Type::Param(_)
            | Type::Applied(_, _)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Union(_)
            | Type::Intersection(_)
            | Type::Tuple(_)
            | Type::Rational
            | Type::Error
            | Type::SymbolicFloat { .. }
            | Type::Complex(_)
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Space(_)
            | Type::Point(_)
            | Type::Field { .. } => false,
        }
    }

    /// The scalar family of a type for the refusing rows (see
    /// `PrimitiveConversionFamily`); a byte list reads as the bytes family
    /// and everything off the scalar map is `Other`.
    fn primitive_conversion_family(&self, ty: TypeId) -> PrimitiveConversionFamily {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Primitive(
                Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Decimal,
            )
            | Type::SizedNumeric(Primitive::Int, _)
            | Type::RangedInt { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicDecimal { .. } => PrimitiveConversionFamily::Number,
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SymbolicFloat { .. } => PrimitiveConversionFamily::Float,
            Type::Param(sym) if self.is_float_param_symbol(*sym) => {
                PrimitiveConversionFamily::Float
            }
            Type::Param(sym) if self.is_decimal_param_symbol(*sym) => {
                PrimitiveConversionFamily::Number
            }
            Type::Primitive(Primitive::Bool) => PrimitiveConversionFamily::Bivalens,
            Type::Primitive(Primitive::String) => PrimitiveConversionFamily::Text,
            Type::Primitive(Primitive::Ascii) => PrimitiveConversionFamily::Ascii,
            // `string[1]` and `ascii[1]` share their family's conversion rules
            // for widening and digit/code-point rows.
            Type::BoundedString { capacity }
                if matches!(self.types.get_index(*capacity), IndexExpr::Literal(1)) =>
            {
                PrimitiveConversionFamily::Text
            }
            Type::BoundedAscii { capacity }
                if matches!(self.types.get_index(*capacity), IndexExpr::Literal(1)) =>
            {
                PrimitiveConversionFamily::Ascii
            }
            Type::Primitive(Primitive::Bytes) => PrimitiveConversionFamily::Bytes,
            // `octeti` (en `bytes`) is `lista<b8>`: the byte-string family.
            Type::Array(element)
                if self.bits_width_of(*element) == Some(radix_types::BitsWidth::B8) =>
            {
                PrimitiveConversionFamily::Bytes
            }
            Type::Primitive(Primitive::Regex) => PrimitiveConversionFamily::Regex,
            // Everything else — guarded-off scalars, structured carriers,
            // nominals, parameters, and symbolic non-numeric forms — has no
            // scalar family here; every variant is named so a new one must be
            // classified deliberately.
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Heap { .. }
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Record(_)
            | Type::Set(_)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Tensor(_, _)
            | Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::Sparse(_, _)
            | Type::Atomic(_)
            | Type::Range(_, _)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::WitnessRangedInt { .. }
            | Type::SizedInstant(_)
            | Type::Option(_)
            | Type::Ref(_, _)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Alias(_, _)
            | Type::Func(_)
            | Type::Param(_)
            | Type::Applied(_, _)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Union(_)
            | Type::Intersection(_)
            | Type::Tuple(_)
            | Type::Rational
            | Type::Error
            | Type::Complex(_)
            | Type::SymbolicBits { .. }
            | Type::Space(_)
            | Type::Point(_)
            | Type::Field { .. } => PrimitiveConversionFamily::Other,
        }
    }

    /// Whether `ty` is `lista<u8>` (or `lista<u8, size N>`): an unsigned 8-bit
    /// integer list that decodes as a scalar with `via le|be` just like `octeti`.
    fn is_u8_byte_list(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Array(element) | Type::BoundedArray { element, .. } => matches!(
                self.types.get(self.resolve_inferred_type(*element)),
                Type::SizedNumeric(Primitive::Int, NumericWidth::U8)
            ),
            // No other carrier is a byte list.
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Heap { .. }
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Record(_)
            | Type::Set(_)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Tensor(_, _)
            | Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::Sparse(_, _)
            | Type::Atomic(_)
            | Type::Range(_, _)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Option(_)
            | Type::Ref(_, _)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Alias(_, _)
            | Type::Func(_)
            | Type::Param(_)
            | Type::Applied(_, _)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Union(_)
            | Type::Intersection(_)
            | Type::Tuple(_)
            | Type::Rational
            | Type::Error
            | Type::SymbolicFloat { .. }
            | Type::Complex(_)
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Space(_)
            | Type::Point(_)
            | Type::Field { .. } => false,
        }
    }

    /// A bounded `octeti<N>` or `lista<u8>` source routes to the endian-decode
    /// rows when the target is a numeric scalar; every other pair (bool, text,
    /// ascii, list-to-list) keeps its ordinary family.
    fn source_bytes_family_for_scalar_read(
        &self,
        source_ty: TypeId,
        target_family: &PrimitiveConversionFamily,
    ) -> PrimitiveConversionFamily {
        let resolved = self.resolve_inferred_type(source_ty);
        if matches!(
            target_family,
            PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float
        ) && (matches!(self.types.get(resolved), Type::BoundedBytes { .. })
            || self.is_u8_byte_list(source_ty))
        {
            PrimitiveConversionFamily::Bytes
        } else {
            self.bytes_conversion_family(source_ty)
        }
    }

    /// Whether a `via` hint that reached the scalar fallback belongs to one
    /// of its remaining hint-bearing rows (`inf ↔ bytes via le|be`,
    /// `bytes ↦ numeric via le|be`, or `text ↦ integer via hex|bin|oct`).
    fn conversion_fallback_hint_allowed(
        &self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
    ) -> bool {
        let source_resolved = self.resolve_inferred_type(source_ty);
        let target_family = self.bytes_conversion_family(target_resolved);
        let source_family = self.source_bytes_family_for_scalar_read(source_ty, &target_family);
        if self.is_inf_type(source_ty)
            && matches!(target_family, PrimitiveConversionFamily::Bytes)
            && self.conversion_has_endian_hint(params)
        {
            return true;
        }
        if matches!(source_family, PrimitiveConversionFamily::Bytes)
            && matches!(
                target_family,
                PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float
            )
            && self.conversion_has_endian_hint(params)
        {
            return true;
        }
        let source_is_text = matches!(
            self.types.get(self.peel_alias_chain(source_resolved)),
            Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedAscii { .. }
                | Type::BoundedString { .. }
        );
        source_is_text
            && self.is_integer_conversion_operand(target_resolved)
            && self.conversion_has_ascii_format_hint(params)
    }

    /// Admit fallback only after specialized refusals have had precedence.
    ///
    /// Equality, dynamic/unknown/parameter escapes, structural families, and
    /// recognized scalar pairs can continue to lowering. Records and saturating
    /// words have narrower rules before those escapes. This is not a complete
    /// conversion table: returning `true` relies on the earlier family guards
    /// and establishes neither a runtime representation nor infallibility.
    fn conversion_fallback_allowed(&self, source_ty: TypeId, target_resolved: TypeId) -> bool {
        let source = self.resolve_inferred_type(source_ty);
        let target = target_resolved;

        if self.types.equals(source, target) {
            return true;
        }

        if self.is_record_type(source) || self.is_record_type(target) {
            return false;
        }

        // `saturatus<W>` converts only to and from integer families (a
        // range-checked narrowing, never a clamp or a text parse).
        if self.is_saturating_word(source) || self.is_saturating_word(target) {
            return self.is_integer_conversion_operand(source)
                && self.is_integer_conversion_operand(target);
        }

        for ty in [source, target] {
            match self.types.get(ty) {
                Type::Primitive(Primitive::Value | Primitive::Unknown)
                | Type::Param(_)
                | Type::Infer(_) => return true,
                // Every other variant is named so a new one cannot silently
                // skip the blocking decision below.
                Type::Primitive(_)
                | Type::TensorEdgePolicy(_)
                | Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::RangedArray { .. }
                | Type::Queue(_)
                | Type::BoundedQueue { .. }
                | Type::Stack(_)
                | Type::BoundedStack { .. }
                | Type::Heap { .. }
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
                | Type::BoundedBytes { .. }
                | Type::Map(_, _)
                | Type::Ledger(_, _)
                | Type::Record(_)
                | Type::Set(_)
                | Type::Promise(_)
                | Type::PromiseFailable(_, _)
                | Type::Cursor(_)
                | Type::AsyncCursor(_, _)
                | Type::Tensor(_, _)
                | Type::Vector(_, _)
                | Type::Matrix(_, _)
                | Type::Sparse(_, _)
                | Type::Atomic(_)
                | Type::Range(_, _)
                | Type::SizedNumeric(_, _)
                | Type::Bits(_)
                | Type::Pages { .. }
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt { .. }
                | Type::WitnessRangedInt { .. }
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
                | Type::SizedInstant(_)
                | Type::Option(_)
                | Type::Ref(_, _)
                | Type::Struct(_)
                | Type::Enum(_)
                | Type::Interface(_)
                | Type::Alias(_, _)
                | Type::Func(_)
                | Type::Applied(_, _)
                | Type::InferUnion(_)
                | Type::MarkerHole { .. }
                | Type::Union(_)
                | Type::Intersection(_)
                | Type::Tuple(_)
                | Type::Rational
                | Type::Error
                | Type::SymbolicFloat { .. }
                | Type::Complex(_)
                | Type::SymbolicSigned { .. }
                | Type::SymbolicUnsigned { .. }
                | Type::SymbolicBits { .. }
                | Type::SymbolicDecimal { .. }
                | Type::Space(_)
                | Type::Point(_)
                | Type::Field { .. } => {}
            }
        }

        // Collection and structural types have their own conversion rules
        // handled by earlier specialized checks — don't block them here.
        if self.is_structural_or_collection_type(source)
            || self.is_structural_or_collection_type(target)
        {
            return true;
        }

        // Bounded `octeti<N>` → numeric scalar is the endian-decode read row
        // vetted by `check_rejected_primitive_conversion` above; the fallback
        // need not re-judge the family.
        if matches!(self.types.get(source), Type::BoundedBytes { .. })
            && matches!(
                self.primitive_conversion_family(target),
                PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float
            )
        {
            return true;
        }

        let source_family = self.primitive_conversion_family(source);
        let target_family = self.primitive_conversion_family(target);
        let is_scalar = |family: PrimitiveConversionFamily, ty: TypeId| -> bool {
            !matches!(family, PrimitiveConversionFamily::Other)
                || matches!(
                    self.types.get(ty),
                    Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
                )
        };
        is_scalar(source_family, source) && is_scalar(target_family, target)
    }

    /// Specialized conversion rules for these types are handled earlier.
    fn is_structural_or_collection_type(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(ty),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::RangedArray { .. }
                | Type::Set(_)
                | Type::Map(_, _)
                | Type::Tensor(_, _)
                | Type::Cursor(_)
                | Type::AsyncCursor(_, _)
                | Type::Promise(_)
                | Type::PromiseFailable(_, _)
                | Type::Vector(_, _)
                | Type::Matrix(_, _)
                | Type::Sparse(_, _)
                | Type::Option(_)
                | Type::Ref(_, _)
                | Type::Atomic(_)
                | Type::Range(..)
                | Type::Alias(_, _)
                | Type::Union(_)
                | Type::Tuple(_)
                | Type::ModularWord(_)
                | Type::RangedInt { .. }
                | Type::WitnessRangedInt { .. }
        )
    }

    /// Walk only `Type::Alias` wrappers to their underlying type.
    ///
    /// Applied aliases, access markers, and inference substitutions are not
    /// expanded here. The caller must ensure an acyclic alias chain; unlike
    /// `resolve_inferred_type`, this query leaves inference variables untouched.
    /// Make `peel_alias_chain` visible to sibling typecheck helpers.
    pub(super) fn peel_alias_chain(&self, ty: TypeId) -> TypeId {
        let mut ty = ty;
        while let Type::Alias(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        ty
    }

    /// Whether a type selects wrapping or saturating integer target behavior.
    ///
    /// Peels alias wrappers, including ranged cells with either policy. This
    /// classification says nothing about source finiteness: rounded float
    /// sources have a separate NaN/infinity failure check.
    pub(super) fn is_policy_word(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.peel_alias_chain(ty)),
            Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt {
                    policy: radix_types::IntPolicy::Wrapping | radix_types::IntPolicy::Saturating,
                    ..
                }
                | Type::WitnessRangedInt {
                    policy: radix_types::IntPolicy::Wrapping | radix_types::IntPolicy::Saturating,
                    ..
                }
        )
    }

    /// A float source into a policy word can fail at run time (NaN, ±∞)
    /// unless the source is a finite literal.
    fn float_word_conversion_can_fail(&self, source: &HirExpression, source_ty: TypeId) -> bool {
        let source_ty = self.peel_alias_chain(self.resolve_inferred_type(source_ty));
        (matches!(
            self.types.get(source_ty),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        ) || self.is_float_param_type(source_ty))
            && static_float_magnitude(source).is_none_or(|value| !value.is_finite())
    }

    /// Sources of a `wrapping`/`saturating` conversion: integers of any policy
    /// family, and `d64`. Float and other sources are not admitted.
    fn is_policy_word_conversion_source(&self, ty: TypeId) -> bool {
        let ty = self.resolve_inferred_type(ty);
        self.is_integer_conversion_operand(ty)
            || self.is_decimal_param_type(ty)
            || matches!(
                self.types.get(self.peel_alias_chain(ty)),
                Type::Primitive(Primitive::Decimal)
            )
            || matches!(
                self.types.get(self.peel_alias_chain(ty)),
                Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
            )
    }

    /// Whether the type is a saturating word: a `saturatus<W>` cell or a
    /// ranged integer cell with the saturating policy.
    fn is_saturating_word(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.peel_alias_chain(ty)),
            Type::SaturatingWord(_)
                | Type::RangedInt {
                    policy: radix_types::IntPolicy::Saturating,
                    ..
                }
                | Type::WitnessRangedInt {
                    policy: radix_types::IntPolicy::Saturating,
                    ..
                }
        )
    }

    /// Integer operand of a saturating-word conversion: `numerus<W>` (not a
    /// decimal width), `modulus<W>`, or `saturatus<W>`.
    pub(super) fn is_integer_conversion_operand(&self, ty: TypeId) -> bool {
        match self.types.get(self.peel_alias_chain(ty)) {
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. } => true,
            Type::SizedNumeric(Primitive::Int, width) => !width.is_decimal(),
            Type::Param(sym) => self.is_integer_param_symbol(*sym),
            // No other operand is an integer-family cell.
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Heap { .. }
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Record(_)
            | Type::Set(_)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Tensor(_, _)
            | Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::Sparse(_, _)
            | Type::Atomic(_)
            | Type::Range(_, _)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Option(_)
            | Type::Ref(_, _)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Alias(_, _)
            | Type::Func(_)
            | Type::Applied(_, _)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Union(_)
            | Type::Intersection(_)
            | Type::Tuple(_)
            | Type::Rational
            | Type::Error
            | Type::SymbolicFloat { .. }
            | Type::Complex(_)
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Space(_)
            | Type::Point(_)
            | Type::Field { .. } => false,
        }
    }

    /// Whether the type is the anonymous record (`record<…>`) rather than a
    /// named genus; conversions involving one must reconstruct or match
    /// field-for-field.
    fn is_record_type(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.resolve_inferred_type(ty)),
            Type::Record(_)
        )
    }

    /// Non-identity conversion involving `Type::Record` must reconstruct.
    ///
    /// Identical Record↔Record `↦` stays (equals). Ratio↔genus and
    /// genus↔ratio take the structural path only when
    /// `record_genus_conversion_is_structural` proves the field sets
    /// match; mismatched Record↔genus and Record↔Record reconstruct.
    fn record_conversion_requires_reconstruction(
        &self,
        source_ty: TypeId,
        target_resolved: TypeId,
    ) -> bool {
        let source = self.resolve_inferred_type(source_ty);
        if self.types.equals(source, target_resolved) {
            return false;
        }
        self.is_record_type(source) || self.is_record_type(target_resolved)
    }

    /// `r ↦ Point` and `p ↦ record<…>` are explicit field-by-field
    /// conversions when both sides carry exactly the same field symbols and
    /// exact field types — field order ignored, no width subtyping. Returns
    /// `true` for a structurally matching Record↔genus pair in either
    /// direction.
    fn record_genus_conversion_is_structural(
        &self,
        source_ty: TypeId,
        target_resolved: TypeId,
    ) -> bool {
        let source = self.resolve_inferred_type(source_ty);
        let target = self.resolve_inferred_type(target_resolved);
        let (record_fields, struct_def) = match (self.types.get(source), self.types.get(target)) {
            (Type::Record(fields), Type::Struct(def))
            | (Type::Struct(def), Type::Record(fields)) => (fields.clone(), *def),
            _ => return false,
        };
        let Some(info) = self.nominals.structs.get(&struct_def) else {
            return false;
        };
        record_fields.len() == info.fields.len()
            && record_fields.iter().all(|(name, record_field_ty)| {
                info.fields.get(name).is_some_and(|field| {
                    self.types.equals(
                        self.resolve_inferred_type(*record_field_ty),
                        self.resolve_inferred_type(field.ty),
                    )
                })
            })
    }

    /// Validate extracted object entries without checking the placeholder source.
    ///
    /// `Some(entries)`, including an empty vector, means lowering supplied
    /// constructor fields rather than an ordinary source expression. Struct
    /// targets substitute applied arguments; record targets require their
    /// declared field set; map/ledger targets check key and value slots.
    /// Returns `Some(type)` when this path owns checking, possibly after errors
    /// or value-slot refinement. `None` means no entries or an unsupported
    /// target shape, so the caller continues with ordinary source checking.
    fn check_verte_object_entries(
        &mut self,
        target_resolved: TypeId,
        entries: Option<&mut Vec<HirObjectField>>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let entries = entries?;
        match self.types.get(target_resolved).clone() {
            Type::Struct(def_id) => {
                // Bare non-generic target (or a generic target whose witnesses
                // could not be resolved): validate against the declared fields.
                self.check_struct_fields(def_id, entries, &[], target_resolved, span);
                Some(target_resolved)
            }
            Type::Applied(base, args) => {
                // The applied target carries the construction arguments;
                // substitute them into the field types. Size args bind
                // magnitudo slots, so the full list flows through — filtering
                // to type args would leave widths unsubstituted.
                if let Type::Struct(def_id) =
                    self.types.get(self.resolve_inferred_type(base)).clone()
                {
                    self.check_struct_fields(def_id, entries, &args, target_resolved, span);
                    return Some(target_resolved);
                }
                None
            }
            Type::Map(key_ty, value_ty) | Type::Ledger(key_ty, value_ty) => Some(
                // The entries may refine an inferred value slot; when they
                // cannot (or the slot was already concrete), the declared
                // target stands.
                self.check_verte_map_target(entries, key_ty, value_ty, span, target_resolved)
                    .unwrap_or(target_resolved),
            ),
            Type::Record(fields) => {
                self.check_record_fields(&fields, entries, target_resolved, span);
                Some(target_resolved)
            }
            Type::Complex(component) => {
                self.check_complex_object_fields(component, entries, target_resolved, span);
                Some(target_resolved)
            }
            Type::Rational => {
                self.check_rational_object_fields(entries, target_resolved, span);
                Some(target_resolved)
            }
            // Unsupported target shapes let the caller continue with ordinary
            // source checking; every variant is named so a new one must be
            // routed deliberately.
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Heap { .. }
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::Set(_)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Tensor(_, _)
            | Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::Sparse(_, _)
            | Type::Atomic(_)
            | Type::Range(_, _)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Option(_)
            | Type::Ref(_, _)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Alias(_, _)
            | Type::Func(_)
            | Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Union(_)
            | Type::Intersection(_)
            | Type::Tuple(_)
            | Type::Error
            | Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Space(_)
            | Type::Point(_)
            | Type::Field { .. } => None,
        }
    }

    /// Exact field-set construction for `Type::Record` (ratio and CLI records).
    ///
    /// Unknown init fields reuse `unknown_record_field`; missing labels raise
    /// `ratio_field_missing`; each initializer typechecks against its slot. A
    /// spread entry is the copy-with-changes source: it must carry the same
    /// record type and supplies every omitted label.
    fn check_record_fields(
        &mut self,
        fields: &FxHashMap<Symbol, TypeId>,
        entries: &mut [HirObjectField],
        target: TypeId,
        span: radix_lexer::Span,
    ) {
        let mut supplied = FxHashSet::default();
        let mut has_source = false;
        for field in entries.iter_mut() {
            match &mut field.key {
                HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                    let Some(field_ty) = fields.get(name).copied() else {
                        let error_span = field.value.as_ref().map_or(span, |expr| expr.span);
                        self.error_id(
                            SemanticErrorKind::VariableUndefined,
                            radix_diagnostics::DiagnosticId::UnknownRecordField,
                            error_span,
                        );
                        continue;
                    };
                    supplied.insert(*name);
                    let Some(value) = &mut field.value else {
                        self.invalid_operand_types(
                            radix_diagnostics::DiagnosticId::ObjectFieldRequiresValue,
                            span,
                        );
                        continue;
                    };
                    let site = StoreSite::new(HirStoreKind::Field).named(*name);
                    let site = if self.field_equals.contains(&value.id) {
                        site.construction_fact()
                    } else {
                        site
                    };
                    let value_ty = self.check_store_expr(value, field_ty, site);
                    self.reject_explicit_named_construction_field(
                        value,
                        value_ty,
                        Some(field_ty),
                        radix_diagnostics::DiagnosticId::BoundedBufferNamedPlace,
                    );
                    self.unify_carrier_assign(
                        value_ty,
                        field_ty,
                        value.span,
                        radix_diagnostics::DiagnosticId::FieldInitializerTypeMismatch,
                    );
                }
                HirObjectKey::Computed(expr) => {
                    self.check_expr(expr);
                    self.error_id(
                        SemanticErrorKind::VariableUndefined,
                        radix_diagnostics::DiagnosticId::UnknownRecordField,
                        expr.span,
                    );
                }
                HirObjectKey::Spread(expr) => {
                    has_source = true;
                    self.check_record_construction_source(expr, target);
                }
            }
        }
        // A source is responsible for omitted labels; its own mismatch
        // diagnostic suffices even when it cannot actually satisfy them.
        if has_source {
            return;
        }
        for name in fields.keys() {
            if !supplied.contains(name) {
                self.undefined_member(radix_diagnostics::DiagnosticId::RatioFieldMissing, span);
            }
        }
    }

    /// Check an inline `⊥` expression as a value of the caller-selected slot.
    ///
    /// Usually `target_resolved` is the conversion target; padded tensor
    /// snapshots pass the element type instead. The `ConversionDefault` store
    /// site supplies contextual literal typing and normal store coercions,
    /// then assignment unification checks the resulting value against the slot.
    /// This does not decide whether the enclosing row permits recovery.
    ///
    /// # Errors
    ///
    /// Retains expression/store diagnostics and appends
    /// `conversion_recovery_type_mismatch` if final assignment fails. Child HIR
    /// and inference changes remain even when the default is ill typed.
    pub(super) fn note_conversion_recovery_checked(
        &mut self,
        recovery: &mut HirExpression,
        target_resolved: TypeId,
    ) {
        if self.expr_handoff.probing_conversion_policy {
            return;
        }
        // Check under the target as expected type so literal operands erase
        // their exact bounds exactly like a declared-type initializer
        // (`sit lista<numerus> x ← [0]`).
        let site = StoreSite::new(HirStoreKind::ConversionDefault);
        let recovery_ty = self.check_store_expr(recovery, target_resolved, site);
        self.unify_assign_issue(
            recovery_ty,
            target_resolved,
            recovery.span,
            radix_diagnostics::DiagnosticId::ConversionRecoveryTypeMismatch,
        );
    }

    /// Check text/ASCII operands for `↦ regex` and reject any inline default.
    ///
    /// Invalid source types return `Some(error_type)`. An ASCII operand is
    /// assignment-unified with text; recovery is diagnosed without inspecting
    /// its expression. Both cases can append diagnostics and still return
    /// `None`, meaning dispatch continues rather than proving acceptance.
    fn check_regex_conversion(
        &mut self,
        source: &mut HirExpression,
        source_ty: TypeId,
        recovery_present: bool,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        if self.is_ascii(source_resolved) {
            let text = self.text_type();
            self.unify_assign_issue(
                source_ty,
                text,
                source.span,
                radix_diagnostics::DiagnosticId::RegexConversionOperandTypeMismatch,
            );
        } else if matches!(self.types.get(source_resolved), Type::BoundedString { .. }) {
            let text = self.text_type();
            self.unify_assign_issue(
                source_ty,
                text,
                source.span,
                radix_diagnostics::DiagnosticId::RegexConversionOperandTypeMismatch,
            );
        } else if !self.is_text(source_resolved) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::RegexOperandUnsupported,
                span,
            );
            return Some(self.error_type);
        }

        // Recovery is prohibited for this row independently of how regex
        // values are constructed: literal-pattern typing lives elsewhere.
        // Do not infer that the target has no values from this guard. A bare
        // conversion can still fail to compile its pattern at runtime and
        // therefore follows the text-channel predicate below.
        if recovery_present {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::RegexRecoveryUnsupported,
                span,
            );
        }
        None
    }
}

/// Decomposed source and target of a dense/sparse pairing, in that order:
/// `(source element, source shape, target element, target shape)`.
/// `None` means the pair is not tensor-versus-sparse in either direction.
/// No element equality or shape compatibility is established by decomposition.
fn sparse_tensor_pair(
    source: &Type,
    target: &Type,
) -> Option<(TypeId, crate::IndexId, TypeId, crate::IndexId)> {
    match (source, target) {
        (Type::Tensor(from_elem, from_shape), Type::Sparse(to_elem, to_shape))
        | (Type::Sparse(from_elem, from_shape), Type::Tensor(to_elem, to_shape)) => {
            Some((*from_elem, *from_shape, *to_elem, *to_shape))
        }
        _ => None,
    }
}

/// One side of a cross-collection conversion: the family plus the element
/// slot (or key/value slots for a map). A `None` slot means the family has
/// no such position.
struct CollectionConversionShape {
    /// Coarse family used for dispatch and diagnostic spelling, not a full type.
    family: CollectionConversionFamily,
    /// Element/result slot for non-map families; `None` for maps.
    elem: Option<TypeId>,
    /// Map key slot; `None` for every other family.
    key: Option<TypeId>,
    /// Map value slot; `None` for every other family.
    value: Option<TypeId>,
}

#[cfg(test)]
#[path = "convert/facts_test.rs"]
mod facts_test;
