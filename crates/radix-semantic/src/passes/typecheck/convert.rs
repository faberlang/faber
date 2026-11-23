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
    ensure_lista_numerus_type, is_numeric_element, padded_literal_facts,
    resolve_bounded_lista_padded_shape, validate_lista_to_tensor_source,
};

// Stable refusal labels owned by this module. Diagnostics carry an `issue`
// argument for locale rendering and structured assertions; delegated checks
// can also report labels owned by their respective modules.
const ISSUE_INTERVALLUM_CLAMP_RECOVERY: &str = "intervallum_clamp_recovery_unsupported";
const ISSUE_INTERVALLUM_TARGET_NOT_RANGE: &str = "intervallum_target_not_range";
const ISSUE_INTERVALLUM_CLAMP_BOUND_MISMATCH: &str = "intervallum_clamp_bound_mismatch";
const ISSUE_INTERVALLUM_VALUE_STEP_UNSUPPORTED: &str = "intervallum_value_step_unsupported";
const ISSUE_INTERVALLUM_HELPER_BOUND_UNSUPPORTED: &str = "intervallum_helper_bound_unsupported";
const ISSUE_SERMO_MATERIALIZE_TARGET_UNSUPPORTED: &str = "sermo_materialize_target_unsupported";
const ISSUE_INTERVALLUM_MATERIALIZE_LIST_ELEMENT_MISMATCH: &str =
    "intervallum_materialize_lista_element_mismatch";
const ISSUE_INTERVALLUM_MATERIALIZE_TENSOR_ELEMENT_MISMATCH: &str =
    "intervallum_materialize_tensor_element_mismatch";
const ISSUE_VALUE_TO_REGEX_UNSUPPORTED: &str = "valor_to_regex_unsupported";
const ISSUE_VALUE_TO_SIZED_NUMERIC_UNSUPPORTED: &str = "valor_to_sized_numeric_unsupported";
const ISSUE_VALUE_TO_CURSOR_BOUNDARY: &str = "valor_to_cursor_boundary";
const ISSUE_VALUE_TO_PROMISSUM_BOUNDARY: &str = "valor_to_promissum_boundary";
const ISSUE_PROMISSUM_TO_VALUE_BOUNDARY: &str = "promissum_to_valor_boundary";
const ISSUE_CURSOR_TO_VALUE_BOUNDARY: &str = "cursor_to_valor_boundary";
const ISSUE_CONVERSION_MAP_KEY_NOT_TEXT: &str = "conversio_map_key_not_textus";
const ISSUE_NUMERIC_TO_BYTES_UNSPECIFIED: &str = "numeric_to_octeti_unspecified";
const ISSUE_BYTES_TO_NUMBER_UNSPECIFIED: &str = "octeti_to_numerus_unspecified";
const ISSUE_BYTES_ENDIAN_WIDTH_MISMATCH: &str = "octeti_endian_width_mismatch";
const ISSUE_ASCII_FORMAT_HINT_NOT_CAPACITY: &str = "ascii_format_hint_not_capacity";
const ISSUE_ASCII_LITERAL_TOO_LONG: &str = "ascii_literal_too_long";
const ISSUE_TEXT_LITERAL_TOO_LONG: &str = "textus_literal_too_long";
const ISSUE_ASCII_PACK_WIDTH_OVERFLOW: &str = "ascii_pack_width_overflow";
const ISSUE_ASCII_PACK_NEGATIVE_SOURCE: &str = "ascii_pack_negative_source";
const ISSUE_BYTES_TO_FLOAT_UNSPECIFIED: &str = "octeti_to_fractus_unspecified";
const ISSUE_BYTES_TO_TENSOR_UNSPECIFIED: &str = "list_b8_to_tensor_unspecified";
const ISSUE_BYTES_TO_TENSOR_ELEMENT_UNSUPPORTED: &str = "list_b8_to_tensor_element_unsupported";
const ISSUE_BYTES_TO_TENSOR_LENGTH_MISMATCH: &str = "list_b8_to_tensor_length_mismatch";
const ISSUE_BYTES_TO_TENSOR_RECORD_BIG_ENDIAN: &str = "list_b8_to_tensor_record_big_endian";
const ISSUE_TENSOR_TO_BYTES_UNSPECIFIED: &str = "tensor_to_list_b8_unspecified";
const ISSUE_TENSOR_TO_BYTES_ELEMENT_UNSUPPORTED: &str = "tensor_to_list_b8_element_unsupported";
// The conversion `via` hints are integer-family machinery: radix text parse
// (Hex/Bin/Oct) and endian unpack (Be/Le) reject decimal targets and sources
// with these named teaching issues instead of a generic mismatch.
const ISSUE_DECIMAL_RADIX_HINT_REJECTED: &str = "decimal_radix_hint_rejected";
const ISSUE_DECIMAL_ENDIAN_HINT_REJECTED: &str = "decimal_endianness_hint_rejected";
// A float or decimal does not become an integer bare; the rounding mode is
// named (`via Floor|Ceil|HalfEven|Trunc`).
const ISSUE_FLOAT_TO_INTEGER_REQUIRES_ROUNDING: &str = "float_to_integer_requires_rounding";
const ISSUE_CONVERSION_VIA_UNKNOWN_HINT: &str = "conversio_via_unknown_hint";
const ISSUE_BYTES_TO_BIVALENS_UNSUPPORTED: &str = "octeti_to_bivalens_unsupported";
const ISSUE_LIST_TO_TEXT_UNSUPPORTED: &str = "lista_to_textus_unsupported";
const ISSUE_TEXT_TO_LIST_UNSUPPORTED: &str = "textus_to_lista_unsupported";
const ISSUE_PROMISSUM_TARGET_BOUNDARY: &str = "promissum_target_boundary";
const ISSUE_PROMISSUM_SOURCE_BOUNDARY: &str = "promissum_source_boundary";
const ISSUE_SPARSA_COLLECTION_UNSUPPORTED: &str = "sparsa_collection_unsupported";
const ISSUE_SPARSA_TENSOR_ELEMENT_MISMATCH: &str = "sparsa_tensor_element_mismatch";
const ISSUE_SPARSA_TENSOR_SHAPE_MISMATCH: &str = "sparsa_tensor_shape_mismatch";
const ISSUE_TENSOR_TO_SCALAR_UNSUPPORTED: &str = "tensor_to_scalar_unsupported";
const ISSUE_SCALAR_TO_TENSOR_UNSUPPORTED: &str = "scalar_to_tensor_unsupported";
const ISSUE_TENSOR_SHAPE_MISMATCH: &str = "tensor_shape_mismatch";
const ISSUE_TENSOR_ELEMENT_MISMATCH: &str = "tensor_element_mismatch";
const ISSUE_INTERVALLUM_CLAMP_OPERAND_TYPE_MISMATCH: &str =
    "intervallum_clamp_operand_type_mismatch";
const ISSUE_CONVERSION_FAILURE_CHANNEL_TYPE_MISMATCH: &str =
    "conversio_failure_channel_type_mismatch";
const ISSUE_CONVERSION_RECOVERY_TYPE_MISMATCH: &str = "conversio_recovery_type_mismatch";
const ISSUE_BIVALENS_RECOVERY_UNSUPPORTED: &str = "bivalens_recovery_unsupported";
const ISSUE_WORD_CONVERSION_RECOVERY_UNSUPPORTED: &str = "word_conversio_recovery_unsupported";
const ISSUE_REGEX_CONVERSION_OPERAND_TYPE_MISMATCH: &str = "regex_conversion_operand_type_mismatch";
const ISSUE_CONVERSION_FAILURE_CHANNEL_TEXT_REQUIRED: &str =
    "conversio_failure_channel_textus_required";
const ISSUE_CONVERSION_FAILURE_CHANNEL_VALUE_REQUIRED: &str =
    "conversio_failure_channel_value_required";
const ISSUE_FAILABLE_CONVERSION_REQUIRES_HANDLER: &str = "failable_conversio_requires_handler";
const ISSUE_REGEX_OPERAND_UNSUPPORTED: &str = "regex_operand_unsupported";
const ISSUE_REGEX_RECOVERY_UNSUPPORTED: &str = "regex_recovery_unsupported";
const ISSUE_UNSUPPORTED_CONVERSION: &str = "unsupported_conversio";
const ISSUE_RECORD_CONVERSION_REQUIRES_RECONSTRUCTION: &str =
    "record_conversion_requires_reconstruction";
const ISSUE_RATIO_FIELD_MISSING: &str = "ratio_field_missing";
const ISSUE_UNKNOWN_RECORD_FIELD: &str = "unknown_record_field";
const ISSUE_FIELD_INITIALIZER_TYPE_MISMATCH: &str = "field_initializer_type_mismatch";
const ISSUE_VALUE_VERTE_UNSUPPORTED: &str = "valor_verte_unsupported";
/// An inferred constructor (`_ …`) has no expected type to name its target,
/// or one of its values stayed untyped for the same reason.
pub(super) const ISSUE_INFERRED_CONSTRUCTOR_NO_EXPECTED_TYPE: &str =
    "inferred_constructor_no_expected_type";
/// A brace-entry constructor form sits at a slot that is neither a map nor
/// `json` data, so the entries have nothing to construct.
pub(super) const ISSUE_INFERRED_CONSTRUCTOR_ENTRIES_NEED_MAP: &str =
    "inferred_constructor_entries_need_map";
/// A field-list constructor form sits at a map slot: fields construct genera
/// and records, never maps.
pub(super) const ISSUE_INFERRED_CONSTRUCTOR_FIELDS_FOR_MAP: &str =
    "inferred_constructor_fields_for_map";
/// A constructor slot narrowed to a union still holds several non-`nihil`
/// members, so the constructor cannot pick one.
pub(super) const ISSUE_INFERRED_CONSTRUCTOR_AMBIGUOUS_UNION: &str =
    "inferred_constructor_ambiguous_union";
const ISSUE_NUMERIC_ASCRIPTION_REQUIRES_CONVERSION: &str = "numeric_ascription_requires_conversion";
const ISSUE_NOMINAL_ASCRIPTION_NOT_PROVABLE: &str = "nominal_ascription_not_provable";
const ISSUE_INVALID_CAST: &str = "invalid_cast";
const ISSUE_ARRAY_ELEMENT_TYPE_MISMATCH: &str = "array_element_type_mismatch";
const ISSUE_ARRAY_SPREAD_ELEMENT_TYPE_MISMATCH: &str = "array_spread_element_type_mismatch";
const ISSUE_VECTOR_ELEMENT_TYPE_MISMATCH: &str = "vector_element_type_mismatch";
const ISSUE_MAP_KEY_TYPE_MISMATCH: &str = "map_key_type_mismatch";
const ISSUE_MAP_SPREAD_KEY_TYPE_MISMATCH: &str = "map_spread_key_type_mismatch";
const ISSUE_MAP_SPREAD_VALUE_TYPE_MISMATCH: &str = "map_spread_value_type_mismatch";
const ISSUE_MAP_VALUE_TYPE_MISMATCH: &str = "map_value_type_mismatch";
const ISSUE_LIST_TO_TABULA_UNSUPPORTED: &str = "lista_to_tabula_unsupported";
const ISSUE_ARRAY_ASCRIPTION_TO_MAP: &str = "array_ascription_to_map";
const ISSUE_ARRAY_ASCRIPTION_TO_TENSOR: &str = "array_ascription_to_tensor";
const ISSUE_CROSS_COLLECTION_UNSUPPORTED: &str = "cross_collection_unsupported";
const ISSUE_LIST_TO_TENSOR_NESTED: &str = "lista_to_tensor_nested";
const ISSUE_LIST_TO_TENSOR_ELEMENT_MISMATCH: &str = "lista_to_tensor_element_mismatch";
const ISSUE_LIST_TO_TENSOR_NON_NUMERIC: &str = "lista_to_tensor_non_numeric";
const ISSUE_LIST_TO_TENSOR_CAPACITY_MISMATCH: &str = "lista_to_tensor_capacity_mismatch";
const ISSUE_RECTANGULAR_LIST_LITERAL_TARGET: &str = "rectangular_lista_literal_target";
const ISSUE_RECTANGULAR_LIST_LITERAL_RAGGED: &str = "rectangular_lista_literal_ragged";
const ISSUE_RECTANGULAR_LIST_LITERAL_ROW_LENGTH: &str = "rectangular_lista_literal_row_length";
const ISSUE_RECTANGULAR_LIST_LITERAL_SHAPE: &str = "rectangular_lista_literal_shape";
const ISSUE_RECTANGULAR_LIST_LITERAL_SPREAD: &str = "rectangular_lista_literal_spread";
const ISSUE_RECTANGULAR_LIST_LITERAL_LEAF: &str = "rectangular_lista_literal_leaf";
const ISSUE_LIST_TO_VECTOR_LITERAL_REQUIRED: &str = "lista_to_vector_literal_required";
const ISSUE_LIST_TO_VECTOR_ELEMENT_MISMATCH: &str = "lista_to_vector_element_mismatch";
const ISSUE_LIST_TO_VECTOR_LITERAL_WIDTH: &str = "lista_to_vector_literal_width";
const ISSUE_BYTES_TO_VECTOR_UNSPECIFIED: &str = "octeti_to_vector_unspecified";
const ISSUE_VECTOR_TO_BYTES_UNSPECIFIED: &str = "vector_to_octeti_unspecified";
const ISSUE_REGISTER_WINDOW_WIDTH_MISMATCH: &str = "register_window_width_mismatch";
const ISSUE_REGISTER_OUT_ELEMENT_MISMATCH: &str = "register_out_element_mismatch";
const ISSUE_REGISTER_BRIDGE_WIDTH_MISMATCH: &str = "register_bridge_width_mismatch";
const ISSUE_REGISTER_BRIDGE_ELEMENT_UNSUPPORTED: &str = "register_bridge_element_unsupported";
const ISSUE_MATRIX_MATERIALIZE_UNSUPPORTED: &str = "matrix_materialize_unsupported";
const ISSUE_DEREF_REQUIRES_REFERENCE: &str = "deref_requires_reference";
const ISSUE_ARRAY_SPREAD_REQUIRES_LIST: &str = "array_spread_requires_lista";
const ISSUE_VECTOR_CONSTRUCTOR_FORBIDS_SPREAD: &str = "vector_constructor_forbids_spread";
const ISSUE_OBJECT_SPREAD_REQUIRES_TABULA: &str = "object_spread_requires_tabula";
const ISSUE_OBJECT_FIELD_REQUIRES_VALUE: &str = "object_field_requires_value";
const ISSUE_JSON_GENUS_CONVERSION_REQUIRES_JSON: &str =
    "json_genus_conversion_requires_json_annotation";
const ISSUE_CONVERSION_REGISTRY_DUPLICATE_PAIR: &str = "conversio_registry_duplicate_pair";
const ISSUE_CONVERSION_REGISTRY_BUILTIN_SHADOW: &str = "conversio_registry_builtin_shadow";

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
/// error is not this pass's to report (`NonListaSource` means the pair never
/// entered the row and checking continues elsewhere).
fn list_to_tensor_issue(error: ListaToTensorError) -> Option<&'static str> {
    match error {
        ListaToTensorError::NonListaSource => None,
        ListaToTensorError::NestedLista => Some(ISSUE_LIST_TO_TENSOR_NESTED),
        ListaToTensorError::ElementMismatch => Some(ISSUE_LIST_TO_TENSOR_ELEMENT_MISMATCH),
        ListaToTensorError::NonNumericElement => Some(ISSUE_LIST_TO_TENSOR_NON_NUMERIC),
        ListaToTensorError::CapacityMismatch => Some(ISSUE_LIST_TO_TENSOR_CAPACITY_MISMATCH),
    }
}

/// Byte width an endian `via Be|Le` row reads or writes for one scalar of
/// this type: the 2/4/8-byte integer and float widths, and nothing else (an
/// 8-bit value has no byte order; `f16`/`bf16` and unsized number have no
/// exact row).
fn endian_read_width_bytes(ty: &Type) -> Option<usize> {
    match ty {
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::I16 | NumericWidth::U16) => Some(2),
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::I32 | NumericWidth::U32)
        | Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32) => Some(4),
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::I64 | NumericWidth::U64)
        | Type::SizedNumeric(Primitive::Fractus, NumericWidth::F64) => Some(8),
        _ => None,
    }
}

/// Byte width of one element of an `octeti ↦ tensor<E, [..]> via Be|Le`
/// reinterpretation: the scalar endian row's widths plus the one-byte kinds.
fn bytes_tensor_element_width_bytes(ty: &Type) -> Option<usize> {
    match ty {
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::I8 | NumericWidth::U8) => Some(1),
        other => endian_read_width_bytes(other),
    }
}

/// Byte width of one numeric list element in the direct bytes bridge. Unlike
/// scalar endian conversions, the one-byte integer types are included: their
/// representation has no byte-order choice.
fn bytes_list_element_width_bytes(ty: &Type) -> Option<usize> {
    match ty {
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::I8 | NumericWidth::U8) => Some(1),
        other => bytes_tensor_element_width_bytes(other),
    }
}

/// The value of a syntactic integer literal, folded through a leading minus,
/// or `None` for any other expression shape. Used only to prove a constant
/// fits (or cannot fit) a target at typecheck; it is not general constant
/// folding.
fn static_integer_magnitude(source: &HirExpression) -> Option<i128> {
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
fn static_float_magnitude(source: &HirExpression) -> Option<f64> {
    match &source.kind {
        HirExpressionKind::Literal(
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
        ) => Some(*value),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => match &inner.kind {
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
        /// Width order: i8, i16, i32, i64 map to ranks 0 through 3.
        rank: u8,
    },
    /// Trapping unsigned integers; widening to signed needs a strictly higher rank.
    UnsignedInt {
        /// Width order: u8, u16, u32, u64 map to ranks 0 through 3.
        rank: u8,
    },
    /// Unsigned wrapping words, kept separate from trapping values for `∷`.
    Modular {
        /// Unsigned carrier rank, independent of the trapping family's policy.
        rank: u8,
    },
    /// Signed wrapping words, with the same width ordering as signed integers.
    ModularSigned {
        /// Signed carrier rank; the enclosing family records wrapping behavior.
        rank: u8,
    },
    /// Signed saturating words; equal width does not imply another policy's family.
    SaturatingSigned {
        /// Signed carrier rank; the enclosing family records saturating behavior.
        rank: u8,
    },
    /// Unsigned saturating words, widened only within this family by `admits`.
    SaturatingUnsigned {
        /// Unsigned carrier rank; the enclosing family records saturating behavior.
        rank: u8,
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
            Self::SignedInt { rank }
            | Self::ModularSigned { rank }
            | Self::SaturatingSigned { rank } => (true, rank),
            Self::UnsignedInt { rank }
            | Self::Modular { rank }
            | Self::SaturatingUnsigned { rank } => (false, rank),
            _ => return false,
        };
        match other {
            Self::SignedInt { rank } => {
                if signed_from {
                    rank_from <= rank
                } else {
                    rank_from < rank
                }
            }
            Self::UnsignedInt { rank } => !signed_from && rank_from <= rank,
            _ => false,
        }
    }

    /// Whether a value of `self` flows into `other` unchanged.
    fn admits(self, other: Self) -> bool {
        match (self, other) {
            (Self::SignedInt { rank: a }, Self::SignedInt { rank: b })
            | (Self::UnsignedInt { rank: a }, Self::UnsignedInt { rank: b })
            | (Self::Modular { rank: a }, Self::Modular { rank: b })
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
            _ => false,
        }
    }
}

/// Lossless-widening rank of a signed integer width (`i8 < i16 < i32 < i64`);
/// `None` for every other width.
fn signed_width_rank(width: NumericWidth) -> Option<u8> {
    match width {
        NumericWidth::I8 => Some(0),
        NumericWidth::I16 => Some(1),
        NumericWidth::I32 => Some(2),
        NumericWidth::I64 => Some(3),
        _ => None,
    }
}

/// Lossless-widening rank of an unsigned integer width (`u8 < u16 < u32 <
/// u64`); `None` for every other width.
fn unsigned_width_rank(width: NumericWidth) -> Option<u8> {
    match width {
        NumericWidth::U8 => Some(0),
        NumericWidth::U16 => Some(1),
        NumericWidth::U32 => Some(2),
        NumericWidth::U64 => Some(3),
        _ => None,
    }
}

/// Lossless-widening rank of a float width (`f16 < f32 < f64`); `None` for
/// `bf16`, which has no exactness proof here, and every other width.
fn float_width_rank(width: NumericWidth) -> Option<u8> {
    match width {
        NumericWidth::F16 => Some(0),
        NumericWidth::F32 => Some(1),
        NumericWidth::F64 => Some(2),
        _ => None,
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
        Type::Primitive(Primitive::Numerus) => Some(fact(NumericFactFamily::SignedInt { rank: 3 })),
        Type::Primitive(Primitive::Fractus) => {
            Some(fact(NumericFactFamily::Float { rank: Some(2) }))
        }
        Type::SizedNumeric(_, width) => {
            let family = if width.is_unbounded() {
                NumericFactFamily::Unbounded
            } else if let Some(rank) = signed_width_rank(*width) {
                NumericFactFamily::SignedInt { rank }
            } else if let Some(rank) = unsigned_width_rank(*width) {
                NumericFactFamily::UnsignedInt { rank }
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
                        NumericFactFamily::SignedInt { rank }
                    } else {
                        NumericFactFamily::UnsignedInt {
                            rank: unsigned_width_rank(*width)?,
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
        Type::PolicyFloat(_, width) => Some(NumericFact {
            family: NumericFactFamily::Float {
                rank: float_width_rank(*width),
            },
            width: Some(*width),
        }),
        _ => None,
    }
}

/// Inclusive value range an integer-family width holds; `None` for
/// non-integer widths.
fn integer_width_range(width: NumericWidth) -> Option<(i128, i128)> {
    match width {
        NumericWidth::I8 => Some((i128::from(i8::MIN), i128::from(i8::MAX))),
        NumericWidth::I16 => Some((i128::from(i16::MIN), i128::from(i16::MAX))),
        NumericWidth::I32 => Some((i128::from(i32::MIN), i128::from(i32::MAX))),
        NumericWidth::I64 => Some((i128::from(i64::MIN), i128::from(i64::MAX))),
        NumericWidth::U8 => Some((0, i128::from(u8::MAX))),
        NumericWidth::U16 => Some((0, i128::from(u16::MAX))),
        NumericWidth::U32 => Some((0, i128::from(u32::MAX))),
        NumericWidth::U64 => Some((0, i128::from(u64::MAX))),
        _ => None,
    }
}

/// Whether a float rounded by the `via` mode lies in `lo..=hi`, decided in
/// the exact `i128` domain: converting the bounds to `f64` rounds up for the
/// 64-bit widths (2^63, 2^64), so compare the rounded value after checked
/// integer conversion instead. NaN and infinities never fit. `mode` is the
/// named rounding (`Floor`, `Ceil`, `HalfEven`, `Trunc`); no hint rounds toward
/// zero, as the runner does.
fn float_rounding_fits(value: f64, mode: Option<&str>, (lo, hi): (i128, i128)) -> bool {
    let rounded = match mode {
        Some("floor" | "Floor") => value.floor(),
        Some("ceil" | "Ceil") => value.ceil(),
        Some("half_even" | "HalfEven") => value.round_ties_even(),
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
        _ => false,
    }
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
    let HirExpressionKind::Intervallum {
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
fn rectangular_list_literal_issue(error: RectangularListaLiteralError) -> &'static str {
    match error {
        RectangularListaLiteralError::NonNestedLiteral => ISSUE_LIST_TO_TENSOR_NESTED,
        RectangularListaLiteralError::NonLiteralTarget => ISSUE_RECTANGULAR_LIST_LITERAL_TARGET,
        RectangularListaLiteralError::Ragged => ISSUE_RECTANGULAR_LIST_LITERAL_RAGGED,
        RectangularListaLiteralError::RowLengthMismatch => {
            ISSUE_RECTANGULAR_LIST_LITERAL_ROW_LENGTH
        }
        RectangularListaLiteralError::ShapeMismatch => ISSUE_RECTANGULAR_LIST_LITERAL_SHAPE,
        RectangularListaLiteralError::Spread => ISSUE_RECTANGULAR_LIST_LITERAL_SPREAD,
        RectangularListaLiteralError::NonLiteralLeaf => ISSUE_RECTANGULAR_LIST_LITERAL_LEAF,
        RectangularListaLiteralError::AbsentLeafType
        | RectangularListaLiteralError::ElementMismatch => ISSUE_LIST_TO_TENSOR_ELEMENT_MISMATCH,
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
pub(crate) fn conversion_registry_conflict_error(
    pair: crate::scope::ConversionPair,
    conflict: crate::scope::ConversionRowConflict,
) -> SemanticError {
    let (issue, first_span, second_span) = match conflict {
        crate::scope::ConversionRowConflict::Duplicate {
            first_span,
            second_span,
        } => (
            ISSUE_CONVERSION_REGISTRY_DUPLICATE_PAIR,
            first_span,
            second_span,
        ),
        crate::scope::ConversionRowConflict::BuiltinShadow {
            builtin_span,
            user_span,
        } => (
            ISSUE_CONVERSION_REGISTRY_BUILTIN_SHADOW,
            builtin_span,
            user_span,
        ),
    };
    let dual_span = first_span.merge(second_span);
    SemanticError::structured(SemanticErrorKind::DefinitionDuplicate, dual_span)
        .with_arg("issue", issue)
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
            self.invalid_operand_types(ISSUE_DEREF_REQUIRES_REFERENCE, span);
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
    pub fn check_conversion(
        &mut self,
        source: &mut HirExpression,
        target: &mut HirConversioTarget,
        params: &[Symbol],
        mut recovery: Option<&mut HirExpression>,
        route: &mut Option<radix_hir::HirConversioRoute>,
        span: radix_lexer::Span,
    ) -> TypeId {
        *route = None;
        // An integer constant is untyped and exact, so a constant beyond every
        // 64-bit type enters the conversion typed `inf`, not as an error.
        let source_ty =
            if !self.current_device_function && super::integer_range::is_const_int(source) {
                self.check_const_operand(source)
            } else {
                self.check_expr(source)
            };
        if let HirConversioTarget::Intervallum(operand) = target {
            if recovery.is_some() {
                self.invalid_conversion(ISSUE_INTERVALLUM_CLAMP_RECOVERY, span);
            }
            return self.check_intervallum_clamp_conversion(source_ty, operand, span);
        }

        let HirConversioTarget::Type(target) = target else {
            return self.error_type;
        };
        let target_resolved = self.resolve_inferred_type(*target);
        // A folded integer constant converted to float must stay within the
        // target's finite range. This is an overflow check, not an exactness
        // requirement: explicit conversion may still round.
        if !self.check_float_conversion_constant(source, target_resolved, span) {
            return self.error_type;
        }
        // A float or decimal into an integer family names its rounding; a
        // rounding hint on any other pairing is an unknown hint.
        let Ok(rounded) = self.check_rounding_conversion(source_ty, target_resolved, params, span)
        else {
            // The refusal is reported; the declared target keeps the
            // surrounding expression typed instead of cascading mismatches.
            return target_resolved;
        };
        // Any conversion `via` hint aimed at a decimal number target rejects
        // here — radix text parse, endian and unpack are integer-family only.
        if let Some(issue) = self.decimal_target_hint_issue(target_resolved, params) {
            self.invalid_conversion(issue, span);
            return self.error_type;
        }
        // Direct bytes/list numeric rows take precedence over raw-bits list
        // width diagnostics: their missing endian hint has a row-specific
        // refusal, while raw bits conversions retain their existing rules.
        if let Some(result_ty) =
            self.check_bytes_to_list_conversion(source_ty, target_resolved, params, span)
        {
            if !self.types.equals(result_ty, self.error_type) {
                self.settle_conversion_result(recovery, source_ty, target_resolved, span);
            }
            return result_ty;
        }
        if let Some(result_ty) =
            self.check_numeric_list_to_bytes_conversion(source_ty, target_resolved, params, span)
        {
            return result_ty;
        }
        // Same-width `bN ↔ uN` rows, and the named refusals for every other
        // number pairing.
        if let Some(result_ty) =
            self.check_bits_conversion(source_ty, target_resolved, params, span)
        {
            if !self.types.equals(result_ty, self.error_type)
                && let Some(recovery) = recovery.as_deref_mut()
            {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return result_ty;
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
            return result_ty;
        }
        // `littera` text rows and the `Code` hint.
        if let Some(result_ty) = self.check_littera_conversion(
            source_ty,
            target_resolved,
            params,
            recovery.as_deref_mut(),
            span,
        ) {
            return result_ty;
        }
        // Built-in `ordo` rows. Pairs outside the three rows fall through to
        // the ordinary rules (and their `unsupported_conversion`).
        if let Some((result_ty, ordo_route)) =
            self.check_ordo_conversion(source_ty, target_resolved, recovery.as_deref_mut(), span)
        {
            *route = ordo_route;
            return result_ty;
        }

        // Integer conversions into `wrapping<W>` / `saturating<W>` apply the
        // target policy (reduce mod 2^W / clamp) without a range failure.
        // Recovery is refused; rounded float sources can still fail on NaN
        // or infinity and are checked separately below.
        if self.is_policy_word(target_resolved) {
            if !rounded && !self.is_policy_word_conversion_source(source_ty) {
                self.invalid_conversion(ISSUE_UNSUPPORTED_CONVERSION, span);
                return self.error_type;
            }
            if recovery.is_some() {
                self.invalid_conversion(ISSUE_WORD_CONVERSION_RECOVERY_UNSUPPORTED, span);
            } else if self.float_word_conversion_can_fail(source, source_ty)
                && self.current_error.is_some()
            {
                // A float into a word fails only at NaN and ±∞: an active
                // channel carries the text payload like any other failable
                // numeric `↦`, so a direct `fac`/`cape` infers `textus`
                // instead of the `ignotum` escape.
                self.check_text_failure_channel(source_ty, target_resolved, span);
            }
            return target_resolved;
        }

        // `↦` dispatch is value-transparent through applied aliases — the
        // shape arms below (vector/matrix/tensor materialization) see the
        // substituted builtin carrier, while a successful conversion keeps
        // returning the written target identity.
        let target_carrier = self.value_carrier_type(target_resolved);

        if let Some(result_ty) = self.check_json_genus_conversion(source_ty, target_resolved, span)
        {
            self.settle_conversion_result(recovery, source_ty, target_resolved, span);
            return result_ty;
        }

        let faber_served = matches!(
            &source.kind,
            HirExpressionKind::Ad { route, .. } if self.ad_routes.contains_key(route)
        );
        if let Some(result_ty) = self.check_sermo_materialize_conversion(
            source_ty,
            target_resolved,
            recovery.is_none(),
            faber_served,
            span,
        ) {
            if let Some(recovery) = recovery {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return result_ty;
        }

        if let Some(result_ty) =
            self.check_intervallum_materialize_conversion(source_ty, target_resolved, span)
        {
            if let Some(recovery) = recovery {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return result_ty;
        }

        if let Some(error_ty) = self.check_value_conversion(source_ty, target_resolved, span) {
            return error_ty;
        }

        if let Some(result_ty) = self.check_ascii_format_pack_conversion(
            source,
            source_ty,
            target_resolved,
            params,
            recovery.is_some(),
            span,
        ) {
            if !self.types.equals(result_ty, self.error_type) {
                self.settle_conversion_result(recovery, source_ty, target_resolved, span);
            }
            return result_ty;
        }

        if self.is_bounded_ascii_conversion(source_ty, target_resolved) {
            if let Some(error_ty) =
                self.check_bounded_string_literal_overflow(source, target_resolved, span)
            {
                return error_ty;
            }
            self.settle_conversion_result(recovery, source_ty, target_resolved, span);
            return target_resolved;
        }

        if self.is_bounded_text_conversion(source_ty, target_resolved) {
            if let Some(error_ty) =
                self.check_bounded_string_literal_overflow(source, target_resolved, span)
            {
                return error_ty;
            }
            self.settle_conversion_result(recovery, source_ty, target_resolved, span);
            return target_resolved;
        }

        if self.is_bounded_bytes_conversion(source_ty, target_resolved) {
            self.settle_conversion_result(recovery, source_ty, target_resolved, span);
            return target_resolved;
        }

        if self.is_bounded_list_conversion(source_ty, target_resolved) {
            // A literal source has a statically known length: outside the
            // target's length range it is a compile-time refusal, not a
            // recovery value.
            if let Some(error_ty) =
                self.check_ranged_literal_conversion(source, target_resolved, span)
            {
                return error_ty;
            }
            self.settle_conversion_result(recovery, source_ty, target_resolved, span);
            return target_resolved;
        }

        // A numeric `lista<T, magnitudo N> ↦ tensor<T, [N]>` is a padded
        // snapshot. The inline `⊥` value names the dead-slot fill (element
        // type `T`), not a target-typed failure recovery — padding always
        // succeeds structurally, and the fill must be a real value, never a
        // read of the carrier's uninitialized slots.
        if let Some((fill_elem, _bound)) =
            resolve_bounded_lista_padded_shape(source_ty, target_resolved, self.types)
                .or_else(|| self.literal_padded_shape(source, source_ty, target_resolved))
        {
            // The MIR padded-snapshot arm lowers its shape carrier as
            // `lista<numerus>`; intern it here like the flat path does.
            self.register_list_to_tensor_conversion_prereqs();
            if let Some(recovery) = recovery {
                self.note_conversion_recovery_checked(recovery, fill_elem);
            } else {
                self.check_conversion_propagation_channel(source_ty, target_resolved, span);
            }
            return target_resolved;
        }

        if matches!(
            self.types.get(target_resolved),
            Type::Primitive(Primitive::Regex)
        ) && let Some(error_ty) =
            self.check_regex_conversion(source, source_ty, recovery.is_some(), span)
        {
            return error_ty;
        }

        if let Some(error_ty) =
            self.check_list_to_text_conversion(source_ty, target_resolved, target_carrier, span)
        {
            return error_ty;
        }

        if let Some(error_ty) =
            self.check_text_to_list_conversion(source_ty, target_resolved, target_carrier, span)
        {
            return error_ty;
        }

        if let Some(result_ty) =
            self.check_numeric_to_bounded_bytes_conversion(source_ty, target_resolved, params, span)
        {
            return result_ty;
        }

        if let Some(error_ty) = self.check_rejected_primitive_conversion(
            source,
            source_ty,
            target_resolved,
            params,
            span,
        ) {
            return error_ty;
        }

        if let Some(result_ty) =
            self.check_bytes_to_list_conversion(source_ty, target_resolved, params, span)
        {
            if !self.types.equals(result_ty, self.error_type) {
                self.settle_conversion_result(recovery, source_ty, target_resolved, span);
            }
            return result_ty;
        }

        // `tensor<E, [shape]> ↦ octeti via Be|Le`: the infallible inverse of
        // the row below (the byte length is product(shape) x width).
        if let Some(result_ty) =
            self.check_tensor_to_bytes_conversion(source_ty, target_resolved, params, span)
        {
            return result_ty;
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
                self.settle_conversion_result(recovery, source_ty, target_resolved, span);
            }
            return result_ty;
        }

        if recovery.is_some()
            && self.is_infallible_numeric_truthiness_conversion(source_ty, target_resolved)
        {
            self.invalid_conversion(ISSUE_BIVALENS_RECOVERY_UNSUPPORTED, span);
        }

        if let Some(error_ty) =
            self.check_promissum_conversion_boundary(source_ty, target_resolved, span)
        {
            return error_ty;
        }

        if let Some(error_ty) = self.check_sparse_tensor_conversion(source_ty, target_carrier, span)
        {
            return error_ty;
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
            return result_ty;
        }

        if let Some(result_ty) =
            self.check_list_to_matrix_conversion(source, source_ty, target_carrier, span)
        {
            if !self.types.equals(result_ty, self.error_type)
                && let Some(recovery) = recovery
            {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return self.conversion_written_identity(result_ty, target_carrier, target_resolved);
        }

        if let Some(result_ty) =
            self.check_register_conversion(source, source_ty, target_carrier, params, span)
        {
            if !self.types.equals(result_ty, self.error_type)
                && let Some(recovery) = recovery
            {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return self.conversion_written_identity(result_ty, target_carrier, target_resolved);
        }

        if !matches!(source.kind, HirExpressionKind::Array(_))
            && let Some(result_ty) =
                self.check_bounded_list_to_vector_conversion(source_ty, target_carrier, span)
        {
            if !self.types.equals(result_ty, self.error_type)
                && let Some(recovery) = recovery
            {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return self.conversion_written_identity(result_ty, target_carrier, target_resolved);
        }

        if let Some(result_ty) =
            self.check_list_to_vector_conversion(source, source_ty, target_carrier, span)
        {
            if !self.types.equals(result_ty, self.error_type)
                && let Some(recovery) = recovery
            {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return self.conversion_written_identity(result_ty, target_carrier, target_resolved);
        }

        if let Some(witnessed) =
            super::tensor_index::conversion_value_shape_target(self, source_ty, *target)
        {
            // A value-shape target figura (`flat ↦ tensor<f32, shape>`) is
            // authoritative through its binding's shape witness: rewrite the
            // HIR target so check and MIR lowering share the static extents.
            *target = witnessed;
            let target_resolved = self.resolve_inferred_type(*target);
            if let Some(error_ty) =
                self.check_collection_conversion(source, source_ty, target_resolved, span)
            {
                return error_ty;
            }
            self.settle_conversion_result(recovery, source_ty, target_resolved, span);
            return target_resolved;
        }

        if let Some(error_ty) =
            self.check_collection_conversion(source, source_ty, target_resolved, span)
        {
            return error_ty;
        }

        if let Some(error_ty) = self.check_tensor_conversion(source_ty, target_carrier, span) {
            return error_ty;
        }

        if self.record_conversion_requires_reconstruction(source_ty, target_resolved) {
            // A record and a genus with exactly the same fields convert field
            // by field in either direction; the lowerers dispatch on the pair.
            if self.record_genus_conversion_is_structural(source_ty, target_resolved) {
                self.settle_conversion_result(recovery, source_ty, target_resolved, span);
                return target_resolved;
            }
            self.invalid_conversion(ISSUE_RECORD_CONVERSION_REQUIRES_RECONSTRUCTION, span);
            return self.error_type;
        }

        // A registered user row is the authority for its ordered pair
        // (direct-only lookup — no transitive composition), and the explicit
        // `↦` calls its function. A row whose conversion function declares
        // `⇥ E` makes a bare `↦` failable with that declared channel: it needs
        // a `⊥` default or an active channel that accepts `E`; inline recovery
        // stays target-typed.
        if let Some(row) = self
            .resolver
            .conversion_row_for(self.resolve_inferred_type(source_ty), target_resolved)
            && let Some(fn_id) = row.fn_def_id
        {
            let channel = self.functions.get(&fn_id).and_then(|sig| sig.err);
            if let Some(channel) = channel {
                if let Some(recovery) = recovery {
                    self.note_conversion_recovery_checked(recovery, target_resolved);
                } else if self.current_error.is_none() {
                    if self.reject_unhandled_conversion(source_ty, target_resolved, span) {
                        return self.error_type;
                    }
                } else {
                    self.check_registered_row_channel(channel, span);
                }
            }
            *route = Some(radix_hir::HirConversioRoute::Function {
                def_id: fn_id,
                failable: channel.is_some(),
            });
            return target_resolved;
        }

        // All specialized checks above handle known conversion paths; anything
        // reaching here must be between scalar-like types or identical types.
        if !self
            .types
            .equals(self.resolve_inferred_type(source_ty), target_resolved)
            && !self.conversion_fallback_allowed(source_ty, target_resolved)
        {
            self.invalid_conversion(ISSUE_UNSUPPORTED_CONVERSION, span);
            return self.error_type;
        }

        if let Some(recovery) = recovery {
            self.note_conversion_recovery_checked(recovery, target_resolved);
        } else {
            self.check_conversion_propagation_channel(source_ty, target_resolved, span);
            if self.numeric_conversion_can_fail(source, source_ty, target_resolved, params)
                || self.tensor_conversion_can_fail(source, source_ty, target_resolved, params)
            {
                self.check_text_failure_channel(source_ty, target_resolved, span);
            }
        }
        target_resolved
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

    /// Check a range-operand clamp and return a bound value or range type.
    ///
    /// The target operand must resolve to an interval with a supported runtime
    /// integer bound. A range source must have the same interval type; a scalar
    /// source is assignment-unified with the bound and requires unit stride,
    /// since a plain scalar result cannot retain a step. Structural refusals
    /// return the error type; an operand-unification diagnostic can retain the
    /// bound type. The caller diagnoses recovery on this form.
    fn check_intervallum_clamp_conversion(
        &mut self,
        source_ty: TypeId,
        operand: &mut HirExpression,
        span: radix_lexer::Span,
    ) -> TypeId {
        let operand_ty = self.check_expr(operand);
        let Some(target_intervallum) = self.resolve_intervallum_type(operand_ty, operand.span)
        else {
            self.invalid_conversion(ISSUE_INTERVALLUM_TARGET_NOT_RANGE, operand.span);
            return self.error_type;
        };

        if let Some(source_intervallum) = self.intervallum_type_id(source_ty) {
            if !self.types.equals(source_intervallum, target_intervallum) {
                self.invalid_conversion(ISSUE_INTERVALLUM_CLAMP_BOUND_MISMATCH, span);
                return self.error_type;
            }
            let Some(bound) = self.intervallum_bound_type(target_intervallum) else {
                return self.error_type;
            };
            if !self.is_intervallum_runtime_number_bound(bound) {
                self.invalid_operand_types(ISSUE_INTERVALLUM_HELPER_BOUND_UNSUPPORTED, span);
                return self.error_type;
            }
            return target_intervallum;
        }

        // A value clamped into a stepped range would lose the stride: the
        // result is a plain bound value. No rule gives that a meaning, so
        // refuse by name instead of dropping the step.
        if !self.intervallum_step_is_one(target_intervallum) {
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                ISSUE_INTERVALLUM_VALUE_STEP_UNSUPPORTED,
                span,
            );
            return self.error_type;
        }

        let Some(bound) = self.intervallum_bound_type(target_intervallum) else {
            return self.error_type;
        };
        if !self.is_intervallum_runtime_number_bound(bound) {
            self.invalid_operand_types(ISSUE_INTERVALLUM_HELPER_BOUND_UNSUPPORTED, span);
            return self.error_type;
        }
        self.require_intervallum_bound(source_ty, span);
        self.unify_assign_issue(
            source_ty,
            bound,
            span,
            ISSUE_INTERVALLUM_CLAMP_OPERAND_TYPE_MISMATCH,
        );
        bound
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
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !self.is_sermo_type(source_ty) {
            return None;
        }
        if self.check_typed_sermo_materialize(source_ty, target_resolved, span) == Some(false) {
            return Some(self.error_type);
        }
        if !self.is_sermo_materialize_target(target_resolved) {
            self.invalid_conversion(ISSUE_SERMO_MATERIALIZE_TARGET_UNSUPPORTED, span);
            return Some(self.error_type);
        }
        if propagates {
            self.check_sermo_failure_channel(source_ty, target_resolved, faber_served, span);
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
                    Primitive::Vacuum
                        | Primitive::Valor
                        | Primitive::Numerus
                        | Primitive::Fractus
                        | Primitive::Bivalens
                        | Primitive::Textus
                        | Primitive::Ascii
                        | Primitive::Octeti
                        | Primitive::Instans
                )
                | Type::SizedNumeric(Primitive::Numerus | Primitive::Fractus, _)
                | Type::SizedInstans(_)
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
                self.invalid_conversion(ISSUE_INTERVALLUM_MATERIALIZE_LIST_ELEMENT_MISMATCH, span);
                Some(self.error_type)
            }
            Type::Tensor(_, _) => {
                self.invalid_conversion(
                    ISSUE_INTERVALLUM_MATERIALIZE_TENSOR_ELEMENT_MISMATCH,
                    span,
                );
                Some(self.error_type)
            }
            _ => None,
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
        self.invalid_operand_types(ISSUE_INTERVALLUM_HELPER_BOUND_UNSUPPORTED, span);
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
            Type::Primitive(Primitive::Valor)
        );
        let target_is_value = matches!(
            self.types.get(target_resolved),
            Type::Primitive(Primitive::Valor)
        );

        let issue = if source_is_value {
            match self.types.get(target_resolved) {
                Type::Primitive(Primitive::Regex) => Some(ISSUE_VALUE_TO_REGEX_UNSUPPORTED),
                _ if self.value_extraction_contains_unsupported_sized_numeric(target_resolved) => {
                    Some(ISSUE_VALUE_TO_SIZED_NUMERIC_UNSUPPORTED)
                }
                Type::Cursor(_) | Type::AsyncCursor(_, _) => Some(ISSUE_VALUE_TO_CURSOR_BOUNDARY),
                Type::Promissum(_) | Type::PromissumFailable(_, _) => {
                    Some(ISSUE_VALUE_TO_PROMISSUM_BOUNDARY)
                }
                _ if self.value_extraction_contains_non_text_map_key(target_resolved) => {
                    Some(ISSUE_CONVERSION_MAP_KEY_NOT_TEXT)
                }
                _ => None,
            }
        } else if target_is_value {
            match self.types.get(source_resolved) {
                Type::Promissum(_) | Type::PromissumFailable(_, _) => {
                    Some(ISSUE_PROMISSUM_TO_VALUE_BOUNDARY)
                }
                Type::Cursor(_) | Type::AsyncCursor(_, _) => Some(ISSUE_CURSOR_TO_VALUE_BOUNDARY),
                _ if self.value_extraction_contains_non_text_map_key(source_resolved) => {
                    Some(ISSUE_CONVERSION_MAP_KEY_NOT_TEXT)
                }
                _ => None,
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
                if self.json_structs.contains(def_id) {
                    Some(target_resolved)
                } else {
                    self.invalid_conversion(ISSUE_JSON_GENUS_CONVERSION_REQUIRES_JSON, span);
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
            | Type::Sparsa(inner, _)
            | Type::Matrix(inner, _)
            | Type::Vector(inner, _)
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Alias(_, inner)
            | Type::Intervallum(inner, _)
            | Type::Atomic(inner) => self.value_extraction_type_has_non_text_map_key(*inner, seen),
            Type::Struct(def_id) => self.structs.get(def_id).is_some_and(|fields| {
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
                        radix_types::AppliedArg::Size(_) => false,
                    })
            }
            _ => false,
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
            Type::SizedNumeric(Primitive::Fractus, _) => true,
            Type::SizedNumeric(Primitive::Numerus, _) => inside_from_value_runtime,
            Type::Array(inner)
            | Type::Set(inner)
            | Type::Tensor(inner, _)
            | Type::Sparsa(inner, _)
            | Type::Matrix(inner, _)
            | Type::Vector(inner, _)
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Alias(_, inner)
            | Type::Intervallum(inner, _)
            | Type::Atomic(inner) => {
                self.value_extraction_type_needs_missing_width_runtime(*inner, true, seen)
            }
            Type::Map(key, value) => {
                self.value_extraction_type_needs_missing_width_runtime(*key, true, seen)
                    || self.value_extraction_type_needs_missing_width_runtime(*value, true, seen)
            }
            Type::Struct(def_id) => self.structs.get(def_id).is_some_and(|fields| {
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
                    radix_types::AppliedArg::Size(_) => false,
                })
            }
            _ => false,
        }
    }

    /// `octeti ↦ lista<E>` decodes each element's bytes as one exact numeric
    /// bit pattern. One-byte integers need no endian hint; wider values do.
    fn check_bytes_to_list_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !(matches!(
            self.types.get(self.resolve_inferred_type(source_ty)),
            Type::Primitive(Primitive::Octeti)
        ) || self.is_bytes_list(source_ty))
        {
            return None;
        }
        let Type::Array(elem) = self.types.get(target_resolved).clone() else {
            return None;
        };
        // Dynamic byte-list to numeric-list conversions belong to the ordinary
        // list width checker, which owns `bits_via_clause_required`. Keep the
        // bytes-specific unsupported refusal for nonnumeric list elements.
        if self.is_bytes_list(source_ty)
            && matches!(
                self.primitive_conversion_family(elem),
                PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float
            )
        {
            return None;
        }
        if self.bits_width_of(elem).is_some() {
            return self.check_bits_conversion(source_ty, target_resolved, params, span);
        }
        let Some(width) = bytes_list_element_width_bytes(self.types.get(elem)) else {
            if matches!(
                self.primitive_conversion_family(elem),
                PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float
            ) {
                return None;
            }
            self.invalid_conversion(ISSUE_UNSUPPORTED_CONVERSION, span);
            return Some(self.error_type);
        };
        // Preserve the established refusal for a byte-order hint on a
        // one-byte bits reinterpretation; no new hint rule is introduced here.
        if width == 1 && !params.is_empty() {
            return None;
        }
        if width == 1 || self.conversion_has_endian_hint(params) {
            return Some(target_resolved);
        }
        let issue = match self.primitive_conversion_family(elem) {
            PrimitiveConversionFamily::Float => ISSUE_BYTES_TO_FLOAT_UNSPECIFIED,
            _ => ISSUE_BYTES_TO_NUMBER_UNSPECIFIED,
        };
        self.invalid_conversion(issue, span);
        Some(self.error_type)
    }

    /// `lista<E> ↦ octeti` encodes each numeric element into its exact byte
    /// representation. Wider values require an explicit byte order; u8/i8 do
    /// not have one.
    fn check_numeric_list_to_bytes_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let target_is_bytes = matches!(
            self.types.get(self.resolve_inferred_type(target_resolved)),
            Type::Primitive(Primitive::Octeti)
        ) || self.is_bytes_list(target_resolved);
        if !target_is_bytes {
            return None;
        }
        // A dynamic numeric list targeting `lista<b8>` is a list-to-list
        // width conversion, so the bits checker owns its endian requirement
        // and named refusal. This row handles scalar and bytes carriers.
        if self.is_bytes_list(target_resolved)
            && matches!(
                self.types.get(self.resolve_inferred_type(source_ty)),
                Type::Array(_)
            )
        {
            return None;
        }
        let Type::Array(elem) = self
            .types
            .get(self.resolve_inferred_type(source_ty))
            .clone()
        else {
            return None;
        };
        if self.bits_width_of(elem).is_some() {
            return self.check_bits_conversion(source_ty, target_resolved, params, span);
        }
        if !matches!(
            self.primitive_conversion_family(elem),
            PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float
        ) {
            return None;
        }
        let Some(width) = bytes_list_element_width_bytes(self.types.get(elem)) else {
            self.invalid_conversion(ISSUE_NUMERIC_TO_BYTES_UNSPECIFIED, span);
            return Some(self.error_type);
        };
        if width == 1 && !params.is_empty() {
            return None;
        }
        if width > 1 && !self.conversion_has_endian_hint(params) {
            self.invalid_conversion(ISSUE_NUMERIC_TO_BYTES_UNSPECIFIED, span);
            return Some(self.error_type);
        }
        Some(target_resolved)
    }

    /// `W ↦ octeti<N> via Be|Le` is the infallible write inverse of
    /// `octeti ↦ W`. The byte length is exactly the element width, so the row
    /// takes no `⊥` recovery and no failure channel. A source without an
    /// exact endian width (`int`, `u8`/`i8`, `f16`, `bf16`, policy floats) or
    /// a missing/foreign hint stays with `numeric_to_bytes_unspecified`; a
    /// capacity that is not the literal width is `bytes_endian_width_mismatch`.
    /// An 8-bit source is not built: an 8-bit value has no byte order.
    fn check_numeric_to_bounded_bytes_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let Type::BoundedOcteti { capacity } = self
            .types
            .get(self.resolve_inferred_type(target_resolved))
            .clone()
        else {
            return None;
        };
        if self.is_inf_type(source_ty)
            || !matches!(
                self.primitive_conversion_family(source_ty),
                PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float
            )
        {
            return None;
        }
        let Some(width) =
            endian_read_width_bytes(self.types.get(self.resolve_inferred_type(source_ty)))
        else {
            self.invalid_conversion(ISSUE_NUMERIC_TO_BYTES_UNSPECIFIED, span);
            return Some(self.error_type);
        };
        if !self.conversion_has_endian_hint(params) {
            self.invalid_conversion(ISSUE_NUMERIC_TO_BYTES_UNSPECIFIED, span);
            return Some(self.error_type);
        }
        let IndexExpr::Literal(capacity) = self.types.get_index(capacity).clone() else {
            self.invalid_conversion(ISSUE_BYTES_ENDIAN_WIDTH_MISMATCH, span);
            return Some(self.error_type);
        };
        if usize::try_from(capacity) != Ok(width) {
            self.invalid_conversion(ISSUE_BYTES_ENDIAN_WIDTH_MISMATCH, span);
            return Some(self.error_type);
        }
        Some(target_resolved)
    }

    /// `tensor<E, [d1, ..]> ↦ octeti via Be|Le` is the exact inverse of
    /// `octeti ↦ tensor`: element `i` becomes bytes `[i*w, (i+1)*w)` in the
    /// hinted order, no numeric conversion. The hint is required for every
    /// element wider than 8 bits and the row cannot fail (the length is
    /// `product(shape) x w`).
    fn check_tensor_to_bytes_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !(matches!(
            self.types.get(self.resolve_inferred_type(target_resolved)),
            Type::Primitive(Primitive::Octeti)
        ) || self.is_bytes_list(target_resolved))
        {
            return None;
        }
        let Type::Tensor(elem, _) = self
            .types
            .get(self.resolve_inferred_type(source_ty))
            .clone()
        else {
            return None;
        };
        // An 8-bit element has no byte order, so it takes no `via` clause
        // and a clause written on it is refused; every wider element still
        // requires one.
        let one_byte = matches!(
            self.types.get(self.resolve_inferred_type(elem)),
            Type::SizedNumeric(Primitive::Numerus, NumericWidth::I8 | NumericWidth::U8)
        );
        if one_byte {
            if !params.is_empty() {
                self.invalid_conversion(super::bits::BITS_VIA_CLAUSE_NOT_ALLOWED, span);
                return Some(self.error_type);
            }
            return Some(target_resolved);
        }
        if !self.conversion_has_endian_hint(params) {
            self.invalid_conversion(ISSUE_TENSOR_TO_BYTES_UNSPECIFIED, span);
            return Some(self.error_type);
        }
        if bytes_tensor_element_width_bytes(self.types.get(self.resolve_inferred_type(elem)))
            .is_none()
        {
            self.invalid_conversion(ISSUE_TENSOR_TO_BYTES_ELEMENT_UNSUPPORTED, span);
            return Some(self.error_type);
        }
        Some(target_resolved)
    }

    /// `octeti ↦ tensor<E, [d1, ..]> via Be|Le` is a faithful bit
    /// reinterpretation of the bytes (row-major, byte order from the hint).
    /// The hint is required for every element wider than 8 bits and forbidden
    /// on 8-bit ones; `E` is one of u8 i8 i16 u16 i32
    /// u32 i64 u64 f32 f64, or a fixed-layout genus (little-endian only:
    /// `Le` required, width from the layout law). The byte length
    /// must equal `product(shape) x width` exactly: checked here only when the
    /// source length is static (a byte-list literal or a constant window), every
    /// extent is a literal and the element is a scalar; otherwise it is a
    /// runtime check (a genus row's width is not known to the checker).
    fn check_bytes_to_tensor_conversion(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        target_carrier: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !self.is_bytes_tensor_source(source_ty) {
            return None;
        }
        let Type::Tensor(elem, shape) = self.types.get(target_carrier).clone() else {
            return None;
        };
        // A genus element is a fixed-layout record whose byte
        // image is the device layout law's: little-endian, field offsets from
        // `resolve_struct_layout`. The checker cannot see that layout, so it
        // admits the element, requires the explicit `Le` clause (a `Be` clause
        // is refused by name) and leaves the byte count to the run-time check:
        // truncation, misalignment and overflow are named conversion failures.
        if matches!(
            self.types.get(self.resolve_inferred_type(elem)),
            Type::Struct(_)
        ) {
            if !self.conversion_has_endian_hint(params) {
                self.invalid_conversion(ISSUE_BYTES_TO_TENSOR_UNSPECIFIED, span);
                return Some(self.error_type);
            }
            if self.conversion_has_big_endian_hint(params) {
                self.invalid_conversion(ISSUE_BYTES_TO_TENSOR_RECORD_BIG_ENDIAN, span);
                return Some(self.error_type);
            }
            return Some(target_resolved);
        }
        // An 8-bit element has no byte order, so it takes no `via` clause
        // and a clause written on it is refused; every wider element still
        // requires one.
        let one_byte = matches!(
            self.types.get(self.resolve_inferred_type(elem)),
            Type::SizedNumeric(Primitive::Numerus, NumericWidth::I8 | NumericWidth::U8)
        );
        if one_byte {
            if !params.is_empty() {
                self.invalid_conversion(super::bits::BITS_VIA_CLAUSE_NOT_ALLOWED, span);
                return Some(self.error_type);
            }
        } else if !self.conversion_has_endian_hint(params) {
            self.invalid_conversion(ISSUE_BYTES_TO_TENSOR_UNSPECIFIED, span);
            return Some(self.error_type);
        }
        let Some(width) =
            bytes_tensor_element_width_bytes(self.types.get(self.resolve_inferred_type(elem)))
        else {
            self.invalid_conversion(ISSUE_BYTES_TO_TENSOR_ELEMENT_UNSUPPORTED, span);
            return Some(self.error_type);
        };
        let expected = radix_types::i64s_from_literal_index(shape, self.types).and_then(|dims| {
            dims.iter().try_fold(width as u128, |acc, dim| {
                acc.checked_mul(u128::try_from(*dim).ok()?)
            })
        });
        if let (Some(expected), Some(actual)) = (expected, self.static_bytes_window_len(source))
            && expected != actual as u128
        {
            self.errors.push(
                SemanticError::structured(SemanticErrorKind::ConversionInvalid, span)
                    .with_arg("issue", ISSUE_BYTES_TO_TENSOR_LENGTH_MISMATCH)
                    .with_arg("expected", expected.to_string())
                    .with_arg("actual", actual.to_string()),
            );
            return Some(self.error_type);
        }
        Some(target_resolved)
    }

    /// The byte-string forms of a conversion side: `lista<b8>` (`bytes`) and
    /// the bounded `octeti<N>` form. One helper for every byte row (bulk
    /// decode, endian windows, register targets, the tensor inverse).
    fn is_bytes_tensor_source(&self, source_ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(source_ty)) {
            Type::Primitive(Primitive::Octeti) | Type::BoundedOcteti { .. } => true,
            _ => self.is_bytes_list(source_ty),
        }
    }

    /// `lista<b8>`: the unbounded raw-bits byte list `octeti`/`bytes` names.
    fn is_bytes_list(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Array(element) => {
                self.bits_width_of(*element) == Some(radix_types::BitsWidth::B8)
            }
            _ => false,
        }
    }

    /// The conversion family used by the refusing primitive rows: a byte list
    /// is the `Bytes` family on either side, every other type keeps its
    /// ordinary family.
    fn bytes_conversion_family(&self, ty: TypeId) -> PrimitiveConversionFamily {
        if self.is_bytes_list(ty) {
            PrimitiveConversionFamily::Bytes
        } else {
            self.primitive_conversion_family(ty)
        }
    }

    /// Register-class rows. Register-in windows
    /// (`octeti<N> ↦ vector<T, N/width>`), register-out
    /// (`vector<T, size N> ↦ lista<T>` / `↦ octeti<N>`), and element bridges
    /// (`vector<T, size N> ↦ vector<U, size N>`). Window elements are u16/u32
    /// only in the current row set; every window needs a static byte length
    /// with `widths × count = N` and a `Be`/`Le` hint. Out-of-set bridges and
    /// wrong widths fail closed.
    fn check_register_conversion(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        match (
            self.types.get(source_resolved).clone(),
            self.types.get(target_resolved).clone(),
        ) {
            // Register-in: exact static bytes window into a vector register.
            (source_kind, Type::Vector(elem, width))
                if matches!(
                    source_kind,
                    Type::BoundedOcteti { .. } | Type::Primitive(Primitive::Octeti)
                ) || self.is_bytes_list(source_resolved) =>
            {
                if !self.conversion_has_endian_hint(params) {
                    self.invalid_conversion(ISSUE_BYTES_TO_VECTOR_UNSPECIFIED, span);
                    return Some(self.error_type);
                }
                let Some(count) = crate::literal_vector_width(width, self.types) else {
                    self.invalid_conversion(ISSUE_LIST_TO_VECTOR_LITERAL_WIDTH, span);
                    return Some(self.error_type);
                };
                let Some(element_bytes) = self.register_element_width_bytes(elem) else {
                    self.invalid_conversion(ISSUE_REGISTER_WINDOW_WIDTH_MISMATCH, span);
                    return Some(self.error_type);
                };
                let Some(window_bytes) = self.register_window_len(source, source_resolved) else {
                    self.invalid_conversion(ISSUE_BYTES_TO_VECTOR_UNSPECIFIED, span);
                    return Some(self.error_type);
                };
                if u64::from(count) * u64::from(element_bytes) != window_bytes {
                    self.invalid_conversion(ISSUE_REGISTER_WINDOW_WIDTH_MISMATCH, span);
                    return Some(self.error_type);
                }
                Some(target_resolved)
            }
            // Register-out / bridges from a vector register.
            (Type::Vector(elem, width), target_ty) => {
                let Some(count) = crate::literal_vector_width(width, self.types) else {
                    self.invalid_conversion(ISSUE_LIST_TO_VECTOR_LITERAL_WIDTH, span);
                    return Some(self.error_type);
                };
                match target_ty {
                    Type::Array(target_elem) => {
                        if self.types.equals(elem, target_elem) {
                            Some(target_resolved)
                        } else {
                            self.invalid_conversion(ISSUE_REGISTER_OUT_ELEMENT_MISMATCH, span);
                            Some(self.error_type)
                        }
                    }
                    Type::BoundedOcteti { capacity } => {
                        if !self.conversion_has_endian_hint(params) {
                            self.invalid_conversion(ISSUE_VECTOR_TO_BYTES_UNSPECIFIED, span);
                            return Some(self.error_type);
                        }
                        let Some(element_bytes) = self.register_element_width_bytes(elem) else {
                            self.invalid_conversion(ISSUE_REGISTER_WINDOW_WIDTH_MISMATCH, span);
                            return Some(self.error_type);
                        };
                        let IndexExpr::Literal(capacity) = self.types.get_index(capacity).clone()
                        else {
                            self.invalid_conversion(ISSUE_REGISTER_WINDOW_WIDTH_MISMATCH, span);
                            return Some(self.error_type);
                        };
                        if u64::from(count) * u64::from(element_bytes) != capacity {
                            self.invalid_conversion(ISSUE_REGISTER_WINDOW_WIDTH_MISMATCH, span);
                            return Some(self.error_type);
                        }
                        Some(target_resolved)
                    }
                    Type::Vector(target_elem, target_width) => {
                        let target_count = crate::literal_vector_width(target_width, self.types);
                        if target_count != Some(count) {
                            self.invalid_conversion(ISSUE_REGISTER_BRIDGE_WIDTH_MISMATCH, span);
                            return Some(self.error_type);
                        }
                        if self.register_bridge_element_allowed(elem, target_elem) {
                            Some(target_resolved)
                        } else {
                            self.invalid_conversion(
                                ISSUE_REGISTER_BRIDGE_ELEMENT_UNSUPPORTED,
                                span,
                            );
                            Some(self.error_type)
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Register window element widths the current rows admit: u16 and u32
    /// integer only.
    fn register_element_width_bytes(&self, elem: TypeId) -> Option<u8> {
        match self.types.get(self.resolve_inferred_type(elem)) {
            Type::SizedNumeric(Primitive::Numerus, NumericWidth::U16) => Some(2),
            Type::SizedNumeric(Primitive::Numerus, NumericWidth::U32) => Some(4),
            _ => None,
        }
    }

    /// Static byte length of a register-in source: a literal/index window, or
    /// a bounded `octeti<N>` value with a literal capacity.
    fn register_window_len(&self, source: &HirExpression, source_resolved: TypeId) -> Option<u64> {
        if let Some(len) = self.static_bytes_window_len(source) {
            return Some(len as u64);
        }
        match self.types.get(source_resolved) {
            Type::BoundedOcteti { capacity } => match self.types.get_index(*capacity) {
                IndexExpr::Literal(capacity) => Some(*capacity),
                _ => None,
            },
            _ => None,
        }
    }

    /// Bridge element set: numeric scalar → numeric scalar (number/float).
    fn register_bridge_element_allowed(&self, elem: TypeId, target_elem: TypeId) -> bool {
        let numeric = |ty: TypeId| {
            matches!(
                self.types.get(self.resolve_inferred_type(ty)),
                Type::Primitive(Primitive::Numerus | Primitive::Fractus)
                    | Type::SizedNumeric(Primitive::Numerus | Primitive::Fractus, _)
            )
        };
        numeric(elem) && numeric(target_elem)
    }

    /// Reject primitive `↦` pairs with no single obvious meaning (byte
    /// reinterpretation, etc.). A list of anything but a bits marker is not
    /// text: `lista<T> ↦ textus` and `lista<T, magnitudo N> ↦ textus<M>` have
    /// no grammar row for any `T`; the byte buffer (`octeti`) is a distinct
    /// type and keeps its row. A registered user conversion row for the pair
    /// stays authoritative.
    fn check_list_to_text_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        target_carrier: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !matches!(
            self.types.get(target_carrier),
            Type::Primitive(Primitive::Textus) | Type::BoundedTextus { .. }
        ) {
            return None;
        }
        let source = self.resolve_inferred_type(source_ty);
        let element = match self.types.get(source) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => *element,
            _ => return None,
        };
        let element = self.resolve_inferred_type(element);
        if matches!(
            self.types.get(element),
            Type::Bits(_)
                | Type::Primitive(Primitive::Octeti | Primitive::Valor | Primitive::Ignotum)
                | Type::Param(_)
                | Type::Infer(_)
        ) {
            return None;
        }
        if self
            .resolver
            .conversion_row_for(source, target_resolved)
            .is_some()
        {
            return None;
        }
        self.invalid_conversion(ISSUE_LIST_TO_TEXT_UNSUPPORTED, span);
        Some(self.error_type)
    }

    /// Mirror of `check_list_to_text_conversion`: a string does
    /// not become a list of anything — the element type does not say which
    /// encoding it is. `textus ↦ lista<bN>` is the encoded text row and is
    /// handled earlier by `check_bits_text_conversion`; a registered user
    /// conversion row for the pair stays authoritative.
    fn check_text_to_list_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        target_carrier: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !matches!(
            self.types.get(target_carrier),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        ) {
            return None;
        }
        let source = self.resolve_inferred_type(source_ty);
        if !matches!(
            self.types.get(source),
            Type::Primitive(Primitive::Textus) | Type::BoundedTextus { .. }
        ) {
            return None;
        }
        if self
            .resolver
            .conversion_row_for(source, target_resolved)
            .is_some()
        {
            return None;
        }
        self.invalid_conversion(ISSUE_TEXT_TO_LIST_UNSUPPORTED, span);
        Some(self.error_type)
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
        // A bounded `octeti<N>` source is the read inverse of the write row
        // (`W ↦ octeti<N> via Be|Le`): route it to the endian-decode rows when
        // the target is a numeric scalar. Every other pair (bool, text,
        // ascii) keeps its ordinary family below.
        let source_family = match self.types.get(self.resolve_inferred_type(source_ty)) {
            Type::BoundedOcteti { .. }
                if matches!(
                    target_family,
                    PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float
                ) =>
            {
                PrimitiveConversionFamily::Bytes
            }
            _ => self.bytes_conversion_family(source_ty),
        };
        let issue = match (source_family, target_family) {
            (
                PrimitiveConversionFamily::Number
                | PrimitiveConversionFamily::Float
                | PrimitiveConversionFamily::Bivalens,
                PrimitiveConversionFamily::Bytes,
            ) => {
                // `inf ↦ octeti via Be|Le` is the one integer row with a
                // total byte form (minimal two's complement).
                (!(self.is_inf_type(source_ty) && self.conversion_has_endian_hint(params)))
                    .then_some(ISSUE_NUMERIC_TO_BYTES_UNSPECIFIED)
            }
            (PrimitiveConversionFamily::Bytes, PrimitiveConversionFamily::Number) => {
                self.bytes_to_number_issue(source, source_ty, target_resolved, params)
            }
            (PrimitiveConversionFamily::Bytes, PrimitiveConversionFamily::Float) => {
                self.bytes_to_float_issue(source, source_ty, target_resolved, params)
            }
            (PrimitiveConversionFamily::Bytes, PrimitiveConversionFamily::Bivalens) => {
                Some(ISSUE_BYTES_TO_BIVALENS_UNSUPPORTED)
            }
            _ => None,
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
    ) -> Option<&'static str> {
        if !self.conversion_has_endian_hint(params) {
            return Some(ISSUE_BYTES_TO_NUMBER_UNSPECIFIED);
        }
        // `octeti ↦ inf via Be|Le` decodes any length (the exact inverse of
        // the minimal two's-complement encode); no window width.
        if self.is_inf_type(target_resolved) {
            return None;
        }
        let Some(need) = endian_read_width_bytes(self.types.get(target_resolved)) else {
            return Some(ISSUE_BYTES_TO_NUMBER_UNSPECIFIED);
        };
        match self.static_bytes_window_len(source) {
            Some(got) if got != need => Some(ISSUE_BYTES_ENDIAN_WIDTH_MISMATCH),
            _ => match self.bounded_bytes_literal_capacity(source_ty) {
                Some(capacity) if capacity < need => Some(ISSUE_BYTES_ENDIAN_WIDTH_MISMATCH),
                _ => None,
            },
        }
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
    ) -> Option<&'static str> {
        if !self.conversion_has_endian_hint(params) {
            return Some(ISSUE_BYTES_TO_FLOAT_UNSPECIFIED);
        }
        let Some(need) = endian_read_width_bytes(self.types.get(target_resolved)) else {
            return Some(ISSUE_BYTES_TO_FLOAT_UNSPECIFIED);
        };
        match self.static_bytes_window_len(source) {
            Some(got) if got != need => Some(ISSUE_BYTES_ENDIAN_WIDTH_MISMATCH),
            _ => match self.bounded_bytes_literal_capacity(source_ty) {
                Some(capacity) if capacity < need => Some(ISSUE_BYTES_ENDIAN_WIDTH_MISMATCH),
                _ => None,
            },
        }
    }

    /// Literal byte capacity of a bounded `octeti<N>` source. A read whose
    /// target width exceeds the carrier capacity can never succeed: an
    /// `octeti<2>` holds at most two bytes, so `↦ u32` fails closed at
    /// typecheck. A capacity larger than `need` stays accepted (the live
    /// length may equal `need`, checked at run time).
    fn bounded_bytes_literal_capacity(&self, source_ty: TypeId) -> Option<usize> {
        match self.types.get(self.resolve_inferred_type(source_ty)) {
            Type::BoundedOcteti { capacity } => match self.types.get_index(*capacity) {
                IndexExpr::Literal(capacity) => usize::try_from(*capacity).ok(),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether a `Be` clause is among `params` (the record row admits `Le` only).
    fn conversion_has_big_endian_hint(&self, params: &[Symbol]) -> bool {
        let Some(interner) = self.interner else {
            return false;
        };
        params
            .iter()
            .any(|param| matches!(interner.resolve(*param), "be" | "Be"))
    }

    /// Whether any `via` parameter names `be`, `Be`, `le`, or `Le`.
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
            .any(|param| matches!(interner.resolve(*param), "be" | "Be" | "le" | "Le"))
    }

    /// Require explicit rounding for classified real-to-integer conversions.
    ///
    /// A float/decimal fact paired with an integer-family target (`numerus`,
    /// sized integers, `inf`, wrapping/saturating words) needs a recognized
    /// `Floor`/`Ceil`/`HalfEven`/`Trunc` hint. Missing rounding and rounding on
    /// an inapplicable pair receive different named diagnostics.
    /// `Ok(true)` means a rounding hint was accepted; `Ok(false)` means this
    /// pair does not require rounding and none was supplied. `Err(())` means
    /// the missing/inapplicable hint diagnostic has already been appended.
    /// Recognition depends on `numeric_fact` and the available interner; this
    /// helper does not reject unrelated extra hints.
    fn check_rounding_conversion(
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
                    "Floor" => Some("Floor"),
                    "ceil" => Some("ceil"),
                    "Ceil" => Some("Ceil"),
                    "half_even" => Some("half_even"),
                    "HalfEven" => Some("HalfEven"),
                    "trunc" => Some("trunc"),
                    "Trunc" => Some("Trunc"),
                    _ => None,
                })
        });
        let source = self.peel_alias_chain(self.resolve_inferred_type(source_ty));
        let from_real = matches!(
            numeric_fact(self.types.get(source)).map(|fact| fact.family),
            Some(NumericFactFamily::Float { .. } | NumericFactFamily::Decimal)
        );
        let to_integer = self.is_integer_conversion_operand(target_resolved);
        match (from_real && to_integer, hint) {
            (true, None) => {
                self.invalid_conversion(ISSUE_FLOAT_TO_INTEGER_REQUIRES_ROUNDING, span);
                Err(())
            }
            (false, Some(hint)) => {
                self.invalid_conversion_with_args(
                    ISSUE_CONVERSION_VIA_UNKNOWN_HINT,
                    span,
                    &[("hint", hint)],
                );
                Err(())
            }
            (rounds, _) => Ok(rounds),
        }
    }

    /// Select the radix/endian refusal for a direct decimal number target.
    ///
    /// Only recognized `Hex`/`Bin`/`Oct` and `Be`/`Le` spellings are refused;
    /// other hints, an absent interner, or another target produce `None`.
    /// Radix parsing and endian unpacking are integer-family operations here,
    /// not a decimal representation choice.
    fn decimal_target_hint_issue(
        &self,
        target_resolved: TypeId,
        params: &[Symbol],
    ) -> Option<&'static str> {
        if !matches!(
            self.types.get(target_resolved),
            Type::SizedNumeric(Primitive::Numerus, width) if width.is_decimal()
        ) {
            return None;
        }
        let interner = self.interner?;
        params
            .iter()
            .find_map(|param| match interner.resolve(*param) {
                "hex" | "Hex" | "bin" | "Bin" | "oct" | "Oct" => {
                    Some(ISSUE_DECIMAL_RADIX_HINT_REJECTED)
                }
                "be" | "Be" | "le" | "Le" => Some(ISSUE_DECIMAL_ENDIAN_HINT_REJECTED),
                _ => None,
            })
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
        match self.types.get(target_resolved) {
            Type::BoundedAscii { capacity } => {
                let capacity = *capacity;
                if let PrimitiveConversionFamily::Number =
                    self.primitive_conversion_family(source_ty)
                {
                } else {
                    self.invalid_conversion(ISSUE_UNSUPPORTED_CONVERSION, span);
                    return Some(self.error_type);
                }
                // `n ↦ ascii<N> via Hex` is integer digit packing; a scaled
                // decimal has no radix digits.
                if matches!(
                    self.types.get(self.resolve_inferred_type(source_ty)),
                    Type::SizedNumeric(Primitive::Numerus, width) if width.is_decimal()
                ) {
                    self.invalid_conversion(ISSUE_DECIMAL_RADIX_HINT_REJECTED, span);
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
                            let radix = self
                                .ascii_format_radix(params)
                                .expect("ascii format hint checked above");
                            let digits = ascii_pack_digit_count(value.unsigned_abs(), radix);
                            let witness = self.types.intern_index(IndexExpr::Literal(digits));
                            self.constrain_index_equal(capacity, witness, span);
                        } else if !has_recovery {
                            self.invalid_conversion(ISSUE_ASCII_PACK_NEGATIVE_SOURCE, span);
                            return Some(self.error_type);
                        }
                    }
                    return Some(target_resolved);
                }

                if !has_recovery
                    && let Some(issue) =
                        self.ascii_format_pack_const_issue(source, resolved_capacity, params)
                {
                    self.invalid_conversion(issue, span);
                    return Some(self.error_type);
                }
                Some(target_resolved)
            }
            Type::Primitive(Primitive::Ascii) => {
                self.invalid_conversion(ISSUE_ASCII_FORMAT_HINT_NOT_CAPACITY, span);
                Some(self.error_type)
            }
            _ => None,
        }
    }

    /// Whether a `Hex`/`Bin`/`Oct` format clause is among the `via` params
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

    /// The radix of the first `Hex`/`Bin`/`Oct` format clause in `params` —
    /// 16, 2, or 8. `None` with no clause or no interner.
    fn ascii_format_radix(&self, params: &[Symbol]) -> Option<u32> {
        let interner = self.interner?;
        params
            .iter()
            .find_map(|param| match interner.resolve(*param) {
                "hex" | "Hex" => Some(16),
                "bin" | "Bin" => Some(2),
                "oct" | "Oct" => Some(8),
                _ => None,
            })
    }

    /// The const refusal for a literal `n ↦ ascii<N> via Hex|Bin|Oct`: a
    /// negative literal, or a non-negative literal whose digit count in the
    /// hinted radix exceeds the literal capacity `N`. `None` when the source
    /// is not a literal or the capacity is not yet a literal (the runtime
    /// carrier still fails closed).
    fn ascii_format_pack_const_issue(
        &self,
        source: &HirExpression,
        capacity: radix_types::IndexId,
        params: &[Symbol],
    ) -> Option<&'static str> {
        let value = static_integer_magnitude(source)?;
        if value < 0 {
            return Some(ISSUE_ASCII_PACK_NEGATIVE_SOURCE);
        }
        let IndexExpr::Literal(width) = self.types.get_index(capacity) else {
            return None;
        };
        let radix = self.ascii_format_radix(params)?;
        let digits = ascii_pack_digit_count(value.unsigned_abs(), radix);
        if digits > *width {
            Some(ISSUE_ASCII_PACK_WIDTH_OVERFLOW)
        } else {
            None
        }
    }

    /// Compile-time window length: a whole byte-list literal, or a constant
    /// `lo‥hi` / `lo…hi` index. Unknown length is a runtime check.
    fn static_bytes_window_len(&self, source: &HirExpression) -> Option<usize> {
        match &source.kind {
            HirExpressionKind::Literal(HirLiteral::Octeti(sym)) => {
                let raw = self.interned_literal_payload(*sym)?;
                radix_lexer::octeti_literal::decode_hex_bytes(raw)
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
        let source_promissum = matches!(self.types.get(source_resolved), Type::Promissum(_));
        let target_promissum = matches!(self.types.get(target_resolved), Type::Promissum(_));

        let issue = match (source_promissum, target_promissum) {
            (false, true) => Some(ISSUE_PROMISSUM_TARGET_BOUNDARY),
            (true, false) => Some(ISSUE_PROMISSUM_SOURCE_BOUNDARY),
            _ => None,
        };

        if let Some(issue) = issue {
            self.invalid_conversion(issue, span);
            return Some(self.error_type);
        }
        None
    }

    /// Validate dense/sparse representation pairs without claiming a result.
    ///
    /// A tensor/sparse pair needs equal elements and locally unifiable shapes;
    /// any other pairing involving sparse storage is refused. `None` covers
    /// both an admitted pair and an unrelated pair, so dispatch must continue.
    /// `Some(error_type)` means a named refusal was appended.
    fn check_sparse_tensor_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        let source = self.types.get(source_resolved);
        let target = self.types.get(target_resolved);

        let Some((from_elem, from_shape, to_elem, to_shape)) = sparse_tensor_pair(source, target)
        else {
            if matches!(source, Type::Sparsa(_, _)) || matches!(target, Type::Sparsa(_, _)) {
                self.invalid_conversion(ISSUE_SPARSA_COLLECTION_UNSUPPORTED, span);
                return Some(self.error_type);
            }
            return None;
        };

        if !self.types.equals(from_elem, to_elem) {
            self.invalid_conversion(ISSUE_SPARSA_TENSOR_ELEMENT_MISMATCH, span);
            return Some(self.error_type);
        }

        if !self.index_shapes_unify(from_shape, to_shape) {
            self.invalid_conversion(ISSUE_SPARSA_TENSOR_SHAPE_MISMATCH, span);
            return Some(self.error_type);
        }

        None
    }

    /// Reject tensor/scalar crossings and incompatible tensor/tensor pairs.
    ///
    /// Tensor pairs need locally unifiable shapes and the numeric-width
    /// helper's element-conversion permission. `None` means no refusal here,
    /// including for unrelated pairs; it does not settle recovery or channels.
    /// `Some(error_type)` reports the first applicable shape/element refusal.
    fn check_tensor_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        let tensor_pair = match (
            self.types.get(source_resolved),
            self.types.get(target_resolved),
        ) {
            (Type::Tensor(from_elem, from_shape), Type::Tensor(to_elem, to_shape)) => {
                Some((*from_elem, *from_shape, *to_elem, *to_shape))
            }
            _ => None,
        };
        let shapes_unify = tensor_pair.is_none_or(|(_, from_shape, _, to_shape)| {
            self.index_shapes_unify(from_shape, to_shape)
        });
        let issue = match (
            self.types.get(source_resolved),
            self.types.get(target_resolved),
        ) {
            (Type::Tensor(_, _), target) if Self::is_tensor_scalar_extract_target(target) => {
                Some(ISSUE_TENSOR_TO_SCALAR_UNSUPPORTED)
            }
            (source, Type::Tensor(_, _)) if Self::is_tensor_scalar_extract_target(source) => {
                Some(ISSUE_SCALAR_TO_TENSOR_UNSUPPORTED)
            }
            (Type::Tensor(_, _), Type::Tensor(_, _)) if !shapes_unify => {
                Some(ISSUE_TENSOR_SHAPE_MISMATCH)
            }
            (Type::Tensor(from_elem, _), Type::Tensor(to_elem, _))
                if !crate::numeric_width::tensor_element_conversio_allowed(
                    self.types, *from_elem, *to_elem,
                ) =>
            {
                Some(ISSUE_TENSOR_ELEMENT_MISMATCH)
            }
            _ => None,
        };

        if let Some(issue) = issue {
            self.invalid_conversion(issue, span);
            return Some(self.error_type);
        }
        None
    }

    /// The exact `tensor ↔ vector` and `tensor ↔ matrix` family crossings.
    /// Accepting the pair needs equal element types and equal static extents;
    /// the extent and element refusals reuse the tensor issues. Pairs outside
    /// these four (non-static extents, another rank, every other family
    /// pairing) are not this bridge and keep their existing refusal.
    fn check_collection_family_bridge_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        recovery: Option<&mut HirExpression>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        let (source_elem, target_elem, source_extents, target_extents) =
            self.collection_family_bridge_pair(source_resolved, target_resolved)?;
        if source_extents != target_extents {
            self.invalid_conversion(ISSUE_TENSOR_SHAPE_MISMATCH, span);
            return Some(self.error_type);
        }
        if !self.types.equals(source_elem, target_elem) {
            self.invalid_conversion(ISSUE_TENSOR_ELEMENT_MISMATCH, span);
            return Some(self.error_type);
        }
        self.settle_conversion_result(recovery, source_ty, target_resolved, span);
        Some(target_resolved)
    }

    /// The four accepted bridge pairs, as `(source element, target element,
    /// source extents, target extents)`. Only a static rank-1 tensor against a
    /// literal vector width, or a static rank-2 tensor against a literal
    /// matrix shape, names a pair at all.
    fn collection_family_bridge_pair(
        &mut self,
        source_resolved: TypeId,
        target_resolved: TypeId,
    ) -> Option<(TypeId, TypeId, Vec<u64>, Vec<u64>)> {
        let pair = match (
            self.types.get(source_resolved).clone(),
            self.types.get(target_resolved).clone(),
        ) {
            (Type::Tensor(elem, shape), Type::Vector(vector_elem, width)) => {
                let width = u64::from(crate::literal_vector_width(width, self.types)?);
                let extents = self.static_tensor_extents(shape)?;
                let [extent] = extents.as_slice() else {
                    return None;
                };
                (elem, vector_elem, vec![*extent], vec![width])
            }
            (Type::Vector(vector_elem, width), Type::Tensor(elem, shape)) => {
                let width = u64::from(crate::literal_vector_width(width, self.types)?);
                let extents = self.static_tensor_extents(shape)?;
                let [extent] = extents.as_slice() else {
                    return None;
                };
                (vector_elem, elem, vec![width], vec![*extent])
            }
            (Type::Tensor(elem, shape), Type::Matrix(matrix_elem, matrix_shape)) => {
                let (rows, columns) = crate::literal_matrix_shape(matrix_shape, self.types)?;
                let extents = self.static_tensor_extents(shape)?;
                let [rows_extent, columns_extent] = extents.as_slice() else {
                    return None;
                };
                (
                    elem,
                    matrix_elem,
                    vec![*rows_extent, *columns_extent],
                    vec![u64::from(rows), u64::from(columns)],
                )
            }
            (Type::Matrix(matrix_elem, matrix_shape), Type::Tensor(elem, shape)) => {
                let (rows, columns) = crate::literal_matrix_shape(matrix_shape, self.types)?;
                let extents = self.static_tensor_extents(shape)?;
                let [rows_extent, columns_extent] = extents.as_slice() else {
                    return None;
                };
                (
                    matrix_elem,
                    elem,
                    vec![u64::from(rows), u64::from(columns)],
                    vec![*rows_extent, *columns_extent],
                )
            }
            _ => return None,
        };
        Some(pair)
    }

    /// Static extents of a tensor figura. A reduced rank-1 tensor keeps its
    /// surviving dim as a bare `Literal` shape rather than a one-element tuple
    /// (`tensor_index::sectio_axis0_shape` reads both spellings), so both mean
    /// one dim here.
    fn static_tensor_extents(&mut self, shape: crate::IndexId) -> Option<Vec<u64>> {
        let resolved = self.resolve_index(shape);
        let dims = match self.types.get_index(resolved) {
            IndexExpr::Tuple(dims) => dims.clone(),
            IndexExpr::Literal(value) => return Some(vec![*value]),
            _ => return None,
        };
        let mut extents = Vec::with_capacity(dims.len());
        for dim in dims {
            extents.push(self.static_index_extent(dim)?);
        }
        Some(extents)
    }

    /// A dimension's extent when it is a literal; `None` for any other index
    /// expression (a hole, a runtime extent, a computed length).
    fn static_index_extent(&mut self, index: crate::IndexId) -> Option<u64> {
        let resolved = self.resolve_index(index);
        match self.types.get_index(resolved) {
            IndexExpr::Literal(value) => Some(*value),
            _ => None,
        }
    }

    /// Whether the type is a scalar numeric (`numerus`/`fractus`, bare or
    /// sized): extracting one scalar from a whole tensor, or filling a whole
    /// tensor from one scalar, is a named refusal rather than a row.
    fn is_tensor_scalar_extract_target(ty: &Type) -> bool {
        matches!(
            ty,
            Type::Primitive(Primitive::Numerus | Primitive::Fractus)
                | Type::SizedNumeric(Primitive::Numerus | Primitive::Fractus, _)
        )
    }

    /// Whether two shape index expressions unify (equal literals match,
    /// holes bind). The substitutions are local and discarded: this is a
    /// query, not a constraint recorded for later.
    fn index_shapes_unify(&mut self, from_shape: crate::IndexId, to_shape: crate::IndexId) -> bool {
        let mut subs = handroll::FxHashMap::default();
        let mut index_unifier = crate::IndexUnifier::new(self.types, &mut subs);
        index_unifier.unify(from_shape, to_shape).is_ok()
    }

    /// Admit or refuse collection-family crossings after the specialized rows.
    ///
    /// `Some(error_type)` is a diagnosed refusal; `None` means continue, either
    /// because the pair is unrelated or because this guard admitted it. Flat
    /// list-to-tensor admission can add target-hole constraints and intern the
    /// MIR shape carrier; nested literals are rechecked with target-derived
    /// element context before rectangularity analysis. Remaining families use
    /// slot equality, not element conversion. This guard does not check runtime
    /// counts or settle defaults/channels.
    fn check_collection_conversion(
        &mut self,
        source: &mut HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source_resolved = self.resolve_inferred_type(source_ty);
        match validate_lista_to_tensor_source(source_resolved, target_resolved, self.types) {
            Ok(()) => {
                // The target type is authoritative: a single `_` extent in the
                // target figura infers from the flat source's element count,
                // the same solver the from_flat row uses. Unsolvable hole
                // forms stay unsolved for the finalize hole check.
                let target_shape = match self.types.get(target_resolved) {
                    Type::Tensor(_, shape) => Some(*shape),
                    _ => None,
                };
                if let Some(shape) = target_shape {
                    super::tensor_index::constrain_conversion_target_hole_from_flat_count(
                        self, source, shape, span,
                    );
                }
                self.register_list_to_tensor_conversion_prereqs();
                return None;
            }
            Err(ListaToTensorError::NonListaSource) => {}
            Err(ListaToTensorError::NestedLista) => {
                return self.check_rectangular_list_literal_conversion(
                    source,
                    target_resolved,
                    span,
                );
            }
            Err(error) => return self.reject_list_to_tensor_conversion(error, span),
        }
        let source_shape = self.collection_conversion_shape(source_resolved)?;
        let target_shape = self.collection_conversion_shape(target_resolved)?;
        if source_shape.family == target_shape.family {
            return None;
        }

        if self.is_allowed_collection_conversion(&source_shape, &target_shape) {
            return None;
        }

        let issue = Self::collection_conversion_rejection_issue(&source_shape, &target_shape);
        self.invalid_conversion_with_args(
            issue,
            span,
            &[
                ("source_family", source_shape.family.name()),
                ("target_family", target_shape.family.name()),
            ],
        );
        Some(self.error_type)
    }

    /// `lista ↦ vector<T, size N>`: only a list literal can enter a register
    /// vector. A literal source takes the `∷` vector-target element checks;
    /// every other source — element type match or not — is the named
    /// `list_to_vector_literal_required` refusal, and the width must be a
    /// literal before any of it is judged.
    fn check_list_to_vector_conversion(
        &mut self,
        source: &mut HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let Type::Vector(target_elem, width) = self.types.get(target_resolved).clone() else {
            return None;
        };

        if crate::literal_vector_width(width, self.types).is_none() {
            self.invalid_conversion(ISSUE_LIST_TO_VECTOR_LITERAL_WIDTH, span);
            return Some(self.error_type);
        }

        if matches!(source.kind, HirExpressionKind::Array(_)) {
            self.check_verte_vector_target(source, target_elem, width, span);
            return Some(target_resolved);
        }

        let source_resolved = self.resolve_inferred_type(source_ty);
        let Type::Array(source_elem) = self.types.get(source_resolved).clone() else {
            self.invalid_conversion(ISSUE_LIST_TO_VECTOR_LITERAL_REQUIRED, span);
            return Some(self.error_type);
        };
        if !self.types.equals(source_elem, target_elem) {
            self.invalid_conversion(ISSUE_LIST_TO_VECTOR_ELEMENT_MISMATCH, span);
            return Some(self.error_type);
        }
        self.invalid_conversion(ISSUE_LIST_TO_VECTOR_LITERAL_REQUIRED, span);
        Some(self.error_type)
    }

    /// Non-literal `lista<T, magnitudo N> ↦ vector<T, size N>` — a bounded
    /// list with a literal capacity that exactly matches the vector width
    /// materializes into the register; unbounded `lista<T>` stays
    /// literal-only.
    fn check_bounded_list_to_vector_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let Type::Vector(target_elem, width) = self.types.get(target_resolved).clone() else {
            return None;
        };
        let target_width = crate::literal_vector_width(width, self.types)?;
        let source_resolved = self.resolve_inferred_type(source_ty);
        let Type::BoundedArray {
            element: source_elem,
            capacity,
        } = self.types.get(source_resolved).clone()
        else {
            return None;
        };
        if !self.types.equals(source_elem, target_elem) {
            self.invalid_conversion(ISSUE_LIST_TO_VECTOR_ELEMENT_MISMATCH, span);
            return Some(self.error_type);
        }
        match self.types.get_index(capacity) {
            IndexExpr::Literal(capacity) if u64::from(target_width) == *capacity => {
                Some(target_resolved)
            }
            _ => {
                self.invalid_conversion(ISSUE_LIST_TO_VECTOR_LITERAL_WIDTH, span);
                Some(self.error_type)
            }
        }
    }

    /// Nested `lista` literal → register `matrix<T, [R, C]>` (CPU subset ≤4×4).
    ///
    /// A nested literal source validates strictly against a literal shape
    /// (row count, per-row column count, element types). A runtime `lista<T>`
    /// source materializes into a literal or dimension-neutral (parametric)
    /// shape on an element-type contract: the runtime extent is the
    /// materialization's own contract, never a static check.
    fn check_list_to_matrix_conversion(
        &mut self,
        source: &mut HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let Type::Matrix(target_elem, shape) = self.types.get(target_resolved).clone() else {
            return None;
        };

        let Some((rows, columns)) = crate::literal_matrix_shape(shape, self.types) else {
            // A dimension-neutral target — a parametric shape has no
            // statically known extent, so only a runtime list source can
            // materialize; a literal source cannot be matched to unknown dims.
            if matches!(source.kind, HirExpressionKind::Array(_)) {
                self.invalid_conversion(ISSUE_MATRIX_MATERIALIZE_UNSUPPORTED, span);
                return Some(self.error_type);
            }
            return self.check_list_source_materializes_to_matrix(source_ty, target_resolved, span);
        };
        if rows > 4 || columns > 4 {
            self.invalid_conversion(ISSUE_MATRIX_MATERIALIZE_UNSUPPORTED, span);
            return Some(self.error_type);
        }

        let HirExpressionKind::Array(row_elements) = &mut source.kind else {
            // A runtime list source materializes into a literal shape;
            // the element type is the static contract, the extent is runtime.
            return self.check_list_source_materializes_to_matrix(source_ty, target_resolved, span);
        };
        if row_elements.len() != usize::from(rows) {
            self.invalid_conversion(ISSUE_RECTANGULAR_LIST_LITERAL_SHAPE, span);
            return Some(self.error_type);
        }

        for row in row_elements.iter_mut() {
            match row {
                HirArrayElement::Spread(expr) => {
                    self.check_expr(expr);
                    self.invalid_conversion(ISSUE_RECTANGULAR_LIST_LITERAL_SPREAD, span);
                    return Some(self.error_type);
                }
                HirArrayElement::Infer(_) => {
                    self.invalid_operand_types(
                        super::aggregate::ISSUE_SHAPE_HOLE_REQUIRES_SHAPE_ARGUMENT,
                        span,
                    );
                    return Some(self.error_type);
                }
                HirArrayElement::Expr(row_expr) => {
                    let HirExpressionKind::Array(cells) = &mut row_expr.kind else {
                        self.check_expr(row_expr);
                        self.invalid_conversion(ISSUE_LIST_TO_TENSOR_NESTED, span);
                        return Some(self.error_type);
                    };
                    if cells.len() != usize::from(columns) {
                        self.invalid_conversion(ISSUE_RECTANGULAR_LIST_LITERAL_ROW_LENGTH, span);
                        return Some(self.error_type);
                    }
                    for cell in cells.iter_mut() {
                        match cell {
                            HirArrayElement::Spread(expr) => {
                                self.check_expr(expr);
                                self.invalid_conversion(
                                    ISSUE_RECTANGULAR_LIST_LITERAL_SPREAD,
                                    span,
                                );
                                return Some(self.error_type);
                            }
                            HirArrayElement::Infer(_) => {
                                self.invalid_operand_types(
                                    super::aggregate::ISSUE_SHAPE_HOLE_REQUIRES_SHAPE_ARGUMENT,
                                    span,
                                );
                                return Some(self.error_type);
                            }
                            HirArrayElement::Expr(cell_expr) => {
                                let cell_ty =
                                    self.check_expr_with_expected(cell_expr, Some(target_elem));
                                self.unify_join(
                                    cell_ty,
                                    target_elem,
                                    cell_expr.span,
                                    ISSUE_LIST_TO_TENSOR_ELEMENT_MISMATCH,
                                );
                            }
                        }
                    }
                }
            }
        }
        Some(target_resolved)
    }

    /// Runtime `lista<T>` → `matrix<T, [R, C]>` materialization: the element
    /// type must match; the runtime extent (R×C cells) is the conversion's
    /// own contract. Bounded and unbounded listas both materialize.
    fn check_list_source_materializes_to_matrix(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let Type::Matrix(target_elem, _) = self.types.get(target_resolved).clone() else {
            return None;
        };
        let source_resolved = self.resolve_inferred_type(source_ty);
        let (Type::Array(source_elem)
        | Type::BoundedArray {
            element: source_elem,
            ..
        }
        | Type::RangedArray {
            element: source_elem,
            ..
        }) = self.types.get(source_resolved).clone()
        else {
            self.invalid_conversion(ISSUE_MATRIX_MATERIALIZE_UNSUPPORTED, span);
            return Some(self.error_type);
        };
        if !self.types.equals(source_elem, target_elem) {
            self.invalid_conversion(ISSUE_LIST_TO_TENSOR_ELEMENT_MISMATCH, span);
            return Some(self.error_type);
        }
        Some(target_resolved)
    }

    /// A nested list literal into a tensor target: first type the literal
    /// against the nested list type the target implies (so element literals
    /// adopt the tensor element), then run the shared rectangularity
    /// analysis. `None` when the analysis accepts the literal and the caller's
    /// ordinary collection checks continue; a refusal reports the analysis's
    /// named issue.
    fn check_rectangular_list_literal_conversion(
        &mut self,
        source: &mut HirExpression,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        if !matches!(source.kind, HirExpressionKind::Array(_)) {
            self.invalid_conversion(
                rectangular_list_literal_issue(RectangularListaLiteralError::NonNestedLiteral),
                span,
            );
            return Some(self.error_type);
        }

        if let Some(expected) = self.expected_nested_list_literal_type(target_resolved) {
            self.check_expr_with_expected(source, Some(expected));
        }

        match analyze_rectangular_lista_literal(source, target_resolved, self.types) {
            Ok(_) => {
                self.register_list_to_tensor_conversion_prereqs();
                None
            }
            Err(error) => {
                self.invalid_conversion(rectangular_list_literal_issue(error), span);
                Some(self.error_type)
            }
        }
    }

    /// Padded-snapshot facts for a list literal whose element type differs
    /// from the tensor element only because its constants are untyped: every
    /// item must adopt the tensor element (an integer constant into a numeric
    /// element, a float constant into a float element) or already be of it.
    /// A non-literal source never gets here: it meets the flat route's strict
    /// element rule in `resolve_bounded_lista_padded_shape`.
    fn literal_padded_shape(
        &mut self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
    ) -> Option<(TypeId, i64)> {
        let HirExpressionKind::Array(items) = &source.kind else {
            return None;
        };
        let source_resolved = self.resolve_inferred_type(source_ty);
        let (elem, target_elem, dim) =
            padded_literal_facts(source_resolved, target_resolved, self.types)?;
        let adopts = items.iter().all(|item| match item {
            HirArrayElement::Expr(expr) => self.literal_item_adopts(expr, target_elem),
            HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => false,
        });
        adopts.then_some((elem, dim))
    }

    /// Whether one literal item can adopt the tensor element type: an integer
    /// constant into any numeric element, a float constant into a float
    /// element, or an expression already typed as exactly the element.
    fn literal_item_adopts(&mut self, expr: &HirExpression, target_elem: TypeId) -> bool {
        if static_integer_magnitude(expr).is_some() {
            return is_numeric_element(target_elem, self.types);
        }
        if static_float_magnitude(expr).is_some() {
            return matches!(
                self.types.get(target_elem),
                Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _)
            );
        }
        expr.ty.is_some_and(|ty| {
            let resolved = self.resolve_inferred_type(ty);
            self.types.equals(resolved, target_elem)
        })
    }

    /// Intern the `lista<numerus>` shape carrier the MIR flat and padded
    /// list→tensor rows lower through, so the type exists even when no
    /// source spelled it.
    fn register_list_to_tensor_conversion_prereqs(&mut self) {
        ensure_lista_numerus_type(self.types);
    }

    /// Report the named issue for a flat list→tensor refusal. `None` (no
    /// diagnostic) when the error means the pair never entered the row.
    fn reject_list_to_tensor_conversion(
        &mut self,
        error: ListaToTensorError,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let issue = list_to_tensor_issue(error)?;
        self.invalid_conversion(issue, span);
        Some(self.error_type)
    }

    /// Build `lista<lista<T>>` from a tensor target's element type for contextual
    /// literal checking. This interns both list types without checking rank;
    /// rectangularity analysis owns the rank-two restriction. `None` means
    /// the supplied target is not directly a tensor.
    fn expected_nested_list_literal_type(&mut self, target_resolved: TypeId) -> Option<TypeId> {
        let Type::Tensor(elem, _) = self.types.get(target_resolved).clone() else {
            return None;
        };
        let inner = self.types.array(elem);
        Some(self.types.array(inner))
    }

    /// The collection family of a type, with its element (or key/value) slot,
    /// for the cross-collection rules; `None` for non-collection types.
    fn collection_conversion_shape(&self, ty: TypeId) -> Option<CollectionConversionShape> {
        match self.types.get(ty) {
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => Some(CollectionConversionShape {
                family: CollectionConversionFamily::Array,
                elem: Some(*elem),
                key: None,
                value: None,
            }),
            Type::Set(elem) => Some(CollectionConversionShape {
                family: CollectionConversionFamily::Set,
                elem: Some(*elem),
                key: None,
                value: None,
            }),
            Type::Map(key, value) => Some(CollectionConversionShape {
                family: CollectionConversionFamily::Map,
                elem: None,
                key: Some(*key),
                value: Some(*value),
            }),
            Type::Tensor(elem, _) => Some(CollectionConversionShape {
                family: CollectionConversionFamily::Tensor,
                elem: Some(*elem),
                key: None,
                value: None,
            }),
            Type::Cursor(elem) => Some(CollectionConversionShape {
                family: CollectionConversionFamily::Cursor,
                elem: Some(*elem),
                key: None,
                value: None,
            }),
            Type::Promissum(elem) | Type::PromissumFailable(elem, _) => {
                Some(CollectionConversionShape {
                    family: CollectionConversionFamily::Promissum,
                    elem: Some(*elem),
                    key: None,
                    value: None,
                })
            }
            _ => None,
        }
    }

    /// The cross-collection pairs allowed without an explicit row: list
    /// against copia, tensor, or cursor with equal elements, and a tabula
    /// into a list of either its key or its value type. Every other family
    /// pairing is refused.
    fn is_allowed_collection_conversion(
        &self,
        source: &CollectionConversionShape,
        target: &CollectionConversionShape,
    ) -> bool {
        match (source.family, target.family) {
            (
                CollectionConversionFamily::Array,
                CollectionConversionFamily::Set
                | CollectionConversionFamily::Tensor
                | CollectionConversionFamily::Cursor,
            )
            | (
                CollectionConversionFamily::Set
                | CollectionConversionFamily::Tensor
                | CollectionConversionFamily::Cursor,
                CollectionConversionFamily::Array,
            ) => self.collection_elems_match(source.elem, target.elem),
            (CollectionConversionFamily::Map, CollectionConversionFamily::Array) => {
                let (Some(key), Some(value), Some(elem)) = (source.key, source.value, target.elem)
                else {
                    return false;
                };
                self.types.equals(key, elem) || self.types.equals(value, elem)
            }
            _ => false,
        }
    }

    /// `Some`/`Some` equality of two optional element slots; anything else
    /// (including a missing slot) does not match.
    fn collection_elems_match(&self, left: Option<TypeId>, right: Option<TypeId>) -> bool {
        match (left, right) {
            (Some(a), Some(b)) => self.types.equals(a, b),
            _ => false,
        }
    }

    /// The named refusal for a disallowed family pairing; list into tabula
    /// has its own teaching issue, every other pairing shares
    /// `cross_collection_unsupported`.
    fn collection_conversion_rejection_issue(
        source: &CollectionConversionShape,
        target: &CollectionConversionShape,
    ) -> &'static str {
        match (source.family, target.family) {
            (CollectionConversionFamily::Array, CollectionConversionFamily::Map) => {
                ISSUE_LIST_TO_TABULA_UNSUPPORTED
            }
            _ => ISSUE_CROSS_COLLECTION_UNSUPPORTED,
        }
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
                    Type::Primitive(Primitive::Ascii | Primitive::Textus)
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
            _ => return None,
        };
        let target = self.types.get(self.resolve_inferred_type(target_resolved));
        let capacity = match target {
            Type::BoundedAscii { capacity } if ascii => *capacity,
            Type::BoundedTextus { capacity } if !ascii => *capacity,
            _ => return None,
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
            radix_lexer::textus_literal::decode_textus_literal(raw)
                .chars()
                .count() as u64
        };
        if decoded_len > *capacity {
            let issue = if ascii {
                ISSUE_ASCII_LITERAL_TOO_LONG
            } else {
                ISSUE_TEXT_LITERAL_TOO_LONG
            };
            self.invalid_operand_types_with_args(
                issue,
                span,
                &[("capacity", capacity.to_string())],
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
            (
                Type::BoundedOcteti { .. },
                Type::Primitive(Primitive::Octeti)
            ) | (
                Type::Primitive(Primitive::Octeti),
                Type::BoundedOcteti { .. }
            )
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
                Type::BoundedTextus { .. },
                Type::Primitive(Primitive::Textus)
            ) | (
                Type::Primitive(Primitive::Textus),
                Type::BoundedTextus { .. }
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

    /// The scalar family of a type for the refusing rows (see
    /// `PrimitiveConversioFamily`); a byte list reads as the bytes family
    /// and everything off the scalar map is `Other`.
    fn primitive_conversion_family(&self, ty: TypeId) -> PrimitiveConversionFamily {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Primitive(Primitive::Numerus)
            | Type::SizedNumeric(Primitive::Numerus, _)
            | Type::RangedInt { .. } => PrimitiveConversionFamily::Number,
            Type::Primitive(Primitive::Fractus)
            | Type::SizedNumeric(Primitive::Fractus, _)
            | Type::PolicyFloat(_, _) => PrimitiveConversionFamily::Float,
            Type::Primitive(Primitive::Bivalens) => PrimitiveConversionFamily::Bivalens,
            Type::Primitive(Primitive::Textus) => PrimitiveConversionFamily::Text,
            Type::Primitive(Primitive::Ascii) => PrimitiveConversionFamily::Ascii,
            // `'x'` is `ascii<1>`: the same conversion family as bare ascii,
            // so `'a' ↦ textus` / `s[i] ↦ numerus` stay explicit widens.
            // Multi-char `ascii<N>` converts through the bounded-string
            // bridges instead of this scalar family.
            Type::BoundedAscii { capacity }
                if matches!(self.types.get_index(*capacity), IndexExpr::Literal(1)) =>
            {
                PrimitiveConversionFamily::Ascii
            }
            Type::Primitive(Primitive::Octeti) => PrimitiveConversionFamily::Bytes,
            // `octeti` (en `bytes`) is `lista<b8>`: the byte-string family.
            Type::Array(element)
                if self.bits_width_of(*element) == Some(radix_types::BitsWidth::B8) =>
            {
                PrimitiveConversionFamily::Bytes
            }
            Type::Primitive(Primitive::Regex) => PrimitiveConversionFamily::Regex,
            _ => PrimitiveConversionFamily::Other,
        }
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

        // `littera` converts only along its widening chain
        // (`ascii<1> ↦ littera ↦ textus`) here. The remaining text and code
        // point conversions are dedicated rows, not scalar fallthrough.
        if self.is_littera(source) || self.is_littera(target) {
            return self.types.is_assignable(source, target);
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
                Type::Primitive(Primitive::Valor | Primitive::Ignotum)
                | Type::Param(_)
                | Type::Infer(_) => return true,
                _ => {}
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
        if matches!(self.types.get(source), Type::BoundedOcteti { .. })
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
                    Type::Primitive(Primitive::Instans) | Type::SizedInstans(_)
                )
        };
        if is_scalar(source_family, source) && is_scalar(target_family, target) {
            return true;
        }

        false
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
                | Type::Promissum(_)
                | Type::PromissumFailable(_, _)
                | Type::Vector(_, _)
                | Type::Matrix(_, _)
                | Type::Sparsa(_, _)
                | Type::Option(_)
                | Type::Ref(_, _)
                | Type::Atomic(_)
                | Type::Intervallum(..)
                | Type::Alias(_, _)
                | Type::Union(_)
                | Type::Tuple(_)
                | Type::ModularWord(_)
                | Type::RangedInt { .. }
        )
    }

    /// Walk only `Type::Alias` wrappers to their underlying type.
    ///
    /// Applied aliases, access markers, and inference substitutions are not
    /// expanded here. The caller must ensure an acyclic alias chain; unlike
    /// `resolve_inferred_type`, this query leaves inference variables untouched.
    fn peel_alias_chain(&self, ty: TypeId) -> TypeId {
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
    fn is_policy_word(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.peel_alias_chain(ty)),
            Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt {
                    policy: radix_types::IntPolicy::Wrapping | radix_types::IntPolicy::Saturating,
                    ..
                }
        )
    }

    /// A float source into a policy word can fail at run time (NaN, ±∞)
    /// unless the source is a finite literal.
    fn float_word_conversion_can_fail(&self, source: &HirExpression, source_ty: TypeId) -> bool {
        let source_ty = self.peel_alias_chain(self.resolve_inferred_type(source_ty));
        matches!(
            self.types.get(source_ty),
            Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _)
        ) && static_float_magnitude(source).is_none_or(|value| !value.is_finite())
    }

    /// Sources of a `wrapping`/`saturating` conversion: integers of any policy
    /// family, and `d64`. Float and other sources are not admitted.
    fn is_policy_word_conversion_source(&self, ty: TypeId) -> bool {
        let ty = self.resolve_inferred_type(ty);
        self.is_integer_conversion_operand(ty)
            || matches!(
                self.types.get(self.peel_alias_chain(ty)),
                Type::SizedNumeric(Primitive::Numerus, width) if *width == NumericWidth::D64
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
        )
    }

    /// Integer operand of a saturating-word conversion: `numerus<W>` (not a
    /// decimal width), `modulus<W>`, or `saturatus<W>`.
    fn is_integer_conversion_operand(&self, ty: TypeId) -> bool {
        match self.types.get(self.peel_alias_chain(ty)) {
            Type::Primitive(Primitive::Numerus)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. } => true,
            Type::SizedNumeric(Primitive::Numerus, width) => !width.is_decimal(),
            _ => false,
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
        let Some(info) = self.structs.get(&struct_def) else {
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

    /// Check text-channel propagation for a bare conversion in a known
    /// failable family.
    ///
    /// Call only after row admission and without an inline default. The family
    /// predicate does not account for numeric narrowing, stream payload policy,
    /// or a registered row's declared payload; callers check those separately.
    /// A non-failable or unrecognized pair does nothing.
    ///
    /// # Errors
    ///
    /// For a recognized failable pair, delegates to `check_text_failure_channel`
    /// to infer a sink or report an absent/incompatible one. This returns no
    /// success token: diagnostics and inference changes stay on the checker.
    pub(super) fn check_conversion_propagation_channel(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) {
        if !self.conversion_can_propagate_failure(source_ty, target_resolved) {
            return;
        }
        self.check_text_failure_channel(source_ty, target_resolved, span);
    }

    /// A failable `↦` with no `⊥` default and no enclosing handler
    /// (`fac`/`cape`, `capta`, or a function declaring `⇥ E`) is a compile
    /// error, the same rule failable calls meet. The `main {}` body is
    /// exempt: an unhandled failure there panics. Returns `true` when the
    /// conversion was rejected.
    fn reject_unhandled_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        if self.in_main_frame {
            return false;
        }
        let source = self.format_union_constituent_type(self.resolve_inferred_type(source_ty));
        let target = self.format_union_constituent_type(target_resolved);
        self.invalid_operand_types_with_args(
            ISSUE_FAILABLE_CONVERSION_REQUIRES_HANDLER,
            span,
            &[("source", source), ("target", target)],
        );
        true
    }

    /// Check or infer the active sink for a text-valued conversion failure.
    ///
    /// Call only for a bare, potentially failable row whose payload is text.
    /// Trap sinks accumulate a text member; an inference sink binds to text.
    /// Concrete sinks must be exactly `textus` or the `ignotum` escape after
    /// outer resolution, rather than merely broadly assignable from text.
    ///
    /// # Errors
    ///
    /// Without a sink, reports the handler requirement unless in the entry
    /// frame. An incompatible sink appends a structured channel diagnostic.
    /// Inference/trap unification can also diagnose; no rollback is performed.
    pub(super) fn check_text_failure_channel(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        span: radix_lexer::Span,
    ) {
        let Some(error_ty) = self.current_error.map(|sink| match sink {
            ErrorSink::Function(ty) | ErrorSink::Local(ty) => ty,
            ErrorSink::Trap(var) => self.trap_sink_type(var),
        }) else {
            self.reject_unhandled_conversion(source_ty, target_resolved, span);
            return;
        };
        // A bare failable `↦` inside a `capta` accumulates its text
        // failure payload into the trap hole, exactly as a failable call's
        // error type does (`reject_failable_call`).
        if matches!(self.current_error, Some(ErrorSink::Trap(_))) {
            let text = self.text_type();
            self.unify_assign_issue(
                text,
                error_ty,
                span,
                super::control::ISSUE_TRAP_MEMBER_TYPE_MISMATCH,
            );
            return;
        }
        let error_ty = self.resolve_inferred_type(error_ty);
        if self.is_infer(error_ty) {
            let text = self.text_type();
            self.unify_assign_issue(
                text,
                error_ty,
                span,
                ISSUE_CONVERSION_FAILURE_CHANNEL_TYPE_MISMATCH,
            );
            return;
        }
        if matches!(
            self.types.get(error_ty),
            Type::Primitive(Primitive::Textus | Primitive::Ignotum)
        ) {
            return;
        }
        self.invalid_conversion(ISSUE_CONVERSION_FAILURE_CHANNEL_TEXT_REQUIRED, span);
    }

    /// Check the failure payload of a bare stream materialization.
    ///
    /// `faber_served` selects text for a direct source served by a visible Faber
    /// handler. Otherwise the payload is `valor`: trap sinks accumulate that
    /// member, inference sinks bind to it, and concrete `valor`/`ignotum` sinks
    /// accept it directly. Another concrete sink needs a direct registered
    /// `valor`-to-sink function; its own declared failure channel must compose
    /// through the same sink before its ID is placed in `pending_conversion`.
    ///
    /// That ID is expression-scoped checker scratch, not a field on `Conversion`.
    /// The expression walker saves/restores the slot, while MIR's runtime
    /// conversion lowering selects a stream failure row from analyzed metadata.
    /// This helper does not create a persistent adaptation witness in HIR.
    ///
    /// # Errors
    ///
    /// Missing/incompatible adaptation or channel composition appends a
    /// diagnostic and leaves no new pending ID. An absent active sink is allowed
    /// without a diagnostic; downstream lowering owns unhandled failure.
    pub(super) fn check_sermo_failure_channel(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        faber_served: bool,
        span: radix_lexer::Span,
    ) {
        let Some(error_ty) = self.current_error.map(|sink| match sink {
            ErrorSink::Function(ty) | ErrorSink::Local(ty) => ty,
            ErrorSink::Trap(var) => self.trap_sink_type(var),
        }) else {
            return;
        };
        if faber_served {
            self.check_text_failure_channel(source_ty, target_resolved, span);
            return;
        }
        let value_ty = self.types.primitive(Primitive::Valor);
        // A bare failable `↦` inside a `capta` accumulates its failure
        // payload into the trap hole, exactly as a failable call's error type
        // does (`reject_failable_call`).
        if matches!(self.current_error, Some(ErrorSink::Trap(_))) {
            self.unify_assign_issue(
                value_ty,
                error_ty,
                span,
                super::control::ISSUE_TRAP_MEMBER_TYPE_MISMATCH,
            );
            return;
        }
        let error_ty = self.resolve_inferred_type(error_ty);
        if self.is_infer(error_ty) {
            self.unify_assign_issue(
                value_ty,
                error_ty,
                span,
                ISSUE_CONVERSION_FAILURE_CHANNEL_TYPE_MISMATCH,
            );
            return;
        }
        if matches!(
            self.types.get(error_ty),
            Type::Primitive(Primitive::Valor | Primitive::Ignotum)
        ) {
            return;
        }
        if let Some(row) = self.resolver.conversion_row_for(value_ty, error_ty)
            && let Some(fn_id) = row.fn_def_id
        {
            if let Some(channel) = self.functions.get(&fn_id).and_then(|sig| sig.err)
                && !self.check_registered_row_channel(channel, span)
            {
                return;
            }
            self.pending_conversion = Some(fn_id);
            return;
        }
        self.invalid_conversion(ISSUE_CONVERSION_FAILURE_CHANNEL_VALUE_REQUIRED, span);
    }

    /// Check a registered function's declared failure payload against the sink.
    ///
    /// `channel` is the row function's declared `⇥ E` type in this checker's
    /// arena, not its normal result type. Inference sinks are assignment-unified
    /// with `E`; concrete sinks accept it through `ignotum` or assignability.
    /// There is no search for another adaptation row. Trap sinks use their
    /// current sink type through the same path as other sinks.
    ///
    /// Returns `true` when no concrete mismatch was reported, including when
    /// there is no active sink or inference unification was attempted. Callers
    /// must enforce handler presence separately and still inspect diagnostics;
    /// this boolean is not proof that unification produced none.
    ///
    /// # Errors
    ///
    /// A concrete mismatch appends `failable_call_conversion_absent` with the
    /// declared `source` and sink `destination` types, then returns `false`.
    /// Inference unification can append a channel-type diagnostic but retains
    /// `true`, so all errors must be read from the checker.
    pub(super) fn check_registered_row_channel(
        &mut self,
        channel: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        let Some(error_ty) = self.current_error.map(|sink| match sink {
            ErrorSink::Function(ty) | ErrorSink::Local(ty) => ty,
            ErrorSink::Trap(var) => self.trap_sink_type(var),
        }) else {
            return true;
        };
        let error_ty = self.resolve_inferred_type(error_ty);
        if self.is_infer(error_ty) {
            self.unify_assign_issue(
                channel,
                error_ty,
                span,
                ISSUE_CONVERSION_FAILURE_CHANNEL_TYPE_MISMATCH,
            );
            return true;
        }
        if matches!(
            self.types.get(error_ty),
            Type::Primitive(Primitive::Ignotum)
        ) {
            return true;
        }
        if self
            .types
            .is_assignable(self.resolve_inferred_type(channel), error_ty)
        {
            return true;
        }
        self.invalid_operand_types_with_args(
            super::call::ISSUE_FAILABLE_CALL_CONVERSION_ABSENT,
            span,
            &[
                ("source", self.format_union_constituent_type(channel)),
                ("destination", self.format_union_constituent_type(error_ty)),
            ],
        );
        false
    }

    /// Classify numeric range failures left for a bare admitted conversion.
    ///
    /// Bounded trapping targets can fail on narrowing, signedness changes,
    /// rounded floats, or decimal values unless a literal/range proof suffices.
    /// `inf` targets only fail for non-finite floats; `inf`-to-decimal has its
    /// own carrier bound. Returns `false` when either type has no `NumericFact`,
    /// so this predicate is not a total proof of numeric infallibility. Policy
    /// targets are handled before this query, and hint admission is separate.
    /// A tensor pair has no `NumericFact` itself; `tensor_conversion_can_fail`
    /// applies this predicate to its element pair.
    fn numeric_conversion_can_fail(
        &self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
    ) -> bool {
        let source_ty = self.peel_alias_chain(self.resolve_inferred_type(source_ty));
        let target_ty = self.peel_alias_chain(target_resolved);
        let (Some(from), Some(to)) = (
            numeric_fact(self.types.get(source_ty)),
            numeric_fact(self.types.get(target_ty)),
        ) else {
            return false;
        };
        // Into `inf`: an integer of any family converts exactly; a float
        // fails only at NaN and ±∞ (a finite constant is proven); a decimal
        // truncates into it.
        if to.family == NumericFactFamily::Unbounded {
            return match from.family {
                NumericFactFamily::Float { .. } => {
                    static_float_magnitude(source).is_none_or(|value| !value.is_finite())
                }
                _ => false,
            };
        }
        // Out of `inf` into `d64`: checked into the carrier range (integer
        // part at most 92,233,720,368), so failable unless a constant proves
        // it fits. Every other decimal target keeps the row below.
        if from.family == NumericFactFamily::Unbounded && to.family == NumericFactFamily::Decimal {
            // `d64` carries 2^63 units of 10^-8, so the integer part fits at
            // most floor(2^63 / 10^8) before the decimal point.
            const D64_INTEGER_PART_MAX: i128 = 92_233_720_368;
            return static_integer_magnitude(source)
                .is_none_or(|value| value.abs() > D64_INTEGER_PART_MAX);
        }
        // A trapping ranged target checks the range, not just the width: only
        // a literal inside it, or a ranged cell it contains, cannot fail.
        let ranged_target = match self.types.ranged_int_parts(target_ty) {
            Some((radix_types::IntPolicy::Trapping, width, lo, hi)) => Some((width, (lo, hi))),
            _ => None,
        };
        let Some(target_width) = ranged_target
            .map(|(width, _)| width)
            .or_else(|| self.trapping_integer_width(target_ty, &to))
        else {
            return false;
        };
        let target_range = ranged_target
            .map(|(_, range)| range)
            .or_else(|| integer_width_range(target_width));
        if ranged_target.is_some() && self.types.is_assignable(source_ty, target_ty) {
            return false;
        }
        match from.family {
            NumericFactFamily::Float { .. } => {
                let Some(value) = static_float_magnitude(source) else {
                    return true;
                };
                let mode = self.interner.and_then(|interner| {
                    params
                        .iter()
                        .find_map(|param| match interner.resolve(*param) {
                            "floor" | "Floor" => Some("floor"),
                            "ceil" | "Ceil" => Some("ceil"),
                            "half_even" | "HalfEven" => Some("half_even"),
                            "trunc" | "Trunc" => Some("trunc"),
                            _ => None,
                        })
                });
                !target_range.is_some_and(|range| float_rounding_fits(value, mode, range))
            }
            NumericFactFamily::Decimal => {
                // d64 integer parts fit i64.
                ranged_target.is_some()
                    || !matches!(to.family, NumericFactFamily::SignedInt { rank: t } if t >= 3)
            }
            // `inf` into a bounded trapping integer is the magnitude-checked
            // narrowing: failable unless a constant proves it fits.
            NumericFactFamily::Unbounded
            | NumericFactFamily::SignedInt { .. }
            | NumericFactFamily::UnsignedInt { .. }
            | NumericFactFamily::Modular { .. }
            | NumericFactFamily::ModularSigned { .. }
            | NumericFactFamily::SaturatingSigned { .. }
            | NumericFactFamily::SaturatingUnsigned { .. } => {
                if ranged_target.is_none() && from.family.integer_flows_into(to.family) {
                    return false;
                }
                let fits = static_integer_magnitude(source)
                    .zip(target_range)
                    .is_some_and(|(value, (lo, hi))| (lo..=hi).contains(&value));
                !fits
            }
        }
    }

    /// Whether a tensor-to-tensor `↦` can fail on its element conversion.
    ///
    /// A tensor source has no static magnitude, so the element pair alone
    /// decides: the pair delegates to `numeric_conversion_can_fail`, which
    /// applies the same width, signedness and range rules a scalar pair does.
    /// Any other pair, including a non-tensor one, is not failable here.
    fn tensor_conversion_can_fail(
        &self,
        source: &HirExpression,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
    ) -> bool {
        let source_ty = self.peel_alias_chain(self.resolve_inferred_type(source_ty));
        let target_ty = self.peel_alias_chain(target_resolved);
        match (self.types.get(source_ty), self.types.get(target_ty)) {
            (Type::Tensor(from_elem, _), Type::Tensor(to_elem, _)) => {
                self.numeric_conversion_can_fail(source, *from_elem, *to_elem, params)
            }
            _ => false,
        }
    }

    /// Carrier width of a trapping (non-policy, non-decimal) integer target.
    fn trapping_integer_width(
        &self,
        target_ty: TypeId,
        fact: &NumericFact,
    ) -> Option<NumericWidth> {
        match (self.types.get(target_ty), fact.family) {
            (Type::Primitive(Primitive::Numerus), NumericFactFamily::SignedInt { .. }) => {
                Some(NumericWidth::I64)
            }
            (
                Type::SizedNumeric(Primitive::Numerus, width),
                NumericFactFamily::SignedInt { .. } | NumericFactFamily::UnsignedInt { .. },
            ) => Some(*width),
            _ => None,
        }
    }

    /// Whether a bare (recovery-less) `↦` of this pair can fail at run time
    /// and therefore needs a failure channel: `ordo` and `valor` extractions,
    /// JSON genus rows, instans parses, text/ascii into numeric or regex,
    /// bytes into text or ascii, list into tensor or a length-ranged list,
    /// and bytes into a tensor. Infallible pairs never look for a channel.
    fn conversion_can_propagate_failure(&self, source_ty: TypeId, target_resolved: TypeId) -> bool {
        let source = self.resolve_inferred_type(source_ty);
        let target = self.resolve_inferred_type(target_resolved);
        if self.is_ordo_from_number(source, target) {
            return true;
        }
        if matches!(self.types.get(source), Type::Primitive(Primitive::Valor))
            && !matches!(self.types.get(target), Type::Primitive(Primitive::Valor))
        {
            return true;
        }
        if matches!(self.types.get(target), Type::Primitive(Primitive::Json)) {
            return matches!(
                self.types.get(source),
                Type::Primitive(Primitive::Textus | Primitive::Valor) | Type::Struct(_)
            );
        }
        if matches!(self.types.get(source), Type::Primitive(Primitive::Json))
            && matches!(self.types.get(target), Type::Struct(_))
        {
            return true;
        }
        if self.is_instans_type(target) {
            return matches!(
                self.types.get(source),
                Type::Primitive(Primitive::Textus | Primitive::Valor)
            );
        }
        match (
            self.primitive_conversion_family(source),
            self.primitive_conversion_family(target),
        ) {
            (
                PrimitiveConversionFamily::Text | PrimitiveConversionFamily::Ascii,
                PrimitiveConversionFamily::Number
                | PrimitiveConversionFamily::Float
                | PrimitiveConversionFamily::Regex,
            )
            | (
                PrimitiveConversionFamily::Text | PrimitiveConversionFamily::Bytes,
                PrimitiveConversionFamily::Ascii,
            )
            | (PrimitiveConversionFamily::Bytes, PrimitiveConversionFamily::Text) => true,
            _ => matches!(
                (self.types.get(source), self.types.get(target)),
                (
                    Type::Array(_),
                    Type::Tensor(_, _) | Type::BoundedArray { .. }
                ) | (
                    // Into a length range any list can fail: the source
                    // length may fall outside `[min, max]`.
                    Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. },
                    Type::RangedArray { .. }
                ) | (
                    Type::Primitive(Primitive::Octeti) | Type::BoundedOcteti { .. },
                    Type::Tensor(_, _)
                )
            ),
        }
    }

    /// Whether the pair is a numeric→`bivalens` truthiness conversion that
    /// cannot fail — the one shape where a `⊥` default is meaningless and
    /// gets its own refusal.
    fn is_infallible_numeric_truthiness_conversion(
        &self,
        source_ty: TypeId,
        target_resolved: TypeId,
    ) -> bool {
        let source = self.resolve_inferred_type(source_ty);
        let target = self.resolve_inferred_type(target_resolved);
        matches!(
            (
                self.primitive_conversion_family(source),
                self.primitive_conversion_family(target)
            ),
            (
                PrimitiveConversionFamily::Number | PrimitiveConversionFamily::Float,
                PrimitiveConversionFamily::Bivalens
            )
        )
    }

    /// Whether the type is an instant (`instans`, bare or sized) — the parse
    /// target for text and `valor` time strings.
    fn is_instans_type(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.resolve_inferred_type(ty)),
            Type::Primitive(Primitive::Instans) | Type::SizedInstans(_)
        )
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
            _ => None,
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
                        self.error_issue(
                            SemanticErrorKind::VariableUndefined,
                            ISSUE_UNKNOWN_RECORD_FIELD,
                            error_span,
                        );
                        continue;
                    };
                    supplied.insert(*name);
                    let Some(value) = &mut field.value else {
                        self.invalid_operand_types(ISSUE_OBJECT_FIELD_REQUIRES_VALUE, span);
                        continue;
                    };
                    let site = StoreSite::new(HirStoreKind::Field).named(*name);
                    let value_ty = self.check_store_expr(value, field_ty, site);
                    self.unify_carrier_assign(
                        value_ty,
                        field_ty,
                        value.span,
                        ISSUE_FIELD_INITIALIZER_TYPE_MISMATCH,
                    );
                }
                HirObjectKey::Computed(expr) => {
                    self.check_expr(expr);
                    self.error_issue(
                        SemanticErrorKind::VariableUndefined,
                        ISSUE_UNKNOWN_RECORD_FIELD,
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
                self.undefined_member(ISSUE_RATIO_FIELD_MISSING, span);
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
        // Check under the target as expected type so literal operands erase
        // their exact bounds exactly like a declared-type initializer
        // (`sit lista<numerus> x ← [0]`).
        let site = StoreSite::new(HirStoreKind::ConversionDefault);
        let recovery_ty = self.check_store_expr(recovery, target_resolved, site);
        self.unify_assign_issue(
            recovery_ty,
            target_resolved,
            recovery.span,
            ISSUE_CONVERSION_RECOVERY_TYPE_MISMATCH,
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
                ISSUE_REGEX_CONVERSION_OPERAND_TYPE_MISMATCH,
            );
        } else if !self.is_text(source_resolved) {
            self.invalid_conversion(ISSUE_REGEX_OPERAND_UNSUPPORTED, span);
            return Some(self.error_type);
        }

        // Recovery is prohibited for this row independently of how regex
        // values are constructed: literal-pattern typing lives elsewhere.
        // Do not infer that the target has no values from this guard. A bare
        // conversion can still fail to compile its pattern at runtime and
        // therefore follows the text-channel predicate below.
        if recovery_present {
            self.invalid_conversion(ISSUE_REGEX_RECOVERY_UNSUPPORTED, span);
        }
        None
    }

    /// Check static ascription (`∷` / `verte`) and target-shaped construction.
    ///
    /// `target` and any `expected` type must use this checker's arena. `entries`
    /// is `Some`, even if empty, for extracted object-constructor fields whose
    /// source is a placeholder; handled entries bypass source checking. `None`
    /// checks `source` as an expression. Context is supplied selectively for
    /// constructors, policy cells, empty/optional/map-slot lists, and JSON data.
    ///
    /// `expected: None` means no enclosing expected type. When present it can
    /// supply generic constructor witnesses, but it does not replace a concrete
    /// authored target arbitrarily. Bare generic construction can intern an
    /// applied target, and unresolved target holes unify with source evidence.
    /// `valor` sources are refused rather than statically asserting their shape.
    ///
    /// Returns the effective target in most paths, or a refined map/ledger or
    /// unified inference result where applicable. The expression walker records
    /// this result and canonicalizes a target containing raw inference IDs;
    /// this by-value `target` parameter cannot itself update that HIR field.
    /// Checking can rewrite children, add types, and bind inference variables.
    ///
    /// # Errors
    ///
    /// Invalid entries, cross-container ascriptions, and unprovable numeric or
    /// nominal facts append structured diagnostics. Many such paths retain the
    /// effective target to avoid cascades, while dynamic `valor` returns the
    /// error type. Inspect diagnostics rather than treating the result as proof.
    ///
    /// # Panics
    ///
    /// Invalid type/index IDs can panic at arena lookup. The source, entries,
    /// expected type, and declaration metadata must belong to one analysis.
    pub fn check_verte(
        &mut self,
        source: &mut HirExpression,
        target: TypeId,
        entries: Option<&mut Vec<HirObjectField>>,
        expected: Option<TypeId>,
        span: radix_lexer::Span,
    ) -> TypeId {
        let target_resolved = self.resolve_inferred_type(target);
        // Only nominal struct/enum targets drive constructor substitution.
        // Interface-boxing ascriptions (`Civis { … } ∷ Nominatum`) stay
        // trusting: the concrete construction is checked against its own
        // fields and the interface target is adopted by the cast.
        let target_is_nominal = self.is_nominal_construction_target(target_resolved);
        let constructor_source = target_is_nominal
            && (entries.is_some()
                || self.source_is_variant_constructor(source)
                || matches!(
                    &source.kind,
                    HirExpressionKind::Verte {
                        entries: Some(_),
                        ..
                    }
                ));
        let effective_target =
            self.effective_constructor_target(target_resolved, expected, constructor_source);
        // WHY: a quoted-key JSON literal is `json` data, not a genus value, so
        // `{ "k": v } ∷ Genus` names the entries-need-a-map error exactly as
        // `_ { "k": v }` does. The empty literal is the genus construction and
        // reaches here as `entries`, never as a JSON source.
        let json_entries_for_genus = entries.is_none()
            && matches!(
                &source.kind,
                HirExpressionKind::Literal(HirLiteral::JsonValor(radix_syntax::JsonValue::Object(
                    _
                )))
            )
            && self.is_genus_ascription_target(target_resolved);

        if let Some(result) = self.check_verte_object_entries(effective_target, entries, span) {
            return result;
        }
        if json_entries_for_genus {
            self.invalid_conversion(ISSUE_INFERRED_CONSTRUCTOR_ENTRIES_NEED_MAP, span);
            // The named error stands alone: the node takes the target's type.
            return effective_target;
        }

        // WHY: an empty list has no element evidence to check in the array
        // target loop below. Its authored list ascription supplies that fact;
        // an erased target such as `valor` does not.
        let empty_list_source =
            matches!(&source.kind, HirExpressionKind::Array(elements) if elements.is_empty());
        let list_target = matches!(
            self.types.get(effective_target),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        );
        // WHY: a list literal ascribed to a list whose slot is optional
        // (`[null, 1] ∷ list<int ∪ none>`) must be typed against that slot
        // exactly as a declaration cell types it; without the expected type
        // the bare literal joins `none` with `int` and fails SEM010.
        let optional_slot_list_source = list_target
            && matches!(&source.kind, HirExpressionKind::Array(_))
            && self.list_slot_carries_optional(effective_target);
        // WHY: a JSON-object literal ascribed to a map, or listed inside an
        // ascribed list whose slot is a map, is typed against that map exactly
        // as a declaration cell types it, so `json_nested_value_requires_value`
        // and per-entry value checks apply to both spellings.
        let json_literal_source = matches!(
            &source.kind,
            HirExpressionKind::Literal(HirLiteral::JsonValor(_))
        ) && matches!(
            self.types.get(effective_target),
            Type::Map(..) | Type::Ledger(..)
        );
        let map_slot_list_source = list_target
            && matches!(&source.kind, HirExpressionKind::Array(_))
            && self.list_slot_carries_map(effective_target);
        // A `Verte` over a JSON object names its data type without requiring
        // an enclosing typed cell. Supply `json` rather than `None` so the
        // literal checker does not diagnose missing context; map and nominal
        // construction above still receive their more specific expectations.
        let json_object_source = matches!(
            &source.kind,
            HirExpressionKind::Literal(HirLiteral::JsonValor(radix_syntax::JsonValue::Object(_)))
        );
        let source_expected = (constructor_source
            || (empty_list_source && list_target)
            || optional_slot_list_source
            || json_literal_source
            || map_slot_list_source)
            .then_some(effective_target)
            .or_else(|| json_object_source.then(|| self.json_type()));
        let source_ty = if matches!(
            self.types.get(effective_target),
            Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::PolicyFloat(_, _)
                | Type::RangedInt { .. }
        ) {
            // WHY: modular ascription shapes integer literals so the ordinary
            // literal checker enforces the u32 range. Non-literal number
            // values remain a different family and require explicit `↦`.
            self.check_expr_with_expected(source, Some(effective_target))
        } else {
            self.check_expr_with_expected(source, source_expected)
        };
        let source_resolved = self.resolve_inferred_type(source_ty);

        if matches!(
            self.types.get(source_resolved),
            Type::Primitive(Primitive::Valor)
        ) {
            self.invalid_conversion(ISSUE_VALUE_VERTE_UNSUPPORTED, span);
            return self.error_type;
        }

        // WHY: an infer target carries no conversion shape, so the source use
        // site is the only evidence available to constrain it.
        if self.is_infer(effective_target) {
            return self.unify_join(source_ty, target, source.span, ISSUE_INVALID_CAST);
        }

        match self.types.get(effective_target).clone() {
            Type::Array(elem_ty) => {
                self.check_verte_array_target(source, elem_ty);
            }
            Type::Vector(elem_ty, width) => {
                self.check_verte_vector_target(source, elem_ty, width, span);
            }
            Type::Matrix(elem_ty, _) => {
                // Matrix `verte` constructors carry nested rows. Give every synthesized zero
                // the declared cell context, as vector constructors already do.
                let row_ty = self.types.array(elem_ty);
                let matrix_ty = self.types.array(row_ty);
                self.check_expr_with_expected(source, Some(matrix_ty));
            }
            Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::SizedNumeric(..)
            | Type::Primitive(Primitive::Numerus | Primitive::Fractus) => {
                self.check_verte_numeric_fact(source, source_resolved, effective_target, span);
            }
            Type::Map(..) => {
                self.check_array_source_cross_kind_ascription(
                    source_resolved,
                    ISSUE_ARRAY_ASCRIPTION_TO_MAP,
                    span,
                );
            }
            Type::Tensor(..) => {
                self.check_array_source_cross_kind_ascription(
                    source_resolved,
                    ISSUE_ARRAY_ASCRIPTION_TO_TENSOR,
                    span,
                );
            }
            // Non-collection targets already typechecked the source above
            // (with the effective target as constructor context when the
            // source is a constructor); re-checking here would duplicate
            // diagnostics for ill-typed sources.
            _ => {}
        }
        // Nominal targets carry the proof law: two genus types with no
        // declared relation are not an ascription, they are a conversion.
        // Constructor sources are construction, already checked against the
        // target above.
        if !constructor_source {
            self.check_verte_nominal_fact(source_resolved, effective_target, span);
        }
        effective_target
    }

    /// Reject an array source ascribed to a cross-container-kind target —
    /// a map or a tensor, whatever the target's key or shape is.
    ///
    /// An array is neither a map nor a tensor: `∷` asserts a type the
    /// expression already has, and crossing container kinds is a conversion,
    /// never an ascription. Index-keying does
    /// not make an array a map, and shape agreement does not make it a
    /// tensor: matching rank and lengths is a coincidence, while structural
    /// compatibility is an assumption the source does not establish — like
    /// casting a signed integer to unsigned, the result is probably not what
    /// you expected. The sanctioned path is the conversion operator `↦`.
    /// Only a source whose family is definite fires the rule: an identifier
    /// or unresolved-type expression is what ascription is for
    /// (`raw ∷ lista<textus>` stays legal).
    fn check_array_source_cross_kind_ascription(
        &mut self,
        source: TypeId,
        issue: &'static str,
        span: radix_lexer::Span,
    ) {
        if matches!(
            self.types.get(source),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        ) {
            self.invalid_conversion(issue, span);
        }
    }

    /// Check numeric `∷` evidence when both types have `NumericFact` entries.
    ///
    /// Literal containment, float-width representability, and permitted
    /// same-family widening are facts; narrowing or crossing real/integer
    /// families requires runtime `↦`. Ranged targets additionally need literal
    /// containment or assignability. Error, inference, and unclassified types
    /// return without a diagnostic here, so this helper does not prove every
    /// numeric-looking ascription. It appends errors without changing the
    /// caller's chosen result type.
    fn check_verte_numeric_fact(
        &mut self,
        source: &HirExpression,
        source_resolved: TypeId,
        target: TypeId,
        span: radix_lexer::Span,
    ) {
        let source_ty = self.resolve_inferred_type(source_resolved);
        let target_ty = self.resolve_inferred_type(target);
        if matches!(self.types.get(source_ty), Type::Error | Type::Infer(_)) {
            return;
        }
        let (Some(source_fact), Some(target_fact)) = (
            numeric_fact(self.types.get(source_ty)),
            numeric_fact(self.types.get(target_ty)),
        ) else {
            return;
        };

        // A ranged target is stated by ascription only when the range is a
        // proven fact: a literal inside it, or a ranged cell it contains.
        // Every other value lands in it through a store or an authored `↦`.
        if let Some((_, _, lo, hi)) = self.types.ranged_int_parts(target_ty) {
            let holds = match static_integer_magnitude(source) {
                Some(value) => (lo..=hi).contains(&value),
                None => self.types.is_assignable(source_ty, target_ty),
            };
            if !holds {
                self.invalid_conversion(ISSUE_NUMERIC_ASCRIPTION_REQUIRES_CONVERSION, span);
            }
            return;
        }

        // A folded integer literal is a fact when the target width holds the
        // value; int↔float and int→decimal stay conversions (decimal law:
        // integer literals keep their own family).
        if let Some(value) = static_integer_magnitude(source) {
            // `inf` holds every integer constant.
            let holds = target_fact.family == NumericFactFamily::Unbounded
                || target_fact
                    .width
                    .and_then(integer_width_range)
                    .is_some_and(|(min, max)| value >= min && value <= max);
            if !holds {
                self.invalid_conversion(ISSUE_NUMERIC_ASCRIPTION_REQUIRES_CONVERSION, span);
            }
            return;
        }
        if let Some(value) = static_float_magnitude(source) {
            let holds = match target_fact.family {
                NumericFactFamily::Float { .. } => target_fact
                    .width
                    .is_some_and(|width| float_width_holds(width, value)),
                _ => false,
            };
            if !holds {
                self.invalid_conversion(ISSUE_NUMERIC_ASCRIPTION_REQUIRES_CONVERSION, span);
            }
            return;
        }

        // A float cell is its own family. A non-literal value never enters
        // or leaves one by ascription; it needs an authored `↦`.
        let is_cell = |ty: TypeId| matches!(self.types.get(ty), Type::PolicyFloat(_, _));
        if (is_cell(source_ty) || is_cell(target_ty)) && !self.types.equals(source_ty, target_ty) {
            self.invalid_conversion(ISSUE_NUMERIC_ASCRIPTION_REQUIRES_CONVERSION, span);
            return;
        }

        // Non-literal sources: lossless widening inside one family only.
        if !source_fact.family.admits(target_fact.family) {
            self.invalid_conversion(ISSUE_NUMERIC_ASCRIPTION_REQUIRES_CONVERSION, span);
        }
    }

    /// Enforce the proof law for `∷` between nominal types: the ascription
    /// must state a fact the compiler can prove. The proved facts are the same
    /// nominal type — a `type` alias resolves to its target before this runs —
    /// a variant ascribed to its own parent enum (the pattern/test that
    /// narrowed it already proved the membership), and a genus ascribed to an
    /// interface its declaration names in `implet`. There is no class
    /// inheritance, so every other nominal pair (class→class, enum→enum,
    /// interface→class) is unprovable and takes the explicit `↦` conversion.
    ///
    /// Constructor sources are construction, not ascription: their fields are
    /// checked against the target directly, so they are not this law's
    /// business.
    fn check_verte_nominal_fact(
        &mut self,
        source: TypeId,
        target: TypeId,
        span: radix_lexer::Span,
    ) {
        let source_ty = self.resolve_inferred_type(source);
        let target_ty = self.resolve_inferred_type(target);
        if self.types.equals(source_ty, target_ty) {
            return;
        }
        if self.nominal_def(source_ty).is_none() || self.nominal_def(target_ty).is_none() {
            return;
        }
        if self.variant_belongs_to_enum(source_ty, target_ty) {
            return;
        }
        if self.nominal_declares_interface(source_ty, target_ty) {
            return;
        }
        // A generic constructor-like call can reach this law with its witness
        // still unsolved (`mk(1)` is `Box<?>` until something names `?`). The
        // ascription is the statement that names it, so unifying the applied
        // arguments proves the pair and refines the result. A trial failure is
        // rolled back and the ordinary rejection below still fires.
        if self.verte_inferred_source_refines(source_ty, target_ty, span) {
            return;
        }
        let found = self.format_union_constituent_type(source_ty);
        let expected = self.format_union_constituent_type(target_ty);
        self.error_issue_with_args(
            SemanticErrorKind::TypeMismatch,
            ISSUE_NOMINAL_ASCRIPTION_NOT_PROVABLE,
            span,
            &[("found", found), ("expected", expected)],
        );
    }

    /// Whether an ascription source still carrying an inference hole is
    /// refined into `target` by unifying the applied arguments.
    ///
    /// The source of a generic constructor-like call (`mk(1)` typed `Box<?>`)
    /// reaches the nominal law carrying the call-site infer id inside the
    /// applied arguments, even when the witness is already solved; `Box<?>` and
    /// `Box<numerus>` are then table-distinct although the ascription is the
    /// plain refinement that names the witness. The trial runs through the
    /// ordinary assignment unification so the difference is bridged and genuine
    /// mismatches (different genus bases, unrelated witnesses) still fail: on
    /// failure both the diagnostics and the substitutions are rolled back and
    /// the caller rejects as before.
    fn verte_inferred_source_refines(
        &mut self,
        source: TypeId,
        target: TypeId,
        span: radix_lexer::Span,
    ) -> bool {
        if !self.verte_type_has_inference_hole(source) {
            return false;
        }
        let errors_before = self.errors.len();
        let substitutions_before = self.substitutions.borrow().clone();
        self.unify_assign_issue(source, target, span, ISSUE_NOMINAL_ASCRIPTION_NOT_PROVABLE);
        if self.errors.len() == errors_before {
            return true;
        }
        self.errors.truncate(errors_before);
        *self.substitutions.borrow_mut() = substitutions_before;
        self.occurs_cache.clear();
        false
    }

    /// Detect raw type-inference IDs in supported type positions.
    ///
    /// Deliberately does not chase substitutions: a solved call-site ID can
    /// still distinguish `Box<?>` from its canonical `Box<numerus>` entry.
    /// Nominal refinement uses this to decide whether to try unification;
    /// `expr.rs` also uses it to canonicalize the stored `Verte` target after
    /// checking. `true` therefore does not mean a witness is still unsolved.
    ///
    /// Walks supported container, union, tuple, alias, and applied type slots
    /// with a cycle guard. Size arguments/index holes and declared nominal
    /// field tables are not traversed; `false` is not a full finalization test.
    pub(super) fn verte_type_has_inference_hole(&self, ty: TypeId) -> bool {
        let mut seen = FxHashSet::default();
        self.verte_type_has_inference_hole_inner(ty, &mut seen)
    }

    /// Recursive half of `verte_type_has_inference_hole`, walking container
    /// and applied-argument positions; `seen` guards recursive types.
    fn verte_type_has_inference_hole_inner(
        &self,
        ty: TypeId,
        seen: &mut FxHashSet<TypeId>,
    ) -> bool {
        if !seen.insert(ty) {
            return false;
        }
        match self.types.get(ty) {
            Type::Infer(_) => true,
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Set(inner)
            | Type::Tensor(inner, _)
            | Type::Sparsa(inner, _)
            | Type::Matrix(inner, _)
            | Type::Vector(inner, _)
            | Type::Atomic(inner)
            | Type::Intervallum(inner, _)
            | Type::Option(inner) => self.verte_type_has_inference_hole_inner(*inner, seen),
            Type::Map(key, value) | Type::Ledger(key, value) => {
                self.verte_type_has_inference_hole_inner(*key, seen)
                    || self.verte_type_has_inference_hole_inner(*value, seen)
            }
            Type::Ref(_, inner) | Type::Alias(_, inner) => {
                self.verte_type_has_inference_hole_inner(*inner, seen)
            }
            Type::Union(types) => types
                .iter()
                .any(|member| self.verte_type_has_inference_hole_inner(*member, seen)),
            Type::Tuple(types) => types
                .iter()
                .any(|member| self.verte_type_has_inference_hole_inner(*member, seen)),
            Type::Applied(base, args) => {
                self.verte_type_has_inference_hole_inner(*base, seen)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => {
                            self.verte_type_has_inference_hole_inner(*id, seen)
                        }
                        radix_types::AppliedArg::Size(_) => false,
                    })
            }
            _ => false,
        }
    }

    /// Whether `source` is one of `target`'s closed-set variants. A binding
    /// narrowed by `discerne`/`est` carries the variant's own nominal
    /// (`Type::Struct(variant_def)`) while the parent is the `discretio`
    /// (`Type::Enum(enum_def)`); the shared `variant_parent` table records
    /// the membership, so it is the proof and no second table is needed.
    fn variant_belongs_to_enum(&self, source: TypeId, target: TypeId) -> bool {
        let Some(variant_def) = self.nominal_def(source) else {
            return false;
        };
        let Some(enum_def) = self.enum_def_from_type(target) else {
            return false;
        };
        self.variant_parent.get(&variant_def).copied() == Some(enum_def)
    }

    /// The struct/enum/interface declaration a resolved nominal type names,
    /// after peeling aliases, access markers and applied arguments.
    fn nominal_def(&self, ty: TypeId) -> Option<DefId> {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Struct(def) | Type::Enum(def) | Type::Interface(def) => Some(*def),
            Type::Ref(_, inner) => self.nominal_def(*inner),
            Type::Applied(base, _) => self.nominal_def(*base),
            _ => None,
        }
    }

    /// Whether the source genus declares the target interface in its `implet`
    /// clause. This is the one nominal ascription that states a fact beyond
    /// type identity: the declaration already commits the genus to the
    /// contract, so casting a value of the genus to the contract adds
    /// no unproven claim.
    fn nominal_declares_interface(&self, source: TypeId, target: TypeId) -> bool {
        let target_resolved = self.resolve_inferred_type(target);
        // `None` in a slot is a size argument on the contract application:
        // the contract identity is the proof, and the size slot is not this
        // law's evidence.
        let (target_def, target_args): (DefId, Vec<Option<TypeId>>) =
            match self.types.get(target_resolved) {
                Type::Interface(def) => (*def, Vec::new()),
                Type::Applied(base, args) => {
                    let Type::Interface(def) = self.types.get(self.resolve_inferred_type(*base))
                    else {
                        return false;
                    };
                    let args = args
                        .iter()
                        .map(|arg| match arg {
                            radix_types::AppliedArg::Type(ty) => Some(*ty),
                            radix_types::AppliedArg::Size(_) => None,
                        })
                        .collect();
                    (*def, args)
                }
                _ => return false,
            };
        let Some(source_def) = self.struct_def_from_type(source) else {
            return false;
        };
        let Some(declared) = self.implemented_contracts.get(&source_def) else {
            return false;
        };
        declared.iter().any(|contract| {
            contract.contract == target_def
                && contract.args.len() == target_args.len()
                && contract
                    .args
                    .iter()
                    .zip(&target_args)
                    .all(|(declared_arg, target_arg)| {
                        target_arg.is_none_or(|target_arg| {
                            self.declared_contract_arg_matches(
                                source,
                                source_def,
                                *declared_arg,
                                target_arg,
                            )
                        })
                    })
        })
    }

    /// Whether one declared `implet` argument matches the target's. A declared
    /// argument that is a source type parameter reads the source's applied
    /// witness at that position; when the source is unapplied the declaration
    /// itself is the proof, so the argument is accepted rather than rejected.
    fn declared_contract_arg_matches(
        &self,
        source: TypeId,
        source_def: DefId,
        declared: TypeId,
        target: TypeId,
    ) -> bool {
        let declared = self.resolve_inferred_type(declared);
        let target = self.resolve_inferred_type(target);
        let Type::Param(sym) = self.types.get(declared) else {
            return self.types.equals(declared, target);
        };
        let Some(position) = self
            .type_params_by_def
            .get(&source_def)
            .and_then(|params| params.iter().position(|param| *param == *sym))
        else {
            return true;
        };
        let Type::Applied(_, args) = self.types.get(self.resolve_inferred_type(source)) else {
            return true;
        };
        let Some(radix_types::AppliedArg::Type(witness)) = args.get(position) else {
            return true;
        };
        self.types
            .equals(self.resolve_inferred_type(*witness), target)
    }

    /// Whether a `∷` source is a variant-constructor call (finge-lowered
    /// `Call` whose callee path resolves to a variant).
    fn source_is_variant_constructor(&self, source: &HirExpression) -> bool {
        let HirExpressionKind::Call(callee, _, _, _) = &source.kind else {
            return false;
        };
        let HirExpressionKind::Path(def_id) = &callee.kind else {
            return false;
        };
        self.variant_parent.contains_key(def_id)
    }

    /// Whether a resolved type is a genus (bare or applied struct), the only
    /// ascription target that a keyed literal constructs.
    fn is_genus_ascription_target(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved) {
            Type::Struct(_) => true,
            Type::Applied(base, _) => matches!(
                self.types.get(self.resolve_inferred_type(*base)),
                Type::Struct(_)
            ),
            _ => false,
        }
    }

    /// Whether a resolved type is a struct/enum construction target (bare or
    /// applied nominal). Interface/collection/other targets are not.
    fn is_nominal_construction_target(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved) {
            Type::Struct(_) | Type::Enum(_) => true,
            Type::Applied(base, _) => matches!(
                self.types.get(self.resolve_inferred_type(*base)),
                Type::Struct(_) | Type::Enum(_)
            ),
            _ => false,
        }
    }

    /// Compute the effective nominal target for a constructor `∷` form.
    ///
    /// An already-applied target is used as-is. A bare `Enum`/`Struct` target
    /// whose def declares type params adopts the enclosing expected type's
    /// witnesses (or fresh inference variables) so payload/field checking can
    /// substitute them. Non-constructor conversions keep the trusting
    /// bare-target behavior.
    fn effective_constructor_target(
        &mut self,
        target_resolved: TypeId,
        expected: Option<TypeId>,
        constructor_source: bool,
    ) -> TypeId {
        if !constructor_source || matches!(self.types.get(target_resolved), Type::Applied(..)) {
            return target_resolved;
        }
        let (def_id, base) = match self.types.get(target_resolved).clone() {
            Type::Enum(def_id) => (def_id, Type::Enum(def_id)),
            Type::Struct(def_id) => (def_id, Type::Struct(def_id)),
            _ => return target_resolved,
        };
        if !self.nominal_is_generic(def_id) {
            return target_resolved;
        }
        // Contextual instantiation: a bare generic head under an
        // enclosing applied expected type of the same nominal adopts that
        // type's arguments — magnitudo witnesses included — instead of fresh
        // inference variables, so `Gen { … }` under `→ Gen<3>` checks its
        // fields against `N ↦ 3`.
        if let Some(expected) = expected {
            let resolved_expected = self.resolve_inferred_type(expected);
            if let Type::Applied(expected_base, _) = self.types.get(resolved_expected)
                && let Type::Struct(expected_def) =
                    self.types.get(self.resolve_inferred_type(*expected_base))
                && *expected_def == def_id
            {
                return resolved_expected;
            }
        }
        let witnesses =
            self.constructor_witnesses(def_id, &[], expected, radix_lexer::Span::default());
        let base_ty = self.types.intern(base);
        let witnesses = witnesses
            .into_iter()
            .map(radix_types::AppliedArg::Type)
            .collect();
        self.types.intern(Type::Applied(base_ty, witnesses))
    }

    /// True when `ty` is a list whose element slot is optional, directly or
    /// through nested lists (`list<int ∪ none>`, `list<list<int ∪ none>>`).
    fn list_slot_carries_optional(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => self.slot_carries_optional(*elem),
            _ => false,
        }
    }

    /// True when `ty` is a list whose element slot is a map, directly or
    /// through nested lists (`list<map<string, int>>`).
    fn list_slot_carries_map(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => self.slot_carries_map(*elem),
            _ => false,
        }
    }

    /// Whether the slot is a map, directly or through nested lists.
    fn slot_carries_map(&self, slot: TypeId) -> bool {
        let slot = self.resolve_inferred_type(slot);
        matches!(self.types.get(slot), Type::Map(..) | Type::Ledger(..))
            || self.list_slot_carries_map(slot)
    }

    /// Whether the slot is optional, directly or through nested lists.
    fn slot_carries_optional(&self, slot: TypeId) -> bool {
        let slot = self.resolve_inferred_type(slot);
        matches!(self.types.get(slot), Type::Option(_)) || self.list_slot_carries_optional(slot)
    }

    /// Element checks for `source ∷ lista<T>`: every element expression is
    /// checked (against the slot when the slot is optional or a map, exactly
    /// as a declaration cell would) and unified with `T`; a spread must be a
    /// list of `T`; shape holes are refused by name. A non-literal source
    /// is just checked as an expression.
    fn check_verte_array_target(&mut self, source: &mut HirExpression, elem_ty: TypeId) {
        let HirExpressionKind::Array(elements) = &mut source.kind else {
            self.check_expr(source);
            return;
        };

        let optional_slot = self.slot_carries_optional(elem_ty) || self.slot_carries_map(elem_ty);
        for element in elements {
            match element {
                HirArrayElement::Expr(expr) => {
                    // WHY: an optional (or nested optional) or map slot types
                    // its element literals against the slot, as a declaration
                    // does.
                    let element_ty = if optional_slot {
                        self.check_expr_with_expected(expr, Some(elem_ty))
                    } else {
                        self.check_expr(expr)
                    };
                    self.unify_join(
                        element_ty,
                        elem_ty,
                        expr.span,
                        ISSUE_ARRAY_ELEMENT_TYPE_MISMATCH,
                    );
                }
                HirArrayElement::Spread(expr) => {
                    let spread_ty = self.check_expr(expr);
                    match self.types.get(self.resolve_inferred_type(spread_ty)) {
                        Type::Array(inner)
                        | Type::BoundedArray { element: inner, .. }
                        | Type::RangedArray { element: inner, .. } => {
                            self.unify_join(
                                *inner,
                                elem_ty,
                                expr.span,
                                ISSUE_ARRAY_SPREAD_ELEMENT_TYPE_MISMATCH,
                            );
                        }
                        _ => {
                            self.invalid_operand_types(ISSUE_ARRAY_SPREAD_REQUIRES_LIST, expr.span);
                        }
                    }
                }
                HirArrayElement::Infer(_) => {
                    self.invalid_operand_types(
                        super::aggregate::ISSUE_SHAPE_HOLE_REQUIRES_SHAPE_ARGUMENT,
                        source.span,
                    );
                }
            }
        }
    }

    /// Element checks for `source ∷ vector<T, size N>`: a literal width must
    /// equal the element count, every element is checked against `T`, and
    /// spreads and shape holes are refused by name. A non-literal source is
    /// just checked as an expression.
    fn check_verte_vector_target(
        &mut self,
        source: &mut HirExpression,
        elem_ty: TypeId,
        width: crate::IndexId,
        span: radix_lexer::Span,
    ) {
        let HirExpressionKind::Array(elements) = &mut source.kind else {
            self.check_expr(source);
            return;
        };

        if let Some(width) = crate::literal_vector_width(width, self.types)
            && elements.len() != usize::from(width)
        {
            self.wrong_arity("vector_constructor_width_arity", span);
        }

        for element in elements {
            match element {
                HirArrayElement::Expr(expr) => {
                    let element_ty = self.check_expr_with_expected(expr, Some(elem_ty));
                    self.unify_join(
                        element_ty,
                        elem_ty,
                        expr.span,
                        ISSUE_VECTOR_ELEMENT_TYPE_MISMATCH,
                    );
                }
                HirArrayElement::Spread(expr) => {
                    self.check_expr(expr);
                    self.invalid_operand_types(ISSUE_VECTOR_CONSTRUCTOR_FORBIDS_SPREAD, expr.span);
                }
                HirArrayElement::Infer(_) => {
                    self.invalid_operand_types(
                        super::aggregate::ISSUE_SHAPE_HOLE_REQUIRES_SHAPE_ARGUMENT,
                        source.span,
                    );
                }
            }
        }
    }

    /// Check map/ledger entries and optionally refine an inferred value slot.
    ///
    /// Bare/string keys supply text, computed keys and values use element-store
    /// context, and spreads must be maps or ledgers with compatible slots.
    /// `None` means the declared value slot is already concrete, not that
    /// checking failed. For an unresolved slot, returns a same-family carrier
    /// whose value is the sole observed type, an interned union of observations,
    /// or the original hole when entries provide none. Errors can accompany
    /// either result, and key-slot refinement is left to ordinary unification.
    fn check_verte_map_target(
        &mut self,
        entries: &mut [HirObjectField],
        key_ty: TypeId,
        value_ty: TypeId,
        span: radix_lexer::Span,
        target_resolved: TypeId,
    ) -> Option<TypeId> {
        let mut inferred_values = Vec::new();
        for field in entries {
            match &mut field.key {
                HirObjectKey::Ident(_) | HirObjectKey::String(_) => {
                    let text = self.text_type();
                    self.unify_join(text, key_ty, span, ISSUE_MAP_KEY_TYPE_MISMATCH);
                }
                HirObjectKey::Computed(key) => {
                    // A key lands in the declared key type as a store.
                    let actual_key_ty = self.check_store_by_type(
                        key,
                        key_ty,
                        StoreSite::new(HirStoreKind::Element),
                    );
                    self.unify_join(actual_key_ty, key_ty, key.span, ISSUE_MAP_KEY_TYPE_MISMATCH);
                }
                HirObjectKey::Spread(expr) => {
                    let spread_ty = self.check_expr(expr);
                    match self
                        .types
                        .get(self.resolve_inferred_type(spread_ty))
                        .clone()
                    {
                        Type::Map(spread_key_ty, spread_value_ty)
                        | Type::Ledger(spread_key_ty, spread_value_ty) => {
                            self.unify_join(
                                spread_key_ty,
                                key_ty,
                                expr.span,
                                ISSUE_MAP_SPREAD_KEY_TYPE_MISMATCH,
                            );
                            inferred_values.push(self.resolve_inferred_type(spread_value_ty));
                            if !self.is_infer(self.resolve_inferred_type(value_ty)) {
                                self.unify_join(
                                    spread_value_ty,
                                    value_ty,
                                    expr.span,
                                    ISSUE_MAP_SPREAD_VALUE_TYPE_MISMATCH,
                                );
                            }
                        }
                        _ => {
                            self.invalid_operand_types(
                                ISSUE_OBJECT_SPREAD_REQUIRES_TABULA,
                                expr.span,
                            );
                        }
                    }
                    continue;
                }
            }

            let Some(value) = &mut field.value else {
                self.invalid_operand_types(ISSUE_OBJECT_FIELD_REQUIRES_VALUE, span);
                continue;
            };
            let value_ty_actual =
                self.check_store_by_type(value, value_ty, StoreSite::new(HirStoreKind::Element));
            inferred_values.push(self.resolve_inferred_type(value_ty_actual));
            let value_resolved = self.resolve_inferred_type(value_ty);
            // WHY: infer/ignotum/union value targets are already broad enough to
            // accept the entry while preserving the explicit map shape.
            if !(self.is_infer(value_resolved)
                || matches!(
                    self.types.get(value_resolved),
                    Type::Primitive(Primitive::Ignotum)
                )
                || matches!(self.types.get(value_resolved), Type::Union(_)))
            {
                self.unify_join(
                    value_ty_actual,
                    value_ty,
                    value.span,
                    ISSUE_MAP_VALUE_TYPE_MISMATCH,
                );
            }
        }

        if !self.is_infer(self.resolve_inferred_type(value_ty)) {
            return None;
        }

        let inferred_value_ty = match inferred_values.as_slice() {
            [] => value_ty,
            [single] => *single,
            _ => self.types.intern(Type::Union(inferred_values)),
        };
        Some(
            if matches!(
                self.types.get(self.resolve_inferred_type(target_resolved)),
                Type::Ledger(..)
            ) {
                self.types.ledger(key_ty, inferred_value_ty)
            } else {
                self.types.map(key_ty, inferred_value_ty)
            },
        )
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
        (Type::Tensor(from_elem, from_shape), Type::Sparsa(to_elem, to_shape))
        | (Type::Sparsa(from_elem, from_shape), Type::Tensor(to_elem, to_shape)) => {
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
