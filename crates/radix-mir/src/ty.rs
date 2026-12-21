//! Shared semantic type queries for MIR validation, execution, and text consumers.
//!
//! These helpers unwrap selected option/alias forms, classify constants, resolve supported
//! index-result and tuple-element types, and query storage bases through
//! `MirTypeLookup`. They borrow the matching `TypeTable` and, for function constants, a
//! `MirProgram` plus its function-ID index. They do not intern types, infer missing facts,
//! or validate MIR. Type/index IDs must belong to the supplied arenas, and followed alias
//! chains must terminate.
//!
//! Results generally use semantic-only `MirType` values, not physical layout promises;
//! primitive pass-through, function returns, and storage-base lookups can preserve an existing
//! layout hint.
//! Resolution failures carry a spanless `MirTypeError` for callers to map into their own
//! diagnostics. Invalid arena IDs can panic instead of producing that error. Successful
//! queries establish only the requested type fact, not operand initialization, index bounds,
//! or target support. No I/O, tool execution, or mutation of the supplied program/type table
//! occurs here.
//!
//! `place_base_ty` intentionally stops before projections. Target-specific declaration and
//! import gathering remains with consumers; full well-formedness checks live in `validate`.
//! The `MirTypeLookup` trait is re-exported here from the shared local-type lookup module.

use crate::{
    MirConstant, MirFunctionId, MirFunctionIndex, MirLocalId, MirOperand, MirPlace, MirPlaceBase,
    MirProgram, MirTempId, MirType,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

const MIR_TYPE_RESOLUTION_PREFIX: &str = "MIR type resolution unsupported";

/// Spanless failure of a shared MIR type query, not a validation certificate.
///
/// Consumers attach their own source context or convert this to their diagnostic type.
/// A failure can mean an unsupported query shape or a missing function/local/temp identity;
/// it does not establish that the input MIR was otherwise well formed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirTypeError {
    /// Owned explanatory text, also used by `Display`; not a localized diagnostic.
    pub message: String,
    /// Machine-readable failure category, independent of the human-readable message.
    /// Constructors use the `mir_type_` categories documented below; public field construction
    /// is not restricted to those values and performs no consistency checks.
    pub issue: &'static str,
}

impl MirTypeError {
    /// Build an unsupported-query error with issue `mir_type_unsupported`.
    /// `shape` describes the missing query form and is appended to the shared message prefix.
    pub fn unsupported(shape: impl Into<String>) -> Self {
        Self {
            message: format!("{MIR_TYPE_RESOLUTION_PREFIX}: {}", shape.into()),
            issue: "mir_type_unsupported",
        }
    }

    /// A feature this crate will never support (language rule, target or ABI limit, or operator ruling).
    ///
    /// Builds the same error as [`Self::unsupported`].
    pub fn impossible(shape: impl Into<String>) -> Self {
        Self::unsupported(shape)
    }

    /// A valid feature this crate has not implemented yet.
    ///
    /// Builds issue `mir_type_unsupported_not_yet`, unlike [`Self::impossible`],
    /// which keeps the plain `mir_type_unsupported` issue.
    pub fn not_yet(shape: impl Into<String>) -> Self {
        Self {
            message: format!("{MIR_TYPE_RESOLUTION_PREFIX}: {}", shape.into()),
            issue: "mir_type_unsupported_not_yet",
        }
    }

    /// Build `mir_type_unknown_function` for a program-local function ID that did not resolve.
    /// This constructor formats the ID; it does not itself inspect a program or index.
    #[must_use]
    pub fn unknown_function(id: MirFunctionId) -> Self {
        Self {
            message: format!("{MIR_TYPE_RESOLUTION_PREFIX}: unknown function f{}", id.0),
            issue: "mir_type_unknown_function",
        }
    }

    /// Build `mir_type_undefined_local` for a local absent from the caller's function lookup.
    #[must_use]
    pub fn undefined_local(id: MirLocalId) -> Self {
        Self {
            message: format!(
                "{MIR_TYPE_RESOLUTION_PREFIX}: undefined local type l{}",
                id.0
            ),
            issue: "mir_type_undefined_local",
        }
    }

    /// Build `mir_type_undefined_temp` for a temporary absent from the caller's function lookup.
    #[must_use]
    pub fn undefined_temp(id: MirTempId) -> Self {
        Self {
            message: format!(
                "{MIR_TYPE_RESOLUTION_PREFIX}: undefined temp type t{}",
                id.0
            ),
            issue: "mir_type_undefined_temp",
        }
    }
}

impl std::fmt::Display for MirTypeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for MirTypeError {}

/// Shared `MirType` lookup for place-base resolution.
///
/// Implementations supply `local_ty` and `temp_ty` for the owning function's ID namespace.
/// `Some` is the declared storage-base type; `None` means no type is supplied for that ID and
/// becomes an undefined-local/temp error in `place_base_ty`. It is not an inference request.
/// The trait lives in the shared local-type lookup module and is re-exported on this public
/// surface so consumers need not depend on that module's internal organization.
pub use crate::local_ty::MirTypeLookup;

/// Unwrap aliases followed by one option or union layer to a semantic payload type.
///
/// An option yields its immediate inner type, without recursively unwrapping that payload.
/// A union yields its first member whose ID is not the arena's primitive `nihil` ID. This
/// does not verify a two-member nullable union or resolve aliases on union members; callers
/// relying on nullable-union semantics must already have established that shape. Primitive
/// types, including `nihil`, pass through unchanged and retain any layout hint. Following an
/// alias creates a semantic-only type, so the original alias's layout hint is not retained.
///
/// # Errors
/// Returns [`MirTypeError`] with `mir_type_unsupported` for a union with no non-`nihil`
/// member, or a non-option/non-union/non-alias/non-primitive type. No validation is run.
///
/// # Panics
/// Panics for type IDs outside `types`. Alias chains followed here must terminate.
pub fn option_payload_ty(ty: MirType, types: &TypeTable) -> Result<MirType, MirTypeError> {
    match types.get(ty.semantic_id()) {
        Type::Option(inner) => Ok(MirType::semantic(*inner)),
        Type::Union(members) => {
            let nihil = types.primitive(Primitive::None);
            members
                .iter()
                .find(|member| **member != nihil)
                .map(|member| MirType::semantic(*member))
                .ok_or_else(|| MirTypeError::unsupported("nullable union payload type"))
        }
        Type::Alias(_, target) => option_payload_ty(MirType::semantic(*target), types),
        Type::Primitive(_) => Ok(ty),
        other => Err(MirTypeError::not_yet(format!("option type {other:?}"))),
    }
}

/// Strip aliases and one `Option` layer from an option-chain projection base.
///
/// Used before resolving the first payload projection. An option yields its immediate
/// inner semantic type, not a recursively unwrapped payload. Other types, including unions,
/// pass through unchanged; this differs from `option_payload_ty`'s union handling. Following
/// aliases discards their layout hints even when the eventual non-option type passes through.
///
/// # Panics
/// Panics for type IDs outside `types`. Alias chains followed here must terminate.
#[must_use]
pub fn option_chain_base_ty(ty: MirType, types: &TypeTable) -> MirType {
    match types.get(ty.semantic_id()) {
        Type::Option(inner) => MirType::semantic(*inner),
        Type::Alias(_, target) => option_chain_base_ty(MirType::semantic(*target), types),
        _ => ty,
    }
}

/// Classify a constant without interning types, building a fresh function-ID index.
///
/// Function constants yield the referenced function's return type, not a callable signature.
/// Other constants map to semantic primitive types, except unsigned and big-integer values
/// which prefer an already-interned `number<u64>` or `number<inf>` respectively and fall
/// back to bare `number` when absent. Signed integers use bare `number` even if a sized row
/// is available. `Unit` and `Nil` remain distinct (`vacuum` and `nihil`). `ShapeSize` is
/// classified as `float` like a float. Use `constant_ty_with_index` to avoid rebuilding the
/// index for repeated queries.
///
/// # Errors
/// Returns [`MirTypeError`] with `mir_type_unknown_function` for a function ID absent from
/// the program. Constant payload validity and target representability are not checked.
pub fn constant_ty(
    constant: &MirConstant,
    types: &TypeTable,
    program: &MirProgram,
) -> Result<MirType, MirTypeError> {
    let function_index = program.function_index();
    constant_ty_with_index(constant, types, program, &function_index)
}

/// Classify a constant using a caller-owned index built for the same program snapshot.
///
/// Has the classification behavior of [`constant_ty`] without rebuilding the index. Keep the
/// index coherent after appending or reordering functions: a stale index can fail a lookup
/// even if the program contains the requested ID. Lookup checks the indexed function's ID,
/// so it will not silently return another function's type after reordering. Neither the index
/// nor arenas are changed. Non-function constants do not consult the program or its index.
///
/// # Errors
/// Returns [`MirTypeError`] with `mir_type_unknown_function` if a function constant cannot
/// be resolved through the index to the matching program function.
pub fn constant_ty_with_index(
    constant: &MirConstant,
    types: &TypeTable,
    program: &MirProgram,
    function_index: &MirFunctionIndex,
) -> Result<MirType, MirTypeError> {
    let primitive = match constant {
        MirConstant::Int(_) => Primitive::Int,
        MirConstant::UInt(_) => return Ok(sized_number_or_fallback(types, NumericWidth::U64)),
        MirConstant::Bool(_) => Primitive::Bool,
        MirConstant::Unit => Primitive::Void,
        MirConstant::String(_) => Primitive::String,
        MirConstant::Ascii(_) => Primitive::Ascii,
        MirConstant::Nil => Primitive::None,
        MirConstant::Bytes(_) => Primitive::Bytes,
        MirConstant::Regex { .. } => Primitive::Regex,
        MirConstant::Function(id) => {
            return program.indexed_function(function_index, *id).map_or_else(
                || Err(MirTypeError::unknown_function(*id)),
                |function| Ok(function.return_ty),
            );
        }
        // A shape-size scalar is a float-sized compile-time value (the
        // symbolic companion divides by it at runtime).
        MirConstant::Float(_) | MirConstant::ShapeSize { .. } => Primitive::Float,
        // An exact bignum constant is the unbounded integer; the sized type
        // is interned whenever an `inf` is declared.
        MirConstant::Magnus(_) => return Ok(sized_number_or_fallback(types, NumericWidth::Inf)),
        MirConstant::Rational {
            numerator,
            denominator,
        } => {
            if !MirConstant::rational_is_canonical(numerator, denominator) {
                return Err(MirTypeError::unsupported(
                    "invalid canonical rational constant".to_owned(),
                ));
            }
            return types
                .find_interned(&Type::Rational)
                .map(MirType::semantic)
                .ok_or_else(|| {
                    MirTypeError::unsupported("missing interned rational type".to_owned())
                });
        }
        MirConstant::Decimal {
            carrier,
            bits,
            scale,
        } => {
            let Some(width) = NumericWidth::decimal_bits(*bits, *scale) else {
                return Err(MirTypeError::unsupported(format!(
                    "invalid decimal constant format decimal[{bits}, {scale}]"
                )));
            };
            if !width
                .decimal_carrier_range()
                .is_some_and(|(lo, hi)| (lo..=hi).contains(&i128::from(*carrier)))
            {
                return Err(MirTypeError::unsupported(format!(
                    "decimal constant carrier {carrier} out of range for decimal[{bits}, {scale}]"
                )));
            }
            return types
                .find_sized_numeric(Primitive::Int, width)
                .or_else(|| {
                    (width == NumericWidth::D64)
                        .then(|| types.find_interned(&Type::Primitive(Primitive::Decimal)))
                        .flatten()
                })
                .map(MirType::semantic)
                .ok_or_else(|| {
                    MirTypeError::unsupported(format!(
                        "missing interned decimal type for decimal[{bits}, {scale}]"
                    ))
                });
        }
    };
    Ok(MirType::semantic(types.primitive(primitive)))
}

/// The interned `number<width>` row, or the unsized `number` row when that
/// width is not declared.
fn sized_number_or_fallback(types: &TypeTable, width: NumericWidth) -> MirType {
    types.find_sized_numeric(Primitive::Int, width).map_or_else(
        || MirType::semantic(types.primitive(Primitive::Int)),
        MirType::semantic,
    )
}

/// Find the first already-interned `ascii<1>` type without extending the arena.
///
/// Scans type rows in arena order and accepts only a literal capacity of one; symbolic
/// expressions are not evaluated. Returns `None` if no row matches or the arena's type count
/// cannot fit `u32`. Consumers needing this row must arrange for it upstream or report a
/// resolution failure rather than inventing a replacement type.
///
/// # Panics
/// Panics if a bounded-ASCII row refers to an index ID outside `types`' index arena.
pub fn find_bounded_ascii_one(types: &TypeTable) -> Option<TypeId> {
    (0..u32::try_from(types.type_count()).ok()?)
        .map(TypeId)
        .find(|&id| match types.get(id) {
            Type::BoundedAscii { capacity } => {
                matches!(types.get_index(*capacity), IndexExpr::Literal(1))
            }
            _ => false,
        })
}

/// Resolve a constant integer tuple projection to its semantic element type.
///
/// The tuple base may be wrapped in aliases. A non-tuple base returns `Ok(None)`;
/// signed and unsigned integer constants return the zero-based element index and
/// semantic-only element type. Negative, non-fitting, and out-of-range constants
/// are errors, as are operands that are not integer constants. This query does
/// not inspect index types or physical layout.
///
/// # Errors
/// Returns [`MirTypeError`] with issue `mir_type_tuple_index_out_of_bounds` when
/// the constant is negative, does not fit `usize`, or is outside the tuple, and
/// `mir_type_tuple_index_not_constant` for any non-integer-constant operand.
///
/// # Panics
/// Panics for type IDs outside `types`. Followed alias chains must terminate.
pub fn tuple_index_projection(
    index: &MirOperand,
    base_ty: MirType,
    types: &TypeTable,
) -> Result<Option<(usize, MirType)>, MirTypeError> {
    let mut base_id = base_ty.semantic_id();
    let elements = loop {
        match types.get(base_id) {
            Type::Tuple(elements) => break elements,
            Type::Alias(_, target) => base_id = *target,
            _ => return Ok(None),
        }
    };

    let (idx, value) = match index {
        MirOperand::Constant(MirConstant::Int(n)) => (usize::try_from(*n).ok(), n.to_string()),
        MirOperand::Constant(MirConstant::UInt(n)) => (usize::try_from(*n).ok(), n.to_string()),
        _ => {
            return Err(MirTypeError {
                message: "tuple subscript requires compile-time constant index".to_owned(),
                issue: "mir_type_tuple_index_not_constant",
            });
        }
    };
    let Some(idx) = idx.filter(|idx| *idx < elements.len()) else {
        return Err(MirTypeError {
            message: format!(
                "tuple index {value} out of bounds for arity {}",
                elements.len()
            ),
            issue: "mir_type_tuple_index_out_of_bounds",
        });
    };
    Ok(Some((idx, MirType::semantic(elements[idx]))))
}

/// Return the semantic element/result type for a supported dynamic index projection.
///
/// Arrays, tensors, and vectors yield their element type; maps and ledgers yield their value
/// type. Unbounded text yields text. Byte sequences require an interned `number<u8>`;
/// bounded ASCII yields `littera`, while bounded text requires an interned `ascii<1>`. Tuple
/// element reads use [`tuple_index_projection`]. Aliases and access-marker wrappers are followed,
/// but index operand types, bounds, and runtime encodings are not checked. Every successful result
/// is semantic-only, even when `base_ty` has a layout hint.
///
/// # Errors
/// Returns [`MirTypeError`] with `mir_type_unsupported` for an unsupported base,
/// a byte sequence without a `u8` row, or bounded text without an `ascii<1>` row.
///
/// # Panics
/// Panics for type/index IDs outside `types`. Alias chains followed here must terminate.
pub fn index_projection_result_ty(
    base_ty: MirType,
    types: &TypeTable,
) -> Result<MirType, MirTypeError> {
    match types.get(base_ty.semantic_id()) {
        // A run-time lane select on a vector register value (the constant lane
        // is the `VectorLane` projection).
        Type::Array(inner)
        | Type::BoundedArray { element: inner, .. }
        | Type::RangedArray { element: inner, .. }
        | Type::Tensor(inner, _)
        | Type::Vector(inner, _) => Ok(MirType::semantic(*inner)),
        Type::Map(_, value) | Type::Ledger(_, value) => Ok(MirType::semantic(*value)),
        Type::Primitive(Primitive::String) | Type::BoundedString { .. } => types
            .find_bounded_string_one()
            .map(MirType::semantic)
            .ok_or_else(|| MirTypeError::unsupported("textus element type")),
        Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. } => types
            .find_bounded_ascii_one()
            .map(MirType::semantic)
            .ok_or_else(|| MirTypeError::unsupported("ascii element type")),
        Type::Primitive(Primitive::Bytes) => types
            .find_sized_numeric(Primitive::Int, NumericWidth::U8)
            .map(MirType::semantic)
            .ok_or_else(|| MirTypeError::unsupported("octeti element type")),
        // Preserve the semantic index result rather than deriving it from byte storage:
        // bounded byte sequences, ASCII, and text have distinct element-type contracts.
        Type::BoundedBytes { .. } => types
            .find_sized_numeric(Primitive::Int, NumericWidth::U8)
            .map(MirType::semantic)
            .ok_or_else(|| MirTypeError::unsupported("bounded octeti element type")),
        Type::Tuple(_) => Err(MirTypeError::not_yet(
            "tuple index projection (use tuple_index_projection for tuple element reads)",
        )),
        Type::Alias(_, target) | Type::Ref(_, target) => {
            index_projection_result_ty(MirType::semantic(*target), types)
        }
        _ => Err(MirTypeError::not_yet("index projection base")),
    }
}

/// Resolve the declared storage-base type of a place, ignoring all projections.
///
/// `lookup` must describe the function owning the local/temp IDs. The returned `MirType`,
/// including any layout hint, is passed through from that lookup. An empty projection list
/// is not required; a projected place still returns the base type, not its final value type.
/// Projection resolution belongs to the consumer's declaration/import context.
///
/// # Errors
/// Returns [`MirTypeError`] with `mir_type_undefined_local` or `mir_type_undefined_temp`
/// when the corresponding lookup method returns `None`. No other validation is performed.
pub fn place_base_ty(
    place: &MirPlace,
    lookup: &impl MirTypeLookup,
) -> Result<MirType, MirTypeError> {
    match place.base {
        MirPlaceBase::Local(id) => lookup
            .local_ty(id)
            .ok_or_else(|| MirTypeError::undefined_local(id)),
        MirPlaceBase::Temp(id) => lookup
            .temp_ty(id)
            .ok_or_else(|| MirTypeError::undefined_temp(id)),
    }
}
