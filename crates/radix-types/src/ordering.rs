//! Classification of compiler-supplied and declaration-backed ordering witnesses.
//!
//! Inputs are a type ID with its arena and caller callbacks for nominal/generic conformance.
//! The output describes how `compare` is supplied, or `None` for an unsupported type. Aliases
//! and one access wrapper are peeled at each recursive tuple element. This module does not
//! resolve declarations, validate method signatures, compare values, or emit diagnostics.
//!
//! Integer/bits ordering is numeric (bits read unsigned), floating ordering uses IEEE total
//! order, text uses code-point order, instants use time order, and tuples are lexicographic.
//! The accepted representation subset is explicit below: notably decimal and half-precision
//! float types are not classified. Semantic ordering checks provide declaration facts;
//! MIR lowering also uses the built-in-only query. No files or processes are touched.

use crate::numeric_width::NumericWidth;
use crate::{DefId, Primitive, Type, TypeId, TypeTable};

/// Canonical method name required by the ordering contract, independent of reader locale.
pub const ORDERING_METHOD: &str = "compare";

/// How the compiler supplies `compare` for one conforming type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrderingKind {
    /// Bare or non-decimal sized `numerus`, including `inf`, or a raw-bits value.
    /// Bits use their unsigned pattern value; integer policy wrappers are not classified.
    Integer,
    /// Bare `fractus`, `f32`, or `f64`, compared with IEEE 754 total order.
    /// Signed zeros and NaNs therefore have an ordering rather than making it partial.
    Float,
    /// `textus`: Unicode code-point order.
    Text,
    /// `instans`: point-in-time order.
    Instans,
    /// A user `genus` whose `implet` clause names the ordering contract with
    /// itself as the argument; `compare` is the genus's own method.
    Genus(DefId),
    /// A type parameter whose ordering bound was confirmed by the caller.
    /// The concrete comparison witness is selected after instantiation.
    Param,
    /// Nonempty tuple's comparison witnesses, in positional order.
    /// Every element has already been classified; comparison is lexicographic.
    Tuple(Vec<OrderingKind>),
}

/// Classify `ty` for ordering.
///
/// `genus_conforms` answers whether a genus declares the ordering contract over itself;
/// `param_conforms` answers whether a type parameter has that bound. IDs and symbols passed
/// to these callbacks must be interpreted in the same analysis as `types`. The callbacks
/// supply trusted facts: this function does not inspect declarations or method signatures.
///
/// Returns `None` for any unhandled carrier, the empty tuple, or a tuple with an unhandled
/// element. Successful classification does not itself prove an ordering contract was declared
/// in the program or that every backend implements the comparison. Inputs must have valid,
/// acyclic alias/wrapper chains; recursive tuples have no cycle guard. Callback effects and
/// panics are not intercepted.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`.
#[allow(clippy::match_same_arms)] // WHY: `Type::Bits` is ruling B2 and must stay its own arm, not merge into `numerus`.
pub fn ordering_kind(
    types: &TypeTable,
    ty: TypeId,
    genus_conforms: &dyn Fn(DefId) -> bool,
    param_conforms: &dyn Fn(radix_lexer::Symbol) -> bool,
) -> Option<OrderingKind> {
    let (_, ty) = types.peel_access_marker(ty);
    match types.get(ty) {
        Type::Primitive(Primitive::Numerus) => Some(OrderingKind::Integer),
        Type::SizedNumeric(Primitive::Numerus, width) if !width.is_decimal() => {
            Some(OrderingKind::Integer)
        }
        // Raw bits have no numeric widening, but their unsigned pattern still has total order.
        Type::Bits(_) => Some(OrderingKind::Integer),
        Type::Primitive(Primitive::Fractus) => Some(OrderingKind::Float),
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32 | NumericWidth::F64) => {
            Some(OrderingKind::Float)
        }
        Type::Primitive(Primitive::Textus) => Some(OrderingKind::Text),
        Type::Primitive(Primitive::Instans) | Type::SizedInstans(_) => Some(OrderingKind::Instans),
        Type::Struct(def) if genus_conforms(*def) => Some(OrderingKind::Genus(*def)),
        Type::Param(sym) if param_conforms(*sym) => Some(OrderingKind::Param),
        Type::Tuple(elements) if !elements.is_empty() => elements
            .iter()
            .map(|element| ordering_kind(types, *element, genus_conforms, param_conforms))
            .collect::<Option<Vec<_>>>()
            .map(OrderingKind::Tuple),
        _ => None,
    }
}

/// Classify only built-in ordering carriers and nonempty tuples of those carriers.
///
/// Uses [`ordering_kind`] with both declaration callbacks returning `false`; genus and type
/// parameter cases therefore return `None`, even if external declaration facts would admit
/// them. Alias/access peeling and unsupported-type behavior are the same as that function.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`.
#[must_use]
pub fn builtin_ordering_kind(types: &TypeTable, ty: TypeId) -> Option<OrderingKind> {
    ordering_kind(types, ty, &|_| false, &|_| false)
}

#[cfg(test)]
#[path = "ordering_test.rs"]
mod tests;
