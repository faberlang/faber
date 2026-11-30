//! Explicit timestamp precision markers and their assignment ordering.
//!
//! Resolution/lowering supply syntax type arguments, the matching interner, and a mutable
//! [`TypeTable`]. [`lower_sized_instans`] returns bare second precision, an explicit sized
//! timestamp, an inference marker hole, or `Type::Error` after reporting an invalid argument.
//! The callback owns diagnostic construction; this module only supplies rejection text and
//! interns types. It performs no I/O or timestamp value conversion.
//!
//! `ms`, `us`, and `ns` are fixed marker spellings, not user type parameters. Bare `instans`
//! is seconds and has no explicit marker in [`InstansPrecision`]. The rank helpers admit
//! equality and coarse-to-fine assignment; runtime storage, overflow checking, and actual
//! conversions belong to consumers. Type queries require same-table IDs and terminating
//! alias chains; they do not resolve inference or unwrap access markers.

use crate::{InferVar, MarkerFamily, Primitive, Type, TypeId, TypeTable};
use serde::{Deserialize, Serialize};

/// Explicit subsecond precision of a sized `instans<N>` type.
///
/// Bare second precision is represented by `Primitive::Instans`, not a variant here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InstansPrecision {
    /// Millisecond resolution (`ms`, one thousandth of a second).
    Millis,
    /// Microsecond resolution (`us`, one millionth of a second).
    Micros,
    /// Nanosecond resolution (`ns`, one billionth of a second).
    Nanos,
}

/// Rejection reason for an `instans<N>` precision argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstansPrecisionError {
    /// The marker is not `ms`, `us`, or `ns`.
    UnknownMarker,
    /// The argument list holds more than one marker.
    TooManyParams,
}

impl InstansPrecisionError {
    /// Fixed English rejection text for lowering callbacks, not a localized diagnostic.
    #[must_use]
    pub fn message(self) -> &'static str {
        match self {
            Self::UnknownMarker => "instans accepts only ms, us, or ns as a precision marker",
            Self::TooManyParams => "instans accepts at most one precision marker",
        }
    }
}

/// Precision rank for bare `instans` (seconds) and sized `instans<N>` markers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InstansPrecisionRank {
    /// Second resolution of bare `instans`.
    Seconds,
    /// Millisecond resolution (`ms`, one thousandth of a second).
    Millis,
    /// Microsecond resolution (`us`, one millionth of a second).
    Micros,
    /// Nanosecond resolution (`ns`, one billionth of a second).
    Nanos,
}

impl InstansPrecisionRank {
    /// Keep the widening relation independent of enum discriminants or serialized order.
    fn rank(self) -> u8 {
        match self {
            Self::Seconds => 0,
            Self::Millis => 1,
            Self::Micros => 2,
            Self::Nanos => 3,
        }
    }

    /// Whether precision is unchanged or moves from coarser to finer resolution.
    ///
    /// This compares precision ranks only. It does not convert timestamp values or check
    /// whether a particular runtime carrier can represent the rescaled value.
    #[must_use]
    pub fn is_widening_assignable(from: Self, to: Self) -> bool {
        from.rank() <= to.rank()
    }
}

impl InstansPrecision {
    /// Rank of an explicit marker; never [`InstansPrecisionRank::Seconds`].
    #[must_use]
    pub fn rank(self) -> InstansPrecisionRank {
        match self {
            Self::Millis => InstansPrecisionRank::Millis,
            Self::Micros => InstansPrecisionRank::Micros,
            Self::Nanos => InstansPrecisionRank::Nanos,
        }
    }

    /// Parse exactly `ms`, `us`, or `ns`, with no case folding or whitespace trimming.
    ///
    /// # Errors
    ///
    /// Returns an error if the marker is not `ms`, `us`, or `ns`.
    pub fn from_marker(marker: &str) -> Result<Self, InstansPrecisionError> {
        match marker {
            "ms" => Ok(Self::Millis),
            "us" => Ok(Self::Micros),
            "ns" => Ok(Self::Nanos),
            _ => Err(InstansPrecisionError::UnknownMarker),
        }
    }

    /// Fixed spelling accepted by [`Self::from_marker`]; independent of reader locale.
    #[must_use]
    pub fn faber_marker(self) -> &'static str {
        match self {
            Self::Millis => "ms",
            Self::Micros => "us",
            Self::Nanos => "ns",
        }
    }
}

/// Lower `instans` with optional precision type arguments.
///
/// No arguments return the table's bare [`Primitive::Instans`]. A single bare named marker
/// interns its sized timestamp type; a single `_` interns a `Type::MarkerHole` in the
/// `Instans` family, keyed by the argument's starting source byte offset. The hole is not
/// a settled precision. Nested named arguments and other syntax forms are rejected.
///
/// Rejection invokes `report` once and returns an interned [`Type::Error`] so analysis can
/// recover. More than one argument is rejected before individual arguments are inspected.
/// Symbols must belong to `interner`; no source text or files are read.
///
/// # Panics
/// Panics if a named argument's symbol is outside `interner`. Panics from `report` propagate.
pub fn lower_sized_instans(
    params: &[radix_syntax::TypeExpr],
    interner: &radix_lexer::Interner,
    types: &mut TypeTable,
    report: &mut dyn FnMut(&str),
) -> TypeId {
    let param = match params {
        [] => return types.primitive(Primitive::Instant),
        [param] => param,
        _ => {
            report(InstansPrecisionError::TooManyParams.message());
            return types.intern(Type::Error);
        }
    };
    // Preserve a contextual precision hole instead of defaulting it to seconds; the span
    // anchors its inference identity consistently across repeated lowering of this syntax.
    if matches!(param.kind, radix_syntax::TypeExprKind::Infer) {
        return types.intern(Type::MarkerHole {
            family: MarkerFamily::Instant,
            var: InferVar(param.span.start),
        });
    }
    let Some(marker) = precision_marker_from_type_expr(param, interner) else {
        report("precision marker must be a bare spelling such as ms or us");
        return types.intern(Type::Error);
    };
    match InstansPrecision::from_marker(marker) {
        Ok(precision) => types.sized_instans(precision),
        Err(err) => {
            report(err.message());
            types.intern(Type::Error)
        }
    }
}

/// Bare spelling of a named marker argument; `None` for nested or non-named
/// arguments.
fn precision_marker_from_type_expr<'a>(
    ty: &radix_syntax::TypeExpr,
    interner: &'a radix_lexer::Interner,
) -> Option<&'a str> {
    match &ty.kind {
        radix_syntax::TypeExprKind::Named(ident, params) if params.is_empty() => {
            Some(interner.resolve(ident.name))
        }
        _ => None,
    }
}

/// Effective precision for bare or sized `instans` types.
///
/// Alias layers are transparent. Returns `None` for every other carrier, including access
/// wrappers, inference/marker holes, and errors; `None` does not mean second precision.
/// This query does not mutate or resolve the type arena.
///
/// # Panics
/// Panics for an out-of-bounds visited type handle. Alias chains must terminate; no cycle
/// detection is performed here.
#[must_use]
pub fn effective_instans_precision(types: &TypeTable, ty: TypeId) -> Option<InstansPrecisionRank> {
    match types.get(ty) {
        Type::Primitive(Primitive::Instant) => Some(InstansPrecisionRank::Seconds),
        Type::SizedInstant(precision) => Some(precision.rank()),
        Type::Alias(_, inner) => effective_instans_precision(types, *inner),
        _ => None,
    }
}

/// Whether two settled timestamp carriers have equal precision or permit coarse-to-fine
/// widening, following aliases but not access wrappers.
///
/// Returns `false` when either type lacks an effective timestamp precision, even if the two
/// raw handles are equal. This is a precision-specific query, not general type assignment.
///
/// # Panics
/// Panics for an out-of-bounds visited type handle. Alias chains must terminate.
#[must_use]
pub fn is_instans_assignable(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    match (
        effective_instans_precision(types, from),
        effective_instans_precision(types, to),
    ) {
        (Some(from_rank), Some(to_rank)) => {
            InstansPrecisionRank::is_widening_assignable(from_rank, to_rank)
        }
        _ => false,
    }
}

#[cfg(test)]
#[path = "instant_precision_test.rs"]
mod tests;
