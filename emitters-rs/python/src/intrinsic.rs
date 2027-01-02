//! Receiver intrinsics over Python's native carriers.
//!
//! The checker hands the backend the canonical Latin intrinsic name
//! (`appende`, `sectio`, `pavimentum`, …); Python has no such members, so each
//! one lowers to the Python operation with the MIR runner's semantics:
//! optional results are `None` on empty, index arguments trap when negative,
//! `argmaxima` skips NaN, text and list `sectio` and list `prima` report
//! out-of-range bounds on the error channel (operator ruling 2026-10-15, Q-B3), float
//! nearest rounding ties to even and saturates into the `numerus` range (NaN
//! gives 0), and `signum` follows IEEE (`0.0` is `1.0`).
//!
//! The two whole-list forms follow the runner's loop shapes exactly:
//! `reperta` visits one element at a time and stops at the first match (the
//! result is the element itself, never an optional of an optional), and
//! `extende` reads the source length once before appending, so a list can
//! extend itself and each bounded byte buffer joins by its live length.

use crate::PythonCodegen;
use crate::arith::peel;
use crate::expr::generate_expr;
use crate::types::is_fractus;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirBinOp, HirCallArg, HirExpression, HirExpressionKind, HirLiteral, HirModule};
use radix_intrinsics::IntrinsicId;
use radix_types::{NumericWidth, Primitive, Type};

/// One recognised intrinsic, with the operand facts its lowering needs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Intr {
    // list
    Append,
    AppendBounded {
        capacity: Option<u64>,
    },
    Added,
    Contains {
        float: bool,
    },
    First,
    Last,
    RemoveFirst,
    RemoveLast,
    Reversed,
    ReverseInPlace,
    Sorted,
    Take,
    TakeLast,
    Drop,
    SliceList,
    SliceText,
    ArgMax,
    ArgMin,
    Filter,
    MapEach,
    Reduce,
    Cumulate,
    All,
    Any,
    SortInPlaceBy,
    SortedBy,
    /// Tensor operations backed by the rank-aware `_FaberTensor` carrier.
    TensorLength,
    TensorCreate,
    TensorGet,
    TensorWrite,
    /// The Euclidean length of a rank-one tensor, which rides a Python list.
    TensorNorm {
        f32: bool,
    },
    // list and text
    Length,
    IsEmpty,
    // tabula
    MapGet,
    MapContains,
    MapDelete,
    MapPut,
    MapKeys,
    MapValues,
    // copia
    SetAdd,
    SetDelete,
    SetContains,
    SetUnion,
    SetIntersection,
    SetDifference,
    SetSymmetricDifference,
    SetIsSubset,
    SetIsSuperset,
    SetIsStrictSubset,
    SetIsStrictSuperset,
    SetFilter,
    SetMapEach,
    // intervallum
    IntervalClamp,
    IntervalLength,
    IntervalContains,
    IntervalIntersect,
    IntervalUnion,
    IntervalSubset,
    IntervalSubseteq,
    IntervalSupset,
    IntervalSupseteq,
    // sparsa
    SparseLength,
    SparseNonzero,
    SparseGet,
    SparseSet,
    SparseDensify,
    // text
    TextContains,
    /// `munita`: escape the text for literal use inside a regex pattern.
    TextEscape,
    /// `prospectus_octetorum`: zero-copy text byte view (not lowered on Python).
    TextBytesView,
    /// The vector dot product (`productum`): Σ a·b over the lanes.
    Dot {
        f32: bool,
    },
    StartsWith,
    EndsWith,
    Upper,
    Lower,
    Trim,
    Split,
    Replace,
    // numeric
    Abs,
    FloatFinite,
    FloatInfinite,
    FloatNan,
    Sign {
        float: bool,
    },
    Min {
        float: bool,
    },
    Max {
        float: bool,
    },
    /// Elementwise clamp of a list: `xs.minimus(n)` caps, `xs.maximus(n)` lifts.
    ListMin {
        float: bool,
    },
    ListMax {
        float: bool,
    },
    /// `reperta` (en `find`): the first element, in list order, whose
    /// predicate holds, or `none`. Stops at the first match like `quilibet`.
    Find,
    /// `extende` (en `extend`): append every element of the source list, in
    /// order, in place. The checker admits only a plain-list receiver.
    Extend,
    /// `conglutina` (en `join`): one text from a `list<string>` and a separator.
    Join,
    Approx,
    Round {
        rounding: Rounding,
        failable: bool,
    },
}

/// The four `fractus` rounding twins.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rounding {
    Floor,
    Ceiling,
    Truncate,
    Nearest,
}

impl Rounding {
    fn tag(self) -> &'static str {
        match self {
            Rounding::Floor => "\"floor\"",
            Rounding::Ceiling => "\"ceil\"",
            Rounding::Truncate => "\"trunc\"",
            Rounding::Nearest => "\"round\"",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Lista { float_elems: bool },
    Tensor,
    Tabula,
    Copia,
    Textus,
    Fractus,
    Numerus,
    Intervallum,
    Sparsa,
}

fn list_elem_is_text(codegen: &PythonCodegen<'_>, recv: &HirExpression) -> bool {
    let Some(ty) = recv.ty else {
        return false;
    };
    let elem = match crate::arith::peel_type(codegen, ty) {
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } | Type::Vector(elem, _) => {
            *elem
        }
        _ => return false,
    };
    matches!(
        crate::arith::peel_type(codegen, elem),
        Type::Primitive(Primitive::String | Primitive::Ascii)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
    )
}

fn family(codegen: &PythonCodegen<'_>, recv: &HirExpression) -> Option<Family> {
    let Some(ty) = recv.ty else {
        // An untyped receiver is a literal or a synthesized rest slice.
        return match recv.kind {
            HirExpressionKind::Literal(HirLiteral::Int(_)) => Some(Family::Numerus),
            HirExpressionKind::Array(_) | HirExpressionKind::Path(_) => {
                Some(Family::Lista { float_elems: false })
            }
            _ => None,
        };
    };
    match crate::arith::peel_type(codegen, ty) {
        Type::Tensor(_, _) => Some(Family::Tensor),
        // A vector register is the flat list carrier: its methods share the
        // list rows (the dot product rounds an `f32` slot once).
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } | Type::Vector(elem, _) => {
            Some(Family::Lista {
                float_elems: is_fractus(codegen, peel(codegen, *elem)),
            })
        }
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => {
            Some(Family::Lista { float_elems: false })
        }
        Type::Map(_, _) => Some(Family::Tabula),
        Type::Set(_) => Some(Family::Copia),
        Type::Range(..) => Some(Family::Intervallum),
        Type::Sparse(_, _) => Some(Family::Sparsa),
        Type::Primitive(Primitive::String | Primitive::Ascii)
        | Type::BoundedAscii { .. }
        | Type::BoundedString { .. } => Some(Family::Textus),
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, _)
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. } => Some(Family::Fractus),
        Type::Primitive(Primitive::Int) => Some(Family::Numerus),
        Type::SizedNumeric(Primitive::Int, width) if !width.is_decimal() => Some(Family::Numerus),
        _ => None,
    }
}

/// Whether the receiver is unbounded, non-bounded, or has a literal capacity.
enum BoundedListCapacity {
    NotBounded,
    Symbolic,
    Literal(u64),
}

/// The literal capacity of a bounded list receiver, or its symbolic state.
fn bounded_list_capacity(codegen: &PythonCodegen<'_>, recv: &HirExpression) -> BoundedListCapacity {
    let Some(ty) = recv.ty else {
        return BoundedListCapacity::NotBounded;
    };
    let (Type::BoundedArray { capacity, .. } | Type::BoundedBytes { capacity }) =
        crate::arith::peel_type(codegen, ty)
    else {
        return BoundedListCapacity::NotBounded;
    };
    match codegen.types.get_index(*capacity) {
        radix_types::IndexExpr::Literal(value) => BoundedListCapacity::Literal(*value),
        _ => BoundedListCapacity::Symbolic,
    }
}

/// The element count of a sparse tensor's static shape (the runner's
/// `longitudo`, operator ruling 2026-10-15 Q-X1): the product of its literal
/// extents. A symbolic extent is refused by name.
fn sparse_length(codegen: &PythonCodegen<'_>, recv: &HirExpression) -> Result<u64, CodegenError> {
    let Some(ty) = recv.ty else {
        return Err(crate::error::unsupported(
            "sparsa",
            "sparse length without a type",
        ));
    };
    let shape = match crate::arith::peel_type(codegen, ty) {
        Type::Sparse(_, shape) => *shape,
        _ => {
            return Err(crate::error::unsupported(
                "sparsa",
                "sparse length on a non-sparse receiver",
            ));
        }
    };
    let extent = |index| match codegen.types.get_index(index) {
        radix_types::IndexExpr::Literal(value) => Ok(*value),
        other => Err(crate::error::not_yet(
            "sparsa",
            format!("sparse length from {other:?}"),
        )),
    };
    match codegen.types.get_index(shape) {
        radix_types::IndexExpr::Tuple(dimensions) => {
            dimensions.iter().try_fold(1_u64, |count, dimension| {
                extent(*dimension)?
                    .checked_mul(count)
                    .ok_or_else(|| crate::error::not_yet("sparsa", "sparse length overflows"))
            })
        }
        radix_types::IndexExpr::Literal(value) => Ok(*value),
        other => Err(crate::error::not_yet(
            "sparsa",
            format!("sparse length from {other:?}"),
        )),
    }
}

/// The zero literal of a sparse tensor's element type.
fn sparse_zero(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
) -> Result<&'static str, CodegenError> {
    let Some(ty) = recv.ty else {
        return Err(crate::error::unsupported(
            "sparsa",
            "sparse element without a type",
        ));
    };
    sparse_zero_for_type(codegen, ty)
}

pub(crate) fn sparse_zero_for_type(
    codegen: &PythonCodegen<'_>,
    ty: radix_types::TypeId,
) -> Result<&'static str, CodegenError> {
    match crate::arith::peel_type(codegen, ty) {
        Type::Sparse(element, _) => match crate::arith::peel_type(codegen, *element) {
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _) => Ok("0"),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
                Ok("0.0")
            }
            other => Err(crate::error::not_yet(
                "sparsa",
                format!("sparse element type {other:?}"),
            )),
        },
        _ => Err(crate::error::unsupported(
            "sparsa",
            "sparse zero on a non-sparse receiver",
        )),
    }
}

/// Resolve a source spelling to its typed intrinsic identity.
///
/// Reader-locale aliases are not accepted: only canonical keys and the
/// English aliases the Python surface already dispatched on.
pub(crate) fn intrinsic_id(name: &str) -> Option<IntrinsicId> {
    match name {
        "get" => Some(IntrinsicId::Get),
        "maximum" => Some(IntrinsicId::Maximum),
        "minimum" => Some(IntrinsicId::Minimum),
        "norma" => Some(IntrinsicId::Norm),
        "invert" => Some(IntrinsicId::Invert),
        "apply" => Some(IntrinsicId::Apply),
        "added" => Some(IntrinsicId::Added),
        "normalized" => Some(IntrinsicId::Normalize),
        "sort" => Some(IntrinsicId::Sort),
        "slice" => Some(IntrinsicId::Slice),
        other => IntrinsicId::from_canonical_key(other),
    }
}

/// Resolve a canonical key only, for sites that never accepted an English alias.
pub(crate) fn canonical_id(name: &str) -> Option<IntrinsicId> {
    if name == "__faber_glyph_power:direct" {
        return Some(IntrinsicId::Power);
    }
    IntrinsicId::from_canonical_key(name)
}

/// Classify `recv.name(args)` as a lowerable intrinsic, or `None` when the
/// call is a user method or an intrinsic outside this table.
pub(crate) fn classify(
    codegen: &PythonCodegen<'_>,
    name: &str,
    recv: &HirExpression,
    args: &[HirCallArg],
) -> Option<Intr> {
    if args.iter().any(|arg| arg.spread || arg.name.is_some()) {
        return None;
    }
    let family = family(codegen, recv)?;
    let arity = args.len();
    // Compiler-internal rounding glyphs have no registry row.
    let rounding = match name {
        "__faber_glyph_round:floor" => Some(Rounding::Floor),
        "__faber_glyph_round:ceiling" => Some(Rounding::Ceiling),
        "__faber_glyph_round:round" => Some(Rounding::Nearest),
        "__faber_glyph_round:truncate" => Some(Rounding::Truncate),
        _ => None,
    };
    if let Some(rounding) = rounding {
        return (family == Family::Fractus && arity == 0).then_some(Intr::Round {
            rounding,
            failable: false,
        });
    }
    // `get` is the English alias for the tensor checked read alone: the map
    // and sparse rows admit only the canonical `accipe`, so an alias there
    // stays a user method.
    let id = match name {
        "get" if family == Family::Tensor => IntrinsicId::Get,
        other => IntrinsicId::from_canonical_key(other)?,
    };
    Some(match (family, id, arity) {
        (Family::Tensor, IntrinsicId::Length, 0) => Intr::TensorLength,
        (Family::Tensor, IntrinsicId::Create, 2) => Intr::TensorCreate,
        (Family::Tensor, IntrinsicId::Get, 1) => Intr::TensorGet,
        (Family::Tensor, IntrinsicId::Set, 2) => Intr::TensorWrite,
        (Family::Tensor, IntrinsicId::Norm, 0) if tensor_is_rank_one(codegen, recv) => {
            Intr::TensorNorm {
                f32: tensor_element_is_f32(codegen, recv),
            }
        }
        (
            Family::Lista { .. } | Family::Tabula | Family::Copia | Family::Textus,
            IntrinsicId::Length,
            0,
        ) => Intr::Length,
        (
            Family::Lista { .. } | Family::Tabula | Family::Copia | Family::Textus,
            IntrinsicId::IsEmpty,
            0,
        ) => Intr::IsEmpty,
        (Family::Tabula, IntrinsicId::Get, 1) => Intr::MapGet,
        (Family::Tabula, IntrinsicId::Keys, 0) => Intr::MapKeys,
        (Family::Tabula, IntrinsicId::Delete, 1) => Intr::MapDelete,
        (Family::Tabula, IntrinsicId::Has, 1) => Intr::MapContains,
        (Family::Tabula, IntrinsicId::Values, 0) => Intr::MapValues,
        (Family::Copia, IntrinsicId::Add | IntrinsicId::Sink, 1) => Intr::SetAdd,
        (Family::Copia, IntrinsicId::Delete, 1) => Intr::SetDelete,
        (Family::Copia, IntrinsicId::Has, 1) => Intr::SetContains,
        (Family::Copia, IntrinsicId::Union, 1) => Intr::SetUnion,
        (Family::Copia, IntrinsicId::Intersection, 1) => Intr::SetIntersection,
        (Family::Copia, IntrinsicId::Difference, 1) => Intr::SetDifference,
        (Family::Copia, IntrinsicId::DifferenceSymmetric, 1) => Intr::SetSymmetricDifference,
        (Family::Copia, IntrinsicId::Subset, 1) => Intr::SetIsStrictSubset,
        (Family::Copia, IntrinsicId::Subseteq, 1) => Intr::SetIsSubset,
        (Family::Copia, IntrinsicId::Supset, 1) => Intr::SetIsStrictSuperset,
        (Family::Copia, IntrinsicId::Supseteq, 1) => Intr::SetIsSuperset,
        (Family::Intervallum, IntrinsicId::Clamp, 1) => Intr::IntervalClamp,
        (Family::Intervallum, IntrinsicId::Length, 0) => Intr::IntervalLength,
        (Family::Intervallum, IntrinsicId::Contains, 1) => Intr::IntervalContains,
        (Family::Intervallum, IntrinsicId::Intersect, 1) => Intr::IntervalIntersect,
        (Family::Intervallum, IntrinsicId::Union | IntrinsicId::UnionShared, 1) => {
            Intr::IntervalUnion
        }
        (Family::Intervallum, IntrinsicId::Subset, 1) => Intr::IntervalSubset,
        (Family::Intervallum, IntrinsicId::Subseteq, 1) => Intr::IntervalSubseteq,
        (Family::Intervallum, IntrinsicId::Supset, 1) => Intr::IntervalSupset,
        (Family::Intervallum, IntrinsicId::Supseteq, 1) => Intr::IntervalSupseteq,
        (Family::Sparsa, IntrinsicId::Length, 0) => Intr::SparseLength,
        (Family::Sparsa, IntrinsicId::CountNonzero, 0) => Intr::SparseNonzero,
        (Family::Sparsa, IntrinsicId::Get, 1) => Intr::SparseGet,
        (Family::Sparsa, IntrinsicId::Set, 2) => Intr::SparseSet,
        (Family::Sparsa, IntrinsicId::Densify, 0) => Intr::SparseDensify,
        // Append and sink share the same parameter, mutation, and lowering contract.
        (Family::Lista { .. }, IntrinsicId::Append | IntrinsicId::Sink, 1) => {
            match bounded_list_capacity(codegen, recv) {
                BoundedListCapacity::Literal(capacity) => Intr::AppendBounded {
                    capacity: Some(capacity),
                },
                BoundedListCapacity::Symbolic => Intr::AppendBounded { capacity: None },
                BoundedListCapacity::NotBounded => Intr::Append,
            }
        }
        // The dot product pairs the lanes by position; an `f32` slot rounds
        // the total once.
        (Family::Lista { float_elems }, IntrinsicId::Dot, 1) => Intr::Dot { f32: float_elems },
        (Family::Lista { .. }, IntrinsicId::Added, 1) => Intr::Added,
        (Family::Lista { .. }, IntrinsicId::Extend, 1) => Intr::Extend,
        (Family::Lista { float_elems }, IntrinsicId::Contains, 1) => {
            Intr::Contains { float: float_elems }
        }
        (Family::Lista { .. }, IntrinsicId::First, 0) => Intr::First,
        (Family::Lista { .. }, IntrinsicId::Last, 0) => Intr::Last,
        (Family::Lista { .. }, IntrinsicId::RemoveFirst, 0) => Intr::RemoveFirst,
        (Family::Lista { .. }, IntrinsicId::RemoveLast, 0) => Intr::RemoveLast,
        (Family::Lista { .. }, IntrinsicId::Invert, 0) => Intr::Reversed,
        (Family::Lista { .. }, IntrinsicId::Reverse, 0) => Intr::ReverseInPlace,
        (Family::Lista { .. }, IntrinsicId::Sorted, 0) => Intr::Sorted,
        (Family::Lista { .. }, IntrinsicId::Take, 1) => Intr::Take,
        (Family::Lista { .. }, IntrinsicId::TakeLast, 1) => Intr::TakeLast,
        (Family::Lista { .. }, IntrinsicId::Drop, 1) => Intr::Drop,
        (Family::Lista { .. }, IntrinsicId::Filter, 1) => Intr::Filter,
        (Family::Lista { .. }, IntrinsicId::Map, 1) => Intr::MapEach,
        (Family::Lista { .. }, IntrinsicId::Reduce, 2) => Intr::Reduce,
        (Family::Lista { .. }, IntrinsicId::Cumulate, 2) => Intr::Cumulate,
        (Family::Lista { .. }, IntrinsicId::All, 1) => Intr::All,
        (Family::Lista { .. }, IntrinsicId::Any, 1) => Intr::Any,
        (Family::Lista { .. }, IntrinsicId::FindMatching, 1) => Intr::Find,
        (Family::Lista { .. }, IntrinsicId::Sort, 1) => Intr::SortInPlaceBy,
        (Family::Lista { .. }, IntrinsicId::Sorted, 1) => Intr::SortedBy,
        (Family::Copia, IntrinsicId::Filter, 1) => Intr::SetFilter,
        (Family::Copia, IntrinsicId::Map, 1) => Intr::SetMapEach,
        (Family::Tabula, IntrinsicId::Put, 2) => Intr::MapPut,
        (Family::Lista { .. }, IntrinsicId::Argmax, 0) => Intr::ArgMax,
        (Family::Lista { .. }, IntrinsicId::Argmin, 0) => Intr::ArgMin,
        (Family::Textus, IntrinsicId::Contains, 1) => Intr::TextContains,
        (Family::Textus, IntrinsicId::Escape, 0) => Intr::TextEscape,
        (Family::Textus, IntrinsicId::TextBytes, 0) => Intr::TextBytesView,
        (Family::Textus, IntrinsicId::StartsWith, 1) => Intr::StartsWith,
        (Family::Textus, IntrinsicId::EndsWith, 1) => Intr::EndsWith,
        (Family::Textus, IntrinsicId::Uppercase, 0) => Intr::Upper,
        (Family::Textus, IntrinsicId::Lowercase, 0) => Intr::Lower,
        (Family::Textus, IntrinsicId::Trim, 0) => Intr::Trim,
        (Family::Textus, IntrinsicId::Split, 1) => Intr::Split,
        (Family::Textus, IntrinsicId::Replace, 2) => Intr::Replace,
        (Family::Lista { .. }, IntrinsicId::Join, 1) if list_elem_is_text(codegen, recv) => {
            Intr::Join
        }
        (Family::Lista { .. }, IntrinsicId::Slice, 2) => Intr::SliceList,
        (Family::Textus, IntrinsicId::Slice, 2) => Intr::SliceText,
        (Family::Numerus | Family::Fractus, IntrinsicId::Abs, 0) => Intr::Abs,
        (Family::Fractus, IntrinsicId::Finite, 0) => Intr::FloatFinite,
        (Family::Fractus, IntrinsicId::Infinite, 0) => Intr::FloatInfinite,
        (Family::Fractus, IntrinsicId::Nan, 0) => Intr::FloatNan,
        (Family::Numerus | Family::Fractus, IntrinsicId::Sign, 0) => Intr::Sign {
            float: family == Family::Fractus,
        },
        (Family::Numerus | Family::Fractus, IntrinsicId::Minimum, 1) => Intr::Min {
            float: family == Family::Fractus,
        },
        (Family::Numerus | Family::Fractus, IntrinsicId::Maximum, 1) => Intr::Max {
            float: family == Family::Fractus,
        },
        (Family::Lista { .. }, IntrinsicId::Minimum, 1) => Intr::ListMin {
            float: list_has_float_elems(codegen, recv),
        },
        (Family::Lista { .. }, IntrinsicId::Maximum, 1) => Intr::ListMax {
            float: list_has_float_elems(codegen, recv),
        },
        (Family::Fractus, IntrinsicId::Approx, 2) => Intr::Approx,
        _ => return None,
    })
}

/// Whether a tensor receiver holds `f32` elements.
fn tensor_element_is_f32(codegen: &PythonCodegen<'_>, recv: &HirExpression) -> bool {
    recv.ty.is_some_and(|ty| {
        matches!(
            crate::arith::peel_type(codegen, ty),
            Type::Tensor(element, _) if crate::arith::is_f32(codegen, *element)
        )
    })
}

fn tensor_is_rank_one(codegen: &PythonCodegen<'_>, recv: &HirExpression) -> bool {
    let Some(ty) = recv.ty else {
        return false;
    };
    matches!(
        crate::arith::peel_type(codegen, ty),
        Type::Tensor(_, shape)
            if matches!(codegen.types.get_index(*shape), radix_types::IndexExpr::Tuple(axes) if axes.len() == 1)
    )
}

/// The width a float-typed expression carries.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FloatWidth {
    F32,
    F64,
}

/// The float width of `expr`'s type: `f64` (and bare `fractus`) is `F64`, every
/// narrower sized float is `F32` (the runner rounds `f16`/`bf16` through `f32`
/// too); `None` for a non-float.
pub(crate) fn float_width(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> Option<FloatWidth> {
    match crate::arith::peel_type(codegen, expr.ty?) {
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some(FloatWidth::F64),
        Type::SizedNumeric(Primitive::Float, _) => Some(FloatWidth::F32),
        _ => None,
    }
}

/// Emit one float operand of an approximate comparison, rounded to `f32` when
/// `narrow` (Python carries every float as a double; the runner holds an
/// `f32` as its `f32`-rounded value).
pub(crate) fn write_float_operand(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    narrow: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if narrow {
        writer.write("_faber_fuzzy_f32(");
    }
    generate_expr(codegen, expr, writer)?;
    if narrow {
        writer.write(")");
    }
    Ok(())
}

fn write_args(
    codegen: &PythonCodegen<'_>,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for arg in args {
        writer.write(", ");
        generate_expr(codegen, &arg.expr, writer)?;
    }
    Ok(())
}

/// `helper(recv, args…)`.
fn helper_call(
    codegen: &PythonCodegen<'_>,
    helper: &str,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(helper);
    writer.write("(");
    generate_expr(codegen, recv, writer)?;
    write_args(codegen, args, writer)?;
    writer.write(")");
    Ok(())
}

/// `<open>f, recv))` for the closure-taking walks: `list(filter(`,
/// `list(map(`, `all(map(`, …. The closure is the first argument.
fn write_hof(
    codegen: &PythonCodegen<'_>,
    open: &str,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(open);
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(", ");
    generate_expr(codegen, recv, writer)?;
    writer.write("))");
    Ok(())
}

/// `recv.method(args…)`.
fn method_call(
    codegen: &PythonCodegen<'_>,
    method: &str,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_expr(codegen, recv, writer)?;
    writer.write(".");
    writer.write(method);
    writer.write("(");
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        generate_expr(codegen, &arg.expr, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// `(<then> if (tmp := recv) else None)` for the optional-element twins.
fn optional_element(
    codegen: &PythonCodegen<'_>,
    id: u32,
    recv: &HirExpression,
    element: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&format!("(__e{id}{element} if (__e{id} := "));
    generate_expr(codegen, recv, writer)?;
    writer.write(") else None)");
    Ok(())
}

/// Emit one classified intrinsic. `id` is the call expression's id, used to
/// name the temporaries of receivers that are read twice.
pub(crate) fn write(
    codegen: &PythonCodegen<'_>,
    intr: Intr,
    id: u32,
    result_ty: Option<radix_types::TypeId>,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match intr {
        Intr::TensorLength => {
            if tensor_is_rank_one(codegen, recv) {
                helper_call(codegen, "len", recv, args, writer)
            } else {
                method_call(codegen, "longitudo", recv, args, writer)
            }
        }
        Intr::TensorCreate => method_call(codegen, "crea", recv, args, writer),
        Intr::TensorGet => {
            if tensor_is_rank_one(codegen, recv) {
                helper_call(codegen, "_faber_tensor_list_get", recv, args, writer)
            } else {
                method_call(codegen, "get", recv, args, writer)
            }
        }
        // sqrt(Σ v²) over the list; an `f32` element rounds once at the result.
        Intr::TensorNorm { f32 } => {
            writer.write(if f32 { "_faber_f32(" } else { "(" });
            writer.write("__import__(\"math\").sqrt(sum(float(v) ** 2 for v in ");
            generate_expr(codegen, recv, writer)?;
            writer.write(")))");
            Ok(())
        }
        Intr::TensorWrite => {
            if tensor_is_rank_one(codegen, recv) {
                helper_call(codegen, "_faber_tensor_list_write", recv, args, writer)
            } else {
                method_call(codegen, "set", recv, args, writer)
            }
        }
        Intr::Append => method_call(codegen, "append", recv, args, writer),
        // The sink method shares append's parameter, mutation and lowering
        // contract (the registry keeps one storage operation).
        Intr::AppendBounded {
            capacity: Some(capacity),
        } => write_bounded_append(codegen, recv, &args[0].expr, capacity, writer),
        Intr::AppendBounded { capacity: None } => Err(crate::error::not_yet(
            "bounded_list_append",
            "Python requires a literal list capacity for append",
        )),
        // The `textus` escaper: Python's own `re.escape`, the same escaper
        // the embedded regex runtime uses inside its translations.
        Intr::TextEscape => {
            writer.write("__import__(\"re\").escape(");
            generate_expr(codegen, recv, writer)?;
            writer.write(")");
            Ok(())
        }
        Intr::TextBytesView => Err(crate::error::not_yet(
            "text_bytes_view",
            "text byte views are not supported on the Python target yet",
        )),
        // The vector dot product: Σ a·b over the lanes, an `f32` slot rounds
        // once at the result like the other scalar `f32` paths.
        Intr::Dot { f32 } => {
            writer.write(if f32 { "_faber_f32(sum(" } else { "sum(" });
            writer.write("a * b for a, b in zip(");
            generate_expr(codegen, recv, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[0].expr, writer)?;
            if f32 {
                writer.write(")))");
            } else {
                writer.write("))");
            }
            Ok(())
        }
        // A sparse tensor's `nonnihil` is the stored coordinate count.
        Intr::Length | Intr::SparseNonzero => helper_call(codegen, "len", recv, args, writer),
        Intr::IsEmpty => write_is_empty_value(codegen, recv, writer),
        Intr::MapGet => method_call(codegen, "get", recv, args, writer),
        Intr::MapContains
        | Intr::SetContains
        | Intr::Contains { float: false }
        | Intr::TextContains => {
            writer.write("(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(" in ");
            generate_expr(codegen, recv, writer)?;
            writer.write(")");
            Ok(())
        }
        Intr::MapDelete => write_map_delete_value(codegen, recv, args, writer),
        Intr::MapPut => write_map_put_value(codegen, recv, args, writer),
        Intr::Filter => write_hof(codegen, "list(filter(", recv, args, writer),
        Intr::MapEach => write_hof(codegen, "list(map(", recv, args, writer),
        Intr::SetFilter => write_hof(codegen, "set(filter(", recv, args, writer),
        Intr::SetMapEach => write_hof(codegen, "set(map(", recv, args, writer),
        Intr::All => write_hof(codegen, "all(map(", recv, args, writer),
        Intr::Any => write_hof(codegen, "any(map(", recv, args, writer),
        Intr::Find => write_find_value(codegen, recv, args, writer),
        Intr::Extend => method_call(codegen, "extend", recv, args, writer),
        Intr::Reduce => write_reduce_value(codegen, recv, args, writer),
        Intr::Cumulate => write_cumulate_value(codegen, recv, args, writer),
        Intr::SortInPlaceBy => write_sort_in_place_by_value(codegen, recv, args, writer),
        Intr::SortedBy => write_sorted_by_value(codegen, recv, args, writer),
        Intr::MapKeys => write_map_keys_value(codegen, recv, writer),
        Intr::MapValues => write_map_values_value(codegen, recv, writer),
        Intr::SetAdd => method_call(codegen, "add", recv, args, writer),
        Intr::SetDelete => helper_call(codegen, "_faber_set_delete", recv, args, writer),
        Intr::SetUnion => write_set_algebra(codegen, " | ", recv, args, writer),
        Intr::SetIntersection => write_set_algebra(codegen, " & ", recv, args, writer),
        Intr::SetDifference => write_set_algebra(codegen, " - ", recv, args, writer),
        Intr::IntervalClamp => helper_call(codegen, "_faber_interval_clamp", recv, args, writer),
        Intr::IntervalLength => helper_call(codegen, "_faber_interval_length", recv, args, writer),
        Intr::IntervalContains => {
            helper_call(codegen, "_faber_interval_contains", recv, args, writer)
        }
        Intr::IntervalIntersect => {
            helper_call(codegen, "_faber_interval_intersect", recv, args, writer)
        }
        Intr::IntervalUnion => helper_call(codegen, "_faber_interval_union", recv, args, writer),
        Intr::IntervalSubset => helper_call(codegen, "_faber_interval_subset", recv, args, writer),
        Intr::IntervalSubseteq => {
            helper_call(codegen, "_faber_interval_subseteq", recv, args, writer)
        }
        Intr::IntervalSupset => helper_call(codegen, "_faber_interval_supset", recv, args, writer),
        Intr::IntervalSupseteq => {
            helper_call(codegen, "_faber_interval_supseteq", recv, args, writer)
        }
        // `sparsa`: the carrier is the coordinate dict; an absent coordinate
        // reads the element type's zero and storing that zero removes it.
        Intr::SparseLength => write_sparse_length_value(codegen, recv, writer),
        Intr::SparseGet => write_sparse_get_value(codegen, recv, args, writer),
        Intr::SparseSet => write_sparse_set_value(codegen, recv, args, writer),
        Intr::SparseDensify => {
            crate::convert::write_sparse_densify(codegen, recv, result_ty, writer)
        }
        Intr::SetSymmetricDifference => write_set_algebra(codegen, " ^ ", recv, args, writer),
        Intr::SetIsSubset => write_set_algebra(codegen, " <= ", recv, args, writer),
        Intr::SetIsSuperset => write_set_algebra(codegen, " >= ", recv, args, writer),
        Intr::SetIsStrictSubset => write_set_algebra(codegen, " < ", recv, args, writer),
        Intr::SetIsStrictSuperset => write_set_algebra(codegen, " > ", recv, args, writer),
        Intr::Added => write_added_value(codegen, recv, args, writer),
        Intr::Contains { float: true } => write_contains_value(codegen, recv, args, writer),
        Intr::First => optional_element(codegen, id, recv, "[0]", writer),
        Intr::Last => optional_element(codegen, id, recv, "[-1]", writer),
        Intr::RemoveFirst => optional_element(codegen, id, recv, ".pop(0)", writer),
        Intr::RemoveLast => optional_element(codegen, id, recv, ".pop()", writer),
        Intr::Reversed => write_reversed_value(codegen, recv, writer),
        Intr::ReverseInPlace => method_call(codegen, "reverse", recv, args, writer),
        Intr::Sorted => helper_call(codegen, "sorted", recv, args, writer),
        Intr::Take => helper_call(codegen, "_faber_take", recv, args, writer),
        Intr::Drop => helper_call(codegen, "_faber_drop", recv, args, writer),
        Intr::TakeLast => helper_call(codegen, "_faber_take_last", recv, args, writer),
        Intr::ArgMax => write_arg_ext_value(codegen, true, recv, writer),
        Intr::ArgMin => write_arg_ext_value(codegen, false, recv, writer),
        Intr::StartsWith => method_call(codegen, "startswith", recv, args, writer),
        Intr::EndsWith => method_call(codegen, "endswith", recv, args, writer),
        Intr::Upper => method_call(codegen, "upper", recv, args, writer),
        Intr::Lower => method_call(codegen, "lower", recv, args, writer),
        Intr::Trim => method_call(codegen, "strip", recv, args, writer),
        Intr::Split => helper_call(codegen, "_faber_split", recv, args, writer),
        Intr::Replace => method_call(codegen, "replace", recv, args, writer),
        Intr::Join => helper_call(codegen, "_faber_join", recv, args, writer),
        Intr::SliceList => helper_call(codegen, "_faber_slice", recv, args, writer),
        Intr::SliceText => helper_call(codegen, "_faber_text_slice", recv, args, writer),
        Intr::Abs => helper_call(codegen, "__import__(\"builtins\").abs", recv, args, writer),
        Intr::FloatFinite => helper_call(codegen, "_faber_ffinite", recv, args, writer),
        Intr::FloatInfinite => helper_call(codegen, "_faber_finfinite", recv, args, writer),
        Intr::FloatNan => helper_call(codegen, "_faber_fnan", recv, args, writer),
        Intr::Sign { float: true } => helper_call(codegen, "_faber_fsign", recv, args, writer),
        Intr::Sign { float: false } => write_integer_sign_value(codegen, recv, writer),
        Intr::Min { float: true } => helper_call(codegen, "_faber_fmin", recv, args, writer),
        Intr::Max { float: true } => helper_call(codegen, "_faber_fmax", recv, args, writer),
        Intr::Min { float: false } => helper_call(codegen, "min", recv, args, writer),
        Intr::Max { float: false } => helper_call(codegen, "max", recv, args, writer),
        Intr::ListMin { float } => write_list_clamp(codegen, float, "min", recv, args, writer),
        Intr::ListMax { float } => write_list_clamp(codegen, float, "max", recv, args, writer),
        Intr::Approx => write_approx(codegen, recv, args, writer),
        Intr::Round { rounding, .. } => {
            write_round_value(codegen, rounding, result_ty, recv, writer)
        }
    }
}

/// Whether a list receiver holds floats (NaN-aware `min`/`max` helpers).
fn list_has_float_elems(codegen: &PythonCodegen<'_>, recv: &HirExpression) -> bool {
    matches!(
        family(codegen, recv),
        Some(Family::Lista { float_elems: true })
    )
}

/// `xs.minimus(n)` / `xs.maximus(n)`: the elementwise clamp, each operand
/// evaluated once and in source order.
fn write_list_clamp(
    codegen: &PythonCodegen<'_>,
    float: bool,
    op: &str,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let pick = if float {
        format!("_faber_f{op}")
    } else {
        op.to_owned()
    };
    writer.write(&format!(
        "(lambda _xs, _n: [{pick}(_e, _n) for _e in _xs])("
    ));
    generate_expr(codegen, recv, writer)?;
    writer.write(", ");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(")");
    Ok(())
}

/// The approximate-equality form for an `f32`- or `f64`-typed receiver:
/// `abs(recv - other) <= tolerance`.
fn write_approx(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // An `f32` receiver compares at `f32` width (the checker types the
    // other operand and the tolerance `f32` too): every operand is the
    // `f32`-rounded value the runner holds.
    let narrow = float_width(codegen, recv) == Some(FloatWidth::F32);
    writer.write("(abs(");
    write_float_operand(codegen, recv, narrow, writer)?;
    writer.write(" - ");
    write_float_operand(codegen, &args[0].expr, narrow, writer)?;
    writer.write(") <= ");
    write_float_operand(codegen, &args[1].expr, narrow, writer)?;
    writer.write(")");
    Ok(())
}

/// `(recv <op> arg)` for the set-algebra rows (`unio`, `intersectio`, …),
/// which return a new `copia` or a membership bool.
fn write_set_algebra(
    codegen: &PythonCodegen<'_>,
    op: &str,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(");
    generate_expr(codegen, recv, writer)?;
    writer.write(op);
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(")");
    Ok(())
}

/// `xs.reperta(pred)`: construct the callback once, before evaluating the
/// receiver, then visit one element at a time and stop at the first match.
/// The match is the element itself, so a list of optionals never nests the
/// result: a found `none` and a miss both read `None`.
fn write_find_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Python evaluates call arguments left to right. The outer lambda binds
    // the callback before the receiver, matching the runner's Find lowering,
    // and the generator invokes that same callable for each element.
    writer.write(
        "(lambda _find_pred, _find_recv: next((_e for _e in _find_recv if _find_pred(_e)), None))(",
    );
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(", ");
    generate_expr(codegen, recv, writer)?;
    writer.write(")");
    Ok(())
}

/// The support functions a unit's intrinsics call.
#[derive(Default, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct Helpers {
    idx: bool,
    slice_lista: bool,
    slice_textus: bool,
    take_lista: bool,
    take_last_lista: bool,
    drop_lista: bool,
    argext: bool,
    contains: bool,
    split: bool,
    join: bool,
    fround: bool,
    fround_checked: bool,
    fsign: bool,
    fclass: bool,
    isign: bool,
    fmin: bool,
    fmax: bool,
    fuzzy_f32: bool,
    nonnull: bool,
    or_default: bool,
    counted_range: bool,
    lockstep: bool,
    valor_int: bool,
    opt_index: bool,
    readall: bool,
    map_delete: bool,
    set_delete: bool,
    interval: bool,
    sparse: bool,
    bounded_append: bool,
    fround_float: bool,
    fround_trap: bool,
}

impl Helpers {
    /// Whether a helper this unit needs raises `FaberTrap`: the bounded
    /// append past capacity, the range/interval step checks, the
    /// non-negative index check, the sparse store bounds checks, and the `!`
    /// unwrap of `nihil`. The unit must carry the `FaberTrap` class.
    pub(crate) fn raises_faber_trap(&self) -> bool {
        self.bounded_append
            || self.interval
            || self.counted_range
            || self.lockstep
            || self.idx
            || self.nonnull
            || self.fround_trap
            || self.sparse
    }

    /// Whether a helper this unit needs raises `FaberError` (the checked list
    /// and text windows report out-of-range bounds through it).
    pub(crate) fn raises_faber_error(&self) -> bool {
        self.slice_lista
            || self.slice_textus
            || self.take_lista
            || self.take_last_lista
            || self.drop_lista
            || self.fround_checked
    }

    fn note(&mut self, intr: Intr) {
        match intr {
            Intr::AppendBounded { .. } => self.bounded_append = true,
            Intr::Take => self.take_lista = true,
            Intr::Drop => self.drop_lista = true,
            Intr::SliceList => self.slice_lista = true,
            Intr::SliceText => self.slice_textus = true,
            Intr::TakeLast => self.take_last_lista = true,
            Intr::ArgMax | Intr::ArgMin => self.argext = true,
            Intr::Contains { float: true } => self.contains = true,
            Intr::Split => self.split = true,
            Intr::Join => self.join = true,
            Intr::Round {
                failable: false, ..
            } => self.fround = true,
            Intr::Round { failable: true, .. } => self.fround_checked = true,
            Intr::Sign { float: true } => self.fsign = true,
            Intr::FloatFinite | Intr::FloatInfinite | Intr::FloatNan => self.fclass = true,
            Intr::Sign { float: false } => self.isign = true,
            Intr::Min { float: true } | Intr::ListMin { float: true } => self.fmin = true,
            Intr::Max { float: true } | Intr::ListMax { float: true } => self.fmax = true,
            Intr::MapDelete => self.map_delete = true,
            Intr::SetDelete => self.set_delete = true,
            Intr::IntervalClamp
            | Intr::IntervalLength
            | Intr::IntervalContains
            | Intr::IntervalIntersect
            | Intr::IntervalUnion
            | Intr::IntervalSubset
            | Intr::IntervalSubseteq
            | Intr::IntervalSupset
            | Intr::IntervalSupseteq => self.interval = true,
            Intr::SparseGet | Intr::SparseSet => self.sparse = true,
            _ => {}
        }
    }
}

/// Which intrinsic helpers any call in the unit needs.
pub(crate) fn module_helpers(codegen: &PythonCodegen<'_>, hir: &HirModule) -> Helpers {
    let mut finder = HelperFinder {
        codegen,
        helpers: Helpers::default(),
    };
    finder.visit_program(hir);
    finder.helpers
}

/// Emit the helper definitions `helpers` selects.
pub(crate) fn write_helpers(writer: &mut CodeWriter, helpers: Helpers) {
    if helpers.bounded_append {
        write_bounded_append_helper(writer);
    }
    if helpers.sparse {
        write_sparse_helper(writer);
    }
    if helpers.map_delete {
        write_map_delete_helper(writer);
    }
    if helpers.set_delete {
        write_set_delete_helper(writer);
    }
    if helpers.interval {
        write_interval_helper(writer);
    }
    if helpers.slice_lista {
        write_slice_lista_helper(writer);
    }
    if helpers.slice_textus {
        write_slice_textus_helper(writer);
    }
    if helpers.take_lista {
        write_take_lista_helper(writer);
    }
    if helpers.idx {
        write_idx_helper(writer);
    }
    if helpers.take_last_lista {
        write_take_last_helper(writer);
    }
    if helpers.drop_lista {
        write_drop_helper(writer);
    }
    if helpers.argext {
        write_argext_helper(writer);
    }
    if helpers.contains {
        write_contains_helper(writer);
    }
    if helpers.split {
        write_split_helper(writer);
    }
    if helpers.join {
        write_join_helper(writer);
    }
    if helpers.fround {
        write_fround_helper(writer);
    }
    if helpers.fround_checked {
        write_fround_checked_helper(writer);
    }
    if helpers.fround_trap {
        write_fround_trap_helper(writer);
    }
    if helpers.fround_float {
        write_fround_float_helper(writer);
    }
    if helpers.fsign {
        write_fsign_helper(writer);
    }
    if helpers.fclass {
        write_fclass_helpers(writer);
    }
    if helpers.isign {
        write_isign_helper(writer);
    }
    write_number_helpers(writer, helpers);
}

/// The numeric `min`/`max`, non-null and fuzzy-`f32` helper definitions.
fn write_number_helpers(writer: &mut CodeWriter, helpers: Helpers) {
    if helpers.readall {
        write_readall_helper(writer);
    }
    if helpers.opt_index {
        write_opt_index_helper(writer);
    }
    if helpers.valor_int {
        write_valor_int_helper(writer);
    }
    if helpers.lockstep {
        write_lockstep_helper(writer);
    }
    if helpers.counted_range {
        write_counted_range_helper(writer);
    }
    if helpers.or_default {
        write_or_default_helper(writer);
    }
    if helpers.fmin {
        write_fmin_helper(writer);
    }
    if helpers.fmax {
        write_fmax_helper(writer);
    }
    if helpers.nonnull {
        write_nonnull_helper(writer);
    }
    if helpers.fuzzy_f32 {
        write_fuzzy_f32_helper(writer);
    }
}

/// A bounded list append past capacity raises a `FaberTrap`, which `cape`
/// cannot catch and the entry handler reports with the program-logic class.
/// Projected receivers go through the same call.
fn write_bounded_append(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    value: &HirExpression,
    capacity: u64,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("_faber_bounded_append(");
    generate_expr(codegen, recv, writer)?;
    writer.write(", ");
    generate_expr(codegen, value, writer)?;
    writer.write(&format!(", {capacity})"));
    Ok(())
}

pub(super) fn write_bounded_append_helper(writer: &mut CodeWriter) {
    let cls = crate::trap::program_logic_class();
    for line in [
        "def _faber_bounded_append(xs, value, capacity):".to_owned(),
        "    if len(xs) >= capacity:".to_owned(),
        "        msg = \"bounded collection push at capacity\"".to_owned(),
        format!("        raise FaberTrap(msg, {cls})"),
        "    xs.append(value)".to_owned(),
    ] {
        writer.writeln(&line);
    }
    writer.newline();
}

fn write_sparse_helper(writer: &mut CodeWriter) {
    // A sparse tensor is a coordinate map keyed by the index tuple; an
    // absent coordinate reads the element type's zero, and storing that
    // zero removes the coordinate (the runner's `ponde` zero-removal). The
    // store validates rank and every coordinate before touching the map, so
    // an invalid store never mutates, including a zero store.
    let cls = crate::trap::program_logic_class();
    let rank = radix_runtime_contract::sparsa::ERR_RANK_MISMATCH;
    let negative = radix_runtime_contract::sparsa::ERR_NEGATIVE_INDEX;
    let bounds = radix_runtime_contract::sparsa::ERR_INDEX_OUT_OF_BOUNDS;
    for line in [
        "def _faber_sparse_get(cells, index, zero):".to_owned(),
        "    return cells.get(tuple(index), zero)".to_owned(),
        String::new(),
        "def _faber_sparse_set(cells, index, value, zero, shape):".to_owned(),
        "    key = tuple(index)".to_owned(),
        "    if len(key) != len(shape):".to_owned(),
        format!("        raise FaberTrap(\"{rank}\", {cls})"),
        "    for axis, coordinate in enumerate(key):".to_owned(),
        "        if coordinate < 0:".to_owned(),
        format!("            raise FaberTrap(\"{negative}\", {cls})"),
        "        if coordinate >= shape[axis]:".to_owned(),
        format!("            raise FaberTrap(\"{bounds}\", {cls})"),
        "    if value == zero:".to_owned(),
        "        cells.pop(key, None)".to_owned(),
        "    else:".to_owned(),
        "        cells[key] = value".to_owned(),
    ] {
        writer.writeln(&line);
    }
    writer.newline();
}

fn write_map_delete_helper(writer: &mut CodeWriter) {
    // The sentinel `tabula.dele` hands to `dict.pop` to tell a removed
    // key from a stored `None`; `object()` is unique per module run.
    writer.writeln("_faber_missing = object()");
    writer.newline();
}

fn write_set_delete_helper(writer: &mut CodeWriter) {
    // `copia.dele` removes the element if present and reports presence;
    // Python's `set.remove` raises and `discard` returns nothing, so the
    // helper evaluates the receiver once and returns the runner's bool.
    for line in [
        "def _faber_set_delete(s, x):",
        "    if x in s:",
        "        s.remove(x)",
        "        return True",
        "    return False",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_interval_helper(writer: &mut CodeWriter) {
    // The interval carrier is the runner's tuple
    // `(start, end, inclusive[, step])`; the algebra matches the runner's
    // operand ordering and its empty/disjoint `None` results. The stride
    // is the optional fourth part, so `length` counts members and
    // `contains` answers on-step membership only.
    let step_raise = format!(
        "        raise FaberTrap(\"range step must be positive\", {})",
        crate::trap::program_logic_class()
    );
    let empty_clamp_raise = format!(
        "            raise FaberTrap(\"interval clamp produced an empty interval\", {})",
        crate::trap::program_logic_class()
    );
    for line in [
        "def _faber_interval_clamp(r, x):",
        "    r_empty = (r[0] > r[1] or (not r[2] and r[0] == r[1])) if (len(r) > 4 and r[4]) else (not r[2] and r[0] == r[1])",
        "    if isinstance(x, tuple):",
        "        x_empty = (x[0] > x[1] or (not x[2] and x[0] == x[1])) if (len(x) > 4 and x[4]) else (not x[2] and x[0] == x[1])",
        "        if r_empty or x_empty:",
        empty_clamp_raise.as_str(),
        "        a_asc = r[0] <= r[1]",
        "        a_raw_lo, a_raw_hi = (r[0], r[1]) if a_asc else (r[1], r[0])",
        "        a_lo = a_raw_lo + 1 if (not r[2] and not a_asc) else a_raw_lo",
        "        a_hi = a_raw_hi - 1 if (not r[2] and a_asc) else a_raw_hi",
        "        b_asc = x[0] <= x[1]",
        "        b_raw_lo, b_raw_hi = (x[0], x[1]) if b_asc else (x[1], x[0])",
        "        b_lo = b_raw_lo + 1 if (not x[2] and not b_asc) else b_raw_lo",
        "        b_hi = b_raw_hi - 1 if (not x[2] and b_asc) else b_raw_hi",
        "        lo = a_lo if a_lo >= b_lo else b_lo",
        "        hi = a_hi if a_hi <= b_hi else b_hi",
        "        if lo > hi:",
        empty_clamp_raise.as_str(),
        "        stride = (x[3],) if (len(x) > 3 and (len(x) <= 4 or x[3] != 1)) else ()",
        "        if a_asc:",
        "            if not x[2] and hi < 9223372036854775807:",
        "                return (lo, hi + 1, False) + stride",
        "            return (lo, hi, True) + stride",
        "        if not x[2] and lo > -9223372036854775808:",
        "            return (hi, lo - 1, False) + stride",
        "        return (hi, lo, True) + stride",
        "    if r_empty:",
        "        return x",
        "    ascending = r[0] <= r[1]",
        "    lo, hi = (r[0], r[1]) if ascending else (r[1], r[0])",
        "    lo_valid = lo + 1 if (not r[2] and not ascending) else lo",
        "    hi_valid = hi - 1 if (not r[2] and ascending) else hi",
        "    return min(max(x, lo_valid), hi_valid)",
        "",
        "def _faber_interval_length(v):",
        "    step = v[3] if len(v) > 3 else 1",
        "    if step <= 0:",
        step_raise.as_str(),
        "    if len(v) > 4 and v[4] and v[0] > v[1]:",
        "        return 0",
        "    span = v[1] - v[0] if v[0] <= v[1] else v[0] - v[1]",
        "    return span // step + 1 if v[2] else (span + step - 1) // step",
        "",
        "def _faber_interval_contains(v, x):",
        "    step = v[3] if len(v) > 3 else 1",
        "    if step <= 0:",
        step_raise.as_str(),
        "    if len(v) > 4 and v[4] and v[0] > v[1]:",
        "        return False",
        "    inside = (x >= v[0] and (x <= v[1] if v[2] else x < v[1])) if v[0] <= v[1] else (x <= v[0] and (x >= v[1] if v[2] else x > v[1]))",
        "    return inside and (x - v[0]) % step == 0",
        "",
        "def _faber_interval_intersect(a, b):",
        "    start = a[0] if a[0] >= b[0] else b[0]",
        "    if a[1] < b[1]:",
        "        end, inc = a[1], a[2]",
        "    elif b[1] < a[1]:",
        "        end, inc = b[1], b[2]",
        "    else:",
        "        end, inc = a[1], a[2] and b[2]",
        "    return (start, end, inc) if (start < end or (inc and start == end)) else None",
        "",
        "def _faber_interval_union(a, b):",
        "    first, second = (a, b) if a[0] <= b[0] else (b, a)",
        "    if second[0] > first[1]:",
        "        return None",
        "    if second[1] > first[1]:",
        "        end, inc = second[1], second[2]",
        "    elif first[1] > second[1]:",
        "        end, inc = first[1], first[2]",
        "    else:",
        "        end, inc = first[1], first[2] or second[2]",
        "    return (first[0], end, inc)",
        "",
        "def _faber_interval_closed_bounds(v):",
        "    s, e, inc = v[0], v[1], v[2]",
        "    asc_only = len(v) > 4 and v[4]",
        "    if asc_only:",
        "        if s > e or (not inc and s == e):",
        "            return None",
        "        return (s, e if inc else e - 1)",
        "    if not inc and s == e:",
        "        return None",
        "    if s <= e:",
        "        return (s, e if inc else e - 1)",
        "    return (e if inc else e + 1, s)",
        "",
        "def _faber_interval_relation(inner, outer, strict):",
        "    a = _faber_interval_closed_bounds(inner)",
        "    b = _faber_interval_closed_bounds(outer)",
        "    if a is None and b is None:",
        "        return not strict",
        "    if a is None:",
        "        return True",
        "    if b is None:",
        "        return False",
        "    return b[0] <= a[0] and a[1] <= b[1] and (not strict or b[0] < a[0] or a[1] < b[1])",
        "",
        "def _faber_interval_subseteq(a, b):",
        "    return _faber_interval_relation(a, b, False)",
        "",
        "def _faber_interval_subset(a, b):",
        "    return _faber_interval_relation(a, b, True)",
        "",
        "def _faber_interval_supseteq(a, b):",
        "    return _faber_interval_relation(b, a, False)",
        "",
        "def _faber_interval_supset(a, b):",
        "    return _faber_interval_relation(b, a, True)",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_slice_lista_helper(writer: &mut CodeWriter) {
    for line in [
        // The list window reports out-of-range bounds on the error
        // channel, the same family the runner reports; the fault is
        // data (bounds and list length), never prose.
        "def _faber_slice(xs, lo, hi):",
        "    if not (0 <= lo and lo <= hi and hi <= len(xs)):",
        "        raise FaberError(f\"slice_out_of_range {lo} {hi} {len(xs)}\")",
        "    return xs[lo:hi]",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_slice_textus_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_text_slice(s, lo, hi):",
        "    if not (0 <= lo and lo <= hi and hi <= len(s)):",
        "        raise FaberError(f\"slice_out_of_range {lo} {hi} {len(s)}\")",
        "    return s[lo:hi]",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_take_lista_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_take(xs, n):",
        "    if not (0 <= n and n <= len(xs)):",
        "        raise FaberError(f\"take_out_of_range {n} {len(xs)}\")",
        "    return xs[:n]",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_idx_helper(writer: &mut CodeWriter) {
    let raise = format!(
        "        raise FaberTrap(\"expected non-negative integer index\", {})",
        crate::trap::program_logic_class()
    );
    for line in [
        "def _faber_idx(n):",
        "    if n < 0:",
        raise.as_str(),
        "    return n",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_take_last_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_take_last(xs, n):",
        "    if not (0 <= n and n <= len(xs)):",
        "        raise FaberError(f\"take_last_out_of_range {n} {len(xs)}\")",
        "    return xs[len(xs) - n:]",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_drop_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_drop(xs, n):",
        "    if not (0 <= n and n <= len(xs)):",
        "        raise FaberError(f\"drop_out_of_range {n} {len(xs)}\")",
        "    return xs[n:]",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_argext_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_argext(xs, largest):",
        "    best = None",
        "    for i, v in enumerate(xs):",
        "        if v != v:",
        "            continue",
        "        if best is None or (v > xs[best] if largest else v < xs[best]):",
        "            best = i",
        "    if best is None and xs:",
        "        return 0",
        "    return best",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_contains_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_contains(xs, x):",
        "    return any(v == x for v in xs)",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_split_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_split(s, sep):",
        "    return [\"\", *s, \"\"] if sep == \"\" else s.split(sep)",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_join_helper(writer: &mut CodeWriter) {
    for line in ["def _faber_join(parts, sep):", "    return sep.join(parts)"] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_fround_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_fround(x, kind):",
        "    import math",
        "    if x != x:",
        "        return 0",
        "    if math.isinf(x):",
        "        return 9223372036854775807 if x > 0 else -9223372036854775808",
        "    if kind == \"floor\":",
        "        n = math.floor(x)",
        "    elif kind == \"ceil\":",
        "        n = math.ceil(x)",
        "    elif kind == \"trunc\":",
        "        n = math.trunc(x)",
        "    else:",
        "        n = round(x)",
        "    return max(-9223372036854775808, min(n, 9223372036854775807))",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_fround_float_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_fround_float(x, kind):",
        "    import math",
        "    if x != x or math.isinf(x):",
        "        return x",
        "    if kind == \"floor\":",
        "        r = float(math.floor(x))",
        "    elif kind == \"ceil\":",
        "        r = float(math.ceil(x))",
        "    elif kind == \"trunc\":",
        "        r = float(math.trunc(x))",
        "    else:",
        "        r = float(round(x))",
        "    return math.copysign(r, x) if r == 0.0 else r",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_fround_trap_helper(writer: &mut CodeWriter) {
    let msg = radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE;
    for line in [
        "def _faber_fround_trap(x, kind):",
        "    import math",
        "    if x != x or math.isinf(x):",
        &format!("        raise FaberTrap(\"{msg}\")"),
        "    if kind == \"floor\":",
        "        n = math.floor(x)",
        "    elif kind == \"ceil\":",
        "        n = math.ceil(x)",
        "    elif kind == \"trunc\":",
        "        n = math.trunc(x)",
        "    else:",
        "        n = round(x)",
        "    if n < -9223372036854775808 or n > 9223372036854775807:",
        &format!("        raise FaberTrap(\"{msg}\")"),
        "    return n",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_fround_checked_helper(writer: &mut CodeWriter) {
    let msg = radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE;
    for line in [
        "def _faber_fround_checked(x, kind):",
        "    import math",
        "    if x != x or math.isinf(x):",
        &format!("        raise FaberError(\"{msg}\")"),
        "    if kind == \"floor\":",
        "        n = math.floor(x)",
        "    elif kind == \"ceil\":",
        "        n = math.ceil(x)",
        "    elif kind == \"trunc\":",
        "        n = math.trunc(x)",
        "    else:",
        "        n = round(x)",
        "    if n < -9223372036854775808 or n > 9223372036854775807:",
        &format!("        raise FaberError(\"{msg}\")"),
        "    return n",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_fclass_helpers(writer: &mut CodeWriter) {
    for line in [
        "def _faber_ffinite(x):",
        "    import math",
        "    return math.isfinite(x)",
        "",
        "def _faber_finfinite(x):",
        "    import math",
        "    return math.isinf(x)",
        "",
        "def _faber_fnan(x):",
        "    import math",
        "    return math.isnan(x)",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_fsign_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_fsign(x):",
        "    import math",
        "    return x if x != x else math.copysign(1.0, x)",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_isign_helper(writer: &mut CodeWriter) {
    for line in ["def _faber_isign(x):", "    return (x > 0) - (x < 0)"] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_readall_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_readall():",
        "    text = __import__(\"sys\").stdin.read()",
        "    return text if text != \"\" else None",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_opt_index_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_opt_index(obj, key):",
        "    if isinstance(obj, dict):",
        "        return obj.get(key)",
        "    if isinstance(key, int) and 0 <= key < len(obj):",
        "        return obj[key]",
        "    return None",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_valor_int_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_valor_int(x, bounded):",
        "    if not isinstance(x, int) or isinstance(x, bool):",
        "        return False",
        "    return not bounded or -(1 << 63) <= x < (1 << 63)",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_lockstep_helper(writer: &mut CodeWriter) {
    writer.writeln("def _faber_lockstep_length(source):");
    writer.writeln("    if isinstance(source, range):");
    writer.writeln("        if source.step > 0:");
    writer.writeln(
        "            return max(0, (source.stop - source.start + source.step - 1) // source.step)",
    );
    writer.writeln("        step = -source.step");
    writer.writeln("        return max(0, (source.start - source.stop + step - 1) // step)");
    writer.writeln("    return len(source)");
    writer.writeln("def _faber_lockstep(*sources):");
    writer.writeln("    if any(_faber_lockstep_length(source) != _faber_lockstep_length(sources[0]) for source in sources[1:]):");
    writer.writeln(&format!(
        "        raise FaberTrap(\"iteration sources must have equal length\", {})",
        crate::trap::program_logic_class()
    ));
    writer.writeln("    return zip(*sources, strict=True)");
    writer.newline();
}

fn write_counted_range_helper(writer: &mut CodeWriter) {
    let raise = format!(
        "        raise FaberTrap(\"range step must be positive\", {})",
        crate::trap::program_logic_class()
    );
    for line in [
        "def _faber_range(lo, hi, step, inclusive, descending):",
        "    if step <= 0:",
        raise.as_str(),
        "    if descending:",
        "        return range(hi if inclusive else hi - 1, lo - 1, -step)",
        "    return range(lo, hi + 1 if inclusive else hi, step)",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_or_default_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_or(body, default):",
        "    try:",
        "        return body()",
        "    except FaberError:",
        "        return default()",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_fmin_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_fmin(a, b):",
        "    import math",
        "    if a != a or b != b:",
        "        return a + b",
        "    return a if a < b or (a == b and math.copysign(1.0, a) < 0) else b",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_fmax_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_fmax(a, b):",
        "    import math",
        "    if a != a or b != b:",
        "        return a + b",
        "    return a if a > b or (a == b and math.copysign(1.0, a) > 0) else b",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_nonnull_helper(writer: &mut CodeWriter) {
    // The runner traps a `!` unwrap of `nihil` with "unwrap of none"; the
    // `FaberTrap` carrier gives it the shared `error: ` line and the
    // program-logic exit class, outside `cape`.
    let raise = format!(
        "        raise FaberTrap(\"unwrap of none\", {})",
        crate::trap::program_logic_class()
    );
    for line in [
        "def _faber_nonnull(x):",
        "    if x is None:",
        raise.as_str(),
        "    return x",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_fuzzy_f32_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_fuzzy_f32(x):",
        "    import struct",
        "    try:",
        "        return struct.unpack(\"f\", struct.pack(\"f\", x))[0]",
        "    except OverflowError:",
        "        return float(\"inf\") if x > 0 else float(\"-inf\")",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

struct HelperFinder<'c, 'a> {
    codegen: &'c PythonCodegen<'a>,
    helpers: Helpers,
}
impl HelperFinder<'_, '_> {
    /// Whether a pattern tests for an integer tag of a `valor`.
    fn pattern_tests_integer(&self, pattern: &radix_hir::HirPattern) -> bool {
        use radix_hir::HirPattern;
        match pattern {
            HirPattern::TypeTest { ty, .. } => matches!(
                crate::arith::peel_type(self.codegen, *ty),
                Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
            ),
            HirPattern::Or(alternatives) => {
                alternatives.iter().any(|p| self.pattern_tests_integer(p))
            }
            HirPattern::Alias(_, _, inner) => self.pattern_tests_integer(inner),
            HirPattern::Variant(_, subs) => subs.iter().any(|p| self.pattern_tests_integer(p)),
            _ => false,
        }
    }
}
impl HirVisitor for HelperFinder<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::MethodCall(recv, name, _, args, _) = &expr.kind
            && let Some(intr) =
                classify(self.codegen, self.codegen.resolve_symbol(*name), recv, args)
        {
            if matches!(intr, Intr::Round { .. }) {
                if round_result_is_float(self.codegen, expr.ty) {
                    self.helpers.fround_float = true;
                } else {
                    self.helpers.fround_trap = true;
                }
            } else {
                self.helpers.note(intr);
            }
            if intr == Intr::Approx && float_width(self.codegen, recv) == Some(FloatWidth::F32) {
                self.helpers.fuzzy_f32 = true;
            }
        }
        // The sink-into operator shares the sink method's rows, including the
        // capacity-checked append on a bounded list.
        if let HirExpressionKind::SinkInto { sink, .. } = &expr.kind
            && let Some(ty) = sink.ty
        {
            match crate::arith::peel_type(self.codegen, ty) {
                Type::Array(_) | Type::RangedArray { .. } => self.helpers.note(Intr::Append),
                Type::Set(_) => self.helpers.note(Intr::SetAdd),
                Type::BoundedArray { capacity, .. } => {
                    if matches!(
                        self.codegen.types.get_index(*capacity),
                        radix_types::IndexExpr::Literal(_)
                    ) {
                        self.helpers.note(Intr::AppendBounded { capacity: None });
                    }
                }
                _ => {}
            }
        }
        if matches!(
            &expr.kind,
            HirExpressionKind::OptionalChain(_, radix_hir::HirOptionalChainKind::Index(_))
        ) {
            self.helpers.opt_index = true;
        }
        if let HirExpressionKind::TypeCheck { ty, .. } = &expr.kind
            && matches!(
                crate::arith::peel_type(self.codegen, *ty),
                Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
            )
        {
            self.helpers.valor_int = true;
        }
        if let HirExpressionKind::Match { arms, .. } = &expr.kind
            && arms
                .iter()
                .any(|arm| arm.patterns.iter().any(|p| self.pattern_tests_integer(p)))
        {
            self.helpers.valor_int = true;
        }
        if matches!(&expr.kind, HirExpressionKind::CallDefault { .. }) {
            self.helpers.or_default = true;
        }
        // A failable `@ conversion` function route with a `⊥` default
        // lowers through the same `_faber_or` helper.
        if let HirExpressionKind::Conversion {
            route: Some(radix_hir::HirConversionRoute::Function { failable: true, .. }),
            recovery: Some(_),
            ..
        } = &expr.kind
        {
            self.helpers.or_default = true;
        }
        if matches!(&expr.kind, HirExpressionKind::ReadLine) {
            self.helpers.readall = true;
        }
        if matches!(&expr.kind, HirExpressionKind::ForRange { .. }) {
            self.helpers.counted_range = true;
        }
        if let HirExpressionKind::ForLockstep { sources, .. } = &expr.kind {
            self.helpers.lockstep = true;
            if sources
                .iter()
                .any(|source| matches!(source.kind, HirExpressionKind::Range { .. }))
            {
                self.helpers.counted_range = true;
            }
        }
        if let HirExpressionKind::Reduction {
            source, lockstep, ..
        } = &expr.kind
            && matches!(source.kind, HirExpressionKind::Range { .. })
        {
            self.helpers.counted_range = true;
            if !lockstep.is_empty() {
                self.helpers.lockstep = true;
            }
        }
        if let HirExpressionKind::For { mode, iter, .. } = &expr.kind
            && *mode == radix_hir::HirForMode::Range
            && matches!(iter.kind, HirExpressionKind::Range { .. })
        {
            self.helpers.counted_range = true;
        }
        if matches!(
            &expr.kind,
            HirExpressionKind::Binary(HirBinOp::Between | HirBinOp::NotBetween, _, rhs)
                if crate::expr::membership_float_elements(self.codegen, rhs)
        ) || matches!(
            &expr.kind,
            HirExpressionKind::Binary(HirBinOp::Contains | HirBinOp::NotContains, lhs, _)
                if crate::expr::membership_float_elements(self.codegen, lhs)
        ) {
            self.helpers.contains = true;
        }
        if let HirExpressionKind::Index(recv, index) = &expr.kind
            && crate::expr::index_needs_guard(self.codegen, recv, index)
        {
            self.helpers.idx = true;
        }
        if matches!(&expr.kind, HirExpressionKind::NonNull(..)) {
            self.helpers.nonnull = true;
        }
        if let HirExpressionKind::Binary(HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq, lhs, rhs) =
            &expr.kind
            && [lhs, rhs]
                .iter()
                .any(|operand| float_width(self.codegen, operand) == Some(FloatWidth::F32))
        {
            self.helpers.fuzzy_f32 = true;
        }
        walk_expr(self, expr);
    }
}

fn write_is_empty_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(len(");
    generate_expr(codegen, recv, writer)?;
    writer.write(") == 0)");
    Ok(())
}

fn write_map_delete_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(");
    generate_expr(codegen, recv, writer)?;
    writer.write(".pop(");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(", _faber_missing) is not _faber_missing)");
    Ok(())
}

fn write_map_put_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_expr(codegen, recv, writer)?;
    writer.write("[");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write("] = ");
    generate_expr(codegen, &args[1].expr, writer)?;
    Ok(())
}

fn write_reduce_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("__import__(\"functools\").reduce(");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(", ");
    generate_expr(codegen, recv, writer)?;
    writer.write(", ");
    generate_expr(codegen, &args[1].expr, writer)?;
    writer.write(")");
    Ok(())
}

fn write_cumulate_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("list(__import__(\"itertools\").accumulate(");
    generate_expr(codegen, recv, writer)?;
    writer.write(", ");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(", initial=");
    generate_expr(codegen, &args[1].expr, writer)?;
    writer.write("))[1:]");
    Ok(())
}

fn write_sort_in_place_by_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_expr(codegen, recv, writer)?;
    writer.write(".sort(key=");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(")");
    Ok(())
}

fn write_sorted_by_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("sorted(");
    generate_expr(codegen, recv, writer)?;
    writer.write(", key=");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(")");
    Ok(())
}

fn write_map_keys_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("list(");
    generate_expr(codegen, recv, writer)?;
    writer.write(".keys())");
    Ok(())
}

fn write_map_values_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("list(");
    generate_expr(codegen, recv, writer)?;
    writer.write(".values())");
    Ok(())
}

fn write_sparse_length_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&sparse_length(codegen, recv)?.to_string());
    Ok(())
}

fn write_sparse_get_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let zero = sparse_zero(codegen, recv)?;
    writer.write("_faber_sparse_get(");
    generate_expr(codegen, recv, writer)?;
    writer.write(", ");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(&format!(", {zero})"));
    Ok(())
}

fn write_sparse_set_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let zero = sparse_zero(codegen, recv)?;
    let shape = match recv.ty.map(|ty| crate::arith::peel_type(codegen, ty)) {
        Some(Type::Sparse(_, shape)) => *shape,
        _ => {
            return Err(crate::error::unsupported(
                "sparsa",
                "sparse store on a non-sparse receiver",
            ));
        }
    };
    writer.write("_faber_sparse_set(");
    generate_expr(codegen, recv, writer)?;
    writer.write(", ");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(", ");
    generate_expr(codegen, &args[1].expr, writer)?;
    writer.write(&format!(", {zero}, "));
    crate::tensor::write_shape_literal(codegen, shape, writer)?;
    writer.write(")");
    Ok(())
}

fn write_added_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("([*");
    generate_expr(codegen, recv, writer)?;
    writer.write(", ");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write("])");
    Ok(())
}

fn write_contains_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    helper_call(codegen, "_faber_contains", recv, args, writer)
}

fn write_reversed_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_expr(codegen, recv, writer)?;
    writer.write("[::-1]");
    Ok(())
}

fn write_arg_ext_value(
    codegen: &PythonCodegen<'_>,
    largest: bool,
    recv: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("_faber_argext(");
    generate_expr(codegen, recv, writer)?;
    writer.write(if largest { ", True)" } else { ", False)" });
    Ok(())
}

fn write_integer_sign_value(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("_faber_isign(");
    generate_expr(codegen, recv, writer)?;
    writer.write(")");
    Ok(())
}

fn round_result_is_float(
    codegen: &PythonCodegen<'_>,
    result_ty: Option<radix_types::TypeId>,
) -> bool {
    result_ty.is_some_and(|ty| {
        matches!(
            crate::arith::peel_type(codegen, ty),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        )
    })
}

fn write_round_value(
    codegen: &PythonCodegen<'_>,
    rounding: Rounding,
    result_ty: Option<radix_types::TypeId>,
    recv: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(if round_result_is_float(codegen, result_ty) {
        "_faber_fround_float("
    } else {
        "_faber_fround_trap("
    });
    generate_expr(codegen, recv, writer)?;
    writer.write(", ");
    writer.write(rounding.tag());
    writer.write(")");
    Ok(())
}

#[test]
fn counted_range_direction_and_step() {
    let mut writer = CodeWriter::new();
    write_counted_range_helper(&mut writer);
    writer.write(
        r#"
class FaberTrap(Exception): pass
assert list(_faber_range(1, 6, 2, False, False)) == [1, 3, 5]
assert list(_faber_range(1, 6, 2, False, True)) == [5, 3, 1]
assert list(_faber_range(1, 6, 2, True, True)) == [6, 4, 2]
for reverse in (False, True):
    assert not _faber_range(4, 1, 1, True, reverse)
    assert not _faber_range(4, 4, 1, False, reverse)
    for edge in (-2**63, 2**63 - 1):
        assert list(_faber_range(edge, edge, 2, True, reverse)) == [edge]
    for step in (0, -1):
        try:
            _faber_range(4, 1, step, False, reverse)
        except FaberTrap as error:
            assert error.args[0] == "range step must be positive"
        else:
            raise AssertionError("invalid step accepted")
"#,
    );
    assert!(
        std::process::Command::new("python3")
            .args(["-c", &writer.finish()])
            .status()
            .unwrap()
            .success()
    );
}
