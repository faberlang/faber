//! Explicit numeric conversions: `↦` and `↤` (d11-6 §3, rulings 17 and 24).
//!
//! Python integers are exact, so a conversion is a policy applied to the
//! exact source integer, following the MIR runner (`conversio/scalar.rs`):
//! a trapping integer target range-checks (failure goes to the `⊥` recovery
//! or raises `FaberError`, which `cape` catches); `wrapping<W>` reduces and
//! `saturating<W>` clamps and neither can fail; a float source truncates
//! toward zero and saturates (NaN is 0); a decimal source first rounds
//! half-even to an integer. Other conversion targets stay rejected apart
//! from same-element tensor↔sparsa bridges and the cross-collection rows
//! `lista<T> ↦ copia<T>` (the `set` carrier, deduplicating on construction)
//! and `copia<T> ↦ lista<T>` (a snapshot of the carrier).
//!
//! The unbounded integer `inf` (inf-delivery ruling 40) is Python's own `int`:
//! a conversion into it is exact (a float truncates and fails on NaN and
//! infinity, a decimal rounds half-even, text parses any length at an
//! optional radix), and the rows out of it are the bounded rows applied to
//! the exact value, with `↦ float` rounding to nearest-even and going
//! infinite beyond the float range.
//!
//! A `valor` is Python's own object (a scalar boxes as itself), so `value ↦
//! inf` takes a payload that is exactly an `int` and fails, like the runner,
//! on anything else (a float, text, a `bivalens`, `nihil`).

use crate::PythonCodegen;
use crate::error::{not_yet, unsupported};
use crate::expr::generate_expr;
use crate::types::is_fractus;
use radix_codegen_shared::decimal::decimal_expr_width;
use radix_codegen_shared::names::DisplayTokens;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    HirArrayElement, HirConversionTarget, HirExpression, HirExpressionKind, HirLiteral, HirModule,
};
use radix_types::numeric_width::{NumericWidth, numerus_integer_width};
use radix_types::{Primitive, Type, TypeId};

#[derive(Clone, Copy)]
enum Source {
    Int,
    Float,
    /// A decimal, evaluated exactly (D11.7).
    Decimal,
    /// A `bivalens`; numeric rows read it as 0 or 1, while text renders it as
    /// a word.
    Bool,
    /// `textus`/`ascii`; numeric and boolean rows parse it, `regex` compiles
    /// it, and `littera` checks for one scalar. Other rows box or resize it.
    Text,
    /// A `valor`; `↦ inf` unboxes only an exact integer payload.
    Valor,
    /// The `nihil` value; only `↦ valor` boxes it.
    Nil,
    /// A `littera`; text preserves it, a bare integer row parses its digit,
    /// and `via code` reads its code point.
    Littera,
}

#[derive(Clone, Copy)]
enum Dest {
    Trapping(i128, i128),
    Wrapping(i128, i128),
    Saturating(i128, i128),
    /// The bare float of the target's width.
    Float(NumericWidth),
    /// `↦ trapping<W>`: the conversion into the bare float of the cell's
    /// width, checked once on its result (N7e D1, D3).
    TrappingFloat(NumericWidth),
    /// `↦ saturating<W>`: the conversion into the bare float of the cell's
    /// width, clamped once on its result; a NaN raises (N7e, policy-float).
    SaturatingFloat(NumericWidth),
    /// A `d64` slot: the exact value rounds half-even to scale 8.
    Decimal,
    /// `↦ textus`: the value's display text.
    Text,
    /// `↦ inf`: no bound to check.
    Unbounded,
    /// `↦ valor` on a scalar: the carrier is the value itself.
    Valor,
    /// `inf ↦ ascii<N> via hex|bin|oct`: zero-padded digits in `N` places.
    AsciiPack(u128),
    /// `ascii<N> ↦ ascii<M>`: copy the text into capacity `M` (D7), failing
    /// closed when the source has more characters than `M`.
    AsciiResize(u128),
    /// `textus ↦ regex`: validate and compile the pattern; failable.
    Regex,
    /// `numerus ↦ littera via code`: the one-scalar text of a code point.
    Littera,
    /// `↦ bivalens`: scalar truthiness; a falsy source takes the `⊥` recovery.
    Bool,
}

struct Plan {
    source: Source,
    dest: Dest,
    /// The `via hex|bin|oct` radix, when authored.
    radix: Option<u32>,
    /// The `via floor|ceil|half_even|trunc` rounding, when authored (need
    /// ea7cfde1).
    rounding: Option<Rounding>,
    /// The `via code` hint on a `littera` row: read or build a code point
    /// instead of the decimal-digit rule (D10.6).
    code: bool,
}

/// The rounding a float or decimal takes into an integer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rounding {
    Floor,
    Ceil,
    HalfEven,
    Trunc,
}

impl Rounding {
    /// The mode word `_faber_float_int` reads.
    pub(crate) fn mode(self) -> &'static str {
        match self {
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::HalfEven => "halfeven",
            Self::Trunc => "trunc",
        }
    }
}

/// The authored `via floor|ceil|half_even|trunc` rounding, if any.
pub(crate) fn rounding_hint(
    codegen: &PythonCodegen<'_>,
    params: &[radix_lexer::Symbol],
) -> Option<Rounding> {
    params
        .iter()
        .find_map(|param| match codegen.resolve_symbol(*param) {
            "floor" => Some(Rounding::Floor),
            "ceil" => Some(Rounding::Ceil),
            "half_even" => Some(Rounding::HalfEven),
            "trunc" => Some(Rounding::Trunc),
            _ => None,
        })
}

/// Whether `via code` (the code-point hint) is authored.
fn code_hint(codegen: &PythonCodegen<'_>, params: &[radix_lexer::Symbol]) -> bool {
    params
        .iter()
        .any(|param| radix_types::is_code_point_hint(codegen.resolve_symbol(*param)))
}

/// The radix of a `via hex|bin|oct` parameter list.
fn radix_param(codegen: &PythonCodegen<'_>, params: &[radix_lexer::Symbol]) -> Option<u32> {
    params
        .iter()
        .find_map(|param| match codegen.resolve_symbol(*param) {
            "hex" => Some(16),
            "bin" => Some(2),
            "oct" => Some(8),
            _ => None,
        })
}

pub(crate) fn is_int_source(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    match expr.ty {
        Some(ty) => {
            numerus_integer_width(codegen.types, ty).is_some()
                || matches!(
                    codegen.types.get(ty),
                    Type::ModularWord(_) | Type::SaturatingWord(_)
                )
        }
        None => matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_))),
    }
}

fn dest_of(codegen: &PythonCodegen<'_>, target: TypeId) -> Option<Dest> {
    if let Some(width) = numerus_integer_width(codegen.types, target) {
        if width.is_unbounded() {
            return Some(Dest::Unbounded);
        }
        let (lo, hi) = width.integer_range()?;
        return Some(Dest::Trapping(lo, hi));
    }
    match codegen.types.get(target) {
        Type::BoundedAscii { capacity } => match codegen.types.get_index(*capacity) {
            radix_types::IndexExpr::Literal(width) => Some(Dest::AsciiPack(u128::from(*width))),
            _ => None,
        },
        Type::ModularWord(width) => width.integer_range().map(|(lo, hi)| Dest::Wrapping(lo, hi)),
        Type::SaturatingWord(width) => width
            .integer_range()
            .map(|(lo, hi)| Dest::Saturating(lo, hi)),
        Type::SizedNumeric(radix_types::Primitive::Int, width) if width.is_decimal() => {
            Some(Dest::Decimal)
        }
        // A bare `ascii` value is its bytes; a `numerus` renders as its digits,
        // the same row `↦ string` takes.
        Type::Primitive(Primitive::String | Primitive::Ascii) => Some(Dest::Text),
        Type::BoundedString { capacity }
            if matches!(
                codegen.types.get_index(*capacity),
                radix_types::IndexExpr::Literal(1)
            ) =>
        {
            Some(Dest::Littera)
        }
        Type::Primitive(Primitive::Value) => Some(Dest::Valor),
        Type::Primitive(Primitive::Regex) => Some(Dest::Regex),
        Type::Primitive(Primitive::Bool) => Some(Dest::Bool),
        // N7e: a `saturating` cell converts to the bare float of its width,
        // clamped once on the result; a `trapping` cell checks the result of
        // the same conversion.
        Type::PolicyFloat(radix_types::FloatPolicy::Trapping, width) => {
            Some(Dest::TrappingFloat(*width))
        }
        Type::PolicyFloat(radix_types::FloatPolicy::Saturating, width) => {
            Some(Dest::SaturatingFloat(*width))
        }
        _ if is_fractus(codegen, target) => Some(Dest::Float(dest_float_width(codegen, target))),
        _ => None,
    }
}

/// The float width of a float target: bare `fractus` is `f64`; a sized
/// float or a cell keeps its width (`peel_type` reads a cell as its width).
fn dest_float_width(codegen: &PythonCodegen<'_>, target: TypeId) -> NumericWidth {
    match crate::arith::peel_type(codegen, target) {
        Type::SizedNumeric(Primitive::Float, width) => *width,
        _ => NumericWidth::F64,
    }
}

pub(crate) fn is_text_source(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(crate::arith::peel(codegen, ty)),
            Type::Primitive(Primitive::String | Primitive::Ascii)
        )
    })
}

pub(crate) fn is_valor_source(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(crate::arith::peel(codegen, ty)),
            Type::Primitive(Primitive::Value | Primitive::Json)
        )
    })
}

fn is_littera_source(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(crate::arith::peel(codegen, ty)),
            Type::BoundedString { capacity } | Type::BoundedAscii { capacity }
                if matches!(
                    codegen.types.get_index(*capacity),
                    radix_types::IndexExpr::Literal(1)
                )
        )
    })
}

fn is_bounded_ascii_source(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(crate::arith::peel(codegen, ty)),
            Type::BoundedAscii { .. }
        )
    })
}

fn is_nil_source(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Nil))
        || expr.ty.is_some_and(|ty| {
            matches!(
                codegen.types.get(crate::arith::peel(codegen, ty)),
                Type::Primitive(Primitive::None)
            )
        })
}

fn plan(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    target: TypeId,
    radix: Option<u32>,
    code: bool,
) -> Option<Plan> {
    let dest = match dest_of(codegen, target)? {
        // The same `ascii<M>` target is a digit pack from an integer and a
        // resize from another bounded ascii; the source chooses the row.
        Dest::AsciiPack(width) if is_bounded_ascii_source(codegen, expr) => {
            Dest::AsciiResize(width)
        }
        Dest::AsciiPack(1) if code || is_text_source(codegen, expr) => Dest::Littera,
        other => other,
    };
    let source = if matches!(dest, Dest::AsciiResize(_)) {
        Source::Text
    } else if matches!(dest, Dest::Unbounded | Dest::Valor) && is_valor_source(codegen, expr) {
        Source::Valor
    } else if matches!(
        dest,
        Dest::Unbounded
            | Dest::Valor
            | Dest::Regex
            | Dest::Trapping(..)
            | Dest::Float(_)
            | Dest::SaturatingFloat(_)
            | Dest::Decimal
            | Dest::Bool
            | Dest::Littera
    ) && is_text_source(codegen, expr)
    {
        Source::Text
    } else if decimal_expr_width(expr, codegen.types).is_some() {
        Source::Decimal
    } else if is_int_source(codegen, expr) {
        Source::Int
    } else if expr.ty.is_some_and(|ty| is_fractus(codegen, ty)) {
        Source::Float
    } else if expr.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(crate::arith::peel(codegen, ty)),
            Type::Primitive(Primitive::Bool)
        )
    }) {
        Source::Bool
    } else if is_nil_source(codegen, expr) {
        Source::Nil
    } else if is_littera_source(codegen, expr) {
        Source::Littera
    } else {
        return None;
    };
    let admitted = match (source, dest) {
        // The pattern text is the only source of a `regex`.
        (source, Dest::Regex) => matches!(source, Source::Text),
        // An ascii resize copies text and takes no radix of its own.
        (Source::Text, Dest::AsciiResize(_)) => radix.is_none(),
        // A bare `littera` target takes an integer's decimal digit or a
        // one-scalar text; `via code` reads an integer as a code point. Any
        // other source cannot build a `littera`.
        (source, Dest::Littera) => match source {
            Source::Int => true,
            Source::Text => !code,
            _ => false,
        },
        // The runner has no float-to-word policy input, a decimal has no
        // `valor` carrier here, and neither a `valor` nor a `nil` is a
        // truthiness read.
        (Source::Float, Dest::Wrapping(..) | Dest::Saturating(..))
        | (Source::Decimal, Dest::Valor)
        | (Source::Valor | Source::Nil, Dest::Bool) => false,
        // A `bivalens` is read as 0 or 1 by the numeric rows; it never joins
        // a decimal, a pack, a regex or a code point.
        (Source::Bool, dest) => matches!(
            dest,
            Dest::Text
                | Dest::Valor
                | Dest::Bool
                | Dest::Trapping(..)
                | Dest::Wrapping(..)
                | Dest::Saturating(..)
                | Dest::Float(_)
                | Dest::TrappingFloat(_)
                | Dest::SaturatingFloat(_)
                | Dest::Unbounded
        ),
        // Text parses into a bounded integer or a float; no other row.
        (Source::Text, dest) => {
            matches!(
                dest,
                Dest::Valor
                    | Dest::Unbounded
                    | Dest::Trapping(..)
                    | Dest::Float(_)
                    | Dest::SaturatingFloat(_)
                    | Dest::Decimal
                    | Dest::Bool
            ) && (radix.is_none() || matches!(dest, Dest::Unbounded | Dest::Trapping(..)))
        }
        (Source::Nil, dest) => matches!(dest, Dest::Valor),
        (Source::Valor, _) => radix.is_none(),
        // An ascii pack is an integer rendered at an authored radix; the
        // helper owns the negative and width-overflow failures.
        (_, Dest::AsciiPack(_)) => radix.is_some() && matches!(source, Source::Int),
        _ => true,
    };
    admitted.then_some(Plan {
        source,
        dest,
        radix,
        rounding: None,
        code,
    })
}

/// Whether the authored `via` parameters are ones this plan reads: a radix
/// for text into `inf` or an `inf` into an ascii pack, nothing otherwise.
fn params_admitted(codegen: &PythonCodegen<'_>, params: &[radix_lexer::Symbol]) -> bool {
    params.is_empty()
        || radix_param(codegen, params).is_some()
        || code_hint(codegen, params)
        || rounding_hint(codegen, params).is_some()
}

/// An `ascii<size _>` target leaves its capacity as an inference hole on the
/// conversion node; the resolved expression type carries the literal the
/// surrounding binding or parameter fixed (`AsciiN<2>` in the siblings), so a
/// hole reads its capacity from there when one is present.
fn resolved_ascii_hole(
    codegen: &PythonCodegen<'_>,
    target: radix_types::TypeId,
    resolved: Option<radix_types::TypeId>,
) -> radix_types::TypeId {
    let has_literal = |ty: radix_types::TypeId| {
        matches!(
            codegen.types.get(ty),
            Type::BoundedAscii { capacity }
                if matches!(
                    codegen.types.get_index(*capacity),
                    radix_types::IndexExpr::Literal(_)
                )
        )
    };
    let is_hole =
        !has_literal(target) && matches!(codegen.types.get(target), Type::BoundedAscii { .. });
    match resolved {
        Some(ty) if is_hole && has_literal(ty) => ty,
        _ => target,
    }
}

/// The plan for an authored `↦` node this backend lowers, if any.
fn as_conversion<'e>(
    codegen: &PythonCodegen<'_>,
    expr: &'e HirExpression,
) -> Option<(&'e HirExpression, Plan, Option<&'e HirExpression>)> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        recovery,
        route: None,
        implicit: None,
    } = &expr.kind
    else {
        return None;
    };
    if !params_admitted(codegen, params) {
        return None;
    }
    let radix = radix_param(codegen, params);
    let dest_ty = resolved_ascii_hole(codegen, *target, expr.ty);
    let mut plan = plan(codegen, source, dest_ty, radix, code_hint(codegen, params))?;
    plan.rounding = rounding_hint(codegen, params);
    // A radix only means something to the two `inf` text rows.
    let radix_row = matches!(plan.dest, Dest::AsciiPack(_) | Dest::Unbounded)
        || (matches!(plan.dest, Dest::Trapping(..)) && matches!(plan.source, Source::Text));
    if radix.is_some() && !radix_row {
        return None;
    }
    Some((source, plan, recovery.as_deref()))
}

/// The built-in `ordo` row of a conversion node (D9.4), when one was
/// selected: the source, the row direction, the members in declaration
/// order, and the `⊥` recovery.
fn ordo_row(
    expr: &HirExpression,
) -> Option<(
    &HirExpression,
    radix_hir::HirEnumConversionRow,
    &[radix_hir::HirEnumConversionMember],
    Option<&HirExpression>,
)> {
    let HirExpressionKind::Conversion {
        source,
        route: Some(radix_hir::HirConversionRoute::Enum { row, members }),
        recovery,
        ..
    } = &expr.kind
    else {
        return None;
    };
    Some((source, *row, members, recovery.as_deref()))
}

/// The registered `@ conversion` function route of a conversion node (D9.3),
/// when one was selected: the source, the function, its failability, and the
/// `⊥` recovery.
fn function_route(
    expr: &HirExpression,
) -> Option<(
    &HirExpression,
    radix_hir::DefId,
    bool,
    Option<&HirExpression>,
)> {
    let HirExpressionKind::Conversion {
        source,
        route: Some(radix_hir::HirConversionRoute::Function { def_id, failable }),
        recovery,
        ..
    } = &expr.kind
    else {
        return None;
    };
    Some((source, *def_id, *failable, recovery.as_deref()))
}

/// Emit a registered `@ conversion` route through the ordinary call path; a
/// failable function with a `⊥` default recovers through `_faber_or`.
fn write_function_route(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    source: &HirExpression,
    def_id: radix_hir::DefId,
    failable: bool,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let call = radix_hir::HirConversionRoute::function_call(def_id, source, expr);
    if failable && let Some(recovery) = recovery {
        writer.write("_faber_or(lambda: ");
        generate_expr(codegen, &call, writer)?;
        writer.write(", lambda: ");
        generate_expr(codegen, recovery, writer)?;
        writer.write(")");
    } else {
        generate_expr(codegen, &call, writer)?;
    }
    Ok(())
}

/// Emit an `ordo` row: the member's discriminant or name, or the first
/// member with a number.
fn write_ordo_row(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    row: radix_hir::HirEnumConversionRow,
    members: &[radix_hir::HirEnumConversionMember],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match row {
        radix_hir::HirEnumConversionRow::ToInt => {
            let mut table = Vec::with_capacity(members.len());
            for member in members {
                if let Some(value) = member.value {
                    table.push(format!(
                        "({}, {value})",
                        codegen.resolve_def(member.variant)?
                    ));
                }
            }
            writer.write("_faber_ordo_value(");
            write_source(codegen, source, writer)?;
            writer.write(&format!(", ({},))", table.join(", ")));
        }
        radix_hir::HirEnumConversionRow::ToString => {
            let mut table = Vec::with_capacity(members.len());
            for member in members {
                table.push(format!(
                    "({}, {})",
                    codegen.resolve_def(member.variant)?,
                    crate::expr::python_string(codegen.resolve_symbol(member.name))
                ));
            }
            writer.write("_faber_ordo_name(");
            write_source(codegen, source, writer)?;
            writer.write(&format!(", ({},))", table.join(", ")));
        }
        radix_hir::HirEnumConversionRow::FromInt => {
            // The first member with a number wins; a member an earlier one
            // already covers is never selected (`value` is `None`).
            let mut table = Vec::with_capacity(members.len());
            for member in members {
                if let Some(value) = member.value {
                    table.push(format!(
                        "({value}, {})",
                        codegen.resolve_def(member.variant)?
                    ));
                }
            }
            writer.write("_faber_ordo_member(");
            write_source(codegen, source, writer)?;
            writer.write(&format!(", ({},), ", table.join(", ")));
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
        }
    }
    Ok(())
}

type AssignParts<'e> = (
    &'e HirExpression,
    &'e HirExpression,
    Plan,
    Option<&'e HirExpression>,
);

/// A cross-collection `↦` row this backend lowers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CollectionConversio {
    /// `lista<T> ↦ copia<T>`: build the Python `set` carrier, deduplicating.
    ListToSet,
    /// `lista<T, size N> ↦ lista<T>`: snapshot a bounded list as an unbounded list.
    BoundedListToList,
    /// `copia<T> ↦ lista<T>`: snapshot the carrier as a Python `list`.
    SetToList,
    /// `tabula<K, V> ↦ lista<K>`: the keys, in insertion order.
    MapKeys,
    /// `tabula<K, V> ↦ lista<V>`: the values, in insertion order.
    MapValues,
    /// Consume a synchronous cursor into a fresh list.
    CursorToList,
}

/// The element-wise coercion of `ignotum ↦ lista<T>`: the explicit trust
/// transfer at an import boundary. The foreign carrier is iterated and each
/// element coerced with the builtin of the target cell. Only the bare scalar
/// cells are admitted: a sized numeric element carries a width constraint this
/// loop cannot enforce, so those families (and every other structural target)
/// stay fail-closed.
fn import_transfer<'e>(
    codegen: &PythonCodegen<'_>,
    expr: &'e HirExpression,
) -> Option<(&'e HirExpression, &'static str)> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        route: None,
        implicit: None,
        ..
    } = &expr.kind
    else {
        return None;
    };
    if !params.is_empty() {
        return None;
    }
    let source_ty = crate::arith::peel(codegen, source.ty?);
    if !matches!(
        codegen.types.get(source_ty),
        Type::Primitive(Primitive::Unknown)
    ) {
        return None;
    }
    let Type::Array(element) = codegen.types.get(crate::arith::peel(codegen, *target)) else {
        return None;
    };
    let element = crate::arith::peel(codegen, *element);
    let coerce = match codegen.types.get(element) {
        Type::Primitive(Primitive::Int) => "int",
        Type::Primitive(Primitive::Float) => "float",
        Type::Primitive(Primitive::String) => "str",
        Type::Primitive(Primitive::Bool) => "bool",
        _ => return None,
    };
    Some((source, coerce))
}

/// `[<coerce>(_v) for _v in (<source>)]`.
fn write_import_transfer(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    coerce: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("[");
    writer.write(coerce);
    writer.write("(_v) for _v in (");
    generate_expr(codegen, source, writer)?;
    writer.write(")]");
    Ok(())
}

/// The collection conversion of an authored `↦` node, if any. `copia`
/// iteration order is language-unspecified (runner `shuffle.rs`), so the
/// `set` carrier is the faithful floor: the list row dedupes on construction
/// and the set row snapshots it.
fn collection_conversio<'e>(
    codegen: &PythonCodegen<'_>,
    expr: &'e HirExpression,
) -> Option<(&'e HirExpression, CollectionConversio)> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        recovery,
        route: None,
        implicit: None,
    } = &expr.kind
    else {
        return None;
    };
    if !params.is_empty() || recovery.is_some() {
        return None;
    }
    let source_ty = source.ty.map(|ty| crate::arith::peel(codegen, ty));
    let source_is_lista = source_ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(ty),
            Type::Array(_) | Type::BoundedArray { .. }
        )
    });
    let source_is_copia = source_ty.is_some_and(|ty| matches!(codegen.types.get(ty), Type::Set(_)));
    // A synchronous cursor is consumed when converted to an array. Match the
    // element types explicitly so this route cannot erase a carrier change.
    if let Some(source_ty) = source_ty
        && let Type::Cursor(source_element) = codegen.types.get(source_ty)
        && let Type::Array(target_element) = codegen.types.get(crate::arith::peel(codegen, *target))
        && codegen.types.equals(
            crate::arith::peel(codegen, *source_element),
            crate::arith::peel(codegen, *target_element),
        )
    {
        return Some((source, CollectionConversio::CursorToList));
    }
    if let Some(ty) = source_ty
        && let Type::BoundedArray {
            element: source_element,
            ..
        } = codegen.types.get(ty)
        && let Type::Array(target_element) = codegen.types.get(crate::arith::peel(codegen, *target))
        && codegen.types.equals(
            crate::arith::peel(codegen, *source_element),
            crate::arith::peel(codegen, *target_element),
        )
    {
        return Some((source, CollectionConversio::BoundedListToList));
    }
    // A `tabula` reads as the list of its keys when the element type is the
    // key type, else as the list of its values (the runner's choice).
    if let Some(ty) = source_ty
        && let Type::Map(key, value) = codegen.types.get(ty)
        && let Type::Array(element) | Type::BoundedArray { element, .. } =
            codegen.types.get(crate::arith::peel(codegen, *target))
    {
        let element = crate::arith::peel(codegen, *element);
        if codegen
            .types
            .equals(crate::arith::peel(codegen, *key), element)
        {
            return Some((source, CollectionConversio::MapKeys));
        }
        if codegen
            .types
            .equals(crate::arith::peel(codegen, *value), element)
        {
            return Some((source, CollectionConversio::MapValues));
        }
    }
    match (
        source_is_lista,
        source_is_copia,
        codegen.types.get(crate::arith::peel(codegen, *target)),
    ) {
        (true, _, Type::Set(_)) => Some((source, CollectionConversio::ListToSet)),
        (_, true, Type::Array(_) | Type::BoundedArray { .. }) => {
            Some((source, CollectionConversio::SetToList))
        }
        _ => None,
    }
}

/// `lista<T> ↦ lista<T, magnitudo N>` (or `copia<T> ↦ lista<T, magnitudo N>`): the store-time
/// capacity check. The runner materializes the source to a list, keeps it
/// when its length is within the target capacity, and otherwise takes the
/// `⊥` recovery or fails.
struct BoundedListConversio<'e> {
    source: &'e HirExpression,
    capacity: u64,
    /// The source is a `copia`: materialize it as a list before the check.
    materialize: bool,
    recovery: Option<&'e HirExpression>,
}

/// The literal capacity of a bounded-list target and whether the source
/// must materialize as a list first (`copia`), or `None` for any other row.
fn bounded_list_target(
    codegen: &PythonCodegen<'_>,
    target: TypeId,
    source: &HirExpression,
) -> Option<(u64, bool)> {
    let Type::BoundedArray {
        element: target_element,
        capacity,
    } = codegen.types.get(crate::arith::peel(codegen, target))
    else {
        return None;
    };
    let radix_types::IndexExpr::Literal(capacity) = codegen.types.get_index(*capacity) else {
        return None;
    };
    let source_ty = crate::arith::peel(codegen, source.ty?);
    let (materialize, source_element) = match codegen.types.get(source_ty) {
        Type::Array(element) | Type::BoundedArray { element, .. } => (false, *element),
        // `copia` order is unspecified; the capacity check needs a list.
        Type::Set(element) => (true, *element),
        _ => return None,
    };
    // Only the identity element row is a pure capacity check; a different
    // element type is a per-element conversion this target does not lower.
    if !codegen.types.equals(
        crate::arith::peel(codegen, *target_element),
        crate::arith::peel(codegen, source_element),
    ) {
        return None;
    }
    Some((*capacity, materialize))
}

fn bounded_list_conversio<'e>(
    codegen: &PythonCodegen<'_>,
    expr: &'e HirExpression,
) -> Option<BoundedListConversio<'e>> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        recovery,
        route: None,
        implicit: None,
    } = &expr.kind
    else {
        return None;
    };
    if !params.is_empty() {
        return None;
    }
    let (capacity, materialize) = bounded_list_target(codegen, *target, source)?;
    Some(BoundedListConversio {
        source,
        capacity,
        materialize,
        recovery: recovery.as_deref(),
    })
}

/// A `↤` assignment into a bounded list, the same row at statement position.
struct BoundedListAssign<'e> {
    target: &'e HirExpression,
    source: &'e HirExpression,
    capacity: u64,
    materialize: bool,
    recovery: Option<&'e HirExpression>,
}

fn bounded_list_assign<'e>(
    codegen: &PythonCodegen<'_>,
    expr: &'e HirExpression,
) -> Option<BoundedListAssign<'e>> {
    let HirExpressionKind::ConversionAssign {
        target,
        source,
        recovery,
        ..
    } = &expr.kind
    else {
        return None;
    };
    let ty = expr.ty.or(target.ty)?;
    let (capacity, materialize) = bounded_list_target(codegen, ty, source)?;
    Some(BoundedListAssign {
        target,
        source,
        capacity,
        materialize,
        recovery: recovery.as_deref(),
    })
}

/// Write the checked source expression, materializing a `copia` as a list.
fn write_bounded_list_source(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    materialize: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if materialize {
        writer.write("list(");
    }
    write_source(codegen, source, writer)?;
    if materialize {
        writer.write(")");
    }
    Ok(())
}

fn write_bounded_list_conversion(
    codegen: &PythonCodegen<'_>,
    conversion: &BoundedListConversio<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("_faber_bounded_list(");
    write_bounded_list_source(codegen, conversion.source, conversion.materialize, writer)?;
    writer.write(&format!(", {}, ", conversion.capacity));
    write_recovery(codegen, conversion.recovery, writer)?;
    writer.write(")");
    Ok(())
}

fn as_conversion_assign<'e>(
    codegen: &PythonCodegen<'_>,
    expr: &'e HirExpression,
) -> Option<AssignParts<'e>> {
    let HirExpressionKind::ConversionAssign {
        target,
        source,
        recovery,
        params,
    } = &expr.kind
    else {
        return None;
    };
    let ty = expr.ty.or(target.ty)?;
    Some((
        target,
        source,
        plan(
            codegen,
            source,
            ty,
            radix_param(codegen, params),
            code_hint(codegen, params),
        )?,
        recovery.as_deref(),
    ))
}

/// The source of an authored `↦ textus` this backend lowers, if any.
pub(crate) fn text_source<'e>(
    codegen: &PythonCodegen<'_>,
    expr: &'e HirExpression,
) -> Option<&'e HirExpression> {
    as_conversion(codegen, expr)
        .filter(|(_, plan, _)| matches!(plan.dest, Dest::Text))
        .map(|(source, _, _)| source)
}

/// Which helpers the unit's conversions need.
#[derive(Default, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct ConvertUse {
    pub any: bool,
    pub narrow: bool,
    pub float_int: bool,
    pub float_dec: bool,
    /// An integer into `f32` (the single-rounding `_faber_i2f32`).
    pub i2f32: bool,
    /// A conversion into `f16`/`bf16` (the half-format slot rounding).
    half_round: bool,
    inf_float: bool,
    inf_text: bool,
    text_int: bool,
    text_float: bool,
    text_decimal: bool,
    /// `textus`/`ascii ↦ bivalens` parses the code locale's two words (Q-B4).
    text_bool: bool,
    /// `ascii<N> ↦ ascii<M>` copies into the target capacity (D7).
    ascii_resize: bool,
    /// `numerus ↦ littera` without `Code`: the decimal-digit rule.
    littera_digit: bool,
    /// `textus ↦ littera` without `Code`: the one-scalar rule.
    littera_scalar: bool,
    /// `littera ↦ numerus` without `Code`: parse the digit.
    littera_number: bool,
    inf_pack: bool,
    valor_inf: bool,
    float_cell: bool,
    /// A `saturating` float cell conversion (`_faber_fsaturate`).
    pub float_saturate: bool,
    littera: bool,
    /// A bounded-list capacity check (`_faber_bounded_list`).
    bounded_list: bool,
    /// The built-in `ordo` conversion rows (D9.4).
    ordo: bool,
}

impl ConvertUse {
    /// Whether any conversion helper can raise `FaberError`.
    pub(crate) fn raises_faber_error(self) -> bool {
        self.narrow
            || self.float_int
            || self.inf_float
            || self.inf_text
            || self.text_int
            || self.text_float
            || self.text_decimal
            || self.text_bool
            || self.ascii_resize
            || self.littera_digit
            || self.littera_scalar
            || self.littera_number
            || self.inf_pack
            || self.valor_inf
            || self.float_cell
            || self.littera
            || self.bounded_list
            || self.ordo
    }
}

/// Whether the plan converts an integer into a binary32: the one width whose
/// integer conversion must not detour through `f64` (that detour can land on
/// a tie the exact value is not on; `f16`/`bf16` still go through `f64`).
fn int_to_f32(plan: &Plan) -> bool {
    matches!(plan.source, Source::Int)
        && matches!(
            plan.dest,
            Dest::Float(NumericWidth::F32)
                | Dest::TrappingFloat(NumericWidth::F32)
                | Dest::SaturatingFloat(NumericWidth::F32)
        )
}

/// Whether an authored `↦` converts a non-integer source into a bare `f32`,
/// which needs `_faber_f32(...)` in Python.
pub(crate) fn needs_f32_round(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    as_conversion(codegen, expr)
        .map(|(_, plan, _)| plan)
        .or_else(|| as_conversion_assign(codegen, expr).map(|(_, _, plan, _)| plan))
        .is_some_and(|plan| {
            matches!(
                plan.dest,
                Dest::Float(NumericWidth::F32) | Dest::SaturatingFloat(NumericWidth::F32)
            ) && !int_to_f32(&plan)
                && !matches!(plan.source, Source::Text | Source::Decimal)
        })
}

/// Whether an authored `↦` converts an `inf` to a float, which needs the
/// overflow-safe `_faber_i2f` (a magnitude beyond the range is infinite).
pub(crate) fn needs_int_to_float(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    as_conversion(codegen, expr).is_some_and(|(source, plan, _)| {
        matches!(
            plan.dest,
            Dest::Float(_) | Dest::TrappingFloat(_) | Dest::SaturatingFloat(_)
        ) && !int_to_f32(&plan)
            && !matches!(plan.source, Source::Decimal)
            && crate::arith::is_unbounded_expr(codegen, source)
    })
}

pub(crate) fn module_uses(codegen: &PythonCodegen<'_>, hir: &HirModule) -> ConvertUse {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        uses: ConvertUse,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            // The `↦ inf` read of a value (or a nullable value) is lowered by
            // the value module; its helper still belongs to this one.
            if crate::valor::is_inf_read(self.codegen, expr) {
                self.uses.valor_inf = true;
            }
            if bounded_list_conversio(self.codegen, expr).is_some()
                || bounded_list_assign(self.codegen, expr).is_some()
            {
                self.uses.bounded_list = true;
            }
            if ordo_row(expr).is_some() {
                self.uses.ordo = true;
            }
            let plan = as_conversion(self.codegen, expr)
                .map(|(_, plan, _)| plan)
                .or_else(|| as_conversion_assign(self.codegen, expr).map(|(_, _, plan, _)| plan));
            if let Some(plan) = plan.filter(|plan| !matches!(plan.dest, Dest::Regex)) {
                // A `saturating` cell converts like the bare float of its
                // width and clamps once on the result, so the same helper
                // flags apply.
                if matches!(plan.dest, Dest::SaturatingFloat(_)) {
                    self.uses.float_saturate = true;
                }
                let plan = match plan.dest {
                    Dest::SaturatingFloat(width) => Plan {
                        dest: Dest::Float(width),
                        ..plan
                    },
                    _ => plan,
                };
                self.uses.any = true;
                if int_to_f32(&plan) {
                    // `_faber_i2f32` never raises: it is exact integer math.
                    self.uses.i2f32 = true;
                }
                match (plan.source, plan.dest) {
                    (Source::Text, Dest::Trapping(..)) => self.uses.text_int = true,
                    (Source::Text, Dest::Float(width)) => {
                        self.uses.text_float = true;
                        self.uses.half_round |=
                            matches!(width, NumericWidth::F16 | NumericWidth::BF16);
                    }
                    (_, Dest::Float(NumericWidth::F16 | NumericWidth::BF16)) => {
                        self.uses.half_round = true;
                    }
                    (Source::Text, Dest::Decimal) => self.uses.text_decimal = true,
                    (Source::Text, Dest::Bool) => self.uses.text_bool = true,
                    (Source::Int, Dest::Littera) if !plan.code => self.uses.littera_digit = true,
                    (Source::Text, Dest::Littera) => self.uses.littera_scalar = true,
                    (Source::Littera, Dest::Trapping(..)) if !plan.code => {
                        self.uses.littera_number = true;
                    }
                    (Source::Float, Dest::Decimal) => self.uses.float_dec = true,
                    (Source::Float, Dest::Trapping(..)) => self.uses.float_int = true,
                    (_, Dest::Trapping(..)) => self.uses.narrow = true,
                    (Source::Float, Dest::Unbounded) => self.uses.inf_float = true,
                    (Source::Text, Dest::Unbounded) => self.uses.inf_text = true,
                    (Source::Valor, Dest::Unbounded) => self.uses.valor_inf = true,
                    (_, Dest::AsciiPack(_)) => self.uses.inf_pack = true,
                    (_, Dest::AsciiResize(_)) => self.uses.ascii_resize = true,
                    (_, Dest::TrappingFloat(_)) => self.uses.float_cell = true,
                    (_, Dest::Littera) => self.uses.littera = true,
                    _ => {}
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        uses: ConvertUse::default(),
    };
    finder.visit_program(hir);
    finder.uses
}

pub(crate) fn write_helpers(writer: &mut CodeWriter, uses: ConvertUse, tokens: &DisplayTokens) {
    if uses.text_bool {
        write_text_bool_helper(writer, tokens);
    }
    if uses.ascii_resize {
        write_ascii_resize_helper(writer);
    }
    if uses.bounded_list {
        write_bounded_list_helper(writer);
    }
    if uses.float_dec {
        write_float_dec_helper(writer);
    }
    if uses.text_decimal {
        write_text_decimal_helper(writer);
    }
    if uses.narrow {
        write_narrow_helper(writer);
    }
    write_inf_helpers(writer, uses);
    if uses.littera_digit {
        write_littera_digit_helper(writer);
    }
    if uses.littera_scalar {
        write_littera_scalar_helper(writer);
    }
    if uses.littera_number {
        write_littera_number_helper(writer);
    }
    if uses.littera {
        write_littera_helper(writer);
    }
    if uses.float_cell {
        write_float_cell_helper(writer);
    }
    if uses.float_int {
        write_float_int_helper(writer);
    }
    if uses.i2f32 {
        write_i2f32_helper(writer);
    }
    if uses.half_round {
        write_half_round_helpers(writer);
    }
}

/// The half-format slot rounding helpers (`_faber_f16`, `_faber_bf16`): the
/// runner's `round_float_at_slot` for the two half widths on Python's `float`
/// carrier. Binary16 narrows through `struct`'s `e` format after the binary32
/// detour the runner takes; bfloat16 rounds the binary32 bit pattern with the
/// nearest-even integer add. A magnitude beyond binary32 is infinite; a NaN
/// stays the carrier NaN.
fn write_half_round_helpers(writer: &mut CodeWriter) {
    writer.writeln("import struct as _faber_half_struct");
    writer.newline();
    for line in [
        "def _faber_f16(value):",
        "    try:",
        "        narrow = _faber_half_struct.unpack(\"f\", _faber_half_struct.pack(\"f\", value))[0]",
        "    except OverflowError:",
        "        return float(\"inf\") if value > 0 else float(\"-inf\")",
        "    try:",
        "        return _faber_half_struct.unpack(\"e\", _faber_half_struct.pack(\"e\", narrow))[0]",
        "    except OverflowError:",
        "        return float(\"inf\") if narrow > 0 else float(\"-inf\")",
    ] {
        writer.writeln(line);
    }
    writer.newline();
    for line in [
        "def _faber_bf16(value):",
        "    if value != value:",
        "        return value",
        "    try:",
        "        bits = _faber_half_struct.unpack(\"I\", _faber_half_struct.pack(\"f\", value))[0]",
        "    except OverflowError:",
        "        return float(\"inf\") if value > 0 else float(\"-inf\")",
        "    bits += 0x7FFF + ((bits >> 16) & 1)",
        "    return _faber_half_struct.unpack(\"f\", _faber_half_struct.pack(\"I\", bits & 0xFFFF0000))[0]",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

/// The single-rounding integer-to-`f32` helper (`_faber_i2f32`).
fn write_i2f32_helper(writer: &mut CodeWriter) {
    // An integer into `f32` rounds once from the exact integer,
    // nearest-even (the runner's scalar conversion): 24 significant bits,
    // a magnitude beyond the binary32 range is infinite, and a `f64`
    // detour would round twice.
    writer.writeln("def _faber_i2f32(value):");
    writer.indented(|writer| {
        writer.writeln("sign = -1.0 if value < 0 else 1.0");
        writer.writeln("n = -value if value < 0 else value");
        writer.writeln("bits = n.bit_length()");
        writer.writeln("if bits <= 24:");
        writer.indented(|writer| writer.writeln("return float(value)"));
        writer.writeln("drop = bits - 24");
        writer.writeln("low = n & ((1 << drop) - 1)");
        writer.writeln("half = 1 << (drop - 1)");
        writer.writeln("mant = n >> drop");
        writer.writeln("if low > half or (low == half and mant & 1):");
        writer.indented(|writer| writer.writeln("mant += 1"));
        writer.writeln("if mant == 1 << 24:");
        writer.indented(|writer| {
            writer.writeln("mant >>= 1");
            writer.writeln("drop += 1");
        });
        writer.writeln("if drop + 23 > 127:");
        writer.indented(|writer| writer.writeln("return sign * float(\"inf\")"));
        writer.writeln("return sign * float(mant << drop)");
    });
    writer.newline();
}

/// The `↦ inf` and `inf ↦ ascii<N>` helpers (ruling 40). Failure text is the
/// runner's; `⊥` recovery is a thunk, as in the bounded helpers.
fn write_inf_helpers(writer: &mut CodeWriter, uses: ConvertUse) {
    if uses.inf_float {
        write_inf_float_helper(writer);
    }
    if uses.text_int {
        write_text_int_helper(writer);
    }
    if uses.text_float {
        write_text_float_helper(writer);
    }
    if uses.inf_text {
        write_inf_text_helper(writer);
    }
    if uses.valor_inf {
        write_valor_inf_helper(writer);
    }
    if uses.ordo {
        write_ordo_helper(writer);
    }
    if uses.inf_pack {
        write_inf_pack_helper(writer);
    }
}

/// The exact integer the policy applies to (a decimal rounds half-even).
fn write_integer_source(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    kind: Source,
    rounding: Option<Rounding>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(kind, Source::Decimal) {
        // A decimal is a `(coefficient, scale)` pair; the direction modes
        // are exact integer arithmetic on it, half-even is the helper.
        let (open, close) = match rounding {
            Some(Rounding::Floor) => ("(lambda __a: __a[0] // 10 ** __a[1])(", ")"),
            Some(Rounding::Ceil) => ("(lambda __a: -(-__a[0] // 10 ** __a[1]))(", ")"),
            Some(Rounding::Trunc) => (
                "(lambda __a: abs(__a[0]) // 10 ** __a[1] * (1 if __a[0] >= 0 else -1))(",
                ")",
            ),
            Some(Rounding::HalfEven) | None => ("_faber_dec_round(", ")"),
        };
        writer.write(open);
        crate::expr::write_dec(codegen, source, writer)?;
        writer.write(close);
        Ok(())
    } else if matches!(kind, Source::Littera) {
        writer.write("ord(");
        write_source(codegen, source, writer)?;
        writer.write(")");
        Ok(())
    } else if matches!(kind, Source::Bool) {
        // Python's `bool` is an `int` subclass that would print as `True`.
        writer.write("int(");
        write_source(codegen, source, writer)?;
        writer.write(")");
        Ok(())
    } else {
        write_source(codegen, source, writer)
    }
}

fn write_plan(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    plan: &Plan,
    recovery: Option<&HirExpression>,
    trap_on_error: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match plan.dest {
        Dest::Float(_) if matches!(plan.source, Source::Text) => {
            // The runner narrows a parsed text into the destination slot
            // (`textus` double-rounds through `f64`; accepted). The half
            // widths round once more at the destination.
            let half = half_round_helper(plan.dest);
            if let Some(helper) = half {
                writer.write(helper);
                writer.write("(");
            }
            writer.write("_faber_text_float(");
            write_source(codegen, source, writer)?;
            writer.write(", ");
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            if half.is_some() {
                writer.write(")");
            }
            Ok(())
        }
        Dest::Float(_) if matches!(plan.source, Source::Decimal) => {
            // The carrier is an `f64`; a half destination rounds once more at
            // the destination, as the `textus` arm above does.
            let half = half_round_helper(plan.dest);
            if let Some(helper) = half {
                writer.write(helper);
                writer.write("(");
            }
            writer.write("_faber_dec_f64(");
            crate::expr::write_dec(codegen, source, writer)?;
            writer.write(")");
            if half.is_some() {
                writer.write(")");
            }
            Ok(())
        }
        Dest::Float(_) => write_into_float(codegen, source, plan, writer),
        Dest::TrappingFloat(width) => {
            if trap_on_error && recovery.is_none() {
                writer.write("_faber_fcell_trap(");
                if matches!(plan.source, Source::Decimal) {
                    writer.write("_faber_dec_f64(");
                    crate::expr::write_dec(codegen, source, writer)?;
                    writer.write(")");
                } else {
                    write_into_float(codegen, source, plan, writer)?;
                }
                writer.write(&format!(", {})", crate::store::float_cell_tie(width)));
                return Ok(());
            }
            writer.write("_faber_fcell(");
            if matches!(plan.source, Source::Decimal) {
                writer.write("_faber_dec_f64(");
                crate::expr::write_dec(codegen, source, writer)?;
                writer.write(")");
            } else {
                write_into_float(codegen, source, plan, writer)?;
            }
            writer.write(&format!(", {}, ", crate::store::float_cell_tie(width)));
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Dest::SaturatingFloat(width) => {
            // The cell converts like the bare float of its width, clamped
            // once on the result; a NaN raises with the store wording.
            let float_plan = Plan {
                dest: Dest::Float(width),
                ..*plan
            };
            writer.write("_faber_fsaturate(");
            write_plan(
                codegen,
                source,
                &float_plan,
                recovery,
                trap_on_error,
                writer,
            )?;
            writer.write(&format!(
                ", {}, {}, \"\", \"\")",
                crate::store::float_finite_extent(width),
                crate::expr::python_string(width.rust_type()),
            ));
            Ok(())
        }
        Dest::Unbounded => write_into_inf(codegen, source, plan, recovery, writer),
        Dest::Regex => crate::regex::write_compile(codegen, source, recovery, writer),
        // A bare `numerus ↦ littera` is the decimal-digit rule; a bare
        // `textus ↦ littera` is the one-scalar rule; `via code` reads or
        // builds the code point.
        Dest::Littera => write_littera_plan(codegen, source, plan, recovery, writer),
        Dest::Valor => write_source(codegen, source, writer),
        // Text parses the code locale's two words; the other sources are
        // scalar truthiness.
        Dest::Bool if matches!(plan.source, Source::Text) => {
            writer.write("_faber_text_bool(");
            write_source(codegen, source, writer)?;
            writer.write(", ");
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Dest::Bool => {
            writer.write("bool(");
            if matches!(plan.source, Source::Decimal) {
                crate::expr::write_dec(codegen, source, writer)?;
                writer.write("[0]");
            } else {
                write_source(codegen, source, writer)?;
            }
            writer.write(")");
            Ok(())
        }
        Dest::AsciiResize(capacity) => {
            writer.write("_faber_ascii_resize(");
            write_source(codegen, source, writer)?;
            writer.write(&format!(", {capacity}, "));
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Dest::AsciiPack(width) => {
            writer.write("_faber_inf_pack(");
            write_source(codegen, source, writer)?;
            writer.write(&format!(", {}, {width}, ", plan.radix.unwrap_or(16)));
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Dest::Text => write_text_plan(codegen, source, plan.source, writer),
        // A bare `littera ↦ numerus` parses the digit; `via code` reads the
        // code point through the ordinary integer row.
        Dest::Trapping(lo, hi) if matches!(plan.source, Source::Littera) && !plan.code => {
            writer.write("_faber_littera_number(");
            write_source(codegen, source, writer)?;
            writer.write(&format!(", {lo}, {hi}, "));
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Dest::Decimal | Dest::Trapping(..) | Dest::Wrapping(..) | Dest::Saturating(..) => {
            write_numeric_plan(codegen, source, plan, recovery, trap_on_error, writer)
        }
    }
}

/// The numeric destinations of a conversion: a decimal, or a bounded integer
/// policy (`trapping`, `wrapping`, `saturating`).
fn write_numeric_plan(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    plan: &Plan,
    recovery: Option<&HirExpression>,
    trap_on_error: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match plan.dest {
        Dest::Decimal if matches!(plan.source, Source::Float) => {
            writer.write("_faber_dec_float(");
            write_source(codegen, source, writer)?;
            writer.write(", ");
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Dest::Decimal if matches!(plan.source, Source::Text) => {
            writer.write("_faber_text_dec(");
            write_source(codegen, source, writer)?;
            writer.write(", ");
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Dest::Decimal => {
            // D11.7: the exact value stores half-even at scale 8; out of range
            // fails (`⊥` recovers).
            writer.write("_faber_dec_convert(");
            if matches!(plan.source, Source::Decimal) {
                crate::expr::write_dec(codegen, source, writer)?;
            } else {
                writer.write("_faber_dec_int(");
                write_source(codegen, source, writer)?;
                writer.write(")");
            }
            writer.write(", ");
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Dest::Trapping(lo, hi) if matches!(plan.source, Source::Text) => {
            writer.write("_faber_text_int(");
            write_source(codegen, source, writer)?;
            writer.write(&format!(", {}, {lo}, {hi}, ", plan.radix.unwrap_or(10)));
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Dest::Trapping(lo, hi) if matches!(plan.source, Source::Float) => {
            if trap_on_error && recovery.is_none() {
                writer.write("_faber_float_int_trap(");
                write_source(codegen, source, writer)?;
                writer.write(&format!(", {lo}, {hi}"));
                if let Some(rounding) = plan.rounding {
                    writer.write(&format!(", \"{}\"", rounding.mode()));
                }
                writer.write(")");
                return Ok(());
            }
            writer.write("_faber_float_int(");
            write_source(codegen, source, writer)?;
            writer.write(&format!(", {lo}, {hi}, "));
            write_recovery(codegen, recovery, writer)?;
            if let Some(rounding) = plan.rounding {
                writer.write(&format!(", \"{}\"", rounding.mode()));
            }
            writer.write(")");
            Ok(())
        }
        Dest::Trapping(lo, hi) => {
            if matches!(plan.source, Source::Int)
                && crate::arith::expr_int_bounds(codegen, source)
                    .is_some_and(|(s_lo, s_hi)| s_lo >= lo && s_hi <= hi)
            {
                return write_source(codegen, source, writer);
            }
            if matches!(plan.source, Source::Bool) && lo <= 0 && hi >= 1 {
                return write_integer_source(codegen, source, plan.source, plan.rounding, writer);
            }
            let message = if matches!(plan.source, Source::Decimal) {
                "decimal to integer conversion out of range"
            } else {
                "integer conversion out of range"
            };
            if trap_on_error && recovery.is_none() {
                writer.write("_faber_narrow_trap(");
                write_integer_source(codegen, source, plan.source, plan.rounding, writer)?;
                writer.write(&format!(", {lo}, {hi}, \"{message}\")"));
                return Ok(());
            }
            writer.write("_faber_narrow(");
            write_integer_source(codegen, source, plan.source, plan.rounding, writer)?;
            writer.write(&format!(", {lo}, {hi}, \"{message}\", "));
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Dest::Wrapping(lo, hi) | Dest::Saturating(lo, hi) => {
            if recovery.is_some() {
                return Err(unsupported(
                    "conversion",
                    "wrapping/saturating conversion takes no recovery",
                ));
            }
            let check_product = matches!(
                plan.dest,
                Dest::Wrapping(lo, hi)
                    if lo >= i128::from(i64::MIN) && hi <= i128::from(u64::MAX)
            ) && crate::arith::is_checked_wrapping_product(codegen, source);
            let write_value = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
                if check_product {
                    writer.write("_faber_int(");
                    write_integer_source(codegen, source, plan.source, plan.rounding, writer)?;
                    writer.write(")");
                    Ok(())
                } else {
                    write_integer_source(codegen, source, plan.source, plan.rounding, writer)
                }
            };
            if matches!(plan.dest, Dest::Wrapping(..))
                && let Some(mask) = crate::arith::unsigned_wrap_mask(lo, hi)
            {
                writer.write("((");
                write_value(writer)?;
                writer.write(&format!(") & 0x{mask:x})"));
                return Ok(());
            }
            writer.write(if matches!(plan.dest, Dest::Wrapping(..)) {
                "_faber_wrap("
            } else {
                "_faber_clamp("
            });
            write_value(writer)?;
            writer.write(&format!(", {lo}, {hi})"));
            Ok(())
        }
        _ => Ok(()),
    }
}

/// The conversion into the bare float: an `inf` beyond the float range is
/// infinite, not an exception. An integer into `f32` rounds once, straight
/// from the integer (the runner's scalar conversion): through `f64` first it
/// would round twice.
fn write_into_float(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    plan: &Plan,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let half_round = half_round_helper(plan.dest);
    let f32_round = matches!(plan.dest, Dest::Float(NumericWidth::F32)) && !int_to_f32(plan);
    if let Some(helper) = half_round {
        writer.write(helper);
        writer.write("(");
    }
    if f32_round {
        writer.write("_faber_f32(");
    }
    let wrapper = if int_to_f32(plan) {
        "_faber_i2f32("
    } else if crate::arith::is_unbounded_expr(codegen, source) {
        "_faber_i2f("
    } else {
        "float("
    };
    writer.write(wrapper);
    write_source(codegen, source, writer)?;
    writer.write(")");
    if f32_round {
        writer.write(")");
    }
    if half_round.is_some() {
        writer.write(")");
    }
    Ok(())
}

/// The half-format slot rounding for a bare float destination: a conversion
/// into `f16`/`bf16` rounds into the destination format (the f64 carrier is
/// not the destination), as `round_float_at_slot` does in the runner. A
/// `trapping` float cell keeps its raw-carrier tie check, so only the bare
/// rows round here.
fn half_round_helper(dest: Dest) -> Option<&'static str> {
    match dest {
        Dest::Float(NumericWidth::F16) => Some("_faber_f16"),
        Dest::Float(NumericWidth::BF16) => Some("_faber_bf16"),
        _ => None,
    }
}

/// `lambda: <recovery>` or `None`.
pub(crate) fn write_recovery(
    codegen: &PythonCodegen<'_>,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(recovery) = recovery {
        writer.write("lambda: ");
        generate_expr(codegen, recovery, writer)?;
    } else {
        writer.write("None");
    }
    Ok(())
}

/// `↦ inf`: exact for every integer, half-even for a decimal, truncating for
/// a float, parsing for text.
fn write_into_inf(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    plan: &Plan,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match plan.source {
        Source::Float => {
            writer.write("_faber_float_inf(");
            write_source(codegen, source, writer)?;
            writer.write(", \"");
            writer.write(plan.rounding.map_or("trunc", Rounding::mode));
            writer.write("\", ");
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Source::Text => {
            writer.write("_faber_text_inf(");
            write_source(codegen, source, writer)?;
            writer.write(&format!(", {}, ", plan.radix.unwrap_or(10)));
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Source::Valor => {
            writer.write("_faber_valor_inf(");
            write_source(codegen, source, writer)?;
            writer.write(", ");
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Source::Int | Source::Decimal | Source::Bool | Source::Nil | Source::Littera => {
            write_integer_source(codegen, source, plan.source, plan.rounding, writer)
        }
    }
}

/// A conversion source. A chained `a ↤ (b ↤ x)` carries the inner assignment as
/// its source, which Python spells as a walrus on the inner name.
pub(crate) fn write_source(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some((target, inner, plan, recovery)) = as_conversion_assign(codegen, source)
        && matches!(target.kind, HirExpressionKind::Path(_))
    {
        writer.write("(");
        generate_expr(codegen, target, writer)?;
        writer.write(" := ");
        write_plan(codegen, inner, &plan, recovery, false, writer)?;
        writer.write(")");
        return Ok(());
    }
    generate_expr(codegen, source, writer)
}

/// Whether an authored `↦` conversion with no `⊥` default outside an error
/// context still needs `_faber_conv_trap(lambda: ...)` around its output.
///
/// Infallible rows (e.g. `int ↦ float`, `float ↦ f32`, `wrapping`/`saturating`,
/// scalar raw-bit reinterpretations) can never raise `FaberError`, and direct
/// trapping helpers (`_faber_narrow_trap`, `_faber_float_int_trap`) already
/// raise `FaberTrap` with the conversion class directly without allocating a
/// `lambda` thunk.
pub(crate) fn needs_conv_trap_wrapper(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    if let Some(can_fail) = crate::pages::conversion_can_fail(codegen, expr) {
        return can_fail;
    }
    if let Some(can_fail) = crate::bits::conversion_can_fail(codegen, expr) {
        return can_fail;
    }
    if let Some((_, row, _, _)) = ordo_row(expr) {
        return matches!(row, radix_hir::HirEnumConversionRow::FromInt);
    }
    if let Some((_, _, failable, _)) = function_route(expr) {
        return failable;
    }
    if collection_conversio(codegen, expr).is_some() || import_transfer(codegen, expr).is_some() {
        return false;
    }
    if let Some((_, plan, _)) = as_conversion(codegen, expr) {
        return match plan.dest {
            Dest::Float(_) | Dest::Bool => matches!(plan.source, Source::Text),
            Dest::Wrapping(..) | Dest::Saturating(..) | Dest::Text | Dest::Valor => false,
            Dest::Unbounded => matches!(plan.source, Source::Float | Source::Text | Source::Valor),
            Dest::Trapping(..) => {
                matches!(plan.source, Source::Text)
                    || (matches!(plan.source, Source::Littera) && !plan.code)
            }
            Dest::TrappingFloat(_) => matches!(plan.source, Source::Text),
            Dest::SaturatingFloat(_)
            | Dest::Decimal
            | Dest::AsciiPack(_)
            | Dest::AsciiResize(_)
            | Dest::Regex
            | Dest::Littera => true,
        };
    }
    true
}

/// Emit an authored `↦` node, or `Ok(false)` when this backend does not lower it.
pub(crate) fn generate_conversio(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if crate::register::write_conversion(codegen, expr, writer)? {
        return Ok(true);
    }
    if crate::pages::generate_conversio(codegen, expr, writer)? {
        return Ok(true);
    }
    if crate::bits::generate_conversio(codegen, expr, writer)? {
        return Ok(true);
    }
    if let Some((source, row, members, recovery)) = ordo_row(expr) {
        write_ordo_row(codegen, source, row, members, recovery, writer)?;
        return Ok(true);
    }
    // `instans` rows run before the value rows: a `valor ↦ instans` read is
    // an instans row, and the generic value unbox has no instans shape.
    if crate::instans::generate_conversio(codegen, expr, writer)? {
        return Ok(true);
    }
    if crate::valor::generate_conversio(codegen, expr, writer)? {
        return Ok(true);
    }
    if let Some(conversion) = bounded_list_conversio(codegen, expr) {
        write_bounded_list_conversion(codegen, &conversion, writer)?;
        return Ok(true);
    }
    if let Some((source, def_id, failable, recovery)) = function_route(expr) {
        write_function_route(codegen, expr, source, def_id, failable, recovery, writer)?;
        return Ok(true);
    }
    if let Some((source, target_type, shape)) = tensor_to_sparsa_conversio(codegen, expr) {
        writer.write("_faber_tensor_to_sparse(");
        generate_expr(codegen, source, writer)?;
        writer.write(", ");
        crate::tensor::write_shape_literal(codegen, shape, writer)?;
        writer.write(", ");
        writer.write(crate::intrinsic::sparse_zero_for_type(
            codegen,
            target_type,
        )?);
        writer.write(")");
        return Ok(true);
    }
    if let Some((source, sparse_type, element, shape)) = sparsa_to_tensor_conversio(codegen, expr) {
        write_sparse_to_tensor(codegen, source, sparse_type, element, shape, writer)?;
        return Ok(true);
    }
    if let Some((source, collection)) = collection_conversio(codegen, expr) {
        write_collection_conversio(codegen, source, collection, writer)?;
        return Ok(true);
    }
    if let Some(source) = tensor_from_list_conversio(codegen, expr) {
        let Some(Type::Tensor(_, shape)) = expr.ty.map(|ty| crate::arith::peel_type(codegen, ty))
        else {
            return Err(not_yet("conversion", "tensor target type"));
        };
        writer.write("_FaberTensor.from_array(");
        if source.ty.is_some_and(|ty| {
            matches!(
                crate::arith::peel_type(codegen, crate::arith::peel(codegen, ty)),
                Type::Tensor(..)
            )
        }) {
            generate_expr(codegen, source, writer)?;
            writer.write(".flatten()");
        } else {
            write_source(codegen, source, writer)?;
        }
        writer.write(", ");
        crate::tensor::write_shape_literal(codegen, *shape, writer)?;
        writer.write(", ");
        if let Some(element) = tensor_element(codegen, expr.ty)
            && let Some(policy) = crate::store::tensor_store_policy(codegen, element)
        {
            writer.write(&policy);
        } else {
            writer.write("None");
        }
        writer.write(")");
        return Ok(true);
    }
    if let Some((source, coerce)) = import_transfer(codegen, expr) {
        write_import_transfer(codegen, source, coerce, writer)?;
        return Ok(true);
    }
    if crate::tensor::generate_conversio(codegen, expr, writer)? {
        return Ok(true);
    }
    let Some((source, plan, recovery)) = as_conversion(codegen, expr) else {
        return Ok(false);
    };
    let trap_on_error = recovery.is_none() && !codegen.err_context();
    write_plan(codegen, source, &plan, recovery, trap_on_error, writer)?;
    Ok(true)
}

/// The tensor-to-sparsa conversion, with the sparse target's element zero.
fn tensor_to_sparsa_conversio<'e>(
    codegen: &PythonCodegen<'_>,
    expr: &'e HirExpression,
) -> Option<(&'e HirExpression, TypeId, radix_types::IndexId)> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        recovery,
        route: None,
        implicit: None,
    } = &expr.kind
    else {
        return None;
    };
    if !params.is_empty() || recovery.is_some() {
        return None;
    }
    let source_ty = crate::arith::peel(codegen, source.ty?);
    let target_ty = crate::arith::peel(codegen, *target);
    let (Type::Tensor(source_element, _), Type::Sparse(target_element, shape)) =
        (codegen.types.get(source_ty), codegen.types.get(target_ty))
    else {
        return None;
    };
    codegen
        .types
        .equals(*source_element, *target_element)
        .then_some((source.as_ref(), target_ty, *shape))
}

/// The sparsa-to-tensor conversion. Its target shape determines the dense carrier.
fn sparsa_to_tensor_conversio<'e>(
    codegen: &PythonCodegen<'_>,
    expr: &'e HirExpression,
) -> Option<(&'e HirExpression, TypeId, TypeId, radix_types::IndexId)> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        recovery,
        route: None,
        implicit: None,
    } = &expr.kind
    else {
        return None;
    };
    if !params.is_empty() || recovery.is_some() {
        return None;
    }
    let source_ty = crate::arith::peel(codegen, source.ty?);
    let target_ty = crate::arith::peel(codegen, *target);
    let (Type::Sparse(source_element, _), Type::Tensor(target_element, target_shape)) =
        (codegen.types.get(source_ty), codegen.types.get(target_ty))
    else {
        return None;
    };
    codegen
        .types
        .equals(*source_element, *target_element)
        .then_some((source.as_ref(), source_ty, *target_element, *target_shape))
}

/// Emit the sparse receiver's dense tensor result, sharing the `densata` path.
pub(crate) fn write_sparse_densify(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    result_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let sparse_type = source
        .ty
        .ok_or_else(|| unsupported("sparsa", "sparse densify without a type"))?;
    let sparse_type = crate::arith::peel(codegen, sparse_type);
    let Type::Sparse(source_element, source_shape) = codegen.types.get(sparse_type) else {
        return Err(unsupported(
            "sparsa",
            "sparse densify on a non-sparsa receiver",
        ));
    };
    let result_ty =
        result_ty.ok_or_else(|| unsupported("sparsa", "sparse densify without a tensor result"))?;
    let result_ty = crate::arith::peel(codegen, result_ty);
    let Type::Tensor(target_element, target_shape) = codegen.types.get(result_ty) else {
        return Err(unsupported(
            "sparsa",
            "sparse densify result is not a tensor",
        ));
    };
    if !codegen.types.equals(*source_element, *target_element)
        || codegen.types.get_index(*source_shape) != codegen.types.get_index(*target_shape)
    {
        return Err(unsupported(
            "sparsa",
            "sparse densify element or shape mismatch",
        ));
    }
    write_sparse_to_tensor(
        codegen,
        source,
        sparse_type,
        *target_element,
        *target_shape,
        writer,
    )
}

fn write_sparse_to_tensor(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    sparse_type: TypeId,
    element: TypeId,
    shape: radix_types::IndexId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("_faber_sparse_to_tensor(");
    generate_expr(codegen, source, writer)?;
    writer.write(", ");
    crate::tensor::write_shape_literal(codegen, shape, writer)?;
    writer.write(", ");
    writer.write(crate::intrinsic::sparse_zero_for_type(
        codegen,
        sparse_type,
    )?);
    writer.write(", ");
    if let Some(policy) = crate::store::tensor_store_policy(codegen, element) {
        writer.write(&policy);
    } else {
        writer.write("None");
    }
    writer.write(")");
    Ok(())
}

/// The authored list-to-tensor conversion. Rank one uses Python's list carrier;
/// statically shaped rank-three-or-higher tensors use the flat row-major
/// `_FaberTensor` carrier for coordinate iteration. Element-changing conversions
/// remain refused.
fn tensor_from_list_conversio<'e>(
    codegen: &PythonCodegen<'_>,
    expr: &'e HirExpression,
) -> Option<&'e HirExpression> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        recovery,
        route: None,
        implicit: None,
    } = &expr.kind
    else {
        return None;
    };
    if !params.is_empty() || recovery.is_some() {
        return None;
    }
    let element = tensor_element(codegen, Some(*target))?;
    let target_ty = crate::arith::peel(codegen, *target);
    let Type::Tensor(_, shape) = codegen.types.get(target_ty) else {
        return None;
    };
    let rank = match codegen.types.get_index(*shape) {
        radix_types::IndexExpr::Tuple(axes) => axes.len(),
        _ => return None,
    };
    if rank != 1 && (rank < 3 || multidimensional_tensor_shape(codegen, Some(target_ty)).is_none())
    {
        return None;
    }
    let integer_element = numerus_integer_width(codegen.types, element).is_some();
    let source_ty = crate::arith::peel(codegen, source.ty?);
    let source_element = match codegen.types.get(source_ty) {
        Type::Array(element) | Type::BoundedArray { element, .. } => Some(*element),
        Type::Tensor(..) => tensor_element(codegen, Some(source_ty)),
        _ => None,
    };
    if matches!(codegen.types.get(source_ty), Type::BoundedArray { .. }) {
        // A bounded source carries capacity, not live length; leave it to the
        // tensor route's padded snapshot so spare slots take the fill.
        return None;
    }
    if rank == 1 && !integer_element {
        // Rank one is the list-carrier row; it never performs an element-wise
        // conversion, but a same-element list snapshot is representable.
        return (source_element == Some(element)).then_some(source.as_ref());
    }
    if source_element == Some(element) {
        return Some(source.as_ref());
    }
    if !integer_element {
        return None;
    }
    // The integer-literal adoption row: constants take the tensor element.
    let adopts = matches!(&source.kind, HirExpressionKind::Array(items) if items.iter().all(
        |item| match item {
            HirArrayElement::Expr(expr) => static_integer_literal(expr),
            HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => false,
        }
    ));
    adopts.then_some(source.as_ref())
}

/// The element type of any tensor whose shape has a known, nonzero rank.
fn tensor_element(codegen: &PythonCodegen<'_>, ty: Option<TypeId>) -> Option<TypeId> {
    let ty = crate::arith::peel(codegen, ty?);
    match codegen.types.get(ty) {
        Type::Tensor(element, shape) if matches!(codegen.types.get_index(*shape), radix_types::IndexExpr::Tuple(axes) if !axes.is_empty()) => {
            Some(*element)
        }
        _ => None,
    }
}

/// Concrete extents for a multi-rank Python tensor conversion.
fn multidimensional_tensor_shape(
    codegen: &PythonCodegen<'_>,
    ty: Option<TypeId>,
) -> Option<Vec<u64>> {
    let ty = crate::arith::peel(codegen, ty?);
    let Type::Tensor(_, shape) = codegen.types.get(ty) else {
        return None;
    };
    match codegen.types.get_index(*shape) {
        radix_types::IndexExpr::Tuple(axes) if axes.len() > 1 => axes
            .iter()
            .map(|axis| match codegen.types.get_index(*axis) {
                radix_types::IndexExpr::Literal(extent) => Some(*extent),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// Whether the expression is an integer constant with an optional unary sign:
/// the item shape the checker's literal adoption admits into a numeric tensor
/// element.
fn static_integer_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(_)) => true,
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
            matches!(inner.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
        }
        _ => false,
    }
}

/// `set(source)` for `lista<T> ↦ copia<T>` (Python's `set` construction
/// deduplicates) and `list(source)` for the reverse snapshot.
fn write_collection_conversio(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    collection: CollectionConversio,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(match collection {
        CollectionConversio::ListToSet => "set(",
        CollectionConversio::BoundedListToList
        | CollectionConversio::SetToList
        | CollectionConversio::MapKeys
        | CollectionConversio::MapValues
        | CollectionConversio::CursorToList => "list(",
    });
    write_source(codegen, source, writer)?;
    writer.write(match collection {
        CollectionConversio::MapKeys => ".keys())",
        CollectionConversio::MapValues => ".values())",
        _ => ")",
    });
    Ok(())
}

/// Emit `↤` as `place = conversion(source)`; Python evaluates the place once.
pub(crate) fn generate_conversio_assign(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if let Some(assign) = bounded_list_assign(codegen, expr) {
        generate_expr(codegen, assign.target, writer)?;
        writer.write(" = _faber_bounded_list(");
        write_bounded_list_source(codegen, assign.source, assign.materialize, writer)?;
        writer.write(&format!(", {}, ", assign.capacity));
        write_recovery(codegen, assign.recovery, writer)?;
        writer.write(")");
        return Ok(true);
    }
    let Some((target, source, plan, recovery)) = as_conversion_assign(codegen, expr) else {
        return Ok(false);
    };
    if let HirExpressionKind::Index(recv, index) = &target.kind
        && crate::expr::is_rank_one_tensor(codegen, recv)
    {
        // A rank-one tensor rides a Python list: its bracket store dies with
        // the read's trap instead of taking the bare subscript.
        writer.write("_faber_tensor_list_store(");
        generate_expr(codegen, recv, writer)?;
        writer.write(", ");
        generate_expr(codegen, index, writer)?;
        writer.write(", ");
        write_plan(codegen, source, &plan, recovery, false, writer)?;
        writer.write(")");
        return Ok(true);
    }
    if let HirExpressionKind::Index(recv, index) = &target.kind
        && recv
            .ty
            .is_some_and(|ty| matches!(crate::arith::peel_type(codegen, ty), Type::Matrix(..)))
    {
        writer.write("_faber_matrix_store(");
        generate_expr(codegen, recv, writer)?;
        writer.write(", ");
        generate_expr(codegen, index, writer)?;
        writer.write(", ");
        write_plan(codegen, source, &plan, recovery, false, writer)?;
        writer.write(")");
        return Ok(true);
    }
    if let HirExpressionKind::Index(recv, index) = &target.kind
        && crate::expr::is_list_store_target(codegen, recv)
    {
        writer.write("_faber_list_set(");
        generate_expr(codegen, recv, writer)?;
        writer.write(", ");
        crate::expr::write_index(codegen, recv, index, writer)?;
        writer.write(", ");
        write_plan(codegen, source, &plan, recovery, false, writer)?;
        writer.write(")");
        return Ok(true);
    }
    crate::expr::write_place(codegen, target, writer)?;
    writer.write(" = ");
    write_plan(codegen, source, &plan, recovery, false, writer)?;
    Ok(true)
}

fn write_text_bool_helper(writer: &mut CodeWriter, tokens: &DisplayTokens) {
    // Q-B4: `textus`/`ascii ↦ bivalens` parses exactly the code locale's
    // two words; anything else is the `⊥` recovery or a trap. Non-empty
    // truthiness is not the rule.
    let true_word = crate::expr::python_string(&tokens.true_);
    let false_word = crate::expr::python_string(&tokens.false_);
    for line in [
        "def _faber_text_bool(text, recover):".to_owned(),
        format!("    if text == {true_word}:"),
        "        return True".to_owned(),
        format!("    if text == {false_word}:"),
        "        return False".to_owned(),
        "    if recover is not None:".to_owned(),
        "        return recover()".to_owned(),
        "    raise FaberError(\"text to bool conversion failed\")".to_owned(),
    ] {
        writer.writeln(&line);
    }
    writer.newline();
}

fn write_ascii_resize_helper(writer: &mut CodeWriter) {
    // D7: an `ascii<N> ↦ ascii<M>` resize copies the text when it has no
    // more characters than `M` (the runner counts characters, not bytes),
    // otherwise the `⊥` recovery or the runner's error.
    for line in [
        "def _faber_ascii_resize(value, capacity, recover):",
        "    if len(value) > capacity:",
        "        if recover is not None:",
        "            return recover()",
        "        raise FaberError(\"ascii to bounded ascii conversion failed\")",
        "    return value",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_bounded_list_helper(writer: &mut CodeWriter) {
    // The runner materializes the source, then keeps it only when its
    // length is within the literal capacity; a longer list recovers or
    // fails with the runner's message.
    for line in [
        "def _faber_bounded_list(value, capacity, recover):",
        "    if len(value) <= capacity:",
        "        return value",
        "    if recover is not None:",
        "        return recover()",
        "    raise FaberError(\"list to bounded list conversion failed\")",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_text_decimal_helper(writer: &mut CodeWriter) {
    // Runner `decimal_text_to_carrier` accepts the complete decimal grammar,
    // parses its mantissa exactly, and rounds half-even only at the d64 store.
    for line in [
        "def _faber_text_dec(text, recover):",
        "    import re",
        "    def fail(message):",
        "        if recover is not None:",
        "            return recover()",
        "        raise FaberError(message)",
        "    if re.fullmatch(r\"[+-]?(?:(?:[0-9]+(?:\\.[0-9]*)?)|(?:\\.[0-9]+))(?:[eE][+-]?[0-9]+)?\", text) is None:",
        "        return fail(\"text to integer conversion failed\")",
        "    body = text[1:] if text[:1] in (\"+\", \"-\") else text",
        "    exponent_text = None",
        "    for marker in (\"e\", \"E\"):",
        "        if marker in body:",
        "            mantissa_text, exponent_text = body.split(marker, 1)",
        "            break",
        "    if exponent_text is None:",
        "        mantissa_text = body",
        "        exponent = 0",
        "    else:",
        "        exponent_negative = exponent_text[:1] == \"-\"",
        "        exponent_digits = exponent_text[1:] if exponent_text[:1] in (\"+\", \"-\") else exponent_text",
        "        exponent_limit = 2147483648 if exponent_negative else 2147483647",
        "        exponent = 0",
        "        for ch in exponent_digits:",
        "            exponent = exponent * 10 + ord(ch) - 48",
        "            if exponent > exponent_limit:",
        "                return fail(\"text to integer conversion failed\")",
        "        if exponent_negative:",
        "            exponent = -exponent",
        "    integer_text, point, fraction_text = mantissa_text.partition(\".\")",
        "    digits = integer_text + fraction_text",
        "    if len(fraction_text) > 2147483647:",
        "        return fail(\"text to integer conversion failed\")",
        "    exp10 = exponent - len(fraction_text)",
        "    if exp10 < -(1 << 31) or exp10 >= (1 << 31):",
        "        return fail(\"text to integer conversion failed\")",
        "    mantissa = 0",
        "    for ch in digits:",
        "        mantissa = mantissa * 10 + ord(ch) - 48",
        "        if mantissa > (1 << 127) - 1:",
        "            return fail(\"text to integer conversion failed\")",
        "    if text[:1] == \"-\":",
        "        mantissa = -mantissa",
        "    shift = exp10 + 8",
        "    if shift > 38:",
        "        return fail(\"text to integer conversion out of range\")",
        "    if shift >= 0:",
        "        carrier = mantissa * 10 ** shift",
        "    elif -shift > 38:",
        "        carrier = 0",
        "    else:",
        "        carrier = _faber_decimal_rhe(mantissa, 10 ** (-shift))",
        "    if carrier < -(1 << 63) or carrier > (1 << 63) - 1:",
        "        return fail(\"text to integer conversion out of range\")",
        "    return carrier",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

/// The integer conversion of a float into the decimal carrier using its shortest text.
fn write_float_dec_helper(writer: &mut CodeWriter) {
    // `fractus ↦ d64` parses the float's shortest text (runner:
    // `decimal_text_to_carrier(&value.to_string())`), rounds half-even to
    // scale 8, and fails on NaN, ±Inf or an out-of-range carrier.
    for line in [
        "def _faber_dec_float(x, recover):",
        "    from decimal import Decimal",
        "    if x != x or x in (float(\"inf\"), float(\"-inf\")):",
        "        if recover is not None:",
        "            return recover()",
        "        raise FaberError(\"text to integer conversion failed\")",
        "    sign, digits, exponent = Decimal(repr(x)).as_tuple()",
        "    carrier = int(\"\".join(map(str, digits))) * (-1 if sign else 1)",
        "    pair = (carrier, -exponent) if exponent < 0 else (carrier * 10 ** exponent, 0)",
        "    value = _faber_dec_try_store(pair)",
        "    if value is None:",
        "        if recover is not None:",
        "            return recover()",
        "        raise FaberError(\"text to integer conversion out of range\")",
        "    return value",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_narrow_helper(writer: &mut CodeWriter) {
    writer.writeln("def _faber_narrow(value, lo, hi, message, recover):");
    writer.indented(|writer| {
        writer.writeln("if lo <= value <= hi:");
        writer.indented(|writer| writer.writeln("return value"));
        writer.writeln("if recover is not None:");
        writer.indented(|writer| writer.writeln("return recover()"));
        writer.writeln("raise FaberError(message)");
    });
    writer.newline();
    writer.writeln("def _faber_narrow_trap(value, lo, hi, message):");
    writer.indented(|writer| {
        writer.writeln("if lo <= value <= hi:");
        writer.indented(|writer| writer.writeln("return value"));
        writer.writeln(&format!(
            "raise FaberTrap(message, {})",
            crate::trap::conversion_class()
        ));
    });
    writer.newline();
}

fn write_littera_digit_helper(writer: &mut CodeWriter) {
    // D10.6: a bare `numerus ↦ littera` is the value's decimal digit; a
    // value outside 0–9 fails (`⊥` recovers).
    for line in [
        "def _faber_littera_digit(value, recover):",
        "    if 0 <= value <= 9:",
        "        return str(value)",
        "    if recover is not None:",
        "        return recover()",
        "    raise FaberError(\"character conversion failed\")",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_littera_scalar_helper(writer: &mut CodeWriter) {
    // D10.6: a bare `textus ↦ littera` is the text when it holds exactly
    // one character and fails otherwise (`⊥` recovers).
    for line in [
        "def _faber_littera_scalar(text, recover):",
        "    if len(text) == 1:",
        "        return text",
        "    if recover is not None:",
        "        return recover()",
        "    raise FaberError(\"character conversion failed\")",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_littera_number_helper(writer: &mut CodeWriter) {
    // D10.6: a bare `littera ↦ numerus` parses the digit; anything else
    // fails (`⊥` recovers).
    for line in [
        "def _faber_littera_number(text, lo, hi, recover):",
        "    if len(text) == 1 and \"0\" <= text <= \"9\":",
        "        value = ord(text) - 48",
        "        if lo <= value <= hi:",
        "            return value",
        "    if recover is not None:",
        "        return recover()",
        "    raise FaberError(\"character to integer conversion failed\")",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_littera_helper(writer: &mut CodeWriter) {
    // D10.6: `numerus ↦ littera via code` is the one scalar of a code
    // point; above U+10FFFF and on the surrogates it fails (`⊥` recovers).
    for line in [
        "def _faber_littera(code, recover):",
        "    if 0 <= code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF:",
        "        return chr(code)",
        "    if recover is not None:",
        "        return recover()",
        "    raise FaberError(\"character conversion failed\")",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_float_cell_helper(writer: &mut CodeWriter) {
    // N7e D1, D3: `↦ trapping<W>` is the conversion to the bare float,
    // checked once on its result: a NaN or a value at or past `tie` (where
    // the format rounds to infinity) takes the `⊥` recovery, raises
    // `FaberError` inside an error context, or traps with the program-logic
    // class (`70`) outside one — matching `clif-jit` and the MIR runner.
    for line in [
        "def _faber_fcell(value, tie, recover):",
        "    if value != value or abs(value) >= tie:",
        "        if recover is not None:",
        "            return recover()",
        "        raise FaberError(\"integer overflow\")",
        "    return value",
    ] {
        writer.writeln(line);
    }
    writer.newline();
    writer.writeln("def _faber_fcell_trap(value, tie):");
    writer.indented(|writer| {
        writer.writeln("if value != value or abs(value) >= tie:");
        writer.indented(|writer| {
            writer.writeln(&format!(
                "raise FaberTrap(\"integer overflow\", {})",
                crate::trap::program_logic_class()
            ));
        });
        writer.writeln("return value");
    });
    writer.newline();
}

fn write_float_int_helper(writer: &mut CodeWriter) {
    // D1.11 / D11.8: `fractus ↦ int<W>` truncates toward zero and fails on
    // NaN, ±Inf, or a truncation outside `W` (`⊥` recovers); never clamps.
    writer.writeln(
        "def _faber_float_int(value, lo, hi, recover, mode=None, _inf=float(\"inf\"), _ninf=float(\"-inf\")):",
    );
    writer.indented(|writer| {
        writer.writeln("if _ninf < value < _inf:");
        writer.indented(|writer| {
            // `via floor|ceil|half_even|trunc` names the rounding; a bare
            // call truncates. `round` is ties-to-even.
            writer.writeln("if mode == \"floor\":");
            writer.indented(|writer| writer.writeln("result = int(value // 1)"));
            writer.writeln("elif mode == \"ceil\":");
            writer.indented(|writer| writer.writeln("result = -int((-value) // 1)"));
            writer.writeln("elif mode == \"halfeven\":");
            writer.indented(|writer| writer.writeln("result = round(value)"));
            writer.writeln("else:");
            writer.indented(|writer| writer.writeln("result = int(value)"));
            writer.writeln("if lo <= result <= hi:");
            writer.indented(|writer| writer.writeln("return result"));
        });
        writer.writeln("if recover is not None:");
        writer.indented(|writer| writer.writeln("return recover()"));
        writer.writeln(&format!(
            "raise FaberError(\"{}\")",
            radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE
        ));
    });
    writer.newline();
    writer.writeln(
        "def _faber_float_int_trap(value, lo, hi, mode=None, _inf=float(\"inf\"), _ninf=float(\"-inf\")):",
    );
    writer.indented(|writer| {
        writer.writeln("if _ninf < value < _inf:");
        writer.indented(|writer| {
            writer.writeln("if mode == \"floor\":");
            writer.indented(|writer| writer.writeln("result = int(value // 1)"));
            writer.writeln("elif mode == \"ceil\":");
            writer.indented(|writer| writer.writeln("result = -int((-value) // 1)"));
            writer.writeln("elif mode == \"halfeven\":");
            writer.indented(|writer| writer.writeln("result = round(value)"));
            writer.writeln("else:");
            writer.indented(|writer| writer.writeln("result = int(value)"));
            writer.writeln("if lo <= result <= hi:");
            writer.indented(|writer| writer.writeln("return result"));
        });
        writer.writeln(&format!(
            "raise FaberTrap(\"{}\", {})",
            radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE,
            crate::trap::conversion_class()
        ));
    });
    writer.newline();
}

fn write_inf_float_helper(writer: &mut CodeWriter) {
    // A float rounds by the `via` clause (the runner's `float_rounding`,
    // trunc when none is named); only NaN and the infinities fail, and the
    // direction modes cannot make a finite float non-finite. `round` is
    // Python's half-even.
    writer.writeln("import math");
    writer.newline();
    for line in [
        "def _faber_float_inf(value, mode, recover):",
        "    if value == value and value not in (float(\"inf\"), float(\"-inf\")):",
        "        if mode == \"floor\":",
        "            return math.floor(value)",
        "        if mode == \"ceil\":",
        "            return math.ceil(value)",
        "        if mode == \"halfeven\":",
        "            return round(value)",
        "        return int(value)",
        "    if recover is not None:",
        "        return recover()",
        "    raise FaberError(\"float to integer conversion out of range\")",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_text_int_helper(writer: &mut CodeWriter) {
    // `textus ↦ numerus<W>`: the exact parse of `_faber_text_inf`, then the
    // range of `W`; a parse failure and an out-of-range value both fail.
    for line in [
        "def _faber_text_int(text, base, lo, hi, recover):",
        "    digits = text[1:] if text[:1] in (\"+\", \"-\") else text",
        "    if digits and all(ch in \"0123456789abcdef\"[:base] for ch in digits.lower()):",
        "        value = int(digits, base)",
        "        value = -value if text[:1] == \"-\" else value",
        "        if lo <= value <= hi:",
        "            return value",
        "        message = \"text to integer conversion out of range\"",
        "    else:",
        "        message = \"text to integer conversion failed\"",
        "    if recover is not None:",
        "        return recover()",
        "    raise FaberError(message)",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_text_float_helper(writer: &mut CodeWriter) {
    // Rust's float grammar: optional sign, then `inf`, `infinity`, `nan`
    // or decimal digits with an optional fraction and exponent; no
    // whitespace, no separators.
    for line in [
        "def _faber_text_float(text, recover):",
        "    import re",
        "    if re.fullmatch(r\"[+-]?(?:inf|infinity|nan|(?:[0-9]+\\.?[0-9]*|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\", text, re.IGNORECASE | re.ASCII):",
        "        return float(text)",
        "    if recover is not None:",
        "        return recover()",
        "    raise FaberError(\"text to float conversion failed\")",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_inf_text_helper(writer: &mut CodeWriter) {
    // Optional sign, then digits of the radix: no prefix, no separators,
    // no whitespace, any length (`int(...)` alone would accept all three).
    for line in [
        "def _faber_text_inf(text, base, recover):",
        "    digits = text[1:] if text[:1] in (\"+\", \"-\") else text",
        "    if digits and all(ch in \"0123456789abcdef\"[:base] for ch in digits.lower()):",
        "        value = int(digits, base)",
        "        return -value if text[:1] == \"-\" else value",
        "    if recover is not None:",
        "        return recover()",
        "    raise FaberError(\"text to integer conversion failed\")",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_valor_inf_helper(writer: &mut CodeWriter) {
    // A `valor` holds `int` payloads exactly; `bool` is excluded because
    // Python's `bool` is an `int` subclass.
    for line in [
        "def _faber_valor_inf(value, recover):",
        "    if type(value) is int:",
        "        return value",
        "    if recover is not None:",
        "        return recover()",
        "    raise FaberError(\"value to integer conversion failed\")",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_ordo_helper(writer: &mut CodeWriter) {
    // A payload-free member is its class object; a payload member is an
    // instance of it, so the table matches by identity then by class.
    for line in [
        "def _faber_ordo_value(value, table):",
        "    for member, number in table:",
        "        if value is member or isinstance(value, member):",
        "            return number",
        "    raise FaberError(\"enum member without a discriminant\")",
        "",
        "def _faber_ordo_name(value, table):",
        "    for member, name in table:",
        "        if value is member or isinstance(value, member):",
        "            return name",
        "    raise FaberError(\"enum member without a name\")",
        "",
        "def _faber_ordo_member(number, table, recover):",
        "    for value, member in table:",
        "        if value == number:",
        "            return member",
        "    if recover is not None:",
        "        return recover()",
        "    raise FaberError(\"integer does not name an enum member\")",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_inf_pack_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_inf_pack(value, base, width, recover):",
        "    if value < 0:",
        "        message = \"ascii packing cannot use a negative source\"",
        "    else:",
        "        digits = format(value, {16: \"x\", 8: \"o\", 2: \"b\"}[base])",
        "        if len(digits) <= width:",
        "            return digits.rjust(width, \"0\")",
        "        message = \"ascii packing exceeds the available width\"",
        "    if recover is not None:",
        "        return recover()",
        "    raise FaberError(message)",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

/// Convert a scalar source to text.
fn write_text_plan(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    kind: Source,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match kind {
        Source::Int => {
            writer.write("str(");
            write_source(codegen, source, writer)?;
            writer.write(")");
        }
        Source::Bool => {
            writer.write("(\"true\" if ");
            write_source(codegen, source, writer)?;
            writer.write(" else \"false\")");
        }
        Source::Decimal => {
            writer.write("_faber_dec_fmt(");
            crate::expr::write_dec(codegen, source, writer)?;
            writer.write(")");
        }
        Source::Float => {
            let f32 = matches!(
                crate::arith::display_kind(codegen, source),
                Some(crate::arith::Display::F32)
            );
            writer.write(if f32 {
                "_faber_f32_text("
            } else {
                "_faber_float_str("
            });
            write_source(codegen, source, writer)?;
            writer.write(")");
        }
        // A `littera` is already its one-scalar text.
        Source::Littera => write_source(codegen, source, writer)?,
        // `plan` reads text and a `valor` only as sources of `↦ inf`.
        Source::Text | Source::Valor | Source::Nil => {
            return Err(not_yet("conversion", "text to text conversion"));
        }
    }
    Ok(())
}

/// Convert a scalar source to one character.
fn write_littera_plan(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    plan: &Plan,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match plan.source {
        Source::Int if !plan.code => {
            writer.write("_faber_littera_digit(");
            write_source(codegen, source, writer)?;
            writer.write(", ");
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        Source::Text => {
            writer.write("_faber_littera_scalar(");
            write_source(codegen, source, writer)?;
            writer.write(", ");
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
        _ => {
            writer.write("_faber_littera(");
            write_source(codegen, source, writer)?;
            writer.write(", ");
            write_recovery(codegen, recovery, writer)?;
            writer.write(")");
            Ok(())
        }
    }
}

#[cfg(test)]
#[path = "convert_test.rs"]
mod refusal_tests;
