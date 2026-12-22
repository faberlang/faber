//! Raw-bits (`b8 b16 b32 b64`) support for the Swift tier (need 6a13d711).
//!
//! A `bN` is exactly N bits and is carried as the same-width unsigned Swift
//! integer (`UInt8` `UInt16` `UInt32` `UInt64`). Equality, unsigned ordering,
//! `&` `|` `^` and `~` are native at the type's width. Two things are not:
//!
//! - Swift's `<<` and `>>` are smart shifts: an over-shift gives 0, but a
//!   NEGATIVE count shifts the other way. A `bN` shift calls the checked
//!   helper below, which traps on a negative count with the runner's message.
//! - Display is hex at full width, not Swift's decimal description.
//!
//! The helper block is emitted once into the prologue of a program that uses
//! either.

use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::HirExpression;
use radix_types::{BitsWidth, NumericWidth, Primitive, Type, TypeId};

/// Swift source of the bits helpers, emitted once into the prologue of a
/// program that shifts or shows a `bN`.
pub(crate) const BITS_HELPER: &str = r#"func faberBitsHex<T: FixedWidthInteger & UnsignedInteger>(_ value: T) -> String {
    let digits = String(value, radix: 16)
    return "0x" + String(repeating: "0", count: T.bitWidth / 4 - digits.count) + digits
}

func faberBitsShl<T: FixedWidthInteger & UnsignedInteger>(_ value: T, _ count: Int) -> T {
    if count < 0 { faberFail("negative shift count", 70) }
    return value << count
}

func faberBitsShr<T: FixedWidthInteger & UnsignedInteger>(_ value: T, _ count: Int) -> T {
    if count < 0 { faberFail("negative shift count", 70) }
    return value >> count
}"#;

/// The Swift unsigned carrier of a raw-bits width.
pub(crate) fn carrier(width: BitsWidth) -> &'static str {
    match width {
        BitsWidth::B8 => "UInt8",
        BitsWidth::B16 => "UInt16",
        BitsWidth::B32 => "UInt32",
        BitsWidth::B64 | BitsWidth::Width(_) => "UInt64",
    }
}

/// The width of a raw-bits type, seen through aliases and references.
pub(crate) fn bits_width(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> Option<BitsWidth> {
    loop {
        match codegen.ty(ty) {
            Type::Ref(_, inner) | Type::Alias(_, inner) => ty = *inner,
            Type::Bits(width) => return Some(*width),
            _ => return None,
        }
    }
}

/// A Swift `String` expression showing `value` of raw-bits type `ty` as hex at
/// full width, or `None` when `ty` is not a raw-bits type. Marks the helper
/// as needed.
pub(crate) fn show_bits(codegen: &SwiftCodegen<'_>, value: &str, ty: TypeId) -> Option<String> {
    bits_width(codegen, ty)?;
    codegen.uses_bits_helper.set(true);
    Some(format!("faberBitsHex({value})"))
}

/// The type behind aliases and references.
fn resolved<'a>(codegen: &'a SwiftCodegen<'_>, mut ty: TypeId) -> &'a Type {
    loop {
        match codegen.ty(ty) {
            Type::Ref(_, inner) | Type::Alias(_, inner) => ty = *inner,
            other => return other,
        }
    }
}

/// How a same-width conversion reaches the other carrier.
enum Reinterpret {
    /// The carriers are the same unsigned integer: the value is its own result.
    Same,
    /// `Int8(bitPattern: x)` / `UInt8(bitPattern: x)`.
    IntBitPattern(&'static str),
    /// `Float(bitPattern: x)` / `Double(bitPattern: x)`.
    FloatFromBits(&'static str),
    /// `x.bitPattern`.
    FloatToBits,
}

fn unsigned_width(width: NumericWidth) -> Option<BitsWidth> {
    match width {
        NumericWidth::U8 => Some(BitsWidth::B8),
        NumericWidth::U16 => Some(BitsWidth::B16),
        NumericWidth::U32 => Some(BitsWidth::B32),
        NumericWidth::U64 => Some(BitsWidth::B64),
        _ => None,
    }
}

fn signed_swift(width: NumericWidth) -> Option<(BitsWidth, &'static str)> {
    match width {
        NumericWidth::I8 => Some((BitsWidth::B8, "Int8")),
        NumericWidth::I16 => Some((BitsWidth::B16, "Int16")),
        NumericWidth::I32 => Some((BitsWidth::B32, "Int32")),
        NumericWidth::I64 => Some((BitsWidth::B64, "Int64")),
        _ => None,
    }
}

/// The float of `width` bits that has a Swift carrier here (`f32`, `f64`).
fn float_swift(width: NumericWidth) -> Option<(BitsWidth, &'static str)> {
    match width {
        NumericWidth::F32 => Some((BitsWidth::B32, "Float")),
        NumericWidth::F64 => Some((BitsWidth::B64, "Double")),
        _ => None,
    }
}

fn refusal(source: &Type, target: &Type) -> CodegenError {
    CodegenError::not_yet(
        format!("the raw-bits conversion {source:?} to {target:?} is not emitted by Swift codegen"),
        vec![DiagnosticArg::new(
            "issue",
            "bits_conversion_unsupported_on_target",
        )],
    )
}

/// Emit a `↦` that has a raw-bits type on either side. Same-width unsigned,
/// signed and float (`f32`, `f64`) pairs reinterpret the pattern, as the
/// runner's `reinterpret_bits`; every other pair declines by name. Returns
/// `Ok(false)` when neither side is a `bN`.
pub(crate) fn try_generate_bits_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = source.ty else {
        return Ok(false);
    };
    let from = resolved(codegen, source_ty);
    let to = resolved(codegen, target_ty);
    if !matches!(from, Type::Bits(_)) && !matches!(to, Type::Bits(_)) {
        return Ok(false);
    }
    let route = match (from, to) {
        (Type::Bits(a), Type::Bits(b)) if a == b => Some(Reinterpret::Same),
        (Type::Bits(width), Type::SizedNumeric(Primitive::Int, other))
        | (Type::SizedNumeric(Primitive::Int, other), Type::Bits(width))
            if unsigned_width(*other) == Some(*width) =>
        {
            Some(Reinterpret::Same)
        }
        (Type::Bits(width), Type::SizedNumeric(Primitive::Int, other)) => signed_swift(*other)
            .filter(|(w, _)| w == width)
            .map(|(_, ty)| Reinterpret::IntBitPattern(ty)),
        (Type::SizedNumeric(Primitive::Int, other), Type::Bits(width)) => signed_swift(*other)
            .filter(|(w, _)| w == width)
            .map(|(_, _)| Reinterpret::IntBitPattern(carrier(*width))),
        (Type::Bits(width), Type::SizedNumeric(Primitive::Float, other)) => float_swift(*other)
            .filter(|(w, _)| w == width)
            .map(|(_, ty)| Reinterpret::FloatFromBits(ty)),
        (Type::Bits(BitsWidth::B64), Type::Primitive(Primitive::Float)) => {
            Some(Reinterpret::FloatFromBits("Double"))
        }
        (Type::SizedNumeric(Primitive::Float, other), Type::Bits(width)) => float_swift(*other)
            .filter(|(w, _)| w == width)
            .map(|_| Reinterpret::FloatToBits),
        (Type::Primitive(Primitive::Float), Type::Bits(BitsWidth::B64)) => {
            Some(Reinterpret::FloatToBits)
        }
        _ => None,
    };
    let Some(route) = route else {
        return Err(refusal(from, to));
    };
    match route {
        Reinterpret::Same => crate::expr::generate_expr(codegen, source, writer)?,
        Reinterpret::IntBitPattern(ty) | Reinterpret::FloatFromBits(ty) => {
            writer.write(&format!("{ty}(bitPattern: "));
            crate::expr::generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        Reinterpret::FloatToBits => {
            writer.write("(");
            crate::expr::generate_expr(codegen, source, writer)?;
            writer.write(").bitPattern");
        }
    }
    Ok(true)
}

/// Same-width list pattern bridges supported by the runtime planner.
pub(crate) fn list_reinterpretation(
    codegen: &SwiftCodegen<'_>,
    source: TypeId,
    target: TypeId,
) -> Option<&'static str> {
    let from = match resolved(codegen, source) {
        Type::Array(element) | Type::BoundedArray { element, .. } => resolved(codegen, *element),
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => &Type::Bits(BitsWidth::B8),
        _ => return None,
    };
    let to = resolved(codegen, target);
    match (from, to) {
        (Type::Bits(BitsWidth::B8), Type::SizedNumeric(Primitive::Int, NumericWidth::I8)) => {
            Some("Int8(bitPattern: $0)")
        }
        (Type::Bits(BitsWidth::B16), Type::SizedNumeric(Primitive::Int, NumericWidth::I16)) => {
            Some("Int16(bitPattern: $0)")
        }
        (Type::Bits(BitsWidth::B32), Type::SizedNumeric(Primitive::Int, NumericWidth::I32)) => {
            Some("Int32(bitPattern: $0)")
        }
        (Type::Bits(BitsWidth::B64), Type::SizedNumeric(Primitive::Int, NumericWidth::I64)) => {
            Some("Int64(bitPattern: $0)")
        }
        (Type::SizedNumeric(Primitive::Int, NumericWidth::I8), Type::Bits(BitsWidth::B8)) => {
            Some("UInt8(bitPattern: $0)")
        }
        (Type::SizedNumeric(Primitive::Int, NumericWidth::I16), Type::Bits(BitsWidth::B16)) => {
            Some("UInt16(bitPattern: $0)")
        }
        (Type::SizedNumeric(Primitive::Int, NumericWidth::I32), Type::Bits(BitsWidth::B32)) => {
            Some("UInt32(bitPattern: $0)")
        }
        (Type::SizedNumeric(Primitive::Int, NumericWidth::I64), Type::Bits(BitsWidth::B64)) => {
            Some("UInt64(bitPattern: $0)")
        }
        (Type::Bits(BitsWidth::B32), Type::SizedNumeric(Primitive::Float, NumericWidth::F32)) => {
            Some("Float(bitPattern: $0)")
        }
        (
            Type::Bits(BitsWidth::B64),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
            | Type::Primitive(Primitive::Float),
        ) => Some("Double(bitPattern: $0)"),
        (
            Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
            | Type::Primitive(Primitive::Float),
            Type::Bits(BitsWidth::B64),
        ) => Some("$0.bitPattern"),
        _ => None,
    }
}

#[cfg(test)]
#[path = "bits_test.rs"]
mod tests;

/// Decode byte streams into wider raw-bit elements. Other regrouping pairs
/// remain behind the shared refusal until their carriers are supported.
pub(crate) fn try_decode_bytes_list(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    hint: Option<radix_codegen_shared::hints::EndianHint>,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(hint) = hint else { return Ok(false) };
    let Some(source_ty) = source.ty else {
        return Ok(false);
    };
    let Type::Array(from) = resolved(codegen, source_ty) else {
        return Ok(false);
    };
    if !matches!(resolved(codegen, *from), Type::Bits(BitsWidth::B8)) {
        return Ok(false);
    }
    let Type::Array(to) = resolved(codegen, target) else {
        return Ok(false);
    };
    let (size, swift) = match resolved(codegen, *to) {
        Type::Bits(BitsWidth::B16) => (2, "UInt16"),
        Type::Bits(BitsWidth::B32) => (4, "UInt32"),
        Type::Bits(BitsWidth::B64) => (8, "UInt64"),
        _ => return Ok(false),
    };
    let catchable = codegen.in_call_default.get() || codegen.at_read_try() == "try ";
    let throws_failure = recovery.is_none() && catchable;
    if recovery.is_none() {
        if throws_failure {
            codegen.uses_runtime_error.set(true);
        } else {
            codegen.uses_trap_helpers.set(true);
        }
    }
    let mut body = CodeWriter::new();
    body.write("let _fabbytes = ");
    // The `throws` closure carries a failable source's failure to the
    // surrounding handler, `⇥` frame or `⊥` default, so the source spells
    // `try`. Inside a `call ⊥ default` body it must not take the body's own
    // `try?`: that leaves `_fabbytes` optional where the loop counts and
    // subscripts it. The closure's throw is caught by the `try?` wrapping the
    // default body, which then yields the default.
    codegen.within_throwing_closure(|| crate::expr::generate_expr(codegen, source, &mut body))?;
    body.write(&format!("; guard _fabbytes.count % {size} == 0 else {{ "));
    if let Some(recovery) = recovery {
        body.write("return ");
        crate::expr::generate_expr(codegen, recovery, &mut body)?;
    } else if throws_failure {
        body.write("throw FaberRuntimeError.error(\"bits list length mismatch\")");
    } else {
        body.write("faberFail(\"bits list length mismatch\", 70)");
    }
    body.write(&format!(" }}; var _fabresult: [{swift}] = []; for _faboffset in Swift.stride(from: 0, to: _fabbytes.count, by: {size}) {{ let _fabword: UInt64 = "));
    for index in 0..size {
        if index != 0 {
            body.write(" | ");
        }
        let shift = match hint {
            radix_codegen_shared::hints::EndianHint::Le => index * 8,
            radix_codegen_shared::hints::EndianHint::Be => (size - 1 - index) * 8,
        };
        body.write(&format!(
            "(UInt64(_fabbytes[_faboffset + {index}]) << {shift})"
        ));
    }
    body.write(&format!(
        "; _fabresult.append({swift}(truncatingIfNeeded: _fabword)) }}; return _fabresult"
    ));
    let body = body.finish();
    let (expr_try, has_await) = crate::expr::collection::swift_expr_escaping_effects(&body);
    let throws = throws_failure || expr_try;
    if throws && !codegen.in_call_default.get() {
        writer.write("try ");
    }
    if has_await {
        writer.write("await ");
    }
    let async_kw = if has_await { " async" } else { "" };
    let throws_kw = if throws { " throws" } else { "" };
    writer.write(&format!(
        "({{ (){async_kw}{throws_kw} -> [{swift}] in {body} }})()"
    ));
    Ok(true)
}
