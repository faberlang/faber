//! Bulk raw-bits list conversions for the TypeScript backend.
//!
//! Two families of `list<bN>` conversions share the byte stream:
//!
//! - `list<b8> ↔ list<E> via le|be` reads (or writes) the bytes as 16- or
//!   32-bit integer, float or raw-bits elements through a `DataView`; a byte
//!   count that does not fill whole elements is the conversion's failure (the
//!   `⊥` default, else a throw).
//! - `text ↔ list<b16>` and `text ↔ list<b32>` are the UTF-16 and UTF-32
//!   encode and decode; a decode of units that are not valid text fails the
//!   same way. The 8-bit pair (UTF-8) is the byte-list row elsewhere.
//!
//! Raw-bits elements are unsigned `number`s, so an element read as `b16` or
//! `b32` is the unsigned pattern, exactly what the runner prints.

use super::generate_expr;
use crate::module::TsCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::HirExpression;
use radix_types::{BitsWidth, NumericWidth, Primitive, Type, TypeId};

/// The size and `DataView` accessors of one multi-byte list element.
#[derive(Clone, Copy)]
struct Unit {
    /// Bytes per element.
    bytes: usize,
    /// `getUint16`, `getFloat32`, ... without the `get`/`set` prefix.
    accessor: &'static str,
}

/// How one side of a list conversion is carried.
#[derive(Clone, Copy)]
enum Side {
    /// One byte per element (`b8`, `u8`, the byte list).
    Byte,
    /// 16- or 32-bit raw-bits unit, a `number` holding the unsigned pattern.
    Bits(BitsWidth),
    /// A multi-byte numeric element read through a `DataView`.
    Wide(Unit),
}

fn peel<'a>(codegen: &TsCodegen<'a>, ty: TypeId) -> &'a Type {
    codegen.types.get(codegen.types.peel_access_marker(ty).1)
}

/// The element classification of a list type, `None` for any other type.
fn list_side(codegen: &TsCodegen<'_>, ty: Option<TypeId>) -> Option<Side> {
    let element = match peel(codegen, ty?) {
        Type::Array(element) => *element,
        Type::Primitive(Primitive::Bytes) => return Some(Side::Byte),
        _ => return None,
    };
    match peel(codegen, element) {
        Type::Bits(BitsWidth::B8) | Type::SizedNumeric(Primitive::Int, NumericWidth::U8) => {
            Some(Side::Byte)
        }
        Type::Bits(width @ (BitsWidth::B16 | BitsWidth::B32)) => Some(Side::Bits(*width)),
        Type::SizedNumeric(kind, width) => {
            let (bytes, accessor) = match (kind, width) {
                (Primitive::Int, NumericWidth::I16) => (2, "Int16"),
                (Primitive::Int, NumericWidth::U16) => (2, "Uint16"),
                (Primitive::Int, NumericWidth::I32) => (4, "Int32"),
                (Primitive::Int, NumericWidth::U32) => (4, "Uint32"),
                (Primitive::Float, NumericWidth::F32) => (4, "Float32"),
                (Primitive::Float, NumericWidth::F64) => (8, "Float64"),
                _ => return None,
            };
            Some(Side::Wide(Unit { bytes, accessor }))
        }
        _ => None,
    }
}

fn unit_of(side: Side) -> Option<Unit> {
    match side {
        Side::Byte => None,
        Side::Bits(BitsWidth::B16) => Some(Unit {
            bytes: 2,
            accessor: "Uint16",
        }),
        Side::Bits(_) => Some(Unit {
            bytes: 4,
            accessor: "Uint32",
        }),
        Side::Wide(unit) => Some(unit),
    }
}

fn is_text(codegen: &TsCodegen<'_>, ty: Option<TypeId>) -> bool {
    ty.is_some_and(|ty| matches!(peel(codegen, ty), Type::Primitive(Primitive::String)))
}

/// The failure of a bulk conversion: the `⊥` default, else a throw of `message`.
fn write_failure(
    codegen: &TsCodegen<'_>,
    recovery: Option<&HirExpression>,
    message: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(fallback) = recovery {
        writer.write("return ");
        generate_expr(codegen, fallback, writer)?;
        writer.write(";");
    } else {
        writer.write(&format!("throw __faberRaise(\"{message}\",70,false);"));
    }
    Ok(())
}

/// Whether [`try_generate`] lowers the width-changing list conversion
/// `source ↦ target` that carries a byte-order hint.
pub(super) fn handles_width_change(
    codegen: &TsCodegen<'_>,
    source: Option<TypeId>,
    target: TypeId,
) -> bool {
    matches!(
        (list_side(codegen, source), list_side(codegen, Some(target))),
        (Some(Side::Byte), Some(Side::Bits(_) | Side::Wide(_)))
            | (Some(Side::Bits(_) | Side::Wide(_)), Some(Side::Byte))
    )
}

/// Emits the bulk list conversion `source ↦ target` when it is a byte-order
/// reinterpretation or a UTF-16 / UTF-32 text conversion; `false` (nothing
/// written) for any other pair.
pub(super) fn try_generate(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    little: Option<bool>,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let from = list_side(codegen, source.ty);
    let to = list_side(codegen, Some(target));
    if let (Some(little), Some(from), Some(to)) = (little, from, to) {
        match (from, to) {
            (Side::Byte, Side::Bits(_) | Side::Wide(_)) => {
                let Some(unit) = unit_of(to) else {
                    return Ok(false);
                };
                write_decode(codegen, source, unit, little, recovery, writer)?;
                return Ok(true);
            }
            (Side::Bits(_) | Side::Wide(_), Side::Byte) => {
                let Some(unit) = unit_of(from) else {
                    return Ok(false);
                };
                write_encode(codegen, source, unit, little, writer)?;
                return Ok(true);
            }
            _ => {}
        }
    }
    match (
        from,
        is_text(codegen, source.ty),
        to,
        is_text(codegen, Some(target)),
    ) {
        (Some(Side::Bits(width)), _, _, true) => {
            write_text_decode(codegen, source, width, recovery, writer)?;
            Ok(true)
        }
        (_, true, Some(Side::Bits(width)), _) => {
            write_text_encode(codegen, source, width, writer)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// `lista<b8> ↦ lista<E> via le|be`.
fn write_decode(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    unit: Unit,
    little: bool,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Unit { bytes, accessor } = unit;
    writer.write("((b: number[]) => { ");
    writer.write(&format!("if (b.length % {bytes} !== 0) {{ "));
    write_failure(
        codegen,
        recovery,
        "list conversion byte count does not fill the element width",
        writer,
    )?;
    writer.write(" } ");
    writer.write("const v = new DataView(new Uint8Array(b).buffer); const out: number[] = []; ");
    writer.write(&format!(
        "for (let i = 0; i < b.length; i += {bytes}) {{ out.push(v.get{accessor}(i, {little})); }} return out; }})("
    ));
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// `list<E> ↦ list<b8> via le|be`.
fn write_encode(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    unit: Unit,
    little: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Unit { bytes, accessor } = unit;
    writer.write(&format!(
        "((a: number[]) => {{ const v = new DataView(new ArrayBuffer(a.length * {bytes})); \
         a.forEach((x, i) => v.set{accessor}(i * {bytes}, x, {little})); \
         return Array.from(new Uint8Array(v.buffer)); }})("
    ));
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// `lista<b16|b32> ↦ textus`: units that are not valid text fail.
fn write_text_decode(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    width: BitsWidth,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("((u: number[]) => { try { ");
    if width == BitsWidth::B16 {
        writer.write(
            "return new TextDecoder(\"utf-16le\", { fatal: true, ignoreBOM: true }).decode(Uint16Array.from(u)); ",
        );
    } else {
        writer.write(
            "return u.map((c) => { if (c > 0x10ffff || (c >= 0xd800 && c <= 0xdfff)) { throw __faberRaise(\"utf-32 unit\",70,false); } return String.fromCodePoint(c); }).join(\"\"); ",
        );
    }
    writer.write("} catch { ");
    write_failure(
        codegen,
        recovery,
        "bits list to text conversion failed",
        writer,
    )?;
    writer.write(" } })(");
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// `text ↦ list<b16|b32>`: the UTF-16 code units or the code points.
fn write_text_encode(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    width: BitsWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if width == BitsWidth::B16 {
        writer
            .write("((s: string) => Array.from({ length: s.length }, (_, i) => s.charCodeAt(i)))(");
    } else {
        writer.write("((s: string) => Array.from(s, (c) => c.codePointAt(0) as number))(");
    }
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// The byte order a conversion's `via` names: `Some(true)` for `Le`,
/// `Some(false)` for `Be`.
pub(super) fn little_endian(hint: Option<super::EndianHint>) -> Option<bool> {
    hint.map(|hint| matches!(hint, super::EndianHint::Le))
}
