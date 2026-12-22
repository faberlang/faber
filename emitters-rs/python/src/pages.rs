//! 4 KiB page-aligned buffer (`pages[N]`) lowering for Python.
//!
//! A `pages[N]` value rides a flat `list[int]` of `1024 * N` unsigned 32-bit
//! words (`0..=0xFFFF_FFFF`), and the compiler-generated `words[32]` block
//! carrier produced by `p[blk]` rides a 32-element `list[int]`.

use crate::PythonCodegen;
use crate::error::not_yet;
use crate::expr::generate_expr;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{HirBinOp, HirConversionTarget, HirExpression, HirExpressionKind, HirUnOp};
use radix_types::{BitsWidth, Primitive, Type, TypeId};

const HELPERS: &str = r#"def _faber_pages_block(buf, index, block_count):
    if 0 <= index < block_count:
        start = index * 32
        return buf[start:start + 32]
    raise FaberTrap("pages block index out of bounds", {trap_class})

def _faber_pages_lane(block, index):
    if 0 <= index < 32:
        return block[index]
    raise FaberTrap("pages lane index out of bounds", {trap_class})

def _faber_pages_and(lhs, rhs):
    return [a & b for a, b in zip(lhs, rhs)]

def _faber_pages_or(lhs, rhs):
    return [a | b for a, b in zip(lhs, rhs)]

def _faber_pages_xor(lhs, rhs):
    return [a ^ b for a, b in zip(lhs, rhs)]

def _faber_pages_not(buf):
    return [(~w) & 0xFFFFFFFF for w in buf]

def _faber_pages_to_w32(buf):
    return [buf[i:i + 32] for i in range(0, len(buf), 32)]

def _faber_pages_from_w32(blocks, word_count, recover):
    flat = [w for blk in blocks for w in blk]
    if len(flat) != word_count:
        if recover is None:
            raise FaberError("pages w32 list length mismatch")
        return recover()
    return [w & 0xFFFFFFFF for w in flat]

def _faber_pages_from_b32(items, word_count, recover):
    if len(items) != word_count:
        if recover is None:
            raise FaberError("pages b32 list length mismatch")
        return recover()
    return [w & 0xFFFFFFFF for w in items]

def _faber_pages_to_b8(buf, big):
    out = []
    if big:
        for w in buf:
            out.append((w >> 24) & 0xFF)
            out.append((w >> 16) & 0xFF)
            out.append((w >> 8) & 0xFF)
            out.append(w & 0xFF)
    else:
        for w in buf:
            out.append(w & 0xFF)
            out.append((w >> 8) & 0xFF)
            out.append((w >> 16) & 0xFF)
            out.append((w >> 24) & 0xFF)
    return out

def _faber_pages_from_b8(items, byte_count, big, recover):
    if len(items) != byte_count:
        if recover is None:
            raise FaberError("pages b8 list length mismatch")
        return recover()
    out = []
    if big:
        for i in range(0, byte_count, 4):
            out.append(((items[i] & 0xFF) << 24) | ((items[i + 1] & 0xFF) << 16) | ((items[i + 2] & 0xFF) << 8) | (items[i + 3] & 0xFF))
    else:
        for i in range(0, byte_count, 4):
            out.append((items[i] & 0xFF) | ((items[i + 1] & 0xFF) << 8) | ((items[i + 2] & 0xFF) << 16) | ((items[i + 3] & 0xFF) << 24))
    return out
"#;

/// Rendered page-buffer helpers with the program-logic trap class substituted.
#[must_use]
pub(crate) fn helpers_text() -> String {
    HELPERS.replace(
        "{trap_class}",
        &crate::trap::program_logic_class().to_string(),
    )
}

/// Whether the module uses any `Type::Pages` type.
#[must_use]
pub(crate) fn module_uses(codegen: &PythonCodegen<'_>) -> bool {
    codegen.types.first_authored_pages().is_some()
}

/// Whether `ty` peels to `Type::Pages { .. }`.
pub(crate) fn is_pages(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    matches!(crate::arith::peel_type(codegen, ty), Type::Pages { .. })
}

/// Concrete page count `N` of `Type::Pages { count }`, or `Err` if symbolic.
pub(crate) fn pages_count(
    codegen: &PythonCodegen<'_>,
    ty: TypeId,
) -> Result<Option<u64>, CodegenError> {
    let Type::Pages { count } = crate::arith::peel_type(codegen, ty) else {
        return Ok(None);
    };
    match radix_types::evaluate_index_dimension(*count, codegen.types) {
        Ok(Some(n)) if n >= 1 => Ok(Some(n)),
        _ => Err(not_yet("pages", "symbolic pages count")),
    }
}

/// Whether `ty` peels to the 32-word (`bits[1024]`) page-block carrier.
pub(crate) fn is_page_block(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        crate::arith::peel_type(codegen, ty),
        Type::Bits(BitsWidth::Width(1024))
    )
}

/// Emit `p[blk]` (page block read) or `blk[lane]` (lane read) when applicable.
pub(crate) fn write_index(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(recv_ty) = recv.ty else {
        return Ok(false);
    };
    if let Some(n) = pages_count(codegen, recv_ty)? {
        writer.write("_faber_pages_block(");
        generate_expr(codegen, recv, writer)?;
        writer.write(", ");
        generate_expr(codegen, index, writer)?;
        writer.write(&format!(", {})", n * 32));
        return Ok(true);
    }
    if is_page_block(codegen, recv_ty) {
        writer.write("_faber_pages_lane(");
        generate_expr(codegen, recv, writer)?;
        writer.write(", ");
        generate_expr(codegen, index, writer)?;
        writer.write(")");
        return Ok(true);
    }
    Ok(false)
}

/// Emit unary `∼p` on a `pages[N]` operand.
pub(crate) fn write_not(
    codegen: &PythonCodegen<'_>,
    op: HirUnOp,
    inner: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if op != HirUnOp::BitNot || !inner.ty.is_some_and(|ty| is_pages(codegen, ty)) {
        return Ok(false);
    }
    writer.write("_faber_pages_not(");
    generate_expr(codegen, inner, writer)?;
    writer.write(")");
    Ok(true)
}

/// Emit binary bitwise (`∧`, `∨`, `⊻`) and equality (`≡`, `≢`) ops on `pages[N]`.
pub(crate) fn write_binary(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !lhs.ty.is_some_and(|ty| is_pages(codegen, ty)) {
        return Ok(false);
    }
    match op {
        HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => {
            let helper = match op {
                HirBinOp::BitAnd => "_faber_pages_and(",
                HirBinOp::BitOr => "_faber_pages_or(",
                _ => "_faber_pages_xor(",
            };
            writer.write(helper);
            generate_expr(codegen, lhs, writer)?;
            writer.write(", ");
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            Ok(true)
        }
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq => {
            let token = if matches!(op, HirBinOp::Eq | HirBinOp::StrictEq) {
                " == "
            } else {
                " != "
            };
            writer.write("(");
            generate_expr(codegen, lhs, writer)?;
            writer.write(token);
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Whether a `pages[N]` conversion can fail at runtime (`None` if not a pages conversion).
pub(crate) fn conversion_can_fail(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
) -> Option<bool> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        recovery,
        route: None,
        implicit: None,
        ..
    } = &expr.kind
    else {
        return None;
    };
    let source_ty = source.ty?;
    let src_pages = is_pages(codegen, source_ty);
    let dst_pages = is_pages(codegen, *target);
    if !src_pages && !dst_pages {
        return None;
    }
    if src_pages {
        Some(false)
    } else {
        Some(recovery.is_none())
    }
}

fn list_bits_elem(codegen: &PythonCodegen<'_>, ty: TypeId) -> Option<BitsWidth> {
    match crate::arith::peel_type(codegen, ty) {
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } => {
            match crate::arith::peel_type(codegen, *elem) {
                Type::Bits(width) => Some(*width),
                _ => None,
            }
        }
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => Some(BitsWidth::B8),
        _ => None,
    }
}

fn endian(codegen: &PythonCodegen<'_>, params: &[radix_lexer::Symbol]) -> Option<bool> {
    params
        .iter()
        .find_map(|param| match codegen.resolve_symbol(*param) {
            "le" => Some(false),
            "be" => Some(true),
            _ => None,
        })
}

fn render(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> Result<String, CodegenError> {
    let mut writer = CodeWriter::new();
    generate_expr(codegen, expr, &mut writer)?;
    Ok(writer.finish())
}

/// Emit `↦` conversions involving `pages[N]`, or `Ok(false)` otherwise.
pub(crate) fn generate_conversio(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        recovery,
        route: None,
        implicit: None,
    } = &expr.kind
    else {
        return Ok(false);
    };
    let Some(source_ty) = source.ty else {
        return Ok(false);
    };
    let src_n = pages_count(codegen, source_ty)?;
    let dst_n = pages_count(codegen, *target)?;
    if src_n.is_none() && dst_n.is_none() {
        return Ok(false);
    }

    // 1. pages[N] -> pages[N] (identity / clone)
    if src_n.is_some() && dst_n.is_some() {
        writer.write("list(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
        return Ok(true);
    }

    // 2. pages[N] -> list<b32> | list<b8> via le|be
    if src_n.is_some() {
        match list_bits_elem(codegen, *target) {
            Some(BitsWidth::B32) => {
                writer.write("list(");
                generate_expr(codegen, source, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(BitsWidth::Width(1024)) => {
                writer.write("_faber_pages_to_w32(");
                generate_expr(codegen, source, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(BitsWidth::B8) => {
                let big = endian(codegen, params).ok_or_else(|| {
                    not_yet("pages_conversion", "pages to list<b8> without endianness")
                })?;
                writer.write("_faber_pages_to_b8(");
                generate_expr(codegen, source, writer)?;
                writer.write(if big { ", True)" } else { ", False)" });
                return Ok(true);
            }
            _ => {
                return Err(not_yet(
                    "pages_conversion",
                    "unsupported pages target conversion",
                ));
            }
        }
    }

    // 3. list<b32> | list<b8> via le|be -> pages[N]
    let Some(n) = dst_n else {
        return Err(not_yet("pages_conversion", "missing pages count"));
    };
    let recover = match recovery.as_deref() {
        Some(fb) => format!("lambda: {}", render(codegen, fb)?),
        None => "None".to_owned(),
    };
    match list_bits_elem(codegen, source_ty) {
        Some(BitsWidth::Width(1024)) => {
            let src = render(codegen, source)?;
            writer.write(&format!(
                "_faber_pages_from_w32({src}, {}, {recover})",
                n * 1024
            ));
            Ok(true)
        }
        Some(BitsWidth::B32) => {
            let src = render(codegen, source)?;
            writer.write(&format!(
                "_faber_pages_from_b32({src}, {}, {recover})",
                n * 1024
            ));
            Ok(true)
        }
        Some(BitsWidth::B8) => {
            let big = endian(codegen, params).ok_or_else(|| {
                not_yet("pages_conversion", "list<b8> to pages without endianness")
            })?;
            let src = render(codegen, source)?;
            writer.write(&format!(
                "_faber_pages_from_b8({src}, {}, {}, {recover})",
                n * 4096,
                if big { "True" } else { "False" }
            ));
            Ok(true)
        }
        _ => Err(not_yet(
            "pages_conversion",
            "unsupported pages source conversion",
        )),
    }
}
