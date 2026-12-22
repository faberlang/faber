//! 4 KiB page-aligned buffer (`pages[N]`) lowering for TypeScript.
//!
//! A `pages[N]` value rides a `Uint32Array` of `1024 * N` unsigned 32-bit words,
//! and the compiler-generated `words[32]` block carrier produced by `p[blk]`
//! rides a 32-element `Uint32Array`.

use super::{
    CodeWriter, CodegenError, HirBinOp, HirExpression, HirUnOp, TsCodegen, generate_expr,
    normalize_receiver_type, write_array_index,
};
use radix_diagnostics::DiagnosticArg;
use radix_types::{BitsWidth, Primitive, Type};

const HELPERS: &str = r#"function __faberPagesBlock(buf: Uint32Array, index: number, blockCount: number): Uint32Array {
    if (!Number.isInteger(index) || index < 0 || index >= blockCount) {
        throw __faberRaise("pages block index out of bounds", {trap_class}, false);
    }
    const start = index * 32;
    return buf.slice(start, start + 32);
}

function __faberPagesLane(block: Uint32Array, index: number): number {
    if (!Number.isInteger(index) || index < 0 || index >= 32) {
        throw __faberRaise("pages lane index out of bounds", {trap_class}, false);
    }
    return block[index] >>> 0;
}

function __faberPagesEq(lhs: Uint32Array, rhs: Uint32Array): boolean {
    if (lhs.length !== rhs.length) return false;
    for (let i = 0; i < lhs.length; i++) {
        if (lhs[i] !== rhs[i]) return false;
    }
    return true;
}

function __faberPagesAnd(lhs: Uint32Array, rhs: Uint32Array): Uint32Array {
    const out = new Uint32Array(lhs.length);
    for (let i = 0; i < lhs.length; i++) out[i] = (lhs[i] & rhs[i]) >>> 0;
    return out;
}

function __faberPagesOr(lhs: Uint32Array, rhs: Uint32Array): Uint32Array {
    const out = new Uint32Array(lhs.length);
    for (let i = 0; i < lhs.length; i++) out[i] = (lhs[i] | rhs[i]) >>> 0;
    return out;
}

function __faberPagesXor(lhs: Uint32Array, rhs: Uint32Array): Uint32Array {
    const out = new Uint32Array(lhs.length);
    for (let i = 0; i < lhs.length; i++) out[i] = (lhs[i] ^ rhs[i]) >>> 0;
    return out;
}

function __faberPagesNot(buf: Uint32Array): Uint32Array {
    const out = new Uint32Array(buf.length);
    for (let i = 0; i < buf.length; i++) out[i] = (~buf[i]) >>> 0;
    return out;
}

function __faberPagesToW32(buf: Uint32Array): Uint32Array[] {
    const out: Uint32Array[] = [];
    for (let i = 0; i < buf.length; i += 32) out.push(buf.slice(i, i + 32));
    return out;
}

function __faberPagesFromW32(blocks: Uint32Array[], wordCount: number, recover?: () => Uint32Array): Uint32Array {
    let total = 0;
    for (const blk of blocks) total += blk.length;
    if (total !== wordCount) {
        if (recover !== undefined) return recover();
        throw __faberRaise("pages w32 list length mismatch", {conv_class}, false);
    }
    const out = new Uint32Array(wordCount);
    let off = 0;
    for (const blk of blocks) { out.set(blk, off); off += blk.length; }
    return out;
}

function __faberPagesFromB32(items: number[], wordCount: number, recover?: () => Uint32Array): Uint32Array {
    if (items.length !== wordCount) {
        if (recover !== undefined) return recover();
        throw __faberRaise("pages b32 list length mismatch", {conv_class}, false);
    }
    const out = new Uint32Array(wordCount);
    for (let i = 0; i < wordCount; i++) out[i] = items[i] >>> 0;
    return out;
}

function __faberPagesToB8(buf: Uint32Array, big: boolean): number[] {
    const out: number[] = new Array(buf.length * 4);
    for (let i = 0; i < buf.length; i++) {
        const w = buf[i] >>> 0;
        const off = i * 4;
        if (big) {
            out[off] = (w >>> 24) & 0xff;
            out[off + 1] = (w >>> 16) & 0xff;
            out[off + 2] = (w >>> 8) & 0xff;
            out[off + 3] = w & 0xff;
        } else {
            out[off] = w & 0xff;
            out[off + 1] = (w >>> 8) & 0xff;
            out[off + 2] = (w >>> 16) & 0xff;
            out[off + 3] = (w >>> 24) & 0xff;
        }
    }
    return out;
}

function __faberPagesFromB8(items: number[], byteCount: number, big: boolean, recover?: () => Uint32Array): Uint32Array {
    if (items.length !== byteCount) {
        if (recover !== undefined) return recover();
        throw __faberRaise("pages b8 list length mismatch", {conv_class}, false);
    }
    const wordCount = byteCount >>> 2;
    const out = new Uint32Array(wordCount);
    for (let i = 0; i < wordCount; i++) {
        const off = i * 4;
        if (big) {
            out[i] = (((items[off] & 0xff) << 24) | ((items[off + 1] & 0xff) << 16) | ((items[off + 2] & 0xff) << 8) | (items[off + 3] & 0xff)) >>> 0;
        } else {
            out[i] = ((items[off] & 0xff) | ((items[off + 1] & 0xff) << 8) | ((items[off + 2] & 0xff) << 16) | ((items[off + 3] & 0xff) << 24)) >>> 0;
        }
    }
    return out;
}
"#;

/// Rendered page-buffer helpers with trap exit classes substituted.
#[must_use]
pub(crate) fn helpers_text() -> String {
    let logic_class = radix_runtime_contract::trap::exit_class(
        radix_runtime_contract::trap::TrapKind::ProgramLogic,
    );
    let conv_class = radix_runtime_contract::trap::exit_class(
        radix_runtime_contract::trap::TrapKind::Conversion,
    );
    HELPERS
        .replace("{trap_class}", &logic_class.to_string())
        .replace("{conv_class}", &conv_class.to_string())
}

fn not_yet(detail: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("{detail} is not yet supported on the TypeScript target"),
        vec![DiagnosticArg::new(
            "issue",
            "pages_type_unsupported_on_target",
        )],
    )
}

pub(crate) fn is_pages(ty: &Type, codegen: &TsCodegen<'_>) -> bool {
    matches!(normalize_receiver_type(ty, codegen), Type::Pages { .. })
}

pub(crate) fn pages_count(ty: &Type, codegen: &TsCodegen<'_>) -> Result<Option<u64>, CodegenError> {
    let Type::Pages { count } = normalize_receiver_type(ty, codegen) else {
        return Ok(None);
    };
    match radix_types::evaluate_index_dimension(*count, codegen.types) {
        Ok(Some(n)) if n >= 1 => Ok(Some(n)),
        _ => Err(not_yet("symbolic pages count")),
    }
}

pub(crate) fn is_page_block(ty: &Type, codegen: &TsCodegen<'_>) -> bool {
    matches!(
        normalize_receiver_type(ty, codegen),
        Type::Bits(BitsWidth::Width(1024))
    )
}

/// Emit `p[blk]` or `blk[lane]` when indexing a page buffer or its block carrier.
pub(crate) fn try_generate_index(
    codegen: &TsCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(obj_ty_id) = object.ty else {
        return Ok(false);
    };
    let obj_ty = codegen.types.get(obj_ty_id);
    if let Some(n) = pages_count(obj_ty, codegen)? {
        writer.write("__faberPagesBlock(");
        generate_expr(codegen, object, writer)?;
        writer.write(", ");
        write_array_index(codegen, index, writer)?;
        writer.write(&format!(", {})", n * 32));
        return Ok(true);
    }
    if is_page_block(obj_ty, codegen) {
        writer.write("__faberPagesLane(");
        generate_expr(codegen, object, writer)?;
        writer.write(", ");
        write_array_index(codegen, index, writer)?;
        writer.write(")");
        return Ok(true);
    }
    Ok(false)
}

fn is_word_buffer(ty: &Type, codegen: &TsCodegen<'_>) -> bool {
    is_pages(ty, codegen) || is_page_block(ty, codegen)
}

fn expr_is_word_buffer(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    expr.ty
        .is_some_and(|ty| is_word_buffer(codegen.types.get(ty), codegen))
}

/// Emit unary `∼` on a `pages[N]` value or a `words[32]` block.
pub(crate) fn try_generate_unary(
    codegen: &TsCodegen<'_>,
    op: HirUnOp,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if op != HirUnOp::BitNot || !expr_is_word_buffer(operand, codegen) {
        return Ok(false);
    }
    writer.write("__faberPagesNot(");
    generate_expr(codegen, operand, writer)?;
    writer.write(")");
    Ok(true)
}

fn expr_is_page_block(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    expr.ty
        .is_some_and(|ty| is_page_block(codegen.types.get(ty), codegen))
}

/// Word-wise `≡` / `≢`. Each operand is emitted once; `__faberPagesEq` walks
/// the 32 lanes of a block (or every word of a `pages[N]` buffer).
fn write_pages_eq(
    codegen: &TsCodegen<'_>,
    negate: bool,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if negate {
        writer.write("!");
    }
    writer.write("__faberPagesEq(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit binary bitwise (`∧`, `∨`, `⊻`) on `pages[N]` or a `words[32]` block,
/// and equality (`≡`, `≢`) on whole pages or indexed `words[32]` blocks (the
/// `p[blk]` carrier). Scalar `b32` stays on the bits path.
pub(crate) fn try_generate_binary(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let lhs_pages = lhs
        .ty
        .is_some_and(|ty| is_pages(codegen.types.get(ty), codegen));
    let block_bitwise = expr_is_word_buffer(lhs, codegen) && expr_is_word_buffer(rhs, codegen);
    let blocks = expr_is_page_block(lhs, codegen) && expr_is_page_block(rhs, codegen);
    if !lhs_pages && !block_bitwise && !blocks {
        return Ok(false);
    }
    match op {
        HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor if lhs_pages || block_bitwise => {
            let helper = match op {
                HirBinOp::BitAnd => "__faberPagesAnd(",
                HirBinOp::BitOr => "__faberPagesOr(",
                _ => "__faberPagesXor(",
            };
            writer.write(helper);
            generate_expr(codegen, lhs, writer)?;
            writer.write(", ");
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            Ok(true)
        }
        HirBinOp::Eq | HirBinOp::StrictEq if lhs_pages || blocks => {
            write_pages_eq(codegen, false, lhs, rhs, writer)?;
            Ok(true)
        }
        HirBinOp::NotEq | HirBinOp::StrictNotEq if lhs_pages || blocks => {
            write_pages_eq(codegen, true, lhs, rhs, writer)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn list_bits_elem(ty: &Type, codegen: &TsCodegen<'_>) -> Option<BitsWidth> {
    match normalize_receiver_type(ty, codegen) {
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } => {
            match normalize_receiver_type(codegen.types.get(*elem), codegen) {
                Type::Bits(width) => Some(*width),
                _ => None,
            }
        }
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => Some(BitsWidth::B8),
        _ => None,
    }
}

fn endian(codegen: &TsCodegen<'_>, params: &[radix_lexer::Symbol]) -> Option<bool> {
    params
        .iter()
        .find_map(|param| match codegen.resolve_symbol(*param) {
            "le" => Some(false),
            "be" => Some(true),
            _ => None,
        })
}

/// Emit explicit conversions (`↦`) involving `pages[N]`.
pub(crate) fn try_generate_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target_resolved: &Type,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty_id) = source.ty else {
        return Ok(false);
    };
    let source_ty = codegen.types.get(source_ty_id);
    let src_n = pages_count(source_ty, codegen)?;
    let dst_n = pages_count(target_resolved, codegen)?;
    if src_n.is_none() && dst_n.is_none() {
        return Ok(false);
    }

    // 1. pages[N] -> pages[N] (identity / clone)
    if src_n.is_some() && dst_n.is_some() {
        writer.write("new Uint32Array(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
        return Ok(true);
    }

    // 2. pages[N] -> list<b32> | list<b8> via le|be
    if src_n.is_some() {
        match list_bits_elem(target_resolved, codegen) {
            Some(BitsWidth::B32) => {
                writer.write("Array.from(");
                generate_expr(codegen, source, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(BitsWidth::Width(1024)) => {
                writer.write("__faberPagesToW32(");
                generate_expr(codegen, source, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(BitsWidth::B8) => {
                let big = endian(codegen, params)
                    .ok_or_else(|| not_yet("pages to list<b8> without endianness"))?;
                writer.write("__faberPagesToB8(");
                generate_expr(codegen, source, writer)?;
                writer.write(if big { ", true)" } else { ", false)" });
                return Ok(true);
            }
            _ => return Err(not_yet("unsupported pages target conversion")),
        }
    }

    // 3. list<b32> | list<b8> via le|be -> pages[N]
    let Some(n) = dst_n else {
        return Err(not_yet("missing pages count"));
    };
    match list_bits_elem(source_ty, codegen) {
        Some(BitsWidth::B32) => {
            writer.write("__faberPagesFromB32(");
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(", {}", n * 1024));
            if let Some(fb) = recovery {
                writer.write(", () => ");
                generate_expr(codegen, fb, writer)?;
            }
            writer.write(")");
            Ok(true)
        }
        Some(BitsWidth::Width(1024)) => {
            writer.write("__faberPagesFromW32(");
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(", {}", n * 1024));
            if let Some(fb) = recovery {
                writer.write(", () => ");
                generate_expr(codegen, fb, writer)?;
            }
            writer.write(")");
            Ok(true)
        }
        Some(BitsWidth::B8) => {
            let big = endian(codegen, params)
                .ok_or_else(|| not_yet("list<b8> to pages without endianness"))?;
            writer.write("__faberPagesFromB8(");
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(
                ", {}, {}",
                n * 4096,
                if big { "true" } else { "false" }
            ));
            if let Some(fb) = recovery {
                writer.write(", () => ");
                generate_expr(codegen, fb, writer)?;
            }
            writer.write(")");
            Ok(true)
        }
        _ => Err(not_yet("unsupported pages source conversion")),
    }
}
