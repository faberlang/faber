//! Raw-bits (`b8 b16 b32 b64`) emission for the TypeScript backend.
//!
//! A `bN` is exactly N bits (need 6a13d711): no arithmetic, bit operations at
//! the type's own width. The carrier is a JS `number` held unsigned for
//! b8/b16/b32 and a `bigint` for b64. The MIR runner is the semantic
//! authority: `∼` flips exactly N bits; `⇐` drops bits off the top; `⇒` fills
//! with zeros; a shift by N or more gives all zeros (the count is not
//! wrapped, unlike JS `<<`/`>>`); a negative count traps.

use super::generate_expr;
use crate::module::TsCodegen;
use radix_codegen_shared::runtime_api::{
    FLOAT_BF16_BITS_TO_F32, FLOAT_F16_BITS_TO_F32, FLOAT_F32_TO_BF16_BITS, FLOAT_F32_TO_F16_BITS,
};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirLiteral, HirUnOp};
use radix_types::{BitsWidth, Type, TypeId};

/// The trap text of a negative shift count (the runner's message).
const NEGATIVE_SHIFT: &str = "negative shift count";

/// Where a raw-bits conversion reads its value: a whole HIR expression, or a
/// value already bound by an enclosing emitted lambda (a list element).
#[derive(Clone, Copy)]
enum BitsSource<'a> {
    Expr(&'a HirExpression),
    Value(&'a str),
}

impl BitsSource<'_> {
    fn write(self, codegen: &TsCodegen<'_>, writer: &mut CodeWriter) -> Result<(), CodegenError> {
        match self {
            Self::Expr(expr) => generate_expr(codegen, expr, writer),
            Self::Value(value) => {
                writer.write(value);
                Ok(())
            }
        }
    }
}

/// The raw-bits width `expr` is typed with, if any.
pub(super) fn bits_width(expr: &HirExpression, codegen: &TsCodegen<'_>) -> Option<BitsWidth> {
    let ty = expr.ty?;
    match super::normalize_receiver_type(codegen.types.get(ty), codegen) {
        Type::Bits(width) => Some(*width),
        _ => None,
    }
}

/// The all-ones mask of the carrier's low N bits as a JS number literal
/// (b8/b16/b32 only).
fn mask(width: BitsWidth) -> &'static str {
    match width {
        BitsWidth::B8 => "0xff",
        BitsWidth::B16 => "0xffff",
        _ => "0xffffffff",
    }
}

/// An operand in a bits context: a bare integer literal takes the cell's
/// carrier (`bigint` at b64), anything else emits as typed.
fn write_operand(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    width: BitsWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Literal(HirLiteral::Int(value)) = &expr.kind {
        if width == BitsWidth::B64 {
            writer.write(&format!("{value}n"));
        } else {
            writer.write(&value.to_string());
        }
        return Ok(());
    }
    generate_expr(codegen, expr, writer)
}

/// A shift count as a JS `number`: the count is an integer of any width, so
/// a `bigint`-carried count is narrowed (a count past 2^53 is still `>= N`).
fn write_count(
    codegen: &TsCodegen<'_>,
    count: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Literal(HirLiteral::Int(value)) = &count.kind {
        writer.write(&value.to_string());
        return Ok(());
    }
    writer.write("Number(");
    generate_expr(codegen, count, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit `lhs op rhs` when either operand is a raw-bits value. Returns
/// `Ok(false)` when neither is, or `op` is not a bits operation.
pub(super) fn try_generate_binary(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let width = match op {
        // The shifted value decides; a shift count is a plain integer.
        HirBinOp::Shl | HirBinOp::Shr => bits_width(lhs, codegen),
        _ => bits_width(lhs, codegen).or_else(|| bits_width(rhs, codegen)),
    };
    let Some(width) = width else {
        return Ok(false);
    };
    let wide = width == BitsWidth::B64;
    match op {
        HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => {
            let token = match op {
                HirBinOp::BitAnd => "&",
                HirBinOp::BitOr => "|",
                _ => "^",
            };
            writer.write("(");
            if !wide {
                writer.write("(");
            }
            write_operand(codegen, lhs, width, writer)?;
            writer.write(&format!(" {token} "));
            write_operand(codegen, rhs, width, writer)?;
            if wide {
                writer.write(")");
            } else {
                // JS `&`, `|` and `^` yield a signed int32: re-read unsigned.
                writer.write(") >>> 0)");
            }
        }
        HirBinOp::Shl | HirBinOp::Shr => {
            let left = op == HirBinOp::Shl;
            let bits = width.bits();
            let (carrier, zero, body) = if wide {
                (
                    "bigint",
                    "0n",
                    if left {
                        "BigInt.asUintN(64, v << BigInt(n))".to_owned()
                    } else {
                        "v >> BigInt(n)".to_owned()
                    },
                )
            } else {
                (
                    "number",
                    "0",
                    if left {
                        format!("((v << n) & {}) >>> 0", mask(width))
                    } else {
                        "v >>> n".to_owned()
                    },
                )
            };
            writer.write(&format!(
                "(((v: {carrier}, n: number): {carrier} => n < 0 ? (() => {{ throw __faberRaise(\"{NEGATIVE_SHIFT}\",70,false); }})() : n >= {bits} ? {zero} : {body})("
            ));
            write_operand(codegen, lhs, width, writer)?;
            writer.write(", ");
            write_count(codegen, rhs, writer)?;
            writer.write("))");
        }
        HirBinOp::Eq
        | HirBinOp::StrictEq
        | HirBinOp::ApproxEq
        | HirBinOp::NotEq
        | HirBinOp::StrictNotEq
        | HirBinOp::ApproxNotEq
        | HirBinOp::Lt
        | HirBinOp::Gt
        | HirBinOp::LtEq
        | HirBinOp::GtEq => {
            let token = match op {
                HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "===",
                HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => "!==",
                HirBinOp::Lt => "<",
                HirBinOp::Gt => ">",
                HirBinOp::LtEq => "<=",
                _ => ">=",
            };
            writer.write("(");
            write_operand(codegen, lhs, width, writer)?;
            writer.write(&format!(" {token} "));
            write_operand(codegen, rhs, width, writer)?;
            writer.write(")");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Emit `∼ operand` on a raw-bits operand: flips exactly N bits.
pub(super) fn try_generate_unary(
    codegen: &TsCodegen<'_>,
    op: HirUnOp,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if op != HirUnOp::BitNot {
        return Ok(false);
    }
    let Some(width) = bits_width(operand, codegen) else {
        return Ok(false);
    };
    if width == BitsWidth::B64 {
        writer.write("BigInt.asUintN(64, ~");
        write_operand(codegen, operand, width, writer)?;
        writer.write(")");
    } else {
        writer.write("((~");
        write_operand(codegen, operand, width, writer)?;
        writer.write(&format!(" & {}) >>> 0)", mask(width)));
    }
    Ok(true)
}

/// Bit width of a sized integer marker (0 for any other width).
fn int_width(width: radix_types::NumericWidth) -> u32 {
    use radix_types::NumericWidth as W;
    match width {
        W::U8 | W::I8 => 8,
        W::U16 | W::I16 => 16,
        W::U32 | W::I32 => 32,
        W::U64 | W::I64 => 64,
        _ => 0,
    }
}

/// The named refusal for a raw-bits pair this carrier cannot convert.
fn conversion_unsupported(marker: &str) -> CodegenError {
    CodegenError::not_yet(
        format!(
            "this conversion of the raw-bits type `{marker}` is not supported on the TypeScript target"
        ),
        vec![
            radix_diagnostics::DiagnosticArg::new("issue", "bits_type_unsupported_on_target"),
            radix_diagnostics::DiagnosticArg::new("target", "typescript"),
            radix_diagnostics::DiagnosticArg::new("type", marker),
        ],
    )
}

/// Emit `source ↦ target` when either side is a raw-bits type. The checker
/// admits only same-width pairs (`bN ↔ uN`, `bN ↔ iN`, `bN ↔ float of N
/// bits`); the bits are read as the other type. Returns `Ok(false)` when
/// neither side is a bits type.
pub(super) fn try_generate_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: &Type,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let source_ty = source
        .ty
        .map(|ty| super::normalize_receiver_type(codegen.types.get(ty), codegen));
    let source_bits = bits_width(source, codegen);
    let target_bits = match target {
        Type::Bits(width) => Some(*width),
        _ => None,
    };
    let (width, from_bits) = match (source_bits, target_bits) {
        (Some(from), Some(to)) => {
            if from == to {
                BitsSource::Expr(source).write(codegen, writer)?;
                return Ok(true);
            }
            return Err(conversion_unsupported(&to.faber_marker()));
        }
        (Some(width), None) => (width, true),
        (None, Some(width)) => (width, false),
        (None, None) => return Ok(false),
    };
    generate_bits_conversion(
        codegen,
        BitsSource::Expr(source),
        target,
        source_ty,
        width,
        from_bits,
        writer,
    )
}

/// A same-width raw-bits element pair of a list conversion.
#[derive(Clone, Copy)]
pub(super) enum BitsElement {
    /// `bN -> bN`: the pattern is already the target carrier.
    Identity,
    /// `bN -> numeric` (`from_bits`) or `numeric -> bN`.
    Convert { width: BitsWidth, from_bits: bool },
}

/// The raw-bits element pair `source -> target` reinterprets, if any. Element
/// aliases are peeled; a differing pair of bits widths belongs to the
/// byte-order list path, and the scalar conversion refuses it.
pub(super) fn element_conversion(
    codegen: &TsCodegen<'_>,
    source_elem: TypeId,
    target_elem: TypeId,
) -> Option<BitsElement> {
    let source = super::normalize_receiver_type(codegen.types.get(source_elem), codegen);
    let target = super::normalize_receiver_type(codegen.types.get(target_elem), codegen);
    match (source, target) {
        (Type::Bits(from), Type::Bits(to)) => (*from == *to).then_some(BitsElement::Identity),
        (Type::Bits(from), _) => Some(BitsElement::Convert {
            width: *from,
            from_bits: true,
        }),
        (_, Type::Bits(to)) => Some(BitsElement::Convert {
            width: *to,
            from_bits: false,
        }),
        _ => None,
    }
}

/// Emit one list element's raw-bits reinterpretation, reading the pattern from
/// the enclosing lambda's `value` binding.
pub(super) fn write_element_conversion(
    codegen: &TsCodegen<'_>,
    value: &str,
    source_elem: TypeId,
    target_elem: TypeId,
    element: BitsElement,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let BitsElement::Convert { width, from_bits } = element else {
        writer.write(value);
        return Ok(());
    };
    let source = super::normalize_receiver_type(codegen.types.get(source_elem), codegen);
    let target = super::normalize_receiver_type(codegen.types.get(target_elem), codegen);
    generate_bits_conversion(
        codegen,
        BitsSource::Value(value),
        target,
        Some(source),
        width,
        from_bits,
        writer,
    )?;
    Ok(())
}

/// Emit the body of a raw-bits conversion once the source and target widths
/// are known: `from_bits` is true when the source is the bits type and the
/// target the numeric one.
fn generate_bits_conversion(
    codegen: &TsCodegen<'_>,
    source: BitsSource<'_>,
    target: &Type,
    source_ty: Option<&Type>,
    width: BitsWidth,
    from_bits: bool,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    use radix_types::{NumericWidth, Primitive};
    let wide = width == BitsWidth::B64;
    let other = if from_bits {
        target
    } else {
        source_ty.unwrap_or(&Type::Error)
    };
    let not_yet = || conversion_unsupported(&width.faber_marker());
    match other {
        Type::SizedNumeric(Primitive::Int, w) | Type::ModularWord(w) | Type::SaturatingWord(w)
            if w.is_unsigned_int() =>
        {
            if int_width(*w) != width.bits() {
                return Err(not_yet());
            }
            // u64 uses the split carrier; b64 is always a bigint.
            match (wide, from_bits) {
                (false, _) => source.write(codegen, writer)?,
                (true, true) => {
                    writer.write(
                        "((v: bigint): number | bigint => v > 9007199254740991n ? v : Number(v))(",
                    );
                    source.write(codegen, writer)?;
                    writer.write(")");
                }
                (true, false) => {
                    writer.write("BigInt(");
                    source.write(codegen, writer)?;
                    writer.write(")");
                }
            }
        }
        Type::SizedNumeric(Primitive::Int, NumericWidth::D64) if wide => {
            writer.write(if from_bits {
                "BigInt.asIntN(64, "
            } else {
                "BigInt.asUintN(64, "
            });
            source.write(codegen, writer)?;
            writer.write(")");
        }
        Type::SizedNumeric(Primitive::Int, w) | Type::ModularWord(w) | Type::SaturatingWord(w)
            if w.is_signed_int() =>
        {
            if int_width(*w) != width.bits() {
                return Err(not_yet());
            }
            write_signed_bits_conversion(codegen, source, width, from_bits, writer)?;
        }
        // f32 <-> b32 and f64 <-> b64 through a DataView; the half widths have
        // no JS carrier, so their decode/encode live in the runtime `float`
        // namespace (`@faber/runtime`) and are called here.
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16) if width == BitsWidth::B16 => {
            write_float_helper(
                codegen,
                source,
                from_bits,
                &FLOAT_F16_BITS_TO_F32,
                &FLOAT_F32_TO_F16_BITS,
                writer,
            )?;
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16) if width == BitsWidth::B16 => {
            write_float_helper(
                codegen,
                source,
                from_bits,
                &FLOAT_BF16_BITS_TO_F32,
                &FLOAT_F32_TO_BF16_BITS,
                writer,
            )?;
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) if width == BitsWidth::B32 => {
            write_float_pattern(
                codegen,
                source,
                from_bits,
                "setUint32(0, v >>> 0)",
                "getFloat32(0)",
                "setFloat32(0, v)",
                "getUint32(0)",
                4,
                writer,
            )?;
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
        | Type::Primitive(Primitive::Float)
            if wide =>
        {
            write_float_pattern(
                codegen,
                source,
                from_bits,
                "setBigUint64(0, v)",
                "getFloat64(0)",
                "setFloat64(0, v)",
                "getBigUint64(0)",
                8,
                writer,
            )?;
        }
        _ => return Err(not_yet()),
    }
    Ok(true)
}

/// Reinterpret a signed integer and raw bits of the same width.
fn write_signed_bits_conversion(
    codegen: &TsCodegen<'_>,
    source: BitsSource<'_>,
    width: BitsWidth,
    from_bits: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let wide = width == BitsWidth::B64;
    let bits = width.bits();
    match (wide, from_bits) {
        (false, true) => {
            let half = 1u64 << (bits - 1);
            let full = 1u64 << bits;
            writer.write(&format!(
                "((v: number): number => v >= {half} ? v - {full} : v)("
            ));
            source.write(codegen, writer)?;
            writer.write(")");
        }
        (false, false) => {
            writer.write("((");
            source.write(codegen, writer)?;
            writer.write(&format!(" & {}) >>> 0)", mask(width)));
        }
        (true, true) => {
            writer.write("((v: bigint): number | bigint => { const s = BigInt.asIntN(64, v); return s > 9007199254740991n || s < -9007199254740991n ? s : Number(s); })(");
            source.write(codegen, writer)?;
            writer.write(")");
        }
        (true, false) => {
            writer.write("BigInt.asUintN(64, BigInt(");
            source.write(codegen, writer)?;
            writer.write("))");
        }
    }
    Ok(())
}

/// Emit a call to one of the runtime `float` half-width bit helpers: the
/// decode row when the source is the `b16` bits value, the encode row when
/// the source is the `f16`/`bf16` value.
fn write_float_helper(
    codegen: &TsCodegen<'_>,
    source: BitsSource<'_>,
    from_bits: bool,
    decode: &radix_codegen_shared::runtime_api::RuntimeItem,
    encode: &radix_codegen_shared::runtime_api::RuntimeItem,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let item = if from_bits { decode } else { encode };
    writer.write(&codegen.runtime_helper(item));
    writer.write("(");
    source.write(codegen, writer)?;
    writer.write(")");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_float_pattern(
    codegen: &TsCodegen<'_>,
    source: BitsSource<'_>,
    from_bits: bool,
    bits_set: &str,
    float_get: &str,
    float_set: &str,
    bits_get: &str,
    bytes: u32,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (set, get) = if from_bits {
        (bits_set, float_get)
    } else {
        (float_set, bits_get)
    };
    writer.write(&format!(
        "((v: any) => {{ const dv = new DataView(new ArrayBuffer({bytes})); dv.{set}; return dv.{get}; }})("
    ));
    source.write(codegen, writer)?;
    writer.write(")");
    Ok(())
}
