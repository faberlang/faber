//! Explicit `↦` buffer/hex conversion emission for word-aligned `bits[32 * N]` (`w1`/`w2`/`w4`) in Rust.

use super::{
    CodegenError, ExprEmitter, HirExpression, Primitive, ResultAbort, Symbol, Type, TypeId,
    begin_handled_conversion_match, conversion_propagates, endian_hint, format_figura,
    write_result_conversion_outcome_at,
};
use radix_codegen_shared::hints::EndianHint;
use radix_types::BitsWidth;

pub(super) fn words_literal_count(emitter: &ExprEmitter<'_, '_>, ty: TypeId) -> Option<u64> {
    let (_, peeled) = emitter.types.peel_access_marker(ty);
    match emitter.types.get(peeled) {
        Type::Bits(width) => width.word_count().map(u64::from),
        _ => None,
    }
}

fn word_aligned_rust_bits(emitter: &ExprEmitter<'_, '_>, ty: TypeId) -> Option<BitsWidth> {
    let (_, peeled) = emitter.types.peel_access_marker(ty);
    match emitter.types.get(peeled) {
        Type::Bits(width @ (BitsWidth::B32 | BitsWidth::B64 | BitsWidth::Width(128))) => {
            Some(*width)
        }
        _ => None,
    }
}

fn list_word_aligned_rust_bits(emitter: &ExprEmitter<'_, '_>, ty: TypeId) -> Option<BitsWidth> {
    let (_, peeled) = emitter.types.peel_access_marker(ty);
    match emitter.types.get(peeled) {
        Type::Array(elem) => word_aligned_rust_bits(emitter, *elem),
        _ => None,
    }
}

fn rust_uint_type(width: BitsWidth) -> &'static str {
    match width {
        BitsWidth::B32 => "u32",
        BitsWidth::B64 => "u64",
        BitsWidth::Width(128) => "u128",
        _ => "u32",
    }
}

fn words_from_uint_expr(width: BitsWidth, var: &str) -> String {
    match width {
        BitsWidth::B32 => format!("[{var}]"),
        BitsWidth::B64 => format!("[{var} as u32, ({var} >> 32) as u32]"),
        BitsWidth::Width(128) => format!(
            "[{var} as u32, ({var} >> 32) as u32, ({var} >> 64) as u32, ({var} >> 96) as u32]"
        ),
        _ => format!("[{var} as u32]"),
    }
}

fn uint_from_words_slice_expr(width: BitsWidth, slice: &str) -> String {
    match width {
        BitsWidth::B32 => format!("{slice}[0]"),
        BitsWidth::B64 => format!("({slice}[0] as u64) | (({slice}[1] as u64) << 32)"),
        BitsWidth::Width(128) => format!(
            "({slice}[0] as u128) | (({slice}[1] as u128) << 32) | (({slice}[2] as u128) << 64) | (({slice}[3] as u128) << 96)"
        ),
        _ => format!("{slice}[0]"),
    }
}

pub(super) fn is_b32_list_kind(
    emitter: &ExprEmitter<'_, '_>,
    ty: TypeId,
) -> Option<(bool, Option<String>)> {
    let (_, peeled) = emitter.types.peel_access_marker(ty);
    match emitter.types.get(peeled) {
        Type::Array(elem) => {
            let (_, elem_peeled) = emitter.types.peel_access_marker(*elem);
            matches!(emitter.types.get(elem_peeled), Type::Bits(BitsWidth::B32))
                .then_some((false, None))
        }
        Type::BoundedArray { element, capacity } => {
            let (_, elem_peeled) = emitter.types.peel_access_marker(*element);
            matches!(emitter.types.get(elem_peeled), Type::Bits(BitsWidth::B32)).then(|| {
                (
                    true,
                    Some(format_figura(
                        *capacity,
                        emitter.types,
                        emitter.codegen.interner(),
                    )),
                )
            })
        }
        _ => None,
    }
}

pub(super) fn is_b8_list_kind(
    emitter: &ExprEmitter<'_, '_>,
    ty: TypeId,
) -> Option<(bool, bool, Option<String>)> {
    let (_, peeled) = emitter.types.peel_access_marker(ty);
    match emitter.types.get(peeled) {
        Type::Primitive(Primitive::Bytes) => Some((false, false, None)),
        Type::BoundedBytes { capacity } => Some((
            true,
            true,
            Some(format_figura(
                *capacity,
                emitter.types,
                emitter.codegen.interner(),
            )),
        )),
        Type::Array(elem) => {
            let (_, elem_peeled) = emitter.types.peel_access_marker(*elem);
            matches!(emitter.types.get(elem_peeled), Type::Bits(BitsWidth::B8))
                .then_some((false, false, None))
        }
        Type::BoundedArray { element, capacity } => {
            let (_, elem_peeled) = emitter.types.peel_access_marker(*element);
            matches!(emitter.types.get(elem_peeled), Type::Bits(BitsWidth::B8)).then(|| {
                (
                    true,
                    false,
                    Some(format_figura(
                        *capacity,
                        emitter.types,
                        emitter.codegen.interner(),
                    )),
                )
            })
        }
        _ => None,
    }
}

/// Emit `↦` buffer and hex conversions involving word-aligned `Type::Bits(w)` (`b32`/`b64`/`b128`)
/// or `list<bits[32 * N]>`. Scalar bitcasts fall through to the unified bits conversion route.
pub(super) fn try_generate_words_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_id: TypeId,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    let Some(source_id) = source.ty else {
        return Ok(false);
    };
    let src_w = word_aligned_rust_bits(emitter, source_id);
    let dst_w = word_aligned_rust_bits(emitter, target_id);
    let src_lw = list_word_aligned_rust_bits(emitter, source_id);
    let dst_lw = list_word_aligned_rust_bits(emitter, target_id);

    if src_w.is_none() && dst_w.is_none() && src_lw.is_none() && dst_lw.is_none() {
        return Ok(false);
    }

    // 1. list<wN> ↔ list<b32> | list<b8>
    if let Some(src_width) = src_lw {
        if src_width != BitsWidth::B32 && is_b32_list_kind(emitter, target_id).is_some() {
            let words_expr = words_from_uint_expr(src_width, "__w");
            emitter.writer.write("{ let __lw = &(");
            emitter.expr(source)?;
            emitter.writer.write(&format!(
                "); __lw.iter().copied().flat_map(|__w| {words_expr}).collect::<Vec<u32>>() }}"
            ));
            return Ok(true);
        }
        if is_b8_list_kind(emitter, target_id).is_some() {
            let be = matches!(endian_hint(emitter.codegen, params), Some(EndianHint::Be));
            let conv = if be { "to_be_bytes" } else { "to_le_bytes" };
            emitter.writer.write("{ let __lw = &(");
            emitter.expr(source)?;
            emitter.writer.write(&format!(
                "); __lw.iter().copied().flat_map(|__w| __w.{conv}()).collect::<Vec<u8>>() }}"
            ));
            return Ok(true);
        }
    }

    let postfix = recovery.is_some()
        || emitter.policy.handled_result_label.is_some()
        || conversion_propagates(emitter, recovery);
    let (open_brace, close_brace) = if postfix {
        ("({ ", " })")
    } else {
        ("{ ", " }")
    };

    if let Some(dst_width) = dst_lw {
        let n = dst_width.word_count().unwrap_or(1);
        let uint_ty = rust_uint_type(dst_width);
        let byte_stride = usize::from(dst_width.bits_u16() / 8);
        if dst_width != BitsWidth::B32 && is_b32_list_kind(emitter, source_id).is_some() {
            let from_words = uint_from_words_slice_expr(dst_width, "__c");
            super::super::conversion_outcome::refuse_unsupported_handled_conversion(
                emitter, recovery,
            )?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write(open_brace);
            emitter.writer.write("let __src = &(");
            emitter.expr(source)?;
            emitter.writer.write(&format!(
                "); if __src.len() % {n} != 0 {{ Err(\"words list length mismatch\") }} else {{ Ok(__src.chunks_exact({n}).map(|__c| {from_words}).collect::<Vec<{uint_ty}>>()) }}{close_brace}"
            ));
            write_result_conversion_outcome_at(
                emitter,
                mark,
                recovery,
                "words list length mismatch",
                ResultAbort::OkStatic,
            )?;
            return Ok(true);
        }
        if is_b8_list_kind(emitter, source_id).is_some() {
            let be = matches!(endian_hint(emitter.codegen, params), Some(EndianHint::Be));
            let conv = if be { "from_be_bytes" } else { "from_le_bytes" };
            super::super::conversion_outcome::refuse_unsupported_handled_conversion(
                emitter, recovery,
            )?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write(open_brace);
            emitter.writer.write("let __src = &(");
            emitter.expr(source)?;
            emitter.writer.write(&format!(
                "); if __src.len() % {byte_stride} != 0 {{ Err(\"words byte list length mismatch\") }} else {{ Ok(__src.chunks_exact({byte_stride}).map(|__g| {uint_ty}::{conv}(<[u8; {byte_stride}]>::try_from(__g).unwrap())).collect::<Vec<{uint_ty}>>()) }}{close_brace}"
            ));
            write_result_conversion_outcome_at(
                emitter,
                mark,
                recovery,
                "words byte list length mismatch",
                ResultAbort::OkStatic,
            )?;
            return Ok(true);
        }
    }

    // 2. wN ↦ buffer / hex peer
    if let Some(src_width) = src_w {
        let n = src_width.word_count().unwrap_or(1);
        let (_, target_peeled) = emitter.types.peel_access_marker(target_id);
        let target_ty = emitter.types.get(target_peeled);
        if let Some((bounded, cap)) = is_b32_list_kind(emitter, target_id) {
            let words_expr = words_from_uint_expr(src_width, "__w");
            if bounded {
                let cap = cap.unwrap_or_else(|| n.to_string());
                emitter.writer.write("{ let __w = ");
                emitter.expr(source)?;
                emitter.writer.write(&format!(
                    "; faber::ListaN::<u32, {cap}>::try_from_vec({words_expr}.to_vec()).expect(\"words bounded list capacity\") }}"
                ));
            } else {
                emitter.writer.write("{ let __w = ");
                emitter.expr(source)?;
                emitter.writer.write(&format!("; {words_expr}.to_vec() }}"));
            }
            return Ok(true);
        }
        if let Some((bounded, is_octeti, cap)) = is_b8_list_kind(emitter, target_id) {
            let be = matches!(endian_hint(emitter.codegen, params), Some(EndianHint::Be));
            let conv = if be { "to_be_bytes" } else { "to_le_bytes" };
            let byte_len = usize::from(src_width.bits_u16() / 8);
            if bounded {
                let cap = cap.unwrap_or_else(|| byte_len.to_string());
                emitter.writer.write("{ let __w = ");
                emitter.expr(source)?;
                if is_octeti {
                    emitter.writer.write(&format!(
                        "; let __bytes = __w.{conv}(); faber::OctetiN::<{cap}>::try_from_octeti(&__bytes).expect(\"words bounded byte list capacity\") }}"
                    ));
                } else {
                    emitter.writer.write(&format!(
                        "; faber::ListaN::<u8, {cap}>::try_from_vec(__w.{conv}().to_vec()).expect(\"words bounded byte list capacity\") }}"
                    ));
                }
            } else {
                emitter.writer.write("{ let __w = ");
                emitter.expr(source)?;
                emitter.writer.write(&format!("; __w.{conv}().to_vec() }}"));
            }
            return Ok(true);
        }
        if let Type::BoundedAscii { capacity } = target_ty {
            let cap = format_figura(*capacity, emitter.types, emitter.codegen.interner());
            let hex_len = usize::from(n) * 8;
            emitter.writer.write("{ let __w = ");
            emitter.expr(source)?;
            emitter.writer.write(&format!(
                "; let __s = format!(\"{{__w:0{hex_len}x}}\"); faber::AsciiN::<{cap}>::try_from_ascii(&faber::Ascii::new(&__s)).expect(\"words hex ascii capacity\") }}"
            ));
            return Ok(true);
        }
    }

    // 3. buffer / hex peer ↦ wN
    if let Some(dst_width) = dst_w {
        let n = dst_width.word_count().unwrap_or(1);
        let uint_ty = rust_uint_type(dst_width);
        let byte_len = usize::from(dst_width.bits_u16() / 8);
        let (_, source_peeled) = emitter.types.peel_access_marker(source_id);
        let source_ty = emitter.types.get(source_peeled);
        if let Some((bounded, _)) = is_b32_list_kind(emitter, source_id) {
            let from_words = uint_from_words_slice_expr(dst_width, "__src");
            if bounded {
                emitter.writer.write("{ let __src = &(");
                emitter.expr(source)?;
                emitter.writer.write(&format!(
                    "); let __src = __src.as_slice(); assert_eq!(__src.len(), {n}, \"words bounded list length\"); {from_words} }}"
                ));
            } else {
                super::super::conversion_outcome::refuse_unsupported_handled_conversion(
                    emitter, recovery,
                )?;
                let mark = begin_handled_conversion_match(emitter, recovery);
                emitter.writer.write(open_brace);
                emitter.writer.write("let __src = &(");
                emitter.expr(source)?;
                emitter.writer.write(&format!(
                    "); let __src = __src.as_slice(); if __src.len() != {n} {{ Err(\"words list length mismatch\") }} else {{ Ok({from_words}) }}{close_brace}"
                ));
                write_result_conversion_outcome_at(
                    emitter,
                    mark,
                    recovery,
                    "words list length mismatch",
                    ResultAbort::OkStatic,
                )?;
            }
            return Ok(true);
        }
        if let Some((bounded, is_octeti, _)) = is_b8_list_kind(emitter, source_id) {
            let be = matches!(endian_hint(emitter.codegen, params), Some(EndianHint::Be));
            let conv = if be { "from_be_bytes" } else { "from_le_bytes" };
            let slice_method = if is_octeti { "as_bytes" } else { "as_slice" };
            if bounded {
                emitter.writer.write("{ let __src = &(");
                emitter.expr(source)?;
                emitter.writer.write(&format!(
                    "); {uint_ty}::{conv}(<[u8; {byte_len}]>::try_from(__src.{slice_method}()).expect(\"words bounded byte list length\")) }}"
                ));
            } else {
                super::super::conversion_outcome::refuse_unsupported_handled_conversion(
                    emitter, recovery,
                )?;
                let mark = begin_handled_conversion_match(emitter, recovery);
                emitter.writer.write(open_brace);
                emitter.writer.write("let __src = &(");
                emitter.expr(source)?;
                emitter.writer.write(&format!(
                    "); <[u8; {byte_len}]>::try_from(__src.{slice_method}()).map({uint_ty}::{conv}).map_err(|_| \"words byte list length mismatch\"){close_brace}"
                ));
                write_result_conversion_outcome_at(
                    emitter,
                    mark,
                    recovery,
                    "words byte list length mismatch",
                    ResultAbort::OkStatic,
                )?;
            }
            return Ok(true);
        }
        if matches!(source_ty, Type::Primitive(Primitive::String)) {
            let hex_len = usize::from(n) * 8;
            super::super::conversion_outcome::refuse_unsupported_handled_conversion(
                emitter, recovery,
            )?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write(open_brace);
            emitter.writer.write("let __s = &(");
            emitter.expr(source)?;
            emitter.writer.write(&format!(
                "); let __bytes = __s.as_bytes(); if __bytes.len() != {hex_len} || !__bytes.iter().all(u8::is_ascii_hexdigit) {{ Err(\"invalid words hex\") }} else {{ {uint_ty}::from_str_radix(__s, 16).map_err(|_| \"invalid words hex\") }}{close_brace}"
            ));
            write_result_conversion_outcome_at(
                emitter,
                mark,
                recovery,
                "invalid words hex",
                ResultAbort::OkStatic,
            )?;
            return Ok(true);
        }
    }

    Ok(false)
}
