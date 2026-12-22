//! Explicit `↦` conversion emission for `p1`–`p32` / `pages<size N>` in Rust.

use super::words::{is_b8_list_kind, is_b32_list_kind, words_literal_count};
use super::{
    CodegenError, ExprEmitter, HirExpression, ResultAbort, Symbol, Type, TypeId,
    begin_handled_conversion_match, conversion_propagates, endian_hint, format_figura,
    write_result_conversion_outcome_at,
};
use radix_codegen_shared::hints::EndianHint;

fn pages_count(emitter: &ExprEmitter<'_, '_>, ty: TypeId) -> Option<String> {
    let (_, peeled) = emitter.types.peel_access_marker(ty);
    match emitter.types.get(peeled) {
        Type::Pages { count } => Some(format_figura(
            *count,
            emitter.types,
            emitter.codegen.interner(),
        )),
        _ => None,
    }
}

fn is_w32_list_kind(emitter: &ExprEmitter<'_, '_>, ty: TypeId) -> Option<(bool, Option<String>)> {
    let (_, peeled) = emitter.types.peel_access_marker(ty);
    match emitter.types.get(peeled) {
        Type::Array(elem) => {
            (words_literal_count(emitter, *elem) == Some(32)).then_some((false, None))
        }
        Type::BoundedArray { element, capacity } => {
            (words_literal_count(emitter, *element) == Some(32)).then(|| {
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

/// Emit `↦` conversions involving `Type::Pages`.
///
/// Returns `Ok(false)` when neither source nor target involves `Type::Pages`.
pub(super) fn try_generate_pages_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_id: TypeId,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    let Some(source_id) = source.ty else {
        return Ok(false);
    };
    let src_p = pages_count(emitter, source_id);
    let dst_p = pages_count(emitter, target_id);
    if src_p.is_none() && dst_p.is_none() {
        return Ok(false);
    }

    // 1. pN ↦ pN
    if let (Some(_), Some(n)) = (src_p.as_ref(), dst_p.as_ref()) {
        // The path call takes `&Paginae<N>`; deref coercion peels a borrowed
        // source (`&Paginae<N>` → `&&Paginae<N>`) so both shapes clone owned.
        emitter
            .writer
            .write(&format!("faber::Paginae::<{n}>::clone(&("));
        emitter.expr(source)?;
        emitter.writer.write("))");
        return Ok(true);
    }

    let postfix = recovery.is_some()
        || emitter.policy.handled_result_label.is_some()
        || conversion_propagates(emitter, recovery);
    let (open_brace, close_brace) = if postfix {
        ("({ ", " })")
    } else {
        ("{ ", " }")
    };

    // 2. pN ↦ peer
    if src_p.is_some() {
        if let Some((bounded, cap)) = is_w32_list_kind(emitter, target_id) {
            emitter.writer.write("{ let __p = &(");
            emitter.expr(source)?;
            if let (true, Some(cap)) = (bounded, cap) {
                emitter
                    .writer
                    .write(&format!("); __p.to_w32_bounded::<{cap}>() }}"));
            } else {
                emitter.writer.write("); __p.to_w32_list() }");
            }
            return Ok(true);
        }
        if let Some((bounded, cap)) = is_b32_list_kind(emitter, target_id) {
            emitter.writer.write("{ let __p = &(");
            emitter.expr(source)?;
            if let (true, Some(cap)) = (bounded, cap) {
                emitter
                    .writer
                    .write(&format!("); __p.to_b32_bounded::<{cap}>() }}"));
            } else {
                emitter.writer.write("); __p.to_b32_list() }");
            }
            return Ok(true);
        }
        if let Some((bounded, is_octeti, cap)) = is_b8_list_kind(emitter, target_id) {
            let be = matches!(endian_hint(emitter.codegen, params), Some(EndianHint::Be));
            emitter.writer.write("{ let __p = &(");
            emitter.expr(source)?;
            if let (true, Some(cap)) = (bounded, cap) {
                if is_octeti {
                    emitter.writer.write(&format!(
                        "); faber::OctetiN::<{cap}>::new(&__p.to_b8_list({be})).expect(\"pages bounded octeti capacity\") }}"
                    ));
                } else {
                    emitter
                        .writer
                        .write(&format!("); __p.to_b8_bounded::<{cap}>({be}) }}"));
                }
            } else {
                emitter.writer.write(&format!("); __p.to_b8_list({be}) }}"));
            }
            return Ok(true);
        }
    }

    // 3. peer ↦ pN
    if let Some(n) = dst_p {
        if let Some((_, _)) = is_w32_list_kind(emitter, source_id) {
            super::super::conversion_outcome::refuse_unsupported_handled_conversion(
                emitter, recovery,
            )?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write(open_brace);
            emitter.writer.write("let __src = &(");
            emitter.expr(source)?;
            emitter.writer.write(&format!(
                "); faber::Paginae::<{n}>::from_w32_slice(__src.as_slice()){close_brace}"
            ));
            write_result_conversion_outcome_at(
                emitter,
                mark,
                recovery,
                "pages w32 list length mismatch",
                ResultAbort::OkStatic,
            )?;
            return Ok(true);
        }
        if let Some((_, _)) = is_b32_list_kind(emitter, source_id) {
            super::super::conversion_outcome::refuse_unsupported_handled_conversion(
                emitter, recovery,
            )?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write(open_brace);
            emitter.writer.write("let __src = &(");
            emitter.expr(source)?;
            emitter.writer.write(&format!(
                "); faber::Paginae::<{n}>::from_b32_slice(__src.as_slice()){close_brace}"
            ));
            write_result_conversion_outcome_at(
                emitter,
                mark,
                recovery,
                "pages b32 list length mismatch",
                ResultAbort::OkStatic,
            )?;
            return Ok(true);
        }
        if let Some((_, is_octeti, _)) = is_b8_list_kind(emitter, source_id) {
            let be = matches!(endian_hint(emitter.codegen, params), Some(EndianHint::Be));
            let slice_method = if is_octeti { "as_bytes" } else { "as_slice" };
            super::super::conversion_outcome::refuse_unsupported_handled_conversion(
                emitter, recovery,
            )?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write(open_brace);
            emitter.writer.write("let __src = &(");
            emitter.expr(source)?;
            emitter.writer.write(&format!(
                "); faber::Paginae::<{n}>::from_b8_slice(__src.{slice_method}(), {be}){close_brace}"
            ));
            write_result_conversion_outcome_at(
                emitter,
                mark,
                recovery,
                "pages b8 list length mismatch",
                ResultAbort::OkStatic,
            )?;
            return Ok(true);
        }
    }

    Ok(false)
}
