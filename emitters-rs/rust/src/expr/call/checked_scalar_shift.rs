//! Checked scalar shift emission.

use super::*;

pub(super) fn generate_checked_scalar_shift(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    receiver_ty: &Type,
    arg: &HirExpression,
    target_ty: TypeId,
    is_shr: bool,
    in_place: bool,
) -> Result<(), CodegenError> {
    let (is_unsigned, bit_width) = match receiver_ty {
        Type::SizedNumeric(Primitive::Int, width) => match width {
            radix_types::NumericWidth::I8 => (false, 8u32),
            radix_types::NumericWidth::I16 => (false, 16),
            radix_types::NumericWidth::I32 => (false, 32),
            radix_types::NumericWidth::I64 => (false, 64),
            radix_types::NumericWidth::U8 => (true, 8),
            radix_types::NumericWidth::U16 => (true, 16),
            radix_types::NumericWidth::U32 => (true, 32),
            radix_types::NumericWidth::U64 => (true, 64),
            _ => (false, 64),
        },
        _ => (false, 64),
    };
    let rhs = emitter.codegen.temp_name('r', receiver.id.0);
    let place = emitter.codegen.temp_name('p', receiver.id.0);
    if in_place {
        emitter.writer.write("{ let ");
        emitter.writer.write(&place);
        emitter.writer.write(" = &mut ");
        emitter.generate_narrowed_use(receiver)?;
        emitter.writer.write("; ");
    }
    let outcome = trim_outcome(emitter);
    if in_place {
        let val = emitter.codegen.temp_name('v', receiver.id.0);
        emitter.writer.write(&format!("let {val} = "));
    }
    if !matches!(outcome, TrimOutcome::Propagate) {
        emitter.writer.write("match ");
    }
    emitter.writer.write("{ ");
    if !in_place {
        emitter.writer.write("let ");
        emitter.writer.write(&place);
        emitter.writer.write(" = ");
        emitter.generate_narrowed_use(receiver)?;
        emitter.writer.write("; ");
    }
    emitter.writer.write("let ");
    emitter.writer.write(&rhs);
    emitter.writer.write(" = ");
    emitter.expr_as_type(arg, target_ty)?;
    emitter.writer.write("; ");
    let lhs_ref = if in_place {
        format!("(*{place})")
    } else {
        place.clone()
    };
    if is_shr {
        let neg_fallback = if is_unsigned {
            "0"
        } else {
            &format!("if ({lhs_ref} as i128) < 0 {{ -1 }} else {{ 0 }}")
        };
        emitter.writer.write(&format!(
            "if ({rhs} as i128) < 0 {{ Err(\"negative shift count\".to_string()) }} else {{ Ok(u32::try_from({rhs}).ok().and_then(|c| {lhs_ref}.checked_shr(c)).unwrap_or({neg_fallback})) }}"
        ));
    } else {
        let rust_ty = type_to_rust(emitter.codegen, target_ty, emitter.types);
        // A handled result has an ascribed success carrier. Elsewhere an
        // inferred cast can default to i32 and silently truncate.
        let success = if in_place || !matches!(outcome, TrimOutcome::Handled(_)) {
            format!("{lhs_ref} << c")
        } else {
            format!("({lhs_ref} << c) as _")
        };
        let shl_limit = bit_width;
        let range_check = if is_unsigned {
            format!(
                "let c = {rhs} as u32; let hi = {rust_ty}::MAX >> c; if {lhs_ref} > hi {{ Err(\"integer overflow\".to_string()) }} else {{ Ok({success}) }}"
            )
        } else {
            format!(
                "let c = {rhs} as u32; let hi = {rust_ty}::MAX >> c; let lo = {rust_ty}::MIN >> c; if {lhs_ref} > hi || {lhs_ref} < lo {{ Err(\"integer overflow\".to_string()) }} else {{ Ok({success}) }}"
            )
        };
        emitter.writer.write(&format!(
            "if ({rhs} as i128) < 0 {{ Err(\"negative shift count\".to_string()) }} else if {lhs_ref} == 0 {{ Ok(0) }} else if ({rhs} as i128) >= {shl_limit} {{ Err(\"integer overflow\".to_string()) }} else {{ {range_check} }}"
        ));
    }
    emitter.writer.write(" }");
    finish_scalar_arith_outcome(emitter)?;
    if in_place {
        let val = emitter.codegen.temp_name('v', receiver.id.0);
        emitter.writer.write(&format!("; *{place} = {val}; }}"));
    }
    Ok(())
}
