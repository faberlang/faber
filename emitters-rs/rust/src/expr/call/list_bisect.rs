//! Rust emission for list binary search.

use super::*;

pub(super) fn list_bisect_ordering_predicate(upper: bool) -> &'static str {
    if upper {
        " != std::cmp::Ordering::Greater"
    } else {
        " == std::cmp::Ordering::Less"
    }
}

/// Emit the lower/upper insertion index for `.bisect(value)`.
///
/// The receiver is borrowed once into a local and the search value is evaluated
/// once, so neither source expression is re-run by the loop. Floats compare by
/// IEEE 754 total order, matching list sorting; other orderable elements use
/// `Ord`.
pub(super) fn generate_list_bisect(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    value: &HirExpression,
    elem_ty: TypeId,
    upper: bool,
) -> Result<bool, CodegenError> {
    let (_, payload) = emitter.types.peel_access_marker(elem_ty);
    if matches!(emitter.types.get(payload), Type::Option(_)) {
        return Err(CodegenError {
            message: "Rust list bisect does not support optional elements".to_owned(),
            args: vec![DiagnosticArg::new("issue", "list_bisect_optional_elements")],
        });
    }
    let receivers = emitter.codegen.temp_name('x', receiver.id.0);
    let target = emitter.codegen.temp_name('v', receiver.id.0);
    let low = emitter.codegen.temp_name('l', receiver.id.0);
    let high = emitter.codegen.temp_name('h', receiver.id.0);
    let mid = emitter.codegen.temp_name('m', receiver.id.0);
    emitter.writer.write("{ let ");
    emitter.writer.write(&receivers);
    emitter.writer.write(" = &(");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("); let ");
    emitter.writer.write(&target);
    emitter.writer.write(" = ");
    emitter.expr_as_type(value, elem_ty)?;
    emitter.writer.write("; let mut ");
    emitter.writer.write(&low);
    emitter.writer.write(": i64 = 0; let mut ");
    emitter.writer.write(&high);
    emitter.writer.write(": i64 = ");
    emitter.writer.write(&receivers);
    emitter.writer.write(".len() as i64; while ");
    emitter.writer.write(&low);
    emitter.writer.write(" < ");
    emitter.writer.write(&high);
    emitter.writer.write(" { let ");
    emitter.writer.write(&mid);
    emitter.writer.write(" = (");
    emitter.writer.write(&low);
    emitter.writer.write(" + ");
    emitter.writer.write(&high);
    emitter.writer.write(") / 2; if ");
    emitter.writer.write(&receivers);
    emitter.writer.write("[");
    emitter.writer.write(&mid);
    emitter.writer.write(" as usize].");
    if is_float_type(&type_from_id(elem_ty, emitter.types)) {
        emitter.writer.write("total_cmp(&");
        emitter.writer.write(&target);
        emitter.writer.write(")");
    } else {
        emitter.writer.write("cmp(&");
        emitter.writer.write(&target);
        emitter.writer.write(")");
    }
    emitter.writer.write(list_bisect_ordering_predicate(upper));
    emitter.writer.write(" { ");
    emitter.writer.write(&low);
    emitter.writer.write(" = ");
    emitter.writer.write(&mid);
    emitter.writer.write(" + 1; } else { ");
    emitter.writer.write(&high);
    emitter.writer.write(" = ");
    emitter.writer.write(&mid);
    emitter.writer.write("; } } ");
    emitter.writer.write(&low);
    emitter.writer.write(" }");
    Ok(true)
}
