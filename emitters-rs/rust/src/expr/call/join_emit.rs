//! Rust emission for `lista<textus>.conglutina(sep)`, the linear text-list join.
//!
//! Kept beside the intrinsic dispatcher so the shared intrinsic table does not
//! grow for one method. The emitted expression collects borrowed pieces and
//! performs a single slice `join`, so the work is `O(total_len)` copying of the
//! pieces and separators rather than a fold of
//! pair concatenations that re-copies the accumulated prefix per element.

use super::intrinsics::write_text_argument_as_string;
use super::{
    CodegenError, ExprEmitter, HirCallArg, HirExpression, Primitive, Symbol, Type, type_from_id,
};

/// Emit the join expression when the call is `conglutina` on a `lista<textus>`.
///
/// Returns `Ok(false)` for every other method, receiver, or arity so ordinary
/// method emission remains in charge. The receiver element type is checked here
/// because the catalog row carries the receiver family, not its element type.
pub(super) fn try_generate_list_join(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    method: Symbol,
    args: &[HirCallArg],
) -> Result<bool, CodegenError> {
    if radix_intrinsics::IntrinsicId::from_canonical_key(emitter.codegen.resolve_symbol(method))
        != Some(radix_intrinsics::IntrinsicId::Join)
        || args.len() != 1
    {
        return Ok(false);
    }
    let Some(receiver_ty) = receiver.ty else {
        return Ok(false);
    };
    let (_, payload) = emitter.types.peel_access_marker(receiver_ty);
    let Type::Array(elem_ty) = type_from_id(payload, emitter.types) else {
        return Ok(false);
    };
    if !matches!(
        type_from_id(elem_ty, emitter.types),
        Type::Primitive(Primitive::String)
    ) {
        return Ok(false);
    }
    let separator = emitter.codegen.temp_name('j', receiver.id.0);
    let pieces = emitter.codegen.temp_name('k', receiver.id.0);
    let text_ty = emitter.types.primitive(Primitive::String);
    emitter.writer.write("{ let ");
    emitter.writer.write(&pieces);
    emitter.writer.write(" = &(");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write("); let ");
    emitter.writer.write(&separator);
    emitter.writer.write(": String = ");
    write_text_argument_as_string(emitter, &args[0].expr, text_ty)?;
    emitter.writer.write("; ");
    emitter.writer.write(&pieces);
    emitter
        .writer
        .write(".iter().map(|s| s.as_str()).collect::<Vec<_>>().join(");
    emitter.writer.write(&separator);
    emitter.writer.write(".as_str()) }");
    Ok(true)
}
