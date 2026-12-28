//! Character-indexed nullable text search emission.
use super::{CodegenError, ExprEmitter, HirCallArg, HirExpression, Primitive};

pub(super) fn write(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    args: &[HirCallArg],
    bounded: bool,
) -> Result<(), CodegenError> {
    emitter.writer.write("{ let __find_text = ");
    if !bounded {
        emitter.writer.write("&");
    }
    super::intrinsics::write_text_receiver(emitter, receiver, bounded)?;
    emitter.writer.write("; let __find_needle: String = ");
    super::intrinsics::write_text_argument_as_string(
        emitter,
        &args[0].expr,
        emitter.types.primitive(Primitive::String),
    )?;
    emitter.writer.write("; let __find_offset = ");
    if let Some(offset) = args.get(1) {
        emitter.expr_unwrapped(&offset.expr)?;
    } else {
        emitter.writer.write("0i64");
    }
    emitter.writer.write("; usize::try_from(__find_offset).ok().and_then(|offset| { let text = __find_text.as_str(); let byte = if offset == 0 { 0 } else { let mut chars = text.chars(); chars.nth(offset - 1)?; text.len() - chars.as_str().len() }; text[byte..].find(__find_needle.as_str()).map(|found| (offset + text[byte..byte + found].chars().count()) as i64) }) }");
    Ok(())
}
