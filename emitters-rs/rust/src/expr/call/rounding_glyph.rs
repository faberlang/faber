//! Checked float-to-integer conversion for rounding glyphs.

use super::{CodegenError, ExprEmitter, HirExpression};

pub(super) fn generate(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    method: &str,
) -> Result<(), CodegenError> {
    emitter.writer.write("({ let rounded = (");
    emitter.generate_narrowed_use(receiver)?;
    emitter.writer.write(" as f64).");
    emitter.writer.write(method);
    // i64::MAX rounds to 2^63 in f64, so the upper bound is exclusive.
    emitter.writer.write("(); if !rounded.is_finite() || rounded < -9223372036854775808.0 || rounded >= 9223372036854775808.0 { ");
    emitter
        .writer
        .write(&crate::runtime_spelling::runtime_helper(
            &radix_codegen_shared::runtime_api::TRAP_FAIL,
        ));
    emitter.writer.write(&format!(
        "({:?}) }} rounded as i64 }})",
        radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE
    ));
    Ok(())
}
