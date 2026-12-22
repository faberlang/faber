//! `target ⇇ value` on the Rust target.
//!
//! Emits the runtime's `write_values` carrier method: the value's logical
//! contents are copied into the target's existing storage, so every other
//! handle on that storage observes the write. The call returns
//! `Result<(), &'static str>`, and the operator form has no reporting channel:
//! a failure there — a runtime-extent shape mismatch, an edge-view
//! destination, or an unresolved optional source — dies through the runtime's
//! trap seam with the text `write_values` itself returns.

use super::ExprEmitter;
use super::trap_wrap::{ReceiverMark, wrap_ok_static};
use radix_codegen_shared::CodegenError;
use radix_hir::HirExpression;

/// Emit `target.write_values(&(value))` as an unconditional trap.
///
/// The target is borrowed mutably like every other in-place tensor verb; the
/// value expression is evaluated once, before the call writes anything. The
/// outcome is never propagated into an enclosing `⇥` channel and never routed
/// into a handled-result label.
pub(super) fn generate_copy_into(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &HirExpression,
    value: &HirExpression,
) -> Result<(), CodegenError> {
    super::access::refuse_tensor_window_destination(emitter, target)?;
    let mark = ReceiverMark::here(emitter.writer);
    emitter.generate_narrowed_use_mut(target)?;
    emitter.writer.write(".write_values(&(");
    emitter.expr(value)?;
    emitter.writer.write("))");
    wrap_ok_static(emitter.writer, mark);
    Ok(())
}
