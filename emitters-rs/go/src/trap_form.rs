//! Spellings of the generated-Go Faber trap calls (`panic(rt.TrapFail(..)`).
//!
//! A failing index, key, window or guard is a Go `panic` carrying
//! `rt.FaberTrap`, never a bare string: the builtin `panic` stays the raiser
//! (it is a terminating statement in Go's analysis, a helper call is not),
//! and the value carries the contract's line and exit class. Generated
//! `main` defers tty restoration before `rt.TrapHandle()` (the [`HANDLE_SLOT`]
//! this module resolves), so raw mode is restored before a Faber trap becomes
//! process exit. A native Go panic Faber did not raise is re-panicked untouched,
//! and a `cape`-style recover that re-panics unknown values keeps working.
//!
//! The producers are compiler surface spelled here (the `trap.*` runtime-API
//! rows are Rust-target today); each spelling notes the `trap` namespace so
//! the file imports `faber/rt`.

use crate::GoCodegen;

/// `panic(rt.TrapFail("…"))`: a Faber-raised failure in the program-logic
/// class (`error: <text>` on stderr, exit 70).
pub(crate) fn fail(codegen: &GoCodegen<'_>, text: &str) -> String {
    fail_raw(codegen, &format!("{text:?}"))
}

/// [`fail`] with an already-spelled Go string expression.
pub(crate) fn fail_raw(codegen: &GoCodegen<'_>, go_expr: &str) -> String {
    codegen.note_trap_family();
    format!("panic(rt.TrapFail({go_expr}))")
}

/// `panic(rt.TrapFailWith(rt.ExitConversion, "…"))`: a failed conversion
/// (`error: <text>` on stderr, exit 65, the data-error class).
pub(crate) fn conversion_fail(codegen: &GoCodegen<'_>, text: &str) -> String {
    conversion_fail_raw(codegen, &format!("{text:?}"))
}

/// [`conversion_fail`] with an already-spelled Go string expression.
pub(crate) fn conversion_fail_raw(codegen: &GoCodegen<'_>, go_expr: &str) -> String {
    codegen.note_trap_family();
    format!("panic(rt.TrapFailWith(rt.ExitConversion, {go_expr}))")
}

/// An unhandled failable call: error line with the payload-selected class.
pub(crate) fn fail_unhandled_raw(codegen: &GoCodegen<'_>, go_expr: &str) -> String {
    codegen.note_trap_family();
    format!("panic(rt.TrapFailUnhandled({go_expr}))")
}

/// `panic(rt.TrapAbort(<go expr>))`: the explicit program abort
/// (`abort: <reason>` on stderr, exit class from the reason). `go_expr` is
/// the already-spelled Go expression for the reason text (a quoted literal
/// or a runtime `string`).
pub(crate) fn abort_raw(codegen: &GoCodegen<'_>, go_expr: &str) -> String {
    codegen.note_trap_family();
    format!("panic(rt.TrapAbort({go_expr}))")
}

/// [`abort_raw`] with a quoted text: the common literal-reason shape.
pub(crate) fn abort(codegen: &GoCodegen<'_>, reason: &str) -> String {
    abort_raw(codegen, &format!("{reason:?}"))
}

/// The line generated `main` opens with until the whole program is emitted.
/// [`resolve_handle_slot`] then makes it the `rt.TrapHandle()` defer, or drops
/// it when the program never reaches the runtime module.
pub(crate) const HANDLE_SLOT: &str = "// @@trap_handle@@";

/// `defer rt.TrapHandle()` followed by `defer rt.RestoreTTYMode()`: the
/// [`HANDLE_SLOT`] is resolved to both statements so raw tty settings are restored before a
/// Faber trap is converted to process exit.
fn handle_defer(indent: &str) -> String {
    format!("defer rt.TrapHandle()\n{indent}defer rt.RestoreTTYMode()")
}

/// Resolve [`HANDLE_SLOT`] in the finished program text.
///
/// `rt.TrapHandle` lives in the `faber/rt` module, so only a program whose
/// body references `rt` may defer it (the import pass keeps `faber/rt` for
/// exactly those bodies, and a body that references `rt` has already noted
/// the namespace). A program that never reaches the runtime cannot raise a
/// `FaberTrap` either, so the defer would be a dead import.
pub(crate) fn resolve_handle_slot(code: &str) -> String {
    if !code.lines().any(|line| line.trim() == HANDLE_SLOT) {
        return code.to_owned();
    }
    let mut out = String::with_capacity(code.len());
    for line in code.split_inclusive('\n') {
        if line.trim() != HANDLE_SLOT {
            out.push_str(line);
        } else if crate::body_references_package(code, "rt") {
            let indent = &line[..line.len() - line.trim_start().len()];
            out.push_str(indent);
            out.push_str(&handle_defer(indent));
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
#[path = "trap_form_test.rs"]
mod tests;
