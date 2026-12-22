//! Cursor-stream materialization helper.
//!
//! `materialize_cursor_stream` runs a generator-as-callback to completion,
//! routing each `cede` yield through [`CursorStreamSink`], and returns the
//! collected list. Compiler emitters use an in-process hidden sink rather
//! than a dedicated host ABI symbol.

/// The `cede` yield sink a running generator reports each yielded value
/// through.
///
/// Mirrors the host side of a `cede` runtime call: every yield appends to
/// the materialized `lista<T>` in program order (append, never prepend, so
/// generator order matches the Rust iterator order).
#[derive(Debug)]
pub struct CursorStreamSink<'a, T> {
    yields: &'a mut Vec<T>,
}

impl<T> CursorStreamSink<'_, T> {
    /// Record one `cede` yield in the materialized list.
    pub fn cede(&mut self, value: T) {
        self.yields.push(value);
    }
}

/// Materialize a generator into a `Vec<T>` (the `lista<T>` carrier) by
/// running it to completion and collecting its `cede` yields.
///
/// `generator` is the generator-as-callback: the host invokes it once,
/// passing the yield sink; each `cede <expr>` inside the generator body
/// reports one yielded value through the sink. The generator's own return
/// value is discarded — the materialized list is the yield sequence alone
/// (reference: the stepper's `eval_cursor_stream`).
///
/// `materialize_cursor_stream` represents that generator invocation for
/// Rust-side helpers; compiler emitters pass the list sink directly.
pub fn materialize_cursor_stream<T, R>(
    generator: impl FnOnce(CursorStreamSink<'_, T>) -> R,
) -> Vec<T> {
    let mut yields = Vec::new();
    let sink = CursorStreamSink {
        yields: &mut yields,
    };
    let _own_value = generator(sink);
    yields
}

#[cfg(test)]
#[path = "cursor_stream_test.rs"]
mod tests;
