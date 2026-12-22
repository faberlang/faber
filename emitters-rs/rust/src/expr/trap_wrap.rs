//! Prefix trap wrapping for failing `Option` / `Result` receivers.
//!
//! A conversion or tensor call that cannot recover is written as a runtime
//! trap call, never as inline `.expect(..)`: `faber::trap::some(recv, kind)`
//! for an `Option`, `faber::trap::ok(recv, kind)` for a `Result` whose error
//! prints with `{:?}`, and `faber::trap::ok_static(recv)` for a
//! `Result<_, &'static str>` that names its own failure.
//!
//! The receiver is emitted before the outcome is known, so the emitter takes a
//! [`ReceiverMark`] where the receiver starts (the value
//! `begin_handled_conversio_match` returns) and the outcome writer wraps what
//! was written since. The failure text is the text the inline form printed;
//! [`trap_kind`] maps a fixed message onto the `faber::Trap` kind whose
//! `Display` is that message.

use crate::runtime_spelling::runtime_helper;
use radix_codegen_shared::runtime_api::{
    TRAP_FAIL_RESULT, TRAP_OK, TRAP_OK_STATIC, TRAP_SOME, TRAP_TRAP,
};
use radix_codegen_shared::{CodeWriter, WriterMark};

/// Where a receiver expression starts in the writer.
///
/// A handled `match ` prefix may already sit in front of the receiver
/// (`begin_handled_conversio_match`): an aborting outcome drops that prefix, so
/// the mark also remembers where the keyword began.
#[derive(Clone, Copy, Debug)]
pub(super) struct ReceiverMark {
    start: usize,
    mark: WriterMark,
    at_line_start: bool,
    /// Writer position before a `match ` prefix the emitter wrote ahead of the
    /// receiver; `None` when no prefix precedes it. [`Self::wrap`] rewinds past
    /// it so an aborting outcome writes the trap call alone.
    match_prefix: Option<WriterMark>,
}

impl ReceiverMark {
    /// The position the next write lands at.
    pub(super) fn here(writer: &CodeWriter) -> Self {
        let text = writer.as_str();
        Self {
            start: text.len(),
            mark: writer.mark(),
            at_line_start: text.is_empty() || text.ends_with('\n'),
            match_prefix: None,
        }
    }

    /// A receiver the emitter opened with a handled `match ` prefix, where
    /// `prefix` is the writer position before that keyword.
    pub(super) fn after_match_prefix(writer: &CodeWriter, prefix: WriterMark) -> Self {
        let mut mark = Self::here(writer);
        mark.match_prefix = Some(prefix);
        mark
    }

    /// Re-open the text written since the mark with `open` in front of it.
    ///
    /// An aborting outcome rewrites the receiver rather than adding match arms,
    /// so a `match ` prefix written before the mark is dropped with it.
    fn wrap(self, writer: &mut CodeWriter, open: &str) {
        let tail = writer.as_str()[self.start..].to_owned();
        writer.rewind(self.match_prefix.unwrap_or(self.mark));
        writer.write(open);
        let receiver = if self.at_line_start {
            tail.trim_start_matches(' ')
        } else {
            tail.as_str()
        };
        writer.write_raw(receiver);
    }
}

/// `recv` becomes `faber::trap::some(recv, <kind of message>)`.
pub(super) fn wrap_some(writer: &mut CodeWriter, mark: ReceiverMark, message: &str) {
    mark.wrap(writer, &format!("{}(", runtime_helper(&TRAP_SOME)));
    writer.write(&format!(", {})", trap_kind(message)));
}

/// `recv` becomes `faber::trap::fail_result(recv)`, preserving the error payload as the
/// failure text for an uncaught failable call.
pub(super) fn wrap_fail_result(writer: &mut CodeWriter, mark: ReceiverMark) {
    mark.wrap(writer, &format!("{}(", runtime_helper(&TRAP_FAIL_RESULT)));
    writer.write(")");
}

/// `recv` becomes `faber::trap::ok(recv, <kind of message>)`.
pub(super) fn wrap_ok(writer: &mut CodeWriter, mark: ReceiverMark, message: &str) {
    mark.wrap(writer, &format!("{}(", runtime_helper(&TRAP_OK)));
    writer.write(&format!(", {})", trap_kind(message)));
}

/// `recv` becomes `faber::trap::ok_static(recv)`.
pub(super) fn wrap_ok_static(writer: &mut CodeWriter, mark: ReceiverMark) {
    mark.wrap(writer, &format!("{}(", runtime_helper(&TRAP_OK_STATIC)));
    writer.write(")");
}

/// The `faber::Trap` expression whose `Display` is exactly `message`.
pub(super) fn trap_kind(message: &str) -> String {
    let trap = runtime_helper(&TRAP_TRAP);
    match message {
        "failable call failed" => return format!("{trap}::FailableCall"),
        "bounded list literal exceeds capacity" => return format!("{trap}::Capacity"),
        _ => {}
    }
    for (suffix, variant) in [
        (" conversion failed", "Conversion"),
        (" conversion out of range", "OutOfRange"),
    ] {
        let Some(pair) = message.strip_suffix(suffix) else {
            continue;
        };
        if let Some((from, to)) = pair.rsplit_once(" to ")
            && is_word(from)
            && is_word(to)
        {
            return format!("{trap}::{variant}({from:?}, {to:?})");
        }
        // The shared contract renders an equal-word narrowing as one word:
        // `integer conversion out of range`. It is still a conversion trap,
        // never `Other` (which exits in the program-logic class).
        if variant == "OutOfRange" && is_word(pair) {
            return format!("{trap}::OutOfRange({pair:?}, {pair:?})");
        }
    }
    format!("{trap}::Other({message:?})")
}

fn is_word(text: &str) -> bool {
    let text = text.strip_prefix("bounded ").unwrap_or(text);
    text == "list<b8>"
        || (!text.is_empty() && text.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
}
