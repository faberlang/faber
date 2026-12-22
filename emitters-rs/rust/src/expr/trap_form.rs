//! Spellings of the generated-Rust trap calls (`faber::trap::*`).
//!
//! A failing index, key or assertion is written as a call into the runtime
//! trap module, never as inline `.expect(..)` / `panic!(..)`. The call names
//! come from the runtime-API rows, so no emitter types a runtime path; the
//! [`TrapKind`] variants name the `faber::Trap` kinds whose `Display` text is
//! the failure text the inline forms used to print.

use crate::runtime_spelling::runtime_helper;
use radix_codegen_shared::runtime_api::{
    TRAP_ABORT, TRAP_EXIT_ON_TRAP, TRAP_FAIL, TRAP_FAIL_RESULT, TRAP_OK, TRAP_OK_STATIC,
    TRAP_RAISE, TRAP_REQUIRE, TRAP_SOME, TRAP_TRAP,
};

/// The `faber::Trap` kinds the expression emitters raise.
#[derive(Debug, Clone, Copy)]
pub(crate) enum TrapKind {
    ListIndex,
    TextIndex,
    NegativeIndex,
    AsciiIndex,
    BytesIndex,
    LedgerKey,
    Nonnull,
    RangeStep,
    Lockstep,
    ListLength,
    /// A fixed failure text with no named kind.
    Other(&'static str),
}

impl TrapKind {
    fn variant(self) -> String {
        let name = match self {
            Self::Other(text) => return format!("Other({text:?})"),
            Self::ListIndex => "ListaIndex",
            Self::TextIndex => "TextusIndex",
            Self::NegativeIndex => "NegativeIndex",
            Self::AsciiIndex => "AsciiIndex",
            Self::BytesIndex => "OctetiIndex",
            Self::LedgerKey => "TabulaKey",
            Self::Nonnull => "Nonnull",
            Self::RangeStep => "RangeStep",
            Self::Lockstep => "Lockstep",
            Self::ListLength => "ListaLength",
        };
        name.to_string()
    }
}

/// `faber::Trap::ListaIndex` and friends.
pub(crate) fn kind(kind: TrapKind) -> String {
    format!("{}::{}", runtime_helper(&TRAP_TRAP), kind.variant())
}

/// `faber::trap::some(` : opens an `Option<T>` unwrap that traps on `None`.
pub(crate) fn some_open() -> String {
    format!("{}(", runtime_helper(&TRAP_SOME))
}

/// `, faber::Trap::ListaIndex)` : closes a [`some_open`] call.
pub(crate) fn some_close(trap: TrapKind) -> String {
    format!(", {})", kind(trap))
}

/// The const-item form of [`some_open`]: `faber::trap::some` is not a
/// `const fn`, so a checked integer op inside a `const` item unwraps with a
/// `match` whose `None` arm is a const-evaluable `panic!` (a compile-time
/// failure there).
pub(crate) fn const_some_open() -> &'static str {
    "(match "
}

/// ` { Some(value) => value, None => panic!("..") })` : closes a
/// [`const_some_open`].
pub(crate) fn const_some_close(text: &str) -> String {
    format!(" {{ Some(value) => value, None => panic!({text:?}) }})")
}

/// `faber::trap::ok(` : opens a `Result<T, E>` unwrap that traps on `Err` with
/// `E`'s `{:?}` text after the trap kind's text.
pub(crate) fn ok_open() -> String {
    format!("{}(", runtime_helper(&TRAP_OK))
}

/// `faber::trap::ok_static(` : opens a `Result<T, &'static str>` unwrap that
/// fails with the payload text itself on `Err` (no `{:?}` decoration).
pub(crate) fn ok_static_open() -> String {
    format!("{}(", runtime_helper(&TRAP_OK_STATIC))
}

/// `, faber::Trap::Other("..."))` : closes an [`ok_open`] call.
pub(crate) fn ok_close(trap: TrapKind) -> String {
    format!(", {})", kind(trap))
}

/// `faber::trap::require(` : opens a guard that traps unless its condition holds.
pub(crate) fn require_open() -> String {
    format!("{}(", runtime_helper(&TRAP_REQUIRE))
}

/// `faber::trap::fail(`: opens a free-standing trap.
pub(crate) fn fail_open() -> String {
    format!("{}(", runtime_helper(&TRAP_FAIL))
}

/// `faber::trap::fail_result(`: opens the failure unwrapping of a
/// fallible cursor step.
pub(crate) fn fail_result_open() -> String {
    format!("{}(", runtime_helper(&TRAP_FAIL_RESULT))
}

/// `faber::trap::abort(`: opens the explicit program abort (`mori`), which
/// prints the `abort:` line instead of the `error:` trap line.
pub(crate) fn abort_open() -> String {
    format!("{}(", runtime_helper(&TRAP_ABORT))
}

/// `faber::trap::exit_on_trap();`: the statement generated `main` opens with,
/// so a trap ends the program with its exit class instead of unwinding.
pub(crate) fn exit_on_trap_statement() -> String {
    format!("{}();", runtime_helper(&TRAP_EXIT_ON_TRAP))
}

/// The line generated `main` opens with until the whole program is emitted.
/// [`resolve_exit_on_trap_slot`] then makes it the exit-on-trap call, or drops
/// it when the program never reaches the runtime crate.
pub(crate) const EXIT_ON_TRAP_SLOT: &str = "// @@exit_on_trap@@";

/// `faber::stdout::FlushOnDrop`: emitted at the start of `main` only if this
/// program uses the buffered stdout writer, so every normal return flushes stdout.
pub(crate) const STDOUT_GUARD_SLOT: &str = "// @@stdout_guard@@";

/// `faber::stdout::flush();`: resolved before an explicit process exit, which
/// does not run the generated main's scope guard.
pub(crate) const STDOUT_FLUSH_SLOT: &str = "// @@stdout_flush@@";

/// Resolve [`EXIT_ON_TRAP_SLOT`] in the finished program text.
///
/// `faber::trap::exit_on_trap()` lives in the runtime crate, so only a program
/// that names that crate may call it: a standalone program built with plain
/// `rustc` has no `faber` to call. A program whose text never reaches the
/// runtime cannot trap through it either, so the call would do nothing.
pub(crate) fn resolve_exit_on_trap_slot(code: &str) -> String {
    let uses_runtime = code.match_indices("faber::").any(|(at, _)| {
        !code[..at]
            .chars()
            .next_back()
            .is_some_and(|before| before.is_alphanumeric() || before == '_')
    });
    let uses_stdout = code.contains("faber::stdout::");
    let call = exit_on_trap_statement();
    let mut out = String::with_capacity(code.len());
    for line in code.split_inclusive('\n') {
        if line.trim() == EXIT_ON_TRAP_SLOT {
            if uses_runtime {
                let indent = &line[..line.len() - line.trim_start().len()];
                out.push_str(indent);
                out.push_str(&call);
                out.push('\n');
            }
        } else if line.trim() == STDOUT_GUARD_SLOT {
            if uses_stdout {
                let indent = &line[..line.len() - line.trim_start().len()];
                out.push_str(indent);
                out.push_str("let _stdout_flush_guard = faber::stdout::FlushOnDrop;");
                out.push('\n');
            }
        } else if line.trim() == STDOUT_FLUSH_SLOT {
            if uses_stdout {
                let indent = &line[..line.len() - line.trim_start().len()];
                out.push_str(indent);
                out.push_str("let _ = faber::stdout::flush();");
                out.push('\n');
            }
        } else {
            out.push_str(line);
        }
    }
    out
}

/// `faber::trap::raise(faber::Trap::Conversion("from", "to"))`: a free-standing
/// failed conversion, which exits in the conversion class.
pub(crate) fn raise_conversion(from: &str, to: &str) -> String {
    format!(
        "{}({}::Conversion({from:?}, {to:?}))",
        runtime_helper(&TRAP_RAISE),
        runtime_helper(&TRAP_TRAP)
    )
}

/// `faber::trap::require(<cond>, faber::Trap::RangeStep)`.
pub(crate) fn require(cond: &str, trap: TrapKind) -> String {
    format!("{}{cond}, {})", require_open(), kind(trap))
}
