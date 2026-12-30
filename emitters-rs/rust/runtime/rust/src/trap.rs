//! Language traps: the one place generated Rust fails.
//!
//! Generated code never writes `.expect(..)`, `.unwrap()` or `panic!(..)`
//! inline. A failing index, a missing key, a bad conversion or a violated
//! assertion goes through this module, so the failure text and the panic site
//! live in the runtime and the generated source reads as plain Faber.
//!
//! A trap is a Faber-raised failure, not a native Rust crash. A library never
//! decides to end the process, so by default a trap unwinds as an ordinary
//! panic carrying the failure text: a test (in this crate or any dependent),
//! a host that catches the run (`catch_unwind`) or an embedding runtime sees
//! it as a panic and asserts or converts it.
//!
//! A program entry point opts in to the process contract with
//! [`exit_on_trap`]; generated `main` calls it first. From then on a trap
//! follows the shared trap contract (`contract::trap`): the process prints the
//! one line `error: <text>` on stderr and exits with the failure's sysexits
//! class (70 for a program that broke its own contract, 65 for a failed
//! conversion), with no `thread 'main' panicked` header and no exit 101. A
//! genuine Rust panic that Faber did not raise (an arithmetic overflow in the
//! runtime itself, a poisoned lock, a bug) is untouched and keeps the native
//! framing and exit 101.
//!
//! Inside an [`isolated`] scope a trap unwinds even after [`exit_on_trap`], so
//! a host that catches a program run (`catch_unwind`: the route-handler spawn
//! in `frame`) still turns it into its own error terminal instead of losing
//! the process. The exit path is covered by the subprocess test in
//! `tests/trap_exit.rs`.
//!
//! The text of each [`Trap`] is the text the generated code used to pass to
//! `.expect(..)` / `panic!(..)`: `Option::expect(msg)` reads `msg`,
//! `Result::expect(msg)` reads `msg: {err:?}`, and [`some`] / [`ok`] reproduce
//! those.

use core::fmt;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::contract::trap::{
    ABORT_LINE_PREFIX, EXIT_CONVERSION, EXIT_PROGRAM_LOGIC, TRAP_LINE_PREFIX, UNWRAP_OF_NIHIL,
    abort_exit_class, arithmetic_fault_variant, fault_code, trap_line_with_code,
};

/// Whether a trap outside an [`isolated`] scope ends the process. Off until a
/// program entry point calls [`exit_on_trap`].
static EXIT_ON_TRAP: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// Depth of [`isolated`] scopes open on this thread.
    static ISOLATED: Cell<usize> = const { Cell::new(0) };
}

/// A closed set of language traps. `Display` is the exact failure text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trap {
    /// `lista` index out of range.
    ListaIndex,
    /// `textus` index out of range.
    TextusIndex,
    /// An index or window bound into a collection that is negative. It is its
    /// own failure, not the collection's out-of-bounds one.
    NegativeIndex,
    /// `ascii` index out of range.
    AsciiIndex,
    /// `octeti` index out of range.
    OctetiIndex,
    /// `tabula` lookup of an absent key.
    TabulaKey,
    /// A `nonnull` assertion met `none`.
    Nonnull,
    /// A range step that is not positive.
    RangeStep,
    /// `itera` over sources of unequal length.
    Lockstep,
    /// Elementwise `lista` operation over unequal lengths.
    ListaLength,
    /// A bounded `lista` literal larger than its capacity.
    Capacity,
    /// A failable call that failed where no recovery was declared.
    FailableCall,
    /// A conversion `from` to `to` that failed.
    Conversion(&'static str, &'static str),
    /// A conversion `from` to `to` whose value does not fit.
    OutOfRange(&'static str, &'static str),
    /// A shift count larger than the exact integer shift bound.
    ShiftCountTooLarge,
    /// Any other fixed message, printed verbatim.
    Other(&'static str),
}

// Keep canonical Faber type labels aligned with the runtime contract's
// `trap::text::type_word`; callers may also pass already-rendered words.
fn type_word(label: &str) -> &str {
    match label {
        "numerus" => "integer",
        "fractus" => "float",
        "textus" => "text",
        "bivalens" => "bool",
        "instans" => "instant",
        "littera" => "character",
        "decimal" => "decimal",
        "valor" => "value",
        "lista" => "list",
        "verba" => "words",
        "paginae" => "pages",
        "ranged lista" => "ranged list",
        "tabula" => "map",
        "genus" => "record",
        "nihil" => "none",
        "sermo" => "channel",
        other => other,
    }
}

fn conversion_failed_text(from: &str, to: &str) -> String {
    format!("{} to {} conversion failed", type_word(from), type_word(to))
}

fn conversion_out_of_range_text(from: &str, to: &str) -> String {
    let (from, to) = (type_word(from), type_word(to));
    if from == to {
        format!("{to} conversion out of range")
    } else {
        format!("{from} to {to} conversion out of range")
    }
}

impl fmt::Display for Trap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Trap::ListaIndex => f.write_str("array index out of bounds"),
            Trap::TextusIndex => f.write_str("text index out of bounds"),
            Trap::NegativeIndex => f.write_str("expected non-negative integer index"),
            Trap::AsciiIndex => f.write_str("ascii index trap"),
            Trap::OctetiIndex => f.write_str("list<b8> index trap"),
            Trap::TabulaKey => f.write_str("map missing key"),
            Trap::Nonnull => f.write_str(UNWRAP_OF_NIHIL),
            Trap::RangeStep => f.write_str("range step must be positive"),
            Trap::Lockstep => f.write_str("iteration sources must have equal length"),
            Trap::ListaLength => f.write_str("list elementwise length mismatch"),
            Trap::Capacity => f.write_str("bounded list literal exceeds capacity"),
            Trap::FailableCall => f.write_str("failable call failed"),
            Trap::Conversion(from, to) => f.write_str(&conversion_failed_text(from, to)),
            Trap::OutOfRange(from, to) => f.write_str(&conversion_out_of_range_text(from, to)),
            Trap::ShiftCountTooLarge => f.write_str("integer overflow"),
            Trap::Other(text) => f.write_str(text),
        }
    }
}

impl Trap {
    /// The sysexits class the trap exits with: a failed conversion is a data
    /// error, every other trap a program-logic failure.
    #[must_use]
    pub const fn exit_class(&self) -> i32 {
        match self {
            Trap::Conversion(..) | Trap::OutOfRange(..) => EXIT_CONVERSION,
            _ => EXIT_PROGRAM_LOGIC,
        }
    }

    /// A `Trap::ShiftCountTooLarge` or a `Trap::Other` whose text is exactly
    /// an `ArithmeticaFault` sentence is that fault; `None` for any other trap.
    fn arithmetic_variant(&self) -> Option<&'static str> {
        match self {
            Trap::ShiftCountTooLarge => Some("ShiftCountTooLarge"),
            Trap::Other(text) => arithmetic_fault_variant(text),
            _ => None,
        }
    }

    /// The declared built-in fault identity, the `(family, variant)` pair of
    /// `runtime/faults.fab`. Traps without a family member are `None` and
    /// keep the plain `error: <text>` line.
    #[must_use]
    pub fn fault_identity(&self) -> Option<(&'static str, &'static str)> {
        if let Some(variant) = self.arithmetic_variant() {
            return Some(("ArithmeticaFault", variant));
        }
        match self {
            Trap::ListaIndex => Some(("IndexFault", "ListIndexOutOfBounds")),
            Trap::TextusIndex => Some(("IndexFault", "TextIndexOutOfBounds")),
            Trap::NegativeIndex => Some(("IndexFault", "NegativeIndex")),
            Trap::OctetiIndex => Some(("IndexFault", "BytesIndexOutOfBounds")),
            Trap::TabulaKey => Some(("MapFault", "MissingKey")),
            Trap::RangeStep => Some(("RangeFault", "RangeStep")),
            Trap::Conversion(..) => Some(("ConversioFault", "Failed")),
            Trap::OutOfRange(..) => Some(("ConversioFault", "OutOfRange")),
            Trap::AsciiIndex
            | Trap::Nonnull
            | Trap::Lockstep
            | Trap::ListaLength
            | Trap::Capacity
            | Trap::FailableCall
            | Trap::ShiftCountTooLarge
            | Trap::Other(_) => None,
        }
    }

    /// The registered `ERRnnn` code of the trap, `None` when no family names
    /// it.
    #[must_use]
    pub fn fault_code(&self) -> Option<&'static str> {
        let (family, variant) = self.fault_identity()?;
        fault_code(family, variant)
    }

    /// The one stderr line (without the newline): a family-named trap carries
    /// its code as `error[ERRnnn]: <text>`, every other trap the plain
    /// `error: <text>`.
    #[must_use]
    pub fn line(&self) -> String {
        match self.fault_code() {
            Some(code) => trap_line_with_code(code, &self.to_string()),
            None => format!("{TRAP_LINE_PREFIX}{self}"),
        }
    }
}

/// Format a caught built-in fault variant using its registered `ERRnnn` code
/// and the contract sentence: `[ERRnnn] <text>`. Returns `None` for `IoFault`
/// and any identity absent from the five built-in fault families.
#[must_use]
pub fn fault_display(family: &str, variant: &str, from: &str, to: &str) -> Option<String> {
    let code = fault_code(family, variant)?;
    let text = match (family, variant) {
        ("ConversioFault", "Failed") => conversion_failed_text(from, to),
        ("ConversioFault", "OutOfRange") => conversion_out_of_range_text(from, to),
        ("IndexFault", "NegativeIndex") => Trap::NegativeIndex.to_string(),
        ("IndexFault", "ListIndexOutOfBounds") => Trap::ListaIndex.to_string(),
        ("IndexFault", "ListWindowOutOfBounds") => "list window out of bounds".to_owned(),
        ("IndexFault", "TextIndexOutOfBounds") => Trap::TextusIndex.to_string(),
        ("IndexFault", "TextWindowOutOfBounds") => "text window out of bounds".to_owned(),
        ("IndexFault", "BytesIndexOutOfBounds") => Trap::OctetiIndex.to_string(),
        ("IndexFault", "TensorStoreOutOfBounds") => {
            crate::contract::tensor::ERR_PONDE_INVALID_INDEX.to_owned()
        }
        ("MapFault", "MissingKey") => Trap::TabulaKey.to_string(),
        ("MapFault", "ChangedDuringIteration") => "map changed size during iteration".to_owned(),
        ("MapFault", "PushAtCapacity") => "bounded collection push at capacity".to_owned(),
        ("RangeFault", "RangeStep") => Trap::RangeStep.to_string(),
        ("RangeFault", "IntervalStep") => "interval step must be positive".to_owned(),
        ("RangeFault", "IntervalBoundsMonotonic") => {
            "interval bounds must be monotonic (start ≼ end)".to_owned()
        }
        ("RangeFault", "IntervalClampEmpty") => {
            "interval clamp produced an empty interval".to_owned()
        }
        ("ArithmeticaFault", "DivideByZero") => "integer division failed".to_owned(),
        ("ArithmeticaFault", "Overflow") | ("ArithmeticaFault", "ShiftCountTooLarge") => {
            "integer overflow".to_owned()
        }
        ("ArithmeticaFault", "ModulusDivideByZero") => "modular division failed".to_owned(),
        ("ArithmeticaFault", "NegativeShiftCount") => "negative shift count".to_owned(),
        ("ArithmeticaFault", "NegativeExponent") => {
            "integer power failed: negative exponent".to_owned()
        }
        _ => return None,
    };
    Some(format!("[{code}] {text}"))
}

/// Make a trap end the process with its exit class (see the module doc)
/// instead of unwinding. Called once by a program entry point (generated
/// `main`) before it runs; process-wide, so traps on any thread end the
/// process except inside an [`isolated`] scope. A library or test never calls
/// it.
pub fn exit_on_trap() {
    EXIT_ON_TRAP.store(true, Ordering::Relaxed);
}

/// Run `f` with traps raised on this thread unwinding as panics instead of
/// ending the process. A host that catches the run (`catch_unwind`) wraps the
/// guarded call in this, so the trap reaches its handler.
pub fn isolated<R>(f: impl FnOnce() -> R) -> R {
    struct Scope;
    impl Drop for Scope {
        fn drop(&mut self) {
            ISOLATED.with(|depth| depth.set(depth.get() - 1));
        }
    }
    ISOLATED.with(|depth| depth.set(depth.get() + 1));
    let _scope = Scope;
    f()
}

/// Whether a trap on this thread unwinds instead of ending the process.
fn unwinds() -> bool {
    !EXIT_ON_TRAP.load(Ordering::Relaxed) || ISOLATED.with(|depth| depth.get() > 0)
}

#[cfg(test)]
pub(crate) fn isolated_depth_for_test() -> usize {
    ISOLATED.with(Cell::get)
}

/// End the process with the one stderr line `<prefix><msg>` and `class`.
fn exit_with(prefix: &str, msg: &dyn fmt::Display, class: i32) -> ! {
    let _ = crate::stdout::flush();
    crate::stdout::eprintln(format_args!("{prefix}{msg}"));
    std::process::exit(class)
}

/// End the process with the already-rendered contract line and `class`.
fn exit_line(line: &str, class: i32) -> ! {
    let _ = crate::stdout::flush();
    crate::stdout::eprintln(format_args!("{line}"));
    std::process::exit(class)
}

/// Fail with `msg` in the program-logic class: the shared entry for language
/// traps. Prints `error: <msg>` and exits 70 once [`exit_on_trap`] is in
/// force, or unwinds (by default, and inside an [`isolated`] scope).
///
/// # Panics
///
/// Unless [`exit_on_trap`] is in force (or inside an [`isolated`] scope), with `msg`.
#[cold]
#[inline(never)]
#[track_caller]
pub fn fail(msg: impl fmt::Display) -> ! {
    fail_with(EXIT_PROGRAM_LOGIC, msg)
}

/// [`fail`] with an explicit sysexits `class`.
///
/// # Panics
///
/// Unless [`exit_on_trap`] is in force (or inside an [`isolated`] scope), with `msg`.
#[cold]
#[inline(never)]
#[track_caller]
pub fn fail_with(class: i32, msg: impl fmt::Display) -> ! {
    assert!(!unwinds(), "{msg}");
    let msg = msg.to_string();
    // A hard-coded arithmetic sentence is delivered as its registered fault.
    if let Some(line) = arithmetic_fault_variant(&msg)
        .and_then(|variant| fault_code("ArithmeticaFault", variant))
        .map(|code| trap_line_with_code(code, &msg))
    {
        exit_line(&line, class);
    }
    exit_with(TRAP_LINE_PREFIX, &msg, class)
}

/// Fail with the trap `k` in its own exit class: `error: <text of k>`.
///
/// # Panics
///
/// Unless [`exit_on_trap`] is in force (or inside an [`isolated`] scope), with the text of `k`.
#[cold]
#[inline(never)]
#[track_caller]
pub fn raise(k: Trap) -> ! {
    assert!(!unwinds(), "{k}");
    exit_line(&k.line(), k.exit_class())
}

/// The explicit program abort (`mori`): prints `abort: <msg>` and exits in
/// the reason's fault class, or 70 for an uncoded reason,
/// once [`exit_on_trap`] is in force, or unwinds (by default, and inside an
/// [`isolated`] scope).
///
/// # Panics
///
/// Unless [`exit_on_trap`] is in force (or inside an [`isolated`] scope), with `msg`.
#[cold]
#[inline(never)]
#[track_caller]
pub fn abort(msg: impl fmt::Display) -> ! {
    assert!(!unwinds(), "{msg}");
    let msg = msg.to_string();
    exit_with(ABORT_LINE_PREFIX, &msg, abort_exit_class(&msg))
}

/// `Option<T>` to `T`, trapping with `k` on `None`.
///
/// # Panics
///
/// With the text of `k` when `v` is `None`.
#[inline]
#[track_caller]
pub fn some<T>(v: Option<T>, k: Trap) -> T {
    match v {
        Some(value) => value,
        None if k == Trap::Nonnull => fail(UNWRAP_OF_NIHIL),
        None => raise(k),
    }
}

/// `Result<T, E>` to `T`, trapping with `k` on `Err`. The failure text is
/// `Result::expect`'s: `"{k}: {err:?}"`.
///
/// # Panics
///
/// With `"{k}: {err:?}"` when `r` is `Err`.
#[inline]
#[track_caller]
pub fn ok<T, E: fmt::Debug>(r: Result<T, E>, k: Trap) -> T {
    match r {
        Ok(value) => value,
        Err(err) => fail_with(k.exit_class(), format_args!("{k}: {err:?}")),
    }
}

/// `Result<T, E>` to `T`, failing with the error payload itself on `Err`.
/// String and `str` payloads are unquoted; nominal error types use their
/// `Debug` representation because generated error carriers need not implement
/// `Display`.
#[inline]
#[track_caller]
pub fn fail_result<T, E: fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(value) => value,
        Err(error) => {
            let payload = abort_payload(&error);
            fail_with(abort_exit_class(&payload), payload)
        }
    }
}

/// Keep string-like error payloads as their contents rather than their quoted `Debug` form;
/// generated nominal errors that have no `Display` implementation use the ordinary `Debug` text.
fn abort_payload<E: fmt::Debug>(error: &E) -> String {
    let rendered = format!("{error:?}");
    if !matches!(std::any::type_name::<E>(), "alloc::string::String" | "&str") {
        return rendered;
    }
    unescape_debug_string(&rendered).unwrap_or(rendered)
}

/// Decode the quoted string form emitted by `Debug` for `String` and `str`.
fn unescape_debug_string(rendered: &str) -> Option<String> {
    let mut chars = rendered.strip_prefix('"')?.strip_suffix('"')?.chars();
    let mut decoded = String::new();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            decoded.push(ch);
            continue;
        }
        match chars.next()? {
            '0' => decoded.push('\0'),
            'n' => decoded.push('\n'),
            'r' => decoded.push('\r'),
            't' => decoded.push('\t'),
            '\\' => decoded.push('\\'),
            '"' => decoded.push('"'),
            'u' => {
                if chars.next()? != '{' {
                    return None;
                }
                let mut scalar = String::new();
                for digit in chars.by_ref() {
                    if digit == '}' {
                        break;
                    }
                    if digit != '_' {
                        scalar.push(digit);
                    }
                }
                decoded.push(char::from_u32(u32::from_str_radix(&scalar, 16).ok()?)?);
            }
            _ => return None,
        }
    }
    Some(decoded)
}

/// `Result<T, &'static str>` to `T`; the failure text is the `Err` text itself
/// (the tensor and sparsa constructors name their own failure).
///
/// # Panics
///
/// With the `Err` text when `r` is `Err`.
#[inline]
#[track_caller]
pub fn ok_static<T>(r: Result<T, &'static str>) -> T {
    match r {
        Ok(value) => value,
        Err(text) => fail(text),
    }
}

/// Trap with `k` unless `cond` holds.
///
/// # Panics
///
/// With the text of `k` when `cond` is false.
#[inline]
#[track_caller]
pub fn require(cond: bool, k: Trap) {
    if !cond {
        raise(k);
    }
}

/// A state the emitter proves impossible. `why` names the broken invariant.
///
/// # Panics
///
/// Always, with `internal error: entered unreachable code: {why}`.
#[cold]
#[inline(never)]
#[track_caller]
pub fn unreachable(why: &'static str) -> ! {
    fail(format_args!(
        "internal error: entered unreachable code: {why}"
    ))
}
