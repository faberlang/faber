//! `runtime/clif` — the public host runtime a CLIF-compiled Faber program
//! links (goal `docs/factory/radix-mir-clif/goal.md`).
//!
//! The C `main` is emitted into the program object (the LLVM route's
//! pattern), so this archive never defines `main` and links cleanly as an
//! rlib. The emitted `main` hands the runtime the address of the program's
//! `faber_clif_incipit`; the runtime captures argv, installs the program's
//! output tokens, runs the incipit, flushes, and exits with the
//! runner's codes (D5: the entry's own exit status, 0 unless `main exit` names
//! one, and 1 on an uncaught failure or a trap).
//! Display goes through `radix-runtime-contract`, the same helpers the MIR
//! runner uses, so scalar output cannot drift from the oracle.
//!
//! Faber programs on this target are single-threaded (`@ kernel` and device
//! blocks are declined), so the process-global state needs no locking beyond
//! what a `static` demands.

mod arena;
mod arena_region;
pub use arena::Arena;
mod dec;
/// The decimal tensor-cell carrier, which the device bridge applies to flat-list cells.
pub use dec::{__faber_clif_v1_dec_cell, __faber_clif_v1_dec_stored};
mod format_rt;
mod format_spec;
// Compile the generated-Rust renderers in the host tests to compare both runtimes.
#[cfg(test)]
use magnus::{Magnus, Radix};
mod complex;
mod inf;
mod ins;
#[allow(dead_code, clippy::all, clippy::pedantic)]
#[path = "../../../crates/handroll/src/magnus.rs"]
mod magnus;
mod pages;
mod param_float;
mod regex_program;
mod regex_rt;
#[cfg(test)]
#[allow(dead_code)]
#[path = "../../rust/src/format.rs"]
mod rust_format;
// The `¶` runtime tests stay beside their module but are declared from this
// host file, so `format_spec.rs` itself stays free of test-only `mod`
// declarations: the radix-types parity test includes that file by path (the
// crate-direction law forbids the reverse cargo edge), and would otherwise
// drag these host-only bindings along.
#[cfg(test)]
mod format_spec_tests;
mod symbols;
pub(crate) mod tensor;
mod words;
// The exact float-sum accumulator is shared with the compiler's MIR crate:
// the source is included by path, as the Magnus copy below is, so the
// archive's tensor sums cannot drift from the interpreter's. The file names
// `handroll::Magnus`; the wrapper's own `handroll` module resolves that name
// to the Magnus this crate already includes, keeping the crate-direction law
// (runtime reaches crates/ only via radix-abi / faber-leaf cargo edges).
pub(crate) mod float_sum {
    include!("../../../crates/radix-mir/src/float_sum.rs");
    mod handroll {
        pub use crate::magnus::Magnus;
    }
}
mod producer;
// Public so the ABI layer (`crates/radix-mir-clif`) can reach it without an
// export of its own: `-D warnings` treats an unreachable `pub` item in a
// private module as dead code.
pub mod sermo;

pub use symbols::runtime_symbols;

use std::ffi::CStr;
use std::ffi::c_char;
use std::io::{BufRead, Read, Write};
use std::sync::Mutex;
use std::sync::OnceLock;

use radix_runtime_contract::display::{display_bivalens, display_fractus};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_runtime_contract::trap::text::{self as trap_text, window_inside};
use radix_runtime_contract::trap::{
    ABORT_LINE_PREFIX, Trap, TrapKind, abort_exit_status, exit_status, trap_line,
    trap_line_with_code,
};

use crate::arena::{ArenaBuf, ArenaPointer, out_of_memory};

#[cfg(test)]
pub(crate) fn test_arena_ptr() -> *const Arena {
    crate::arena::test_arena_ptr()
}

/// Process-global runtime state, written once by [`__faber_clif_v1_main`].
struct Context {
    arguments: Vec<String>,
}

static CONTEXT: OnceLock<Context> = OnceLock::new();
static TOKENS: OnceLock<DisplayTokens> = OnceLock::new();
static OUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());

/// The runtime's argument list for `argumenta`, excluding the host's `argv[0]`.
///
/// Empty before [`__faber_clif_v1_main`] has run.
pub fn arguments() -> &'static [String] {
    CONTEXT
        .get()
        .map_or(&[], |context| context.arguments.as_slice())
}

fn tokens() -> &'static DisplayTokens {
    TOKENS.get_or_init(|| DisplayTokens {
        true_: "true".to_owned(),
        false_: "false".to_owned(),
        none: "none".to_owned(),
        tuple: "tuple".to_owned(),
    })
}

fn capture_arguments(argument_count: i32, argument_values: *const *const c_char) -> Vec<String> {
    if argument_values.is_null() {
        return Vec::new();
    }
    (1..usize::try_from(argument_count).unwrap_or(0))
        .filter_map(|index| {
            let pointer = unsafe { *argument_values.add(index) };
            if pointer.is_null() {
                return None;
            }
            let bytes = unsafe { CStr::from_ptr(pointer) };
            // Match the LLVM host: invalid UTF-8 becomes replacement characters.
            Some(bytes.to_string_lossy().into_owned())
        })
        .collect()
}

/// Flush buffered stdout for an embedder that ends the process itself.
pub fn flush_output() {
    flush();
}

/// Flush buffered stdout. Called before every exit path.
fn flush() {
    if let Ok(mut buffer) = OUT.lock() {
        let mut stdout = std::io::stdout();
        let _ = stdout.write_all(&buffer);
        let _ = stdout.flush();
        buffer.clear();
    }
}

fn emit(stream: i32, line: &str) {
    if stream == 0 {
        if let Ok(mut buffer) = OUT.lock() {
            buffer.extend_from_slice(line.as_bytes());
            buffer.push(b'\n');
            if buffer.len() > 1 << 16 {
                let mut stdout = std::io::stdout();
                let _ = stdout.write_all(&buffer);
                buffer.clear();
            }
        }
    } else {
        let mut stderr = std::io::stderr();
        let _ = writeln!(stderr, "{line}");
    }
}

/// The program's entry as the backend emits it: installs the output words,
/// runs the program, and returns the process exit status.
pub type Incipit = unsafe extern "C" fn(*const std::ffi::c_void) -> i32;

/// Run a program: record its arguments, install the root arena, call its
/// `incipit`, release the arena, flush stdout and hand back the exit status. A
/// trap or an uncaught failure never returns; it flushes and exits the process
/// with its own status.
///
/// This is the one entry both routes share. A linked executable reaches it
/// through the emitted C `main` ([`__faber_clif_v1_main`]); an in-process image
/// (`faber run --target clif-jit`) calls it directly with the address of the
/// JIT-compiled `incipit`, so the program owns the process exactly as it does
/// when linked.
///
/// # Safety
///
/// `incipit` must be the `faber_clif_incipit` the backend emitted for the
/// program: an `(arena) -> i32` function in the C calling convention that stays
/// callable for the duration of the call.
pub unsafe fn run_program(arguments: Vec<String>, incipit: Incipit) -> i32 {
    // The entry hands back the process exit status (`main exit <expr>`), 0
    // when it returns nothing.
    unsafe { with_run_arena(arguments, |arena| incipit(arena)) }
}

/// Run `body` under the run setup and teardown `run_program` gives a program: record the
/// arguments, reset conversation, producer and leaf execution state, install
/// a fresh root arena for `body`,
/// then release everything and flush stdout once `body` hands back its result.
///
/// This is the entry for an embedder that reads a result out of the arena before it is released
/// (build-time evaluation reads a value shim's cell with the `*_cells` readers below); anything
/// `body` returns must not borrow from the arena. A trap or an uncaught failure inside `body`
/// never returns, exactly as in [`run_program`].
///
/// # Safety
///
/// `body` receives the root arena pointer and must pass it only to emitted code of the matching
/// runtime ABI, which must stay callable for the duration of the call.
pub unsafe fn with_run_arena<R>(
    arguments: Vec<String>,
    body: impl FnOnce(*const std::ffi::c_void) -> R,
) -> R {
    let _ = CONTEXT.set(Context {
        arguments: arguments.clone(),
    });
    // One program, one run, one root arena: fresh conversations, fresh
    // producers, fresh leaf execution state (a prior in-process run's entropy
    // seed, argv, stream handles and parked producer threads never cross), a
    // fresh arena installed for the incipit,
    // and everything released when it hands back the status. A trap path
    // exits the process, whose kernel reclaims the chunks — the same law the
    // linked C route runs under. `processus:argumenta` reads the installed
    // argv, the same crossing the runner's `install_argv` makes.
    sermo::reset_conversations();
    producer::reset_producers();
    faber_leaf::reset_execution_state();
    faber_leaf::process::install_argv(arguments);
    let arena = Arena::new();
    let arena_pointer = std::ptr::from_ref(&arena).cast::<std::ffi::c_void>();
    let result = body(arena_pointer);
    // The incipit may have installed handles whose slots live in the root
    // arena. Remove every process-global reference before releasing it, and
    // close stateful leaves at this same run boundary.
    sermo::reset_conversations();
    producer::reset_producers();
    faber_leaf::reset_execution_state();
    drop(arena);
    flush();
    result
}

/// The runtime entry the emitted `main` shim calls.
///
/// # Safety
///
/// `argument_values` addresses `argument_count` C strings (or is null) and
/// `incipit` is the program's emitted `faber_clif_incipit`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_main(
    argument_count: i32,
    argument_values: *const *const c_char,
    incipit: Incipit,
) -> i32 {
    unsafe { run_program(capture_arguments(argument_count, argument_values), incipit) }
}

/// Build an arena-owned list of text cells from the arguments captured for this run.
fn entry_argument_list(arena: *const Arena, values: &[String]) -> *mut List {
    let items: Vec<_> = values
        .iter()
        .map(|value| (TAG_TEXT, text_new(arena, value.as_bytes()) as i64))
        .collect();
    list_new_from(arena, &items)
}

/// Return the program's captured arguments as a fresh list of text cells.
///
/// The list excludes the host executable name; each call returns a new list whose contents and
/// text handles are owned by the current run arena.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_entry_args(arena: *const Arena) -> *mut List {
    entry_argument_list(arena, arguments())
}

/// Install the program's output tokens: true, false, none, tuple.
///
/// # Safety
///
/// Each pointer addresses its length in readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_set_display_tokens(
    _arena: *const Arena,
    true_pointer: *const u8,
    true_length: i64,
    false_pointer: *const u8,
    false_length: i64,
    none_pointer: *const u8,
    none_length: i64,
    tuple_pointer: *const u8,
    tuple_length: i64,
) {
    let word = |pointer: *const u8, length: i64| -> String {
        let length = usize::try_from(length).unwrap_or(0);
        let bytes = unsafe { std::slice::from_raw_parts(pointer, length) };
        String::from_utf8_lossy(bytes).into_owned()
    };
    let _ = TOKENS.set(DisplayTokens {
        true_: word(true_pointer, true_length),
        false_: word(false_pointer, false_length),
        none: word(none_pointer, none_length),
        tuple: word(tuple_pointer, tuple_length),
    });
}

/// Print the program's generated `--help` text when its arguments ask for it.
///
/// A request is `--help` or `-h` before a `--` argument. The text is printed to stdout with one
/// trailing newline and the call returns 1; otherwise nothing is printed and it returns 0.
///
/// # Safety
///
/// `text_pointer` addresses `text_length` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_cli_help(
    _arena: *const Arena,
    text_pointer: *const u8,
    text_length: i64,
) -> i32 {
    let asked = arguments()
        .iter()
        .take_while(|argument| argument.as_str() != "--")
        .any(|argument| argument == "--help" || argument == "-h");
    if !asked {
        return 0;
    }
    let length = usize::try_from(text_length).unwrap_or(0);
    let bytes = unsafe { std::slice::from_raw_parts(text_pointer, length) };
    emit(0, &String::from_utf8_lossy(bytes));
    1
}

/// Print one signed integer line (stream 0 stdout, 1 stderr).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_print_i64(_arena: *const Arena, stream: i32, value: i64) {
    emit(stream, &value.to_string());
}

/// Print one signed integer line for an exact intermediate beyond the 64-bit
/// carrier, given as its low and high halves.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_print_wide(
    _arena: *const Arena,
    stream: i32,
    low: i64,
    high: i64,
) {
    emit(stream, &join_wide(low, high).to_string());
}

/// Render an exact intermediate as text.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_text_from_wide(
    arena: *const Arena,
    low: i64,
    high: i64,
) -> *const u8 {
    text_new(arena, join_wide(low, high).to_string().as_bytes())
}

/// The smallest and largest exact integer (ruling 17a).
const EXACT_MIN: i128 = i64::MIN as i128;
const EXACT_MAX: i128 = u64::MAX as i128;

/// High half of the latest wide result (the runtime is single-threaded).
static WIDE_HIGH: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

#[allow(clippy::cast_sign_loss)]
fn join_wide(low: i64, high: i64) -> i128 {
    (i128::from(high) << 64) | i128::from(low as u64)
}

#[allow(clippy::cast_possible_truncation)]
fn return_wide(value: i128) -> i64 {
    WIDE_HIGH.store((value >> 64) as i64, std::sync::atomic::Ordering::Relaxed);
    value as i64
}

/// End the run with the one trap line `error: <message>` and the failure
/// kind's sysexits class (`radix_runtime_contract::trap`).
pub(crate) fn exit_trap(message: &str, kind: TrapKind) -> ! {
    exit_trap_line(&trap_line(message), kind)
}

/// End the run with a structured contract trap and its existing exit class.
pub(crate) fn exit_contract_trap(trap: Trap, kind: TrapKind) -> ! {
    exit_trap_line(&trap.line(), kind)
}

fn exit_trap_line(line: &str, kind: TrapKind) -> ! {
    flush();
    let mut stderr = std::io::stderr().lock();
    let _ = stderr.write_all(line.as_bytes());
    let _ = stderr.write_all(b"\n");
    let _ = stderr.flush();
    std::process::exit(exit_status(kind));
}

fn exact_trap(message: &str) -> ! {
    exit_trap(message, TrapKind::ProgramLogic)
}

/// Exact product of two intermediates; outside the exact range is an overflow.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_wide_mul(
    _arena: *const Arena,
    a_low: i64,
    a_high: i64,
    b_low: i64,
    b_high: i64,
) -> i64 {
    let product = join_wide(a_low, a_high).checked_mul(join_wide(b_low, b_high));
    match product {
        Some(value) if (EXACT_MIN..=EXACT_MAX).contains(&value) => return_wide(value),
        _ => exact_trap(trap_text::NUMERUS_OVERFLOW),
    }
}

/// Floor quotient (`remainder == 0`) or floor remainder of two intermediates.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_wide_div(
    _arena: *const Arena,
    a_low: i64,
    a_high: i64,
    b_low: i64,
    b_high: i64,
    remainder: i32,
) -> i64 {
    let (a, b) = (join_wide(a_low, a_high), join_wide(b_low, b_high));
    if b == 0 {
        exact_trap(trap_text::NUMERUS_DIVISION_FAILED);
    }
    let quotient = a / b;
    let floored = if a % b != 0 && ((a < 0) != (b < 0)) {
        quotient - 1
    } else {
        quotient
    };
    if remainder == 0 {
        return_wide(floored)
    } else {
        return_wide(a - b * floored)
    }
}

/// The high half of the latest wide result.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_wide_hi(_arena: *const Arena) -> i64 {
    WIDE_HIGH.load(std::sync::atomic::Ordering::Relaxed)
}

/// Print one float line; `narrow` selects the `f32` display contract.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_print_f64(
    _arena: *const Arena,
    stream: i32,
    value: f64,
    narrow: i32,
) {
    #[allow(clippy::cast_possible_truncation)]
    let text = if narrow == 0 {
        display_fractus(value)
    } else {
        display_fractus(value as f32)
    };
    emit(stream, &text);
}

/// Print one boolean line using the program's output tokens.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_print_bool(_arena: *const Arena, stream: i32, value: i8) {
    emit(stream, display_bivalens(value != 0, tokens()));
}

/// Text handles point at `[len: i64][bytes...]` (literals are static data in
/// that shape; computed texts are leaked allocations of it).
///
/// # Safety
///
/// `handle` addresses a well-formed text.
unsafe fn text_bytes<'a>(handle: *const u8) -> &'a [u8] {
    let length = unsafe { std::ptr::read_unaligned(handle.cast::<i64>()) };
    unsafe { std::slice::from_raw_parts(handle.add(8), usize::try_from(length).unwrap_or(0)) }
}

/// One text handle: `[len: i64][bytes...]` in the arena, the layout the
/// generated literals are baked in.
pub(crate) fn text_new(arena: *const Arena, bytes: &[u8]) -> *const u8 {
    arena.put_text(bytes)
}

/// Allocate a text value with the ABI's `[length][UTF-8 bytes]` representation.
/// Embedders that synthesize typed Faber error values use this instead of treating a diagnostic
/// string as a raw pointer.
pub fn text_from_utf8(arena: &Arena, bytes: &[u8]) -> *const u8 {
    text_new(arena, bytes)
}

fn text_str(bytes: &[u8]) -> std::borrow::Cow<'_, str> {
    String::from_utf8_lossy(bytes)
}

fn bits_text(pattern: i64, width: i32) -> String {
    let digits = usize::try_from(width / 4).unwrap_or(0);
    let pattern = u64::from_ne_bytes(pattern.to_ne_bytes());
    format!("0x{pattern:0digits$x}")
}

/// Print one raw-bits line: `0x` and lowercase hex digits at the full width.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_print_bits(
    _arena: *const Arena,
    stream: i32,
    pattern: i64,
    width: i32,
) {
    emit(stream, &bits_text(pattern, width));
}

/// Render a raw-bits value as text.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_text_from_bits(
    arena: *const Arena,
    pattern: i64,
    width: i32,
) -> *const u8 {
    text_new(arena, bits_text(pattern, width).as_bytes())
}

/// A runtime list: tagged 64-bit elements (see `abi::TAG_*` in the generator).
pub struct List {
    items: ArenaBuf<(i32, i64)>,
}

/// Two-word, non-owning representation reserved for immutable byte-list references.
/// The handle retains its original list or text layout; copying this value never
/// transfers ownership. It is not yet used by generated code.
#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct ByteListCarrier {
    kind: i64,
    handle: *const u8,
}

#[allow(dead_code)]
impl ByteListCarrier {
    const LIST: i64 = 0;
    const TEXT: i64 = 1;

    /// Decode a valid live backing handle. Unknown kinds and null handles are rejected.
    ///
    /// # Safety
    ///
    /// The handle must point to a live allocation of the layout selected by `kind`
    /// for the returned view's lifetime, without mutation during that lifetime.
    unsafe fn view<'a>(self) -> Option<ByteListView<'a>> {
        if self.handle.is_null() {
            return None;
        }
        match self.kind {
            Self::LIST => Some(ByteListView::List(unsafe { &*self.handle.cast::<List>() })),
            Self::TEXT => Some(ByteListView::Text(unsafe { text_bytes(self.handle) })),
            _ => None,
        }
    }
}

/// Read-only view of either existing list cells or text bytes. This internal
/// building block does not own either backing allocation.
#[allow(dead_code)]
enum ByteListView<'a> {
    List(&'a List),
    Text(&'a [u8]),
}

#[allow(dead_code)]
impl ByteListView<'_> {
    fn len(&self) -> usize {
        match self {
            Self::List(list) => list.items.len(),
            Self::Text(bytes) => bytes.len(),
        }
    }

    fn get(&self, index: i64) -> Option<i64> {
        let index = usize::try_from(index).ok()?;
        match self {
            Self::List(list) => list.items.get(index).map(|(_, bits)| bits),
            Self::Text(bytes) => bytes.get(index).copied().map(i64::from),
        }
    }

    /// Iterate byte payloads without copying either backing.
    fn bytes(&self) -> impl Iterator<Item = i64> + '_ {
        (0..self.len()).map(|index| match self {
            Self::List(list) => list.items[index].1,
            Self::Text(bytes) => i64::from(bytes[index]),
        })
    }

    fn contains(&self, byte: i64) -> bool {
        self.bytes().any(|item| item == byte)
    }

    fn compare(&self, other: &Self) -> std::cmp::Ordering {
        self.bytes()
            .map(|byte| u64::from_ne_bytes(byte.to_ne_bytes()))
            .cmp(
                other
                    .bytes()
                    .map(|byte| u64::from_ne_bytes(byte.to_ne_bytes())),
            )
    }

    /// Materialize a reversed or sorted byte list, leaving the backing unchanged.
    fn ordered_copy(&self, arena: *const Arena, sorted: bool) -> *mut List {
        let mut items: Vec<_> = self.bytes().map(|byte| (TAG_BITS, byte)).collect();
        if sorted {
            items.sort_by(|a, b| element_order(TAG_BITS, a.1, b.1));
        } else {
            items.reverse();
        }
        list_new_from(arena, &items)
    }

    fn slice(&self, arena: *const Arena, start: i64, end: i64) -> *mut List {
        let (start, end) = clamp_range(start, end, self.len());
        match self {
            Self::List(list) => list_new_from(arena, &list.items[start..end]),
            Self::Text(bytes) => {
                let mut items = ArenaBuf::with_capacity(arena, end - start);
                for &byte in &bytes[start..end] {
                    items.push(arena, (TAG_BITS, i64::from(byte)));
                }
                arena.put(List { items })
            }
        }
    }
}

/// Length of a non-owning byte-list carrier.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_len(
    _arena: *const Arena,
    kind: i64,
    handle: *const u8,
) -> i64 {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    i64::try_from(view.len()).unwrap_or(i64::MAX)
}

/// Read a byte, using the same index traps as a list read.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_get(
    _arena: *const Arena,
    kind: i64,
    handle: *const u8,
    index: i64,
) -> i64 {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    view.get(index)
        .unwrap_or_else(|| index_out_of_bounds(index))
}

/// Read a byte as an optional, returning none for an invalid index.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_get_opt(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
    index: i64,
) -> *const Present {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    match view.get(index) {
        Some(bits) => arena.put(Present {
            tag: TAG_BITS,
            bits,
        }),
        None => std::ptr::null(),
    }
}

/// Materialize the clamped half-open range of a byte-list carrier.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_slice(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
    start: i64,
    end: i64,
) -> *mut List {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    view.slice(arena, start, end)
}

/// Test membership in a non-owning byte-list carrier.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_contains(
    _arena: *const Arena,
    kind: i64,
    handle: *const u8,
    byte: i64,
) -> i8 {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    i8::from(view.contains(byte))
}

/// Compare two byte-list carriers lexicographically.
///
/// # Safety
/// Both kind and handle pairs must identify live immutable byte-list backings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_compare(
    _arena: *const Arena,
    left_kind: i64,
    left: *const u8,
    right_kind: i64,
    right: *const u8,
) -> i64 {
    let Some(left) = (unsafe {
        ByteListCarrier {
            kind: left_kind,
            handle: left,
        }
        .view()
    }) else {
        exact_trap("invalid byte-list carrier");
    };
    let Some(right) = (unsafe {
        ByteListCarrier {
            kind: right_kind,
            handle: right,
        }
        .view()
    }) else {
        exact_trap("invalid byte-list carrier");
    };
    left.compare(&right) as i64
}

/// Materialize a reversed byte-list carrier.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_reversed(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
) -> *mut List {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    view.ordered_copy(arena, false)
}

/// Materialize a sorted byte-list carrier.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_sorted(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
) -> *mut List {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    view.ordered_copy(arena, true)
}

/// Materialize a byte-list carrier with one byte appended.
///
/// # Safety
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_appended(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
    byte: i64,
) -> *mut List {
    let Some(view) = (unsafe { ByteListCarrier { kind, handle }.view() }) else {
        exact_trap("invalid byte-list carrier");
    };
    let mut items: Vec<_> = view.bytes().map(|value| (TAG_BITS, value)).collect();
    items.push((TAG_BITS, byte));
    list_new_from(arena, &items)
}

const TAG_INT: i32 = 0;
const TAG_U64: i32 = 24;
const TAG_FLOAT: i32 = 1;
/// A float cell of declared `f32` width: same payload law as [`TAG_FLOAT`],
/// rendered at single precision.
const TAG_FLOAT32: i32 = 18;

/// A float cell tag: `f64` or the `f32` carrier.
const fn is_float_tag(tag: i32) -> bool {
    tag == TAG_FLOAT || tag == TAG_FLOAT32
}
const TAG_BOOL: i32 = 2;
const TAG_TEXT: i32 = 3;
const TAG_BITS: i32 = 4;
const TAG_LIST: i32 = 8;
const TAG_TUPLE: i32 = 23;
const TAG_STRUCT: i32 = 9;
const TAG_OPT: i32 = 10;
const TAG_MAP: i32 = 11;
const TAG_LEDGER: i32 = 21;
const TAG_CHAR: i32 = 12;
const TAG_MATCH: i32 = 13;
const TAG_REGEX: i32 = 14;
const TAG_DEC: i32 = 15;
const TAG_INF: i32 = 16;
const TAG_INS: i32 = 17;
const TAG_TENSOR: i32 = 19;
/// A flattened dense tensor carried by `valor`; unlike `TAG_TENSOR`, the payload is a List.
const TAG_TENSOR_VALUE: i32 = 22;
const TAG_UNIT: i32 = 20;
const TAG_WORDS: i32 = 25;
const TAG_COMPLEX: i32 = 29;

/// A runtime map, set, or ledger: tagged key/value entries in insertion order.
/// Ledgers additionally preserve that order in equality and dynamic display.
pub struct Map {
    set: bool,
    ledger: bool,
    entries: ArenaBuf<(i32, i64, i32, i64)>,
    // Open-addressed entry positions; zero means empty, otherwise position + 1.
    // Only keys with a content-consistent hash are indexed. Other key families
    // retain the equality-preserving linear scan in `map_find`.
    slots: ArenaBuf<usize>,
    index_mask: usize,
    indexed_len: usize,
}

/// A present optional payload.
pub struct Present {
    tag: i32,
    bits: i64,
}

/// Read a nullable runtime cell without exposing its allocation layout.
///
/// # Safety
/// `handle` must be null or a live present optional allocation.
pub unsafe fn optional_cell(handle: *const Present) -> Option<(i32, i64)> {
    // SAFETY: the caller supplies a live optional handle or null.
    unsafe { handle.as_ref() }.map(|present| (present.tag, present.bits))
}

/// The text a runtime text handle holds, lossily decoded.
///
/// # Safety
/// `handle` is a live text handle.
pub unsafe fn text_string(handle: *const u8) -> String {
    text_str(unsafe { text_bytes(handle) }).into_owned()
}

/// The tagged cells of a runtime list or tuple, in order.
///
/// # Safety
/// `handle` is a live list handle (a `TAG_LIST` or `TAG_TUPLE` payload).
pub unsafe fn list_cells(handle: *const List) -> Vec<(i32, i64)> {
    unsafe { list_ref(handle) }.items.as_slice().to_vec()
}

/// The named, tagged fields of a runtime record, in declaration order.
///
/// # Safety
/// `handle` is a live record handle (a `TAG_STRUCT` payload).
pub unsafe fn record_cells(handle: *const Record) -> Vec<(String, i32, i64)> {
    unsafe { &*handle }
        .fields
        .as_slice()
        .iter()
        .map(|&(name, tag, bits)| (unsafe { text_string(name) }, tag, bits))
        .collect()
}

/// The `(key tag, key bits, value tag, value bits)` entries of a runtime map, in insertion order.
///
/// # Safety
/// `handle` is a live map handle (a `TAG_MAP` or `TAG_LEDGER` payload).
pub unsafe fn map_cells(handle: *const Map) -> Vec<(i32, i64, i32, i64)> {
    unsafe { &*handle }.entries.as_slice().to_vec()
}

/// A runtime `genus` instance: its display name and named, tagged fields in
/// declaration order.
pub struct Record {
    name: *const u8,
    variant: bool,
    fields: ArenaBuf<(*const u8, i32, i64)>,
    /// Canonical field indexes in first-write order, used for literal display order.
    display_order: ArenaBuf<usize>,
}

/// # Safety
///
/// `handle` is a list returned by `__faber_clif_v1_list_new` family calls.
pub(crate) unsafe fn list_ref<'a>(handle: *const List) -> &'a List {
    unsafe { &*handle }
}

/// # Safety
///
/// As [`list_ref`], and no other reference to the list is live.
#[allow(clippy::mut_from_ref)]
unsafe fn list_mut<'a>(handle: *mut List) -> &'a mut List {
    unsafe { &mut *handle }
}

pub(crate) fn list_new_from(arena: *const Arena, items: &[(i32, i64)]) -> *mut List {
    arena.put(List {
        items: ArenaBuf::from_slice(arena, items),
    })
}

/// Display one element; text elements are quoted as the runner quotes them.
fn element_text(tag: i32, bits: i64) -> String {
    element_text_in(tag, bits, false)
}

/// Display one element. In the typed display text is quoted; in the dynamic
/// (`valor`/`json`) display it is bare and maps sort their keys, all the way down,
/// as the runner's dynamic display does.
#[allow(clippy::cast_possible_truncation)] // the f32 display narrows on purpose
fn element_text_in(tag: i32, bits: i64, dynamic: bool) -> String {
    let float = f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes()));
    match tag {
        TAG_TEXT | TAG_CHAR if dynamic => {
            text_str(unsafe { text_bytes(bits as *const u8) }).into_owned()
        }
        TAG_FLOAT => display_fractus(float),
        TAG_FLOAT32 => display_fractus(float as f32),
        TAG_U64 => u64::from_ne_bytes(bits.to_ne_bytes()).to_string(),
        TAG_BOOL => display_bivalens(bits != 0, tokens()).to_owned(),
        TAG_TEXT => format!("{:?}", text_str(unsafe { text_bytes(bits as *const u8) })),
        TAG_CHAR => format!(
            "{:?}",
            text_str(unsafe { text_bytes(bits as *const u8) })
                .chars()
                .next()
                .unwrap_or_default()
        ),
        TAG_DEC => unsafe { dec::text(bits as *const u8) },
        TAG_INF => unsafe { inf::text(bits as *const u8) },
        TAG_INS => unsafe { ins::text(bits as *const u8) },
        TAG_WORDS => unsafe { words::words_text(bits as *const u8) },
        TAG_COMPLEX => unsafe { complex::complex_text(bits as *const u8) },
        TAG_MATCH => regex_rt::match_element_text(bits),
        TAG_REGEX => regex_rt::regex_element_text(bits),
        TAG_LIST | TAG_TENSOR_VALUE => {
            list_text_in(unsafe { list_ref(bits as *const List) }, dynamic)
        }
        TAG_TUPLE => format!(
            "{} {}",
            tokens().tuple,
            list_text_in(unsafe { list_ref(bits as *const List) }, false)
        ),
        TAG_STRUCT => record_text_in(unsafe { &*(bits as *const Record) }, dynamic),
        TAG_TENSOR if dynamic => list_text_in(unsafe { list_ref(bits as *const List) }, true),
        TAG_OPT => match unsafe { (bits as *const Present).as_ref() } {
            Some(present) => element_text_in(present.tag, present.bits, dynamic),
            None => tokens().none.clone(),
        },
        TAG_MAP | TAG_LEDGER => map_text_in(unsafe { &*(bits as *const Map) }, dynamic),
        tag if (TAG_BITS..TAG_BITS + 4).contains(&tag) => bits_text(bits, 8 << (tag - TAG_BITS)),
        _ => bits.to_string(),
    }
}

#[cfg(test)]
fn list_text(list: &List) -> String {
    list_text_in(list, false)
}

fn list_text_in(list: &List, dynamic: bool) -> String {
    let parts: Vec<String> = list
        .items
        .iter()
        .map(|&(tag, bits)| element_text_in(tag, bits, dynamic))
        .collect();
    format!("[{}]", parts.join(", "))
}

fn record_text_in(record: &Record, dynamic: bool) -> String {
    let name = text_str(unsafe { text_bytes(record.name) }).into_owned();
    if record.fields.is_empty() {
        return if dynamic || name.is_empty() {
            "{}".to_owned()
        } else if record.variant {
            name
        } else {
            format!("{name} {{}}")
        };
    }
    let parts: Vec<String> = record
        .display_order
        .as_slice()
        .iter()
        .filter_map(|&index| record.fields.get(index))
        .map(|(field, tag, bits)| {
            let field = text_str(unsafe { text_bytes(field) });
            if dynamic {
                format!("{field:?}: {}", element_text_in(tag, bits, true))
            } else {
                format!("{field} = {}", element_text(tag, bits))
            }
        })
        .collect();
    if dynamic {
        format!("{{{}}}", parts.join(", "))
    } else if name.is_empty() {
        format!("{{ {} }}", parts.join(", "))
    } else {
        format!("{name} {{ {} }}", parts.join(", "))
    }
}

fn record_text(record: &Record) -> String {
    record_text_in(record, false)
}

fn duplicate(arena: *const Arena, tag: i32, bits: i64) -> i64 {
    match tag {
        TAG_MAP | TAG_LEDGER => {
            let source = unsafe { &*(bits as *const Map) };
            let entries: Vec<(i32, i64, i32, i64)> = source
                .entries
                .as_slice()
                .iter()
                .map(|&(kt, kb, vt, vb)| {
                    (kt, duplicate(arena, kt, kb), vt, duplicate(arena, vt, vb))
                })
                .collect();
            arena.put(Map {
                set: source.set,
                ledger: source.ledger,
                entries: ArenaBuf::from_slice(arena, &entries),
                slots: ArenaBuf::new(),
                index_mask: 0,
                indexed_len: 0,
            }) as i64
        }
        TAG_OPT => match unsafe { (bits as *const Present).as_ref() } {
            Some(present) => arena.put(Present {
                tag: present.tag,
                bits: duplicate(arena, present.tag, present.bits),
            }) as i64,
            None => 0,
        },
        TAG_LIST | TAG_TUPLE => {
            let source = unsafe { list_ref(bits as *const List) };
            let items: Vec<(i32, i64)> = source
                .items
                .as_slice()
                .iter()
                .map(|&(tag, bits)| (tag, duplicate(arena, tag, bits)))
                .collect();
            list_new_from(arena, &items) as i64
        }
        TAG_STRUCT => {
            let source = unsafe { &*(bits as *const Record) };
            let fields: Vec<(*const u8, i32, i64)> = source
                .fields
                .as_slice()
                .iter()
                .map(|&(name, tag, bits)| (name, tag, duplicate(arena, tag, bits)))
                .collect();
            arena.put(Record {
                name: source.name,
                variant: source.variant,
                fields: ArenaBuf::from_slice(arena, &fields),
                display_order: ArenaBuf::from_slice(arena, source.display_order.as_slice()),
            }) as i64
        }
        _ => bits,
    }
}

/// Deep copy of a list or record value; other values copy as themselves.
///
/// # Safety
///
/// `bits` is a live handle of the kind `tag` names.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_duplicate(
    arena: *const Arena,
    tag: i32,
    bits: i64,
) -> i64 {
    duplicate(arena, tag, bits)
}

/// A map's rows as `{"key": value, ...}`: text keys quoted, each value shown as a
/// list element is. In the dynamic display the rows sort by key (text keys by their
/// bytes), as the runner orders a `valor`/`json` object.
fn map_text_in(map: &Map, dynamic: bool) -> String {
    if map.set {
        let parts: Vec<String> = map
            .entries
            .iter()
            .map(|&(tag, bits, _, _)| element_text_in(tag, bits, dynamic))
            .collect();
        return format!("[{}]", parts.join(", "));
    }
    // Each row keeps its bare key for ordering beside its rendered form.
    let mut rows: Vec<(String, String)> = map
        .entries
        .iter()
        .map(|&(kt, kb, vt, vb)| {
            let (key, shown) = if kt == TAG_TEXT {
                let key = text_str(unsafe { text_bytes(kb as *const u8) }).into_owned();
                let shown = format!("\"{key}\"");
                (key, shown)
            } else {
                let key = element_text_in(kt, kb, dynamic);
                (key.clone(), key)
            };
            (
                key,
                format!("{shown}: {}", element_text_in(vt, vb, dynamic)),
            )
        })
        .collect();
    if dynamic && !map.ledger {
        rows.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    }
    let parts: Vec<String> = rows.into_iter().map(|(_, row)| row).collect();
    format!("{{{}}}", parts.join(", "))
}

/// Finalizer for map key families that need avalanche mixing: multiply-and-xor, no keyed
/// state. Numeric cells use a cheaper multiplicative mix; this finalizer scatters the other
/// indexed keys across slots.
fn map_hash_mix(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// Mix a text key's bytes eight at a time, so a long key costs a few multiplies per word.
fn map_bytes_hash(bytes: &[u8]) -> u64 {
    let mut hash = 0x517c_c1b7_2722_0a95u64 ^ (bytes.len() as u64);
    let (words, tail) = bytes.as_chunks::<8>();
    for word in words {
        hash = map_hash_mix(hash ^ u64::from_ne_bytes(*word));
    }
    let mut cell = [0u8; 8];
    cell[..tail.len()].copy_from_slice(tail);
    map_hash_mix(hash ^ u64::from_ne_bytes(cell))
}

fn map_key_hash(tag: i32, bits: i64) -> Option<u64> {
    let key = match tag {
        // One multiply and rotate folds high numeric bits into the low table
        // index bits without the full avalanche used for text and float keys.
        TAG_INT | TAG_U64 | TAG_BOOL | TAG_BITS => {
            let key = u64::from_ne_bytes(bits.to_ne_bytes());
            return Some(key.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_right(32));
        }
        tag if is_float_tag(tag) => {
            let value = f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes()));
            if value == 0.0 { 0 } else { value.to_bits() }
        }
        TAG_TEXT | TAG_CHAR => map_bytes_hash(unsafe { text_bytes(bits as *const u8) }),
        // Pointer-backed/deep values retain the equality-preserving scan;
        // never use their addresses as a key hash.
        _ => return None,
    };
    let tag_salt = (tag as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    Some(map_hash_mix(tag_salt ^ key))
}

/// Slots for `count` indexed keys: 80% full, the same threshold `map_index_insert` grows at,
/// because the power-of-two rounding wastes a whole doubling on a tighter fill and the slot
/// table is what a probe touches.
fn map_index_capacity(count: usize) -> Option<usize> {
    let required = count.checked_mul(5)?.checked_div(4)?.checked_add(1)?;
    required
        .checked_next_power_of_two()
        .map(|capacity| capacity.max(8))
}

#[allow(clippy::cast_possible_truncation)] // the masked slot index fits usize on supported hosts
fn map_index_build(arena: *const Arena, map: &mut Map) {
    map.indexed_len = map
        .entries
        .iter()
        .filter(|&&(tag, bits, _, _)| map_key_hash(tag, bits).is_some())
        .count();
    let Some(capacity) = map_index_capacity(map.indexed_len) else {
        map.slots.clear();
        map.indexed_len = 0;
        return;
    };
    let mut slots = ArenaBuf::filled(arena, capacity, 0);
    for (position, &(tag, bits, _, _)) in map.entries.iter().enumerate() {
        if let Some(hash) = map_key_hash(tag, bits) {
            let mut slot = hash as usize & (capacity - 1);
            while slots[slot] != 0 {
                slot = (slot + 1) & (capacity - 1);
            }
            slots[slot] = position + 1;
        }
    }
    map.slots = slots;
    map.index_mask = capacity - 1;
}

#[allow(clippy::cast_possible_truncation)] // as map_index_build
fn map_index_insert(arena: *const Arena, map: &mut Map, hash: Option<u64>, position: usize) {
    let Some(hash) = hash else {
        return;
    };
    let Some(indexed_len) = map.indexed_len.checked_add(1) else {
        map.slots.clear();
        map.indexed_len = 0;
        return;
    };
    map.indexed_len = indexed_len;
    if map.slots.is_empty() {
        if map.indexed_len >= 8 {
            map_index_build(arena, map);
        }
        return;
    }
    let needs_growth = map
        .indexed_len
        .checked_mul(5)
        .zip(map.slots.len().checked_mul(4))
        .is_none_or(|(count, limit)| count >= limit);
    if needs_growth {
        map_index_build(arena, map);
        return;
    }
    let mut slot = hash as usize & map.index_mask;
    while map.slots[slot] != 0 {
        slot = (slot + 1) & map.index_mask;
    }
    map.slots[slot] = position + 1;
}

fn map_find(map: &Map, tag: i32, bits: i64) -> Option<usize> {
    map_find_hashed(map, map_key_hash(tag, bits), tag, bits)
}

#[allow(clippy::cast_possible_truncation)] // as map_index_build
fn map_find_hashed(map: &Map, hash: Option<u64>, tag: i32, bits: i64) -> Option<usize> {
    if let Some(hash) = hash.filter(|_| !map.slots.is_empty()) {
        let mut slot = hash as usize & map.index_mask;
        loop {
            let encoded = map.slots[slot];
            if encoded == 0 {
                return None;
            }
            let position = encoded - 1;
            let (key_tag, key_bits, _, _) = map.entries[position];
            if key_tag == tag && element_equal(tag, key_bits, bits) {
                return Some(position);
            }
            slot = (slot + 1) & map.index_mask;
        }
    }
    map.entries
        .iter()
        .position(|&(key_tag, key_bits, _, _)| key_tag == tag && element_equal(tag, key_bits, bits))
}

fn map_equal(left: &Map, right: &Map, ordered: bool) -> bool {
    if ordered && std::ptr::eq(left, right) {
        return true;
    }
    if left.set != right.set || left.entries.len() != right.entries.len() {
        return false;
    }
    if ordered {
        return left.entries.iter().zip(&right.entries).all(|(a, b)| {
            a.0 == b.0 && element_equal(a.0, a.1, b.1) && a.2 == b.2 && element_equal(a.2, a.3, b.3)
        });
    }
    left.entries
        .iter()
        .all(|&(key_tag, key, value_tag, value)| {
            map_find(right, key_tag, key).is_some_and(|at| {
                let entry = right.entries[at];
                entry.2 == value_tag && element_equal(value_tag, entry.3, value)
            })
        })
}

/// Structural, order-insensitive equality of two maps or sets.
///
/// # Safety
///
/// Both handles are live runtime maps or sets.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_eq(
    _arena: *const Arena,
    left: *const Map,
    right: *const Map,
) -> i8 {
    i8::from(map_equal(unsafe { &*left }, unsafe { &*right }, false))
}

/// Structural, insertion-order-sensitive equality of two ledgers.
///
/// # Safety
///
/// Both handles are live runtime ledgers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_ledger_eq(
    _arena: *const Arena,
    left: *const Map,
    right: *const Map,
) -> i8 {
    i8::from(map_equal(unsafe { &*left }, unsafe { &*right }, true))
}

/// New empty map (flag 0), set (flag 1), or ledger (flag 2).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_map_new(arena: *const Arena, set: i32) -> *mut Map {
    arena.put(Map {
        set: set != 0 && set != 2,
        ledger: set == 2,
        entries: ArenaBuf::new(),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    })
}

/// Insert or replace an entry.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_set(
    arena: *const Arena,
    map: *mut Map,
    key_tag: i32,
    key: i64,
    value_tag: i32,
    value: i64,
) {
    let map = unsafe { &mut *map };
    // One hash serves both the probe and the index insert.
    let hash = map_key_hash(key_tag, key);
    if let Some(at) = map_find_hashed(map, hash, key_tag, key) {
        map.entries[at] = (key_tag, key, value_tag, value);
    } else {
        let position = map.entries.len();
        map.entries.push(arena, (key_tag, key, value_tag, value));
        map_index_insert(arena, map, hash, position);
    }
}

/// Value bits for a key; a missing key ends the run.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_get(
    _arena: *const Arena,
    map: *const Map,
    key_tag: i32,
    key: i64,
) -> i64 {
    let map = unsafe { &*map };
    match map_find(map, key_tag, key) {
        Some(at) => map.entries[at].3,
        None => exit_contract_trap(Trap::MapMissingKey, TrapKind::ProgramLogic),
    }
}

/// Value as an optional.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_get_opt(
    arena: *const Arena,
    map: *const Map,
    key_tag: i32,
    key: i64,
) -> *const Present {
    let map = unsafe { &*map };
    match map_find(map, key_tag, key) {
        Some(at) => {
            let (_, _, tag, bits) = map.entries[at];
            arena.put(Present { tag, bits })
        }
        None => std::ptr::null(),
    }
}

/// Value of an open-data map (`map<textus, valor>`) as open data.
///
/// An entry stored as an optional cell (`TAG_OPT`, as native code puts a `valor`) already is the
/// box, so it is returned as it is: wrapping it again would hide its payload tag from a type test.
/// An entry with a raw tag (a host reply or a parsed document keeps its values raw) is boxed. A
/// missing key is none.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_get_open(
    arena: *const Arena,
    map: *const Map,
    key_tag: i32,
    key: i64,
) -> *const Present {
    let map = unsafe { &*map };
    match map_find(map, key_tag, key) {
        Some(at) => {
            let (_, _, tag, bits) = map.entries[at];
            if tag == TAG_OPT {
                bits as *const Present
            } else {
                arena.put(Present { tag, bits })
            }
        }
        None => std::ptr::null(),
    }
}

/// Key membership.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_has(
    _arena: *const Arena,
    map: *const Map,
    key_tag: i32,
    key: i64,
) -> i8 {
    i8::from(map_find(unsafe { &*map }, key_tag, key).is_some())
}

/// Remove a key; true when it was present.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_remove(
    arena: *const Arena,
    map: *mut Map,
    key_tag: i32,
    key: i64,
) -> i8 {
    let map = unsafe { &mut *map };
    match map_find(map, key_tag, key) {
        Some(at) => {
            map.entries.remove(at);
            if !map.slots.is_empty() {
                map_index_build(arena, map);
            }
            1
        }
        None => 0,
    }
}

/// Entry count.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_len(_arena: *const Arena, map: *const Map) -> i64 {
    i64::try_from(unsafe { &*map }.entries.len()).unwrap_or(i64::MAX)
}

/// Keys as a new list.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_keys(
    arena: *const Arena,
    map: *const Map,
) -> *mut List {
    let items: Vec<(i32, i64)> = unsafe { &*map }
        .entries
        .iter()
        .map(|&(tag, bits, _, _)| (tag, bits))
        .collect();
    list_new_from(arena, &items)
}

/// Values as a new list.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_values(
    arena: *const Arena,
    map: *const Map,
) -> *mut List {
    let items: Vec<(i32, i64)> = unsafe { &*map }
        .entries
        .iter()
        .map(|&(_, _, tag, bits)| (tag, bits))
        .collect();
    list_new_from(arena, &items)
}

/// Print one map or set line.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_print_map(
    _arena: *const Arena,
    stream: i32,
    map: *const Map,
    dynamic: i32,
) {
    emit(stream, &map_text_in(unsafe { &*map }, dynamic != 0));
}

/// Render a map or set as text.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_from_map(
    arena: *const Arena,
    map: *const Map,
    dynamic: i32,
) -> *const u8 {
    text_new(
        arena,
        map_text_in(unsafe { &*map }, dynamic != 0).as_bytes(),
    )
}

/// Box a present optional payload.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_opt_some(
    arena: *const Arena,
    tag: i32,
    bits: i64,
) -> *const Present {
    arena.put(Present { tag, bits })
}

/// Payload bits of a present optional; none ends the run.
///
/// # Safety
///
/// `handle` is null or a present optional.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_opt_bits(
    _arena: *const Arena,
    handle: *const Present,
) -> i64 {
    let Some(present) = (unsafe { handle.as_ref() }) else {
        exact_trap(trap_text::UNWRAP_OF_NIHIL);
    };
    present.bits
}

/// Payload bits, or `fallback` when none.
///
/// # Safety
///
/// `handle` is null or a present optional.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_opt_bits_or(
    _arena: *const Arena,
    handle: *const Present,
    fallback: i64,
) -> i64 {
    unsafe { handle.as_ref() }.map_or(fallback, |present| present.bits)
}

/// Optional equality.
///
/// # Safety
///
/// Both are null or present optionals.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_opt_eq(
    _arena: *const Arena,
    left: *const Present,
    right: *const Present,
) -> i8 {
    match unsafe { (left.as_ref(), right.as_ref()) } {
        (None, None) => 1,
        (Some(a), Some(b)) => i8::from(a.tag == b.tag && element_equal(a.tag, a.bits, b.bits)),
        _ => 0,
    }
}

fn opt_top_text(handle: *const Present, dynamic: bool) -> String {
    match unsafe { handle.as_ref() } {
        None => tokens().none.clone(),
        Some(present) if present.tag == TAG_TEXT || present.tag == TAG_CHAR => {
            text_str(unsafe { text_bytes(present.bits as *const u8) }).into_owned()
        }
        Some(present) => element_text_in(present.tag, present.bits, dynamic),
    }
}

/// Print one optional line.
///
/// # Safety
///
/// `handle` is null or a present optional.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_print_opt(
    _arena: *const Arena,
    stream: i32,
    handle: *const Present,
    dynamic: i32,
) {
    emit(stream, &opt_top_text(handle, dynamic != 0));
}

/// Render an optional as text.
///
/// # Safety
///
/// `handle` is null or a present optional.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_from_opt(
    arena: *const Arena,
    handle: *const Present,
    dynamic: i32,
) -> *const u8 {
    text_new(arena, opt_top_text(handle, dynamic != 0).as_bytes())
}

/// Render a conversion fault with its registry code and site type names.
/// Returns null for an unknown variant name or missing registry code.
///
/// # Safety
///
/// `variant`, `from` and `to` are live text handles, and `arena` is a live arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_conversion_fault_text(
    arena: *const Arena,
    variant: *const u8,
    from: *const u8,
    to: *const u8,
) -> *const u8 {
    let variant = unsafe { text_string(variant) };
    let from = unsafe { text_string(from) };
    let to = unsafe { text_string(to) };
    let Some(trap) = radix_runtime_contract::trap::ConversionTrap::from_fault_identity(
        "ConversioFault",
        &variant,
        &from,
        &to,
    ) else {
        return std::ptr::null();
    };
    trap.fault_display()
        .map_or(std::ptr::null(), |text| text_new(arena, text.as_bytes()))
}

/// New empty record.
///
/// # Safety
///
/// `name` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_record_new(
    arena: *const Arena,
    name: *const u8,
    variant: i32,
) -> *mut Record {
    arena.put(Record {
        name,
        variant: variant != 0,
        fields: ArenaBuf::new(),
        display_order: ArenaBuf::new(),
    })
}

fn record_equal(left: &Record, right: &Record) -> bool {
    (unsafe { text_bytes(left.name) == text_bytes(right.name) })
        && left.fields.len() == right.fields.len()
        && left
            .fields
            .iter()
            .zip(&right.fields)
            .all(|(a, b)| a.1 == b.1 && element_equal(a.1, a.2, b.2))
}

/// Structural equality of two records or variants.
///
/// # Safety
///
/// Both are live runtime records.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_record_eq(
    _arena: *const Arena,
    left: *const Record,
    right: *const Record,
) -> i8 {
    i8::from(record_equal(unsafe { &*left }, unsafe { &*right }))
}

/// Set (or extend to) field `index`.
///
/// # Safety
///
/// `record` is a live runtime record and `field` a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_record_set(
    arena: *const Arena,
    record: *mut Record,
    index: i64,
    field: *const u8,
    tag: i32,
    bits: i64,
) {
    let record = unsafe { &mut *record };
    let index = usize::try_from(index).unwrap_or(0);
    if record.fields.len() <= index {
        record.fields.resize(arena, index + 1, (field, 0, 0));
    }
    if !record.display_order.as_slice().contains(&index) {
        record.display_order.push(arena, index);
    }
    record.fields.set(index, (field, tag, bits));
}

/// Field bits at `index`.
///
/// # Safety
///
/// `record` is a live runtime record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_record_get(
    _arena: *const Arena,
    record: *const Record,
    index: i64,
) -> i64 {
    let record = unsafe { &*record };
    usize::try_from(index)
        .ok()
        .and_then(|at| record.fields.get(at))
        .map_or(0, |(_, _, bits)| bits)
}

/// Print one record line.
///
/// # Safety
///
/// `record` is a live runtime record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_print_record(
    _arena: *const Arena,
    stream: i32,
    record: *const Record,
) {
    emit(stream, &record_text(unsafe { &*record }));
}

/// Render a record as text.
///
/// # Safety
///
/// `record` is a live runtime record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_from_record(
    arena: *const Arena,
    record: *const Record,
) -> *const u8 {
    text_new(arena, record_text(unsafe { &*record }).as_bytes())
}

/// New empty list.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_list_new(arena: *const Arena) -> *mut List {
    list_new_from(arena, &[])
}

/// Largest capacity a [`__faber_clif_v1_list_with_capacity`] hint reserves.
/// A list can exceed it: the hint clamps, pushes still grow on demand.
const LIST_CAPACITY_HINT_MAX: usize = 1 << 20;

/// New empty list with room hinted for `capacity` elements.
///
/// The hint is advisory: a negative count reserves nothing and a count above
/// [`LIST_CAPACITY_HINT_MAX`] clamps to it, so a bad hint never fails a run
/// that [`__faber_clif_v1_list_new`] would survive.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_list_with_capacity(
    arena: *const Arena,
    capacity: i64,
) -> *mut List {
    let capacity = usize::try_from(capacity)
        .unwrap_or(0)
        .min(LIST_CAPACITY_HINT_MAX);
    let items = ArenaBuf::with_capacity(arena, capacity);
    arena.put(List { items })
}

/// Append one element.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_push(
    arena: *const Arena,
    list: *mut List,
    tag: i32,
    bits: i64,
) {
    unsafe { list_mut(list) }.items.push(arena, (tag, bits));
}

/// Append every element of `source` to `list`.
///
/// # Safety
///
/// Both are live runtime lists.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_extend(
    arena: *const Arena,
    list: *mut List,
    source: *const List,
) {
    let copied = unsafe { list_ref(source) }.items.as_slice().to_vec();
    unsafe { list_mut(list) }
        .items
        .extend_from_slice(arena, &copied);
}

/// Number of elements.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_len(_arena: *const Arena, list: *const List) -> i64 {
    i64::try_from(unsafe { list_ref(list) }.items.len()).unwrap_or(i64::MAX)
}

/// End the run on a failed index read: a negative index is the negative index
/// failure, any other is the collection's own out-of-bounds failure.
fn index_trap(index: i64, out_of_bounds: Trap) -> ! {
    exit_contract_trap(
        if index < 0 {
            Trap::NegativeIndex
        } else {
            out_of_bounds
        },
        TrapKind::ProgramLogic,
    )
}

fn index_out_of_bounds(index: i64) -> ! {
    index_trap(index, Trap::ListIndexOutOfBounds)
}

/// End the run on a window with a negative bound.
fn window_trap_if_negative(start: i64, end: i64) {
    if start < 0 || end < 0 {
        exit_contract_trap(Trap::NegativeIndex, TrapKind::ProgramLogic);
    }
}

/// Element bits at `index`; an index out of range ends the run.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_get(
    _arena: *const Arena,
    list: *const List,
    index: i64,
) -> i64 {
    let list = unsafe { list_ref(list) };
    match usize::try_from(index)
        .ok()
        .and_then(|at| list.items.get(at))
    {
        Some((_, bits)) => bits,
        None => index_out_of_bounds(index),
    }
}

/// Address the payload of one `f64` cell, preserving the ordinary index traps.
/// The caller must reacquire the address after any operation that can grow the list.
///
/// # Safety
///
/// `list` is a live runtime list. The returned pointer is used before any such growth.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_f64_cell(
    _arena: *const Arena,
    list: *mut List,
    index: i64,
) -> *mut i64 {
    let list = unsafe { list_mut(list) };
    let Ok(at) = usize::try_from(index) else {
        index_out_of_bounds(index);
    };
    let Some((tag, bits)) = list.items.get_mut(at) else {
        index_out_of_bounds(index);
    };
    if *tag != TAG_FLOAT {
        exact_trap(trap_text::LIST_ELEMENT_NOT_F64);
    }
    bits
}

/// Address the payload of one signed `i64` cell, preserving the ordinary index traps.
/// The caller must reacquire the address after any operation that can grow the list.
///
/// # Safety
///
/// `list` is a live runtime list. The returned pointer is used before any such growth.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_i64_cell(
    _arena: *const Arena,
    list: *mut List,
    index: i64,
) -> *mut i64 {
    let list = unsafe { list_mut(list) };
    let Ok(at) = usize::try_from(index) else {
        index_out_of_bounds(index);
    };
    let Some((tag, bits)) = list.items.get_mut(at) else {
        index_out_of_bounds(index);
    };
    if *tag != TAG_INT && *tag != TAG_U64 {
        exact_trap(trap_text::LIST_ELEMENT_NOT_I64);
    }
    bits
}

/// Address the payload of one bool cell, preserving the ordinary index traps.
/// The caller must reacquire the address after any operation that can grow the list.
///
/// # Safety
///
/// `list` is a live runtime list. The returned pointer is used before any such growth.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_bool_cell(
    _arena: *const Arena,
    list: *mut List,
    index: i64,
) -> *mut i64 {
    let list = unsafe { list_mut(list) };
    let Ok(at) = usize::try_from(index) else {
        index_out_of_bounds(index);
    };
    let Some((tag, bits)) = list.items.get_mut(at) else {
        index_out_of_bounds(index);
    };
    if *tag != TAG_BOOL {
        exact_trap(trap_text::LIST_ELEMENT_NOT_BOOL);
    }
    bits
}

/// Read the element's tag at `index`; an index out of range ends the run.
///
/// The embedder's device bridge reads mixed tagged cells back; generated code
/// itself knows its tags statically and keeps using [`__faber_clif_v1_list_get`].
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_tag(
    _arena: *const Arena,
    list: *const List,
    index: i64,
) -> i32 {
    let list = unsafe { list_ref(list) };
    match usize::try_from(index)
        .ok()
        .and_then(|at| list.items.get(at))
    {
        Some((tag, _)) => tag,
        None => index_out_of_bounds(index),
    }
}

/// Overwrite the element at `index`; an index out of range ends the run.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_set(
    _arena: *const Arena,
    list: *mut List,
    index: i64,
    tag: i32,
    bits: i64,
) {
    let list = unsafe { list_mut(list) };
    match usize::try_from(index)
        .ok()
        .and_then(|at| list.items.get_mut(at))
    {
        Some(slot) => *slot = (tag, bits),
        None => index_out_of_bounds(index),
    }
}

/// The runner's float equality is the exact `==` on the reconstructed bits
/// (signed zero ties compare equal), not an epsilon compare.
#[allow(clippy::float_cmp)]
fn element_equal(tag: i32, left: i64, right: i64) -> bool {
    match tag {
        tag if is_float_tag(tag) => {
            f64::from_bits(u64::from_ne_bytes(left.to_ne_bytes()))
                == f64::from_bits(u64::from_ne_bytes(right.to_ne_bytes()))
        }
        TAG_TEXT | TAG_CHAR => unsafe {
            text_bytes(left as *const u8) == text_bytes(right as *const u8)
        },
        TAG_DEC => unsafe { dec::order(left as *const u8, right as *const u8) }.is_eq(),
        TAG_INF => unsafe { inf::order(left as *const u8, right as *const u8) }.is_eq(),
        TAG_INS => unsafe { ins::order(left as *const u8, right as *const u8) }.is_eq(),
        TAG_WORDS => unsafe { words::words_eq(left as *const u8, right as *const u8) },
        TAG_COMPLEX => unsafe { complex::complex_eq(left as *const u8, right as *const u8) },
        TAG_MATCH => regex_rt::match_element_equal(left, right),
        TAG_REGEX => regex_rt::regex_element_equal(left, right),
        TAG_MAP | TAG_LEDGER => unsafe {
            map_equal(
                &*(left as *const Map),
                &*(right as *const Map),
                tag == TAG_LEDGER,
            )
        },
        TAG_STRUCT => unsafe {
            record_equal(&*(left as *const Record), &*(right as *const Record))
        },
        TAG_LIST | TAG_TUPLE => unsafe {
            let (left, right) = (
                list_ref(left as *const List),
                list_ref(right as *const List),
            );
            left.items.len() == right.items.len()
                && left
                    .items
                    .iter()
                    .zip(&right.items)
                    .all(|(a, b)| a.0 == b.0 && element_equal(a.0, a.1, b.1))
        },
        TAG_OPT => unsafe {
            match (
                (left as *const Present).as_ref(),
                (right as *const Present).as_ref(),
            ) {
                (None, None) => true,
                (Some(a), Some(b)) => a.tag == b.tag && element_equal(a.tag, a.bits, b.bits),
                _ => false,
            }
        },
        _ => left == right,
    }
}

/// Structural equality of two lists or tuples.
///
/// # Safety
///
/// Both are live runtime lists.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_eq(
    _arena: *const Arena,
    left: *const List,
    right: *const List,
) -> i8 {
    i8::from(element_equal(TAG_LIST, left as i64, right as i64))
}

/// Membership test.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_contains(
    _arena: *const Arena,
    list: *const List,
    tag: i32,
    bits: i64,
) -> i8 {
    i8::from(
        unsafe { list_ref(list) }
            .items
            .iter()
            .any(|&(item_tag, item)| item_tag == tag && element_equal(tag, item, bits)),
    )
}

/// A reversed copy.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_reversed(
    arena: *const Arena,
    list: *const List,
) -> *mut List {
    let mut items = unsafe { list_ref(list) }.items.as_slice().to_vec();
    items.reverse();
    list_new_from(arena, &items)
}

fn element_order(tag: i32, left: i64, right: i64) -> std::cmp::Ordering {
    match tag {
        tag if is_float_tag(tag) => f64::from_bits(u64::from_ne_bytes(left.to_ne_bytes()))
            .total_cmp(&f64::from_bits(u64::from_ne_bytes(right.to_ne_bytes()))),
        TAG_TEXT | TAG_CHAR => unsafe {
            text_bytes(left as *const u8).cmp(text_bytes(right as *const u8))
        },
        TAG_DEC => unsafe { dec::order(left as *const u8, right as *const u8) },
        TAG_INF => unsafe { inf::order(left as *const u8, right as *const u8) },
        TAG_INS => unsafe { ins::order(left as *const u8, right as *const u8) },
        TAG_INT => left.cmp(&right),
        TAG_U64 | TAG_BITS..=7 => {
            u64::from_ne_bytes(left.to_ne_bytes()).cmp(&u64::from_ne_bytes(right.to_ne_bytes()))
        }
        TAG_LIST | TAG_TUPLE => unsafe {
            list_order(
                list_ref(left as *const List),
                list_ref(right as *const List),
            )
        },
        _ => left.cmp(&right),
    }
}

/// Lexicographic order of two lists (tuples compare the same way).
fn list_order(left: &List, right: &List) -> std::cmp::Ordering {
    for (a, b) in left.items.iter().zip(&right.items) {
        let ordering = element_order(a.0, a.1, b.1);
        if ordering.is_ne() {
            return ordering;
        }
    }
    left.items.len().cmp(&right.items.len())
}

/// Three-way compare of two tuples or lists: -1, 0 or 1.
///
/// # Safety
///
/// Both are live runtime lists.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_compare(
    _arena: *const Arena,
    left: *const List,
    right: *const List,
) -> i64 {
    list_order(unsafe { list_ref(left) }, unsafe { list_ref(right) }) as i64
}

/// An ascending sorted copy.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sorted(
    arena: *const Arena,
    list: *const List,
) -> *mut List {
    let mut items = unsafe { list_ref(list) }.items.as_slice().to_vec();
    items.sort_by(|a, b| element_order(a.0, a.1, b.1));
    list_new_from(arena, &items)
}

/// A new copy ordered stably by a parallel list of keys; a length mismatch
/// ends the run.
///
/// # Safety
///
/// Both are live runtime lists.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sorted_by_keys(
    arena: *const Arena,
    list: *const List,
    keys: *const List,
) -> *mut List {
    let items = &unsafe { list_ref(list) }.items;
    let keys = &unsafe { list_ref(keys) }.items;
    if items.len() != keys.len() {
        exact_trap(trap_text::SORT_BY_KEYS_LENGTH_MISMATCH);
    }
    let mut order: Vec<usize> = (0..items.len()).collect();
    if items.len() >= 64 && keys.iter().all(|&(tag, _)| tag == TAG_INT) {
        order.sort_by_cached_key(|&at| keys[at].1);
    } else {
        order.sort_by(|&a, &b| element_order(keys[a].0, keys[a].1, keys[b].1));
    }
    let ordered: Vec<(i32, i64)> = order.into_iter().map(|at| items[at]).collect();
    list_new_from(arena, &ordered)
}

/// Print one list line.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_print_list(
    _arena: *const Arena,
    stream: i32,
    list: *const List,
    dynamic: i32,
) {
    emit(
        stream,
        &list_text_in(unsafe { list_ref(list) }, dynamic != 0),
    );
}

/// Print one tuple line with the program's localized tuple word.
///
/// # Safety
///
/// `tuple` is a live runtime list used as a tuple carrier.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_print_tuple(
    _arena: *const Arena,
    stream: i32,
    tuple: *const List,
    dynamic: i32,
) {
    emit(
        stream,
        &format!(
            "{} {}",
            tokens().tuple,
            list_text_in(unsafe { list_ref(tuple) }, dynamic != 0)
        ),
    );
}

/// Render a list as text.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_from_list(
    arena: *const Arena,
    list: *const List,
    dynamic: i32,
) -> *const u8 {
    text_new(
        arena,
        list_text_in(unsafe { list_ref(list) }, dynamic != 0).as_bytes(),
    )
}

/// Render a text element with the quoted/escaped form used in typed collection displays.
///
/// # Safety
///
/// `text` is a live runtime text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_debug(
    arena: *const Arena,
    text: *const u8,
) -> *const u8 {
    text_new(
        arena,
        format!("{:?}", text_str(unsafe { text_bytes(text) })).as_bytes(),
    )
}

/// Print one text line (stream 0 stdout, 1 stderr).
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_print_text(
    _arena: *const Arena,
    stream: i32,
    handle: *const u8,
) {
    emit(stream, &text_str(unsafe { text_bytes(handle) }));
}

/// Read one stdin line, preserving a blank line and distinguishing it from EOF.
///
/// The runner removes trailing CR/LF terminators, and this host runtime mirrors that behavior.
fn read_line_from(reader: &mut impl BufRead) -> std::io::Result<Option<String>> {
    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    while line.ends_with('\n') || line.ends_with('\r') {
        line.pop();
    }
    Ok(Some(line))
}

/// Read one line from standard input as an optional text value; EOF before any bytes is none.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_read_line(arena: *const Arena) -> *const Present {
    let line = read_line_from(&mut std::io::stdin().lock()).unwrap_or_else(|error| {
        exit_trap(&trap_text::stdin_read_failed(error), TrapKind::ProgramLogic)
    });
    line.map_or(std::ptr::null(), |line| {
        arena.put(Present {
            tag: TAG_TEXT,
            bits: text_new(arena, line.as_bytes()) as i64,
        })
    })
}

/// Read all remaining stdin bytes through EOF as UTF-8 text, preserving newlines and returning
/// none only when the stream contains no bytes.
fn read_all_from(reader: &mut impl Read) -> std::io::Result<Option<String>> {
    let mut input = String::new();
    if reader.read_to_string(&mut input)? == 0 {
        Ok(None)
    } else {
        Ok(Some(input))
    }
}

/// Read all standard input through EOF as an optional text value; empty input is none.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_read_all(arena: *const Arena) -> *const Present {
    let input = read_all_from(&mut std::io::stdin().lock()).unwrap_or_else(|error| {
        exit_trap(&trap_text::stdin_read_failed(error), TrapKind::ProgramLogic)
    });
    input.map_or(std::ptr::null(), |input| {
        arena.put(Present {
            tag: TAG_TEXT,
            bits: text_new(arena, input.as_bytes()) as i64,
        })
    })
}

/// Concatenate two texts into a new text.
///
/// # Safety
///
/// Both handles address well-formed texts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_concat(
    arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> *const u8 {
    let (left, right) = unsafe { (text_bytes(left), text_bytes(right)) };
    let arena = unsafe { &*arena };
    arena.put_text_parts(&[left, right])
}

/// Join counted text handles into one new text, writing every part once into
/// its final arena slot. One call replaces a left fold of pair concatenations,
/// which allocated a new text and re-copied the accumulated prefix per piece.
///
/// # Safety
///
/// `parts` addresses `count` well-formed text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_join(
    arena: *const Arena,
    count: i64,
    parts: *const *const u8,
) -> *const u8 {
    let count = usize::try_from(count).unwrap_or_else(|_| out_of_memory());
    let handles = unsafe { std::slice::from_raw_parts(parts, count) };
    let mut total = 0_usize;
    for handle in handles {
        let bytes = unsafe { text_bytes(*handle) };
        total = total
            .checked_add(bytes.len())
            .unwrap_or_else(|| out_of_memory());
    }
    let arena = unsafe { &*arena };
    let size = size_of::<i64>()
        .checked_add(total)
        .unwrap_or_else(|| out_of_memory());
    let slot = arena.alloc_raw(size, align_of::<i64>());
    // SAFETY: `slot` is aligned for the length header and spans the checked
    // header-plus-parts extent; each handle is a distinct live text.
    unsafe {
        #[allow(clippy::cast_ptr_alignment)] // alloc_raw honors i64 alignment
        slot.cast::<i64>()
            .write(i64::try_from(total).unwrap_or_else(|_| out_of_memory()));
        let mut cursor = slot.add(size_of::<i64>());
        for handle in handles {
            let bytes = text_bytes(*handle);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), cursor, bytes.len());
            cursor = cursor.add(bytes.len());
        }
    }
    slot
}

/// Render an integer as text, writing its digits straight into the arena slot.
///
/// # Safety
///
/// `arena` must point to a live runtime arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_from_i64(
    arena: *const Arena,
    value: i64,
) -> *const u8 {
    let mut digits = [0u8; 20];
    let mut cursor = digits.len();
    let mut magnitude = value.unsigned_abs();
    loop {
        cursor -= 1;
        digits[cursor] = b'0' + (magnitude % 10) as u8;
        magnitude /= 10;
        if magnitude == 0 {
            break;
        }
    }
    if value < 0 {
        cursor -= 1;
        digits[cursor] = b'-';
    }
    let arena = unsafe { &*arena };
    arena.put_text(&digits[cursor..])
}

/// The only Unicode scalar of a text, if it holds exactly one.
fn only_scalar(bytes: &[u8]) -> Option<char> {
    let text = std::str::from_utf8(bytes).ok()?;
    let mut chars = text.chars();
    let first = chars.next()?;
    chars.next().is_none().then_some(first)
}

fn char_text(arena: *const Arena, ch: char) -> *const u8 {
    let mut buffer = [0u8; 4];
    text_new(arena, ch.encode_utf8(&mut buffer).as_bytes())
}

/// A one-letter text from a text of exactly one scalar; null otherwise.
///
/// # Safety
///
/// `text` is a live runtime text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_from_text(
    _arena: *const Arena,
    text: *const u8,
) -> *const u8 {
    match only_scalar(unsafe { text_bytes(text) }) {
        Some(_) => text,
        None => std::ptr::null(),
    }
}

/// A one-letter text from a code point; null for a surrogate or past Unicode.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_char_from_code(arena: *const Arena, value: i64) -> *const u8 {
    match u32::try_from(value).ok().and_then(char::from_u32) {
        Some(ch) => char_text(arena, ch),
        None => std::ptr::null(),
    }
}

/// A one-letter text from a decimal digit; null outside 0 to 9.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_char_from_digit(arena: *const Arena, value: i64) -> *const u8 {
    match u32::try_from(value)
        .ok()
        .and_then(|digit| char::from_digit(digit, 10))
    {
        Some(ch) => char_text(arena, ch),
        None => std::ptr::null(),
    }
}

/// The code point of a one-letter text.
///
/// # Safety
///
/// `text` is a live runtime text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_code(_arena: *const Arena, text: *const u8) -> i64 {
    only_scalar(unsafe { text_bytes(text) }).map_or(0, |ch| i64::from(u32::from(ch)))
}

/// The decimal digit a one-letter text holds, or -1.
///
/// # Safety
///
/// `text` is a live runtime text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_digit(_arena: *const Arena, text: *const u8) -> i64 {
    only_scalar(unsafe { text_bytes(text) })
        .and_then(|ch| ch.to_digit(10))
        .map_or(-1, i64::from)
}

/// Classify a single-scalar char using the Unicode digit predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_digit(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(only_scalar(unsafe { text_bytes(text) }).is_some_and(|ch| {
        regex_program::char_is_decimal_digit(ch)
            .unwrap_or_else(|error| exit_trap(error, TrapKind::Conversion))
    }))
}

/// Classify a single-scalar char using the Unicode letter predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_letter(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(
        only_scalar(unsafe { text_bytes(text) })
            .is_some_and(|ch| regex_program::char_is_letter(ch)),
    )
}

/// Classify a single-scalar char using the Unicode space predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_space(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(
        only_scalar(unsafe { text_bytes(text) }).is_some_and(|ch| regex_program::char_is_space(ch)),
    )
}

/// Classify a single-scalar char using the Unicode upper predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_upper(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(
        only_scalar(unsafe { text_bytes(text) }).is_some_and(|ch| regex_program::char_is_upper(ch)),
    )
}

/// Classify a single-scalar char using the Unicode lower predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_lower(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(
        only_scalar(unsafe { text_bytes(text) }).is_some_and(|ch| regex_program::char_is_lower(ch)),
    )
}

/// Classify a single-scalar char using the Unicode control predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_control(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(
        only_scalar(unsafe { text_bytes(text) })
            .is_some_and(|ch| regex_program::char_is_control(ch)),
    )
}

/// Classify a single-scalar char using the Unicode ascii predicate.
///
/// # Safety
///
/// `text` is a live runtime text representing one Unicode scalar.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_char_is_ascii(
    _arena: *const Arena,
    text: *const u8,
) -> i8 {
    i8::from(
        only_scalar(unsafe { text_bytes(text) }).is_some_and(|ch| regex_program::char_is_ascii(ch)),
    )
}

/// The letters of a text: a list of one-letter texts, one per scalar.
///
/// # Safety
///
/// `text` is a live runtime text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_chars(
    arena: *const Arena,
    text: *const u8,
) -> *mut List {
    let arena_ref = unsafe { &*arena };
    let cached = arena_ref
        .text_char_lists
        .borrow()
        .get(&(text as usize))
        .copied();
    if let Some(list) = cached {
        return list;
    }
    let items: Vec<(i32, i64)> = text_str(unsafe { text_bytes(text) })
        .chars()
        .map(|ch| (TAG_CHAR, char_text(arena, ch) as i64))
        .collect();
    let list = list_new_from(arena, &items);
    // PERF: Text handles are immutable for the program lifetime. Repeated
    // iteration reuses the scalar handles; DrainCursor makes its own list copy.
    arena_ref
        .text_char_lists
        .borrow_mut()
        .insert(text as usize, list);
    list
}

/// `f32` to the nearest `f16` pattern, ties to even.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn f32_to_f16(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7e00;
    }
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00;
    }
    let biased = exponent - 127 + 15;
    if biased >= 0x1f {
        return sign | 0x7c00;
    }
    if biased <= 0 {
        if biased < -10 {
            return sign;
        }
        let shift = 14 - biased;
        let half = mantissa | 0x80_0000;
        let rounded = half + (1 << (shift - 1)) - 1 + ((half >> shift) & 1);
        return sign | ((rounded >> shift) as u16);
    }
    let round_bits = mantissa & 0x1fff;
    let mut half_mantissa = (mantissa >> 13) as u16;
    if round_bits > 0x1000 || (round_bits == 0x1000 && (half_mantissa & 1) == 1) {
        half_mantissa += 1;
        if half_mantissa == 0x400 {
            return sign | ((biased as u16 + 1) << 10);
        }
    }
    sign | ((biased as u16) << 10) | half_mantissa
}

/// An `f16` pattern as `f32` (infinities and NaNs keep their sign).
fn f16_to_f32(bits: u16) -> f32 {
    let negative = bits & 0x8000 != 0;
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    let magnitude = if exponent == 0 {
        mantissa * 2f32.powi(-24)
    } else if exponent == 0x1f {
        if bits.trailing_zeros() >= 10 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
    };
    if negative { -magnitude } else { magnitude }
}

/// The `f64` carrier bits of a binary32 pattern. A NaN keeps its sign and its whole payload,
/// quiet bit included, so a signaling NaN is not quieted on the way in; the hardware widening
/// would set the quiet bit.
fn f32_pattern_to_carrier_bits(pattern: u32) -> u64 {
    let wide = f32::from_bits(pattern);
    if wide.is_nan() {
        let sign = u64::from(pattern >> 31) << 63;
        return sign | (0x7ff_u64 << 52) | (u64::from(pattern & 0x007f_ffff) << 29);
    }
    f64::from(wide).to_bits()
}

/// The binary32 pattern of an `f64` carrier, the inverse of [`f32_pattern_to_carrier_bits`]: a NaN
/// keeps its sign and payload bits instead of being quieted.
#[allow(clippy::cast_possible_truncation)]
fn carrier_bits_to_f32_pattern(bits: u64) -> u32 {
    let value = f64::from_bits(bits);
    if value.is_nan() {
        let sign = ((bits >> 63) as u32) << 31;
        let payload = ((bits >> 29) & 0x007f_ffff) as u32;
        return sign | 0x7f80_0000 | if payload == 0 { 0x0040_0000 } else { payload };
    }
    (value as f32).to_bits()
}

/// The `b16` pattern of an `f16` value held as `f64`; a NaN keeps its sign
/// and top payload bits and never collapses to infinity.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_f16_to_bits(_arena: *const Arena, value: f64) -> i64 {
    #[allow(clippy::cast_possible_truncation)]
    let wide = (value as f32).to_bits();
    if value.is_nan() {
        let payload = ((wide >> 13) & 0x03ff).max(0x0200);
        return i64::from(((wide >> 16) & 0x8000) | 0x7c00 | payload);
    }
    #[allow(clippy::cast_possible_truncation)]
    i64::from(f32_to_f16(value as f32))
}

/// The `f16` value of a `b16` pattern, held as `f64`; a NaN keeps its
/// payload.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_f16_from_bits(_arena: *const Arena, pattern: i64) -> f64 {
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    let bits = (pattern as u64 & 0xffff) as u16;
    if bits & 0x7c00 == 0x7c00 && bits & 0x03ff != 0 {
        let sign = u32::from(bits >> 15) << 31;
        let payload = u32::from(bits & 0x03ff) << 13;
        return f64::from(f32::from_bits(sign | 0x7f80_0000 | payload));
    }
    f64::from(f16_to_f32(bits))
}

/// Round `value` once into the packed parameterized float format `(signed << 16) | (E << 8) | M`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_param_float_round(
    _arena: *const Arena,
    value: f64,
    packed_fmt: i32,
) -> f64 {
    param_float::round(value, packed_fmt)
}

/// Saturating-round `value` into the packed parameterized float format.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_param_float_saturating_round(
    _arena: *const Arena,
    value: f64,
    packed_fmt: i32,
) -> f64 {
    param_float::saturating_round(value, packed_fmt)
}

/// Encode `value` into the packed parameterized float format's bit pattern.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_param_float_to_bits(
    _arena: *const Arena,
    value: f64,
    packed_fmt: i32,
) -> i64 {
    param_float::to_bits(value, packed_fmt)
}

/// Decode a packed parameterized float bit pattern into exact `f64`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_param_float_from_bits(
    _arena: *const Arena,
    pattern: i64,
    packed_fmt: i32,
) -> f64 {
    param_float::from_bits(pattern, packed_fmt)
}

/// Compute single-rounded `value * 2^exp` in the packed binary float format.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_float_ldexp(
    _arena: *const Arena,
    value: f64,
    exp: i64,
    unsigned_exp: i8,
    packed_fmt: i32,
) -> f64 {
    param_float::ldexp(value, exp, unsigned_exp, packed_fmt)
}

/// Render a float as text; `narrow` selects the `f32` display contract.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_text_from_f64(
    arena: *const Arena,
    value: f64,
    narrow: i32,
) -> *const u8 {
    #[allow(clippy::cast_possible_truncation)]
    let text = if narrow == 0 {
        display_fractus(value)
    } else {
        display_fractus(value as f32)
    };
    text_new(arena, text.as_bytes())
}

/// Render a boolean as text with the program's output tokens.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_text_from_bool(arena: *const Arena, value: i8) -> *const u8 {
    text_new(arena, display_bivalens(value != 0, tokens()).as_bytes())
}

/// Text equality.
///
/// # Safety
///
/// Both handles address well-formed texts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_eq(
    _arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> i8 {
    i8::from(unsafe { text_bytes(left) == text_bytes(right) })
}

/// Text ordering by bytes: -1, 0 or 1.
///
/// # Safety
///
/// Both handles address well-formed texts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_cmp(
    _arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> i64 {
    match unsafe { text_bytes(left).cmp(text_bytes(right)) } {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

/// Text length in characters.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_len(_arena: *const Arena, handle: *const u8) -> i64 {
    let bytes = unsafe { text_bytes(handle) };
    // ASCII bytes pass lossy conversion through unchanged and one byte is one
    // scalar, so the byte length is the character count without decoding.
    if bytes.is_ascii() {
        return i64::try_from(bytes.len()).unwrap_or(i64::MAX);
    }
    let count = text_str(bytes).chars().count();
    i64::try_from(count).unwrap_or(i64::MAX)
}

/// Narrow a text to ASCII: the same handle when every byte is below 0x80,
/// null otherwise.
///
/// Text bytes are UTF-8, so a non-ASCII scalar always contributes a byte at or
/// above 0x80; the byte test is the whole check. Success returns the source
/// handle unchanged, because an ASCII-only text is its own ascii form.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_ascii(
    _arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    if unsafe { text_bytes(handle) }.is_ascii() {
        handle
    } else {
        std::ptr::null()
    }
}

/// Parse a text as a boolean: 1 for the true word, 0 for the false word, -1
/// for any other text.
///
/// The match is exact against the program's installed display words
/// ([`tokens`]), not truthiness (operator ruling 2026-10-15), and this row
/// never aborts: the caller raises the conversion fault or applies its `⊥`.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_parse_bool(
    _arena: *const Arena,
    handle: *const u8,
) -> i8 {
    let text = text_str(unsafe { text_bytes(handle) });
    let words = tokens();
    if text == words.true_.as_str() {
        1
    } else if text == words.false_.as_str() {
        0
    } else {
        -1
    }
}

/// The character at `index`; an index out of range ends the run.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_index(
    arena: *const Arena,
    handle: *const u8,
    index: i64,
) -> *const u8 {
    let bytes = unsafe { text_bytes(handle) };
    // ASCII: the scalar at `index` is the byte at `index`; lossy conversion is
    // the identity, so no character scan is needed.
    if bytes.is_ascii() {
        let found = usize::try_from(index).ok().and_then(|at| bytes.get(at));
        return match found {
            Some(&byte) => {
                let mut buffer = [0_u8; 4];
                text_new(arena, (byte as char).encode_utf8(&mut buffer).as_bytes())
            }
            None => index_trap(index, Trap::TextIndexOutOfBounds),
        };
    }
    let text = text_str(bytes);
    match usize::try_from(index)
        .ok()
        .and_then(|at| text.chars().nth(at))
    {
        Some(found) => {
            let mut buffer = [0_u8; 4];
            text_new(arena, found.encode_utf8(&mut buffer).as_bytes())
        }
        None => index_trap(index, Trap::TextIndexOutOfBounds),
    }
}

/// The character at `index` as an optional: none out of range.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_index_opt(
    arena: *const Arena,
    handle: *const u8,
    index: i64,
) -> *const Present {
    let bytes = unsafe { text_bytes(handle) };
    // ASCII: the scalar at `index` is the byte at `index`; lossy conversion is
    // the identity, so no character scan is needed.
    if bytes.is_ascii() {
        let found = usize::try_from(index).ok().and_then(|at| bytes.get(at));
        return match found {
            Some(&byte) => {
                let mut buffer = [0_u8; 4];
                let character = text_new(arena, (byte as char).encode_utf8(&mut buffer).as_bytes());
                arena.put(Present {
                    tag: TAG_CHAR,
                    bits: character as i64,
                })
            }
            None => std::ptr::null(),
        };
    }
    let text = text_str(bytes);
    match usize::try_from(index)
        .ok()
        .and_then(|at| text.chars().nth(at))
    {
        Some(found) => {
            let mut buffer = [0_u8; 4];
            let character = text_new(arena, found.encode_utf8(&mut buffer).as_bytes());
            arena.put(Present {
                tag: TAG_TEXT,
                bits: character as i64,
            })
        }
        None => std::ptr::null(),
    }
}

/// The element at `index` as an optional: none out of range.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_get_opt(
    arena: *const Arena,
    list: *const List,
    index: i64,
) -> *const Present {
    let list = unsafe { list_ref(list) };
    match usize::try_from(index)
        .ok()
        .and_then(|at| list.items.get(at))
    {
        Some((tag, bits)) => arena.put(Present { tag, bits }),
        None => std::ptr::null(),
    }
}

/// A new list with one element appended.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_appended(
    arena: *const Arena,
    list: *const List,
    tag: i32,
    bits: i64,
) -> *mut List {
    let mut items = unsafe { list_ref(list) }.items.as_slice().to_vec();
    items.push((tag, bits));
    list_new_from(arena, &items)
}

fn clamp_range(start: i64, end: i64, length: usize) -> (usize, usize) {
    let end = usize::try_from(end).unwrap_or(0).min(length);
    let start = usize::try_from(start).unwrap_or(0).min(end);
    (start, end)
}

/// Copy the zero-based, half-open Unicode scalar interval `start..end` from
/// `bytes`, clamping both bounds as the list slice clamps them.
///
/// WHY: per-call slicing must not collect every character of the text. ASCII
/// bytes pass lossy conversion through unchanged and one byte is one scalar, so
/// the character window is the byte window; other text scans scalar boundaries
/// directly (the MIR runner's `slice_text_by_characters` semantics), keeping
/// temporary space constant regardless of input length.
fn char_window_bytes(text: &str, start: i64, end: i64) -> (usize, usize) {
    let start = usize::try_from(start.min(end)).unwrap_or(0);
    let end = usize::try_from(end).unwrap_or(0);
    // End-of-input is both a valid UTF-8 boundary and the clamp for an
    // unreached scalar offset. Equal or inverted bounds select no bytes: the
    // start capture happens first only because the end capture breaks the scan.
    let mut start_byte = text.len();
    let mut end_byte = text.len();
    for (character_index, (byte_index, _)) in text.char_indices().enumerate() {
        if character_index == start {
            start_byte = byte_index;
        }
        if character_index == end {
            end_byte = byte_index;
            break;
        }
    }
    (start_byte.min(end_byte), end_byte)
}

fn slice_text_characters(bytes: &[u8], start: i64, end: i64) -> String {
    if bytes.is_ascii() {
        let (start, end) = clamp_range(start, end, bytes.len());
        return String::from_utf8_lossy(&bytes[start..end]).into_owned();
    }
    let text = text_str(bytes);
    let (start_byte, end_byte) = char_window_bytes(&text, start, end);
    text[start_byte..end_byte].to_owned()
}

/// The bytes a text slice selects, borrowed from the source text when the
/// window is exact.
///
/// WHY: the slice result is written into the arena right after this scan, so
/// staging it through an owned `String` allocated on the heap and copied the
/// bytes a second time. ASCII bytes are scalars one-to-one and a valid UTF-8
/// window scanned on scalar boundaries is exact, so only text that is not
/// valid UTF-8 (the defensive path; text handles are well-formed) still goes
/// through the lossy owned form.
fn slice_text_byte_window(bytes: &[u8], start: i64, end: i64) -> std::borrow::Cow<'_, [u8]> {
    if bytes.is_ascii() {
        let (start, end) = clamp_range(start, end, bytes.len());
        return std::borrow::Cow::Borrowed(&bytes[start..end]);
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        let (start_byte, end_byte) = char_window_bytes(text, start, end);
        return std::borrow::Cow::Borrowed(&bytes[start_byte..end_byte]);
    }
    std::borrow::Cow::Owned(slice_text_characters(bytes, start, end).into_bytes())
}

/// A new list of the clamped range `start..end`.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_slice(
    arena: *const Arena,
    list: *const List,
    start: i64,
    end: i64,
) -> *mut List {
    let items = &unsafe { list_ref(list) }.items;
    let (start, end) = clamp_range(start, end, items.len());
    list_new_from(arena, &items[start..end])
}

/// A new text of the character range `start..end`; traps if out of bounds.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_slice(
    arena: *const Arena,
    handle: *const u8,
    start: i64,
    end: i64,
) -> *const u8 {
    window_trap_if_negative(start, end);
    let bytes = unsafe { text_bytes(handle) };
    let char_len = if bytes.is_ascii() {
        bytes.len()
    } else {
        text_str(bytes).chars().count()
    };
    let (start_i, end_i) = (i128::from(start), i128::from(end));
    if window_inside(start_i, end_i, char_len).is_none() {
        exit_contract_trap(
            Trap::TextWindowOutOfBounds {
                start: start_i,
                end: end_i,
                len: char_len,
            },
            TrapKind::ProgramLogic,
        );
    }
    let sliced = slice_text_byte_window(bytes, start, end);
    text_new(arena, &sliced)
}

/// A new list: 0 take, 1 take-last, 2 drop-first, by count.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_window(
    arena: *const Arena,
    list: *const List,
    mode: i32,
    count: i64,
) -> *mut List {
    let items = &unsafe { list_ref(list) }.items;
    let length = items.len();
    let count = usize::try_from(count).unwrap_or(0);
    let (start, end) = match mode {
        0 => (0, count.min(length)),
        1 => (length.saturating_sub(count), length),
        _ => (count.min(length), length),
    };
    list_new_from(arena, &items[start..end])
}

fn present_box(arena: *const Arena, item: Option<(i32, i64)>) -> *const Present {
    match item {
        Some((tag, bits)) => arena.put(Present { tag, bits }),
        None => std::ptr::null(),
    }
}

/// Remove and return the first element as an optional.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_remove_first(
    arena: *const Arena,
    list: *mut List,
) -> *const Present {
    let items = &mut unsafe { list_mut(list) }.items;
    present_box(
        arena,
        if items.is_empty() {
            None
        } else {
            Some(items.remove(0))
        },
    )
}

/// Remove and return the last element as an optional.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_remove_last(
    arena: *const Arena,
    list: *mut List,
) -> *const Present {
    present_box(arena, unsafe { list_mut(list) }.items.pop())
}

/// Reverse a list in place.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_reverse_in_place(
    _arena: *const Arena,
    list: *mut List,
) {
    unsafe { list_mut(list) }.items.reverse();
}

/// A transformed text: 0 uppercase, 1 lowercase, 2 trim.
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_map(
    arena: *const Arena,
    handle: *const u8,
    mode: i32,
) -> *const u8 {
    let text = text_str(unsafe { text_bytes(handle) });
    let changed = match mode {
        0 => text.to_uppercase(),
        1 => text.to_lowercase(),
        _ => text.trim().to_owned(),
    };
    text_new(arena, changed.as_bytes())
}

/// A text test: 0 starts-with, 1 ends-with.
///
/// # Safety
///
/// Both handles address well-formed texts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_test(
    _arena: *const Arena,
    left: *const u8,
    right: *const u8,
    mode: i32,
) -> i8 {
    let left = text_str(unsafe { text_bytes(left) });
    let right = text_str(unsafe { text_bytes(right) });
    i8::from(match mode {
        0 => left.starts_with(&*right),
        1 => left.ends_with(&*right),
        _ => left.contains(&*right),
    })
}

/// The pieces of a text between delimiters.
///
/// # Safety
///
/// Both handles address well-formed texts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_split(
    arena: *const Arena,
    handle: *const u8,
    delimiter: *const u8,
) -> *mut List {
    let text = text_str(unsafe { text_bytes(handle) });
    let delimiter = text_str(unsafe { text_bytes(delimiter) });
    let items: Vec<(i32, i64)> = text
        .split(&*delimiter)
        .map(|part| (TAG_TEXT, text_new(arena, part.as_bytes()) as i64))
        .collect();
    list_new_from(arena, &items)
}

/// A text with every occurrence of `from` replaced by `to`.
///
/// # Safety
///
/// All handles address well-formed texts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_replace(
    arena: *const Arena,
    handle: *const u8,
    from: *const u8,
    to: *const u8,
) -> *const u8 {
    let text = text_str(unsafe { text_bytes(handle) });
    let from = text_str(unsafe { text_bytes(from) });
    let to = text_str(unsafe { text_bytes(to) });
    text_new(arena, text.replace(&*from, &to).as_bytes())
}

/// Checked sum of an integer list; an overflow ends the run.
///
/// # Safety
///
/// `list` is a live runtime list of integers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sum_i64(
    _arena: *const Arena,
    list: *const List,
) -> i64 {
    let items = &unsafe { list_ref(list) }.items;
    if items.first().is_some_and(|cell| cell.0 == TAG_U64) {
        let total = items
            .iter()
            .try_fold(0_u64, |total, &(_, bits)| {
                total.checked_add(bits.cast_unsigned())
            })
            .unwrap_or_else(|| exact_trap(trap_text::NUMERUS_OVERFLOW));
        return total.cast_signed();
    }
    let mut total: i64 = 0;
    for &(_, bits) in &unsafe { list_ref(list) }.items {
        if let Some(next) = total.checked_add(bits) {
            total = next;
        } else {
            exact_trap(trap_text::NUMERUS_OVERFLOW);
        }
    }
    total
}

/// Checked sum of an unsigned 64-bit integer list; an overflow ends the run.
///
/// # Safety
///
/// `list` is a live runtime list of unsigned integers represented by their exact `u64` bits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sum_u64(
    _arena: *const Arena,
    list: *const List,
) -> i64 {
    let mut total = 0_u64;
    for &(_, bits) in &unsafe { list_ref(list) }.items {
        total = total
            .checked_add(u64::from_ne_bytes(bits.to_ne_bytes()))
            .unwrap_or_else(|| exact_trap(trap_text::NUMERUS_OVERFLOW));
    }
    i64::from_ne_bytes(total.to_ne_bytes())
}

/// Exact sum of an integer list, returned through the low/high wide-result channel.
/// `mode == 1` interprets each payload as an unsigned 64-bit value; other modes are signed.
/// Every intermediate must remain in the runner's exact `i64`/`u64` carrier interval.
///
/// # Safety
///
/// `list` is a live runtime list of integer payloads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sum_wide(
    _arena: *const Arena,
    list: *const List,
    mode: i32,
) -> i64 {
    let mut total = 0_i128;
    for &(_, bits) in &unsafe { list_ref(list) }.items {
        let value = if mode == 1 {
            i128::from(u64::from_ne_bytes(bits.to_ne_bytes()))
        } else {
            i128::from(bits)
        };
        total = total
            .checked_add(value)
            .unwrap_or_else(|| exact_trap(trap_text::NUMERUS_OVERFLOW));
        if total < i128::from(i64::MIN) || total > i128::from(u64::MAX) {
            exact_trap(trap_text::NUMERUS_OVERFLOW);
        }
    }
    return_wide(total)
}

/// Sum of a float list.
///
/// # Safety
///
/// `list` is a live runtime list of floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sum_f64(
    _arena: *const Arena,
    list: *const List,
) -> f64 {
    unsafe { list_ref(list) }
        .items
        .iter()
        .map(|&(_, bits)| f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes())))
        .fold(0.0, |total, value| total + value)
}

/// A new list with every element clamped by a scalar `bound`: mode 0 is the
/// integer minimum, 1 the integer maximum, 2 the float minimum and 3 the float
/// maximum (the bound is then the float's bits). A float comparison with a NaN
/// gives NaN, as the scalar form does.
///
/// # Safety
///
/// `list` is a live runtime list of integers (modes 0 and 1) or floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_extremum(
    arena: *const Arena,
    list: *const List,
    bound: i64,
    mode: i32,
) -> *mut List {
    let float_bound = f64::from_bits(u64::from_ne_bytes(bound.to_ne_bytes()));
    let items: Vec<(i32, i64)> = unsafe { list_ref(list) }
        .items
        .iter()
        .map(|&(tag, bits)| {
            let picked = match mode {
                0 if tag == TAG_U64 => bits
                    .cast_unsigned()
                    .min(bound.cast_unsigned())
                    .cast_signed(),
                1 if tag == TAG_U64 => bits
                    .cast_unsigned()
                    .max(bound.cast_unsigned())
                    .cast_signed(),
                0 => bits.min(bound),
                1 => bits.max(bound),
                _ => {
                    let value = f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes()));
                    let picked = if value.is_nan() || float_bound.is_nan() {
                        f64::NAN
                    } else if mode == 2 {
                        value.min(float_bound)
                    } else {
                        value.max(float_bound)
                    };
                    i64::from_ne_bytes(picked.to_bits().to_ne_bytes())
                }
            };
            (tag, picked)
        })
        .collect();
    list_new_from(arena, &items)
}

/// Abort with a text message, the runner's `abort: <message>` (D5).
///
/// # Safety
///
/// `handle` addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_abort_text(_arena: *const Arena, handle: *const u8) -> ! {
    flush();
    let reason = text_str(unsafe { text_bytes(handle) });
    let mut stderr = std::io::stderr();
    let _ = writeln!(stderr, "{ABORT_LINE_PREFIX}{reason}");
    std::process::exit(abort_exit_status(&reason));
}

/// Abort with a record value, the runner's `abort: <display>` (D5).
///
/// A registered fault variant (`IoFault.NotFound { .. }`) leads with its stable
/// code, exactly as the runner prefixes it, so the abort exits with the fault's
/// sysexits class instead of the program-logic class.
///
/// # Safety
///
/// `record` is a live runtime record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_abort_record(
    _arena: *const Arena,
    record: *const Record,
) -> ! {
    flush();
    let record = unsafe { &*record };
    let reason = record_reason(record);
    let mut stderr = std::io::stderr();
    let _ = writeln!(stderr, "{ABORT_LINE_PREFIX}{reason}");
    std::process::exit(abort_exit_status(&reason));
}

/// The reason text of a record value: a registered fault variant leads with its stable code,
/// exactly as the runner prefixes it.
fn record_reason(record: &Record) -> String {
    let display = record_text(record);
    let name = text_str(unsafe { text_bytes(record.name) });
    let code = record
        .variant
        .then(|| name.split_once('.'))
        .flatten()
        .and_then(|(family, variant)| {
            radix_runtime_contract::fault_codes::fault_code(family, variant)
        });
    match code {
        Some(code) => format!("{code} {display}"),
        None => display,
    }
}

/// The `name` field of a record whose payload is a text, as bare text.
fn record_text_field(record: &Record, name: &str) -> Option<String> {
    record
        .fields
        .as_slice()
        .iter()
        .find_map(|(field, tag, bits)| {
            if *tag != TAG_TEXT {
                return None;
            }
            let field = text_str(unsafe { text_bytes(*field) });
            (field == name)
                .then(|| text_str(unsafe { text_bytes(*bits as *const u8) }).into_owned())
        })
}

/// The trap line of a record value: a built-in fault family prints its coded
/// line (`error[ERRnnn]: <text>`) through [`Trap::line`]. A window variant has
/// no bounds in a record, so it carries the detail-free site text with the
/// variant's code. `IoFault` and every name outside the five families keep
/// the display path (`error: ERRnnn <display>`).
fn record_trap_line(record: &Record) -> String {
    let name = text_str(unsafe { text_bytes(record.name) });
    let Some((family, variant)) = record.variant.then(|| name.split_once('.')).flatten() else {
        return trap_line(&record_text(record));
    };
    let window = match (family, variant) {
        ("IndexFault", "ListWindowOutOfBounds") => Some(trap_text::LIST_WINDOW_OUT_OF_BOUNDS),
        ("IndexFault", "TextWindowOutOfBounds") => Some(trap_text::TEXT_WINDOW_OUT_OF_BOUNDS),
        _ => None,
    };
    if let Some(text) = window {
        let Some(code) = radix_runtime_contract::fault_codes::fault_code(family, variant) else {
            return trap_line(&record_text(record));
        };
        return trap_line_with_code(code, text);
    }
    let from = record_text_field(record, "from").unwrap_or_default();
    let to = record_text_field(record, "to").unwrap_or_default();
    if let Some(trap) = Trap::from_fault_parts(family, variant, &from, &to) {
        return trap.line();
    }
    trap_line(&record_reason(record))
}

/// Trap with a record value, the runner's coded `error[ERRnnn]: <display>`.
///
/// A registered fault variant keeps its stable code so the trap exits with that fault's
/// sysexits class instead of the program-logic class.
///
/// # Safety
///
/// `record` is a live runtime record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_trap_record(
    _arena: *const Arena,
    record: *const Record,
) -> ! {
    flush();
    let record = unsafe { &*record };
    let line = record_trap_line(record);
    let mut stderr = std::io::stderr();
    let _ = writeln!(stderr, "{line}");
    let reason = record_reason(record);
    std::process::exit(abort_exit_status(&reason));
}

/// Report a failed run and exit with the runner's code (D5).
///
/// # Safety
///
/// `message` is null or points to `length` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_trap(
    _arena: *const Arena,
    message: *const u8,
    length: i64,
) -> ! {
    flush();
    let length = usize::try_from(length).unwrap_or(0);
    let bytes = if message.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(message, length) }
    };
    exit_trap(&String::from_utf8_lossy(bytes), TrapKind::ProgramLogic)
}

/// Report a failed conversion that nothing handles and exit with the
/// conversion class (65).
///
/// # Safety
///
/// `message` is null or points to `length` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_trap_conversion(
    _arena: *const Arena,
    message: *const u8,
    length: i64,
) -> ! {
    let length = usize::try_from(length).unwrap_or(0);
    let bytes = if message.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(message, length) }
    };
    exit_trap(&String::from_utf8_lossy(bytes), TrapKind::Conversion)
}

/// Report a failed implicit store and exit with the runner's code (D5).
///
/// The message is `error: <value><suffix>`; the suffix is baked by the
/// compiler (`radix_mir::store_trap`). A negative value in an unsigned slot
/// adds the runner's note.
///
/// # Safety
///
/// `suffix` is null or points to `length` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_trap_store(
    _arena: *const Arena,
    value: i64,
    suffix: *const u8,
    length: i64,
    unsigned_slot: i8,
) -> ! {
    flush();
    let length = usize::try_from(length).unwrap_or(0);
    let bytes = if suffix.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(suffix, length) }
    };
    let mut message = format!("{value}{}", String::from_utf8_lossy(bytes));
    if value < 0 && unsigned_slot != 0 {
        message.push_str(trap_text::UNSIGNED_SLOT_NEGATIVE);
    }
    exit_trap(&message, TrapKind::ProgramLogic)
}

/// End the run with a trapping float store diagnostic and the program-logic exit code.
///
/// # Safety
///
/// `suffix` is null or points to `length` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_trap_float_store(
    _arena: *const Arena,
    value: f64,
    suffix: *const u8,
    length: i64,
) -> ! {
    flush();
    let length = usize::try_from(length).unwrap_or(0);
    let bytes = if suffix.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(suffix, length) }
    };
    let message = format!(
        "{}{}",
        display_fractus(value),
        String::from_utf8_lossy(bytes)
    );
    exit_trap(&message, TrapKind::ProgramLogic)
}

/// [`__faber_clif_v1_trap_store`] for an exact intermediate beyond the 64-bit
/// carrier.
///
/// # Safety
///
/// `suffix` is null or points to `length` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_trap_store_wide(
    _arena: *const Arena,
    low: i64,
    high: i64,
    suffix: *const u8,
    length: i64,
    unsigned_slot: i8,
) -> ! {
    flush();
    let length = usize::try_from(length).unwrap_or(0);
    let bytes = if suffix.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(suffix, length) }
    };
    let value = join_wide(low, high);
    let mut message = format!("{value}{}", String::from_utf8_lossy(bytes));
    if value < 0 && unsigned_slot != 0 {
        message.push_str(trap_text::UNSIGNED_SLOT_NEGATIVE);
    }
    exit_trap(&message, TrapKind::ProgramLogic)
}

/// The outcome of the latest parse: 0 ok, 1 malformed integer, 2 integer out
/// of range, 3 malformed float.
static PARSE_STATUS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Parse a text as an integer in `radix`; a malformed text or a value outside
/// `[low, high]` sets a nonzero status and returns 0.
///
/// # Safety
///
/// `text` is a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_parse_int(
    _arena: *const Arena,
    text: *const u8,
    radix: i32,
    low: i64,
    high: i64,
) -> i64 {
    let source = text_str(unsafe { text_bytes(text) });
    let radix = u32::try_from(radix).unwrap_or(10);
    let (status, value) = match i128::from_str_radix(&source, radix) {
        Err(_) => (1, 0),
        Ok(parsed) => {
            if parsed >= i128::from(low) && parsed <= i128::from(high) {
                (0, i64::try_from(parsed).unwrap_or(0))
            } else {
                (2, 0)
            }
        }
    };
    PARSE_STATUS.store(status, std::sync::atomic::Ordering::Relaxed);
    value
}

/// Parse an unsigned 64-bit integer in `radix`, retaining its exact bit pattern.
///
/// # Safety
///
/// `text` is a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_parse_u64(
    _arena: *const Arena,
    text: *const u8,
    radix: i32,
) -> i64 {
    let source = text_str(unsafe { text_bytes(text) });
    let radix = u32::try_from(radix).unwrap_or(10);
    let unsigned = source.strip_prefix('+').unwrap_or(&source);
    let negative = unsigned.strip_prefix('-');
    let digits = negative.unwrap_or(unsigned);
    let valid = !digits.is_empty() && digits.chars().all(|digit| digit.is_digit(radix));
    let (status, value) = if !valid {
        (1, 0)
    } else if negative.is_some() {
        (2, 0)
    } else {
        match u64::from_str_radix(digits, radix) {
            Ok(parsed) => (0, i64::from_ne_bytes(parsed.to_ne_bytes())),
            Err(_) => (2, 0),
        }
    };
    PARSE_STATUS.store(status, std::sync::atomic::Ordering::Relaxed);
    value
}

/// Parse a text as a float; a malformed text sets status 3 and returns 0.
///
/// # Safety
///
/// `text` is a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_parse_f64(_arena: *const Arena, text: *const u8) -> f64 {
    let source = text_str(unsafe { text_bytes(text) });
    let (status, value) = match source.parse::<f64>() {
        Ok(parsed) => (0, parsed),
        Err(_) => (3, 0.0),
    };
    PARSE_STATUS.store(status, std::sync::atomic::Ordering::Relaxed);
    value
}

/// The outcome of the latest parse.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_parse_status(_arena: *const Arena) -> i32 {
    PARSE_STATUS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The failure text of a nonzero parse status (the runner's wording).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_convert_message(arena: *const Arena, status: i32) -> *const u8 {
    let message = match status {
        2 => trap_text::TEXTUS_TO_NUMERUS_CONVERSION_OUT_OF_RANGE.to_owned(),
        3 => trap_text::conversion_failed("textus", "fractus"),
        4 => trap_text::conversion_out_of_range("decimal", "numerus"),
        5 => trap_text::conversion_failed("decimal", "numerus"),
        6 => trap_text::conversion_out_of_range("numerus", "numerus"),
        _ => trap_text::TEXTUS_TO_NUMERUS_CONVERSION_FAILED.to_owned(),
    };
    text_new(arena, message.as_bytes())
}

/// Set algebra into a new set: 0 union, 1 intersection, 2 difference,
/// 3 symmetric difference.
///
/// # Safety
///
/// Both are live runtime sets.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_set_algebra(
    arena: *const Arena,
    left: *const Map,
    right: *const Map,
    op: i32,
) -> *mut Map {
    let (left, right) = unsafe { (&*left, &*right) };
    let has = |set: &Map, entry: &(i32, i64, i32, i64)| map_find(set, entry.0, entry.1).is_some();
    let mut entries: Vec<(i32, i64, i32, i64)> = Vec::new();
    match op {
        0 => {
            entries.extend(left.entries.iter().copied());
            entries.extend(right.entries.iter().filter(|e| !has(left, e)).copied());
        }
        1 => entries.extend(left.entries.iter().filter(|e| has(right, e)).copied()),
        2 => entries.extend(left.entries.iter().filter(|e| !has(right, e)).copied()),
        _ => {
            entries.extend(left.entries.iter().filter(|e| !has(right, e)).copied());
            entries.extend(right.entries.iter().filter(|e| !has(left, e)).copied());
        }
    }
    arena.put(Map {
        set: true,
        ledger: false,
        entries: ArenaBuf::from_slice(arena, &entries),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    })
}

/// Inclusive subset (mode 0) or superset (mode 1); strict subset (mode 2)
/// or superset (mode 3).
///
/// # Safety
///
/// Both are live runtime sets.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_set_subset(
    _arena: *const Arena,
    left: *const Map,
    right: *const Map,
    mode: i32,
) -> i8 {
    let (left, right) = unsafe { (&*left, &*right) };
    let (inner, outer) = if mode == 0 || mode == 2 {
        (left, right)
    } else {
        (right, left)
    };
    let strict = mode == 2 || mode == 3;
    i8::from(
        (!strict || inner.entries.len() < outer.entries.len())
            && inner
                .entries
                .iter()
                .all(|entry| map_find(outer, entry.0, entry.1).is_some()),
    )
}

/// Scalar math the instruction set lacks: 0 exp, 1 ln, 2 log10, 3 sin,
/// 4 cos, 5 tan, 6 cbrt, 7 asin, 8 acos, 9 atan, 10 sinh, 11 cosh, 12 tanh,
/// 13 asinh, 14 acosh, 15 atanh, 16 exp2, 17 log2, 18 expm1, 19 log1p
/// (the same libm calls the runner makes).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_math_f64(_arena: *const Arena, op: i32, value: f64) -> f64 {
    match op {
        0 => value.exp(),
        1 => value.ln(),
        2 => value.log10(),
        3 => value.sin(),
        4 => value.cos(),
        6 => value.cbrt(),
        7 => value.asin(),
        8 => value.acos(),
        9 => value.atan(),
        10 => value.sinh(),
        11 => value.cosh(),
        12 => value.tanh(),
        13 => value.asinh(),
        14 => value.acosh(),
        15 => value.atanh(),
        16 => value.exp2(),
        17 => value.log2(),
        18 => value.exp_m1(),
        19 => value.ln_1p(),
        _ => value.tan(),
    }
}

/// `atan2(y, x)`: the quadrant-aware arctangent (the runner's libm call).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_float_atan2(_arena: *const Arena, y: f64, x: f64) -> f64 {
    y.atan2(x)
}

/// `hypot(y, x)`: the two-operand hypotenuse (the runner's libm call).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_float_hypot(_arena: *const Arena, y: f64, x: f64) -> f64 {
    y.hypot(x)
}

/// `a % b` on floats: `fmod`, the sign of the dividend.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_float_rem(_arena: *const Arena, a: f64, b: f64) -> f64 {
    a % b
}

/// Index of the largest (flag 1) or smallest (flag 0) element as an
/// optional; NaN never replaces a number and the first of equals wins.
///
/// # Safety
///
/// `list` is a live runtime list of integers or floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_arg_extremum(
    arena: *const Arena,
    list: *const List,
    want_max: i32,
) -> *const Present {
    let items = &unsafe { list_ref(list) }.items;
    let mut winner: Option<usize> = None;
    for (index, &(tag, bits)) in items.iter().enumerate() {
        let Some(best) = winner else {
            winner = Some(index);
            continue;
        };
        let (best_tag, best_bits) = items[best];
        let replaces = if tag == TAG_U64 && best_tag == TAG_U64 {
            let ordering = bits.cast_unsigned().cmp(&best_bits.cast_unsigned());
            if want_max != 0 {
                ordering.is_gt()
            } else {
                ordering.is_lt()
            }
        } else if tag == 0 && best_tag == 0 {
            if want_max != 0 {
                bits > best_bits
            } else {
                bits < best_bits
            }
        } else if is_float_tag(tag) && is_float_tag(best_tag) {
            let best = f64::from_bits(u64::from_ne_bytes(best_bits.to_ne_bytes()));
            let value = f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes()));
            if best.is_nan() {
                !value.is_nan()
            } else if value.is_nan() {
                false
            } else if want_max != 0 {
                value > best
            } else {
                value < best
            }
        } else {
            exact_trap(trap_text::ARGMAX_TYPE_MISMATCH);
        };
        if replaces {
            winner = Some(index);
        }
    }
    match winner {
        Some(index) => arena.put(Present {
            tag: 0,
            bits: i64::try_from(index).unwrap_or(0),
        }),
        None => std::ptr::null(),
    }
}

/// The exact integer `≈`: `10^9 · |a − b| ≤ max(|a|, |b|)`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_approx_int(_arena: *const Arena, left: i64, right: i64) -> i8 {
    let (x, y) = (i128::from(left), i128::from(right));
    i8::from(1_000_000_000 * (x - y).abs() <= x.abs().max(y.abs()))
}

/// A list into a new set; equal elements collapse to the first.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_to_set(
    arena: *const Arena,
    list: *const List,
) -> *mut Map {
    let mut set = Map {
        set: true,
        ledger: false,
        entries: ArenaBuf::new(),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    };
    for &(tag, bits) in &unsafe { list_ref(list) }.items {
        let hash = map_key_hash(tag, bits);
        if map_find_hashed(&set, hash, tag, bits).is_none() {
            let position = set.entries.len();
            set.entries.push(arena, (tag, bits, 0, 0));
            map_index_insert(arena, &mut set, hash, position);
        }
    }
    arena.put(set)
}

/// A copy of a list whose elements keep their bits under a new tag.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_retag(
    arena: *const Arena,
    list: *const List,
    tag: i32,
) -> *mut List {
    list_new_from(
        arena,
        &unsafe { list_ref(list) }
            .items
            .iter()
            .map(|&(_, bits)| (tag, bits))
            .collect::<Vec<(i32, i64)>>(),
    )
}

/// A scalar read from a list of bytes; see the generator's `LIST_READ_SCALAR`.
///
/// # Safety
///
/// `list` is a live runtime list.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)] // the scalar crosses as its raw bit pattern
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_read_scalar(
    _arena: *const Arena,
    list: *const List,
    width: i32,
    flags: i32,
) -> i64 {
    let width = usize::try_from(width).unwrap_or(0).min(8);
    let items = &unsafe { list_ref(list) }.items;
    let mut bytes = [0_u8; 8];
    for (slot, &(_, bits)) in bytes.iter_mut().zip(items.iter()).take(width) {
        *slot = bits as u8;
    }
    let mut pattern = 0_u64;
    if flags & 1 != 0 {
        for &byte in &bytes[..width] {
            pattern = (pattern << 8) | u64::from(byte);
        }
    } else {
        for (index, &byte) in bytes[..width].iter().enumerate() {
            pattern |= u64::from(byte) << (8 * index);
        }
    }
    if flags & 4 != 0 {
        let bits = if width == 4 {
            f32_pattern_to_carrier_bits(pattern as u32)
        } else {
            pattern
        };
        return bits as i64;
    }
    if flags & 2 != 0 && width < 8 {
        let shift = 64 - 8 * width as u32;
        return ((pattern << shift) as i64) >> shift;
    }
    pattern as i64
}

/// A scalar written as bytes in the byte order of a flag; see the generator's
/// `SCALAR_BYTES`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // the scalar crosses as its raw bit pattern
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_scalar_bytes(
    arena: *const Arena,
    bits: i64,
    width: i32,
    flags: i32,
) -> *mut List {
    let width = usize::try_from(width).unwrap_or(0).min(8);
    let pattern = if flags & 4 != 0 && width == 4 {
        u64::from(carrier_bits_to_f32_pattern(bits as u64))
    } else {
        bits as u64
    };
    let bytes = if flags & 1 != 0 {
        pattern.to_be_bytes()[8 - width..].to_vec()
    } else {
        pattern.to_le_bytes()[..width].to_vec()
    };
    list_new_from(
        arena,
        &bytes
            .into_iter()
            .map(|byte| (TAG_BITS, i64::from(byte)))
            .collect::<Vec<(i32, i64)>>(),
    )
}

/// Round a nonnegative significand right to the nearest integer, ties to even.
fn round_shift_right_even(value: u64, shift: u32) -> u64 {
    let retained = value >> shift;
    let remainder_mask = (1_u64 << shift) - 1;
    let remainder = value & remainder_mask;
    let halfway = 1_u64 << (shift - 1);
    retained + u64::from(remainder > halfway || (remainder == halfway && retained & 1 != 0))
}

fn f64_to_f32_bits(value: f64) -> u32 {
    let bits = value.to_bits();
    let sign = if bits >> 63 == 0 { 0 } else { 0x8000_0000 };
    let exponent_bits = (bits >> 52) & 0x7ff;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    if exponent_bits == 0x7ff {
        let payload = u32::try_from(fraction >> 29).unwrap_or_default();
        return sign
            | if fraction == 0 {
                0x7f80_0000
            } else {
                0x7fc0_0000 | payload
            };
    }
    if exponent_bits == 0 {
        // Every binary64 subnormal is too small to reach even half a binary32 subnormal.
        return sign;
    }

    let mut exponent = i64::from(u32::try_from(exponent_bits).unwrap_or_default()) - 1023;
    let significand = (1_u64 << 52) | fraction;
    if exponent >= -126 {
        let mut rounded = round_shift_right_even(significand, 29);
        if rounded == 1_u64 << 24 {
            rounded >>= 1;
            exponent += 1;
        }
        if exponent > 127 {
            return sign | 0x7f80_0000;
        }
        let encoded_exponent = u32::try_from(exponent + 127).unwrap_or_default() << 23;
        let encoded_fraction = u32::try_from(rounded - (1_u64 << 23)).unwrap_or_default();
        sign | encoded_exponent | encoded_fraction
    } else if exponent < -150 {
        sign
    } else {
        let shift = u32::try_from(-(exponent + 97)).unwrap_or_default();
        let rounded = round_shift_right_even(significand, shift);
        sign | u32::try_from(rounded).unwrap_or_default()
    }
}

/// Convert a signed integer to its nearest-even binary64 representation.
fn i64_to_f64(value: i64) -> f64 {
    let sign = u64::from(value.is_negative()) << 63;
    let magnitude = value.unsigned_abs();
    if magnitude == 0 {
        return f64::from_bits(sign);
    }

    let mut exponent = magnitude.ilog2();
    let mut significand = if exponent > 52 {
        round_shift_right_even(magnitude, exponent - 52)
    } else {
        magnitude << (52 - exponent)
    };
    if significand == 1_u64 << 53 {
        significand >>= 1;
        exponent += 1;
    }

    let encoded_exponent = u64::from(exponent + 1023) << 52;
    let fraction = significand & 0x000f_ffff_ffff_ffff;
    f64::from_bits(sign | encoded_exponent | fraction)
}

/// Every element of a list written as its own bytes; see the generator's `LIST_ENCODE_BYTES`.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_encode_bytes(
    arena: *const Arena,
    list: *const List,
    width: i32,
    flags: i32,
) -> *mut List {
    let width = usize::try_from(width).unwrap_or(0).min(8);
    let mut out: Vec<(i32, i64)> = Vec::new();
    for &(_, bits) in &unsafe { list_ref(list) }.items {
        let pattern = if flags & 4 != 0 && width == 4 {
            u64::from(carrier_bits_to_f32_pattern(bits.cast_unsigned()))
        } else {
            bits.cast_unsigned()
        };
        let bytes = if flags & 1 != 0 {
            pattern.to_be_bytes()[8 - width..].to_vec()
        } else {
            pattern.to_le_bytes()[..width].to_vec()
        };
        for byte in bytes {
            out.push((TAG_BITS, i64::from(byte)));
        }
    }
    list_new_from(arena, &out)
}

/// The `(start, end, inclusive)` of an integer interval; an optional fourth cell is its stride.
///
/// # Safety
///
/// `handle` is a live interval: a list of two integers, a flag, and optionally a positive stride.
unsafe fn interval_parts(handle: *const List) -> (i64, i64, bool) {
    let items = &unsafe { list_ref(handle) }.items;
    (items[0].1, items[1].1, items[2].1 != 0)
}

/// The positive stride of an integer interval, defaulting to one for an ordinary range.
///
/// # Safety
///
/// `handle` is a live interval.
unsafe fn interval_stride(handle: *const List) -> i64 {
    let items = &unsafe { list_ref(handle) }.items;
    match items.get(3) {
        None => 1,
        Some((TAG_INT, stride)) if stride > 0 => stride,
        Some(_) => exact_trap(trap_text::INTERVAL_STEP),
    }
}

fn interval_list(arena: *const Arena, start: i64, end: i64, inclusive: bool) -> *mut List {
    list_new_from(
        arena,
        &[
            (TAG_INT, start),
            (TAG_INT, end),
            (TAG_BOOL, i64::from(inclusive)),
        ],
    )
}

fn interval_box(arena: *const Arena, start: i64, end: i64, inclusive: bool) -> *const Present {
    let list = interval_list(arena, start, end, inclusive);
    __faber_clif_v1_opt_some(arena, TAG_LIST, list as i64)
}

/// Intersection (mode 0), union (mode 1), or range-to-range clamp (mode 2) of
/// two integer intervals, boxed as an optional; null when empty or disjoint.
///
/// # Safety
///
/// Both handles are live intervals.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_interval_combine(
    arena: *const Arena,
    mode: i32,
    left: *const List,
    right: *const List,
) -> *const Present {
    let (left_start, left_end, left_inclusive) = unsafe { interval_parts(left) };
    let (right_start, right_end, right_inclusive) = unsafe { interval_parts(right) };
    if mode == 2 {
        let a_empty = !left_inclusive && left_start == left_end;
        let b_empty = !right_inclusive && right_start == right_end;
        if a_empty || b_empty {
            return std::ptr::null();
        }
        let a_asc = left_start <= left_end;
        let (a_raw_lo, a_raw_hi) = if a_asc {
            (left_start, left_end)
        } else {
            (left_end, left_start)
        };
        let a_lo = if !left_inclusive && !a_asc {
            a_raw_lo.saturating_add(1)
        } else {
            a_raw_lo
        };
        let a_hi = if !left_inclusive && a_asc {
            a_raw_hi.saturating_sub(1)
        } else {
            a_raw_hi
        };

        let b_asc = right_start <= right_end;
        let (b_raw_lo, b_raw_hi) = if b_asc {
            (right_start, right_end)
        } else {
            (right_end, right_start)
        };
        let b_lo = if !right_inclusive && !b_asc {
            b_raw_lo.saturating_add(1)
        } else {
            b_raw_lo
        };
        let b_hi = if !right_inclusive && b_asc {
            b_raw_hi.saturating_sub(1)
        } else {
            b_raw_hi
        };

        let lo = a_lo.max(b_lo);
        let hi = a_hi.min(b_hi);
        if lo > hi {
            return std::ptr::null();
        }
        let (start, end, inc) = if a_asc {
            if !right_inclusive && hi < i64::MAX {
                (lo, hi + 1, false)
            } else {
                (lo, hi, true)
            }
        } else if !right_inclusive && lo > i64::MIN {
            (hi, lo - 1, false)
        } else {
            (hi, lo, true)
        };
        let target_stride = if unsafe { list_ref(right) }.items.len() > 3 {
            Some(unsafe { interval_stride(right) })
        } else {
            None
        };
        if let Some(stride) = target_stride {
            let list = list_new_from(
                arena,
                &[
                    (TAG_INT, start),
                    (TAG_INT, end),
                    (TAG_BOOL, i64::from(inc)),
                    (TAG_INT, stride),
                ],
            );
            return __faber_clif_v1_opt_some(arena, TAG_LIST, list as i64);
        }
        return interval_box(arena, start, end, inc);
    }
    if mode == 0 {
        let start = left_start.max(right_start);
        let (end, inclusive) = match left_end.cmp(&right_end) {
            std::cmp::Ordering::Less => (left_end, left_inclusive),
            std::cmp::Ordering::Greater => (right_end, right_inclusive),
            std::cmp::Ordering::Equal => (left_end, left_inclusive && right_inclusive),
        };
        if start < end || (inclusive && start == end) {
            interval_box(arena, start, end, inclusive)
        } else {
            std::ptr::null()
        }
    } else {
        let (first, second) = if left_start <= right_start {
            (
                (left_start, left_end, left_inclusive),
                (right_start, right_end, right_inclusive),
            )
        } else {
            (
                (right_start, right_end, right_inclusive),
                (left_start, left_end, left_inclusive),
            )
        };
        if second.0 > first.1 {
            return std::ptr::null();
        }
        let (end, inclusive) = match second.1.cmp(&first.1) {
            std::cmp::Ordering::Greater => (second.1, second.2),
            std::cmp::Ordering::Less => (first.1, first.2),
            std::cmp::Ordering::Equal => (first.1, first.2 || second.2),
        };
        interval_box(arena, first.0, end, inclusive)
    }
}

/// Length (mode 0), membership (mode 1) or clamping (mode 2) against an
/// integer interval.
///
/// # Safety
///
/// `interval` is a live interval.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_interval_query(
    _arena: *const Arena,
    mode: i32,
    interval: *const List,
    value: i64,
) -> i64 {
    let (start, end, inclusive) = unsafe { interval_parts(interval) };
    let stride = unsafe { interval_stride(interval) };
    match mode {
        0 => {
            let distance = (i128::from(end) - i128::from(start)).unsigned_abs();
            let stride = u128::try_from(stride).unwrap_or(1);
            let count = if inclusive {
                distance / stride + 1
            } else {
                distance.div_ceil(stride)
            };
            i64::try_from(count).unwrap_or(i64::MAX)
        }
        1 => {
            let in_bounds = if start <= end {
                value >= start && if inclusive { value <= end } else { value < end }
            } else {
                value <= start && if inclusive { value >= end } else { value > end }
            };
            let offset = i128::from(value) - i128::from(start);
            i64::from(in_bounds && offset.rem_euclid(i128::from(stride)) == 0)
        }
        _ => {
            if !inclusive && start == end {
                return value;
            }
            let ascending = start <= end;
            let (lo, hi) = if ascending {
                (start, end)
            } else {
                (end, start)
            };
            let lo_valid = if !inclusive && !ascending {
                lo.saturating_add(1)
            } else {
                lo
            };
            let hi_valid = if !inclusive && ascending {
                hi.saturating_sub(1)
            } else {
                hi
            };
            value.clamp(lo_valid, hi_valid)
        }
    }
}

/// The integers of an interval, in order.
///
/// # Safety
///
/// `interval` is a live interval.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_interval_materialize(
    arena: *const Arena,
    interval: *const List,
) -> *mut List {
    let (start, end, inclusive) = unsafe { interval_parts(interval) };
    let stride = unsafe { interval_stride(interval) };
    let distance = (i128::from(end) - i128::from(start)).unsigned_abs();
    let stride_u = u128::try_from(stride).unwrap_or(1);
    let count = if inclusive {
        distance / stride_u + 1
    } else {
        distance.div_ceil(stride_u)
    };
    let mut items = Vec::new();
    let ascending = start <= end;
    let mut current = start;
    for index in 0..count {
        items.push((TAG_INT, current));
        if index + 1 == count {
            break;
        }
        current = if ascending {
            current.checked_add(stride)
        } else {
            current.checked_sub(stride)
        }
        .unwrap_or_else(|| exact_trap(trap_text::INTERVAL_MATERIALIZATION_OVERFLOW));
    }
    list_new_from(arena, &items)
}

/// A copy of the range of a text (in characters) an interval names; a range
/// that does not lie fully inside the text ends the run.
///
/// # Safety
///
/// `text` is a well-formed text handle and `interval` a live interval.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_range(
    arena: *const Arena,
    text: *const u8,
    interval: *const List,
) -> *const u8 {
    let (start, end, inclusive) = unsafe { interval_parts(interval) };
    let stride = usize::try_from(unsafe { interval_stride(interval) }).unwrap_or(usize::MAX);
    window_trap_if_negative(start, end);
    let text = text_str(unsafe { text_bytes(text) });
    let chars: Vec<char> = text.chars().collect();
    let (start, end) = (i128::from(start), i128::from(end) + i128::from(inclusive));
    match window_inside(start, end, chars.len()) {
        Some((start, end)) => {
            let window: String = chars[start..end].iter().step_by(stride).collect();
            text_new(arena, window.as_bytes())
        }
        None => exit_contract_trap(
            Trap::TextWindowOutOfBounds {
                start,
                end,
                len: chars.len(),
            },
            TrapKind::ProgramLogic,
        ),
    }
}

/// A copy of the range of a list an interval names; a range that does not lie
/// fully inside the list ends the run.
///
/// # Safety
///
/// `list` is a live list and `interval` a live interval.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_range(
    arena: *const Arena,
    list: *const List,
    interval: *const List,
) -> *mut List {
    let (start, end, inclusive) = unsafe { interval_parts(interval) };
    let stride = usize::try_from(unsafe { interval_stride(interval) }).unwrap_or(usize::MAX);
    window_trap_if_negative(start, end);
    let items = &unsafe { list_ref(list) }.items;
    let (start, end) = (i128::from(start), i128::from(end) + i128::from(inclusive));
    match window_inside(start, end, items.len()) {
        Some((start, end)) => {
            let selected: Vec<_> = items[start..end].iter().step_by(stride).copied().collect();
            list_new_from(arena, &selected)
        }
        None => exit_contract_trap(
            Trap::ListWindowOutOfBounds {
                start,
                end,
                len: items.len(),
            },
            TrapKind::ProgramLogic,
        ),
    }
}

/// A list regrouped at another element width through its byte string; null
/// when the bytes do not divide into whole target elements.
///
/// # Safety
///
/// `list` is a live runtime list.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)] // the regrouped elements cross as their raw bit patterns
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_rewidth(
    arena: *const Arena,
    list: *const List,
    from: i32,
    to: i32,
    flags: i32,
) -> *mut List {
    let (from, to) = (
        usize::try_from(from / 8).unwrap_or(1),
        usize::try_from(to / 8).unwrap_or(1),
    );
    let big = flags & 1 != 0;
    let kind = (flags >> 1) & 3;
    let items = &unsafe { list_ref(list) }.items;
    let mut bytes = Vec::with_capacity(items.len() * from);
    for &(_, bits) in items {
        let pattern = bits as u64;
        if big {
            bytes.extend_from_slice(&pattern.to_be_bytes()[8 - from..]);
        } else {
            bytes.extend_from_slice(&pattern.to_le_bytes()[..from]);
        }
    }
    if bytes.len() % to != 0 {
        return std::ptr::null_mut();
    }
    let raw_tag = TAG_BITS + i32::try_from(to.trailing_zeros()).unwrap_or(0);
    let out: Vec<(i32, i64)> = bytes
        .chunks_exact(to)
        .map(|chunk| {
            let mut pattern = 0_u64;
            if big {
                for &byte in chunk {
                    pattern = (pattern << 8) | u64::from(byte);
                }
            } else {
                for (index, &byte) in chunk.iter().enumerate() {
                    pattern |= u64::from(byte) << (8 * index);
                }
            }
            let shift = 64 - 8 * u32::try_from(to).unwrap_or(8);
            match kind {
                3 if to == 4 => (
                    TAG_FLOAT32,
                    f32_pattern_to_carrier_bits(pattern as u32) as i64,
                ),
                3 => (TAG_FLOAT, pattern as i64),
                2 => (TAG_INT, ((pattern << shift) as i64) >> shift),
                1 if to == 8 => (TAG_U64, pattern as i64),
                1 => (TAG_INT, pattern as i64),
                _ => (raw_tag, pattern as i64),
            }
        })
        .collect();
    list_new_from(arena, &out)
}

/// A non-negative integer as fixed-width, zero-padded, lowercase digits in
/// radix 2, 8 or 16; null when it is negative or wider than `width`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_text_pack(
    arena: *const Arena,
    value: i64,
    width: i64,
    radix: i32,
) -> *const u8 {
    let Ok(magnitude) = u64::try_from(value) else {
        return std::ptr::null();
    };
    let digits = match radix {
        16 => format!("{magnitude:x}"),
        2 => format!("{magnitude:b}"),
        8 => format!("{magnitude:o}"),
        _ => return std::ptr::null(),
    };
    let width = usize::try_from(width).unwrap_or(0);
    if digits.len() > width {
        return std::ptr::null();
    }
    text_new(arena, format!("{digits:0>width$}").as_bytes())
}

/// Text to a list of UTF-8, UTF-16 or UTF-32 units tagged as raw bits.
///
/// # Safety
///
/// `text` is a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_text_encode(
    arena: *const Arena,
    text: *const u8,
    width: i32,
) -> *mut List {
    let source = text_str(unsafe { text_bytes(text) });
    let (tag, units): (i32, Vec<i64>) = match width {
        8 => (TAG_BITS, source.bytes().map(i64::from).collect()),
        16 => (TAG_BITS + 1, source.encode_utf16().map(i64::from).collect()),
        _ => (
            TAG_BITS + 2,
            source.chars().map(|ch| i64::from(u32::from(ch))).collect(),
        ),
    };
    list_new_from(
        arena,
        &units
            .into_iter()
            .map(|unit| (tag, unit))
            .collect::<Vec<(i32, i64)>>(),
    )
}

/// A list of unit patterns to text; null when the list does not decode.
///
/// # Safety
///
/// `list` is a live runtime list of raw-bits elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_decode(
    arena: *const Arena,
    list: *const List,
    mode: i32,
) -> *const u8 {
    // A unit keeps only its code-unit width, as the runner reads it: a cell holding a wider
    // integer (a bounded literal read as a byte list keeps its integer cells) decodes by its
    // low bits.
    let width_mask: u64 = match mode {
        8 | 1 => 0xff,
        16 => 0xffff,
        _ => 0xffff_ffff,
    };
    let units: Vec<u64> = unsafe { list_ref(list) }
        .items
        .iter()
        .map(|&(_, bits)| u64::from_ne_bytes(bits.to_ne_bytes()) & width_mask)
        .collect();
    let decoded: Option<String> = match mode {
        8 | 1 => units
            .iter()
            .map(|unit| u8::try_from(*unit).ok())
            .collect::<Option<Vec<_>>>()
            .and_then(|bytes| {
                if mode == 1 && !bytes.is_ascii() {
                    None
                } else {
                    String::from_utf8(bytes).ok()
                }
            }),
        16 => units
            .iter()
            .map(|unit| u16::try_from(*unit).ok())
            .collect::<Option<Vec<_>>>()
            .and_then(|words| String::from_utf16(&words).ok()),
        _ => units
            .iter()
            .map(|unit| u32::try_from(*unit).ok().and_then(char::from_u32))
            .collect::<Option<String>>(),
    };
    decoded.map_or(std::ptr::null(), |text| text_new(arena, text.as_bytes()))
}

/// Whether a boxed payload carries `tag`; null (a none) never does.
///
/// # Safety
///
/// `handle` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_union_has_tag(
    _arena: *const Arena,
    handle: *const Present,
    tag: i32,
) -> i8 {
    i8::from(unsafe { handle.as_ref() }.is_some_and(|present| present.tag == tag))
}

/// Whether a record is a `genus` instance (`variant` zero) or a `discretio`
/// variant (`variant` nonzero) named `name`.
///
/// # Safety
///
/// `record` is a live runtime record; `name` is a text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_record_is_named(
    _arena: *const Arena,
    record: *const Record,
    name: *const u8,
    variant: i32,
) -> i8 {
    let record = unsafe { &*record };
    i8::from(
        record.variant == (variant != 0) && unsafe { text_bytes(record.name) == text_bytes(name) },
    )
}

/// Whether a boxed payload is a `genus` instance named `name`.
///
/// # Safety
///
/// `handle` is null or a live boxed payload; `name` is a text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_union_is_struct(
    _arena: *const Arena,
    handle: *const Present,
    name: *const u8,
) -> i8 {
    let Some(present) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    if present.tag != TAG_STRUCT {
        return 0;
    }
    let record = unsafe { &*(present.bits as *const Record) };
    i8::from(!record.variant && unsafe { text_bytes(record.name) == text_bytes(name) })
}

/// A list or map element as an open-data element: a box of its tagged payload,
/// with nested lists and maps boxed the same way. An element with no open-data
/// form ends the run.
fn box_open_element(arena: *const Arena, tag: i32, bits: i64) -> (i32, i64) {
    let payload = match tag {
        TAG_OPT => return (tag, bits),
        // An instant carrier boxes as its own tag, the same present `ins_box` builds.
        TAG_INT | TAG_FLOAT | TAG_FLOAT32 | TAG_BOOL | TAG_TEXT | TAG_CHAR | TAG_INS
        | TAG_STRUCT | TAG_TENSOR_VALUE | TAG_WORDS | TAG_COMPLEX => (tag, bits),
        TAG_INF => match unsafe { inf::as_i64(bits as *const u8) } {
            Some(integer) => (TAG_INT, integer),
            None => (TAG_INF, bits),
        },
        TAG_LIST | TAG_TUPLE => {
            let list = unsafe { list_ref(bits as *const List) };
            let items: Vec<(i32, i64)> = list
                .items
                .iter()
                .map(|&(tag, bits)| {
                    // A typed `lista<b8>` boxes each byte as a numerus, like the runner.
                    // Keep scalar bits boxing unchanged; only list elements use this rule.
                    let tag = if tag == TAG_BITS { TAG_INT } else { tag };
                    box_open_element(arena, tag, bits)
                })
                .collect();
            (tag, list_new_from(arena, &items) as i64)
        }
        TAG_MAP | TAG_LEDGER => {
            let map = unsafe { &*(bits as *const Map) };
            // Match the runner's `Value::Map`: entries carry their values
            // directly, not as an optional/open-data box. Map projection
            // reads these raw tags for both dynamically boxed and host-reply
            // maps; boxing only this producer made nested values unreadable.
            let entries = map.entries.as_slice().to_vec();
            (
                tag,
                arena.put(Map {
                    set: map.set,
                    ledger: map.ledger,
                    entries: ArenaBuf::from_slice(arena, &entries),
                    slots: ArenaBuf::new(),
                    index_mask: 0,
                    indexed_len: 0,
                }) as i64,
            )
        }
        _ => exact_trap(trap_text::OPEN_DATA_UNAVAILABLE),
    };
    let boxed = arena.put(Present {
        tag: payload.0,
        bits: payload.1,
    });
    (TAG_OPT, boxed as i64)
}

/// A list or map as open data: a box whose elements are open-data boxes.
///
/// # Safety
///
/// `bits` is a live runtime list (tag `TAG_LIST`) or map (tag `TAG_MAP`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_box(
    arena: *const Arena,
    tag: i32,
    bits: i64,
) -> *const Present {
    let (_, boxed) = box_open_element(arena, tag, bits);
    boxed as *const Present
}

/// An open-data list as a fresh list sharing its element cells, or null when the box is absent
/// or holds another payload. This is the `valor ↦ lista<valor>` extraction: the result is its
/// own list, so growing it never changes the document it came from.
///
/// # Safety
///
/// `handle` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_list(
    arena: *const Arena,
    handle: *const Present,
) -> *mut List {
    match unsafe { handle.as_ref() } {
        Some(present) if present.tag == TAG_LIST || present.tag == TAG_TUPLE => {
            let items: Vec<(i32, i64)> = unsafe { list_ref(present.bits as *const List) }
                .items
                .iter()
                .copied()
                .collect();
            list_new_from(arena, &items)
        }
        _ => std::ptr::null_mut(),
    }
}

/// Convert a map's entries to the requested scalar key/value tags, unboxing dynamic cells.
/// A failed root or entry kind returns null without changing the source map.
///
/// # Safety
///
/// `handle` is null or a live runtime map.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_map_convert(
    arena: *const Arena,
    handle: *const Map,
    key_target: i32,
    value_target: i32,
) -> *mut Map {
    let Some(source) = (unsafe { handle.as_ref() }).filter(|source| !source.set) else {
        return std::ptr::null_mut();
    };
    let mut entries = Vec::with_capacity(source.entries.len());
    for &(mut key_tag, mut key_bits, mut value_tag, mut value_bits) in &source.entries {
        if key_tag == TAG_OPT {
            let Some(inner) = (unsafe { (key_bits as *const Present).as_ref() }) else {
                return std::ptr::null_mut();
            };
            key_tag = inner.tag;
            key_bits = inner.bits;
        }
        if value_tag == TAG_OPT {
            match unsafe { (value_bits as *const Present).as_ref() } {
                Some(inner) => {
                    value_tag = inner.tag;
                    value_bits = inner.bits;
                }
                None if value_target == TAG_OPT => {}
                None => return std::ptr::null_mut(),
            }
        }
        if key_tag != key_target {
            return std::ptr::null_mut();
        }
        let converted = match value_target {
            // Open-data maps retain heterogeneous payload tags, including absent values.
            // Map projection boxes these raw cells when they are read as `valor`.
            TAG_OPT => Some((value_tag, value_bits)),
            TAG_FLOAT if value_tag == TAG_INT => {
                Some((TAG_FLOAT, (value_bits as f64).to_bits().cast_signed()))
            }
            TAG_FLOAT if value_tag == TAG_FLOAT || value_tag == TAG_FLOAT32 => {
                Some((TAG_FLOAT, value_bits))
            }
            TAG_FLOAT32 if value_tag == TAG_INT => Some((
                TAG_FLOAT32,
                f64::from(value_bits as f64 as f32).to_bits().cast_signed(),
            )),
            TAG_FLOAT32 if value_tag == TAG_FLOAT || value_tag == TAG_FLOAT32 => Some((
                TAG_FLOAT32,
                f64::from(f64::from_bits(value_bits.cast_unsigned()) as f32)
                    .to_bits()
                    .cast_signed(),
            )),
            tag if tag == value_tag => Some((value_tag, value_bits)),
            _ => None,
        };
        let Some((value_tag, value_bits)) = converted else {
            return std::ptr::null_mut();
        };
        entries.push((key_tag, key_bits, value_tag, value_bits));
    }
    arena.put(Map {
        set: false,
        ledger: false,
        entries: ArenaBuf::from_slice(arena, &entries),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    })
}

/// Convert every element in an open-data list to one target payload kind. `name` is required for
/// a struct target and ignored for scalar targets; any absent, wrong-kind, or wrong-name element
/// makes the whole conversion fail.
///
/// # Safety
///
/// `handle` is null or a live boxed payload; `name` is null or a text handle.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_list_convert(
    arena: *const Arena,
    handle: *const Present,
    target: i32,
    name: *const u8,
) -> *mut List {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_LIST)
    else {
        return std::ptr::null_mut();
    };
    let source = unsafe { list_ref(present.bits as *const List) };
    let mut items = Vec::with_capacity(source.items.len());
    for &(mut tag, mut bits) in &source.items {
        if tag == TAG_OPT {
            let Some(inner) = (unsafe { (bits as *const Present).as_ref() }) else {
                return std::ptr::null_mut();
            };
            tag = inner.tag;
            bits = inner.bits;
        }
        let converted = match target {
            TAG_INT if tag == TAG_INT => Some(bits),
            TAG_FLOAT if tag == TAG_FLOAT || tag == TAG_FLOAT32 => Some(bits),
            TAG_FLOAT if tag == TAG_INT => Some((bits as f64).to_bits().cast_signed()),
            TAG_FLOAT32 if tag == TAG_FLOAT || tag == TAG_FLOAT32 => Some(
                f64::from(f64::from_bits(bits.cast_unsigned()) as f32)
                    .to_bits()
                    .cast_signed(),
            ),
            TAG_FLOAT32 if tag == TAG_INT => {
                Some(f64::from(bits as f64 as f32).to_bits().cast_signed())
            }
            TAG_BOOL if tag == TAG_BOOL => Some(bits),
            TAG_TEXT if tag == TAG_TEXT => Some(bits),
            TAG_CHAR if tag == TAG_CHAR => Some(bits),
            TAG_STRUCT if tag == TAG_STRUCT && !name.is_null() => {
                let record = unsafe { &*(bits as *const Record) };
                (unsafe { text_bytes(record.name) == text_bytes(name) } && !record.variant)
                    .then_some(bits)
            }
            _ => None,
        };
        let Some(bits) = converted else {
            return std::ptr::null_mut();
        };
        let item_tag = if target == TAG_FLOAT32 {
            TAG_FLOAT32
        } else {
            target
        };
        items.push((item_tag, bits));
    }
    list_new_from(arena, &items)
}

/// An open-data list of byte values as a fresh `b8` list, or null when the box is absent, holds
/// another payload, or has an element that is not an integer or bit pattern in `0..=255`. This
/// is the `valor ↦ list<b8>` extraction: the elements are open-data boxes or raw cells, and each
/// is read by value, so the result is its own list.
///
/// # Safety
///
/// `handle` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_bytes(
    arena: *const Arena,
    handle: *const Present,
) -> *mut List {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_LIST)
    else {
        return std::ptr::null_mut();
    };
    let mut bytes = Vec::new();
    let list = unsafe { list_ref(present.bits as *const List) };
    for &(tag, bits) in &list.items {
        let (tag, bits) = match tag {
            TAG_OPT => match unsafe { (bits as *const Present).as_ref() } {
                Some(inner) => (inner.tag, inner.bits),
                None => return std::ptr::null_mut(),
            },
            tag => (tag, bits),
        };
        let pattern = match tag {
            TAG_INT => u64::try_from(bits).ok(),
            TAG_U64 => Some(u64::from_ne_bytes(bits.to_ne_bytes())),
            tag if (TAG_BITS..TAG_LIST).contains(&tag) => Some(bits.cast_unsigned()),
            _ => None,
        };
        match pattern.and_then(|pattern| u8::try_from(pattern).ok()) {
            Some(byte) => bytes.push((TAG_BITS, i64::from(byte))),
            None => return std::ptr::null_mut(),
        }
    }
    list_new_from(arena, &bytes)
}

/// An open-data list as a fresh list of one element kind, or null when the box is absent, holds
/// another payload, or has an element of another kind. `kind` selects integer, float, boolean,
/// text, or nested list/genus values (0 through 4). The result owns a fresh list of its cells.
///
/// # Safety
///
/// `handle` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_scalar_list(
    arena: *const Arena,
    handle: *const Present,
    kind: i32,
) -> *mut List {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_LIST)
    else {
        return std::ptr::null_mut();
    };
    scalar_list_from(
        arena,
        unsafe { list_ref(present.bits as *const List) },
        kind,
    )
}

/// A scalar integer stored directly or inside an open-data box.
///
/// # Safety
///
/// When `tag` is `TAG_OPT`, `bits` is null or a live `Present` handle.
unsafe fn dynamic_integer(tag: i32, bits: i64) -> Option<i64> {
    match tag {
        TAG_INT => Some(bits),
        TAG_OPT => unsafe { (bits as *const Present).as_ref() }
            .filter(|present| present.tag == TAG_INT)
            .map(|present| present.bits),
        _ => None,
    }
}

/// Convert boxed integers in a list and use the entire fallback list on mismatch.
///
/// # Safety
///
/// Both handles are live runtime lists.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_list_int_default(
    arena: *const Arena,
    source: *const List,
    fallback: *const List,
) -> *mut List {
    let source = unsafe { list_ref(source) };
    let mut converted = Vec::with_capacity(source.items.len());
    for &(tag, bits) in &source.items {
        let Some(value) = (unsafe { dynamic_integer(tag, bits) }) else {
            return fallback.cast_mut();
        };
        converted.push((TAG_INT, value));
    }
    list_new_from(arena, &converted)
}

/// Convert boxed integers in a map and use the entire fallback map on mismatch.
///
/// # Safety
///
/// Both handles are live runtime maps.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_map_int_default(
    arena: *const Arena,
    source: *const Map,
    fallback: *const Map,
) -> *mut Map {
    let source = unsafe { &*source };
    let mut converted = Map {
        set: false,
        ledger: false,
        entries: ArenaBuf::new(),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    };
    for &(key_tag, key_bits, value_tag, value_bits) in &source.entries {
        let Some(value) = (unsafe { dynamic_integer(value_tag, value_bits) }) else {
            return fallback.cast_mut();
        };
        let position = converted.entries.len();
        converted
            .entries
            .push(arena, (key_tag, key_bits, TAG_INT, value));
        map_index_insert(
            arena,
            &mut converted,
            map_key_hash(key_tag, key_bits),
            position,
        );
    }
    arena.put(converted)
}

/// A single open-data scalar to an element carrier selected by `kind`.
fn dyn_scalar_cell(kind: i32, tag: i32, bits: i64) -> Option<(i32, i64)> {
    match (kind, tag) {
        (0, TAG_INT) => Some((TAG_INT, bits)),
        (0, TAG_U64) => Some((TAG_U64, bits)),
        (1, TAG_INT) => {
            let float = i64_to_f64(bits);
            Some((TAG_FLOAT, float.to_bits().cast_signed()))
        }
        (1, tag) if is_float_tag(tag) => Some((TAG_FLOAT, bits)),
        (2, TAG_BOOL) => Some((TAG_BOOL, bits)),
        (3, TAG_TEXT) => Some((TAG_TEXT, bits)),
        (4, TAG_LIST | TAG_STRUCT) => Some((tag, bits)),
        _ => None,
    }
}

/// Read one list cell as its open-data payload; a missing optional is not a value.
fn dyn_cell(tag: i32, bits: i64) -> Option<(i32, i64)> {
    if tag == TAG_OPT {
        unsafe { (bits as *const Present).as_ref() }.map(|present| (present.tag, present.bits))
    } else {
        Some((tag, bits))
    }
}

/// Build a fresh typed list after unwrapping and validating each dynamic cell.
fn scalar_list_from(arena: *const Arena, list: &List, kind: i32) -> *mut List {
    let mut items = Vec::with_capacity(list.items.len());
    for &(tag, bits) in &list.items {
        let Some(cell) =
            dyn_cell(tag, bits).and_then(|(tag, bits)| dyn_scalar_cell(kind, tag, bits))
        else {
            return std::ptr::null_mut();
        };
        items.push(cell);
    }
    list_new_from(arena, &items)
}

/// Build a fresh typed map after validating its text keys and every dynamic value.
fn scalar_map_from(arena: *const Arena, map: &Map, kind: i32) -> *mut Map {
    if map.set {
        return std::ptr::null_mut();
    }
    let mut entries = Vec::with_capacity(map.entries.len());
    for &(key_tag, key_bits, value_tag, value_bits) in &map.entries {
        if key_tag != TAG_TEXT {
            return std::ptr::null_mut();
        }
        let Some((value_tag, value_bits)) = dyn_cell(value_tag, value_bits)
            .and_then(|(tag, bits)| dyn_scalar_cell(kind, tag, bits))
        else {
            return std::ptr::null_mut();
        };
        entries.push((key_tag, key_bits, value_tag, value_bits));
    }
    arena.put(Map {
        set: false,
        ledger: false,
        entries: ArenaBuf::from_slice(arena, &entries),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    })
}

/// An open-data map of scalar values as a fresh typed map, or null on a key/value mismatch.
///
/// # Safety
///
/// `handle` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_scalar_map(
    arena: *const Arena,
    handle: *const Present,
    kind: i32,
) -> *mut Map {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_MAP)
    else {
        return std::ptr::null_mut();
    };
    scalar_map_from(arena, unsafe { &*(present.bits as *const Map) }, kind)
}

/// Convert a typed list's dynamic cells into a fresh typed list, or null on any mismatch.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_scalar_convert(
    arena: *const Arena,
    list: *const List,
    kind: i32,
) -> *mut List {
    scalar_list_from(arena, unsafe { list_ref(list) }, kind)
}

/// Convert a typed map's dynamic values into a fresh typed map, or null on any mismatch.
///
/// # Safety
///
/// `map` is a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_map_scalar_convert(
    arena: *const Arena,
    map: *const Map,
    kind: i32,
) -> *mut Map {
    scalar_map_from(arena, unsafe { &*map }, kind)
}

/// Unwrap a map's stored open-data cells and optionally widen numeric values to floats.
/// `value_kind` 1 accepts integers and floats, widening integers; other values preserve tags.
///
/// # Safety
///
/// `source` is null or a live runtime map.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_map(
    arena: *const Arena,
    source: *const Map,
    value_kind: i32,
) -> *mut Map {
    let Some(source) = (unsafe { source.as_ref() }) else {
        return std::ptr::null_mut();
    };
    let mut entries = Vec::with_capacity(source.entries.len());
    for &(key_tag, key_bits, value_tag, value_bits) in &source.entries {
        let value = if value_tag == TAG_OPT {
            match unsafe { (value_bits as *const Present).as_ref() } {
                Some(present) => Some((present.tag, present.bits)),
                None => Some((TAG_OPT, 0)),
            }
        } else {
            Some((value_tag, value_bits))
        };
        let Some((value_tag, value_bits)) = value.and_then(|(tag, bits)| {
            if value_kind == 1 {
                dyn_scalar_cell(value_kind, tag, bits)
            } else {
                Some((tag, bits))
            }
        }) else {
            return std::ptr::null_mut();
        };
        entries.push((key_tag, key_bits, value_tag, value_bits));
    }
    arena.put(Map {
        set: source.set,
        ledger: source.ledger,
        entries: ArenaBuf::from_slice(arena, &entries),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    })
}

/// An open-data list of records of one nominal genus, or null on any mismatch.
///
/// # Safety
///
/// `handle` is null or a live open-data box and `name` is a text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_record_list(
    arena: *const Arena,
    handle: *const Present,
    name: *const u8,
) -> *mut List {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_LIST)
    else {
        return std::ptr::null_mut();
    };
    let wanted = unsafe { text_bytes(name) };
    let source = unsafe { list_ref(present.bits as *const List) };
    let mut output = Vec::with_capacity(source.items.len());
    for &(tag, bits) in &source.items {
        let Some((tag, bits)) = dyn_cell(tag, bits) else {
            return std::ptr::null_mut();
        };
        if tag != TAG_STRUCT {
            return std::ptr::null_mut();
        }
        let record = unsafe { &*(bits as *const Record) };
        if record.variant || unsafe { text_bytes(record.name) } != wanted {
            return std::ptr::null_mut();
        }
        output.push((TAG_STRUCT, bits));
    }
    list_new_from(arena, &output)
}

/// Convert a JSON object map into one nominal record using an encoded scalar-field schema.
/// The descriptor rows are kind, two eight-digit hexadecimal byte lengths, field name, JSON key.
#[allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
fn dyn_json_record(
    arena: *const Arena,
    source: *const Map,
    name: *const u8,
    schema: *const u8,
) -> Option<*mut Record> {
    let source = unsafe { source.as_ref() }?;
    if source.set {
        return None;
    }
    let bytes = unsafe { text_bytes(schema) };
    let record = unsafe { __faber_clif_v1_record_new(arena, name, 0) };
    let mut cursor = 0;
    let mut field_index = 0_i64;
    while cursor < bytes.len() {
        let kind = *bytes.get(cursor)?;
        cursor += 1;
        let field_len = usize::from_str_radix(
            std::str::from_utf8(bytes.get(cursor..cursor + 8)?).ok()?,
            16,
        )
        .ok()?;
        cursor += 8;
        let key_len = usize::from_str_radix(
            std::str::from_utf8(bytes.get(cursor..cursor + 8)?).ok()?,
            16,
        )
        .ok()?;
        cursor += 8;
        let field_bytes = bytes.get(cursor..cursor.checked_add(field_len)?)?;
        cursor += field_len;
        let key_bytes = bytes.get(cursor..cursor.checked_add(key_len)?)?;
        cursor += key_len;
        let key = text_new(arena, key_bytes);
        let at = map_find(source, TAG_TEXT, key as i64)?;
        let (_, _, tag, bits) = source.entries[at];
        let (tag, bits) = dyn_cell(tag, bits)?;
        let (tag, bits) = match (kind, tag) {
            (b'i', TAG_INT) => (TAG_INT, bits),
            (b'd', TAG_INT) => (TAG_FLOAT, (bits as f64).to_bits().cast_signed()),
            (b'd', TAG_FLOAT) => (TAG_FLOAT, bits),
            (b'd', TAG_FLOAT32) => {
                let value = f64::from(f64::from_bits(bits.cast_unsigned()) as f32);
                (TAG_FLOAT, value.to_bits().cast_signed())
            }
            (b'f', TAG_INT) => {
                let value = f64::from(bits as f64 as f32);
                (TAG_FLOAT32, value.to_bits().cast_signed())
            }
            (b'f', TAG_FLOAT | TAG_FLOAT32) => {
                let value = f64::from(f64::from_bits(bits.cast_unsigned()) as f32);
                (TAG_FLOAT32, value.to_bits().cast_signed())
            }
            (b'b', TAG_BOOL) => (TAG_BOOL, bits),
            (b's', TAG_TEXT) => (TAG_TEXT, bits),
            _ => return None,
        };
        let field = text_new(arena, field_bytes);
        unsafe {
            __faber_clif_v1_record_set(arena, record, field_index, field, tag, bits);
        }
        field_index = field_index.checked_add(1)?;
    }
    Some(record)
}

/// Convert an open-data list of JSON objects into typed records of one nominal genus.
/// Any absent, non-object, missing-field, wrong-kind or wrong-name row fails the whole list.
///
/// # Safety
///
/// `handle` is null or a live boxed payload; `name` and `schema` are text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_json_record_list(
    arena: *const Arena,
    handle: *const Present,
    name: *const u8,
    schema: *const u8,
) -> *mut List {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_LIST)
    else {
        return std::ptr::null_mut();
    };
    let source = unsafe { list_ref(present.bits as *const List) };
    let mut output = Vec::with_capacity(source.items.len());
    for &(tag, bits) in &source.items {
        let Some((tag, bits)) = dyn_cell(tag, bits) else {
            return std::ptr::null_mut();
        };
        if tag != TAG_MAP {
            return std::ptr::null_mut();
        }
        let Some(record) = dyn_json_record(arena, bits as *const Map, name, schema) else {
            return std::ptr::null_mut();
        };
        output.push((TAG_STRUCT, record as i64));
    }
    list_new_from(arena, &output)
}

/// Convert an open-data map of JSON objects into a typed map of nominal records.
/// Map keys are retained; an invalid object value fails the whole conversion.
///
/// # Safety
///
/// `handle` is null or a live boxed payload; `name` and `schema` are text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_json_record_map(
    arena: *const Arena,
    handle: *const Present,
    name: *const u8,
    schema: *const u8,
) -> *mut Map {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_MAP)
    else {
        return std::ptr::null_mut();
    };
    let source = unsafe { &*(present.bits as *const Map) };
    if source.set {
        return std::ptr::null_mut();
    }
    let mut entries = Vec::with_capacity(source.entries.len());
    for &(key_tag, key_bits, value_tag, value_bits) in &source.entries {
        if key_tag != TAG_TEXT {
            return std::ptr::null_mut();
        }
        let Some((value_tag, value_bits)) = dyn_cell(value_tag, value_bits) else {
            return std::ptr::null_mut();
        };
        if value_tag != TAG_MAP {
            return std::ptr::null_mut();
        }
        let Some(record) = dyn_json_record(arena, value_bits as *const Map, name, schema) else {
            return std::ptr::null_mut();
        };
        entries.push((key_tag, key_bits, TAG_STRUCT, record as i64));
    }
    arena.put(Map {
        set: false,
        ledger: false,
        entries: ArenaBuf::from_slice(arena, &entries),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    })
}

/// An open-data list whose elements are scalar lists, materialized as a list of typed lists.
///
/// # Safety
///
/// `handle` is null or a live open-data box; `kind` selects int, float, bool or text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_nested_scalar_list(
    arena: *const Arena,
    handle: *const Present,
    kind: i32,
) -> *mut List {
    let Some(present) = (unsafe { handle.as_ref() }).filter(|present| present.tag == TAG_LIST)
    else {
        return std::ptr::null_mut();
    };
    let source = unsafe { list_ref(present.bits as *const List) };
    let mut output = Vec::with_capacity(source.items.len());
    for &(tag, bits) in &source.items {
        let Some((tag, bits)) = dyn_cell(tag, bits) else {
            return std::ptr::null_mut();
        };
        if tag != TAG_LIST {
            return std::ptr::null_mut();
        }
        let inner = unsafe { list_ref(bits as *const List) };
        let mut cells = Vec::with_capacity(inner.items.len());
        for &(tag, bits) in &inner.items {
            let Some((tag, bits)) =
                dyn_cell(tag, bits).and_then(|(tag, bits)| dyn_scalar_cell(kind, tag, bits))
            else {
                return std::ptr::null_mut();
            };
            cells.push((tag, bits));
        }
        let list = list_new_from(arena, &cells);
        output.push((TAG_LIST, list as i64));
    }
    list_new_from(arena, &output)
}

/// Whether one open-data cell is a supported, finite json node. A cell is raw (a number, text,
/// list or map payload) or a boxed `TAG_OPT` payload; an absent box is `null`, which is finite.
fn json_cell_is_finite(tag: i32, bits: i64) -> bool {
    match tag {
        TAG_OPT => match unsafe { (bits as *const Present).as_ref() } {
            Some(present) => json_cell_is_finite(present.tag, present.bits),
            None => true,
        },
        tag if is_float_tag(tag) => {
            f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes())).is_finite()
        }
        TAG_LIST | TAG_TUPLE => unsafe { list_ref(bits as *const List) }
            .items
            .iter()
            .all(|&(tag, bits)| json_cell_is_finite(tag, bits)),
        TAG_MAP => {
            let map = unsafe { &*(bits as *const Map) };
            if map.set {
                exact_trap(trap_text::VALUE_OUTSIDE_KERNEL_VALOR_BRIDGE);
            }
            map.entries
                .iter()
                .all(|&(key_tag, _, value_tag, value_bits)| {
                    if key_tag != TAG_TEXT {
                        exact_trap(trap_text::MAP_KEY_NOT_TEXTUS_VALOR);
                    }
                    json_cell_is_finite(value_tag, value_bits)
                })
        }
        _ => true,
    }
}

/// Whether an open-data box is a json document: an object root whose descendants hold only
/// finite numbers. This is the `valor ↦ json` check; it returns 1 for a document and 0 for an
/// absent box, a non-object root or a non-finite number, and never changes the box.
///
/// # Safety
///
/// `handle` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dyn_json(
    _arena: *const Arena,
    handle: *const Present,
) -> i32 {
    match unsafe { handle.as_ref() } {
        Some(present) if present.tag == TAG_MAP => {
            i32::from(json_cell_is_finite(present.tag, present.bits))
        }
        _ => 0,
    }
}

#[cfg(test)]
#[path = "lib_test.rs"]
mod lib_test;

/// Enter one native Faber frame; the runner's limit includes the entry frame.
///
/// # Safety
/// `arena` is the current run's live root arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_call_enter(arena: *const Arena) {
    // SAFETY: caller supplies its live arena, used by one host thread.
    let depth = unsafe { &(*arena).call_depth };
    if depth.get() >= 10_000 {
        exit_trap(
            trap_text::CALL_DEPTH_LIMIT_EXCEEDED,
            radix_runtime_contract::trap::TrapKind::ProgramLogic,
        );
    }
    depth.set(depth.get() + 1);
}

/// Leave a native Faber frame, including a recoverable alternate exit.
///
/// # Safety
/// `arena` is live and this frame has a matching call-enter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_call_leave(arena: *const Arena) {
    // SAFETY: caller supplies its live arena, used by one host thread.
    let depth = unsafe { &(*arena).call_depth };
    depth.set(depth.get() - 1);
}
