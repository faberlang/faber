//! `runtime/clif` — the public host runtime a CLIF-compiled Faber program
//! links (goal `design topic: radix-mir-clif`).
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
mod cli_entry;
pub use arena::Arena;
#[cfg(any(test, feature = "test-counters"))]
pub use arena::ArenaAllocStats;
mod dec;
/// The decimal tensor-cell carrier, which the device bridge applies to flat-list cells.
pub use dec::{__faber_clif_v1_dec_cell, __faber_clif_v1_dec_stored};
mod float_store;
use float_store::format_float_store_g;
mod complex;
mod format_rt;
mod format_spec;
mod inf;
mod rational;
#[allow(dead_code, clippy::all, clippy::pedantic)]
#[path = "../../../crates/handroll/src/rational.rs"]
mod rational_core;
use magnus::{Magnus, MagnusError};
mod ins;
#[allow(dead_code, clippy::all, clippy::pedantic)]
#[path = "../../../crates/handroll/src/magnus.rs"]
mod magnus;
mod pages;
mod param_float;
mod regex_program;
mod regex_rt;
mod wide_limbs;
#[allow(dead_code, clippy::all, clippy::pedantic)]
#[path = "../../../crates/handroll/src/wide_limbs/mod.rs"]
mod wide_limbs_core;
// The `¶` runtime tests stay beside their module but are declared from this
// host file, so `format_spec.rs` itself stays free of test-only `mod`
// declarations: the radix-types parity test includes that file by path (the
// crate-direction law forbids the reverse cargo edge), and would otherwise
// drag these host-only bindings along.
mod bits_words;
#[cfg(test)]
mod format_spec_tests;
mod symbols;
pub(crate) mod tensor;
mod tensor_bytes;
mod tensor_routed;
mod tensor_scaled;
mod tensor_topk;
// The exact float-sum accumulator is shared with the compiler's MIR crate:
// the source is included by path, as the Magnus copy below is, so the
// archive's tensor sums cannot drift from the interpreter's. The file names
// `handroll::Magnus`; the wrapper's own `handroll` module resolves that name
// to the Magnus this crate already includes, keeping the crate-direction law
// (runtime reaches crates/ only via radix-abi / faber-leaf cargo edges).
pub(crate) mod float_sum {
    include!("../../../crates/radix-mir-core/src/float_sum.rs");
    mod handroll {
        pub use crate::magnus::Magnus;
    }
}
pub mod async_timer;
mod producer;
mod promote;
pub mod restricted_startup;
pub mod rt_v1;
pub mod rt_v1_collections;
pub mod rt_v1_containers;
pub mod rt_v1_instans;
pub mod rt_v1_lifecycle;
pub mod rt_v1_numerics;
pub mod rt_v1_pages;
pub mod rt_v1_provider;
pub mod rt_v1_tensor;
pub mod rt_v1_wide;
pub use restricted_startup::{
    RestrictedRunHooks, run_program_restricted, with_run_arena_restricted,
};
// Public so the ABI layer (`crates/radix-mir-clif`) can reach it without an
// export of its own: `-D warnings` treats an unreachable `pub` item in a
// private module as dead code.
pub mod sermo;
pub mod sermo_static;
pub mod services;

pub use rt_v1::*;
pub use symbols::runtime_symbols;

mod dynamic;
mod interval;
mod list;
mod map;
mod numeric;
mod packed_byte_list;
mod text;
mod values;

pub use complex::*;
pub use dynamic::*;
pub use interval::*;
pub use list::*;
pub use map::*;
pub use numeric::*;
pub use packed_byte_list::*;
pub use tensor::{__faber_clif_v1_tensor_create, __faber_clif_v1_tensor_lift};
pub use text::*;
pub use values::*;
pub use wide_limbs::*;

#[allow(unused_imports)]
pub(crate) use crate::list::{list_mut, list_new_from, list_ref};
#[allow(unused_imports)]
pub(crate) use crate::numeric::{PARSE_STATUS, f64_to_f32, f64_to_f32_bits, i64_to_f64, join_wide};
#[allow(unused_imports)]
pub(crate) use crate::text::{text_bytes, text_new, text_str};
#[allow(unused_imports)]
pub(crate) use crate::values::{
    TAG_BITS, TAG_BOOL, TAG_CHAR, TAG_COMPLEX, TAG_DEC, TAG_FLOAT, TAG_FLOAT32, TAG_INF, TAG_INS,
    TAG_INT, TAG_LEDGER, TAG_LIST, TAG_MAP, TAG_MATCH, TAG_OPT, TAG_PACKED_BYTES, TAG_REGEX,
    TAG_STRUCT, TAG_TENSOR, TAG_TENSOR_VALUE, TAG_TEXT, TAG_TUPLE, TAG_U64, TAG_UNIT,
    TAG_WIDE_BITS, TAG_WIDE_INT, is_float_tag, record_text_with,
};

#[cfg(test)]
#[allow(unused_imports)]
use crate::arena::ArenaBuf;
#[cfg(test)]
#[allow(unused_imports)]
use crate::dynamic::dyn_scalar_cell;
#[cfg(test)]
#[allow(unused_imports)]
use crate::list::{ByteListCarrier, ByteListView, LIST_CAPACITY_HINT_MAX};
#[cfg(test)]
#[allow(unused_imports)]
use crate::map::{map_find, map_index_capacity, map_text_in};
#[cfg(test)]
#[allow(unused_imports)]
use crate::numeric::WIDE_HIGH;
#[cfg(test)]
#[allow(unused_imports)]
use crate::text::{char_text, slice_text_characters};
#[cfg(test)]
#[allow(unused_imports)]
use crate::values::{
    duplicate, element_equal, element_text, list_text, record_text, record_text_in,
};

use std::ffi::CStr;
use std::ffi::c_char;
use std::io::{BufRead, Read, Write};
use std::sync::Mutex;
use std::sync::OnceLock;

use radix_runtime_contract::display::{display_bivalens, display_fractus};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_runtime_contract::trap::text as trap_text;
use radix_runtime_contract::trap::{
    ABORT_LINE_PREFIX, Trap, TrapKind, abort_exit_status, arithmetic_fault_for_text, exit_status,
    trap_line, trap_line_with_code,
};

use crate::arena::ArenaPointer;

#[cfg(test)]
pub(crate) fn test_arena_ptr() -> *const Arena {
    crate::arena::test_arena_ptr()
}

/// Process-global fallback argument storage (never leaked or mutated per run).
///
/// Active runs install owned `Arc<[String]>` slices into thread-local
/// `THREAD_ARGUMENTS`, restored unconditionally on [`ArgumentsGuard`] drop so
/// repeated and nested in-process runs neither leak memory nor clobber other
/// threads.
static CONTEXT: OnceLock<Vec<String>> = OnceLock::new();
thread_local! {
    static THREAD_ARGUMENTS: std::cell::RefCell<Option<std::sync::Arc<[String]>>> =
        const { std::cell::RefCell::new(None) };
}
static OUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());
struct CliHelpState {
    usage: Option<String>,
    command: Option<String>,
}

thread_local! {
    static CLI_HELP: std::cell::RefCell<CliHelpState> = const {
        std::cell::RefCell::new(CliHelpState {
            usage: None,
            command: None,
        })
    };
}

pub(crate) fn set_cli_usage(text: &str) {
    let usage = text
        .lines()
        .next()
        .filter(|line| !line.is_empty())
        .map(str::to_owned);
    CLI_HELP.with(|cell| {
        let mut state = cell.borrow_mut();
        state.usage = usage;
        state.command = None;
    });
}

pub(crate) fn set_cli_command(command: &str) {
    CLI_HELP.with(|cell| {
        cell.borrow_mut().command = Some(command.to_owned());
    });
}

pub(crate) fn clear_cli_usage() {
    CLI_HELP.with(|cell| {
        let mut state = cell.borrow_mut();
        state.usage = None;
        state.command = None;
    });
}

pub(crate) fn cli_usage() -> Option<String> {
    CLI_HELP.with(|cell| cell.borrow().usage.clone())
}

pub(crate) fn cli_command() -> Option<String> {
    CLI_HELP.with(|cell| cell.borrow().command.clone())
}

pub(crate) struct ArgumentsGuard {
    previous: Option<std::sync::Arc<[String]>>,
}

impl Drop for ArgumentsGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        THREAD_ARGUMENTS.with(|cell| {
            *cell.borrow_mut() = previous;
        });
    }
}

pub(crate) fn install_run_arguments(arguments: &[String]) -> ArgumentsGuard {
    let owned: std::sync::Arc<[String]> = std::sync::Arc::from(arguments);
    let previous = THREAD_ARGUMENTS.with(|cell| cell.borrow_mut().replace(owned));
    ArgumentsGuard { previous }
}

/// Borrow the active run's argument list (excluding host `argv[0]`).
///
/// Uses thread-local run arguments installed by [`with_run_arena_restricted`],
/// falling back to process-global `CONTEXT` outside an active run.
pub(crate) fn with_arguments<R>(body: impl FnOnce(&[String]) -> R) -> R {
    THREAD_ARGUMENTS.with(|cell| {
        let borrowed = cell.borrow();
        if let Some(active) = borrowed.as_deref() {
            body(active)
        } else {
            body(CONTEXT.get().map_or(&[], Vec::as_slice))
        }
    })
}

/// The process-global argument list for `argumenta`, excluding the host's `argv[0]`.
///
/// Empty unless `CONTEXT` was populated. Per-run isolation uses [`with_arguments`]
/// and [`__faber_clif_v1_entry_args`] without leaking memory across repeated runs.
pub fn arguments() -> &'static [String] {
    CONTEXT.get().map_or(&[], Vec::as_slice)
}

pub(crate) fn default_tokens() -> &'static DisplayTokens {
    static DEFAULT_TOKENS: OnceLock<DisplayTokens> = OnceLock::new();
    DEFAULT_TOKENS.get_or_init(|| DisplayTokens {
        true_: "true".to_owned(),
        false_: "false".to_owned(),
        none: "none".to_owned(),
        tuple: "tuple".to_owned(),
    })
}

pub(crate) fn with_tokens<R>(arena: *const Arena, body: impl FnOnce(&DisplayTokens) -> R) -> R {
    // SAFETY: runtime entry points receive either a live run arena or null; a null or
    // uninitialized arena falls back to the default vocabulary.
    if let Some(arena) = unsafe { arena.as_ref() } {
        let installed = arena.display_tokens.borrow();
        if let Some(tokens) = installed.as_ref() {
            return body(tokens);
        }
    }
    body(default_tokens())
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

pub(crate) fn emit(stream: i32, line: &str) {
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
    unsafe { run_program_with_script_path(arguments, None, incipit) }
}

/// Run a program with an explicit optional script path installed on `processus:scriptum`.
///
/// # Safety
///
/// `incipit` must satisfy the same contract as [`run_program`].
pub unsafe fn run_program_with_script_path(
    arguments: Vec<String>,
    script_path: Option<String>,
    incipit: Incipit,
) -> i32 {
    // The entry hands back the process exit status (`main exit <expr>`), 0
    // when it returns nothing.
    unsafe { with_run_arena_with_script_path(arguments, script_path, |arena| incipit(arena)) }
}

/// Run `body` under the run setup and teardown [`with_run_arena_with_script_path`] gives, also
/// scoping an optional capability provider after startup `reset_all` and clearing/restoring it on
/// both normal return and unwind before teardown `reset_all` runs.
///
/// # Safety
///
/// Same safety contract as [`with_run_arena`].
pub unsafe fn with_run_arena_with_capability_provider<R>(
    arguments: Vec<String>,
    script_path: Option<String>,
    capability_provider: Option<faber_leaf::machine_capability::CapabilityProvider>,
    body: impl FnOnce(*const std::ffi::c_void) -> R,
) -> R {
    unsafe {
        with_run_arena_with_script_path(arguments, script_path, |arena| {
            let _capability_guard =
                faber_leaf::machine_capability::scope_capability_provider(capability_provider);
            body(arena)
        })
    }
}

/// Run a program with an optional script path and session-scoped capability provider.
///
/// The provider is installed after startup `reset_all` (so startup reset does not clear it) via
/// an RAII guard that restores/clears it on both normal return and unwind before teardown
/// `reset_all` runs. Restricted AOT hosts call `run_program_restricted` directly and do not link
/// `machine_capability`.
///
/// # Safety
///
/// `incipit` must satisfy the same contract as [`run_program`].
pub unsafe fn run_program_with_capability_provider(
    arguments: Vec<String>,
    script_path: Option<String>,
    capability_provider: Option<faber_leaf::machine_capability::CapabilityProvider>,
    incipit: Incipit,
) -> i32 {
    unsafe {
        with_run_arena_with_capability_provider(
            arguments,
            script_path,
            capability_provider,
            |arena| incipit(arena),
        )
    }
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
    unsafe { with_run_arena_with_script_path(arguments, None, body) }
}

/// Run `body` under the run setup and teardown [`with_run_arena`] gives, also installing
/// `script_path` on `faber_leaf::process::install_script_path`.
///
/// # Safety
///
/// Same safety contract as [`with_run_arena`].
pub unsafe fn with_run_arena_with_script_path<R>(
    arguments: Vec<String>,
    script_path: Option<String>,
    body: impl FnOnce(*const std::ffi::c_void) -> R,
) -> R {
    // One program, one run, one root arena: full hosts (JIT, unbounded runs, and
    // `__faber_clif_v1_main`) keep the full reference service binding and both
    // conversation and producer resets. Restricted AOT entries call
    // `with_run_arena_restricted` directly so unselected families stay unlinked.
    let hooks = RestrictedRunHooks::from_binding(services::full_binding())
        .with_conversations(sermo::reset_conversations)
        .with_producers(producer::reset_producers);
    unsafe { with_run_arena_restricted(hooks, arguments, script_path, body) }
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
    with_arguments(|values| entry_argument_list(arena, values))
}

/// Install the executing entry's output tokens on `arena`: true, false, none, tuple.
///
/// Replacing a prior installation on the same arena updates subsequent rendering in that arena
/// without affecting other arenas or independent runs. A null `arena` is ignored.
///
/// # Safety
///
/// `arena` is null or addresses a live [`Arena`], and each pointer addresses its length in
/// readable bytes (or is null when its length is zero).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_set_display_tokens(
    arena: *const Arena,
    true_pointer: *const u8,
    true_length: i64,
    false_pointer: *const u8,
    false_length: i64,
    none_pointer: *const u8,
    none_length: i64,
    tuple_pointer: *const u8,
    tuple_length: i64,
) {
    let Some(arena) = (unsafe { arena.as_ref() }) else {
        return;
    };
    let word = |pointer: *const u8, length: i64| -> String {
        let length = usize::try_from(length).unwrap_or(0);
        if length == 0 || pointer.is_null() {
            return String::new();
        }
        let bytes = unsafe { std::slice::from_raw_parts(pointer, length) };
        String::from_utf8_lossy(bytes).into_owned()
    };
    *arena.display_tokens.borrow_mut() = Some(DisplayTokens {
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
    let length = usize::try_from(text_length).unwrap_or(0);
    let text = if length == 0 || text_pointer.is_null() {
        String::new()
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(text_pointer, length) };
        String::from_utf8_lossy(bytes).into_owned()
    };
    set_cli_usage(&text);
    let asked = with_arguments(|values| {
        values
            .iter()
            .take_while(|argument| argument.as_str() != "--")
            .any(|argument| argument == "--help" || argument == "-h")
    });
    if !asked {
        return 0;
    }
    emit(0, &text);
    1
}

/// Print one signed integer line (stream 0 stdout, 1 stderr).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_print_i64(_arena: *const Arena, stream: i32, value: i64) {
    emit(stream, &value.to_string());
}

/// End the run with the one trap line `error: <message>` and the failure
/// kind's sysexits class (`radix_runtime_contract::trap`).
///
/// A message that is exactly one of the contract's `ArithmeticaFault`
/// sentences is that fault (every integer overflow, zero divisor, shift count
/// and exponent raise site hands the runtime its sentence), so the line is
/// the coded `error[ERRnnn]: <message>` form and the class is unchanged.
pub(crate) fn exit_trap(message: &str, kind: TrapKind) -> ! {
    match arithmetic_fault_for_text(message) {
        Some(trap) => exit_contract_trap(trap, kind),
        None => exit_trap_line(&trap_line(message), kind),
    }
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

pub(crate) fn exact_trap(message: &str) -> ! {
    exit_trap(message, TrapKind::ProgramLogic)
}

fn float_text(value: f64, narrow: i32) -> String {
    if narrow == 0 {
        display_fractus(value)
    } else {
        display_fractus(f64_to_f32(value))
    }
}

/// Print one float line; `narrow` selects the `f32` display contract.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_print_f64(
    _arena: *const Arena,
    stream: i32,
    value: f64,
    narrow: i32,
) {
    emit(stream, &float_text(value, narrow));
}

/// Print one boolean line using the executing entry's output tokens.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_print_bool(arena: *const Arena, stream: i32, value: i8) {
    with_tokens(arena, |tokens| {
        emit(stream, display_bivalens(value != 0, tokens));
    });
}

pub(crate) fn bits_text(pattern: i64, width: i32) -> String {
    let digits = u32::try_from(width)
        .ok()
        .map_or(0, |width| width.div_ceil(4) as usize);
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

/// End the run on a failed index read: a negative index is the negative index
/// failure, any other is the collection's own out-of-bounds failure.
pub(crate) fn index_trap(index: i64, out_of_bounds: Trap) -> ! {
    exit_contract_trap(
        if index < 0 {
            Trap::NegativeIndex
        } else {
            out_of_bounds
        },
        TrapKind::ProgramLogic,
    )
}

pub(crate) fn index_out_of_bounds(index: i64) -> ! {
    index_trap(index, Trap::ListIndexOutOfBounds)
}

/// End the run on a window with a negative bound.
pub(crate) fn window_trap_if_negative(start: i64, end: i64) {
    if start < 0 || end < 0 {
        exit_contract_trap(Trap::NegativeIndex, TrapKind::ProgramLogic);
    }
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

/// Render a float as text; `narrow` selects the `f32` display contract.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_text_from_f64(
    arena: *const Arena,
    value: f64,
    narrow: i32,
) -> *const u8 {
    text_new(arena, float_text(value, narrow).as_bytes())
}

/// Render a boolean as text with the executing entry's output tokens.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_text_from_bool(arena: *const Arena, value: i8) -> *const u8 {
    with_tokens(arena, |tokens| {
        text_new(arena, display_bivalens(value != 0, tokens).as_bytes())
    })
}

/// Render the active locale's typed-tuple prefix (`"{tuple} ["`) as a text handle.
///
/// Shared JIT helpers call this at display time so a multi-entry bundle honors each
/// shim's installed tokens instead of baking the first entry's tuple word at lower time.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_text_tuple_prefix(arena: *const Arena) -> *const u8 {
    with_tokens(arena, |tokens| {
        text_new(arena, format!("{} [", tokens.tuple).as_bytes())
    })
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
    arena: *const Arena,
    record: *const Record,
) -> ! {
    flush();
    let record = unsafe { &*record };
    let reason = with_tokens(arena, |tokens| record_reason_with(record, tokens));
    let mut stderr = std::io::stderr();
    let _ = writeln!(stderr, "{ABORT_LINE_PREFIX}{reason}");
    std::process::exit(abort_exit_status(&reason));
}

/// The reason text of a record value: a registered fault variant leads with its stable code,
/// exactly as the runner prefixes it.
fn record_reason_with(record: &Record, tokens: &DisplayTokens) -> String {
    let display = record_text_with(record, false, tokens);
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
    record.fields.as_slice().iter().find_map(|entry| {
        if entry.tag != TAG_TEXT {
            return None;
        }
        let field = text_str(unsafe { text_bytes(entry.name) });
        (field == name)
            .then(|| text_str(unsafe { text_bytes(entry.bits as *const u8) }).into_owned())
    })
}

/// The trap line of a record value: a built-in fault family prints its coded
/// line (`error[ERRnnn]: <text>`) through [`Trap::line`]. A window variant has
/// no bounds in a record, so it carries the detail-free site text with the
/// variant's code. `IoFault` and every name outside the five families keep
/// the display path (`error: ERRnnn <display>`).
fn record_trap_line_with(record: &Record, tokens: &DisplayTokens) -> String {
    let name = text_str(unsafe { text_bytes(record.name) });
    let Some((family, variant)) = record.variant.then(|| name.split_once('.')).flatten() else {
        return trap_line(&record_text_with(record, false, tokens));
    };
    let window = match (family, variant) {
        ("IndexFault", "ListWindowOutOfBounds") => Some(trap_text::LIST_WINDOW_OUT_OF_BOUNDS),
        ("IndexFault", "TextWindowOutOfBounds") => Some(trap_text::TEXT_WINDOW_OUT_OF_BOUNDS),
        _ => None,
    };
    if let Some(text) = window {
        let Some(code) = radix_runtime_contract::fault_codes::fault_code(family, variant) else {
            return trap_line(&record_text_with(record, false, tokens));
        };
        return trap_line_with_code(code, text);
    }
    let from = record_text_field(record, "from").unwrap_or_default();
    let to = record_text_field(record, "to").unwrap_or_default();
    if let Some(trap) = Trap::from_fault_parts(family, variant, &from, &to) {
        return trap.line();
    }
    trap_line(&record_reason_with(record, tokens))
}

#[cfg(test)]
fn record_trap_line(record: &Record) -> String {
    record_trap_line_with(record, default_tokens())
}

/// The code-prefixed display a caught built-in fault carrier renders as text:
/// `[ERRnnn] <sentence>`, the bare carrier sentence with the registered code.
/// `IoFault` and every name outside the five families or the registry render
/// nothing (`None`), so a display caller keeps its ordinary record display.
fn record_fault_display(record: &Record) -> Option<String> {
    let name = text_str(unsafe { text_bytes(record.name) });
    let (family, variant) = record.variant.then(|| name.split_once('.')).flatten()?;
    let code = radix_runtime_contract::fault_codes::fault_code(family, variant)?;
    let from = record_text_field(record, "from").unwrap_or_default();
    let to = record_text_field(record, "to").unwrap_or_default();
    let sentence = Trap::carrier_text(family, variant, &from, &to)?;
    Some(format!("[{code}] {sentence}"))
}

/// Render a built-in fault carrier's code-prefixed display text.
/// Returns null for a record no built-in fault family names, so a display
/// route that reaches here by mistake can fall back rather than abort.
///
/// # Safety
///
/// `record` is a live runtime record, and `arena` is a live arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_fault_record_text(
    arena: *const Arena,
    record: *const Record,
) -> *const u8 {
    let record = unsafe { &*record };
    record_fault_display(record).map_or(std::ptr::null(), |text| text_new(arena, text.as_bytes()))
}

/// Render the bare sentence of a built-in fault carrier, or null for an unknown record.
/// Record names alone do not establish definition identity: callers must verify that
/// the static receiver is a built-in fault enum before using this function.
///
/// # Safety
///
/// `record` is a live runtime record, and `arena` is a live arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_fault_record_message(
    arena: *const Arena,
    record: *const Record,
) -> *const u8 {
    let record = unsafe { &*record };
    let name = text_str(unsafe { text_bytes(record.name) });
    let Some((family, variant)) = record.variant.then(|| name.split_once('.')).flatten() else {
        return std::ptr::null();
    };
    let from = record_text_field(record, "from").unwrap_or_default();
    let to = record_text_field(record, "to").unwrap_or_default();
    Trap::carrier_text(family, variant, &from, &to)
        .map_or(std::ptr::null(), |text| text_new(arena, text.as_bytes()))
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
    arena: *const Arena,
    record: *const Record,
) -> ! {
    flush();
    let record = unsafe { &*record };
    let (line, reason) = with_tokens(arena, |tokens| {
        (
            record_trap_line_with(record, tokens),
            record_reason_with(record, tokens),
        )
    });
    let mut stderr = std::io::stderr();
    let _ = writeln!(stderr, "{line}");
    std::process::exit(abort_exit_status(&reason));
}

/// Report a failed run from a registered fault identity and exit with the
/// runner's code (D5): the line is `error[<code>]: <message>`.
///
/// # Safety
///
/// `code` and `message` are null or point to `code_length` and `length`
/// readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_trap_fault(
    _arena: *const Arena,
    code: *const u8,
    code_length: i64,
    message: *const u8,
    length: i64,
) -> ! {
    flush();
    // SAFETY: the caller passes null or readable `code_length`/`length` byte spans.
    let (code, message) = unsafe { (bytes_of(code, code_length), bytes_of(message, length)) };
    exit_trap_line(
        &trap_line_with_code(&code, &message),
        TrapKind::ProgramLogic,
    )
}

/// The UTF-8 text at `pointer`, or the empty text for a null pointer.
///
/// # Safety
///
/// `pointer` is null or points to `length` readable bytes.
unsafe fn bytes_of(pointer: *const u8, length: i64) -> String {
    let length = usize::try_from(length).unwrap_or(0);
    let bytes = if pointer.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(pointer, length) }
    };
    String::from_utf8_lossy(bytes).into_owned()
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
    exit_trap(
        &unsafe { bytes_of(message, length) },
        TrapKind::ProgramLogic,
    )
}

/// Report a failed run with a text handle and exit with the runner's code (D5).
///
/// # Safety
///
/// `handle` is null or addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_trap_text(_arena: *const Arena, handle: *const u8) -> ! {
    flush();
    let message = if handle.is_null() {
        String::new()
    } else {
        unsafe { text_string(handle) }
    };
    exit_trap(&message, TrapKind::ProgramLogic)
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

/// Report a failed conversion with a text handle and exit with the conversion class (65).
///
/// # Safety
///
/// `handle` is null or addresses a well-formed text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_trap_conversion_text(
    _arena: *const Arena,
    handle: *const u8,
) -> ! {
    let message = if handle.is_null() {
        String::new()
    } else {
        unsafe { text_string(handle) }
    };
    exit_trap(&message, TrapKind::Conversion)
}

/// Report a failed conversion from its compile-time site labels and exit with the
/// conversion class (65).
///
/// The runtime rebuilds the contract trap from `ConversioFault`, the variant the
/// `out_of_range` flag names, and the site's `from`/`to` type labels, so the line
/// carries the registered `ERRnnn` code.
///
/// # Safety
///
/// `from` and `to` are live text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_trap_conversion_fault(
    _arena: *const Arena,
    from: *const u8,
    to: *const u8,
    out_of_range: i8,
) -> ! {
    let from = unsafe { text_string(from) };
    let to = unsafe { text_string(to) };
    let variant = if out_of_range == 0 {
        "Failed"
    } else {
        "OutOfRange"
    };
    match Trap::from_fault_parts("ConversioFault", variant, &from, &to) {
        Some(trap) => exit_contract_trap(trap, TrapKind::Conversion),
        // Unreachable for the two variants selected above; keep the conversion class.
        None => exit_trap(
            &trap_text::conversion_failed(&from, &to),
            TrapKind::Conversion,
        ),
    }
}

/// Report a failed conversion from its nonzero runtime status and exit with the
/// conversion class (65).
///
/// The status is the same code `__faber_clif_v1_convert_message` renders, so the
/// trap line carries the matching registered `ERRnnn` code.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_trap_conversion_status(_arena: *const Arena, status: i32) -> ! {
    let trap = Trap::Conversion(crate::numeric::convert_fault(status));
    exit_contract_trap(trap, TrapKind::Conversion)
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

/// Recoverable float-store failure text: FormatFloat-style value digits + `suffix`.
///
/// Matches Go's `strconv.FormatFloat(..., 'g', -1, bits)` recoverable wording (so
/// `3.0` prints as `3`, `1.1f32` as `1.1`, and `1e20` as `1e+20`), not the uncaught
/// [`__faber_clif_v1_trap_float_store`] path which uses [`display_fractus`] (`3.0`).
/// `narrow != 0` selects bits=32; otherwise bits=64.
///
/// # Safety
///
/// `suffix` is null or points to `length` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_float_store_message(
    arena: *const Arena,
    value: f64,
    suffix: *const u8,
    length: i64,
    narrow: i8,
) -> *const u8 {
    let length = usize::try_from(length).unwrap_or(0);
    let bytes = if suffix.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(suffix, length) }
    };
    let mut body = format_float_store_g(value, narrow != 0);
    body.push_str(&String::from_utf8_lossy(bytes));
    text_new(arena, body.as_bytes())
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

#[cfg(test)]
#[path = "display_tokens_test.rs"]
mod display_tokens_test;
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
    if depth.get() >= radix_runtime_contract::clif_shapes::CALL_DEPTH_LIMIT as usize {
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

/// Enter a pooled child arena scope on `root`, returning the previous active pointer.
///
/// # Safety
/// `root` is the current run's live root arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_arena_enter(root: *const Arena) -> *const Arena {
    arena::arena_enter_child(root)
}

/// Restore `root.active` to `prev` and return the detached child arena pointer.
///
/// # Safety
/// `root` is the current run's live root arena and `prev` came from the matching
/// `__faber_clif_v1_arena_enter` call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_arena_detach(
    root: *const Arena,
    prev: *const Arena,
) -> *const Arena {
    arena::arena_detach_active(root, prev)
}

/// Promote `(tag, bits)` out of detached `child` into `root`'s active (parent) arena.
///
/// # Safety
/// `root` and detached `child` are live single-threaded arenas from the matching
/// enter/detach sequence.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_arena_promote(
    root: *const Arena,
    child: *const Arena,
    tag: i32,
    bits: i64,
) -> i64 {
    promote::promote_to_arena(root, child, tag, bits)
}

/// Reset detached `child` and return it to `root`'s child pool.
///
/// # Safety
/// `root` is live and `child` came from the matching `__faber_clif_v1_arena_detach` call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_arena_release(root: *const Arena, child: *const Arena) {
    arena::arena_release_child(root, child);
}
