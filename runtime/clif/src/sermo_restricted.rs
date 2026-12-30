//! Restricted `sermo` dispatch surface over the active per-run [`ServiceBinding`].
//!
//! # Linker constraint
//!
//! Every entry point in this module reads [`crate::services::active`] (failing
//! closed to [`ServiceBinding::empty`] when no [`crate::services::ServiceRunGuard`]
//! is installed) and passes `None` for wire-stream hooks. None of these functions
//! reference [`crate::services::full_binding`], `faber_leaf::is_route`,
//! `faber_leaf::serve`, `faber_leaf::normalize_route`,
//! `faber_leaf::has_external_fallback`, `faber_leaf::serve_external_fallback`,
//! `faber_leaf::db`, `faber_leaf::websocket`, `faber_leaf::http`,
//! `faber_leaf::tcp`, or `faber_leaf::channel`.
//!
//! Downstream restricted AOT lowering (`#1891`) can bind directly to this surface
//! while reusing the exact same [`Conversation`], `Slot`, reply, drain, stream,
//! close, cancellation, and fault logic as the full host path.
//!
//! Channel-enabled restricted consumers that bind `CHANNEL_SERVICE` with
//! `with_wire_stream(true)` may explicitly opt in to live wire streaming by passing
//! `Some(channel_wire_hooks())` to [`send_with_wire`], [`receive_with_wire`], and
//! [`finish_with_wire`]. Non-channel consumers calling [`send`], [`receive`], and
//! [`finish`] pass `None` and retain zero relocations to `channel_wire_hooks` or
//! `faber_leaf::channel`.
//!
//! # Remaining non-executable symbols in console-only restricted binaries
//!
//! Dead-stripped console-only binaries still contain two tiny non-executable sets:
//! - `drop_glue` / `Box::drop` for `Option<Box<faber_leaf::db::fault::DbFault>>`,
//!   pulled solely by the error field type inside `faber_leaf::error::LeafError`
//!   (no `db::serve`, `rusqlite`, or `sqlite3_*` code is linked).
//! - Generic empty-slice `ServiceBinding::serve_external_fallback` and
//!   `ServiceRegistry::serve_external_fallback` loop methods (zero references to
//!   `CHANNEL_FALLBACK`, `MESH_FALLBACK`, `faber_leaf::channel`, or `faber_leaf::mesh`).

pub use super::sermo_wire::{WireStreamHooks, channel_wire_hooks};
use super::{
    __faber_clif_v1_conversation_set_handler_producer, __faber_clif_v1_sermo_close,
    __faber_clif_v1_sermo_close_error, __faber_clif_v1_sermo_close_failed,
    __faber_clif_v1_sermo_failed, __faber_clif_v1_sermo_fault_kind,
    __faber_clif_v1_sermo_fault_message, __faber_clif_v1_sermo_fault_path,
    __faber_clif_v1_sermo_fault_record, __faber_clif_v1_sermo_flush, __faber_clif_v1_sermo_id,
    __faber_clif_v1_sermo_integer_status, __faber_clif_v1_sermo_open_handler,
    __faber_clif_v1_sermo_release, __faber_clif_v1_sermo_route,
    __faber_clif_v1_sermo_set_handler_error, __faber_clif_v1_sermo_set_handler_reply,
    __faber_clif_v1_sermo_set_opener_i64, __faber_clif_v1_sermo_set_opener_nil,
    __faber_clif_v1_sermo_text, active_or_empty_binding, drain_with, finish_with,
    materialize_bytes_with, materialize_f64_with, materialize_i8_with, materialize_i64_with,
    materialize_integer_with, materialize_ints_with, materialize_list_with,
    materialize_packed_bytes_with, materialize_strs_with, materialize_text_with,
    materialize_valor_with, open_with, receive_with, reset_conversations, send_with,
    set_opener_bytes_with, set_opener_valor_with,
};
use crate::packed_byte_list::PackedByteList;
use crate::services::ServiceBinding;
use crate::{Arena, List, Present};

/// Currently active per-run service binding, or [`ServiceBinding::empty`] when unset.
#[must_use]
pub fn active_binding() -> ServiceBinding {
    active_or_empty_binding()
}

/// Reset all open conversation slots and registered static route trampolines.
pub fn reset() {
    reset_conversations();
}

/// Open a conversation on `route` under the active binding (0 when unrecognized or invalid).
///
/// # Safety
///
/// When non-null, `route` must point at `route_len` readable bytes.
#[must_use]
pub unsafe fn open(arena: *const Arena, route: *const u8, route_len: i64) -> i64 {
    unsafe { open_with(arena, route, route_len, active_binding()) }
}

/// Convenience wrapper for opening a Rust `&str` route under the active binding.
///
/// Checks only `binding.recognizes_route` (no static-handler lookup; use [`open_handler`]
/// for locally registered `answer` handlers).
#[must_use]
pub fn open_route(arena: *const Arena, route: &str) -> i64 {
    let Ok(route_len) = i64::try_from(route.len()) else {
        return 0;
    };
    // SAFETY: `route` is valid UTF-8 for `route_len` bytes.
    unsafe { open_with(arena, route.as_ptr(), route_len, active_binding()) }
}

/// Open a conversation owned by a statically dispatched local `answer` handler.
///
/// # Safety
///
/// When non-null, `route` must point at `route_len` readable bytes.
#[must_use]
pub unsafe fn open_handler(arena: *const Arena, route: *const u8, route_len: i64) -> i64 {
    unsafe { __faber_clif_v1_sermo_open_handler(arena, route, route_len) }
}

/// Cache a statically executed local `answer` handler's tagged reply.
pub fn set_handler_reply(arena: *const Arena, handle: i64, tag: i32, bits: i64) {
    __faber_clif_v1_sermo_set_handler_reply(arena, handle, tag, bits);
}

/// Cache a statically executed local `answer` handler's textual alternate exit.
///
/// # Safety
///
/// `message` must be null or a valid live runtime text handle.
pub unsafe fn set_handler_error(arena: *const Arena, handle: i64, message: *const u8) {
    unsafe { __faber_clif_v1_sermo_set_handler_error(arena, handle, message) };
}

/// Reopen conversation `handle` with `nihil` as its only opener value.
pub fn set_opener_nil(arena: *const Arena, handle: i64) {
    __faber_clif_v1_sermo_set_opener_nil(arena, handle);
}

/// Reopen conversation `handle` with a single `i64` opener value.
pub fn set_opener_i64(arena: *const Arena, handle: i64, value: i64) {
    __faber_clif_v1_sermo_set_opener_i64(arena, handle, value);
}

/// Reopen conversation `handle` with a boxed `valor` opener under the active binding.
///
/// # Safety
///
/// `boxed` is null or points to a live, well-formed `Present`.
pub unsafe fn set_opener_valor(arena: *const Arena, handle: i64, boxed: *const Present) {
    unsafe { set_opener_valor_with(arena, handle, boxed, active_binding()) };
}

/// Reopen conversation `handle` with a static byte-list `valor` opener under the active binding.
///
/// # Safety
///
/// `boxed` is null or points to a live, well-formed `Present`.
pub unsafe fn set_opener_bytes(handle: i64, boxed: *const Present) {
    unsafe { set_opener_bytes_with(handle, boxed, active_binding()) };
}

/// Materialize conversation `handle` as `i64` under the active binding.
pub fn materialize_i64(arena: *const Arena, handle: i64, fallback: i64) -> i64 {
    materialize_i64_with(arena, handle, fallback, active_binding())
}

/// Materialize conversation `handle` as a checked integer interval under the active binding.
pub fn materialize_integer(
    arena: *const Arena,
    handle: i64,
    fallback: i64,
    low: i64,
    high: i64,
) -> i64 {
    materialize_integer_with(arena, handle, fallback, low, high, active_binding())
}

/// Materialize conversation `handle` as `i8` (`bool`) under the active binding.
pub fn materialize_i8(arena: *const Arena, handle: i64, fallback: i8) -> i8 {
    materialize_i8_with(arena, handle, fallback, active_binding())
}

/// Materialize conversation `handle` as `f64` under the active binding.
pub fn materialize_f64(arena: *const Arena, handle: i64, fallback: f64) -> f64 {
    materialize_f64_with(arena, handle, fallback, active_binding())
}

/// Materialize conversation `handle` as a text handle under the active binding.
pub fn materialize_text(arena: *const Arena, handle: i64, fallback: *const u8) -> *const u8 {
    materialize_text_with(arena, handle, fallback, active_binding())
}

/// Materialize conversation `handle` as a `lista<b8>` under the active binding.
pub fn materialize_bytes(arena: *const Arena, handle: i64, fallback: *mut List) -> *mut List {
    materialize_bytes_with(arena, handle, fallback, active_binding())
}

/// Materialize conversation `handle` as a packed byte list under the active binding.
pub fn materialize_packed_bytes(
    arena: *const Arena,
    handle: i64,
    fallback: *mut PackedByteList,
) -> *mut PackedByteList {
    materialize_packed_bytes_with(arena, handle, fallback, active_binding())
}

/// Materialize conversation `handle` as a `lista<textus>` under the active binding.
pub fn materialize_strs(arena: *const Arena, handle: i64, fallback: *mut List) -> *mut List {
    materialize_strs_with(arena, handle, fallback, active_binding())
}

/// Materialize conversation `handle` as a `lista<numerus>` under the active binding.
pub fn materialize_ints(arena: *const Arena, handle: i64, fallback: *mut List) -> *mut List {
    materialize_ints_with(arena, handle, fallback, active_binding())
}

/// Materialize conversation `handle` as a `list<T>` under the active binding.
///
/// `target_depth` is the target type's list nesting depth (0 when unknown), the
/// collect-vs-direct discriminator the generic list materializer requires.
pub fn materialize_list(
    arena: *const Arena,
    handle: i64,
    fallback: *mut List,
    expected_tag: i32,
    target_depth: i32,
) -> *mut List {
    materialize_list_with(
        arena,
        handle,
        fallback,
        expected_tag,
        target_depth,
        active_binding(),
    )
}

/// Materialize conversation `handle` as open data (`Present`) under the active binding.
pub fn materialize_valor(arena: *const Arena, handle: i64, fallback: *mut Present) -> *mut Present {
    materialize_valor_with(arena, handle, fallback, active_binding())
}

/// Drain conversation `handle` as a raw unit reply under the active binding.
pub fn drain(arena: *const Arena, handle: i64) {
    drain_with(arena, handle, active_binding());
}

/// Attach a parked generator trampoline environment to conversation `handle`.
///
/// # Safety
///
/// `env` must address `size` initialized bytes in 16-byte words; `body` must be a
/// producer trampoline valid for the lifetime of the run.
pub unsafe fn set_handler_producer(
    arena: *const Arena,
    handle: i64,
    body: Option<unsafe extern "C" fn(*mut std::ffi::c_void) -> i64>,
    env: *const u128,
    size: i64,
    error_offset: i64,
    reply_tag: i32,
) -> i64 {
    unsafe {
        __faber_clif_v1_conversation_set_handler_producer(
            arena,
            handle,
            body,
            env,
            size,
            error_offset,
            reply_tag,
        )
    }
}

/// Enqueue one outbound frame without pulling in `faber_leaf::channel`.
pub fn send(arena: *const Arena, handle: i64, tag: i32, bits: i64) -> i8 {
    send_with(arena, handle, tag, bits, active_binding(), None)
}

/// Enqueue one outbound frame with optional caller-supplied wire-stream hooks.
pub fn send_with_wire(
    arena: *const Arena,
    handle: i64,
    tag: i32,
    bits: i64,
    hooks: Option<WireStreamHooks>,
) -> i8 {
    send_with(arena, handle, tag, bits, active_binding(), hooks)
}

/// Flush pending outbound frames on conversation `handle`.
#[must_use]
pub fn flush(arena: *const Arena, handle: i64) -> i8 {
    __faber_clif_v1_sermo_flush(arena, handle)
}

/// Receive the next inbound frame without pulling in `faber_leaf::channel`.
pub fn receive(arena: *const Arena, handle: i64) -> *mut Present {
    receive_with(arena, handle, active_binding(), None)
}

/// Receive the next inbound frame with optional caller-supplied wire-stream hooks.
pub fn receive_with_wire(
    arena: *const Arena,
    handle: i64,
    hooks: Option<WireStreamHooks>,
) -> *mut Present {
    receive_with(arena, handle, active_binding(), hooks)
}

/// Finish a directional view without pulling in `faber_leaf::channel`.
pub fn finish(arena: *const Arena, handle: i64) -> i32 {
    finish_with(arena, handle, active_binding(), None)
}

/// Finish a directional view with optional caller-supplied wire-stream hooks.
pub fn finish_with_wire(arena: *const Arena, handle: i64, hooks: Option<WireStreamHooks>) -> i32 {
    finish_with(arena, handle, active_binding(), hooks)
}

/// Close conversation `handle` explicitly.
pub fn close(arena: *const Arena, handle: i64) -> i8 {
    __faber_clif_v1_sermo_close(arena, handle)
}

/// Tombstone conversation `handle` and immediately release its cached payloads.
pub fn release(arena: *const Arena, handle: i64) {
    __faber_clif_v1_sermo_release(arena, handle);
}

/// Whether conversation `handle` is in a failed state (`1`) or not (`0`).
#[must_use]
pub fn failed(arena: *const Arena, handle: i64) -> i8 {
    __faber_clif_v1_sermo_failed(arena, handle)
}

/// Raw fault kind bytes for conversation `handle`.
///
/// # Safety
///
/// When non-null, `out_len` must be writable.
pub unsafe fn fault_kind(arena: *const Arena, handle: i64, out_len: *mut i64) -> *const u8 {
    unsafe { __faber_clif_v1_sermo_fault_kind(arena, handle, out_len) }
}

/// Raw fault path bytes for conversation `handle`.
///
/// # Safety
///
/// When non-null, `out_len` must be writable.
pub unsafe fn fault_path(arena: *const Arena, handle: i64, out_len: *mut i64) -> *const u8 {
    unsafe { __faber_clif_v1_sermo_fault_path(arena, handle, out_len) }
}

/// Fault message text for conversation `handle`.
pub fn fault_message(arena: *const Arena, handle: i64) -> *const u8 {
    __faber_clif_v1_sermo_fault_message(arena, handle)
}

/// Boxed `{kind, path}` fault record for conversation `handle`, or null.
pub fn fault_record(arena: *const Arena, handle: i64) -> *mut Present {
    __faber_clif_v1_sermo_fault_record(arena, handle)
}

/// Whether the close/resource mailbox of conversation `handle` holds an error message.
#[must_use]
pub fn close_failed(arena: *const Arena, handle: i64) -> i8 {
    __faber_clif_v1_sermo_close_failed(arena, handle)
}

/// Take the close/resource mailbox message of conversation `handle`.
pub fn close_error(arena: *const Arena, handle: i64) -> *const u8 {
    __faber_clif_v1_sermo_close_error(arena, handle)
}

/// Last scalar integer conversion outcome on conversation `handle`.
#[must_use]
pub fn integer_status(arena: *const Arena, handle: i64) -> i32 {
    __faber_clif_v1_sermo_integer_status(arena, handle)
}

/// Raw route string of conversation `handle`.
pub fn route(arena: *const Arena, handle: i64) -> *const u8 {
    __faber_clif_v1_sermo_route(arena, handle)
}

/// Run-scoped identifier string of conversation `handle`.
pub fn id(arena: *const Arena, handle: i64) -> *const u8 {
    __faber_clif_v1_sermo_id(arena, handle)
}

/// Rendered `sermo(<route>)` debug text for conversation `handle`.
pub fn text(arena: *const Arena, handle: i64) -> *const u8 {
    __faber_clif_v1_sermo_text(arena, handle)
}
