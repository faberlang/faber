//! Restricted native startup and teardown boundary for `runtime/clif`.
//!
//! # Architecture & linker constraint
//!
//! Full hosts (JIT, unbounded runs, and [`crate::__faber_clif_v1_main`]) bind
//! [`crate::services::full_binding`], `sermo::reset_conversations`, and
//! `producer::reset_producers` unconditionally. Even a runtime branch inside those
//! cleanup paths keeps every leaf family (including `faber_leaf::db::reset_handles`,
//! `rusqlite`, and `sqlite3`) live in the linked executable.
//!
//! This module provides an explicit restricted lifecycle path parameterized by
//! [`RestrictedRunHooks`]. Nothing in this module references
//! [`crate::services::full_binding`], `faber_leaf::registry::full_registry`,
//! `ALL_SERVICES`, `ALL_FALLBACKS`, `faber_leaf::reset_execution_state`,
//! `PROCESS_CONTEXT_HOOKS`, `faber_leaf::process::*`, `sermo::reset_conversations`,
//! or `producer::reset_producers`.
//!
//! Downstream `#1891` (T08) constructs [`RestrictedRunHooks`] containing only the
//! proven leaf descriptors (and `Some(sermo::reset_conversations)` /
//! `Some(producer::reset_producers)` only when those subsystems are actually used)
//! and enters [`run_program_restricted`], [`with_run_arena_restricted`], or
//! [`__faber_clif_v1_main_restricted`].
//!
//! # Canonical lifecycle order
//!
//! 1. Capture run arguments into `CONTEXT` / thread-local active arguments so
//!    [`crate::arguments`] and [`crate::__faber_clif_v1_entry_args`] work without
//!    touching `faber_leaf::process`.
//! 2. Enter [`services::ServiceRunGuard::enter`] with `hooks.services`.
//! 3. Startup reset: `reset_conversations` (if `Some`), `reset_producers` (if `Some`),
//!    `service_guard.reset_services()`, and [`crate::clear_cli_usage`].
//! 4. Install process context (`argv`, `script_path`) iff `ProcessContextHooks` are bound.
//! 5. Allocate the root [`Arena::new`] and run the body / `incipit`.
//! 6. Ordered teardown (drop guards guarantee order on both normal return and unwind):
//!    a. `reset_conversations` (if `Some`) while the arena is still live
//!    b. `reset_producers` (if `Some`) while the arena is still live
//!    c. `service_guard.reset_services()` (selected stateful families in canonical order)
//!    d. [`crate::clear_cli_usage`]
//!    e. `drop(arena)`
//!    f. [`crate::flush`] buffered stdout
//!    g. `drop(service_guard)` (restores previous active binding)
//!    h. restore previous thread-local arguments (and nested `CONTEXT`)

#[cfg(test)]
#[path = "restricted_startup_test.rs"]
mod tests;

use std::ffi::c_char;

use faber_leaf::registry::ServiceDescriptor;

use crate::services::{ServiceBinding, ServiceRunGuard};
use crate::{Arena, Incipit, capture_arguments, clear_cli_usage, flush, install_run_arguments};

/// Explicit lifecycle hooks for a restricted native CLIF run.
///
/// Constructing a [`RestrictedRunHooks`] never pulls in unselected leaf families,
/// `faber_leaf::process`, `sermo`, or `producer`.
#[derive(Copy, Clone)]
pub struct RestrictedRunHooks {
    /// Selected leaf service binding (services, optional fallbacks, optional process hooks).
    pub services: ServiceBinding,
    /// Optional conversation teardown (`sermo::reset_conversations` when conversations are linked).
    pub reset_conversations: Option<fn()>,
    /// Optional producer teardown (`producer::reset_producers` when producers are linked).
    pub reset_producers: Option<fn()>,
}

impl RestrictedRunHooks {
    /// Minimal run hooks with no leaf services, no process hooks, no conversations,
    /// and no producers.
    #[must_use]
    pub const fn minimal() -> Self {
        Self {
            services: ServiceBinding::empty(),
            reset_conversations: None,
            reset_producers: None,
        }
    }

    /// Restricted run hooks wrapping an explicit [`ServiceBinding`].
    #[must_use]
    pub const fn from_binding(services: ServiceBinding) -> Self {
        Self {
            services,
            reset_conversations: None,
            reset_producers: None,
        }
    }

    /// Restricted run hooks containing only the given leaf service descriptors.
    #[must_use]
    pub const fn from_services(services: &'static [ServiceDescriptor]) -> Self {
        Self::from_binding(ServiceBinding::from_services(services))
    }

    /// Attach an optional conversation table teardown hook (e.g. `sermo::reset_conversations`).
    #[must_use]
    pub const fn with_conversations(mut self, reset: fn()) -> Self {
        self.reset_conversations = Some(reset);
        self
    }

    /// Attach an optional producer table teardown hook (e.g. `producer::reset_producers`).
    #[must_use]
    pub const fn with_producers(mut self, reset: fn()) -> Self {
        self.reset_producers = Some(reset);
        self
    }

    /// Execute optional conversation and producer resets, selected leaf service
    /// resets, and CLI usage cleanup in canonical order.
    pub fn reset_all(&self, service_guard: &ServiceRunGuard) {
        if let Some(reset_conversations) = self.reset_conversations {
            reset_conversations();
        }
        if let Some(reset_producers) = self.reset_producers {
            reset_producers();
        }
        service_guard.reset_services();
        clear_cli_usage();
    }
}

struct FlushGuard;

impl Drop for FlushGuard {
    fn drop(&mut self) {
        flush();
    }
}

struct TeardownGuard<'a> {
    hooks: RestrictedRunHooks,
    service_guard: &'a ServiceRunGuard,
}

impl Drop for TeardownGuard<'_> {
    fn drop(&mut self) {
        self.hooks.reset_all(self.service_guard);
    }
}

/// Run `body` under the restricted startup/teardown lifecycle defined by `hooks`.
///
/// Only the hooks supplied in `hooks` are executed at startup and teardown; no
/// reference to [`crate::services::full_binding`], `sermo`, `producer`, or
/// `faber_leaf::process` is introduced by this function.
///
/// Drop order on both normal return and panic unwinding:
/// 1. `hooks.reset_all(&service_guard)` (while the root arena is still live)
/// 2. `drop(arena)`
/// 3. `flush()`
/// 4. `drop(service_guard)` (restores prior active binding)
/// 5. restore prior thread-local arguments (and nested `CONTEXT`)
///
/// # Safety
///
/// `body` receives the root arena pointer and must pass it only to emitted code of
/// the matching runtime ABI, which must stay callable for the duration of the call.
pub unsafe fn with_run_arena_restricted<R>(
    hooks: RestrictedRunHooks,
    arguments: Vec<String>,
    script_path: Option<String>,
    body: impl FnOnce(*const std::ffi::c_void) -> R,
) -> R {
    let args_guard = install_run_arguments(&arguments);
    let service_guard = ServiceRunGuard::enter(hooks.services);
    hooks.reset_all(&service_guard);
    service_guard.install_process_context(arguments, script_path);
    // Declared in reverse drop order: teardown (arena still live) -> arena -> flush
    // -> service_guard -> args_guard.
    let flush_guard = FlushGuard;
    let arena = Arena::new();
    let teardown_guard = TeardownGuard {
        hooks,
        service_guard: &service_guard,
    };
    let arena_pointer = std::ptr::from_ref(&arena).cast::<std::ffi::c_void>();
    let result = body(arena_pointer);
    drop(teardown_guard);
    drop(arena);
    drop(flush_guard);
    drop(service_guard);
    drop(args_guard);
    result
}

/// Run a program `incipit` under the restricted startup/teardown lifecycle defined by `hooks`.
///
/// # Safety
///
/// `incipit` must be the `faber_clif_incipit` emitted for the program: an
/// `(arena) -> i32` function in the C calling convention that stays callable for the
/// duration of the call.
pub unsafe fn run_program_restricted(
    hooks: RestrictedRunHooks,
    arguments: Vec<String>,
    script_path: Option<String>,
    incipit: Incipit,
) -> i32 {
    unsafe { with_run_arena_restricted(hooks, arguments, script_path, |arena| incipit(arena)) }
}

/// C-ABI entry helper for a restricted AOT executable.
///
/// Captures `argv[1..argument_count]` without referencing `faber_leaf::process`,
/// `services::full_binding`, `sermo::reset_conversations`, or
/// `producer::reset_producers`. Passing a null `hooks` pointer selects
/// [`RestrictedRunHooks::minimal`], making this directly callable from emitted C
/// or CLIF `main` shims for minimal programs; Rust-linked AOT shims with selected
/// descriptors may pass a pointer to a static [`RestrictedRunHooks`].
///
/// # Safety
///
/// `argument_values` addresses `argument_count` C strings (or is null), `hooks` is
/// null or points to a valid [`RestrictedRunHooks`] for the duration of the call,
/// and `incipit` is the program's emitted `faber_clif_incipit`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_main_restricted(
    argument_count: i32,
    argument_values: *const *const c_char,
    hooks: *const RestrictedRunHooks,
    incipit: Incipit,
) -> i32 {
    let selected = if hooks.is_null() {
        RestrictedRunHooks::minimal()
    } else {
        // SAFETY: caller guarantees `hooks` points to a valid `RestrictedRunHooks`
        // for the duration of this call.
        unsafe { *hooks }
    };
    let arguments = capture_arguments(argument_count, argument_values);
    unsafe { run_program_restricted(selected, arguments, None, incipit) }
}
