//! Internal per-run service registration and lifecycle boundary for `runtime/clif`.
//!
//! # Architecture & linker constraint
//!
//! This module is the composition point shared by full hosts (JIT, unbounded runs,
//! and existing entry points) and restricted AOT executables built in downstream
//! issues (`#1889`, `#1890`, `#1891`).
//!
//! Restricted callers construct a [`ServiceBinding`] from individual
//! `faber_leaf::registry::*_SERVICE` descriptors (and optional fallback descriptors)
//! without calling [`full_binding`]. Neither [`ServiceBinding`], [`ServiceRunGuard`],
//! [`active`], nor [`with_binding`] references [`full_binding`],
//! [`PROCESS_CONTEXT_HOOKS`], `faber_leaf::registry::full_registry`, or
//! `faber_leaf::reset_execution_state`.
//!
//! # Core built-ins
//!
//! Process exit (`faber:exit`, `processus:exi`), echo (`faber:echo`, `runtime:echo`),
//! and static-route builtins (`runtime:has_static_route`, `runtime:invoke_static_route`)
//! are core host built-ins owned by `sermo.rs`, not leaf service descriptors.
//! [`is_builtin_route`] exposes that classification for route recognition without
//! referencing any leaf family.
//!
//! # Per-run lifecycle
//!
//! 1. **Install before startup reset:** Before resetting any process-global state, the
//!    run entry enters [`ServiceRunGuard::enter`] with its chosen [`ServiceBinding`]
//!    (full/JIT hosts call [`full_binding`]; restricted AOT entries pass only their
//!    proven descriptors).
//! 2. **Startup reset & context setup:** Run startup resets conversations and producers,
//!    calls [`ServiceRunGuard::reset_services`] (running only the selected families'
//!    teardown hooks in canonical `faber_leaf::reset_execution_state` order), clears
//!    CLI usage, and calls [`ServiceRunGuard::install_process_context`] (which installs
//!    `argv` and `script_path` only when [`ProcessContextHooks`] are bound).
//! 3. **Execution & `sermo` reply completion:** The guard keeps the selected binding
//!    installed in thread-local state across route recognition, opener classification,
//!    leaf dispatch, optional external fallback, and reply materialization/completion.
//!    Downstream `#1890` reads [`active`] from `sermo.rs` and `sermo_wire.rs`.
//! 4. **Ordered teardown:** Run exit resets conversations and producers first (clearing
//!    arena-backed handles while the arena is still live), then calls
//!    [`ServiceRunGuard::reset_services`] for the selected families in canonical order,
//!    drops the arena, flushes stdout, and drops the guard. Dropping [`ServiceRunGuard`]
//!    unconditionally restores the previously active binding (including on unwind),
//!    keeping nested in-process runs and unit tests isolated.

#[cfg(test)]
#[path = "services_test.rs"]
mod tests;

use std::borrow::Cow;
use std::cell::Cell;

use faber_leaf::registry::{FallbackDescriptor, ServiceDescriptor, ServiceFamily, ServiceRegistry};
use faber_leaf::{Arg, LeafError, Reply};

/// Core in-process built-in route names owned by `sermo.rs` rather than `faber-leaf`.
pub const CORE_BUILTINS: &[&str] = &[
    "faber:exit",
    "processus:exi",
    "faber:echo",
    "runtime:echo",
    "runtime:has_static_route",
    "runtime:invoke_static_route",
];

/// Whether `route` is the process-ending exit builtin (`faber:exit` or `processus:exi`).
#[must_use]
pub fn is_exit_route(route: &str) -> bool {
    matches!(route, "faber:exit" | "processus:exi")
}

/// Whether `route` is the echo builtin (`faber:echo` or `runtime:echo`).
#[must_use]
pub fn is_echo_route(route: &str) -> bool {
    matches!(route, "faber:echo" | "runtime:echo")
}

/// Whether `route` is a static-route introspection or invocation builtin.
#[must_use]
pub fn is_static_route_builtin(route: &str) -> bool {
    matches!(
        route,
        "runtime:has_static_route" | "runtime:invoke_static_route"
    )
}

/// Whether `route` is a core in-process builtin rather than a leaf service route.
#[must_use]
pub fn is_builtin_route(route: &str) -> bool {
    is_exit_route(route) || is_echo_route(route) || is_static_route_builtin(route)
}

/// Optional process-context installation hooks bound only when `process` is selected.
#[derive(Copy, Clone)]
pub struct ProcessContextHooks {
    /// Install run arguments for `processus:argumenta`.
    pub install_argv: fn(Vec<String>),
    /// Install optional script path for `processus:scriptum`.
    pub install_script_path: fn(Option<String>),
}

/// Reference process-context hooks targeting `faber_leaf::process`.
///
/// Restricted bindings without the `process` service family omit these hooks so
/// they create no relocation to `faber_leaf::process::install_*`.
pub const PROCESS_CONTEXT_HOOKS: ProcessContextHooks = ProcessContextHooks {
    install_argv: faber_leaf::process::install_argv,
    install_script_path: faber_leaf::process::install_script_path,
};

/// Selected leaf service registry and optional lifecycle hooks for one CLIF run.
#[derive(Copy, Clone)]
pub struct ServiceBinding {
    registry: ServiceRegistry<'static>,
    process_context: Option<ProcessContextHooks>,
    allow_scoped_external: bool,
    wire_stream_enabled: bool,
}

impl ServiceBinding {
    /// Empty binding with no leaf services, no transport fallbacks, and no process hooks.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            registry: ServiceRegistry::empty(),
            process_context: None,
            allow_scoped_external: false,
            wire_stream_enabled: false,
        }
    }

    /// Restricted binding containing only the given leaf service descriptors.
    #[must_use]
    pub const fn from_services(services: &'static [ServiceDescriptor]) -> Self {
        Self {
            registry: ServiceRegistry::from_services(services),
            process_context: None,
            allow_scoped_external: false,
            wire_stream_enabled: false,
        }
    }

    /// Binding wrapping an explicit [`ServiceRegistry`] (services and optional fallbacks).
    #[must_use]
    pub const fn new(registry: ServiceRegistry<'static>) -> Self {
        Self {
            registry,
            process_context: None,
            allow_scoped_external: false,
            wire_stream_enabled: false,
        }
    }

    /// Attach explicit service and fallback slices.
    #[must_use]
    pub const fn with_services_and_fallbacks(
        services: &'static [ServiceDescriptor],
        fallbacks: &'static [FallbackDescriptor],
    ) -> Self {
        Self {
            registry: ServiceRegistry::new(services, fallbacks),
            process_context: None,
            allow_scoped_external: false,
            wire_stream_enabled: false,
        }
    }

    /// Enable or replace the process-context installation hooks (`argv`, `script_path`).
    #[must_use]
    pub const fn with_process_context(mut self, hooks: ProcessContextHooks) -> Self {
        self.process_context = Some(hooks);
        self
    }

    /// Control whether unmatched scoped `@owner/pkg:...` routes are accepted when opening
    /// conversations.
    #[must_use]
    pub const fn with_scoped_external(mut self, enabled: bool) -> Self {
        self.allow_scoped_external = enabled;
        self
    }

    /// Control whether `sermo_wire` channel streaming may be attached to external routes.
    #[must_use]
    pub const fn with_wire_stream(mut self, enabled: bool) -> Self {
        self.wire_stream_enabled = enabled;
        self
    }

    /// Underlying leaf service registry.
    #[must_use]
    pub const fn registry(&self) -> ServiceRegistry<'static> {
        self.registry
    }

    /// Whether unmatched scoped `@owner/pkg:...` routes are permitted by this binding.
    #[must_use]
    pub const fn allows_scoped_external(&self) -> bool {
        self.allow_scoped_external
    }

    /// Whether live `faber:channel` wire streaming is enabled for this binding.
    #[must_use]
    pub const fn wire_stream_enabled(&self) -> bool {
        self.wire_stream_enabled
    }

    /// Whether process-context installation hooks (`argv`, `script_path`) are attached.
    #[must_use]
    pub const fn has_process_context(&self) -> bool {
        self.process_context.is_some()
    }

    /// Normalize a canonical `faber:<family>/<op>` route using only selected descriptors.
    #[must_use]
    pub fn normalize_route<'r>(&self, route: &'r str) -> Cow<'r, str> {
        self.registry.normalize_route(route)
    }

    /// Return the owning leaf family for `route`, if registered in this binding.
    #[must_use]
    pub fn family_of(&self, route: &str) -> Option<ServiceFamily> {
        self.registry.family_of(route)
    }

    /// Whether `route` is claimed by a selected leaf descriptor.
    #[must_use]
    pub fn is_leaf_route(&self, route: &str) -> bool {
        self.registry.is_route(route)
    }

    /// Whether `sermo` should accept opening a conversation on `route` under this binding.
    #[must_use]
    pub fn recognizes_route(&self, route: &str) -> bool {
        is_builtin_route(route)
            || self.registry.is_route(route)
            || (self.allow_scoped_external && route.starts_with('@'))
    }

    /// Dispatch `route` synchronously to the first matching selected leaf descriptor.
    pub fn serve_leaf(&self, route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
        self.registry.serve(route, args)
    }

    /// Whether an unmatched scoped route has an active fallback in this binding.
    #[must_use]
    pub fn has_external_fallback(&self, route: &str) -> bool {
        self.allow_scoped_external && self.registry.has_external_fallback(route)
    }

    /// Forward an unmatched scoped route over the first active fallback in this binding.
    pub fn serve_external_fallback(
        &self,
        route: &str,
        args: &[Arg],
    ) -> Option<Result<Reply, LeafError>> {
        if !self.allow_scoped_external {
            return None;
        }
        self.registry.serve_external_fallback(route, args)
    }

    /// Install run `argv` and optional `script_path` if process-context hooks are bound.
    pub fn install_process_context(&self, arguments: Vec<String>, script_path: Option<String>) {
        if let Some(hooks) = self.process_context {
            (hooks.install_argv)(arguments);
            (hooks.install_script_path)(script_path);
        }
    }

    /// Reset only the stateful families present in this binding, in canonical teardown order.
    pub fn reset_services(&self) {
        self.registry.reset_execution_state();
    }
}

/// Full reference binding containing all 12 leaf families, both external fallbacks,
/// process-context hooks, scoped external routing, and wire streaming.
///
/// Kept separate from [`ServiceBinding`]'s restricted constructors and [`active`] so
/// restricted AOT executables never reference `full_registry`.
#[must_use]
pub fn full_binding() -> ServiceBinding {
    ServiceBinding::new(faber_leaf::registry::full_registry())
        .with_process_context(PROCESS_CONTEXT_HOOKS)
        .with_scoped_external(true)
        .with_wire_stream(true)
}

thread_local! {
    static ACTIVE_BINDING: Cell<Option<ServiceBinding>> = const { Cell::new(None) };
}

/// Currently installed per-run service binding for this thread, if any.
///
/// Returns `None` outside an active [`ServiceRunGuard`]; never implicitly falls back
/// to [`full_binding`] so restricted builds do not pull in unselected families.
#[must_use]
pub fn active() -> Option<ServiceBinding> {
    ACTIVE_BINDING.with(Cell::get)
}

/// Scope guard keeping a [`ServiceBinding`] installed across startup, execution, and teardown.
///
/// Reset ordering remains explicit via [`Self::reset_services`] so callers always run
/// conversation and producer teardown before leaf teardown and arena release. Dropping
/// the guard unconditionally restores the previous binding (including during unwinding).
pub struct ServiceRunGuard {
    previous: Option<ServiceBinding>,
    binding: ServiceBinding,
}

impl ServiceRunGuard {
    /// Install `binding` as the active service binding for the current run.
    #[must_use]
    pub fn enter(binding: ServiceBinding) -> Self {
        let previous = ACTIVE_BINDING.with(|slot| slot.replace(Some(binding)));
        Self { previous, binding }
    }

    /// Return the binding owned by this guard.
    #[must_use]
    pub const fn binding(&self) -> ServiceBinding {
        self.binding
    }

    /// Execute selected families' teardown hooks in canonical order.
    pub fn reset_services(&self) {
        self.binding.reset_services();
    }

    /// Install process `argv` and optional `script_path` if bound on this run.
    pub fn install_process_context(&self, arguments: Vec<String>, script_path: Option<String>) {
        self.binding.install_process_context(arguments, script_path);
    }
}

impl Drop for ServiceRunGuard {
    fn drop(&mut self) {
        ACTIVE_BINDING.with(|slot| slot.set(self.previous));
    }
}

/// Run `body` with `binding` installed as the active per-run service binding.
pub fn with_binding<R>(binding: ServiceBinding, body: impl FnOnce(&ServiceRunGuard) -> R) -> R {
    let guard = ServiceRunGuard::enter(binding);
    body(&guard)
}
