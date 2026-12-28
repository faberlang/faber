//! Composable, independently referenceable native service descriptors and registry.
//!
//! # Linker constraint
//!
//! Restricted consumers (for example AOT executables that only use console I/O)
//! construct a [`ServiceRegistry`] from individual `pub const *_SERVICE` descriptors
//! such as [`STDIO_SERVICE`], without referencing [`full_registry`], [`ALL_SERVICES`],
//! [`ALL_FALLBACKS`], or `crate::reset_execution_state`. Each descriptor references
//! only its own family's normalizer, membership predicate, synchronous dispatcher,
//! and optional reset hook, so dead-stripping drops unselected leaf families cleanly.
//!
//! # Core built-ins and transport fallbacks
//!
//! Process exit (`faber:exit` / `processus:exi`), echo (`faber:echo` / `runtime:echo`),
//! and static-route builtins (`runtime:has_static_route` / `runtime:invoke_static_route`)
//! are intentionally outside this registry and remain owned by host adapters.
//! External scoped-route fallback (`@owner/pkg:...`) is composed explicitly via
//! [`CHANNEL_FALLBACK`] and [`MESH_FALLBACK`].

#[path = "registry_meta.rs"]
mod meta;

#[path = "registry_normalize.rs"]
mod normalize;

#[path = "registry_full.rs"]
mod full;

#[cfg(test)]
#[path = "registry_test.rs"]
mod tests;

pub use full::{ALL_FALLBACKS, ALL_SERVICES, full_registry};
pub use meta::{SERVICE_REGISTRY_VERSION, ServiceEntrypoints, ServiceFamily};
pub use normalize::{
    normalize_channel, normalize_clock, normalize_db, normalize_entropy, normalize_fs,
    normalize_http, normalize_machine, normalize_mesh, normalize_process, normalize_stdio,
    normalize_tcp, normalize_websocket, reset_fs, reset_machine, reset_process,
};

use std::borrow::Cow;

use crate::error::LeafError;
use crate::value::{Arg, Reply};

/// Normalize a canonical `faber:<family>/<op>` route for one family, leaving all other
/// spellings borrowed unchanged.
pub type NormalizeRouteFn = for<'r> fn(&'r str) -> Cow<'r, str>;

/// Pure route-membership predicate for a normalized route name.
pub type IsRouteFn = fn(&str) -> bool;

/// Synchronous dispatcher: `None` declines ownership; `Some` carries success or failure.
pub type ServeFn = fn(&str, &[Arg]) -> Option<Result<Reply, LeafError>>;

/// Execution-boundary teardown hook for one stateful family.
pub type ResetFn = fn();

/// Pure predicate reporting whether an external transport fallback currently has an active target.
pub type HasFallbackFn = fn() -> bool;

/// Forward an unmatched scoped `@owner/pkg:...` route over an external transport fallback.
pub type ServeFallbackFn = fn(&str, &[Arg]) -> Option<Result<Reply, LeafError>>;

/// Independently referenceable descriptor for one native leaf service family.
#[derive(Copy, Clone)]
pub struct ServiceDescriptor {
    /// Stable family identity.
    pub family: ServiceFamily,
    /// Canonical first-match dispatch rank (`0..=11`).
    pub dispatch_rank: u8,
    /// Canonical teardown rank matching `faber_leaf::reset_execution_state`, or `None` if stateless.
    pub teardown_rank: Option<u8>,
    /// Canonical `faber:<family>/<op>` segments claimed by this family.
    pub canonical_families: &'static [&'static str],
    /// Legacy `<prefix>:<op>` prefixes owned by this family.
    pub legacy_prefixes: &'static [&'static str],
    /// Per-family canonical-to-legacy route normalizer.
    pub normalize_route: NormalizeRouteFn,
    /// Exact membership predicate over normalized route spellings.
    pub is_route: IsRouteFn,
    /// Synchronous dispatcher over normalized route spellings.
    pub serve: ServeFn,
    /// Optional execution-boundary reset hook for this family's process-global state.
    pub reset: Option<ResetFn>,
}

/// Independently referenceable descriptor for an external scoped-route transport fallback.
#[derive(Copy, Clone)]
pub struct FallbackDescriptor {
    /// Transport family supplying this fallback.
    pub family: ServiceFamily,
    /// Canonical precedence rank (`0` = channel default peer, `1` = mesh fallback node).
    pub precedence_rank: u8,
    /// Whether this fallback currently has an active target.
    pub has_fallback: HasFallbackFn,
    /// Attempt to forward an unmatched scoped route (`@owner/pkg:...`).
    pub serve_fallback: ServeFallbackFn,
}

/// Descriptor for the database service family (`db:*`).
pub const DB_SERVICE: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Db,
    dispatch_rank: ServiceFamily::Db.dispatch_rank(),
    teardown_rank: ServiceFamily::Db.teardown_rank(),
    canonical_families: ServiceFamily::Db.canonical_families(),
    legacy_prefixes: ServiceFamily::Db.legacy_prefixes(),
    normalize_route: normalize_db,
    is_route: crate::db::is_route,
    serve: crate::db::serve,
    reset: Some(crate::db::reset_handles),
};

/// Descriptor for the filesystem service family (`solum:*`, `seratura:*`, `package_fs:*`, `file_reader:*`).
pub const FS_SERVICE: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Fs,
    dispatch_rank: ServiceFamily::Fs.dispatch_rank(),
    teardown_rank: ServiceFamily::Fs.teardown_rank(),
    canonical_families: ServiceFamily::Fs.canonical_families(),
    legacy_prefixes: ServiceFamily::Fs.legacy_prefixes(),
    normalize_route: normalize_fs,
    is_route: crate::fs::is_route,
    serve: crate::fs::serve,
    reset: Some(reset_fs),
};

/// Descriptor for the console/stdio service family (`consolum:*`).
pub const STDIO_SERVICE: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Stdio,
    dispatch_rank: ServiceFamily::Stdio.dispatch_rank(),
    teardown_rank: ServiceFamily::Stdio.teardown_rank(),
    canonical_families: ServiceFamily::Stdio.canonical_families(),
    legacy_prefixes: ServiceFamily::Stdio.legacy_prefixes(),
    normalize_route: normalize_stdio,
    is_route: crate::stdio::is_route,
    serve: crate::stdio::serve,
    reset: None,
};

/// Descriptor for the process service family (`processus:*`).
pub const PROCESS_SERVICE: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Process,
    dispatch_rank: ServiceFamily::Process.dispatch_rank(),
    teardown_rank: ServiceFamily::Process.teardown_rank(),
    canonical_families: ServiceFamily::Process.canonical_families(),
    legacy_prefixes: ServiceFamily::Process.legacy_prefixes(),
    normalize_route: normalize_process,
    is_route: crate::process::is_route,
    serve: crate::process::serve,
    reset: Some(reset_process),
};

/// Descriptor for the clock service family (`tempus:*`).
pub const CLOCK_SERVICE: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Clock,
    dispatch_rank: ServiceFamily::Clock.dispatch_rank(),
    teardown_rank: ServiceFamily::Clock.teardown_rank(),
    canonical_families: ServiceFamily::Clock.canonical_families(),
    legacy_prefixes: ServiceFamily::Clock.legacy_prefixes(),
    normalize_route: normalize_clock,
    is_route: crate::clock::is_route,
    serve: crate::clock::serve,
    reset: None,
};

/// Descriptor for the entropy service family (`aleator:*`).
pub const ENTROPY_SERVICE: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Entropy,
    dispatch_rank: ServiceFamily::Entropy.dispatch_rank(),
    teardown_rank: ServiceFamily::Entropy.teardown_rank(),
    canonical_families: ServiceFamily::Entropy.canonical_families(),
    legacy_prefixes: ServiceFamily::Entropy.legacy_prefixes(),
    normalize_route: normalize_entropy,
    is_route: crate::entropy::is_route,
    serve: crate::entropy::serve,
    reset: Some(crate::entropy::reset_seed),
};

/// Descriptor for the TCP/TLS service family (`caelum:*`).
pub const TCP_SERVICE: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Tcp,
    dispatch_rank: ServiceFamily::Tcp.dispatch_rank(),
    teardown_rank: ServiceFamily::Tcp.teardown_rank(),
    canonical_families: ServiceFamily::Tcp.canonical_families(),
    legacy_prefixes: ServiceFamily::Tcp.legacy_prefixes(),
    normalize_route: normalize_tcp,
    is_route: crate::tcp::is_route,
    serve: crate::tcp::serve,
    reset: Some(crate::tcp::reset_handles),
};

/// Descriptor for the HTTP service family (`http:*`).
pub const HTTP_SERVICE: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Http,
    dispatch_rank: ServiceFamily::Http.dispatch_rank(),
    teardown_rank: ServiceFamily::Http.teardown_rank(),
    canonical_families: ServiceFamily::Http.canonical_families(),
    legacy_prefixes: ServiceFamily::Http.legacy_prefixes(),
    normalize_route: normalize_http,
    is_route: crate::http::is_route,
    serve: crate::http::serve,
    reset: Some(crate::http::reset_handles),
};

/// Descriptor for the machine telemetry service family (`machina:*`).
pub const MACHINE_SERVICE: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Machine,
    dispatch_rank: ServiceFamily::Machine.dispatch_rank(),
    teardown_rank: ServiceFamily::Machine.teardown_rank(),
    canonical_families: ServiceFamily::Machine.canonical_families(),
    legacy_prefixes: ServiceFamily::Machine.legacy_prefixes(),
    normalize_route: normalize_machine,
    is_route: crate::machine::is_route,
    serve: crate::machine::serve,
    reset: Some(reset_machine),
};

/// Descriptor for the WebSocket service family (`websocket:*`).
pub const WEBSOCKET_SERVICE: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Websocket,
    dispatch_rank: ServiceFamily::Websocket.dispatch_rank(),
    teardown_rank: ServiceFamily::Websocket.teardown_rank(),
    canonical_families: ServiceFamily::Websocket.canonical_families(),
    legacy_prefixes: ServiceFamily::Websocket.legacy_prefixes(),
    normalize_route: normalize_websocket,
    is_route: crate::websocket::is_route,
    serve: crate::websocket::serve,
    reset: Some(crate::websocket::reset_handles),
};

/// Descriptor for the channel service family (`channel:*`).
pub const CHANNEL_SERVICE: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Channel,
    dispatch_rank: ServiceFamily::Channel.dispatch_rank(),
    teardown_rank: ServiceFamily::Channel.teardown_rank(),
    canonical_families: ServiceFamily::Channel.canonical_families(),
    legacy_prefixes: ServiceFamily::Channel.legacy_prefixes(),
    normalize_route: normalize_channel,
    is_route: crate::channel::is_route,
    serve: crate::channel::serve,
    reset: Some(crate::channel::reset_handles),
};

/// Descriptor for the mesh routing service family (`mesh:*`).
pub const MESH_SERVICE: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Mesh,
    dispatch_rank: ServiceFamily::Mesh.dispatch_rank(),
    teardown_rank: ServiceFamily::Mesh.teardown_rank(),
    canonical_families: ServiceFamily::Mesh.canonical_families(),
    legacy_prefixes: ServiceFamily::Mesh.legacy_prefixes(),
    normalize_route: normalize_mesh,
    is_route: crate::mesh::is_route,
    serve: crate::mesh::serve,
    reset: Some(crate::mesh::reset_handles),
};

/// External scoped-route fallback descriptor for the `faber:channel` default peer.
pub const CHANNEL_FALLBACK: FallbackDescriptor = FallbackDescriptor {
    family: ServiceFamily::Channel,
    precedence_rank: 0,
    has_fallback: crate::channel::has_default_peer,
    serve_fallback: crate::channel::call_default_peer,
};

/// External scoped-route fallback descriptor for the active `faber:mesh` node.
pub const MESH_FALLBACK: FallbackDescriptor = FallbackDescriptor {
    family: ServiceFamily::Mesh,
    precedence_rank: 1,
    has_fallback: crate::mesh::has_fallback_node,
    serve_fallback: crate::mesh::call_external_route,
};

/// Composed, allocation-free registry of selected service descriptors and transport fallbacks.
///
/// Dispatch preserves the caller's slice order (first match wins, and a recognized error
/// returns `Some(Err(..))` immediately without trying another descriptor).
/// Teardown always runs unique family reset hooks in canonical `teardown_rank` order
/// matching `faber_leaf::reset_execution_state`.
#[derive(Copy, Clone)]
pub struct ServiceRegistry<'a> {
    services: &'a [ServiceDescriptor],
    fallbacks: &'a [FallbackDescriptor],
}

impl<'a> ServiceRegistry<'a> {
    /// Registry with no service families and no external transport fallbacks.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            services: &[],
            fallbacks: &[],
        }
    }

    /// Registry containing only the given service descriptors and no transport fallbacks.
    #[must_use]
    pub const fn from_services(services: &'a [ServiceDescriptor]) -> Self {
        Self {
            services,
            fallbacks: &[],
        }
    }

    /// Registry containing explicit service descriptors and external transport fallbacks.
    #[must_use]
    pub const fn new(
        services: &'a [ServiceDescriptor],
        fallbacks: &'a [FallbackDescriptor],
    ) -> Self {
        Self {
            services,
            fallbacks,
        }
    }

    /// Selected service descriptors in dispatch order.
    #[must_use]
    pub const fn services(&self) -> &'a [ServiceDescriptor] {
        self.services
    }

    /// Selected external transport fallback descriptors in precedence order.
    #[must_use]
    pub const fn fallbacks(&self) -> &'a [FallbackDescriptor] {
        self.fallbacks
    }

    /// Whether no services and no fallbacks are registered.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.services.is_empty() && self.fallbacks.is_empty()
    }

    /// Whether `family` is present in this registry.
    #[must_use]
    pub fn has_family(&self, family: ServiceFamily) -> bool {
        self.services.iter().any(|desc| desc.family == family)
    }

    /// Normalize a canonical `faber:<family>/<op>` route using the first matching descriptor.
    ///
    /// Legacy spellings and routes outside this registry are returned borrowed unchanged.
    #[must_use]
    pub fn normalize_route<'r>(&self, route: &'r str) -> Cow<'r, str> {
        if !route.starts_with("faber:") {
            return Cow::Borrowed(route);
        }
        for desc in self.services {
            let normalized = (desc.normalize_route)(route);
            if normalized.as_ref() != route {
                return normalized;
            }
        }
        Cow::Borrowed(route)
    }

    /// Return the family of the first descriptor that recognizes `route`.
    #[must_use]
    pub fn family_of(&self, route: &str) -> Option<ServiceFamily> {
        let has_canonical_prefix = route.starts_with("faber:");
        self.services.iter().find_map(|desc| {
            let matched = if has_canonical_prefix {
                let normalized = (desc.normalize_route)(route);
                (desc.is_route)(&normalized)
            } else {
                (desc.is_route)(route)
            };
            matched.then_some(desc.family)
        })
    }

    /// Test whether any registered service descriptor claims `route`.
    #[must_use]
    pub fn is_route(&self, route: &str) -> bool {
        self.family_of(route).is_some()
    }

    /// Dispatch `route` to the first registered descriptor that recognizes it.
    ///
    /// A recognized failure returns `Some(Err(..))` immediately without consulting
    /// later descriptors.
    pub fn serve(&self, route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
        let has_canonical_prefix = route.starts_with("faber:");
        self.services.iter().find_map(|desc| {
            if has_canonical_prefix {
                let normalized = (desc.normalize_route)(route);
                (desc.serve)(&normalized, args)
            } else {
                (desc.serve)(route, args)
            }
        })
    }

    /// Whether an unmatched scoped route (`@owner/pkg:...`) has an active fallback transport.
    #[must_use]
    pub fn has_external_fallback(&self, route: &str) -> bool {
        route.starts_with('@') && self.fallbacks.iter().any(|fb| (fb.has_fallback)())
    }

    /// Forward an unmatched scoped route (`@owner/pkg:...`) across the first active fallback.
    pub fn serve_external_fallback(
        &self,
        route: &str,
        args: &[Arg],
    ) -> Option<Result<Reply, LeafError>> {
        if !route.starts_with('@') {
            return None;
        }
        self.fallbacks
            .iter()
            .find_map(|fb| (fb.serve_fallback)(route, args))
    }

    /// Collect the ordered, deduplicated reset hooks for this registry.
    ///
    /// When a family appears more than once in `services`, its first entry supplies
    /// the hook. Ordering follows ascending `(teardown_rank, first_index)`.
    #[must_use]
    pub fn teardown_hooks(&self) -> Vec<(ServiceFamily, u8, ResetFn)> {
        if self.services.is_empty() {
            return Vec::new();
        }
        let mut seen_families = 0_u32;
        let mut hooks: Vec<(u8, usize, ServiceFamily, ResetFn)> = Vec::new();
        for (index, desc) in self.services.iter().enumerate() {
            let bit = 1_u32 << u32::from(desc.family.dispatch_rank());
            if seen_families & bit != 0 {
                continue;
            }
            seen_families |= bit;
            if let (Some(rank), Some(reset)) = (desc.teardown_rank, desc.reset) {
                hooks.push((rank, index, desc.family, reset));
            }
        }
        // PERF: At most 12 service families exist; an inline insertion sort avoids
        // instantiating std's `driftsort` machinery in minimal dead-stripped binaries.
        for i in 1..hooks.len() {
            let mut j = i;
            while j > 0 && (hooks[j].0, hooks[j].1) < (hooks[j - 1].0, hooks[j - 1].1) {
                hooks.swap(j, j - 1);
                j -= 1;
            }
        }
        hooks
            .into_iter()
            .map(|(rank, _, family, reset)| (family, rank, reset))
            .collect()
    }

    /// Execute all selected families' teardown hooks in canonical `teardown_rank` order.
    pub fn reset_execution_state(&self) {
        if self.services.is_empty() {
            return;
        }
        for (_, _, reset) in self.teardown_hooks() {
            reset();
        }
    }
}

/// Sort an arbitrary descriptor slice into canonical `(dispatch_rank, original_index)` order.
#[must_use]
pub fn sort_by_dispatch_rank(services: &[ServiceDescriptor]) -> Vec<ServiceDescriptor> {
    let mut indexed: Vec<(usize, ServiceDescriptor)> =
        services.iter().copied().enumerate().collect();
    // PERF: Descriptor slices are small (≤12 families); avoid `driftsort` codegen.
    for i in 1..indexed.len() {
        let mut j = i;
        while j > 0
            && (indexed[j].1.dispatch_rank, indexed[j].0)
                < (indexed[j - 1].1.dispatch_rank, indexed[j - 1].0)
        {
            indexed.swap(j, j - 1);
            j -= 1;
        }
    }
    indexed.into_iter().map(|(_, desc)| desc).collect()
}
