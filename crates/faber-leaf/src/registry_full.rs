//! Full reference registry containing every native service family and fallback transport.
//!
//! Separated from `registry.rs` so restricted consumers that reference only
//! individual `*_SERVICE` descriptors never create relocations to this table.

use super::{
    CHANNEL_FALLBACK, CHANNEL_SERVICE, CLOCK_SERVICE, DB_SERVICE, ENTROPY_SERVICE, FS_SERVICE,
    FallbackDescriptor, HTTP_SERVICE, MACHINE_SERVICE, MESH_FALLBACK, MESH_SERVICE,
    PROCESS_SERVICE, STDIO_SERVICE, ServiceDescriptor, ServiceRegistry, TCP_SERVICE,
    WEBSOCKET_SERVICE,
};

/// All 12 built-in service descriptors in canonical first-match dispatch order.
pub const ALL_SERVICES: &[ServiceDescriptor] = &[
    DB_SERVICE,
    FS_SERVICE,
    STDIO_SERVICE,
    PROCESS_SERVICE,
    CLOCK_SERVICE,
    ENTROPY_SERVICE,
    TCP_SERVICE,
    HTTP_SERVICE,
    MACHINE_SERVICE,
    WEBSOCKET_SERVICE,
    CHANNEL_SERVICE,
    MESH_SERVICE,
];

/// All built-in external transport fallbacks in canonical precedence order.
pub const ALL_FALLBACKS: &[FallbackDescriptor] = &[CHANNEL_FALLBACK, MESH_FALLBACK];

/// Reference registry containing all 12 service families and both external transport fallbacks.
///
/// Intended for JIT execution, unbounded hosts, tests, and the top-level
/// `faber_leaf::{normalize_route, is_route, serve, reset_execution_state}` compatibility API.
#[must_use]
pub const fn full_registry() -> ServiceRegistry<'static> {
    ServiceRegistry::new(ALL_SERVICES, ALL_FALLBACKS)
}
