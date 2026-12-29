//! Pure versioned metadata for composable `faber-leaf` service families.
//!
//! This module contains zero function pointers and zero references to leaf
//! implementation modules, so callers can inspect family identities, canonical
//! dispatch/teardown ordering, and deterministic symbol names without creating
//! static linker relocations to any leaf.

/// Schema version for [`ServiceFamily`], [`ServiceEntrypoints`], and descriptor contracts.
pub const SERVICE_REGISTRY_VERSION: u32 = 1;

/// Independently linkable native effect service families in canonical dispatch order.
///
/// The discriminant values match the canonical `dispatch_rank` order. Teardown
/// order is distinct and defined by [`Self::teardown_rank`], matching
/// `faber_leaf::reset_execution_state`.
///
/// There is intentionally no `ServiceFamily -> ServiceDescriptor` lookup method:
/// such a match would strongly reference every leaf family and defeat static
/// dead-stripping. Callers select concrete `pub const *_SERVICE` descriptors
/// from `crate::registry` directly.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ServiceFamily {
    /// SQLite sessions, prepared statements, and transactions (`db:*`).
    Db = 0,
    /// Filesystem, lexical paths, file readers, advisory locks, and confined reads.
    Fs = 1,
    /// Console byte/text I/O and terminal controls (`consolum:*`).
    Stdio = 2,
    /// Child processes, process pool, argv, script path, env, and cwd (`processus:*`).
    Process = 3,
    /// Wall/monotonic/process clocks and sleep (`tempus:*`).
    Clock = 4,
    /// Seedable RNG and OS-backed bytes/UUIDs (`aleator:*`).
    Entropy = 5,
    /// Blocking TCP/TLS listeners and streams (`caelum:*`).
    Tcp = 6,
    /// HTTP/1.1 client/server resources (`http:*`).
    Http = 7,
    /// Host telemetry snapshots and capability provider (`machina:*`).
    Machine = 8,
    /// WebSocket connections and upgrades (`websocket:*`).
    Websocket = 9,
    /// Non-blocking Unix/TCP/TLS/WebSocket multiplexed channels (`channel:*`).
    Channel = 10,
    /// Multi-hop Unix/TCP/TLS/WebSocket link-state routing mesh (`mesh:*`).
    Mesh = 11,
}

/// All service families in canonical dispatch order.
const ALL_FAMILIES: &[ServiceFamily] = &[
    ServiceFamily::Db,
    ServiceFamily::Fs,
    ServiceFamily::Stdio,
    ServiceFamily::Process,
    ServiceFamily::Clock,
    ServiceFamily::Entropy,
    ServiceFamily::Tcp,
    ServiceFamily::Http,
    ServiceFamily::Machine,
    ServiceFamily::Websocket,
    ServiceFamily::Channel,
    ServiceFamily::Mesh,
];

/// Deterministic, link-safe symbol metadata for one service family's entry points.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ServiceEntrypoints {
    /// Stable lowercase family identifier (matches [`ServiceFamily::id`]).
    pub family_id: &'static str,
    /// Public descriptor constant path in `faber_leaf::registry`.
    pub descriptor_symbol: &'static str,
    /// Public per-family route normalizer function path in `faber_leaf::registry`.
    pub normalize_symbol: &'static str,
    /// Public route-membership predicate path in `faber_leaf`.
    pub is_route_symbol: &'static str,
    /// Public synchronous dispatcher path in `faber_leaf`.
    pub serve_symbol: &'static str,
    /// Optional teardown hook path called for this family, if stateful.
    pub reset_symbol: Option<&'static str>,
    /// Underlying module reset functions executed by `reset_symbol`, in exact order.
    pub sub_reset_symbols: &'static [&'static str],
}

impl ServiceFamily {
    /// Every defined service family in canonical dispatch order.
    #[must_use]
    pub const fn all() -> &'static [Self] {
        ALL_FAMILIES
    }

    /// Stable lowercase identifier for serialization, AOT manifests, and diagnostics.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Db => "db",
            Self::Fs => "fs",
            Self::Stdio => "stdio",
            Self::Process => "process",
            Self::Clock => "clock",
            Self::Entropy => "entropy",
            Self::Tcp => "tcp",
            Self::Http => "http",
            Self::Machine => "machine",
            Self::Websocket => "websocket",
            Self::Channel => "channel",
            Self::Mesh => "mesh",
        }
    }

    /// Look up a service family by its stable lowercase identifier.
    #[must_use]
    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "db" => Some(Self::Db),
            "fs" => Some(Self::Fs),
            "stdio" => Some(Self::Stdio),
            "process" => Some(Self::Process),
            "clock" => Some(Self::Clock),
            "entropy" => Some(Self::Entropy),
            "tcp" => Some(Self::Tcp),
            "http" => Some(Self::Http),
            "machine" => Some(Self::Machine),
            "websocket" => Some(Self::Websocket),
            "channel" => Some(Self::Channel),
            "mesh" => Some(Self::Mesh),
            _ => None,
        }
    }

    /// Canonical first-match dispatch rank (`0..=11`), matching the reference leaf order.
    #[must_use]
    pub const fn dispatch_rank(self) -> u8 {
        self as u8
    }

    /// Canonical teardown rank matching `faber_leaf::reset_execution_state`, or `None` for
    /// families that have no execution-boundary reset hook.
    #[must_use]
    pub const fn teardown_rank(self) -> Option<u8> {
        match self {
            Self::Entropy => Some(0),
            Self::Process => Some(1),
            Self::Tcp => Some(2),
            Self::Fs => Some(3),
            Self::Http => Some(4),
            Self::Machine => Some(5),
            Self::Websocket => Some(6),
            Self::Channel => Some(7),
            Self::Mesh => Some(8),
            Self::Db => Some(9),
            Self::Stdio | Self::Clock => None,
        }
    }

    /// Canonical `faber:<family>/<op>` family segments normalized by this family.
    #[must_use]
    pub const fn canonical_families(self) -> &'static [&'static str] {
        match self {
            Self::Db => &["db"],
            Self::Fs => &["fs", "lock", "package_fs"],
            Self::Stdio => &["console", "stdio"],
            Self::Process => &["process"],
            Self::Clock => &["clock"],
            Self::Entropy => &["entropy"],
            Self::Tcp => &["tcp"],
            Self::Http => &["http"],
            Self::Machine => &["machine"],
            Self::Websocket => &["websocket"],
            Self::Channel => &["channel"],
            Self::Mesh => &["mesh"],
        }
    }

    /// Legacy `<prefix>:<op>` prefixes owned by this family.
    #[must_use]
    pub const fn legacy_prefixes(self) -> &'static [&'static str] {
        match self {
            Self::Db => &["db:"],
            Self::Fs => &["seratura:", "solum:", "package_fs:", "file_reader:"],
            Self::Stdio => &["consolum:"],
            Self::Process => &["processus:"],
            Self::Clock => &["tempus:"],
            Self::Entropy => &["aleator:"],
            Self::Tcp => &["caelum:"],
            Self::Http => &["http:"],
            Self::Machine => &["machina:"],
            Self::Websocket => &["websocket:"],
            Self::Channel => &["channel:"],
            Self::Mesh => &["mesh:"],
        }
    }

    /// Deterministic symbol metadata mapping this family to its linkable entry points.
    #[must_use]
    pub const fn entrypoints(self) -> ServiceEntrypoints {
        match self {
            Self::Db => ServiceEntrypoints {
                family_id: "db",
                descriptor_symbol: "faber_leaf::registry::DB_SERVICE",
                normalize_symbol: "faber_leaf::registry::normalize_db",
                is_route_symbol: "faber_leaf::db::is_route",
                serve_symbol: "faber_leaf::db::serve",
                reset_symbol: Some("faber_leaf::db::reset_handles"),
                sub_reset_symbols: &["faber_leaf::db::reset_handles"],
            },
            Self::Fs => ServiceEntrypoints {
                family_id: "fs",
                descriptor_symbol: "faber_leaf::registry::FS_SERVICE",
                normalize_symbol: "faber_leaf::registry::normalize_fs",
                is_route_symbol: "faber_leaf::fs::is_route",
                serve_symbol: "faber_leaf::fs::serve",
                reset_symbol: Some("faber_leaf::registry::reset_fs"),
                sub_reset_symbols: &[
                    "faber_leaf::fs_lock::reset",
                    "faber_leaf::fs::reset_readers",
                ],
            },
            Self::Stdio => ServiceEntrypoints {
                family_id: "stdio",
                descriptor_symbol: "faber_leaf::registry::STDIO_SERVICE",
                normalize_symbol: "faber_leaf::registry::normalize_stdio",
                is_route_symbol: "faber_leaf::stdio::is_route",
                serve_symbol: "faber_leaf::stdio::serve",
                reset_symbol: None,
                sub_reset_symbols: &[],
            },
            Self::Process => ServiceEntrypoints {
                family_id: "process",
                descriptor_symbol: "faber_leaf::registry::PROCESS_SERVICE",
                normalize_symbol: "faber_leaf::registry::normalize_process",
                is_route_symbol: "faber_leaf::process::is_route",
                serve_symbol: "faber_leaf::process::serve",
                reset_symbol: Some("faber_leaf::registry::reset_process"),
                sub_reset_symbols: &[
                    "faber_leaf::process::reset_argv",
                    "faber_leaf::process::reset_script_path",
                    "faber_leaf::process_pool::reset_pool",
                ],
            },
            Self::Clock => ServiceEntrypoints {
                family_id: "clock",
                descriptor_symbol: "faber_leaf::registry::CLOCK_SERVICE",
                normalize_symbol: "faber_leaf::registry::normalize_clock",
                is_route_symbol: "faber_leaf::clock::is_route",
                serve_symbol: "faber_leaf::clock::serve",
                reset_symbol: None,
                sub_reset_symbols: &[],
            },
            Self::Entropy => ServiceEntrypoints {
                family_id: "entropy",
                descriptor_symbol: "faber_leaf::registry::ENTROPY_SERVICE",
                normalize_symbol: "faber_leaf::registry::normalize_entropy",
                is_route_symbol: "faber_leaf::entropy::is_route",
                serve_symbol: "faber_leaf::entropy::serve",
                reset_symbol: Some("faber_leaf::entropy::reset_seed"),
                sub_reset_symbols: &["faber_leaf::entropy::reset_seed"],
            },
            Self::Tcp => ServiceEntrypoints {
                family_id: "tcp",
                descriptor_symbol: "faber_leaf::registry::TCP_SERVICE",
                normalize_symbol: "faber_leaf::registry::normalize_tcp",
                is_route_symbol: "faber_leaf::tcp::is_route",
                serve_symbol: "faber_leaf::tcp::serve",
                reset_symbol: Some("faber_leaf::tcp::reset_handles"),
                sub_reset_symbols: &["faber_leaf::tcp::reset_handles"],
            },
            Self::Http => ServiceEntrypoints {
                family_id: "http",
                descriptor_symbol: "faber_leaf::registry::HTTP_SERVICE",
                normalize_symbol: "faber_leaf::registry::normalize_http",
                is_route_symbol: "faber_leaf::http::is_route",
                serve_symbol: "faber_leaf::http::serve",
                reset_symbol: Some("faber_leaf::http::reset_handles"),
                sub_reset_symbols: &["faber_leaf::http::reset_handles"],
            },
            Self::Machine => ServiceEntrypoints {
                family_id: "machine",
                descriptor_symbol: "faber_leaf::registry::MACHINE_SERVICE",
                normalize_symbol: "faber_leaf::registry::normalize_machine",
                is_route_symbol: "faber_leaf::machine::is_route",
                serve_symbol: "faber_leaf::machine::serve",
                reset_symbol: Some("faber_leaf::registry::reset_machine"),
                sub_reset_symbols: &[
                    "faber_leaf::machine::reset_previous",
                    "faber_leaf::machine_capability::reset",
                ],
            },
            Self::Websocket => ServiceEntrypoints {
                family_id: "websocket",
                descriptor_symbol: "faber_leaf::registry::WEBSOCKET_SERVICE",
                normalize_symbol: "faber_leaf::registry::normalize_websocket",
                is_route_symbol: "faber_leaf::websocket::is_route",
                serve_symbol: "faber_leaf::websocket::serve",
                reset_symbol: Some("faber_leaf::websocket::reset_handles"),
                sub_reset_symbols: &["faber_leaf::websocket::reset_handles"],
            },
            Self::Channel => ServiceEntrypoints {
                family_id: "channel",
                descriptor_symbol: "faber_leaf::registry::CHANNEL_SERVICE",
                normalize_symbol: "faber_leaf::registry::normalize_channel",
                is_route_symbol: "faber_leaf::channel::is_route",
                serve_symbol: "faber_leaf::channel::serve",
                reset_symbol: Some("faber_leaf::channel::reset_handles"),
                sub_reset_symbols: &["faber_leaf::channel::reset_handles"],
            },
            Self::Mesh => ServiceEntrypoints {
                family_id: "mesh",
                descriptor_symbol: "faber_leaf::registry::MESH_SERVICE",
                normalize_symbol: "faber_leaf::registry::normalize_mesh",
                is_route_symbol: "faber_leaf::mesh::is_route",
                serve_symbol: "faber_leaf::mesh::serve",
                reset_symbol: Some("faber_leaf::mesh::reset_handles"),
                sub_reset_symbols: &["faber_leaf::mesh::reset_handles"],
            },
        }
    }
}
