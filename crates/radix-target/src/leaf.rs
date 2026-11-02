//! Native effect-family identity for target admission.
//!
//! Owns the closed [`Leaf`] vocabulary, display labels, and route-prefix classification used by
//! [`crate::Target::supported_leaves`]. Runtime dispatch and argument/resource validation belong
//! to runtimes such as `faber-leaf`, not this module. It neither registers nor executes operations,
//! and accepts route strings directly, without HIR, an interner, or analysis side tables.
//!
//! Classification is deliberately weaker than route validation: a known prefix identifies a
//! family even when the operation is unknown. The shared gate in
//! `radix-codegen-shared/src/leaf_gate.rs` rejects recognized families absent from a target's
//! declaration; unknown prefixes and the explicitly excluded builtins are left to other checks.
//! These lookups return identity data or `None`, not diagnostics, and perform no I/O or mutation.
//! `radix-module/src/codegen/mod.rs` supplies analyzed and imported routes to that gate.

/// One native effect family that a target can declare as a whole.
///
/// The variants are admission-policy identities, not runtime handles or an exhaustive registry of
/// native operations. A declaration says which family the target accepts; it does not prove that a
/// particular route exists, that its arguments are valid, or that the host permits the effect.
/// [`Leaf::as_str`] supplies the diagnostic label, while [`Leaf::route_prefix`] supplies the route
/// namespace. Derived ordering follows variant declaration order, as does [`Leaf::ALL`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Leaf {
    /// Path-based filesystem and lexical path operations in the `solum` namespace.
    Fs,
    /// Console I/O and terminal probes in `consolum`, not the language's `print` statement.
    Stdio,
    /// Child processes, environment, working directory, and argv in `processus`.
    /// The exact builtin route `processus:exi` is excluded by [`Leaf::from_route`].
    Process,
    /// Clock reads and sleep in the `tempus` namespace.
    Clock,
    /// Random draws, bytes, and UUIDs in the `aleator` namespace.
    Entropy,
    /// TCP/TLS listener and stream operations in the `caelum` namespace.
    Tcp,
    /// HTTP/1.1 client and server operations in the `http` namespace.
    Http,
    /// WebSocket connections and frames in the `websocket` namespace.
    Websocket,
    /// Host machine snapshots in the `machina` namespace.
    Machine,
}

impl Leaf {
    /// Every variant, once, in declaration order, independent of target or Cargo features.
    ///
    /// Used for whole-vocabulary support declarations and stable report ordering; this slice is
    /// not the runtime dispatch registry and does not enumerate individual operations.
    pub const ALL: &'static [Self] = &[
        Self::Fs,
        Self::Stdio,
        Self::Process,
        Self::Clock,
        Self::Entropy,
        Self::Tcp,
        Self::Http,
        Self::Websocket,
        Self::Machine,
    ];

    /// Return the canonical lowercase label used by diagnostics and target reports.
    ///
    /// This static label is also the [`std::fmt::Display`] spelling. It is not the route prefix:
    /// for example, the filesystem label is `fs`, while its routes use `solum`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fs => "fs",
            Self::Stdio => "stdio",
            Self::Process => "process",
            Self::Clock => "clock",
            Self::Entropy => "entropy",
            Self::Tcp => "tcp",
            Self::Http => "http",
            Self::Websocket => "websocket",
            Self::Machine => "machine",
        }
    }

    /// Return the namespace recognized by [`Leaf::from_route`], without a separator or verb.
    ///
    /// The prefix alone does not validate an operation. The process namespace also contains the
    /// builtin `processus:exi`, which the classifier excludes before matching the prefix.
    #[must_use]
    pub const fn route_prefix(self) -> &'static str {
        match self {
            Self::Fs => "solum",
            Self::Stdio => "consolum",
            Self::Process => "processus",
            Self::Clock => "tempus",
            Self::Entropy => "aleator",
            Self::Tcp => "caelum",
            Self::Http => "http",
            Self::Websocket => "websocket",
            Self::Machine => "machina",
        }
    }

    /// Classify a route by the text before its first `:` or `/` separator.
    ///
    /// Matching is case-sensitive, with no trimming or normalization. A bare known prefix and
    /// any suffix under it are accepted, even if the route is incomplete or names no operation.
    /// `Some(leaf)` establishes only family identity, not target support or runtime validity.
    ///
    /// `None` means an empty or unknown prefix, the exact string `processus:exi`, or any string
    /// starting with `runtime:`. Builtin exclusions use those exact spellings: a slash-delimited
    /// `processus/exi` is classified as [`Leaf::Process`], not normalized to the excluded route.
    #[must_use]
    pub fn from_route(route: &str) -> Option<Self> {
        // Process exit shares a namespace with native effects, so exclude it before the broad
        // prefix match. Builtins must not acquire a target's process-leaf requirement.
        if route == "processus:exi" || route.starts_with("runtime:") {
            return None;
        }
        let prefix = route.split([':', '/']).next()?;
        match prefix {
            "solum" => Some(Self::Fs),
            "consolum" => Some(Self::Stdio),
            "processus" => Some(Self::Process),
            "tempus" => Some(Self::Clock),
            "aleator" => Some(Self::Entropy),
            "caelum" => Some(Self::Tcp),
            "http" => Some(Self::Http),
            "websocket" => Some(Self::Websocket),
            "machina" => Some(Self::Machine),
            _ => None,
        }
    }
}

impl std::fmt::Display for Leaf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
#[path = "leaf_test.rs"]
mod tests;
