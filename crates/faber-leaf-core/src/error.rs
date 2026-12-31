//! Failure identity shared by native effect leaves and their runtime bridges.
//!
//! Ordinary failures carry a stable `LeafErrorKind`, a static route name, an optional-by-empty
//! path string, and local display text. `facts` exports only the kind spelling and path; host
//! prose is not a stable matching interface. Database failures additionally retain a boxed
//! `DbFault` for the richer wire owned by `crate::db`, while their generic kind is `Io`.
//!
//! Constructors record facts without performing I/O or rendering diagnostics. `from_io` maps
//! recognized host categories and preserves the original text for `Display`; unrecognized
//! categories become `Io`. Runtime bridges choose the generic or database wire when forwarding.

#[cfg(test)]
#[path = "error_test.rs"]
mod tests;

use std::fmt;
use std::io;

/// Stable category for an ordinary native-effect failure, independent of platform error prose.
///
/// `variant_name` supplies the spelling used by the Norma `IoFault` crossing. Database-specific
/// categories live in `DbFault` instead; inspect `LeafError::database_fault` before using this kind
/// to encode a database failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafErrorKind {
    /// The requested file, program, or other host resource was not found.
    NotFound,
    /// Host access was denied by permissions.
    Permission,
    /// An operation required a directory but encountered a different resource kind.
    NotADirectory,
    /// An operation requiring a non-directory encountered a directory.
    IsADirectory,
    /// The request shape, value, or host input was invalid.
    InvalidArgument,
    /// Creation conflicted with an existing host resource.
    AlreadyExists,
    /// A host operation exceeded its timeout.
    TimedOut,
    /// A remote endpoint refused connection establishment.
    ConnectionRefused,
    /// A connection was reset by its peer or host transport.
    ConnectionReset,
    /// The requested local address was already bound.
    AddrInUse,
    /// A host failure lacks a more specific generic category, or wraps a database fault.
    Io,
    /// A handle or stream is closed; also represents host broken-pipe errors.
    Closed,
    /// Unset-value identity retained in the wire vocabulary; not produced by these constructors.
    Unset,
    /// The requested capability or backing service is unavailable.
    Unavailable,
    /// The operation observed cancellation rather than completing normally.
    Cancelled,
}

impl LeafErrorKind {
    /// Every kind, in declaration order.
    pub const ALL: [LeafErrorKind; 15] = [
        LeafErrorKind::NotFound,
        LeafErrorKind::Permission,
        LeafErrorKind::NotADirectory,
        LeafErrorKind::IsADirectory,
        LeafErrorKind::InvalidArgument,
        LeafErrorKind::AlreadyExists,
        LeafErrorKind::TimedOut,
        LeafErrorKind::ConnectionRefused,
        LeafErrorKind::ConnectionReset,
        LeafErrorKind::AddrInUse,
        LeafErrorKind::Io,
        LeafErrorKind::Closed,
        LeafErrorKind::Unset,
        LeafErrorKind::Unavailable,
        LeafErrorKind::Cancelled,
    ];

    /// The fixed identity word the crossing into Faber carries: the Norma
    /// `IoFault` variant name.
    ///
    /// Spelling is interface.
    #[must_use]
    pub fn variant_name(self) -> &'static str {
        match self {
            LeafErrorKind::NotFound => "NotFound",
            LeafErrorKind::Permission => "Permission",
            LeafErrorKind::NotADirectory => "NotADirectory",
            LeafErrorKind::IsADirectory => "IsADirectory",
            LeafErrorKind::InvalidArgument => "InvalidArgument",
            LeafErrorKind::AlreadyExists => "AlreadyExists",
            LeafErrorKind::TimedOut => "TimedOut",
            LeafErrorKind::ConnectionRefused => "ConnectionRefused",
            LeafErrorKind::ConnectionReset => "ConnectionReset",
            LeafErrorKind::AddrInUse => "AddrInUse",
            LeafErrorKind::Io => "Io",
            LeafErrorKind::Closed => "Closed",
            LeafErrorKind::Unset => "Unset",
            LeafErrorKind::Unavailable => "Unavailable",
            LeafErrorKind::Cancelled => "Cancelled",
        }
    }
}

/// Owned failure record for one leaf call.
///
/// The path may be empty when no path/address applies. `Display` includes route, optional path,
/// and local text; it is for humans, not serialization. Cloning preserves structured database
/// facts as well as the generic fields. Constructors do not validate route or path spellings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafError {
    /// Generic category used by the two-field I/O wire.
    kind: LeafErrorKind,
    /// Static operation identity; database wrappers use the common name `db`.
    route: &'static str,
    /// Caller-supplied path, address, or program name; empty when not applicable.
    path: String,
    /// Human-readable explanation retained only for formatting.
    text: String,
    /// Additional database facts; absent on all ordinary I/O constructors.
    database: Option<Box<crate::db_fault::DbFault>>,
}

/// Compatibility alias for `LeafError`; filesystem calls use the shared error contract.
pub type FsError = LeafError;
/// Compatibility alias for `LeafErrorKind`, with identical category spellings.
pub type FsErrorKind = LeafErrorKind;

impl LeafError {
    /// Wrap database-specific identities and SQLite facts without flattening them into I/O prose.
    ///
    /// Sets the generic kind to `Io`, route to `db`, and path to empty. `Display` snapshots the
    /// fault's formatted text; `database_fault` retains the full record for bridge serialization.
    #[must_use]
    pub fn database(fault: crate::db_fault::DbFault) -> Self {
        Self {
            kind: LeafErrorKind::Io,
            route: "db",
            path: String::new(),
            text: fault.to_string(),
            database: Some(Box::new(fault)),
        }
    }

    /// Borrow the retained database record; `None` means this is an ordinary leaf error.
    #[must_use]
    pub fn database_fault(&self) -> Option<&crate::db_fault::DbFault> {
        self.database.as_deref()
    }

    /// Return the generic category; database wrappers return `Io`, not their provider category.
    #[must_use]
    pub fn kind(&self) -> LeafErrorKind {
        self.kind
    }

    /// Return the recorded static route name, or `db` for a database wrapper.
    #[must_use]
    pub fn route(&self) -> &'static str {
        self.route
    }

    /// Borrow the recorded path/address; an empty string means none was supplied or applicable.
    #[must_use]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The two facts an ordinary I/O failure carries: kind word and path.
    /// Database bridges use `database_fault` to preserve their richer facts.
    ///
    /// Platform text never crosses; it stays in `text` for the local frame.
    #[must_use]
    pub fn facts(&self) -> (&'static str, &str) {
        (self.kind.variant_name(), self.path())
    }

    /// Construct an argument failure with no path; `message` is local display text.
    #[must_use]
    pub fn invalid_argument(route: &'static str, message: impl Into<String>) -> Self {
        Self {
            database: None,
            kind: LeafErrorKind::InvalidArgument,
            route,
            path: String::new(),
            text: message.into(),
        }
    }

    /// Construct a closed-resource failure with no path and caller-provided local text.
    #[must_use]
    pub fn closed(route: &'static str, message: impl Into<String>) -> Self {
        Self {
            database: None,
            kind: LeafErrorKind::Closed,
            route,
            path: String::new(),
            text: message.into(),
        }
    }

    /// Construct a capability/source failure with no path and caller-provided local text.
    #[must_use]
    pub fn unavailable(route: &'static str, message: impl Into<String>) -> Self {
        Self {
            database: None,
            kind: LeafErrorKind::Unavailable,
            route,
            path: String::new(),
            text: message.into(),
        }
    }

    /// Construct a failure with an explicit category, static route, path, and local message.
    #[doc(hidden)]
    #[must_use]
    pub fn with_kind_and_path(
        kind: LeafErrorKind,
        route: &'static str,
        path: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            database: None,
            kind,
            route,
            path: path.into(),
            text: message.into(),
        }
    }

    /// Construct a cancellation failure with no path and the fixed local text `cancelled`.
    #[must_use]
    pub fn cancelled(route: &'static str) -> Self {
        Self {
            database: None,
            kind: LeafErrorKind::Cancelled,
            route,
            path: String::new(),
            text: "cancelled".to_owned(),
        }
    }

    /// Record a directory where another resource kind was required, retaining `path` verbatim.
    #[must_use]
    pub fn is_a_directory(route: &'static str, path: impl Into<String>) -> Self {
        Self {
            database: None,
            kind: LeafErrorKind::IsADirectory,
            route,
            path: path.into(),
            text: "is a directory".to_owned(),
        }
    }

    /// Record a non-directory where a directory was required, retaining `path` verbatim.
    #[must_use]
    pub fn not_a_directory(route: &'static str, path: impl Into<String>) -> Self {
        Self {
            database: None,
            kind: LeafErrorKind::NotADirectory,
            route,
            path: path.into(),
            text: "not a directory".to_owned(),
        }
    }

    /// Classify a borrowed host I/O error while copying its text and retaining the supplied path.
    ///
    /// Broken pipes become `Closed`; the recognized filesystem and network categories have
    /// dedicated kinds. Every other host kind, including interrupted or would-block, becomes
    /// `Io`. The supplied path is not canonicalized or checked against the host error.
    #[must_use]
    pub fn from_io(route: &'static str, path: impl Into<String>, err: &io::Error) -> Self {
        let path = path.into();
        let kind = match err.kind() {
            io::ErrorKind::NotFound => LeafErrorKind::NotFound,
            io::ErrorKind::PermissionDenied => LeafErrorKind::Permission,
            // The host reports a stream the peer closed as a broken pipe.
            io::ErrorKind::BrokenPipe => LeafErrorKind::Closed,
            io::ErrorKind::AlreadyExists => LeafErrorKind::AlreadyExists,
            io::ErrorKind::InvalidInput => LeafErrorKind::InvalidArgument,
            io::ErrorKind::TimedOut => LeafErrorKind::TimedOut,
            io::ErrorKind::ConnectionRefused => LeafErrorKind::ConnectionRefused,
            io::ErrorKind::ConnectionReset => LeafErrorKind::ConnectionReset,
            io::ErrorKind::AddrInUse => LeafErrorKind::AddrInUse,
            io::ErrorKind::IsADirectory => LeafErrorKind::IsADirectory,
            io::ErrorKind::NotADirectory => LeafErrorKind::NotADirectory,
            _ => LeafErrorKind::Io,
        };
        Self {
            database: None,
            kind,
            route,
            path,
            text: err.to_string(),
        }
    }
}

impl fmt::Display for LeafError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.path.is_empty() {
            write!(f, "{}: {}", self.route, self.text)
        } else {
            write!(f, "{} {}: {}", self.route, self.path, self.text)
        }
    }
}

impl std::error::Error for LeafError {}
