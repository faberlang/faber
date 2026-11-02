//! Structured failures shared by unit decoding, integrity checks, and arena reconstruction.
//!
//! Codec errors, incompatible headers, dangling identities, and invalid snapshots remain
//! distinct so callers can classify failures without parsing prose. `Display` supplies
//! an English explanation; product diagnostic conversion lives in the module driver.
//! Package codecs have their own error types and can wrap or render these unit failures.
//! Only a postcard error is retained as an `Error::source`. This module emits no
//! diagnostics, performs no I/O, and does not recover or return partial artifacts.

use std::error::Error;
use std::fmt;

// ---------------------------------------------------------------------------
// HirArtifactError
// ---------------------------------------------------------------------------

/// Failure to decode or reconstruct a usable analyzed-HIR snapshot.
///
/// Match variants and their named fields for classification, rather than the English
/// `Display` text. Details describe the rejected snapshot without requiring the caller
/// to inspect its bytes. [`crate::decode()`] returns these errors for wire/integrity
/// failures; the module driver can return them later while rebuilding live arenas.
/// Only [`Self::Malformed`] exposes an underlying error through `std::error::Error::source`.
/// A returned failure records the first violated gate, not an inventory of all defects; header
/// incompatibility can stop decoding before the rest of the snapshot is inspected.
#[derive(Debug)]
pub enum HirArtifactError {
    /// Postcard rejected a wire value for a reason other than unexpected end of input.
    /// The wrapped codec error is preserved as the error source.
    Malformed(postcard::Error),

    /// Input ended while reading a header field or the complete unit payload.
    /// This is the unit decoder's classification of postcard's unexpected-end error.
    TruncatedArtifact,

    /// Artifact version differs from the one accepted by this build.
    /// Both older and newer versions are refused; there is no compatibility decoder.
    UnsupportedSchemaVersion {
        /// Version encoded in the artifact.
        found: u32,
        /// Version this loader accepts.
        expected: u32,
    },

    /// Version matched, but the declared serialized shape differs from this build.
    /// This catches layout/name changes even if a version increment was missed;
    /// it is not an artifact-content checksum failure.
    UnsupportedWireShape {
        /// Shape hash encoded in the artifact.
        found: u64,
        /// Shape hash of this loader's own type definitions.
        expected: u64,
    },

    /// An arena index or definition/node/anchor identity does not resolve.
    /// For sparse identity registries, membership rather than numeric range is the
    /// relevant check; `arena_size` is contextual, not a promise of dense numbering.
    DanglingIndex {
        /// Arena or identity namespace, such as `Symbol`, `TypeId`, or `DefId`. Interpret `index`
        /// using this context rather than assuming every failure refers to a vector position.
        kind: &'static str,
        /// Snapshot-provided numeric index or identity value.
        index: u32,
        /// Entry count in the relevant arena or collected identity registry, not the largest
        /// accepted identity. Builtin and synthesized-companion ID families have separate rules.
        arena_size: usize,
    },

    /// A decoded snapshot violates a structural constraint, or a unit has trailing bytes.
    /// Examples include duplicate keyed rows, inconsistent eligibility proof/dependency records,
    /// invalid internal arena references, and unsupported imported field-initializer forms.
    ///
    /// Distinct from [`Self::Malformed`], which is a codec failure, and from
    /// [`Self::DanglingIndex`], which identifies one unresolved numeric reference.
    /// Live-arena reconstruction can return this even after unit decoding succeeded.
    MalformedSnapshot {
        /// Snapshot component or invariant family, such as `types`, `interner`, or
        /// `kernel eligibility`; not necessarily an arena name.
        kind: &'static str,
        /// Explanatory structural detail; match the variant rather than parsing this prose.
        detail: String,
    },

    /// Presentation ownership, structure, or authored-form witnesses violate an invariant.
    /// Examples include duplicate owners/attachments, invalid structural ends, or an
    /// authored form inconsistent with its semantic type. A single unresolved identity
    /// can instead be reported as [`Self::DanglingIndex`].
    InvalidPresentation {
        /// Machine-readable issue key identifying the violated presentation rule.
        issue: &'static str,
        /// Issue-specific identity: a source-anchor ID for ownership/structural-end
        /// failures, or a HIR/definition ID for semantic witness failures. Interpret
        /// this together with `issue`, not as one universal ID namespace.
        anchor: u32,
    },
}

// Keep presentation here separate from product diagnostic policy: callers can use
// the structured fields for localized diagnostics without matching these messages.
impl fmt::Display for HirArtifactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(inner) => write!(f, "malformed HIR artifact: {inner}"),
            Self::TruncatedArtifact => write!(f, "truncated HIR artifact: unexpected end of data"),
            Self::UnsupportedSchemaVersion { found, expected } => {
                write!(
                    f,
                    "unsupported HIR artifact schema version {found} (expected {expected})"
                )
            }
            Self::UnsupportedWireShape { found, expected } => {
                write!(
                    f,
                    "HIR artifact wire shape {found:#018x} differs from this build's {expected:#018x} \
                     (a serialized type changed without a schema version bump); rebuild the artifact"
                )
            }
            Self::DanglingIndex {
                kind,
                index,
                arena_size,
            } => {
                write!(f, "dangling {kind} index {index} (arena size {arena_size})")
            }
            Self::MalformedSnapshot { kind, detail } => {
                write!(f, "malformed {kind} snapshot: {detail}")
            }
            Self::InvalidPresentation { issue, anchor } => {
                write!(f, "invalid presentation: {issue} (anchor {anchor})")
            }
        }
    }
}

// Only wire decoding retains a lower-level error object. Structural failures are
// already described by this enum and have no additional cause to expose.
impl Error for HirArtifactError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Malformed(inner) => Some(inner),
            _ => None,
        }
    }
}
