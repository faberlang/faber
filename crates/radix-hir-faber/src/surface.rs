//! Output-locale spelling interface used by the Faber source re-emitter.
//!
//! `radix-module::codegen::faber::LocaleKeywordBridge` adapts the reader-locale view to
//! `KeywordSurface`. This module owns the interface, not locale loading, keyword acceptance,
//! or semantic identities; type identities are re-exported from `radix-semantic::locale`.
//! Implementations must supply spellings coherent with the intended output reader. There
//! is no validation or error channel here: rendering consumes strings and policy values,
//! while the driver owns locale selection, diagnostics, and output I/O.

use radix_lexer::{KeywordId, TokenKind};

/// Locale-neutral frame and type identities owned by `radix_semantic::locale`.
///
/// `FrameFamily` is the re-exported name of `FrameTypeKind`; these identities select surface
/// spellings, not new semantic types or a locale pack to load.
pub use radix_semantic::file_interface::{InterfaceLibraryIdentity, InterfaceMemberKind};
pub use radix_semantic::locale::{FrameTypeKind as FrameFamily, TypeBindingKind};

/// Borrowed spelling and sugar policy for one output reader locale.
///
/// The emitter queries this interface without changing HIR or performing name resolution.
/// Implementations must return valid, mutually consistent spellings for the identities the
/// emitter requests. Missing-row fallback belongs to the implementation; only the provided
/// contextual-keyword and intrinsic defaults implement identity fallback here. No method
/// reports a diagnostic or a structured lookup failure.
pub trait KeywordSurface {
    /// Return a borrowed spelling for a keyword token identity.
    ///
    /// Callers supply keyword kinds, not literal or punctuation tokens. The implementation
    /// owns fallback for missing locale rows; the trait does not check or repair the result.
    fn keyword(&self, kind: TokenKind) -> &str;

    /// Return the spelling of a typed canonical keyword identity.
    ///
    /// Covers both token-bearing and tokenless words used by emission. The default returns
    /// `id.canonical_key()`; a localized implementation must override this where its reader
    /// requires it.
    fn contextual_keyword(&self, id: KeywordId) -> &str {
        id.canonical_key()
    }

    /// Whether template application (`"template"(args)`) is emitted as the
    /// postfix sugar rather than the expanded named `scriptum("template", …)`
    /// call. Canonical emission expands (default); reader-locale emission
    /// preserves the glyph shape while localizing surrounding keywords. This flag is
    /// output policy, not evidence that an arbitrary HIR call had template syntax.
    fn preserve_template_application_sugar(&self) -> bool {
        false
    }

    /// Localized (or identity) surface spelling for a canonical intrinsic
    /// method name.
    ///
    /// HIR method symbols are canonical registry spellings; under a non-`la`
    /// reader pack those spellings are not re-parseable method names (the pack
    /// rejects the canonical Latin spelling in the wrong locale). Emission
    /// projects them back through the pack's intrinsic surface rows. `None`
    /// keeps the canonical spelling — identity for `la`/no pack and for names
    /// the pack does not own.
    fn intrinsic_surface(&self, _canonical: &str) -> Option<String> {
        None
    }

    /// Localized surface spelling for a public `[[library_members]]` entry.
    ///
    /// Returns `None` when the output pack declares no row for
    /// `(identity, owner, kind, canonical)`, keeping the canonical spelling.
    fn library_member_surface(
        &self,
        _identity: &InterfaceLibraryIdentity,
        _owner: Option<&str>,
        _kind: InterfaceMemberKind,
        _canonical: &str,
    ) -> Option<String> {
        None
    }

    /// Return a borrowed type-head spelling for the locale-neutral binding identity.
    ///
    /// The type writer supplies arguments and punctuation separately. Implementations own
    /// fallback and must cover the identities they will be asked to print; returning an empty
    /// or placeholder string is not treated as an error by this interface.
    fn type_surface(&self, kind: TypeBindingKind) -> &str;
}
