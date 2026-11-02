//! Static catalog metadata shared by locale, package, and backend reporting.
//!
//! Each accessor returns a code and optional generic English help, not a
//! diagnostic, severity, localized message, or source location. Callers attach
//! named facts and source context to `crate::Diagnostic`; locale-pack rendering
//! in `radix-module::diagnostics` selects message text. Phase-specific code
//! mappings are maintained separately in `radix-semantic`.
//!
//! These lookups borrow static strings, allocate nothing, and perform no I/O or
//! locale validation. `None` help is an intentional absence of generic advice,
//! not an unknown code. Issue names and argument completeness are the producer's
//! responsibility; this module does not validate them or apply failure policy.

#![allow(dead_code)]

use serde::{Deserialize, Serialize};

/// Static code and fallback help for one diagnostic category.
///
/// A code can cover several causes distinguished by an `issue` argument. This
/// metadata does not determine severity or carry a message template; a caller
/// must construct the diagnostic and supply any facts required by the renderer.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DiagnosticSpec {
    /// Catalog identity used by diagnostics, locale packs, documentation, and tooling.
    ///
    /// Public fields permit arbitrary strings; catalog membership is not checked.
    pub code: &'static str,

    /// Generic English remediation when no more specific help is supplied.
    ///
    /// `None` means there is no generic recommendation. It does not prohibit
    /// issue-specific or localized help downstream.
    pub help: Option<&'static str>,
}

/// Return `LOCALE002` and generic help for a reader-keyword spelling suggestion.
///
/// The conversion in `radix-module::diagnostics` reports a warning with `pack`,
/// `spelling`, and `suggestion` facts. This accessor neither checks a spelling
/// nor chooses which lexer suggestions are eligible to be shown.
#[must_use]
pub fn locale_suggestion_spec() -> DiagnosticSpec {
    DiagnosticSpec {
        code: "LOCALE002",
        help: Some(
            "use the suggested pack spelling if you meant the keyword; the written spelling is a valid name",
        ),
    }
}

/// Return `LOCALE003` and generic help for an unknown or invalid reader locale.
///
/// This is metadata for reporting a locale-selection failure, not a lookup of
/// installed locale packs. The caller supplies the failed selection's context.
#[must_use]
pub fn locale_unknown_spec() -> DiagnosticSpec {
    DiagnosticSpec {
        code: "LOCALE003",
        help: Some(
            "check the locale id is a valid reader locale directory name under the standard library reader path",
        ),
    }
}

/// Return `LOCALE004` and help for a mixed-Unicode-script identifier advisory.
///
/// Lexer analysis supplies the spelling and script names; conversion in
/// `radix-module::diagnostics` reports a warning without rejecting the name.
/// This accessor performs no Unicode analysis and encodes no severity policy.
#[must_use]
pub fn mixed_script_identifier_spec() -> DiagnosticSpec {
    DiagnosticSpec {
        code: "LOCALE004",
        help: Some(
            "check for look-alike characters from another alphabet; the name is accepted as written",
        ),
    }
}

/// Return the shared package-failure code `PKG001`, with no generic help.
///
/// Package producers distinguish causes with an `issue` argument. The renderer
/// in `radix-module::diagnostics` uses a localized issue row only when that row
/// exists; it deliberately does not use the base row as a fallback. Issue-less
/// package diagnostics can also carry ad hoc message text. This accessor does
/// not require an issue or decide how a missing row should be presented.
#[must_use]
pub fn package_diagnostic_spec() -> DiagnosticSpec {
    DiagnosticSpec {
        code: "PKG001",
        help: None,
    }
}

/// Return `INFO001` for informational backend reporting, with no generic help.
///
/// Serialization advice uses [`crate::Severity::Info`] to describe a kernel run
/// on one lane, one partition, as a sequential call, or not placed at all. Such
/// advice distinguishes causes with `issue` and carries `kernel` and optional
/// `reason` facts. The code also covers kernel-tier and region reports without
/// an issue. It does not by itself prove a particular execution route.
///
/// This spec neither chooses a backend nor enforces severity. The module driver's
/// warning-promotion policy leaves informational diagnostics unchanged.
#[must_use]
pub fn serialized_by_backend_spec() -> DiagnosticSpec {
    DiagnosticSpec {
        code: "INFO001",
        help: None,
    }
}
