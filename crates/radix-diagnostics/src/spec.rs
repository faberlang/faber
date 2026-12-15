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

/// Return `LOCALE005` and help for a deprecated or retired reader-locale spelling.
///
/// The producer supplies `kind`, `alias`, `replacement`, and optional `retired`
/// facts along with a machine-applicable `TextEdit`.
#[must_use]
pub fn locale_spelling_deprecated_spec() -> DiagnosticSpec {
    DiagnosticSpec {
        code: "LOCALE005",
        help: Some("replace the deprecated spelling with the active spelling for this locale"),
    }
}

/// Return `WARN043` and help for use of a declaration marked `@ faber deprecated`.
#[must_use]
pub fn deprecated_api_use_spec() -> DiagnosticSpec {
    DiagnosticSpec {
        code: "WARN043",
        help: Some("migrate to the suggested replacement or avoid the deprecated declaration"),
    }
}

/// Return `WARN044` and help for use of the deprecated `@ radix` annotation root.
#[must_use]
pub fn radix_annotation_deprecated_spec() -> DiagnosticSpec {
    DiagnosticSpec {
        code: "WARN044",
        help: Some("replace '@ radix' with '@ faber'"),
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

/// Return the generic AIR-specialization diagnostic code `GAS001`, with no generic help.
///
/// Package MIR producers distinguish the provider and import failures with an `issue` argument;
/// locale packs supply the corresponding issue-specific message and remediation. This metadata
/// declares the code for catalogs and tooling but does not validate issue names or arguments.
#[must_use]
pub fn generic_air_specialization_spec() -> DiagnosticSpec {
    DiagnosticSpec {
        code: "GAS001",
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

/// Return `ENGINE001` for a run refused because its host half would execute on the MIR interpreter,
/// with no generic help.
///
/// The run engine is the Cranelift JIT; only an explicit `--device interpreter` runs a program on
/// the MIR interpreter. Every other route to it (a JIT decline, an interpreter-only option or
/// input) is refused before the program runs, naming its cause in the `detail` fact. The code
/// reports a routing decision; it does not describe a fault in the program.
#[must_use]
pub fn host_interpreter_spec() -> DiagnosticSpec {
    DiagnosticSpec {
        code: "ENGINE001",
        help: None,
    }
}

/// Return `ENGINE002` for a device kernel refused because it would run on the interpreted lane
/// engine, with no generic help.
///
/// The CPU device runs each lane kernel only as native code; a kernel the compiler declines has no
/// executor and is refused before the session runs. The refusal carries the `kernel` name and the
/// decline in its `detail` fact, with the `refused` issue.
#[must_use]
pub fn lane_interpreter_spec() -> DiagnosticSpec {
    DiagnosticSpec {
        code: "ENGINE002",
        help: None,
    }
}
