//! Inspect stored FMIR facts for artifact tests without admitting an image for execution.
//!
//! Callers, including dependent crates' tests, supply TOML text or postcard bytes and a path used
//! only to label failures. Both helpers deserialize the entire envelope; the text helper also
//! decodes its embedded MIR JSON so function counts have the same meaning in both formats.
//! Returned summaries own their strings and do not retain the decoded program or its arenas.
//!
//! Structural serde checks still apply, but the production codec's version, target, toolchain,
//! and device admission gates are bypassed. No source hashes, runtime requirements, or MIR are
//! validated. Use `image` and `routes` for loading/execution, not these summaries. Decode failure
//! returns a package diagnostic and no summary; no files are accessed and no MIR is executed.

use super::{Diagnostic, FmirBinaryImageFile, FmirTextImageFile, MirProgram, Path, mir_diag};

/// Selected stored metadata and collection sizes, without an execution-admission guarantee.
///
/// Counts include every serialized row, not just reachable functions or unique source paths.
/// Requirement ordering and duplicates are preserved exactly as stored. Equality compares only
/// these selected facts, not complete image contents, type tables, device payloads, or behavior.
#[derive(Debug, PartialEq, Eq)]
pub struct FmirImageTestSummary {
    /// Recorded artifact format version; not checked for compatibility here.
    pub version: u32,
    /// Recorded source entry path spelling, not the MIR entry-function name.
    pub entry: String,
    /// Recorded product toolchain version; not compared with the current toolchain.
    pub toolchain_version: String,
    /// Stored fallback CLI exit status, not a status obtained by executing the entry.
    /// `None` means no fallback status was recorded; `Some(0)` is a recorded zero, not absence.
    pub exit_code: Option<i32>,
    /// Declared runtime requirements in stored order, possibly empty or unknown to the runtime.
    pub runtime_requirements: Vec<String>,
    /// Number of stored source-identity records.
    pub source_count: usize,
    /// Number of serialized symbol strings, not a count of symbol uses.
    pub interner_len: usize,
    /// Number of MIR functions in the decoded program, including synthetic or unreachable bodies.
    pub function_count: usize,
}

/// Summarize a TOML text envelope and its embedded MIR JSON, without production admission.
///
/// `path` labels diagnostics only and is never opened. Requires both a structurally decodable
/// text envelope and a `MirProgram`-shaped JSON payload, not semantically valid MIR. Types and
/// symbols are not reconstructed into a validation context.
///
/// # Errors
/// Returns a one-element vector with a file-labelled `PKG001` diagnostic if TOML deserialization
/// or MIR JSON decoding fails. The diagnostic has no explicit MIR phase, issue, or source span.
pub fn fmir_text_image_test_summary(
    text: &str,
    path: &Path,
) -> Result<FmirImageTestSummary, Vec<Diagnostic>> {
    let image: FmirTextImageFile = toml::from_str(text).map_err(|error| {
        vec![mir_diag(
            path,
            format!("could not parse fmir-text image: {error}"),
        )]
    })?;
    let program: MirProgram = serde_json::from_str(&image.program.json).map_err(|error| {
        vec![mir_diag(
            path,
            format!("could not decode fmir-text MIR program: {error}"),
        )]
    })?;
    Ok(FmirImageTestSummary {
        version: image.version,
        entry: image.entry,
        toolchain_version: image.toolchain.faber_cli_version,
        exit_code: image.exit_code,
        runtime_requirements: image.runtime.requirement,
        source_count: image.sources.source.len(),
        interner_len: image.interner.len(),
        function_count: program.functions.len(),
    })
}

/// Summarize a postcard binary envelope without production admission.
///
/// `path` labels diagnostics only and is never opened. The program is decoded directly as part
/// of the envelope, without the production binary decoder's initial version pre-scan. A stored
/// version can therefore be reported only if its payload still fits the current serde layout.
///
/// # Errors
/// Returns a one-element vector with a file-labelled `PKG001` diagnostic if postcard cannot
/// deserialize the envelope. No explicit MIR phase, issue, or source span is attached.
pub fn fmir_image_test_summary(
    bytes: &[u8],
    path: &Path,
) -> Result<FmirImageTestSummary, Vec<Diagnostic>> {
    let image: FmirBinaryImageFile = postcard::from_bytes(bytes).map_err(|error| {
        vec![mir_diag(
            path,
            format!("could not decode fmir image: {error}"),
        )]
    })?;
    Ok(FmirImageTestSummary {
        version: image.version,
        entry: image.entry,
        toolchain_version: image.toolchain.faber_cli_version,
        exit_code: image.exit_code,
        runtime_requirements: image.runtime.requirement,
        source_count: image.sources.source.len(),
        interner_len: image.interner.len(),
        function_count: image.program.functions.len(),
    })
}
