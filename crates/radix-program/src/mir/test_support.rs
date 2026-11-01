//! Decode-only summaries for package FMIR artifact tests, also available to dependent crates.
//!
//! Callers supply text or bytes plus a diagnostic label; these helpers do no file I/O. They
//! deserialize the envelope (and the text image's embedded MIR JSON) but do not apply the
//! production codec's version, integrity, toolchain, or MIR validation gates. A summary proves
//! decodability and selected stored counts, not that `image` or `routes` will admit execution.
//! Decode failures return diagnostics and no summary.

use super::{Diagnostic, FmirBinaryImageFile, FmirTextImageFile, MirProgram, Path, mir_diag};

/// Selected stored metadata and collection sizes, without an execution-admission guarantee.
///
/// Counts include every serialized row, not just reachable functions or unique source paths.
/// Requirement ordering and duplicates are preserved exactly as stored.
#[derive(Debug, PartialEq, Eq)]
pub struct FmirImageTestSummary {
    /// Recorded artifact format version; not checked for compatibility here.
    pub version: u32,
    /// Recorded source entry path spelling, not the MIR entry-function name.
    pub entry: String,
    /// Recorded product toolchain version; not compared with the current toolchain.
    pub toolchain_version: String,
    /// Stored CLI exit status; `None` means no constant status was recorded.
    pub exit_code: Option<i32>,
    /// Declared runtime requirements, possibly empty or unknown to the current runtime.
    pub runtime_requirements: Vec<String>,
    /// Number of stored source-identity records.
    pub source_count: usize,
    /// Number of serialized symbol strings, not a count of symbol uses.
    pub interner_len: usize,
    /// Number of MIR functions in the decoded program.
    pub function_count: usize,
}

/// Summarize a TOML text envelope and its embedded MIR JSON, without production admission.
///
/// `path` labels diagnostics only and is never opened.
///
/// # Errors
/// Returns one diagnostic if the envelope cannot deserialize or its MIR JSON cannot decode.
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
/// `path` labels diagnostics only and is never opened.
///
/// # Errors
/// Returns one diagnostic if postcard cannot deserialize the binary envelope.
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
