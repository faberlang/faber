//! Protocol-neutral on-demand IR viewing contract shared by LSP and MCP hosts.
//!
//! Keeps `radix-ide` free of lowering/backend dependencies while giving both
//! `faber lsp` (`faber/viewIr`) and `faber mcp serve` (`faber_emit_ir`) one
//! consistent stage vocabulary, document splitter, and provider trait.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Supported canonical S-expression IR stages for on-demand read-only viewing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrStage {
    /// Portable high-level IR (`+++ sexp hir`).
    Hir,
    /// Validated mid-level IR (`+++ sexp mir`).
    Mir,
    /// Target-profiled device kernel IR (`+++ sexp kir`).
    Kir,
    /// Portable low-level IR (`+++ sexp lir`).
    Lir,
}

impl IrStage {
    /// All supported IR stages in pipeline order.
    pub const ALL: [Self; 4] = [Self::Hir, Self::Mir, Self::Kir, Self::Lir];

    /// Parse a case-insensitive stage name (`"hir"`, `"mir"`, `"kir"`, `"lir"`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "hir" => Some(Self::Hir),
            "mir" => Some(Self::Mir),
            "kir" => Some(Self::Kir),
            "lir" => Some(Self::Lir),
            _ => None,
        }
    }

    /// Canonical lowercase stage identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hir => "hir",
            Self::Mir => "mir",
            Self::Kir => "kir",
            Self::Lir => "lir",
        }
    }

    /// Canonical `.fab` section header prefix for this stage.
    #[must_use]
    pub const fn section_header(self) -> &'static str {
        match self {
            Self::Hir => "+++ sexp hir",
            Self::Mir => "+++ sexp mir",
            Self::Kir => "+++ sexp kir",
            Self::Lir => "+++ sexp lir",
        }
    }
}

/// Read-only IR emission request passed to an [`IrViewProvider`].
#[derive(Debug, Clone)]
pub struct IrViewRequest<'a> {
    /// Display path or virtual document label for diagnostics.
    pub name: &'a str,
    /// Full raw `.fab` document snapshot (may reflect unsaved editor edits).
    pub source: &'a str,
    /// Canonical workspace file path when the document is backed by disk.
    pub path: Option<&'a Path>,
    /// Target IR lowering stage (`hir`, `mir`, `kir`, `lir`).
    pub stage: IrStage,
    /// Optional target profile (used by `kir`, e.g. `"cranelift"`, `"metal"`, `"nvptx-sm80"`).
    pub profile: Option<&'a str>,
    /// Optional unsaved sibling overlays from an active workspace session.
    pub overlays: Option<&'a BTreeMap<PathBuf, String>>,
}

/// Read-only canonical IR output produced by an [`IrViewProvider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrViewOutput {
    /// Lowering stage that produced this IR.
    pub stage: IrStage,
    /// Actual `+++ sexp <stage>...` header line (including freshness hash when present).
    pub section_header: String,
    /// Extracted S-expression payload beneath the section header.
    pub sexp: String,
    /// Full canonical document text returned by the emitter.
    pub document: String,
}

/// Extract the `+++ sexp <stage>` section header and S-expression body from an
/// emitter's canonical document output.
///
/// If the document does not contain a `+++ sexp <stage>` section marker (for
/// example, an emitter returning raw S-expressions directly), the full trimmed
/// document is returned as `sexp` under the canonical section header.
#[must_use]
pub fn split_ir_document(stage: IrStage, document: String) -> IrViewOutput {
    let prefix = stage.section_header();
    let mut header_line: Option<String> = None;
    let mut body_start: Option<usize> = None;
    let mut body_end = document.len();

    let mut offset = 0usize;
    for raw_line in document.split_inclusive('\n') {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let next_offset = offset + raw_line.len();

        if body_start.is_none() {
            let trimmed = line.trim_end();
            let matches_header = trimmed == prefix
                || trimmed
                    .strip_prefix(prefix)
                    .is_some_and(|rest| rest.starts_with(' '));
            if matches_header {
                header_line = Some(trimmed.to_owned());
                body_start = Some(next_offset);
            }
        } else if line.starts_with("+++ ") || line.trim_end() == "+++" {
            body_end = offset;
            break;
        }
        offset = next_offset;
    }

    let (section_header, sexp) = match (header_line, body_start) {
        (Some(header), Some(start)) if start <= body_end => {
            (header, document[start..body_end].trim().to_owned())
        }
        _ => (prefix.to_owned(), document.trim().to_owned()),
    };

    IrViewOutput {
        stage,
        section_header,
        sexp,
        document,
    }
}

/// Product-level read-only IR emitter injected by the `faber` CLI host into
/// `radix-lsp` and `radix-mcp`.
pub trait IrViewProvider: Send + Sync {
    /// Lower and render one canonical S-expression IR stage in memory without
    /// modifying disk or executing user code.
    ///
    /// # Errors
    ///
    /// Returns a human-readable diagnostic or configuration error if lowering
    /// fails, the stage is not enabled in the current build, or the requested
    /// stage cannot run on the given input.
    fn emit_ir(&self, request: &IrViewRequest<'_>) -> Result<IrViewOutput, String>;
}

/// Default no-op IR provider used when a host does not wire lowering stages.
#[derive(Debug, Default, Clone, Copy)]
pub struct UnsupportedIrViewProvider;

impl IrViewProvider for UnsupportedIrViewProvider {
    fn emit_ir(&self, request: &IrViewRequest<'_>) -> Result<IrViewOutput, String> {
        Err(format!(
            "on-demand '{}' IR viewing is not configured in this host",
            request.stage.as_str()
        ))
    }
}
