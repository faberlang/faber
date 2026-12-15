//! Protocol-neutral semantic analysis and navigation engine for Faber.
//!
//! Shared foundation behind both `radix-lsp` (`faber lsp`) and `radix-mcp`
//! (`faber mcp serve`). Owns frontmatter-aware source coordinates, line/column
//! indexing (both 0-based UTF-16 for LSP and 1-based Unicode scalar columns for
//! MCP/CLI callers), fault-tolerant diagnostic inspection over `radix-module`,
//! per-document semantic/syntax indexing, and multi-file workspace sessions with
//! in-memory dirty overlays and cross-file navigation.

/// Exact AST identifier spans and lexer-backed token lookup.
mod ast_spans;
/// Protocol-neutral diagnostic records and single-file inspection helpers.
pub mod diagnostics;
/// Per-document semantic and syntax index powering navigation and hover.
pub mod index;
/// Protocol-neutral on-demand S-expression IR viewing contract.
pub mod ir;
/// Multi-locale, multi-section semantic syntax highlighting tokens.
pub mod semantic_tokens;
/// Frontmatter-aware raw/body byte spans and line/column coordinate mapping.
pub mod source;
/// Multi-file workspace session, dirty overlays, and cross-file navigation.
pub mod workspace;

#[cfg(test)]
mod index_test;
#[cfg(test)]
mod ir_test;
#[cfg(test)]
mod semantic_tokens_test;
#[cfg(test)]
mod source_test;
#[cfg(test)]
mod workspace_test;

pub use diagnostics::{
    DiagnosticSeverity, DocumentAnalysis, IdeDiagnostic, check_document, inspect_document,
    inspect_document_with_discovery,
};
pub use index::{DocumentIndex, ExternalRef, HoverInfo, OutlineSymbol, SymbolHit, SymbolKind};
pub use ir::{
    IrStage, IrViewOutput, IrViewProvider, IrViewRequest, UnsupportedIrViewProvider,
    split_ir_document,
};
pub use semantic_tokens::{
    SemanticToken, SemanticTokenModifiers, SemanticTokenType, encode_lsp_semantic_tokens,
    semantic_tokens_for_document,
};
pub use source::{
    BodyCoordinates, LineCol, LineIndex, TextSpan, Utf16Position, apply_utf16_edit,
    body_span_to_raw, diagnostic_raw_span, raw_byte_to_body,
};
pub use workspace::{
    WorkspaceLocation, WorkspaceSession, WorkspaceSymbolHit, normalize_workspace_path,
};
