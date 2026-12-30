//! Official Faber Language Server Protocol (`faber lsp`) adapter crate.
//!
//! Owns LSP JSON-RPC stdio framing, versioned in-memory document state, and
//! LSP protocol projection over the shared protocol-neutral [`radix_ide`]
//! semantic engine. The `faber` CLI provides thin process dispatch (`faber lsp`)
//! and supplies the embedded locale loader.

/// Catalog completions (`textDocument/completion`) over lexer glyph and locale tables.
pub mod completion;
/// Compiler-to-LSP diagnostic conversion over in-memory snapshots.
pub mod diagnostics;
/// LSP navigation and hover projections over [`radix_ide::DocumentIndex`].
pub mod index;
/// UTF-8 byte-offset to UTF-16 LSP position and range mapping.
pub mod position;
/// Minimal LSP JSON-RPC protocol types and Content-Length stdio framing.
pub mod protocol;
/// Stateful LSP session, versioned document snapshots, and stdio event loop.
pub mod server;

#[cfg(test)]
mod completion_test;
#[cfg(test)]
mod differential_test;
#[cfg(test)]
mod index_test;
#[cfg(test)]
mod position_test;
#[cfg(test)]
mod protocol_test;
#[cfg(test)]
mod server_test;

pub use index::{
    CachedModuleSummary, DocumentIndex, WorkspaceCacheMetrics, WorkspaceSemanticCache,
};
pub use radix_ide::{
    IrStage, IrViewOutput, IrViewProvider, IrViewRequest, UnsupportedIrViewProvider,
    split_ir_document,
};
pub use server::{AnalysisResult, DocumentSnapshot, Server, ServerConfig};
