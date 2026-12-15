//! Official read-only Model Context Protocol (`faber mcp serve`) server crate.
//!
//! Exposes Faber static analysis, semantic navigation (by symbol name or 1-based
//! line/column), in-memory formatting, and embedded reference lookups over MCP's
//! newline-delimited JSON-RPC 2.0 stdio transport. All default tools perform
//! read-only inspection without executing user programs or mutating files on disk,
//! and file-reading tools enforce workspace root confinement via [`WorkspaceRoots`].

/// Minimal MCP JSON-RPC 2.0 protocol types and newline-delimited stdio framing.
pub mod protocol;
/// Workspace root confinement for read-only filesystem tools.
pub mod roots;
/// Stateful MCP session, tool registry, and stdio event loop.
pub mod server;

#[cfg(test)]
mod protocol_test;
#[cfg(test)]
mod roots_test;
#[cfg(test)]
mod server_test;

pub use radix_ide::{
    IrStage, IrViewOutput, IrViewProvider, IrViewRequest, UnsupportedIrViewProvider,
    split_ir_document,
};
pub use roots::WorkspaceRoots;
pub use server::{HostServices, NoopHostServices, Server, ServerConfig};
