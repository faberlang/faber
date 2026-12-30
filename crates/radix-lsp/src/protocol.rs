//! Minimal LSP JSON-RPC protocol types and Content-Length stdio framing.
//!
//! Covers the M1 lifecycle, full-text document synchronization, push diagnostics,
//! and pull diagnostics (`textDocument/diagnostic`) using `serde` and `serde_json`
//! without pulling in an async runtime or external LSP crate.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;
use std::io::{self, BufRead, Read, Write};

/// Standard JSON-RPC 2.0 parse error code.
pub const ERR_PARSE: i32 = -32700;
/// Standard JSON-RPC 2.0 invalid request error code.
pub const ERR_INVALID_REQUEST: i32 = -32600;
/// Standard JSON-RPC 2.0 method not found error code.
pub const ERR_METHOD_NOT_FOUND: i32 = -32601;
/// Standard JSON-RPC 2.0 invalid parameters error code.
pub const ERR_INVALID_PARAMS: i32 = -32602;
/// Standard JSON-RPC 2.0 internal error code.
pub const ERR_INTERNAL: i32 = -32603;
/// LSP error code returned for requests received before `initialize`.
pub const ERR_SERVER_NOT_INITIALIZED: i32 = -32002;

/// Upper bound on one framed JSON-RPC message payload (64 MiB).
const MAX_CONTENT_LENGTH: usize = 64 * 1024 * 1024;

/// Maximum header line size in bytes, including the line ending.
const MAX_HEADER_LINE_LENGTH: usize = 8 * 1024;

/// Transport-level framing failure on the stdio JSON-RPC stream.
#[derive(Debug)]
pub enum TransportError {
    /// Underlying reader or writer I/O error.
    Io(io::Error),
    /// Frame headers are oversized, omit `Content-Length`, or contain an invalid value.
    InvalidHeader(String),
    /// Declared `Content-Length` exceeds the server's safety cap.
    MessageTooLarge(usize),
    /// Frame body was not valid UTF-8.
    InvalidUtf8(std::string::FromUtf8Error),
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "transport I/O error: {err}"),
            Self::InvalidHeader(msg) => write!(f, "invalid LSP frame header: {msg}"),
            Self::MessageTooLarge(len) => write!(f, "LSP frame Content-Length {len} exceeds limit"),
            Self::InvalidUtf8(err) => write!(f, "LSP frame body is not valid UTF-8: {err}"),
        }
    }
}

impl std::error::Error for TransportError {}

impl From<io::Error> for TransportError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// JSON-RPC request identifier (integer or string).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RequestId {
    /// Numeric JSON-RPC identifier.
    Integer(i64),
    /// String JSON-RPC identifier.
    String(String),
}

/// Incoming JSON-RPC envelope parsed from one LSP frame.
#[derive(Debug, Clone, Deserialize)]
pub struct IncomingMessage {
    /// Request identifier; absent for notifications.
    #[serde(default)]
    pub id: Option<RequestId>,
    /// Method name; present on requests and notifications.
    #[serde(default)]
    pub method: Option<String>,
    /// Method parameters, if supplied.
    #[serde(default)]
    pub params: Option<Value>,
}

/// Outgoing JSON-RPC error object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseError {
    /// JSON-RPC or LSP error code.
    pub code: i32,
    /// Human-readable error summary.
    pub message: String,
}

/// Outgoing JSON-RPC response message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutgoingResponse {
    /// Protocol version (`"2.0"`).
    pub jsonrpc: &'static str,
    /// Matching request id (or `null` for parse errors).
    pub id: Option<RequestId>,
    /// Successful result payload; mutually exclusive with `error`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    /// Error payload; mutually exclusive with `result`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ResponseError>,
}

impl OutgoingResponse {
    /// Construct a successful JSON-RPC 2.0 response.
    #[must_use]
    pub fn ok(id: RequestId, result: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            id: Some(id),
            result: Some(result),
            error: None,
        }
    }

    /// Construct an error JSON-RPC 2.0 response.
    #[must_use]
    pub fn err(id: Option<RequestId>, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(ResponseError {
                code,
                message: message.into(),
            }),
        }
    }
}

/// Outgoing JSON-RPC notification message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutgoingNotification {
    /// Protocol version (`"2.0"`).
    pub jsonrpc: &'static str,
    /// LSP notification method name.
    pub method: String,
    /// Notification parameters payload.
    pub params: Value,
}

impl OutgoingNotification {
    /// Construct a JSON-RPC 2.0 notification.
    #[must_use]
    pub fn new(method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            method: method.into(),
            params,
        }
    }
}

/// Any server-emitted JSON-RPC message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutgoingMessage {
    /// Reply to a client request.
    Response(OutgoingResponse),
    /// Server-initiated notification (such as `textDocument/publishDiagnostics`).
    Notification(OutgoingNotification),
}

impl OutgoingMessage {
    /// Serialize this message to a JSON string.
    ///
    /// # Errors
    ///
    /// Propagates any `serde_json` serialization error.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        match self {
            Self::Response(resp) => serde_json::to_string(resp),
            Self::Notification(notif) => serde_json::to_string(notif),
        }
    }
}

/// Zero-based UTF-16 LSP position inside a text document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct Position {
    /// Zero-based line index.
    pub line: u32,
    /// Zero-based UTF-16 code-unit offset on `line`.
    pub character: u32,
}

/// Half-open UTF-16 LSP range inside a text document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Range {
    /// Inclusive start position.
    pub start: Position,
    /// Exclusive end position.
    pub end: Position,
}

/// LSP diagnostic severity codes (`1` = Error, `2` = Warning, `3` = Information, `4` = Hint).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticSeverity {
    /// Error (`1`).
    Error = 1,
    /// Warning (`2`).
    Warning = 2,
    /// Information (`3`).
    Information = 3,
    /// Hint (`4`).
    Hint = 4,
}

impl Serialize for DiagnosticSeverity {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u8(*self as u8)
    }
}

impl<'de> Deserialize<'de> for DiagnosticSeverity {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match u8::deserialize(deserializer)? {
            1 => Ok(Self::Error),
            2 => Ok(Self::Warning),
            3 => Ok(Self::Information),
            4 => Ok(Self::Hint),
            other => Err(serde::de::Error::custom(format!(
                "invalid LSP diagnostic severity: {other}"
            ))),
        }
    }
}

/// LSP diagnostic object published to clients.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspDiagnostic {
    /// UTF-16 document range for the diagnostic.
    pub range: Range,
    /// Diagnostic severity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub severity: Option<DiagnosticSeverity>,
    /// Compiler diagnostic code (such as `E0288` or `W0064`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Producer label (`"faber"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Human-readable diagnostic message.
    pub message: String,
}

/// Parameters for `textDocument/publishDiagnostics`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PublishDiagnosticsParams {
    /// Document URI.
    pub uri: String,
    /// Document version that produced these diagnostics, when open.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<i32>,
    /// Ordered diagnostics for the document.
    pub diagnostics: Vec<LspDiagnostic>,
}

/// Text document identifier carrying a URI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextDocumentIdentifier {
    /// Document URI.
    pub uri: String,
}

/// Versioned text document identifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersionedTextDocumentIdentifier {
    /// Document URI.
    pub uri: String,
    /// Client-assigned document version.
    pub version: i32,
}

/// Full text document snapshot sent on `textDocument/didOpen`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextDocumentItem {
    /// Document URI.
    pub uri: String,
    /// Language identifier (typically `"faber"`).
    pub language_id: String,
    /// Client-assigned initial version.
    pub version: i32,
    /// Full UTF-8 document text.
    pub text: String,
}

/// Parameters for `textDocument/didOpen`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DidOpenTextDocumentParams {
    /// Opened document snapshot.
    pub text_document: TextDocumentItem,
}

/// Single content change event in `textDocument/didChange`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextDocumentContentChangeEvent {
    /// Optional range for incremental edits; `None` replaces the entire document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<Range>,
    /// Replacement text.
    pub text: String,
}

/// Parameters for `textDocument/didChange`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DidChangeTextDocumentParams {
    /// Target document URI and new version.
    pub text_document: VersionedTextDocumentIdentifier,
    /// Ordered change events applied to the document.
    pub content_changes: Vec<TextDocumentContentChangeEvent>,
}

/// Parameters for `textDocument/didClose`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DidCloseTextDocumentParams {
    /// Closed document URI.
    pub text_document: TextDocumentIdentifier,
}

/// Parameters for pull diagnostics (`textDocument/diagnostic`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DocumentDiagnosticParams {
    /// Target document URI.
    pub text_document: TextDocumentIdentifier,
}

/// Parameters carrying a document URI and cursor position (`hover`, `definition`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextDocumentPositionParams {
    /// Target document URI.
    pub text_document: TextDocumentIdentifier,
    /// Cursor position inside the document.
    pub position: Position,
}

/// Context flags for `textDocument/references`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReferenceContext {
    /// Whether the declaration of the target symbol should be included in the result.
    pub include_declaration: bool,
}

/// Parameters for `textDocument/references`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReferenceParams {
    /// Target document URI.
    pub text_document: TextDocumentIdentifier,
    /// Cursor position inside the document.
    pub position: Position,
    /// Reference query options.
    pub context: ReferenceContext,
}

/// Parameters for `textDocument/documentSymbol`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DocumentSymbolParams {
    /// Target document URI.
    pub text_document: TextDocumentIdentifier,
}

/// Location inside a text document (URI + UTF-16 range).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Location {
    /// Document URI.
    pub uri: String,
    /// UTF-16 target range.
    pub range: Range,
}

/// Markdown or plaintext content carried by LSP hover responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarkupContent {
    /// Markup kind (`"markdown"` or `"plaintext"`).
    pub kind: String,
    /// Rendered markup text.
    pub value: String,
}

/// Response payload for `textDocument/hover`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hover {
    /// Formatted hover content.
    pub contents: MarkupContent,
    /// Optional UTF-16 range of the hovered construct.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub range: Option<Range>,
}

/// LSP `SymbolKind` numeric codes used in `DocumentSymbol`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolKind {
    /// Module / namespace (`2`).
    Module = 2,
    /// Class / product type (`5`).
    Class = 5,
    /// Method (`6`).
    Method = 6,
    /// Field (`8`).
    Field = 8,
    /// Enum / union (`10`).
    Enum = 10,
    /// Interface / contract (`11`).
    Interface = 11,
    /// Function / kernel (`12`).
    Function = 12,
    /// Variable (`13`).
    Variable = 13,
    /// Constant (`14`).
    Constant = 14,
    /// Enum member / variant (`22`).
    EnumMember = 22,
    /// Struct / schema (`23`).
    Struct = 23,
    /// Type parameter / alias (`26`).
    TypeParameter = 26,
}

impl Serialize for SymbolKind {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u8(*self as u8)
    }
}

impl<'de> Deserialize<'de> for SymbolKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match u8::deserialize(deserializer)? {
            2 => Ok(Self::Module),
            5 => Ok(Self::Class),
            6 => Ok(Self::Method),
            8 => Ok(Self::Field),
            10 => Ok(Self::Enum),
            11 => Ok(Self::Interface),
            12 => Ok(Self::Function),
            13 => Ok(Self::Variable),
            14 => Ok(Self::Constant),
            22 => Ok(Self::EnumMember),
            23 => Ok(Self::Struct),
            26 => Ok(Self::TypeParameter),
            other => Err(serde::de::Error::custom(format!(
                "unsupported LSP SymbolKind: {other}"
            ))),
        }
    }
}

/// Hierarchical symbol outline entry returned by `textDocument/documentSymbol`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DocumentSymbol {
    /// Symbol name displayed in outlines.
    pub name: String,
    /// Optional concise signature or type detail.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// LSP symbol category.
    pub kind: SymbolKind,
    /// Full range enclosing the declaration (including body).
    pub range: Range,
    /// Range enclosing the identifier name; always contained within `range`.
    pub selection_range: Range,
    /// Child symbols (fields, methods, variants, etc.).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<DocumentSymbol>,
}

/// Full pull-diagnostic report (`kind: "full"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FullDocumentDiagnosticReport {
    /// Always `"full"`.
    pub kind: String,
    /// Current diagnostics for the document.
    pub items: Vec<LspDiagnostic>,
}

/// Server text document sync options advertised in `initialize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextDocumentSyncOptions {
    /// Whether the server accepts `didOpen` and `didClose`.
    pub open_close: bool,
    /// `1` = Full document sync on each `didChange`.
    pub change: u8,
}

/// Pull-diagnostic provider capabilities advertised in `initialize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiagnosticOptions {
    /// Whether edits in one file can invalidate diagnostics in other files.
    pub inter_file_dependencies: bool,
    /// Whether `workspace/diagnostic` is supported.
    pub workspace_diagnostics: bool,
}

/// One workspace folder reported by the client during `initialize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceFolder {
    /// Folder URI (`file://...`).
    pub uri: String,
    /// Display name.
    pub name: String,
}

/// Subset of LSP `initialize` parameters consumed by `faber lsp`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitializeParams {
    /// Legacy single-root workspace URI.
    #[serde(default)]
    pub root_uri: Option<String>,
    /// Multi-root workspace folders.
    #[serde(default)]
    pub workspace_folders: Option<Vec<WorkspaceFolder>>,
}

/// Parameters for `workspace/symbol`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct WorkspaceSymbolParams {
    /// Substring query string (empty returns all indexed symbols).
    #[serde(default)]
    pub query: String,
}

/// Flat symbol record returned by `workspace/symbol`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SymbolInformation {
    /// Symbol name.
    pub name: String,
    /// LSP symbol kind.
    pub kind: SymbolKind,
    /// Target file URI and identifier range.
    pub location: Location,
    /// Optional container name (class/enum/interface owning a member).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container_name: Option<String>,
}

/// Parameters for the read-only custom `faber/viewIr` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewIrParams {
    /// Target document URI.
    pub text_document: TextDocumentIdentifier,
    /// Target IR stage (`"hir"`, `"mir"`, `"kir"`, or `"lir"`).
    pub stage: String,
    /// Optional target profile (used by `"kir"`, e.g. `"cranelift"`, `"metal"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
}

/// Response payload for the read-only custom `faber/viewIr` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewIrResult {
    /// Target document URI that was lowered.
    pub uri: String,
    /// Lowering stage identifier (`"hir"`, `"mir"`, `"kir"`, or `"lir"`).
    pub stage: String,
    /// Canonical `+++ sexp <stage>...` section header line.
    pub section_header: String,
    /// Extracted S-expression payload ready for a read-only preview buffer.
    pub sexp: String,
    /// Full canonical document text returned by the emitter.
    pub document: String,
}

/// Legend advertised in `semanticTokensProvider` mapping integer indices to names.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SemanticTokensLegend {
    /// Ordered semantic token type names (`tokenType` index in encoded tuples).
    pub token_types: Vec<String>,
    /// Ordered semantic token modifier names (bit index in `tokenModifiers`).
    pub token_modifiers: Vec<String>,
}

/// Server capability options for `textDocument/semanticTokens/*`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SemanticTokensOptions {
    /// Legend describing token types and modifiers emitted by this server.
    pub legend: SemanticTokensLegend,
    /// Whether `textDocument/semanticTokens/full` is supported.
    pub full: bool,
}

/// Parameters for `textDocument/semanticTokens/full`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SemanticTokensParams {
    /// Target document URI.
    pub text_document: TextDocumentIdentifier,
}

/// Response payload for `textDocument/semanticTokens/full`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticTokensResult {
    /// Relative UTF-16 5-tuples `[deltaLine, deltaStart, length, tokenType, tokenModifiers]`.
    pub data: Vec<u32>,
}

/// Server completion provider options advertised in `initialize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompletionOptions {
    /// Whether `completionItem/resolve` is supported.
    pub resolve_provider: bool,
}

/// LSP `CompletionItemKind` numeric codes used in completion responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionItemKind {
    /// Language keyword (`14`).
    Keyword = 14,
    /// Operator glyph (`25`).
    Operator = 25,
}

impl Serialize for CompletionItemKind {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u8(*self as u8)
    }
}

impl<'de> Deserialize<'de> for CompletionItemKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match u8::deserialize(deserializer)? {
            14 => Ok(Self::Keyword),
            25 => Ok(Self::Operator),
            other => Err(serde::de::Error::custom(format!(
                "unsupported LSP CompletionItemKind: {other}"
            ))),
        }
    }
}

/// Single completion item returned by `textDocument/completion`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompletionItem {
    /// Bare operator glyph or active reader-locale keyword spelling.
    pub label: String,
    /// LSP item category (`Keyword` or `Operator`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<CompletionItemKind>,
}

/// Result payload returned by `textDocument/completion`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompletionList {
    /// Whether further typing should re-query the server.
    pub is_incomplete: bool,
    /// Ordered completion items.
    pub items: Vec<CompletionItem>,
}

/// Parameters for `textDocument/completion`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompletionParams {
    /// Target document URI.
    pub text_document: TextDocumentIdentifier,
    /// Cursor position inside the document.
    pub position: Position,
}

/// Server capabilities returned from `initialize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerCapabilities {
    /// Document synchronization options.
    pub text_document_sync: TextDocumentSyncOptions,
    /// Pull-diagnostic provider options.
    pub diagnostic_provider: DiagnosticOptions,
    /// Whether `textDocument/hover` is supported.
    pub hover_provider: bool,
    /// Whether `textDocument/definition` is supported.
    pub definition_provider: bool,
    /// Whether `textDocument/references` is supported.
    pub references_provider: bool,
    /// Whether `textDocument/documentSymbol` is supported.
    pub document_symbol_provider: bool,
    /// Whether `workspace/symbol` is supported.
    pub workspace_symbol_provider: bool,
    /// Catalog completion provider (`textDocument/completion`).
    pub completion_provider: CompletionOptions,
    /// Semantic syntax highlighting capability (`textDocument/semanticTokens/full`).
    pub semantic_tokens_provider: SemanticTokensOptions,
    /// Experimental Faber-specific capabilities (including `faber/viewIr`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experimental: Option<Value>,
}

/// Server identity metadata returned from `initialize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerInfo {
    /// Server name (`"faber-lsp"`).
    pub name: String,
    /// Server version string.
    pub version: String,
}

/// Response payload for `initialize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitializeResult {
    /// Supported LSP capabilities.
    pub capabilities: ServerCapabilities,
    /// Server identification metadata.
    pub server_info: ServerInfo,
}

/// Read one `Content-Length`-framed LSP message from `reader`.
///
/// Returns `Ok(None)` on clean EOF before the start of a frame.
///
/// # Errors
///
/// Returns [`TransportError`] on I/O failure, malformed or missing `Content-Length`
/// headers, oversized header lines or payloads, or non-UTF-8 bodies.
pub fn read_message<R: BufRead>(reader: &mut R) -> Result<Option<String>, TransportError> {
    let mut content_length: Option<usize> = None;
    let mut saw_header = false;
    let mut line = String::new();

    loop {
        line.clear();
        let bytes_read = reader
            .by_ref()
            .take((MAX_HEADER_LINE_LENGTH + 1) as u64)
            .read_line(&mut line)?;
        if bytes_read > MAX_HEADER_LINE_LENGTH {
            return Err(TransportError::InvalidHeader(
                "LSP header line exceeds limit".to_owned(),
            ));
        }
        if bytes_read == 0 {
            if !saw_header {
                return Ok(None);
            }
            return Err(TransportError::InvalidHeader(
                "unexpected EOF while reading LSP headers".to_owned(),
            ));
        }

        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            if saw_header {
                break;
            }
            // Tolerate leading blank lines between frames without stalling.
            continue;
        }
        saw_header = true;

        if let Some((name, value)) = trimmed.split_once(':')
            && name.trim().eq_ignore_ascii_case("Content-Length")
        {
            let parsed = value.trim().parse::<usize>().map_err(|err| {
                TransportError::InvalidHeader(format!("invalid Content-Length value: {err}"))
            })?;
            content_length = Some(parsed);
        }
    }

    let length = content_length
        .ok_or_else(|| TransportError::InvalidHeader("missing Content-Length header".to_owned()))?;
    if length > MAX_CONTENT_LENGTH {
        return Err(TransportError::MessageTooLarge(length));
    }

    let mut body = vec![0_u8; length];
    reader.read_exact(&mut body)?;
    String::from_utf8(body)
        .map(Some)
        .map_err(TransportError::InvalidUtf8)
}

/// Write one `Content-Length`-framed LSP message to `writer` and flush it.
///
/// # Errors
///
/// Propagates any underlying `io::Error` from writing or flushing.
pub fn write_message<W: Write>(writer: &mut W, payload: &str) -> io::Result<()> {
    write!(
        writer,
        "Content-Length: {}\r\n\r\n{}",
        payload.len(),
        payload
    )?;
    writer.flush()
}
