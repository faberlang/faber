//! Minimal Model Context Protocol (MCP) JSON-RPC 2.0 types and stdio framing.
//!
//! MCP stdio transport carries one UTF-8 JSON-RPC 2.0 message per line
//! (`\n`-delimited; trailing `\r` is stripped and blank lines are skipped).

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;
use std::io::{BufRead, Read, Write};

/// Default MCP protocol version advertised during `initialize`.
pub const DEFAULT_PROTOCOL_VERSION: &str = "2025-06-18";

/// Supported MCP protocol revisions in preference order.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

/// Standard JSON-RPC 2.0 parse error.
pub const ERR_PARSE: i32 = -32700;
/// Standard JSON-RPC 2.0 invalid request error.
pub const ERR_INVALID_REQUEST: i32 = -32600;
/// Standard JSON-RPC 2.0 method not found error.
pub const ERR_METHOD_NOT_FOUND: i32 = -32601;
/// Standard JSON-RPC 2.0 invalid params error.
pub const ERR_INVALID_PARAMS: i32 = -32602;
/// Standard JSON-RPC 2.0 internal error.
pub const ERR_INTERNAL: i32 = -32603;

/// Maximum incoming MCP JSON line size (16 MiB) to guard against unbounded reads.
const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Transport failure while reading or writing newline-delimited MCP frames.
#[derive(Debug)]
pub enum TransportError {
    /// Underlying reader/writer I/O error.
    Io(std::io::Error),
    /// Incoming line exceeded the safety ceiling.
    MessageTooLarge(usize),
    /// Failed to serialize an outgoing JSON-RPC payload.
    Serialize(String),
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::MessageTooLarge(size) => {
                write!(
                    f,
                    "MCP message line exceeds {MAX_LINE_BYTES} bytes ({size})"
                )
            }
            Self::Serialize(msg) => write!(f, "JSON serialization error: {msg}"),
        }
    }
}

impl std::error::Error for TransportError {}

impl From<std::io::Error> for TransportError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// JSON-RPC request identifier (integer or string).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RequestId {
    /// Numeric JSON-RPC id.
    Number(i64),
    /// String JSON-RPC id.
    String(String),
}

/// Incoming JSON-RPC 2.0 envelope (request or notification).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct IncomingMessage {
    /// Optional request identifier (`None` for notifications).
    pub id: Option<RequestId>,
    /// JSON-RPC method name.
    pub method: Option<String>,
    /// Optional method parameters.
    #[serde(default)]
    pub params: Option<Value>,
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseError {
    /// Numeric JSON-RPC error code.
    pub code: i32,
    /// Human-readable error message.
    pub message: String,
}

/// Outgoing JSON-RPC 2.0 response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutgoingResponse {
    /// Protocol version tag (`"2.0"`).
    pub jsonrpc: String,
    /// Echoed request identifier (`None` for parse errors).
    pub id: Option<RequestId>,
    /// Result payload on success.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    /// Error object on failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ResponseError>,
}

impl OutgoingResponse {
    /// Build a successful JSON-RPC 2.0 response.
    #[must_use]
    pub fn ok(id: RequestId, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_owned(),
            id: Some(id),
            result: Some(result),
            error: None,
        }
    }

    /// Build a JSON-RPC 2.0 error response.
    #[must_use]
    pub fn err(id: Option<RequestId>, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".to_owned(),
            id,
            result: None,
            error: Some(ResponseError {
                code,
                message: message.into(),
            }),
        }
    }
}

/// Client `initialize` parameters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitializeParams {
    /// Client-requested MCP protocol version.
    #[serde(default)]
    pub protocol_version: Option<String>,
}

/// Server identity reported in `initialize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Implementation {
    /// Server name.
    pub name: String,
    /// Server version.
    pub version: String,
}

/// Server tool capability marker (`tools: {}`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolsCapability {}

/// Capabilities advertised by the Faber MCP server.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerCapabilities {
    /// Tool call capability.
    pub tools: ToolsCapability,
}

/// Result returned from MCP `initialize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitializeResult {
    /// Negotiated MCP protocol version.
    pub protocol_version: String,
    /// Supported server capabilities.
    pub capabilities: ServerCapabilities,
    /// Server name and version.
    pub server_info: Implementation,
    /// Short agent-facing usage instructions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
}

/// MCP safety/behavior hints for a tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolAnnotations {
    /// Human-readable display title.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Tool does not modify its environment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_only_hint: Option<bool>,
    /// Tool may perform destructive updates (only meaningful when not read-only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub destructive_hint: Option<bool>,
    /// Repeated calls with the same arguments have no additional effect.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub idempotent_hint: Option<bool>,
    /// Tool interacts with external/open-world systems (network, arbitrary host state).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub open_world_hint: Option<bool>,
}

impl ToolAnnotations {
    /// Standard annotations for a pure read-only local compiler tool.
    #[must_use]
    pub fn read_only(title: impl Into<String>) -> Self {
        Self {
            title: Some(title.into()),
            read_only_hint: Some(true),
            destructive_hint: Some(false),
            idempotent_hint: Some(true),
            open_world_hint: Some(false),
        }
    }
}

/// One tool entry returned by `tools/list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolDefinition {
    /// Unique tool name.
    pub name: String,
    /// Concise description for tool selection.
    pub description: String,
    /// JSON Schema for tool arguments.
    pub input_schema: Value,
    /// Behavioral safety annotations.
    pub annotations: ToolAnnotations,
}

/// Response body for `tools/list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListToolsResult {
    /// Registered tools.
    pub tools: Vec<ToolDefinition>,
}

/// Parameters for `tools/call`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct CallToolParams {
    /// Target tool name.
    pub name: String,
    /// JSON object of tool arguments (defaults to `{}`).
    #[serde(default)]
    pub arguments: Value,
}

/// One text content block inside [`CallToolResult`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextContent {
    /// Always `"text"`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Text payload.
    pub text: String,
}

impl TextContent {
    /// Build a plain text content item.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            kind: "text".to_owned(),
            text: text.into(),
        }
    }
}

/// Result returned from `tools/call`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CallToolResult {
    /// Textual content blocks for LLM consumption.
    pub content: Vec<TextContent>,
    /// Optional machine-readable structured JSON payload.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_content: Option<Value>,
    /// Whether the tool invocation failed (tool-level error, not JSON-RPC transport error).
    pub is_error: bool,
}

impl CallToolResult {
    /// Construct a successful JSON-backed tool result (both pretty text and `structuredContent`).
    #[must_use]
    pub fn ok_json(structured: Value) -> Self {
        let text = serde_json::to_string_pretty(&structured).unwrap_or_else(|_| "{}".to_owned());
        Self {
            content: vec![TextContent::new(text)],
            structured_content: Some(structured),
            is_error: false,
        }
    }

    /// Construct a successful plain-text tool result.
    #[must_use]
    pub fn ok_text(text: impl Into<String>) -> Self {
        Self {
            content: vec![TextContent::new(text)],
            structured_content: None,
            is_error: false,
        }
    }

    /// Construct a tool-level error result (`isError: true`).
    #[must_use]
    pub fn err_text(message: impl Into<String>) -> Self {
        Self {
            content: vec![TextContent::new(message)],
            structured_content: None,
            is_error: true,
        }
    }
}

/// Read the next non-empty newline-delimited JSON-RPC message from `reader`.
///
/// Returns `Ok(None)` cleanly on EOF.
///
/// # Errors
///
/// Returns [`TransportError::MessageTooLarge`] if a single line exceeds
/// [`MAX_LINE_BYTES`], or [`TransportError::Io`] on underlying read failure.
pub fn read_message<R: BufRead>(reader: &mut R) -> Result<Option<String>, TransportError> {
    let mut line = Vec::new();
    loop {
        line.clear();
        let bytes = reader
            .take((MAX_LINE_BYTES + 1) as u64)
            .read_until(b'\n', &mut line)?;
        if bytes == 0 {
            return Ok(None);
        }
        if line.len() > MAX_LINE_BYTES {
            return Err(TransportError::MessageTooLarge(line.len()));
        }
        let line = std::str::from_utf8(&line)
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            return Ok(Some(trimmed.to_owned()));
        }
    }
}

/// Write one newline-delimited JSON-RPC message to `writer` and flush it.
///
/// # Errors
///
/// Returns [`TransportError::Serialize`] if serialization fails or
/// [`TransportError::Io`] on underlying write failure.
pub fn write_response<W: Write>(
    writer: &mut W,
    response: &OutgoingResponse,
) -> Result<(), TransportError> {
    let encoded = serde_json::to_string(response)
        .map_err(|err| TransportError::Serialize(err.to_string()))?;
    writer.write_all(encoded.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}
