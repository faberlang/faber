//! Stateful read-only MCP session, tool registry, and stdio event loop.
//!
//! All default tools are strictly read-only (`readOnlyHint: true`,
//! `destructiveHint: false`, `idempotentHint: true`, `openWorldHint: false`):
//! they never execute user Faber programs or mutate files on disk.

use crate::protocol::{
    CallToolParams, CallToolResult, DEFAULT_PROTOCOL_VERSION, ERR_INTERNAL, ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST, ERR_METHOD_NOT_FOUND, ERR_PARSE, Implementation, IncomingMessage,
    InitializeParams, InitializeResult, ListToolsResult, OutgoingResponse, RequestId,
    SUPPORTED_PROTOCOL_VERSIONS, ServerCapabilities, ToolAnnotations, ToolDefinition,
    ToolsCapability, TransportError, read_message, write_response,
};
use crate::roots::WorkspaceRoots;
use radix_ide::{
    DiagnosticSeverity, DocumentAnalysis, IdeDiagnostic, IrStage, IrViewOutput, IrViewRequest,
    LineCol, LineIndex, OutlineSymbol, SymbolHit, TextSpan, WorkspaceLocation, WorkspaceSession,
};
use radix_module::driver::Config;
use radix_module::locale::LocalePack;
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::path::Path;

/// Product-level read-only services injected by the `faber` CLI host.
///
/// Keeping these behind a trait keeps `radix-mcp` decoupled from CLI/packaging
/// crates while allowing `faber mcp serve` to expose embedded `explain`,
/// `doc` (`norma:*`), and in-memory `format` tools over the same MCP session.
///
/// Implementations must be `Send + Sync`: in-process hosts
/// (`faber-compiler-host`) move the whole server onto a worker
/// thread, so a non-`Send` service would make `Server` unmovable.
pub trait HostServices: Send + Sync {
    /// Look up a Faber diagnostic code, language term, or built-in type.
    ///
    /// # Errors
    ///
    /// Returns a human-readable message if the query is unknown or unavailable.
    fn explain(&self, query: &str, locale: Option<&str>) -> Result<String, String>;

    /// Render documentation for an embedded `norma` / `norma:<module>` target
    /// or a workspace-confined `.fab` file path.
    ///
    /// # Errors
    ///
    /// Returns a human-readable message if documentation cannot be generated.
    fn doc(&self, target: &str, confined_path: Option<&Path>) -> Result<String, String>;

    /// Search the embedded corpus and return matching metadata.
    fn corpus_search(&self, _query: &str, _locale: Option<&str>) -> Result<Value, String> {
        Err("faber_corpus_search is not configured in this host".to_owned())
    }

    /// Format an in-memory `.fab` source document and return canonical text.
    ///
    /// # Errors
    ///
    /// Returns a human-readable message if formatting fails or is unavailable.
    fn format_source(&self, name: &str, source: &str) -> Result<String, String>;

    /// Emit one canonical S-expression IR stage (`hir`, `mir`, `kir`, `lir`)
    /// on demand in memory without mutating disk or executing user code.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if lowering fails or the stage is unavailable.
    fn emit_ir(&self, request: &IrViewRequest<'_>) -> Result<IrViewOutput, String> {
        Err(format!(
            "faber_emit_ir ('{}') is not configured in this host",
            request.stage.as_str()
        ))
    }
}

/// Default no-op host services used in standalone library tests.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopHostServices;

impl HostServices for NoopHostServices {
    fn explain(&self, _query: &str, _locale: Option<&str>) -> Result<String, String> {
        Err("faber_explain is not configured in this host".to_owned())
    }

    fn doc(&self, _target: &str, _confined_path: Option<&Path>) -> Result<String, String> {
        Err("faber_doc is not configured in this host".to_owned())
    }

    fn format_source(&self, _name: &str, _source: &str) -> Result<String, String> {
        Err("faber_format_source is not configured in this host".to_owned())
    }
}

/// Runtime configuration injected by the CLI host into [`Server`].
pub struct ServerConfig {
    /// Compiler driver config (carries embedded locale loader and defaults).
    pub compiler_config: Config,
    /// Diagnostic rendering locale pack (typically `en`).
    pub diagnostics_pack: Option<LocalePack>,
    /// Allowed canonicalized workspace root directories for file-reading tools.
    pub roots: WorkspaceRoots,
    /// Server version advertised in `initialize.serverInfo`.
    pub server_version: String,
    /// Optional product host services (`explain`, `doc`, `format_source`).
    pub host: Box<dyn HostServices>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            compiler_config: Config::default(),
            diagnostics_pack: None,
            roots: WorkspaceRoots::default(),
            server_version: env!("CARGO_PKG_VERSION").to_owned(),
            host: Box::new(NoopHostServices),
        }
    }
}

/// Stateful read-only Faber MCP server.
pub struct Server {
    config: ServerConfig,
    workspace: WorkspaceSession,
    initialized: bool,
}

impl Server {
    /// Create a new MCP server with the given configuration.
    #[must_use]
    pub fn new(config: ServerConfig) -> Self {
        let workspace = WorkspaceSession::new(
            config.compiler_config.clone(),
            config.diagnostics_pack.clone(),
        )
        .with_roots(config.roots.roots().iter().map(std::path::PathBuf::as_path));
        Self {
            config,
            workspace,
            initialized: false,
        }
    }

    /// Return the static catalog of read-only MCP tools advertised by this server.
    #[must_use]
    pub fn tool_definitions() -> Vec<ToolDefinition> {
        vec![
            ToolDefinition {
                name: "faber_check_source".to_owned(),
                description: "Typecheck and lint an in-memory Faber (.fab) source snippet without writing files or executing code. Returns structured diagnostics with codes, severities, and 1-based line/column spans.".to_owned(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "source": { "type": "string", "description": "Raw .fab document text (including optional +++ frontmatter)." },
                        "name": { "type": "string", "description": "Optional virtual file label for diagnostics (default: '<memory>.fab')." }
                    },
                    "required": ["source"],
                    "additionalProperties": false
                }),
                annotations: ToolAnnotations::read_only("Check Faber Source"),
            },
            ToolDefinition {
                name: "faber_check_file".to_owned(),
                description: "Typecheck and lint a .fab file inside the configured workspace roots without executing code. Returns structured diagnostics with codes, severities, and 1-based line/column spans.".to_owned(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Path to a .fab file inside the allowed workspace roots." }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }),
                annotations: ToolAnnotations::read_only("Check Faber File"),
            },
            ToolDefinition {
                name: "faber_document_symbols".to_owned(),
                description: "Return the hierarchical symbol outline (classes, functions, enums, interfaces, fields, methods, variants, constants) for a workspace .fab file or inline source.".to_owned(),
                input_schema: source_or_path_schema(&[]),
                annotations: ToolAnnotations::read_only("List Faber Document Symbols"),
            },
            ToolDefinition {
                name: "faber_workspace_symbols".to_owned(),
                description: "Search for symbols (classes, functions, methods, fields, enums, variants, constants) across all .fab files inside the configured workspace roots.".to_owned(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Case-insensitive substring query (empty string lists all indexed workspace symbols)." }
                    },
                    "additionalProperties": false
                }),
                annotations: ToolAnnotations::read_only("Search Faber Workspace Symbols"),
            },
            ToolDefinition {
                name: "faber_hover".to_owned(),
                description: "Inspect inferred types, callable signatures, and # doc comments for a symbol in a .fab file or inline source. Address by symbol name (e.g. 'Point.sum', 'Color.Red', 'add') OR 1-based line and column.".to_owned(),
                input_schema: source_or_path_schema(&[
                    ("symbol", json!({ "type": "string", "description": "Exact symbol name or qualified Container.member name (e.g. 'Point.sum')." })),
                    ("line", json!({ "type": "integer", "minimum": 1, "description": "1-based line number (used with 'column')." })),
                    ("column", json!({ "type": "integer", "minimum": 1, "description": "1-based Unicode character column (used with 'line')." })),
                ]),
                annotations: ToolAnnotations::read_only("Inspect Faber Symbol Hover"),
            },
            ToolDefinition {
                name: "faber_definition".to_owned(),
                description: "Find declaration location(s) in a .fab file or inline source by symbol name (e.g. 'Point.sum') OR 1-based line and column.".to_owned(),
                input_schema: source_or_path_schema(&[
                    ("symbol", json!({ "type": "string", "description": "Exact symbol name or qualified Container.member name." })),
                    ("line", json!({ "type": "integer", "minimum": 1, "description": "1-based line number (used with 'column')." })),
                    ("column", json!({ "type": "integer", "minimum": 1, "description": "1-based Unicode character column (used with 'line')." })),
                ]),
                annotations: ToolAnnotations::read_only("Find Faber Definition"),
            },
            ToolDefinition {
                name: "faber_references".to_owned(),
                description: "Find all references in a .fab file or inline source by symbol name OR 1-based line and column, returning 1-based locations and source line snippets.".to_owned(),
                input_schema: source_or_path_schema(&[
                    ("symbol", json!({ "type": "string", "description": "Exact symbol name or qualified Container.member name." })),
                    ("line", json!({ "type": "integer", "minimum": 1, "description": "1-based line number (used with 'column')." })),
                    ("column", json!({ "type": "integer", "minimum": 1, "description": "1-based Unicode character column (used with 'line')." })),
                    ("include_declaration", json!({ "type": "boolean", "description": "Whether to include the declaration site (default: true)." })),
                ]),
                annotations: ToolAnnotations::read_only("Find Faber References"),
            },
            ToolDefinition {
                name: "faber_format_source".to_owned(),
                description: "Format an in-memory Faber (.fab) document into canonical source text without modifying disk.".to_owned(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "source": { "type": "string", "description": "Raw .fab document text to format." },
                        "name": { "type": "string", "description": "Optional virtual file label (default: '<memory>.fab')." }
                    },
                    "required": ["source"],
                    "additionalProperties": false
                }),
                annotations: ToolAnnotations::read_only("Format Faber Source"),
            },
            ToolDefinition {
                name: "faber_emit_ir".to_owned(),
                description: "Emit canonical S-expression IR ('hir', 'mir', 'kir', or 'lir') on demand in memory without modifying disk or executing code.".to_owned(),
                input_schema: source_or_path_schema(&[
                    ("stage", json!({
                        "type": "string",
                        "enum": ["hir", "mir", "kir", "lir"],
                        "description": "Target IR lowering stage ('hir', 'mir', 'kir', or 'lir')."
                    })),
                    ("profile", json!({
                        "type": "string",
                        "description": "Optional KIR target profile ('cranelift', 'metal', 'nvptx-sm80', 'amdgcn-gfx942', 'wgsl'; default: 'cranelift')."
                    })),
                ]),
                annotations: ToolAnnotations::read_only("Emit Faber S-Expression IR"),
            },
            ToolDefinition {
                name: "faber_explain".to_owned(),
                description: "Look up an embedded Faber diagnostic code (e.g. 'E0308', 'W0064'), language keyword/operator ('fn', 'match', '←'), or built-in type ('list', 'string', 'map').".to_owned(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Diagnostic code, keyword, operator, concept, or built-in type name." },
                        "locale": { "type": "string", "description": "Optional code/reader locale (e.g. 'en', 'la')." }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }),
                annotations: ToolAnnotations::read_only("Explain Faber Term or Diagnostic"),
            },
            ToolDefinition {
                name: "faber_corpus_search".to_owned(),
                description: "Search embedded corpus examples by query, including source text and metadata.".to_owned(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Non-empty search terms." },
                        "locale": { "type": "string", "description": "Optional reader locale (e.g. en or la)." }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }),
                annotations: ToolAnnotations::read_only("Search Faber Corpus"),
            },
            ToolDefinition {
                name: "faber_doc".to_owned(),
                description: "Read embedded Norma standard library documentation ('norma' to list modules, or 'norma:fs', 'norma:json', etc.) or document a confined workspace .fab file.".to_owned(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "target": { "type": "string", "description": "'norma', 'norma:<module>', or a workspace-confined .fab file path." }
                    },
                    "required": ["target"],
                    "additionalProperties": false
                }),
                annotations: ToolAnnotations::read_only("Read Faber Documentation"),
            },
        ]
    }

    /// Handle one raw JSON-RPC payload and return an optional response
    /// (`None` for notifications that require no reply).
    pub fn handle_raw_message(&mut self, raw_json: &str) -> Option<OutgoingResponse> {
        let message: IncomingMessage = match serde_json::from_str(raw_json) {
            Ok(msg) => msg,
            Err(err) => {
                return Some(OutgoingResponse::err(
                    None,
                    ERR_PARSE,
                    format!("failed to parse JSON-RPC message: {err}"),
                ));
            }
        };
        self.handle_message(message)
    }

    /// Run the newline-delimited JSON-RPC 2.0 MCP loop until EOF on `reader`.
    ///
    /// # Errors
    ///
    /// Returns [`TransportError`] if reading or writing a frame fails.
    pub fn run_stdio<R: BufRead, W: Write>(
        &mut self,
        mut reader: R,
        mut writer: W,
    ) -> Result<(), TransportError> {
        while let Some(raw_json) = read_message(&mut reader)? {
            if let Some(response) = self.handle_raw_message(&raw_json) {
                write_response(&mut writer, &response)?;
            }
        }
        Ok(())
    }

    fn handle_message(&mut self, message: IncomingMessage) -> Option<OutgoingResponse> {
        let method = message.method?;
        let Some(id) = message.id else {
            // MCP notifications (`notifications/initialized`, `notifications/cancelled`, etc.)
            // never receive a response.
            return None;
        };
        Some(self.handle_request(id, &method, message.params))
    }

    fn handle_request(
        &mut self,
        id: RequestId,
        method: &str,
        params: Option<Value>,
    ) -> OutgoingResponse {
        match method {
            "initialize" => self.handle_initialize(id, params),
            "ping" => OutgoingResponse::ok(id, json!({})),
            "tools/list" => self.handle_list_tools(id),
            "tools/call" => self.handle_call_tool(id, params),
            _ => OutgoingResponse::err(
                Some(id),
                ERR_METHOD_NOT_FOUND,
                format!("unsupported MCP method '{method}'"),
            ),
        }
    }

    fn handle_initialize(&mut self, id: RequestId, params: Option<Value>) -> OutgoingResponse {
        let req = params
            .and_then(|value| serde_json::from_value::<InitializeParams>(value).ok())
            .unwrap_or_default();
        let negotiated = req
            .protocol_version
            .as_deref()
            .filter(|ver| SUPPORTED_PROTOCOL_VERSIONS.contains(ver))
            .unwrap_or(DEFAULT_PROTOCOL_VERSION)
            .to_owned();
        self.initialized = true;

        let result = InitializeResult {
            protocol_version: negotiated,
            capabilities: ServerCapabilities {
                tools: ToolsCapability {},
            },
            server_info: Implementation {
                name: "faber-mcp".to_owned(),
                version: self.config.server_version.clone(),
            },
            instructions: Some(
                "Read-only Faber compiler and language server tools. Use faber_check_source or \
                 faber_check_file to typecheck without shell execution, faber_hover / \
                 faber_definition / faber_references by symbol name or 1-based line/column, \
                 faber_explain for diagnostics/syntax, and faber_doc for norma:* stdlib docs."
                    .to_owned(),
            ),
        };
        match serde_json::to_value(result) {
            Ok(value) => OutgoingResponse::ok(id, value),
            Err(err) => OutgoingResponse::err(
                Some(id),
                ERR_INTERNAL,
                format!("failed to serialize initialize result: {err}"),
            ),
        }
    }

    fn handle_list_tools(&self, id: RequestId) -> OutgoingResponse {
        if !self.initialized {
            return OutgoingResponse::err(
                Some(id),
                ERR_INVALID_REQUEST,
                "MCP server not initialized before tools/list",
            );
        }
        let result = ListToolsResult {
            tools: Self::tool_definitions(),
        };
        match serde_json::to_value(result) {
            Ok(value) => OutgoingResponse::ok(id, value),
            Err(err) => OutgoingResponse::err(
                Some(id),
                ERR_INTERNAL,
                format!("failed to serialize tools/list result: {err}"),
            ),
        }
    }

    /// Dispatch one tool call directly, without stdio JSON-RPC framing or the
    /// `initialize` handshake. Shared by `tools/call` handling and in-process
    /// hosts (e.g. `faber-compiler-host` answering `faber:compiler/*` routes);
    /// unknown tools return an error-text result rather than a protocol error.
    pub fn call_tool(&mut self, name: &str, arguments: &Value) -> CallToolResult {
        match name {
            "faber_check_source" => self.tool_check_source(arguments),
            "faber_check_file" => self.tool_check_file(arguments),
            "faber_document_symbols" => self.tool_document_symbols(arguments),
            "faber_workspace_symbols" => self.tool_workspace_symbols(arguments),
            "faber_hover" => self.tool_hover(arguments),
            "faber_definition" => self.tool_definition(arguments),
            "faber_references" => self.tool_references(arguments),
            "faber_format_source" => self.tool_format_source(arguments),
            "faber_emit_ir" => self.tool_emit_ir(arguments),
            "faber_explain" => self.tool_explain(arguments),
            "faber_doc" => self.tool_doc(arguments),
            "faber_corpus_search" => self.tool_corpus_search(arguments),
            other => CallToolResult::err_text(format!("unknown MCP tool '{other}'")),
        }
    }

    fn handle_call_tool(&mut self, id: RequestId, params: Option<Value>) -> OutgoingResponse {
        if !self.initialized {
            return OutgoingResponse::err(
                Some(id),
                ERR_INVALID_REQUEST,
                "MCP server not initialized before tools/call",
            );
        }
        let Some(call) = params.and_then(|val| serde_json::from_value::<CallToolParams>(val).ok())
        else {
            return OutgoingResponse::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "invalid tools/call parameters",
            );
        };

        let tool_result = self.call_tool(&call.name, &call.arguments);

        match serde_json::to_value(tool_result) {
            Ok(value) => OutgoingResponse::ok(id, value),
            Err(err) => OutgoingResponse::err(
                Some(id),
                ERR_INTERNAL,
                format!("failed to serialize tool result: {err}"),
            ),
        }
    }

    fn tool_check_source(&self, arguments: &Value) -> CallToolResult {
        let Ok(args) = serde_json::from_value::<CheckSourceArgs>(arguments.clone()) else {
            return CallToolResult::err_text(
                "invalid arguments for faber_check_source: expected { source: string, name?: string }",
            );
        };
        let label = args.name.unwrap_or_else(|| "<memory>.fab".to_owned());
        let analysis = self
            .workspace
            .inspect_ephemeral_source(&label, &args.source);
        CallToolResult::ok_json(format_check_payload(&label, &args.source, &analysis))
    }

    fn tool_check_file(&mut self, arguments: &Value) -> CallToolResult {
        let Ok(args) = serde_json::from_value::<CheckFileArgs>(arguments.clone()) else {
            return CallToolResult::err_text(
                "invalid arguments for faber_check_file: expected { path: string }",
            );
        };
        let canonical = match self.config.roots.resolve_file(&args.path) {
            Ok(path) => path,
            Err(err) => return CallToolResult::err_text(err),
        };
        let label = self.config.roots.display_relative(&canonical);
        let (source, analysis) = match self.workspace.analyze_file(&canonical) {
            Ok(loaded) => loaded,
            Err(err) => return CallToolResult::err_text(err),
        };
        CallToolResult::ok_json(format_check_payload(&label, source, analysis))
    }

    fn tool_document_symbols(&mut self, arguments: &Value) -> CallToolResult {
        let Ok(args) = serde_json::from_value::<DocumentInputArgs>(arguments.clone()) else {
            return CallToolResult::err_text(
                "invalid arguments for faber_document_symbols: expected path or source",
            );
        };
        let (label, source, analysis) = match self.analyze_document_input(&args) {
            Ok(loaded) => loaded,
            Err(err) => return CallToolResult::err_text(err),
        };
        let lines = LineIndex::new(&source);
        let symbols: Vec<Value> = analysis
            .index
            .outline_symbols()
            .iter()
            .map(|sym| outline_symbol_to_json(&lines, sym))
            .collect();
        CallToolResult::ok_json(json!({
            "document": label,
            "symbols": symbols,
        }))
    }

    fn tool_workspace_symbols(&mut self, arguments: &Value) -> CallToolResult {
        let args =
            serde_json::from_value::<WorkspaceSymbolsArgs>(arguments.clone()).unwrap_or_default();
        let hits = self.workspace.workspace_symbols(&args.query);
        let mut items = Vec::with_capacity(hits.len());
        for ws_hit in hits {
            let Ok(text) = self.workspace.read_text(&ws_hit.path) else {
                continue;
            };
            let lines = LineIndex::new(&text);
            let rel = self.config.roots.display_relative(&ws_hit.path);
            let mut obj = symbol_hit_to_json(&lines, &ws_hit.hit);
            if let Some(map) = obj.as_object_mut() {
                map.insert("path".to_owned(), Value::String(rel));
            }
            items.push(obj);
        }
        CallToolResult::ok_json(json!({
            "query": args.query,
            "count": items.len(),
            "symbols": items,
        }))
    }

    fn tool_hover(&mut self, arguments: &Value) -> CallToolResult {
        let Ok(args) = serde_json::from_value::<NavArgs>(arguments.clone()) else {
            return CallToolResult::err_text(
                "invalid arguments for faber_hover: expected path/source plus symbol or line+column",
            );
        };
        let canonical = match self.resolve_optional_path(&args.input) {
            Ok(path) => path,
            Err(err) => return CallToolResult::err_text(err),
        };
        let (label, source, analysis) = match self.analyze_document_input(&args.input) {
            Ok(loaded) => loaded,
            Err(err) => return CallToolResult::err_text(err),
        };
        let lines = LineIndex::new(&source);

        if let Some(symbol_name) = args.symbol.as_deref() {
            let hits: Vec<Value> = analysis
                .index
                .definition_by_name(symbol_name)
                .into_iter()
                .map(|hit| symbol_hit_to_json(&lines, &hit))
                .collect();
            return CallToolResult::ok_json(json!({
                "document": label,
                "query": symbol_name,
                "matches": hits,
            }));
        }

        let Some(raw_byte) = resolve_line_col_byte(&lines, args.line, args.column) else {
            return CallToolResult::err_text(
                "provide either 'symbol' or valid 1-based 'line' and 'column'",
            );
        };
        let info = if let Some(path) = canonical.as_deref() {
            self.workspace.hover(path, raw_byte)
        } else {
            analysis.index.hover_at_byte(raw_byte)
        };
        let Some(info) = info else {
            return CallToolResult::ok_json(json!({
                "document": label,
                "hover": Value::Null,
            }));
        };
        CallToolResult::ok_json(json!({
            "document": label,
            "hover": {
                "markdown": info.markdown,
                "span": span_to_json(&lines, info.span),
            },
        }))
    }

    fn tool_definition(&mut self, arguments: &Value) -> CallToolResult {
        let Ok(args) = serde_json::from_value::<NavArgs>(arguments.clone()) else {
            return CallToolResult::err_text(
                "invalid arguments for faber_definition: expected path/source plus symbol or line+column",
            );
        };
        let canonical = match self.resolve_optional_path(&args.input) {
            Ok(path) => path,
            Err(err) => return CallToolResult::err_text(err),
        };
        let (label, source, analysis) = match self.analyze_document_input(&args.input) {
            Ok(loaded) => loaded,
            Err(err) => return CallToolResult::err_text(err),
        };
        let lines = LineIndex::new(&source);

        if let Some(symbol_name) = args.symbol.as_deref() {
            let hits: Vec<Value> = analysis
                .index
                .definition_by_name(symbol_name)
                .into_iter()
                .map(|hit| symbol_hit_to_json(&lines, &hit))
                .collect();
            return CallToolResult::ok_json(json!({
                "document": label,
                "query": symbol_name,
                "definitions": hits,
            }));
        }

        let Some(raw_byte) = resolve_line_col_byte(&lines, args.line, args.column) else {
            return CallToolResult::err_text(
                "provide either 'symbol' or valid 1-based 'line' and 'column'",
            );
        };
        if let Some(path) = canonical.as_deref() {
            let definition = self
                .workspace
                .definition(path, raw_byte)
                .and_then(|loc| self.workspace_location_to_json(&loc));
            return CallToolResult::ok_json(json!({
                "document": label,
                "definition": definition,
            }));
        }
        let definition = analysis
            .index
            .definition_at_byte(raw_byte)
            .map(|span| span_with_snippet_json(&lines, span));
        CallToolResult::ok_json(json!({
            "document": label,
            "definition": definition,
        }))
    }

    fn tool_references(&mut self, arguments: &Value) -> CallToolResult {
        let Ok(args) = serde_json::from_value::<ReferencesArgs>(arguments.clone()) else {
            return CallToolResult::err_text(
                "invalid arguments for faber_references: expected path/source plus symbol or line+column",
            );
        };
        let canonical = match self.resolve_optional_path(&args.nav.input) {
            Ok(path) => path,
            Err(err) => return CallToolResult::err_text(err),
        };
        let (label, source, analysis) = match self.analyze_document_input(&args.nav.input) {
            Ok(loaded) => loaded,
            Err(err) => return CallToolResult::err_text(err),
        };
        let include_declaration = args.include_declaration.unwrap_or(true);
        let lines = LineIndex::new(&source);

        if let Some(path) = canonical.as_deref() {
            let anchor_byte = if let Some(symbol_name) = args.nav.symbol.as_deref() {
                analysis
                    .index
                    .definition_by_name(symbol_name)
                    .first()
                    .map(|hit| hit.selection_span.start)
            } else {
                resolve_line_col_byte(&lines, args.nav.line, args.nav.column)
            };
            if let Some(byte) = anchor_byte {
                let ws_locs = self.workspace.references(path, byte, include_declaration);
                let references: Vec<Value> = ws_locs
                    .iter()
                    .filter_map(|loc| self.workspace_location_to_json(loc))
                    .collect();
                return CallToolResult::ok_json(json!({
                    "document": label,
                    "count": references.len(),
                    "references": references,
                }));
            }
            if args.nav.symbol.is_none() {
                return CallToolResult::err_text(
                    "provide either 'symbol' or valid 1-based 'line' and 'column'",
                );
            }
            return CallToolResult::ok_json(json!({
                "document": label,
                "count": 0,
                "references": [],
            }));
        }

        let spans = if let Some(symbol_name) = args.nav.symbol.as_deref() {
            analysis
                .index
                .references_by_name(symbol_name, include_declaration)
        } else if let Some(raw_byte) = resolve_line_col_byte(&lines, args.nav.line, args.nav.column)
        {
            analysis
                .index
                .references_at_byte(raw_byte, include_declaration)
        } else {
            return CallToolResult::err_text(
                "provide either 'symbol' or valid 1-based 'line' and 'column'",
            );
        };

        let references: Vec<Value> = spans
            .into_iter()
            .map(|span| span_with_snippet_json(&lines, span))
            .collect();
        CallToolResult::ok_json(json!({
            "document": label,
            "count": references.len(),
            "references": references,
        }))
    }

    fn tool_format_source(&self, arguments: &Value) -> CallToolResult {
        let Ok(args) = serde_json::from_value::<CheckSourceArgs>(arguments.clone()) else {
            return CallToolResult::err_text(
                "invalid arguments for faber_format_source: expected { source: string, name?: string }",
            );
        };
        let label = args.name.unwrap_or_else(|| "<memory>.fab".to_owned());
        match self.config.host.format_source(&label, &args.source) {
            Ok(formatted) => CallToolResult::ok_json(json!({
                "document": label,
                "changed": formatted != args.source,
                "formatted": formatted,
            })),
            Err(err) => CallToolResult::err_text(err),
        }
    }

    fn tool_emit_ir(&self, arguments: &Value) -> CallToolResult {
        let Ok(args) = serde_json::from_value::<EmitIrArgs>(arguments.clone()) else {
            return CallToolResult::err_text(
                "invalid arguments for faber_emit_ir: expected path/source plus stage ('hir', 'mir', 'kir', or 'lir')",
            );
        };
        let Some(stage) = IrStage::parse(&args.stage) else {
            return CallToolResult::err_text(format!(
                "unsupported IR stage '{}': expected one of 'hir', 'mir', 'kir', 'lir'",
                args.stage
            ));
        };
        let (label, source, canonical_path) = match (&args.input.path, &args.input.source) {
            (Some(_), Some(_)) => {
                return CallToolResult::err_text("provide either 'path' or 'source', not both");
            }
            (None, None) => {
                return CallToolResult::err_text("either 'path' or 'source' is required");
            }
            (Some(path), None) => {
                let canonical = match self.config.roots.resolve_file(path) {
                    Ok(path) => path,
                    Err(err) => return CallToolResult::err_text(err),
                };
                let label = self.config.roots.display_relative(&canonical);
                let text = match self.workspace.read_text(&canonical) {
                    Ok(text) => text,
                    Err(err) => return CallToolResult::err_text(err),
                };
                (label, text, Some(canonical))
            }
            (None, Some(source)) => {
                let label = args
                    .input
                    .name
                    .clone()
                    .unwrap_or_else(|| "<memory>.fab".to_owned());
                (label, source.clone(), None)
            }
        };

        let request = IrViewRequest {
            name: &label,
            source: &source,
            path: canonical_path.as_deref(),
            stage,
            profile: args.profile.as_deref(),
            overlays: Some(self.workspace.overlays()),
        };
        match self.config.host.emit_ir(&request) {
            Ok(output) => CallToolResult::ok_json(json!({
                "document": label,
                "stage": output.stage.as_str(),
                "section_header": output.section_header,
                "sexp": output.sexp,
                "full_document": output.document,
            })),
            Err(err) => CallToolResult::err_text(err),
        }
    }

    fn tool_explain(&self, arguments: &Value) -> CallToolResult {
        let Ok(args) = serde_json::from_value::<ExplainArgs>(arguments.clone()) else {
            return CallToolResult::err_text(
                "invalid arguments for faber_explain: expected { query: string, locale?: string }",
            );
        };
        match self
            .config
            .host
            .explain(&args.query, args.locale.as_deref())
        {
            Ok(text) => CallToolResult::ok_text(text),
            Err(err) => CallToolResult::err_text(err),
        }
    }

    fn tool_corpus_search(&self, arguments: &Value) -> CallToolResult {
        let Ok(args) = serde_json::from_value::<CorpusSearchArgs>(arguments.clone()) else {
            return CallToolResult::err_text(
                "invalid arguments for faber_corpus_search: expected { query: string, locale?: string }",
            );
        };
        if args.query.trim().is_empty() {
            return CallToolResult::err_text("corpus search query must not be empty");
        }
        match self
            .config
            .host
            .corpus_search(args.query.trim(), args.locale.as_deref())
        {
            Ok(results) => CallToolResult::ok_json(json!({ "results": results })),
            Err(err) => CallToolResult::err_text(err),
        }
    }

    fn tool_doc(&self, arguments: &Value) -> CallToolResult {
        let Ok(args) = serde_json::from_value::<DocArgs>(arguments.clone()) else {
            return CallToolResult::err_text(
                "invalid arguments for faber_doc: expected { target: string }",
            );
        };
        let trimmed = args.target.trim();
        let confined_path = if trimmed == "norma" || trimmed.starts_with("norma:") {
            None
        } else {
            match self.config.roots.resolve_file(trimmed) {
                Ok(path) => Some(path),
                Err(err) => return CallToolResult::err_text(err),
            }
        };
        match self.config.host.doc(trimmed, confined_path.as_deref()) {
            Ok(text) => CallToolResult::ok_text(text),
            Err(err) => CallToolResult::err_text(err),
        }
    }

    fn resolve_optional_path(
        &self,
        input: &DocumentInputArgs,
    ) -> Result<Option<std::path::PathBuf>, String> {
        match (&input.path, &input.source) {
            (Some(_), Some(_)) => Err("provide either 'path' or 'source', not both".to_owned()),
            (None, None) => Err("either 'path' or 'source' is required".to_owned()),
            (Some(path), None) => self.config.roots.resolve_file(path).map(Some),
            (None, Some(_)) => Ok(None),
        }
    }

    fn analyze_document_input(
        &mut self,
        input: &DocumentInputArgs,
    ) -> Result<(String, String, DocumentAnalysis), String> {
        match (&input.path, &input.source) {
            (Some(_), Some(_)) => Err("provide either 'path' or 'source', not both".to_owned()),
            (None, None) => Err("either 'path' or 'source' is required".to_owned()),
            (Some(path), None) => {
                let canonical = self.config.roots.resolve_file(path)?;
                let label = self.config.roots.display_relative(&canonical);
                let (source, analysis) = self.workspace.analyze_file(&canonical)?;
                Ok((label, source.to_owned(), analysis.clone()))
            }
            (None, Some(source)) => {
                let label = input
                    .name
                    .clone()
                    .unwrap_or_else(|| "<memory>.fab".to_owned());
                let analysis = self.workspace.inspect_ephemeral_source(&label, source);
                Ok((label, source.clone(), analysis))
            }
        }
    }

    fn workspace_location_to_json(&self, loc: &WorkspaceLocation) -> Option<Value> {
        let text = self.workspace.read_text(&loc.path).ok()?;
        let lines = LineIndex::new(&text);
        let mut obj = span_with_snippet_json(&lines, loc.span);
        if let Some(map) = obj.as_object_mut() {
            map.insert(
                "path".to_owned(),
                Value::String(self.config.roots.display_relative(&loc.path)),
            );
        }
        Some(obj)
    }
}

#[derive(Debug, Default, Deserialize)]
struct WorkspaceSymbolsArgs {
    #[serde(default)]
    query: String,
}

#[derive(Debug, Deserialize)]
struct CheckSourceArgs {
    source: String,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CheckFileArgs {
    path: String,
}

#[derive(Debug, Deserialize)]
struct DocumentInputArgs {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct EmitIrArgs {
    #[serde(flatten)]
    input: DocumentInputArgs,
    stage: String,
    #[serde(default)]
    profile: Option<String>,
}

#[derive(Debug, Deserialize)]
struct NavArgs {
    #[serde(flatten)]
    input: DocumentInputArgs,
    #[serde(default)]
    symbol: Option<String>,
    #[serde(default)]
    line: Option<u32>,
    #[serde(default)]
    column: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct ReferencesArgs {
    #[serde(flatten)]
    nav: NavArgs,
    #[serde(default)]
    include_declaration: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ExplainArgs {
    query: String,
    #[serde(default)]
    locale: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CorpusSearchArgs {
    query: String,
    locale: Option<String>,
}

#[derive(Debug, Deserialize)]
struct DocArgs {
    target: String,
}

fn source_or_path_schema(extra: &[(&str, Value)]) -> Value {
    let mut properties = serde_json::Map::new();
    properties.insert(
        "path".to_owned(),
        json!({ "type": "string", "description": "Workspace-confined path to a .fab file (mutually exclusive with 'source')." }),
    );
    properties.insert(
        "source".to_owned(),
        json!({ "type": "string", "description": "Inline .fab document text (mutually exclusive with 'path')." }),
    );
    properties.insert(
        "name".to_owned(),
        json!({ "type": "string", "description": "Optional virtual file label when passing 'source'." }),
    );
    for (key, value) in extra {
        properties.insert((*key).to_owned(), value.clone());
    }
    json!({
        "type": "object",
        "properties": Value::Object(properties),
        "additionalProperties": false
    })
}

fn resolve_line_col_byte(
    lines: &LineIndex<'_>,
    line: Option<u32>,
    column: Option<u32>,
) -> Option<usize> {
    let line = line?;
    let column = column?;
    lines.byte_at_line_col(LineCol { line, column })
}

fn format_check_payload(label: &str, source: &str, analysis: &DocumentAnalysis) -> Value {
    let lines = LineIndex::new(source);
    let mut error_count = 0usize;
    let mut warning_count = 0usize;
    let mut info_count = 0usize;
    let diagnostics: Vec<Value> = analysis
        .diagnostics
        .iter()
        .map(|diag| {
            match diag.severity {
                DiagnosticSeverity::Error => error_count += 1,
                DiagnosticSeverity::Warning => warning_count += 1,
                DiagnosticSeverity::Info => info_count += 1,
            }
            diagnostic_to_json(&lines, diag)
        })
        .collect();
    json!({
        "document": label,
        "ok": error_count == 0,
        "error_count": error_count,
        "warning_count": warning_count,
        "info_count": info_count,
        "diagnostics": diagnostics,
    })
}

fn diagnostic_to_json(lines: &LineIndex<'_>, diag: &IdeDiagnostic) -> Value {
    let severity = match diag.severity {
        DiagnosticSeverity::Error => "error",
        DiagnosticSeverity::Warning => "warning",
        DiagnosticSeverity::Info => "info",
    };
    let start = lines.line_col_at_byte(diag.span.start);
    let end = lines.line_col_at_byte(diag.span.end);
    let line_snippet = lines
        .line_text(usize::try_from(start.line.saturating_sub(1)).unwrap_or(0))
        .unwrap_or("");
    json!({
        "severity": severity,
        "code": diag.code,
        "message": diag.message,
        "help": diag.help,
        "start": { "line": start.line, "column": start.column },
        "end": { "line": end.line, "column": end.column },
        "snippet": line_snippet,
    })
}

fn outline_symbol_to_json(lines: &LineIndex<'_>, sym: &OutlineSymbol) -> Value {
    let children: Vec<Value> = sym
        .children
        .iter()
        .map(|child| outline_symbol_to_json(lines, child))
        .collect();
    json!({
        "name": sym.name,
        "kind": sym.kind.as_str(),
        "detail": sym.detail,
        "span": span_to_json(lines, sym.full_span),
        "selection_span": span_to_json(lines, sym.selection_span),
        "children": children,
    })
}

fn symbol_hit_to_json(lines: &LineIndex<'_>, hit: &SymbolHit) -> Value {
    let start = lines.line_col_at_byte(hit.selection_span.start);
    let snippet = lines
        .line_text(usize::try_from(start.line.saturating_sub(1)).unwrap_or(0))
        .unwrap_or("");
    json!({
        "name": hit.name,
        "qualified_name": hit.qualified_name,
        "kind": hit.kind.as_str(),
        "span": span_to_json(lines, hit.selection_span),
        "snippet": snippet,
        "hover_markdown": hit.hover_markdown,
    })
}

fn span_to_json(lines: &LineIndex<'_>, span: TextSpan) -> Value {
    let start = lines.line_col_at_byte(span.start);
    let end = lines.line_col_at_byte(span.end);
    json!({
        "start": { "line": start.line, "column": start.column },
        "end": { "line": end.line, "column": end.column },
    })
}

fn span_with_snippet_json(lines: &LineIndex<'_>, span: TextSpan) -> Value {
    let start = lines.line_col_at_byte(span.start);
    let end = lines.line_col_at_byte(span.end);
    let snippet = lines
        .line_text(usize::try_from(start.line.saturating_sub(1)).unwrap_or(0))
        .unwrap_or("");
    json!({
        "start": { "line": start.line, "column": start.column },
        "end": { "line": end.line, "column": end.column },
        "snippet": snippet,
    })
}
