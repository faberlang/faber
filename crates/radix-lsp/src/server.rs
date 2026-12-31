//! Stateful LSP session, versioned document store, and stdio event loop.
//!
//! Tracks open in-memory document snapshots with monotonic generation stamps so
//! stale diagnostic results are suppressed and closed documents always clear
//! published diagnostics. The transport loop is generic over `BufRead` and
//! `Write` so end-to-end protocol tests run in-process without spawning a child
//! process.

use crate::completion::{completions_for_document, empty_completion_list};
use crate::diagnostics::{
    convert_ide_diagnostic, file_path_for_uri, inspect_document, uri_for_file_path,
};
use crate::index::{
    CachedModuleSummary, DocumentIndex, WorkspaceCacheMetrics, WorkspaceSemanticCache,
    convert_symbol_kind,
};
use crate::position::{LineIndex, apply_range_edit, range_for_text_span};
use crate::protocol::{
    CompletionOptions, CompletionParams, DiagnosticOptions, DidChangeTextDocumentParams,
    DidCloseTextDocumentParams, DidOpenTextDocumentParams, DocumentDiagnosticParams,
    DocumentSymbolParams, ERR_INTERNAL, ERR_INVALID_PARAMS, ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND, ERR_PARSE, ERR_SERVER_NOT_INITIALIZED, FullDocumentDiagnosticReport,
    Hover, IncomingMessage, InitializeParams, InitializeResult, Location, LspDiagnostic,
    MarkupContent, OutgoingMessage, OutgoingNotification, OutgoingResponse,
    PublishDiagnosticsParams, ReferenceParams, RequestId, SemanticTokensLegend,
    SemanticTokensOptions, SemanticTokensParams, SemanticTokensResult, ServerCapabilities,
    ServerInfo, SymbolInformation, TextDocumentPositionParams, TextDocumentSyncOptions,
    TransportError, ViewIrParams, ViewIrResult, WorkspaceSymbolParams, read_message, write_message,
};
use radix_ide::{
    IrStage, IrViewProvider, IrViewRequest, LineIndex as IdeLineIndex, SemanticTokenModifiers,
    SemanticTokenType, UnsupportedIrViewProvider, WorkspaceLocation, WorkspaceSession,
    encode_lsp_semantic_tokens, normalize_workspace_path, semantic_tokens_for_document,
};
use radix_module::driver::Config;
use radix_module::locale::LocalePack;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Runtime configuration injected by the CLI host into [`Server`].
#[derive(Clone)]
pub struct ServerConfig {
    /// Compiler driver config (carries embedded locale loader and product defaults).
    pub compiler_config: Config,
    /// Diagnostic rendering locale pack (typically `en`).
    pub diagnostics_pack: Option<LocalePack>,
    /// Server version advertised in `initialize.serverInfo`.
    pub server_version: String,
    /// Whether `file://` documents resolve sibling/package/`norma:*` imports
    /// through [`WorkspaceSession`] (default: `true`).
    pub discover_workspace_imports: bool,
    /// Optional read-only IR emitter powering the custom `faber/viewIr` request.
    pub ir_provider: Arc<dyn IrViewProvider>,
}

impl fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServerConfig")
            .field("compiler_config", &self.compiler_config)
            .field("diagnostics_pack", &self.diagnostics_pack.is_some())
            .field("server_version", &self.server_version)
            .field(
                "discover_workspace_imports",
                &self.discover_workspace_imports,
            )
            .finish_non_exhaustive()
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            compiler_config: Config::default(),
            diagnostics_pack: None,
            server_version: env!("CARGO_PKG_VERSION").to_owned(),
            discover_workspace_imports: true,
            ir_provider: Arc::new(UnsupportedIrViewProvider),
        }
    }
}

/// Versioned in-memory snapshot of one open document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentSnapshot {
    /// Client-supplied document URI.
    pub uri: String,
    /// Latest client document version.
    pub version: i32,
    /// Server-assigned monotonic generation for stale-result suppression.
    pub generation: u64,
    /// Raw document text (including optional `+++` frontmatter).
    pub text: String,
    /// Latest published diagnostics for this snapshot.
    pub diagnostics: Vec<LspDiagnostic>,
    /// Semantic and outline index built for this snapshot, when available.
    pub index: Option<DocumentIndex>,
}

/// Completed diagnostic analysis tagged with the snapshot identity it analyzed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalysisResult {
    /// Target document URI.
    pub uri: String,
    /// Document version that was checked.
    pub version: i32,
    /// Server generation that was checked.
    pub generation: u64,
    /// Computed LSP diagnostics.
    pub diagnostics: Vec<LspDiagnostic>,
    /// Computed semantic and outline index, if analysis produced one.
    pub index: Option<DocumentIndex>,
}

/// Lifecycle state of the language server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LifecycleState {
    /// Waiting for `initialize`.
    Uninitialized,
    /// Serving requests and notifications.
    Initialized,
    /// Received `shutdown`; waiting for `exit`.
    Shutdown,
    /// Received `exit` with the process exit code (`0` after `shutdown`, `1` otherwise).
    Exited(i32),
}

/// In-memory Faber Language Server state machine.
pub struct Server {
    config: ServerConfig,
    lifecycle: LifecycleState,
    next_generation: u64,
    documents: BTreeMap<String, DocumentSnapshot>,
    workspace: WorkspaceSession,
    semantic_cache: WorkspaceSemanticCache,
}

impl Server {
    /// Create a new uninitialized server with the given configuration.
    #[must_use]
    pub fn new(config: ServerConfig) -> Self {
        let workspace = WorkspaceSession::new(
            config.compiler_config.clone(),
            config.diagnostics_pack.clone(),
        );
        Self {
            config,
            lifecycle: LifecycleState::Uninitialized,
            next_generation: 0,
            documents: BTreeMap::new(),
            workspace,
            semantic_cache: WorkspaceSemanticCache::new(),
        }
    }

    /// Borrow cumulative and latest-edit workspace semantic cache metrics.
    #[must_use]
    pub const fn cache_metrics(&self) -> &WorkspaceCacheMetrics {
        self.semantic_cache.metrics()
    }

    /// Borrow the in-memory workspace semantic summary cache.
    #[must_use]
    pub const fn semantic_cache(&self) -> &WorkspaceSemanticCache {
        &self.semantic_cache
    }

    /// Return the process exit code once `exit` has been handled, or `None` while running.
    #[must_use]
    pub fn exit_code(&self) -> Option<i32> {
        match self.lifecycle {
            LifecycleState::Exited(code) => Some(code),
            LifecycleState::Uninitialized
            | LifecycleState::Initialized
            | LifecycleState::Shutdown => None,
        }
    }

    /// Borrow the currently open document snapshot for `uri`, if present.
    #[must_use]
    pub fn document(&self, uri: &str) -> Option<&DocumentSnapshot> {
        self.documents.get(uri)
    }

    /// Commit an analysis result only if it still matches the open document's
    /// current `(version, generation)`.
    ///
    /// Stale or post-close results are discarded and return `None`.
    pub fn commit_analysis(&mut self, result: AnalysisResult) -> Option<OutgoingMessage> {
        let snapshot = self.documents.get_mut(&result.uri)?;
        if snapshot.version != result.version || snapshot.generation != result.generation {
            return None;
        }
        snapshot.diagnostics.clone_from(&result.diagnostics);
        snapshot.index = result.index;
        Some(publish_diagnostics_notification(
            result.uri,
            Some(result.version),
            result.diagnostics,
        ))
    }

    /// Process one raw JSON-RPC payload and return any outgoing protocol messages.
    pub fn handle_raw_message(&mut self, raw_json: &str) -> Vec<OutgoingMessage> {
        let message: IncomingMessage = match serde_json::from_str(raw_json) {
            Ok(msg) => msg,
            Err(err) => {
                return vec![OutgoingMessage::Response(OutgoingResponse::err(
                    None,
                    ERR_PARSE,
                    format!("failed to parse JSON-RPC message: {err}"),
                ))];
            }
        };
        self.handle_message(message)
    }

    /// Run the framed stdio LSP loop until `exit` or EOF on `reader`.
    ///
    /// Returns the LSP-mandated exit status (`0` if `shutdown` preceded `exit` or EOF,
    /// `1` if `exit` arrived without `shutdown`).
    ///
    /// # Errors
    ///
    /// Returns [`TransportError`] if reading or writing a protocol frame fails.
    pub fn run_stdio<R: BufRead, W: Write>(
        &mut self,
        mut reader: R,
        mut writer: W,
    ) -> Result<i32, TransportError> {
        while self.exit_code().is_none() {
            let Some(raw_json) = read_message(&mut reader)? else {
                break;
            };
            let outgoing = self.handle_raw_message(&raw_json);
            for message in outgoing {
                let encoded = message.to_json().map_err(|err| {
                    TransportError::InvalidHeader(format!(
                        "failed to encode JSON-RPC response: {err}"
                    ))
                })?;
                write_message(&mut writer, &encoded)?;
            }
        }
        Ok(self.exit_code().unwrap_or(0))
    }

    fn bump_generation(&mut self) -> u64 {
        self.next_generation = self.next_generation.saturating_add(1);
        self.next_generation
    }

    fn handle_message(&mut self, message: IncomingMessage) -> Vec<OutgoingMessage> {
        let Some(method) = message.method else {
            // Ignore client responses or malformed envelopes without a method.
            return Vec::new();
        };

        if let Some(id) = message.id {
            return self.handle_request(id, &method, message.params);
        }
        self.handle_notification(&method, message.params)
    }

    fn handle_request(
        &mut self,
        id: RequestId,
        method: &str,
        params: Option<Value>,
    ) -> Vec<OutgoingMessage> {
        match self.lifecycle {
            LifecycleState::Uninitialized => {
                if method != "initialize" {
                    return vec![OutgoingMessage::Response(OutgoingResponse::err(
                        Some(id),
                        ERR_SERVER_NOT_INITIALIZED,
                        format!("server not initialized before request '{method}'"),
                    ))];
                }
                self.lifecycle = LifecycleState::Initialized;
                if let Some(init_params) = parse_params::<InitializeParams>(params) {
                    let mut root_set = false;
                    if let Some(root_uri) = init_params.root_uri
                        && let Some(root_path) = file_path_for_uri(&root_uri)
                    {
                        self.workspace.add_root(&root_path);
                        self.semantic_cache.set_root(root_path);
                        root_set = true;
                    }
                    if let Some(folders) = init_params.workspace_folders {
                        for folder in folders {
                            if let Some(root_path) = file_path_for_uri(&folder.uri) {
                                self.workspace.add_root(&root_path);
                                if !root_set {
                                    self.semantic_cache.set_root(root_path);
                                    root_set = true;
                                }
                            }
                        }
                    }
                }
                let result = InitializeResult {
                    capabilities: ServerCapabilities {
                        text_document_sync: TextDocumentSyncOptions {
                            open_close: true,
                            change: 1,
                        },
                        diagnostic_provider: DiagnosticOptions {
                            inter_file_dependencies: self.config.discover_workspace_imports,
                            workspace_diagnostics: false,
                        },
                        hover_provider: true,
                        definition_provider: true,
                        references_provider: true,
                        document_symbol_provider: true,
                        workspace_symbol_provider: self.config.discover_workspace_imports,
                        completion_provider: CompletionOptions {
                            resolve_provider: false,
                        },
                        semantic_tokens_provider: SemanticTokensOptions {
                            legend: SemanticTokensLegend {
                                token_types: SemanticTokenType::LEGEND_NAMES
                                    .iter()
                                    .map(|name| (*name).to_owned())
                                    .collect(),
                                token_modifiers: SemanticTokenModifiers::LEGEND_NAMES
                                    .iter()
                                    .map(|name| (*name).to_owned())
                                    .collect(),
                            },
                            full: true,
                        },
                        experimental: Some(json!({
                            "faber": {
                                "viewIr": {
                                    "stages": ["hir", "mir", "kir", "lir"]
                                }
                            }
                        })),
                    },
                    server_info: ServerInfo {
                        name: "faber-lsp".to_owned(),
                        version: self.config.server_version.clone(),
                    },
                };
                match serde_json::to_value(result) {
                    Ok(value) => vec![OutgoingMessage::Response(OutgoingResponse::ok(id, value))],
                    Err(err) => vec![OutgoingMessage::Response(OutgoingResponse::err(
                        Some(id),
                        ERR_INVALID_REQUEST,
                        format!("failed to serialize initialize result: {err}"),
                    ))],
                }
            }
            LifecycleState::Shutdown | LifecycleState::Exited(_) => {
                vec![OutgoingMessage::Response(OutgoingResponse::err(
                    Some(id),
                    ERR_INVALID_REQUEST,
                    format!("server is shutting down; refusing request '{method}'"),
                ))]
            }
            LifecycleState::Initialized => match method {
                "initialize" => vec![OutgoingMessage::Response(OutgoingResponse::err(
                    Some(id),
                    ERR_INVALID_REQUEST,
                    "server is already initialized",
                ))],
                "shutdown" => {
                    self.lifecycle = LifecycleState::Shutdown;
                    vec![OutgoingMessage::Response(OutgoingResponse::ok(
                        id,
                        Value::Null,
                    ))]
                }
                "textDocument/diagnostic" => self.handle_pull_diagnostic(id, params),
                "textDocument/hover" => self.handle_hover(id, params),
                "textDocument/definition" => self.handle_definition(id, params),
                "textDocument/references" => self.handle_references(id, params),
                "textDocument/documentSymbol" => self.handle_document_symbol(id, params),
                "textDocument/completion" => self.handle_completion(id, params),
                "textDocument/semanticTokens/full" => self.handle_semantic_tokens_full(id, params),
                "workspace/symbol" => self.handle_workspace_symbol(id, params),
                "faber/viewIr" => self.handle_view_ir(id, params),
                _ => vec![OutgoingMessage::Response(OutgoingResponse::err(
                    Some(id),
                    ERR_METHOD_NOT_FOUND,
                    format!("unsupported LSP request method '{method}'"),
                ))],
            },
        }
    }

    fn handle_notification(&mut self, method: &str, params: Option<Value>) -> Vec<OutgoingMessage> {
        if method == "exit" {
            let code = match self.lifecycle {
                LifecycleState::Shutdown => 0,
                LifecycleState::Uninitialized
                | LifecycleState::Initialized
                | LifecycleState::Exited(_) => 1,
            };
            self.lifecycle = LifecycleState::Exited(code);
            return Vec::new();
        }

        if self.lifecycle != LifecycleState::Initialized {
            return Vec::new();
        }

        match method {
            "textDocument/didOpen" => self.handle_did_open(params),
            "textDocument/didChange" => self.handle_did_change(params),
            "textDocument/didClose" => self.handle_did_close(params),
            // Lifecycle and editor housekeeping notifications require no reply.
            _ => Vec::new(),
        }
    }

    fn handle_did_open(&mut self, params: Option<Value>) -> Vec<OutgoingMessage> {
        let Some(open) = parse_params::<DidOpenTextDocumentParams>(params) else {
            return Vec::new();
        };
        let uri = open.text_document.uri;
        let version = open.text_document.version;
        let text = open.text_document.text;
        let generation = self.bump_generation();

        self.documents.insert(
            uri.clone(),
            DocumentSnapshot {
                uri: uri.clone(),
                version,
                generation,
                text: text.clone(),
                diagnostics: Vec::new(),
                index: None,
            },
        );
        self.check_and_publish(&uri, version, generation, &text)
    }

    fn handle_did_change(&mut self, params: Option<Value>) -> Vec<OutgoingMessage> {
        let Some(change) = parse_params::<DidChangeTextDocumentParams>(params) else {
            return Vec::new();
        };
        let uri = change.text_document.uri;
        let version = change.text_document.version;

        let Some(doc) = self.documents.get(&uri) else {
            return Vec::new();
        };
        let mut updated_text = doc.text.clone();
        for event in change.content_changes {
            if let Some(range) = event.range {
                if let Some(next) = apply_range_edit(&updated_text, range, &event.text) {
                    updated_text = next;
                }
            } else {
                updated_text = event.text;
            }
        }

        let generation = self.bump_generation();
        self.documents.insert(
            uri.clone(),
            DocumentSnapshot {
                uri: uri.clone(),
                version,
                generation,
                text: updated_text.clone(),
                diagnostics: Vec::new(),
                index: None,
            },
        );
        self.check_and_publish(&uri, version, generation, &updated_text)
    }

    fn handle_did_close(&mut self, params: Option<Value>) -> Vec<OutgoingMessage> {
        let Some(close) = parse_params::<DidCloseTextDocumentParams>(params) else {
            return Vec::new();
        };
        let uri = close.text_document.uri;
        self.documents.remove(&uri);
        let mut outgoing = vec![publish_diagnostics_notification(
            uri.clone(),
            None,
            Vec::new(),
        )];
        if self.config.discover_workspace_imports
            && let Some(path) = file_path_for_uri(&uri)
        {
            let norm_path = normalize_workspace_path(&path);
            let baseline = self.semantic_cache.entries().clone();
            self.workspace.remove_overlay(&norm_path);
            self.semantic_cache.remove(&norm_path);
            let mut current = self.semantic_cache.entries().clone();
            let live_plan = self.semantic_cache.plan(&baseline, &current);
            let mut invalidated_paths = BTreeSet::new();
            invalidated_paths.insert(norm_path);
            let (dep_outgoing, _reanalyzed, _skipped, _saw_fallback, _plan) = self
                .propagate_workspace_updates(
                    &baseline,
                    &mut current,
                    live_plan,
                    BTreeSet::new(),
                    invalidated_paths,
                    Vec::new(),
                    false,
                );
            for entry in current.into_values() {
                self.semantic_cache.insert(entry);
            }
            outgoing.extend(dep_outgoing);
        }
        outgoing
    }

    fn handle_pull_diagnostic(&self, id: RequestId, params: Option<Value>) -> Vec<OutgoingMessage> {
        let Some(req) = parse_params::<DocumentDiagnosticParams>(params) else {
            return vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "invalid textDocument/diagnostic parameters",
            ))];
        };
        let items = self
            .documents
            .get(&req.text_document.uri)
            .map(|doc| doc.diagnostics.clone())
            .unwrap_or_default();
        let report = FullDocumentDiagnosticReport {
            kind: "full".to_owned(),
            items,
        };
        match serde_json::to_value(report) {
            Ok(value) => vec![OutgoingMessage::Response(OutgoingResponse::ok(id, value))],
            Err(err) => vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_REQUEST,
                format!("failed to serialize diagnostic report: {err}"),
            ))],
        }
    }

    fn handle_hover(&mut self, id: RequestId, params: Option<Value>) -> Vec<OutgoingMessage> {
        let Some(req) = parse_params::<TextDocumentPositionParams>(params) else {
            return vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "invalid textDocument/hover parameters",
            ))];
        };
        let hover = self.resolve_hover(&req.text_document.uri, req.position);
        let value = match hover {
            Some(hover) => match serde_json::to_value(hover) {
                Ok(val) => val,
                Err(err) => {
                    return vec![OutgoingMessage::Response(OutgoingResponse::err(
                        Some(id),
                        ERR_INVALID_REQUEST,
                        format!("failed to serialize hover result: {err}"),
                    ))];
                }
            },
            None => Value::Null,
        };
        vec![OutgoingMessage::Response(OutgoingResponse::ok(id, value))]
    }

    fn handle_definition(&mut self, id: RequestId, params: Option<Value>) -> Vec<OutgoingMessage> {
        let Some(req) = parse_params::<TextDocumentPositionParams>(params) else {
            return vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "invalid textDocument/definition parameters",
            ))];
        };
        let location = self.resolve_definition(&req.text_document.uri, req.position);
        let value = match location {
            Some(loc) => match serde_json::to_value(loc) {
                Ok(val) => val,
                Err(err) => {
                    return vec![OutgoingMessage::Response(OutgoingResponse::err(
                        Some(id),
                        ERR_INVALID_REQUEST,
                        format!("failed to serialize definition result: {err}"),
                    ))];
                }
            },
            None => Value::Null,
        };
        vec![OutgoingMessage::Response(OutgoingResponse::ok(id, value))]
    }

    fn handle_references(&mut self, id: RequestId, params: Option<Value>) -> Vec<OutgoingMessage> {
        let Some(req) = parse_params::<ReferenceParams>(params) else {
            return vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "invalid textDocument/references parameters",
            ))];
        };
        let locations = self.resolve_references(
            &req.text_document.uri,
            req.position,
            req.context.include_declaration,
        );
        match serde_json::to_value(locations) {
            Ok(value) => vec![OutgoingMessage::Response(OutgoingResponse::ok(id, value))],
            Err(err) => vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_REQUEST,
                format!("failed to serialize references result: {err}"),
            ))],
        }
    }

    fn handle_document_symbol(&self, id: RequestId, params: Option<Value>) -> Vec<OutgoingMessage> {
        let Some(req) = parse_params::<DocumentSymbolParams>(params) else {
            return vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "invalid textDocument/documentSymbol parameters",
            ))];
        };
        let symbols = self
            .documents
            .get(&req.text_document.uri)
            .and_then(|doc| doc.index.as_ref())
            .map(|index| index.document_symbols().to_vec())
            .unwrap_or_default();
        match serde_json::to_value(symbols) {
            Ok(value) => vec![OutgoingMessage::Response(OutgoingResponse::ok(id, value))],
            Err(err) => vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_REQUEST,
                format!("failed to serialize document symbols: {err}"),
            ))],
        }
    }

    fn handle_completion(&self, id: RequestId, params: Option<Value>) -> Vec<OutgoingMessage> {
        let Some(req) = parse_params::<CompletionParams>(params) else {
            return vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "invalid textDocument/completion parameters",
            ))];
        };
        let uri = req.text_document.uri;
        let list = if let Some(doc) = self.documents.get(&uri) {
            let path = file_path_for_uri(&uri);
            let name = path
                .as_ref()
                .map_or_else(|| uri.clone(), |p| p.display().to_string());
            completions_for_document(&name, &doc.text, req.position, &self.config.compiler_config)
        } else {
            empty_completion_list()
        };
        match serde_json::to_value(list) {
            Ok(value) => vec![OutgoingMessage::Response(OutgoingResponse::ok(id, value))],
            Err(err) => vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INTERNAL,
                format!("failed to serialize completion list: {err}"),
            ))],
        }
    }

    fn handle_workspace_symbol(
        &mut self,
        id: RequestId,
        params: Option<Value>,
    ) -> Vec<OutgoingMessage> {
        let query = parse_params::<WorkspaceSymbolParams>(params)
            .map(|p| p.query)
            .unwrap_or_default();
        let hits = self.workspace.workspace_symbols(&query);
        let mut items = Vec::with_capacity(hits.len());
        for ws_hit in hits {
            let Ok(text) = self.workspace.read_text(&ws_hit.path) else {
                continue;
            };
            let line_index = LineIndex::new(&text);
            let container_name = ws_hit.hit.qualified_name.as_deref().and_then(|q| {
                q.rsplit_once('.')
                    .map(|(container, _)| container.to_owned())
            });
            items.push(SymbolInformation {
                name: ws_hit.hit.name,
                kind: convert_symbol_kind(ws_hit.hit.kind),
                location: Location {
                    uri: uri_for_file_path(&ws_hit.path),
                    range: range_for_text_span(&line_index, ws_hit.hit.selection_span),
                },
                container_name,
            });
        }
        match serde_json::to_value(items) {
            Ok(value) => vec![OutgoingMessage::Response(OutgoingResponse::ok(id, value))],
            Err(err) => vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_REQUEST,
                format!("failed to serialize workspace symbols: {err}"),
            ))],
        }
    }

    fn resolve_hover(&mut self, uri: &str, position: crate::protocol::Position) -> Option<Hover> {
        if self.config.discover_workspace_imports
            && let Some(path) = file_path_for_uri(uri)
            && let Some(doc_text) = self.documents.get(uri).map(|doc| doc.text.clone())
        {
            let line_index = LineIndex::new(&doc_text);
            let raw_byte = line_index.byte_at_position(position)?;
            if let Some(info) = self.workspace.hover(&path, raw_byte) {
                return Some(Hover {
                    contents: MarkupContent {
                        kind: "markdown".to_owned(),
                        value: info.markdown,
                    },
                    range: Some(range_for_text_span(&line_index, info.span)),
                });
            }
        }
        self.documents.get(uri).and_then(|doc| {
            doc.index
                .as_ref()
                .and_then(|index| index.hover(&doc.text, position))
        })
    }

    fn resolve_definition(
        &mut self,
        uri: &str,
        position: crate::protocol::Position,
    ) -> Option<Location> {
        if self.config.discover_workspace_imports
            && let Some(path) = file_path_for_uri(uri)
            && let Some(doc_text) = self.documents.get(uri).map(|doc| doc.text.clone())
        {
            let line_index = LineIndex::new(&doc_text);
            let raw_byte = line_index.byte_at_position(position)?;
            if let Some(loc) = self.workspace.definition(&path, raw_byte) {
                return self.workspace_location_to_lsp(&loc);
            }
        }
        self.documents.get(uri).and_then(|doc| {
            doc.index
                .as_ref()
                .and_then(|index| index.definition(&doc.uri, &doc.text, position))
        })
    }

    fn resolve_references(
        &mut self,
        uri: &str,
        position: crate::protocol::Position,
        include_declaration: bool,
    ) -> Vec<Location> {
        if self.config.discover_workspace_imports
            && let Some(path) = file_path_for_uri(uri)
            && let Some(doc_text) = self.documents.get(uri).map(|doc| doc.text.clone())
        {
            let line_index = LineIndex::new(&doc_text);
            if let Some(raw_byte) = line_index.byte_at_position(position) {
                let ws_locs = self
                    .workspace
                    .references(&path, raw_byte, include_declaration);
                if !ws_locs.is_empty() {
                    return ws_locs
                        .iter()
                        .filter_map(|loc| self.workspace_location_to_lsp(loc))
                        .collect();
                }
            }
        }
        self.documents
            .get(uri)
            .and_then(|doc| {
                doc.index.as_ref().map(|index| {
                    index.references(&doc.uri, &doc.text, position, include_declaration)
                })
            })
            .unwrap_or_default()
    }

    fn handle_semantic_tokens_full(
        &self,
        id: RequestId,
        params: Option<Value>,
    ) -> Vec<OutgoingMessage> {
        let Some(params) = parse_params::<SemanticTokensParams>(params) else {
            return vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "invalid textDocument/semanticTokens/full parameters",
            ))];
        };
        let uri = params.text_document.uri;
        let path = file_path_for_uri(&uri);
        let (text, ide_index) = if let Some(doc) = self.documents.get(&uri) {
            (
                doc.text.clone(),
                doc.index.as_ref().map(DocumentIndex::inner),
            )
        } else if let Some(file_path) = path.as_deref()
            && let Ok(disk_text) = self.workspace.read_text(file_path)
        {
            (disk_text, None)
        } else {
            return vec![OutgoingMessage::Response(OutgoingResponse::ok(
                id,
                json!({ "data": [] }),
            ))];
        };
        let name = path
            .as_ref()
            .map_or_else(|| uri.clone(), |p| p.display().to_string());
        let tokens =
            semantic_tokens_for_document(&name, &text, ide_index, &self.config.compiler_config);
        let line_index = IdeLineIndex::new(&text);
        let data = encode_lsp_semantic_tokens(&line_index, &tokens);
        let payload = SemanticTokensResult { data };
        match serde_json::to_value(payload) {
            Ok(value) => vec![OutgoingMessage::Response(OutgoingResponse::ok(id, value))],
            Err(err) => vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INTERNAL,
                format!("failed to serialize semantic tokens: {err}"),
            ))],
        }
    }

    fn handle_view_ir(&self, id: RequestId, params: Option<Value>) -> Vec<OutgoingMessage> {
        let Some(params) = parse_params::<ViewIrParams>(params) else {
            return vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_PARAMS,
                "invalid faber/viewIr parameters: expected { textDocument: { uri }, stage, profile? }",
            ))];
        };
        let Some(stage) = IrStage::parse(&params.stage) else {
            return vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_PARAMS,
                format!(
                    "unsupported IR stage '{}': expected one of 'hir', 'mir', 'kir', 'lir'",
                    params.stage
                ),
            ))];
        };
        let uri = params.text_document.uri;
        let path = file_path_for_uri(&uri);
        let source = if let Some(doc) = self.documents.get(&uri) {
            doc.text.clone()
        } else if let Some(file_path) = path.as_deref() {
            match self.workspace.read_text(file_path) {
                Ok(text) => text,
                Err(err) => {
                    return vec![OutgoingMessage::Response(OutgoingResponse::err(
                        Some(id),
                        ERR_INVALID_PARAMS,
                        err,
                    ))];
                }
            }
        } else {
            return vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INVALID_PARAMS,
                format!("document '{uri}' is not open and is not a readable file:// URI"),
            ))];
        };

        let name = path
            .as_ref()
            .map_or_else(|| uri.clone(), |p| p.display().to_string());
        let request = IrViewRequest {
            name: &name,
            source: &source,
            path: path.as_deref(),
            stage,
            profile: params.profile.as_deref(),
            overlays: Some(self.workspace.overlays()),
        };
        match self.config.ir_provider.emit_ir(&request) {
            Ok(output) => {
                let payload = ViewIrResult {
                    uri,
                    stage: output.stage.as_str().to_owned(),
                    section_header: output.section_header,
                    sexp: output.sexp,
                    document: output.document,
                };
                match serde_json::to_value(payload) {
                    Ok(value) => vec![OutgoingMessage::Response(OutgoingResponse::ok(id, value))],
                    Err(err) => vec![OutgoingMessage::Response(OutgoingResponse::err(
                        Some(id),
                        ERR_INTERNAL,
                        format!("failed to serialize faber/viewIr result: {err}"),
                    ))],
                }
            }
            Err(err) => vec![OutgoingMessage::Response(OutgoingResponse::err(
                Some(id),
                ERR_INTERNAL,
                err,
            ))],
        }
    }

    fn workspace_location_to_lsp(&self, loc: &WorkspaceLocation) -> Option<Location> {
        let text = self.workspace.read_text(&loc.path).ok()?;
        let line_index = LineIndex::new(&text);
        Some(Location {
            uri: uri_for_file_path(&loc.path),
            range: range_for_text_span(&line_index, loc.span),
        })
    }

    fn analyze_workspace_document(
        &mut self,
        uri: &str,
        path: &Path,
        text: &str,
    ) -> (Vec<LspDiagnostic>, DocumentIndex) {
        if let Ok((raw, analysis)) = self.workspace.analyze_file(path) {
            let line_index = LineIndex::new(raw);
            let diagnostics = analysis
                .diagnostics
                .iter()
                .map(|diag| convert_ide_diagnostic(&line_index, diag))
                .collect();
            let index = DocumentIndex::from_ide(raw, analysis.index.clone());
            (diagnostics, index)
        } else {
            inspect_document(
                uri,
                text,
                &self.config.compiler_config,
                self.config.diagnostics_pack.as_ref(),
            )
        }
    }

    fn check_and_publish(
        &mut self,
        uri: &str,
        version: i32,
        generation: u64,
        text: &str,
    ) -> Vec<OutgoingMessage> {
        if !self.config.discover_workspace_imports {
            let (diagnostics, index) = inspect_document(
                uri,
                text,
                &self.config.compiler_config,
                self.config.diagnostics_pack.as_ref(),
            );
            let result = AnalysisResult {
                uri: uri.to_owned(),
                version,
                generation,
                diagnostics,
                index: Some(index),
            };
            return self.commit_analysis(result).into_iter().collect();
        }

        let Some(path) = file_path_for_uri(uri) else {
            let (diagnostics, index) = inspect_document(
                uri,
                text,
                &self.config.compiler_config,
                self.config.diagnostics_pack.as_ref(),
            );
            let result = AnalysisResult {
                uri: uri.to_owned(),
                version,
                generation,
                diagnostics,
                index: Some(index),
            };
            return self.commit_analysis(result).into_iter().collect();
        };

        let norm_path = normalize_workspace_path(&path);
        self.workspace.set_overlay(&norm_path, text.to_owned());

        let (diagnostics, index) = self.analyze_workspace_document(uri, &norm_path, text);
        let fresh_entry = self.semantic_cache.extract_module_summary(
            &norm_path,
            uri,
            text,
            &self.config.compiler_config,
            self.workspace.overlays(),
            &diagnostics,
            Some(&index),
        );

        let prev_entry = self.semantic_cache.entry(&norm_path).cloned();
        let digest_hit = prev_entry.as_ref().is_some_and(|prev| {
            prev.is_provable()
                && fresh_entry.is_provable()
                && prev.semantic_digest() == fresh_entry.semantic_digest()
                && prev.export_names == fresh_entry.export_names
        });
        let dirty_facts_shifted = prev_entry
            .as_ref()
            .is_none_or(|prev| module_facts_shifted(prev, &fresh_entry));

        let baseline = self.semantic_cache.entries().clone();
        let mut current = baseline.clone();
        current.insert(norm_path.clone(), fresh_entry.clone());
        let live_plan = self.semantic_cache.plan(&baseline, &current);

        let mut outgoing = Vec::new();
        let dirty_result = AnalysisResult {
            uri: uri.to_owned(),
            version,
            generation,
            diagnostics,
            index: Some(index),
        };
        if let Some(msg) = self.commit_analysis(dirty_result) {
            outgoing.push(msg);
        }

        let mut visited = BTreeSet::new();
        visited.insert(norm_path.clone());
        let mut invalidated_paths = BTreeSet::new();
        if dirty_facts_shifted {
            invalidated_paths.insert(norm_path);
        }
        let (dep_outgoing, reanalyzed_uris, skipped_uris, saw_fallback, final_plan) = self
            .propagate_workspace_updates(
                &baseline,
                &mut current,
                live_plan,
                visited,
                invalidated_paths,
                vec![uri.to_owned()],
                !fresh_entry.is_provable(),
            );
        outgoing.extend(dep_outgoing);

        for entry in current.into_values() {
            self.semantic_cache.insert(entry);
        }

        let metrics = self.semantic_cache.metrics_mut();
        if digest_hit {
            metrics.digest_hits = metrics.digest_hits.saturating_add(1);
        } else {
            metrics.digest_misses = metrics.digest_misses.saturating_add(1);
        }
        metrics.reanalyzed_modules = metrics
            .reanalyzed_modules
            .saturating_add(reanalyzed_uris.len() as u64);
        metrics.skipped_modules = metrics
            .skipped_modules
            .saturating_add(skipped_uris.len() as u64);
        if saw_fallback {
            metrics.full_fallbacks = metrics.full_fallbacks.saturating_add(1);
        }
        metrics.last_reanalyzed_uris = reanalyzed_uris;
        metrics.last_skipped_uris = skipped_uris;
        metrics.last_plan = Some(final_plan);

        outgoing
    }

    #[allow(clippy::too_many_arguments)]
    fn propagate_workspace_updates(
        &mut self,
        baseline: &BTreeMap<PathBuf, CachedModuleSummary>,
        current: &mut BTreeMap<PathBuf, CachedModuleSummary>,
        mut live_plan: radix_program_cache::ir_cache::InvalidationPlan,
        mut visited: BTreeSet<PathBuf>,
        mut invalidated_paths: BTreeSet<PathBuf>,
        mut reanalyzed_uris: Vec<String>,
        mut saw_fallback: bool,
    ) -> (
        Vec<OutgoingMessage>,
        Vec<String>,
        Vec<String>,
        bool,
        radix_program_cache::ir_cache::InvalidationPlan,
    ) {
        let mut outgoing = Vec::new();
        let mut skipped_uris = Vec::new();

        // Walk remaining open modules in provider-before-consumer topological order,
        // skipping only unaffected units whose `frontend_analysis` prediction is `Hit`
        // AND none of whose dependencies were transitively invalidated during this edit.
        // Transitive invalidation is required because a provider's own semantic digest
        // names imported nominal types without embedding their structural field layouts.
        loop {
            let next_module = live_plan.topological_order.iter().find_map(|module_id| {
                let (candidate_path, candidate_entry) = current
                    .iter()
                    .find(|(_, entry)| entry.logical_id == *module_id)?;
                if visited.contains(candidate_path) {
                    return None;
                }
                Some((
                    module_id.clone(),
                    candidate_path.clone(),
                    candidate_entry.uri.clone(),
                ))
            });
            let Some((module_id, other_path, other_uri)) = next_module else {
                break;
            };
            visited.insert(other_path.clone());

            let Some((other_version, other_generation, other_text)) = self
                .documents
                .get(&other_uri)
                .map(|doc| (doc.version, doc.generation, doc.text.clone()))
            else {
                continue;
            };

            let unit_plan = live_plan.units.get(&module_id);
            let transitive_dep_invalidated = current
                .get(&other_path)
                .is_some_and(|entry| entry_depends_on_any(entry, &invalidated_paths));
            let is_hit = !transitive_dep_invalidated
                && unit_plan.is_some_and(|plan| plan.frontend_analysis.is_hit());
            if is_hit {
                skipped_uris.push(other_uri);
                continue;
            }

            if unit_plan.is_some_and(|plan| plan.in_cycle || !plan.exported_facts_provable) {
                saw_fallback = true;
            }

            let (other_diags, other_index) =
                self.analyze_workspace_document(&other_uri, &other_path, &other_text);
            let updated_other = self.semantic_cache.extract_module_summary(
                &other_path,
                &other_uri,
                &other_text,
                &self.config.compiler_config,
                self.workspace.overlays(),
                &other_diags,
                Some(&other_index),
            );
            let previous_other = current.insert(other_path.clone(), updated_other.clone());
            let facts_shifted = previous_other
                .as_ref()
                .is_none_or(|prev| module_facts_shifted(prev, &updated_other));
            if transitive_dep_invalidated || facts_shifted {
                invalidated_paths.insert(other_path);
            }
            if !updated_other.is_provable() {
                saw_fallback = true;
            }
            if facts_shifted {
                live_plan = self.semantic_cache.plan(baseline, current);
            }

            reanalyzed_uris.push(other_uri.clone());
            let other_result = AnalysisResult {
                uri: other_uri,
                version: other_version,
                generation: other_generation,
                diagnostics: other_diags,
                index: Some(other_index),
            };
            if let Some(msg) = self.commit_analysis(other_result) {
                outgoing.push(msg);
            }
        }

        (
            outgoing,
            reanalyzed_uris,
            skipped_uris,
            saw_fallback,
            live_plan,
        )
    }
}

fn module_facts_shifted(prev: &CachedModuleSummary, next: &CachedModuleSummary) -> bool {
    !(prev.is_provable()
        && next.is_provable()
        && prev.semantic_digest() == next.semantic_digest()
        && prev.export_names == next.export_names
        && prev.import_contract_digest == next.import_contract_digest)
}

fn entry_depends_on_any(entry: &CachedModuleSummary, paths: &BTreeSet<PathBuf>) -> bool {
    entry
        .local_dep_paths
        .values()
        .any(|dep_path| paths.contains(dep_path))
}

fn parse_params<T: DeserializeOwned>(params: Option<Value>) -> Option<T> {
    let value = params?;
    serde_json::from_value(value).ok()
}

fn publish_diagnostics_notification(
    uri: String,
    version: Option<i32>,
    diagnostics: Vec<LspDiagnostic>,
) -> OutgoingMessage {
    let payload = PublishDiagnosticsParams {
        uri,
        version,
        diagnostics,
    };
    let params = serde_json::to_value(payload).unwrap_or_else(|_| json!({}));
    OutgoingMessage::Notification(OutgoingNotification::new(
        "textDocument/publishDiagnostics",
        params,
    ))
}
