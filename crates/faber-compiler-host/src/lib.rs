//! In-process sermo host answering `faber:compiler/*` routes.
//!
//! Generated Faber programs call compiler services with
//! `call 'faber:compiler/<op>' (args-json)`. This crate installs a
//! [`HostDispatch`] that maps each route to the same-id `radix_mcp`
//! tool (`faber_<op>`), runs it against a [`Server`] on a worker
//! thread, and replies with the tool's text payload as one frame
//! item followed by the done terminal — the encoding
//! `try_sermo_materialize_textus` expects. Tool-level errors reply
//! as `error: …` text (data for the model); only bridge failures
//! (bad opener, unknown route, panic) become fault terminals.
//! Non-compiler routes delegate to `faber::leaf::LeafDispatch`, so
//! installing this host does not shadow the Norma leaves.
//!
//! The route table is derived from `Server::tool_definitions()` —
//! never hand-listed — so routes and MCP tools cannot drift. The
//! host that constructs the [`Server`] (today `crates/faber` via
//! `build_server_config`) injects product services; this crate
//! stays free of CLI-package dependencies.

use faber::Valor;
use faber::frame::{
    Cancellation, DispatchError, FrameStatus, HostDispatch, ResponseSender, SermoRequest,
};
use radix_mcp::Server;
use radix_mcp::protocol::ToolDefinition;
use serde_json::{Value, json};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};

pub mod workspace_tools;

pub use workspace_tools::{WorkspaceToolConfig, register_workspace_tools};

#[cfg(test)]
#[path = "lib_test.rs"]
mod lib_test;

/// Route family answered by this host.
pub const ROUTE_PREFIX: &str = "faber:compiler/";

/// Meta-route returning the derived tool/route table as JSON.
pub const TOOLS_LIST_ROUTE: &str = "faber:compiler/tools_list";

/// Meta-route dispatching any registered tool by `{ "name", "arguments" }`.
pub const TOOLS_CALL_ROUTE: &str = "faber:compiler/tools_call";

/// Per-call context handed to plugin tools.
#[derive(Clone, Copy, Debug, Default)]
pub struct ToolCtx {
    /// Host-enforced read-only mode: tools whose definition does
    /// not declare `read_only_hint: true` are refused.
    pub read_only: bool,
}

/// One agent tool plugin: a self-contained definition plus its
/// execution. Registering a tool makes it appear in `tools_list`,
/// gain the route `faber:compiler/<op>`, and dispatch through
/// [`CliDispatch::call_tool`] — the same registration shape as
/// in-process emitters (`faber-emitter-api`).
pub trait AgentTool: Send + Sync {
    /// The tool's catalog definition (name, description, schema,
    /// annotations). The name determines the route via
    /// [`route_for_tool`].
    fn definition(&self) -> ToolDefinition;

    /// Execute the tool with JSON arguments. `Ok` text is the
    /// reply payload; `Err` becomes `error: …` text for the model.
    /// Panics are caught by the dispatch and degrade to error
    /// text, never wedging the session.
    fn call(&self, ctx: &ToolCtx, arguments: &Value) -> Result<String, String>;
}

/// Registry of agent tools by name. Registration order is the
/// `tools_list` order (after the auto-registered compiler tools).
#[derive(Default)]
pub struct ToolRegistry {
    tools: Mutex<Vec<Arc<dyn AgentTool>>>,
}

impl ToolRegistry {
    /// An empty registry (no compiler tools pre-registered).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a tool plugin. First registration wins: registering
    /// another tool with an existing name is ignored so `definitions()`
    /// and `get()` never diverge.
    pub fn register(&self, tool: Arc<dyn AgentTool>) {
        let name = tool.definition().name;
        let mut tools = match self.tools.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if tools
            .iter()
            .any(|existing| existing.definition().name == name)
        {
            return;
        }
        tools.push(tool);
    }

    /// Look up a tool by exact name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<Arc<dyn AgentTool>> {
        let tools = match self.tools.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        tools
            .iter()
            .find(|tool| tool.definition().name == name)
            .cloned()
    }

    /// Whether a tool with this exact name is registered.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// All registered definitions, in registration order.
    #[must_use]
    pub fn definitions(&self) -> Vec<ToolDefinition> {
        let tools = match self.tools.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        tools.iter().map(|tool| tool.definition()).collect()
    }
}

/// Definition-only adapter for a compiler (MCP) tool. Dispatch
/// for these names goes through the worker-thread MCP server
/// (see [`CliDispatch::call_tool`]); the adapter exists so the
/// registry enumerates compiler tools and plugins uniformly.
struct CompilerTool {
    definition: ToolDefinition,
}

impl AgentTool for CompilerTool {
    fn definition(&self) -> ToolDefinition {
        self.definition.clone()
    }

    fn call(&self, _ctx: &ToolCtx, _arguments: &Value) -> Result<String, String> {
        Err("compiler tools dispatch through the MCP server".to_owned())
    }
}

/// A registry pre-populated with one adapter per MCP compiler tool.
fn compiler_registry() -> Arc<ToolRegistry> {
    let registry = Arc::new(ToolRegistry::new());
    for definition in Server::tool_definitions() {
        registry.register(Arc::new(CompilerTool { definition }));
    }
    registry
}

/// Whether `name` is a compiler (MCP) tool.
fn is_compiler_tool(name: &str) -> bool {
    Server::tool_definitions()
        .iter()
        .any(|def| def.name == name)
}

/// Map an MCP tool name (`faber_<op>`) to its compiler route.
#[must_use]
pub fn route_for_tool(tool: &str) -> String {
    let op = tool.strip_prefix("faber_").unwrap_or(tool);
    format!("{ROUTE_PREFIX}{op}")
}

/// Every route this host answers, derived from the MCP tool catalog
/// plus the `tools_list` and `tools_call` meta-routes.
#[must_use]
pub fn routes() -> Vec<String> {
    let mut out: Vec<String> = Server::tool_definitions()
        .iter()
        .map(|def| route_for_tool(&def.name))
        .collect();
    out.push(TOOLS_LIST_ROUTE.to_owned());
    out.push(TOOLS_CALL_ROUTE.to_owned());
    out
}

/// Drive a generated-agent future to completion on the calling
/// thread. Re-exported so hosts entering the generated library do
/// not need a direct `faber-rt-rust` dependency.
pub fn block_on<F: std::future::Future>(future: F) -> F::Output {
    faber::r#gen::block_on(future)
}

/// Whether `route` is answered by this host.
#[must_use]
pub fn is_cli_route(route: &str) -> bool {
    route == TOOLS_LIST_ROUTE
        || route == TOOLS_CALL_ROUTE
        || Server::tool_definitions()
            .iter()
            .any(|def| route_for_tool(&def.name) == route)
}

/// Sermo host dispatch backed by one `radix_mcp::Server`.
///
/// The server lives on a dedicated worker thread (constructed
/// there from the moved-in value) and tool calls reach it over a
/// channel; calls serialize naturally on that thread, and a
/// panicking tool degrades to error text instead of killing the
/// worker. Cancellation is
/// honored before work starts and between the call and the reply,
/// but a running check cannot be interrupted — its reply is
/// abandoned on cancel.
#[derive(Clone)]
pub struct CliDispatch {
    inner: Arc<Inner>,
}

struct Inner {
    requests: Sender<Request>,
    registry: Arc<ToolRegistry>,
    read_only: bool,
}

enum Request {
    Call {
        tool: String,
        arguments: Value,
        reply: Sender<String>,
    },
}

fn run_server_loop(mut server: Server, requests: std::sync::mpsc::Receiver<Request>) {
    while let Ok(request) = requests.recv() {
        let Request::Call {
            tool,
            arguments,
            reply,
        } = request;
        // A panicking tool must not kill the worker: the session
        // would silently wedge behind "worker unavailable" for
        // every later call. Degrade this one call to error text
        // and keep serving.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            server.call_tool(&tool, &arguments)
        }));
        let text = match outcome {
            Ok(result) => {
                let text = result
                    .content
                    .first()
                    .map(|content| content.text.clone())
                    .unwrap_or_default();
                if result.is_error {
                    format!("error: {text}")
                } else {
                    text
                }
            }
            Err(_) => "error: compiler tool panicked".to_owned(),
        };
        drop(reply.send(text));
    }
}

impl CliDispatch {
    /// Build a dispatch owning `server` on its worker thread. The
    /// thread exits when the last dispatch clone is dropped.
    /// The registry starts with the auto-registered compiler tools.
    #[must_use]
    pub fn new(server: Server) -> Self {
        Self::with_options(server, false)
    }

    /// Build a dispatch with host-enforced read-only mode.
    #[must_use]
    pub fn with_options(server: Server, read_only: bool) -> Self {
        let (requests, receiver) = channel();
        drop(std::thread::spawn(move || {
            run_server_loop(server, receiver);
        }));
        Self {
            inner: Arc::new(Inner {
                requests,
                registry: compiler_registry(),
                read_only,
            }),
        }
    }

    /// Register a tool plugin. It immediately appears in
    /// `tools_list`/`routes()` and dispatches via its route.
    pub fn register_tool(&self, tool: Arc<dyn AgentTool>) {
        self.inner.registry.register(tool);
    }

    /// The tool registry backing this dispatch.
    #[must_use]
    pub fn registry(&self) -> &Arc<ToolRegistry> {
        &self.inner.registry
    }

    /// Every route this dispatch answers: registered tools'
    /// routes plus the `tools_list` and `tools_call` meta-routes.
    #[must_use]
    pub fn routes(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .inner
            .registry
            .definitions()
            .iter()
            .map(|def| route_for_tool(&def.name))
            .collect();
        out.push(TOOLS_LIST_ROUTE.to_owned());
        out.push(TOOLS_CALL_ROUTE.to_owned());
        out
    }

    /// Install this dispatch as the process-global sermo host.
    /// Fails if a host dispatch is already installed.
    pub fn install(self) -> Result<(), DispatchError> {
        faber::frame::install_host_dispatch(Arc::new(self))
    }

    /// The derived route/tool table as JSON, for `tools_list`.
    /// Enumerated from the registry, so compiler tools and
    /// registered plugins appear through one path. In read-only
    /// mode, tools without `read_only_hint: true` are omitted.
    #[must_use]
    pub fn tools_list(&self) -> Value {
        let tools: Vec<Value> = self
            .inner
            .registry
            .definitions()
            .into_iter()
            .filter(|def| !self.inner.read_only || def.annotations.read_only_hint == Some(true))
            .filter_map(|def| {
                let route = route_for_tool(&def.name);
                let mut value = serde_json::to_value(def).ok()?;
                if let Value::Object(fields) = &mut value {
                    fields.insert("route".to_owned(), Value::String(route));
                }
                Some(value)
            })
            .collect();
        json!({ "tools": tools })
    }

    /// Dispatch one tool by name and unwrap its result to the
    /// reply text: structured payloads pass through as JSON text,
    /// tool errors become `error: …` text. Compiler tools block
    /// until the server thread answers; registered plugins run
    /// on the calling thread under host read-only enforcement
    /// (a tool whose definition does not declare
    /// `read_only_hint: true` is refused in read-only mode).
    pub fn call_tool(&self, tool: &str, arguments: &Value) -> String {
        if let Some(entry) = self.inner.registry.get(tool) {
            if self.inner.read_only && entry.definition().annotations.read_only_hint != Some(true) {
                return format!("error: tool '{tool}' is not available in read-only mode");
            }
            if !is_compiler_tool(tool) {
                return self.call_plugin(entry, arguments);
            }
        }
        let (reply, receiver) = channel();
        let sent = self.inner.requests.send(Request::Call {
            tool: tool.to_owned(),
            arguments: arguments.clone(),
            reply,
        });
        if sent.is_err() {
            return "error: compiler dispatch worker unavailable".to_owned();
        }
        match receiver.recv() {
            Ok(text) => text,
            Err(_) => "error: compiler dispatch worker unavailable".to_owned(),
        }
    }

    fn call_plugin(&self, plugin: Arc<dyn AgentTool>, arguments: &Value) -> String {
        let definition = plugin.definition();
        if self.inner.read_only && definition.annotations.read_only_hint != Some(true) {
            return format!(
                "error: tool '{}' is not available in read-only mode",
                definition.name
            );
        }
        let ctx = ToolCtx {
            read_only: self.inner.read_only,
        };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            plugin.call(&ctx, arguments)
        }));
        match outcome {
            Ok(Ok(text)) => text,
            Ok(Err(err)) => format!("error: {err}"),
            Err(_) => "error: tool panicked".to_owned(),
        }
    }

    /// Resolve a route to a registered tool name: the op as-is
    /// (plugin tools), else the compiler spelling (`faber_<op>`).
    fn tool_for_route(&self, route: &str) -> Option<String> {
        let op = route.strip_prefix(ROUTE_PREFIX)?;
        if op.is_empty() || op.contains('/') {
            return None;
        }
        if self.inner.registry.contains(op) {
            return Some(op.to_owned());
        }
        let compiler_name = format!("faber_{op}");
        if self.inner.registry.contains(&compiler_name) {
            return Some(compiler_name);
        }
        None
    }

    fn answer_tools_call(&self, wire: &str) -> Result<String, (&'static str, String)> {
        let payload: Value = serde_json::from_str(wire)
            .map_err(|_| ("InvalidArgument", TOOLS_CALL_ROUTE.to_owned()))?;
        let Some(fields) = payload.as_object() else {
            return Err(("InvalidArgument", TOOLS_CALL_ROUTE.to_owned()));
        };
        let Some(name) = fields
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
        else {
            return Err(("InvalidArgument", TOOLS_CALL_ROUTE.to_owned()));
        };
        let arguments = match fields.get("arguments") {
            None | Some(Value::Null) => Value::Object(serde_json::Map::new()),
            Some(value @ Value::Object(_)) => value.clone(),
            Some(_) => return Ok("error: tool arguments must be a JSON object".to_owned()),
        };
        Ok(self.call_tool(name, &arguments))
    }

    fn answer(
        &self,
        route: &str,
        request: &SermoRequest,
    ) -> Result<String, (&'static str, String)> {
        if route == TOOLS_LIST_ROUTE {
            return Ok(self.tools_list().to_string());
        }
        if route == TOOLS_CALL_ROUTE {
            let Valor::Textus(wire) = &request.opener else {
                return Err(("InvalidArgument", route.to_owned()));
            };
            return self.answer_tools_call(wire);
        }
        let Some(tool) = self.tool_for_route(route) else {
            return Err(("Unavailable", route.to_owned()));
        };
        let Valor::Textus(wire) = &request.opener else {
            return Err(("InvalidArgument", route.to_owned()));
        };
        let arguments: Value = match serde_json::from_str(wire) {
            Ok(value) => value,
            Err(_) => return Err(("InvalidArgument", route.to_owned())),
        };
        Ok(self.call_tool(&tool, &arguments))
    }
}

impl HostDispatch for CliDispatch {
    fn start(
        &self,
        request: SermoRequest,
        responses: ResponseSender,
        cancellation: Cancellation,
    ) -> Result<(), DispatchError> {
        let route = request.route.clone();
        if route != TOOLS_LIST_ROUTE
            && route != TOOLS_CALL_ROUTE
            && self.tool_for_route(&route).is_none()
        {
            // Not a compiler route (or an unknown op under the
            // prefix): delegate non-compiler routes so Norma leaves
            // keep working when this host is installed process-wide,
            // and fail closed on unknown compiler ops.
            if route.starts_with(ROUTE_PREFIX) {
                return Err(DispatchError::new(
                    "host_unsupported_route",
                    format!("unsupported compiler route `{route}`"),
                ));
            }
            return faber::leaf::LeafDispatch.start(request, responses, cancellation);
        }
        let dispatch = self.clone();
        std::thread::spawn(move || {
            if cancellation.is_cancelled() {
                drop(responses.cancel());
                return;
            }
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                dispatch.answer(&route, &request)
            }));
            if cancellation.is_cancelled() {
                drop(responses.cancel());
                return;
            }
            match outcome {
                Ok(Ok(text)) => {
                    drop(responses.send(FrameStatus::Item, Valor::Textus(text)));
                    drop(responses.send(FrameStatus::Done, Valor::Nihil));
                }
                Ok(Err((kind, path))) => {
                    drop(responses.error_with_facts(kind, &path));
                }
                Err(_) => {
                    drop(responses.error_with_facts("Internal", &route));
                }
            }
        });
        Ok(())
    }
}
