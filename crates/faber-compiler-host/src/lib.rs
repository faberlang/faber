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

pub mod agent_address;
pub mod catalog;
mod cli_tool;
mod handles;

pub mod history;
pub mod history_lookup;

pub mod hosted;
pub mod hosted_mesh;
pub mod mesh_auth;

pub mod network;
pub mod owner_address;
pub mod owner_key;
pub mod owner_lazy;
pub mod owner_lifecycle;
pub mod owner_session_adapter;
mod run_tool;
pub mod subagent;
pub mod tasks;
pub mod test_tool;
pub mod workspace_tools;

pub use cli_tool::CliToolConfig;
pub use handles::{AgentHandle, HandleKind};
pub use network::{
    DEFAULT_HTTP_TIMEOUT_MS, DEFAULT_MAX_BODY_BYTES, DEFAULT_MESH_TIMEOUT_MS,
    DEFAULT_TCP_TIMEOUT_MS, NetworkConfig, NetworkHandle, register_network_tools,
};
pub use run_tool::register_run_tool;
pub use subagent::{AgentRunner, DEFAULT_MAX_DEPTH, SubagentConfig, register_subagent_tool};
pub use tasks::{
    InboxBatch, TaskControl, TaskNotification, TaskOutcome, TaskStatus, TaskSupervisor,
    register_task_tools,
};
pub use test_tool::{DEFAULT_TEST_TIMEOUT, TestToolConfig, register_test_tool};
pub use workspace_tools::{WorkspaceToolConfig, register_workspace_tools};

#[cfg(test)]
#[path = "lib_test.rs"]
mod lib_test;

#[cfg(test)]
#[path = "owner_two_sim_test.rs"]
mod owner_two_sim_test;

/// Route family answered by this host.
pub const ROUTE_PREFIX: &str = "faber:compiler/";

/// Meta-route returning the derived tool/route table as JSON.
pub const TOOLS_LIST_ROUTE: &str = "faber:compiler/tools_list";

/// Meta-route dispatching any registered tool by `{ "name", "arguments" }`.
pub const TOOLS_CALL_ROUTE: &str = "faber:compiler/tools_call";

/// Meta-route submitting a batch of tool calls as detached parallel tasks.
pub const TASKS_SUBMIT_ROUTE: &str = "faber:compiler/tasks_submit";

/// Meta-route draining pending inbox notifications and checking sub-agent pause/cancel.
pub const INBOX_DRAIN_ROUTE: &str = "faber:compiler/inbox_drain";

/// Meta-route parking until a `notify` task finishes (or reporting `done: true`).
pub const INBOX_WAIT_ROUTE: &str = "faber:compiler/inbox_wait";

/// Per-call context handed to plugin tools.
#[derive(Clone, Default)]
pub struct ToolCtx {
    /// Host-enforced read-only mode: tools whose definition does
    /// not declare `read_only_hint: true` are refused.
    pub read_only: bool,
    /// Detached task supervisor owned by the calling agent session
    /// (isolated per sub-agent on `fork_child`).
    pub tasks: TaskSupervisor,
}

impl std::fmt::Debug for ToolCtx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolCtx")
            .field("read_only", &self.read_only)
            .finish_non_exhaustive()
    }
}

/// Host-owned process control for an invocation. Existing tools can ignore it.
#[derive(Clone, Default)]
pub struct ToolInvocation {
    pub(crate) control: Option<TaskControl>,
    pub(crate) processes: cli_tool::ProcessTracking,
    pub(crate) provider_call_id: Option<String>,
}
impl ToolInvocation {
    /// Cooperative control for this invocation, when managed by a host.
    #[must_use]
    pub fn control(&self) -> Option<&TaskControl> {
        self.control.as_ref()
    }
    /// Provider tool-call ID for a hosted batch, distinct from transport IDs.
    #[must_use]
    pub fn provider_call_id(&self) -> Option<&str> {
        self.provider_call_id.as_deref()
    }
}

/// One agent tool plugin: a self-contained definition plus its
/// execution. Registering a tool makes it appear in `tools_list`,
/// gain the route `faber:compiler/<op>`, and dispatch through
/// [`CliDispatch::call_tool`] — the same registration shape as
/// in-process emitters (`faber-emitter-api`).
pub trait AgentTool: Send + Sync {
    /// Session-bound tools may refuse automatic inheritance by child dispatches.
    fn inherit_to_child(&self) -> bool {
        true
    }
    /// The tool's catalog definition (name, description, schema,
    /// annotations). The name determines the route via
    /// [`route_for_tool`]. The definition must remain stable after registration.
    fn definition(&self) -> ToolDefinition;

    /// Whether this tool spawns its own detached background task and consumes
    /// notification options directly (for example `spawn_agent` or inbound network
    /// listeners). When `true`, `tasks_submit` passes its arguments straight through
    /// instead of wrapping the call in an outer detached task.
    fn manages_own_task(&self) -> bool {
        false
    }

    /// Whether this plugin starts a nonblocking hosted operation.
    fn supports_hosted_async(&self) -> bool {
        false
    }

    /// Start a nonblocking operation. Invoke `complete` exactly once, including
    /// failures. Returning does not imply that the operation has stopped.
    fn start_hosted_async(
        &self,
        _ctx: ToolCtx,
        _arguments: Value,
        complete: Box<dyn FnOnce(Result<String, String>) + Send>,
    ) {
        complete(Err("hosted async operation is unavailable".to_owned()));
    }

    /// Start a hosted operation with its cooperative cancellation handle.
    fn start_hosted_async_controlled(
        &self,
        ctx: ToolCtx,
        arguments: Value,
        _invocation: ToolInvocation,
        complete: Box<dyn FnOnce(TaskOutcome) + Send>,
    ) {
        self.start_hosted_async(
            ctx,
            arguments,
            Box::new(move |result| complete(result.into())),
        );
    }

    /// Execute the tool with JSON arguments. `Ok` text is the
    /// reply payload; `Err` becomes `error: …` text for the model.
    /// Panics are caught by the dispatch and degrade to error
    /// text, never wedging the session.
    fn call(&self, ctx: &ToolCtx, arguments: &Value) -> Result<String, String>;
    /// Execute with host-managed process control when the tool supports it.
    fn call_controlled(
        &self,
        ctx: &ToolCtx,
        arguments: &Value,
        _invocation: &ToolInvocation,
    ) -> Result<String, String> {
        self.call(ctx, arguments)
    }
}

/// Registry of agent tools by name. Registration order is the
/// `tools_list` order (after the auto-registered compiler tools).
#[derive(Default)]
pub struct ToolRegistry {
    state: Mutex<RegistryState>,
}

#[derive(Default)]
struct RegistryState {
    tools: Vec<Arc<dyn AgentTool>>,
    generation: usize,
    catalogs: [Option<(usize, Arc<catalog::Catalog>)>; 2],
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
        let mut state = match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if state
            .tools
            .iter()
            .any(|existing| existing.definition().name == name)
        {
            return;
        }
        state.tools.push(tool);
        state.generation = state.tools.len();
        state.catalogs = [None, None];
    }

    /// Look up a tool by exact name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<Arc<dyn AgentTool>> {
        let state = match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        state
            .tools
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
        let state = match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        state.tools.iter().map(|tool| tool.definition()).collect()
    }

    /// Snapshot all registered tool plugins, in registration order.
    #[must_use]
    pub fn all(&self) -> Vec<Arc<dyn AgentTool>> {
        let state = match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        state.tools.clone()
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
/// plus the task/inbox meta-routes.
#[must_use]
pub fn routes() -> Vec<String> {
    let mut out: Vec<String> = Server::tool_definitions()
        .iter()
        .map(|def| route_for_tool(&def.name))
        .collect();
    out.push(TOOLS_LIST_ROUTE.to_owned());
    out.push(TOOLS_CALL_ROUTE.to_owned());
    out.push(TASKS_SUBMIT_ROUTE.to_owned());
    out.push(INBOX_DRAIN_ROUTE.to_owned());
    out.push(INBOX_WAIT_ROUTE.to_owned());
    out
}

/// Drive a generated-agent future to completion on the calling
/// thread. Re-exported so hosts entering the generated library do
/// not need a direct `faber-rt-rust` dependency.
pub fn block_on<F: std::future::Future>(future: F) -> F::Output {
    faber::r#gen::block_on(future)
}

/// Whether `route` is one of the static meta-routes answered by this host.
fn is_meta_route(route: &str) -> bool {
    matches!(
        route,
        TOOLS_LIST_ROUTE
            | TOOLS_CALL_ROUTE
            | TASKS_SUBMIT_ROUTE
            | INBOX_DRAIN_ROUTE
            | INBOX_WAIT_ROUTE
    )
}

/// Whether `route` is answered by this host.
#[must_use]
pub fn is_cli_route(route: &str) -> bool {
    is_meta_route(route)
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

#[derive(Clone)]
struct ConsoleCapture {
    stdout: Arc<Mutex<String>>,
    stderr: Arc<Mutex<String>>,
}

struct Inner {
    requests: Sender<Request>,
    registry: Arc<ToolRegistry>,
    tasks: TaskSupervisor,
    read_only: bool,
    parent_control: Option<TaskControl>,
    console_capture: Option<ConsoleCapture>,
    hosted_inbox: bool,
}

enum Request {
    Call {
        tool: String,
        arguments: Value,
        reply: Sender<Result<String, String>>,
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
                if result.is_error { Err(text) } else { Ok(text) }
            }
            Err(_) => Err("compiler tool panicked".to_owned()),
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
                tasks: TaskSupervisor::new(),
                read_only,
                parent_control: None,
                console_capture: None,
                hosted_inbox: false,
            }),
        }
    }

    /// Return a dispatch sharing this session's resources, with event-driven
    /// inbox replies suitable for a hosted agent future.
    #[must_use]
    pub fn with_hosted_inbox(&self) -> Self {
        Self {
            inner: Arc::new(Inner {
                requests: self.inner.requests.clone(),
                registry: Arc::clone(&self.inner.registry),
                tasks: self.inner.tasks.clone(),
                read_only: self.inner.read_only,
                parent_control: self.inner.parent_control.clone(),
                console_capture: self.inner.console_capture.clone(),
                hosted_inbox: true,
            }),
        }
    }

    /// Create a partitioned child dispatch for an in-process sub-agent sharing
    /// the parent's resident compiler worker, with its own filtered tool
    /// registry, isolated task supervisor/inbox, cooperative control handle,
    /// and captured console output.
    #[must_use]
    pub fn fork_child(
        &self,
        child_read_only: bool,
        allowed_tools: Option<&[String]>,
        parent_control: TaskControl,
        stdout: Arc<Mutex<String>>,
        stderr: Arc<Mutex<String>>,
    ) -> Self {
        self.fork_with_tasks(
            child_read_only,
            allowed_tools,
            parent_control,
            stdout,
            stderr,
            TaskSupervisor::new(),
        )
    }

    fn fork_with_tasks(
        &self,
        child_read_only: bool,
        allowed_tools: Option<&[String]>,
        parent_control: TaskControl,
        stdout: Arc<Mutex<String>>,
        stderr: Arc<Mutex<String>>,
        tasks: TaskSupervisor,
    ) -> Self {
        let effective_read_only = self.inner.read_only || child_read_only;
        let child_registry = Arc::new(ToolRegistry::new());
        for tool in self.inner.registry.all() {
            if !tool.inherit_to_child() {
                continue;
            }
            let def = tool.definition();
            if matches!(
                def.name.as_str(),
                "task_status" | "task_pause" | "task_resume" | "task_cancel" | "spawn_agent"
            ) {
                continue;
            }
            if effective_read_only && def.annotations.read_only_hint != Some(true) {
                continue;
            }
            if let Some(allow) = allowed_tools
                && !allow.iter().any(|name| name == &def.name)
            {
                continue;
            }
            child_registry.register(tool);
        }
        Self {
            inner: Arc::new(Inner {
                requests: self.inner.requests.clone(),
                registry: child_registry,
                tasks,
                read_only: effective_read_only,
                parent_control: Some(parent_control),
                console_capture: Some(ConsoleCapture { stdout, stderr }),
                hosted_inbox: self.inner.hosted_inbox,
            }),
        }
    }

    /// The detached task supervisor owned by this dispatch.
    #[must_use]
    pub fn tasks(&self) -> &TaskSupervisor {
        &self.inner.tasks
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
    /// routes plus the task/inbox meta-routes.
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
        out.push(TASKS_SUBMIT_ROUTE.to_owned());
        out.push(INBOX_DRAIN_ROUTE.to_owned());
        out.push(INBOX_WAIT_ROUTE.to_owned());
        out
    }

    /// Install this dispatch as the process-global sermo host.
    /// Fails if handles are exhausted or a host dispatch is already installed.
    pub fn install(self) -> Result<(), DispatchError> {
        self.tasks()
            .agent_id()
            .map_err(|error| DispatchError::new("ResourceExhausted", error))?;
        faber::frame::install_host_dispatch(Arc::new(self))
    }

    /// The derived route/tool table as JSON, for `tools_list`.
    /// Enumerated from the registry, so compiler tools and
    /// registered plugins appear through one path. In read-only
    /// mode, tools without `read_only_hint: true` are omitted.
    #[must_use]
    pub fn tools_list(&self) -> Value {
        self.catalog().value.clone()
    }

    fn catalog(&self) -> Arc<catalog::Catalog> {
        self.tool_catalog(false)
    }

    /// Snapshot the registered tools for model use. `read_only` applies an
    /// additional restriction; it cannot widen this dispatch's permissions.
    /// A snapshot remains unchanged after later registrations.
    #[must_use]
    pub fn tool_catalog(&self, read_only: bool) -> Arc<catalog::Catalog> {
        let read_only = self.inner.read_only || read_only;
        let mut state = self
            .inner
            .registry
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let index = usize::from(read_only);
        if let Some((generation, catalog)) = &state.catalogs[index]
            && *generation == state.generation
        {
            return Arc::clone(catalog);
        }
        let tools: Vec<Value> = state
            .tools
            .iter()
            .map(|tool| tool.definition())
            .filter(|def| !read_only || def.annotations.read_only_hint == Some(true))
            .filter_map(|def| {
                let route = route_for_tool(&def.name);
                let mut value = serde_json::to_value(def).ok()?;
                if let Value::Object(fields) = &mut value {
                    fields.insert("route".to_owned(), Value::String(route));
                }
                Some(value)
            })
            .collect();
        let catalog = catalog::intern(json!({ "tools": tools }));
        state.catalogs[index] = Some((state.generation, Arc::clone(&catalog)));
        catalog
    }

    /// Dispatch one tool by name and unwrap its result to the
    /// reply text: structured payloads pass through as JSON text,
    /// tool errors become `error: …` text. Compiler tools block
    /// until the server thread answers; registered plugins run
    /// on the calling thread under host read-only enforcement
    /// (a tool whose definition does not declare
    /// `read_only_hint: true` is refused in read-only mode).
    pub fn call_tool(&self, tool: &str, arguments: &Value) -> String {
        self.call_tool_controlled(
            tool,
            arguments,
            self.inner.parent_control.clone(),
            cli_tool::ProcessTracking::default(),
        )
        .unwrap_or_else(|error| format!("error: {error}"))
    }

    fn call_tool_controlled(
        &self,
        tool: &str,
        arguments: &Value,
        control: Option<TaskControl>,
        processes: cli_tool::ProcessTracking,
    ) -> Result<String, String> {
        let Some(entry) = self.inner.registry.get(tool) else {
            if is_compiler_tool(tool) {
                return Err(format!("tool '{tool}' is not available in this session"));
            }
            return Err(format!("unknown MCP tool '{tool}'"));
        };
        if self.inner.read_only && entry.definition().annotations.read_only_hint != Some(true) {
            return Err(format!("tool '{tool}' is not available in read-only mode"));
        }
        if !is_compiler_tool(tool) {
            return self.call_plugin(entry, arguments, control, processes);
        }
        let (reply, receiver) = channel();
        let sent = self.inner.requests.send(Request::Call {
            tool: tool.to_owned(),
            arguments: arguments.clone(),
            reply,
        });
        if sent.is_err() {
            return Err("compiler dispatch worker unavailable".to_owned());
        }
        match receiver.recv() {
            Ok(text) => text,
            Err(_) => Err("compiler dispatch worker unavailable".to_owned()),
        }
    }

    fn call_plugin(
        &self,
        plugin: Arc<dyn AgentTool>,
        arguments: &Value,
        control: Option<TaskControl>,
        processes: cli_tool::ProcessTracking,
    ) -> Result<String, String> {
        let definition = plugin.definition();
        if self.inner.read_only && definition.annotations.read_only_hint != Some(true) {
            return Err(format!(
                "tool '{}' is not available in read-only mode",
                definition.name
            ));
        }
        let ctx = ToolCtx {
            read_only: self.inner.read_only,
            tasks: self.inner.tasks.clone(),
        };
        let invocation = ToolInvocation {
            control,
            processes,
            provider_call_id: None,
        };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            plugin.call_controlled(&ctx, arguments, &invocation)
        }));
        if matches!(
            invocation.processes.summary(),
            cli_tool::ProcessSummary::ConfirmedCancel
        ) && let Some(control) = &invocation.control
        {
            control.observe_cancellation();
        }
        match outcome {
            Ok(result) => result,
            Err(_) => Err("tool panicked".to_owned()),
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

    pub(crate) fn answer_tasks_submit(&self, wire: &str) -> Result<String, (&'static str, String)> {
        let payload: Value = serde_json::from_str(wire)
            .map_err(|_| ("InvalidArgument", TASKS_SUBMIT_ROUTE.to_owned()))?;
        let Some(calls) = payload.get("calls").and_then(Value::as_array) else {
            return Err(("InvalidArgument", TASKS_SUBMIT_ROUTE.to_owned()));
        };

        enum PendingEntry {
            Immediate {
                call_id: String,
                output: String,
            },
            Wait {
                call_id: String,
                task_id: AgentHandle,
                done: tasks::DoneSignal,
            },
        }

        let owner = self
            .tasks()
            .agent_id()
            .map_err(|error| ("ResourceExhausted", error))?;
        let mut pending = Vec::with_capacity(calls.len());
        for entry in calls {
            let call_id = entry
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let Some(name) = entry
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(ToOwned::to_owned)
            else {
                pending.push(PendingEntry::Immediate {
                    call_id,
                    output: "error: tool name must not be empty".to_owned(),
                });
                continue;
            };
            let raw_args = match entry.get("arguments") {
                None | Some(Value::Null) => Value::Object(serde_json::Map::new()),
                Some(Value::String(text)) => {
                    if text.trim().is_empty() {
                        Value::Object(serde_json::Map::new())
                    } else {
                        match serde_json::from_str::<Value>(text) {
                            Ok(value @ Value::Object(_)) => value,
                            Ok(_) => {
                                pending.push(PendingEntry::Immediate {
                                    call_id,
                                    output: "error: tool arguments must be a JSON object"
                                        .to_owned(),
                                });
                                continue;
                            }
                            Err(err) => {
                                pending.push(PendingEntry::Immediate {
                                    call_id,
                                    output: format!("error: invalid tool arguments JSON: {err}"),
                                });
                                continue;
                            }
                        }
                    }
                }
                Some(value @ Value::Object(_)) => value.clone(),
                Some(_) => {
                    pending.push(PendingEntry::Immediate {
                        call_id,
                        output: "error: tool arguments must be a JSON object".to_owned(),
                    });
                    continue;
                }
            };

            let mut args = raw_args;
            let mut detach_now = false;
            let mut notify = true;
            let manages_own = self
                .inner
                .registry
                .get(&name)
                .is_some_and(|tool| tool.manages_own_task());
            if !manages_own && let Value::Object(fields) = &mut args {
                if let Some(flag) = fields.remove("detached").and_then(|v| v.as_bool()) {
                    detach_now = flag;
                }
                if let Some(flag) = fields.remove("notify").and_then(|v| v.as_bool()) {
                    notify = flag;
                    if !notify {
                        detach_now = true;
                    }
                }
            }

            let dispatch = self.clone();
            let tool_name = name.clone();
            let task = self.tasks().spawn_tracked(
                name,
                detach_now && notify,
                !detach_now,
                move |control| {
                    if control.is_cancelled() {
                        return TaskOutcome::Cancelled;
                    }
                    // Once a synchronous tool starts, its actual result wins a race
                    // with a cancellation request. Only its backend can confirm a stop.
                    let processes = cli_tool::ProcessTracking::default();
                    let result = dispatch.call_tool_controlled(
                        &tool_name,
                        &args,
                        Some(control.clone()),
                        processes.clone(),
                    );
                    match processes.summary() {
                        cli_tool::ProcessSummary::UnconfirmedCleanup(reason) => {
                            TaskOutcome::ShutdownUnconfirmed(reason)
                        }
                        cli_tool::ProcessSummary::ConfirmedCancel if control.is_cancelled() => {
                            TaskOutcome::Cancelled
                        }
                        _ if control.cancellation_observed() => TaskOutcome::Cancelled,
                        _ => TaskOutcome::from(result),
                    }
                },
            );
            pending.push(match task {
                Ok((task_id, _)) if detach_now => PendingEntry::Immediate {
                    call_id,
                    output: json!({
                        "task_id": task_id.to_string(),
                        "owner_id": owner.to_string(),
                        "status": "running",
                        "notify": notify,
                    })
                    .to_string(),
                },
                Ok((task_id, done)) => PendingEntry::Wait {
                    call_id,
                    task_id,
                    done,
                },
                Err(err) => PendingEntry::Immediate {
                    call_id,
                    output: format!("error: {err}"),
                },
            });
        }
        let mut results = Vec::with_capacity(pending.len());
        for entry in pending {
            let (call_id, output) = match entry {
                PendingEntry::Immediate { call_id, output } => (call_id, output),
                PendingEntry::Wait {
                    call_id,
                    task_id,
                    done,
                } => (call_id, self.inner.tasks.wait_task(task_id, &done)),
            };
            results.push(json!({ "id": call_id, "output": output }));
        }
        Ok(json!({ "results": results }).to_string())
    }

    fn answer_inbox_drain(&self) -> String {
        let mut messages = Vec::new();
        let mut cancelled = false;
        if let Some(control) = &self.inner.parent_control {
            let poll = control.checkpoint();
            cancelled = poll.cancelled;
            messages.extend(poll.messages);
        }
        let batch = if self.inner.hosted_inbox {
            self.inner.tasks.drain_hosted_inbox()
        } else {
            self.inner.tasks.drain_inbox()
        };
        messages.extend(batch.messages);
        json!({
            "cancelled": cancelled,
            "pending_notify": batch.pending_notify,
            "messages": messages,
        })
        .to_string()
    }

    fn answer_inbox_wait(&self) -> String {
        if let Some(control) = &self.inner.parent_control {
            let poll = control.checkpoint();
            if poll.cancelled {
                return json!({
                    "done": true,
                    "cancelled": true,
                    "pending_notify": 0,
                    "messages": [],
                })
                .to_string();
            }
            if !poll.messages.is_empty() {
                return json!({
                    "done": false,
                    "cancelled": false,
                    "pending_notify": 0,
                    "messages": poll.messages,
                })
                .to_string();
            }
        }
        let batch = self
            .inner
            .tasks
            .wait_inbox(self.inner.parent_control.as_ref());
        let cancelled = self
            .inner
            .parent_control
            .as_ref()
            .is_some_and(TaskControl::observe_cancellation);
        json!({
            "done": batch.done || cancelled,
            "cancelled": cancelled,
            "pending_notify": batch.pending_notify,
            "messages": batch.messages,
        })
        .to_string()
    }

    fn answer(
        &self,
        route: &str,
        request: &SermoRequest,
    ) -> Result<String, (&'static str, String)> {
        if route == TOOLS_LIST_ROUTE {
            return Ok(self.catalog().wire.to_string());
        }
        if route == TOOLS_CALL_ROUTE {
            let Valor::Textus(wire) = &request.opener else {
                return Err(("InvalidArgument", route.to_owned()));
            };
            return self.answer_tools_call(wire);
        }
        if route == TASKS_SUBMIT_ROUTE {
            let Valor::Textus(wire) = &request.opener else {
                return Err(("InvalidArgument", route.to_owned()));
            };
            return self.answer_tasks_submit(wire);
        }
        if route == INBOX_DRAIN_ROUTE {
            return Ok(self.answer_inbox_drain());
        }
        if route == INBOX_WAIT_ROUTE {
            return Ok(self.answer_inbox_wait());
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

    fn try_capture_console(&self, request: &SermoRequest, responses: &ResponseSender) -> bool {
        let Some(capture) = &self.inner.console_capture else {
            return false;
        };
        let target = match request.route.as_str() {
            "faber:console/dic" | "faber:console/dicet" | "consolum:dic" | "consolum:dicet" => {
                &capture.stdout
            }
            "faber:console/mone" | "faber:console/monet" | "consolum:mone" | "consolum:monet" => {
                &capture.stderr
            }
            _ => return false,
        };
        if let Valor::Textus(text) = &request.opener {
            let mut guard = match target.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.push_str(text);
        }
        drop(responses.send(FrameStatus::Done, Valor::Nihil));
        true
    }
}

impl HostDispatch for CliDispatch {
    fn start(
        &self,
        request: SermoRequest,
        responses: ResponseSender,
        cancellation: Cancellation,
    ) -> Result<(), DispatchError> {
        if self.try_capture_console(&request, &responses) {
            return Ok(());
        }
        let route = request.route.clone();
        if self.inner.hosted_inbox && (route == INBOX_WAIT_ROUTE || route == INBOX_DRAIN_ROUTE) {
            return self
                .inner
                .tasks
                .register_hosted_inbox(
                    responses,
                    cancellation,
                    self.inner.parent_control.clone(),
                    route == INBOX_DRAIN_ROUTE,
                )
                .map_err(|error| DispatchError::new("host_inbox_wait", error));
        }
        if !is_meta_route(&route) && self.tool_for_route(&route).is_none() {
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
