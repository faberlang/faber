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
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::mpsc::{Sender, channel};

#[cfg(test)]
#[path = "lib_test.rs"]
mod lib_test;

/// Route family answered by this host.
pub const ROUTE_PREFIX: &str = "faber:compiler/";

/// Meta-route returning the derived tool/route table as JSON.
pub const TOOLS_LIST_ROUTE: &str = "faber:compiler/tools_list";

/// Map an MCP tool name (`faber_<op>`) to its compiler route.
#[must_use]
pub fn route_for_tool(tool: &str) -> String {
    let op = tool.strip_prefix("faber_").unwrap_or(tool);
    format!("{ROUTE_PREFIX}{op}")
}

/// Every route this host answers, derived from the MCP tool catalog
/// plus the `tools_list` meta-route.
#[must_use]
pub fn routes() -> Vec<String> {
    let mut out: Vec<String> = Server::tool_definitions()
        .iter()
        .map(|def| route_for_tool(&def.name))
        .collect();
    out.push(TOOLS_LIST_ROUTE.to_owned());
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
        let _ = reply.send(text);
    }
}

impl CliDispatch {
    /// Build a dispatch owning `server` on its worker thread. The
    /// thread exits when the last dispatch clone is dropped.
    #[must_use]
    pub fn new(server: Server) -> Self {
        let (requests, receiver) = channel();
        let _ = std::thread::spawn(move || run_server_loop(server, receiver));
        Self {
            inner: Arc::new(Inner { requests }),
        }
    }

    /// Install this dispatch as the process-global sermo host.
    /// Fails if a host dispatch is already installed.
    pub fn install(self) -> Result<(), DispatchError> {
        faber::frame::install_host_dispatch(Arc::new(self))
    }

    /// The derived route/tool table as JSON, for `tools_list`.
    #[must_use]
    pub fn tools_list(&self) -> Value {
        let tools: Vec<Value> = Server::tool_definitions()
            .iter()
            .filter_map(|def| {
                let mut value = serde_json::to_value(def).ok()?;
                if let Value::Object(fields) = &mut value {
                    fields.insert("route".to_owned(), Value::String(route_for_tool(&def.name)));
                }
                Some(value)
            })
            .collect();
        json!({ "tools": tools })
    }

    /// Dispatch one tool by MCP name and unwrap its result to the
    /// reply text: structured payloads pass through as JSON text,
    /// tool errors become `error: …` text. Blocks until the server
    /// thread answers; a dead worker yields an error string.
    pub fn call_tool(&self, tool: &str, arguments: &Value) -> String {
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

    fn op_and_tool(route: &str) -> Option<String> {
        let op = route.strip_prefix(ROUTE_PREFIX)?;
        if op.is_empty() || op.contains('/') {
            return None;
        }
        Some(format!("faber_{op}"))
    }

    fn answer(
        &self,
        route: &str,
        request: &SermoRequest,
    ) -> Result<String, (&'static str, String)> {
        if route == TOOLS_LIST_ROUTE {
            return Ok(self.tools_list().to_string());
        }
        let Some(tool) = Self::op_and_tool(route) else {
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
        if !is_cli_route(&route) {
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
                let _ = responses.cancel();
                return;
            }
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                dispatch.answer(&route, &request)
            }));
            if cancellation.is_cancelled() {
                let _ = responses.cancel();
                return;
            }
            match outcome {
                Ok(Ok(text)) => {
                    let _ = responses.send(FrameStatus::Item, Valor::Textus(text));
                    let _ = responses.send(FrameStatus::Done, Valor::Nihil);
                }
                Ok(Err((kind, path))) => {
                    let _ = responses.error_with_facts(kind, &path);
                }
                Err(_) => {
                    let _ = responses.error_with_facts("Internal", &route);
                }
            }
        });
        Ok(())
    }
}
