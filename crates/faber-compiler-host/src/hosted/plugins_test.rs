use super::*;
use crate::{AgentTool, WorkspaceToolConfig, register_workspace_tools};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use radix_mcp::{Server, ServerConfig, WorkspaceRoots};
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::task::{Context, Poll, Waker};
use std::time::Duration;

struct Echo;
struct WriteTool;
impl AgentTool for WriteTool {
    fn definition(&self) -> ToolDefinition {
        let mut def = Echo.definition();
        def.name = "write_test".into();
        def.annotations.read_only_hint = Some(false);
        def
    }
    fn call(&self, _: &ToolCtx, _: &Value) -> Result<String, String> {
        Ok("write allowed".into())
    }
}
impl AgentTool for Echo {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "echo".into(),
            description: "echo".into(),
            input_schema: json!({"type":"object"}),
            annotations: ToolAnnotations::read_only("echo"),
        }
    }
    fn call(&self, _: &ToolCtx, args: &Value) -> Result<String, String> {
        assert_ne!(args["panic"], true, "fixture panic");
        if args["fail"] == true {
            Err("failed".into())
        } else {
            Ok(args["text"].as_str().unwrap_or_default().into())
        }
    }
}
fn request(host: Arc<dyn HostDispatch>, route: &str, value: Value) -> Value {
    let mut s = faber::frame::sermo_open_with_dispatch(route, host);
    faber::frame::sermo_set_opener(&mut s, Valor::Textus(value.to_string()));
    serde_json::from_str(&faber::frame::sermo_materialize_textus(&mut s)).unwrap()
}
fn rejected_batch(host: Arc<dyn HostDispatch>, value: Value) -> bool {
    let mut s = faber::frame::sermo_open_with_dispatch(TASKS_SUBMIT_ROUTE, host);
    faber::frame::sermo_set_opener(&mut s, Valor::Textus(value.to_string()));
    faber::frame::try_sermo_materialize_textus(&mut s).is_err()
}
#[test]
fn registry_batch_preserves_order_ids_and_failure() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("hello"), "workspace").unwrap();
    let dispatch = CliDispatch::with_options(Server::new(ServerConfig::default()), true);
    register_workspace_tools(
        &dispatch,
        WorkspaceToolConfig::new(WorkspaceRoots::new([dir.path()]).unwrap()),
    );
    dispatch.register_tool(Arc::new(Echo));
    dispatch.register_tool(Arc::new(WriteTool));
    let writable = CliDispatch::with_options(Server::new(ServerConfig::default()), false);
    writable.register_tool(Arc::new(WriteTool));
    let pool = HostedPluginPool::new(1, 16, 16, 8192);
    let write_host: Arc<dyn HostDispatch> = Arc::new(HostedPlugins::new(
        writable,
        Arc::new(faber::leaf::LeafDispatch),
        pool.clone(),
    ));
    let host: Arc<dyn HostDispatch> = Arc::new(HostedPlugins::new(
        dispatch,
        Arc::new(faber::leaf::LeafDispatch),
        pool,
    ));
    let result = request(
        host.clone(),
        TASKS_SUBMIT_ROUTE,
        json!({"calls":[
            {"id":"same", "name":"echo", "arguments":{"text":"first"}},
            {"id":"same", "name":"echo", "arguments":{"fail":true}},
            {"id":"read", "name":"read_file", "arguments":{"path":"hello"}},
            {"id":"write", "name":"write_file", "arguments":{"path":"new","content":"no"}},
            {"id":"unknown", "name":"missing", "arguments":{}},
            {"id":"check", "name":"faber_check_source", "arguments":{"source":"main { let signed x ← 1 }"}}
        ]}),
    );
    let results = result["results"].as_array().unwrap();
    assert_eq!(results.len(), 6);
    assert_eq!(results[0]["id"], "same");
    assert_eq!(results[1]["id"], "same");
    assert_eq!(results[0]["output"], "first");
    assert_eq!(results[1]["is_error"], true);
    assert_eq!(results[2]["output"], "workspace");
    assert_eq!(results[3]["is_error"], true);
    assert_eq!(results[4]["is_error"], true);
    assert_eq!(results[5]["is_error"], false);
    let denied = request(
        host.clone(),
        TASKS_SUBMIT_ROUTE,
        json!({"calls":[{"id":"d","name":"write_test"}]}),
    );
    let allowed = request(
        write_host,
        TASKS_SUBMIT_ROUTE,
        json!({"calls":[{"id":"a","name":"write_test"}]}),
    );
    assert_eq!(denied["results"][0]["is_error"], true);
    assert_eq!(allowed["results"][0]["output"], "write allowed");
    let controls = request(
        host.clone(),
        TASKS_SUBMIT_ROUTE,
        json!({"calls":[{"id":"d","name":"echo","arguments":{"detached":true}}]}),
    );
    assert_eq!(controls["results"][0]["is_error"], true);
    assert!(rejected_batch(
        host.clone(),
        json!({"calls":vec![json!({"name":"echo"}); 17]})
    ));
    assert!(rejected_batch(
        host,
        json!({"calls":[],"padding":"x".repeat(8192)})
    ));
    pending_async_does_not_occupy_the_blocking_worker();
    bounded_cancellation_and_late_result();
    controlled_cancellation_and_unconfirmed();
}
struct Controlled {
    started: mpsc::Sender<()>,
    cancelled: mpsc::Sender<()>,
    release: Mutex<mpsc::Receiver<()>>,
}
impl AgentTool for Controlled {
    fn definition(&self) -> ToolDefinition {
        let mut def = Echo.definition();
        def.name = "controlled".into();
        def
    }
    fn call(&self, _: &ToolCtx, _: &Value) -> Result<String, String> {
        Err("wrong path".into())
    }
    fn call_controlled(
        &self,
        _: &ToolCtx,
        _: &Value,
        invocation: &ToolInvocation,
    ) -> Result<String, String> {
        let cancelled = self.cancelled.clone();
        invocation.control().unwrap().on_cancel(move || {
            let _ = cancelled.send(());
        });
        self.started.send(()).unwrap();
        self.release
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(2))
            .unwrap();
        Ok("finished".into())
    }
}
struct Unconfirmed;
impl AgentTool for Unconfirmed {
    fn definition(&self) -> ToolDefinition {
        let mut def = Echo.definition();
        def.name = "unconfirmed".into();
        def
    }
    fn call(&self, _: &ToolCtx, _: &Value) -> Result<String, String> {
        Err("wrong path".into())
    }
    fn call_controlled(
        &self,
        _: &ToolCtx,
        _: &Value,
        invocation: &ToolInvocation,
    ) -> Result<String, String> {
        invocation.processes.unconfirmed("cleanup pending".into());
        Err("cleanup pending".into())
    }
}
fn controlled_cancellation_and_unconfirmed() {
    let dispatch = CliDispatch::new(Server::new(ServerConfig::default()));
    let (start, started) = mpsc::channel();
    let (cancel, cancelled) = mpsc::channel();
    let (release, released) = mpsc::channel();
    dispatch.register_tool(Arc::new(Controlled {
        started: start,
        cancelled: cancel,
        release: Mutex::new(released),
    }));
    dispatch.register_tool(Arc::new(Unconfirmed));
    let host = Arc::new(HostedPlugins::new(
        dispatch,
        Arc::new(faber::leaf::LeafDispatch),
        HostedPluginPool::new(1, 1, 4, 2048),
    ));
    let mut s = faber::frame::sermo_open_with_dispatch(TASKS_SUBMIT_ROUTE, host.clone());
    faber::frame::sermo_set_opener(
        &mut s,
        Valor::Textus(json!({"calls":[{"id":"c","name":"controlled"}]}).to_string()),
    );
    let mut future = Box::pin(faber::frame::sermo_recv_async(&mut s));
    assert!(matches!(
        future
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop())),
        Poll::Pending
    ));
    started.recv_timeout(Duration::from_secs(2)).unwrap();
    drop(future);
    faber::frame::sermo_close(&s).unwrap();
    cancelled.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(host.pool.admitted.load(Ordering::Acquire), 1);
    release.send(()).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while host.pool.admitted.load(Ordering::Acquire) != 0 && std::time::Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert_eq!(host.pool.admitted.load(Ordering::Acquire), 0);
    let result = request(
        host.clone(),
        TASKS_SUBMIT_ROUTE,
        json!({"calls":[{"id":"u","name":"unconfirmed"}]}),
    );
    assert_eq!(result["results"][0]["status"], "shutdown_unconfirmed");
    assert_eq!(host.pool.admitted.load(Ordering::Acquire), 1);
}

struct Blocking {
    entered: mpsc::Sender<()>,
    released: Mutex<mpsc::Receiver<()>>,
    finished: mpsc::Sender<()>,
    runs: Arc<AtomicUsize>,
}
impl AgentTool for Blocking {
    fn definition(&self) -> ToolDefinition {
        let mut def = Echo.definition();
        def.name = "blocking".into();
        def
    }
    fn call(&self, _: &ToolCtx, _: &Value) -> Result<String, String> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        self.entered.send(()).unwrap();
        self.released
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(2))
            .unwrap();
        self.finished.send(()).unwrap();
        Ok("finished".into())
    }
}
fn pending(host: Arc<dyn HostDispatch>, name: &str) -> faber::frame::Sermo {
    let mut s = faber::frame::sermo_open_with_dispatch(TASKS_SUBMIT_ROUTE, host);
    faber::frame::sermo_set_opener(
        &mut s,
        Valor::Textus(json!({"calls":[{"id":"x","name":name}]}).to_string()),
    );
    let mut future = Box::pin(faber::frame::sermo_recv_async(&mut s));
    assert!(matches!(
        future
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop())),
        Poll::Pending
    ));
    // Dropping the pending receive requests cancellation. It does not stop a
    // synchronous call that has already started.
    drop(future);
    s
}
fn bounded_cancellation_and_late_result() {
    let dispatch = CliDispatch::new(Server::new(ServerConfig::default()));
    let (entered, started) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let (finished, end) = mpsc::channel();
    let runs = Arc::new(AtomicUsize::new(0));
    dispatch.register_tool(Arc::new(Blocking {
        entered,
        released: Mutex::new(released),
        finished,
        runs: runs.clone(),
    }));
    dispatch.register_tool(Arc::new(Echo));
    let host = Arc::new(HostedPlugins::new(
        dispatch,
        Arc::new(faber::leaf::LeafDispatch),
        HostedPluginPool::new(1, 2, 16, 8192),
    ));
    // Keep the first receive alive until the worker confirms it has entered.
    let mut active = faber::frame::sermo_open_with_dispatch(TASKS_SUBMIT_ROUTE, host.clone());
    faber::frame::sermo_set_opener(
        &mut active,
        Valor::Textus(json!({"calls":[{"id":"active","name":"blocking"}]}).to_string()),
    );
    let mut future = Box::pin(faber::frame::sermo_recv_async(&mut active));
    assert!(matches!(
        future
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop())),
        Poll::Pending
    ));
    started.recv_timeout(Duration::from_secs(2)).unwrap();
    let queued = pending(host.clone(), "blocking");
    assert_eq!(host.pool.admitted.load(Ordering::Acquire), 2);
    let overloaded = request(
        host.clone(),
        TASKS_SUBMIT_ROUTE,
        json!({"calls":[{"id":"over","name":"echo"}]}),
    );
    assert_eq!(overloaded["results"][0]["is_error"], true);
    assert!(
        overloaded["results"][0]["output"]
            .as_str()
            .unwrap()
            .contains("capacity")
    );
    drop(future);
    assert_eq!(host.pool.admitted.load(Ordering::Acquire), 2);
    release.send(()).unwrap();
    end.recv_timeout(Duration::from_secs(2)).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while host.pool.admitted.load(Ordering::Acquire) != 0 && std::time::Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert_eq!(host.pool.admitted.load(Ordering::Acquire), 0);
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    drop((active, queued));
    let panic = request(
        host,
        TASKS_SUBMIT_ROUTE,
        json!({"calls":[{"id":"p","name":"echo","arguments":{"panic":true}}]}),
    );
    assert_eq!(panic["results"][0]["is_error"], true);
    assert!(
        panic["results"][0]["output"]
            .as_str()
            .unwrap()
            .contains("panicked")
    );
}
struct Yielding(Mutex<Option<Completion>>, mpsc::Sender<()>);
struct Abandon;
impl AgentTool for Abandon {
    fn definition(&self) -> ToolDefinition {
        let mut def = Echo.definition();
        def.name = "abandon".into();
        def
    }
    fn call(&self, _: &ToolCtx, _: &Value) -> Result<String, String> {
        Err("wrong path".into())
    }
    fn supports_hosted_async(&self) -> bool {
        true
    }
    fn start_hosted_async(&self, _: ToolCtx, _: Value, _complete: Completion) {}
}
impl AgentTool for Yielding {
    fn definition(&self) -> ToolDefinition {
        let mut def = Echo.definition();
        def.name = "yielding".into();
        def
    }
    fn call(&self, _: &ToolCtx, _: &Value) -> Result<String, String> {
        Err("wrong path".into())
    }
    fn supports_hosted_async(&self) -> bool {
        true
    }
    fn start_hosted_async(&self, _: ToolCtx, _: Value, complete: Completion) {
        *self.0.lock().unwrap() = Some(complete);
        self.1.send(()).unwrap();
    }
}
fn pending_async_does_not_occupy_the_blocking_worker() {
    let dispatch = CliDispatch::new(Server::new(ServerConfig::default()));
    let (tx, rx) = mpsc::channel();
    let yielding = Arc::new(Yielding(Mutex::new(None), tx));
    dispatch.register_tool(yielding.clone());
    dispatch.register_tool(Arc::new(Echo));
    dispatch.register_tool(Arc::new(Abandon));
    let host = Arc::new(HostedPlugins::new(
        dispatch,
        Arc::new(faber::leaf::LeafDispatch),
        HostedPluginPool::new(1, 2, 16, 8192),
    ));
    let other = host.clone();
    let waiting = std::thread::spawn(move || {
        request(
            other,
            TASKS_SUBMIT_ROUTE,
            json!({"calls":[{"id":"a","name":"yielding"}]}),
        )
    });
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let result = request(
        host.clone(),
        TASKS_SUBMIT_ROUTE,
        json!({"calls":[{"id":"b","name":"echo","arguments":{"text":"ready"}}]}),
    );
    assert_eq!(result["results"][0]["output"], "ready");
    yielding.0.lock().unwrap().take().unwrap()(Ok("done".into()));
    assert_eq!(waiting.join().unwrap()["results"][0]["output"], "done");
    let mut cancelled = faber::frame::sermo_open_with_dispatch(TASKS_SUBMIT_ROUTE, host.clone());
    faber::frame::sermo_set_opener(
        &mut cancelled,
        Valor::Textus(json!({"calls":[{"id":"late","name":"yielding"}]}).to_string()),
    );
    let mut future = Box::pin(faber::frame::sermo_recv_async(&mut cancelled));
    assert!(matches!(
        future
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop())),
        Poll::Pending
    ));
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    drop(future);
    assert_eq!(host.pool.admitted.load(Ordering::Acquire), 1);
    yielding.0.lock().unwrap().take().unwrap()(Ok("late".into()));
    assert_eq!(host.pool.admitted.load(Ordering::Acquire), 0);
    let mut abandoned = faber::frame::sermo_open_with_dispatch(TASKS_SUBMIT_ROUTE, host.clone());
    faber::frame::sermo_set_opener(
        &mut abandoned,
        Valor::Textus(json!({"calls":[{"id":"d","name":"abandon"}]}).to_string()),
    );
    assert!(faber::frame::try_sermo_materialize_textus(&mut abandoned).is_err());
    assert_eq!(host.pool.admitted.load(Ordering::Acquire), 0);
}
