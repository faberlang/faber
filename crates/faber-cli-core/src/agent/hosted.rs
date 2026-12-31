//! Opt-in owner-thread hosted agent startup shared by CLI and embedders.
use super::{AgentOptions, PreparedAgent, argv_flag_value, prepare_internal};
use faber_compiler_host::history::{
    ConversationView, HistoryBudget, HistoryRef, HistorySession, HistorySnapshot,
};
use faber_compiler_host::history_lookup::{HistoryGrants, register_history_lookup};
use faber_compiler_host::hosted::children::{ChildTeardown, HostedChildren};
use faber_compiler_host::hosted::completion::AdmittedCompletion;
use faber_compiler_host::hosted::driver::{HostedDriver, SessionPoll};
use faber_compiler_host::hosted::http_completion::{HttpCompletionAdapter, HttpCompletionConfig};
use faber_compiler_host::hosted::plugins::{HostedPluginPool, HostedPlugins};
use faber_compiler_host::hosted::reference::{ReferenceHost, Submit};
use faber_compiler_host::hosted::{HostedSession, SessionOutput};
use faber_compiler_host::subagent::register_hosted_subagent_tool;
use faber_compiler_host::{CliDispatch, SubagentConfig};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

const SHUTDOWN_GRACE: Duration = Duration::from_millis(350);

/// An opt-in hosted session; add plugins before calling `run`.
pub struct PreparedHostedAgent {
    prepared: PreparedAgent,
    http_config: HttpCompletionConfig,
    argv: Vec<String>,
    model: String,
    cleanup: Cleanup,
    history: HostedHistoryAccess,
}
/// Trusted host access to the root conversation and explicit result grants.
#[derive(Clone)]
pub struct HostedHistoryAccess {
    view: Arc<Mutex<ConversationView>>,
    grants: HistoryGrants,
}
impl HostedHistoryAccess {
    /// Freeze the current root conversation without granting tool access.
    pub fn snapshot(&self) -> HistorySnapshot {
        self.view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .snapshot()
    }
    /// Allow lookup of a reachable tool-result original.
    pub fn grant_result(&self, reference: HistoryRef) {
        self.grants.grant(reference);
    }
    pub fn revoke_result(&self, reference: HistoryRef) {
        self.grants.revoke(reference);
    }
}
/// Output and operations whose backend shutdown could not be confirmed.
pub struct HostedOutput {
    pub session: SessionOutput,
    pub unconfirmed_children: Vec<faber_compiler_host::AgentHandle>,
    pub unconfirmed_plugins: usize,
    pub unconfirmed_http: usize,
    pub tasks_confirmed: bool,
    /// Reactor cleanup failures, separate from the agent's own result.
    pub shutdown_errors: Vec<String>,
}

struct Cleanup {
    tasks: faber_compiler_host::TaskSupervisor,
    network: faber_compiler_host::NetworkHandle,
}
impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = self.tasks.shutdown(Duration::ZERO);
        self.network.shutdown_all();
    }
}

/// Prepare a hosted session without installing a process-global dispatch.
pub fn prepare_hosted(options: AgentOptions) -> Result<PreparedHostedAgent, String> {
    let mut prepared = prepare_internal(options, false)?;
    let (http_config, argv, model) = provider(&prepared.argv);
    prepared.argv.clear();
    let cleanup = Cleanup {
        tasks: prepared.dispatch.tasks().clone(),
        network: prepared.network.clone(),
    };
    let session = HistorySession::new(HistoryBudget {
        max_payload_bytes: 32 * 1024 * 1024,
        max_references: 8192,
    });
    let view = Arc::new(Mutex::new(session.view()));
    let grants = register_history_lookup(&prepared.dispatch, Arc::clone(&view), HashSet::new())?;
    let history = HostedHistoryAccess { view, grants };
    Ok(PreparedHostedAgent {
        prepared,
        http_config,
        argv,
        model,
        cleanup,
        history,
    })
}
impl PreparedHostedAgent {
    pub fn dispatch(&self) -> &CliDispatch {
        self.prepared.dispatch()
    }
    /// Trusted host handle; tool-result originals are hidden until granted.
    pub fn history_access(&self) -> HostedHistoryAccess {
        self.history.clone()
    }
    pub fn register_test_tool(&self, faber_bin: std::path::PathBuf) {
        self.prepared.register_test_tool(faber_bin);
    }
    pub fn register_run_tool(&self, faber_bin: std::path::PathBuf) {
        self.prepared.register_run_tool(faber_bin);
    }
    pub fn run(self) -> Result<HostedOutput, String> {
        self.run_with_cancel(Arc::new(AtomicBool::new(false)))
    }
    /// The caller may set `cancel` to interrupt a parked or active session.
    pub fn run_with_cancel(self, cancel: Arc<AtomicBool>) -> Result<HostedOutput, String> {
        run(
            self.prepared,
            self.http_config,
            self.argv,
            self.model,
            self.cleanup,
            self.history.view,
            cancel,
        )
    }
}

fn env_or(primary: &str, fallback: &str, default: &str) -> String {
    [primary, fallback]
        .iter()
        .find_map(|key| std::env::var(key).ok().filter(|v| !v.is_empty()))
        .unwrap_or_else(|| default.to_owned())
}
fn provider(argv: &[String]) -> (HttpCompletionConfig, Vec<String>, String) {
    let gateway = argv_flag_value(argv, &["--gateway", "--base-url"]).unwrap_or_else(|| {
        env_or(
            "LEGATUS_GATEWAY",
            "OPENAI_BASE_URL",
            "https://api.openai.com/v1",
        )
    });
    let model = argv_flag_value(argv, &["--model", "-m"])
        .unwrap_or_else(|| env_or("LEGATUS_MODEL", "OPENAI_MODEL", "gpt-4o-mini"));
    let key = argv_flag_value(argv, &["--api-key"])
        .unwrap_or_else(|| env_or("LEGATUS_API_KEY", "OPENAI_API_KEY", ""));
    let mut clean = Vec::new();
    let mut index = 0;
    while index < argv.len() {
        let arg = &argv[index];
        if arg == "--api-key" {
            index += 2;
            continue;
        }
        if arg.starts_with("--api-key=") {
            index += 1;
            continue;
        }
        if let Some((flag, value)) = arg.split_once('=')
            && super::AGENT_VALUE_FLAGS.contains(&flag)
        {
            clean.push(flag.to_owned());
            clean.push(value.to_owned());
            index += 1;
            continue;
        }
        clean.push(arg.clone());
        // Preserve a value that happens to look like an option.
        if super::AGENT_VALUE_FLAGS.contains(&arg.as_str()) && index + 1 < argv.len() {
            index += 1;
            clean.push(argv[index].clone());
        }
        index += 1;
    }
    let mut headers = vec![("content-type".into(), "application/json".into())];
    if !key.is_empty() {
        headers.push(("authorization".into(), format!("Bearer {key}")));
    }
    let url = format!("{}/chat/completions", gateway.trim_end_matches('/'));
    let timeout_ms = env_or("LEGATUS_HTTP_TIMEOUT_MS", "", "300000")
        .parse::<i64>()
        .ok()
        .filter(|v| *v >= 1000)
        .unwrap_or(300_000);
    (
        HttpCompletionConfig {
            url,
            headers,
            slots: 8,
            max_queued: 128,
            max_request_bytes: 8 * 1024 * 1024,
            max_response_bytes: 8 * 1024 * 1024,
            timeout_ms,
        },
        clean,
        model,
    )
}

fn host(
    dispatch: CliDispatch,
    allowed: Option<&[String]>,
    root_view: Option<Arc<Mutex<ConversationView>>>,
    pool: HostedPluginPool,
    submit: Arc<Submit>,
    teardown: Option<ChildTeardown>,
) -> Result<Arc<dyn faber_compiler_host::hosted::HostDispatch>, String> {
    let view = if let Some(view) = root_view {
        view
    } else {
        let history = HistorySession::new(HistoryBudget {
            max_payload_bytes: 32 * 1024 * 1024,
            max_references: 8192,
        });
        let view = Arc::new(Mutex::new(history.view()));
        if allowed.is_none_or(|names| names.iter().any(|name| name == "history_lookup")) {
            register_history_lookup(&dispatch, Arc::clone(&view), HashSet::new())?;
        }
        view
    };
    let catalog = dispatch.tool_catalog(false);
    let mut plugins =
        HostedPlugins::new(dispatch, faber_compiler_host::hosted::leaf_dispatch(), pool);
    if let Some(teardown) = &teardown {
        plugins = plugins.with_teardown(teardown.clone());
    }
    let mut reference = ReferenceHost::new_shared(Arc::new(plugins), view, catalog, submit)?;
    if let Some(teardown) = teardown {
        reference = reference.with_teardown(teardown);
    }
    Ok(Arc::new(reference))
}
fn make_session(
    dispatch: CliDispatch,
    argv: Vec<String>,
    allowed: Option<&[String]>,
    root_view: Option<Arc<Mutex<ConversationView>>>,
    pool: HostedPluginPool,
    submit: Arc<Submit>,
    teardown: Option<ChildTeardown>,
) -> Result<HostedSession, String> {
    let host = host(dispatch, allowed, root_view, pool, submit, teardown)?;
    Ok(HostedSession::new(host, async move {
        Ok(faber_gen_agent::run_hosted_from_argv(argv).await)
    }))
}

fn run(
    prepared: PreparedAgent,
    http_config: HttpCompletionConfig,
    argv: Vec<String>,
    model: String,
    _cleanup: Cleanup,
    root_view: Arc<Mutex<ConversationView>>,
    cancel: Arc<AtomicBool>,
) -> Result<HostedOutput, String> {
    let mut http = HttpCompletionAdapter::open(http_config)?;
    let (wake_tx, wake_rx) = mpsc::sync_channel::<()>(1);
    let (requests_tx, requests_rx) = mpsc::sync_channel::<AdmittedCompletion>(128);
    let admission_open = Arc::new(AtomicBool::new(true));
    let submit_open = Arc::clone(&admission_open);
    let submit_wake = wake_tx.clone();
    let submit: Arc<Submit> = Arc::new(move |request| {
        if !submit_open.load(Ordering::Acquire) {
            return Err("hosted HTTP admission is closed".into());
        }
        requests_tx
            .try_send(request)
            .map_err(|_| "hosted HTTP queue capacity exceeded".to_owned())?;
        let _ = submit_wake.try_send(());
        Ok(())
    });
    let child_wake = wake_tx.clone();
    let (queue, mut children) = HostedChildren::new(32, move || {
        let _ = child_wake.try_send(());
    });
    let driver_wake = wake_tx.clone();
    let mut driver = HostedDriver::new(33, move || {
        let _ = driver_wake.try_send(());
    });
    let pool = HostedPluginPool::new(4, 128, 64, 1024 * 1024);
    let dispatch = prepared.dispatch.with_hosted_inbox();
    let mut child_config = SubagentConfig::new(Arc::new(|_| 1));
    child_config.model = Some(model);
    register_hosted_subagent_tool(&dispatch, child_config, queue);
    let root = make_session(
        dispatch.clone(),
        argv,
        None,
        Some(root_view),
        pool.clone(),
        Arc::clone(&submit),
        None,
    )?;
    let root_id = driver
        .admit(root)
        .map_err(|_| "hosted driver admission failed".to_owned())?;
    let output = loop {
        for task_id in children.drain_confirmed() {
            children.confirm_teardown(task_id);
        }
        while children.admit_next(&mut driver, |start| {
            make_session(
                start.dispatch,
                start.argv,
                start.allowed_tools.as_deref(),
                None,
                pool.clone(),
                Arc::clone(&submit),
                Some(start.teardown),
            )
        }) {}
        while let Ok(request) = requests_rx.try_recv() {
            if let Err(request) = http.enqueue(request) {
                request.finish(Err("hosted HTTP queue capacity exceeded".into()));
                request.confirm_backend_complete();
            }
        }
        if let Err(error) = http.pump(0) {
            driver.cancel(root_id);
            break SessionOutput {
                result: Err(error),
                stdout: String::new(),
                stderr: String::new(),
            };
        }
        let mut root_output = None;
        for _ in 0..driver.len() {
            let Some((id, result)) = children.poll_next(&mut driver) else {
                break;
            };
            if id == root_id
                && let SessionPoll::Complete(output) = result
            {
                root_output = Some(output);
                break;
            }
        }
        if let Some(output) = root_output {
            for _ in 0..driver.len() {
                if children.poll_next(&mut driver).is_none() {
                    break;
                }
            }
            break output;
        }
        while children.cancel_next(&mut driver) {}
        if cancel.load(Ordering::Acquire) {
            driver.cancel(root_id);
            break SessionOutput {
                result: Err("hosted session cancelled".into()),
                stdout: String::new(),
                stderr: String::new(),
            };
        }
        let _ = wake_rx.recv_timeout(Duration::from_millis(5));
    };
    admission_open.store(false, Ordering::Release);
    let mut unconfirmed_children: HashSet<faber_compiler_host::AgentHandle> =
        children.close(&mut driver).into_iter().collect();
    pool.close();
    while let Ok(request) = requests_rx.try_recv() {
        request.cancel();
        request.confirm_backend_complete();
    }
    drop(requests_rx);
    http.close();
    let deadline = Instant::now() + SHUTDOWN_GRACE;
    let mut tasks_confirmed = dispatch.tasks().shutdown(Duration::ZERO);
    prepared.network.shutdown_all();
    let mut shutdown_errors = Vec::new();
    let mut reactor_failed = false;
    while http.in_flight() > 0 || pool.outstanding() > 0 || !tasks_confirmed {
        for task_id in children.drain_confirmed() {
            if children.confirm_teardown(task_id) {
                unconfirmed_children.remove(&task_id);
            }
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        let wait = remaining.min(Duration::from_millis(5)).as_millis() as i64;
        if reactor_failed {
            let _ = wake_rx.recv_timeout(remaining.min(Duration::from_millis(5)));
        } else if let Err(error) = http.pump(wait.max(1)) {
            shutdown_errors.push(error);
            reactor_failed = true;
        }
        tasks_confirmed = dispatch.tasks().shutdown(Duration::ZERO);
    }
    for task_id in children.drain_confirmed() {
        if children.confirm_teardown(task_id) {
            unconfirmed_children.remove(&task_id);
        }
    }
    shutdown_errors.extend(http.take_cleanup_errors());
    let unconfirmed_plugins = pool.outstanding();
    let unconfirmed_http = http.in_flight();
    if let Err(error) = http.close_pool() {
        shutdown_errors.push(error);
    }
    drop(http);
    Ok(HostedOutput {
        session: output,
        unconfirmed_children: unconfirmed_children.into_iter().collect(),
        unconfirmed_plugins,
        unconfirmed_http,
        tasks_confirmed,
        shutdown_errors,
    })
}
