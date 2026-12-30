//! Bounded registry dispatch for hosted sessions. Share one instance across
//! sessions so its worker and admission limits apply to the whole host.
use super::children::{BackendHandle, ChildTeardown};
use crate::{
    CliDispatch, INBOX_DRAIN_ROUTE, INBOX_WAIT_ROUTE, ROUTE_PREFIX, TASKS_SUBMIT_ROUTE,
    TOOLS_CALL_ROUTE, TOOLS_LIST_ROUTE, TaskControl, TaskOutcome, ToolCtx, ToolInvocation,
    cli_tool,
};
use faber::Valor;
use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};

type Job = Box<dyn FnOnce() + Send>;
type OutcomeCompletion = Box<dyn FnOnce(TaskOutcome) + Send>;
#[cfg(test)]
type Completion = Box<dyn FnOnce(Result<String, String>) + Send>;

/// A shared fixed-size blocking pool. Admission includes queued, running and
/// asynchronously pending calls, across all adapters using this pool.
#[derive(Clone)]
pub struct HostedPluginPool {
    queue: mpsc::SyncSender<Job>,
    admitted: Arc<AtomicUsize>,
    next_id: Arc<AtomicU64>,
    capacity: usize,
    max_batch_calls: usize,
    max_batch_bytes: usize,
    closed: Arc<AtomicBool>,
}
impl HostedPluginPool {
    pub fn new(
        workers: usize,
        capacity: usize,
        max_batch_calls: usize,
        max_batch_bytes: usize,
    ) -> Self {
        assert!(workers > 0 && capacity > 0 && max_batch_calls > 0 && max_batch_bytes > 0);
        let (queue, receiver) = mpsc::sync_channel::<Job>(capacity);
        let receiver = Arc::new(Mutex::new(receiver));
        for _ in 0..workers {
            let receiver = receiver.clone();
            std::thread::spawn(move || {
                loop {
                    let job = receiver
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .recv();
                    match job {
                        Ok(job) => job(),
                        Err(_) => break,
                    }
                }
            });
        }
        Self {
            queue,
            admitted: Arc::new(AtomicUsize::new(0)),
            next_id: Arc::new(AtomicU64::new(1)),
            capacity,
            max_batch_calls,
            max_batch_bytes,
            closed: Arc::new(AtomicBool::new(false)),
        }
    }
    /// Stop admission and return operations still queued, running or awaiting cleanup.
    pub fn close(&self) -> usize {
        self.closed.store(true, Ordering::SeqCst);
        self.outstanding()
    }
    /// Work whose terminal cleanup has not been confirmed.
    #[must_use]
    pub fn outstanding(&self) -> usize {
        self.admitted.load(Ordering::SeqCst)
    }
}
struct Permit(Arc<AtomicUsize>, bool);
impl Drop for Permit {
    fn drop(&mut self) {
        if !self.1 {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Session-specific permissions and routes over a shared bounded pool.
pub struct HostedPlugins {
    dispatch: CliDispatch,
    delegate: Arc<dyn HostDispatch>,
    pool: HostedPluginPool,
    teardown: Option<ChildTeardown>,
}
impl HostedPlugins {
    pub fn new(
        dispatch: CliDispatch,
        delegate: Arc<dyn HostDispatch>,
        pool: HostedPluginPool,
    ) -> Self {
        Self {
            dispatch,
            delegate,
            pool,
            teardown: None,
        }
    }
    /// Attach child teardown tracking for plugin invocations started by this host.
    pub fn with_teardown(mut self, teardown: ChildTeardown) -> Self {
        teardown.attach();
        self.teardown = Some(teardown);
        self
    }
    fn enqueue(
        &self,
        cancellation: Cancellation,
        group: &TaskControl,
        name: String,
        arguments: Value,
        provider_call_id: Option<String>,
        complete: OutcomeCompletion,
    ) {
        if self.pool.closed.load(Ordering::SeqCst) {
            complete(TaskOutcome::Failed("hosted tool pool is closed".into()));
            return;
        }
        if self
            .pool
            .admitted
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
                (n < self.pool.capacity).then_some(n + 1)
            })
            .is_err()
        {
            complete(TaskOutcome::Failed("hosted tool capacity exceeded".into()));
            return;
        }
        if self.pool.closed.load(Ordering::SeqCst) {
            self.pool.admitted.fetch_sub(1, Ordering::AcqRel);
            complete(TaskOutcome::Failed("hosted tool pool is closed".into()));
            return;
        }
        let tracker = self.teardown.as_ref().and_then(|teardown| {
            let id = self.pool.next_id.fetch_add(1, Ordering::Relaxed);
            let handle = BackendHandle::Plugin(id);
            teardown.track(handle).then(|| (teardown.clone(), handle))
        });
        let control = TaskControl::new();
        let cancel_control = control.clone();
        group.on_cancel(move || cancel_control.cancel());
        let mut permit = Permit(self.pool.admitted.clone(), false);
        let finish: OutcomeCompletion = Box::new(move |result| {
            let unconfirmed = matches!(result, TaskOutcome::ShutdownUnconfirmed(_));
            if unconfirmed {
                permit.1 = true;
            }
            drop(permit);
            if let Some((teardown, handle)) = tracker {
                if unconfirmed {
                    teardown.fail_unconfirmed(handle);
                } else {
                    teardown.complete(handle);
                }
            }
            complete(result);
        });
        let finish = Arc::new(Mutex::new(Some(finish)));
        let worker_finish = finish.clone();
        let panic_finish = finish.clone();
        let dispatch = self.dispatch.clone();
        let job: Job = Box::new(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let done = move |result| {
                    if let Some(finish) = worker_finish
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take()
                    {
                        finish(result);
                    }
                };
                if cancellation.is_cancelled() {
                    done(TaskOutcome::Cancelled);
                    return;
                }
                let entry = dispatch.inner.registry.get(&name);
                // Apply the same authorization checks before invoking an async plugin.
                if let Some(plugin) = entry
                    && !crate::is_compiler_tool(&name)
                    && (!dispatch.inner.read_only
                        || plugin.definition().annotations.read_only_hint == Some(true))
                    && plugin.supports_hosted_async()
                {
                    let ctx = ToolCtx {
                        read_only: dispatch.inner.read_only,
                        tasks: dispatch.inner.tasks.clone(),
                    };
                    let invocation = ToolInvocation {
                        control: Some(control),
                        processes: cli_tool::ProcessTracking::default(),
                        provider_call_id,
                    };
                    plugin.start_hosted_async_controlled(
                        ctx,
                        arguments,
                        invocation,
                        Box::new(done),
                    );
                } else {
                    let processes = cli_tool::ProcessTracking::default();
                    let result = dispatch.call_tool_controlled(
                        &name,
                        &arguments,
                        Some(control.clone()),
                        processes.clone(),
                    );
                    let outcome = match processes.summary() {
                        cli_tool::ProcessSummary::UnconfirmedCleanup(reason) => {
                            TaskOutcome::ShutdownUnconfirmed(reason)
                        }
                        cli_tool::ProcessSummary::ConfirmedCancel if control.is_cancelled() => {
                            TaskOutcome::Cancelled
                        }
                        _ if control.cancellation_observed() => TaskOutcome::Cancelled,
                        _ => result.into(),
                    };
                    done(outcome);
                }
            }));
            if result.is_err()
                && let Some(finish) = panic_finish
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
            {
                finish(TaskOutcome::Failed("tool panicked".into()));
            }
        });
        if self.pool.queue.try_send(job).is_err()
            && let Some(finish) = finish
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
        {
            finish(TaskOutcome::Failed("hosted tool capacity exceeded".into()));
        }
    }
    fn batch(
        &self,
        wire: &str,
        sender: ResponseSender,
        cancellation: Cancellation,
    ) -> Result<(), DispatchError> {
        if wire.len() > self.pool.max_batch_bytes {
            return Err(DispatchError::new(
                "ResourceExhausted",
                "batch byte limit exceeded",
            ));
        }
        let payload: Value = serde_json::from_str(wire)
            .map_err(|_| DispatchError::new("InvalidArgument", TASKS_SUBMIT_ROUTE))?;
        let calls = payload
            .get("calls")
            .and_then(Value::as_array)
            .ok_or_else(|| DispatchError::new("InvalidArgument", TASKS_SUBMIT_ROUTE))?;
        if calls.len() > self.pool.max_batch_calls {
            return Err(DispatchError::new(
                "ResourceExhausted",
                "batch call limit exceeded",
            ));
        }
        let group = attach_control(&sender, &cancellation)?;
        let batch = Arc::new(Mutex::new(Batch {
            sender: Some(sender),
            cancellation: cancellation.clone(),
            remaining: calls.len(),
            results: vec![Value::Null; calls.len()],
        }));
        if calls.is_empty() {
            batch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .send();
            return Ok(());
        }
        for (index, call) in calls.iter().enumerate() {
            let id = call
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let name = call
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_owned();
            let args = match call.get("arguments") {
                None | Some(Value::Null) => Ok(json!({})),
                Some(Value::String(s)) if s.trim().is_empty() => Ok(json!({})),
                Some(Value::String(s)) => {
                    serde_json::from_str(s).map_err(|_| "invalid tool arguments JSON")
                }
                Some(v) => Ok(v.clone()),
            };
            let target = batch.clone();
            let provider_call_id = id.clone();
            let complete: OutcomeCompletion = Box::new(move |result| {
                let (output, is_error, status) = match result {
                    TaskOutcome::Completed(text) => (text, false, "completed"),
                    TaskOutcome::Failed(error) => (format!("error: {error}"), true, "failed"),
                    TaskOutcome::Cancelled => ("error: task cancelled".into(), true, "cancelled"),
                    TaskOutcome::ShutdownUnconfirmed(error) => {
                        (format!("error: {error}"), true, "shutdown_unconfirmed")
                    }
                };
                let mut batch = target
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                batch.results[index] =
                    json!({"id": id, "output": output, "is_error": is_error, "status": status});
                batch.remaining -= 1;
                if batch.remaining == 0 {
                    batch.send();
                }
            });
            match args {
                _ if name.is_empty() => {
                    complete(TaskOutcome::Failed("tool name must not be empty".into()))
                }
                Ok(args)
                    if (args.get("detached").is_some() || args.get("notify").is_some())
                        && !self
                            .dispatch
                            .inner
                            .registry
                            .get(&name)
                            .is_some_and(|tool| tool.manages_own_task()) =>
                {
                    complete(TaskOutcome::Failed(
                        "hosted detached and notify controls are unsupported".into(),
                    ));
                }
                Ok(args) if args.is_object() => self.enqueue(
                    cancellation.clone(),
                    &group,
                    name,
                    args,
                    Some(provider_call_id),
                    complete,
                ),
                Ok(_) => complete(TaskOutcome::Failed(
                    "tool arguments must be a JSON object".into(),
                )),
                Err(e) => complete(TaskOutcome::Failed(e.into())),
            }
        }
        Ok(())
    }
}
struct Batch {
    sender: Option<ResponseSender>,
    cancellation: Cancellation,
    remaining: usize,
    results: Vec<Value>,
}
fn attach_control(
    sender: &ResponseSender,
    cancellation: &Cancellation,
) -> Result<TaskControl, DispatchError> {
    let control = TaskControl::new();
    let cancel = control.clone();
    let abandon: Arc<dyn Fn() + Send + Sync> = Arc::new(move || cancel.cancel());
    let cleanup = Arc::clone(&abandon);
    sender.set_resource_lease("hosted-tool-control", 0, move || {
        cleanup();
        Ok(())
    })?;
    cancellation.on_receive_abandoned(&abandon);
    Ok(control)
}
impl Batch {
    fn send(&mut self) {
        if let Some(sender) = self.sender.take() {
            if self.cancellation.is_cancelled() {
                drop(sender.cancel());
            } else {
                drop(sender.item(Valor::Textus(json!({"results": self.results}).to_string())));
                drop(sender.done());
            }
        }
    }
}
impl HostDispatch for HostedPlugins {
    fn start(
        &self,
        request: SermoRequest,
        sender: ResponseSender,
        cancellation: Cancellation,
    ) -> Result<(), DispatchError> {
        match request.route.as_str() {
            TASKS_SUBMIT_ROUTE => match &request.opener {
                Valor::Textus(wire) => self.batch(wire, sender, cancellation),
                _ => Err(DispatchError::new("InvalidArgument", TASKS_SUBMIT_ROUTE)),
            },
            TOOLS_LIST_ROUTE => {
                drop(sender.item(Valor::Textus(self.dispatch.tools_list().to_string())));
                drop(sender.done());
                Ok(())
            }
            INBOX_DRAIN_ROUTE | INBOX_WAIT_ROUTE if self.dispatch.inner.hosted_inbox => {
                self.dispatch.start(request, sender, cancellation)
            }
            INBOX_DRAIN_ROUTE => {
                drop(sender.item(Valor::Textus(self.dispatch.answer_inbox_drain())));
                drop(sender.done());
                Ok(())
            }
            INBOX_WAIT_ROUTE => self.delegate.start(request, sender, cancellation),
            route if route == TOOLS_CALL_ROUTE || route.starts_with(ROUTE_PREFIX) => {
                let name = if route == TOOLS_CALL_ROUTE {
                    None
                } else {
                    Some(
                        self.dispatch
                            .tool_for_route(route)
                            .ok_or_else(|| DispatchError::new("host_unsupported_route", route))?,
                    )
                };
                let Valor::Textus(wire) = &request.opener else {
                    return Err(DispatchError::new("InvalidArgument", route));
                };
                let payload: Value = serde_json::from_str(wire)
                    .map_err(|_| DispatchError::new("InvalidArgument", route))?;
                let (name, arguments) = if let Some(name) = name {
                    (name, payload)
                } else {
                    let name = payload
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|name| !name.trim().is_empty())
                        .ok_or_else(|| DispatchError::new("InvalidArgument", route))?
                        .trim()
                        .to_owned();
                    (
                        name,
                        payload
                            .get("arguments")
                            .filter(|v| !v.is_null())
                            .cloned()
                            .unwrap_or_else(|| json!({})),
                    )
                };
                if !arguments.is_object() {
                    return Err(DispatchError::new("InvalidArgument", route));
                }
                let group = attach_control(&sender, &cancellation)?;
                let reply_cancellation = cancellation.clone();
                self.enqueue(
                    cancellation,
                    &group,
                    name,
                    arguments,
                    None,
                    Box::new(move |result| {
                        if reply_cancellation.is_cancelled() {
                            drop(sender.cancel());
                            return;
                        }
                        let text = match result {
                            TaskOutcome::Completed(text) => text,
                            TaskOutcome::Failed(error) => format!("error: {error}"),
                            TaskOutcome::Cancelled => "error: task cancelled".into(),
                            TaskOutcome::ShutdownUnconfirmed(error) => {
                                format!("error: shutdown unconfirmed: {error}")
                            }
                        };
                        drop(sender.item(Valor::Textus(text)));
                        drop(sender.done());
                    }),
                );
                Ok(())
            }
            _ => self.delegate.start(request, sender, cancellation),
        }
    }
}

#[cfg(test)]
#[path = "plugins_test.rs"]
mod tests;
