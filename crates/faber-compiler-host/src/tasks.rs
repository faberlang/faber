//! Detached task supervisor, agent inbox, and cooperative task lifecycle tools.
//!
//! Every tool call submitted through `faber:compiler/tasks_submit` runs on a
//! detached worker thread (unordered — callers that require ordering submit in
//! separate turns). Tasks declare `notify: true` (wake the owning agent via its
//! inbox on completion/failure/pause) or `notify: false` (quiet until polled
//! via `task_status`).
//!
//! Each supervisor has one agent handle. Clones share its task table, while
//! a child has its own table. Use `ctx.tasks.agent_id()?` to scope plugin
//! resources. Never infer ownership from the spelling of a handle.
//!
//! `cancel_task` requests a stop. A cooperative worker should return
//! [`TaskOutcome::Cancelled`] only after its backend confirms teardown. An
//! ordinary result racing cancellation retains its success or failure. Use
//! [`TaskOutcome::ShutdownUnconfirmed`] if the worker exits without knowing
//! whether backend work stopped. Keep cancellation hooks short and signal
//! the backend there, then wait for its acknowledgement on the worker.

use crate::{AgentHandle, AgentTool, CliDispatch, HandleKind, ToolCtx};
use faber::Valor;
use faber::frame::{Cancellation, ResponseSender};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

pub(crate) type DoneSignal = Arc<(Mutex<Option<TaskStatus>>, Condvar, Mutex<Option<String>>)>;
type TrackedTask = (AgentHandle, DoneSignal);
const MAX_TASKS: usize = 256;
const MAX_RETAINED_OUTPUT_BYTES: usize = 1024 * 1024;
const MAX_STREAM_EVENTS: usize = 256;
const MAX_STREAM_BYTES: usize = 1024 * 1024;
const MAX_TOOL_NAME_BYTES: usize = 256;

type CancelHooks = Vec<Box<dyn FnOnce() + Send>>;

fn parse_task(text: &str) -> Result<AgentHandle, String> {
    let id: AgentHandle = text.parse()?;
    if !id.is_kind(HandleKind::Task) {
        return Err("expected a task handle".to_owned());
    }
    Ok(id)
}

fn run_hooks(hooks: CancelHooks) {
    for hook in hooks {
        drop(std::panic::catch_unwind(std::panic::AssertUnwindSafe(hook)));
    }
}

#[cfg(test)]
#[path = "tasks_test.rs"]
mod tasks_test;

/// Lifecycle state of a detached task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskStatus {
    /// Actively executing on a detached worker.
    Running,
    /// Cooperatively paused at a turn/control boundary.
    Paused,
    /// Cancellation requested. The worker still owns the operation.
    Cancelling,
    /// Finished successfully with an output payload.
    Completed,
    /// Finished with an error payload.
    Failed,
    /// Terminated early via cancellation.
    Cancelled,
}

impl TaskStatus {
    /// Stable lowercase wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Paused => "paused",
            Self::Cancelling => "cancelling",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    /// Whether this state is terminal.
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

/// Only the worker can confirm cancellation. A completion or failure racing
/// a request is still reported as such, including a failed backend teardown.
#[derive(Debug)]
pub enum TaskOutcome {
    Completed(String),
    Failed(String),
    /// The worker returned without confirming that its backend has stopped.
    ShutdownUnconfirmed(String),
    Cancelled,
}

impl From<Result<String, String>> for TaskOutcome {
    fn from(result: Result<String, String>) -> Self {
        match result {
            Ok(text) => Self::Completed(text),
            Err(error) => Self::Failed(error),
        }
    }
}

/// Cooperative control handle shared between a parent supervisor and a running
/// detached task (such as an in-process sub-agent).
#[derive(Clone, Default)]
pub struct TaskControl {
    inner: Arc<(Mutex<ControlState>, Condvar)>,
}

#[derive(Default)]
struct ControlState {
    paused: bool,
    cancelled: bool,
    observed: bool,
    injected: VecDeque<String>,
    on_cancel: CancelHooks,
    inbox_wakers: Vec<std::sync::Weak<dyn Fn() + Send + Sync>>,
}

/// Outcome returned when a controlled task polls its control handle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControlPoll {
    /// Whether cancellation was requested.
    pub cancelled: bool,
    /// Steering messages injected by `task_resume`.
    pub messages: Vec<String>,
}

impl TaskControl {
    /// Create a fresh running control handle.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cooperative pause (effective at the task's next checkpoint).
    pub fn pause(&self) {
        run_wakers(self.request_pause());
    }

    fn request_pause(&self) -> Vec<Arc<dyn Fn() + Send + Sync>> {
        let mut state = lock_unpoisoned(&self.inner.0);
        if !state.cancelled {
            state.paused = true;
            self.inner.1.notify_all();
        }
        control_wakers(&mut state)
    }

    /// Resume a paused task, optionally queuing a steering message.
    pub fn resume(&self, message: Option<String>) {
        run_wakers(self.request_resume(message));
    }

    fn request_resume(&self, message: Option<String>) -> Vec<Arc<dyn Fn() + Send + Sync>> {
        let mut state = lock_unpoisoned(&self.inner.0);
        state.paused = false;
        if let Some(text) = message
            && !text.trim().is_empty()
        {
            state.injected.push_back(text);
        }
        self.inner.1.notify_all();
        control_wakers(&mut state)
    }

    /// Register a one-shot cleanup hook invoked when this task is cancelled
    /// (or immediately if cancellation has already been requested).
    pub fn on_cancel(&self, hook: impl FnOnce() + Send + 'static) {
        let mut state = lock_unpoisoned(&self.inner.0);
        if state.cancelled {
            drop(state);
            drop(std::panic::catch_unwind(std::panic::AssertUnwindSafe(hook)));
            return;
        }
        state.on_cancel.push(Box::new(hook));
    }

    pub(crate) fn clear_cancel_hooks(&self) {
        let mut state = lock_unpoisoned(&self.inner.0);
        state.on_cancel.clear();
    }

    /// Request immediate cancellation, waking any parked checkpoint and
    /// running registered cancellation hooks.
    pub fn cancel(&self) {
        run_hooks(self.request_cancel());
    }

    fn request_cancel(&self) -> CancelHooks {
        let mut state = lock_unpoisoned(&self.inner.0);
        state.cancelled = true;
        state.paused = false;
        self.inner.1.notify_all();
        let hooks = std::mem::take(&mut state.on_cancel);
        let wakers = control_wakers(&mut state);
        let mut all: CancelHooks = wakers
            .into_iter()
            .map(|wake| Box::new(move || wake()) as Box<dyn FnOnce() + Send>)
            .collect();
        all.extend(hooks);
        all
    }

    /// Whether cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        lock_unpoisoned(&self.inner.0).cancelled
    }

    /// Distinguish a stop delivered to the agent loop from one requested
    /// after the loop had already produced its final answer.
    pub(crate) fn cancellation_observed(&self) -> bool {
        lock_unpoisoned(&self.inner.0).observed
    }

    pub(crate) fn observe_cancellation(&self) -> bool {
        let mut state = lock_unpoisoned(&self.inner.0);
        state.observed |= state.cancelled;
        state.cancelled
    }

    /// Checkpoint called by a controlled task: blocks while paused, then
    /// returns cancellation status and any injected steering messages.
    #[must_use]
    pub fn checkpoint(&self) -> ControlPoll {
        let mut state = lock_unpoisoned(&self.inner.0);
        while state.paused && !state.cancelled {
            state = wait_unpoisoned(&self.inner.1, state);
        }
        let messages = state.injected.drain(..).collect();
        state.observed |= state.cancelled;
        ControlPoll {
            cancelled: state.cancelled,
            messages,
        }
    }
}

fn run_wakers(wakers: Vec<Arc<dyn Fn() + Send + Sync>>) {
    for wake in wakers {
        wake();
    }
}

fn control_wakers(state: &mut ControlState) -> Vec<Arc<dyn Fn() + Send + Sync>> {
    let wakers: Vec<_> = state
        .inbox_wakers
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .collect();
    state.inbox_wakers.retain(|w| w.strong_count() != 0);
    wakers
}

/// One notification delivered to the owning agent's inbox.
#[derive(Clone, Debug)]
pub struct TaskNotification {
    /// Task and notification identities share the process allocator.
    pub task_id: AgentHandle,
    pub event_id: AgentHandle,
    /// Tool name that spawned the task.
    pub tool: String,
    /// State reported by this notification.
    pub status: TaskStatus,
    /// Payload or error text.
    pub text: String,
}

impl TaskNotification {
    /// Render a compact message for injection into the agent transcript.
    #[must_use]
    pub fn render(&self) -> String {
        format!(
            "[Task {} ({}) {} {}]\n{}",
            self.task_id,
            self.tool,
            self.status.as_str(),
            self.event_id,
            self.text
        )
    }
}

struct TaskRecord {
    id: AgentHandle,
    owner: AgentHandle,
    tool: String,
    terminal_event: Option<AgentHandle>,
    status: TaskStatus,
    output: Option<String>,
    output_bytes: usize,
    awaiting_waiter: bool,
    unread_quiet: bool,
    terminal_pending: bool,
    passive: bool,
    started: Instant,
    control: TaskControl,
}

impl TaskRecord {
    fn request_cancel(&mut self) -> CancelHooks {
        if self.status.is_terminal() || self.status == TaskStatus::Cancelling {
            return Vec::new();
        }
        self.status = TaskStatus::Cancelling;
        self.control.request_cancel()
    }

    fn snapshot(&self, include_output: bool) -> Value {
        let elapsed_ms = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let mut obj = json!({
            "task_id": self.id.to_string(),
            "owner_id": self.owner.to_string(),
            "tool": self.tool,
            "status": self.status.as_str(),
            "notify": self.terminal_event.is_some(),
            "elapsed_ms": elapsed_ms,
            "output_bytes": self.output_bytes,
            "output_available": self.output.is_some(),
            "output_status": if !self.status.is_terminal() { "pending" } else if self.output.is_some() { "available" } else { "limited" },
        });
        if include_output
            && let Some(output) = &self.output
            && let Value::Object(fields) = &mut obj
        {
            fields.insert("output".to_owned(), Value::String(output.clone()));
        }
        obj
    }
}

struct SupervisorState {
    closing: bool,
    unconfirmed_tasks: BTreeSet<AgentHandle>,
    tasks: BTreeMap<AgentHandle, TaskRecord>,
    inbox: VecDeque<TaskNotification>,
    waiter: Option<InboxWaiter>,
    delivering: bool,
    inflight_stream_count: usize,
    inflight_stream_bytes: usize,
}

struct InboxWaiter {
    sender: ResponseSender,
    cancellation: Cancellation,
    control: Option<TaskControl>,
    _wake: Arc<dyn Fn() + Send + Sync>,
    _abandon: Arc<dyn Fn() + Send + Sync>,
    token: Arc<()>,
    drain: bool,
}

/// Per-agent supervisor owning detached tasks and their completion inbox.
#[derive(Clone)]
pub struct TaskSupervisor {
    agent_id: Result<AgentHandle, String>,
    state: Arc<(Mutex<SupervisorState>, Condvar)>,
}

impl Default for TaskSupervisor {
    fn default() -> Self {
        Self::new()
    }
}

/// Result returned by [`TaskSupervisor::drain_inbox`] and [`TaskSupervisor::wait_inbox`].
#[derive(Clone, Debug)]
pub struct InboxBatch {
    /// Whether the supervisor has no remaining active `notify` tasks.
    pub done: bool,
    /// Number of active (non-terminal) `notify` tasks currently tracked.
    pub pending_notify: usize,
    /// Rendered notification messages ready for the agent transcript.
    pub messages: Vec<String>,
}

impl TaskSupervisor {
    /// Create an empty task supervisor.
    #[must_use]
    pub fn new() -> Self {
        Self {
            agent_id: AgentHandle::allocate(HandleKind::Agent),
            state: Arc::new((
                Mutex::new(SupervisorState {
                    closing: false,
                    unconfirmed_tasks: BTreeSet::new(),
                    tasks: BTreeMap::new(),
                    inbox: VecDeque::new(),
                    waiter: None,
                    delivering: false,
                    inflight_stream_count: 0,
                    inflight_stream_bytes: 0,
                }),
                Condvar::new(),
            )),
        }
    }

    /// Stable across clones, distinct for each child. An exhausted supervisor
    /// refuses admission instead of aliasing an earlier session.
    pub fn agent_id(&self) -> Result<AgentHandle, String> {
        self.agent_id.clone()
    }

    /// Spawn a detached background closure tracked under a fresh `task_id`.
    ///
    /// When the closure finishes, its result is recorded on the task and, if
    /// `notify` is `true`, pushed onto the owning agent's inbox.
    pub fn spawn_detached<F, O>(
        &self,
        tool: impl Into<String>,
        notify: bool,
        work: F,
    ) -> Result<AgentHandle, String>
    where
        F: FnOnce(TaskControl) -> O + Send + 'static,
        O: Into<TaskOutcome>,
    {
        self.spawn_detached_with_id(tool, notify, move |_id, control| work(control))
    }

    /// Spawn a detached background closure that also receives its own assigned
    /// `task_id` (useful for long-lived listeners emitting streaming events via
    /// [`Self::push_event`]).
    pub fn spawn_detached_with_id<F, O>(
        &self,
        tool: impl Into<String>,
        notify: bool,
        work: F,
    ) -> Result<AgentHandle, String>
    where
        F: FnOnce(AgentHandle, TaskControl) -> O + Send + 'static,
        O: Into<TaskOutcome>,
    {
        let (task_id, _) =
            self.spawn_tracked_with_id(tool, notify, move |id, control| work(id, control).into())?;
        Ok(task_id)
    }

    /// Spawn a detached closure and return both its `task_id` and completion
    /// waiter handle (used by `submit_batch` when waiting on parallel calls).
    pub(crate) fn spawn_tracked<F>(
        &self,
        tool: impl Into<String>,
        notify: bool,
        awaiting_waiter: bool,
        work: F,
    ) -> Result<TrackedTask, String>
    where
        F: FnOnce(TaskControl) -> TaskOutcome + Send + 'static,
    {
        self.spawn_tracked_inner(tool, notify, awaiting_waiter, move |_id, control| {
            work(control)
        })
    }

    pub(crate) fn spawn_tracked_with_id<F>(
        &self,
        tool: impl Into<String>,
        notify: bool,
        work: F,
    ) -> Result<TrackedTask, String>
    where
        F: FnOnce(AgentHandle, TaskControl) -> TaskOutcome + Send + 'static,
    {
        self.spawn_tracked_inner(tool, notify, false, work)
    }

    /// Start a listener which can emit events but does not hold final synthesis open.
    pub(crate) fn spawn_passive_tracked_with_id<F>(
        &self,
        tool: impl Into<String>,
        notify: bool,
        work: F,
    ) -> Result<TrackedTask, String>
    where
        F: FnOnce(AgentHandle, TaskControl) -> TaskOutcome + Send + 'static,
    {
        self.spawn_tracked_inner_classified(tool, notify, false, true, work)
    }

    fn spawn_tracked_inner<F>(
        &self,
        tool: impl Into<String>,
        notify: bool,
        awaiting_waiter: bool,
        work: F,
    ) -> Result<TrackedTask, String>
    where
        F: FnOnce(AgentHandle, TaskControl) -> TaskOutcome + Send + 'static,
    {
        self.spawn_tracked_inner_classified(tool, notify, awaiting_waiter, false, work)
    }

    fn spawn_tracked_inner_classified<F>(
        &self,
        tool: impl Into<String>,
        notify: bool,
        awaiting_waiter: bool,
        passive: bool,
        work: F,
    ) -> Result<TrackedTask, String>
    where
        F: FnOnce(AgentHandle, TaskControl) -> TaskOutcome + Send + 'static,
    {
        let (task_id, control, done_signal) =
            self.reserve_tracked(tool, notify, awaiting_waiter, passive)?;
        let supervisor = self.clone();
        let done_for_thread = Arc::clone(&done_signal);
        let worker = thread::Builder::new().spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                work(task_id, control.clone())
            }))
            .unwrap_or_else(|_| TaskOutcome::ShutdownUnconfirmed("task panicked".to_owned()));
            supervisor.complete_reserved(
                task_id,
                &control,
                &done_for_thread,
                awaiting_waiter,
                outcome,
            );
        });
        if let Err(error) = worker {
            self.discard_reserved(task_id);
            return Err(format!("failed to start task: {error}"));
        }
        Ok((task_id, done_signal))
    }

    pub(crate) fn reserve_tracked(
        &self,
        tool: impl Into<String>,
        notify: bool,
        awaiting_waiter: bool,
        passive: bool,
    ) -> Result<(AgentHandle, TaskControl, DoneSignal), String> {
        let owner = self.agent_id()?;
        let task_id = AgentHandle::allocate(HandleKind::Task)?;
        // Reserve the terminal notification before starting any work, even
        // if subsequent progress messages exhaust the remaining index space.
        let terminal_event = notify
            .then(|| AgentHandle::allocate(HandleKind::Event))
            .transpose()?;
        let tool_name = tool.into();
        if tool_name.len() > MAX_TOOL_NAME_BYTES {
            return Err("task tool name exceeds limit".to_owned());
        }
        let control = TaskControl::new();
        let done_signal = Arc::new((Mutex::new(None), Condvar::new(), Mutex::new(None)));

        {
            let mut state = lock_unpoisoned(&self.state.0);
            if state.closing {
                return Err("agent session is shutting down".to_owned());
            }
            // Keep one slot for a submitted status call, so quiet results can
            // still be consumed when all ordinary task slots are protected.
            let limit = if tool_name == "task_status" {
                MAX_TASKS
            } else {
                MAX_TASKS - 1
            };
            retire_tasks(&mut state, limit - 1);
            if state.tasks.len() >= limit {
                return Err("task capacity reached; consume pending results first".to_owned());
            }
            state.tasks.insert(
                task_id,
                TaskRecord {
                    id: task_id,
                    owner,
                    tool: tool_name,
                    terminal_event,
                    status: TaskStatus::Running,
                    output: None,
                    output_bytes: 0,
                    awaiting_waiter,
                    unread_quiet: !notify && !awaiting_waiter,
                    terminal_pending: false,
                    passive,
                    started: Instant::now(),
                    control: control.clone(),
                },
            );
        }

        Ok((task_id, control, done_signal))
    }

    pub(crate) fn discard_reserved(&self, task_id: AgentHandle) {
        lock_unpoisoned(&self.state.0).tasks.remove(&task_id);
        self.state.1.notify_all();
    }

    pub(crate) fn complete_reserved(
        &self,
        task_id: AgentHandle,
        control: &TaskControl,
        done_signal: &DoneSignal,
        awaiting_waiter: bool,
        outcome: TaskOutcome,
    ) {
        let unconfirmed = matches!(&outcome, TaskOutcome::ShutdownUnconfirmed(_));
        let (status, text) = match outcome {
            TaskOutcome::Cancelled if control.is_cancelled() => {
                (TaskStatus::Cancelled, "task cancelled".to_owned())
            }
            TaskOutcome::Cancelled => (
                TaskStatus::Failed,
                "error: unsolicited cancellation".to_owned(),
            ),
            TaskOutcome::Completed(text) => (TaskStatus::Completed, text),
            TaskOutcome::Failed(err) | TaskOutcome::ShutdownUnconfirmed(err) => {
                (TaskStatus::Failed, format!("error: {err}"))
            }
        };
        self.finish_task(task_id, status, &text, unconfirmed);
        if awaiting_waiter {
            *lock_unpoisoned(&done_signal.2) = Some(text);
        }
        let mut finished = lock_unpoisoned(&done_signal.0);
        *finished = Some(status);
        done_signal.1.notify_all();
    }

    /// Push a streaming event notification for a running `notify` task (such as
    /// an inbound HTTP request, TCP connection, or mesh call) onto the owning
    /// agent's inbox and wake any parked `wait_inbox`.
    pub fn push_event(&self, task_id: AgentHandle, text: impl Into<String>) -> Result<(), String> {
        let mut state = lock_unpoisoned(&self.state.0);
        let record = state
            .tasks
            .get(&task_id)
            .ok_or_else(|| format!("unknown task '{task_id}'"))?;
        if record.terminal_event.is_none() || record.status != TaskStatus::Running {
            return Ok(());
        }
        let text = text.into();
        let stream_count = state
            .inbox
            .iter()
            .filter(|note| !note.status.is_terminal())
            .count();
        let stream_bytes: usize = state
            .inbox
            .iter()
            .filter(|note| !note.status.is_terminal())
            .map(|note| note.text.len())
            .sum();
        if stream_count + state.inflight_stream_count >= MAX_STREAM_EVENTS
            || text.len()
                > MAX_STREAM_BYTES.saturating_sub(stream_bytes + state.inflight_stream_bytes)
        {
            return Err("task streaming inbox capacity reached".to_owned());
        }
        let note = TaskNotification {
            event_id: AgentHandle::allocate(HandleKind::Event)?,
            task_id,
            tool: record.tool.clone(),
            status: TaskStatus::Running,
            text,
        };
        state.inbox.push_back(note);
        self.state.1.notify_all();
        drop(state);
        self.wake_hosted_inbox();
        Ok(())
    }

    fn finish_task(&self, task_id: AgentHandle, status: TaskStatus, text: &str, unconfirmed: bool) {
        let mut state = lock_unpoisoned(&self.state.0);
        if unconfirmed {
            state.unconfirmed_tasks.insert(task_id);
        }
        let Some(record) = state.tasks.get_mut(&task_id) else {
            return;
        };
        if record.status.is_terminal() {
            return;
        }
        record.status = status;
        record.output_bytes = text.len();
        record.output = (text.len() <= MAX_RETAINED_OUTPUT_BYTES).then(|| text.to_owned());
        record.control.clear_cancel_hooks();
        if let Some(event_id) = record.terminal_event {
            record.terminal_pending = true;
            let note = TaskNotification {
                event_id,
                task_id,
                tool: record.tool.clone(),
                status,
                text: String::new(),
            };
            state.inbox.push_back(note);
        }
        trim_outputs(&mut state);
        self.state.1.notify_all();
        drop(state);
        self.wake_hosted_inbox();
    }

    /// Wait until `task_id` reaches a terminal state and return its output text.
    /// Removes any matching completion notification from the inbox so the caller
    /// does not receive the same result twice.
    #[must_use]
    pub(crate) fn wait_task(&self, task_id: AgentHandle, done_signal: &DoneSignal) -> String {
        let mut finished = lock_unpoisoned(&done_signal.0);
        while finished.is_none() {
            finished = wait_unpoisoned(&done_signal.1, finished);
        }
        drop(finished);

        let mut state = lock_unpoisoned(&self.state.0);
        state.inbox.retain(|note| note.task_id != task_id);
        if let Some(record) = state.tasks.get_mut(&task_id) {
            record.awaiting_waiter = false;
            record.terminal_pending = false;
        }
        lock_unpoisoned(&done_signal.2).take().unwrap_or_default()
    }

    /// Snapshot one task or all tasks as JSON.
    #[must_use]
    pub fn status_json(&self, task_id: Option<&str>) -> Result<Value, String> {
        let mut state = lock_unpoisoned(&self.state.0);
        if let Some(id) = task_id {
            let Some(record) = state.tasks.get_mut(&parse_task(id)?) else {
                return Err(format!("unknown task '{id}'"));
            };
            let snapshot = record.snapshot(true);
            if record.status.is_terminal() {
                record.unread_quiet = false;
            }
            trim_outputs(&mut state);
            return Ok(snapshot);
        }
        let tasks: Vec<Value> = state
            .tasks
            .values()
            .map(|record| record.snapshot(false))
            .collect();
        Ok(json!({ "agent_id": self.agent_id()?.to_string(), "tasks": tasks }))
    }

    /// Request pause on a tracked task.
    ///
    /// # Errors
    ///
    /// Returns an error if `task_id` is unknown or already terminal.
    pub fn pause_task(&self, task_id: &str) -> Result<Value, String> {
        let mut state = lock_unpoisoned(&self.state.0);
        let Some(record) = state.tasks.get_mut(&parse_task(task_id)?) else {
            return Err(format!("unknown task '{task_id}'"));
        };
        if record.status.is_terminal() || record.status == TaskStatus::Cancelling {
            return Err(format!(
                "task '{task_id}' is already {}",
                record.status.as_str()
            ));
        }
        record.status = TaskStatus::Paused;
        let wakers = record.control.request_pause();
        let snapshot = record.snapshot(true);
        drop(state);
        run_wakers(wakers);
        Ok(snapshot)
    }

    /// Resume a paused task, optionally injecting a steering message.
    ///
    /// # Errors
    ///
    /// Returns an error if `task_id` is unknown or already terminal.
    pub fn resume_task(&self, task_id: &str, message: Option<String>) -> Result<Value, String> {
        let mut state = lock_unpoisoned(&self.state.0);
        let Some(record) = state.tasks.get_mut(&parse_task(task_id)?) else {
            return Err(format!("unknown task '{task_id}'"));
        };
        if record.status.is_terminal() || record.status == TaskStatus::Cancelling {
            return Err(format!(
                "task '{task_id}' is already {}",
                record.status.as_str()
            ));
        }
        record.status = TaskStatus::Running;
        let wakers = record.control.request_resume(message);
        let snapshot = record.snapshot(true);
        drop(state);
        run_wakers(wakers);
        Ok(snapshot)
    }

    /// Request cancellation. Only the worker's terminal outcome settles the task.
    pub fn cancel_task(&self, task_id: &str) -> Result<Value, String> {
        let (snapshot, hooks) = {
            let mut state = lock_unpoisoned(&self.state.0);
            let record = state
                .tasks
                .get_mut(&parse_task(task_id)?)
                .ok_or_else(|| format!("unknown task '{task_id}'"))?;
            let hooks = record.request_cancel();
            (record.snapshot(true), hooks)
        };
        run_hooks(hooks);
        Ok(snapshot)
    }

    /// Tear down this session, including quiet workers. Preserve any unconfirmed
    /// records in the cancelling state if the grace period expires.
    pub fn cancel_all(&self) {
        if !self.shutdown(std::time::Duration::from_secs(5)) {
            eprintln!("agent shutdown left unconfirmed tasks");
        }
    }

    /// Close admission and signal all workers before running hooks outside the
    /// supervisor lock. The timeout applies to waiting for worker outcomes.
    #[must_use]
    pub fn shutdown(&self, timeout: std::time::Duration) -> bool {
        let hooks = {
            let mut state = lock_unpoisoned(&self.state.0);
            state.closing = true;
            state
                .tasks
                .values_mut()
                .flat_map(TaskRecord::request_cancel)
                .collect()
        };
        self.wake_hosted_inbox();
        run_hooks(hooks);
        self.wait_for_idle(timeout) && lock_unpoisoned(&self.state.0).unconfirmed_tasks.is_empty()
    }

    pub(crate) fn confirm_unconfirmed(&self, task_id: AgentHandle) -> bool {
        let removed = lock_unpoisoned(&self.state.0)
            .unconfirmed_tasks
            .remove(&task_id);
        if removed {
            self.state.1.notify_all();
        }
        removed
    }

    pub(crate) fn is_shutdown_confirmed(&self) -> bool {
        let state = lock_unpoisoned(&self.state.0);
        state.closing
            && state.unconfirmed_tasks.is_empty()
            && state
                .tasks
                .values()
                .all(|record| record.status.is_terminal())
    }

    /// Wait for terminal outcomes, including quiet tasks. A timeout does not
    /// change a pending request into a confirmed cancellation.
    #[must_use]
    pub fn wait_for_idle(&self, timeout: std::time::Duration) -> bool {
        let state = lock_unpoisoned(&self.state.0);
        let (state, _) = self
            .state
            .1
            .wait_timeout_while(state, timeout, |state| {
                state
                    .tasks
                    .values()
                    .any(|record| !record.status.is_terminal())
            })
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state
            .tasks
            .values()
            .all(|record| record.status.is_terminal())
    }

    /// Non-blocking drain of all queued inbox notifications.
    #[must_use]
    pub fn drain_inbox(&self) -> InboxBatch {
        self.drain_inbox_mode(false)
    }

    pub(crate) fn drain_hosted_inbox(&self) -> InboxBatch {
        self.drain_inbox_mode(true)
    }

    fn drain_inbox_mode(&self, hosted: bool) -> InboxBatch {
        let mut state = lock_unpoisoned(&self.state.0);
        let messages = drain_messages(&mut state);
        let pending_notify = if hosted {
            count_hosted_notify(&state)
        } else {
            count_active_notify(&state)
        };
        InboxBatch {
            done: pending_notify == 0 && messages.is_empty(),
            pending_notify,
            messages,
        }
    }

    /// Block until at least one inbox notification arrives or no active
    /// `notify` tasks remain (or `parent_control` requests cancellation).
    #[must_use]
    pub fn wait_inbox(&self, parent_control: Option<&TaskControl>) -> InboxBatch {
        let mut state = lock_unpoisoned(&self.state.0);
        loop {
            if !state.inbox.is_empty() {
                let messages = drain_messages(&mut state);
                let pending_notify = count_active_notify(&state);
                return InboxBatch {
                    done: false,
                    pending_notify,
                    messages,
                };
            }
            if parent_control.is_some_and(TaskControl::is_cancelled) {
                return InboxBatch {
                    done: true,
                    pending_notify: 0,
                    messages: Vec::new(),
                };
            }
            let pending_notify = count_active_notify(&state);
            if pending_notify == 0 {
                return InboxBatch {
                    done: true,
                    pending_notify: 0,
                    messages: Vec::new(),
                };
            }
            if parent_control.is_some() {
                let (next_state, _) = match self
                    .state
                    .1
                    .wait_timeout(state, std::time::Duration::from_millis(50))
                {
                    Ok(pair) => pair,
                    Err(poisoned) => poisoned.into_inner(),
                };
                state = next_state;
            } else {
                state = wait_unpoisoned(&self.state.1, state);
            }
        }
    }

    /// Retain a hosted response until the supervisor or parent control changes.
    pub(crate) fn register_hosted_inbox(
        &self,
        sender: ResponseSender,
        cancellation: Cancellation,
        control: Option<TaskControl>,
        drain: bool,
    ) -> Result<(), String> {
        let weak = Arc::downgrade(&self.state);
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            if let Some(state) = weak.upgrade() {
                deliver_hosted_inbox(&state);
            }
        });
        let token = Arc::new(());
        let lease_token = Arc::downgrade(&token);
        let weak = Arc::downgrade(&self.state);
        let abandon: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            if let Some(state) = weak.upgrade() {
                let mut state = lock_unpoisoned(&state.0);
                let matching = state
                    .waiter
                    .as_ref()
                    .is_some_and(|w| lease_token.ptr_eq(&Arc::downgrade(&w.token)));
                let waiter = if matching { state.waiter.take() } else { None };
                drop(state);
                drop(waiter);
            }
        });
        let weak_abandon = Arc::downgrade(&abandon);
        let mut state = lock_unpoisoned(&self.state.0);
        if state.waiter.is_some() {
            return Err("inbox wait already registered".to_owned());
        }
        sender
            .set_resource_lease("hosted-inbox", 0, move || {
                if let Some(abandon) = weak_abandon.upgrade() {
                    abandon();
                }
                Ok(())
            })
            .map_err(|e| e.to_string())?;
        if let Some(control) = &control {
            let mut ctl = lock_unpoisoned(&control.inner.0);
            ctl.inbox_wakers.retain(|w| w.strong_count() != 0);
            ctl.inbox_wakers.push(Arc::downgrade(&wake));
        }
        let cancellation_subscription = cancellation.clone();
        state.waiter = Some(InboxWaiter {
            sender,
            cancellation,
            control,
            _wake: wake,
            _abandon: abandon.clone(),
            token,
            drain,
        });
        drop(state);
        cancellation_subscription.on_receive_abandoned(&abandon);
        self.wake_hosted_inbox();
        Ok(())
    }

    fn wake_hosted_inbox(&self) {
        deliver_hosted_inbox(&self.state);
    }
}

fn deliver_hosted_inbox(shared: &Arc<(Mutex<SupervisorState>, Condvar)>) {
    loop {
        let mut state = lock_unpoisoned(&shared.0);
        if state.delivering {
            return;
        }
        let Some(waiter) = state.waiter.as_ref() else {
            return;
        };
        if waiter.cancellation.is_cancelled() {
            let waiter = state.waiter.take();
            drop(state);
            drop(waiter);
            return;
        }
        let mut cancelled = false;
        let mut control_messages = Vec::new();
        if let Some(control) = &waiter.control {
            let mut ctl = lock_unpoisoned(&control.inner.0);
            if ctl.paused && !ctl.cancelled && !state.closing {
                return;
            }
            cancelled = ctl.cancelled;
            ctl.observed |= cancelled;
            if !cancelled {
                control_messages.extend(ctl.injected.drain(..));
            }
        }
        let pending = count_hosted_notify(&state);
        if !waiter.drain
            && !cancelled
            && !state.closing
            && control_messages.is_empty()
            && state.inbox.is_empty()
            && pending != 0
        {
            return;
        }
        let notes = if cancelled {
            VecDeque::new()
        } else {
            std::mem::take(&mut state.inbox)
        };
        let stream_count = notes
            .iter()
            .filter(|note| !note.status.is_terminal())
            .count();
        let stream_bytes: usize = notes
            .iter()
            .filter(|note| !note.status.is_terminal())
            .map(|note| note.text.len())
            .sum();
        state.inflight_stream_count += stream_count;
        state.inflight_stream_bytes += stream_bytes;
        let mut messages = control_messages.clone();
        for note in &notes {
            let mut note = note.clone();
            if note.status.is_terminal()
                && let Some(record) = state.tasks.get(&note.task_id)
            {
                note.text = record.output.clone().unwrap_or_else(|| {
                format!(
                    "[output unavailable: {} original bytes; retained output capacity exceeded]",
                    record.output_bytes
                )
            });
            }
            messages.push(note.render());
        }
        let done = messages.is_empty() && (cancelled || state.closing || pending == 0);
        let Some(waiter) = state.waiter.take() else {
            return;
        };
        state.delivering = true;
        drop(state);
        let text = if waiter.drain {
            json!({"cancelled": cancelled, "pending_notify": pending, "messages": messages})
                .to_string()
        } else {
            json!({"done": done, "cancelled": cancelled, "pending_notify": pending, "messages": messages}).to_string()
        };
        let delivered = waiter.sender.item(Valor::Textus(text)).is_ok();
        if delivered {
            drop(waiter.sender.done());
        }
        let mut state = lock_unpoisoned(&shared.0);
        state.inflight_stream_count -= stream_count;
        state.inflight_stream_bytes -= stream_bytes;
        if delivered {
            for note in &notes {
                if note.status.is_terminal()
                    && let Some(record) = state.tasks.get_mut(&note.task_id)
                {
                    record.terminal_pending = false;
                }
            }
        } else {
            for note in notes.into_iter().rev() {
                state.inbox.push_front(note);
            }
            if let Some(control) = &waiter.control {
                let mut ctl = lock_unpoisoned(&control.inner.0);
                for message in control_messages.into_iter().rev() {
                    ctl.injected.push_front(message);
                }
            }
        }
        drop(state);
        drop(waiter);
        let mut state = lock_unpoisoned(&shared.0);
        state.delivering = false;
        let retry = state.waiter.is_some();
        drop(state);
        if !retry {
            return;
        }
    }
}

// Pending identities cannot be retired, even when their payload was limited.
fn protected(record: &TaskRecord) -> bool {
    !record.status.is_terminal()
        || record.awaiting_waiter
        || record.unread_quiet
        || record.terminal_pending
}

fn retire_tasks(state: &mut SupervisorState, target: usize) {
    while state.tasks.len() > target {
        let candidate = state
            .tasks
            .iter()
            .find_map(|(id, record)| (!protected(record)).then_some(*id));
        let Some(id) = candidate else { break };
        state.tasks.remove(&id);
    }
}

fn trim_outputs(state: &mut SupervisorState) {
    let mut bytes: usize = state
        .tasks
        .values()
        .filter_map(|record| record.output.as_ref())
        .map(String::len)
        .sum();
    while bytes > MAX_RETAINED_OUTPUT_BYTES {
        let candidate = state
            .tasks
            .iter()
            .find_map(|(id, record)| record.output.is_some().then_some(*id));
        let Some(id) = candidate else { break };
        if let Some(output) = state
            .tasks
            .get_mut(&id)
            .and_then(|record| record.output.take())
        {
            bytes -= output.len();
        }
    }
}

fn drain_messages(state: &mut SupervisorState) -> Vec<String> {
    let mut messages = Vec::with_capacity(state.inbox.len());
    while let Some(mut note) = state.inbox.pop_front() {
        if note.status.is_terminal()
            && let Some(record) = state.tasks.get_mut(&note.task_id)
        {
            record.terminal_pending = false;
            note.text = record.output.clone().unwrap_or_else(|| {
                format!(
                    "[output unavailable: {} original bytes; retained output capacity exceeded]",
                    record.output_bytes
                )
            });
        }
        messages.push(note.render());
    }
    messages
}

fn count_active_notify(state: &SupervisorState) -> usize {
    state
        .tasks
        .values()
        .filter(|record| record.terminal_event.is_some() && !record.status.is_terminal())
        .count()
}

fn count_hosted_notify(state: &SupervisorState) -> usize {
    state
        .tasks
        .values()
        .filter(|record| {
            record.terminal_event.is_some() && !record.passive && !record.status.is_terminal()
        })
        .count()
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn wait_unpoisoned<'a, T>(
    cvar: &Condvar,
    guard: std::sync::MutexGuard<'a, T>,
) -> std::sync::MutexGuard<'a, T> {
    match cvar.wait(guard) {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Register the four task lifecycle tools (`task_status`, `task_pause`,
/// `task_resume`, `task_cancel`) against `dispatch`'s own [`TaskSupervisor`].
pub fn register_task_tools(dispatch: &CliDispatch) {
    register_task_tools_filtered(dispatch, None);
}

/// Register only the task lifecycle tools admitted by `allowed_tools` (or all
/// four when `allowed_tools` is `None`).
pub fn register_task_tools_filtered(dispatch: &CliDispatch, allowed_tools: Option<&[String]>) {
    let tasks = dispatch.tasks().clone();
    let allow =
        |name: &str| allowed_tools.is_none_or(|names| names.iter().any(|entry| entry == name));
    if allow("task_status") {
        dispatch.register_tool(Arc::new(TaskStatusTool {
            tasks: tasks.clone(),
        }));
    }
    if allow("task_pause") {
        dispatch.register_tool(Arc::new(TaskPauseTool {
            tasks: tasks.clone(),
        }));
    }
    if allow("task_resume") {
        dispatch.register_tool(Arc::new(TaskResumeTool {
            tasks: tasks.clone(),
        }));
    }
    if allow("task_cancel") {
        dispatch.register_tool(Arc::new(TaskCancelTool { tasks }));
    }
}

struct TaskStatusTool {
    tasks: TaskSupervisor,
}

impl AgentTool for TaskStatusTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "task_status".to_owned(),
            description: "List task summaries or supply task_id to retrieve an available result."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "task_id": { "type": "string" }
                }
            }),
            annotations: ToolAnnotations::read_only("Task Status"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let task_id = arguments
            .get("task_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty());
        let snapshot = self.tasks.status_json(task_id)?;
        serde_json::to_string_pretty(&snapshot).map_err(|err| err.to_string())
    }
}

struct TaskPauseTool {
    tasks: TaskSupervisor,
}

impl AgentTool for TaskPauseTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "task_pause".to_owned(),
            description: "Pause a task at its next checkpoint.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "task_id": { "type": "string" }
                },
                "required": ["task_id"]
            }),
            annotations: ToolAnnotations::read_only("Pause Task"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let Some(task_id) = arguments
            .get("task_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
        else {
            return Err("missing required argument: task_id".to_owned());
        };
        let snapshot = self.tasks.pause_task(task_id)?;
        serde_json::to_string_pretty(&snapshot).map_err(|err| err.to_string())
    }
}

struct TaskResumeTool {
    tasks: TaskSupervisor,
}

impl AgentTool for TaskResumeTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "task_resume".to_owned(),
            description: "Resume a paused task.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "task_id": { "type": "string" },
                    "steering_message": { "type": "string" }
                },
                "required": ["task_id"]
            }),
            annotations: ToolAnnotations::read_only("Resume Task"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let Some(task_id) = arguments
            .get("task_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
        else {
            return Err("missing required argument: task_id".to_owned());
        };
        let message = arguments
            .get("steering_message")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let snapshot = self.tasks.resume_task(task_id, message)?;
        serde_json::to_string_pretty(&snapshot).map_err(|err| err.to_string())
    }
}

struct TaskCancelTool {
    tasks: TaskSupervisor,
}

impl AgentTool for TaskCancelTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "task_cancel".to_owned(),
            description:
                "Request cancellation. Poll task_status until the worker confirms its outcome."
                    .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "task_id": { "type": "string" }
                },
                "required": ["task_id"]
            }),
            annotations: ToolAnnotations::read_only("Cancel Task"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let Some(task_id) = arguments
            .get("task_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
        else {
            return Err("missing required argument: task_id".to_owned());
        };
        let snapshot = self.tasks.cancel_task(task_id)?;
        serde_json::to_string_pretty(&snapshot).map_err(|err| err.to_string())
    }
}
