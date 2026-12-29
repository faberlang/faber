//! Detached task supervisor, agent inbox, and cooperative task lifecycle tools.
//!
//! Every tool call submitted through `faber:compiler/tasks_submit` runs on a
//! detached worker thread (unordered — callers that require ordering submit in
//! separate turns). Tasks declare `notify: true` (wake the owning agent via its
//! inbox on completion/failure/pause) or `notify: false` (quiet until polled
//! via `task_status`).

use crate::{AgentTool, CliDispatch, ToolCtx};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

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
    injected: VecDeque<String>,
    on_cancel: Vec<Box<dyn FnOnce() + Send>>,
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
        let mut state = lock_unpoisoned(&self.inner.0);
        if !state.cancelled {
            state.paused = true;
            self.inner.1.notify_all();
        }
    }

    /// Resume a paused task, optionally queuing a steering message.
    pub fn resume(&self, message: Option<String>) {
        let mut state = lock_unpoisoned(&self.inner.0);
        state.paused = false;
        if let Some(text) = message
            && !text.trim().is_empty()
        {
            state.injected.push_back(text);
        }
        self.inner.1.notify_all();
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
        let hooks = {
            let mut state = lock_unpoisoned(&self.inner.0);
            state.cancelled = true;
            state.paused = false;
            self.inner.1.notify_all();
            std::mem::take(&mut state.on_cancel)
        };
        for hook in hooks {
            drop(std::panic::catch_unwind(std::panic::AssertUnwindSafe(hook)));
        }
    }

    /// Whether cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        lock_unpoisoned(&self.inner.0).cancelled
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
        ControlPoll {
            cancelled: state.cancelled,
            messages,
        }
    }
}

/// One notification delivered to the owning agent's inbox.
#[derive(Clone, Debug)]
pub struct TaskNotification {
    /// Task identifier (`t1`, `t2`, ...).
    pub task_id: String,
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
            "[Task {} ({}) {}]\n{}",
            self.task_id,
            self.tool,
            self.status.as_str(),
            self.text
        )
    }
}

struct TaskRecord {
    id: String,
    tool: String,
    notify: bool,
    status: TaskStatus,
    output: Option<String>,
    started: Instant,
    control: TaskControl,
}

impl TaskRecord {
    fn snapshot(&self) -> Value {
        let elapsed_ms = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let mut obj = json!({
            "task_id": self.id,
            "tool": self.tool,
            "status": self.status.as_str(),
            "notify": self.notify,
            "elapsed_ms": elapsed_ms,
        });
        if let Some(output) = &self.output
            && let Value::Object(fields) = &mut obj
        {
            fields.insert("output".to_owned(), Value::String(output.clone()));
        }
        obj
    }
}

struct SupervisorState {
    tasks: BTreeMap<String, TaskRecord>,
    inbox: VecDeque<TaskNotification>,
}

/// Per-agent supervisor owning detached tasks and their completion inbox.
#[derive(Clone)]
pub struct TaskSupervisor {
    next_id: Arc<AtomicU64>,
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
            next_id: Arc::new(AtomicU64::new(1)),
            state: Arc::new((
                Mutex::new(SupervisorState {
                    tasks: BTreeMap::new(),
                    inbox: VecDeque::new(),
                }),
                Condvar::new(),
            )),
        }
    }

    /// Spawn a detached background closure tracked under a fresh `task_id`.
    ///
    /// When the closure finishes, its result is recorded on the task and, if
    /// `notify` is `true`, pushed onto the owning agent's inbox.
    pub fn spawn_detached<F>(&self, tool: impl Into<String>, notify: bool, work: F) -> String
    where
        F: FnOnce(TaskControl) -> Result<String, String> + Send + 'static,
    {
        self.spawn_detached_with_id(tool, notify, move |_id, control| work(control))
    }

    /// Spawn a detached background closure that also receives its own assigned
    /// `task_id` (useful for long-lived listeners emitting streaming events via
    /// [`Self::push_event`]).
    pub fn spawn_detached_with_id<F>(
        &self,
        tool: impl Into<String>,
        notify: bool,
        work: F,
    ) -> String
    where
        F: FnOnce(String, TaskControl) -> Result<String, String> + Send + 'static,
    {
        let (task_id, _) = self.spawn_tracked_with_id(tool, notify, work);
        task_id
    }

    /// Spawn a detached closure and return both its `task_id` and completion
    /// waiter handle (used by `submit_batch` when waiting on parallel calls).
    pub(crate) fn spawn_tracked<F>(
        &self,
        tool: impl Into<String>,
        notify: bool,
        work: F,
    ) -> (String, Arc<(Mutex<bool>, Condvar)>)
    where
        F: FnOnce(TaskControl) -> Result<String, String> + Send + 'static,
    {
        self.spawn_tracked_with_id(tool, notify, move |_id, control| work(control))
    }

    pub(crate) fn spawn_tracked_with_id<F>(
        &self,
        tool: impl Into<String>,
        notify: bool,
        work: F,
    ) -> (String, Arc<(Mutex<bool>, Condvar)>)
    where
        F: FnOnce(String, TaskControl) -> Result<String, String> + Send + 'static,
    {
        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        let task_id = format!("t{seq}");
        let tool_name = tool.into();
        let control = TaskControl::new();
        let done_signal = Arc::new((Mutex::new(false), Condvar::new()));

        {
            let mut state = lock_unpoisoned(&self.state.0);
            state.tasks.insert(
                task_id.clone(),
                TaskRecord {
                    id: task_id.clone(),
                    tool: tool_name.clone(),
                    notify,
                    status: TaskStatus::Running,
                    output: None,
                    started: Instant::now(),
                    control: control.clone(),
                },
            );
        }

        let supervisor = self.clone();
        let id_for_thread = task_id.clone();
        let id_for_work = task_id.clone();
        let done_for_thread = Arc::clone(&done_signal);
        drop(thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                work(id_for_work, control.clone())
            }));
            let (status, text) = if control.is_cancelled() {
                (TaskStatus::Cancelled, "task cancelled".to_owned())
            } else {
                match outcome {
                    Ok(Ok(text)) => (TaskStatus::Completed, text),
                    Ok(Err(err)) => (TaskStatus::Failed, format!("error: {err}")),
                    Err(_) => (TaskStatus::Failed, "error: task panicked".to_owned()),
                }
            };
            supervisor.finish_task(&id_for_thread, status, text);
            let mut finished = lock_unpoisoned(&done_for_thread.0);
            *finished = true;
            done_for_thread.1.notify_all();
        }));

        (task_id, done_signal)
    }

    /// Push a streaming event notification for a running `notify` task (such as
    /// an inbound HTTP request, TCP connection, or mesh call) onto the owning
    /// agent's inbox and wake any parked `wait_inbox`.
    pub fn push_event(&self, task_id: &str, text: impl Into<String>) {
        let mut state = lock_unpoisoned(&self.state.0);
        let notification = state.tasks.get(task_id).and_then(|record| {
            if record.notify && !record.status.is_terminal() {
                Some(TaskNotification {
                    task_id: record.id.clone(),
                    tool: record.tool.clone(),
                    status: TaskStatus::Running,
                    text: text.into(),
                })
            } else {
                None
            }
        });
        if let Some(note) = notification {
            state.inbox.push_back(note);
            self.state.1.notify_all();
        }
    }

    fn finish_task(&self, task_id: &str, status: TaskStatus, text: String) {
        let mut state = lock_unpoisoned(&self.state.0);
        let notification = if let Some(record) = state.tasks.get_mut(task_id) {
            // Preserve Cancelled if task_cancel already transitioned the record.
            if record.status == TaskStatus::Cancelled {
                None
            } else {
                record.status = status;
                record.output = Some(text.clone());
                record.control.clear_cancel_hooks();
                if record.notify {
                    Some(TaskNotification {
                        task_id: record.id.clone(),
                        tool: record.tool.clone(),
                        status,
                        text,
                    })
                } else {
                    None
                }
            }
        } else {
            None
        };
        if let Some(note) = notification {
            state.inbox.push_back(note);
        }
        self.state.1.notify_all();
    }

    /// Wait until `task_id` reaches a terminal state and return its output text.
    /// Removes any matching completion notification from the inbox so the caller
    /// does not receive the same result twice.
    #[must_use]
    pub fn wait_task(&self, task_id: &str, done_signal: &Arc<(Mutex<bool>, Condvar)>) -> String {
        let mut finished = lock_unpoisoned(&done_signal.0);
        while !*finished {
            finished = wait_unpoisoned(&done_signal.1, finished);
        }
        drop(finished);

        let mut state = lock_unpoisoned(&self.state.0);
        state.inbox.retain(|note| note.task_id != task_id);
        state
            .tasks
            .get(task_id)
            .and_then(|record| record.output.clone())
            .unwrap_or_default()
    }

    /// Snapshot one task or all tasks as JSON.
    #[must_use]
    pub fn status_json(&self, task_id: Option<&str>) -> Result<Value, String> {
        let state = lock_unpoisoned(&self.state.0);
        if let Some(id) = task_id {
            let Some(record) = state.tasks.get(id) else {
                return Err(format!("unknown task '{id}'"));
            };
            return Ok(record.snapshot());
        }
        let tasks: Vec<Value> = state.tasks.values().map(TaskRecord::snapshot).collect();
        Ok(json!({ "tasks": tasks }))
    }

    /// Request pause on a tracked task.
    ///
    /// # Errors
    ///
    /// Returns an error if `task_id` is unknown or already terminal.
    pub fn pause_task(&self, task_id: &str) -> Result<Value, String> {
        let mut state = lock_unpoisoned(&self.state.0);
        let Some(record) = state.tasks.get_mut(task_id) else {
            return Err(format!("unknown task '{task_id}'"));
        };
        if record.status.is_terminal() {
            return Err(format!(
                "task '{task_id}' is already {}",
                record.status.as_str()
            ));
        }
        record.status = TaskStatus::Paused;
        record.control.pause();
        Ok(record.snapshot())
    }

    /// Resume a paused task, optionally injecting a steering message.
    ///
    /// # Errors
    ///
    /// Returns an error if `task_id` is unknown or already terminal.
    pub fn resume_task(&self, task_id: &str, message: Option<String>) -> Result<Value, String> {
        let mut state = lock_unpoisoned(&self.state.0);
        let Some(record) = state.tasks.get_mut(task_id) else {
            return Err(format!("unknown task '{task_id}'"));
        };
        if record.status.is_terminal() {
            return Err(format!(
                "task '{task_id}' is already {}",
                record.status.as_str()
            ));
        }
        record.status = TaskStatus::Running;
        record.control.resume(message);
        Ok(record.snapshot())
    }

    /// Cancel a tracked task.
    ///
    /// # Errors
    ///
    /// Returns an error if `task_id` is unknown.
    pub fn cancel_task(&self, task_id: &str) -> Result<Value, String> {
        let (snapshot, to_cancel) = {
            let mut state = lock_unpoisoned(&self.state.0);
            let Some(record) = state.tasks.get_mut(task_id) else {
                return Err(format!("unknown task '{task_id}'"));
            };
            let mut notification = None;
            let mut control = None;
            if !record.status.is_terminal() {
                record.status = TaskStatus::Cancelled;
                record.output = Some("task cancelled".to_owned());
                control = Some(record.control.clone());
                if record.notify {
                    notification = Some(TaskNotification {
                        task_id: record.id.clone(),
                        tool: record.tool.clone(),
                        status: TaskStatus::Cancelled,
                        text: "task cancelled".to_owned(),
                    });
                }
            }
            let snapshot = record.snapshot();
            if let Some(note) = notification {
                state.inbox.push_back(note);
            }
            self.state.1.notify_all();
            (snapshot, control)
        };
        if let Some(control) = to_cancel {
            control.cancel();
        }
        Ok(snapshot)
    }

    /// Cancel every non-terminal task owned by this supervisor.
    pub fn cancel_all(&self) {
        let controls: Vec<TaskControl> = {
            let mut state = lock_unpoisoned(&self.state.0);
            let mut out = Vec::new();
            for record in state.tasks.values_mut() {
                if !record.status.is_terminal() {
                    record.status = TaskStatus::Cancelled;
                    record.output = Some("task cancelled".to_owned());
                    out.push(record.control.clone());
                }
            }
            self.state.1.notify_all();
            out
        };
        for control in controls {
            control.cancel();
        }
    }

    /// Non-blocking drain of all queued inbox notifications.
    #[must_use]
    pub fn drain_inbox(&self) -> InboxBatch {
        let mut state = lock_unpoisoned(&self.state.0);
        let messages: Vec<String> = state.inbox.drain(..).map(|note| note.render()).collect();
        let pending_notify = count_active_notify(&state);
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
                let messages: Vec<String> =
                    state.inbox.drain(..).map(|note| note.render()).collect();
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
}

fn count_active_notify(state: &SupervisorState) -> usize {
    state
        .tasks
        .values()
        .filter(|record| record.notify && !record.status.is_terminal())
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
            description: "Inspect status and output of one detached task by task_id, or list all tasks in this session."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "task_id": { "type": "string", "description": "Optional task_id (omit to list all tasks)" }
                },
                "required": []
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
            description: "Cooperatively pause a running detached task (such as a sub-agent) at its next checkpoint."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "task_id": { "type": "string", "description": "Task identifier to pause" }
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
            description: "Resume a paused detached task, optionally injecting a steering message."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "task_id": { "type": "string", "description": "Task identifier to resume" },
                    "message": { "type": "string", "description": "Optional message injected into a resumed sub-agent" }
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
            .get("message")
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
            description: "Cancel a running or paused detached task.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "task_id": { "type": "string", "description": "Task identifier to cancel" }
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
