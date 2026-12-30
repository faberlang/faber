//! Bounded cross-thread child admission; futures are built and polled only by
//! the driver owner. The queue carries specifications, never futures.
use super::completion::Correlation;
use super::driver::{HostedDriver, SessionHandle, SessionPoll};
use super::{HostedSession, SessionOutput};
use crate::subagent::{SubagentConfig, build_child_argv, register_hosted_subagent_tool};
use crate::tasks::{
    DoneSignal, TaskControl, TaskOutcome, TaskSupervisor, register_task_tools_filtered,
};
use crate::{AgentHandle, CliDispatch};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

pub(crate) struct ChildSpec {
    pub parent: CliDispatch,
    pub child_tasks: TaskSupervisor,
    pub config: SubagentConfig,
    pub control: TaskControl,
    pub child_read_only: bool,
    pub allowed_tools: Option<Vec<String>>,
    pub max_steps: i64,
    pub prompt: String,
    pub owner: TaskSupervisor,
    pub task_id: AgentHandle,
    pub done: DoneSignal,
    pub queue: HostedChildQueue,
}
/// Existing lifecycle handle for one in-flight backend operation owned by a child.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum BackendHandle {
    /// An admitted completion call tracked by its session-scoped [`Correlation`].
    Completion(Correlation),
    /// A hosted plugin invocation identified by its pool-local id.
    Plugin(u64),
    /// A child task tracked by its supervisor [`AgentHandle`].
    Task(AgentHandle),
}

struct TeardownRecord {
    owner: TaskSupervisor,
    attached: bool,
    awaiting: bool,
    confirmed: bool,
    tainted: bool,
    tasks_confirmed: bool,
    in_flight: HashSet<BackendHandle>,
    child_tasks: TaskSupervisor,
}
impl TeardownRecord {
    fn is_ready_to_confirm(&self) -> bool {
        self.attached
            && self.awaiting
            && !self.confirmed
            && !self.tainted
            && self.tasks_confirmed
            && self.in_flight.is_empty()
    }

    fn needs_task_check(&self) -> bool {
        self.attached
            && self.awaiting
            && !self.confirmed
            && !self.tainted
            && !self.tasks_confirmed
            && self.in_flight.is_empty()
    }
}

fn confirm_if_tasks_ready(
    shared: &Shared,
    task_id: AgentHandle,
    check_tasks: TaskSupervisor,
) -> bool {
    if !check_tasks.is_shutdown_confirmed() {
        return false;
    }
    let mut state = shared
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(record) = state.teardown.get_mut(&task_id) else {
        return false;
    };
    record.tasks_confirmed = true;
    if record.is_ready_to_confirm() {
        record.confirmed = true;
        state.confirmed.push_back(task_id);
        true
    } else {
        false
    }
}

/// Cloneable per-child teardown capability keyed by the reserved task ID.
/// Tracks actual in-flight backend work separately from future cancellation.
#[derive(Clone)]
pub struct ChildTeardown {
    task_id: AgentHandle,
    shared: Weak<Shared>,
}
impl ChildTeardown {
    /// Reserved task identity owning this teardown record.
    #[must_use]
    pub const fn task_id(&self) -> AgentHandle {
        self.task_id
    }

    /// Opt this child into teardown tracking even if zero backends are started.
    /// Returns `false` if the child record is already closed or confirmed.
    pub fn attach(&self) -> bool {
        let Some(shared) = self.shared.upgrade() else {
            return false;
        };
        let (should_notify, check_tasks) = {
            let mut state = shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(record) = state.teardown.get_mut(&self.task_id) else {
                return false;
            };
            if record.confirmed {
                return false;
            }
            record.attached = true;
            if record.is_ready_to_confirm() {
                record.confirmed = true;
                state.confirmed.push_back(self.task_id);
                (true, None)
            } else if record.needs_task_check() {
                (false, Some(record.child_tasks.clone()))
            } else {
                (false, None)
            }
        };
        let notify = should_notify
            || check_tasks
                .is_some_and(|tasks| confirm_if_tasks_ready(&shared, self.task_id, tasks));
        if notify {
            (shared.notify)();
        }
        true
    }

    /// Record an in-flight backend handle for this child. Implicitly attaches
    /// teardown tracking. Returns `false` if duplicate, stale, or confirmed.
    pub fn track(&self, handle: BackendHandle) -> bool {
        let Some(shared) = self.shared.upgrade() else {
            return false;
        };
        let mut state = shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(record) = state.teardown.get_mut(&self.task_id) else {
            return false;
        };
        if record.confirmed {
            return false;
        }
        record.attached = true;
        record.in_flight.insert(handle)
    }

    /// Mark one tracked backend handle cleanly finished. Returns `false` for
    /// stale, unknown, or duplicate completions.
    pub fn complete(&self, handle: BackendHandle) -> bool {
        let Some(shared) = self.shared.upgrade() else {
            return false;
        };
        let (should_notify, check_tasks) = {
            let mut state = shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(record) = state.teardown.get_mut(&self.task_id) else {
                return false;
            };
            if record.confirmed || !record.in_flight.remove(&handle) {
                return false;
            }
            if record.is_ready_to_confirm() {
                record.confirmed = true;
                state.confirmed.push_back(self.task_id);
                (true, None)
            } else if record.needs_task_check() {
                (false, Some(record.child_tasks.clone()))
            } else {
                (false, None)
            }
        };
        let notify = should_notify
            || check_tasks
                .is_some_and(|tasks| confirm_if_tasks_ready(&shared, self.task_id, tasks));
        if notify {
            (shared.notify)();
        }
        true
    }

    /// Record that a tracked backend ended without confirmed cleanup. Blocks
    /// automatic confirmation until the owner explicitly calls `confirm_teardown`.
    /// Returns `false` for stale, unknown, or duplicate reports.
    pub fn fail_unconfirmed(&self, handle: BackendHandle) -> bool {
        let Some(shared) = self.shared.upgrade() else {
            return false;
        };
        let mut state = shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(record) = state.teardown.get_mut(&self.task_id) else {
            return false;
        };
        if record.confirmed || !record.in_flight.remove(&handle) {
            return false;
        }
        record.tainted = true;
        true
    }
}

struct State {
    queue: VecDeque<ChildSpec>,
    cancellations: VecDeque<SessionHandle>,
    live: HashSet<SessionHandle>,
    unconfirmed: HashSet<AgentHandle>,
    teardown: HashMap<AgentHandle, TeardownRecord>,
    confirmed: VecDeque<AgentHandle>,
    outstanding: usize,
    closed: bool,
}
struct Shared {
    state: Mutex<State>,
    capacity: usize,
    notify: Arc<dyn Fn() + Send + Sync>,
}
/// Cloneable admission capability shared with registered spawn plugins.
#[derive(Clone)]
pub struct HostedChildQueue {
    shared: Arc<Shared>,
}
/// Owner-thread scheduler. Every accepted child occupies one capacity slot
/// through terminal settlement, including queued and parked children.
pub struct HostedChildren {
    shared: Arc<Shared>,
    active: HashMap<SessionHandle, Running>,
}
/// Input to the owner-thread factory. The host wraps `dispatch` with its own
/// completion transport and uses `argv` to construct the generated future.
pub struct HostedChildStart {
    pub dispatch: CliDispatch,
    pub argv: Vec<String>,
    /// Parent-approved child tool names; `None` permits the filtered defaults.
    pub allowed_tools: Option<Vec<String>>,
    /// Owner-observable teardown handle keyed by this child's reserved task ID.
    pub teardown: ChildTeardown,
}
struct Running {
    spec: ChildSpec,
    dispatch: CliDispatch,
    stdout: Arc<Mutex<String>>,
    stderr: Arc<Mutex<String>>,
}
impl HostedChildren {
    /// Close admission and cancel all remaining work. Returned task IDs have
    /// unconfirmed backend teardown and must be reported by the owner.
    pub fn close(&mut self, driver: &mut HostedDriver) -> Vec<AgentHandle> {
        let queued = {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.closed = true;
            state.live.clear();
            state.cancellations.clear();
            std::mem::take(&mut state.queue)
        };
        for spec in queued {
            spec.control.cancel();
            self.finish_spec(spec, TaskOutcome::Cancelled, false);
        }
        for (handle, running) in std::mem::take(&mut self.active) {
            running.spec.control.cancel();
            driver.cancel(handle);
            let tasks_confirmed = running.dispatch.tasks().shutdown(Duration::ZERO);
            self.finish_unconfirmed(
                running.spec,
                TaskOutcome::ShutdownUnconfirmed("hosted child shutdown unconfirmed".into()),
                tasks_confirmed,
            );
        }
        self.shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .unconfirmed
            .iter()
            .copied()
            .collect()
    }
    pub fn new(
        capacity: usize,
        notify: impl Fn() + Send + Sync + 'static,
    ) -> (HostedChildQueue, Self) {
        assert!(capacity > 0);
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                queue: VecDeque::new(),
                cancellations: VecDeque::new(),
                live: HashSet::new(),
                unconfirmed: HashSet::new(),
                teardown: HashMap::new(),
                confirmed: VecDeque::new(),
                outstanding: 0,
                closed: false,
            }),
            capacity,
            notify: Arc::new(notify),
        });
        (
            HostedChildQueue {
                shared: shared.clone(),
            },
            Self {
                shared,
                active: HashMap::new(),
            },
        )
    }
    /// Admit one queued child, constructing its future on this owner thread.
    /// The factory must set the generated agent's hosted mode.
    pub fn admit_next(
        &mut self,
        driver: &mut HostedDriver,
        factory: impl FnOnce(HostedChildStart) -> Result<HostedSession, String>,
    ) -> bool {
        let spec = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .queue
            .pop_front();
        let Some(spec) = spec else {
            return false;
        };
        if spec.control.is_cancelled() {
            self.finish_spec(spec, TaskOutcome::Cancelled, false);
            return true;
        }
        let stdout = Arc::new(Mutex::new(String::new()));
        let stderr = Arc::new(Mutex::new(String::new()));
        let child = spec
            .parent
            .fork_with_tasks(
                spec.child_read_only,
                spec.allowed_tools.as_deref(),
                spec.control.clone(),
                stdout.clone(),
                stderr.clone(),
                spec.child_tasks.clone(),
            )
            .with_hosted_inbox();
        register_task_tools_filtered(&child, spec.allowed_tools.as_deref());
        if spec
            .allowed_tools
            .as_ref()
            .is_none_or(|names| names.iter().any(|name| name == "spawn_agent"))
        {
            register_hosted_subagent_tool(&child, spec.config.next_depth(), spec.queue.clone());
        }
        let argv = build_child_argv(
            &spec.config,
            spec.child_read_only,
            spec.max_steps,
            spec.prompt.clone(),
        );
        let teardown = ChildTeardown {
            task_id: spec.task_id,
            shared: Arc::downgrade(&self.shared),
        };
        self.shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .teardown
            .insert(
                spec.task_id,
                TeardownRecord {
                    owner: spec.owner.clone(),
                    attached: false,
                    awaiting: false,
                    confirmed: false,
                    tainted: false,
                    tasks_confirmed: false,
                    in_flight: HashSet::new(),
                    child_tasks: spec.child_tasks.clone(),
                },
            );
        let session = factory(HostedChildStart {
            dispatch: child.clone(),
            argv,
            allowed_tools: spec.allowed_tools.clone(),
            teardown,
        });
        let session = match session {
            Ok(session) => session,
            Err(error) => {
                self.finish_after_start_error(spec, &child, TaskOutcome::Failed(error));
                return true;
            }
        };
        match driver.admit(session) {
            Ok(handle) => {
                self.shared
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .live
                    .insert(handle);
                let shared = Arc::downgrade(&self.shared);
                spec.control.on_cancel(move || {
                    if let Some(shared) = shared.upgrade() {
                        let mut state = shared
                            .state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if !state.closed && state.live.contains(&handle) {
                            state.cancellations.push_back(handle);
                            drop(state);
                            (shared.notify)();
                        }
                    }
                });
                self.active.insert(
                    handle,
                    Running {
                        spec,
                        dispatch: child,
                        stdout,
                        stderr,
                    },
                );
            }
            Err(_) => self.finish_after_start_error(
                spec,
                &child,
                TaskOutcome::Failed("hosted driver capacity reached".into()),
            ),
        }
        true
    }
    /// Poll once and settle child results before returning the driver's event.
    pub fn poll_next(&mut self, driver: &mut HostedDriver) -> Option<(SessionHandle, SessionPoll)> {
        let (handle, result) = driver.poll_next()?;
        if let SessionPoll::Complete(ref output) = result
            && let Some(running) = self.active.remove(&handle)
        {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.live.remove(&handle);
            state.cancellations.retain(|queued| *queued != handle);
            drop(state);
            let mut outcome = child_outcome(&running, output);
            let tasks_confirmed = !matches!(outcome, TaskOutcome::ShutdownUnconfirmed(_));
            let has_unresolved = {
                let mut state = self
                    .shared
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let unresolved = state
                    .teardown
                    .get(&running.spec.task_id)
                    .is_some_and(|record| !record.in_flight.is_empty() || record.tainted);
                if !unresolved && tasks_confirmed {
                    state.teardown.remove(&running.spec.task_id);
                }
                unresolved
            };
            if has_unresolved && tasks_confirmed {
                outcome =
                    TaskOutcome::ShutdownUnconfirmed("child backend teardown unconfirmed".into());
            }
            if has_unresolved || !tasks_confirmed {
                self.finish_unconfirmed(running.spec, outcome, tasks_confirmed);
            } else {
                self.finish_spec(running.spec, outcome, false);
            }
        }
        Some((handle, result))
    }
    /// Process one cancellation wake on the owner thread. Dropping a pending
    /// future cannot prove that its provider or other backend has stopped, so
    /// this settles as unconfirmed and retains the capacity reservation.
    /// Poll ready children first if they may acknowledge cancellation themselves.
    pub fn cancel_next(&mut self, driver: &mut HostedDriver) -> bool {
        let handle = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .cancellations
            .pop_front();
        let Some(handle) = handle else {
            return false;
        };
        self.shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .live
            .remove(&handle);
        if let Some(running) = self.active.remove(&handle) {
            let removed = driver.cancel(handle);
            let tasks_confirmed = running.dispatch.tasks().shutdown(Duration::ZERO);
            let reason = if removed {
                "child future dropped; backend shutdown unconfirmed"
            } else {
                "child future ownership lost; backend shutdown unconfirmed"
            };
            self.finish_unconfirmed(
                running.spec,
                TaskOutcome::ShutdownUnconfirmed(reason.into()),
                tasks_confirmed,
            );
        }
        true
    }
    fn finish_after_start_error(&self, spec: ChildSpec, child: &CliDispatch, outcome: TaskOutcome) {
        let attached = {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let attached = state
                .teardown
                .get(&spec.task_id)
                .is_some_and(|record| record.attached);
            if !attached {
                state.teardown.remove(&spec.task_id);
            }
            attached
        };
        if !attached {
            self.finish_spec(spec, outcome, false);
            return;
        }
        let tasks_confirmed = child.tasks().shutdown(Duration::ZERO);
        let unresolved = {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let unresolved = state
                .teardown
                .get(&spec.task_id)
                .is_some_and(|record| !record.in_flight.is_empty() || record.tainted);
            if !unresolved && tasks_confirmed {
                state.teardown.remove(&spec.task_id);
            }
            unresolved
        };
        if unresolved || !tasks_confirmed {
            self.finish_unconfirmed(
                spec,
                TaskOutcome::ShutdownUnconfirmed("child backend teardown unconfirmed".into()),
                tasks_confirmed,
            );
        } else {
            self.finish_spec(spec, outcome, false);
        }
    }
    fn finish_unconfirmed(&self, spec: ChildSpec, outcome: TaskOutcome, tasks_confirmed: bool) {
        let task_id = spec.task_id;
        spec.owner
            .complete_reserved(task_id, &spec.control, &spec.done, false, outcome);
        let should_notify = {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.unconfirmed.insert(task_id);
            if let Some(record) = state.teardown.get_mut(&task_id) {
                record.awaiting = true;
                record.tasks_confirmed = tasks_confirmed;
                if record.is_ready_to_confirm() {
                    record.confirmed = true;
                    state.confirmed.push_back(task_id);
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        if should_notify {
            (self.shared.notify)();
        }
    }
    fn finish_spec(&self, spec: ChildSpec, outcome: TaskOutcome, unconfirmed: bool) {
        spec.owner
            .complete_reserved(spec.task_id, &spec.control, &spec.done, false, outcome);
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if unconfirmed {
            state.unconfirmed.insert(spec.task_id);
        } else {
            state.teardown.remove(&spec.task_id);
            state.outstanding -= 1;
        }
    }
    /// Nonblocking drain of task IDs whose tracked backend teardown has
    /// completed cleanly. Capacity remains reserved until the owner passes
    /// each returned ID to [`Self::confirm_teardown`].
    pub fn drain_confirmed(&mut self) -> Vec<AgentHandle> {
        let pending_tasks: Vec<(AgentHandle, TaskSupervisor)> = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .teardown
            .iter()
            .filter_map(|(&task_id, record)| {
                record
                    .needs_task_check()
                    .then(|| (task_id, record.child_tasks.clone()))
            })
            .collect();
        let ready_tasks: Vec<AgentHandle> = pending_tasks
            .into_iter()
            .filter_map(|(task_id, tasks)| tasks.is_shutdown_confirmed().then_some(task_id))
            .collect();
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for task_id in ready_tasks {
            if let Some(record) = state.teardown.get_mut(&task_id) {
                record.tasks_confirmed = true;
                if record.is_ready_to_confirm() {
                    record.confirmed = true;
                    state.confirmed.push_back(task_id);
                }
            }
        }
        state.confirmed.drain(..).collect()
    }
    /// Release a retained slot after the embedding host has independently
    /// confirmed all backend teardown for this task. Repeated or unknown
    /// confirmations have no effect.
    pub fn confirm_teardown(&mut self, task: AgentHandle) -> bool {
        let owner = {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !state.unconfirmed.remove(&task) {
                return false;
            }
            let owner = state.teardown.remove(&task).map(|record| record.owner);
            state.confirmed.retain(|id| *id != task);
            state.outstanding -= 1;
            owner
        };
        if let Some(owner) = owner {
            owner.confirm_unconfirmed(task);
        }
        true
    }
}
impl HostedChildQueue {
    pub(crate) fn submit(&self, spec: ChildSpec) -> Result<(), String> {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.closed {
            return Err("hosted child scheduler is closed".into());
        }
        if state.outstanding >= self.shared.capacity {
            return Err("hosted child capacity reached".into());
        }
        state.outstanding += 1;
        state.queue.push_back(spec);
        drop(state);
        (self.shared.notify)();
        Ok(())
    }
}
impl Drop for HostedChildren {
    fn drop(&mut self) {
        let queued = {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.closed = true;
            std::mem::take(&mut state.queue)
        };
        for spec in queued {
            self.finish_spec(
                spec,
                TaskOutcome::Failed("hosted child scheduler closed before admission".into()),
                false,
            );
        }
        for (_, running) in std::mem::take(&mut self.active) {
            running.spec.control.cancel();
            self.finish_spec(
                running.spec,
                TaskOutcome::ShutdownUnconfirmed(
                    "hosted child scheduler dropped while child was active".into(),
                ),
                true,
            );
        }
    }
}
fn child_outcome(running: &Running, output: &SessionOutput) -> TaskOutcome {
    if !running.dispatch.tasks().shutdown(Duration::ZERO) {
        return TaskOutcome::ShutdownUnconfirmed("sub-agent shutdown unconfirmed".into());
    }
    if running.spec.control.cancellation_observed() && output.result == Ok(0) {
        return TaskOutcome::Cancelled;
    }
    let captured = running
        .stdout
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let errors = running
        .stderr
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    match &output.result {
        Ok(0) => TaskOutcome::Completed(format!("{}{}", captured, output.stdout).trim().to_owned()),
        Ok(code) => TaskOutcome::Failed(format!(
            "sub-agent exited with status {code}: {}{}",
            errors, output.stderr
        )),
        Err(error) => TaskOutcome::Failed(error.clone()),
    }
}

#[cfg(test)]
#[path = "children_test.rs"]
mod tests;
