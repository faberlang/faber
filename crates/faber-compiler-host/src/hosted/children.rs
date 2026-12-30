//! Bounded cross-thread child admission; futures are built and polled only by
//! the driver owner. The queue carries specifications, never futures.
use super::driver::{HostedDriver, SessionHandle, SessionPoll};
use super::{HostedSession, SessionOutput};
use crate::subagent::{SubagentConfig, build_child_argv, register_hosted_subagent_tool};
use crate::tasks::{
    DoneSignal, TaskControl, TaskOutcome, TaskSupervisor, register_task_tools_filtered,
};
use crate::{AgentHandle, CliDispatch};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};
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
struct State {
    queue: VecDeque<ChildSpec>,
    cancellations: VecDeque<SessionHandle>,
    live: HashSet<SessionHandle>,
    unconfirmed: HashSet<AgentHandle>,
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
            self.finish_spec(spec, TaskOutcome::Cancelled, false);
        }
        for (handle, running) in std::mem::take(&mut self.active) {
            running.spec.control.cancel();
            driver.cancel(handle);
            let _ = running.dispatch.tasks().shutdown(Duration::ZERO);
            self.finish_spec(
                running.spec,
                TaskOutcome::ShutdownUnconfirmed("hosted child shutdown unconfirmed".into()),
                true,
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
        let session = factory(HostedChildStart {
            dispatch: child.clone(),
            argv,
            allowed_tools: spec.allowed_tools.clone(),
        });
        let session = match session {
            Ok(session) => session,
            Err(error) => {
                self.finish_spec(spec, TaskOutcome::Failed(error), false);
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
            Err(_) => self.finish_spec(
                spec,
                TaskOutcome::Failed("hosted driver capacity reached".into()),
                false,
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
            let outcome = child_outcome(&running, output);
            let unconfirmed = matches!(outcome, TaskOutcome::ShutdownUnconfirmed(_));
            self.finish_spec(running.spec, outcome, unconfirmed);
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
            let _ = running.dispatch.tasks().shutdown(Duration::ZERO);
            let reason = if removed {
                "child future dropped; backend shutdown unconfirmed"
            } else {
                "child future ownership lost; backend shutdown unconfirmed"
            };
            self.finish_spec(
                running.spec,
                TaskOutcome::ShutdownUnconfirmed(reason.into()),
                true,
            );
        }
        true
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
            state.outstanding -= 1;
        }
    }
    /// Release a retained slot after the embedding host has independently
    /// confirmed all backend teardown for this task. Repeated or unknown
    /// confirmations have no effect.
    pub fn confirm_teardown(&mut self, task: AgentHandle) -> bool {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !state.unconfirmed.remove(&task) {
            return false;
        }
        state.outstanding -= 1;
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
