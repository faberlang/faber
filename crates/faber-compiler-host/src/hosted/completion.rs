//! Bounded in-process completion submissions over owned history capabilities.

use super::children::{BackendHandle, ChildTeardown};
use crate::catalog::Catalog;
use crate::history::{Content, ConversationView, HistoryRef, HistorySnapshot};
use crate::{AgentHandle, HandleKind};
use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex, Weak};

/// Upper bound for the credential-free model selector stored per call.
pub const MAX_MODEL_BYTES: usize = 1024;

/// Generation settings contain no transport or provider credentials.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GenerationSettings {
    pub model: String,
    pub max_tokens: Option<u64>,
    pub tools_enabled: bool,
}

/// Provider-neutral tool call returned by a completion.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Provider-neutral completion result.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CompletionReply {
    /// Validated provider message object when available; typed providers may omit it.
    pub raw_message: Option<String>,
    pub content: String,
    pub reasoning: String,
    pub finish_reason: String,
    pub tool_calls: Vec<ToolCall>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

/// Opaque correlation identifies a call within its owning session.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Correlation {
    session: AgentHandle,
    call: AgentHandle,
}
impl Correlation {
    pub(crate) const fn same_session(self, other: Self) -> bool {
        self.session.raw() == other.session.raw()
    }
}

/// Exactly one terminal result is delivered for each accepted call.
#[derive(Debug, Eq, PartialEq)]
pub enum Settlement {
    Completed(Result<CompletionReply, String>),
    Cancelled,
}

/// Receiver and cancellation capability for one accepted submission.
pub struct CompletionTicket {
    correlation: Correlation,
    receiver: Receiver<Settlement>,
}
impl CompletionTicket {
    #[must_use]
    pub const fn correlation(&self) -> Correlation {
        self.correlation
    }
    pub fn try_recv(&self) -> Result<Settlement, TryRecvError> {
        self.receiver.try_recv()
    }
    pub fn recv(self) -> Result<Settlement, mpsc::RecvError> {
        self.receiver.recv()
    }
}

struct Request {
    history: HistorySnapshot,
    catalog: Arc<Catalog>,
    settings: GenerationSettings,
}
struct Entry {
    request: Arc<Request>,
    admitted: bool,
    reply: Box<dyn FnOnce(Settlement) + Send>,
}
type Notify = dyn Fn(Correlation) + Send + Sync;
/// A non-owning cancellation capability for a submitted call.
pub struct CompletionCancellation {
    correlation: Correlation,
    state: Weak<Mutex<State>>,
    notify: Arc<Notify>,
}
impl CompletionCancellation {
    pub fn cancel(&self) -> bool {
        self.state.upgrade().is_some_and(|state| {
            settle(
                &state,
                self.correlation,
                Settlement::Cancelled,
                false,
                &self.notify,
            )
        })
    }
}
#[derive(Default)]
struct State {
    queue: VecDeque<Correlation>,
    entries: HashMap<Correlation, Entry>,
    teardown: Option<ChildTeardown>,
}

/// Bounded submissions for a single session. The view is the capability to
/// construct history; individual raw references cannot be attached to a call.
pub struct CompletionSession {
    id: AgentHandle,
    capacity: usize,
    view: Arc<Mutex<ConversationView>>,
    catalog: Arc<Catalog>,
    state: Arc<Mutex<State>>,
    notify: Arc<Notify>,
}
impl CompletionSession {
    /// `notify` runs after a settlement is sent and all session locks are
    /// released. It may run on a provider thread and must be nonblocking.
    pub fn new(
        view: ConversationView,
        catalog: Arc<Catalog>,
        capacity: usize,
        notify: impl Fn(Correlation) + Send + Sync + 'static,
    ) -> Result<Self, String> {
        Self::new_shared(Arc::new(Mutex::new(view)), catalog, capacity, notify)
    }
    /// Share a view with session-scoped read-only tools. Mutations must be
    /// coordinated by the owner of the session.
    pub fn new_shared(
        view: Arc<Mutex<ConversationView>>,
        catalog: Arc<Catalog>,
        capacity: usize,
        notify: impl Fn(Correlation) + Send + Sync + 'static,
    ) -> Result<Self, String> {
        Ok(Self {
            id: AgentHandle::allocate(HandleKind::Agent)?,
            capacity,
            view,
            catalog,
            state: Arc::default(),
            notify: Arc::new(notify),
        })
    }
    pub(crate) fn set_teardown(&mut self, teardown: ChildTeardown) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .teardown = Some(teardown);
    }
    /// Append to this session's owned view without accepting foreign references.
    pub fn append(&mut self, content: Content) -> Result<HistoryRef, String> {
        self.view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .append(content)
    }
    pub fn snapshot(&self) -> HistorySnapshot {
        self.view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .snapshot()
    }
    pub(crate) fn empty_view(&self) -> ConversationView {
        self.view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .empty_view()
    }
    pub fn fork_prefix(&self, len: usize) -> Result<ConversationView, String> {
        self.view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .fork_prefix(len)
    }
    pub fn replace_range(
        &mut self,
        range: std::ops::Range<usize>,
        summary: Content,
    ) -> Result<HistoryRef, String> {
        self.view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .replace_range(range, summary)
    }
    /// Keep only a prefix already owned by this session.
    pub fn retain_prefix(&mut self, len: usize) -> Result<(), String> {
        let mut view = self
            .view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *view = view.fork_prefix(len)?;
        Ok(())
    }
    /// Accept a call and retain its immutable snapshot until settlement.
    pub fn submit(&self, settings: GenerationSettings) -> Result<CompletionTicket, String> {
        let (reply, receiver) = mpsc::channel();
        let correlation = self.submit_callback(settings, move |settlement| {
            drop(reply.send(settlement));
        })?;
        Ok(CompletionTicket {
            correlation,
            receiver,
        })
    }

    /// Submit with a nonblocking one-shot settlement callback.
    pub fn submit_callback(
        &self,
        settings: GenerationSettings,
        reply: impl FnOnce(Settlement) + Send + 'static,
    ) -> Result<Correlation, String> {
        self.submit_snapshot_callback(self.snapshot(), settings, reply)
    }

    pub(crate) fn submit_snapshot_callback(
        &self,
        history: HistorySnapshot,
        settings: GenerationSettings,
        reply: impl FnOnce(Settlement) + Send + 'static,
    ) -> Result<Correlation, String> {
        if settings.model.len() > MAX_MODEL_BYTES {
            return Err("completion model selector too long".into());
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.entries.len() >= self.capacity {
            return Err("completion capacity exceeded".into());
        }
        let correlation = Correlation {
            session: self.id,
            call: AgentHandle::allocate(HandleKind::Event)?,
        };
        if let Some(teardown) = &state.teardown {
            teardown.track(BackendHandle::Completion(correlation));
        }
        state.entries.insert(
            correlation,
            Entry {
                request: Arc::new(Request {
                    history,
                    catalog: Arc::clone(&self.catalog),
                    settings,
                }),
                admitted: false,
                reply: Box::new(reply),
            },
        );
        state.queue.push_back(correlation);
        Ok(correlation)
    }
    /// Admit the next live call in FIFO order.
    pub fn admit_next(&self) -> Option<AdmittedCompletion> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let correlation = state.queue.pop_front()?;
        let entry = state.entries.get_mut(&correlation)?;
        entry.admitted = true;
        let teardown = state.teardown.clone();
        Some(AdmittedCompletion {
            correlation,
            state: Arc::downgrade(&self.state),
            notify: Arc::clone(&self.notify),
            teardown,
        })
    }
    pub fn cancellation(&self, correlation: Correlation) -> CompletionCancellation {
        CompletionCancellation {
            correlation,
            state: Arc::downgrade(&self.state),
            notify: Arc::clone(&self.notify),
        }
    }
    /// Cancel only a live call belonging to this session.
    pub fn cancel(&self, ticket: &CompletionTicket) -> bool {
        settle(
            &self.state,
            ticket.correlation,
            Settlement::Cancelled,
            false,
            &self.notify,
        )
    }
}
impl Drop for CompletionSession {
    fn drop(&mut self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.queue.clear();
        let teardown = state.teardown.clone();
        let entries: Vec<_> = state.entries.drain().collect();
        drop(state);
        for (correlation, entry) in entries {
            let was_admitted = entry.admitted;
            deliver(entry, Settlement::Cancelled);
            notify(&self.notify, correlation);
            if !was_admitted && let Some(teardown) = &teardown {
                teardown.complete(BackendHandle::Completion(correlation));
            }
        }
    }
}

/// A provider capability for one admitted call. Clones cannot settle twice.
#[derive(Clone)]
pub struct AdmittedCompletion {
    correlation: Correlation,
    state: Weak<Mutex<State>>,
    notify: Arc<Notify>,
    teardown: Option<ChildTeardown>,
}
impl AdmittedCompletion {
    pub(crate) fn backend_teardown(&self) -> Option<ChildTeardown> {
        self.teardown.clone()
    }
    /// Confirm that backend transport work for this completion has terminated.
    /// Repeated or untracked calls are no-ops.
    pub fn confirm_backend_complete(&self) -> bool {
        self.teardown
            .as_ref()
            .is_some_and(|teardown| teardown.complete(BackendHandle::Completion(self.correlation)))
    }
    /// Cancel this admitted call, if it is still live.
    pub fn cancel(&self) -> bool {
        self.state.upgrade().is_some_and(|state| {
            settle(
                &state,
                self.correlation,
                Settlement::Cancelled,
                true,
                &self.notify,
            )
        })
    }
    #[must_use]
    pub const fn correlation(&self) -> Correlation {
        self.correlation
    }
    /// Resolve a live snapshot without holding the session lock. A concurrent
    /// cancellation releases its hold; this callback retains its borrow.
    pub fn with_request<T>(
        &self,
        f: impl FnOnce(&HistorySnapshot, &Catalog, &GenerationSettings) -> T,
    ) -> Option<T> {
        let state = self.state.upgrade()?;
        let state = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = state.entries.get(&self.correlation)?;
        if !entry.admitted {
            return None;
        }
        let request = Arc::clone(&entry.request);
        drop(state);
        Some(f(&request.history, &request.catalog, &request.settings))
    }
    /// Return false when cancelled, already settled, or the session has gone.
    pub fn finish(&self, reply: Result<CompletionReply, String>) -> bool {
        self.state.upgrade().is_some_and(|state| {
            settle(
                &state,
                self.correlation,
                Settlement::Completed(reply),
                true,
                &self.notify,
            )
        })
    }
}

fn settle(
    state: &Mutex<State>,
    correlation: Correlation,
    settlement: Settlement,
    admitted_only: bool,
    notifier: &Arc<Notify>,
) -> bool {
    let mut state = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !state
        .entries
        .get(&correlation)
        .is_some_and(|entry| !admitted_only || entry.admitted)
    {
        return false;
    }
    let Some(entry) = state.entries.remove(&correlation) else {
        return false;
    };
    let un_admitted_teardown = (!entry.admitted).then(|| state.teardown.clone()).flatten();
    state.queue.retain(|queued| *queued != correlation);
    drop(state);
    deliver(entry, settlement);
    notify(notifier, correlation);
    if let Some(teardown) = un_admitted_teardown {
        teardown.complete(BackendHandle::Completion(correlation));
    }
    true
}

fn deliver(entry: Entry, settlement: Settlement) {
    let Entry { request, reply, .. } = entry;
    drop(request);
    drop(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || reply(settlement),
    )));
}

fn notify(notifier: &Arc<Notify>, correlation: Correlation) {
    drop(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || notifier(correlation),
    )));
}

#[cfg(test)]
#[path = "completion_test.rs"]
mod tests;
