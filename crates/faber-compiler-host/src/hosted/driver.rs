//! Wake-driven admission and polling for thread-affine hosted sessions.
use super::{HostedSession, SessionOutput};
use crate::{AgentHandle, HandleKind};
use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, Weak};
use std::task::{Context, Poll, Wake, Waker};

/// An opaque, four-byte tagged agent identity for one admission.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct SessionHandle(AgentHandle);

/// Admission failed because the driver is full or exhausted its identities.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmissionError {
    Capacity,
    HandleExhausted,
}

/// The result of polling a ready session.
pub enum SessionPoll {
    Pending,
    Complete(SessionOutput),
}

type Notify = dyn Fn() + Send + Sync;
#[derive(Default)]
struct Ready {
    active: HashSet<SessionHandle>,
    queued: HashSet<SessionHandle>,
    queue: VecDeque<SessionHandle>,
    poked: bool,
}
struct Shared {
    ready: Mutex<Ready>,
    notify: Arc<Notify>,
}
struct Signal {
    handle: SessionHandle,
    shared: Weak<Shared>,
}
impl Wake for Signal {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        let Some(shared) = self.shared.upgrade() else {
            return;
        };
        let poke = {
            let mut ready = shared
                .ready
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !ready.active.contains(&self.handle) || !ready.queued.insert(self.handle) {
                return;
            }
            ready.queue.push_back(self.handle);
            if ready.poked {
                false
            } else {
                ready.poked = true;
                true
            }
        };
        if poke {
            (shared.notify)();
        }
    }
}
struct Entry {
    session: HostedSession,
    signal: Arc<Signal>,
}

/// Owns and polls futures on its caller's thread. The notifier may run on any
/// thread and must enqueue a single generic poke. On each poke, call
/// `poll_next` exactly once; it schedules another poke if work remains. The
/// driver coalesces pokes even across cancellation and admission churn. A FIFO
/// queue gives a continuously ready session no priority over queued peers.
pub struct HostedDriver {
    capacity: usize,
    shared: Arc<Shared>,
    sessions: HashMap<SessionHandle, Entry>,
}
impl HostedDriver {
    pub fn new(capacity: usize, notify: impl Fn() + Send + Sync + 'static) -> Self {
        Self {
            capacity,
            shared: Arc::new(Shared {
                ready: Mutex::new(Ready::default()),
                notify: Arc::new(notify),
            }),
            sessions: HashMap::new(),
        }
    }
    pub fn admit(&mut self, session: HostedSession) -> Result<SessionHandle, AdmissionError> {
        if self.sessions.len() >= self.capacity {
            return Err(AdmissionError::Capacity);
        }
        let handle = SessionHandle(
            AgentHandle::allocate(HandleKind::Agent)
                .map_err(|_| AdmissionError::HandleExhausted)?,
        );
        let signal = Arc::new(Signal {
            handle,
            shared: Arc::downgrade(&self.shared),
        });
        self.shared
            .ready
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .active
            .insert(handle);
        self.sessions.insert(
            handle,
            Entry {
                session,
                signal: signal.clone(),
            },
        );
        signal.wake_by_ref();
        Ok(handle)
    }
    /// Acknowledge one poke and poll the next ready session, if any. A poke
    /// can be empty after cancellation; it must still be acknowledged.
    pub fn poll_next(&mut self) -> Option<(SessionHandle, SessionPoll)> {
        let (handle, poke) = {
            let mut ready = self
                .shared
                .ready
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            ready.poked = false;
            let handle = ready.queue.pop_front();
            if let Some(handle) = handle {
                ready.queued.remove(&handle);
            }
            let poke = !ready.queue.is_empty();
            if poke {
                ready.poked = true;
            }
            (handle, poke)
        };
        if poke {
            (self.shared.notify)();
        }
        let handle = handle?;
        let entry = self.sessions.get_mut(&handle)?;
        let waker = Waker::from(entry.signal.clone());
        let result = Pin::new(&mut entry.session).poll(&mut Context::from_waker(&waker));
        let result = match result {
            Poll::Pending => SessionPoll::Pending,
            Poll::Ready(output) => {
                self.remove(handle);
                SessionPoll::Complete(output)
            }
        };
        Some((handle, result))
    }
    fn remove(&mut self, handle: SessionHandle) -> bool {
        {
            let mut ready = self
                .shared
                .ready
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            ready.active.remove(&handle);
            if ready.queued.remove(&handle) {
                ready.queue.retain(|queued| *queued != handle);
            }
        }
        self.sessions.remove(&handle).is_some()
    }
    /// Cancel a live session, dropping its future in its dispatch scope.
    pub fn cancel(&mut self, handle: SessionHandle) -> bool {
        self.remove(handle)
    }
    pub fn len(&self) -> usize {
        self.sessions.len()
    }
    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }
}
