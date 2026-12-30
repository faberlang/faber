//! In-process frame conversation types for expression `ad` and directional views.
//!
//! # Lifecycle (D8.3)
//!
//! A conversation completes when its producer sends a terminal (the handler
//! returned, failed, or observed a cancel) or the consumer ends it. At that
//! moment the single release point clears the handler-task hold token, the
//! cancellation lease and any host dispatch, and gives the router slot back;
//! the conversation handle lives on as a finished record whose unread frames
//! still read as its result. [`sermo_close`] closes early and reports an
//! `error` terminal.
//! The last caller-side handle ([`Sermo`], [`Meus`], [`Tuus`], a cursor) is
//! the safety net: `Drop` cancels and releases an abandoned conversation, and
//! any error it carried is lost.

use crate::{Instans, InstansPraecisio, Valor};
use std::collections::{BTreeMap, VecDeque};
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::task::{Context, Poll, Waker};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// ── Contract-authority re-export ────────────────────────────────────────────
// Single canonical definition lives at
// radix-runtime-contract/src/frame.rs (the compiler-side authority); the
// standalone package carries a committed copy under `crate::contract`.
pub use crate::contract::frame::FrameStatus;

/// Opaque frame record carried on a `Sermo` handle.
#[derive(Clone, Debug, PartialEq)]
pub struct Scrinium {
    pub id: String,
    pub parent_id: Option<String>,
    pub call: String,
    pub status: FrameStatus,
    pub data: Valor,
    pub created_ms: i64,
    pub from: Option<String>,
    pub trace: Option<Valor>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RuntimeResponseState {
    Pending,
    Generated,
}

#[derive(Debug)]
struct SermoInner {
    conversation_id: String,
    route: String,
    outgoing: Vec<Scrinium>,
    incoming: VecDeque<Scrinium>,
    runtime_response_state: RuntimeResponseState,
    incoming_drained: bool,
    /// Terminal `status` observed on the inbound direction (`done`, `error`, or `cancel`).
    incoming_terminal: Option<FrameStatus>,
    incoming_wake_epoch: u64,
    incoming_waiters: Vec<Waker>,
    runtime_cancellation: Option<Cancellation>,
    host_dispatch: Option<DispatchOverride>,
    /// Per-conversation tier-1 table (embedder/test seam); `None` reads the
    /// process-global table installed by [`install_static_routes`].
    static_routes: Option<&'static [StaticRoute]>,
    /// Conversation record (§2.7): the tier that answered, once dispatch ran.
    answering_tier: Option<AnsweringTier>,
    /// Conversation record (§2.7): the tier-1 handler task, held until the
    /// release point.
    handler_task: Option<HandlerTaskHeld>,
    detached: bool,
    meus_closed: bool,
    /// The producer's terminal once it sent one (D8.3 completion), with the
    /// text of an `error` terminal, which `close()` reports.
    producer_terminal: Option<(FrameStatus, Option<String>)>,
    lifecycle: Lifecycle,
}

/// A conversation-level marker that its static handler is still held.
#[derive(Debug, Clone, Copy)]
struct HandlerTaskHeld;

/// Where a conversation is in its D8.3 lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lifecycle {
    /// Holding its router slot.
    Open,
    /// Released: the task handle, lease and slot are gone.
    Released,
    /// Released by `close()`; a second `close()` reports `false`.
    Closed,
}

/// The router tier that answered one conversation (conversation record).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnsweringTier {
    /// Tier 1: a Faber `@ ad` handler from the static table.
    Static,
    /// Tier 2: an in-process runtime builtin (`runtime:echo`, `processus:exi`).
    Builtin,
    /// Tier 3: the installed (or per-conversation) host dispatch.
    Host,
    /// No tier answered; the conversation failed closed.
    None,
}

/// One tier-1 route: a Faber `@ ad` handler registered by generated code.
///
/// `start` runs synchronously on a handler-executor thread, converts the
/// opener, runs the handler, and answers through `responses`. `takes_opener` is
/// false for a handler with no parameters, which then starts when the
/// conversation opens instead of when its opener is set.
#[derive(Debug, Clone, Copy)]
pub struct StaticRoute {
    pub route: &'static str,
    pub takes_opener: bool,
    pub start: fn(SermoRequest, ResponseSender, Cancellation),
}

#[derive(Clone)]
struct DispatchOverride(Arc<dyn HostDispatch>);

impl std::fmt::Debug for DispatchOverride {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("DispatchOverride").finish()
    }
}

#[derive(Debug)]
struct SermoShared {
    state: Mutex<SermoInner>,
    incoming_changed: Condvar,
    /// One resource cleanup owned by the caller side of this conversation.
    /// The producer may finish before the caller releases the resource.
    resource_lease: Mutex<Option<ResourceLease>>,
    caller_closed: AtomicBool,
}

struct ResourceLease {
    kind: String,
    id: i64,
    cleanup: Option<Box<dyn FnOnce() -> Result<(), String> + Send + 'static>>,
}

impl std::fmt::Debug for ResourceLease {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResourceLease")
            .field("kind", &self.kind)
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl SermoShared {
    fn new(state: SermoInner) -> Self {
        Self {
            state: Mutex::new(state),
            incoming_changed: Condvar::new(),
            resource_lease: Mutex::new(None),
            caller_closed: AtomicBool::new(false),
        }
    }
}

/// In-flight `ad` conversation handle.
#[derive(Clone, Debug)]
pub struct Sermo {
    inner: Arc<SermoShared>,
    caller: Arc<CallerHandle>,
}

/// The caller's side of a conversation, shared by every caller handle
/// ([`Sermo`] clones, views, cursors). The producer holds the conversation
/// through its `ResponseSender`, not through this, so dropping the last
/// caller handle is the conversation's last reference (D8.3 safety net).
#[derive(Debug)]
struct CallerHandle {
    shared: Arc<SermoShared>,
}

impl Drop for CallerHandle {
    fn drop(&mut self) {
        self.shared.caller_closed.store(true, Ordering::SeqCst);
        {
            let mut inner = lock_sermo(&self.shared);
            if !inner.incoming_drained {
                if inner.producer_terminal.is_some() {
                    inner.incoming_terminal = Some(FrameStatus::Done);
                    inner.incoming_drained = true;
                } else {
                    record_incoming_terminal(&mut inner, FrameStatus::Cancel);
                }
            }
            inner.incoming.clear();
            release_conversation(&mut inner);
        }
        let _ = run_resource_cleanup(&self.shared);
    }
}

/// Caller-to-gateway live outbound half-stream view.
pub struct Meus<T> {
    inner: Arc<SermoShared>,
    _caller: Arc<CallerHandle>,
    _marker: PhantomData<T>,
}

/// Gateway-to-caller live inbound half-stream view.
pub struct Tuus<T> {
    inner: Arc<SermoShared>,
    caller: Arc<CallerHandle>,
    _marker: PhantomData<T>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameError {
    pub issue: &'static str,
    pub message: String,
    /// Failure kind word carried by a map-shaped error terminal, when present.
    pub kind: Option<String>,
    /// Failure path carried by a map-shaped error terminal, when present.
    pub path: Option<String>,
    #[cfg(feature = "leaf")]
    database: Option<Box<faber_leaf::db::DbFault>>,
}

impl FrameError {
    fn new(issue: &'static str, message: impl Into<String>) -> Self {
        Self {
            issue,
            message: message.into(),
            kind: None,
            path: None,
            #[cfg(feature = "leaf")]
            database: None,
        }
    }

    fn with_facts(
        issue: &'static str,
        message: impl Into<String>,
        kind: Option<String>,
        path: Option<String>,
    ) -> Self {
        Self {
            issue,
            message: message.into(),
            kind,
            path,
            #[cfg(feature = "leaf")]
            database: None,
        }
    }

    #[cfg(feature = "leaf")]
    fn with_database(
        issue: &'static str,
        message: impl Into<String>,
        fault: faber_leaf::db::DbFault,
    ) -> Self {
        Self {
            issue,
            message: message.into(),
            kind: Some(fault.kind.clone()),
            path: fault.source.clone(),
            database: Some(Box::new(fault)),
        }
    }

    /// Failure kind word carried by a structured error terminal, when present.
    #[must_use]
    pub fn fault_kind(&self) -> Option<&str> {
        self.kind.as_deref()
    }

    /// Failure path carried by a structured error terminal, when present.
    #[must_use]
    pub fn fault_path(&self) -> Option<&str> {
        self.path.as_deref()
    }

    /// Complete database fault facts when the error terminal carried the
    /// canonical DB1 record. Legacy I/O terminals remain kind/path only.
    #[cfg(feature = "leaf")]
    #[must_use]
    pub fn database_fault(&self) -> Option<&faber_leaf::db::DbFault> {
        self.database.as_deref()
    }
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for FrameError {}

#[derive(Clone, Debug)]
pub struct SermoRequest {
    pub conversation_id: String,
    pub route: String,
    pub opener: Valor,
    pub target: Option<&'static str>,
}

#[derive(Clone)]
pub struct Cancellation {
    cancelled: Arc<AtomicBool>,
    abandoned_receive: Arc<Mutex<AbandonedReceive>>,
    #[cfg(feature = "leaf")]
    pub(crate) timer: Arc<std::sync::Mutex<Option<crate::timer::Registration>>>,
    #[cfg(feature = "leaf")]
    pub(crate) wait_cancel: Arc<std::sync::Mutex<Option<crate::leaf_wait::CancelRegistration>>>,
}

#[derive(Default)]
struct AbandonedReceive {
    abandoned: bool,
    callback: Option<std::sync::Weak<dyn Fn() + Send + Sync>>,
}

impl std::fmt::Debug for Cancellation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cancellation")
            .field("cancelled", &self.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl Cancellation {
    /// Subscribe to abandonment of a pending receive. The caller retains the
    /// callback; the subscription itself does not extend its lifetime.
    pub fn on_receive_abandoned(&self, callback: &Arc<dyn Fn() + Send + Sync>) {
        let mut state = self
            .abandoned_receive
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if state.abandoned {
            drop(state);
            callback();
        } else {
            state.callback = Some(Arc::downgrade(callback));
        }
    }

    fn abandon_receive(&self) {
        let callback = {
            let mut state = self
                .abandoned_receive
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            state.abandoned = true;
            state
                .callback
                .take()
                .and_then(|callback| callback.upgrade())
        };
        if let Some(callback) = callback {
            callback();
        }
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        #[cfg(feature = "leaf")]
        crate::timer::notify_cancellation(self);
        #[cfg(feature = "leaf")]
        crate::leaf_wait::notify_cancellation(self);
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

#[derive(Debug)]
pub struct ResponseSender {
    lease: Arc<ResponseLease>,
}

#[derive(Debug)]
struct ResponseLease {
    shared: Arc<SermoShared>,
    live_senders: AtomicUsize,
    terminal_sent: Mutex<bool>,
    cancellation: Cancellation,
    #[cfg(test)]
    pause_item_after_prepare: AtomicBool,
    #[cfg(test)]
    item_prepared: AtomicBool,
    #[cfg(test)]
    resume_item: AtomicBool,
}

/// A dispatch selected while holding the conversation lock, but invoked only
/// after that lock has been released. Host implementations may answer inline.
enum RuntimeDispatch {
    Static(StaticRoute),
    Builtin,
    Host(Arc<dyn HostDispatch>),
    #[cfg(feature = "leaf")]
    Leaf,
    Reject(DispatchError),
}

/// The deferred half of runtime-response startup. Inline pure reads have
/// already queued their response under the held lock; all other dispatchers
/// are invoked after unlocking so a synchronous reply can safely acquire it.
struct DeferredRuntimeResponse {
    request: SermoRequest,
    responses: ResponseSender,
    cancellation: Cancellation,
    dispatch: Option<RuntimeDispatch>,
}

impl DeferredRuntimeResponse {
    fn start(self) {
        let Some(dispatch) = self.dispatch else {
            // Inline response already queued; dropping the initial lease here
            // is safe because the caller released the conversation lock first.
            return;
        };
        let result = match dispatch {
            RuntimeDispatch::Static(route) => {
                spawn_static_handler(
                    route,
                    self.request,
                    self.responses.clone(),
                    self.cancellation,
                );
                let shared = Arc::clone(&self.responses.lease.shared);
                let mut inner = lock_sermo(&shared);
                if inner.lifecycle == Lifecycle::Open {
                    inner.handler_task = Some(HandlerTaskHeld);
                }
                return;
            }
            RuntimeDispatch::Builtin => BuiltinRuntimeDispatch.start(
                self.request,
                self.responses.clone(),
                self.cancellation,
            ),
            RuntimeDispatch::Host(dispatch) => {
                dispatch.start(self.request, self.responses.clone(), self.cancellation)
            }
            #[cfg(feature = "leaf")]
            RuntimeDispatch::Leaf => crate::leaf::LeafDispatch.start(
                self.request,
                self.responses.clone(),
                self.cancellation,
            ),
            RuntimeDispatch::Reject(error) => Err(error),
        };
        if let Err(error) = result {
            self.responses.reject_start_error(error);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchError {
    pub issue: &'static str,
    pub message: String,
}

impl DispatchError {
    pub fn new(issue: &'static str, message: impl Into<String>) -> Self {
        Self {
            issue,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for DispatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for DispatchError {}

pub trait HostDispatch: Send + Sync {
    /// Start handling a conversation request.
    ///
    /// # Errors
    ///
    /// Returns `Err(DispatchError)` if the handler cannot be started (e.g.,
    /// the host dispatch is already installed).
    fn start(
        &self,
        request: SermoRequest,
        responses: ResponseSender,
        cancellation: Cancellation,
    ) -> Result<(), DispatchError>;
}

static HOST_DISPATCH: OnceLock<Arc<dyn HostDispatch>> = OnceLock::new();

thread_local! {
    static THREAD_HOST_DISPATCH: std::cell::RefCell<Option<Arc<dyn HostDispatch>>> =
        const { std::cell::RefCell::new(None) };
}

static STATIC_ROUTES: OnceLock<&'static [StaticRoute]> = OnceLock::new();

fn current_host_dispatch() -> Option<Arc<dyn HostDispatch>> {
    THREAD_HOST_DISPATCH
        .with(|slot| slot.borrow().clone())
        .or_else(|| HOST_DISPATCH.get().cloned())
}

/// Run `f` with `dispatch` installed as the active [`HostDispatch`] on the
/// current thread, taking precedence over [`install_host_dispatch`] without
/// affecting other threads. Restores the prior thread-local dispatch on return
/// or unwind.
pub fn with_thread_host_dispatch<T>(dispatch: Arc<dyn HostDispatch>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<dyn HostDispatch>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            THREAD_HOST_DISPATCH.with(|slot| {
                *slot.borrow_mut() = self.0.take();
            });
        }
    }
    let previous = THREAD_HOST_DISPATCH.with(|slot| slot.borrow_mut().replace(dispatch));
    let _restore = Restore(previous);
    f()
}

/// Install the program's tier-1 route table (generated entry prologue).
///
/// Independent of [`install_host_dispatch`]; the two may be installed in
/// either order.
///
/// # Errors
///
/// Returns `Err` if a static route table is already installed.
pub fn install_static_routes(routes: &'static [StaticRoute]) -> Result<(), DispatchError> {
    STATIC_ROUTES.set(routes).map_err(|_| {
        DispatchError::new(
            "frame_static_routes_already_installed",
            "static route table is already installed",
        )
    })
}

/// Install a global host dispatch handler.
///
/// # Errors
///
/// Returns `Err` if a host dispatch is already installed.
pub fn install_host_dispatch(dispatch: Arc<dyn HostDispatch>) -> Result<(), DispatchError> {
    HOST_DISPATCH.set(dispatch).map_err(|_| {
        DispatchError::new(
            "frame_host_dispatch_already_installed",
            "host dispatch is already installed",
        )
    })
}

impl ResponseSender {
    fn new(shared: Arc<SermoShared>, cancellation: Cancellation) -> Self {
        Self {
            lease: Arc::new(ResponseLease {
                shared,
                live_senders: AtomicUsize::new(1),
                terminal_sent: Mutex::new(false),
                cancellation,
                #[cfg(test)]
                pause_item_after_prepare: AtomicBool::new(false),
                #[cfg(test)]
                item_prepared: AtomicBool::new(false),
                #[cfg(test)]
                resume_item: AtomicBool::new(false),
            }),
        }
    }

    #[must_use]
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn is_cancelled(&self) -> bool {
        self.lease.cancellation.is_cancelled()
    }

    /// Attach one caller-owned cleanup to this response's conversation.
    ///
    /// The callback runs after the last caller handle drops, even when the
    /// producer already sent `done`. Replacing an existing hook is refused so
    /// one resource cannot silently overwrite another.
    pub fn set_resource_lease<F>(
        &self,
        kind: impl Into<String>,
        id: i64,
        cleanup: F,
    ) -> Result<(), DispatchError>
    where
        F: FnOnce() -> Result<(), String> + Send + 'static,
    {
        let mut slot = self
            .lease
            .shared
            .resource_lease
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.lease.shared.caller_closed.load(Ordering::SeqCst) {
            return Err(DispatchError::new(
                "frame_resource_caller_closed",
                "conversation caller has already closed",
            ));
        }
        if slot.is_some() {
            return Err(DispatchError::new(
                "frame_resource_lease_already_set",
                "conversation resource lease is already installed",
            ));
        }
        *slot = Some(ResourceLease {
            kind: kind.into(),
            id,
            cleanup: Some(Box::new(cleanup)),
        });
        Ok(())
    }

    /// Enqueue an item frame.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the sender is cancelled or a terminal frame was already sent.
    pub fn item(&self, data: Valor) -> Result<(), FrameError> {
        self.send(FrameStatus::Item, data)
    }

    /// Enqueue a byte frame.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the sender is cancelled or a terminal frame was already sent.
    pub fn byte(&self, bytes: Vec<u8>) -> Result<(), FrameError> {
        self.send(FrameStatus::Byte, Valor::Octeti(bytes))
    }

    /// Enqueue a done (success) terminal frame.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the sender is cancelled or a terminal frame was already sent.
    pub fn done(&self) -> Result<(), FrameError> {
        self.send(FrameStatus::Done, Valor::Nihil)
    }

    /// Enqueue an error terminal frame.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the sender is cancelled or a terminal frame was already sent.
    pub fn error(&self, message: impl Into<String>) -> Result<(), FrameError> {
        self.send(FrameStatus::Error, Valor::Textus(message.into()))
    }

    /// Enqueue an error terminal frame whose payload is exactly the leaf
    /// failure facts (`kind`, `path`). Platform text, route and source stay
    /// behind in the leaf.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the sender is cancelled or a terminal frame was already sent.
    pub fn error_with_facts(&self, kind: &str, path: &str) -> Result<(), FrameError> {
        self.send(FrameStatus::Error, error_facts_valor(kind, path))
    }

    /// Enqueue a cancel terminal frame.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the sender is cancelled or a terminal frame was already sent.
    pub fn cancel(&self) -> Result<(), FrameError> {
        self.send(FrameStatus::Cancel, Valor::Nihil)
    }

    /// Enqueue a frame with the given status and data.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the sender is cancelled (non-terminal frames are
    /// rejected after cancellation) or a terminal frame was already sent.
    pub fn send(&self, status: FrameStatus, data: Valor) -> Result<(), FrameError> {
        // Keep validation and enqueue under the same lock. In particular, a
        // content frame accepted before a terminal must be queued before it.
        let mut inner = lock_sermo(&self.lease.shared);
        let (status, data) = self.prepare_send(status, data)?;
        #[cfg(test)]
        self.pause_item_after_prepare(status);
        push_runtime_frame(&mut inner, status, data);
        self.lease.shared.incoming_changed.notify_all();
        Ok(())
    }

    #[cfg(test)]
    fn pause_item_after_prepare(&self, status: FrameStatus) {
        if status == FrameStatus::Item && self.lease.pause_item_after_prepare.load(Ordering::SeqCst)
        {
            self.lease.item_prepared.store(true, Ordering::SeqCst);
            while !self.lease.resume_item.load(Ordering::SeqCst) {
                thread::yield_now();
            }
        }
    }

    /// PERF: [`send`](Self::send) for a sermo lock the caller already holds.
    /// Bookkeeping is [`prepare_send`](Self::prepare_send), shared with
    /// `send`, so both paths enforce one terminal and the cancellation
    /// contract. Both paths take locks in the same order: sermo, then
    /// `terminal_sent`.
    ///
    /// # Errors
    ///
    /// Returns `Err` under the same conditions as [`send`](Self::send).
    fn send_held(
        &self,
        inner: &mut SermoInner,
        status: FrameStatus,
        data: Valor,
    ) -> Result<(), FrameError> {
        let (status, data) = self.prepare_send(status, data)?;
        push_runtime_frame(inner, status, data);
        self.lease.shared.incoming_changed.notify_all();
        Ok(())
    }

    /// PERF: [`send_held`](Self::send_held), dropping the frame when it is
    /// rejected: for the inline pure-read path a rejection means the
    /// conversation is already over and the frame has no reader.
    fn send_held_or_drop(&self, inner: &mut SermoInner, status: FrameStatus, data: Valor) {
        if self.send_held(inner, status, data).is_err() {
            // Rejected: the conversation is over; the frame has no reader.
        }
    }

    /// Cancellation and single-terminal bookkeeping shared by `send` (which
    /// locks the sermo itself) and `send_held` (whose caller holds it).
    /// Callers hold the sermo lock across this bookkeeping and the subsequent
    /// enqueue, so an accepted content frame cannot be overtaken by a terminal.
    fn prepare_send(
        &self,
        mut status: FrameStatus,
        mut data: Valor,
    ) -> Result<(FrameStatus, Valor), FrameError> {
        if self.is_cancelled() && !status.is_terminal() {
            return Err(FrameError::new(
                "frame_response_cancelled",
                "response sender cannot enqueue content after cancellation",
            ));
        }
        if self.is_cancelled() && status == FrameStatus::Done {
            status = FrameStatus::Cancel;
            data = Valor::Nihil;
        }
        let mut terminal_sent = self
            .lease
            .terminal_sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if status.is_terminal() {
            if *terminal_sent {
                return Err(FrameError::new(
                    "frame_response_terminal_already_sent",
                    "response sender already sent a terminal frame",
                ));
            }
            *terminal_sent = true;
        } else if *terminal_sent {
            return Err(FrameError::new(
                "frame_response_after_terminal",
                "response sender cannot enqueue content after a terminal frame",
            ));
        }
        Ok((status, data))
    }

    /// [`item`](Self::item), dropping the frame when the sender is cancelled or
    /// a terminal frame was already sent: nothing is listening for it.
    pub fn item_or_drop(&self, data: Valor) {
        if self.item(data).is_err() {
            // Rejected: the conversation is over; the frame has no reader.
        }
    }

    /// [`done`](Self::done), dropping the frame when the sender is cancelled or
    /// a terminal frame was already sent: the conversation is already over.
    pub fn done_or_drop(&self) {
        if self.done().is_err() {
            // Rejected: the conversation is over; the frame has no reader.
        }
    }

    /// [`error`](Self::error), dropping the frame when the sender is cancelled
    /// or a terminal frame was already sent: the conversation is already over.
    pub fn error_or_drop(&self, message: impl Into<String>) {
        if self.error(message).is_err() {
            // Rejected: the conversation is over; the frame has no reader.
        }
    }

    /// [`send`](Self::send), dropping the frame when the sender is cancelled or
    /// a terminal frame was already sent: nothing is listening for it.
    pub fn send_or_drop(&self, status: FrameStatus, data: Valor) {
        if self.send(status, data).is_err() {
            // Rejected: the conversation is over; the frame has no reader.
        }
    }

    /// Deliver the terminal rejection for a start error. Cancellation-aware:
    /// if the receiving side's drop has already recorded cancellation, a
    /// rejected start must leave terminal delivery to this sender's `Drop` so
    /// that exactly one terminal is observed: `Cancel`, never `Error` after it.
    ///
    /// The cancellation check and terminal push happen under the sermo lock,
    /// which is also held while cancellation is recorded. Thus cancellation
    /// cannot land between the check and the push.
    pub(crate) fn reject_start_error(&self, error: DispatchError) {
        let mut inner = lock_sermo(&self.lease.shared);
        let mut terminal_sent = self
            .lease
            .terminal_sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if *terminal_sent {
            return;
        }
        if self.lease.cancellation.is_cancelled() {
            // Cancellation was recorded by the dropped receive future: leave
            // `terminal_sent` untouched and let this sender's `Drop` record the
            // `Cancel` terminal — one atomic terminal, never `Error` after
            // `Cancel`.
            return;
        }
        *terminal_sent = true;
        push_runtime_frame(&mut inner, FrameStatus::Error, Valor::Textus(error.message));
        self.lease.shared.incoming_changed.notify_all();
    }
}

impl Clone for ResponseSender {
    fn clone(&self) -> Self {
        self.lease.live_senders.fetch_add(1, Ordering::SeqCst);
        Self {
            lease: Arc::clone(&self.lease),
        }
    }
}

impl Drop for ResponseSender {
    fn drop(&mut self) {
        if self.lease.live_senders.fetch_sub(1, Ordering::SeqCst) != 1 {
            return;
        }
        // A terminal sender can be dropped from a path that already holds
        // the sermo lock (for example, the inline pure-read dispatcher). Check
        // the common completed case without taking that lock. Release this
        // lock before acquiring the sermo lock below, preserving the global
        // sermo-then-terminal lock order when a terminal is still needed.
        {
            let terminal_sent = self
                .lease
                .terminal_sent
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if *terminal_sent {
                return;
            }
        }
        let mut inner = lock_sermo(&self.lease.shared);
        let mut terminal_sent = self
            .lease
            .terminal_sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if *terminal_sent {
            return;
        }
        *terminal_sent = true;
        if self.lease.cancellation.is_cancelled() {
            push_runtime_frame(&mut inner, FrameStatus::Cancel, Valor::Nihil);
        } else {
            push_runtime_frame(
                &mut inner,
                FrameStatus::Error,
                Valor::Textus("response producer dropped before terminal frame".to_owned()),
            );
        }
        self.lease.shared.incoming_changed.notify_all();
    }
}

impl<T> std::fmt::Debug for Meus<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Meus")
            .field("conversation_id", &lock_sermo(&self.inner).conversation_id)
            .finish_non_exhaustive()
    }
}

impl<T> std::fmt::Debug for Tuus<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tuus")
            .field("conversation_id", &lock_sermo(&self.inner).conversation_id)
            .finish_non_exhaustive()
    }
}

/// Generated Rust status enums implement this trait instead of emitting shim fns.
pub trait IntoFrameStatus {
    fn into_frame_status(self) -> FrameStatus;
}

impl IntoFrameStatus for FrameStatus {
    fn into_frame_status(self) -> FrameStatus {
        self
    }
}

/// Generated Rust `scrinium` structs implement this trait instead of emitting shim fns.
pub trait IntoScrinium {
    fn into_scrinium(self) -> Scrinium;
}

impl IntoScrinium for Scrinium {
    fn into_scrinium(self) -> Scrinium {
        self
    }
}

pub fn frame_status_from_user<T: IntoFrameStatus>(value: T) -> FrameStatus {
    value.into_frame_status()
}

pub fn scrinium_from_user<T: IntoScrinium>(frame: T) -> Scrinium {
    frame.into_scrinium()
}

pub fn next_frame_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    format!("frame-{}", NEXT.fetch_add(1, Ordering::Relaxed))
}

fn lock_sermo(shared: &SermoShared) -> MutexGuard<'_, SermoInner> {
    shared.state.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Sermo {
    #[must_use]
    pub fn conversation_id(&self) -> String {
        lock_sermo(&self.inner).conversation_id.clone()
    }

    #[must_use]
    pub fn route(&self) -> String {
        lock_sermo(&self.inner).route.clone()
    }

    #[must_use]
    pub fn incoming_drained(&self) -> bool {
        lock_sermo(&self.inner).incoming_drained
    }

    /// The router tier that answered, or `None` before dispatch started.
    #[must_use]
    pub fn answering_tier(&self) -> Option<AnsweringTier> {
        lock_sermo(&self.inner).answering_tier
    }

    /// Whether the conversation still holds its tier-1 handler token (it is
    /// cleared at the release point).
    #[must_use]
    pub fn handler_task_held(&self) -> bool {
        lock_sermo(&self.inner).handler_task.is_some()
    }

    /// Whether the conversation's release point has run (D8.3).
    #[must_use]
    pub fn released(&self) -> bool {
        lock_sermo(&self.inner).lifecycle != Lifecycle::Open
    }

    pub fn push_incoming(&mut self, frame: Scrinium) {
        let mut inner = lock_sermo(&self.inner);
        inner.runtime_response_state = RuntimeResponseState::Generated;
        if frame.status.is_terminal() {
            note_producer_terminal(&mut inner, frame.status, &frame.data);
        }
        inner.incoming.push_back(frame);
        wake_incoming(&mut inner);
        self.inner.incoming_changed.notify_all();
    }

    #[must_use]
    pub fn first_outgoing(&self) -> Option<Scrinium> {
        lock_sermo(&self.inner).outgoing.first().cloned()
    }
}

/// Set the opener on the request frame. A tier-1 route starts its handler
/// task here: the opener is final once set.
pub fn sermo_set_opener(sermo: &mut Sermo, data: Valor) {
    let mut inner = lock_sermo(&sermo.inner);
    if let Some(request) = inner.outgoing.first_mut()
        && request.status == FrameStatus::Request
    {
        request.data = data;
    }
    if static_route(&inner).is_some() {
        let deferred_response = start_runtime_response(&sermo.inner, &mut inner, None);
        drop(inner);
        if let Some(deferred_response) = deferred_response {
            deferred_response.start();
        }
    }
}

#[must_use]
pub fn sermo_open(route: &str) -> Sermo {
    let sermo = new_sermo(route);
    start_zero_opener_static_route(&sermo);
    sermo
}

/// A zero-parameter tier-1 handler has no opener to wait for: it starts when
/// the conversation opens.
fn start_zero_opener_static_route(sermo: &Sermo) {
    let mut inner = lock_sermo(&sermo.inner);
    if static_route(&inner).is_some_and(|route| !route.takes_opener) {
        let deferred_response = start_runtime_response(&sermo.inner, &mut inner, None);
        drop(inner);
        if let Some(deferred_response) = deferred_response {
            deferred_response.start();
        }
    }
}

fn new_sermo(route: &str) -> Sermo {
    let conversation_id = next_frame_id();
    LIVE_CONVERSATIONS.fetch_add(1, Ordering::SeqCst);
    let shared = Arc::new(SermoShared::new(SermoInner {
        conversation_id: conversation_id.clone(),
        route: route.to_owned(),
        outgoing: vec![Scrinium {
            id: conversation_id,
            parent_id: None,
            call: route.to_owned(),
            status: FrameStatus::Request,
            data: Valor::Nihil,
            created_ms: now_millis(),
            from: None,
            trace: None,
        }],
        incoming: VecDeque::new(),
        runtime_response_state: RuntimeResponseState::Pending,
        incoming_drained: false,
        incoming_terminal: None,
        incoming_wake_epoch: 0,
        incoming_waiters: Vec::new(),
        runtime_cancellation: None,
        host_dispatch: None,
        static_routes: None,
        answering_tier: None,
        handler_task: None,
        detached: false,
        meus_closed: false,
        producer_terminal: None,
        lifecycle: Lifecycle::Open,
    }));
    Sermo {
        caller: Arc::new(CallerHandle {
            shared: Arc::clone(&shared),
        }),
        inner: shared,
    }
}

/// Router slots held by conversations in this process that have not been
/// released (D8.3). Process-wide, so concurrent conversations all count.
static LIVE_CONVERSATIONS: AtomicUsize = AtomicUsize::new(0);

/// Conversations opened in this process and not yet released.
#[must_use]
pub fn live_conversations() -> usize {
    LIVE_CONVERSATIONS.load(Ordering::SeqCst)
}

/// Open a conversation against an explicit tier-1 table and optional host,
/// without touching the process-global installations (embedder/test seam).
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
#[must_use]
pub fn sermo_open_with_static_routes(
    route: &str,
    routes: &'static [StaticRoute],
    dispatch: Option<Arc<dyn HostDispatch>>,
) -> Sermo {
    let sermo = new_sermo(route);
    {
        let mut inner = lock_sermo(&sermo.inner);
        inner.static_routes = Some(routes);
        inner.host_dispatch = dispatch.map(DispatchOverride);
    }
    start_zero_opener_static_route(&sermo);
    sermo
}

/// Open a conversation with an explicit host dispatcher.
///
/// This constructor is intended for embedders and tests that need independent
/// hosts in one process. It does not mutate the process-global installation and
/// therefore avoids test races and cross-embedder coupling.
pub fn sermo_open_with_dispatch(route: &str, dispatch: Arc<dyn HostDispatch>) -> Sermo {
    let sermo = new_sermo(route);
    lock_sermo(&sermo.inner).host_dispatch = Some(DispatchOverride(dispatch));
    start_zero_opener_static_route(&sermo);
    sermo
}

#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
#[must_use]
pub fn test_response_sender(route: &str) -> (Sermo, ResponseSender, Cancellation) {
    let sermo = sermo_open(route);
    {
        let mut inner = lock_sermo(&sermo.inner);
        inner.runtime_response_state = RuntimeResponseState::Generated;
    }
    let cancellation = Cancellation {
        cancelled: Arc::new(AtomicBool::new(false)),
        abandoned_receive: Arc::new(Mutex::new(AbandonedReceive::default())),
        #[cfg(feature = "leaf")]
        timer: Arc::new(std::sync::Mutex::new(None)),
        #[cfg(feature = "leaf")]
        wait_cancel: Arc::new(std::sync::Mutex::new(None)),
    };
    let sender = ResponseSender::new(Arc::clone(&sermo.inner), cancellation.clone());
    (sermo, sender, cancellation)
}

#[must_use]
pub fn sermo_meus<T>(sermo: &Sermo) -> Meus<T> {
    Meus {
        inner: sermo.inner.clone(),
        _caller: Arc::clone(&sermo.caller),
        _marker: PhantomData,
    }
}

#[must_use]
pub fn sermo_tuus<T>(sermo: &Sermo) -> Tuus<T> {
    Tuus {
        inner: sermo.inner.clone(),
        caller: Arc::clone(&sermo.caller),
        _marker: PhantomData,
    }
}

/// Push a frame onto a Meus half-stream.
///
/// # Errors
///
/// Returns `Err` if the Meus half-stream is closed.
pub fn meus_sink<T>(meus: &Meus<T>, data: Valor) -> Result<(), FrameError> {
    let mut inner = lock_sermo(&meus.inner);
    if inner.meus_closed {
        return Err(FrameError::new(
            "frame_meus_half_stream_closed",
            "send half-stream is closed",
        ));
    }
    let conversation_id = inner.conversation_id.clone();
    let route = inner.route.clone();
    let echoed_data = if is_echo_builtin_route(&inner.route)
        && inner.answering_tier == Some(AnsweringTier::Builtin)
        && !inner.incoming_drained
    {
        Some(data.clone())
    } else {
        None
    };
    inner.outgoing.push(Scrinium {
        id: next_frame_id(),
        parent_id: Some(conversation_id.clone()),
        call: route.clone(),
        status: FrameStatus::Item,
        data,
        created_ms: now_millis(),
        from: None,
        trace: None,
    });
    if let Some(echoed_data) = echoed_data {
        let echoed = Scrinium {
            id: next_frame_id(),
            parent_id: Some(conversation_id),
            call: route,
            status: FrameStatus::Item,
            data: echoed_data,
            created_ms: now_millis(),
            from: Some("faber-runtime".into()),
            trace: None,
        };
        if let Some(done_pos) = inner
            .incoming
            .iter()
            .position(|frame| frame.status == FrameStatus::Done)
        {
            inner.incoming.insert(done_pos, echoed);
        } else {
            inner.incoming.push_back(echoed);
        }
        wake_incoming(&mut inner);
        meus.inner.incoming_changed.notify_all();
    }
    Ok(())
}

/// Flush pending frames on a Meus half-stream.
///
/// Frames are pushed eagerly by [`meus_sink`], so flushing an open stream is
/// an identity operation.
///
/// # Errors
///
/// Returns `Err` if the Meus half-stream is closed.
pub fn meus_flush<T>(meus: &Meus<T>) -> Result<(), FrameError> {
    let inner = lock_sermo(&meus.inner);
    if inner.meus_closed {
        return Err(FrameError::new(
            "frame_meus_half_stream_closed",
            "channel flush after closed send half",
        ));
    }
    Ok(())
}

#[must_use]
pub fn meus_fini<T>(meus: &Meus<T>) -> FrameStatus {
    let mut inner = lock_sermo(&meus.inner);
    if !inner.meus_closed {
        let conversation_id = inner.conversation_id.clone();
        let route = inner.route.clone();
        inner.outgoing.push(Scrinium {
            id: next_frame_id(),
            parent_id: Some(conversation_id),
            call: route,
            status: FrameStatus::Done,
            data: Valor::Nihil,
            created_ms: now_millis(),
            from: None,
            trace: None,
        });
        inner.meus_closed = true;
    }
    FrameStatus::Done
}

#[must_use]
pub fn tuus_accipe<T>(tuus: &Tuus<T>) -> Option<Scrinium> {
    recv_content_frame_blocking(&tuus.inner)
}

/// Lazy inbound content-frame iterator; shares the queue with `tuus_accipe`.
pub struct TuusCursor<T> {
    inner: Arc<SermoShared>,
    _caller: Arc<CallerHandle>,
    _marker: PhantomData<T>,
}

impl<T> Iterator for TuusCursor<T> {
    type Item = Scrinium;

    fn next(&mut self) -> Option<Scrinium> {
        recv_content_frame_blocking(&self.inner)
    }
}

#[must_use]
pub fn tuus_cursor<T>(tuus: &Tuus<T>) -> TuusCursor<T> {
    TuusCursor {
        inner: tuus.inner.clone(),
        _caller: Arc::clone(&tuus.caller),
        _marker: PhantomData,
    }
}

#[must_use]
pub fn tuus_fini<T>(tuus: &Tuus<T>) -> FrameStatus {
    let mut inner = lock_sermo(&tuus.inner);
    if inner.incoming_drained {
        return inner.incoming_terminal.unwrap_or(FrameStatus::Done);
    }
    let deferred_response = ensure_runtime_response_started(&tuus.inner, &mut inner);
    if let Some(deferred_response) = deferred_response {
        drop(inner);
        deferred_response.start();
        inner = lock_sermo(&tuus.inner);
    }
    let status = if inner.producer_terminal.is_none()
        && inner.answering_tier == Some(AnsweringTier::Static)
    {
        // WHY: an unread stream whose Faber handler is still producing is
        // cancelled, not drained (the Go/runner choice): the handler may never
        // finish on its own.
        record_incoming_terminal(&mut inner, FrameStatus::Cancel);
        inner.incoming.clear();
        FrameStatus::Cancel
    } else {
        let mut terminal = None;
        while let Some(frame) = inner.incoming.pop_front() {
            if frame.status.is_terminal() {
                record_incoming_terminal(&mut inner, frame.status);
                terminal = Some(frame.status);
                break;
            }
        }
        terminal.unwrap_or_else(|| {
            record_incoming_terminal(&mut inner, FrameStatus::Done);
            FrameStatus::Done
        })
    };
    drop(inner);
    status
}

#[must_use]
pub fn tuus_as_sermo<T>(tuus: &Tuus<T>) -> Sermo {
    Sermo {
        inner: tuus.inner.clone(),
        caller: Arc::clone(&tuus.caller),
    }
}

fn record_incoming_terminal(inner: &mut SermoInner, status: FrameStatus) {
    inner.incoming_terminal = Some(status);
    inner.incoming_drained = true;
    release_conversation(inner);
}

/// The conversation's single release point (§2.7, D8.3). It runs when the
/// conversation completes: the producer sent its terminal, the consumer
/// reached or cancelled to a terminal, `close()` ran, or the last caller
/// handle dropped. A producer still running is cancelled first. Release
/// clears the handler-task token (the executor task continues independently),
/// the cancellation lease and any host dispatch, and gives the router slot
/// back. Idempotent.
fn release_conversation(inner: &mut SermoInner) {
    if inner.lifecycle != Lifecycle::Open {
        return;
    }
    inner.lifecycle = Lifecycle::Released;
    if let Some(cancellation) = inner.runtime_cancellation.take()
        && inner.producer_terminal.is_none()
    {
        cancellation.cancel();
    }
    inner.handler_task = None;
    inner.host_dispatch = None;
    LIVE_CONVERSATIONS.fetch_sub(1, Ordering::SeqCst);
}

/// Record the producer's terminal: the conversation is complete.
fn note_producer_terminal(inner: &mut SermoInner, status: FrameStatus, data: &Valor) {
    if inner.producer_terminal.is_none() {
        let error = (status == FrameStatus::Error).then(|| error_text(data));
        inner.producer_terminal = Some((status, error));
    }
}

/// Text of an `error` terminal's data, as `close()` reports it.
///
/// WHY: a text payload is the producer's own message; a structured leaf
/// fault crosses as a `Tabula` with `kind`/`path` facts and must read as
/// `"<kind> <path>"`, matching the materializers. Any other payload keeps
/// its previous Debug rendering.
fn error_text(data: &Valor) -> String {
    match data {
        Valor::Textus(text) => text.clone(),
        Valor::Tabula(fields) => {
            #[cfg(feature = "leaf")]
            if let Some(fault) = database_fault_from_fields(fields) {
                return fault.to_string();
            }
            let kind = map_text_entry(fields, "kind");
            let path = map_text_entry(fields, "path");
            fault_message(kind.as_deref(), path.as_deref()).unwrap_or_else(|| format!("{data:?}"))
        }
        other => format!("{other:?}"),
    }
}

/// Close a conversation early (D8.3 `close()`). A live handler is cancelled,
/// unread frames are dropped, and the conversation is released. Returns
/// whether this call closed it (`false` when it was already closed).
///
/// # Errors
///
/// Returns the text of the conversation's `error` terminal.
pub fn sermo_close(sermo: &Sermo) -> Result<bool, String> {
    sermo.inner.caller_closed.store(true, Ordering::SeqCst);
    let close_error = {
        let mut inner = lock_sermo(&sermo.inner);
        if inner.lifecycle == Lifecycle::Closed {
            return Ok(false);
        }
        if !inner.incoming_drained {
            let terminal = inner
                .producer_terminal
                .as_ref()
                .map_or(FrameStatus::Cancel, |(status, _)| *status);
            inner.runtime_response_state = RuntimeResponseState::Generated;
            record_incoming_terminal(&mut inner, terminal);
        }
        inner.incoming.clear();
        release_conversation(&mut inner);
        inner.lifecycle = Lifecycle::Closed;
        sermo.inner.incoming_changed.notify_all();
        if inner.incoming_terminal == Some(FrameStatus::Error) {
            let error = inner
                .producer_terminal
                .as_ref()
                .and_then(|(_, error)| error.clone());
            Some(error.unwrap_or_default())
        } else {
            None
        }
    };
    if let Some(Err(error)) = run_resource_cleanup(&sermo.inner) {
        return Err(error);
    }
    close_error.map_or(Ok(true), Err)
}

fn run_resource_cleanup(shared: &Arc<SermoShared>) -> Option<Result<(), String>> {
    let cleanup = shared
        .resource_lease
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_mut()
        .and_then(|lease| lease.cleanup.take());
    cleanup.map(|callback| callback())
}

/// Recover the authenticated resource identifier carried by a database
/// channel. The lease metadata survives producer completion and cleanup; only
/// its one-shot callback is consumed on release.
pub fn sermo_resource_id(sermo: &Sermo, expected_kind: &str) -> Result<i64, String> {
    let lease = sermo
        .inner
        .resource_lease
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let Some(lease) = lease.as_ref() else {
        return Err("Closed: conversation has no resource lease".to_owned());
    };
    if lease.kind != expected_kind {
        return Err(format!(
            "Closed: expected resource kind {expected_kind}, got {}",
            lease.kind
        ));
    }
    if lease.cleanup.is_none() {
        return Err("Closed: conversation resource lease is already closed".to_owned());
    }
    Ok(lease.id)
}

#[cfg(test)]
#[path = "frame_internal_test.rs"]
mod internal_tests;

fn wake_incoming(inner: &mut SermoInner) {
    inner.incoming_wake_epoch = inner.incoming_wake_epoch.wrapping_add(1);
    for waiter in inner.incoming_waiters.drain(..) {
        waiter.wake();
    }
}

/// The error-terminal payload for a leaf failure: exactly the crossing facts
/// (`kind`, `path`). Shared by `ResponseSender::error_with_facts` (locking
/// path) and the inline pure-read delivery in `answer_leaf_pure_read_inline`,
/// so the two paths cannot drift apart.
pub(crate) fn error_facts_valor(kind: &str, path: &str) -> Valor {
    let mut fields = BTreeMap::new();
    fields.insert("kind".to_owned(), Valor::Textus(kind.to_owned()));
    fields.insert("path".to_owned(), Valor::Textus(path.to_owned()));
    Valor::Tabula(fields.into())
}

/// Receive the next content frame of a live inbound view. A view owns no
/// separate dispatch: the first receive starts the route (tiers 2 and 3 start
/// lazily, like `sermo_recv`), and the call waits until a frame or the
/// producer terminal arrives. Without the start and the wait, `accipe` and the
/// cursor on a builtin route saw an empty queue and ended at once.
fn recv_content_frame_blocking(shared: &Arc<SermoShared>) -> Option<Scrinium> {
    let mut inner = lock_sermo(shared);
    if inner.detached || inner.incoming_drained {
        return None;
    }
    if inner.incoming.is_empty() {
        let deferred_response = ensure_runtime_response_started(shared, &mut inner);
        if let Some(deferred_response) = deferred_response {
            drop(inner);
            deferred_response.start();
            inner = lock_sermo(shared);
        }
    }
    while inner.incoming.is_empty() && !inner.detached && !inner.incoming_drained {
        inner = shared
            .incoming_changed
            .wait(inner)
            .unwrap_or_else(PoisonError::into_inner);
    }
    recv_content_frame(&mut inner)
}

fn recv_content_frame(inner: &mut SermoInner) -> Option<Scrinium> {
    if inner.detached || inner.incoming_drained {
        return None;
    }
    let frame = inner.incoming.pop_front()?;
    if frame.status.is_terminal() {
        record_incoming_terminal(inner, frame.status);
        return None;
    }
    Some(frame)
}

fn drain_incoming_to_terminal(sermo: &mut Sermo) {
    while let Some(frame) = sermo_recv(sermo) {
        if frame.status.is_terminal() {
            break;
        }
    }
    let mut inner = lock_sermo(&sermo.inner);
    if !inner.incoming_drained {
        record_incoming_terminal(&mut inner, FrameStatus::Done);
    }
}

/// Drain inbound content frames into a raw frame list for internal materialization.
#[must_use]
pub fn sermo_tuus_frames(mut sermo: Sermo) -> Vec<Scrinium> {
    let mut frames = Vec::new();
    while let Some(frame) = sermo_recv(&mut sermo) {
        if frame.status.is_terminal() {
            break;
        }
        frames.push(frame);
    }
    let mut inner = lock_sermo(&sermo.inner);
    if inner.incoming_terminal.is_none() {
        record_incoming_terminal(&mut inner, FrameStatus::Done);
    }
    frames
}

pub fn sermo_recv(sermo: &mut Sermo) -> Option<Scrinium> {
    let mut inner = lock_sermo(&sermo.inner);
    if inner.detached {
        return None;
    }
    let deferred_response = ensure_runtime_response_started(&sermo.inner, &mut inner);
    if let Some(deferred_response) = deferred_response {
        drop(inner);
        deferred_response.start();
        inner = lock_sermo(&sermo.inner);
    }
    while inner.incoming.is_empty() && !inner.detached && !inner.incoming_drained {
        inner = sermo
            .inner
            .incoming_changed
            .wait(inner)
            .unwrap_or_else(PoisonError::into_inner);
    }
    let frame = inner.incoming.pop_front()?;
    if frame.status.is_terminal() {
        record_incoming_terminal(&mut inner, frame.status);
    }
    Some(frame)
}

pub fn sermo_recv_async(sermo: &mut Sermo) -> SermoRecvFuture<'_> {
    SermoRecvFuture {
        sermo,
        completed: false,
    }
}

/// Non-blocking receive: pop the next resident frame, starting dispatch
/// first when the queue is empty, without ever waiting on the condvar.
/// Crate-visible so companion tests can assert a reply is already resident.
pub(crate) fn sermo_recv_ready(sermo: &mut Sermo) -> Option<Scrinium> {
    let mut inner = lock_sermo(&sermo.inner);
    if inner.detached {
        return None;
    }
    if inner.incoming.is_empty() {
        let deferred_response = ensure_runtime_response_started(&sermo.inner, &mut inner);
        if let Some(deferred_response) = deferred_response {
            drop(inner);
            deferred_response.start();
            inner = lock_sermo(&sermo.inner);
        }
    }
    let frame = inner.incoming.pop_front()?;
    if frame.status.is_terminal() {
        record_incoming_terminal(&mut inner, frame.status);
    }
    Some(frame)
}

pub struct SermoRecvFuture<'a> {
    sermo: &'a mut Sermo,
    completed: bool,
}

impl std::future::Future for SermoRecvFuture<'_> {
    type Output = Option<Scrinium>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if let Some(frame) = sermo_recv_ready(this.sermo) {
            this.completed = true;
            return Poll::Ready(Some(frame));
        }
        let mut inner = lock_sermo(&this.sermo.inner);
        if inner.detached || inner.incoming_drained {
            this.completed = true;
            return Poll::Ready(None);
        }
        if !inner.incoming.is_empty() {
            drop(inner);
            if let Some(frame) = sermo_recv_ready(this.sermo) {
                this.completed = true;
                return Poll::Ready(Some(frame));
            }
            return Poll::Pending;
        }
        if !inner
            .incoming_waiters
            .iter()
            .any(|waiter| waiter.will_wake(cx.waker()))
        {
            inner.incoming_waiters.push(cx.waker().clone());
        }
        Poll::Pending
    }
}

impl Drop for SermoRecvFuture<'_> {
    fn drop(&mut self) {
        if !self.completed {
            cancel_runtime_response(&self.sermo.inner);
        }
    }
}

fn cancel_runtime_response(shared: &Arc<SermoShared>) {
    let mut inner = lock_sermo(shared);
    let cancellation = inner.runtime_cancellation.take();
    if let Some(cancellation) = &cancellation {
        cancellation.cancel();
        wake_incoming(&mut inner);
        shared.incoming_changed.notify_all();
    }
    drop(inner);
    if let Some(cancellation) = cancellation {
        cancellation.abandon_receive();
    }
}

fn ensure_runtime_response_started(
    shared: &Arc<SermoShared>,
    inner: &mut SermoInner,
) -> Option<DeferredRuntimeResponse> {
    start_runtime_response(shared, inner, None)
}

fn ensure_runtime_response_started_for_type<T>(sermo: &mut Sermo)
where
    T: crate::FromValor,
{
    ensure_runtime_response_started_for_target(sermo, std::any::type_name::<T>());
}

fn ensure_runtime_response_started_for_target(sermo: &mut Sermo, target: &'static str) {
    let mut inner = lock_sermo(&sermo.inner);
    let deferred_response = start_runtime_response(&sermo.inner, &mut inner, Some(target));
    drop(inner);
    if let Some(deferred_response) = deferred_response {
        deferred_response.start();
    }
}

/// Select dispatch once per conversation. Tier 1 starts eagerly (at open or
/// when the opener is set); tiers 2 and 3 start lazily on the first receive.
/// The selection happens under the sermo lock, but the dispatcher itself is
/// started by `DeferredRuntimeResponse::start` after that lock is released.
fn start_runtime_response(
    shared: &Arc<SermoShared>,
    inner: &mut SermoInner,
    target: Option<&'static str>,
) -> Option<DeferredRuntimeResponse> {
    if inner.runtime_response_state == RuntimeResponseState::Generated {
        return None;
    }
    inner.runtime_response_state = RuntimeResponseState::Generated;
    let request = sermo_request(inner, target);
    let cancellation = Cancellation {
        cancelled: Arc::new(AtomicBool::new(false)),
        abandoned_receive: Arc::new(Mutex::new(AbandonedReceive::default())),
        #[cfg(feature = "leaf")]
        timer: Arc::new(std::sync::Mutex::new(None)),
        #[cfg(feature = "leaf")]
        wait_cancel: Arc::new(std::sync::Mutex::new(None)),
    };
    inner.runtime_cancellation = Some(cancellation.clone());
    let responses = ResponseSender::new(Arc::clone(shared), cancellation.clone());
    #[cfg(feature = "leaf")]
    let inline_answered = answer_builtin_echo_inline(inner, &request, &responses)
        || answer_leaf_pure_read_inline(inner, &request, &responses, &cancellation);
    #[cfg(not(feature = "leaf"))]
    let inline_answered = answer_builtin_echo_inline(inner, &request, &responses);
    if inline_answered {
        return Some(DeferredRuntimeResponse {
            request,
            responses,
            cancellation,
            dispatch: None,
        });
    }
    let dispatch = route_conversation(inner, &request);
    Some(DeferredRuntimeResponse {
        request,
        responses,
        cancellation,
        dispatch: Some(dispatch),
    })
}

/// Answer builtin `runtime:echo` inline under the held conversation lock so
/// the opener, any pre-queued outbound `Item` frames, and the `Done` sentinel
/// are resident immediately. Later `meus_sink` calls while `!incoming_drained`
/// splice directly ahead of `Done` without racing a background thread.
fn answer_builtin_echo_inline(
    inner: &mut SermoInner,
    request: &SermoRequest,
    responses: &ResponseSender,
) -> bool {
    if static_route(inner).is_some() || !is_echo_builtin_route(&request.route) {
        return false;
    }
    inner.answering_tier = Some(AnsweringTier::Builtin);
    let outgoing: Vec<Valor> = inner
        .outgoing
        .iter()
        .filter(|frame| frame.status == FrameStatus::Item)
        .map(|frame| frame.data.clone())
        .collect();
    responses.send_held_or_drop(inner, FrameStatus::Item, request.opener.clone());
    for item in outgoing {
        responses.send_held_or_drop(inner, FrameStatus::Item, item);
    }
    responses.send_held_or_drop(inner, FrameStatus::Done, Valor::Nihil);
    true
}

/// PERF: answer a pure leaf clock read inline, on the calling thread, instead
/// of routing it to `LeafDispatch` (whose `start` spawns a thread because
/// `ResponseSender::send` re-enters the sermo lock this function's caller
/// already holds). Every clock read in generated Rust paid that OS thread
/// spawn plus a condvar wake and conversation teardown (≈3% of samples at
/// N=8191 under `time.monotonic`).
///
/// Deadlock safety: the caller holds the sermo lock; `leaf::serve` for these
/// three routes only reads a clock — it cannot re-enter that lock — and every
/// reply frame goes through `ResponseSender::send_held_or_drop`, which pushes
/// under the held lock instead of re-locking. Returns `false` (having changed
/// nothing) when the conversation is not a default-dispatch pure clock read,
/// so `route_conversation` proceeds unchanged.
#[cfg(feature = "leaf")]
fn answer_leaf_pure_read_inline(
    inner: &mut SermoInner,
    request: &SermoRequest,
    responses: &ResponseSender,
    cancellation: &Cancellation,
) -> bool {
    // Mirror `route_conversation` precedence exactly: a static route, a
    // builtin, or an installed host (per-conversation override first, then
    // the process-global installation) keeps the conversation; only the
    // default leaf fallback (`faber_leaf::is_route` → `LeafDispatch`, implied
    // by `is_pure_read`) inline-answers.
    if static_route(inner).is_some()
        || is_builtin_route(&request.route)
        || inner.host_dispatch.is_some()
        || current_host_dispatch().is_some()
        || !faber_leaf::clock::is_pure_read(&request.route)
    {
        return false;
    }
    inner.answering_tier = Some(AnsweringTier::Host);
    crate::leaf::serve_pure_read_inline(request, cancellation, |status, data| {
        responses.send_held_or_drop(inner, status, data);
    });
    true
}

/// The tier-1 entry for this conversation's route, if the static table
/// (per-conversation seam first, then the installed table) serves it.
fn static_route(inner: &SermoInner) -> Option<StaticRoute> {
    let routes = inner
        .static_routes
        .or_else(|| STATIC_ROUTES.get().copied())?;
    routes
        .iter()
        .find(|entry| entry.route == inner.route)
        .copied()
}

/// The three-tier router (D6.9): static Faber table → builtin routes →
/// installed host → fail closed. Records the answering tier on the
/// conversation, then leaves dispatch startup to the unlocked caller. A host
/// may no longer answer a builtin route itself.
fn route_conversation(inner: &mut SermoInner, request: &SermoRequest) -> RuntimeDispatch {
    if let Some(route) = static_route(inner) {
        inner.answering_tier = Some(AnsweringTier::Static);
        return RuntimeDispatch::Static(route);
    }
    if is_builtin_route(&request.route) {
        inner.answering_tier = Some(AnsweringTier::Builtin);
        return RuntimeDispatch::Builtin;
    }
    let host = inner
        .host_dispatch
        .as_ref()
        .map(|override_dispatch| Arc::clone(&override_dispatch.0))
        .or_else(current_host_dispatch);
    if let Some(dispatch) = host {
        inner.answering_tier = Some(AnsweringTier::Host);
        return RuntimeDispatch::Host(dispatch);
    }
    #[cfg(feature = "leaf")]
    if faber_leaf::is_route(&request.route) || faber_leaf::has_external_fallback(&request.route) {
        inner.answering_tier = Some(AnsweringTier::Host);
        return RuntimeDispatch::Leaf;
    }
    inner.answering_tier = Some(AnsweringTier::None);
    RuntimeDispatch::Reject(DispatchError::new(
        "host_dispatch_unavailable",
        format!("no host dispatch installed for route `{}`", request.route),
    ))
}

/// One queued static-handler task. Jobs are sent only to a worker removed
/// from the idle set; a new worker is created when no idle worker is available.
type HandlerJob = Box<dyn FnOnce() + Send + 'static>;

struct IdleHandler {
    id: usize,
    sender: Sender<HandlerJob>,
}

/// Unbounded executor for static handlers. Workers return to the idle set
/// after each task and retire after a full idle interval.
#[derive(Clone, Default)]
pub(crate) struct HandlerPool {
    idle: Arc<Mutex<Vec<IdleHandler>>>,
    next_worker_id: Arc<AtomicUsize>,
    #[cfg(test)]
    thread_starts: Arc<AtomicUsize>,
    #[cfg(test)]
    thread_exits: Arc<AtomicUsize>,
}

#[cfg(test)]
const HANDLER_IDLE_TIMEOUT: Duration = Duration::from_millis(50);
#[cfg(not(test))]
const HANDLER_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
static STATIC_HANDLER_POOL: OnceLock<HandlerPool> = OnceLock::new();
#[cfg(test)]
static STATIC_HANDLER_ISOLATION_DEPTH_AFTER_RUN: AtomicUsize = AtomicUsize::new(usize::MAX);

fn handler_pool() -> &'static HandlerPool {
    STATIC_HANDLER_POOL.get_or_init(HandlerPool::default)
}

impl HandlerPool {
    fn submit(&self, mut job: HandlerJob) {
        loop {
            let mut idle = lock_handler_pool(&self.idle);
            let Some(worker) = idle.pop() else {
                drop(idle);
                self.spawn_worker(job);
                return;
            };
            match worker.sender.send(job) {
                Ok(()) => return,
                Err(error) => job = error.0,
            }
        }
    }

    fn spawn_worker(&self, first_job: HandlerJob) {
        let id = self.next_worker_id.fetch_add(1, Ordering::Relaxed);
        let (sender, receiver) = mpsc::channel();
        #[cfg(test)]
        self.thread_starts.fetch_add(1, Ordering::SeqCst);
        let pool = self.clone();
        thread::spawn(move || handler_worker(id, receiver, sender, pool, first_job));
    }

    #[cfg(test)]
    pub(crate) fn submit_for_test(&self, job: impl FnOnce() + Send + 'static) {
        self.submit(Box::new(job));
    }

    #[cfg(test)]
    pub(crate) fn thread_starts_for_test(&self) -> usize {
        self.thread_starts.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    pub(crate) fn idle_workers_for_test(&self) -> usize {
        lock_handler_pool(&self.idle).len()
    }

    #[cfg(test)]
    pub(crate) fn thread_exits_for_test(&self) -> usize {
        self.thread_exits.load(Ordering::SeqCst)
    }
}

fn handler_worker(
    id: usize,
    receiver: Receiver<HandlerJob>,
    sender: Sender<HandlerJob>,
    pool: HandlerPool,
    mut job: HandlerJob,
) {
    loop {
        job();
        lock_handler_pool(&pool.idle).push(IdleHandler {
            id,
            sender: sender.clone(),
        });
        match receiver.recv_timeout(HANDLER_IDLE_TIMEOUT) {
            Ok(next_job) => {
                remove_idle_handler(&pool, id);
                job = next_job;
            }
            Err(RecvTimeoutError::Timeout) => {
                let mut idle = lock_handler_pool(&pool.idle);
                match receiver.try_recv() {
                    Ok(next_job) => {
                        idle.retain(|worker| worker.id != id);
                        job = next_job;
                    }
                    Err(TryRecvError::Empty | TryRecvError::Disconnected) => {
                        idle.retain(|worker| worker.id != id);
                        #[cfg(test)]
                        pool.thread_exits.fetch_add(1, Ordering::SeqCst);
                        return;
                    }
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                remove_idle_handler(&pool, id);
                #[cfg(test)]
                pool.thread_exits.fetch_add(1, Ordering::SeqCst);
                return;
            }
        }
    }
}

fn remove_idle_handler(pool: &HandlerPool, id: usize) {
    lock_handler_pool(&pool.idle).retain(|worker| worker.id != id);
}

fn lock_handler_pool(idle: &Mutex<Vec<IdleHandler>>) -> MutexGuard<'_, Vec<IdleHandler>> {
    idle.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
pub(crate) fn static_handler_thread_starts_for_test() -> usize {
    handler_pool().thread_starts_for_test()
}

#[cfg(test)]
pub(crate) fn static_handler_idle_workers_for_test() -> usize {
    handler_pool().idle_workers_for_test()
}

#[cfg(test)]
pub(crate) fn static_handler_isolation_depth_after_run_for_test() -> usize {
    STATIC_HANDLER_ISOLATION_DEPTH_AFTER_RUN.load(Ordering::SeqCst)
}

/// Run one tier-1 handler as an executor task (D6.13). A panicking handler
/// becomes an `error` terminal naming the route; a handler that returns
/// without a terminal gets the `ResponseSender` drop net.
fn spawn_static_handler(
    route: StaticRoute,
    request: SermoRequest,
    responses: ResponseSender,
    cancellation: Cancellation,
) {
    handler_pool().submit(Box::new(move || {
        let handler_responses = responses.clone();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // A Faber trap in the handler unwinds to this catch (and becomes
            // the error terminal) instead of ending the process.
            crate::trap::isolated(|| (route.start)(request, handler_responses, cancellation));
        }));
        #[cfg(test)]
        if route.route == "test:traps" {
            STATIC_HANDLER_ISOLATION_DEPTH_AFTER_RUN
                .store(crate::trap::isolated_depth_for_test(), Ordering::SeqCst);
        }
        if outcome.is_err() {
            let _ = responses.error(format!("route handler `{}` panicked", route.route));
        }
    }));
}

/// Minimal S1-U3-stabilized builtin dispatch. `runtime:echo` is restored
/// in-process (the provider split never shipped an echo provider). The
/// terminal builtin `processus:exi` is also in-process (`process::exit`)
/// because the host processus provider must keep that route unmanifested.
/// The full pre-split builtin table is intentionally not resurrected.
#[derive(Clone, Copy, Debug)]
struct BuiltinRuntimeDispatch;

impl HostDispatch for BuiltinRuntimeDispatch {
    fn start(
        &self,
        request: SermoRequest,
        responses: ResponseSender,
        _cancellation: Cancellation,
    ) -> Result<(), DispatchError> {
        if is_exit_builtin_route(&request.route) {
            let Some(code) = processus_exi_code(&request.opener) else {
                let route = request.route;
                thread::spawn(move || {
                    let _ = responses.error(format!("{route} opener must be integer"));
                });
                return Ok(());
            };
            let _ = crate::stdout::flush();
            std::process::exit(code);
        }
        // Fallback if invoked directly: echo the opener then `Done`.
        thread::spawn(move || {
            let _ = responses.item(request.opener);
            let _ = responses.done();
        });
        Ok(())
    }
}

fn is_echo_builtin_route(route: &str) -> bool {
    matches!(route, "runtime:echo" | "faber:echo")
}

fn is_exit_builtin_route(route: &str) -> bool {
    matches!(route, "processus:exi" | "faber:exit")
}

/// Pure route-key classification for builtin-runtime coverage — the single
/// source of truth for "is this route builtin-covered". Both the hostless
/// dispatch gate and the native-host fallback probe route through it, so the
/// coverage cannot drift. Must stay aligned with the radix-owned plan fact
/// `is_builtin_ad_route`.
pub(crate) fn is_builtin_route(route: &str) -> bool {
    is_echo_builtin_route(route) || is_exit_builtin_route(route)
}

fn processus_exi_code(opener: &Valor) -> Option<i32> {
    let Valor::Numerus(code) = opener else {
        return None;
    };
    // SAFETY: clamped to 0..=255, safe for i32.
    #[allow(clippy::cast_possible_truncation)]
    Some((*code).clamp(0, i64::from(u8::MAX)) as i32)
}

fn sermo_request(inner: &SermoInner, target: Option<&'static str>) -> SermoRequest {
    SermoRequest {
        conversation_id: inner.conversation_id.clone(),
        route: inner.route.clone(),
        opener: request_data(inner),
        target,
    }
}

fn push_runtime_frame(inner: &mut SermoInner, status: FrameStatus, data: Valor) {
    if status.is_terminal() {
        note_producer_terminal(inner, status, &data);
        // Completion (D8.3): the producer is done, so the conversation
        // releases now, even while its handle and unread frames live on.
        release_conversation(inner);
    }
    inner.incoming.push_back(Scrinium {
        id: next_frame_id(),
        parent_id: Some(inner.conversation_id.clone()),
        call: inner.route.clone(),
        status,
        data,
        created_ms: now_millis(),
        from: Some("faber-runtime".into()),
        trace: None,
    });
    wake_incoming(inner);
}

fn request_data(inner: &SermoInner) -> Valor {
    inner
        .outgoing
        .first()
        .map_or(Valor::Nihil, |request| request.data.clone())
}

fn ensure_scalar_runtime_response<T>(sermo: &mut Sermo)
where
    T: crate::FromValor,
{
    ensure_runtime_response_started_for_type::<T>(sermo);
}

#[must_use]
pub fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            i64::try_from(duration.as_millis()).unwrap_or(i64::MAX)
        })
}

// ---- `sermo ↦ T` materializers --------------------------------------------

fn terminal_error(frame: &Scrinium) -> Option<FrameError> {
    match frame.status {
        FrameStatus::Error => {
            #[cfg(feature = "leaf")]
            if let Valor::Tabula(fields) = &frame.data
                && let Some(fault) = database_fault_from_fields(fields)
            {
                return Some(FrameError::with_database(
                    "frame_materialization_terminal_error",
                    fault.to_string(),
                    fault,
                ));
            }
            let (message, kind, path) = error_terminal_facts(&frame.data);
            Some(FrameError::with_facts(
                "frame_materialization_terminal_error",
                message,
                kind,
                path,
            ))
        }
        FrameStatus::Cancel => Some(FrameError::new(
            "frame_materialization_cancelled",
            "channel materialization cancelled",
        )),
        _ => None,
    }
}

/// Split an error terminal payload into message plus optional leaf facts.
///
/// WHY: a text payload is the producer's own message for non-leaf failures.
/// A leaf failure crosses as a map with exactly the crossing facts (`kind`,
/// `path`); the message is derived from those fields so no platform text,
/// route or source enters the typed error.
fn error_terminal_facts(data: &Valor) -> (String, Option<String>, Option<String>) {
    match data {
        Valor::Textus(message) => (message.clone(), None, None),
        Valor::Tabula(fields) => {
            let kind = map_text_entry(fields, "kind");
            let path = map_text_entry(fields, "path");
            let message = fault_message(kind.as_deref(), path.as_deref())
                .unwrap_or_else(|| format!("channel materialization terminal error: {data:?}"));
            (message, kind, path)
        }
        other => (
            format!("channel materialization terminal error: {other:?}"),
            None,
            None,
        ),
    }
}

#[cfg(feature = "leaf")]
fn database_fault_from_fields(fields: &BTreeMap<String, Valor>) -> Option<faber_leaf::db::DbFault> {
    let kind = map_text_entry(fields, "kind")?;
    let operation = map_text_entry(fields, "operation")?;
    if !fields.contains_key("primary_code") && !fields.contains_key("extended_code") {
        return None;
    }
    Some(faber_leaf::db::DbFault {
        kind,
        operation,
        source: map_text_entry(fields, "source"),
        row: map_int_entry(fields, "row"),
        column: map_text_entry(fields, "column"),
        expected: map_text_entry(fields, "expected"),
        observed: map_text_entry(fields, "observed"),
        primary_code: map_int_entry(fields, "primary_code"),
        extended_code: map_int_entry(fields, "extended_code"),
        message: map_text_entry(fields, "message"),
    })
}

/// The ruled message for a structured leaf fault: `"<kind> <path>"`, with the
/// path omitted when the leaf carries none.
fn fault_message(kind: Option<&str>, path: Option<&str>) -> Option<String> {
    let kind = kind?;
    match path {
        Some(path) if !path.is_empty() => Some(format!("{kind} {path}")),
        _ => Some(kind.to_owned()),
    }
}

fn map_text_entry(fields: &BTreeMap<String, Valor>, key: &str) -> Option<String> {
    match fields.get(key) {
        Some(Valor::Textus(value)) => Some(value.clone()),
        _ => None,
    }
}

#[cfg(feature = "leaf")]
fn map_int_entry(fields: &BTreeMap<String, Valor>, key: &str) -> Option<i64> {
    match fields.get(key) {
        Some(Valor::Numerus(value)) => Some(*value),
        _ => None,
    }
}

fn drain_remaining_then_err<T>(sermo: &mut Sermo, error: FrameError) -> Result<T, FrameError> {
    drain_incoming_to_terminal(sermo);
    Err(error)
}

/// Drain all frames until terminal, discarding content.
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame.
/// # Errors
/// Returns an error when the requested operation cannot be completed.
pub fn sermo_materialize_vacuum(sermo: &mut Sermo) {
    try_sermo_materialize_vacuum(sermo).expect("channel to unit materialization failed");
}

/// Drain all frames until terminal, discarding content.
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame.
pub fn try_sermo_materialize_vacuum(sermo: &mut Sermo) -> Result<(), FrameError> {
    while let Some(frame) = sermo_recv(sermo) {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
    }
    Ok(())
}

/// Drain all frames until terminal, discarding content (async).
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame.
pub async fn sermo_materialize_vacuum_async(sermo: &mut Sermo) {
    try_sermo_materialize_vacuum_async(sermo)
        .await
        .expect("channel to unit async materialization failed");
}

/// Drain all frames until terminal, discarding content (async).
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame.
pub async fn try_sermo_materialize_vacuum_async(sermo: &mut Sermo) -> Result<(), FrameError> {
    while let Some(frame) = sermo_recv_async(sermo).await {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
    }
    Ok(())
}

/// Materialize a `textus` (String) from the stream.
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame or a non-textus
/// content frame.
pub fn sermo_materialize_textus(sermo: &mut Sermo) -> String {
    try_sermo_materialize_textus(sermo).expect("channel to text materialization failed")
}

/// Materialize a `textus` (String) from the stream.
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame or a
/// non-textus content frame.
pub fn try_sermo_materialize_textus(sermo: &mut Sermo) -> Result<String, FrameError> {
    ensure_runtime_response_started_for_target(sermo, std::any::type_name::<String>());
    let mut out = String::new();
    while let Some(frame) = sermo_recv(sermo) {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
        let Valor::Textus(s) = &frame.data else {
            return drain_remaining_then_err(
                sermo,
                FrameError::new(
                    "frame_textus_payload_not_textus",
                    "channel to text: content frame payload was not text",
                ),
            );
        };
        out.push_str(s);
    }
    Ok(out)
}

/// Materialize a `textus` (String) from the stream (async).
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame or a non-textus
/// content frame.
pub async fn sermo_materialize_textus_async(sermo: &mut Sermo) -> String {
    try_sermo_materialize_textus_async(sermo)
        .await
        .expect("channel to text async materialization failed")
}

/// Materialize a `textus` (String) from the stream (async).
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame or a
/// non-textus content frame.
pub async fn try_sermo_materialize_textus_async(sermo: &mut Sermo) -> Result<String, FrameError> {
    ensure_runtime_response_started_for_target(sermo, std::any::type_name::<String>());
    let mut out = String::new();
    while let Some(frame) = sermo_recv_async(sermo).await {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
        let Valor::Textus(s) = &frame.data else {
            return drain_remaining_then_err_async(
                sermo,
                FrameError::new(
                    "frame_textus_payload_not_textus",
                    "channel to text: content frame payload was not text",
                ),
            )
            .await;
        };
        out.push_str(s);
    }
    Ok(out)
}

/// Materialize octeti (bytes) from the stream.
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame or a content frame
/// with an unsupported payload variant.
pub fn sermo_materialize_octeti(sermo: &mut Sermo) -> Vec<u8> {
    try_sermo_materialize_octeti(sermo).expect("channel to list<b8> materialization failed")
}

/// Materialize octeti (bytes) from the stream.
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame or a content
/// frame with an unsupported payload variant.
pub fn try_sermo_materialize_octeti(sermo: &mut Sermo) -> Result<Vec<u8>, FrameError> {
    ensure_runtime_response_started_for_type::<Vec<u8>>(sermo);
    let mut out = Vec::new();
    while let Some(frame) = sermo_recv(sermo) {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
        match &frame.data {
            Valor::Octeti(bytes) => out.extend_from_slice(bytes),
            Valor::Lista(bytes) => {
                for v in bytes {
                    let Valor::Numerus(n) = v else {
                        return drain_remaining_then_err(
                            sermo,
                            FrameError::new(
                                "frame_octeti_byte_not_numerus",
                                "channel to list<b8>: byte payload contained a non-integer value",
                            ),
                        );
                    };
                    let Ok(byte) = u8::try_from(*n) else {
                        return drain_remaining_then_err(
                            sermo,
                            FrameError::new(
                                "frame_octeti_byte_out_of_range",
                                "channel to list<b8>: byte payload value was outside 0..255",
                            ),
                        );
                    };
                    out.push(byte);
                }
            }
            _ => {
                return drain_remaining_then_err(
                    sermo,
                    FrameError::new(
                        "frame_octeti_payload_not_bytes",
                        "channel to list<b8>: content frame payload was not list<b8> or byte list",
                    ),
                );
            }
        }
    }
    Ok(out)
}

/// Materialize octeti (bytes) from the stream (async).
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame or a content frame
/// with an unsupported payload variant.
pub async fn sermo_materialize_octeti_async(sermo: &mut Sermo) -> Vec<u8> {
    try_sermo_materialize_octeti_async(sermo)
        .await
        .expect("channel to list<b8> async materialization failed")
}

/// Materialize octeti (bytes) from the stream (async).
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame or a content
/// frame with an unsupported payload variant.
pub async fn try_sermo_materialize_octeti_async(sermo: &mut Sermo) -> Result<Vec<u8>, FrameError> {
    ensure_runtime_response_started_for_type::<Vec<u8>>(sermo);
    let mut out = Vec::new();
    while let Some(frame) = sermo_recv_async(sermo).await {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
        match &frame.data {
            Valor::Octeti(bytes) => out.extend_from_slice(bytes),
            Valor::Lista(bytes) => {
                for v in bytes {
                    let Valor::Numerus(n) = v else {
                        return drain_remaining_then_err_async(
                            sermo,
                            FrameError::new(
                                "frame_octeti_byte_not_numerus",
                                "channel to list<b8>: byte payload contained a non-integer value",
                            ),
                        )
                        .await;
                    };
                    let Ok(byte) = u8::try_from(*n) else {
                        return drain_remaining_then_err_async(
                            sermo,
                            FrameError::new(
                                "frame_octeti_byte_out_of_range",
                                "channel to list<b8>: byte payload value was outside 0..255",
                            ),
                        )
                        .await;
                    };
                    out.push(byte);
                }
            }
            _ => {
                return drain_remaining_then_err_async(
                    sermo,
                    FrameError::new(
                        "frame_octeti_payload_not_bytes",
                        "channel to list<b8>: content frame payload was not list<b8> or byte list",
                    ),
                )
                .await;
            }
        }
    }
    Ok(out)
}

/// Materialize a single `Valor` from the stream (first content frame).
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame.
/// # Errors
/// Returns an error when the requested operation cannot be completed.
pub fn sermo_materialize_valor(sermo: &mut Sermo) -> Valor {
    try_sermo_materialize_valor(sermo).expect("channel to value materialization failed")
}

/// Materialize a single `Valor` from the stream (first content frame).
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame.
pub fn try_sermo_materialize_valor(sermo: &mut Sermo) -> Result<Valor, FrameError> {
    let mut captured: Option<Valor> = None;
    while let Some(frame) = sermo_recv(sermo) {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
        if captured.is_none() {
            captured = Some(frame.data);
        }
    }
    Ok(captured.unwrap_or(Valor::Nihil))
}

/// Materialize a single `Valor` from the stream (async, first content frame).
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame.
pub async fn sermo_materialize_valor_async(sermo: &mut Sermo) -> Valor {
    try_sermo_materialize_valor_async(sermo)
        .await
        .expect("channel to value async materialization failed")
}

/// Materialize a single `Valor` from the stream (async, first content frame).
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame.
pub async fn try_sermo_materialize_valor_async(sermo: &mut Sermo) -> Result<Valor, FrameError> {
    let mut captured: Option<Valor> = None;
    while let Some(frame) = sermo_recv_async(sermo).await {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
        if captured.is_none() {
            captured = Some(frame.data);
        }
    }
    Ok(captured.unwrap_or(Valor::Nihil))
}

/// Materialize a `lista<T>` (Vec<T>) from the stream.
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame or a content frame
/// whose payload does not match the element type.
pub fn sermo_materialize_lista<T>(sermo: &mut Sermo) -> Vec<T>
where
    T: crate::FromValor,
{
    try_sermo_materialize_lista(sermo).expect("channel to list<T> materialization failed")
}

/// Materialize a `lista<T>` (Vec<T>) from the stream.
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame or a content
/// frame whose payload does not match the element type.
pub fn try_sermo_materialize_lista<T>(sermo: &mut Sermo) -> Result<Vec<T>, FrameError>
where
    T: crate::FromValor,
{
    if std::any::type_name::<T>() == std::any::type_name::<String>() {
        ensure_runtime_response_started_for_target(sermo, std::any::type_name::<Vec<String>>());
    }
    let mut out = Vec::new();
    while let Some(frame) = sermo_recv(sermo) {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
        let Some(v) = T::from_valor(&frame.data) else {
            return drain_remaining_then_err(
                sermo,
                FrameError::new(
                    "frame_lista_payload_element_type_mismatch",
                    "channel to list<T>: content frame payload did not match element type",
                ),
            );
        };
        out.push(v);
    }
    Ok(out)
}

/// Materialize a `lista<T>` (Vec<T>) from the stream (async).
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame or a content frame
/// whose payload does not match the element type.
pub async fn sermo_materialize_lista_async<T>(sermo: &mut Sermo) -> Vec<T>
where
    T: crate::FromValor,
{
    try_sermo_materialize_lista_async(sermo)
        .await
        .expect("channel to list<T> async materialization failed")
}

/// Materialize a `lista<T>` (Vec<T>) from the stream (async).
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame or a content
/// frame whose payload does not match the element type.
pub async fn try_sermo_materialize_lista_async<T>(sermo: &mut Sermo) -> Result<Vec<T>, FrameError>
where
    T: crate::FromValor,
{
    if std::any::type_name::<T>() == std::any::type_name::<String>() {
        ensure_runtime_response_started_for_target(sermo, std::any::type_name::<Vec<String>>());
    }
    let mut out = Vec::new();
    while let Some(frame) = sermo_recv_async(sermo).await {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
        let Some(v) = T::from_valor(&frame.data) else {
            return drain_remaining_then_err_async(
                sermo,
                FrameError::new(
                    "frame_lista_payload_element_type_mismatch",
                    "channel to list<T>: content frame payload did not match element type",
                ),
            )
            .await;
        };
        out.push(v);
    }
    Ok(out)
}

/// Materialize a scalar `T` from the stream.
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame, zero content frames,
/// multiple content frames, or a content frame whose payload does not match
/// the target type.
pub fn sermo_materialize_scalar<T>(sermo: &mut Sermo) -> T
where
    T: crate::FromValor,
{
    try_sermo_materialize_scalar(sermo).expect("channel to T scalar materialization failed")
}

/// Materialize a scalar `T` from the stream (async).
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame, zero content frames,
/// multiple content frames, or a content frame whose payload does not match
/// the target type.
pub async fn sermo_materialize_scalar_async<T>(sermo: &mut Sermo) -> T
where
    T: crate::FromValor,
{
    try_sermo_materialize_scalar_async(sermo)
        .await
        .expect("channel to T scalar async materialization failed")
}

/// Materialize an `Instans` from the stream.
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame, zero content frames,
/// multiple content frames, or a content frame whose payload does not match
/// the target type or precision.
pub fn sermo_materialize_instans(sermo: &mut Sermo, precision: InstansPraecisio) -> Instans {
    try_sermo_materialize_instans(sermo, precision)
        .expect("channel to instant materialization failed")
}

/// Materialize an `Instans` from the stream.
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame, zero content
/// frames, multiple content frames, or a content frame whose payload does not
/// match the target type or precision.
pub fn try_sermo_materialize_instans(
    sermo: &mut Sermo,
    precision: InstansPraecisio,
) -> Result<Instans, FrameError> {
    {
        let mut inner = lock_sermo(&sermo.inner);
        let deferred_response = ensure_runtime_response_started(&sermo.inner, &mut inner);
        drop(inner);
        if let Some(deferred_response) = deferred_response {
            deferred_response.start();
        }
    }
    let mut extracted: Option<Instans> = None;
    let mut content_count = 0u32;
    while let Some(frame) = sermo_recv(sermo) {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
        content_count += 1;
        if extracted.is_none() {
            extracted = Instans::try_from_valor(&frame.data, precision);
        }
    }
    if content_count == 0 {
        return Err(FrameError::new(
            "frame_instans_no_content_frame",
            "channel to instant: no content frame before terminal",
        ));
    }
    if content_count > 1 {
        return Err(FrameError::new(
            "frame_instans_multiple_content_frames",
            format!("channel to instant: more than one content frame (found {content_count})"),
        ));
    }
    extracted.ok_or_else(|| {
        FrameError::new(
            "frame_instans_payload_target_type_mismatch",
            "channel to instant: content frame payload did not match target type",
        )
    })
}

/// Materialize an `Instans` from the stream (async).
///
/// # Panics
///
/// Panics if the stream produces a terminal error frame, zero content frames,
/// multiple content frames, or a content frame whose payload does not match
/// the target type or precision.
pub async fn sermo_materialize_instans_async(
    sermo: &mut Sermo,
    precision: InstansPraecisio,
) -> Instans {
    try_sermo_materialize_instans_async(sermo, precision)
        .await
        .expect("channel to instant async materialization failed")
}

/// Materialize an `Instans` from the stream (async).
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame, zero content
/// frames, multiple content frames, or a content frame whose payload does not
/// match the target type or precision.
pub async fn try_sermo_materialize_instans_async(
    sermo: &mut Sermo,
    precision: InstansPraecisio,
) -> Result<Instans, FrameError> {
    {
        let mut inner = lock_sermo(&sermo.inner);
        let deferred_response = ensure_runtime_response_started(&sermo.inner, &mut inner);
        drop(inner);
        if let Some(deferred_response) = deferred_response {
            deferred_response.start();
        }
    }
    let mut extracted: Option<Instans> = None;
    let mut content_count = 0u32;
    while let Some(frame) = sermo_recv_async(sermo).await {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
        content_count += 1;
        if extracted.is_none() {
            extracted = Instans::try_from_valor(&frame.data, precision);
        }
    }
    if content_count == 0 {
        return Err(FrameError::new(
            "frame_instans_no_content_frame",
            "channel to instant: no content frame before terminal",
        ));
    }
    if content_count > 1 {
        return Err(FrameError::new(
            "frame_instans_multiple_content_frames",
            format!("channel to instant: more than one content frame (found {content_count})"),
        ));
    }
    extracted.ok_or_else(|| {
        FrameError::new(
            "frame_instans_payload_target_type_mismatch",
            "channel to instant: content frame payload did not match target type",
        )
    })
}

/// Materialize a scalar `T` from the stream.
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame, zero content
/// frames, multiple content frames, or a content frame whose payload does not
/// match the target type.
pub fn try_sermo_materialize_scalar<T>(sermo: &mut Sermo) -> Result<T, FrameError>
where
    T: crate::FromValor,
{
    ensure_scalar_runtime_response::<T>(sermo);
    let mut extracted: Option<T> = None;
    let mut content_count = 0u32;
    while let Some(frame) = sermo_recv(sermo) {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
        content_count += 1;
        if extracted.is_none() {
            extracted = T::from_valor(&frame.data);
        }
    }
    if content_count == 0 {
        return Err(FrameError::new(
            "frame_scalar_no_content_frame",
            "channel to T scalar: no content frame before terminal",
        ));
    }
    if content_count > 1 {
        return Err(FrameError::new(
            "frame_scalar_multiple_content_frames",
            format!("channel to T scalar: more than one content frame (found {content_count})"),
        ));
    }
    extracted.ok_or_else(|| {
        FrameError::new(
            "frame_scalar_payload_target_type_mismatch",
            "channel to T scalar: content frame payload did not match target type",
        )
    })
}

/// Materialize a scalar `T` from the stream (async).
///
/// # Errors
///
/// Returns `Err` if the stream produces a terminal error frame, zero content
/// frames, multiple content frames, or a content frame whose payload does not
/// match the target type.
pub async fn try_sermo_materialize_scalar_async<T>(sermo: &mut Sermo) -> Result<T, FrameError>
where
    T: crate::FromValor,
{
    ensure_scalar_runtime_response::<T>(sermo);
    let mut extracted: Option<T> = None;
    let mut content_count = 0u32;
    while let Some(frame) = sermo_recv_async(sermo).await {
        if let Some(message) = terminal_error(&frame) {
            return Err(message);
        }
        if frame.status.is_terminal() {
            break;
        }
        content_count += 1;
        if extracted.is_none() {
            extracted = T::from_valor(&frame.data);
        }
    }
    if content_count == 0 {
        return Err(FrameError::new(
            "frame_scalar_no_content_frame",
            "channel to T scalar: no content frame before terminal",
        ));
    }
    if content_count > 1 {
        return Err(FrameError::new(
            "frame_scalar_multiple_content_frames",
            format!("channel to T scalar: more than one content frame (found {content_count})"),
        ));
    }
    extracted.ok_or_else(|| {
        FrameError::new(
            "frame_scalar_payload_target_type_mismatch",
            "channel to T scalar: content frame payload did not match target type",
        )
    })
}

/// Materialize `↦ T` for monomorphized generic provider bodies (`lege<T>`, …).
///
/// Codegen cannot pick lista vs scalar vs octeti while `T` is still a type
/// parameter. At monomorphization this dispatches by `TypeId` so
/// `lista<textus>` uses multi-item frames and does not panic on
/// `frame_scalar_multiple_content_frames`.
/// Materialize `T` from the stream using automatic dispatch by `TypeId`.
///
/// # Errors
///
/// Returns `Err` if the underlying materializer fails or the internal `TypeId`
/// cast detects a mismatch.
pub fn try_sermo_materialize_auto<T>(sermo: &mut Sermo) -> Result<T, FrameError>
where
    T: crate::FromValor + 'static,
{
    use std::any::TypeId;
    if TypeId::of::<T>() == TypeId::of::<Vec<String>>() {
        let lines = try_sermo_materialize_lista::<String>(sermo)?;
        return ok_type_id_cast(lines);
    }
    if TypeId::of::<T>() == TypeId::of::<Vec<u8>>() {
        let bytes = try_sermo_materialize_octeti(sermo)?;
        return ok_type_id_cast(bytes);
    }
    if TypeId::of::<T>() == TypeId::of::<String>() {
        let text = try_sermo_materialize_textus(sermo)?;
        return ok_type_id_cast(text);
    }
    try_sermo_materialize_scalar(sermo)
}

/// Async twin of [`try_sermo_materialize_auto`].
/// Materialize `T` from the stream using automatic dispatch by `TypeId` (async).
///
/// # Errors
///
/// Returns `Err` if the underlying materializer fails or the internal `TypeId`
/// cast detects a mismatch.
pub async fn try_sermo_materialize_auto_async<T>(sermo: &mut Sermo) -> Result<T, FrameError>
where
    T: crate::FromValor + 'static,
{
    use std::any::TypeId;
    if TypeId::of::<T>() == TypeId::of::<Vec<String>>() {
        let lines = try_sermo_materialize_lista_async::<String>(sermo).await?;
        return ok_type_id_cast(lines);
    }
    if TypeId::of::<T>() == TypeId::of::<Vec<u8>>() {
        let bytes = try_sermo_materialize_octeti_async(sermo).await?;
        return ok_type_id_cast(bytes);
    }
    if TypeId::of::<T>() == TypeId::of::<String>() {
        let text = try_sermo_materialize_textus_async(sermo).await?;
        return ok_type_id_cast(text);
    }
    try_sermo_materialize_scalar_async(sermo).await
}

fn ok_type_id_cast<T: 'static, U: 'static>(value: U) -> Result<T, FrameError> {
    use std::any::TypeId;
    if TypeId::of::<T>() != TypeId::of::<U>() {
        return Err(FrameError::new(
            "frame_materialize_auto_type_id_mismatch",
            "channel materialize_auto internal type-id cast mismatch",
        ));
    }
    // SAFETY: TypeId equality above guarantees T and U are the same type.
    let ptr = Box::into_raw(Box::new(value)).cast::<T>();
    Ok(unsafe { *Box::from_raw(ptr) })
}

async fn drain_remaining_then_err_async<T>(
    sermo: &mut Sermo,
    error: FrameError,
) -> Result<T, FrameError> {
    while let Some(frame) = sermo_recv_async(sermo).await {
        if frame.status.is_terminal() {
            break;
        }
    }
    let mut inner = lock_sermo(&sermo.inner);
    if !inner.incoming_drained {
        record_incoming_terminal(&mut inner, FrameStatus::Done);
    }
    Err(error)
}
