//! Public types and attempt/waiter handles for [`super::LazyOwner`].
use crate::agent_address::RuntimeId;
use crate::owner_key::{OwnerKey, OwnerKeyError};
use crate::owner_lifecycle::report::EntryHandle;
use std::sync::{Arc, Condvar, Mutex};

/// Observed state of a single key within a [`super::LazyOwner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LazyEntryState {
    /// Admitted key with no instance and no active construction attempt.
    Vacant,
    /// Exactly one construction attempt is currently in flight.
    Constructing,
    /// Fully initialized instance is published and live.
    Ready,
    /// Most recent attempt failed; failure is cached until explicit `retry`.
    Failed,
    /// Owner is closing/closed or entry teardown has run.
    Closed,
}

/// Cached failure summary recorded when a lazy construction attempt does not succeed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InitFailure<E> {
    /// The factory returned `Err(e)`.
    Factory(E),
    /// The factory panicked during execution; no partial entry was published.
    Panicked,
    /// An [`AttemptGuard`] was dropped before reporting an outcome.
    Abandoned,
}

/// Explicit rejection returned by lazy owner lookup, construction, retry, and borrow calls.
#[derive(Debug, PartialEq, Eq)]
pub enum LazyOwnerError<E> {
    /// Key validation failed (domain mismatch, invalid point, or unaffordable).
    Key(OwnerKeyError),
    /// Owner is closing or closed.
    OwnerClosed,
    /// Handle or ticket belongs to another owner/revision or superseded generation.
    StaleHandle,
    /// Entry holds an incompatible active borrow (including same-thread re-entrancy).
    ConcurrentMutation,
    /// Entry is not currently readable/writable (closing/closed or poisoned).
    EntryUnavailable,
    /// `get` was called on a `vacant` key (peeks never start construction).
    NotInitialized,
    /// Construction failed or a cached failure was observed without implicit retry.
    InitFailed(InitFailure<E>),
    /// Waiter was cancelled before the in-flight attempt settled.
    Cancelled,
    /// Re-entrant lookup or cross-key wait cycle detected inside active construction.
    RecursiveInit,
    /// `retry` was called on a `vacant` key.
    NotFailed,
    /// `retry` was called on an already `ready` key.
    AlreadyInitialized,
}

/// Opaque ticket allowing an external thread to cancel one specific waiter.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WaiterTicket {
    pub(super) id: u64,
    pub(super) owner_id: RuntimeId,
}

/// Cooperative cancellation signal delivered to an in-flight lazy factory.
///
/// Lock order: leaf lock; never acquires the owner metadata lock.
#[derive(Clone, Debug)]
pub struct AttemptCancel {
    inner: Arc<(Mutex<bool>, Condvar)>,
}

impl AttemptCancel {
    #[must_use]
    pub(super) fn new() -> Self {
        Self {
            inner: Arc::new((Mutex::new(false), Condvar::new())),
        }
    }

    pub(super) fn cancel(&self) {
        let mut flag = self
            .inner
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *flag = true;
        self.inner.1.notify_all();
    }

    /// True once owner shutdown has requested cooperative cancellation.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        *self
            .inner
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Block until cooperative cancellation is signalled by owner shutdown.
    pub fn wait_cancelled(&self) {
        let mut flag = self
            .inner
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !*flag {
            flag = self
                .inner
                .1
                .wait(flag)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// Outcome of claiming a key for lazy construction or joining an existing attempt.
#[derive(Debug)]
pub enum LazyClaim<'o, T, E: Clone, C: Clone> {
    /// Entry is already initialized and ready.
    Ready(EntryHandle),
    /// Caller owns the sole in-flight attempt for this key and must drive it.
    Start(AttemptGuard<'o, T, E, C>),
    /// Another attempt is already in flight; caller's waiter ticket is attached.
    Waiting,
}

/// Single-use ownership token for one in-flight lazy construction attempt.
///
/// Dropping this guard without calling [`Self::run`] or [`Self::finish`] settles
/// the attempt as [`InitFailure::Abandoned`] so waiters never hang permanently.
pub struct AttemptGuard<'o, T, E: Clone, C: Clone> {
    owner: &'o super::LazyOwner<T, E, C>,
    key: OwnerKey,
    attempt_id: u64,
    cancel: AttemptCancel,
    finished: bool,
}

impl<T, E: Clone, C: Clone> std::fmt::Debug for AttemptGuard<'_, T, E, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttemptGuard")
            .field("key", &self.key)
            .field("attempt_id", &self.attempt_id)
            .field("finished", &self.finished)
            .finish()
    }
}

impl<'o, T, E: Clone, C: Clone> AttemptGuard<'o, T, E, C> {
    pub(super) fn new(
        owner: &'o super::LazyOwner<T, E, C>,
        key: OwnerKey,
        attempt_id: u64,
        cancel: AttemptCancel,
    ) -> Self {
        Self {
            owner,
            key,
            attempt_id,
            cancel,
            finished: false,
        }
    }

    /// Logical key owned by this construction attempt.
    #[must_use]
    pub fn key(&self) -> &OwnerKey {
        &self.key
    }

    /// Cooperative cancellation token signalled when the owner begins closing.
    #[must_use]
    pub fn cancel_token(&self) -> AttemptCancel {
        self.cancel.clone()
    }

    /// Execute `factory` on the calling thread with recursion/cycle tracking
    /// and panic containment, settling the attempt with the outcome.
    pub fn run(
        self,
        factory: impl FnOnce(&OwnerKey, &AttemptCancel) -> Result<T, E>,
    ) -> Result<EntryHandle, LazyOwnerError<E>> {
        self.owner
            .bind_attempt_thread(&self.key, self.attempt_id, std::thread::current().id());
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            factory(&self.key, &self.cancel)
        }));
        let result = match outcome {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(error)) => Err(InitFailure::Factory(error)),
            Err(_) => Err(InitFailure::Panicked),
        };
        self.finish_internal(result)
    }

    /// Deliver an explicit construction result for this attempt.
    ///
    /// If the owner began closing while the attempt ran, any `Ok(value)` is
    /// passed to the owner's destructor and never published.
    pub fn finish(self, result: Result<T, E>) -> Result<EntryHandle, LazyOwnerError<E>> {
        self.finish_internal(result.map_err(InitFailure::Factory))
    }

    fn finish_internal(
        mut self,
        result: Result<T, InitFailure<E>>,
    ) -> Result<EntryHandle, LazyOwnerError<E>> {
        self.finished = true;
        self.owner
            .finish_attempt(&self.key, self.attempt_id, result)
    }
}

impl<T, E: Clone, C: Clone> Drop for AttemptGuard<'_, T, E, C> {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            drop(self.owner.finish_attempt(
                &self.key,
                self.attempt_id,
                Err(InitFailure::Abandoned),
            ));
        }
    }
}

pub(super) enum WaitOutcome<E> {
    Ready(u64),
    Failed(InitFailure<E>),
    Cancelled,
    OwnerClosed,
}
