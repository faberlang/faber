//! Opt-in adapter binding [`ManagedOwner`] logical instance keys to hosted
//! [`HostedDriver`] session admissions and [`MockOwnerResolver`] placement epochs.
//!
//! Keeps generic owner modules (`owner_key`, `owner_lifecycle`, `owner_address`)
//! completely independent of hosted sessions, and performs no transport,
//! external call, or production scheduling changes in `hosted/driver.rs` or
//! `hosted/children.rs`.

use crate::hosted::HostedSession;
use crate::hosted::driver::{AdmissionError, HostedDriver, SessionHandle, SessionPoll};
use crate::owner_address::{
    AddressError, DomainRevision, MockOwnerResolver, OwnerAddress, OwnerId, OwnerResolver,
    PlacementEpoch, PlacementMetadata, ResolveResult, RoutedAddress,
};
use crate::owner_key::{OwnerDomain, OwnerKey};
use crate::owner_lifecycle::{
    CleanupError, CloseOutcome, CloseReport, EntryHandle, ManagedOwner, OwnerLifecycleError,
    UnconfirmedTeardown,
};
use std::collections::HashMap;

/// Structured error carried in [`CloseReport`] for session teardown failures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionCloseError {
    pub message: String,
}

impl SessionCloseError {
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Snapshot of a completed [`HostedSession`] output stored in a slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionOutputSummary {
    pub result: Result<i64, String>,
    pub stdout: String,
    pub stderr: String,
}

impl SessionOutputSummary {
    fn from_output(output: &crate::hosted::SessionOutput) -> Self {
        Self {
            result: output.result.clone(),
            stdout: output.stdout.clone(),
            stderr: output.stderr.clone(),
        }
    }
}

/// Lifecycle state of the hosted session bound to one logical owner slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionSlotState {
    Vacant,
    Admitted,
    Completed,
    Closed,
    Unconfirmed { reason: String },
}

/// Read-only view of a logical session slot observed through an [`EntryHandle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionSnapshot {
    pub address: OwnerAddress,
    pub session_handle: Option<SessionHandle>,
    pub placement_epoch: Option<PlacementEpoch>,
    pub state: SessionSlotState,
    pub polls: u64,
    pub rebinds: u64,
    pub notes: Vec<String>,
    pub last_output: Option<SessionOutputSummary>,
}

/// Mutable host-local state stored per logical key inside [`ManagedOwner`].
///
/// The durable [`OwnerAddress`] stays fixed across close and rebind; the
/// ephemeral [`SessionHandle`] and separate [`PlacementEpoch`] update on
/// each admission.
#[derive(Debug)]
pub struct SessionSlot {
    address: OwnerAddress,
    session_handle: Option<SessionHandle>,
    placement_epoch: Option<PlacementEpoch>,
    state: SessionSlotState,
    polls: u64,
    rebinds: u64,
    notes: Vec<String>,
    last_output: Option<SessionOutputSummary>,
}

impl SessionSlot {
    fn vacant(address: OwnerAddress) -> Self {
        Self {
            address,
            session_handle: None,
            placement_epoch: None,
            state: SessionSlotState::Vacant,
            polls: 0,
            rebinds: 0,
            notes: Vec::new(),
            last_output: None,
        }
    }

    fn snapshot(&self) -> SessionSnapshot {
        SessionSnapshot {
            address: self.address.clone(),
            session_handle: self.session_handle,
            placement_epoch: self.placement_epoch,
            state: self.state.clone(),
            polls: self.polls,
            rebinds: self.rebinds,
            notes: self.notes.clone(),
            last_output: self.last_output.clone(),
        }
    }
}

/// Process-local lease pairing a durable [`OwnerAddress`] with the placement
/// epoch and ephemeral [`SessionHandle`] issued at admission time.
///
/// Never put this type on the wire directly; use [`Self::routed_address`] to
/// carry only `(OwnerAddress, PlacementEpoch)`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct SessionLease {
    address: OwnerAddress,
    epoch: PlacementEpoch,
    session_handle: SessionHandle,
}

impl SessionLease {
    #[must_use]
    pub fn address(&self) -> &OwnerAddress {
        &self.address
    }

    #[must_use]
    pub const fn epoch(&self) -> PlacementEpoch {
        self.epoch
    }

    #[must_use]
    pub const fn session_handle(&self) -> SessionHandle {
        self.session_handle
    }

    /// Strip the process-local `SessionHandle` for wire-safe routing.
    #[must_use]
    pub fn routed_address(&self) -> RoutedAddress {
        RoutedAddress {
            address: self.address.clone(),
            epoch: self.epoch,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        address: OwnerAddress,
        epoch: PlacementEpoch,
        session_handle: SessionHandle,
    ) -> Self {
        Self {
            address,
            epoch,
            session_handle,
        }
    }
}

/// Explicit rejection returned by [`SessionAdapter`] operations.
#[derive(Debug, PartialEq, Eq)]
pub enum SessionAdapterError {
    Address(AddressError),
    Lifecycle(OwnerLifecycleError),
    Admission(AdmissionError),
    ResolverRejected(ResolveResult),
    AddressMismatch,
    AlreadyAdmitted,
    NotAdmitted,
    SessionClosed,
    UnconfirmedShutdown { reason: String },
    StaleSession,
    ShutdownNotConfirmed,
}

/// Outcome of closing one hosted session slot while keeping the owner open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionCloseResult {
    Confirmed {
        address: OwnerAddress,
        session_handle: SessionHandle,
    },
    Failed {
        address: OwnerAddress,
        session_handle: SessionHandle,
        error: SessionCloseError,
    },
    Unconfirmed {
        address: OwnerAddress,
        session_handle: SessionHandle,
        reason: String,
        error: Option<SessionCloseError>,
    },
}

/// Outcome of one [`SessionAdapter::poll_next`] step against a [`HostedDriver`].
pub enum PollOutcome {
    /// No session was ready to poll.
    Idle,
    /// Polled a live session managed by this adapter's owner.
    Managed {
        address: OwnerAddress,
        session_handle: SessionHandle,
        epoch: Option<PlacementEpoch>,
        poll: SessionPoll,
    },
    /// Polled a session not belonging to this adapter's owner (left untouched).
    Unrelated {
        session_handle: SessionHandle,
        poll: SessionPoll,
    },
    /// Polled a session that had already been closed, rebound, or invalidated.
    Stale {
        session_handle: SessionHandle,
        poll: SessionPoll,
    },
}

/// Per-owner opt-in adapter mapping logical [`EntryHandle`]s to ephemeral
/// [`SessionHandle`]s in a caller-owned [`HostedDriver`].
///
/// Two adapters over distinct owners share no mutable state even when driving
/// the same thread-affine [`HostedDriver`].
pub struct SessionAdapter {
    owner_id: OwnerId,
    by_session: HashMap<SessionHandle, EntryHandle>,
}

impl SessionAdapter {
    /// Create an adapter bound to `owner_id`.
    #[must_use]
    pub fn new(owner_id: OwnerId) -> Self {
        Self {
            owner_id,
            by_session: HashMap::new(),
        }
    }

    /// Initialize an eager owner of vacant [`SessionSlot`]s and register its
    /// namespace/revision with `resolver`. Performs zero driver admissions.
    pub fn init_owner<'a>(
        domain: OwnerDomain<'a>,
        resolver: &mut MockOwnerResolver,
    ) -> Result<
        (
            OwnerDomain<'a>,
            ManagedOwner<SessionSlot, SessionCloseError>,
            Self,
        ),
        SessionAdapterError,
    > {
        let owner_id = OwnerId::from_runtime_id(domain.owner());
        let revision = DomainRevision::from_snapshot(domain.revision());
        let (domain, owner) = ManagedOwner::init(
            domain,
            |key, _coords| {
                let address = OwnerAddress::from_owner_key(key)?;
                Ok(SessionSlot::vacant(address))
            },
            |_key, _slot| Ok::<(), ()>(()),
        )
        .map_err(|err| match err {
            crate::owner_key::EagerInitError::Domain(_)
            | crate::owner_key::EagerInitError::DecodeFailed { .. } => {
                SessionAdapterError::Address(AddressError::InvalidCanonicalKey)
            }
            crate::owner_key::EagerInitError::InitFailed { cause, .. } => {
                SessionAdapterError::Address(cause)
            }
        })?;
        resolver
            .register_owner(owner_id.clone(), revision)
            .map_err(SessionAdapterError::Address)?;
        Ok((domain, owner, Self::new(owner_id)))
    }

    /// Owner namespace bound to this adapter.
    #[must_use]
    pub fn owner_id(&self) -> &OwnerId {
        &self.owner_id
    }

    /// Number of live sessions currently tracked by this adapter.
    #[must_use]
    pub fn active_sessions(&self) -> usize {
        self.by_session.len()
    }

    /// Inspect a logical slot through any valid [`EntryHandle`].
    pub fn snapshot(
        &self,
        owner: &ManagedOwner<SessionSlot, SessionCloseError>,
        entry: &EntryHandle,
    ) -> Result<SessionSnapshot, SessionAdapterError> {
        owner
            .with_ref(entry, SessionSlot::snapshot)
            .map_err(SessionAdapterError::Lifecycle)
    }

    /// Admit the first hosted session for a `Vacant` logical slot and bind its
    /// durable [`OwnerAddress`] in `resolver` at [`PlacementEpoch::INITIAL`].
    pub fn admit(
        &mut self,
        owner: &ManagedOwner<SessionSlot, SessionCloseError>,
        entry: &EntryHandle,
        resolver: &mut MockOwnerResolver,
        metadata: PlacementMetadata,
        driver: &mut HostedDriver,
        session: HostedSession,
    ) -> Result<SessionLease, SessionAdapterError> {
        let address = owner
            .with_ref(entry, |slot| match &slot.state {
                SessionSlotState::Vacant => Ok(slot.address.clone()),
                SessionSlotState::Admitted => Err(SessionAdapterError::AlreadyAdmitted),
                SessionSlotState::Completed | SessionSlotState::Closed => {
                    Err(SessionAdapterError::SessionClosed)
                }
                SessionSlotState::Unconfirmed { reason } => {
                    Err(SessionAdapterError::UnconfirmedShutdown {
                        reason: reason.clone(),
                    })
                }
            })
            .map_err(SessionAdapterError::Lifecycle)??;

        let session_handle = driver
            .admit(session)
            .map_err(SessionAdapterError::Admission)?;
        let epoch = match resolver.bind(&address, metadata) {
            Ok(epoch) => epoch,
            Err(err) => {
                driver.cancel(session_handle);
                return Err(SessionAdapterError::Address(err));
            }
        };

        let commit = owner
            .with_mut(entry, |slot| {
                if slot.state != SessionSlotState::Vacant {
                    return Err(SessionAdapterError::AlreadyAdmitted);
                }
                slot.session_handle = Some(session_handle);
                slot.placement_epoch = Some(epoch);
                slot.state = SessionSlotState::Admitted;
                Ok(())
            })
            .map_err(SessionAdapterError::Lifecycle)
            .and_then(|res| res);

        if let Err(err) = commit {
            driver.cancel(session_handle);
            if resolver.unbind(&address).is_err() {
                return Err(SessionAdapterError::ShutdownNotConfirmed);
            }
            return Err(err);
        }

        self.by_session.insert(session_handle, entry.clone());
        Ok(SessionLease {
            address,
            epoch,
            session_handle,
        })
    }

    /// Rebind a `Closed` or `Completed` logical slot to a new hosted session,
    /// advancing the resolver placement epoch via checked addition.
    ///
    /// Refuses `Vacant`, `Admitted`, and `Unconfirmed` slots.
    pub fn rebind(
        &mut self,
        owner: &ManagedOwner<SessionSlot, SessionCloseError>,
        entry: &EntryHandle,
        resolver: &mut MockOwnerResolver,
        metadata: PlacementMetadata,
        driver: &mut HostedDriver,
        session: HostedSession,
    ) -> Result<SessionLease, SessionAdapterError> {
        let address = owner
            .with_ref(entry, |slot| match &slot.state {
                SessionSlotState::Closed | SessionSlotState::Completed => Ok(slot.address.clone()),
                SessionSlotState::Vacant => Err(SessionAdapterError::NotAdmitted),
                SessionSlotState::Admitted => Err(SessionAdapterError::AlreadyAdmitted),
                SessionSlotState::Unconfirmed { reason } => {
                    Err(SessionAdapterError::UnconfirmedShutdown {
                        reason: reason.clone(),
                    })
                }
            })
            .map_err(SessionAdapterError::Lifecycle)??;

        let session_handle = driver
            .admit(session)
            .map_err(SessionAdapterError::Admission)?;
        let epoch = match resolver.relocate(&address, metadata) {
            Ok(epoch) => epoch,
            Err(err) => {
                driver.cancel(session_handle);
                return Err(SessionAdapterError::Address(err));
            }
        };

        let commit = owner
            .with_mut(entry, |slot| match &slot.state {
                SessionSlotState::Closed | SessionSlotState::Completed => {
                    slot.session_handle = Some(session_handle);
                    slot.placement_epoch = Some(epoch);
                    slot.state = SessionSlotState::Admitted;
                    slot.rebinds = slot.rebinds.saturating_add(1);
                    slot.last_output = None;
                    Ok(())
                }
                SessionSlotState::Vacant => Err(SessionAdapterError::NotAdmitted),
                SessionSlotState::Admitted => Err(SessionAdapterError::AlreadyAdmitted),
                SessionSlotState::Unconfirmed { reason } => {
                    Err(SessionAdapterError::UnconfirmedShutdown {
                        reason: reason.clone(),
                    })
                }
            })
            .map_err(SessionAdapterError::Lifecycle)
            .and_then(|res| res);

        if let Err(err) = commit {
            driver.cancel(session_handle);
            return Err(err);
        }

        self.by_session.insert(session_handle, entry.clone());
        Ok(SessionLease {
            address,
            epoch,
            session_handle,
        })
    }

    /// Deliver a note guarded by owner handle liveness, resolver epoch check,
    /// and exact active session handle match. Rejected calls never mutate state.
    pub fn deliver_note(
        &self,
        owner: &ManagedOwner<SessionSlot, SessionCloseError>,
        entry: &EntryHandle,
        resolver: &mut MockOwnerResolver,
        lease: &SessionLease,
        note: impl Into<String>,
    ) -> Result<PlacementEpoch, SessionAdapterError> {
        let expected_address =
            OwnerAddress::from_owner_key(entry.key()).map_err(SessionAdapterError::Address)?;
        if lease.address != expected_address {
            return Err(SessionAdapterError::AddressMismatch);
        }
        match resolver.resolve(&lease.address, lease.epoch) {
            ResolveResult::Bound { .. } => {}
            other => return Err(SessionAdapterError::ResolverRejected(other)),
        }
        let note = note.into();
        owner
            .with_mut(entry, |slot| {
                if slot.address != lease.address {
                    return Err(SessionAdapterError::AddressMismatch);
                }
                match &slot.state {
                    SessionSlotState::Admitted => {}
                    SessionSlotState::Vacant => return Err(SessionAdapterError::NotAdmitted),
                    SessionSlotState::Completed | SessionSlotState::Closed => {
                        return Err(SessionAdapterError::SessionClosed);
                    }
                    SessionSlotState::Unconfirmed { reason } => {
                        return Err(SessionAdapterError::UnconfirmedShutdown {
                            reason: reason.clone(),
                        });
                    }
                }
                if slot.session_handle != Some(lease.session_handle)
                    || slot.placement_epoch != Some(lease.epoch)
                {
                    return Err(SessionAdapterError::StaleSession);
                }
                let epoch = resolver
                    .write(&lease.address, lease.epoch, note.clone())
                    .map_err(SessionAdapterError::ResolverRejected)?;
                slot.notes.push(note);
                Ok(epoch)
            })
            .map_err(SessionAdapterError::Lifecycle)
            .and_then(|res| res)
    }

    /// Poll one ready session from `driver`. Sessions belonging to other owners
    /// or admitted directly are reported as [`PollOutcome::Unrelated`].
    pub fn poll_next(
        &mut self,
        owner: &ManagedOwner<SessionSlot, SessionCloseError>,
        driver: &mut HostedDriver,
    ) -> PollOutcome {
        let Some((session_handle, poll)) = driver.poll_next() else {
            return PollOutcome::Idle;
        };
        let Some(entry_handle) = self.by_session.get(&session_handle).cloned() else {
            return PollOutcome::Unrelated {
                session_handle,
                poll,
            };
        };
        let summary = match &poll {
            SessionPoll::Pending => None,
            SessionPoll::Complete(output) => Some(SessionOutputSummary::from_output(output)),
        };
        let is_complete = summary.is_some();
        let recorded = owner.with_mut(&entry_handle, |slot| {
            if slot.session_handle != Some(session_handle)
                || slot.state != SessionSlotState::Admitted
            {
                return None;
            }
            slot.polls = slot.polls.saturating_add(1);
            if let Some(output_summary) = summary {
                slot.last_output = Some(output_summary);
                slot.session_handle = None;
                slot.state = SessionSlotState::Completed;
            }
            Some((slot.address.clone(), slot.placement_epoch))
        });
        if is_complete {
            self.by_session.remove(&session_handle);
        }
        match recorded {
            Ok(Some((address, epoch))) => PollOutcome::Managed {
                address,
                session_handle,
                epoch,
                poll,
            },
            Ok(None) | Err(_) => {
                self.by_session.remove(&session_handle);
                PollOutcome::Stale {
                    session_handle,
                    poll,
                }
            }
        }
    }

    /// Cancel one admitted session while leaving its owner open and its
    /// logical binding intact for a later epoch-advancing [`Self::rebind`].
    pub fn close_session(
        &mut self,
        owner: &ManagedOwner<SessionSlot, SessionCloseError>,
        entry: &EntryHandle,
        driver: &mut HostedDriver,
        mut confirm: impl FnMut(&OwnerAddress, SessionHandle) -> CloseOutcome<SessionCloseError>,
    ) -> Result<SessionCloseResult, SessionAdapterError> {
        let (address, session_handle) = owner
            .with_mut(entry, |slot| match &slot.state {
                SessionSlotState::Admitted => match slot.session_handle.take() {
                    Some(handle) => Ok((slot.address.clone(), handle)),
                    None => Err(SessionAdapterError::NotAdmitted),
                },
                SessionSlotState::Vacant => Err(SessionAdapterError::NotAdmitted),
                SessionSlotState::Completed | SessionSlotState::Closed => {
                    Err(SessionAdapterError::SessionClosed)
                }
                SessionSlotState::Unconfirmed { reason } => {
                    Err(SessionAdapterError::UnconfirmedShutdown {
                        reason: reason.clone(),
                    })
                }
            })
            .map_err(SessionAdapterError::Lifecycle)??;

        self.by_session.remove(&session_handle);
        driver.cancel(session_handle);
        let outcome = confirm(&address, session_handle);
        let next_state = match &outcome {
            CloseOutcome::Confirmed | CloseOutcome::Failed(_) => SessionSlotState::Closed,
            CloseOutcome::Unconfirmed { reason, .. } => SessionSlotState::Unconfirmed {
                reason: reason.clone(),
            },
        };
        owner
            .with_mut(entry, |slot| {
                slot.state = next_state;
            })
            .map_err(SessionAdapterError::Lifecycle)?;

        Ok(match outcome {
            CloseOutcome::Confirmed => SessionCloseResult::Confirmed {
                address,
                session_handle,
            },
            CloseOutcome::Failed(error) => SessionCloseResult::Failed {
                address,
                session_handle,
                error,
            },
            CloseOutcome::Unconfirmed { reason, error } => SessionCloseResult::Unconfirmed {
                address,
                session_handle,
                reason,
                error,
            },
        })
    }

    /// Record independent confirmation that an open owner's unconfirmed slot
    /// has finished stopping, allowing a later [`Self::rebind`].
    pub fn confirm_session_shutdown(
        &self,
        owner: &ManagedOwner<SessionSlot, SessionCloseError>,
        entry: &EntryHandle,
    ) -> Result<bool, SessionAdapterError> {
        owner
            .with_mut(entry, |slot| {
                if matches!(slot.state, SessionSlotState::Unconfirmed { .. }) {
                    slot.state = SessionSlotState::Closed;
                    true
                } else {
                    false
                }
            })
            .map_err(SessionAdapterError::Lifecycle)
    }

    /// Close the entire owner in deterministic LIFO order, cancelling only this
    /// adapter's sessions in `driver`, preserving every cleanup error and
    /// unconfirmed teardown, and sealing the owner in `resolver`.
    pub fn close_owner(
        &mut self,
        owner: &ManagedOwner<SessionSlot, SessionCloseError>,
        resolver: &mut MockOwnerResolver,
        driver: &mut HostedDriver,
        mut confirm: impl FnMut(&OwnerAddress, SessionHandle) -> CloseOutcome<SessionCloseError>,
    ) -> CloseReport<SessionCloseError> {
        let by_session = &mut self.by_session;
        let mut report = owner.close(|_key, mut slot| {
            if let Some(session_handle) = slot.session_handle.take() {
                by_session.remove(&session_handle);
                driver.cancel(session_handle);
                return confirm(&slot.address, session_handle);
            }
            match slot.state {
                SessionSlotState::Unconfirmed { reason } => CloseOutcome::Unconfirmed {
                    reason,
                    error: None,
                },
                SessionSlotState::Vacant
                | SessionSlotState::Admitted
                | SessionSlotState::Completed
                | SessionSlotState::Closed => CloseOutcome::Confirmed,
            }
        });
        if let Err(err) = resolver.close_owner(&self.owner_id) {
            let reason = format!("resolver close failed: {err:?}");
            report.errors.push(CleanupError {
                key: None,
                source: "resolver".to_owned(),
                error: SessionCloseError::new(reason.clone()),
            });
            report.unconfirmed.push(UnconfirmedTeardown {
                key: None,
                source: "resolver".to_owned(),
                reason,
            });
        }
        report
    }

    /// Confirm an unconfirmed entry after [`Self::close_owner`].
    #[must_use]
    pub fn confirm_owner_unconfirmed(
        &self,
        owner: &ManagedOwner<SessionSlot, SessionCloseError>,
        key: &OwnerKey,
    ) -> bool {
        owner.confirm_unconfirmed(key)
    }
}

#[cfg(test)]
#[path = "owner_session_adapter_test.rs"]
mod tests;
