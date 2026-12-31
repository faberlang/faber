//! Deterministic, idempotent LIFO shutdown and late-completion disposal for [`LazyOwner`].
use super::{LazyOwner, SlotStatus};
use crate::owner_key::OwnerKey;
use crate::owner_lifecycle::report::{
    CleanupError, CloseOutcome, CloseReport, OwnerPhase, record_unconfirmed,
};
use radix_types::space_count::SpaceCount;
use std::sync::{Arc, TryLockError};
use std::thread::ThreadId;

pub(super) enum LateOutcome<C> {
    Confirmed,
    Failed(C),
    Unconfirmed { reason: String, error: Option<C> },
    Cancelled,
}

impl<T, E: Clone, C: Clone> LazyOwner<T, E, C> {
    /// Seal admission, wake waiters with `OwnerClosed`, signal cooperative
    /// cancellation, wait for active borrows and in-flight attempts on other
    /// threads, and destroy ready entries once in LIFO creation order. Idempotent.
    pub fn close(&self) -> CloseReport<C> {
        self.close_impl(true)
    }

    /// Same as [`Self::close`], without waiting for still-running in-flight
    /// factories. Still-running attempts are marked unconfirmed immediately;
    /// if they later return `Ok(value)`, the destructor runs and never publishes.
    pub fn close_nowait(&self) -> CloseReport<C> {
        self.close_impl(false)
    }

    /// Return the recorded close report once shutdown has finalized.
    #[must_use]
    pub fn report(&self) -> Option<CloseReport<C>> {
        self.lock_state().close_report.clone()
    }

    /// Confirm that a previously unconfirmed entry teardown has finished.
    /// Refuses entries whose destructor never ran or were already confirmed.
    pub fn confirm_unconfirmed(&self, key: &OwnerKey) -> bool {
        let mut state = self.lock_state();
        if state.phase != OwnerPhase::Closed || !self.key_matches_domain(key) {
            return false;
        }
        let Some(SlotStatus::Closed {
            teardown_invoked: true,
            unconfirmed: true,
        }) = state.slots.get(key.ordinal()).map(|s| &s.status)
        else {
            return false;
        };
        let Some(report) = state.close_report.as_mut() else {
            return false;
        };
        let Some(pos) = report
            .unconfirmed
            .iter()
            .position(|item| item.key.as_ref() == Some(key) && item.source == "entry")
        else {
            return false;
        };
        report.unconfirmed.remove(pos);
        if !report
            .errors
            .iter()
            .any(|err| err.key.as_ref() == Some(key) && err.source == "entry")
        {
            report.confirmed_entries += 1;
        }
        if let Some(slot) = state.slots.get_mut(key.ordinal()) {
            slot.status = SlotStatus::Closed {
                teardown_invoked: true,
                unconfirmed: false,
            };
        }
        true
    }

    fn close_impl(&self, wait_for_in_flight: bool) -> CloseReport<C> {
        let thread = std::thread::current().id();
        let (lifo_ordinals, in_flight_ordinals) = match self.begin_close(thread) {
            Ok(work) => work,
            Err(report) => return report,
        };
        let mut report = CloseReport::empty();
        for ordinal in lifo_ordinals.into_iter().rev() {
            self.close_ready_entry(&ordinal, thread, &mut report);
        }
        for ordinal in in_flight_ordinals {
            self.settle_in_flight(&ordinal, thread, wait_for_in_flight, &mut report);
        }
        let mut state = self.lock_state();
        for (key, outcome) in std::mem::take(&mut state.late_outcomes) {
            remove_entry_unconfirmed(&mut report, &key);
            apply_late_outcome(key, outcome, &mut report);
        }
        state.phase = OwnerPhase::Closed;
        state.closing_thread = None;
        state.close_report = Some(report.clone());
        self.condvar.notify_all();
        report
    }

    fn begin_close(
        &self,
        thread: ThreadId,
    ) -> Result<(Vec<SpaceCount>, Vec<SpaceCount>), CloseReport<C>> {
        let mut state = self.lock_state();
        loop {
            match state.phase {
                OwnerPhase::Closed => {
                    return Err(state
                        .close_report
                        .clone()
                        .unwrap_or_else(CloseReport::empty));
                }
                OwnerPhase::Closing if state.closing_thread == Some(thread) => {
                    return Err(CloseReport::reentrant_close());
                }
                OwnerPhase::Closing => {
                    state = self
                        .condvar
                        .wait(state)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                OwnerPhase::Open => {
                    state.phase = OwnerPhase::Closing;
                    state.closing_thread = Some(thread);
                    let mut in_flight_ordinals = Vec::new();
                    let mut to_wake = Vec::new();
                    for (ordinal, slot) in &mut state.slots {
                        match &mut slot.status {
                            SlotStatus::Ready(_) => {
                                if let Some(next_gen) = slot.generation.checked_add(1) {
                                    slot.generation = next_gen;
                                }
                            }
                            SlotStatus::Constructing(in_flight) => {
                                in_flight.cancel.cancel();
                                in_flight_ordinals.push(ordinal.clone());
                                to_wake.extend(in_flight.waiters.drain(..).map(|w| w.id));
                            }
                            SlotStatus::Failed(_) | SlotStatus::Closed { .. } => {}
                        }
                    }
                    for waiter_id in to_wake {
                        state
                            .waiter_outcomes
                            .insert(waiter_id, super::WaitOutcome::OwnerClosed);
                    }
                    state.pre_cancelled.clear();
                    let creation_order = std::mem::take(&mut state.creation_order);
                    self.condvar.notify_all();
                    return Ok((creation_order, in_flight_ordinals));
                }
            }
        }
    }

    fn close_ready_entry(
        &self,
        ordinal: &SpaceCount,
        closing_thread: ThreadId,
        report: &mut CloseReport<C>,
    ) {
        let (key, cell, self_borrowed) = {
            let mut state = self.lock_state();
            loop {
                let Some(slot) = state.slots.get(ordinal) else {
                    return;
                };
                let SlotStatus::Ready(ready) = &slot.status else {
                    return;
                };
                if ready.active_writer.is_none() && ready.active_readers == 0 {
                    break (slot.key.clone(), Arc::clone(&ready.value), false);
                }
                if ready.active_writer == Some(closing_thread)
                    || ready.reader_threads.contains(&closing_thread)
                {
                    break (slot.key.clone(), Arc::clone(&ready.value), true);
                }
                state = self
                    .condvar
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };
        if self_borrowed {
            self.mark_closed_unconfirmed(
                ordinal,
                key,
                "entry actively borrowed on closing thread",
                report,
            );
            return;
        }
        let value = match cell.try_write() {
            Ok(mut guard) => guard.take(),
            Err(TryLockError::WouldBlock) => {
                self.mark_closed_unconfirmed(ordinal, key, "entry lock busy during close", report);
                return;
            }
            Err(TryLockError::Poisoned(_)) => {
                self.mark_closed_unconfirmed(
                    ordinal,
                    key,
                    "entry lock poisoned after panic",
                    report,
                );
                return;
            }
        };
        let Some(value) = value else {
            self.set_closed_status(ordinal, false, false);
            return;
        };
        self.set_closed_status(ordinal, true, false);
        match self.run_destroy(&key, value) {
            CloseOutcome::Confirmed => report.confirmed_entries += 1,
            CloseOutcome::Failed(error) => report.errors.push(CleanupError {
                key: Some(key),
                source: "entry".to_owned(),
                error,
            }),
            CloseOutcome::Unconfirmed { reason, error } => {
                self.set_closed_status(ordinal, true, true);
                record_unconfirmed(Some(key), "entry".to_owned(), reason, error, report);
            }
        }
    }

    fn settle_in_flight(
        &self,
        ordinal: &SpaceCount,
        closing_thread: ThreadId,
        wait_for_in_flight: bool,
        report: &mut CloseReport<C>,
    ) {
        let mut state = self.lock_state();
        loop {
            let Some(slot) = state.slots.get(ordinal) else {
                return;
            };
            let SlotStatus::Constructing(in_flight) = &slot.status else {
                return;
            };
            if !wait_for_in_flight || in_flight.owner_thread == Some(closing_thread) {
                let reason = if in_flight.owner_thread == Some(closing_thread) {
                    "in-flight factory on closing thread"
                } else {
                    "in-flight factory still running during close"
                };
                record_unconfirmed(
                    Some(slot.key.clone()),
                    "entry".to_owned(),
                    reason.to_owned(),
                    None,
                    report,
                );
                return;
            }
            state = self
                .condvar
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    pub(super) fn run_destroy(&self, key: &OwnerKey, value: T) -> CloseOutcome<C> {
        let mut destroy = self
            .destroy_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        destroy(key, value)
    }

    fn mark_closed_unconfirmed(
        &self,
        ordinal: &SpaceCount,
        key: OwnerKey,
        reason: &str,
        report: &mut CloseReport<C>,
    ) {
        self.set_closed_status(ordinal, false, true);
        record_unconfirmed(
            Some(key),
            "entry".to_owned(),
            reason.to_owned(),
            None,
            report,
        );
    }

    fn set_closed_status(&self, ordinal: &SpaceCount, teardown_invoked: bool, unconfirmed: bool) {
        if let Some(slot) = self.lock_state().slots.get_mut(ordinal) {
            slot.status = SlotStatus::Closed {
                teardown_invoked,
                unconfirmed,
            };
        }
    }
}

pub(super) fn remove_entry_unconfirmed<C>(report: &mut CloseReport<C>, key: &OwnerKey) {
    if let Some(pos) = report
        .unconfirmed
        .iter()
        .position(|item| item.key.as_ref() == Some(key) && item.source == "entry")
    {
        report.unconfirmed.remove(pos);
    }
}

pub(super) fn apply_late_outcome<C>(
    key: OwnerKey,
    outcome: LateOutcome<C>,
    report: &mut CloseReport<C>,
) {
    match outcome {
        LateOutcome::Confirmed => report.confirmed_entries += 1,
        LateOutcome::Failed(error) => report.errors.push(CleanupError {
            key: Some(key),
            source: "entry".to_owned(),
            error,
        }),
        LateOutcome::Unconfirmed { reason, error } => {
            record_unconfirmed(Some(key), "entry".to_owned(), reason, error, report);
        }
        LateOutcome::Cancelled => {}
    }
}
