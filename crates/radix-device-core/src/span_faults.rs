//! Pure deferred-fault bookkeeping; drivers execute the returned runs.
use super::PendingFault;
use std::collections::BTreeMap;

impl<L> super::lifecycle::BufferTable<L, Vec<PendingFault>> {
    pub(super) fn defer_faults(&mut self, ranges: &[(u64, u64, u64)], records: bool, entry: &str) {
        defer(&mut self.faults, ranges, records, entry);
    }

    pub(super) fn prepare_faults(&self, buffer: u64, offset: u64, len: u64) -> FaultPlan {
        prepare(&self.faults, buffer, offset, len)
    }

    pub(super) fn finish_faults(&mut self, plan: FaultPlan, succeeded: bool) {
        plan.finish(&mut self.faults, succeeded);
    }

    pub(super) fn overwrite_faults(&mut self, buffer: u64, offset: u64, len: u64) {
        overwrite(&mut self.faults, buffer, offset, len);
    }
}

type Ledger = BTreeMap<u64, Vec<PendingFault>>;

pub(super) fn defer(ledger: &mut Ledger, ranges: &[(u64, u64, u64)], records: bool, entry: &str) {
    for &(buffer, offset, len) in ranges {
        if len == 0 {
            continue;
        }
        let pending = ledger.entry(buffer).or_default();
        match pending.last_mut() {
            Some(last) if last.end() == offset && last.records == records => last.len += len,
            Some(_) | None => pending.push(PendingFault {
                offset,
                len,
                entry: entry.to_owned(),
                records,
            }),
        }
    }
}

/// A snapshot of the affected buffer. Driver calls do not mutate the fault
/// ledger; the result is committed atomically after all combines complete.
pub(super) struct FaultPlan {
    buffer: u64,
    hit: Vec<PendingFault>,
    keep: Vec<PendingFault>,
    runs: Vec<PendingFault>,
}

impl FaultPlan {
    pub(super) fn is_empty(&self) -> bool {
        self.hit.is_empty()
    }

    pub(super) fn runs(&self) -> &[PendingFault] {
        &self.runs
    }

    #[cfg(test)]
    pub(super) fn hits(&self) -> &[PendingFault] {
        &self.hit
    }

    pub(super) fn finish(self, ledger: &mut Ledger, succeeded: bool) {
        let mut keep = self.keep;
        if !succeeded {
            // Preserve the old retry ordering, including unselected records.
            keep.extend(self.hit);
            keep.sort_by_key(|fault| fault.offset);
        }
        if keep.is_empty() {
            ledger.remove(&self.buffer);
        } else {
            ledger.insert(self.buffer, keep);
        }
    }
}

pub(super) fn prepare(ledger: &Ledger, buffer: u64, offset: u64, len: u64) -> FaultPlan {
    let end = offset.saturating_add(len);
    let (mut hit, keep): (Vec<_>, Vec<_>) = ledger
        .get(&buffer)
        .into_iter()
        .flatten()
        .cloned()
        .partition(|fault| fault.overlaps(offset, end));
    hit.sort_by_key(|fault| fault.offset);
    let mut runs: Vec<PendingFault> = Vec::with_capacity(hit.len());
    for fault in hit.iter().cloned() {
        match runs.last_mut() {
            Some(run) if fault.offset <= run.end() && fault.records == run.records => {
                run.len = run.len.max(fault.end() - run.offset);
            }
            Some(_) | None => runs.push(fault),
        }
    }
    FaultPlan {
        buffer,
        hit,
        keep,
        runs,
    }
}

pub(super) fn overwrite(ledger: &mut Ledger, buffer: u64, offset: u64, len: u64) {
    let end = offset.saturating_add(len);
    if let Some(pending) = ledger.get_mut(&buffer) {
        pending.retain(|fault| !(offset <= fault.offset && fault.end() <= end));
        if pending.is_empty() {
            ledger.remove(&buffer);
        }
    }
}
