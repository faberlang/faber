use crate::runtime::EntryGpuStats;
use std::collections::HashMap;

/// Merge by name while retaining first-seen order and summing before rounding.
pub(super) fn merge_entry_gpu(
    into: &mut Vec<EntryGpuStats>,
    index: &mut HashMap<String, usize>,
    other: Vec<EntryGpuStats>,
) {
    for entry in other {
        if let Some(&i) = index.get(&entry.entry) {
            let known = &mut into[i];
            known.launches = known.launches.saturating_add(entry.launches);
            known.timed_launches = known.timed_launches.saturating_add(entry.timed_launches);
            let known_ns = if known.gpu_ns > 0 {
                known.gpu_ns
            } else {
                known.gpu_us.saturating_mul(1_000)
            };
            let other_ns = if entry.gpu_ns > 0 {
                entry.gpu_ns
            } else {
                entry.gpu_us.saturating_mul(1_000)
            };
            known.gpu_ns = known_ns.saturating_add(other_ns);
            known.gpu_us = known.gpu_ns / 1_000;
        } else {
            index.insert(entry.entry.clone(), into.len());
            into.push(entry);
        }
    }
}
