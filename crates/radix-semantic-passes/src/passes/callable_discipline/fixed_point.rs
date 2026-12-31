//! Fixed-point propagation for callable discipline facts.
//!
//! Fact collection and diagnostic enforcement are deliberately separate: this
//! module does not decide which operations are pure or static.

use handroll::FxHashMap;
pub use radix_semantic_core::passes::shared::{
    CallableDiscipline, CallableDisciplineReport, CallableKey, Discipline,
};

pub struct CallableFacts {
    pub authored: Discipline,
    /// Local effects and external signature contracts, already intersected.
    pub intrinsic: Discipline,
    /// Same-module callees only.
    pub callees: Vec<CallableKey>,
}

/// Compute the greatest fixed point. Missing local targets are conservative.
pub(super) fn settle(facts: &FxHashMap<CallableKey, CallableFacts>) -> CallableDisciplineReport {
    let mut report: CallableDisciplineReport = facts
        .iter()
        .map(|(&key, fact)| {
            (
                key,
                CallableDiscipline {
                    authored: fact.authored,
                    settled: Discipline::TOP,
                },
            )
        })
        .collect();
    loop {
        let mut changed = false;
        for (&key, fact) in facts {
            let mut next = fact.intrinsic;
            for callee in &fact.callees {
                next.intersect(report.get(callee).map_or(
                    Discipline {
                        is_pure: false,
                        is_static: false,
                    },
                    |entry| entry.settled,
                ));
            }
            if let Some(entry) = report.get_mut(&key)
                && entry.settled != next
            {
                entry.settled = next;
                changed = true;
            }
        }
        if !changed {
            return report;
        }
    }
}

#[cfg(test)]
#[path = "fixed_point_test.rs"]
mod fixed_point_test;
