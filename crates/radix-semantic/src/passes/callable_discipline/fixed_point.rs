//! Fixed-point propagation for callable discipline facts.
//!
//! Fact collection and diagnostic enforcement are deliberately separate: this
//! module does not decide which operations are pure or static.

use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::Symbol;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::passes) struct Discipline {
    pub is_pure: bool,
    pub is_static: bool,
}

impl Discipline {
    const TOP: Self = Self {
        is_pure: true,
        is_static: true,
    };

    fn intersect(&mut self, other: Self) {
        self.is_pure &= other.is_pure;
        self.is_static &= other.is_static;
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::passes) enum CallableKey {
    Function(DefId),
    Method(DefId, Symbol),
    InterfaceMethod(DefId, Symbol),
}

pub(in crate::passes) struct CallableFacts {
    pub authored: Discipline,
    /// Local effects and external signature contracts, already intersected.
    pub intrinsic: Discipline,
    /// Same-module callees only.
    pub callees: Vec<CallableKey>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::passes) struct CallableDiscipline {
    pub authored: Discipline,
    pub settled: Discipline,
}

pub(in crate::passes) type CallableDisciplineReport = FxHashMap<CallableKey, CallableDiscipline>;

/// Compute the greatest fixed point. Missing local targets are conservative.
#[allow(dead_code)]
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
mod tests;
