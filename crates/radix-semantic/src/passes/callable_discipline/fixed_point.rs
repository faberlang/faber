//! Fixed-point propagation for callable discipline facts.
//!
//! Fact collection and diagnostic enforcement are deliberately separate: this
//! module does not decide which operations are pure or static.

use handroll::FxHashMap;
use radix_hir::{DefId, HirId};
use radix_lexer::Symbol;

/// Pure/static discipline flags for one callable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Discipline {
    /// Whether the callable is pure (`purus`).
    pub is_pure: bool,
    /// Whether the callable is allocation-free (`generis` / `static`).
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

/// Same-module callable identity in a [`CallableDisciplineReport`].
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum CallableKey {
    /// Top-level function identified by its item `DefId`.
    Function(DefId),
    /// Struct method identified by owning struct `DefId` and method name symbol.
    Method(DefId, Symbol),
    /// Interface method identified by owning interface `DefId` and method name symbol.
    InterfaceMethod(DefId, Symbol),
    /// Closure expression identified by its expression `HirId`.
    Closure(HirId),
}

pub(crate) struct CallableFacts {
    pub authored: Discipline,
    /// Local effects and external signature contracts, already intersected.
    pub intrinsic: Discipline,
    /// Same-module callees only.
    pub callees: Vec<CallableKey>,
}

/// Authored and settled fixed-point discipline flags for one callable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallableDiscipline {
    /// Flags written directly in source.
    pub authored: Discipline,
    /// Flags settled by same-module fixed-point inference.
    pub settled: Discipline,
}

/// Per-callable authored and settled discipline facts for one analyzed module.
pub type CallableDisciplineReport = FxHashMap<CallableKey, CallableDiscipline>;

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
mod tests;
