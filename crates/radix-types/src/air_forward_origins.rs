//! HIR-side forward AIR origin facts recorded by AIR transforms.
//!
//! These facts travel with semantic analysis and are consumed at HIR→AIR
//! lowering. Live `AirOriginRole` values on AIR nodes live in `radix-air-nodes`;
//! this table only records unroll-generated binding identities. Lifted-function
//! roles are recovered from the closure-lift [`DefId`] band at lowering time.

use crate::DefId;
use std::collections::HashMap;

/// HIR-side forward origin facts recorded by AIR transforms and consumed at
/// HIR→AIR lowering. Lifted-function roles are recovered from the closure-lift
/// `DefId` band; this table only needs unroll-generated binding identities.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AirForwardOriginFacts {
    /// Synthetic locals minted by `air_unroll`, keyed by HIR `DefId`.
    pub unroll_bindings: HashMap<DefId, AirUnrollOrigin>,
}

/// One unrolled-binding provenance row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AirUnrollOrigin {
    /// Byte offset of the unrolled loop's source span start.
    pub loop_span_start: u32,
    /// Zero-based iteration index.
    pub iter: u32,
}

impl AirForwardOriginFacts {
    /// Empty facts table: every binding lowers as primal unless a DefId-band
    /// rule applies at the function level.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that `def_id` was minted for iteration `iter` of the loop whose
    /// span starts at `loop_span_start`. Later inserts for the same def win.
    pub fn record_unroll(&mut self, def_id: DefId, loop_span_start: u32, iter: u32) {
        self.unroll_bindings.insert(
            def_id,
            AirUnrollOrigin {
                loop_span_start,
                iter,
            },
        );
    }

    /// Look up the unroll row for a HIR local definition, if any.
    #[must_use]
    pub fn unroll_of(&self, def_id: DefId) -> Option<AirUnrollOrigin> {
        self.unroll_bindings.get(&def_id).copied()
    }

    /// Merge another facts table into this one. Later inserts for the same
    /// `DefId` win, matching [`Self::record_unroll`].
    pub fn extend(&mut self, other: Self) {
        for (def_id, origin) in other.unroll_bindings {
            self.record_unroll(def_id, origin.loop_span_start, origin.iter);
        }
    }
}
