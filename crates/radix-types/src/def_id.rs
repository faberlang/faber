//! Definition identity shared by semantic types, HIR, and linked execution representations.
//!
//! Resolution and lowering allocate numeric handles; this module owns their range vocabulary
//! and pure classification predicates, not the allocators or definition lookup tables. A
//! handle must travel with the defining analysis namespace; package linking must remap local
//! identities rather than assume equal numbers from different inputs name one definition.
//!
//! Public construction and deserialization accept any `u32`. The predicates classify bits,
//! not existence, allocation provenance, or validity. Check [`DefId::INVALID`] before range
//! tests. Base ordering is asserted at compile time; there are no diagnostics, I/O, or shared
//! counters here. HIR nodes in `radix-hir` and linking in `radix-program` consume these IDs.

use serde::{Deserialize, Serialize};

/// Opaque definition identity within one analyzed unit.
///
/// Most values come from name resolution; lowering also allocates ids for
/// synthetic bindings. One definition may own many HIR nodes.
///
/// # Domain ranges
///
/// Independent allocators must stay within their reserved bands; there is no shared counter
/// or central collision check here. Derived serialization preserves the raw number, including
/// its allocation band. Use the classification methods rather than repeating numeric tests,
/// but do not treat classification as proof that an allocator actually minted the ID.
///
/// Ordered allocation bands, using the public constants as boundaries:
///
/// - `[1, USER_DEF_ID_BASE)`: compiler-injected builtins (`is_builtin`).
/// - `[USER_DEF_ID_BASE, HIR_SYNTHETIC_DEF_ID_BASE)`: authored declarations (`is_user`).
/// - `[HIR_SYNTHETIC_DEF_ID_BASE, CLOSURE_LIFT_DEF_ID_BASE)`: lowering-created bindings.
/// - `[CLOSURE_LIFT_DEF_ID_BASE, PACKAGE_MIR_SYNTHETIC_DEF_BASE)`: lifted closures.
/// - `[PACKAGE_MIR_SYNTHETIC_DEF_BASE, PROVIDER_DEF_ID_BASE)`: linked synthetic definitions.
/// - `[PROVIDER_DEF_ID_BASE, COMPANION_DEF_ID_FLAG)`: provider externs (4,096 slots).
/// - Values with `COMPANION_DEF_ID_FLAG`: backward companion indices (`is_companion`).
///
/// The single public field is the raw encoded handle, not a persistent source identity.
/// Zero is unallocated by convention; neither construction nor deserialization rejects it.
///
/// The predicates are value tests over the raw `u32`, so a companion-flagged
/// id also satisfies [`DefId::is_hir_synthetic`] and
/// [`DefId::is_package_mir_synthetic`]; check [`DefId::is_companion`] first
/// when the distinction matters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DefId(pub u32);

/// First id allocated by HIR lowering for synthetic bindings (lambda
/// captures, pattern bindings). Ordered above the resolver's user range.
pub const HIR_SYNTHETIC_DEF_ID_BASE: u32 = 1_000_000;

/// First id reserved for definitions created by closure lifting.
pub const CLOSURE_LIFT_DEF_ID_BASE: u32 = 0x4000_0000;

/// First id allocated by the package-MIR linker for linked synthetic defs.
/// Must stay above every HIR-lowering band so rewritten namespace calls
/// cannot collide with import/local bindings.
pub const PACKAGE_MIR_SYNTHETIC_DEF_BASE: u32 = 2_000_000_000;

/// First id allocated by package-aware MIR lowering for synthesized provider
/// externs (one per imported file-interface verb). Sits in the window between
/// the package-MIR base and the companion flag.
pub const PROVIDER_DEF_ID_BASE: u32 = 0x7FFF_F000;

/// Bit-31 flag marking backward companion ids; the low 31 bits are the
/// companion index ([`DefId::companion_index`]).
pub const COMPANION_DEF_ID_FLAG: u32 = 0x8000_0000;

impl DefId {
    /// Sentinel for "not yet allocated"; compare against this value rather
    /// than raw `u32::MAX`.
    ///
    /// A companion index of `0x7FFF_FFFF` would encode the same value. Range predicates do
    /// not exclude it: `u32::MAX` sits above every base and carries
    /// [`COMPANION_DEF_ID_FLAG`], so check the sentinel before classifying.
    pub const INVALID: Self = Self(u32::MAX);

    /// True for builtin ids in `[1, USER_DEF_ID_BASE)`. Zero is not a
    /// builtin: no allocator mints it.
    #[must_use]
    pub fn is_builtin(self) -> bool {
        self.0 > 0 && self.0 < crate::USER_DEF_ID_BASE
    }

    /// True for resolver-allocated user ids in
    /// `[USER_DEF_ID_BASE, HIR_SYNTHETIC_DEF_ID_BASE)`.
    #[must_use]
    pub fn is_user(self) -> bool {
        self.0 >= crate::USER_DEF_ID_BASE && self.0 < HIR_SYNTHETIC_DEF_ID_BASE
    }

    /// True for every lowering-owned synthetic id: anything at or above
    /// [`HIR_SYNTHETIC_DEF_ID_BASE`] — lowering-created bindings, lifted
    /// closures, provider externs, package-MIR synthetics, and
    /// companion-flagged ids. Builtins and authored user declarations are
    /// false.
    #[must_use]
    pub fn is_hir_synthetic(self) -> bool {
        self.0 >= HIR_SYNTHETIC_DEF_ID_BASE
    }

    /// True for closure-lift synthetic ids in
    /// [`CLOSURE_LIFT_DEF_ID_BASE`, [`PACKAGE_MIR_SYNTHETIC_DEF_BASE`]).
    /// Companion-flagged ids are excluded even when their low bits fall in
    /// that numeric window.
    #[must_use]
    pub fn is_closure_lift(self) -> bool {
        !self.is_companion()
            && self.0 >= CLOSURE_LIFT_DEF_ID_BASE
            && self.0 < PACKAGE_MIR_SYNTHETIC_DEF_BASE
    }

    /// True for backward companion ids carrying the
    /// [`COMPANION_DEF_ID_FLAG`] high bit.
    #[must_use]
    pub fn is_companion(self) -> bool {
        self.0 & COMPANION_DEF_ID_FLAG != 0
    }

    /// True for package-MIR linked synthetic ids at or above
    /// [`PACKAGE_MIR_SYNTHETIC_DEF_BASE`]. Ids in the provider band and
    /// companion-flagged ids (both above the base) also satisfy this range
    /// test.
    #[must_use]
    pub fn is_package_mir_synthetic(self) -> bool {
        self.0 >= PACKAGE_MIR_SYNTHETIC_DEF_BASE
    }

    /// The low 31 bits of a companion id — the index the
    /// [`COMPANION_DEF_ID_FLAG`] was OR-ed onto at mint time. Non-companion
    /// ids are returned unchanged; test [`DefId::is_companion`] first.
    #[must_use]
    pub fn companion_index(self) -> u32 {
        self.0 & !COMPANION_DEF_ID_FLAG
    }
}

// These assertions order the reserved boundaries, but cannot prevent an independent
// allocator from exhausting its band. Allocators remain responsible for collision checks.
const _: () = assert!(crate::USER_DEF_ID_BASE < HIR_SYNTHETIC_DEF_ID_BASE);
const _: () = assert!(HIR_SYNTHETIC_DEF_ID_BASE < CLOSURE_LIFT_DEF_ID_BASE);
const _: () = assert!(CLOSURE_LIFT_DEF_ID_BASE < PACKAGE_MIR_SYNTHETIC_DEF_BASE);
const _: () = assert!(PACKAGE_MIR_SYNTHETIC_DEF_BASE < PROVIDER_DEF_ID_BASE);
const _: () = assert!(PROVIDER_DEF_ID_BASE < COMPANION_DEF_ID_FLAG);
const _: () = assert!(COMPANION_DEF_ID_FLAG.is_power_of_two());
