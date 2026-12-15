//! Owned primal-to-derivative relations carried with lowered MIR.
//!
//! The driver supplies definition identities and derivative-selection facts; [`MirCompanionMap`]
//! retains them for device-program construction in `crate::device_program`. It does not generate
//! derivatives, resolve function bodies, remap IDs, or validate selected types/positions.
//! Definition and type IDs must stay coherent with the accompanying program and semantic tables.
//!
//! Each primal has at most one row. Insertion rejects even identical repeats, preserves the first
//! row on error, and never infers routing from names. The key is the primal alone, not the pair of
//! primal and derivative kind. Different primals can name the same companion; reverse uniqueness,
//! self-relations, and cycles are not checked. Recoverable callers use `try_insert`; `insert`
//! panics on either rejection.
//!
//! Lookup and deterministic iteration only borrow stored facts. Device-program construction uses
//! device-resident rows to select companion bodies by source definition, then copies all relations
//! to its semantic sidecar. This map does not choose launch order or allocate MIR identities. There
//! is no I/O or diagnostic emission here; downstream semantic validation lives in
//! `crate::device_semantics`.

use handroll::FxHashMap;
use radix_hir::DefId;
use radix_types::TypeId;

/// Owned relation table keyed by the primal function's semantic [`DefId`].
///
/// Stores full [`LosslessMirCompanionEntry`] rows, including selected inputs, selected outputs, and
/// gradient-to-primal identities. Default construction is an empty table, not a missing-analysis
/// marker. The map checks uniqueness and equality only: callers supply valid definitions and facts,
/// and an accepted insertion does not establish that either function has a MIR body. The key does
/// not include derivative kind or the selected differentiation positions: two rows for one primal
/// cannot coexist even if those details differ. Different primal keys need not have different
/// companion values. Cloning owns an independent copy; names are never routing keys.
#[derive(Debug, Clone, Default)]
pub struct MirCompanionMap {
    // Source-definition identity survives replacement of MIR bodies or allocation of new function
    // IDs. The table does not perform the remapping needed when definition namespaces are merged.
    by_primal: FxHashMap<DefId, LosslessMirCompanionEntry>,
}

impl MirCompanionMap {
    /// Record one primal → companion materialization fact, fail-closed.
    ///
    /// A duplicate or contradictory row for the same primal is a hard failure (never an overwrite):
    /// this method panics with the insertion error. Callers that can surface an error use
    /// [`try_insert`](Self::try_insert).
    ///
    /// # Panics
    ///
    /// Panics whenever the map already carries a row for the entry's primal, including an identical
    /// row. The original row is unchanged. The supplied `Into` conversion runs before this check.
    pub fn insert(&mut self, entry: impl Into<LosslessMirCompanionEntry>) {
        if let Err(error) = self.try_insert(entry) {
            panic!("fail-closed companion relation insert: {error}");
        }
    }

    /// Record one primal → companion materialization fact, fail-closed.
    ///
    /// A duplicate row (the same primal already carried) or a contradictory row (the same primal
    /// with different facts) is rejected with a focused error — the map never silently overwrites
    /// an existing relation. A new key stores the converted, owned row unchanged, including empty
    /// selections. Acceptance checks no type IDs, position bounds, body availability, or derivative
    /// correctness. There is no replacement or merge operation.
    ///
    /// # Errors
    ///
    /// Returns [`MirCompanionInsertError::DuplicatePrimal`] for an identical repeat and
    /// [`MirCompanionInsertError::ContradictoryEntry`] when the new row disagrees with the carried
    /// one on any fact. Both errors leave the original row unchanged and consume the rejected row;
    /// conversion through `Into` happens before lookup. Equality includes the order of selections,
    /// so reordered vectors are contradictory even when they contain the same elements.
    pub fn try_insert(
        &mut self,
        entry: impl Into<LosslessMirCompanionEntry>,
    ) -> Result<(), MirCompanionInsertError> {
        let entry = entry.into();
        if let Some(existing) = self.by_primal.get(&entry.primal) {
            // Check equality before extracting one conflict so identical repeats remain distinct
            // from disagreements. Retaining the first row prevents insertion order from silently
            // replacing the routing facts used by later device-program construction.
            if existing == &entry {
                return Err(MirCompanionInsertError::DuplicatePrimal {
                    primal: entry.primal,
                });
            }
            let (field, first, second) = companion_conflict(existing, &entry);
            return Err(MirCompanionInsertError::ContradictoryEntry {
                primal: entry.primal,
                field,
                first,
                second,
            });
        }
        self.by_primal.insert(entry.primal, entry);
        Ok(())
    }

    /// Borrow the stored relation for this primal definition.
    ///
    /// `None` means no row was inserted for this key; it does not diagnose whether a companion is
    /// required. The key must use the same definition namespace as the inserted rows.
    #[must_use]
    pub fn companion_for(&self, primal: DefId) -> Option<&LosslessMirCompanionEntry> {
        self.by_primal.get(&primal)
    }

    /// Iterate borrowed rows in ascending numeric primal [`DefId`] order.
    ///
    /// Allocates and sorts a temporary vector of references on each call; does not reorder the map.
    /// An empty map produces an empty iterator, and the borrow prevents mutation while it is live.
    /// This order is for reproducible consumption, not primal/companion dependency or launch order.
    pub fn iter(&self) -> impl Iterator<Item = &LosslessMirCompanionEntry> {
        let mut entries: Vec<&LosslessMirCompanionEntry> = self.by_primal.values().collect();
        entries.sort_by_key(|entry| entry.primal.0);
        entries.into_iter()
    }

    /// Whether no primal-to-companion facts are carried; forward-only input can legitimately be
    /// empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_primal.is_empty()
    }
}

/// Compact routing row for callers without derivative-selection details.
///
/// Conversion into [`LosslessMirCompanionEntry`] preserves these four facts and supplies empty
/// selected-input and selected-output vectors. Empty selections here mean none were supplied by
/// this compact representation, not that their correctness was checked or can be reconstructed.
/// Inserting a compact row after a lossless row for the same primal therefore fails if that stored
/// row has any selections, even when the four compact facts agree.
#[derive(Debug, Clone)]
pub struct MirCompanionEntry {
    /// Primal semantic definition; interpreted in the same namespace as `companion`.
    pub primal: DefId,
    /// Generated companion definition, matched to a MIR function's `source` by consumers. This row
    /// alone does not prove that such a function is present.
    pub companion: DefId,
    /// Derivative kind of the companion.
    pub derivative: MirCompanionDerivativeKind,
    /// Whether the driver recorded the primal as an explicitly device-resident forward kernel. This
    /// is carried materialization policy, not a role inferred or checked by this table.
    pub device_resident: bool,
}

// Compact callers cannot invent gradient selections: retain their absence as empty vectors and
// leave any stronger relation requirements to the consumer's semantic validation.
impl From<MirCompanionEntry> for LosslessMirCompanionEntry {
    fn from(entry: MirCompanionEntry) -> Self {
        Self {
            primal: entry.primal,
            companion: entry.companion,
            derivative: entry.derivative,
            device_resident: entry.device_resident,
            selected_inputs: Vec::new(),
            selected_outputs: Vec::new(),
        }
    }
}

/// Rejection of a second row for one primal; the original relation remains stored.
///
/// Contradictions report the first unequal fact in the fixed comparison order, not every
/// difference. These errors concern carried-row consistency only; they do not diagnose invalid
/// types, missing function bodies, or incorrect derivatives. Display text contains numeric
/// definition identities, not resolved function names or source locations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirCompanionInsertError {
    /// The primal already has an identical carried row.
    DuplicatePrimal {
        /// The primal `DefId` of the repeated row.
        primal: DefId,
    },
    /// The primal already has a carried row that disagrees on a fact.
    ContradictoryEntry {
        /// The primal `DefId` of the contradictory row.
        primal: DefId,
        /// First unequal fact: `companion`, `derivative`, `device-resident`, `selected-inputs`, or
        /// `selected-outputs`, checked in that order.
        field: &'static str,
        /// Display/debug rendering of the stored fact, for diagnostics rather than round-trip
        /// parsing.
        first: String,
        /// Display/debug rendering of the incoming fact, in the same format as `first`.
        second: String,
    },
}

impl std::fmt::Display for MirCompanionInsertError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicatePrimal { primal } => {
                write!(
                    f,
                    "duplicate companion relation row for primal DefId({})",
                    primal.0
                )
            }
            Self::ContradictoryEntry {
                primal,
                field,
                first,
                second,
            } => write!(
                f,
                "companion relation row for primal DefId({}) contradicts the carried row on {field}: first {first}, second {second}",
                primal.0
            ),
        }
    }
}

impl std::error::Error for MirCompanionInsertError {}

/// Report the first disagreement between unequal rows already known to share a primal.
///
/// The caller has checked inequality and equal keys. If the first four comparisons agree, selected
/// outputs must differ, so that final case needs no extra comparison. Selection equality is
/// ordered.
fn companion_conflict(
    existing: &LosslessMirCompanionEntry,
    incoming: &LosslessMirCompanionEntry,
) -> (&'static str, String, String) {
    if existing.companion != incoming.companion {
        return (
            "companion",
            format!("DefId({})", existing.companion.0),
            format!("DefId({})", incoming.companion.0),
        );
    }
    if existing.derivative != incoming.derivative {
        return (
            "derivative",
            existing.derivative.spelling().to_owned(),
            incoming.derivative.spelling().to_owned(),
        );
    }
    if existing.device_resident != incoming.device_resident {
        return (
            "device-resident",
            existing.device_resident.to_string(),
            incoming.device_resident.to_string(),
        );
    }
    if existing.selected_inputs != incoming.selected_inputs {
        return (
            "selected-inputs",
            format!("{:?}", existing.selected_inputs),
            format!("{:?}", incoming.selected_inputs),
        );
    }
    (
        "selected-outputs",
        format!("{:?}", existing.selected_outputs),
        format!("{:?}", incoming.selected_outputs),
    )
}

/// The derivative kind a companion computes.
///
/// This is carried relation metadata, not an instruction to generate or execute a derivative.
/// The map permits only one row per primal regardless of this field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirCompanionDerivativeKind {
    /// Reverse-mode vector-Jacobian product.
    ReverseModeVjp,
}

impl MirCompanionDerivativeKind {
    /// Return the stable, nonlocalized diagnostic spelling `reverse-mode-vjp`; performs no lookup.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::ReverseModeVjp => "reverse-mode-vjp",
        }
    }
}

/// One selected differentiable input of the primal, identifying its companion gradient slot.
///
/// `param` belongs to the primal's definition namespace and `ty` to the accompanying type arena.
/// Semantic validation rejects repeated parameter positions within a relation but does not
/// resolve the parameter, compare its type with a signature, or check the gradient slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirCompanionSelectedInput {
    /// The primal parameter this input is.
    pub param: DefId,
    /// Zero-based parameter position in the primal signature; bounds are not checked here.
    pub position: u32,
    /// The primal parameter's type.
    pub ty: TypeId,
    /// Zero-based companion result-tuple slot carrying this input's gradient.
    /// Slot uniqueness and bounds are producer obligations, not checked by semantic validation.
    pub gradient_slot: u32,
    /// Explicit record differentiation plan, or `None` for the default all-leaf selection.
    pub gradient_plan: Option<radix_types::companion_abi::GradientPlan>,
}

/// One selected primal output and the type of the gradient supplied for it.
///
/// Type IDs must use the same arena; the semantic gate compares them for equality without
/// resolving them. Output positions must be unique within a relation, but bounds are unchecked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirCompanionSelectedOutput {
    /// Zero-based primal result-tuple position; scalar selection conventions are producer-owned.
    pub position: u32,
    /// The output's type.
    pub ty: TypeId,
    /// Upstream gradient type in the same type arena; semantic validation requires equality
    /// with `ty` by `TypeId`, without resolving either type.
    pub upstream_gradient_ty: TypeId,
}

/// Carried primal/derivative relation with selected inputs, outputs, and gradient-slot identity.
///
/// Definition and type IDs must use the accompanying MIR/semantic namespaces. This record
/// neither generates a derivative nor proves either function has a body. The semantic gate
/// requires distinct primal/companion IDs, unique positions within each selection list, equal
/// primal-output and upstream-gradient type IDs, and at least one selected input or output.
///
/// [`Self::identity_key`] is `(primal, derivative kind)`, not a hash of all relation contents.
/// Duplicate keys are rejected even for equal rows; differing rows report their first conflicting
/// field. The producer's [`crate::device::MirCompanionMap`] is stricter: it permits only one row
/// per primal. An empty relation list is valid for forward-only programs. Actual signature
/// bounds, gradient-slot uniqueness, and graph references to undeclared companions are not
/// established by this record or the semantic relation check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LosslessMirCompanionEntry {
    /// The differentiable primal function.
    pub primal: DefId,
    /// The generated companion function.
    pub companion: DefId,
    /// Derivative kind of the companion.
    pub derivative: MirCompanionDerivativeKind,
    /// The primal is an explicitly device-resident forward kernel.
    pub device_resident: bool,
    /// The selected differentiable inputs (gradient-to-primal identity).
    pub selected_inputs: Vec<MirCompanionSelectedInput>,
    /// The selected primal outputs.
    pub selected_outputs: Vec<MirCompanionSelectedOutput>,
}

impl LosslessMirCompanionEntry {
    /// Return the semantic gate's duplicate-detection key: primal definition and derivative kind.
    ///
    /// Selections, residency, and companion ID are compared only after keys match; equal keys
    /// therefore do not imply equal relation rows. No name or symbol lookup is involved.
    #[must_use]
    pub fn identity_key(&self) -> (DefId, MirCompanionDerivativeKind) {
        (self.primal, self.derivative)
    }
}
