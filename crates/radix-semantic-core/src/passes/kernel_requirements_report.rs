//! Public report data structures and per-target admission row assembly for
//! `kernel_requirements`.
//!
//! Owns the output side-table types ([`KernelRequirementsReport`],
//! [`KernelRequirement`], [`KernelTargetRequirement`], [`DeviceRegionRequirement`],
//! [`KernelWidthRequirement`], [`KernelExtentCondition`], [`KernelValueRange`],
//! [`KernelRangeExpr`], [`KernelTrappingStore`], [`KernelNarrowingGuard`],
//! [`KernelRequirementFailure`]) and the pure target-policy helpers that project
//! body-level numeric facts into one [`KernelTargetRequirement`] per entry of
//! [`DEVICE_TARGETS`].

fn checked_floor_quotient(lhs: i128, rhs: i128) -> Option<i128> {
    let q = lhs.checked_div(rhs)?;
    let r = lhs.checked_rem(rhs)?;
    if r != 0 && (lhs < 0) != (rhs < 0) {
        q.checked_sub(1)
    } else {
        Some(q)
    }
}
fn constant(expr: &KernelRangeExpr) -> Option<i128> {
    match expr {
        KernelRangeExpr::Constant(v) => Some(*v),
        KernelRangeExpr::Shape(_) | KernelRangeExpr::Parameter(_) => None,
        KernelRangeExpr::Add(l, r) => constant(l)?.checked_add(constant(r)?),
        KernelRangeExpr::Subtract(l, r) => constant(l)?.checked_sub(constant(r)?),
        KernelRangeExpr::Multiply(l, r) => constant(l)?.checked_mul(constant(r)?),
        KernelRangeExpr::FloorDivide(l, r) => checked_floor_quotient(constant(l)?, constant(r)?),
        KernelRangeExpr::Minimum(l, r) => Some(constant(l)?.min(constant(r)?)),
        KernelRangeExpr::Maximum(l, r) => Some(constant(l)?.max(constant(r)?)),
    }
}
use crate::{NumericWidth, Primitive};
use handroll::FxHashMap;
use radix_hir::{DefId, HirId, KernelTier};
use radix_lexer::Span;
use radix_target::Target;
use radix_types::IndexId;
use serde::{Deserialize, Serialize};

/// Device policy targets, in report order: AMD, Metal, then WGSL.
///
/// Mirrors [`Target::DEVICE_TARGETS`]. `check` emits all three rows regardless
/// of compiled-in backend features or available hardware; membership is not
/// an availability check. Internal target-index lookups require this order.
pub const DEVICE_TARGETS: [Target; 2] = Target::DEVICE_TARGETS;

/// Full analysis result for the kernels and device regions of one source
/// module: one [`KernelRequirement`] per kernel function or kernel method, in
/// module item order, and one [`DeviceRegionRequirement`] per `fac machina`
/// block outside another device region, in discovery order.
///
/// The report is a side table: nothing in it rewrites the HIR or the types,
/// and rows exist for refused bodies too — `admitted` carries the verdict.
/// The analysis runs for every compilation target, not only device ones: the
/// verdicts name device backends, not the configured output. An empty report
/// can mean that the module contains no kernels or regions, or that the
/// coordinator skipped this pass after an earlier error. `Default` does not
/// distinguish those cases and is not evidence of successful analysis.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KernelRequirementsReport {
    /// The module's kernels, in module item order.
    pub kernels: Vec<KernelRequirement>,
    /// One row per outermost `fac machina` (`do device`) region of the
    /// module's host code, in discovery order. Nested regions get no separate
    /// row; legality diagnoses them. Analyzed-HIR artifact serialization
    /// carries `kernels` only, so loaded artifacts have an empty region list.
    pub regions: Vec<DeviceRegionRequirement>,
}

/// A `fac machina` region's requirement rows and the facts `faber check
/// --device` prints for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceRegionRequirement {
    /// The block's source span (the report names it `do device`).
    pub span: Span,
    /// One admission row per entry of [`DEVICE_TARGETS`], over the block's
    /// statements. A region has no parameters of its own; captured values
    /// enter through the captured-size bindings.
    pub target_reports: Vec<KernelTargetRequirement>,
    /// Capture classification and launch counts. Owned by the
    /// `device_region` module; carried here beside the rows because the
    /// `faber check --device` report prints both.
    pub facts: crate::passes::device_region_types::RegionFacts,
    /// Reserved host-synchronization count, currently always set to zero.
    /// This pass does not count synchronizations or certify the absence of
    /// device reads; the separate region-legality walk diagnoses those reads.
    pub host_syncs: u32,
    /// Explicit narrow annotations found in this region's own body walk.
    pub narrowing_guards: Vec<KernelNarrowingGuard>,
}

/// One kernel's inferred requirements and admission verdict for every device
/// target. A kernel can be legal Faber while a particular device rejects it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelRequirement {
    /// The kernel's definition in the accompanying HIR and resolver, not a
    /// vector index or persistent identity. Artifact loading remaps it with
    /// the other definition references.
    pub def_id: DefId,
    /// The function's (or method's) source name, resolved through the
    /// module's interner.
    pub name: String,
    /// The tier the author declared (`@ kernel relaxed` / `unsafe`). Under
    /// the safe switch analysis already read it as the default tier, so this
    /// is the tier the emitters will see.
    pub tier: KernelTier,
    /// One admission row per entry of [`DEVICE_TARGETS`], in that order.
    pub target_reports: Vec<KernelTargetRequirement>,
    /// The integer intermediates whose exact range leaves the portable 32-bit
    /// envelope while their own type is narrower, and which fit the signed
    /// 64-bit carrier, by expression identity (`HirId`). Math happens without
    /// width until the store, so device lowering computes each in the `i64`
    /// carrier and checks its store; a target with wide values admits them on
    /// that basis. Ids may originate in a transitive callee's body; rows that
    /// name no expression of their own body (block-level range bindings) use
    /// a sentinel id and never match a lowered value.
    pub carried_intermediates: Vec<HirId>,
    /// Explicit narrow annotations found in this kernel's own body walk.
    pub narrowing_guards: Vec<KernelNarrowingGuard>,
}

/// Target-local numeric and call-graph facts used by reporting and admission.
///
/// `check` and the row-merging helpers set `admitted` to
/// `failures.is_empty()`. Callers constructing or mutating these public fields
/// must preserve that identity. An admitted row still requires its extent
/// conditions to hold and is not a backend availability or lowering proof.
/// Fact lists are deduplicated by value while retaining first-seen order,
/// not sorted; spans may originate in a transitive callee's body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelTargetRequirement {
    /// The device backend this row describes.
    pub target: Target,
    /// Whether this pass found no refusal on this target: true exactly when
    /// `failures` is empty, conditional on all `extent_conditions` holding.
    pub admitted: bool,
    /// Whether this kernel, or any kernel it transitively calls, sits on a
    /// call cycle. Recursion is language-legal; every device row refuses it.
    pub recursive: bool,
    /// Direct and transitive kernel callees, in call-graph traversal order,
    /// excluding definitions used as custom policy callbacks. Empty for
    /// region rows, which do not receive call-graph propagation.
    pub callees: Vec<DefId>,
    /// Numeric carriers observed in the signature, body, and propagated
    /// callees, with their store policies. Empty means none were recorded,
    /// not that the body is lowerable without further checks.
    pub widths: Vec<KernelWidthRequirement>,
    /// Launch-time obligations over tensor extents or kernel parameters.
    /// Callee conditions are also copied here without substituting actual
    /// arguments for formal IDs; consumers must retain their definition and
    /// index context. Empty means no condition was recorded, not that an
    /// unconditional execution proof was produced.
    pub extent_conditions: Vec<KernelExtentCondition>,
    /// Stores not proven to fit and not reduced by a word policy; each
    /// records a guarded-store requirement. Specialized-row merging unions
    /// these facts independently of its failure intersection.
    pub trapping_stores: Vec<KernelTrappingStore>,
    /// Distinct recorded refusal reasons. Empty makes this row admitted;
    /// it does not imply that other compiler phases accepted the body.
    pub failures: Vec<KernelRequirementFailure>,
}

/// An explicitly annotated narrow scalar store that needs a run-time guard
/// despite its source interval being proven to fit the wider exact type.
///
/// WHY: these report-only facts are deliberately absent from the FHIR wire
/// format; artifact loading reconstructs the guard lists as empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelNarrowingGuard {
    /// The implicit narrowing conversion's source span.
    pub span: Span,
    /// The annotated destination width.
    pub declared: NumericWidth,
    /// The natural width of the exact source value.
    pub natural: NumericWidth,
}

/// A numeric carrier used by the body or signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelWidthRequirement {
    /// Where the requirement came from: a parameter, local, expression, or
    /// synthesized lane-coordinate row. A declaration without an initializer
    /// or body can use `Span::default()`; propagated rows retain callee spans.
    pub span: Span,
    /// Value family: `Number` (integer) or `Float` (float).
    pub primitive: Primitive,
    /// The carrier width (`i32`, `u64`, `f32`, `d64`, …).
    pub width: NumericWidth,
    /// What happens when a computed value lands in a cell of this width.
    pub policy: KernelNumericPolicy,
}

/// Store policy attached to an inferred numeric width: what a store into a
/// cell of that width does with a value that does not fit. The policy decides
/// the range check (a wrapping or saturating cell reduces to its slot range)
/// and part of the per-target lane capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelNumericPolicy {
    /// An ordinary numeric cell without a word or policy-float modifier.
    /// For integers, the computed exact value must fit the destination range.
    Exact,
    /// A `wrapping<W>` modular word: the exact value reduces modulo the
    /// carrier once, at the store.
    Wrapping,
    /// A `saturating<W>` word whose store clamps to the carrier bounds.
    /// This pass records deferred lowering for every target row using one.
    Saturating,
    /// A bounded ranged integer (`saturating<i32, lo ‥ hi>` or its witness)
    /// whose store clamps to the declared range. Its lane lowering exists
    /// (`radix-kir-lower` applies the ranged policy at the store), so no
    /// target row defers it; the width still has to be one the target
    /// carries, like any other policy.
    SaturatingRanged,
    /// A policy-float cell (`Type::PolicyFloat`), recorded separately from
    /// an ordinary float so consumers can retain its rounding-policy origin.
    PolicyFloat,
}

/// A launch-time obligation: `range` must lie inside the inclusive interval
/// `[minimum, maximum]` for the kernel's range proof to hold on that target.
/// Conditions produced by `check` name a symbolic extent or kernel parameter;
/// constructing this public carrier does not validate that property.
///
/// Recording the condition is this pass's whole job: enforcing it belongs to
/// the launcher. This value does not bind formal parameters to actual launch
/// arguments and does not record whether a condition has been enforced.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelExtentCondition {
    /// The source span the condition protects: an index, a store, a shift,
    /// or a division.
    pub span: Span,
    /// The symbolic range a launch must bound.
    pub range: KernelValueRange,
    /// Inclusive lower bound the whole range must fit.
    pub minimum: i128,
    /// Inclusive upper bound the whole range must fit.
    pub maximum: i128,
}

/// Inclusive bounds over exact integer values, including symbolic endpoints.
/// `Shape` terms refer to the module's type-table index arena; `Parameter`
/// terms refer to a kernel's formal definitions in the same semantic state.
/// These IDs are not portable without arena/definition remapping. This public
/// carrier performs no ordering or range validation on construction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelValueRange {
    /// Inclusive lower bound.
    pub minimum: KernelRangeExpr,
    /// Inclusive upper bound.
    pub maximum: KernelRangeExpr,
}

/// One endpoint of a [`KernelValueRange`]: an exact integer, a symbolic
/// term, or arithmetic over both. Serialized in the module artifact's
/// kernel-requirements wire.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum KernelRangeExpr {
    /// A value known exactly at check time.
    Constant(i128),
    /// A tensor axis extent, by its `IndexId` in the module's type-table
    /// index arena. Its value arrives with the launch.
    Shape(IndexId),
    /// Sum of the endpoints.
    Add(Box<Self>, Box<Self>),
    /// Difference of the endpoints.
    Subtract(Box<Self>, Box<Self>),
    /// Product of the endpoints.
    Multiply(Box<Self>, Box<Self>),
    /// Floor division of the left term by the right, matching Faber `/`.
    /// The producer must establish a nonzero divisor where a bound is used;
    /// constructing this expression does not enforce that requirement.
    FloorDivide(Box<Self>, Box<Self>),
    /// The smaller endpoint (a `minimus` join or an interval merge).
    Minimum(Box<Self>, Box<Self>),
    /// The larger endpoint (a `maximus` join or an interval merge).
    Maximum(Box<Self>, Box<Self>),
    /// A kernel parameter named by its module-local definition, not its
    /// positional argument index. Launch-time evaluation must supply the
    /// corresponding actual value; no default value is implied.
    Parameter(DefId),
}

/// An implicit trapping store whose value is not statically proven to fit.
///
/// The store is admitted (ruling 18, option F): the device lowers it as a
/// guarded store that raises the implicit-store trap through the fault record
/// the host reads at the launch boundary, never wrapping silently. The row
/// records where a kernel pays for that check. Specialization merging unions
/// these requirements separately from its intersection of failure reasons.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelTrappingStore {
    /// The store's source span.
    pub span: Span,
    /// The destination cell's width.
    pub width: NumericWidth,
}

/// Refusal reasons recorded by this pass, not pre-rendered diagnostics.
/// `language_errors` promotes intermediate/range failures and unproven exact
/// stores to semantic errors; width support, recursion, guard capability,
/// and deferred policies remain per-target facts. A refusal can reflect a
/// conservative interval rather than a failure on every concrete execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelRequirementFailure {
    /// The kernel, or a kernel it transitively calls, sits on a call cycle.
    /// Recursion is language-legal; every device row refuses it.
    RecursiveCall,
    /// A kernel this one transitively calls is itself refused on this target
    /// (or has no row here at all).
    CalleeNotAdmitted {
        /// The refused kernel's definition.
        callee: DefId,
    },
    /// An integer or `d64` width is outside this target's portable policy,
    /// or an expression needs a wider lane that is not accepted as native.
    /// This is a capability refusal, not a language error. The target policy
    /// permits wide values on Metal but not AMD or WGSL; the row does not
    /// inspect compiled-in emitters or hardware support.
    UnsupportedIntegerWidth {
        /// Where the width is needed.
        span: Span,
        /// The width no lane of this target carries.
        width: NumericWidth,
    },
    /// The same target-specific refusal for a float width the target does not carry.
    UnsupportedFloatWidth {
        /// Where the width is needed.
        span: Span,
        /// The width no lane of this target carries.
        width: NumericWidth,
    },
    /// An integer intermediate's interval exceeds the host's 64-bit
    /// envelope, generated address arithmetic exceeds its device envelope,
    /// or a constant `d64` operation overflows its 128-bit carrier. Projected
    /// as a language error; this is not necessarily an always-failing value.
    IntermediateOutOfRange {
        /// The offending expression.
        span: Span,
        /// The rejected interval. For a constant `d64` carrier overflow,
        /// this is the diagnostic marker `[-i128::MAX, i128::MAX]`, not the
        /// unrepresentable computed value.
        range: KernelValueRange,
    },
    /// A store's interval is disjoint from its destination range: no value
    /// it can produce fits, so every execution of the store would trap (a
    /// fact that fails the build, as a constant that cannot fit does).
    /// Projected as a language error when a matching-span width row is
    /// available.
    StoreOutOfRange {
        /// The store.
        span: Span,
        /// The proven-not-fitting range.
        range: KernelValueRange,
    },
    /// An integer range cannot be proven within the required envelope and
    /// supplies no usable launch-time bound. Covers unknown ranges as well
    /// as arithmetic whose bound cannot be established; a language error.
    UnsupportedIntegerRange {
        /// The unprovable expression.
        span: Span,
    },
    /// An integer division or remainder (or a tensor `divisa`) has a divisor
    /// that may be zero and that no launch contract bounds away from zero.
    /// A capability fact on today's targets, never a check error.
    DivideByZeroPossible {
        /// The division or remainder.
        span: Span,
    },
    /// A shift count may be negative; Faber shifts are pure math (`x ⇐ n` is
    /// `x · 2ⁿ`) and have no negative count. A capability fact.
    NegativeShiftCountPossible {
        /// The shift.
        span: Span,
    },
    /// The body uses a `saturating<W>` cell whose device store lowering is
    /// not built yet. Every target row defers it; the row retires when the
    /// lowering lands.
    SaturatingLoweringDeferred {
        /// Where the cell is used.
        span: Span,
        /// The deferred width.
        width: NumericWidth,
    },
    /// An implicit store needs a device-side range check that this target
    /// does not lower. Metal and the CPU device implement the checked store;
    /// other text/device targets fail closed instead of emitting a wrapping
    /// store.
    CheckedStoreLoweringUnsupported {
        /// The checked store.
        span: Span,
        /// The destination cell's width.
        width: NumericWidth,
    },
    /// A generic `limes` callback is unresolved until a concrete specialization.
    TensorEdgePolicyDeferred {
        /// The policy call.
        span: Span,
    },
}

impl KernelRequirementsReport {
    /// Stamp each existing kernel row with its tier from `tiers`.
    ///
    /// Keys must use this report's definition namespace. A missing key resets
    /// the tier to `KernelTier::Default`; extra keys are ignored. This does
    /// not add rows or recompute admission, because the numeric walk is
    /// tier-blind. Used after `check` and after artifact reconstruction.
    pub fn apply_tiers(&mut self, tiers: &FxHashMap<DefId, KernelTier>) {
        for kernel in &mut self.kernels {
            kernel.tier = tiers.get(&kernel.def_id).copied().unwrap_or_default();
        }
    }

    /// Borrow the first row matching a definition from this report's module.
    /// `None` means there is no row: the definition may be a host function,
    /// foreign, or absent because analysis was skipped. Lookup is linear and
    /// does not consult or mutate HIR.
    #[must_use]
    pub fn kernel(&self, def_id: DefId) -> Option<&KernelRequirement> {
        self.kernels.iter().find(|kernel| kernel.def_id == def_id)
    }

    /// Borrow a kernel's first row matching `target`.
    /// `None` means the kernel or its target row is absent; reports produced
    /// by `check` have rows only for `DEVICE_TARGETS`. The lookup does not
    /// check whether a target backend is compiled in or usable.
    #[must_use]
    pub fn target(&self, def_id: DefId, target: Target) -> Option<&KernelTargetRequirement> {
        self.kernel(def_id)?
            .target_reports
            .iter()
            .find(|report| report.target == target)
    }
}

/// Target-neutral fact for an integer intermediate whose range leaves the
/// portable 32-bit envelope while remaining inside a 64-bit lane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelWideIntermediate {
    /// Source span of the intermediate expression.
    pub span: Span,
    /// Minimum 64-bit lane (`I64` or `U64`) holding the intermediate's range.
    pub width: NumericWidth,
    /// Whether the expression's own type is already that 64-bit lane.
    pub native: bool,
}

/// Target-neutral kernel requirement facts separated from per-target admission
/// verdicts.
///
/// Storing these facts once avoids baking hardcoded device targets into
/// serialized HIR. Per-target admission rows are derived post-decode via
/// [`derive_kernel_target_report`], [`derive_device_target_reports`], or
/// [`derive_module_device_target_reports`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KernelNeutralFacts {
    /// Whether this kernel, or any kernel it transitively calls, sits on a
    /// call cycle.
    pub recursive: bool,
    /// Direct and transitive kernel callees in traversal order, excluding
    /// custom policy callbacks.
    pub callees: Vec<DefId>,
    /// Numeric carriers observed in the signature, body, and propagated
    /// callees, with their store policies.
    pub widths: Vec<KernelWidthRequirement>,
    /// Launch-time obligations over tensor extents or kernel parameters.
    pub extent_conditions: Vec<KernelExtentCondition>,
    /// Stores not proven to fit and not reduced by a word policy.
    pub trapping_stores: Vec<KernelTrappingStore>,
    /// Target-independent refusal reasons (range, division, shift, edge-policy).
    pub failures: Vec<KernelRequirementFailure>,
    /// Out-of-envelope integer intermediates whose admission depends on target
    /// wide-value support.
    pub wide_intermediates: Vec<KernelWideIntermediate>,
}

/// Whether a failure variant is target-independent and belongs in
/// [`KernelNeutralFacts::failures`] rather than being derived from target
/// capabilities and neutral facts.
#[must_use]
pub fn is_target_independent_failure(failure: &KernelRequirementFailure) -> bool {
    matches!(
        failure,
        KernelRequirementFailure::IntermediateOutOfRange { .. }
            | KernelRequirementFailure::StoreOutOfRange { .. }
            | KernelRequirementFailure::UnsupportedIntegerRange { .. }
            | KernelRequirementFailure::DivideByZeroPossible { .. }
            | KernelRequirementFailure::NegativeShiftCountPossible { .. }
            | KernelRequirementFailure::TensorEdgePolicyDeferred { .. }
    )
}

/// Derive one target's admission row purely from target-neutral kernel facts.
///
/// Does not propagate `CalleeNotAdmitted` across a module; use
/// [`derive_module_device_target_reports`] when callee admission must be
/// resolved against sibling kernels.
#[must_use]
pub fn derive_kernel_target_report(
    facts: &KernelNeutralFacts,
    target: Target,
) -> KernelTargetRequirement {
    let mut target_failures: Vec<KernelRequirementFailure> = facts
        .failures
        .iter()
        .filter(|failure| is_target_independent_failure(failure))
        .cloned()
        .collect();
    if facts.recursive {
        target_failures.push(KernelRequirementFailure::RecursiveCall);
    }
    if !target.lowers_checked_implicit_store() {
        target_failures.extend(facts.trapping_stores.iter().map(|store| {
            KernelRequirementFailure::CheckedStoreLoweringUnsupported {
                span: store.span,
                width: store.width,
            }
        }));
    }
    // A wide intermediate is accepted on a target with wide values when its
    // range fits the signed 64-bit carrier: either its expression type is
    // already that lane, or it is narrow integer arithmetic, which the device
    // computes in the carrier and checks at the store (`radix_mir::wide_carriers`,
    // the `NarrowStore` checked site). An unsigned range past the signed
    // carrier needs a native `u64` expression.
    for wide in &facts.wide_intermediates {
        if (wide.native || wide.width == NumericWidth::I64) && target.supports_wide_kernel_values()
        {
            continue;
        }
        target_failures.push(KernelRequirementFailure::UnsupportedIntegerWidth {
            span: wide.span,
            width: wide.width,
        });
    }
    for requirement in &facts.widths {
        // KIR lowers native narrow policy words at stores; wide and packed
        // policy words still have no corresponding saturating lowering.
        if requirement.policy == KernelNumericPolicy::Saturating
            && !matches!(
                requirement.width,
                NumericWidth::I8
                    | NumericWidth::I16
                    | NumericWidth::I32
                    | NumericWidth::U8
                    | NumericWidth::U16
                    | NumericWidth::U32
            )
        {
            target_failures.push(KernelRequirementFailure::SaturatingLoweringDeferred {
                span: requirement.span,
                width: requirement.width,
            });
        }
        if !supports_width(target, requirement) {
            target_failures.push(width_failure(requirement));
        }
    }
    let failures = dedupe(target_failures);
    KernelTargetRequirement {
        target,
        admitted: failures.is_empty(),
        recursive: facts.recursive,
        callees: facts.callees.clone(),
        widths: facts.widths.clone(),
        extent_conditions: facts.extent_conditions.clone(),
        trapping_stores: facts.trapping_stores.clone(),
        failures,
    }
}

/// Derive admission rows for every target in [`DEVICE_TARGETS`] from one
/// kernel's target-neutral facts.
#[must_use]
pub fn derive_device_target_reports(facts: &KernelNeutralFacts) -> Vec<KernelTargetRequirement> {
    DEVICE_TARGETS
        .iter()
        .copied()
        .map(|target| derive_kernel_target_report(facts, target))
        .collect()
}

/// Derive admission rows for every target in [`DEVICE_TARGETS`] across a
/// module's kernels, resolving `CalleeNotAdmitted` per target against each
/// callee's own (pre-propagation) admission verdict.
#[must_use]
pub fn derive_module_device_target_reports(
    kernels: &[(DefId, &KernelNeutralFacts)],
) -> FxHashMap<DefId, Vec<KernelTargetRequirement>> {
    let mut own_reports: FxHashMap<DefId, Vec<KernelTargetRequirement>> = FxHashMap::default();
    let mut own_admitted: FxHashMap<(DefId, usize), bool> = FxHashMap::default();
    for &(def_id, facts) in kernels {
        let rows = derive_device_target_reports(facts);
        for row in &rows {
            if let Some(target_index) = device_target_index(row.target) {
                own_admitted.insert((def_id, target_index), row.admitted);
            }
        }
        own_reports.insert(def_id, rows);
    }
    for &(def_id, facts) in kernels {
        let Some(rows) = own_reports.get_mut(&def_id) else {
            continue;
        };
        for row in rows {
            let Some(target_index) = device_target_index(row.target) else {
                continue;
            };
            for &callee in &facts.callees {
                if !own_admitted
                    .get(&(callee, target_index))
                    .copied()
                    .unwrap_or(false)
                {
                    row.failures
                        .push(KernelRequirementFailure::CalleeNotAdmitted { callee });
                }
            }
            row.failures = dedupe(std::mem::take(&mut row.failures));
            row.admitted = row.failures.is_empty();
        }
    }
    own_reports
}

/// Separate target-neutral kernel requirement facts from per-target admission
/// rows, recovering wide-intermediate `native` flags losslessly when both
/// wide-capable and non-wide-capable target rows are present.
#[must_use]
pub fn extract_kernel_neutral_facts(
    target_reports: &[KernelTargetRequirement],
) -> KernelNeutralFacts {
    let Some(first) = target_reports.first() else {
        return KernelNeutralFacts::default();
    };
    let recursive = target_reports.iter().any(|row| row.recursive);
    let callees = first.callees.clone();
    let widths = first.widths.clone();
    let extent_conditions = first.extent_conditions.clone();
    let trapping_stores = first.trapping_stores.clone();
    let failures = dedupe(
        first
            .failures
            .iter()
            .filter(|failure| is_target_independent_failure(failure))
            .cloned()
            .collect(),
    );

    let width_failures_for = |target: Target| -> Vec<(Span, NumericWidth)> {
        widths
            .iter()
            .filter(|req| req.primitive != Primitive::Float && !supports_width(target, req))
            .map(|req| (req.span, req.width))
            .collect()
    };
    let wide_refusals = |row: &KernelTargetRequirement| -> Vec<(Span, NumericWidth)> {
        let from_widths = width_failures_for(row.target);
        row.failures
            .iter()
            .filter_map(|failure| match failure {
                KernelRequirementFailure::UnsupportedIntegerWidth { span, width }
                    if !from_widths.contains(&(*span, *width)) =>
                {
                    Some((*span, *width))
                }
                _ => None,
            })
            .collect()
    };

    let narrow_row = target_reports
        .iter()
        .find(|row| !row.target.supports_wide_kernel_values());
    let wide_row = target_reports
        .iter()
        .find(|row| row.target.supports_wide_kernel_values());
    let metal_unexplained = wide_row.map(wide_refusals).unwrap_or_default();

    let mut wide_intermediates = Vec::new();
    if let Some(narrow) = narrow_row {
        for (span, width) in wide_refusals(narrow) {
            let native = !metal_unexplained.contains(&(span, width));
            wide_intermediates.push(KernelWideIntermediate {
                span,
                width,
                native,
            });
        }
    }
    for (span, width) in metal_unexplained {
        if !wide_intermediates
            .iter()
            .any(|item| item.span == span && item.width == width)
        {
            wide_intermediates.push(KernelWideIntermediate {
                span,
                width,
                native: false,
            });
        }
    }
    let wide_intermediates = dedupe(wide_intermediates);

    KernelNeutralFacts {
        recursive,
        callees,
        widths,
        extent_conditions,
        trapping_stores,
        failures,
        wide_intermediates,
    }
}

/// One requirement row per device target from the facts a body produced.
/// Target-independent failures land in every row; each row then adds the
/// target's own refusals — wide intermediates, unsupported widths, and the
/// deferred saturating store.
pub fn target_rows(
    failures: &[KernelRequirementFailure],
    wide_intermediates: &[(Span, HirId, KernelValueRange, bool)],
    widths: &[KernelWidthRequirement],
    conditions: &[KernelExtentCondition],
    trapping_stores: &[KernelTrappingStore],
    recursive: bool,
) -> Vec<KernelTargetRequirement> {
    let facts = KernelNeutralFacts {
        recursive,
        callees: Vec::new(),
        widths: widths.to_vec(),
        extent_conditions: conditions.to_vec(),
        trapping_stores: trapping_stores.to_vec(),
        failures: failures.to_vec(),
        wide_intermediates: wide_intermediates
            .iter()
            .map(|(span, _, range, native)| KernelWideIntermediate {
                span: *span,
                width: wide_lane_width(range),
                native: *native,
            })
            .collect(),
    };
    derive_device_target_reports(&facts)
}

/// Index of a kernel report's target within [`DEVICE_TARGETS`].
///
/// Returns `None` for a non-device target. Published kernel reports contain
/// only `DEVICE_TARGETS`; callers fail closed by omitting an impossible row.
pub fn device_target_index(target: Target) -> Option<usize> {
    DEVICE_TARGETS.iter().position(|device| *device == target)
}

/// Whether a device target carries one width-and-policy lane in kernels.
///
/// Integers: every target carries the exact widths up to 32 bits; exact
/// 64-bit integers and `d64` (a 128-bit carrier) only where
/// [`Target::supports_wide_kernel_values`] holds; wrapping words only where
/// [`Target::supports_wrapping_kernel_integers`] holds. An unbounded
/// `saturating<W>` word passes here but is separately refused by the
/// deferred-lowering row `target_rows` adds; a bounded ranged saturating
/// integer needs only its width. Floating point accepts `f32` everywhere and `f16`/`bf16`
/// on device targets, without inspecting `requirement.policy` in that branch.
/// There is no `f64` in these portable rows. These are policy-table decisions,
/// independent of backend build features; they do not prove device execution.
fn supports_width(target: Target, requirement: &KernelWidthRequirement) -> bool {
    match requirement.primitive {
        Primitive::Int => supports_integer_width(target, requirement),
        Primitive::Float => match requirement.width {
            NumericWidth::F32 => true,
            NumericWidth::F16 | NumericWidth::BF16 => target.is_device_target(),
            _ => false,
        },
        _ => false,
    }
}

fn supports_integer_width(target: Target, requirement: &KernelWidthRequirement) -> bool {
    let narrow_integer = matches!(
        requirement.width,
        NumericWidth::I8
            | NumericWidth::I16
            | NumericWidth::I32
            | NumericWidth::U8
            | NumericWidth::U16
            | NumericWidth::U32
    ) || (requirement.width.is_non_native_int()
        && requirement.width.int_bit_width().is_some_and(|b| b <= 32));
    let wide_integer = target.supports_wide_kernel_values()
        && (matches!(requirement.width, NumericWidth::I64 | NumericWidth::U64)
            || (requirement.width.is_non_native_int()
                && requirement.width.int_bit_width().is_some_and(|b| b > 32)));
    let integer_width = narrow_integer || wide_integer;
    match requirement.policy {
        KernelNumericPolicy::Exact => {
            integer_width
                || (target.supports_wide_kernel_values() && requirement.width == NumericWidth::D64)
        }
        KernelNumericPolicy::Saturating | KernelNumericPolicy::SaturatingRanged => integer_width,
        KernelNumericPolicy::Wrapping => {
            target.supports_wrapping_kernel_integers() && integer_width
        }
        KernelNumericPolicy::PolicyFloat => false,
    }
}

/// The 64-bit lane an out-of-envelope intermediate needs: unsigned when the
/// range is non-negative and exceeds `i64`, signed otherwise.
pub fn wide_lane_width(range: &KernelValueRange) -> NumericWidth {
    let unsigned = constant(&range.minimum).is_some_and(|minimum| minimum >= 0)
        && constant(&range.maximum).is_some_and(|maximum| maximum > i128::from(i64::MAX));
    if unsigned {
        NumericWidth::U64
    } else {
        NumericWidth::I64
    }
}

/// The width refusal for one requirement: float or integer flavour, by the
/// requirement's family.
fn width_failure(requirement: &KernelWidthRequirement) -> KernelRequirementFailure {
    if requirement.primitive == Primitive::Float {
        KernelRequirementFailure::UnsupportedFloatWidth {
            span: requirement.span,
            width: requirement.width,
        }
    } else {
        KernelRequirementFailure::UnsupportedIntegerWidth {
            span: requirement.span,
            width: requirement.width,
        }
    }
}

/// Order-preserving dedup: requirement rows and failures compare by value,
/// and the report keeps first-seen order.
pub fn dedupe<T: Clone + PartialEq>(values: Vec<T>) -> Vec<T> {
    values.into_iter().fold(Vec::new(), |mut out, value| {
        if !out.contains(&value) {
            out.push(value);
        }
        out
    })
}
