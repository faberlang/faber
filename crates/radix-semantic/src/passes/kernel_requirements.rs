//! Infer portable-device numeric requirements beside one module's typed HIR.
//!
//! This pass owns width and store-policy rows, integer interval propagation,
//! launch-time range conditions, and per-target refusals for kernel functions,
//! kernel methods, and outermost `fac machina` (`do device`) regions. It does
//! not rewrite HIR, implement arithmetic, lower guards, or establish host-free
//! legality. `kernel_legality` supplies the local kernel call graph and cycle
//! set; `device_region` owns region discovery and capture classification.
//!
//! `check` expects typechecked HIR with folded module constants, its matching
//! resolver, type/index arenas and interner, and the tensor edge-policy table
//! from that analysis. All `DefId`, `TypeId`, `IndexId`, `HirId`, and `Symbol`
//! values remain local to those inputs. Custom `limes` callbacks are analyzed
//! with call-site coordinate ranges; private helpers may be reanalyzed with
//! constant arguments before call-graph requirements are propagated.
//!
//! The output is a side table, including rows for refused bodies. Each body
//! gets one row per `DEVICE_TARGETS` entry in that order, with `admitted` equal
//! to `failures.is_empty()`. Admission is only this pass's numeric/call-graph
//! verdict, conditional on recorded extent obligations: it proves neither
//! backend availability, complete device lowerability, nor a successful launch.
//! Unknown ranges are not guessed. Checks record a launch condition or refusal
//! where a bound is required; `language_errors` separately projects selected
//! failures into structured semantic errors, including unproven exact stores.
//!
//! The semantic coordinator in `crate::analyze_with_cli` runs this after
//! typechecking, constant folding, and the legality walk, before execution-
//! oriented HIR transforms. Analyzed-HIR artifact assembly in `radix-module`
//! carries kernel rows but not region rows. `radix-mir-lower` copies denied
//! backend verdicts into MIR device metadata; later consumers still own their
//! own validation and capability checks. This pass borrows inputs read-only,
//! constructs local data, and performs no file I/O, process launch, or device
//! execution. Invalid arena handles are compiler contract violations, not
//! recoverable source diagnostics.

use crate::{
    NumericWidth, Primitive, ResolvedTensorEdgePolicy, Resolver, SemanticError, SemanticErrorKind,
    SymbolKind, TensorEdgePolicyTable, Type, TypeId, TypeTable, WarningKind,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirAnnotation, HirArgMarker, HirArrayElement, HirBinOp, HirBlock, HirExpression,
    HirExpressionKind, HirFunction, HirId, HirIncDecOp, HirItemKind, HirLocal, HirModule,
    HirReductionLockstep, HirStatement, HirStatementKind, HirUnOp, KernelTier,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_target::Target;
use radix_types::{IndexExpr, IndexId, evaluate_index_dimension};
use serde::{Deserialize, Serialize};

/// Device policy targets, in report order: AMD, Metal, then WGSL.
///
/// Mirrors [`Target::DEVICE_TARGETS`]. `check` emits all three rows regardless
/// of compiled-in backend features or available hardware; membership is not
/// an availability check. Internal target-index lookups require this order.
pub const DEVICE_TARGETS: [Target; 3] = Target::DEVICE_TARGETS;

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
    pub facts: super::device_region::RegionFacts,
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
    /// 64-bit carrier, by expression span. Math happens without width until
    /// the store, so device lowering computes each in the `i64` carrier and
    /// checks its store; a target with wide values admits them on that basis.
    /// Spans may originate in a transitive callee's body.
    pub carried_intermediates: Vec<Span>,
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

/// Diagnostic issue for a rejected integer intermediate or address range,
/// or a constant `d64` carrier overflow. `language_errors` supplies `extent`.
pub const ISSUE_WIDE_INTERMEDIATE: &str = "nucleum_wide_intermediate";
/// Diagnostic issue for an integer range lacking a usable envelope proof.
/// `language_errors` supplies `extent = "unknown"`.
pub const ISSUE_EXTENT_UNPROVEN: &str = "nucleum_extent_unproven";
/// Diagnostic issue for a rejected or unproven exact store.
/// `language_errors` supplies the destination's Faber width marker as `width`.
pub const ISSUE_TRAPPING_STORE: &str = "nucleum_trapping_store";

/// Project guarded narrowing candidates into the performance-warning family.
///
/// Only authored kernels from the original HIR and all device-region rows are
/// considered; eligible helpers promoted in the proof HIR remain silent.
/// Guards are deduplicated by source span in first-seen order. The report is
/// not mutated, and this function performs no I/O.
#[must_use]
pub fn performance_warnings(
    report: &KernelRequirementsReport,
    hir: &HirModule,
) -> Vec<SemanticError> {
    let mut warnings = Vec::new();
    let mut seen = FxHashSet::default();
    for guard in report
        .kernels
        .iter()
        .filter(|kernel| authored_kernel(hir, kernel.def_id))
        .flat_map(|kernel| &kernel.narrowing_guards)
        .chain(
            report
                .regions
                .iter()
                .flat_map(|region| &region.narrowing_guards),
        )
    {
        if !seen.insert((guard.span.start, guard.span.end)) {
            continue;
        }
        warnings.push(
            SemanticError::structured(
                SemanticErrorKind::Warning(WarningKind::NarrowingAnnotationGuard),
                guard.span,
            )
            .with_arg("issue", "narrowing_annotation_guard")
            .with_arg("width", guard.declared.faber_marker())
            .with_arg("natural", guard.natural.faber_marker()),
        );
    }
    warnings
}

/// Whether the original, authored HIR declares this definition as a kernel.
fn authored_kernel(hir: &HirModule, def_id: DefId) -> bool {
    hir.items.iter().any(|item| match &item.kind {
        HirItemKind::Function(function) => item.def_id == def_id && function.is_kernel,
        HirItemKind::Struct(strukt) => strukt
            .methods
            .iter()
            .any(|method| method.def_id == def_id && method.func.is_kernel),
        _ => false,
    })
}

/// Project selected requirement failures into structured semantic errors.
///
/// Reads only the first target row of each kernel, then each region. Reports
/// from `check` share the relevant failures across targets; manually assembled
/// reports must preserve that agreement. Missing first rows are skipped, and
/// a report with no projectable failures returns an empty vector.
///
/// Intermediate/range failures and unproven trapping stores are projected;
/// `StoreOutOfRange` needs a width row at the same span and is skipped without
/// one. Other failures remain capability facts. Each result is a
/// `SemanticErrorKind::LoweringError` with an `issue` and named arguments,
/// deduplicated by `(issue, span.start, span.end)` in first-seen order.
/// Different arguments at the same issue/span do not produce another error.
/// The report is not mutated, and this function performs no I/O.
#[must_use]
pub fn language_errors(report: &KernelRequirementsReport) -> Vec<SemanticError> {
    let mut errors = Vec::new();
    let mut seen: FxHashSet<(&'static str, u32, u32)> = FxHashSet::default();
    let rows = report
        .kernels
        .iter()
        .map(|kernel| kernel.target_reports.first())
        .chain(
            report
                .regions
                .iter()
                .map(|region| region.target_reports.first()),
        );
    for row in rows {
        let Some(row) = row else {
            continue;
        };
        for failure in &row.failures {
            let Some(diagnostic) = language_failure(failure, &row.widths) else {
                continue;
            };
            if !seen.insert((diagnostic.issue, diagnostic.span.start, diagnostic.span.end)) {
                continue;
            }
            let mut error =
                SemanticError::structured(SemanticErrorKind::LoweringError, diagnostic.span)
                    .with_arg("issue", diagnostic.issue);
            for (name, value) in diagnostic.args {
                error = error.with_arg(name, value);
            }
            errors.push(error);
        }
    }
    errors
}

/// One language-rule diagnostic row before conversion to `SemanticError`.
struct LanguageDiagnostic {
    /// Stable issue identity, also used in diagnostic deduplication.
    issue: &'static str,
    /// Source byte range reported to the caller.
    span: Span,
    /// Named rendering inputs; empty means the issue requires no extra data.
    args: Vec<(&'static str, String)>,
}

/// Translate one failure into its language-rule diagnostic, or `None` for a
/// capability fact (recursion, callee verdicts, division and shift guards,
/// deferred lowering, width refusals). A `StoreOutOfRange` also needs the
/// width row its span recorded; without one it stays in the report only.
fn language_failure(
    failure: &KernelRequirementFailure,
    widths: &[KernelWidthRequirement],
) -> Option<LanguageDiagnostic> {
    match failure {
        KernelRequirementFailure::IntermediateOutOfRange { span, range } => {
            Some(LanguageDiagnostic {
                issue: ISSUE_WIDE_INTERMEDIATE,
                span: *span,
                args: vec![("extent", extent_label(range))],
            })
        }
        KernelRequirementFailure::UnsupportedIntegerRange { span } => Some(LanguageDiagnostic {
            issue: ISSUE_EXTENT_UNPROVEN,
            span: *span,
            args: vec![("extent", "unknown".to_string())],
        }),
        KernelRequirementFailure::StoreOutOfRange { span, .. } => {
            store_width(*span, widths).map(|width| LanguageDiagnostic {
                issue: ISSUE_TRAPPING_STORE,
                span: *span,
                args: vec![("width", width.faber_marker().to_string())],
            })
        }
        KernelRequirementFailure::RecursiveCall
        | KernelRequirementFailure::CalleeNotAdmitted { .. }
        | KernelRequirementFailure::DivideByZeroPossible { .. }
        | KernelRequirementFailure::NegativeShiftCountPossible { .. }
        | KernelRequirementFailure::SaturatingLoweringDeferred { .. }
        | KernelRequirementFailure::TensorEdgePolicyDeferred { .. }
        | KernelRequirementFailure::UnsupportedIntegerWidth { .. }
        | KernelRequirementFailure::UnsupportedFloatWidth { .. }
        | KernelRequirementFailure::CheckedStoreLoweringUnsupported { .. } => None,
    }
}

/// The carrier width recorded for a store at the same span as its range
/// failure. `StoreOutOfRange` carries only the value range, so the width comes
/// from the row the store already recorded.
fn store_width(span: Span, widths: &[KernelWidthRequirement]) -> Option<NumericWidth> {
    widths
        .iter()
        .find(|row| row.span == span)
        .map(|row| row.width)
}

/// Render the diagnostic `extent`: fully constant endpoints as `min..max`,
/// any symbolic axis or parameter as `shape`, and other unevaluable arithmetic
/// as `unknown`. The label is not a serialization of the endpoint expression.
fn extent_label(range: &KernelValueRange) -> String {
    if let (Some(minimum), Some(maximum)) = (constant(&range.minimum), constant(&range.maximum)) {
        return format!("{minimum}..{maximum}");
    }
    if contains_shape(range) {
        return "shape".to_string();
    }
    "unknown".to_string()
}

/// The declared tier of every kernel function and kernel method of a module,
/// keyed by definition. A kernel with no tier word maps to
/// [`KernelTier::Default`]. The module-artifact loader re-derives this from
/// the loaded HIR annotations, because the serialized requirement wire
/// carries no tier. Only top-level kernel functions and struct kernel methods
/// are collected; a module without them returns an empty map. `interner`
/// must resolve the symbols in the supplied HIR. No input is mutated and no
/// annotations are validated or diagnosed here.
///
/// # Panics
///
/// Panics if an annotation symbol resolved by the tier reader is out of
/// bounds for `interner`.
#[must_use]
pub fn declared_kernel_tiers(
    hir: &radix_hir::HirModule,
    interner: &Interner,
) -> FxHashMap<DefId, KernelTier> {
    let mut tiers = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) if function.is_kernel => {
                tiers.insert(
                    item.def_id,
                    radix_hir::kernel_tier_of(&item.annotations, interner),
                );
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if method.func.is_kernel {
                        tiers.insert(
                            method.def_id,
                            radix_hir::kernel_tier_of(&method.annotations, interner),
                        );
                    }
                }
            }
            _ => {}
        }
    }
    tiers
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

/// Infer the requirement report for one typechecked module without rewriting it.
///
/// Supply coherent HIR, resolver, type/index arenas, interner, and tensor
/// edge-policy facts from the same analysis. Module constants should already
/// be folded. `recursive_kernels` and `kernel_calls` are the legality pass's
/// cycle set and complete local kernel call graph. Type and alias projections
/// followed here must terminate. Missing expression types are tolerated but
/// may lose a range proof; they are not permission to bypass typechecking.
///
/// Every top-level kernel function, struct kernel method, and outermost
/// device region gets a row for every [`DEVICE_TARGETS`] entry, including
/// refusals. Nested regions receive no separate row. With neither kernels
/// nor regions the result is empty. Kernel rows retain module item/method
/// order, and regions retain discovery order. Tiers are read from the HIR
/// annotations after numeric analysis; this function does not apply safe-mode
/// tier policy itself.
///
/// Refusals are returned as data, not a `Result` or emitted diagnostics;
/// call `language_errors` to obtain the semantic-error subset. Inputs are
/// read-only and no external tools or files are used. Bodies can be walked
/// again for constant-argument specializations and custom policy callbacks;
/// call-graph propagation computes reachability separately for each kernel.
///
/// # Panics
///
/// Invalid type/index handles or symbols can panic in their accompanying
/// arenas. Region reporting uses unsaturated `u32` counts, which can panic
/// on overflow when overflow checks are enabled. These are not recovered
/// into requirement failures.
#[must_use]
pub fn check(
    hir: &radix_hir::HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    recursive_kernels: &FxHashSet<DefId>,
    kernel_calls: &FxHashMap<DefId, Vec<DefId>>,
    tensor_edge_policies: &TensorEdgePolicyTable,
) -> KernelRequirementsReport {
    let facts = TypeFacts::from_hir(hir);
    let mut callables: FxHashMap<DefId, (&HirFunction, Span)> = FxHashMap::default();
    let mut private_kernels: FxHashSet<DefId> = FxHashSet::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) => {
                callables.insert(item.def_id, (function.as_ref(), item.span));
                if function.is_kernel && !is_public_kernel(&item.annotations, interner) {
                    private_kernels.insert(item.def_id);
                }
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    callables.insert(method.def_id, (&method.func, method.span));
                    if method.func.is_kernel && !is_public_kernel(&method.annotations, interner) {
                        private_kernels.insert(method.def_id);
                    }
                }
            }
            _ => {}
        }
    }
    // Folded values of the module's immutable constants, by definition: they
    // seed exact ranges for paths and constant call arguments.
    let const_values: FxHashMap<DefId, i128> = hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Constant(konst) = &item.kind else {
                return None;
            };
            (konst.statica.is_some() && !konst.mutable)
                .then(|| crate::passes::const_int_value(&konst.value))
                .flatten()
                .map(|value| (item.def_id, value))
        })
        .collect();
    let mut kernels = Vec::new();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) if function.is_kernel => {
                let mut kernel = analyze_kernel(
                    item.def_id,
                    function,
                    &facts,
                    &const_values,
                    resolver,
                    types,
                    interner,
                    tensor_edge_policies,
                    recursive_kernels.contains(&item.def_id),
                    None,
                    None,
                );
                analyze_limes_callbacks(
                    &mut kernel,
                    function,
                    tensor_edge_policies,
                    &callables,
                    types,
                    interner,
                    &facts,
                    resolver,
                    &const_values,
                    recursive_kernels,
                );
                kernels.push(kernel);
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if method.func.is_kernel {
                        let mut kernel = analyze_kernel(
                            method.def_id,
                            &method.func,
                            &facts,
                            &const_values,
                            resolver,
                            types,
                            interner,
                            tensor_edge_policies,
                            recursive_kernels.contains(&method.def_id),
                            None,
                            None,
                        );
                        analyze_limes_callbacks(
                            &mut kernel,
                            &method.func,
                            tensor_edge_policies,
                            &callables,
                            types,
                            interner,
                            &facts,
                            resolver,
                            &const_values,
                            recursive_kernels,
                        );
                        kernels.push(kernel);
                    }
                }
            }
            _ => {}
        }
    }
    seed_constant_kernel_arguments(
        &mut kernels,
        hir,
        &facts,
        &callables,
        &private_kernels,
        &const_values,
        resolver,
        types,
        interner,
        tensor_edge_policies,
        recursive_kernels,
    );
    // Call-site callback analysis has already contributed coordinate-seeded
    // facts. Callback identities are excluded from the published callee list;
    // the propagation step also receives them to classify missing summaries.
    let callback_defs: FxHashSet<DefId> = tensor_edge_policies
        .calls
        .values()
        .filter_map(|policy| match policy {
            ResolvedTensorEdgePolicy::Custom {
                remap, transform, ..
            } => Some(std::iter::once(*remap).chain(transform.iter().copied())),
            ResolvedTensorEdgePolicy::Builtin(_) | ResolvedTensorEdgePolicy::Deferred { .. } => {
                None
            }
        })
        .flatten()
        .collect();
    propagate_callee_requirements(
        &mut kernels,
        kernel_calls,
        recursive_kernels,
        &callback_defs,
    );
    let mut regions = Vec::new();
    super::device_region::for_each_region(hir, &mut |body, depth, outer| {
        // A nested region is refused by the legality pass; the outer row
        // already covers its statements.
        if depth == 0 {
            regions.push(analyze_region(
                body,
                outer,
                &facts,
                &const_values,
                resolver,
                types,
                interner,
                tensor_edge_policies,
            ));
        }
    });
    let mut report = KernelRequirementsReport { kernels, regions };
    report.apply_tiers(&declared_kernel_tiers(hir, interner));
    report
}

/// Whether a kernel declaration carries the `publica` launch marker.
fn is_public_kernel(annotations: &[HirAnnotation], interner: &Interner) -> bool {
    annotations
        .iter()
        .any(|annotation| interner.resolve(annotation.family) == "publica")
}

/// The folded integer value of an imported `module.CONST` member, when the
/// exporter folded it.
fn imported_int_const(resolver: &Resolver, object: &HirExpression, member: Symbol) -> Option<i128> {
    let HirExpressionKind::Path(module) = &object.kind else {
        return None;
    };
    let namespace = resolver
        .get_symbol(*module)
        .filter(|namespace| namespace.kind == SymbolKind::Module)?;
    match resolver.namespace_file_const_value_canonical(namespace.name, member)? {
        crate::file_interface::InterfaceConstValue::Int(value) => Some(*value),
        _ => None,
    }
}

/// Exact integer value recognized for private-kernel argument seeding.
///
/// Handles literals, folded module/imported constants, implicit conversions,
/// negation, and checked `i128` arithmetic. `None` means unsupported input,
/// missing imported data, division by zero, or arithmetic overflow. This
/// helper currently uses Rust's truncating `checked_div`/`checked_rem`, unlike
/// the floor-division transfer used by `binary_range`.
fn kernel_constant_argument(
    expr: &HirExpression,
    const_values: &FxHashMap<DefId, i128>,
    resolver: &Resolver,
) -> Option<i128> {
    match &expr.kind {
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => Some(i128::from(*value)),
        HirExpressionKind::Literal(radix_hir::HirLiteral::BigInt(_)) => {
            crate::passes::const_int_value(expr)
        }
        HirExpressionKind::Path(def_id) => const_values.get(def_id).copied(),
        HirExpressionKind::Field(object, member) => match &object.kind {
            HirExpressionKind::Path(module) => resolver
                .get_symbol(*module)
                .filter(|namespace| namespace.kind == SymbolKind::Module)
                .and_then(|namespace| {
                    resolver.namespace_file_const_value_canonical(namespace.name, *member)
                })
                .and_then(|value| match value {
                    crate::file_interface::InterfaceConstValue::Int(value) => Some(*value),
                    _ => None,
                }),
            _ => None,
        },
        HirExpressionKind::Conversio {
            source,
            implicit: Some(_),
            ..
        } => kernel_constant_argument(source, const_values, resolver),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
            kernel_constant_argument(inner, const_values, resolver)?.checked_neg()
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            let lhs = kernel_constant_argument(lhs, const_values, resolver)?;
            let rhs = kernel_constant_argument(rhs, const_values, resolver)?;
            match op {
                HirBinOp::Add => lhs.checked_add(rhs),
                HirBinOp::Sub => lhs.checked_sub(rhs),
                HirBinOp::Mul => lhs.checked_mul(rhs),
                HirBinOp::Div => lhs.checked_div(rhs),
                HirBinOp::Mod => lhs.checked_rem(rhs),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Collects the constant integer argument tuple each private kernel callee is
/// reached with, so an inlined callee can be analyzed with concrete parameters.
struct KernelCallCollector<'a, 'hir> {
    /// Every function and method of the module, by definition, so a callee
    /// can be told a kernel from a host callable.
    callables: &'a FxHashMap<DefId, (&'hir HirFunction, Span)>,
    /// The module's folded constants, by definition.
    const_values: &'a FxHashMap<DefId, i128>,
    /// Supplies imported `module.CONST` values.
    resolver: &'a Resolver,
    /// The module's type table, to find integer-typed parameters.
    types: &'a TypeTable,
    /// Per kernel callee, one entry per call site: the constant argument
    /// tuple keyed by parameter definition, or `None` when an integer
    /// parameter received a non-constant argument.
    sites: FxHashMap<DefId, Vec<Option<FxHashMap<DefId, i128>>>>,
}

impl HirVisitor for KernelCallCollector<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Call(callee, _, args, _) = &expr.kind
            && let HirExpressionKind::Path(callee_def) = &callee.kind
            && let Some((function, _)) = self.callables.get(callee_def)
            && function.is_kernel
        {
            let mut seed = FxHashMap::default();
            // A site proves something only while every integer parameter of
            // the callee received a constant argument.
            let mut complete = true;
            for (position, param) in function.params.iter().enumerate() {
                if integer_slot(param.ty, self.types).is_none() {
                    continue;
                }
                let Some(value) = args.get(position).and_then(|arg| {
                    kernel_constant_argument(&arg.expr, self.const_values, self.resolver)
                }) else {
                    complete = false;
                    break;
                };
                seed.insert(param.def_id, value);
            }
            self.sites
                .entry(*callee_def)
                .or_default()
                .push(complete.then_some(seed));
        }
        walk_expr(self, expr);
    }
}

/// Seed private, nonrecursive helpers from direct path calls in kernel bodies.
///
/// Host bodies and method-call syntax are not scanned for seed tuples. A
/// `publica` marker prevents seeding because host launches are not bounded by
/// the local kernel call sites. Every recognized site must supply constants
/// for all integer parameters; one incomplete site retains the original row.
/// Each distinct complete tuple is reanalyzed, then `merge_seeded_target_report`
/// replaces the original per-target facts. A helper with no recognized sites
/// is unchanged; seeding is a single collection/reanalysis step, not an
/// interprocedural constant-propagation fixed point.
#[allow(clippy::too_many_arguments)]
fn seed_constant_kernel_arguments(
    kernels: &mut [KernelRequirement],
    hir: &radix_hir::HirModule,
    facts: &TypeFacts,
    callables: &FxHashMap<DefId, (&HirFunction, Span)>,
    private_kernels: &FxHashSet<DefId>,
    const_values: &FxHashMap<DefId, i128>,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    tensor_edge_policies: &TensorEdgePolicyTable,
    recursive_kernels: &FxHashSet<DefId>,
) {
    let mut collector = KernelCallCollector {
        callables,
        const_values,
        resolver,
        types,
        sites: FxHashMap::default(),
    };
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) if function.is_kernel => {
                collector.visit_function(function);
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if method.func.is_kernel {
                        collector.visit_function(&method.func);
                    }
                }
            }
            _ => {}
        }
    }
    for (callee, sites) in collector.sites {
        if !private_kernels.contains(&callee) || recursive_kernels.contains(&callee) {
            continue;
        }
        // One site with a non-constant integer argument keeps the
        // conservative row: the callee must stay analyzable as if every
        // parameter were unknown.
        if sites.iter().any(Option::is_none) {
            continue;
        }
        let mut tuples: Vec<&FxHashMap<DefId, i128>> = Vec::new();
        for tuple in sites.iter().flatten() {
            if !tuples.contains(&tuple) {
                tuples.push(tuple);
            }
        }
        // No integer parameters to seed: the conservative row already says
        // everything a specialization could.
        if tuples.len() == 1 && tuples[0].is_empty() {
            continue;
        }
        let Some((function, _)) = callables.get(&callee).copied() else {
            continue;
        };
        let Some(conservative) = kernels
            .iter()
            .find(|kernel| kernel.def_id == callee)
            .cloned()
        else {
            continue;
        };
        let mut seeded_rows: Vec<KernelRequirement> = Vec::new();
        for tuple in tuples {
            let mut seeded = analyze_kernel(
                callee,
                function,
                facts,
                const_values,
                resolver,
                types,
                interner,
                tensor_edge_policies,
                recursive_kernels.contains(&callee),
                None,
                Some(tuple),
            );
            analyze_limes_callbacks(
                &mut seeded,
                function,
                tensor_edge_policies,
                callables,
                types,
                interner,
                facts,
                resolver,
                const_values,
                recursive_kernels,
            );
            seeded_rows.push(seeded);
        }
        let Some(row) = kernels.iter_mut().find(|kernel| kernel.def_id == callee) else {
            continue;
        };
        for conservative_report in &conservative.target_reports {
            let seeded_reports: Vec<KernelTargetRequirement> = seeded_rows
                .iter()
                .filter_map(|seeded| {
                    seeded
                        .target_reports
                        .iter()
                        .find(|report| report.target == conservative_report.target)
                        .cloned()
                })
                .collect();
            if let Some(target_report) = row
                .target_reports
                .iter_mut()
                .find(|report| report.target == conservative_report.target)
            {
                *target_report = merge_seeded_target_report(conservative_report, &seeded_reports);
            }
        }
    }
}

/// Merge the constant-argument specializations of one private kernel target row.
///
/// Callers must supply rows for the same kernel and target; this is not
/// validated. An empty `seeded` slice returns `conservative` unchanged. With
/// seeds, failures are intersected using `same_seeded_failure`: range-bearing
/// failures match by variant and span even when their payloads differ. The
/// surviving payloads and requirement lists are deduplicated unions in seed
/// order. A blocker found in only some specializations is therefore dropped.
///
/// Target identity, recursion, and the initial callee list come from the
/// conservative row; seeded callees are appended if absent. Admission is
/// recomputed from the intersected failures, independently of the unioned
/// trapping-store facts. The inputs are not mutated.
pub(super) fn merge_seeded_target_report(
    conservative: &KernelTargetRequirement,
    seeded: &[KernelTargetRequirement],
) -> KernelTargetRequirement {
    if seeded.is_empty() {
        return conservative.clone();
    }
    let failures = dedupe(
        seeded
            .iter()
            .flat_map(|report| report.failures.iter())
            .filter(|failure| {
                seeded.iter().all(|report| {
                    report
                        .failures
                        .iter()
                        .any(|candidate| same_seeded_failure(failure, candidate))
                })
            })
            .cloned()
            .collect(),
    );
    let mut callees = conservative.callees.clone();
    for callee in seeded
        .iter()
        .flat_map(|report| report.callees.iter().copied())
    {
        if !callees.contains(&callee) {
            callees.push(callee);
        }
    }
    KernelTargetRequirement {
        target: conservative.target,
        admitted: failures.is_empty(),
        recursive: conservative.recursive,
        callees,
        widths: dedupe(
            seeded
                .iter()
                .flat_map(|report| report.widths.iter().cloned())
                .collect(),
        ),
        extent_conditions: dedupe(
            seeded
                .iter()
                .flat_map(|report| report.extent_conditions.iter().cloned())
                .collect(),
        ),
        trapping_stores: dedupe(
            seeded
                .iter()
                .flat_map(|report| report.trapping_stores.iter().cloned())
                .collect(),
        ),
        failures,
    }
}

/// Whether two seeded failures describe the same blocker. Range payloads can
/// differ between constant call-site specializations, but the blocker remains
/// real when every specialization exceeds the envelope at the same operation.
fn same_seeded_failure(lhs: &KernelRequirementFailure, rhs: &KernelRequirementFailure) -> bool {
    match (lhs, rhs) {
        (
            KernelRequirementFailure::IntermediateOutOfRange { span: lhs, .. },
            KernelRequirementFailure::IntermediateOutOfRange { span: rhs, .. },
        )
        | (
            KernelRequirementFailure::StoreOutOfRange { span: lhs, .. },
            KernelRequirementFailure::StoreOutOfRange { span: rhs, .. },
        ) => lhs == rhs,
        _ => lhs == rhs,
    }
}

/// Analyze one kernel body (or one custom-policy callback body) into
/// requirement rows.
///
/// `coordinate_ranges` seeds the first parameter with per-axis coordinate
/// ranges — a `limes` callback's lane binder — and `constant_params` seeds
/// parameters with constant call-site values from the specialization of a
/// private callee; both are `None` for a plain kernel. `recursive` is the
/// legality pass's cycle verdict, folded into every target row.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
fn analyze_kernel(
    def_id: DefId,
    function: &HirFunction,
    facts: &TypeFacts,
    const_values: &FxHashMap<DefId, i128>,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    tensor_edge_policies: &TensorEdgePolicyTable,
    recursive: bool,
    coordinate_ranges: Option<&[AbstractRange]>,
    constant_params: Option<&FxHashMap<DefId, i128>>,
) -> KernelRequirement {
    let mut base = BodyFacts {
        types,
        facts,
        interner,
        tensor_edge_policies,
        const_values,
        resolver,
        ranges: FxHashMap::default(),
        size_params_by_name: function
            .type_params
            .iter()
            .filter(|param| param.kind == radix_syntax::GenericParamKind::Magnitudo)
            .map(|param| (param.name, param.def_id))
            .collect(),
        launch_uniform_locals: function
            .type_params
            .iter()
            .filter(|param| param.kind == radix_syntax::GenericParamKind::Magnitudo)
            .map(|param| param.def_id)
            .chain(function.params.iter().filter_map(|param| {
                is_prelaunch_scalar_param_ty(types, param.ty).then_some(param.def_id)
            }))
            .collect(),
        in_prelaunch_prefix: coordinate_ranges.is_none(),
        parameter_types: FxHashMap::default(),
        parameter_aliases: FxHashMap::default(),
        local_slot_types: FxHashMap::default(),
        local_stores_bounded: FxHashMap::default(),
        range_only_bindings: FxHashSet::default(),
        coordinate_ranges: FxHashMap::default(),
        expression_vectors: FxHashMap::default(),
        lane_positive_extents: FxHashSet::default(),
        annotated_local_slots: FxHashSet::default(),
        narrowing_guard_slot: None,
        has_signed_coordinate_input: coordinate_ranges.is_some(),
        failures: Vec::new(),
        wide_intermediates: Vec::new(),
        conditions: Vec::new(),
        trapping_stores: Vec::new(),
        narrowing_guards: Vec::new(),
        widths: Vec::new(),
        return_type: function.ret_ty,
    };
    for param in &function.params {
        base.parameter_types.insert(param.def_id, param.ty);
    }
    for (position, param) in function.params.iter().enumerate() {
        if position == 0
            && let Some(coordinates) = coordinate_ranges
        {
            base.range_only_bindings.insert(param.def_id);
            base.coordinate_ranges
                .insert(param.def_id, coordinates.to_vec());
            base.widths.push(KernelWidthRequirement {
                span: param.span,
                primitive: Primitive::Numerus,
                width: NumericWidth::I32,
                policy: KernelNumericPolicy::Exact,
            });
            base.ranges.insert(param.def_id, AbstractRange::unknown());
        } else {
            base.record_type(param.ty, param.span);
            let range = match constant_params.and_then(|values| values.get(&param.def_id)) {
                Some(value) => AbstractRange::exact(*value),
                None => AbstractRange::from_type(param.ty, types),
            };
            base.ranges.insert(param.def_id, range);
        }
    }
    base.bind_size_values(function);
    if let Some(ret_ty) = function.ret_ty
        && !is_integer_value_type(Some(ret_ty), types)
    {
        base.record_type(
            ret_ty,
            function
                .body
                .as_ref()
                .map_or(Span::default(), |body| body.span),
        );
    }
    if let Some(body) = &function.body {
        base.visit_block_stateful(body);
    }
    let widths = dedupe(base.widths);
    let conditions = dedupe(base.conditions);
    let trapping_stores = dedupe(base.trapping_stores);
    let narrowing_guards = dedupe(base.narrowing_guards);
    let failures = dedupe(base.failures);
    let wide_intermediates = dedupe(base.wide_intermediates);

    KernelRequirement {
        def_id,
        name: interner.resolve(function.name).to_owned(),
        tier: KernelTier::Default,
        target_reports: target_rows(
            &failures,
            &wide_intermediates,
            &widths,
            &conditions,
            &trapping_stores,
            recursive,
        ),
        carried_intermediates: wide_intermediates
            .iter()
            .filter(|(_, range, native)| !*native && wide_lane_width(range) == NumericWidth::I64)
            .map(|(span, _, _)| *span)
            .collect(),
        narrowing_guards,
    }
}

/// One requirement row per device target from the facts a body produced.
/// Target-independent failures land in every row; each row then adds the
/// target's own refusals — wide intermediates, unsupported widths, and the
/// deferred saturating store.
fn target_rows(
    failures: &[KernelRequirementFailure],
    wide_intermediates: &[(Span, KernelValueRange, bool)],
    widths: &[KernelWidthRequirement],
    conditions: &[KernelExtentCondition],
    trapping_stores: &[KernelTrappingStore],
    recursive: bool,
) -> Vec<KernelTargetRequirement> {
    DEVICE_TARGETS
        .iter()
        .copied()
        .map(|target| {
            let mut target_failures = failures.to_vec();
            if recursive {
                target_failures.push(KernelRequirementFailure::RecursiveCall);
            }
            if !target.lowers_checked_implicit_store() {
                target_failures.extend(trapping_stores.iter().map(|store| {
                    KernelRequirementFailure::CheckedStoreLoweringUnsupported {
                        span: store.span,
                        width: store.width,
                    }
                }));
            }
            // A wide intermediate is accepted on a target with wide values
            // when its range fits the signed 64-bit carrier: either its
            // expression type is already that lane, or it is narrow integer
            // arithmetic, which the device computes in the carrier and checks
            // at the store (`radix_mir::wide_carriers`, the `NarrowStore`
            // checked site). An unsigned range past the signed carrier needs a
            // native `u64` expression.
            for (span, range, native) in wide_intermediates {
                if (*native || wide_lane_width(range) == NumericWidth::I64)
                    && target.supports_wide_kernel_values()
                {
                    continue;
                }
                target_failures.push(KernelRequirementFailure::UnsupportedIntegerWidth {
                    span: *span,
                    width: wide_lane_width(range),
                });
            }
            for requirement in widths {
                if requirement.policy == KernelNumericPolicy::Saturating {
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
                recursive,
                callees: Vec::new(),
                widths: widths.to_vec(),
                extent_conditions: conditions.to_vec(),
                trapping_stores: trapping_stores.to_vec(),
                failures,
            }
        })
        .collect()
}

/// Requirements of one `fac machina` region: the same body facts a kernel
/// body gets, over the block's statements, with no parameters.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
fn analyze_region(
    region: &super::device_region::RegionBody<'_>,
    outer: &super::device_region::OuterNames,
    facts: &TypeFacts,
    const_values: &FxHashMap<DefId, i128>,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    tensor_edge_policies: &TensorEdgePolicyTable,
) -> DeviceRegionRequirement {
    let region_facts = super::device_region::region_facts(resolver, types, outer, interner, region);
    let mut base = BodyFacts {
        types,
        facts,
        interner,
        tensor_edge_policies,
        const_values,
        resolver,
        ranges: FxHashMap::default(),
        size_params_by_name: FxHashMap::default(),
        launch_uniform_locals: FxHashSet::default(),
        in_prelaunch_prefix: false,
        parameter_types: FxHashMap::default(),
        parameter_aliases: FxHashMap::default(),
        local_slot_types: FxHashMap::default(),
        local_stores_bounded: FxHashMap::default(),
        range_only_bindings: FxHashSet::default(),
        coordinate_ranges: FxHashMap::default(),
        expression_vectors: FxHashMap::default(),
        lane_positive_extents: FxHashSet::default(),
        annotated_local_slots: FxHashSet::default(),
        narrowing_guard_slot: None,
        has_signed_coordinate_input: false,
        failures: Vec::new(),
        wide_intermediates: Vec::new(),
        conditions: Vec::new(),
        trapping_stores: Vec::new(),
        narrowing_guards: Vec::new(),
        widths: Vec::new(),
        return_type: None,
    };
    base.bind_captured_size_values(&region_facts.captured);
    for statement in region.statements {
        base.visit_statement_stateful(statement);
    }
    if let Some(tail) = region.tail {
        base.evaluate(tail);
    }
    let widths = dedupe(base.widths);
    let conditions = dedupe(base.conditions);
    let trapping_stores = dedupe(base.trapping_stores);
    let narrowing_guards = dedupe(base.narrowing_guards);
    let failures = dedupe(base.failures);
    let wide_intermediates = dedupe(base.wide_intermediates);
    DeviceRegionRequirement {
        span: region.span,
        target_reports: target_rows(
            &failures,
            &wide_intermediates,
            &widths,
            &conditions,
            &trapping_stores,
            false,
        ),
        facts: region_facts,
        host_syncs: 0,
        narrowing_guards,
    }
}

/// Fold the custom `limes` policy callbacks a kernel's body calls into that
/// kernel's own rows: each callback is analyzed with the coordinate ranges
/// its call site's shift expression proves (plus the launch conditions that
/// keep them in the signed coordinate carrier), then unioned into the owner's
/// per-target rows.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
fn analyze_limes_callbacks(
    owner: &mut KernelRequirement,
    kernel_function: &HirFunction,
    policies: &TensorEdgePolicyTable,
    callables: &FxHashMap<DefId, (&HirFunction, Span)>,
    types: &TypeTable,
    interner: &Interner,
    facts: &TypeFacts,
    resolver: &Resolver,
    const_values: &FxHashMap<DefId, i128>,
    recursive_kernels: &FxHashSet<DefId>,
) {
    analyze_limes_callbacks_inner(
        owner,
        kernel_function,
        policies,
        callables,
        types,
        interner,
        facts,
        resolver,
        const_values,
        recursive_kernels,
        &mut FxHashSet::default(),
    );
}

/// `analyze_limes_callbacks` with a descent guard: `active_callbacks`
/// holds the callback definitions currently being analyzed, so a callback
/// that reaches a policy already on the stack is recorded as a
/// `RecursiveCall` instead of recursing forever.
// WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
#[allow(clippy::too_many_arguments)]
fn analyze_limes_callbacks_inner(
    owner: &mut KernelRequirement,
    kernel_function: &HirFunction,
    policies: &TensorEdgePolicyTable,
    callables: &FxHashMap<DefId, (&HirFunction, Span)>,
    types: &TypeTable,
    interner: &Interner,
    facts: &TypeFacts,
    resolver: &Resolver,
    const_values: &FxHashMap<DefId, i128>,
    recursive_kernels: &FxHashSet<DefId>,
    active_callbacks: &mut FxHashSet<DefId>,
) {
    let mut collector = PolicyCallCollector {
        policies,
        expressions: FxHashMap::default(),
        needed_expressions: policies
            .calls
            .keys()
            .copied()
            .chain(
                policies
                    .limes_contexts
                    .values()
                    .map(|context| context.shift_expression),
            )
            .collect(),
        policy_calls: Vec::new(),
    };
    collector.visit_function(kernel_function);

    for call_id in collector.policy_calls {
        let Some(ResolvedTensorEdgePolicy::Custom {
            remap, transform, ..
        }) = policies.calls.get(&call_id)
        else {
            continue;
        };
        let Some(call_expr) = collector.expressions.get(&call_id) else {
            continue;
        };
        let coordinate_seed = policies.limes_contexts.get(&call_id).and_then(|context| {
            let shifts = collector.expressions.get(&context.shift_expression)?;
            callback_coordinate_ranges(context.source_shape, shifts, types)
        });
        let callback_defs = std::iter::once(*remap).chain(transform.iter().copied());
        for callback_def in callback_defs {
            if !active_callbacks.insert(callback_def) {
                add_callback_failure(owner, &KernelRequirementFailure::RecursiveCall);
                continue;
            }
            let Some((callback, _)) = callables.get(&callback_def).copied() else {
                add_callback_failure(
                    owner,
                    &KernelRequirementFailure::CalleeNotAdmitted {
                        callee: callback_def,
                    },
                );
                active_callbacks.remove(&callback_def);
                continue;
            };
            let coordinates = coordinate_seed
                .as_ref()
                .map(|(ranges, _)| ranges.as_slice());
            let mut callback_report = analyze_kernel(
                callback_def,
                callback,
                facts,
                const_values,
                resolver,
                types,
                interner,
                policies,
                recursive_kernels.contains(&callback_def),
                coordinates,
                None,
            );
            if let Some((_, conditions)) = &coordinate_seed {
                for report in &mut callback_report.target_reports {
                    report.extent_conditions.extend(conditions.iter().cloned());
                    report.extent_conditions =
                        dedupe(std::mem::take(&mut report.extent_conditions));
                }
            } else {
                add_callback_failure(
                    &mut callback_report,
                    &KernelRequirementFailure::UnsupportedIntegerRange {
                        span: call_expr.span,
                    },
                );
            }
            analyze_limes_callbacks_inner(
                &mut callback_report,
                callback,
                policies,
                callables,
                types,
                interner,
                facts,
                resolver,
                const_values,
                recursive_kernels,
                active_callbacks,
            );

            for owner_report in &mut owner.target_reports {
                if let Some(callback_report) = callback_report
                    .target_reports
                    .iter()
                    .find(|report| report.target == owner_report.target)
                {
                    owner_report
                        .widths
                        .extend(callback_report.widths.iter().cloned());
                    owner_report
                        .extent_conditions
                        .extend(callback_report.extent_conditions.iter().cloned());
                    owner_report
                        .trapping_stores
                        .extend(callback_report.trapping_stores.iter().cloned());
                    owner_report
                        .failures
                        .extend(callback_report.failures.iter().cloned());
                } else {
                    owner_report
                        .failures
                        .push(KernelRequirementFailure::CalleeNotAdmitted {
                            callee: callback_def,
                        });
                }
                owner_report.widths = dedupe(std::mem::take(&mut owner_report.widths));
                owner_report.extent_conditions =
                    dedupe(std::mem::take(&mut owner_report.extent_conditions));
                owner_report.trapping_stores =
                    dedupe(std::mem::take(&mut owner_report.trapping_stores));
                owner_report.failures = dedupe(std::mem::take(&mut owner_report.failures));
                owner_report.admitted = owner_report.failures.is_empty();
            }
            active_callbacks.remove(&callback_def);
        }
    }
}

/// Stamp one failure onto every target row of a report and close admission.
fn add_callback_failure(report: &mut KernelRequirement, failure: &KernelRequirementFailure) {
    for target in &mut report.target_reports {
        target.failures.push(failure.clone());
        target.failures = dedupe(std::mem::take(&mut target.failures));
        target.admitted = false;
    }
}

/// The per-axis coordinate ranges a `limes` shift gives the callback's lane
/// binder, plus the launch conditions that keep them inside the signed
/// 32-bit coordinate carrier.
///
/// `None` means the shift cannot seed coordinates at all — a non-literal or
/// rank-mismatched offset list, an offset that provably leaves
/// `[i32::MIN, i32::MAX]`, or a symbolic range with no usable bound — and the
/// caller refuses the call by extent instead.
fn callback_coordinate_ranges(
    shape: IndexId,
    shift_expression: &HirExpression,
    types: &TypeTable,
) -> Option<(Vec<AbstractRange>, Vec<KernelExtentCondition>)> {
    let dimensions = match types.get_index(shape) {
        IndexExpr::Tuple(dimensions) => dimensions.clone(),
        IndexExpr::Unspecified | IndexExpr::Infer(_) => return None,
        _ => vec![shape],
    };
    let HirExpressionKind::Array(elements) = &shift_expression.kind else {
        return None;
    };
    if elements.len() != dimensions.len() {
        return None;
    }

    let mut ranges = Vec::with_capacity(dimensions.len());
    let mut conditions = Vec::new();
    for (dimension, element) in dimensions.into_iter().zip(elements) {
        let HirArrayElement::Expr(offset_expr) = element else {
            return None;
        };
        let offset = crate::passes::const_int_value(offset_expr)?;
        let coordinate = coordinate_range(dimension, types);
        let KernelValueRange { minimum, maximum } = coordinate.0?;
        let range = KernelValueRange {
            minimum: add(minimum, KernelRangeExpr::Constant(offset)),
            maximum: add(maximum, KernelRangeExpr::Constant(offset)),
        };
        let minimum_bounds = symbolic_bounds(&range.minimum);
        let maximum_bounds = symbolic_bounds(&range.maximum);
        // Provably outside the signed 32-bit carrier on either end: no
        // launch can satisfy it.
        let impossible = minimum_bounds
            .minimum
            .is_some_and(|minimum| minimum > 2_147_483_647)
            || maximum_bounds
                .minimum
                .is_some_and(|maximum| maximum > 2_147_483_647)
            || maximum_bounds
                .maximum
                .is_some_and(|maximum| maximum < DEVICE_INTEGER_MIN);
        // Every symbolic value is already inside the carrier: proven, so no
        // launch condition is needed.
        let fits = minimum_bounds
            .minimum
            .is_some_and(|minimum| minimum >= DEVICE_INTEGER_MIN)
            && maximum_bounds
                .maximum
                .is_some_and(|maximum| maximum <= 2_147_483_647);
        if impossible
            || constant(&range.minimum)
                .is_some_and(|min| !(DEVICE_INTEGER_MIN..=2_147_483_647).contains(&min))
        {
            return None;
        }
        if !fits {
            // Unproven but symbolic and still boundable: keep the axis and
            // let the launch carry the condition. A range that names no
            // extent, or whose least possible maximum already leaves the
            // carrier, has nothing a launch could check.
            if !contains_shape(&range)
                || minimum_bounds
                    .minimum
                    .is_none_or(|minimum| minimum < DEVICE_INTEGER_MIN)
                || maximum_bounds
                    .minimum
                    .is_none_or(|maximum| maximum > 2_147_483_647)
            {
                return None;
            }
            conditions.push(KernelExtentCondition {
                span: shift_expression.span,
                range: range.clone(),
                minimum: DEVICE_INTEGER_MIN,
                maximum: 2_147_483_647,
            });
        }
        ranges.push(AbstractRange(Some(range)));
    }
    Some((ranges, conditions))
}

/// Collects a function's `limes` policy calls together with the HIR of the
/// expressions the policy table names (each call and each shift expression),
/// so the callback analysis can read a shift's exact offset list.
struct PolicyCallCollector<'a> {
    /// The module's resolved policy table.
    policies: &'a TensorEdgePolicyTable,
    /// Cloned HIR of every needed expression, keyed by `HirId`.
    expressions: FxHashMap<HirId, HirExpression>,
    /// The expression identities worth retaining: every policy call and
    /// every `limes` shift expression the table names.
    needed_expressions: FxHashSet<HirId>,
    /// The `HirId` of each policy call seen, in visit order.
    policy_calls: Vec<HirId>,
}

impl HirVisitor for PolicyCallCollector<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.needed_expressions.contains(&expr.id) {
            self.expressions.insert(expr.id, expr.clone());
        }
        if self.policies.calls.contains_key(&expr.id) {
            self.policy_calls.push(expr.id);
        }
        walk_expr(self, expr);
    }
}

/// Index of a kernel report's target within [`DEVICE_TARGETS`].
///
/// Returns `None` for a non-device target. Published kernel reports contain
/// only `DEVICE_TARGETS`; callers fail closed by omitting an impossible row.
fn device_target_index(target: Target) -> Option<usize> {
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
        Primitive::Numerus => {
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
                        || (target.supports_wide_kernel_values()
                            && requirement.width == NumericWidth::D64)
                }
                KernelNumericPolicy::Saturating | KernelNumericPolicy::SaturatingRanged => {
                    integer_width
                }
                KernelNumericPolicy::Wrapping => {
                    target.supports_wrapping_kernel_integers() && integer_width
                }
                KernelNumericPolicy::PolicyFloat => false,
            }
        }
        Primitive::Fractus => match requirement.width {
            NumericWidth::F32 => true,
            NumericWidth::F16 | NumericWidth::BF16 => target.is_device_target(),
            _ => false,
        },
        _ => false,
    }
}

/// The 64-bit lane an out-of-envelope intermediate needs: unsigned when the
/// range is non-negative and exceeds `i64`, signed otherwise.
fn wide_lane_width(range: &KernelValueRange) -> NumericWidth {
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
    if requirement.primitive == Primitive::Fractus {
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

/// Propagate summaries over the complete local kernel call graph.
///
/// A snapshot of the pre-propagation rows makes the result independent of
/// kernel iteration order. A DFS computes each kernel's distinct reachable
/// definitions, then copies their widths, conditions, and trapping stores and
/// records `CalleeNotAdmitted` for any refused or missing summary. Conditions
/// retain formal parameter/index IDs; no call-argument substitution occurs.
/// Callback definitions are omitted from `callees`; a missing callback summary
/// is tolerated because call-site callback analysis already contributed facts.
/// An existing callback summary still participates in the snapshot lookup.
fn propagate_callee_requirements(
    kernels: &mut [KernelRequirement],
    calls: &FxHashMap<DefId, Vec<DefId>>,
    recursive_kernels: &FxHashSet<DefId>,
    callback_defs: &FxHashSet<DefId>,
) {
    let target_summaries: FxHashMap<(DefId, usize), KernelTargetRequirement> = kernels
        .iter()
        .flat_map(|kernel| {
            kernel.target_reports.iter().filter_map(move |report| {
                device_target_index(report.target)
                    .map(|target| ((kernel.def_id, target), report.clone()))
            })
        })
        .collect();
    // The transitive closure of each kernel's callees (a DFS over the call
    // graph), and whether it reaches a kernel on a cycle at any depth.
    let mut requirements = Vec::with_capacity(kernels.len());
    for kernel in kernels.iter() {
        let mut reached = Vec::new();
        let mut seen = FxHashSet::default();
        let mut stack = calls.get(&kernel.def_id).cloned().unwrap_or_default();
        while let Some(callee) = stack.pop() {
            if !seen.insert(callee) {
                continue;
            }
            reached.push(callee);
            stack.extend(calls.get(&callee).into_iter().flatten().copied());
        }
        let reaches_recursion = reached
            .iter()
            .any(|callee| recursive_kernels.contains(callee));
        requirements.push((reached, reaches_recursion));
    }

    for (kernel, (reached, reaches_recursion)) in kernels.iter_mut().zip(requirements) {
        for report in &mut kernel.target_reports {
            report.callees = reached
                .iter()
                .filter(|callee| !callback_defs.contains(callee))
                .copied()
                .collect();
            report.recursive |= reaches_recursion;
            if reaches_recursion
                && !report
                    .failures
                    .contains(&KernelRequirementFailure::RecursiveCall)
            {
                report
                    .failures
                    .push(KernelRequirementFailure::RecursiveCall);
            }
            let Some(target_index) = device_target_index(report.target) else {
                continue;
            };
            for callee in &reached {
                if let Some(callee_report) = target_summaries.get(&(*callee, target_index)) {
                    report.widths.extend(callee_report.widths.iter().cloned());
                    report
                        .extent_conditions
                        .extend(callee_report.extent_conditions.iter().cloned());
                    report
                        .trapping_stores
                        .extend(callee_report.trapping_stores.iter().cloned());
                    if !callee_report.admitted {
                        report
                            .failures
                            .push(KernelRequirementFailure::CalleeNotAdmitted { callee: *callee });
                    }
                } else if callback_defs.contains(callee) {
                    // The callback's context-specific report has already been
                    // folded into the owning kernel. Its kernel callees remain
                    // in `reached` and are summarized independently below.
                } else {
                    report
                        .failures
                        .push(KernelRequirementFailure::CalleeNotAdmitted { callee: *callee });
                }
            }
            report.widths = dedupe(std::mem::take(&mut report.widths));
            report.extent_conditions = dedupe(std::mem::take(&mut report.extent_conditions));
            report.trapping_stores = dedupe(std::mem::take(&mut report.trapping_stores));
            report.failures = dedupe(std::mem::take(&mut report.failures));
            report.admitted = report.failures.is_empty();
        }
    }
}

/// The smallest value in the portable device envelope: the `i32` minimum.
/// Address and launch proofs use this envelope independently of wide values.
const DEVICE_INTEGER_MIN: i128 = -2_147_483_648;
/// The largest value in the portable envelope: the `u32` maximum. Signed
/// coordinate contexts cap it further at `i32::MAX`.
const DEVICE_INTEGER_MAX: i128 = 4_294_967_295;
/// The host's 64-bit integer intermediate range, the union of the `i64` and
/// `u64` value ranges: every exact integer intermediate must lie in it, on
/// every target.
const WIDE_INTEGER_MIN: i128 = -9_223_372_036_854_775_808;
const WIDE_INTEGER_MAX: i128 = 18_446_744_073_709_551_615;
/// Scale of a stored `d64`: an `i64` mantissa at 10⁻⁸.
const D64_STORE_SCALE: u32 = 8;

/// A `d64` constant as a scaled integer mantissa plus its decimal scale, or
/// the marker for an operation that provably overflows the carrier. Built
/// only from constants, by `constant_d64`.
#[derive(Debug, Clone, Copy)]
enum D64Constant {
    /// The value is `mantissa / 10^scale`. Multiplication can retain a scale
    /// above `D64_STORE_SCALE` when no trailing zeros can be removed.
    Value(i128, u32),
    /// A constant operation provably exceeds the 128-bit carrier, so check
    /// time reports it instead of leaving the trap to the device.
    Overflow,
}

/// One abstract integer interval. `None` is *no known range*: the value may
/// be anything, including values beyond every carrier. It is the
/// conservative start for untyped and foreign expressions and the result of
/// joins the analysis cannot express — not an error, and not merely
/// "not computed yet".
#[derive(Debug, Clone, PartialEq, Eq)]
struct AbstractRange(Option<KernelValueRange>);

impl AbstractRange {
    /// No known bounds.
    fn unknown() -> Self {
        Self(None)
    }

    /// The single exact value `value`.
    fn exact(value: i128) -> Self {
        Self(Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(value),
            maximum: KernelRangeExpr::Constant(value),
        }))
    }

    /// The declared type's constant range, or unknown for a non-integer
    /// type.
    fn from_type(ty: TypeId, types: &TypeTable) -> Self {
        type_range(ty, types).map_or_else(Self::unknown, |range| Self(Some(range)))
    }
}

/// Whether an expression's scalar type is the decimal width `d64`.
fn is_d64_type(ty: Option<TypeId>, types: &TypeTable) -> bool {
    ty.is_some_and(|ty| {
        matches!(
            types.get(numeric_scalar_type(ty, types)),
            Type::SizedNumeric(_, NumericWidth::D64)
        )
    })
}

/// Scale a whole-number constant into the stored `d64` form (a mantissa at
/// 10⁻⁸); `Overflow` when the scaled mantissa leaves `i128`.
fn decimal_constant(value: i128) -> D64Constant {
    value
        .checked_mul(10i128.pow(D64_STORE_SCALE))
        .map_or(D64Constant::Overflow, |value| {
            D64Constant::Value(value, D64_STORE_SCALE)
        })
}

/// Re-scale a mantissa to a finer (larger) scale; `None` on `i128` overflow.
fn scale_d64_constant(value: i128, from: u32, to: u32) -> Option<i128> {
    value.checked_mul(10i128.checked_pow(to.checked_sub(from)?)?)
}

/// Strip trailing zeros from a mantissa held at a finer scale than the
/// store's, so a value carried deeper than 10⁻⁸ is not mistaken for carrier
/// overflow.
fn normalize_d64_constant(mut value: i128, mut scale: u32) -> D64Constant {
    while scale > D64_STORE_SCALE && value % 10 == 0 {
        value /= 10;
        scale -= 1;
    }
    D64Constant::Value(value, scale)
}

/// The flow-sensitive walk over one kernel body or one device-region block.
/// It computes an `AbstractRange` per binding (refined by conditions,
/// merged at joins), records the widths the body names, and turns every
/// store and integer intermediate into a proof, a launch condition, or a
/// refusal row. One instance owns the facts of exactly one body; shared
/// module state (`types`, `facts`, `const_values`, …) is borrowed read-only.
/// Only the scalar `ranges` map is cloned and joined at branches/backedges;
/// coordinate vectors, parameter aliases, and range-only classifications are
/// separate walk state, not components of those joins. This is a structural
/// HIR walk, not a control-flow graph or a reachability analysis.
struct BodyFacts<'a> {
    /// The module's type table.
    types: &'a TypeTable,
    /// Struct and enum member types, so widths record through named types.
    facts: &'a TypeFacts,
    /// The module's interner, for names.
    interner: &'a Interner,
    /// Resolved `limes` policies, to recognize deferred (generic) ones.
    tensor_edge_policies: &'a TensorEdgePolicyTable,
    /// The module's folded constants, by definition.
    const_values: &'a FxHashMap<DefId, i128>,
    /// Symbol and import resolution, for imported constant values.
    resolver: &'a Resolver,
    /// The current abstract range per binding, updated as the walk proceeds.
    ranges: FxHashMap<DefId, AbstractRange>,
    /// Kernel `size` parameter definitions keyed by symbol name, so shape axes
    /// compose with dominating `assert`/`require` bounds on that `size` param.
    size_params_by_name: FxHashMap<Symbol, DefId>,
    /// Launch-uniform scalar and `size` definitions usable in host pre-launch checks.
    launch_uniform_locals: FxHashSet<DefId>,
    /// True while scanning top-of-kernel statements prior to non-prelaunch effects.
    in_prelaunch_prefix: bool,
    /// The declared type of each kernel parameter: only these can be named
    /// by a launch-time condition.
    parameter_types: FxHashMap<DefId, TypeId>,
    /// `let` bindings whose initializer is a bare parameter: a derived value
    /// still names its parameter.
    parameter_aliases: FxHashMap<DefId, DefId>,
    /// Declared cell types of mutable integer locals. Reads may use the type
    /// range only while every observed store is proven or guarded.
    local_slot_types: FxHashMap<DefId, TypeId>,
    /// Whether every store seen for a mutable integer local is proven in its
    /// cell range or has an explicit trapping-store guard requirement.
    local_stores_bounded: FxHashMap<DefId, bool>,
    /// Bindings holding a launch extent or lane coordinate rather than a
    /// device value cell: recording their `int` source type would demand a
    /// 64-bit lane the value does not need.
    range_only_bindings: FxHashSet<DefId>,
    /// Per-axis coordinate ranges for lane binders and values derived from
    /// them, keyed by binding.
    coordinate_ranges: FxHashMap<DefId, Vec<AbstractRange>>,
    /// Per-axis ranges of array-literal expressions, keyed by `HirId`: a
    /// coordinate vector `t[[a, b]]` is generated address arithmetic.
    expression_vectors: FxHashMap<HirId, Vec<AbstractRange>>,
    /// Extents whose positivity follows from executing inside a nonempty
    /// tensor lane domain. These facts are scoped to that lane body's walk.
    lane_positive_extents: FxHashSet<IndexId>,
    /// Explicitly annotated scalar locals that can receive later path stores.
    annotated_local_slots: FxHashSet<DefId>,
    /// Set only around the root implicit conversion for an annotated local store.
    narrowing_guard_slot: Option<TypeId>,
    /// Set while analyzing a `limes` callback seeded with signed lane
    /// coordinates: intermediates are then checked against the signed 32-bit
    /// envelope instead of the portable 32-bit one.
    has_signed_coordinate_input: bool,
    /// Refusal reasons found so far. Target-independent: each target row adds
    /// its own width and recursion refusals on top.
    failures: Vec<KernelRequirementFailure>,
    /// Exact intermediates inside the 64-bit range but beyond the portable
    /// 32-bit envelope. They need a 64-bit lane. The flag is whether the
    /// expression's own type is that lane (an `i64` or `u64` result holding a
    /// value of its own range): such an intermediate is computed natively by
    /// a target that carries 64-bit integers. Any other (a narrower type, or a
    /// wrapping word observed beyond its carrier) needs a widening that no
    /// emitter performs yet, so each target row refuses it by name.
    wide_intermediates: Vec<(Span, KernelValueRange, bool)>,
    /// Launch-time extent conditions collected by the checks below.
    conditions: Vec<KernelExtentCondition>,
    /// Unproven trapping stores, one row each.
    trapping_stores: Vec<KernelTrappingStore>,
    /// Explicit narrowing guards owned by this body's walk only.
    narrowing_guards: Vec<KernelNarrowingGuard>,
    /// Every numeric carrier the body names, one row each.
    widths: Vec<KernelWidthRequirement>,
    /// The kernel's declared return type, so `redde` values are store-checked
    /// against it. `None` for regions, and temporarily inside a reduction
    /// term body whose `redde` returns the term, not the kernel result.
    return_type: Option<TypeId>,
}

impl BodyFacts<'_> {
    /// Walk statements in HIR order, then the optional tail. Return and
    /// break statements do not stop this structural scan, and the tail is
    /// evaluated without an implicit return-slot check at this level.
    fn visit_block_stateful(&mut self, block: &HirBlock) {
        for stmt in &block.statements {
            self.visit_statement_stateful(stmt);
        }
        if let Some(expr) = &block.expr {
            self.evaluate(expr);
        }
    }

    /// Walk one statement, keeping `ranges` flow-sensitive.
    fn visit_statement_stateful(&mut self, stmt: &HirStatement) {
        if self.in_prelaunch_prefix && self.try_handle_prelaunch_stmt(stmt) {
            return;
        }
        self.in_prelaunch_prefix = false;
        match &stmt.kind {
            HirStatementKind::Local(local) => self.visit_local_stateful(local),
            HirStatementKind::Expr(expr) => {
                self.evaluate(expr);
            }
            HirStatementKind::Redde(value) => {
                if let Some(value) = value {
                    let range = self.evaluate(value);
                    // A returned value is a store into the declared return
                    // type, so it obeys the same fit proof as any slot.
                    if let Some(return_type) = self.return_type {
                        self.check_store(stmt.span, return_type, range);
                    }
                }
            }
            HirStatementKind::ReddeFilum(value) => {
                if let Some(value) = value {
                    self.evaluate(value);
                }
            }
            HirStatementKind::ReduceNext(value) => {
                self.evaluate(value);
            }
            HirStatementKind::ReduceStop | HirStatementKind::Siste => {}
            HirStatementKind::IncDec(inc_dec) => {
                // `x ↑` / `x ↓` is `x ± 1`: the exact intermediate and the
                // store are both checked, and the binding keeps the stored
                // range.
                let target_range = self.evaluate(&inc_dec.target);
                let delta = match inc_dec.op {
                    HirIncDecOp::Inc => 1,
                    HirIncDecOp::Dec => -1,
                };
                let value = binary_range(
                    if delta > 0 {
                        HirBinOp::Add
                    } else {
                        HirBinOp::Sub
                    },
                    target_range,
                    AbstractRange::exact(1),
                );
                if let Some(ty) = inc_dec.target.ty {
                    self.check_value_intermediate(stmt.span, value.clone(), Some(ty));
                    let (stored, bounded) = self.check_store_status(stmt.span, ty, value);
                    if let HirExpressionKind::Path(def_id) = inc_dec.target.kind {
                        self.note_local_store(def_id, bounded);
                        self.ranges.insert(def_id, stored);
                    }
                }
            }
            HirStatementKind::Custodi(custodi) => {
                for clause in &custodi.clauses {
                    // Each clause may or may not run: walk it with its
                    // condition refined true, then join the result with the
                    // state before the guard.
                    let before = self.ranges.clone();
                    self.evaluate(&clause.cond);
                    self.ranges.clone_from(&before);
                    self.refine_condition(&clause.cond, true);
                    self.visit_block_stateful(&clause.body);
                    let entered = self.ranges.clone();
                    self.ranges = merge_ranges(&before, entered);
                }
            }
            HirStatementKind::Rumpe | HirStatementKind::Perge | HirStatementKind::Tacet => {}
        }
    }

    /// Walk one `let`/`fixum` binding: record the declared width (unless the
    /// initializer is a range-only value), evaluate the initializer, and
    /// store-check it into the declared slot.
    fn visit_local_stateful(&mut self, local: &HirLocal) {
        let declared = local
            .ty
            .or_else(|| local.init.as_ref().and_then(|init| init.ty));
        // A launch-extent-valued initializer into a slot wide enough to hold
        // any proven sub-range keeps its range fact without recording a
        // width: for this value the slot is not a device value cell.
        let range_only_init = local.init.as_ref().is_some_and(|init| {
            self.range_only_expression(init)
                && declared.is_some_and(|ty| is_range_narrowable_type(ty, self.types))
        });
        if range_only_init {
            self.range_only_bindings.insert(local.def_id);
        }
        if let Some(ty) = declared.filter(|_| !range_only_init) {
            self.record_type(ty, local.init.as_ref().map_or(Span::default(), |e| e.span));
        }
        if local.ty.is_some() {
            self.annotated_local_slots.insert(local.def_id);
        }
        let value = match &local.init {
            None => AbstractRange::unknown(),
            Some(init) => match local.ty {
                Some(slot) => self.evaluate_annotated_store(init, slot),
                None => self.evaluate(init),
            },
        };
        if let Some(init) = &local.init {
            let vector_ranges =
                self.expression_vectors
                    .get(&init.id)
                    .cloned()
                    .or_else(|| match init.kind {
                        HirExpressionKind::Path(def_id) => {
                            self.coordinate_ranges.get(&def_id).cloned()
                        }
                        _ => None,
                    });
            if let Some(vector_ranges) = vector_ranges {
                self.coordinate_ranges.insert(local.def_id, vector_ranges);
            }
        }
        // A local rebinding a bare parameter keeps the link, so a divisor
        // derived through it can still name the launch contract's parameter.
        if let Some(init) = &local.init
            && let HirExpressionKind::Path(source) = init.kind
            && let Some(parameter) = self.parameter_of(source)
        {
            self.parameter_aliases.insert(local.def_id, parameter);
        }
        let stored = if let Some(ty) = declared {
            let (stored, bounded) = self.check_store_status(
                local.init.as_ref().map_or(Span::default(), |e| e.span),
                ty,
                value,
            );
            if local.mutable && integer_slot(ty, self.types).is_some() {
                self.local_slot_types.insert(local.def_id, ty);
                self.local_stores_bounded
                    .insert(local.def_id, local.init.is_some() && bounded);
            }
            stored
        } else {
            value
        };
        self.ranges.insert(local.def_id, stored);
    }

    /// Evaluate an annotated local initializer or path assignment while
    /// marking only its root implicit conversion as a narrowing candidate.
    fn evaluate_annotated_store(&mut self, expr: &HirExpression, slot: TypeId) -> AbstractRange {
        let is_store_conversion = matches!(
            &expr.kind,
            HirExpressionKind::Conversio {
                target: radix_hir::HirConversioTarget::Type(target),
                implicit: Some(_),
                ..
            } if *target == slot
        );
        if !is_store_conversion {
            return self.evaluate(expr);
        }
        let previous = self.narrowing_guard_slot.replace(slot);
        let value = self.evaluate(expr);
        self.narrowing_guard_slot = previous;
        value
    }

    /// Record a warning candidate only when the root conversion really
    /// installed a trapping store and the value fits its own exact carrier.
    fn record_narrowing_guard(
        &mut self,
        span: Span,
        source_ty: Option<TypeId>,
        declared_ty: TypeId,
        value: &AbstractRange,
        trapping_before: usize,
    ) {
        let Some(source_ty) = source_ty else {
            return;
        };
        let Some((natural, source_range, source_wrapping, source_saturating)) =
            integer_slot(source_ty, self.types)
        else {
            return;
        };
        let Some((declared, _, declared_wrapping, declared_saturating)) =
            integer_slot(declared_ty, self.types)
        else {
            return;
        };
        if source_wrapping
            || source_saturating
            || declared_wrapping
            || declared_saturating
            || !integer_width_bits(natural)
                .zip(integer_width_bits(declared))
                .is_some_and(|(natural_bits, declared_bits)| natural_bits > declared_bits)
            || !self.trapping_stores[trapping_before..]
                .iter()
                .any(|store| store.span == span)
            || !value
                .0
                .as_ref()
                .is_some_and(|range| proven_fits(range, &source_range))
        {
            return;
        }
        self.narrowing_guards.push(KernelNarrowingGuard {
            span,
            declared,
            natural,
        });
    }

    /// Evaluate one expression: recurse over its operands, compute its
    /// abstract range, and record every requirement it creates — widths,
    /// intermediate checks, store checks, extent conditions, refusals.
    ///
    /// Families such as wrapping/saturating words reduce to their slot
    /// interval here without claiming anything about exact intermediate
    /// values. An observer triggers separate operand-tree checks before
    /// ordinary evaluation; that ordering prevents a store-range abstraction
    /// from hiding a wider intermediate used in a comparison or division.
    ///
    /// The returned range is the value as it exists *after* any store policy
    /// applied at this position (a checked narrowing returns the sub-range it
    /// keeps). The expression's own type becomes a width requirement unless
    /// an exemption holds: a range-only expression (a launch extent,
    /// coordinate, or range-proven reduction or scan), or an untyped float
    /// constant, which joins the width of the float it meets.
    fn evaluate(&mut self, expr: &HirExpression) -> AbstractRange {
        if let Some(ty) = expr.ty
            && !(self.range_only_expression(expr) && is_range_narrowable_type(ty, self.types))
            && !self.float_constant_only(expr, ty)
            && !self.range_proven_reduction(expr)
        {
            self.record_type(ty, expr.span);
        }
        match &expr.kind {
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => {
                let range = AbstractRange::exact(i128::from(*value));
                self.check_value_intermediate(expr.span, range.clone(), expr.ty);
                range
            }
            HirExpressionKind::Literal(radix_hir::HirLiteral::BigInt(_)) => {
                let range = crate::passes::const_int_value(expr)
                    .map_or_else(AbstractRange::unknown, AbstractRange::exact);
                self.check_value_intermediate(expr.span, range.clone(), expr.ty);
                range
            }
            HirExpressionKind::Path(def_id) => self.path_range(*def_id, expr.ty),
            HirExpressionKind::Index(base, index) => {
                let sliced = self.index_contains_slice_range(index);
                let index_range = self.evaluate_index_coordinates(index);
                if sliced {
                    // A range bracket is a compile-time slice alias, not a
                    // stored address: its endpoints and step are evaluated
                    // above, and the composed access carries the guard.
                } else {
                    let index_range = self
                        .linear_tensor_index_range(base, index)
                        .unwrap_or(index_range);
                    // Generated device address arithmetic is part of the kernel
                    // requirement even when the source never stores the lane id.
                    // In particular, an `apud` binder keeps its `int` source type
                    // but contributes a symbolic [0, E) requirement for the u32
                    // device index path.
                    self.check_intermediate(index.span, index_range);
                }
                if let HirExpressionKind::Path(def_id) = base.kind
                    && let Some(axes) = self.coordinate_ranges.get(&def_id)
                    && is_integer_value_type(expr.ty, self.types)
                {
                    if let Some(axis) = crate::passes::const_int_value(index)
                        .and_then(|axis| usize::try_from(axis).ok())
                    {
                        let range = axes
                            .get(axis)
                            .cloned()
                            .unwrap_or_else(AbstractRange::unknown);
                        self.check_intermediate(expr.span, range.clone());
                        return range;
                    }
                    let range = merge_abstract_ranges(axes);
                    self.check_intermediate(expr.span, range.clone());
                    return range;
                }
                self.evaluate(base);
                expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                    AbstractRange::from_type(ty, self.types)
                })
            }
            HirExpressionKind::Unary(op, operand) => {
                let input = self.evaluate(operand);
                // A wrapping word's unary op reduces at the word's own width,
                // so its result range is the word's range; the exact value
                // is checked only when an observer reads it.
                let modular_ty = expr
                    .ty
                    .filter(|ty| is_modular_unary(Some(*ty), *op, self.types));
                let output = if let Some(ty) = modular_ty {
                    AbstractRange::from_type(ty, self.types)
                } else {
                    unary_range(*op, input)
                };
                if is_integer_value_type(expr.ty, self.types) && modular_ty.is_none() {
                    self.check_value_intermediate(expr.span, output.clone(), expr.ty);
                }
                if *op == HirUnOp::Neg && is_d64_type(expr.ty, self.types) {
                    self.check_d64_intermediate(expr);
                }
                output
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                if is_non_homomorphic_observer(*op) {
                    self.check_observed_modular_intermediates(lhs);
                    self.check_observed_modular_intermediates(rhs);
                    if *op == HirBinOp::Div
                        && let Some(carrier) = modular_carrier_bounds(expr.ty, self.types)
                    {
                        let exact = binary_range(*op, self.peek_range(lhs), self.peek_range(rhs));
                        self.check_value_intermediate_in(expr.span, exact, carrier, None);
                    }
                }
                let left = self.evaluate(lhs);
                let right = self.evaluate(rhs);
                let mut assumed_divisor_max = None;
                let mut lane_extent_divisor = None;
                if is_integer_value_type(expr.ty, self.types) {
                    match op {
                        HirBinOp::Div | HirBinOp::Mod if !excludes_zero(&right) => {
                            if let Some(extent) = self.positive_lane_extent(&right) {
                                lane_extent_divisor = Some(extent);
                            } else if let Some((parameter, divisor_max)) =
                                self.positive_parameter_divisor(rhs)
                            {
                                // The launch contract binds a positive size-class
                                // parameter to [1, DEVICE_INTEGER_MAX], so neither the
                                // quotient site nor the remainder site needs a zero
                                // proof of its own.
                                self.conditions.push(KernelExtentCondition {
                                    span: expr.span,
                                    range: KernelValueRange {
                                        minimum: KernelRangeExpr::Parameter(parameter),
                                        maximum: KernelRangeExpr::Parameter(parameter),
                                    },
                                    minimum: 1,
                                    maximum: DEVICE_INTEGER_MAX,
                                });
                                assumed_divisor_max = Some(divisor_max);
                            } else {
                                self.failures.push(
                                    KernelRequirementFailure::DivideByZeroPossible {
                                        span: expr.span,
                                    },
                                );
                            }
                        }
                        HirBinOp::Shl | HirBinOp::Shr if !proves_nonnegative(&right) => {
                            self.failures.push(
                                KernelRequirementFailure::NegativeShiftCountPossible {
                                    span: expr.span,
                                },
                            );
                        }
                        _ => {}
                    }
                }
                let modular_ty = expr
                    .ty
                    .filter(|ty| is_modular_binary(Some(*ty), *op, self.types));
                let output = if *op == HirBinOp::Coalesce {
                    // The payload of the left side, or the right side.
                    merge_abstract_ranges(&[left, right])
                } else if let Some(ty) = modular_ty {
                    AbstractRange::from_type(ty, self.types)
                } else if let Some(divisor_max) = assumed_divisor_max {
                    // The divisor is assumed to lie in [1, divisor_max]. Floor
                    // division by a positive divisor is monotone in both
                    // arguments, so the endpointwise fold over those divisor
                    // candidates is exact for the quotient; a floored remainder
                    // lies in [0, divisor_max - 1] for either numerator sign.
                    match (*op, left.0) {
                        (HirBinOp::Div, Some(lhs)) => {
                            let divisors = [
                                KernelRangeExpr::Constant(1),
                                KernelRangeExpr::Constant(divisor_max),
                            ];
                            let candidates = [
                                floor_divide(lhs.minimum.clone(), divisors[0].clone()),
                                floor_divide(lhs.minimum.clone(), divisors[1].clone()),
                                floor_divide(lhs.maximum.clone(), divisors[0].clone()),
                                floor_divide(lhs.maximum.clone(), divisors[1].clone()),
                            ];
                            candidates
                                .into_iter()
                                .collect::<Option<Vec<_>>>()
                                .and_then(|values| {
                                    let mut values = values.into_iter();
                                    let first = values.next()?;
                                    let (minimum_value, maximum_value) =
                                        values.fold((first.clone(), first), |(lo, hi), value| {
                                            (minimum(lo, value.clone()), maximum(hi, value))
                                        });
                                    Some(AbstractRange(Some(KernelValueRange {
                                        minimum: minimum_value,
                                        maximum: maximum_value,
                                    })))
                                })
                                .unwrap_or_else(AbstractRange::unknown)
                        }
                        (HirBinOp::Div, None) => AbstractRange::unknown(),
                        _ => AbstractRange(Some(KernelValueRange {
                            minimum: KernelRangeExpr::Constant(0),
                            maximum: KernelRangeExpr::Constant(divisor_max.saturating_sub(1)),
                        })),
                    }
                } else if let Some(extent) = lane_extent_divisor {
                    match (*op, left.0.clone()) {
                        (HirBinOp::Mod, _) => AbstractRange(Some(KernelValueRange {
                            minimum: KernelRangeExpr::Constant(0),
                            maximum: subtract(
                                KernelRangeExpr::Shape(extent),
                                KernelRangeExpr::Constant(1),
                            ),
                        })),
                        (HirBinOp::Div, Some(lhs)) => AbstractRange(Some(KernelValueRange {
                            minimum: minimum(lhs.minimum, KernelRangeExpr::Constant(0)),
                            maximum: maximum(lhs.maximum, KernelRangeExpr::Constant(0)),
                        })),
                        (HirBinOp::Div, None) => AbstractRange::unknown(),
                        _ => binary_range(*op, left, right),
                    }
                } else {
                    binary_range(*op, left, right)
                };
                if is_integer_value_operator(*op)
                    && is_integer_value_type(expr.ty, self.types)
                    && modular_ty.is_none()
                {
                    self.check_value_intermediate(expr.span, output.clone(), expr.ty);
                }
                if matches!(
                    op,
                    HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod
                ) && is_d64_type(expr.ty, self.types)
                {
                    self.check_d64_intermediate(expr);
                }
                output
            }
            HirExpressionKind::Assign(lhs, rhs) => {
                let annotated_slot = match lhs.kind {
                    HirExpressionKind::Path(def_id)
                        if self.annotated_local_slots.contains(&def_id) =>
                    {
                        lhs.ty
                    }
                    _ => None,
                };
                let value = match annotated_slot {
                    Some(slot) => self.evaluate_annotated_store(rhs, slot),
                    None => self.evaluate(rhs),
                };
                // The store address of a bounded N-D tensor place is device
                // address arithmetic too (a lane-loop write `dst[[i, j]]`).
                if let HirExpressionKind::Index(base, index) = &lhs.kind
                    && matches!(index.kind, HirExpressionKind::Array(_))
                {
                    self.evaluate(index);
                    if !self.index_contains_slice_range(index)
                        && let Some(address) = self.linear_tensor_index_range(base, index)
                    {
                        self.check_intermediate(index.span, address);
                    }
                }
                let Some(slot) = lhs.ty else {
                    return value;
                };
                let (stored, bounded) = self.check_store_status(expr.span, slot, value);
                if let HirExpressionKind::Path(def_id) = lhs.kind {
                    self.note_local_store(def_id, bounded);
                    self.ranges.insert(def_id, stored.clone());
                    if self.range_only_expression(rhs) && is_range_narrowable_type(slot, self.types)
                    {
                        self.range_only_bindings.insert(def_id);
                    } else {
                        self.range_only_bindings.remove(&def_id);
                    }
                    if let Some(vector_ranges) = self
                        .expression_vectors
                        .get(&rhs.id)
                        .cloned()
                        .or_else(|| match rhs.kind {
                            HirExpressionKind::Path(source) => {
                                self.coordinate_ranges.get(&source).cloned()
                            }
                            _ => None,
                        })
                    {
                        self.coordinate_ranges.insert(def_id, vector_ranges);
                    } else {
                        self.coordinate_ranges.remove(&def_id);
                    }
                }
                stored
            }
            HirExpressionKind::Conversio {
                source,
                target,
                implicit,
                ..
            } => {
                let guard_slot = self.narrowing_guard_slot.take();
                let value = self.evaluate(source);
                // An implicit conversion is a store into the target slot: it
                // applies the slot's policy and keeps the proven sub-range.
                if implicit.is_some() {
                    let radix_hir::HirConversioTarget::Type(slot) = target;
                    let trapping_before = self.trapping_stores.len();
                    let stored = self.check_store(expr.span, *slot, value.clone());
                    if guard_slot == Some(*slot) {
                        self.record_narrowing_guard(
                            expr.span,
                            source.ty,
                            *slot,
                            &value,
                            trapping_before,
                        );
                    }
                    return stored;
                }
                expr.ty
                    .map_or(value, |ty| AbstractRange::from_type(ty, self.types))
            }
            HirExpressionKind::Widen { operand, .. } => self.evaluate(operand),
            HirExpressionKind::Verte { source, target, .. } => {
                let value = self.evaluate(source);
                self.check_store(expr.span, *target, value)
            }
            HirExpressionKind::ConversioAssign { target, source, .. } => {
                let value = self.evaluate(source);
                let Some(slot) = target.ty else {
                    return value;
                };
                let (stored, bounded) = self.check_store_status(expr.span, slot, value);
                if let HirExpressionKind::Path(def_id) = target.kind {
                    self.note_local_store(def_id, bounded);
                    self.ranges.insert(def_id, stored.clone());
                    if self.range_only_expression(source)
                        && is_range_narrowable_type(slot, self.types)
                    {
                        self.range_only_bindings.insert(def_id);
                    } else {
                        self.range_only_bindings.remove(&def_id);
                    }
                    if let Some(vector_ranges) = self
                        .expression_vectors
                        .get(&source.id)
                        .cloned()
                        .or_else(|| match source.kind {
                            HirExpressionKind::Path(source_def) => {
                                self.coordinate_ranges.get(&source_def).cloned()
                            }
                            _ => None,
                        })
                    {
                        self.coordinate_ranges.insert(def_id, vector_ranges);
                    } else {
                        self.coordinate_ranges.remove(&def_id);
                    }
                }
                stored
            }
            HirExpressionKind::Reduction {
                op,
                source,
                lockstep,
                coordinates,
                walk_coordinates,
                group,
                binding,
                body,
                identity,
                ..
            } => self.evaluate_reduction(
                expr,
                *op,
                source,
                lockstep,
                coordinates,
                walk_coordinates,
                group.as_deref(),
                binding.as_ref(),
                body.as_ref(),
                identity.as_deref(),
            ),
            HirExpressionKind::Scan {
                op,
                source,
                coordinates,
                group,
                binding,
                body,
                ..
            } => self.evaluate_scan(
                expr,
                *op,
                source,
                coordinates,
                group.as_deref(),
                *binding,
                body,
            ),
            HirExpressionKind::Array(elements) => self.evaluate_array_elements(expr.id, elements),
            HirExpressionKind::Si {
                cond,
                then_block,
                then_catch: _,
                else_block,
            } => {
                // Each branch is walked with the condition refined to its own
                // truth value; diverging arms drop out of the continuation join.
                self.evaluate(cond);
                let before = self.ranges.clone();
                self.ranges.clone_from(&before);
                self.refine_condition(cond, true);
                self.visit_block_stateful(then_block);
                let then_ranges = self.ranges.clone();
                let then_diverges = block_always_diverges(then_block);
                self.ranges.clone_from(&before);
                self.refine_condition(cond, false);
                if let Some(else_block) = else_block {
                    self.visit_block_stateful(else_block);
                }
                let else_ranges = self.ranges.clone();
                let else_diverges = else_block.as_ref().is_some_and(block_always_diverges);
                self.ranges = match (then_diverges, else_diverges) {
                    (true, false) => else_ranges,
                    (false, true) => then_ranges,
                    _ => merge_ranges(&then_ranges, else_ranges),
                };
                expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                    AbstractRange::from_type(ty, self.types)
                })
            }
            HirExpressionKind::Adfirma(cond, message) => {
                self.evaluate(cond);
                if let Some(message) = message {
                    self.evaluate(message);
                }
                self.refine_condition(cond, true);
                expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                    AbstractRange::from_type(ty, self.types)
                })
            }
            HirExpressionKind::Dum(cond, body) => {
                // Only locals mutated by the loop condition or body can change
                // across iterations; loop-invariant bindings keep their
                // incoming range facts through and after the loop.
                let mutated = mutated_bindings_in_loop(Some(cond), body);
                let before = self.ranges.clone();
                self.widen_mutated_loop_ranges(&mutated);
                self.evaluate(cond);
                self.refine_condition(cond, true);
                self.visit_block_stateful(body);
                let after = self.ranges.clone();
                self.ranges = merge_loop_ranges(before, &after, &mutated);
                expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                    AbstractRange::from_type(ty, self.types)
                })
            }
            HirExpressionKind::Loop(body) => {
                let mutated = mutated_bindings_in_loop(None, body);
                let before = self.ranges.clone();
                self.widen_mutated_loop_ranges(&mutated);
                self.visit_block_stateful(body);
                let after = self.ranges.clone();
                self.ranges = merge_loop_ranges(before, &after, &mutated);
                expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                    AbstractRange::from_type(ty, self.types)
                })
            }
            HirExpressionKind::Itera {
                iter,
                coordinates,
                binding,
                filum,
                body,
                ..
            } => {
                self.evaluate(iter);
                self.visit_tensor_loop(iter, coordinates, *binding, body, None, filum.is_some());
                expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                    AbstractRange::from_type(ty, self.types)
                })
            }
            HirExpressionKind::IteraLockstep {
                sources,
                coordinates,
                bindings,
                body,
                ..
            } => {
                for source in sources {
                    self.evaluate(source);
                }
                let Some(first) = sources.first() else {
                    return AbstractRange::unknown();
                };
                self.visit_tensor_loop_many(first, coordinates, bindings, body);
                expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                    AbstractRange::from_type(ty, self.types)
                })
            }
            HirExpressionKind::IteraRange {
                ranges,
                bindings,
                body,
                ..
            } => {
                for range in ranges {
                    self.evaluate(range);
                }
                let mutated = mutated_bindings_in_loop(None, body);
                let before = self.ranges.clone();
                self.widen_mutated_loop_ranges(&mutated);
                for (index, (def_id, _)) in bindings.iter().enumerate() {
                    let range = ranges
                        .get(index)
                        .map_or_else(AbstractRange::unknown, |range| self.range_binding(range));
                    self.check_value_intermediate(body.span, range.clone(), None);
                    self.ranges.insert(*def_id, range);
                    self.range_only_bindings.insert(*def_id);
                }
                self.visit_block_stateful(body);
                let after = self.ranges.clone();
                self.ranges = merge_loop_ranges(before, &after, &mutated);
                expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                    AbstractRange::from_type(ty, self.types)
                })
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                let receiver_range = self.evaluate(receiver);
                let argument_ranges: Vec<_> = args
                    .iter()
                    .map(|argument| self.evaluate(&argument.expr))
                    .collect();
                let method_name = self.interner.resolve(*method);
                // `minimus` / `maximus` are monotone in both operands, so
                // their endpoints join directly; other methods fall through
                // to their declared result type.
                if is_integer_value_type(receiver.ty, self.types)
                    && let Some(AbstractRange(Some(right))) = argument_ranges.first()
                    && let AbstractRange(Some(left)) = &receiver_range
                {
                    let range = match method_name {
                        "minimus" => Some(KernelValueRange {
                            minimum: minimum(left.minimum.clone(), right.minimum.clone()),
                            maximum: minimum(left.maximum.clone(), right.maximum.clone()),
                        }),
                        "maximus" => Some(KernelValueRange {
                            minimum: maximum(left.minimum.clone(), right.minimum.clone()),
                            maximum: maximum(left.maximum.clone(), right.maximum.clone()),
                        }),
                        _ => None,
                    };
                    if let Some(range) = range {
                        return AbstractRange(Some(range));
                    }
                }
                if matches!(
                    self.tensor_edge_policies.calls.get(&expr.id),
                    Some(ResolvedTensorEdgePolicy::Deferred { .. })
                ) {
                    self.failures
                        .push(KernelRequirementFailure::TensorEdgePolicyDeferred {
                            span: expr.span,
                        });
                }
                let tensor_element = receiver.ty.and_then(|ty| tensor_element(ty, self.types));
                // The elementwise tensor arithmetic methods run lane-wise:
                // the lane's range follows the matching scalar operator, and
                // the tensor's own type places no separate width here.
                if receiver.ty.is_some_and(|ty| is_tensor_type(ty, self.types))
                    && tensor_element
                        .is_some_and(|element| integer_slot(element, self.types).is_some())
                {
                    match method_name {
                        "divisa" => {
                            if !argument_ranges.first().is_some_and(excludes_zero) {
                                self.failures.push(
                                    KernelRequirementFailure::DivideByZeroPossible {
                                        span: expr.span,
                                    },
                                );
                            }
                        }
                        "addita" | "subtracta" | "multiplicata" | "nega" => {}
                        _ => {
                            return expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                                AbstractRange::from_type(ty, self.types)
                            });
                        }
                    }
                    let result = match method_name {
                        "addita" => argument_ranges
                            .first()
                            .cloned()
                            .map(|right| binary_range(HirBinOp::Add, receiver_range, right)),
                        "subtracta" => argument_ranges
                            .first()
                            .cloned()
                            .map(|right| binary_range(HirBinOp::Sub, receiver_range, right)),
                        "multiplicata" => argument_ranges
                            .first()
                            .cloned()
                            .map(|right| binary_range(HirBinOp::Mul, receiver_range, right)),
                        "divisa" => argument_ranges
                            .first()
                            .cloned()
                            .map(|right| binary_range(HirBinOp::Div, receiver_range, right)),
                        "nega" => Some(unary_range(HirUnOp::Neg, receiver_range)),
                        _ => None,
                    }
                    .unwrap_or_else(AbstractRange::unknown);
                    let modular_ty = expr.ty.filter(|ty| is_modular_type(Some(*ty), self.types));
                    if modular_ty.is_none() || method_name == "divisa" {
                        self.check_value_intermediate(expr.span, result.clone(), expr.ty);
                    }
                    return if let Some(ty) = modular_ty {
                        AbstractRange::from_type(ty, self.types)
                    } else {
                        result
                    };
                }
                expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                    AbstractRange::from_type(ty, self.types)
                })
            }
            HirExpressionKind::Field(object, member) => {
                let resolver = self.resolver;
                let imported = match &object.kind {
                    HirExpressionKind::Path(module) => resolver
                        .get_symbol(*module)
                        .filter(|namespace| namespace.kind == SymbolKind::Module)
                        .and_then(|namespace| {
                            resolver.namespace_file_const_value_canonical(namespace.name, *member)
                        })
                        .and_then(|value| match value {
                            crate::file_interface::InterfaceConstValue::Int(value) => Some(*value),
                            _ => None,
                        }),
                    _ => None,
                };
                if let Some(value) = imported {
                    self.evaluate(object);
                    return AbstractRange::exact(value);
                }
                walk_expr(self, expr);
                expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                    AbstractRange::from_type(ty, self.types)
                })
            }
            _ => {
                walk_expr(self, expr);
                expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                    AbstractRange::from_type(ty, self.types)
                })
            }
        }
    }

    /// A reduction. The term body runs with the coordinate binders in
    /// `[0, E)` exactly as a tensor loop does; the result range follows the
    /// operation, so a narrowing store of an index or a count is proven (the
    /// store's own narrowing is the proof) instead of read as a full 64-bit
    /// integer:
    ///
    /// - rank-1 `argmax` / `argmin`: `[0, E0 - 1]` (a symbolic `E0` becomes an
    ///   extent condition at the store, like a lane binder bound);
    /// - `count`: `[0, E0 * ... * Ek]`;
    /// - `all` / `any`: no integer interval, because the result is boolean;
    /// - every other operation (including higher-rank arg-extrema, tuples,
    ///   and grouped results): the declared type's range. A grouped `count`
    ///   also checks its result element stores against the source's total
    ///   extent, without changing that declared result range.
    // WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_reduction(
        &mut self,
        expr: &HirExpression,
        op: radix_hir::HirReductionOp,
        source: &HirExpression,
        lockstep: &[HirReductionLockstep],
        coordinates: &[(DefId, Symbol)],
        walk_coordinates: &[(DefId, Symbol)],
        group: Option<&HirExpression>,
        binding: Option<&(DefId, Symbol)>,
        body: Option<&HirBlock>,
        identity: Option<&HirExpression>,
    ) -> AbstractRange {
        use radix_hir::HirReductionOp as Op;
        // Authored `apud` axes and typecheck's synthetic walk axes bind alike; the
        // canonical HIR walk chains them, so every coordinate use below sees both.
        let coordinates: Vec<(DefId, Symbol)> = coordinates
            .iter()
            .chain(walk_coordinates)
            .copied()
            .collect();
        if let Some(identity) = identity {
            self.evaluate(identity);
        }
        for extra in lockstep {
            self.evaluate(&extra.source);
        }
        if let (Some(binding), Some(body)) = (binding, body) {
            // The term's `redde` returns the term, not the kernel result.
            let return_type = self.return_type.take();
            if lockstep.is_empty() {
                self.visit_tensor_loop(source, &coordinates, binding.0, body, group, false);
            } else {
                // `group` is intentionally not evaluated: typecheck refuses
                // lockstep with grouping (`reducta_lockstep_unsupported`), so a
                // lockstep reduction can never carry one.
                let mut bindings = vec![*binding];
                bindings.extend(lockstep.iter().map(|extra| extra.binding));
                self.visit_tensor_loop_many(source, &coordinates, &bindings, body);
            }
            self.return_type = return_type;
        } else {
            self.evaluate(source);
            if let Some(group) = group {
                let before = self.ranges.clone();
                self.bind_tensor_coordinates(source, &coordinates, expr.span);
                self.evaluate(group);
                self.ranges = before;
            }
        }
        let declared = expr.ty.map_or_else(AbstractRange::unknown, |ty| {
            AbstractRange::from_type(ty, self.types)
        });
        if group.is_some() {
            if op == Op::Count {
                let dims = source
                    .ty
                    .map_or_else(Vec::new, |ty| shape_dimensions(ty, self.types));
                let total =
                    dims.into_iter()
                        .try_fold(KernelRangeExpr::Constant(1), |total, dim| {
                            let extent = match evaluate_index_dimension(dim, self.types) {
                                Ok(Some(extent)) => KernelRangeExpr::Constant(i128::from(extent)),
                                Ok(None) => KernelRangeExpr::Shape(dim),
                                Err(_) => return None,
                            };
                            Some(multiply(total, extent))
                        });
                if let Some(element) = expr.ty.and_then(|ty| tensor_element(ty, self.types)) {
                    self.check_store(
                        expr.span,
                        element,
                        AbstractRange(total.map(|total| KernelValueRange {
                            minimum: KernelRangeExpr::Constant(0),
                            maximum: total,
                        })),
                    );
                }
            }
            return declared;
        }
        let dims = source
            .ty
            .map_or_else(Vec::new, |ty| shape_dimensions(ty, self.types));
        match op {
            Op::ArgMax | Op::ArgMin if dims.len() == 1 => coordinate_range(dims[0], self.types),
            Op::Count if !dims.is_empty() => {
                let mut total = KernelRangeExpr::Constant(1);
                for dim in dims {
                    let extent = match evaluate_index_dimension(dim, self.types) {
                        Ok(Some(extent)) => KernelRangeExpr::Constant(i128::from(extent)),
                        Ok(None) => KernelRangeExpr::Shape(dim),
                        Err(_) => return declared.clone(),
                    };
                    total = multiply(total, extent);
                }
                AbstractRange(Some(KernelValueRange {
                    minimum: KernelRangeExpr::Constant(0),
                    maximum: total,
                }))
            }
            _ => declared.clone(),
        }
    }

    /// A scan: the term body walks as a tensor loop (its binder is an element
    /// of the scanned source), and a `count` scan's stored tally is bounded
    /// by the source extent exactly as the matching reduction's is. Every
    /// other scan keeps its declared result range.
    // WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_scan(
        &mut self,
        expr: &HirExpression,
        op: radix_hir::HirReductionOp,
        source: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        group: Option<&HirExpression>,
        binding: (DefId, Symbol),
        body: &HirBlock,
    ) -> AbstractRange {
        self.visit_tensor_loop(source, coordinates, binding.0, body, group, false);
        let declared = expr.ty.map_or_else(AbstractRange::unknown, |ty| {
            AbstractRange::from_type(ty, self.types)
        });
        if op == radix_hir::HirReductionOp::Count {
            let dims = source
                .ty
                .map_or_else(Vec::new, |ty| shape_dimensions(ty, self.types));
            let total = dims
                .into_iter()
                .try_fold(KernelRangeExpr::Constant(1), |total, dim| {
                    let extent = match evaluate_index_dimension(dim, self.types) {
                        Ok(Some(extent)) => KernelRangeExpr::Constant(i128::from(extent)),
                        Ok(None) => KernelRangeExpr::Shape(dim),
                        Err(_) => return None,
                    };
                    Some(multiply(total, extent))
                });
            if let Some(element) = expr.ty.and_then(|ty| tensor_element(ty, self.types)) {
                self.check_store(
                    expr.span,
                    element,
                    AbstractRange(total.map(|total| KernelValueRange {
                        minimum: KernelRangeExpr::Constant(0),
                        maximum: total,
                    })),
                );
            }
        }
        declared
    }

    /// Evaluate an array literal's elements and record their per-axis ranges.
    /// Spreads are visited but prevent vector recording; inference elements
    /// also make the vector unrepresentable. The scalar result is always
    /// unknown, including for an empty or fully representable vector.
    fn evaluate_array_elements(
        &mut self,
        id: HirId,
        elements: &[HirArrayElement],
    ) -> AbstractRange {
        let mut axes = Vec::with_capacity(elements.len());
        let mut representable = true;
        for element in elements {
            match element {
                HirArrayElement::Expr(value) => axes.push(self.evaluate(value)),
                HirArrayElement::Spread(value) => {
                    self.evaluate(value);
                    representable = false;
                }
                HirArrayElement::Infer(_) => {
                    axes.push(AbstractRange::unknown());
                    representable = false;
                }
            }
        }
        if representable {
            self.expression_vectors.insert(id, axes);
        }
        AbstractRange::unknown()
    }

    /// Evaluate a tensor index. A coordinate vector (`t[[a, b, …]]`) is
    /// generated address arithmetic, not a stored kernel value, so its own
    /// element type places no value-width requirement on the kernel; the
    /// per-axis coordinates are still evaluated. The caller checks the
    /// generated address range against its carrier; that representation check
    /// is distinct from a runtime guard against out-of-bounds tensor access.
    fn evaluate_index_coordinates(&mut self, index: &HirExpression) -> AbstractRange {
        match &index.kind {
            HirExpressionKind::Array(elements) => self.evaluate_array_elements(index.id, elements),
            _ => self.evaluate(index),
        }
    }

    /// Whether a bracket index contains a range slot or is itself a range.
    fn index_contains_slice_range(&self, index: &HirExpression) -> bool {
        match &index.kind {
            HirExpressionKind::Intervallum { .. } => true,
            HirExpressionKind::Array(elements) => elements.iter().any(|element| {
                matches!(
                    element,
                    HirArrayElement::Expr(expr)
                        if matches!(expr.kind, HirExpressionKind::Intervallum { ..})
                )
            }),
            _ => false,
        }
    }

    /// Bound the exact row-major address arithmetic before its runtime guard.
    /// Signed coordinates may fault at runtime, but both ends of their linear
    /// address range must still fit the portable representation envelope.
    fn linear_tensor_index_range(
        &self,
        base: &HirExpression,
        index: &HirExpression,
    ) -> Option<AbstractRange> {
        if !matches!(index.kind, HirExpressionKind::Array(_)) {
            return None;
        }
        let axes = self.expression_vectors.get(&index.id)?;
        let mut base_ty = base.ty?;
        while let Type::Ref(_, target) = self.types.get(base_ty) {
            base_ty = *target;
        }
        let dims = shape_dimensions(base_ty, self.types);
        if axes.is_empty()
            || axes.len() != dims.len()
            || dims.iter().any(|dim| {
                matches!(
                    self.types.get_index(*dim),
                    IndexExpr::Unspecified | IndexExpr::Infer(_)
                )
            })
        {
            return None;
        }
        let mut minimum_index = KernelRangeExpr::Constant(0);
        let mut maximum_index = KernelRangeExpr::Constant(0);
        for (axis, range) in axes.iter().enumerate() {
            let range = range.0.as_ref()?;
            // A full unsigned scalar is not a signed device coordinate.
            // Keep its admission closed unless a binder/guard narrows it.
            if constant(&range.maximum).is_some_and(|maximum| maximum > i128::from(i32::MAX))
                || constant(&range.minimum).is_some_and(|minimum| minimum < i128::from(i32::MIN))
            {
                return None;
            }
            let stride = dims[axis + 1..]
                .iter()
                .fold(KernelRangeExpr::Constant(1), |acc, dim| {
                    let extent = match evaluate_index_dimension(*dim, self.types) {
                        Ok(Some(extent)) => KernelRangeExpr::Constant(i128::from(extent)),
                        _ => KernelRangeExpr::Shape(*dim),
                    };
                    multiply(acc, extent)
                });
            minimum_index = add(
                minimum_index,
                multiply(range.minimum.clone(), stride.clone()),
            );
            maximum_index = add(maximum_index, multiply(range.maximum.clone(), stride));
        }
        Some(AbstractRange(Some(KernelValueRange {
            minimum: minimum_index,
            maximum: maximum_index,
        })))
    }

    /// Bind loop coordinates to `[0, extent - 1]` per axis, symbolic where
    /// the extent is symbolic, and mark them range-only. The checked interval
    /// extends through `extent`, not just the largest coordinate, so the loop
    /// bound itself must also fit the signed 32-bit carrier.
    fn bind_tensor_coordinates(
        &mut self,
        iter: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        span: Span,
    ) {
        let dims = iter
            .ty
            .map_or_else(Vec::new, |ty| shape_dimensions(ty, self.types));
        for (axis, (def_id, _)) in coordinates.iter().enumerate() {
            let range = dims
                .get(axis)
                .copied()
                .map_or_else(AbstractRange::unknown, |dim| self.coordinate_range_for(dim));
            if let Some(extent) = &range.0 {
                self.check_intermediate_with_bounds(
                    span,
                    AbstractRange(Some(KernelValueRange {
                        minimum: extent.minimum.clone(),
                        maximum: add(extent.maximum.clone(), KernelRangeExpr::Constant(1)),
                    })),
                    i128::from(i32::MIN),
                    i128::from(i32::MAX),
                );
            }
            self.ranges.insert(*def_id, range);
            self.range_only_bindings.insert(*def_id);
        }
    }

    /// Walk one tensor loop: bind the coordinates from the source's shape,
    /// type the element binding from the source's element type, then walk the
    /// body with loop-merge semantics.
    fn visit_tensor_loop(
        &mut self,
        iter: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        body: &HirBlock,
        group: Option<&HirExpression>,
        lane_domain: bool,
    ) {
        let mutated = mutated_bindings_in_loop(None, body);
        let before = self.ranges.clone();
        self.widen_mutated_loop_ranges(&mutated);
        // A single counted range lowers as Itera, not IteraRange. Its
        // binder has the interval's bounds, not a tensor element's range.
        if matches!(iter.kind, HirExpressionKind::Intervallum { .. }) {
            let range = self.range_binding(iter);
            self.check_value_intermediate(iter.span, range.clone(), None);
            self.ranges.insert(binding, range);
            self.range_only_bindings.insert(binding);
            self.visit_block_stateful(body);
            let after = self.ranges.clone();
            self.ranges = merge_loop_ranges(before, &after, &mutated);
            return;
        }
        self.bind_tensor_coordinates(iter, coordinates, body.span);
        if let Some(group) = group {
            self.evaluate(group);
        }
        if let Some(element) = iter.ty.and_then(|ty| tensor_element(ty, self.types)) {
            self.record_type(element, body.span);
            self.ranges
                .insert(binding, AbstractRange::from_type(element, self.types));
        } else {
            self.ranges.insert(binding, AbstractRange::unknown());
        }
        let previous_positive_extents = self.lane_positive_extents.clone();
        if lane_domain {
            self.lane_positive_extents.extend(
                iter.ty
                    .map_or_else(Vec::new, |ty| shape_dimensions(ty, self.types)),
            );
        }
        self.visit_block_stateful(body);
        self.lane_positive_extents = previous_positive_extents;
        let after = self.ranges.clone();
        self.ranges = merge_loop_ranges(before, &after, &mutated);
    }

    /// Lockstep loop over several sources: coordinates come from the first
    /// source's shape, and each element binding is unknown, because the
    /// sources may disagree.
    fn visit_tensor_loop_many(
        &mut self,
        first: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
    ) {
        let mutated = mutated_bindings_in_loop(None, body);
        let before = self.ranges.clone();
        self.widen_mutated_loop_ranges(&mutated);
        let dims = first
            .ty
            .map_or_else(Vec::new, |ty| shape_dimensions(ty, self.types));
        for (axis, (def_id, _)) in coordinates.iter().enumerate() {
            let range = dims
                .get(axis)
                .copied()
                .map_or_else(AbstractRange::unknown, |dim| self.coordinate_range_for(dim));
            if let Some(extent) = &range.0 {
                self.check_intermediate_with_bounds(
                    body.span,
                    AbstractRange(Some(KernelValueRange {
                        minimum: extent.minimum.clone(),
                        maximum: add(extent.maximum.clone(), KernelRangeExpr::Constant(1)),
                    })),
                    i128::from(i32::MIN),
                    i128::from(i32::MAX),
                );
            }
            self.ranges.insert(*def_id, range);
            self.range_only_bindings.insert(*def_id);
        }
        for (def_id, _) in bindings {
            self.ranges.insert(*def_id, AbstractRange::unknown());
        }
        self.visit_block_stateful(body);
        let after = self.ranges.clone();
        self.ranges = merge_loop_ranges(before, &after, &mutated);
    }

    /// Refine conjunctions known true, disjunctions known false, and negated
    /// conditions, then ordering comparisons and in-range membership against
    /// bounded intervals. Other truth/operator combinations leave the state
    /// unchanged; this does not model short-circuit evaluation or prove reachability.
    fn refine_condition(&mut self, cond: &HirExpression, truth: bool) {
        match &cond.kind {
            HirExpressionKind::Binary(HirBinOp::And, lhs, rhs) if truth => {
                self.refine_condition(lhs, true);
                self.refine_condition(rhs, true);
            }
            HirExpressionKind::Binary(HirBinOp::Or, lhs, rhs) if !truth => {
                self.refine_condition(lhs, false);
                self.refine_condition(rhs, false);
            }
            HirExpressionKind::Unary(HirUnOp::Not, inner) => self.refine_condition(inner, !truth),
            HirExpressionKind::Binary(
                op @ (HirBinOp::InRange | HirBinOp::NotInRange),
                lhs,
                rhs,
            ) => {
                self.refine_range_membership(*op, lhs, rhs, truth);
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                self.refine_comparison(*op, lhs, rhs, truth);
            }
            _ => {}
        }
    }

    /// Homomorphic modular chains may flow to a wrapping store. A comparison,
    /// division, remainder, or right shift observes an exact value instead, so
    /// every modular arithmetic node in its operand tree must fit its carrier.
    fn check_observed_modular_intermediates(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Unary(op, operand) => {
                self.check_observed_modular_intermediates(operand);
                if matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
                    && let Some(carrier) = modular_carrier_bounds(expr.ty, self.types)
                {
                    let exact = unary_range(*op, self.peek_range(operand));
                    self.check_value_intermediate_in(expr.span, exact, carrier, None);
                }
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                self.check_observed_modular_intermediates(lhs);
                self.check_observed_modular_intermediates(rhs);
                if matches!(
                    *op,
                    HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Shl | HirBinOp::Div
                ) && let Some(carrier) = modular_carrier_bounds(expr.ty, self.types)
                {
                    let exact = binary_range(*op, self.peek_range(lhs), self.peek_range(rhs));
                    self.check_value_intermediate_in(expr.span, exact, carrier, None);
                }
            }
            _ => {}
        }
    }

    /// Refine the path on the left of a range-membership test when the known
    /// truth means that value lies in the range. A positive step only removes
    /// values, so the endpoints still bound them; a complement is not one interval,
    /// and a non-positive literal step gives no usable bound.
    fn refine_range_membership(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        truth: bool,
    ) {
        let HirExpressionKind::Intervallum {
            start,
            end,
            step,
            kind,
            ..
        } = &rhs.kind
        else {
            return;
        };
        if step
            .as_deref()
            .and_then(crate::passes::const_int_value)
            .is_some_and(|step| step <= 0)
            || !matches!(
                (op, truth),
                (HirBinOp::InRange, true) | (HirBinOp::NotInRange, false)
            )
        {
            return;
        }
        self.refine_comparison(HirBinOp::GtEq, lhs, start, true);
        let upper_op = match kind {
            radix_hir::HirRangeKind::Inclusive => HirBinOp::LtEq,
            radix_hir::HirRangeKind::Exclusive => HirBinOp::Lt,
        };
        self.refine_comparison(upper_op, lhs, end, true);
    }

    /// The bounds a counted range gives its binder. A written step must be
    /// positive: one that is not fails the range's run-time check before the
    /// first iteration (the lowering emits that check unless it proves the
    /// step positive), and a positive step only skips values, so
    /// `a ‥ b step s` visits a subset of what `a ‥ b` visits and the
    /// unit-step bounds hold for any run-time step. A literal step that is not
    /// positive can never run the body, so it gives no bounds.
    fn range_binding(&self, expr: &HirExpression) -> AbstractRange {
        let HirExpressionKind::Intervallum {
            start,
            end,
            step,
            kind,
            ..
        } = &expr.kind
        else {
            return self.peek_range(expr);
        };
        if step
            .as_deref()
            .and_then(crate::passes::const_int_value)
            .is_some_and(|step| step <= 0)
        {
            return AbstractRange::unknown();
        }
        let start = self.peek_range(start);
        let end = self.peek_range(end);
        let (Some(start), Some(end)) = (start.0, end.0) else {
            return AbstractRange::unknown();
        };
        let maximum = match kind {
            radix_hir::HirRangeKind::Exclusive => {
                subtract(end.maximum, KernelRangeExpr::Constant(1))
            }
            radix_hir::HirRangeKind::Inclusive => end.maximum,
        };
        AbstractRange(Some(KernelValueRange {
            minimum: start.minimum,
            maximum,
        }))
    }

    /// Whether a statement at the top of a kernel is a pure launch-uniform
    /// scalar/`size` pre-launch check or alias before device execution begins.
    /// Returns `true` when the prefix stays open and handled here (refining flow
    /// facts without recording GPU-lane numeric checks for host-executed guards).
    fn try_handle_prelaunch_stmt(&mut self, stmt: &HirStatement) -> bool {
        match &stmt.kind {
            HirStatementKind::Local(local)
                if !local.mutable
                    && local
                        .ty
                        .is_none_or(|ty| is_prelaunch_scalar_param_ty(self.types, ty))
                    && local
                        .init
                        .as_ref()
                        .is_some_and(|init| self.is_prelaunch_uniform_expr(init)) =>
            {
                self.visit_local_stateful(local);
                self.launch_uniform_locals.insert(local.def_id);
                true
            }
            HirStatementKind::Expr(expr) => match &expr.kind {
                HirExpressionKind::Adfirma(cond, message)
                    if self.is_prelaunch_uniform_expr(cond)
                        && message
                            .as_deref()
                            .is_none_or(|msg| self.is_prelaunch_uniform_expr(msg)) =>
                {
                    self.refine_condition(cond, true);
                    true
                }
                HirExpressionKind::Si {
                    cond,
                    then_block,
                    then_catch: None,
                    else_block: None,
                } => {
                    let Some(err_expr) = single_prelaunch_error_expr(then_block) else {
                        return false;
                    };
                    if self.is_prelaunch_uniform_expr(cond)
                        && self.is_prelaunch_uniform_expr(err_expr)
                    {
                        self.refine_condition(cond, false);
                        true
                    } else {
                        false
                    }
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Whether `expr` depends solely on launch-uniform scalar/`size` bindings,
    /// top-level constants, and literals without reading buffer contents or
    /// mutating state.
    fn is_prelaunch_uniform_expr(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Literal(_) => true,
            HirExpressionKind::Path(def_id) => {
                self.launch_uniform_locals.contains(def_id)
                    || self.const_values.contains_key(def_id)
                    || self.size_params_by_name.values().any(|id| id == def_id)
                    || self
                        .resolver
                        .get_symbol(*def_id)
                        .is_some_and(|sym| sym.kind == SymbolKind::Module)
            }
            HirExpressionKind::Field(object, member) => {
                imported_int_const(self.resolver, object, *member).is_some()
            }
            HirExpressionKind::Unary(_, inner) => self.is_prelaunch_uniform_expr(inner),
            HirExpressionKind::Binary(_, lhs, rhs) => {
                self.is_prelaunch_uniform_expr(lhs) && self.is_prelaunch_uniform_expr(rhs)
            }
            HirExpressionKind::Intervallum {
                start, end, step, ..
            } => {
                self.is_prelaunch_uniform_expr(start)
                    && self.is_prelaunch_uniform_expr(end)
                    && step
                        .as_deref()
                        .is_none_or(|s| self.is_prelaunch_uniform_expr(s))
            }
            HirExpressionKind::Conversio {
                source,
                recovery: None,
                params,
                ..
            } if params.is_empty() => self.is_prelaunch_uniform_expr(source),
            HirExpressionKind::Widen { operand, .. } => self.is_prelaunch_uniform_expr(operand),
            HirExpressionKind::Scriptum(_, args) => {
                args.iter().all(|arg| self.is_prelaunch_uniform_expr(arg))
            }
            HirExpressionKind::Format { value, .. } => self.is_prelaunch_uniform_expr(value),
            _ => false,
        }
    }

    /// Coordinate range `[0, extent - 1]` incorporating refined `size` parameter
    /// upper bounds when the dimension names a `size` parameter or runtime extent.
    fn coordinate_range_for(&self, dimension: IndexId) -> AbstractRange {
        let base = coordinate_range(dimension, self.types);
        let Ok(None) = evaluate_index_dimension(dimension, self.types) else {
            return base;
        };
        let refined_max = match self.types.get_index(dimension) {
            IndexExpr::Param(name) => self
                .size_params_by_name
                .get(name)
                .and_then(|def_id| self.ranges.get(def_id))
                .and_then(|range| range.0.as_ref())
                .map(|range| range.maximum.clone()),
            IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(def_id)) => self
                .ranges
                .get(def_id)
                .and_then(|range| range.0.as_ref())
                .map(|range| range.maximum.clone()),
            _ => None,
        };
        let Some(bound_max) = refined_max else {
            return base;
        };
        let extent_max = if expr_contains_shape(&bound_max, dimension) {
            bound_max
        } else {
            minimum(KernelRangeExpr::Shape(dimension), bound_max)
        };
        AbstractRange(Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(0),
            maximum: subtract(extent_max, KernelRangeExpr::Constant(1)),
        }))
    }

    /// An extent-derived value is positive inside a lane domain only when the
    /// value's upper bound names an axis in that active domain. A generic
    /// extent is represented as `[0, Shape]`, `Minimum(Shape, Bound)`, or
    /// `[Shape, Shape]` for runtime size witnesses.
    fn positive_lane_extent(&self, range: &AbstractRange) -> Option<IndexId> {
        let range = range.0.as_ref()?;
        let dimension = match (&range.minimum, &range.maximum) {
            (KernelRangeExpr::Constant(0), max) => extract_shape(max)?,
            (KernelRangeExpr::Shape(minimum), KernelRangeExpr::Shape(maximum))
                if minimum == maximum =>
            {
                *minimum
            }
            _ => return None,
        };
        self.lane_positive_extents
            .contains(&dimension)
            .then_some(dimension)
    }

    /// Refine a path variable's range from a comparison against a bounded
    /// interval, on either side of the operator (normalized so the variable
    /// is on the left), plus multiplicative equality narrowing (`a * b == c`).
    fn refine_comparison(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        truth: bool,
    ) {
        if matches!(
            (op, truth),
            (HirBinOp::Eq | HirBinOp::StrictEq, true)
                | (HirBinOp::NotEq | HirBinOp::StrictNotEq, false)
        ) {
            self.refine_product_equality(lhs, rhs);
            self.refine_product_equality(rhs, lhs);
        }
        let (def_id, current, bound, normalized_op) =
            if let HirExpressionKind::Path(def_id) = lhs.kind {
                let current = self.ranges.get(&def_id).cloned().unwrap_or_else(|| {
                    lhs.ty.map_or_else(AbstractRange::unknown, |ty| {
                        AbstractRange::from_type(ty, self.types)
                    })
                });
                (def_id, current, self.peek_range(rhs), op)
            } else if let HirExpressionKind::Path(def_id) = rhs.kind {
                let current = self.ranges.get(&def_id).cloned().unwrap_or_else(|| {
                    rhs.ty.map_or_else(AbstractRange::unknown, |ty| {
                        AbstractRange::from_type(ty, self.types)
                    })
                });
                (
                    def_id,
                    current,
                    self.peek_range(lhs),
                    reverse_comparison(op),
                )
            } else {
                return;
            };
        let Some(current) = current.0 else {
            return;
        };
        let Some(bound) = bound.0 else {
            return;
        };
        let Some(next) = refine_interval(normalized_op, current, &bound, truth) else {
            return;
        };
        self.ranges.insert(def_id, AbstractRange(Some(next)));
    }

    /// Propagate bounds from an equality `lhs * rhs == product` to a path
    /// factor when the product's range and the sibling factor's positive floor
    /// bound that factor.
    fn refine_product_equality(&mut self, mul_side: &HirExpression, product_side: &HirExpression) {
        let HirExpressionKind::Binary(HirBinOp::Mul, f1, f2) = &mul_side.kind else {
            return;
        };
        let Some(prod_range) = self.peek_range(product_side).0 else {
            return;
        };
        let prod_lo = symbolic_bounds(&prod_range.minimum).minimum;
        let prod_hi = symbolic_bounds(&prod_range.maximum).maximum;
        for (target, other) in [(f1.as_ref(), f2.as_ref()), (f2.as_ref(), f1.as_ref())] {
            let HirExpressionKind::Path(def_id) = target.kind else {
                continue;
            };
            let Some(other_range) = self.peek_range(other).0 else {
                continue;
            };
            let Some(current) = self
                .ranges
                .get(&def_id)
                .cloned()
                .or_else(|| target.ty.map(|ty| AbstractRange::from_type(ty, self.types)))
                .and_then(|r| r.0)
            else {
                continue;
            };
            let other_lo = symbolic_bounds(&other_range.minimum).minimum;
            let other_hi = symbolic_bounds(&other_range.maximum).maximum;
            let mut updated = current;
            if let (Some(max_prod), Some(min_other)) = (prod_hi, other_lo)
                && prod_lo.is_some_and(|lo| lo >= 0)
                && min_other >= 1
                && let Some(q_max) = checked_floor_quotient(max_prod, min_other)
            {
                updated.maximum = minimum(updated.maximum, KernelRangeExpr::Constant(q_max));
            }
            if let (Some(min_prod), Some(max_other)) = (prod_lo, other_hi)
                && min_prod >= 1
                && other_lo.is_some_and(|lo| lo >= 1)
                && max_other >= 1
                && let Some(num) = min_prod
                    .checked_add(max_other)
                    .and_then(|n| n.checked_sub(1))
                && let Some(q_min) = checked_floor_quotient(num, max_other)
            {
                updated.minimum = maximum(updated.minimum, KernelRangeExpr::Constant(q_min));
            }
            self.ranges.insert(def_id, AbstractRange(Some(updated)));
        }
    }

    /// A path's range by precedence: a known flow fact; for checked mutable
    /// locals whose flow fact was lost, the slot's declared range; otherwise a
    /// folded module constant, flow fact, declared type range, or unknown.
    fn path_range(&self, def_id: DefId, ty: Option<TypeId>) -> AbstractRange {
        if let Some(range) = self.ranges.get(&def_id)
            && range.0.is_some()
        {
            return range.clone();
        }
        if let Some(local_ty) = self.local_slot_types.get(&def_id) {
            if self.local_stores_bounded.get(&def_id) == Some(&true) {
                return AbstractRange::from_type(*local_ty, self.types);
            }
            return self
                .ranges
                .get(&def_id)
                .cloned()
                .unwrap_or_else(AbstractRange::unknown);
        }
        self.const_values
            .get(&def_id)
            .copied()
            .map(AbstractRange::exact)
            .or_else(|| self.ranges.get(&def_id).cloned())
            .or_else(|| ty.map(|ty| AbstractRange::from_type(ty, self.types)))
            .unwrap_or_else(AbstractRange::unknown)
    }

    /// Re-derive an expression's range without recording requirements or
    /// touching flow state — used for operands an observer reads, where the
    /// check must not double-record the operand's widths.
    fn peek_range(&self, expr: &HirExpression) -> AbstractRange {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.path_range(*def_id, expr.ty),
            HirExpressionKind::Literal(_) => crate::passes::const_int_value(expr)
                .map_or_else(AbstractRange::unknown, AbstractRange::exact),
            HirExpressionKind::Field(object, member) => {
                imported_int_const(self.resolver, object, *member).map_or_else(
                    || {
                        expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                            AbstractRange::from_type(ty, self.types)
                        })
                    },
                    AbstractRange::exact,
                )
            }
            HirExpressionKind::Unary(op, operand) => unary_range(*op, self.peek_range(operand)),
            HirExpressionKind::Binary(op, lhs, rhs) => {
                binary_range(*op, self.peek_range(lhs), self.peek_range(rhs))
            }
            _ => expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                AbstractRange::from_type(ty, self.types)
            }),
        }
    }

    /// The kernel parameter a path denotes, following `let` re-bindings of a
    /// parameter. `None` for any value the launch contract does not name.
    fn parameter_of(&self, def_id: DefId) -> Option<DefId> {
        if self.parameter_types.contains_key(&def_id) {
            return Some(def_id);
        }
        self.parameter_aliases.get(&def_id).copied()
    }

    /// A divisor proven positive by the launch contract: a size-class value
    /// *derived* from one kernel integer parameter — a `let T hf ← span`
    /// binding, optionally converted (`span ↦ int`) or scaled by a positive
    /// constant (`2 * hf`) — whose declared type has a finite positive maximum.
    /// A bare parameter reference is not a size-class derivation, so it stays
    /// an unproven divisor. Returns the parameter and its assumed maximum.
    fn positive_parameter_divisor(&self, expr: &HirExpression) -> Option<(DefId, i128)> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                let parameter = self.parameter_aliases.get(def_id).copied()?;
                // Use the parameter's own type, never a widened expression type:
                // `span ↦ int` stays bounded by `span`'s declared width.
                let declared = self.parameter_types.get(&parameter).copied()?;
                let range = type_range(declared, self.types)?;
                let maximum = constant(&range.maximum).filter(|maximum| *maximum > 0)?;
                Some((parameter, maximum))
            }
            HirExpressionKind::Conversio { source, .. }
            | HirExpressionKind::Widen {
                operand: source, ..
            } => self.positive_parameter_divisor(source),
            HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) => {
                let scaled = |factor: &HirExpression, inner: &HirExpression| {
                    let factor =
                        crate::passes::const_int_value(factor).filter(|factor| *factor > 0)?;
                    let (parameter, maximum) = self.positive_parameter_divisor(inner)?;
                    Some((parameter, maximum.checked_mul(factor)?))
                };
                scaled(lhs, rhs).or_else(|| scaled(rhs, lhs))
            }
            _ => None,
        }
    }

    /// Check generated device arithmetic — addressing, lane coordinates —
    /// against the portable 32-bit envelope; value intermediates go through
    /// `check_value_intermediate` instead.
    fn check_intermediate(&mut self, span: Span, range: AbstractRange) {
        self.check_intermediate_with_bounds(span, range, DEVICE_INTEGER_MIN, DEVICE_INTEGER_MAX);
    }

    /// An exact value intermediate: a result of integer arithmetic. It must
    /// lie in the host's 64-bit intermediate range on every target; one
    /// beyond the portable 32-bit envelope is also recorded, because it needs
    /// a 64-bit lane, and each target row judges that by name — a target with
    /// wide values computes a natively-typed one, every other case is refused
    /// there. Ranges that name launch extents or arrive with signed
    /// coordinates describe addressing, which stays on the 32-bit device
    /// envelope.
    fn check_value_intermediate(&mut self, span: Span, range: AbstractRange, ty: Option<TypeId>) {
        let own = ty.and_then(|ty| type_range(ty, self.types));
        self.check_value_intermediate_in(
            span,
            range,
            (DEVICE_INTEGER_MIN, DEVICE_INTEGER_MAX),
            own.as_ref(),
        );
    }

    /// `check_value_intermediate` with the narrow-lane bounds outside
    /// of which a 32-bit lane would wrap.
    fn check_value_intermediate_in(
        &mut self,
        span: Span,
        range: AbstractRange,
        (narrow_min, narrow_max): (i128, i128),
        own: Option<&KernelValueRange>,
    ) {
        let Some(bounds) = range.0.as_ref() else {
            self.check_intermediate(span, range);
            return;
        };
        let own_is_wide = own.is_some_and(|own| {
            matches!(
                (constant(&own.minimum), constant(&own.maximum)),
                (Some(low), Some(high)) if low < narrow_min || high > narrow_max
            )
        });
        if self.has_signed_coordinate_input || (contains_shape(bounds) && !own_is_wide) {
            self.check_intermediate(span, range);
            return;
        }
        let minimum = symbolic_bounds(&bounds.minimum);
        let maximum = symbolic_bounds(&bounds.maximum);
        // Provably beyond the 64-bit integer range on either end: an exact
        // intermediate no target computes.
        let out_of_range = constant(&bounds.minimum).is_some_and(|value| value < WIDE_INTEGER_MIN)
            || constant(&bounds.maximum).is_some_and(|value| value > WIDE_INTEGER_MAX)
            || minimum
                .minimum
                .is_some_and(|value| value > WIDE_INTEGER_MAX)
            || maximum
                .maximum
                .is_some_and(|value| value < WIDE_INTEGER_MIN);
        if out_of_range {
            if let Some(range) = range.0 {
                self.failures
                    .push(KernelRequirementFailure::IntermediateOutOfRange { span, range });
            }
            return;
        }
        let fits = |low: i128, high: i128| {
            minimum.minimum.is_some_and(|value| value >= low)
                && maximum.maximum.is_some_and(|value| value <= high)
        };
        if !fits(WIDE_INTEGER_MIN, WIDE_INTEGER_MAX) {
            if contains_shape(bounds)
                && own_is_wide
                && let Some(range) = range.0
            {
                if !fits(narrow_min, narrow_max) {
                    self.wide_intermediates.push((span, range.clone(), true));
                }
                self.conditions.push(KernelExtentCondition {
                    span,
                    range,
                    minimum: WIDE_INTEGER_MIN,
                    maximum: WIDE_INTEGER_MAX,
                });
            } else {
                self.failures
                    .push(KernelRequirementFailure::UnsupportedIntegerRange { span });
            }
        } else if !fits(narrow_min, narrow_max)
            && let Some(range) = range.0
        {
            // "Native" when the expression's own type is already the 64-bit
            // lane that holds this range: a target with wide values computes
            // it directly, while every other case needs a widening no emitter
            // performs, so each target row refuses it by name.
            let native = own.is_some_and(|own| {
                matches!(
                    (constant(&own.minimum), constant(&own.maximum)),
                    (Some(low), Some(high)) if fits(low, high)
                )
            });
            self.wide_intermediates.push((span, range, native));
        }
    }

    /// Refuse a `d64` intermediate only when the constant evaluator proves
    /// carrier overflow. Dynamic operations and unsupported constant forms
    /// produce no refusal here; target width support is checked separately
    /// by `target_rows`.
    fn check_d64_intermediate(&mut self, expr: &HirExpression) {
        if !matches!(self.constant_d64(expr), Some(D64Constant::Overflow)) {
            return;
        }
        self.failures
            .push(KernelRequirementFailure::IntermediateOutOfRange {
                span: expr.span,
                range: KernelValueRange {
                    minimum: KernelRangeExpr::Constant(-i128::MAX),
                    maximum: KernelRangeExpr::Constant(i128::MAX),
                },
            });
    }

    /// Evaluate only the constant subset needed to prove a `d64` carrier
    /// overflow. `None` means the expression depends on a run-time value (or
    /// uses an operation not folded here); it must be checked by the device.
    fn constant_d64(&self, expr: &HirExpression) -> Option<D64Constant> {
        if !is_d64_type(expr.ty, self.types) {
            return crate::passes::const_int_value(expr).map(|value| D64Constant::Value(value, 0));
        }
        match &expr.kind {
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => {
                Some(decimal_constant(i128::from(*value)))
            }
            HirExpressionKind::Literal(radix_hir::HirLiteral::BigInt(_)) => {
                crate::passes::const_int_value(expr).map(decimal_constant)
            }
            HirExpressionKind::Literal(radix_hir::HirLiteral::FloatText { text, .. }) => {
                let (mantissa, exponent) = radix_types::numeric_width::decimal_text_to_scaled(
                    self.interner.resolve(*text),
                )?;
                let shift = exponent.checked_add(i32::try_from(D64_STORE_SCALE).ok()?)?;
                let scaled = if shift >= 0 {
                    mantissa.checked_mul(10i128.checked_pow(u32::try_from(shift).ok()?)?)?
                } else {
                    let divisor = 10i128.checked_pow(shift.unsigned_abs())?;
                    if mantissa % divisor != 0 {
                        return None;
                    }
                    mantissa / divisor
                };
                Some(D64Constant::Value(scaled, D64_STORE_SCALE))
            }
            HirExpressionKind::Unary(HirUnOp::Neg, operand) => match self.constant_d64(operand)? {
                D64Constant::Value(value, scale) => value
                    .checked_neg()
                    .map_or(Some(D64Constant::Overflow), |value| {
                        Some(D64Constant::Value(value, scale))
                    }),
                D64Constant::Overflow => Some(D64Constant::Overflow),
            },
            HirExpressionKind::Binary(op, lhs, rhs)
                if matches!(op, HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul) =>
            {
                let lhs = self.constant_d64(lhs)?;
                let rhs = self.constant_d64(rhs)?;
                let (D64Constant::Value(lhs, lhs_scale), D64Constant::Value(rhs, rhs_scale)) =
                    (lhs, rhs)
                else {
                    return Some(D64Constant::Overflow);
                };
                match op {
                    HirBinOp::Add | HirBinOp::Sub => {
                        let scale = lhs_scale.max(rhs_scale);
                        let Some(lhs) = scale_d64_constant(lhs, lhs_scale, scale) else {
                            return Some(D64Constant::Overflow);
                        };
                        let Some(rhs) = scale_d64_constant(rhs, rhs_scale, scale) else {
                            return Some(D64Constant::Overflow);
                        };
                        let value = if *op == HirBinOp::Add {
                            lhs.checked_add(rhs)
                        } else {
                            lhs.checked_sub(rhs)
                        };
                        Some(value.map_or(D64Constant::Overflow, |value| {
                            normalize_d64_constant(value, scale)
                        }))
                    }
                    HirBinOp::Mul => {
                        let Some(scale) = lhs_scale.checked_add(rhs_scale) else {
                            return Some(D64Constant::Overflow);
                        };
                        Some(lhs.checked_mul(rhs).map_or(D64Constant::Overflow, |value| {
                            normalize_d64_constant(value, scale)
                        }))
                    }
                    _ => None,
                }
            }
            HirExpressionKind::Conversio { source, .. } => {
                if is_d64_type(source.ty, self.types) {
                    self.constant_d64(source)
                } else {
                    crate::passes::const_int_value(source).map(decimal_constant)
                }
            }
            HirExpressionKind::Verte { source, .. } => self.constant_d64(source),
            _ => None,
        }
    }

    /// Check a range against the carrier bounds intersected with the device
    /// envelope. Outcomes, in order: an unknown range is an unprovable
    /// extent (generated arithmetic must be bounded); provably outside — or a
    /// fixed endpoint outside — is `IntermediateOutOfRange`; entirely inside
    /// is proven; symbolic and extent-shaped becomes a launch condition;
    /// anything else is `UnsupportedIntegerRange`.
    fn check_intermediate_with_bounds(
        &mut self,
        span: Span,
        range: AbstractRange,
        carrier_min: i128,
        carrier_max: i128,
    ) {
        let Some(range) = range.0 else {
            self.failures
                .push(KernelRequirementFailure::UnsupportedIntegerRange { span });
            return;
        };
        let minimum = symbolic_bounds(&range.minimum);
        let maximum = symbolic_bounds(&range.maximum);
        // The allowed window is the carrier intersected with the device
        // envelope: a wide carrier still cannot address beyond the envelope,
        // and a body seeded with signed lane coordinates caps the top at
        // `i32::MAX`.
        let allowed_min = carrier_min.max(DEVICE_INTEGER_MIN);
        let allowed_max = carrier_max.min(if self.has_signed_coordinate_input {
            2_147_483_647
        } else {
            DEVICE_INTEGER_MAX
        });
        let fixed_endpoint_out_of_range = constant(&range.minimum)
            .is_some_and(|minimum| minimum < allowed_min)
            || constant(&range.maximum).is_some_and(|maximum| maximum > allowed_max);
        let impossible = minimum.minimum.is_some_and(|minimum| minimum > allowed_max)
            || maximum.maximum.is_some_and(|maximum| maximum < allowed_min);
        if impossible || fixed_endpoint_out_of_range {
            self.failures
                .push(KernelRequirementFailure::IntermediateOutOfRange { span, range });
        } else if minimum
            .minimum
            .is_some_and(|minimum| minimum >= allowed_min)
            && maximum
                .maximum
                .is_some_and(|maximum| maximum <= allowed_max)
        {
            // Every possible symbolic value is contained in the device envelope.
        } else if contains_shape(&range) {
            self.conditions.push(KernelExtentCondition {
                span,
                range,
                minimum: allowed_min,
                maximum: allowed_max,
            });
        } else {
            self.failures
                .push(KernelRequirementFailure::UnsupportedIntegerRange { span });
        }
    }

    /// Check one value landing in a typed slot, and return the range the slot
    /// holds afterwards. The second result says whether the store is proven
    /// in range or has a trapping-store guard that prevents an out-of-range
    /// value from being observed after the store.
    fn check_store(&mut self, span: Span, slot: TypeId, value: AbstractRange) -> AbstractRange {
        self.check_store_status(span, slot, value).0
    }

    /// Store check with the safety fact used for mutable-local range recovery.
    /// A store no value of which can fit is a build error. Any other store not
    /// proven to fit is a guarded trapping store (option F): its result is
    /// bounded by the slot, because a value outside it never gets stored.
    fn check_store_status(
        &mut self,
        span: Span,
        slot: TypeId,
        value: AbstractRange,
    ) -> (AbstractRange, bool) {
        if is_numeric_container(slot, self.types) {
            return (value, true);
        }
        let Some((width, slot_range, is_wrapping, is_saturating)) = integer_slot(slot, self.types)
        else {
            return (value, true);
        };
        if is_wrapping || is_saturating {
            return (AbstractRange(Some(slot_range)), true);
        }
        let Some(value_range) = value.0.as_ref() else {
            self.trapping_stores
                .push(KernelTrappingStore { span, width });
            return (AbstractRange(Some(slot_range)), true);
        };
        let (Some(slot_min), Some(slot_max)) =
            (constant(&slot_range.minimum), constant(&slot_range.maximum))
        else {
            // Integer slot ranges are constant by construction. Fail closed if
            // that invariant changes rather than claiming a checked range.
            return (AbstractRange::unknown(), false);
        };
        let minimum = symbolic_bounds(&value_range.minimum);
        let maximum = symbolic_bounds(&value_range.maximum);
        let fixed_endpoint_out_of_range = constant(&value_range.minimum)
            .is_some_and(|minimum| minimum < slot_min)
            || constant(&value_range.maximum).is_some_and(|maximum| maximum > slot_max);
        let impossible = minimum.minimum.is_some_and(|minimum| minimum > slot_max)
            || maximum.maximum.is_some_and(|maximum| maximum < slot_min);
        let proven = proven_fits(value_range, &slot_range);
        if impossible {
            self.failures
                .push(KernelRequirementFailure::StoreOutOfRange {
                    span,
                    range: value_range.clone(),
                });
            (AbstractRange(Some(value_range.clone())), false)
        } else if proven {
            // The full abstract interval fits the destination cell.
            (AbstractRange(Some(value_range.clone())), true)
        } else if contains_shape(value_range) && !fixed_endpoint_out_of_range {
            // Symbolic: keep the store only as a launch condition when some
            // extent values could still fit; a range no extent can fit is a
            // certain refusal.
            if !could_fit_between(minimum, maximum, slot_min, slot_max) {
                self.failures
                    .push(KernelRequirementFailure::StoreOutOfRange {
                        span,
                        range: value_range.clone(),
                    });
                return (AbstractRange(Some(slot_range)), false);
            }
            self.conditions.push(KernelExtentCondition {
                span,
                range: value_range.clone(),
                minimum: slot_min,
                maximum: slot_max,
            });
            (AbstractRange(Some(value_range.clone())), true)
        } else {
            self.trapping_stores
                .push(KernelTrappingStore { span, width });
            (AbstractRange(Some(slot_range)), true)
        }
    }

    /// Add a store result to the all-stores proof for a mutable integer local.
    fn note_local_store(&mut self, def_id: DefId, bounded: bool) {
        if let Some(all_bounded) = self.local_stores_bounded.get_mut(&def_id) {
            *all_bounded &= bounded;
        }
    }

    /// Widen mutable bindings actually mutated by a loop before analyzing its
    /// body. Loop-invariant locals retain their incoming narrowed ranges across
    /// the loop; mutated locals with bounded stores widen to their cell type,
    /// and any other mutated binding drops its pre-loop narrowing.
    fn widen_mutated_loop_ranges(&mut self, mutated: &FxHashSet<DefId>) {
        for def_id in mutated {
            if let Some(ty) = self.local_slot_types.get(def_id)
                && self.local_stores_bounded.get(def_id) == Some(&true)
            {
                self.ranges
                    .insert(*def_id, AbstractRange::from_type(*ty, self.types));
            } else if self.ranges.contains_key(def_id) {
                self.ranges.insert(*def_id, AbstractRange::unknown());
            }
        }
    }

    /// Size-name reads. A `size` parameter named in a kernel body reads as an
    /// `i32` (the lane-coordinate carrier), and the launch contract owns its
    /// value: it is the symbolic extent of the tensor axis the parameter
    /// names, so arithmetic on it is bounded by a launch-time extent condition
    /// rather than by the carrier's full range. A size parameter no tensor
    /// parameter's shape names has no axis to read and keeps the carrier range.
    fn bind_size_values(&mut self, function: &HirFunction) {
        for type_param in &function.type_params {
            if type_param.kind != radix_syntax::GenericParamKind::Magnitudo {
                continue;
            }
            let axis = function
                .params
                .iter()
                .flat_map(|param| shape_dimensions(param.ty, self.types))
                .find(|axis| {
                    matches!(self.types.get_index(*axis), IndexExpr::Param(name) if *name == type_param.name)
                });
            let Some(axis) = axis else {
                continue;
            };
            let extent = KernelRangeExpr::Shape(axis);
            self.ranges.insert(
                type_param.def_id,
                AbstractRange(Some(KernelValueRange {
                    minimum: KernelRangeExpr::Constant(0),
                    maximum: extent,
                })),
            );
            self.range_only_bindings.insert(type_param.def_id);
        }
    }

    /// A captured `size` binding that a captured tensor's shape names reads as
    /// that axis's symbolic extent, as a `size` type parameter does in a
    /// kernel (the launch contract owns its value).
    fn bind_captured_size_values(&mut self, captured: &[(DefId, TypeId)]) {
        for (_, ty) in captured {
            for axis in shape_dimensions(*ty, self.types) {
                let IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(binding)) =
                    self.types.get_index(axis)
                else {
                    continue;
                };
                let extent = KernelRangeExpr::Shape(axis);
                self.ranges.insert(
                    *binding,
                    AbstractRange(Some(KernelValueRange {
                        minimum: extent.clone(),
                        maximum: extent,
                    })),
                );
                // The binding is a launch-time extent, not an i64 cell.
                self.range_only_bindings.insert(*binding);
            }
        }
    }

    /// Record the widths a type names, once per type and once per struct or
    /// enum definition (the seen sets guard recursive types).
    fn record_type(&mut self, ty: TypeId, span: Span) {
        let mut seen_types = FxHashSet::default();
        let mut seen_defs = FxHashSet::default();
        self.record_type_inner(ty, span, &mut seen_types, &mut seen_defs);
    }

    /// Follow one type graph for `record_type`, retaining the originating
    /// span through containers, named fields, and applied type arguments.
    /// The seen sets are local to one recording request, not global caches;
    /// recursive named fields terminate without suppressing later source uses.
    /// A named definition absent from `TypeFacts` contributes no field widths.
    fn record_type_inner(
        &mut self,
        ty: TypeId,
        span: Span,
        seen_types: &mut FxHashSet<TypeId>,
        seen_defs: &mut FxHashSet<DefId>,
    ) {
        if !seen_types.insert(ty) {
            return;
        }
        match self.types.get(ty) {
            // Untyped source numeric cells still name their default carrier.
            // Float-only literal expressions are exempted by `evaluate`, not
            // here; recorded `f64` is a portable-target capability refusal.
            Type::Primitive(Primitive::Numerus) => self.widths.push(KernelWidthRequirement {
                span,
                primitive: Primitive::Numerus,
                width: NumericWidth::I64,
                policy: KernelNumericPolicy::Exact,
            }),
            Type::Primitive(Primitive::Fractus) => self.widths.push(KernelWidthRequirement {
                span,
                primitive: Primitive::Fractus,
                width: NumericWidth::F64,
                policy: KernelNumericPolicy::Exact,
            }),
            Type::SizedNumeric(primitive, width) => self.widths.push(KernelWidthRequirement {
                span,
                primitive: *primitive,
                width: *width,
                policy: KernelNumericPolicy::Exact,
            }),
            Type::ModularWord(width) => self.widths.push(KernelWidthRequirement {
                span,
                primitive: Primitive::Numerus,
                width: *width,
                policy: KernelNumericPolicy::Wrapping,
            }),
            Type::SaturatingWord(width) => self.widths.push(KernelWidthRequirement {
                span,
                primitive: Primitive::Numerus,
                width: *width,
                policy: KernelNumericPolicy::Saturating,
            }),
            Type::RangedInt { policy, width, .. }
            | Type::WitnessRangedInt { policy, width, .. } => {
                self.widths.push(KernelWidthRequirement {
                    span,
                    primitive: Primitive::Numerus,
                    width: *width,
                    policy: match policy {
                        radix_types::IntPolicy::Trapping => KernelNumericPolicy::Exact,
                        radix_types::IntPolicy::Wrapping => KernelNumericPolicy::Wrapping,
                        // The unbounded `saturating<W>` word keeps its
                        // deferral; a declared range clamps at the store and
                        // its lowering exists on every lane target.
                        radix_types::IntPolicy::Saturating => KernelNumericPolicy::SaturatingRanged,
                    },
                });
            }
            Type::PolicyFloat(_, width) => self.widths.push(KernelWidthRequirement {
                span,
                primitive: Primitive::Fractus,
                width: *width,
                policy: KernelNumericPolicy::PolicyFloat,
            }),
            Type::Tensor(element, _)
            | Type::Vector(element, _)
            | Type::Matrix(element, _)
            | Type::Sparsa(element, _)
            | Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::Option(element)
            | Type::Ref(_, element)
            | Type::Alias(_, element) => {
                self.record_type_inner(*element, span, seen_types, seen_defs);
            }
            Type::Struct(def) | Type::Enum(def) => {
                if seen_defs.insert(*def)
                    && let Some(members) = self.facts.fields.get(def)
                {
                    for member in members {
                        self.record_type_inner(*member, span, seen_types, seen_defs);
                    }
                }
            }
            Type::Applied(base, args) => {
                self.record_type_inner(*base, span, seen_types, seen_defs);
                for arg in args {
                    if let radix_types::AppliedArg::Type(member) = arg {
                        self.record_type_inner(*member, span, seen_types, seen_defs);
                    }
                }
            }
            Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
                for member in members {
                    self.record_type_inner(*member, span, seen_types, seen_defs);
                }
            }
            Type::Record(fields) => {
                for member in fields.values() {
                    self.record_type_inner(*member, span, seen_types, seen_defs);
                }
            }
            _ => {}
        }
    }

    /// An untyped float constant (or arithmetic over only such constants) has
    /// no width of its own: it joins the width of the float it meets, so it
    /// places no width requirement on the kernel. Only an expression still
    /// typed as the untyped `fractus` qualifies; an explicit conversion to a
    /// sized float carries that float's type and is recorded as usual.
    ///
    /// A list literal over untyped floats (`[x, 2.0, 3.0] ↦ vf32[3]`) is the
    /// same case one level up: its elements carry their own requirements and
    /// the conversion target carries the vector's width, so the literal's
    /// own array-of-`fractus` type adds none.
    fn float_constant_only(&self, expr: &HirExpression, ty: TypeId) -> bool {
        match (&expr.kind, self.types.get(ty)) {
            (
                HirExpressionKind::Array(elements),
                Type::Array(element) | Type::BoundedArray { element, .. },
            ) => {
                matches!(
                    self.types.get(*element),
                    Type::Primitive(Primitive::Fractus)
                ) && elements
                    .iter()
                    .all(|element| matches!(element, HirArrayElement::Expr(_)))
            }
            (_, Type::Primitive(Primitive::Fractus)) => self.untyped_float_expression(expr),
            _ => false,
        }
    }

    /// Whether the expression is built only from float literals and
    /// arithmetic over them: it carries no width of its own and joins the
    /// float it meets.
    fn untyped_float_expression(&self, expr: &HirExpression) -> bool {
        let untyped = |operand: &HirExpression| {
            operand
                .ty
                .is_some_and(|ty| matches!(self.types.get(ty), Type::Primitive(Primitive::Fractus)))
                && self.untyped_float_expression(operand)
        };
        match &expr.kind {
            HirExpressionKind::Literal(
                radix_hir::HirLiteral::Infinity
                | radix_hir::HirLiteral::NaN
                | radix_hir::HirLiteral::Float(_)
                | radix_hir::HirLiteral::FloatText { .. },
            ) => true,
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => untyped(inner),
            HirExpressionKind::Binary(_, lhs, rhs) => untyped(lhs) && untyped(rhs),
            _ => false,
        }
    }

    /// A rank-1 `argmax` / `argmin` or a non-scalar `count` without grouping.
    /// `evaluate_reduction` derives a source-extent bound for these results,
    /// so the nominal `int` result need not record a 64-bit value lane; a
    /// consuming store still has its own width and range checks.
    fn range_proven_reduction(&self, expr: &HirExpression) -> bool {
        use radix_hir::HirReductionOp as Op;
        let HirExpressionKind::Reduction {
            op,
            source,
            group: None,
            ..
        } = &expr.kind
        else {
            return false;
        };
        let rank = source
            .ty
            .map_or(0, |ty| shape_dimensions(ty, self.types).len());
        match op {
            Op::ArgMax | Op::ArgMin => rank == 1,
            Op::Count => rank > 0,
            _ => false,
        }
    }

    /// A `count` scan over a non-scalar source: the tally is bounded by the
    /// source extent, so its `int` type is not a 64-bit device value (see
    /// `evaluate_scan`).
    fn range_proven_scan(&self, expr: &HirExpression) -> bool {
        let HirExpressionKind::Scan { op, source, .. } = &expr.kind else {
            return false;
        };
        *op == radix_hir::HirReductionOp::Count
            && source
                .ty
                .is_some_and(|ty| !shape_dimensions(ty, self.types).is_empty())
    }

    /// Whether an expression denotes a launch extent, lane coordinate, or
    /// compile-time number rather than a device value cell, so storing it
    /// into a wide-enough slot adds no width requirement: range-only bindings
    /// and arithmetic over them, integer literals, coordinate projections,
    /// tensor shape metadata (`magnitudines`), range-proven reductions and
    /// scans, and imported constants folded from their file interface.
    fn range_only_expression(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.range_only_bindings.contains(def_id),
            HirExpressionKind::Literal(
                radix_hir::HirLiteral::Int(_) | radix_hir::HirLiteral::BigInt(_),
            ) => true,
            HirExpressionKind::Unary(_, inner)
            | HirExpressionKind::Conversio { source: inner, .. }
            | HirExpressionKind::Widen { operand: inner, .. }
            | HirExpressionKind::Verte { source: inner, .. } => self.range_only_expression(inner),
            HirExpressionKind::Binary(_, lhs, rhs) => {
                self.range_only_expression(lhs) && self.range_only_expression(rhs)
            }
            HirExpressionKind::Index(base, _) => matches!(
                base.kind,
                HirExpressionKind::Path(def_id) if self.coordinate_ranges.contains_key(&def_id)
            ),
            HirExpressionKind::Array(elements) => elements.iter().all(|element| match element {
                HirArrayElement::Expr(expr) => self.range_only_expression(expr),
                HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => false,
            }),
            // Shape metadata passed to a tensor recipe is not an i64 value
            // cell. The receiver's extents carry its launch requirements.
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                args.is_empty()
                    && self.interner.resolve(*method) == "shape"
                    && receiver.ty.is_some_and(|ty| is_tensor_type(ty, self.types))
            }
            HirExpressionKind::Reduction { .. } => self.range_proven_reduction(expr),
            HirExpressionKind::Scan { .. } => self.range_proven_scan(expr),
            // An imported module constant folds to its interface value: it is a
            // compile-time number, not an i64 cell on the device.
            HirExpressionKind::Field(object, member) => match &object.kind {
                HirExpressionKind::Path(module) => self
                    .resolver
                    .get_symbol(*module)
                    .filter(|namespace| namespace.kind == SymbolKind::Module)
                    .and_then(|namespace| {
                        self.resolver
                            .namespace_file_const_value_canonical(namespace.name, *member)
                    })
                    .is_some(),
                _ => false,
            },
            _ => false,
        }
    }
}

// Route the generic visitor surface onto the stateful walk, so a shared
// traversal (a collector's `visit_function`) reaches the same evaluation.
impl HirVisitor for BodyFacts<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        self.evaluate(expr);
    }

    fn visit_block(&mut self, block: &HirBlock) {
        self.visit_block_stateful(block);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        self.visit_local_stateful(local);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        self.visit_statement_stateful(stmt);
    }
}

/// Whether an abstract interval is proven to fit a constant integer slot.
fn proven_fits(value: &KernelValueRange, slot: &KernelValueRange) -> bool {
    let (Some(slot_min), Some(slot_max)) = (constant(&slot.minimum), constant(&slot.maximum))
    else {
        return false;
    };
    let minimum = symbolic_bounds(&value.minimum);
    let maximum = symbolic_bounds(&value.maximum);
    minimum.minimum.is_some_and(|minimum| minimum >= slot_min)
        && maximum.maximum.is_some_and(|maximum| maximum <= slot_max)
}

fn witness_index_range_expr(index: IndexId, types: &TypeTable) -> Option<KernelRangeExpr> {
    match evaluate_index_dimension(index, types) {
        Ok(Some(value)) => Some(KernelRangeExpr::Constant(From::from(value))),
        Err(_) => None,
        Ok(None) => match types.get_index(index) {
            IndexExpr::Param(_) | IndexExpr::Runtime(_) => Some(KernelRangeExpr::Shape(index)),
            IndexExpr::Affine { base, offset } => {
                let base_expr = witness_index_range_expr(*base, types)?;
                if *offset < 0 {
                    let sub = (*offset).checked_neg()?;
                    Some(subtract(base_expr, KernelRangeExpr::Constant(sub)))
                } else {
                    Some(add(base_expr, KernelRangeExpr::Constant(*offset)))
                }
            }
            _ => None,
        },
    }
}

/// The constant range of an integer type: unsized `numerus` is the 64-bit
/// exact carrier, aliases resolve, and non-integer types have no range.
fn type_range(ty: TypeId, types: &TypeTable) -> Option<KernelValueRange> {
    let ty = numeric_scalar_type(ty, types);
    let width = match types.get(ty) {
        Type::Primitive(Primitive::Numerus) => NumericWidth::I64,
        Type::SizedNumeric(Primitive::Numerus, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width) => *width,
        Type::WitnessRangedInt { width, lo, hi, .. } => {
            if let (Some(minimum), Some(maximum)) = (
                witness_index_range_expr(*lo, types),
                witness_index_range_expr(*hi, types),
            ) {
                return Some(KernelValueRange { minimum, maximum });
            }
            *width
        }
        Type::RangedInt { lo, hi, .. } => {
            return Some(KernelValueRange {
                minimum: KernelRangeExpr::Constant(*lo),
                maximum: KernelRangeExpr::Constant(*hi),
            });
        }
        Type::Alias(_, target) => return type_range(*target, types),
        _ => return None,
    };
    let (minimum, maximum) = width.integer_range()?;
    Some(KernelValueRange {
        minimum: KernelRangeExpr::Constant(minimum),
        maximum: KernelRangeExpr::Constant(maximum),
    })
}

/// The storage cell of an integer type as `(width, constant slot range,
/// wrapping, saturating)`, through tensor-like element projection, refs, and
/// aliases. `None` for non-integer types and widths with no integer range
/// (floats, `d64`, `inf`).
fn integer_slot(
    ty: TypeId,
    types: &TypeTable,
) -> Option<(NumericWidth, KernelValueRange, bool, bool)> {
    let ty = numeric_scalar_type(ty, types);
    let (width, wrapping, saturating) = match types.get(ty) {
        Type::Primitive(Primitive::Numerus) => (NumericWidth::I64, false, false),
        Type::SizedNumeric(Primitive::Numerus, width) => (*width, false, false),
        Type::ModularWord(width) => (*width, true, false),
        Type::SaturatingWord(width) => (*width, false, true),
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => {
            return Some((
                *width,
                KernelValueRange {
                    minimum: KernelRangeExpr::Constant(*lo),
                    maximum: KernelRangeExpr::Constant(*hi),
                },
                matches!(policy, radix_types::IntPolicy::Wrapping),
                matches!(policy, radix_types::IntPolicy::Saturating),
            ));
        }
        Type::WitnessRangedInt { policy, width, .. } => (
            *width,
            matches!(policy, radix_types::IntPolicy::Wrapping),
            matches!(policy, radix_types::IntPolicy::Saturating),
        ),
        Type::Alias(_, target) => return integer_slot(*target, types),
        _ => return None,
    };
    let (minimum, maximum) = width.integer_range()?;
    Some((
        width,
        KernelValueRange {
            minimum: KernelRangeExpr::Constant(minimum),
            maximum: KernelRangeExpr::Constant(maximum),
        },
        wrapping,
        saturating,
    ))
}

/// The fixed integer carrier width in bits, excluding non-integer and unbounded formats.
fn integer_width_bits(width: NumericWidth) -> Option<u32> {
    width.int_bit_width().map(u32::from)
}

/// Whether a type is an integer value cell of any policy (exact, wrapping,
/// or saturating).
fn is_integer_value_type(ty: Option<TypeId>, types: &TypeTable) -> bool {
    ty.is_some_and(|ty| integer_slot(ty, types).is_some())
}

/// Whether a type is a whole numeric container (tensor, vector, matrix,
/// sparsa, list): a store into it is not a scalar store.
fn is_numeric_container(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Tensor(..)
        | Type::Vector(..)
        | Type::Matrix(..)
        | Type::Sparsa(..)
        | Type::Array(..)
        | Type::BoundedArray { .. } => true,
        Type::Alias(_, target) | Type::Ref(_, target) => is_numeric_container(*target, types),
        _ => false,
    }
}

/// Whether a slot can hold any proven sub-range without demanding its own
/// lane: unsized `int` (the 64-bit carrier) or a container of it. A
/// range-only value stored into such a slot stays range-only.
fn is_range_narrowable_type(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Primitive(Primitive::Numerus) => true,
        Type::Tensor(element, _)
        | Type::Vector(element, _)
        | Type::Matrix(element, _)
        | Type::Sparsa(element, _)
        | Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::Ref(_, element)
        | Type::Alias(_, element) => is_range_narrowable_type(*element, types),
        _ => false,
    }
}

/// Whether a unary operator on a wrapping word reduces at the word's own
/// width (`-` and `~`), so the result range is the word's range.
fn is_modular_unary(ty: Option<TypeId>, op: HirUnOp, types: &TypeTable) -> bool {
    ty.is_some_and(|ty| {
        matches!(
            (types.get(numeric_scalar_type(ty, types)), op),
            (Type::ModularWord(_), HirUnOp::Neg | HirUnOp::BitNot)
        )
    })
}

/// Whether a binary operator on a wrapping word reduces at the word's own
/// width, so the result range is the word's range: the arithmetic and
/// bitwise set.
fn is_modular_binary(ty: Option<TypeId>, op: HirBinOp, types: &TypeTable) -> bool {
    if !ty.is_some_and(|ty| {
        matches!(
            types.get(numeric_scalar_type(ty, types)),
            Type::ModularWord(_)
        )
    }) {
        return false;
    }
    matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr
    )
}

/// Whether the scalar type is a wrapping word, whatever the operator.
fn is_modular_type(ty: Option<TypeId>, types: &TypeTable) -> bool {
    ty.is_some_and(|ty| {
        matches!(
            types.get(numeric_scalar_type(ty, types)),
            Type::ModularWord(_)
        )
    })
}

/// The narrow-lane carrier of a wrapping word whose exact intermediates are
/// checked when an observer reads them. A wrapping word reduces once, at the
/// store; the exact value in between lives in the host's 64-bit intermediate
/// range, so an intermediate outside the word's own carrier needs
/// a 64-bit lane. A 64-bit word has no narrower carrier.
fn modular_carrier_bounds(ty: Option<TypeId>, types: &TypeTable) -> Option<(i128, i128)> {
    let ty = numeric_scalar_type(ty?, types);
    match types.get(ty) {
        Type::ModularWord(NumericWidth::I32) => Some((i128::from(i32::MIN), i128::from(i32::MAX))),
        Type::ModularWord(NumericWidth::U32) => Some((0, i128::from(u32::MAX))),
        Type::ModularWord(NumericWidth::I64 | NumericWidth::U64) => {
            Some((WIDE_INTEGER_MIN, WIDE_INTEGER_MAX))
        }
        _ => None,
    }
}

/// Whether a type is a tensor (through refs and aliases).
fn is_tensor_type(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Tensor(..) => true,
        Type::Alias(_, target) | Type::Ref(_, target) => is_tensor_type(*target, types),
        _ => false,
    }
}

/// Project elementwise numeric types before deriving lane ranges or policies.
/// Follows tensors, vectors, matrices, sparse tensors, refs, and aliases;
/// lists are not projected here. Keeping this in one place makes a `divisa`
/// divisor use its element range rather than an unknown aggregate range.
fn numeric_scalar_type(ty: TypeId, types: &TypeTable) -> TypeId {
    match types.get(ty) {
        Type::Alias(_, target) => numeric_scalar_type(*target, types),
        Type::Tensor(element, _)
        | Type::Vector(element, _)
        | Type::Matrix(element, _)
        | Type::Sparsa(element, _)
        | Type::Ref(_, element) => numeric_scalar_type(*element, types),
        _ => ty,
    }
}

/// The operators that read the exact value of their operands rather than
/// reducing homomorphically modulo a carrier: comparisons, division,
/// remainder, and right shift. One of these forces every modular
/// intermediate in its operand trees to fit the carrier.
fn is_non_homomorphic_observer(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::FuzzyEq
            | HirBinOp::FuzzyNotEq
            | HirBinOp::StrictEq
            | HirBinOp::StrictNotEq
            | HirBinOp::Lt
            | HirBinOp::LtEq
            | HirBinOp::Gt
            | HirBinOp::GtEq
            | HirBinOp::InRange
            | HirBinOp::Between
            | HirBinOp::NotInRange
            | HirBinOp::NotBetween
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::Shr
    )
}

/// The binary operators whose integer result is a new exact value whose
/// range must itself be checked.
fn is_integer_value_operator(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr
    )
}

/// Interval transfer for unary operators: `-` flips the interval, `~x` is
/// `-x - 1` (pure math, no width-dependent form), and `!` yields a bool with
/// no integer range.
fn unary_range(op: HirUnOp, value: AbstractRange) -> AbstractRange {
    let Some(value) = value.0 else {
        return AbstractRange::unknown();
    };
    match op {
        HirUnOp::Neg => AbstractRange(Some(KernelValueRange {
            minimum: negate(value.maximum),
            maximum: negate(value.minimum),
        })),
        HirUnOp::BitNot => AbstractRange(Some(KernelValueRange {
            minimum: subtract(negate(value.maximum), KernelRangeExpr::Constant(1)),
            maximum: subtract(negate(value.minimum), KernelRangeExpr::Constant(1)),
        })),
        HirUnOp::Not => AbstractRange::unknown(),
    }
}

/// Interval transfer for the modeled binary operators; unhandled forms or
/// missing input bounds return unknown. Division and ordinary remainder need
/// constant divisor endpoints excluding zero. A symbolic nonnegative extent
/// divisor also bounds remainder, with the zero guard checked separately.
/// Shifts require a singleton constant count in `0..127`. Bitwise AND uses a
/// nonnegative constant upper endpoint for the right operand; OR/XOR reuse
/// the interval only when the two abstract intervals compare equal.
fn binary_range(op: HirBinOp, lhs: AbstractRange, rhs: AbstractRange) -> AbstractRange {
    let (Some(lhs), Some(rhs)) = (lhs.0, rhs.0) else {
        return AbstractRange::unknown();
    };
    let result = match op {
        HirBinOp::Add => KernelValueRange {
            minimum: add(lhs.minimum, rhs.minimum),
            maximum: add(lhs.maximum, rhs.maximum),
        },
        HirBinOp::Sub => KernelValueRange {
            minimum: subtract(lhs.minimum, rhs.maximum),
            maximum: subtract(lhs.maximum, rhs.minimum),
        },
        HirBinOp::Mul => {
            // The product's endpoints lie among the four corner products.
            let values = [
                multiply(lhs.minimum.clone(), rhs.minimum.clone()),
                multiply(lhs.minimum, rhs.maximum.clone()),
                multiply(lhs.maximum.clone(), rhs.minimum),
                multiply(lhs.maximum, rhs.maximum),
            ];
            let [first, rest @ ..] = &values;
            KernelValueRange {
                minimum: rest.iter().cloned().fold(first.clone(), minimum),
                maximum: rest.iter().cloned().fold(first.clone(), maximum),
            }
        }
        // `/` and `⇒` share the floor-division shape: a right shift by a
        // constant n is division by 2ⁿ.
        HirBinOp::Div | HirBinOp::Shr => {
            let divisors = if op == HirBinOp::Shr {
                let Some(shift) =
                    constant(&rhs.minimum).filter(|shift| *shift >= 0 && *shift < 127)
                else {
                    return AbstractRange::unknown();
                };
                if constant(&rhs.maximum) != Some(shift) {
                    return AbstractRange::unknown();
                }
                let Ok(shift) = u32::try_from(shift) else {
                    return AbstractRange::unknown();
                };
                let factor = KernelRangeExpr::Constant(1_i128 << shift);
                [factor.clone(), factor.clone()]
            } else {
                let (Some(divisor_min), Some(divisor_max)) =
                    (constant(&rhs.minimum), constant(&rhs.maximum))
                else {
                    return AbstractRange::unknown();
                };
                if divisor_min <= 0 && divisor_max >= 0 {
                    return AbstractRange::unknown();
                }
                [
                    KernelRangeExpr::Constant(divisor_min),
                    KernelRangeExpr::Constant(divisor_max),
                ]
            };
            // Both divisor endpoints share a sign (checked above), so the
            // four endpoint quotients bound the floor-division result.
            let values = [
                floor_divide(lhs.minimum.clone(), divisors[0].clone()),
                floor_divide(lhs.minimum, divisors[1].clone()),
                floor_divide(lhs.maximum.clone(), divisors[0].clone()),
                floor_divide(lhs.maximum, divisors[1].clone()),
            ];
            let Some(values) = values.into_iter().collect::<Option<Vec<_>>>() else {
                return AbstractRange::unknown();
            };
            let mut values = values.into_iter();
            let Some(first) = values.next() else {
                return AbstractRange::unknown();
            };
            let (minimum_value, maximum_value) = values
                .fold((first.clone(), first), |(lo, hi), value| {
                    (minimum(lo, value.clone()), maximum(hi, value))
                });
            KernelValueRange {
                minimum: minimum_value,
                maximum: maximum_value,
            }
        }
        HirBinOp::Mod => {
            // A non-negative numerator over a symbolic extent divisor (a
            // captured `size` binding, a tensor axis) is bounded by the
            // extent: a floored remainder by `d > 0` lies in `[0, d - 1]`.
            // A zero divisor is a separate failure; it never yields a value.
            if (constant(&rhs.minimum).is_none() || constant(&rhs.maximum).is_none())
                && symbolic_bounds(&lhs.minimum)
                    .minimum
                    .is_some_and(|m| m >= 0)
                && symbolic_bounds(&rhs.minimum)
                    .minimum
                    .is_some_and(|m| m >= 0)
                && contains_shape(&rhs)
            {
                return AbstractRange(Some(KernelValueRange {
                    minimum: KernelRangeExpr::Constant(0),
                    maximum: subtract(rhs.maximum, KernelRangeExpr::Constant(1)),
                }));
            }
            let Some(divisor_min) = constant(&rhs.minimum) else {
                return AbstractRange::unknown();
            };
            let Some(divisor_max) = constant(&rhs.maximum) else {
                return AbstractRange::unknown();
            };
            if divisor_min <= 0 && divisor_max >= 0 {
                return AbstractRange::unknown();
            }
            let Some(bound) = divisor_min
                .checked_abs()
                .zip(divisor_max.checked_abs())
                .map(|(lo, hi)| lo.max(hi).saturating_sub(1))
            else {
                return AbstractRange::unknown();
            };
            if divisor_min > 0 {
                KernelValueRange {
                    minimum: KernelRangeExpr::Constant(0),
                    maximum: KernelRangeExpr::Constant(bound),
                }
            } else {
                KernelValueRange {
                    minimum: KernelRangeExpr::Constant(-bound),
                    maximum: KernelRangeExpr::Constant(0),
                }
            }
        }
        // `⇐` by a constant n is multiplication by 2ⁿ; any other count is
        // unmodelled.
        HirBinOp::Shl => {
            let Some(shift) = constant(&rhs.minimum).filter(|shift| *shift >= 0 && *shift < 127)
            else {
                return AbstractRange::unknown();
            };
            if constant(&rhs.maximum) != Some(shift) {
                return AbstractRange::unknown();
            }
            let Ok(shift) = u32::try_from(shift) else {
                return AbstractRange::unknown();
            };
            let factor = KernelRangeExpr::Constant(1_i128 << shift);
            let values = [
                multiply(lhs.minimum.clone(), factor.clone()),
                multiply(lhs.maximum.clone(), factor),
            ];
            let [first, rest @ ..] = &values;
            KernelValueRange {
                minimum: rest.iter().cloned().fold(first.clone(), minimum),
                maximum: rest.iter().cloned().fold(first.clone(), maximum),
            }
        }
        // `x ∧ mask` with a non-negative constant mask lies in [0, mask].
        HirBinOp::BitAnd => {
            let Some(mask) = constant(&rhs.maximum).filter(|mask| *mask >= 0) else {
                return AbstractRange::unknown();
            };
            KernelValueRange {
                minimum: KernelRangeExpr::Constant(0),
                maximum: KernelRangeExpr::Constant(mask),
            }
        }
        // This test compares intervals, not the identity of the operands;
        // no correlation between distinct source values is retained here.
        HirBinOp::BitOr | HirBinOp::BitXor if lhs == rhs => lhs,
        _ => return AbstractRange::unknown(),
    };
    AbstractRange(Some(result))
}

/// Smart-constructor arithmetic for range expressions: fold constants with
/// checked operations and drop identity elements. Equal values therefore
/// stay structurally equal, which the report's dedup and equality
/// comparisons rely on, and a constant that overflows `i128` stays symbolic
/// instead of silently wrapping into a wrong bound.
fn add(lhs: KernelRangeExpr, rhs: KernelRangeExpr) -> KernelRangeExpr {
    if let (Some(lhs), Some(rhs)) = (constant(&lhs), constant(&rhs))
        && let Some(value) = lhs.checked_add(rhs)
    {
        return KernelRangeExpr::Constant(value);
    }
    match (lhs, rhs) {
        (value, KernelRangeExpr::Constant(0)) | (KernelRangeExpr::Constant(0), value) => value,
        (lhs, rhs) => KernelRangeExpr::Add(Box::new(lhs), Box::new(rhs)),
    }
}

/// Subtraction with constant folding and a dropped zero subtrahend.
fn subtract(lhs: KernelRangeExpr, rhs: KernelRangeExpr) -> KernelRangeExpr {
    if let (Some(lhs), Some(rhs)) = (constant(&lhs), constant(&rhs))
        && let Some(value) = lhs.checked_sub(rhs)
    {
        return KernelRangeExpr::Constant(value);
    }
    match (lhs, rhs) {
        (value, KernelRangeExpr::Constant(0)) => value,
        (lhs, rhs) => KernelRangeExpr::Subtract(Box::new(lhs), Box::new(rhs)),
    }
}

/// Negation as `0 - value`, folded for constants.
fn negate(value: KernelRangeExpr) -> KernelRangeExpr {
    match constant(&value).and_then(i128::checked_neg) {
        Some(value) => KernelRangeExpr::Constant(value),
        None => subtract(KernelRangeExpr::Constant(0), value),
    }
}

/// Multiplication with constant folding and dropped zero/one factors.
fn multiply(lhs: KernelRangeExpr, rhs: KernelRangeExpr) -> KernelRangeExpr {
    if let (Some(lhs), Some(rhs)) = (constant(&lhs), constant(&rhs))
        && let Some(value) = lhs.checked_mul(rhs)
    {
        return KernelRangeExpr::Constant(value);
    }
    match (&lhs, &rhs) {
        (_, KernelRangeExpr::Constant(0)) | (KernelRangeExpr::Constant(0), _) => {
            KernelRangeExpr::Constant(0)
        }
        (_, KernelRangeExpr::Constant(1)) => lhs,
        (KernelRangeExpr::Constant(1), _) => rhs,
        _ => KernelRangeExpr::Multiply(Box::new(lhs), Box::new(rhs)),
    }
}

/// Division constructor: two constant operands fold with floor semantics,
/// yielding `None` for division by zero or quotient overflow. Otherwise the
/// expression stays symbolic; callers must establish divisor legality before
/// using it as a bound.
fn floor_divide(lhs: KernelRangeExpr, rhs: KernelRangeExpr) -> Option<KernelRangeExpr> {
    if let (Some(lhs), Some(rhs)) = (constant(&lhs), constant(&rhs)) {
        return checked_floor_quotient(lhs, rhs).map(KernelRangeExpr::Constant);
    }
    Some(KernelRangeExpr::FloorDivide(Box::new(lhs), Box::new(rhs)))
}

/// Faber integer division floors toward −∞; `None` on a zero divisor or an
/// `i128` overflow (`i128::MIN / -1`).
fn checked_floor_quotient(lhs: i128, rhs: i128) -> Option<i128> {
    let quotient = lhs.checked_div(rhs)?;
    let remainder = lhs.checked_rem(rhs)?;
    if remainder != 0 && (lhs < 0) != (rhs < 0) {
        quotient.checked_sub(1)
    } else {
        Some(quotient)
    }
}

/// The smaller of two endpoints; equal operands collapse to keep ranges
/// canonical.
fn minimum(lhs: KernelRangeExpr, rhs: KernelRangeExpr) -> KernelRangeExpr {
    match (constant(&lhs), constant(&rhs)) {
        (Some(lhs), Some(rhs)) => KernelRangeExpr::Constant(lhs.min(rhs)),
        _ if lhs == rhs => lhs,
        _ => KernelRangeExpr::Minimum(Box::new(lhs), Box::new(rhs)),
    }
}

/// The larger of two endpoints; equal operands collapse to keep ranges
/// canonical.
fn maximum(lhs: KernelRangeExpr, rhs: KernelRangeExpr) -> KernelRangeExpr {
    match (constant(&lhs), constant(&rhs)) {
        (Some(lhs), Some(rhs)) => KernelRangeExpr::Constant(lhs.max(rhs)),
        _ if lhs == rhs => lhs,
        _ => KernelRangeExpr::Maximum(Box::new(lhs), Box::new(rhs)),
    }
}

/// The exact value of a fully constant endpoint; `None` on any symbolic
/// term or an `i128` overflow during folding.
fn constant(expr: &KernelRangeExpr) -> Option<i128> {
    match expr {
        KernelRangeExpr::Constant(value) => Some(*value),
        KernelRangeExpr::Shape(_) | KernelRangeExpr::Parameter(_) => None,
        KernelRangeExpr::Add(lhs, rhs) => constant(lhs)?.checked_add(constant(rhs)?),
        KernelRangeExpr::Subtract(lhs, rhs) => constant(lhs)?.checked_sub(constant(rhs)?),
        KernelRangeExpr::Multiply(lhs, rhs) => constant(lhs)?.checked_mul(constant(rhs)?),
        KernelRangeExpr::FloorDivide(lhs, rhs) => {
            checked_floor_quotient(constant(lhs)?, constant(rhs)?)
        }
        KernelRangeExpr::Minimum(lhs, rhs) => Some(constant(lhs)?.min(constant(rhs)?)),
        KernelRangeExpr::Maximum(lhs, rhs) => Some(constant(lhs)?.max(constant(rhs)?)),
    }
}

/// Whether either endpoint mentions a symbolic term — an axis extent or a
/// kernel parameter. Only such a range can be bounded at launch time, which
/// is what turns a refusal into an extent condition.
fn contains_shape(range: &KernelValueRange) -> bool {
    fn visit(expr: &KernelRangeExpr) -> bool {
        match expr {
            KernelRangeExpr::Shape(_) | KernelRangeExpr::Parameter(_) => true,
            KernelRangeExpr::Constant(_) => false,
            KernelRangeExpr::Add(lhs, rhs)
            | KernelRangeExpr::Subtract(lhs, rhs)
            | KernelRangeExpr::Multiply(lhs, rhs)
            | KernelRangeExpr::FloorDivide(lhs, rhs)
            | KernelRangeExpr::Minimum(lhs, rhs)
            | KernelRangeExpr::Maximum(lhs, rhs) => visit(lhs) || visit(rhs),
        }
    }
    visit(&range.minimum) || visit(&range.maximum)
}

/// Join at a control-flow merge: the convex hull of both sides. A binding
/// that exists only on one side keeps that side's range (it was defined
/// inside the branch); a binding whose range is unknown on either side
/// becomes unknown.
fn merge_ranges(
    before: &FxHashMap<DefId, AbstractRange>,
    after: FxHashMap<DefId, AbstractRange>,
) -> FxHashMap<DefId, AbstractRange> {
    let mut merged = before.clone();
    for (def_id, next) in after {
        let Some(previous) = before.get(&def_id).cloned() else {
            merged.insert(def_id, next);
            continue;
        };
        let (Some(previous), Some(next)) = (previous.0, next.0) else {
            merged.insert(def_id, AbstractRange::unknown());
            continue;
        };
        merged.insert(
            def_id,
            AbstractRange(Some(KernelValueRange {
                minimum: minimum(previous.minimum, next.minimum),
                maximum: maximum(previous.maximum, next.maximum),
            })),
        );
    }
    merged
}

/// The hull of several ranges; an empty slice or any unknown input makes
/// the result unknown. This does not represent an unreachable/empty interval.
fn merge_abstract_ranges(ranges: &[AbstractRange]) -> AbstractRange {
    let Some(mut ranges) = ranges
        .iter()
        .map(|range| range.0.clone())
        .collect::<Option<Vec<_>>>()
    else {
        return AbstractRange::unknown();
    };
    let Some(mut merged) = ranges.pop() else {
        return AbstractRange::unknown();
    };
    for range in ranges {
        merged.minimum = minimum(merged.minimum, range.minimum);
        merged.maximum = maximum(merged.maximum, range.maximum);
    }
    AbstractRange(Some(merged))
}

/// Collect every local/parameter binding directly mutated inside a loop
/// condition or body (assignments, conversion-assignments, `↑`/`↓`, and
/// `mut` call arguments).
fn mutated_bindings_in_loop(cond: Option<&HirExpression>, body: &HirBlock) -> FxHashSet<DefId> {
    struct MutatedCollector {
        defs: FxHashSet<DefId>,
    }

    impl MutatedCollector {
        fn record_target(&mut self, target: &HirExpression) {
            let mut expr = target;
            while let HirExpressionKind::NonNull(inner, _) = &expr.kind {
                expr = inner;
            }
            if let HirExpressionKind::Path(def_id) = expr.kind {
                self.defs.insert(def_id);
            }
        }
    }

    impl HirVisitor for MutatedCollector {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::IncDec(inc_dec) = &stmt.kind {
                self.record_target(&inc_dec.target);
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Assign(target, _)
                | HirExpressionKind::ConversioAssign { target, .. } => {
                    self.record_target(target);
                }
                HirExpressionKind::Call(_, _, args, _)
                | HirExpressionKind::MethodCall(_, _, _, args, _) => {
                    for arg in args {
                        if arg.marker == Some(HirArgMarker::Mut) {
                            self.record_target(&arg.expr);
                        }
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let mut collector = MutatedCollector {
        defs: FxHashSet::default(),
    };
    if let Some(cond) = cond {
        collector.visit_expr(cond);
    }
    collector.visit_block(body);
    collector.defs
}

/// A loop may execute any number of times. Preserve incoming facts for any
/// binding not mutated by the loop, and keep mutated bindings only when the
/// body leaves them unchanged; one-iteration propagation is not a proof for a
/// backedge.
fn merge_loop_ranges(
    before: FxHashMap<DefId, AbstractRange>,
    after: &FxHashMap<DefId, AbstractRange>,
    mutated: &FxHashSet<DefId>,
) -> FxHashMap<DefId, AbstractRange> {
    before
        .into_iter()
        .map(|(def_id, original)| {
            let merged = if !mutated.contains(&def_id) || after.get(&def_id) == Some(&original) {
                original
            } else {
                AbstractRange::unknown()
            };
            (def_id, merged)
        })
        .collect()
}

/// Concrete bounds for one symbolic endpoint. `None` means that side has
/// no known bound, not zero. Arithmetic normally propagates missing bounds;
/// the asymmetric `min`/`max` rules can retain a bound from just one operand.
#[derive(Debug, Clone, Copy)]
struct SymbolicBounds {
    /// Least value the endpoint can take, if bounded.
    minimum: Option<i128>,
    /// Greatest value the endpoint can take, if bounded.
    maximum: Option<i128>,
}

/// Sound concrete bounds for one endpoint. Constants fold first; an axis
/// extent is `[0, ∞)`; arithmetic combines endpoint bounds with checked
/// operations, where an overflow is a missing bound and never a wrong one; a
/// product needs a constant factor or all four corner products known;
/// `min`/`max` combine with the asymmetric lattice rules below; division
/// needs a constant non-zero divisor.
fn symbolic_bounds(expr: &KernelRangeExpr) -> SymbolicBounds {
    if let Some(value) = constant(expr) {
        return SymbolicBounds {
            minimum: Some(value),
            maximum: Some(value),
        };
    }
    match expr {
        KernelRangeExpr::Constant(value) => SymbolicBounds {
            minimum: Some(*value),
            maximum: Some(*value),
        },
        KernelRangeExpr::Shape(_) => SymbolicBounds {
            minimum: Some(0),
            maximum: None,
        },
        KernelRangeExpr::Parameter(_) => SymbolicBounds {
            minimum: None,
            maximum: None,
        },
        KernelRangeExpr::Add(lhs, rhs) => {
            let lhs = symbolic_bounds(lhs);
            let rhs = symbolic_bounds(rhs);
            SymbolicBounds {
                minimum: checked_binary(lhs.minimum, rhs.minimum, i128::checked_add),
                maximum: checked_binary(lhs.maximum, rhs.maximum, i128::checked_add),
            }
        }
        KernelRangeExpr::Subtract(lhs, rhs) => {
            let lhs = symbolic_bounds(lhs);
            let rhs = symbolic_bounds(rhs);
            SymbolicBounds {
                minimum: checked_binary(lhs.minimum, rhs.maximum, i128::checked_sub),
                maximum: checked_binary(lhs.maximum, rhs.minimum, i128::checked_sub),
            }
        }
        KernelRangeExpr::Multiply(lhs, rhs) => {
            let lhs_constant = constant(lhs);
            let rhs_constant = constant(rhs);
            match (lhs_constant, rhs_constant) {
                (Some(value), None) => scale_bounds(symbolic_bounds(rhs), value),
                (None, Some(value)) => scale_bounds(symbolic_bounds(lhs), value),
                _ => {
                    let lhs = symbolic_bounds(lhs);
                    let rhs = symbolic_bounds(rhs);
                    let values = [
                        checked_binary(lhs.minimum, rhs.minimum, i128::checked_mul),
                        checked_binary(lhs.minimum, rhs.maximum, i128::checked_mul),
                        checked_binary(lhs.maximum, rhs.minimum, i128::checked_mul),
                        checked_binary(lhs.maximum, rhs.maximum, i128::checked_mul),
                    ];
                    let known: Vec<i128> = values.into_iter().flatten().collect();
                    if known.len() == 4 {
                        bounds_of_values(&known)
                    } else {
                        SymbolicBounds {
                            minimum: None,
                            maximum: None,
                        }
                    }
                }
            }
        }
        KernelRangeExpr::FloorDivide(lhs, rhs) => {
            let Some(divisor) = constant(rhs).filter(|divisor| *divisor != 0) else {
                return SymbolicBounds {
                    minimum: None,
                    maximum: None,
                };
            };
            let numerator = symbolic_bounds(lhs);
            if divisor > 0 {
                SymbolicBounds {
                    minimum: numerator
                        .minimum
                        .and_then(|value| checked_floor_quotient(value, divisor)),
                    maximum: numerator
                        .maximum
                        .and_then(|value| checked_floor_quotient(value, divisor)),
                }
            } else {
                SymbolicBounds {
                    minimum: numerator
                        .maximum
                        .and_then(|value| checked_floor_quotient(value, divisor)),
                    maximum: numerator
                        .minimum
                        .and_then(|value| checked_floor_quotient(value, divisor)),
                }
            }
        }
        KernelRangeExpr::Minimum(lhs, rhs) => {
            let lhs = symbolic_bounds(lhs);
            let rhs = symbolic_bounds(rhs);
            SymbolicBounds {
                minimum: checked_min_lower(lhs.minimum, rhs.minimum),
                maximum: checked_min_upper(lhs.maximum, rhs.maximum),
            }
        }
        KernelRangeExpr::Maximum(lhs, rhs) => {
            let lhs = symbolic_bounds(lhs);
            let rhs = symbolic_bounds(rhs);
            SymbolicBounds {
                minimum: checked_max_lower(lhs.minimum, rhs.minimum),
                maximum: checked_max_upper(lhs.maximum, rhs.maximum),
            }
        }
    }
}

/// Apply `operation` when both bounds exist, propagating a missing one.
fn checked_binary(
    lhs: Option<i128>,
    rhs: Option<i128>,
    operation: fn(i128, i128) -> Option<i128>,
) -> Option<i128> {
    operation(lhs?, rhs?)
}

/// Scale bounds by a constant factor, swapping the endpoints for a negative
/// factor.
fn scale_bounds(bounds: SymbolicBounds, scale: i128) -> SymbolicBounds {
    if scale >= 0 {
        SymbolicBounds {
            minimum: bounds.minimum.and_then(|value| value.checked_mul(scale)),
            maximum: bounds.maximum.and_then(|value| value.checked_mul(scale)),
        }
    } else {
        SymbolicBounds {
            minimum: bounds.maximum.and_then(|value| value.checked_mul(scale)),
            maximum: bounds.minimum.and_then(|value| value.checked_mul(scale)),
        }
    }
}

/// Tightest bounds over a nonempty slice of known corner values. The caller
/// supplies four products; an empty slice would retain the initial inverted
/// sentinel `[i128::MAX, i128::MIN]`, not an unknown range.
fn bounds_of_values(values: &[i128]) -> SymbolicBounds {
    let (minimum, maximum) = values
        .iter()
        .copied()
        .fold((i128::MAX, i128::MIN), |(minimum, maximum), value| {
            (minimum.min(value), maximum.max(value))
        });
    SymbolicBounds {
        minimum: Some(minimum),
        maximum: Some(maximum),
    }
}

/// `min`'s lower bound needs both lower bounds.
fn checked_min_lower(lhs: Option<i128>, rhs: Option<i128>) -> Option<i128> {
    match (lhs, rhs) {
        (Some(lhs), Some(rhs)) => Some(lhs.min(rhs)),
        _ => None,
    }
}

/// `min`'s upper bound is known when either upper bound is: the smaller of
/// the two is at most that one.
fn checked_min_upper(lhs: Option<i128>, rhs: Option<i128>) -> Option<i128> {
    match (lhs, rhs) {
        (Some(lhs), Some(rhs)) => Some(lhs.min(rhs)),
        (Some(value), None) | (None, Some(value)) => Some(value),
        (None, None) => None,
    }
}

/// `max`'s lower bound is known when either lower bound is.
fn checked_max_lower(lhs: Option<i128>, rhs: Option<i128>) -> Option<i128> {
    match (lhs, rhs) {
        (Some(lhs), Some(rhs)) => Some(lhs.max(rhs)),
        (Some(lhs), None) | (None, Some(lhs)) => Some(lhs),
        (None, None) => None,
    }
}

/// `max`'s upper bound needs both upper bounds.
fn checked_max_upper(lhs: Option<i128>, rhs: Option<i128>) -> Option<i128> {
    match (lhs, rhs) {
        (Some(lhs), Some(rhs)) => Some(lhs.max(rhs)),
        _ => None,
    }
}

/// Whether a symbolic range could still fit `[slot_min, slot_max]`: no
/// known lower bound sits above the slot's top, and no known upper bound
/// sits below its floor. The store check uses this to choose between a
/// launch condition and a certain refusal.
fn could_fit_between(
    minimum: SymbolicBounds,
    maximum: SymbolicBounds,
    slot_min: i128,
    slot_max: i128,
) -> bool {
    minimum.minimum.is_none_or(|minimum| minimum <= slot_max)
        && maximum.maximum.is_none_or(|maximum| maximum >= slot_min)
}

/// Whether a range is proven entirely positive or entirely negative, so it
/// cannot be a zero divisor.
fn excludes_zero(range: &AbstractRange) -> bool {
    let Some(range) = &range.0 else {
        return false;
    };
    let minimum = symbolic_bounds(&range.minimum);
    let maximum = symbolic_bounds(&range.maximum);
    minimum.minimum.is_some_and(|minimum| minimum > 0)
        || maximum.maximum.is_some_and(|maximum| maximum < 0)
}

/// Whether a range's minimum is at least zero (a legal shift count).
fn proves_nonnegative(range: &AbstractRange) -> bool {
    range
        .0
        .as_ref()
        .and_then(|range| symbolic_bounds(&range.minimum).minimum)
        .is_some_and(|minimum| minimum >= 0)
}

/// Mirror a comparison so the path variable sits on the left.
fn reverse_comparison(op: HirBinOp) -> HirBinOp {
    match op {
        HirBinOp::Lt => HirBinOp::Gt,
        HirBinOp::Gt => HirBinOp::Lt,
        HirBinOp::LtEq => HirBinOp::GtEq,
        HirBinOp::GtEq => HirBinOp::LtEq,
        other => other,
    }
}

/// Narrow `current` by `var <op> bound` under `truth` (`<`, `≤`, and their
/// negations), using the appropriate endpoint of `bound`'s interval. `None`
/// means that the operator is not an ordering comparison.
fn refine_interval(
    op: HirBinOp,
    current: KernelValueRange,
    bound: &KernelValueRange,
    truth: bool,
) -> Option<KernelValueRange> {
    let range = match (op, truth) {
        (HirBinOp::Lt, true) | (HirBinOp::GtEq, false) => KernelValueRange {
            minimum: current.minimum,
            maximum: minimum(
                current.maximum,
                subtract(bound.maximum.clone(), KernelRangeExpr::Constant(1)),
            ),
        },
        (HirBinOp::Lt, false) | (HirBinOp::GtEq, true) => KernelValueRange {
            minimum: maximum(current.minimum, bound.minimum.clone()),
            maximum: current.maximum,
        },
        (HirBinOp::LtEq, true) | (HirBinOp::Gt, false) => KernelValueRange {
            minimum: current.minimum,
            maximum: minimum(current.maximum, bound.maximum.clone()),
        },
        (HirBinOp::LtEq, false) | (HirBinOp::Gt, true) => KernelValueRange {
            minimum: maximum(
                current.minimum,
                add(bound.minimum.clone(), KernelRangeExpr::Constant(1)),
            ),
            maximum: current.maximum,
        },
        (HirBinOp::Eq | HirBinOp::StrictEq, true)
        | (HirBinOp::NotEq | HirBinOp::StrictNotEq, false) => KernelValueRange {
            minimum: maximum(current.minimum, bound.minimum.clone()),
            maximum: minimum(current.maximum, bound.maximum.clone()),
        },
        _ => return None,
    };
    if constant(&range.minimum)
        .zip(constant(&range.maximum))
        .is_some_and(|(min, max)| min > max)
    {
        None
    } else {
        Some(range)
    }
}

/// Whether a block unconditionally diverges (`redde`, `iace`, `mori`, or branching
/// where every arm diverges), so a false guard `si cond { throw ... }` propagates.
fn block_always_diverges(block: &HirBlock) -> bool {
    if block.expr.as_deref().is_some_and(expr_always_diverges) {
        return true;
    }
    block.statements.iter().any(|stmt| match &stmt.kind {
        HirStatementKind::Redde(_)
        | HirStatementKind::ReddeFilum(_)
        | HirStatementKind::ReduceNext(_)
        | HirStatementKind::ReduceStop
        | HirStatementKind::Siste => true,
        HirStatementKind::Expr(expr) => expr_always_diverges(expr),
        _ => false,
    })
}

fn expr_always_diverges(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Throw(_) | HirExpressionKind::Panic(_) => true,
        HirExpressionKind::Block(block) => block_always_diverges(block),
        HirExpressionKind::Si {
            then_block,
            else_block: Some(else_block),
            ..
        } => block_always_diverges(then_block) && block_always_diverges(else_block),
        _ => false,
    }
}

fn is_prelaunch_scalar_param_ty(types: &TypeTable, mut ty: TypeId) -> bool {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(
                Primitive::Numerus
                | Primitive::Fractus
                | Primitive::Bivalens
                | Primitive::Textus
                | Primitive::Vacuum,
            )
            | Type::SizedNumeric(..)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::Enum(_) => return true,
            _ => return false,
        }
    }
}

fn single_prelaunch_error_expr(block: &HirBlock) -> Option<&HirExpression> {
    if block.expr.is_none()
        && let [stmt] = block.statements.as_slice()
        && let HirStatementKind::Expr(expr) = &stmt.kind
        && let HirExpressionKind::Throw(inner) | HirExpressionKind::Panic(inner) = &expr.kind
    {
        return Some(inner);
    }
    None
}

fn expr_contains_shape(expr: &KernelRangeExpr, target: IndexId) -> bool {
    match expr {
        KernelRangeExpr::Shape(id) => *id == target,
        KernelRangeExpr::Constant(_) | KernelRangeExpr::Parameter(_) => false,
        KernelRangeExpr::Add(l, r)
        | KernelRangeExpr::Subtract(l, r)
        | KernelRangeExpr::Multiply(l, r)
        | KernelRangeExpr::FloorDivide(l, r)
        | KernelRangeExpr::Minimum(l, r)
        | KernelRangeExpr::Maximum(l, r) => {
            expr_contains_shape(l, target) || expr_contains_shape(r, target)
        }
    }
}

fn extract_shape(expr: &KernelRangeExpr) -> Option<IndexId> {
    match expr {
        KernelRangeExpr::Shape(dim) => Some(*dim),
        KernelRangeExpr::Minimum(lhs, rhs) => extract_shape(lhs).or_else(|| extract_shape(rhs)),
        _ => None,
    }
}

/// The per-axis index expressions of a tensor-like type, empty for
/// non-tensors and for an unspecified shape.
fn shape_dimensions(ty: TypeId, types: &TypeTable) -> Vec<IndexId> {
    let shape = match types.get(ty) {
        Type::Tensor(_, shape)
        | Type::Vector(_, shape)
        | Type::Matrix(_, shape)
        | Type::Sparsa(_, shape) => *shape,
        Type::Alias(_, target) | Type::Ref(_, target) => {
            return shape_dimensions(*target, types);
        }
        _ => return Vec::new(),
    };
    match types.get_index(shape) {
        IndexExpr::Tuple(dimensions) => dimensions.clone(),
        IndexExpr::Unspecified => Vec::new(),
        _ => vec![shape],
    }
}

/// The `[0, extent - 1]` coordinate range of one axis: constant for a known
/// extent, symbolic in the extent for an unknown one, and unknown for a zero
/// extent or an unevaluable one.
fn coordinate_range(dimension: IndexId, types: &TypeTable) -> AbstractRange {
    match evaluate_index_dimension(dimension, types) {
        Ok(Some(extent)) if extent > 0 => AbstractRange(Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(0),
            maximum: KernelRangeExpr::Constant(i128::from(extent - 1)),
        })),
        Ok(Some(0)) | Err(_) => AbstractRange::unknown(),
        _ => AbstractRange(Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(0),
            maximum: subtract(
                KernelRangeExpr::Shape(dimension),
                KernelRangeExpr::Constant(1),
            ),
        })),
    }
}

/// The element type of a container type, through refs and aliases.
fn tensor_element(ty: TypeId, types: &TypeTable) -> Option<TypeId> {
    match types.get(ty) {
        Type::Tensor(element, _)
        | Type::Vector(element, _)
        | Type::Matrix(element, _)
        | Type::Sparsa(element, _)
        | Type::Array(element)
        | Type::BoundedArray { element, .. } => Some(*element),
        Type::Ref(_, target) | Type::Alias(_, target) => tensor_element(*target, types),
        _ => None,
    }
}

/// Order-preserving dedup: requirement rows and failures compare by value,
/// and the report keeps first-seen order.
fn dedupe<T: Clone + PartialEq>(values: Vec<T>) -> Vec<T> {
    values.into_iter().fold(Vec::new(), |mut out, value| {
        if !out.contains(&value) {
            out.push(value);
        }
        out
    })
}

/// Struct and enum member types of the module, so width recording can see
/// through named types without re-reading the HIR items.
#[derive(Debug, Default)]
struct TypeFacts {
    /// Member types per definition: a struct's fields, or an enum's common
    /// fields followed by every variant's.
    fields: FxHashMap<DefId, Vec<TypeId>>,
}

impl TypeFacts {
    /// Collect the member types of every struct and enum item.
    fn from_hir(hir: &radix_hir::HirModule) -> Self {
        let mut facts = Self::default();
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Struct(strukt) => {
                    facts.fields.insert(
                        item.def_id,
                        strukt.fields.iter().map(|field| field.ty).collect(),
                    );
                }
                HirItemKind::Enum(enumeration) => {
                    facts.fields.insert(
                        item.def_id,
                        enumeration
                            .commune_fields
                            .iter()
                            .chain(
                                enumeration
                                    .variants
                                    .iter()
                                    .flat_map(|variant| variant.fields.iter()),
                            )
                            .map(|field| field.ty)
                            .collect(),
                    );
                }
                _ => {}
            }
        }
        facts
    }
}

#[cfg(test)]
#[path = "kernel_requirements_prefix_test.rs"]
mod prelaunch_prefix_tests;
