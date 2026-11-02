//! Target-neutral analyzed application contract.
//!
//! One coherent snapshot owns every compiler fact an application-lane HIR
//! consumer may rely on. Consumers must not mix HIR, types, resolver, effects,
//! or identity tables from different analysis runs: the [`AnalysisStamp`]
//! each snapshot carries is the proof that its fields share one run, and
//! `require_stamp` is the check that enforces it for borrowed subrecords.
//!
//! Ownership: completing the derived fact families at construction — function
//! facts, qualified identities, resolved uses, and the borrow-provenance
//! reduction over the run's region facts — and refusing to build from
//! incomplete or error-carrying parts. The analyses that produce the inputs
//! live in the pass registry; the consumers live in other crates.
//!
//! Boundary: [`AnalyzedApplicationParts`] arrives from the semantic pipeline
//! and leaves either as borrowed [`AnalyzedModuleApplicationView`] rows for
//! MIR lowering, as owned [`AnalyzedApplicationDriverFields`] embedded in the
//! driver's `AnalyzedModule`, or reconstituted from a persisted FHIR artifact
//! via [`AnalysisStamp::from_persisted`]. Target-local support decisions
//! leave separately through [`TargetQualification`].
//!
//! Failure policy: [`AnalyzedApplication::build`] fails closed — an error
//! constructs no snapshot — and everything here is data assembly: no
//! diagnostics are emitted, no files or tools are touched.

use crate::access_facts::AccessFactTable;
use crate::function_facts::{FunctionFactTable, analyze_function_facts};
use crate::qualified_identity::{QualifiedIdentityTable, build_qualified_identities};
use crate::resolved_use::{ResolvedUseIndex, analyze_resolved_uses};
use crate::{AnnotationContractMetadata, RadixLaneMetadata, Resolver, SemanticError, TypeTable};
use radix_hir::{HirModule, LibraryRegistry};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Package-local import identity facts for user-code cross-module calls.
///
/// Supplied by package-aware callers (the CLI compile path, package harnesses)
/// so MIR lowering can resolve user-code provider imports to their canonical
/// `(product, module_path, item)` identities instead of raw import spellings,
/// which carry no meaning across a module boundary. `None` keeps the legacy
/// provider routing: raw import spelling + interner indices.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PackageImportIdentities {
    /// Package identity: the manifest's `package.name`, or the fallback
    /// derived from the package root directory name.
    pub product: String,
    /// This file's canonical module segments (frontmatter `group`, else the
    /// source-root-relative path with `.fab`/`main.fab`/`mod.fab`
    /// normalization) — mirrors `radix_program::modules::module_segments_for_file`.
    pub module_segments: Vec<String>,
    /// Resolved target module segments per import binding
    /// (`binding → target file's canonical module segments`) for local sibling
    /// imports — mirrors `radix_program::import_graph::resolve_import` plus the
    /// same segment normalization.
    pub imports: BTreeMap<String, Vec<String>>,
    /// Body-bearing file interface per import binding, for imports whose
    /// target exports at least one device function. Recorded by the same
    /// package-identity pass that fills `imports` and read by the MIR
    /// provider-route seam. Per-unit by construction: the map rides this
    /// value through the driver's `ModuleCompileRequest` into its analyzed
    /// application and dies with it, so an interface resolved for one unit
    /// can never serve another package's or module's unit.
    pub device_interfaces: BTreeMap<String, crate::file_interface::FileInterface>,
}

/// Borrowed view of the HIR v1 analyzed-application contract consumed by MIR
/// lowering.
///
/// Every reference must come from one analyzed application; the stamp lets a
/// consumer verify that with the snapshot's `require_stamp`. The view adds no
/// facts of its own — package identities, shape obligations, CLI programs,
/// and display tokens ride along because lowering needs them and must not
/// re-derive any of them from HIR.
#[derive(Clone, Copy)]
pub struct AnalyzedModuleApplicationView<'a> {
    /// Coherence stamp of the owning snapshot.
    pub stamp: AnalysisStamp,
    /// The unit's lowered, typechecked HIR.
    pub hir: &'a HirModule,
    /// The run's semantic type arena; `TypeId` values in the other fields are
    /// valid only against this table.
    pub types: &'a TypeTable,
    /// Runtime shape relations retained after typechecking for boundary
    /// checks during lowering.
    pub shape_obligations: &'a crate::shape_obligations::ShapeObligationTable,
    /// Per-target device requirements inferred from this same typed-HIR run.
    pub kernel_requirements: &'a crate::passes::kernel_requirements::KernelRequirementsReport,
    pub kernel_eligibility: &'a crate::passes::kernel_eligibility::KernelEligibilityReport,
    pub tensor_edge_policies: &'a radix_hir::TensorEdgePolicyTable,
    /// Definition identities for names resolved before lowering.
    pub resolver: &'a Resolver,
    /// Annotation-contract schemas and span-keyed validated applications.
    pub annotation_contracts: &'a AnnotationContractMetadata,
    /// Import identities known to this unit.
    pub libraries: &'a LibraryRegistry,
    /// Effect, capture, and call-graph facts per function.
    pub function_facts: &'a FunctionFactTable,
    /// Resolved use sites per definition and import.
    pub resolved_uses: &'a ResolvedUseIndex,
    /// Portable import/export identities.
    pub qualified_identities: &'a QualifiedIdentityTable,
    /// Package import identities when a package-aware caller supplied them;
    /// `None` selects legacy provider routing by raw spelling.
    pub package_import_identities: Option<&'a PackageImportIdentities>,
    /// Borrow provenance summary per function, reduced from this run's
    /// region facts.
    pub provenance: &'a crate::capability::FunctionProvenanceTable,
    /// Lane metadata for AIR/MIR items.
    pub radix_lanes: &'a RadixLaneMetadata,
    /// Device vector builtins referenced by the unit, with their definition
    /// ids.
    pub gpu_builtins: &'a [(radix_hir::DefId, radix_types::MirKernelBuiltin)],
    /// The parsed CLI surface, when the unit is a CLI entry program.
    pub cli_program: Option<&'a crate::cli::CliProgram>,
    /// Locale display words used when rendering runtime values.
    pub display_tokens: &'a radix_runtime_contract::display_tokens::DisplayTokens,
    /// The interner every symbol in the other fields belongs to.
    pub interner: &'a radix_lexer::Interner,
}

/// Monotonic stamp proving fields of an [`AnalyzedApplication`] share one run.
///
/// Stamps are process-wide and never reused: fresh stamps are allocated
/// starting at 1, so 0 can serve as an "assembled without an analyzed
/// application" sentinel, and persisted artifacts reconstruct their original
/// stamp through [`AnalysisStamp::from_persisted`] without claiming to be a
/// new analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AnalysisStamp(u64);

impl AnalysisStamp {
    /// Allocate the next monotonic stamp for a freshly analyzed unit.
    /// Private on purpose: only [`AnalyzedApplication::build`] mints fresh
    /// stamps, keeping every other construction path visibly persisted or
    /// synthetic.
    fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }

    /// Construct a stamp from a previously persisted value (artifact loader).
    ///
    /// The caller is responsible for the value actually identifying one
    /// coherent run; nothing here re-validates that, which is exactly the
    /// artifact loader's contract.
    #[must_use]
    pub fn from_persisted(stamp: u64) -> Self {
        Self(stamp)
    }

    /// The underlying counter value, for persisting alongside a snapshot.
    #[must_use]
    pub fn get(self) -> u64 {
        self.0
    }
}

/// Incomplete or mixed-snapshot construction failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnalyzedApplicationError {
    /// Required HIR is missing (hard semantic failure).
    AbsentHir,
    /// Function facts were not produced for the function identified by
    /// `def_id`; `build` derives them itself, so this indicates the HIR
    /// declares a function the fact walk could not see.
    IncompleteFunctionFacts { def_id: radix_hir::DefId },
    /// Caller attempted to mix fields from different analysis stamps:
    /// `expected` is the snapshot's stamp, `found` the borrowed record's.
    StampMismatch { expected: u64, found: u64 },
    /// Required fact family named by `family` is absent from the snapshot.
    AbsentRequiredFacts { family: &'static str },
    /// A borrow-returning function's provenance summary could not be tied to
    /// the region engine's facts for the function identified by `def_id`.
    IncoherentProvenance { def_id: radix_hir::DefId },
    /// `parts.semantic_diagnostics` contains one or more hard (fatal)
    /// entries; `count` is how many.
    HardSemanticErrors { count: usize },
}

impl std::fmt::Display for AnalyzedApplicationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AbsentHir => write!(f, "analyzed application requires lowered HIR"),
            Self::IncompleteFunctionFacts { def_id } => {
                write!(f, "missing function facts for DefId({})", def_id.0)
            }
            Self::StampMismatch { expected, found } => {
                write!(
                    f,
                    "analysis stamp mismatch: expected {expected}, found {found}"
                )
            }
            Self::AbsentRequiredFacts { family } => {
                write!(f, "analyzed application missing required facts: {family}")
            }
            Self::IncoherentProvenance { def_id } => {
                write!(f, "incoherent borrow provenance for DefId({})", def_id.0)
            }
            Self::HardSemanticErrors { count } => {
                write!(
                    f,
                    "analyzed application contains {count} hard semantic error(s)"
                )
            }
        }
    }
}

impl std::error::Error for AnalyzedApplicationError {}

/// Inputs produced by the semantic pipeline, including its one fact-table
/// handoff.
pub struct AnalyzedApplicationParts {
    /// The unit's lowered HIR; required.
    pub hir: HirModule,
    /// The run's shared type arena.
    pub types: TypeTable,
    /// Definition identities for pre-lowering names.
    pub resolver: Resolver,
    /// Annotation-contract schemas and validated applications.
    pub annotation_contracts: AnnotationContractMetadata,
    /// Import identities known to the unit.
    pub libraries: LibraryRegistry,
    /// Lane metadata for AIR/MIR items.
    pub radix_lanes: RadixLaneMetadata,
    /// Device vector builtins referenced by the unit.
    pub gpu_builtins: Vec<(radix_hir::DefId, radix_types::MirKernelBuiltin)>,
    /// Resolved shifted-view policies and generic forwarding facts from this HIR run.
    pub tensor_edge_policies: radix_hir::TensorEdgePolicyTable,
    /// Per-target inferred device requirements from the same typed-HIR run.
    pub kernel_requirements: crate::passes::kernel_requirements::KernelRequirementsReport,
    pub kernel_eligibility: crate::passes::kernel_eligibility::KernelEligibilityReport,
    pub access_facts: AccessFactTable,
    /// Region facts carried from the pipeline's single region-engine run on
    /// this same analysis snapshot; `build` never re-runs the engine.
    ///
    /// `None` means the engine could not run (unsupported control-flow
    /// shape); reduction then fails closed for borrow-returning functions.
    /// Supplying facts from a different run is a snapshot-coherence violation
    /// and fails closed at the reduction boundary.
    pub region_facts: Option<crate::passes::borrow_region::RegionFacts>,
    /// Every diagnostic from the run; any hard error fails `build`.
    pub semantic_diagnostics: Vec<SemanticError>,
}

/// Coherent target-neutral analyzed application snapshot.
///
/// Construction only succeeds through [`AnalyzedApplication::build`], which
/// stamps every fact family from the same analysis run. There is no optional
/// escape hatch for required facts. Access is by shared borrow or by moving
/// into [`AnalyzedApplicationDriverFields`]; the snapshot is never re-analyzed
/// or mutated afterwards.
pub struct AnalyzedApplication {
    stamp: AnalysisStamp,
    hir: HirModule,
    types: TypeTable,
    resolver: Resolver,
    annotation_contracts: AnnotationContractMetadata,
    libraries: LibraryRegistry,
    radix_lanes: RadixLaneMetadata,
    gpu_builtins: Vec<(radix_hir::DefId, radix_types::MirKernelBuiltin)>,
    tensor_edge_policies: radix_hir::TensorEdgePolicyTable,
    kernel_requirements: crate::passes::kernel_requirements::KernelRequirementsReport,
    kernel_eligibility: crate::passes::kernel_eligibility::KernelEligibilityReport,
    access_facts: AccessFactTable,
    function_facts: FunctionFactTable,
    resolved_uses: ResolvedUseIndex,
    qualified_identities: QualifiedIdentityTable,
    provenance: crate::capability::FunctionProvenanceTable,
    semantic_diagnostics: Vec<SemanticError>,
}

impl AnalyzedApplication {
    /// Build a coherent snapshot. Fails closed when required facts are incomplete.
    ///
    /// Besides stamping the parts, `build` derives the fact families the parts
    /// do not carry — function facts, qualified identities, resolved uses —
    /// and reduces the run's region facts into a provenance table. The region
    /// engine itself is never re-run here.
    ///
    /// # Errors
    ///
    /// Returns [`AnalyzedApplicationError`] when any top-level function or
    /// struct method lacks a function-fact row, when the parts carry a hard
    /// semantic error, or when the region facts are absent or incoherent for
    /// a borrow-returning function.
    pub fn build(
        parts: AnalyzedApplicationParts,
        interner: &radix_lexer::Interner,
    ) -> Result<Self, AnalyzedApplicationError> {
        let access_facts = parts.access_facts;
        let function_facts = analyze_function_facts(&parts.hir, &parts.types);
        let qualified_identities = build_qualified_identities(&parts.libraries, interner);
        let resolved_uses = analyze_resolved_uses(&parts.hir, &parts.types, &qualified_identities);

        if parts
            .kernel_eligibility
            .missing_function(&parts.hir)
            .is_some()
        {
            return Err(AnalyzedApplicationError::AbsentRequiredFacts {
                family: "kernel eligibility",
            });
        }
        // Fail closed: every top-level function/method must have a fact row.
        for item in &parts.hir.items {
            match &item.kind {
                radix_hir::HirItemKind::Function(_) if !function_facts.has_fact(item.def_id) => {
                    return Err(AnalyzedApplicationError::IncompleteFunctionFacts {
                        def_id: item.def_id,
                    });
                }
                radix_hir::HirItemKind::Struct(strukt) => {
                    for method in &strukt.methods {
                        if !function_facts.has_fact(method.def_id) {
                            return Err(AnalyzedApplicationError::IncompleteFunctionFacts {
                                def_id: method.def_id,
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        // Fail closed: hard semantic errors must not produce a valid snapshot.
        // The driver already gates on `semantic_result.success()`, but `build()`
        // is a public API that direct callers can bypass.
        let hard_error_count = parts
            .semantic_diagnostics
            .iter()
            .filter(|e| e.is_error())
            .count();
        if hard_error_count > 0 {
            return Err(AnalyzedApplicationError::HardSemanticErrors {
                count: hard_error_count,
            });
        }

        // Reduce the region facts carried from the pipeline's single engine
        // run on this same snapshot — `build` never re-runs the engine.
        // Absent facts (the engine rejected an unsupported shape) and facts
        // from a foreign run share the one reduction and its fail-closed law.
        let regions = parts.region_facts;
        let provenance = match crate::passes::borrow_region::reduce(
            &parts.hir,
            &parts.types,
            regions.as_ref(),
        ) {
            Ok(table) => table,
            Err(crate::passes::borrow_region::ProvenanceError::Unavailable { .. }) => {
                return Err(AnalyzedApplicationError::AbsentRequiredFacts {
                    family: "borrow_provenance",
                });
            }
            Err(crate::passes::borrow_region::ProvenanceError::Incoherent { function }) => {
                return Err(AnalyzedApplicationError::IncoherentProvenance { def_id: function });
            }
        };

        Ok(Self {
            stamp: AnalysisStamp::next(),
            hir: parts.hir,
            types: parts.types,
            resolver: parts.resolver,
            annotation_contracts: parts.annotation_contracts,
            libraries: parts.libraries,
            radix_lanes: parts.radix_lanes,
            gpu_builtins: parts.gpu_builtins,
            tensor_edge_policies: parts.tensor_edge_policies,
            kernel_requirements: parts.kernel_requirements,
            kernel_eligibility: parts.kernel_eligibility,
            access_facts,
            function_facts,
            resolved_uses,
            qualified_identities,
            provenance,
            semantic_diagnostics: parts.semantic_diagnostics,
        })
    }

    /// The coherence stamp proving every accessor describes one run.
    #[must_use]
    pub fn stamp(&self) -> AnalysisStamp {
        self.stamp
    }

    /// The unit's lowered, typechecked HIR.
    #[must_use]
    pub fn hir(&self) -> &HirModule {
        &self.hir
    }

    /// The run's shared type arena.
    #[must_use]
    pub fn types(&self) -> &TypeTable {
        &self.types
    }

    /// Definition identities for pre-lowering names.
    #[must_use]
    pub fn resolver(&self) -> &Resolver {
        &self.resolver
    }

    /// Annotation-contract schemas and validated applications.
    #[must_use]
    pub fn annotation_contracts(&self) -> &AnnotationContractMetadata {
        &self.annotation_contracts
    }

    /// Import identities known to the unit.
    #[must_use]
    pub fn libraries(&self) -> &LibraryRegistry {
        &self.libraries
    }

    /// Lane metadata for AIR/MIR items.
    #[must_use]
    pub fn radix_lanes(&self) -> &RadixLaneMetadata {
        &self.radix_lanes
    }

    /// Device vector builtins referenced by the unit.
    #[must_use]
    pub fn gpu_builtins(&self) -> &[(radix_hir::DefId, radix_types::MirKernelBuiltin)] {
        &self.gpu_builtins
    }

    /// Resolved shifted-view policies and generic forwarding facts.
    #[must_use]
    pub fn tensor_edge_policies(&self) -> &radix_hir::TensorEdgePolicyTable {
        &self.tensor_edge_policies
    }

    /// Storage-origin and dead-source facts for this HIR.
    #[must_use]
    pub fn access_facts(&self) -> &AccessFactTable {
        &self.access_facts
    }

    /// Effect, capture, and call-graph facts per function.
    #[must_use]
    pub fn function_facts(&self) -> &FunctionFactTable {
        &self.function_facts
    }

    /// Resolved use sites per definition and import.
    #[must_use]
    pub fn resolved_uses(&self) -> &ResolvedUseIndex {
        &self.resolved_uses
    }

    /// Portable import/export identities.
    #[must_use]
    pub fn qualified_identities(&self) -> &QualifiedIdentityTable {
        &self.qualified_identities
    }

    /// Borrow provenance summary per function, reduced from the run's region
    /// facts.
    #[must_use]
    pub fn provenance(&self) -> &crate::capability::FunctionProvenanceTable {
        &self.provenance
    }

    /// The run's diagnostics; free of hard errors by construction.
    #[must_use]
    pub fn semantic_diagnostics(&self) -> &[SemanticError] {
        &self.semantic_diagnostics
    }

    #[must_use]
    pub fn kernel_eligibility(
        &self,
    ) -> &crate::passes::kernel_eligibility::KernelEligibilityReport {
        &self.kernel_eligibility
    }

    /// Per-target device requirements inferred from this exact HIR snapshot.
    #[must_use]
    pub fn kernel_requirements(
        &self,
    ) -> &crate::passes::kernel_requirements::KernelRequirementsReport {
        &self.kernel_requirements
    }

    /// Require that a borrowed subrecord carries this snapshot's stamp.
    ///
    /// # Errors
    ///
    /// Returns [`AnalyzedApplicationError::StampMismatch`] when the stamp
    /// does not match this snapshot's stamp.
    pub fn require_stamp(&self, stamp: AnalysisStamp) -> Result<(), AnalyzedApplicationError> {
        if stamp != self.stamp {
            return Err(AnalyzedApplicationError::StampMismatch {
                expected: self.stamp.get(),
                found: stamp.get(),
            });
        }
        Ok(())
    }

    /// Destructure into driver-owned fields while preserving coherence stamp.
    ///
    /// The flattened fields leave the enforcing type, so the constructor's
    /// guarantees are no longer machine-checked; `stamp` keeps the run
    /// identity so downstream holders can still verify which run the fields
    /// describe.
    #[must_use]
    pub fn into_driver_fields(self) -> AnalyzedApplicationDriverFields {
        AnalyzedApplicationDriverFields {
            stamp: self.stamp,
            hir: self.hir,
            types: self.types,
            resolver: self.resolver,
            annotation_contracts: self.annotation_contracts,
            libraries: self.libraries,
            radix_lanes: self.radix_lanes,
            gpu_builtins: self.gpu_builtins,
            tensor_edge_policies: self.tensor_edge_policies,
            kernel_requirements: self.kernel_requirements,
            kernel_eligibility: self.kernel_eligibility,
            access_facts: self.access_facts,
            function_facts: self.function_facts,
            resolved_uses: self.resolved_uses,
            qualified_identities: self.qualified_identities,
            provenance: self.provenance,
            semantic_diagnostics: self.semantic_diagnostics,
        }
    }
}

/// Flattened fields for embedding into the driver-owned `AnalyzedModule`.
///
/// The same fields as [`AnalyzedApplication`], moved out of the enforcing
/// type; the stamp preserves the run identity across the move.
pub struct AnalyzedApplicationDriverFields {
    /// Coherence stamp of the run these fields describe.
    pub stamp: AnalysisStamp,
    /// The unit's lowered, typechecked HIR.
    pub hir: HirModule,
    /// The run's shared type arena.
    pub types: TypeTable,
    /// Definition identities for pre-lowering names.
    pub resolver: Resolver,
    /// Annotation-contract schemas and validated applications.
    pub annotation_contracts: AnnotationContractMetadata,
    /// Import identities known to the unit.
    pub libraries: LibraryRegistry,
    /// Lane metadata for AIR/MIR items.
    pub radix_lanes: RadixLaneMetadata,
    /// Device vector builtins referenced by the unit.
    pub gpu_builtins: Vec<(radix_hir::DefId, radix_types::MirKernelBuiltin)>,
    /// Resolved shifted-view policies and generic forwarding facts.
    pub tensor_edge_policies: radix_hir::TensorEdgePolicyTable,
    /// Per-target device requirements from the same typed-HIR run.
    pub kernel_requirements: crate::passes::kernel_requirements::KernelRequirementsReport,
    pub kernel_eligibility: crate::passes::kernel_eligibility::KernelEligibilityReport,
    pub access_facts: AccessFactTable,
    /// Effect, capture, and call-graph facts per function.
    pub function_facts: FunctionFactTable,
    /// Resolved use sites per definition and import.
    pub resolved_uses: ResolvedUseIndex,
    /// Portable import/export identities.
    pub qualified_identities: QualifiedIdentityTable,
    /// Borrow provenance summary per function.
    pub provenance: crate::capability::FunctionProvenanceTable,
    /// The run's diagnostics; free of hard errors by construction.
    pub semantic_diagnostics: Vec<SemanticError>,
}

/// Target qualification result companion to an analyzed application.
///
/// Qualification never mutates the base snapshot; it records target-local
/// support/erase/warn/reject decisions, stable machine-readable gap slugs,
/// and human-readable notes. `base_stamp` ties the verdict to the exact run it
/// was computed from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetQualification {
    /// The target this verdict describes.
    pub target: radix_target::Target,
    /// The stamp of the analyzed application the verdict was computed from.
    pub base_stamp: AnalysisStamp,
    /// Overall outcome for the unit on this target.
    pub status: QualificationStatus,
    /// Stable machine-readable gap slugs; empty when capable. Sorted and
    /// deduplicated, so callers may compare or log them directly.
    pub gap_slugs: Vec<&'static str>,
    /// Human-readable provenance notes (classifier verdicts, borrow outcomes).
    pub notes: Vec<String>,
}

/// Outcome of qualifying an analyzed application for one target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualificationStatus {
    /// The coverage classifier found no gap for this target.
    Supported,
    /// The unit proceeds, but the target has no deep coverage classifier, so
    /// the notes — not a gap list — carry the honesty about what was checked.
    SupportedWithLimitations,
    /// At least one gap slug was reported; emission for this target should
    /// refuse rather than guess.
    Unsupported,
}

/// Qualify a base analyzed application for a concrete target.
///
/// Combines (1) pre-emission HIR coverage classification
/// (`classify_hir_coverage`) with stable gap slugs and (2) Rust borrow/lifetime
/// diagnostics when present. A target outside the HIR application-lane
/// coverage set cannot be classified and yields
/// [`QualificationStatus::SupportedWithLimitations`] with a note saying so.
/// Never emits or scans target code: the returned notes are the only evidence.
pub fn qualify_for_target(
    application: &AnalyzedApplication,
    target: radix_target::Target,
    borrow_diagnostics: &[SemanticError],
) -> TargetQualification {
    let mut gap_slugs = Vec::new();
    let mut notes = Vec::new();
    let mut status = QualificationStatus::Supported;

    if let Some(hir_target) = crate::coverage::from_target(target) {
        let coverage = crate::coverage::classify_hir_coverage(
            hir_target,
            application.hir(),
            application.types(),
        );
        match coverage {
            radix_types::Lowerability::Capable => {
                notes.push(format!(
                    "{} H1 coverage classifier: capable",
                    target.as_str()
                ));
            }
            radix_types::Lowerability::Rejected(gaps) => {
                for gap in &gaps {
                    gap_slugs.push(gap.slug());
                    notes.push(format!(
                        "{} H1 gap `{}` ({})",
                        target.as_str(),
                        gap.slug(),
                        gap.shape()
                    ));
                }
                status = QualificationStatus::Unsupported;
            }
        }
    } else {
        status = QualificationStatus::SupportedWithLimitations;
        notes.push(format!(
            "{} is outside the HIR application-lane product set for G5",
            target.as_str()
        ));
    }

    let has_borrow_errors = borrow_diagnostics
        .iter()
        .any(super::error::SemanticError::is_error);
    if matches!(target, radix_target::Target::HirRust) {
        if has_borrow_errors {
            gap_slugs.push("rust_target_borrow_lifetime_rejected");
            notes.push("rust borrow/lifetime qualification rejected the unit".to_owned());
            status = QualificationStatus::Unsupported;
        } else {
            notes.push("rust borrow/lifetime qualification passed".to_owned());
        }
    }

    gap_slugs.sort_unstable();
    gap_slugs.dedup();

    TargetQualification {
        target,
        base_stamp: application.stamp(),
        status,
        gap_slugs,
        notes,
    }
}
