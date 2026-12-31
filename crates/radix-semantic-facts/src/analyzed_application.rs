//! Assembly and target qualification of a target-neutral analyzed HIR snapshot.
//!
//! `AnalyzedApplication::build` consumes semantic-pass results, derives function facts, qualified
//! identities and resolved uses, and reduces the supplied region facts to borrow provenance. It
//! checks required function/eligibility coverage and rejects error-severity diagnostics or failed
//! provenance reduction. Resolution, typechecking, region inference and target emission live
//! elsewhere; construction neither repeats them nor validates every supplied side-table row.
//!
//! The caller must keep HIR, resolver, type arena, interner and pass results from one analysis
//! together. Definition/HIR IDs are module-local, type IDs address that run's arena, and symbols
//! require that run's interner. `AnalysisStamp` labels the assembled result; `require_stamp` checks
//! label equality, not the origin or contents of arbitrary fields. Public parts, flattened fields,
//! borrowed views and persisted stamps can all be assembled by callers and retain this obligation.
//!
//! Successful construction owns the core semantic facts and warning diagnostics. The interner is
//! borrowed during construction, not stored. The driver moves the result into `AnalyzedModule`,
//! adding presentation, shape obligations, package/CLI context and display tokens. Its
//! `AnalyzedModuleApplicationView` lends the required subset to `radix-mir-lower`; HIR artifact
//! loading restores driver fields separately rather than rerunning this constructor.
//!
//! Failures return `AnalyzedApplicationError`, never a partial snapshot. Construction and
//! qualification do not emit diagnostics, access files or launch processes; successful construction
//! does advance a process-local atomic stamp counter. Invalid arena IDs may panic in dependencies.
//! `TargetQualification` is separate evidence about a target's supported subset, not a rewrite,
//! backend-availability check, MIR validation token or guarantee of executable output.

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
/// which carry no meaning across a module boundary. Absence of this optional record in an
/// application view keeps legacy provider routing by raw spelling and interner indices. The
/// default record is merely empty data; no package discovery or identity validation runs here.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PackageImportIdentities {
    /// Package identity: the manifest's `package.name`, or the fallback
    /// derived from the package root directory name.
    pub product: String,
    /// This file's canonical module segments (frontmatter `group`, else the
    /// source-root-relative path with `.fab`/`main.fab`/`mod.fab` normalization), as supplied
    /// by package analysis in `radix-program`. An empty vector denotes the root module.
    pub module_segments: Vec<String>,
    /// Resolved target module segments per import binding
    /// (`binding → target file's canonical module segments`) for local sibling
    /// imports. Only loaded local targets participate; absent keys do not establish that an
    /// import is invalid, since library and target-qualified imports use other routes.
    pub imports: BTreeMap<String, Vec<String>>,
    /// Body-bearing file interface per import binding, for imports whose
    /// target exports at least one device function. Recorded by the same
    /// package-identity pass that fills `imports` and read by the MIR
    /// provider-route seam. Per-unit by construction: the map rides this
    /// value through the driver's `ModuleCompileRequest` into its analyzed application. Keep
    /// it with the matching import map; this public carrier does not prevent cross-unit reuse.
    /// An empty map means no device-bearing local import interfaces were supplied.
    pub device_interfaces: BTreeMap<String, crate::file_interface::FileInterface>,
    /// Linked imported nominal methods, keyed by the caller's imported struct definition and
    /// canonical method spelling. Ordinary method calls are rewritten to these synthetic
    /// definitions before lowering; sink-into needs the same target while preserving its
    /// operator-specific failure behavior.
    pub method_targets: std::collections::HashMap<(radix_hir::DefId, String), radix_hir::DefId>,
}

/// Borrowed analyzed-HIR inputs for MIR lowering, including driver-owned companion facts.
///
/// Every reference and optional record must describe the same unit and analysis as `stamp`.
/// The driver normally builds this view with `AnalyzedModule::application_view`; public-field
/// construction is allowed but does not validate that invariant. The lifetime bounds the borrows,
/// and `require_stamp` can compare a label, but neither establishes the provenance of a reference.
/// Package identities, shape obligations, CLI programs and display tokens accompany HIR because
/// lowering must not reconstruct them from syntax or independently produced tables.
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
    pub kernel_requirements:
        &'a crate::passes::kernel_requirements_report::KernelRequirementsReport,
    /// Per-callable device proof status; a row may explicitly be unproven or rejected.
    pub kernel_eligibility: &'a crate::passes::kernel_eligibility_report::KernelEligibilityReport,
    /// Resolved tensor edge policies and generic forwarding facts from this analysis.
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
    /// IDs. Empty means no builtin rows were supplied, not that a device backend is available.
    pub gpu_builtins: &'a [(radix_hir::DefId, radix_types::MirKernelBuiltin)],
    /// The parsed CLI surface for an entry program; `None` selects ordinary non-CLI lowering.
    pub cli_program: Option<&'a crate::cli::CliProgram>,
    /// Locale display words used when rendering runtime values.
    pub display_tokens: &'a radix_runtime_contract::display_tokens::DisplayTokens,
    /// The interner every symbol in the other fields belongs to.
    pub interner: &'a radix_lexer::Interner,
}

impl AnalyzedModuleApplicationView<'_> {
    /// Read-only, owner-indexed direct dependency facts computed on demand.
    #[must_use]
    pub fn dependency_facts(&self) -> crate::dependency_facts::DependencyFactTable {
        crate::dependency_facts::analyze_dependency_facts(
            &crate::dependency_facts::DependencyAnalysisInput {
                hir: self.hir,
                types: self.types,
                resolver: self.resolver,
                libraries: self.libraries,
                qualified_identities: self.qualified_identities,
                package_import_identities: self.package_import_identities,
                interner: self.interner,
            },
        )
    }
}

/// Opaque run label used to detect mismatched analyzed-application records.
///
/// Fresh construction uses a process-local atomic counter starting at 1. Zero is available
/// as a convention for synthetic carriers, but is accepted by `from_persisted` like any value.
/// Persisted values do not reserve counter entries, and the counter wraps on exhaustion; stamps
/// are not globally unique artifact identities, hashes of content or proof that public fields
/// have stayed coherent. Equality is useful only when the producer preserved the run association.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AnalysisStamp(u64);

impl AnalysisStamp {
    /// Allocate a counter label after all fallible construction checks have passed.
    /// Private on purpose: only [`AnalyzedApplication::build`] mints fresh
    /// stamps, keeping every other construction path visibly persisted or
    /// synthetic. Relaxed ordering is sufficient for label allocation: this atomic does not
    /// publish or synchronize the snapshot's fields.
    fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }

    /// Construct a stamp from a previously persisted value (artifact loader).
    ///
    /// The caller is responsible for the value actually identifying one
    /// coherent run; nothing here re-validates that, which is exactly the
    /// artifact loader's contract. Zero and values equal to existing stamps are accepted;
    /// this does not advance or synchronize the fresh-analysis counter.
    #[must_use]
    pub fn from_persisted(stamp: u64) -> Self {
        Self(stamp)
    }

    /// The raw run-label value, for persisting alongside a snapshot; zero is not rejected.
    #[must_use]
    pub fn get(self) -> u64 {
        self.0
    }
}

/// Incomplete or mixed-snapshot construction failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnalyzedApplicationError {
    /// Missing-HIR category for callers assembling a diagnostic. `build` cannot produce this
    /// variant because `AnalyzedApplicationParts::hir` is not optional.
    AbsentHir,
    /// Function facts were not produced for the function identified by
    /// `def_id`; `build` derives them itself, so this indicates the HIR
    /// declares a function the fact walk could not see.
    IncompleteFunctionFacts { def_id: radix_hir::DefId },
    /// A supplied stamp differs from the snapshot's label; this detects label mismatch, not
    /// whether the caller actually mixed record contents.
    /// `expected` is the snapshot's stamp, `found` the supplied record's.
    StampMismatch { expected: u64, found: u64 },
    /// Required fact family named by `family` is incomplete or unavailable: currently kernel
    /// eligibility coverage or borrow provenance. The family is a diagnostic label, not a type ID.
    AbsentRequiredFacts { family: &'static str },
    /// Borrow-return reduction found an unrecognized root, unmatched region/parameter, or
    /// conflicting provenance for the module-local function identified by `def_id`.
    IncoherentProvenance { def_id: radix_hir::DefId },
    /// `parts.semantic_diagnostics` contains non-warning entries; `count` is how many satisfy
    /// `SemanticError::is_error`, before any driver's warning or permissive-check policy.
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

/// Owned semantic-pass results consumed by [`AnalyzedApplication::build`].
///
/// Supply one analyzed module's coherent facts and the matching interner to `build`. The
/// constructor validates selected completeness conditions, not all type/definition references
/// or the history of supplied tables. Empty tables must represent an actually empty result for
/// that module, not a pass skipped by the caller. The interner and driver-only data are not owned
/// here; keep them available for the resulting driver fields and borrowed application view.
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
    pub kernel_requirements: crate::passes::kernel_requirements_report::KernelRequirementsReport,
    /// Device proof rows for every callable; `build` rejects missing rows, not negative statuses.
    pub kernel_eligibility: crate::passes::kernel_eligibility_report::KernelEligibilityReport,
    /// Storage-origin and source-death facts derived from the retained HIR after rewrites.
    /// Empty is allowed; completeness and consistency are the producer's responsibility.
    pub access_facts: AccessFactTable,
    /// Region facts carried from the pipeline's single region-engine run on
    /// this same analysis snapshot; `build` never re-runs the engine.
    ///
    /// `None` means no engine result is available, not an empty successful analysis. Reduction
    /// rejects absence when an explicitly borrow-returning function has explicit value returns;
    /// otherwise it can succeed without regions and supply no local last-use facts. Matching
    /// numeric IDs do not establish the origin of `Some` facts: cross-run data is invalid even
    /// when the reducer's structural checks happen to accept it.
    pub region_facts: Option<crate::passes::borrow_region::RegionFacts>,
    /// Every diagnostic from the run; any hard error fails `build`.
    pub semantic_diagnostics: Vec<SemanticError>,
}

/// Coherent target-neutral analyzed application snapshot.
///
/// Its private fields are initialized only by [`AnalyzedApplication::build`], which derives
/// additional facts and labels the result after completeness/diagnostic checks. The producer
/// still must honor the same-run precondition on the input parts. Access is by shared borrow or
/// by moving into [`AnalyzedApplicationDriverFields`]; no reanalysis or mutable accessor is
/// provided. The matching interner remains caller-owned.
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
    kernel_requirements: crate::passes::kernel_requirements_report::KernelRequirementsReport,
    kernel_eligibility: crate::passes::kernel_eligibility_report::KernelEligibilityReport,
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
    /// engine itself is never re-run here. `interner` must resolve symbols from `parts`; all
    /// supplied arenas and facts must describe the same retained HIR. The constructor trusts
    /// this association and does not stamp or authenticate the individual input tables.
    /// Warnings survive in the snapshot and do not cause rejection.
    ///
    /// # Errors
    ///
    /// Returns [`AnalyzedApplicationError`] for missing callable eligibility rows, missing
    /// top-level function/struct-method facts, error-severity semantic diagnostics, or a
    /// failed borrow-provenance reduction. Only the first failed construction check is returned;
    /// the parts are consumed and no partial snapshot is returned. Missing regions are fatal
    /// only when the reducer needs them for explicit borrow returns.
    ///
    /// # Panics
    ///
    /// Invalid type/index IDs or interner symbols in the supplied parts may panic in the fact
    /// analyses; this is not a validator for arbitrary or corrupted semantic input.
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
        // The reducer checks the borrow-return relationships it can recognize. It does not
        // authenticate run identity, so the caller's same-snapshot obligation still applies.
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

    /// The run label attached after successful construction, for comparing companion records.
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

    /// Read-only, owner-indexed direct dependency facts computed on demand.
    ///
    /// Keeps existing snapshot layout and serialization contracts unchanged.
    #[must_use]
    pub fn dependency_facts(
        &self,
        interner: &radix_lexer::Interner,
    ) -> crate::dependency_facts::DependencyFactTable {
        crate::dependency_facts::analyze_dependency_facts(
            &crate::dependency_facts::DependencyAnalysisInput {
                hir: &self.hir,
                types: &self.types,
                resolver: &self.resolver,
                libraries: &self.libraries,
                qualified_identities: &self.qualified_identities,
                package_import_identities: None,
                interner,
            },
        )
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

    /// The run's retained diagnostics; free of error-severity entries after `build`.
    /// An empty slice means no diagnostics were supplied, while warnings remain non-fatal.
    #[must_use]
    pub fn semantic_diagnostics(&self) -> &[SemanticError] {
        &self.semantic_diagnostics
    }

    /// Device proof report with a row for every callable covered at construction.
    /// A present row need not be eligible: rejected and unproven statuses are retained too.
    #[must_use]
    pub fn kernel_eligibility(
        &self,
    ) -> &crate::passes::kernel_eligibility_report::KernelEligibilityReport {
        &self.kernel_eligibility
    }

    /// Per-target device requirements inferred from this exact HIR snapshot.
    #[must_use]
    pub fn kernel_requirements(
        &self,
    ) -> &crate::passes::kernel_requirements_report::KernelRequirementsReport {
        &self.kernel_requirements
    }

    /// Compare a companion record's run label with this snapshot's label.
    ///
    /// Success proves equality only; the caller must have associated the supplied stamp with
    /// the actual record. No HIR, arena, or side-table contents are inspected.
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
    /// identity so downstream holders can compare the intended run association. No data is
    /// cloned or revalidated, and public-field mutation must preserve or rebuild companion facts.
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
/// type; the stamp preserves the run label across the move. Public construction/mutation does
/// not recheck invariants. Driver code must keep the matching interner and additional sidecars
/// with these fields rather than treating the stamp as independent validation.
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
    pub kernel_requirements: crate::passes::kernel_requirements_report::KernelRequirementsReport,
    /// Per-callable device proof statuses retained from construction, including negative rows.
    pub kernel_eligibility: crate::passes::kernel_eligibility_report::KernelEligibilityReport,
    /// Storage-origin and event-local source-death facts for the retained HIR.
    pub access_facts: AccessFactTable,
    /// Effect, capture, and call-graph facts per function.
    pub function_facts: FunctionFactTable,
    /// Resolved use sites per definition and import.
    pub resolved_uses: ResolvedUseIndex,
    /// Portable import/export identities.
    pub qualified_identities: QualifiedIdentityTable,
    /// Borrow provenance summary per function.
    pub provenance: crate::capability::FunctionProvenanceTable,
    /// The run's retained diagnostics; free of error-severity entries after `build`.
    /// An empty slice means no diagnostics were supplied, while warnings remain non-fatal.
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
    /// Stable machine-readable gap slugs, sorted and deduplicated by `qualify_for_target`.
    /// Empty for both supported statuses; absence alone does not establish coverage or
    /// backend availability.
    pub gap_slugs: Vec<&'static str>,
    /// Human-readable classifier/borrow outcomes. Diagnostic prose is not a stable lookup key.
    pub notes: Vec<String>,
}

/// Outcome of qualifying an analyzed application for one target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualificationStatus {
    /// The available HIR classifier found no gap, and any Rust borrow check supplied to the
    /// qualifier did not reject. This does not check whether the backend is compiled in.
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
/// `borrow_diagnostics` must describe the same analysis; only error severity is inspected,
/// and only the Rust target uses it to reject. This routine does not run borrow analysis or
/// apply warning policy. The result retains the base stamp, sorted unique gap slugs and
/// explanatory notes without mutating the application or emitting/scanning target code.
/// Backend availability and successful lowering/execution must be checked elsewhere.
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

    if matches!(target, radix_target::Target::HirRust) {
        let has_borrow_errors = borrow_diagnostics
            .iter()
            .any(super::error::SemanticError::is_error);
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
