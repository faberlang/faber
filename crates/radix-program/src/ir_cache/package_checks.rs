//! Summary-driven package-wide route checks with explicit fail-closed fallback.
//!
//! Package-wide `@ ad` / `@ answer` route ownership and unknown-call validation run at module
//! granularity rather than import-usage granularity: a private route handler in an unimported
//! module still claims its route string for the entire package.
//!
//! This module models package route definitions (including private handlers), route call sites,
//! real body-relative source spans, module provenance, and unsupported package-wide features
//! (`cli_program` mounts, test roots, kernel/device metadata, and unavailable route facts).
//!
//! Checking delegates directly to [`crate::route_table::RouteTableBuilder`] and
//! [`crate::route_table::unknown_route_diagnostic`] so diagnostic IDs, codes, phases, named
//! arguments, owner attribution, and source-context spans match fresh package analysis exactly.
//! When any required fact is missing or any unsupported package-wide feature is present,
//! [`check_package_routes_from_summaries`] fails closed with
//! [`SummaryPackageCheckOutcome::FallbackRequired`] instead of silently dropping diagnostics.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use radix_module::diagnostics::Diagnostic;
use radix_module::driver::AnalyzedModule;
use radix_module::file_interface::{FileInterface, RouteExport};
use radix_module::hir::visit::{HirVisitor, walk_expr};
use radix_module::hir::{HirExpression, HirExpressionKind, HirItemKind, HirModule};
use radix_module::lexer::Span;
use serde::{Deserialize, Serialize};

use super::{
    DeclarationSummary, ImportContractEligibility, LiveProviderRequirement, LogicalModuleId,
    MetadataPresence, PackageInstanceId, ResolvedImportContract, StoreContractError,
    SummaryRouteExport,
};
use crate::analyze::AnalyzedProgram;
use crate::library::{LibraryInterfaceCache, library_cached_analysis};
use crate::paths::normalize_path;
use crate::route_table::{RouteOrigin, RouteTable, RouteTableBuilder, unknown_route_diagnostic};
use crate::source_files::is_proba_source_path;
use crate::test_sections::is_test_section_unit_path;

/// Serializable body-relative byte span mirroring [`Span`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteSpan {
    /// Start byte offset relative to the peeled module body.
    pub start: u32,
    /// End byte offset relative to the peeled module body.
    pub end: u32,
}

impl RouteSpan {
    /// Construct a body-relative route span.
    #[must_use]
    pub const fn new(start: u32, end: u32) -> Self {
        Self { start, end }
    }

    /// Convert from a lexer [`Span`].
    #[must_use]
    pub const fn from_lexer_span(span: Span) -> Self {
        Self {
            start: span.start,
            end: span.end,
        }
    }

    /// Convert back to a lexer [`Span`].
    #[must_use]
    pub fn to_lexer_span(self) -> Span {
        Span::new(self.start, self.end)
    }
}

/// Whether a module contributing route facts belongs to the root package or an external library.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteModuleOrigin {
    /// Local module inside the root package graph (included even when unimported).
    Local,
    /// Library module reached through a local module's expanded library import closure.
    Library,
}

/// Export visibility of a route handler function in its defining module.
///
/// Private handlers still participate in package-wide route ownership and duplicate checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteHandlerVisibility {
    /// Handler symbol is publicly exported by its defining module.
    Public,
    /// Handler symbol is private to its defining module (never exported/imported).
    Private,
}

/// One route definition contributed by a module (including private handlers).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteDefinitionFact {
    /// Portable route contract (route name, handler name, signature, kind, external flag).
    pub export: SummaryRouteExport,
    /// Whether the handler symbol is exported or private.
    pub visibility: RouteHandlerVisibility,
    /// Body-relative byte span of the handler annotation/item when available.
    pub span: MetadataPresence<RouteSpan>,
}

/// One literal route call site (`@ ask` / `call '...'`) inside a module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteUseSiteFact {
    /// Exact resolved route spelling from HIR.
    pub route: String,
    /// Body-relative byte span of the route call expression.
    pub span: RouteSpan,
}

/// Package-wide unsupported feature flags captured for one module.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModuleUnsupportedFlags {
    /// Module carries CLI program or mounted-command dispatch metadata.
    pub has_cli_metadata: bool,
    /// Module is a `.proba` file, test-section unit, or contains test functions.
    pub is_test_root: bool,
    /// Module carries live `device_source_bodies` metadata.
    pub has_device_source_bodies: bool,
    /// Module carries `@ nucleum` / device metadata (or collection failed conservatively).
    pub has_nucleum_items: bool,
    /// Kernel/device [`LiveProviderRequirement`] entries reported by a declaration summary.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kernel_requirements: Vec<LiveProviderRequirement>,
}

impl ModuleUnsupportedFlags {
    /// Record kernel/device live-provider requirements from a [`DeclarationSummary`].
    fn merge_from_summary(&mut self, summary: &DeclarationSummary) {
        for reason in summary.eligibility.reasons() {
            if is_kernel_or_device_requirement(reason) {
                if matches!(reason, LiveProviderRequirement::DeviceSourceBodies) {
                    self.has_device_source_bodies = true;
                }
                self.kernel_requirements.push(reason.clone());
            }
        }
        self.kernel_requirements.sort();
        self.kernel_requirements.dedup();
    }
}

/// Route definitions, call sites, provenance, and fallback flags for a single module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModuleRouteFacts {
    /// Canonical logical module identity.
    pub module: LogicalModuleId,
    /// Whether this module is package-local or an external library module.
    pub origin_kind: RouteModuleOrigin,
    /// Declared package name used for [`RouteOrigin::package`] attribution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package_name: Option<String>,
    /// Normalized source or library interface path matching [`RouteOrigin::path`].
    pub source_path: String,
    /// Sanitized package module segments controlling local merge order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub module_segments: Vec<String>,
    /// Normalized paths of library modules in this module's expanded library import closure.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expanded_library_paths: Vec<String>,
    /// All route definitions in the module (including private handlers), keyed by route string.
    pub definitions: MetadataPresence<BTreeMap<String, RouteDefinitionFact>>,
    /// All literal route call sites inside the module in HIR visit order.
    pub use_sites: MetadataPresence<Vec<RouteUseSiteFact>>,
    /// Flags marking unsupported package-wide features requiring full analysis fallback.
    pub unsupported: ModuleUnsupportedFlags,
}

impl ModuleRouteFacts {
    /// Capture route facts directly from an analyzed module and its extracted [`FileInterface`].
    ///
    /// For [`RouteModuleOrigin::Local`], definitions come from `file_interface.routes` (matching
    /// `analyze::program_route_table`). For [`RouteModuleOrigin::Library`], definitions are
    /// extracted via `route_exports(..., None)` (also matching `analyze::program_route_table`).
    /// If route snapshotting fails, `definitions` is recorded as [`MetadataPresence::Unavailable`]
    /// so checking fails closed.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_analyzed_module(
        module: LogicalModuleId,
        origin_kind: RouteModuleOrigin,
        package_name: Option<String>,
        source_path: &Path,
        module_segments: Vec<String>,
        expanded_library_paths: Vec<String>,
        analysis: &AnalyzedModule,
        file_interface: &FileInterface,
        export_names: &[String],
        import_contract: Option<&ResolvedImportContract>,
    ) -> Self {
        let normalized_path = normalize_path(source_path);
        let source_path_str = normalized_path.display().to_string();

        let raw_routes: Option<BTreeMap<String, RouteExport>> = match origin_kind {
            RouteModuleOrigin::Local => Some(file_interface.routes.clone()),
            RouteModuleOrigin::Library => radix_module::semantic::passes::routes::route_exports(
                &analysis.hir,
                &analysis.types,
                &analysis.interner,
                &analysis.resolver,
                None,
            )
            .ok(),
        };

        let mut unsupported = ModuleUnsupportedFlags {
            has_cli_metadata: analysis.cli_program.is_some(),
            is_test_root: is_proba_source_path(&normalized_path)
                || is_test_section_unit_path(&normalized_path)
                || import_contract.is_some_and(|contract| contract.is_test_section)
                || has_hir_test_functions(&analysis.hir),
            has_device_source_bodies: file_interface
                .device_source_bodies
                .as_ref()
                .is_some_and(|bodies| !bodies.is_empty()),
            has_nucleum_items: module_has_nucleum_metadata(analysis, &source_path_str),
            kernel_requirements: Vec::new(),
        };

        let definitions = match raw_routes {
            Some(routes) => build_definition_facts(
                &module,
                origin_kind,
                file_interface,
                export_names,
                &routes,
                &mut unsupported,
            ),
            None => MetadataPresence::Unavailable,
        };

        let use_sites = MetadataPresence::Known(collect_route_use_sites(analysis));

        Self {
            module,
            origin_kind,
            package_name,
            source_path: source_path_str,
            module_segments,
            expanded_library_paths,
            definitions,
            use_sites,
            unsupported,
        }
    }

    /// Build route facts from a persisted [`DeclarationSummary`] alone.
    ///
    /// Because [`SummaryRouteExport`] omits source byte spans and [`DeclarationSummary`] does not
    /// carry call sites, each route definition records `span: MetadataPresence::Unavailable` and
    /// `use_sites` is [`MetadataPresence::Unavailable`]. Consumers must attach real provenance via
    /// [`Self::with_route_provenance`] before checking, or expect a conservative fallback.
    #[must_use]
    pub fn from_declaration_summary(
        summary: &DeclarationSummary,
        origin_kind: RouteModuleOrigin,
        package_name: Option<String>,
        source_path: &Path,
        module_segments: Vec<String>,
        import_contract: Option<&ResolvedImportContract>,
    ) -> Self {
        let normalized_path = normalize_path(source_path);
        let mut unsupported = ModuleUnsupportedFlags {
            has_cli_metadata: false,
            is_test_root: is_proba_source_path(&normalized_path)
                || is_test_section_unit_path(&normalized_path)
                || import_contract.is_some_and(|contract| contract.is_test_section),
            has_device_source_bodies: false,
            has_nucleum_items: false,
            kernel_requirements: Vec::new(),
        };
        unsupported.merge_from_summary(summary);

        let defs = summary
            .routes
            .iter()
            .map(|(route_key, export)| {
                let visibility = if summary.exports.contains_key(&export.handler) {
                    RouteHandlerVisibility::Public
                } else {
                    RouteHandlerVisibility::Private
                };
                (
                    route_key.clone(),
                    RouteDefinitionFact {
                        export: export.clone(),
                        visibility,
                        span: MetadataPresence::Unavailable,
                    },
                )
            })
            .collect();

        Self {
            module: summary.module.clone(),
            origin_kind,
            package_name,
            source_path: normalized_path.display().to_string(),
            module_segments,
            expanded_library_paths: Vec::new(),
            definitions: MetadataPresence::Known(defs),
            use_sites: MetadataPresence::Unavailable,
            unsupported,
        }
    }

    /// Attach expanded library module paths in dependency-first order matching package analysis.
    #[must_use]
    pub fn with_expanded_library_paths(mut self, paths: Vec<String>) -> Self {
        self.expanded_library_paths = paths;
        self
    }

    /// Attach real body-relative route spans and route call sites to summary-derived facts.
    #[must_use]
    pub fn with_route_provenance(
        mut self,
        spans: &BTreeMap<String, RouteSpan>,
        use_sites: Vec<RouteUseSiteFact>,
    ) -> Self {
        if let MetadataPresence::Known(defs) = &mut self.definitions {
            for (route_key, fact) in defs.iter_mut() {
                if let Some(span) = spans.get(route_key) {
                    fact.span = MetadataPresence::Known(*span);
                }
            }
        }
        self.use_sites = MetadataPresence::Known(use_sites);
        self
    }

    /// Merge kernel/device live-provider eligibility flags from `summary`.
    #[must_use]
    pub fn with_summary_eligibility(mut self, summary: &DeclarationSummary) -> Self {
        self.unsupported.merge_from_summary(summary);
        self
    }

    /// Encode these module route facts as canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidEncoding`] if serialization fails.
    pub fn to_canonical_json(&self) -> Result<String, StoreContractError> {
        serde_json::to_string(self).map_err(|error| StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })
    }

    /// Decode module route facts from canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidEncoding`] if deserialization fails.
    pub fn from_canonical_json(input: &str) -> Result<Self, StoreContractError> {
        serde_json::from_str(input).map_err(|error| StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })
    }
}

/// Complete summary-backed input bundle for package-wide route checks.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageCheckSummary {
    /// Route facts for every local module in the package (including unimported modules).
    pub local_modules: Vec<ModuleRouteFacts>,
    /// Route facts for library modules referenced by `expanded_library_paths`.
    pub library_modules: Vec<ModuleRouteFacts>,
    /// Optional resolved import contracts checked for unsupported seams and test sections.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub import_contracts: Vec<ResolvedImportContract>,
    /// Optional declaration summaries checked for kernel/device requirements and route drift.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub declaration_summaries: Vec<DeclarationSummary>,
}

impl PackageCheckSummary {
    /// Capture a [`PackageCheckSummary`] from a completed [`AnalyzedProgram`].
    ///
    /// Walks every local node (including unimported modules with private handlers) and every
    /// library module referenced in `expanded_library_imports`. If a cached library analysis is
    /// unavailable, that library module is omitted from `library_modules` so checking fails closed
    /// with [`PackageCheckFallbackReason::MissingLibraryRouteFacts`].
    #[must_use]
    pub fn from_analyzed_program(
        program: &AnalyzedProgram,
        root_package: &PackageInstanceId,
        library_cache: &mut LibraryInterfaceCache,
    ) -> Self {
        let package_root = normalize_path(&program.spec.package_root);
        let package_name = root_package.name.clone();
        let mut local_modules = Vec::with_capacity(program.nodes.len());
        let mut library_by_path: BTreeMap<String, ModuleRouteFacts> = BTreeMap::new();

        for node in program.nodes.values() {
            let norm_path = normalize_path(&node.path);
            let rel_path = relative_or_normalized_string(&package_root, &norm_path);
            let module_id = LogicalModuleId::from_raw_path(root_package.clone(), &rel_path)
                .unwrap_or_else(|_| LogicalModuleId {
                    package: root_package.clone(),
                    source_path: rel_path,
                });
            let expanded_library_paths = node
                .expanded_library_imports
                .iter()
                .map(|import| {
                    normalize_path(&import.module.interface_path)
                        .display()
                        .to_string()
                })
                .collect::<Vec<_>>();

            local_modules.push(ModuleRouteFacts::from_analyzed_module(
                module_id,
                RouteModuleOrigin::Local,
                Some(package_name.clone()),
                &norm_path,
                node.module_segments.clone(),
                expanded_library_paths,
                &node.analysis,
                &node.file_interface,
                &node.export_names,
                None,
            ));

            for import in &node.expanded_library_imports {
                let lib_path = normalize_path(&import.module.interface_path);
                let lib_key = lib_path.display().to_string();
                if library_by_path.contains_key(&lib_key) {
                    continue;
                }
                let Ok(lib_analysis) =
                    library_cached_analysis(import, &program.library_resolver, library_cache)
                else {
                    continue;
                };
                let lib_pkg = PackageInstanceId {
                    name: import.module.package.clone(),
                    version: "0.0.0".to_owned(),
                    source_id: format!("library:{}", import.module.package),
                };
                let lib_rel = lib_path.file_name().map_or_else(
                    || lib_key.clone(),
                    |name| name.to_string_lossy().into_owned(),
                );
                let lib_module_id = LogicalModuleId::from_raw_path(lib_pkg.clone(), &lib_rel)
                    .unwrap_or_else(|_| LogicalModuleId {
                        package: lib_pkg,
                        source_path: lib_rel,
                    });
                let empty_interface = FileInterface::new();
                library_by_path.insert(
                    lib_key,
                    ModuleRouteFacts::from_analyzed_module(
                        lib_module_id,
                        RouteModuleOrigin::Library,
                        Some(import.module.package.clone()),
                        &lib_path,
                        import.module.module_path.clone(),
                        Vec::new(),
                        lib_analysis,
                        &empty_interface,
                        &[],
                        None,
                    ),
                );
            }
        }

        Self {
            local_modules,
            library_modules: library_by_path.into_values().collect(),
            import_contracts: Vec::new(),
            declaration_summaries: Vec::new(),
        }
    }

    /// Encode this package check summary as canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidEncoding`] if serialization fails.
    pub fn to_canonical_json(&self) -> Result<String, StoreContractError> {
        serde_json::to_string(self).map_err(|error| StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })
    }

    /// Decode a package check summary from canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns [`StoreContractError::InvalidEncoding`] if deserialization fails.
    pub fn from_canonical_json(input: &str) -> Result<Self, StoreContractError> {
        serde_json::from_str(input).map_err(|error| StoreContractError::InvalidEncoding {
            detail: error.to_string(),
        })
    }
}

/// Explicit fail-closed reason requiring full source analysis instead of summary-based checks.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PackageCheckFallbackReason {
    /// Module declares or participates in CLI mount / command dispatch metadata.
    CliMountMetadata {
        /// Module carrying CLI metadata.
        module: LogicalModuleId,
        /// Normalized source path.
        source_path: String,
    },
    /// Module is a test root (`.proba`, test-section unit, or contains test functions).
    TestRootMetadata {
        /// Module carrying test-root metadata.
        module: LogicalModuleId,
        /// Normalized source path.
        source_path: String,
    },
    /// Module carries kernel/device metadata (`device_source_bodies`, `@ nucleum`, or kernel
    /// `RequiresLiveProvider` contracts).
    KernelOrDeviceMetadata {
        /// Module carrying kernel/device metadata.
        module: LogicalModuleId,
        /// Normalized source path.
        source_path: String,
        /// Stable detail describing the kernel/device requirement.
        detail: String,
    },
    /// Module route definitions were unavailable or failed to snapshot.
    UnavailableRouteDefinitions {
        /// Module with unavailable definitions.
        module: LogicalModuleId,
        /// Normalized source path.
        source_path: String,
    },
    /// Module route call sites were unavailable.
    UnavailableRouteUseSites {
        /// Module with unavailable call sites.
        module: LogicalModuleId,
        /// Normalized source path.
        source_path: String,
    },
    /// A route definition lacked its real body-relative source span.
    UnavailableRouteSpan {
        /// Module declaring the route.
        module: LogicalModuleId,
        /// Normalized source path.
        source_path: String,
        /// Route spelling whose span was unavailable.
        route: String,
    },
    /// A resolved import contract was marked unsupported.
    UnsupportedImportContract {
        /// Importing module.
        module: LogicalModuleId,
        /// Source path label if known.
        source_path: String,
        /// Stable description of the unsupported seam reasons.
        detail: String,
    },
    /// A local module referenced an expanded library module absent from `library_modules`.
    MissingLibraryRouteFacts {
        /// Local importing module.
        importer: LogicalModuleId,
        /// Missing normalized library interface path.
        library_path: String,
    },
    /// A module's route facts disagreed with its paired [`DeclarationSummary`].
    SummaryRouteDrift {
        /// Module where drift was detected.
        module: LogicalModuleId,
        /// Normalized source path.
        source_path: String,
        /// Conflicting route spelling.
        route: String,
    },
    /// A module's route fact table violated an internal invariant (e.g. key/route mismatch).
    InvalidModuleFacts {
        /// Offending module.
        module: LogicalModuleId,
        /// Human-readable invariant failure.
        detail: String,
    },
}

/// Successful summary-backed route table and package-wide diagnostics.
#[derive(Debug, Clone)]
pub struct SummaryPackageCheckResult {
    /// Complete route table, or empty when route-ownership diagnostics failed.
    pub route_table: RouteTable,
    /// Package-wide diagnostics matching fresh analysis (`AdRouteDuplicate`,
    /// `AnswerOverrideSignatureMismatch`, or `UnknownCallRoute`).
    pub diagnostics: Vec<Diagnostic>,
}

/// Result of running summary-backed package-wide route checks.
#[derive(Debug, Clone)]
pub enum SummaryPackageCheckOutcome {
    /// All required facts were present and supported; diagnostics match fresh analysis.
    Checked(SummaryPackageCheckResult),
    /// At least one unsupported feature or missing fact forced a conservative fallback.
    FallbackRequired(Vec<PackageCheckFallbackReason>),
}

impl SummaryPackageCheckOutcome {
    /// Returns `true` when checking failed closed and requested full analysis.
    #[must_use]
    pub const fn is_fallback(&self) -> bool {
        matches!(self, Self::FallbackRequired(_))
    }

    /// Borrow all fallback reasons, or an empty slice when checked successfully.
    #[must_use]
    pub fn fallback_reasons(&self) -> &[PackageCheckFallbackReason] {
        match self {
            Self::Checked(_) => &[],
            Self::FallbackRequired(reasons) => reasons,
        }
    }

    /// Consume this outcome and return the checked result, or `None` on fallback.
    #[must_use]
    pub fn into_checked(self) -> Option<SummaryPackageCheckResult> {
        match self {
            Self::Checked(result) => Some(result),
            Self::FallbackRequired(_) => None,
        }
    }
}

/// Run package-wide route ownership and unknown-call checks over summaries.
///
/// Mirrors `analyze::program_route_table` followed by `route_table::unknown_call_diagnostics`:
/// 1. Fails closed with [`SummaryPackageCheckOutcome::FallbackRequired`] if ANY module carries
///    CLI mounts, test roots, kernel/device metadata, unsupported import contracts, missing
///    library route facts, summary drift, or unavailable route definitions/spans/use sites.
/// 2. Merges all local modules (including private handlers in unimported modules) in
///    `(module_segments, source_path)` order, then all referenced expanded library modules in
///    local-module then `expanded_library_paths` order, deduplicating by `source_path`.
/// 3. If route merging reports any conflict or override mismatch, returns an empty [`RouteTable`]
///    and suppresses unknown-call diagnostics (exact parity with `analyze_package`).
/// 4. Otherwise checks every literal route use site across all local modules and deduplicated
///    referenced library modules against the assembled route table, reserved routes, and
///    `faber_leaf::is_route`.
#[must_use]
pub fn check_package_routes_from_summaries(
    summary: &PackageCheckSummary,
) -> SummaryPackageCheckOutcome {
    let mut fallbacks = Vec::new();
    let summaries_by_module: BTreeMap<&LogicalModuleId, &DeclarationSummary> = summary
        .declaration_summaries
        .iter()
        .map(|entry| (&entry.module, entry))
        .collect();

    let mut path_by_module: BTreeMap<&LogicalModuleId, &str> = BTreeMap::new();
    for facts in summary
        .local_modules
        .iter()
        .chain(summary.library_modules.iter())
    {
        path_by_module.insert(&facts.module, facts.source_path.as_str());
    }

    for contract in &summary.import_contracts {
        let source_path = path_by_module
            .get(&contract.importer)
            .copied()
            .unwrap_or(contract.importer.source_path.as_str())
            .to_owned();
        if contract.is_test_section {
            fallbacks.push(PackageCheckFallbackReason::TestRootMetadata {
                module: contract.importer.clone(),
                source_path: source_path.clone(),
            });
        }
        if let ImportContractEligibility::Unsupported { reasons } = &contract.eligibility {
            fallbacks.push(PackageCheckFallbackReason::UnsupportedImportContract {
                module: contract.importer.clone(),
                source_path,
                detail: format!("{reasons:?}"),
            });
        }
    }

    for decl_summary in &summary.declaration_summaries {
        let source_path = path_by_module
            .get(&decl_summary.module)
            .copied()
            .unwrap_or(decl_summary.module.source_path.as_str())
            .to_owned();
        for reason in decl_summary.eligibility.reasons() {
            if is_kernel_or_device_requirement(reason) {
                fallbacks.push(PackageCheckFallbackReason::KernelOrDeviceMetadata {
                    module: decl_summary.module.clone(),
                    source_path: source_path.clone(),
                    detail: format!("{reason:?}"),
                });
            }
        }
    }

    let library_by_path: BTreeMap<&str, &ModuleRouteFacts> = summary
        .library_modules
        .iter()
        .map(|facts| (facts.source_path.as_str(), facts))
        .collect();

    for facts in summary
        .local_modules
        .iter()
        .chain(summary.library_modules.iter())
    {
        collect_module_fallbacks(
            facts,
            summaries_by_module.get(&facts.module).copied(),
            &mut fallbacks,
        );
    }

    for facts in &summary.local_modules {
        for lib_path in &facts.expanded_library_paths {
            if !library_by_path.contains_key(lib_path.as_str()) {
                fallbacks.push(PackageCheckFallbackReason::MissingLibraryRouteFacts {
                    importer: facts.module.clone(),
                    library_path: lib_path.clone(),
                });
            }
        }
    }

    if !fallbacks.is_empty() {
        fallbacks.sort();
        fallbacks.dedup();
        return SummaryPackageCheckOutcome::FallbackRequired(fallbacks);
    }

    let mut ordered_locals: Vec<&ModuleRouteFacts> = summary.local_modules.iter().collect();
    ordered_locals.sort_by(|left, right| {
        left.module_segments
            .cmp(&right.module_segments)
            .then_with(|| left.source_path.cmp(&right.source_path))
    });

    let mut builder = RouteTableBuilder::default();
    for facts in &ordered_locals {
        merge_module_facts(&mut builder, facts);
    }
    for facts in &ordered_locals {
        for lib_path in &facts.expanded_library_paths {
            if let Some(lib_facts) = library_by_path.get(lib_path.as_str()) {
                merge_module_facts(&mut builder, lib_facts);
            }
        }
    }

    let route_table = match builder.finish() {
        Ok(table) => table,
        Err(route_diagnostics) => {
            return SummaryPackageCheckOutcome::Checked(SummaryPackageCheckResult {
                route_table: RouteTable::default(),
                diagnostics: route_diagnostics,
            });
        }
    };

    let mut diagnostics = Vec::new();
    for facts in &ordered_locals {
        collect_unknown_call_diagnostics(facts, &route_table, &mut diagnostics);
    }
    let mut visited_libraries: BTreeSet<&str> = BTreeSet::new();
    for facts in &ordered_locals {
        for lib_path in &facts.expanded_library_paths {
            if !visited_libraries.insert(lib_path.as_str()) {
                continue;
            }
            if let Some(lib_facts) = library_by_path.get(lib_path.as_str()) {
                collect_unknown_call_diagnostics(lib_facts, &route_table, &mut diagnostics);
            }
        }
    }

    SummaryPackageCheckOutcome::Checked(SummaryPackageCheckResult {
        route_table,
        diagnostics,
    })
}

fn collect_module_fallbacks(
    facts: &ModuleRouteFacts,
    paired_summary: Option<&DeclarationSummary>,
    fallbacks: &mut Vec<PackageCheckFallbackReason>,
) {
    if facts.unsupported.has_cli_metadata {
        fallbacks.push(PackageCheckFallbackReason::CliMountMetadata {
            module: facts.module.clone(),
            source_path: facts.source_path.clone(),
        });
    }
    if facts.unsupported.is_test_root {
        fallbacks.push(PackageCheckFallbackReason::TestRootMetadata {
            module: facts.module.clone(),
            source_path: facts.source_path.clone(),
        });
    }
    if facts.unsupported.has_device_source_bodies {
        fallbacks.push(PackageCheckFallbackReason::KernelOrDeviceMetadata {
            module: facts.module.clone(),
            source_path: facts.source_path.clone(),
            detail: "device_source_bodies".to_owned(),
        });
    }
    if facts.unsupported.has_nucleum_items {
        fallbacks.push(PackageCheckFallbackReason::KernelOrDeviceMetadata {
            module: facts.module.clone(),
            source_path: facts.source_path.clone(),
            detail: "nucleum_metadata".to_owned(),
        });
    }
    for req in &facts.unsupported.kernel_requirements {
        fallbacks.push(PackageCheckFallbackReason::KernelOrDeviceMetadata {
            module: facts.module.clone(),
            source_path: facts.source_path.clone(),
            detail: format!("{req:?}"),
        });
    }

    match &facts.definitions {
        MetadataPresence::Unavailable => {
            fallbacks.push(PackageCheckFallbackReason::UnavailableRouteDefinitions {
                module: facts.module.clone(),
                source_path: facts.source_path.clone(),
            });
        }
        MetadataPresence::Known(defs) => {
            for (key, def) in defs {
                if key != &def.export.route {
                    fallbacks.push(PackageCheckFallbackReason::InvalidModuleFacts {
                        module: facts.module.clone(),
                        detail: format!(
                            "route definition key `{key}` does not match export route `{}`",
                            def.export.route
                        ),
                    });
                }
                if def.span.is_unavailable() {
                    fallbacks.push(PackageCheckFallbackReason::UnavailableRouteSpan {
                        module: facts.module.clone(),
                        source_path: facts.source_path.clone(),
                        route: key.clone(),
                    });
                }
            }
            if let Some(summary) = paired_summary {
                let fact_keys: BTreeSet<&str> = defs.keys().map(String::as_str).collect();
                let summary_keys: BTreeSet<&str> =
                    summary.routes.keys().map(String::as_str).collect();
                for route in fact_keys.symmetric_difference(&summary_keys) {
                    fallbacks.push(PackageCheckFallbackReason::SummaryRouteDrift {
                        module: facts.module.clone(),
                        source_path: facts.source_path.clone(),
                        route: (*route).to_owned(),
                    });
                }
            }
        }
    }

    if facts.use_sites.is_unavailable() {
        fallbacks.push(PackageCheckFallbackReason::UnavailableRouteUseSites {
            module: facts.module.clone(),
            source_path: facts.source_path.clone(),
        });
    }
}

fn merge_module_facts(builder: &mut RouteTableBuilder, facts: &ModuleRouteFacts) {
    let Some(defs) = facts.definitions.as_known() else {
        return;
    };
    let origin = RouteOrigin {
        package: facts.package_name.clone(),
        path: PathBuf::from(&facts.source_path),
    };
    let routes: BTreeMap<String, RouteExport> = defs
        .iter()
        .filter_map(|(route_key, def)| {
            let span = def.span.as_known()?.to_lexer_span();
            Some((
                route_key.clone(),
                def.export.to_route_export_with_span(span),
            ))
        })
        .collect();
    builder.merge_module(&origin, &routes);
}

fn collect_unknown_call_diagnostics(
    facts: &ModuleRouteFacts,
    route_table: &RouteTable,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let Some(use_sites) = facts.use_sites.as_known() else {
        return;
    };
    let path = Path::new(&facts.source_path);
    for use_site in use_sites {
        if !route_table.serves(&use_site.route)
            && !radix_module::semantic::passes::routes::ad_route_is_reserved(&use_site.route)
            && !faber_leaf_routes::is_route(&use_site.route)
        {
            diagnostics.push(unknown_route_diagnostic(
                path,
                &use_site.route,
                use_site.span.to_lexer_span(),
            ));
        }
    }
}

fn build_definition_facts(
    module: &LogicalModuleId,
    origin_kind: RouteModuleOrigin,
    file_interface: &FileInterface,
    export_names: &[String],
    routes: &BTreeMap<String, RouteExport>,
    unsupported: &mut ModuleUnsupportedFlags,
) -> MetadataPresence<BTreeMap<String, RouteDefinitionFact>> {
    let mut temp_interface = match origin_kind {
        RouteModuleOrigin::Local => file_interface.clone(),
        RouteModuleOrigin::Library => {
            let mut interface = file_interface.clone();
            interface.routes.clone_from(routes);
            interface
        }
    };
    if matches!(origin_kind, RouteModuleOrigin::Local) {
        temp_interface.routes.clone_from(routes);
    }
    if temp_interface
        .device_source_bodies
        .as_ref()
        .is_some_and(radix_module::file_interface::DeviceSourceBodies::is_empty)
    {
        temp_interface.device_source_bodies = None;
    }

    let Ok(summary) = DeclarationSummary::from_file_interface(module.clone(), &temp_interface)
    else {
        return MetadataPresence::Unavailable;
    };
    unsupported.merge_from_summary(&summary);

    let exported: BTreeSet<&str> = export_names
        .iter()
        .map(String::as_str)
        .chain(file_interface.exports.keys().map(String::as_str))
        .collect();

    let mut defs = BTreeMap::new();
    for (route_key, summary_route) in summary.routes {
        let Some(raw_route) = routes.get(&route_key) else {
            return MetadataPresence::Unavailable;
        };
        let visibility = if exported.contains(summary_route.handler.as_str()) {
            RouteHandlerVisibility::Public
        } else {
            RouteHandlerVisibility::Private
        };
        defs.insert(
            route_key,
            RouteDefinitionFact {
                export: summary_route,
                visibility,
                span: MetadataPresence::Known(RouteSpan::from_lexer_span(raw_route.span)),
            },
        );
    }
    MetadataPresence::Known(defs)
}

fn collect_route_use_sites(analysis: &AnalyzedModule) -> Vec<RouteUseSiteFact> {
    struct Collector<'a> {
        analysis: &'a AnalyzedModule,
        use_sites: Vec<RouteUseSiteFact>,
    }

    impl HirVisitor for Collector<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Route { route, .. } = &expr.kind {
                self.use_sites.push(RouteUseSiteFact {
                    route: self.analysis.interner.resolve(*route).to_owned(),
                    span: RouteSpan::from_lexer_span(expr.span),
                });
            }
            walk_expr(self, expr);
        }
    }

    let mut collector = Collector {
        analysis,
        use_sites: Vec::new(),
    };
    collector.visit_program(&analysis.hir);
    collector.use_sites
}

fn has_hir_test_functions(hir: &HirModule) -> bool {
    hir.items.iter().any(|item| {
        matches!(
            &item.kind,
            HirItemKind::Function(function) if function.test.is_some()
        )
    })
}

#[cfg(feature = "hir-fhir")]
fn module_has_nucleum_metadata(analysis: &AnalyzedModule, relative_path: &str) -> bool {
    match radix_module::hir::package::collect_nucleum_metadata(analysis, relative_path) {
        Ok(metadata) => !metadata.items.is_empty(),
        Err(_) => true,
    }
}

#[cfg(not(feature = "hir-fhir"))]
const fn module_has_nucleum_metadata(_analysis: &AnalyzedModule, _relative_path: &str) -> bool {
    true
}

const fn is_kernel_or_device_requirement(requirement: &LiveProviderRequirement) -> bool {
    matches!(
        requirement,
        LiveProviderRequirement::DeviceSourceBodies
            | LiveProviderRequirement::KernelBody { .. }
            | LiveProviderRequirement::EligibilityProofBody { .. }
            | LiveProviderRequirement::InvalidEligibilityContract { .. }
    )
}

fn relative_or_normalized_string(root: &Path, path: &Path) -> String {
    if let Ok(rel) = path.strip_prefix(root) {
        let joined = rel
            .components()
            .filter_map(|component| match component {
                std::path::Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("/");
        if !joined.is_empty() {
            return joined;
        }
    }
    path.file_name().map_or_else(
        || "module.fab".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

#[cfg(test)]
#[path = "package_checks_test.rs"]
mod package_checks_test;
