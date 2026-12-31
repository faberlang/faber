//! Core package discovery, manifest/lockfile parsing, source loading, import routing,
//! library resolution, and in-memory stdlib bundle support.

use std::path::PathBuf;

/// Thread-local counters recording per-phase module analysis activity.
pub mod analyze_phase_counts;
/// Resolve source package entrypoints and derive output build layouts from explicit paths.
pub mod discovery;
#[cfg(feature = "hir-fhir")]
/// FHIR bundle reader and neutral-policy helpers.
pub mod fhir_bundle;
/// Portable declaration/interface snapshots derived from analyzed module facts.
pub mod file_interface;
/// Parsed frontmatter/manifest conflict checks and entry test-selection defaults.
pub mod frontmatter;
/// Local/library import routing, local cycle detection, and CLI mount plans.
pub mod import_graph;
/// Explicit library resolution, dependency expansion, and analyzed interface caches.
pub mod library;
/// Compiler consumption and validation of installed dependency paths in `faber.lock`.
pub mod lockfile;
/// Compiler-relevant projection, parsing, and validation of `faber.toml`.
pub mod manifest;
/// Canonical containment checks for manifest-relative package member paths.
pub mod member_path;
/// Logical module identity derivation and source-name collision diagnostics.
pub mod modules;
#[cfg(all(feature = "hir-fhir", feature = "package-mir"))]
/// Build-time precompilation of `native/norma` into stamped `+++ sexp hir` / `+++ sexp mir` copies.
pub mod norma_precompile;
/// Lexical path normalization for graph keys, not a filesystem containment check.
pub mod paths;
/// Bounded source discovery, frontmatter peeling, reader selection, and parsing.
pub mod source_files;
/// In-memory standard library bundle and virtual source paths.
pub mod stdlib_bundle;
/// Include/exclude path matching for selecting package test-source roots.
pub mod test_sections;

/// Manifest filename shared by discovery and package-relative probes.
pub const MANIFEST_FILE: &str = "faber.toml";

/// Reserved output filename for a Python package's entry module.
pub const PYTHON_ENTRY_FILE: &str = "main.py";

/// Parsed package input with the source, reader context, and import bindings needed for analysis.
pub struct PackageFile {
    /// Lexically normalized source path used as a graph key; not necessarily canonical on disk.
    pub path: PathBuf,
    /// Ordered, sanitized logical module segments, possibly overridden by frontmatter `group`.
    pub module_segments: Vec<String>,
    /// Original on-disk source, including optional `+++` frontmatter.
    #[allow(dead_code)]
    pub raw_source: String,
    /// Peeled Faber body used for parse spans and semantic analysis; may be empty.
    pub source: String,
    /// Byte offset of `source` within [`PackageFile::raw_source`]; zero when no prefix was peeled.
    pub body_byte_offset: u32,
    /// Whether this unit is an authored program body; synthesized test units are not.
    pub has_program: bool,
    /// Portable IR payload ranges and marker digests, indexed into `raw_source`.
    pub ir_sections: Vec<radix_module::driver::SourceIrSectionRange>,
    /// Non-fatal pre-lex section findings (`W0005`, `W0006`) recorded while splitting `raw_source`.
    pub section_warnings: Vec<radix_module::driver::SectionWarning>,
    /// Parsed `+++` metadata, or `None` when absent; an empty metadata table can still be `Some`.
    pub frontmatter: Option<radix_module::driver::FileFrontmatter>,
    /// Reader pack selected before lexing, also reused for semantic analysis.
    pub locale_pack: Option<radix_module::locale::LocalePack>,
    /// Whether this file's pack came from an explicit source/manifest/CLI declaration.
    pub locale_declared: bool,
    /// Active Faber language edition resolved for this file's frontend analysis.
    pub edition: radix_module::diagnostics::Edition,
    /// Parsed body, with default import names already applied by the package loader.
    pub program: radix_module::syntax::Program,
    /// Symbol arena for `program`; must not be replaced by another file's interner.
    pub interner: radix_module::lexer::Interner,
    /// Direct provider-library bindings in source declaration order; empty when none were found.
    pub library_imports: Vec<LibraryImportBinding>,
    /// Transitive closure of [`PackageFile::library_imports`], dependencies first.
    pub expanded_library_imports: Vec<LibraryImportBinding>,
    /// Import path to target `regio` name for default-named imports.
    pub default_import_names: std::collections::BTreeMap<String, String>,
}

/// An import's visible binding or lookup key paired with its resolved library source identity.
#[derive(Clone)]
pub struct LibraryImportBinding {
    /// Visible alias/name for a namespace import, or the specifier lookup key for a selective one.
    pub binding: String,
    /// Whether the binding is a selective-import lookup key rather than a namespace.
    pub selective: bool,
    /// Source import visibility, preserved for file-namespace re-export wiring.
    #[allow(dead_code)]
    pub visibility: radix_module::syntax::Visibility,
    /// Byte span of the import declaration in its originating peeled source body.
    pub import_span: radix_module::lexer::Span,
    /// Provider/module identity and interface-source path, not a generated runtime artifact.
    pub module: crate::library::ResolvedLibraryModule,
}

/// Construct an error-severity package diagnostic with code `PKG001` and the supplied message.
pub fn package_diagnostic_error(
    message: impl Into<String>,
) -> radix_module::diagnostics::Diagnostic {
    radix_module::diagnostics::Diagnostic::from_id_bridged_with_message(
        radix_module::diagnostics::DiagnosticId::PackageBuildFailed,
        message,
    )
}

/// Construct the standard diagnostic for a local import analyzed out of topological order.
pub fn missing_local_interface_error(
    import_path: &str,
    path: &std::path::Path,
    span: radix_module::lexer::Span,
) -> radix_module::diagnostics::Diagnostic {
    package_diagnostic_error(format!(
        "local import `{import_path}` interface was not analyzed before importer"
    ))
    .with_arg("issue", "local_import_not_analyzed_before_importer")
    .with_file(path.display().to_string())
    .with_span(span)
}

/// Cross-module numeric specialization policy for `target`.
#[must_use]
pub fn package_numeric_specialize_policy(
    target: radix_module::codegen::Target,
) -> radix_module::driver::CrossModuleNumericSpecializePolicy {
    if target.supports_cross_module_numeric_specialize() {
        radix_module::driver::CrossModuleNumericSpecializePolicy::DeferToPackage
    } else {
        radix_module::driver::CrossModuleNumericSpecializePolicy::RefuseAndKeepTemplates
    }
}

/// Build a [`radix_module::driver::ProviderUnit`] from an analyzed module, capping provider diagnostics.
#[must_use]
pub fn provider_unit_from_analyzed(
    analysis: &radix_module::driver::AnalyzedModule,
) -> radix_module::driver::ProviderUnit {
    let mut diagnostics = analysis.diagnostics.clone();
    let _provider_summary = radix_module::cap_provider_diagnostics(&mut diagnostics);
    radix_module::driver::ProviderUnit {
        hir: analysis.hir.clone(),
        types: analysis.types.clone(),
        interner: analysis.interner.clone(),
        resolver: analysis.resolver.clone(),
        tensor_edge_policies: analysis.tensor_edge_policies.clone(),
        radix_lanes: analysis.radix_lanes.clone(),
        kernel_eligibility: analysis.kernel_eligibility.clone(),
        shape_obligations: analysis.shape_obligations.clone(),
        diagnostics,
        nested: analysis.provider_units.clone(),
        local_constant_facts: analysis.local_constant_facts.clone(),
    }
}

/// Check whether an analyzed module is a plain-host unit with no kernels, device roles,
/// or kernel-lowering-sensitive expressions.
#[cfg(feature = "package-mir")]
#[must_use]
pub fn is_plain_host_unit(analysis: &radix_module::driver::AnalyzedModule) -> bool {
    analysis.kernel_requirements.kernels.is_empty()
        && analysis.kernel_requirements.regions.is_empty()
        && analysis.kernel_eligibility.eligible_helpers().is_empty()
        && analysis.tensor_edge_policies.provider_impls.is_empty()
        && analysis
            .package_import_identities
            .as_ref()
            .is_none_or(|identities| identities.device_interfaces.is_empty())
        && radix_mir::device_roles_from_hir(&analysis.hir).is_empty()
        && !hir_uses_kernel_lowering_sensitive_expr(&analysis.hir)
}

#[cfg(feature = "package-mir")]
fn hir_uses_kernel_lowering_sensitive_expr(hir: &radix_module::hir::HirModule) -> bool {
    use radix_module::hir::visit::{HirVisitor, walk_expr, walk_program};

    struct SensitivityVisitor {
        sensitive: bool,
    }

    impl HirVisitor for SensitivityVisitor {
        fn visit_expr(&mut self, expr: &radix_module::hir::HirExpression) {
            if self.sensitive {
                return;
            }
            if matches!(
                expr.kind,
                radix_module::hir::HirExpressionKind::Scan { .. }
                    | radix_module::hir::HirExpressionKind::Reduction { .. }
                    | radix_module::hir::HirExpressionKind::CarriedReduce { .. }
            ) {
                self.sensitive = true;
                return;
            }
            walk_expr(self, expr);
        }
    }

    let mut visitor = SensitivityVisitor { sensitive: false };
    walk_program(&mut visitor, hir);
    visitor.sensitive
}

/// Check whether an analyzed library module is eligible for cached plain-host MIR lowering.
#[cfg(feature = "package-mir")]
#[must_use]
pub fn is_cacheable_plain_host_library_mir(
    analysis: &radix_module::driver::AnalyzedModule,
) -> bool {
    is_plain_host_unit(analysis)
        && !analysis.hir.items.iter().any(|item| match &item.kind {
            radix_module::hir::HirItemKind::Function(f) => !f.type_params.is_empty(),
            radix_module::hir::HirItemKind::Struct(s) => {
                !s.type_params.is_empty()
                    || s.methods.iter().any(|m| !m.func.type_params.is_empty())
            }
            radix_module::hir::HirItemKind::Enum(e) => !e.type_params.is_empty(),
            _ => false,
        })
}

/// Product manifest validation callback, invoked before source loading.
pub type ManifestValidator =
    fn(&crate::discovery::PackageSpec) -> Result<(), Box<radix_module::diagnostics::Diagnostic>>;

/// Construct a resolver from effective configuration and the package root.
pub type LibraryResolverForPackage =
    fn(
        &radix_module::driver::Config,
        &std::path::Path,
    ) -> Result<crate::library::LibraryResolver, Vec<radix_module::diagnostics::Diagnostic>>;

/// Product callbacks separating package analysis from product configuration policy.
#[derive(Clone, Copy)]
pub struct AnalysisSeams {
    /// Load the selected reader pack for an input path and optional locale name.
    pub locale_loader: crate::library::LocaleLoader,
    /// Apply product-view validation before compiler-view manifest loading.
    pub manifest_validator: ManifestValidator,
    /// Prepare library resolution after effective-config and package discovery.
    pub resolver_for_package: LibraryResolverForPackage,
}

/// Optional test-only file-read observer hook (no-op unless installed by tests).
#[doc(hidden)]
pub mod read_observer {
    use std::cell::RefCell;
    use std::path::Path;

    /// Source-read category reported to an installed test observer.
    #[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
    pub enum Kind {
        Root,
        Discovery,
        Body,
        Fingerprint,
    }

    type Hook = fn(Kind, &Path);

    thread_local! {
        static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    /// Install or clear the thread-local observer callback, returning the previous hook.
    pub fn install_hook(hook: Option<Hook>) -> Option<Hook> {
        HOOK.with(|slot| slot.replace(hook))
    }

    /// Forward one file-read event to the active thread-local observer, if any.
    pub fn record(kind: Kind, path: &Path) {
        HOOK.with(|slot| {
            if let Some(hook) = *slot.borrow() {
                hook(kind, path);
            }
        });
    }
}
