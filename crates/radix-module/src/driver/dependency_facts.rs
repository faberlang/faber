//! Revision-bound dependency-fact accessors and invalidation on [`AnalyzedModule`].
//!
//! Derives [`DependencyFactTable`] rows directly from complete typed HIR, matching
//! arenas, and `presentation` (preserving pre-alias `route-text` spellings) rather
//! than bloating FHIR wire formats. Every returned or cached table is wrapped in
//! [`ValidatedDependencyFacts`] bound to module identity, analysis stamp, module
//! revision, provider/interface revision, type arena revision, and carrier origin.

use super::{AnalyzedModule, CarriedProviderUnit, ProviderUnitView};
use crate::hir::{HirItemKind, LibraryRegistry};
use crate::semantic::dependency_facts::{
    DependencyAnalysisInput, DependencyEvidenceOrigin, DependencyFactInvalidation, DependencyFactProvenance,
    DependencyModuleKey, GAP_DEFAULT_OR_EMPTY, GAP_IMPORTED_AD_ROUTES, GAP_LOSSY_RESOLVER_SYMBOLS,
    GAP_MISSING_PACKAGE_IDENTITIES, GAP_MISSING_PRESENTATION, GAP_REDUCED_PROVIDER_UNIT, ValidatedDependencyFacts,
    compute_module_revision, compute_type_arena_revision, hash_provider_revisions,
};
use std::collections::{BTreeMap, BTreeSet};

impl AnalyzedModule {
    /// Compute the live [`DependencyFactProvenance`] stamp for this module's current state.
    #[must_use]
    pub fn dependency_facts_provenance(&self) -> DependencyFactProvenance {
        let unit_module = self
            .package_import_identities
            .as_ref()
            .map_or(DependencyModuleKey::LocalUnit, DependencyModuleKey::from_package_unit);
        let presentation = self.presentation_attached.then_some(&self.presentation);
        let module_revision = compute_module_revision(&self.hir, &self.libraries, &self.interner, presentation);
        let type_arena_revision = compute_type_arena_revision(&self.types);
        let provider_revision = compute_provider_revision(self);

        let mut irrecoverable_gaps = BTreeSet::new();
        match self.dependency_facts_origin {
            DependencyEvidenceOrigin::Live => {}
            DependencyEvidenceOrigin::ReloadedSnapshot => {
                irrecoverable_gaps.insert(GAP_IMPORTED_AD_ROUTES.to_owned());
                irrecoverable_gaps.insert(GAP_LOSSY_RESOLVER_SYMBOLS.to_owned());
            }
            DependencyEvidenceOrigin::UnverifiedLoaded => {
                irrecoverable_gaps.insert(GAP_IMPORTED_AD_ROUTES.to_owned());
                irrecoverable_gaps.insert(GAP_LOSSY_RESOLVER_SYMBOLS.to_owned());
                irrecoverable_gaps.insert(GAP_REDUCED_PROVIDER_UNIT.to_owned());
            }
            DependencyEvidenceOrigin::DefaultOrEmpty => {
                irrecoverable_gaps.insert(GAP_DEFAULT_OR_EMPTY.to_owned());
            }
        }

        if !self.presentation_attached {
            irrecoverable_gaps.insert(GAP_MISSING_PRESENTATION.to_owned());
        }

        if self.package_import_identities.is_none() && has_non_library_import(self) {
            irrecoverable_gaps.insert(GAP_MISSING_PACKAGE_IDENTITIES.to_owned());
        }

        DependencyFactProvenance {
            unit_module,
            analysis_stamp: self.analysis_stamp.get(),
            module_revision,
            provider_revision,
            type_arena_revision,
            origin: self.dependency_facts_origin,
            presentation_attached: self.presentation_attached,
            irrecoverable_gaps,
        }
    }

    /// Analyze direct dependency facts with `presentation` (when attached) and bind them to live provenance.
    #[must_use]
    pub fn dependency_facts(&self) -> ValidatedDependencyFacts {
        let provenance = self.dependency_facts_provenance();
        let input = DependencyAnalysisInput {
            hir: &self.hir,
            types: &self.types,
            resolver: &self.resolver,
            libraries: &self.libraries,
            qualified_identities: &self.qualified_identities,
            package_import_identities: self.package_import_identities.as_ref(),
            interner: &self.interner,
        };
        let presentation = self.presentation_attached.then_some(&self.presentation);
        ValidatedDependencyFacts::analyze(&input, presentation, provenance)
    }

    /// Rebuild and cache provenance-bound dependency facts on this module.
    pub fn refresh_dependency_facts(&mut self) -> &ValidatedDependencyFacts {
        let fresh = self.dependency_facts();
        self.dependency_facts_cache.insert(fresh)
    }

    /// Return cached dependency facts ONLY when they still validate against current provenance.
    ///
    /// Stale, mutated, remapped, or provider-changed modules return `None` (cache miss).
    #[must_use]
    pub fn cached_dependency_facts(&self) -> Option<&ValidatedDependencyFacts> {
        let cached = self.dependency_facts_cache.as_ref()?;
        let expected = self.dependency_facts_provenance();
        cached.validate_against(&expected).is_ok().then_some(cached)
    }

    /// Validate an externally held [`ValidatedDependencyFacts`] against this module's live state.
    ///
    /// # Errors
    /// Returns [`DependencyFactInvalidation`] if any binding field changed or is missing.
    pub fn validate_dependency_facts(
        &self,
        facts: &ValidatedDependencyFacts,
    ) -> Result<(), DependencyFactInvalidation> {
        let expected = self.dependency_facts_provenance();
        facts.validate_against(&expected)
    }

    /// Drop any cached dependency facts after HIR rewriting, qualification, or pruning.
    pub fn invalidate_dependency_facts(&mut self) {
        self.dependency_facts_cache = None;
    }
}

fn has_non_library_import(unit: &AnalyzedModule) -> bool {
    unit.hir.items.iter().any(|item| {
        let HirItemKind::Import(import) = &item.kind else {
            return false;
        };
        if import.target.is_some() {
            return false;
        }
        import.items.iter().any(|entry| {
            !unit.libraries.bindings.contains_key(&entry.def_id) && !unit.libraries.items.contains_key(&entry.def_id)
        })
    })
}

#[cfg(feature = "hir-fhir")]
struct Sha256Flavor(handroll::Sha256);

#[cfg(feature = "hir-fhir")]
impl postcard::ser_flavors::Flavor for Sha256Flavor {
    type Output = String;

    #[inline]
    fn try_extend(&mut self, data: &[u8]) -> postcard::Result<()> {
        self.0.update(data);
        Ok(())
    }

    #[inline]
    fn try_push(&mut self, data: u8) -> postcard::Result<()> {
        self.0.update(&[data]);
        Ok(())
    }

    fn finalize(self) -> postcard::Result<Self::Output> {
        Ok(self.0.finalize_hex())
    }
}

#[cfg(feature = "hir-fhir")]
fn resolver_snapshot_digest(resolver: &crate::semantic::Resolver) -> Option<String> {
    let snapshot = crate::hir::resolver_snapshot::resolver_to_snapshot(resolver);
    let mut hasher = handroll::Sha256::new();
    hasher.update(b"faber.dependency-facts.resolver-snapshot.v1\0");
    postcard::serialize_with_flavor(&snapshot, Sha256Flavor(hasher)).ok()
}

pub(super) fn compute_provider_revision(unit: &AnalyzedModule) -> String {
    let mut entries = Vec::new();
    let mut visited: BTreeMap<usize, String> = BTreeMap::new();
    collect_provider_view_entries(&unit.provider_units, "carried", &mut visited, &mut entries);

    // Include qualified identities sorted deterministically.
    let mut qids: Vec<(u32, String, String)> = unit
        .qualified_identities
        .iter()
        .map(|(def_id, qid)| (def_id.0, qid.display_key(), format!("{:?}", qid.kind)))
        .collect();
    qids.sort();
    for (idx, (def_id, key, kind)) in qids.into_iter().enumerate() {
        entries.push((format!("qid:{idx}"), format!("{def_id}:{kind}:{key}")));
    }

    // Include full resolver snapshot when `hir-fhir` is enabled so conversion rows,
    // canonical names, type_params bounds/defaults, module bindings, and nominal maps
    // all participate in invalidation.
    #[cfg(feature = "hir-fhir")]
    {
        let Some(digest) = resolver_snapshot_digest(&unit.resolver) else {
            return String::new();
        };
        entries.push(("resolver_snapshot".to_owned(), digest));
    }

    // Include resolver-visible imported nominal identities, methods, function exports,
    // and @ ad routes (covers non-`hir-fhir` builds and live `imported_ad_routes`,
    // which are omitted from `ResolverSnapshot`).
    let mut nominals: Vec<String> = unit
        .resolver
        .imported_nominal_identities()
        .map(|(def_id, kind, identity, name)| {
            format!(
                "{}:{kind:?}:{}:{}:{:?}:{}",
                def_id.0,
                identity.provider,
                identity.package.as_deref().unwrap_or(""),
                identity.module_path,
                unit.interner.resolve(name)
            )
        })
        .collect();
    nominals.sort();
    for (idx, row) in nominals.into_iter().enumerate() {
        entries.push((format!("nominal:{idx}"), row));
    }

    let mut methods: Vec<String> = unit
        .resolver
        .imported_file_method_identities()
        .into_iter()
        .map(|(cb, owner, ns, surf, method)| {
            format!(
                "{}:{}:{}:{}:{}",
                cb.0,
                owner.0,
                unit.interner.resolve(ns),
                unit.interner.resolve(surf),
                unit.interner.resolve(method)
            )
        })
        .collect();
    methods.sort();
    for (idx, row) in methods.into_iter().enumerate() {
        entries.push((format!("method:{idx}"), row));
    }

    let mut routes: Vec<String> = unit
        .resolver
        .imported_ad_routes()
        .iter()
        .map(|r| {
            format!(
                "{}:{:?}:{}:{}",
                unit.interner.resolve(r.route),
                r.kind,
                r.external,
                r.error.is_some()
            )
        })
        .collect();
    routes.sort();
    for (idx, row) in routes.into_iter().enumerate() {
        entries.push((format!("ad_route:{idx}"), row));
    }

    let mut ns_exports: Vec<String> = unit
        .resolver
        .file_interface_namespaces()
        .map(|ns| {
            let mut members: Vec<String> = unit
                .resolver
                .namespace_file_export_names(ns)
                .into_iter()
                .map(|m| unit.interner.resolve(m).to_owned())
                .collect();
            members.sort();
            let mut fns: Vec<String> = unit
                .resolver
                .namespace_file_function_exports(ns)
                .into_iter()
                .map(|(m, sig)| {
                    format!(
                        "{}:tp{:?}:p{:?}:r{:?}:e{:?}:a{}:g{}",
                        unit.interner.resolve(m),
                        sig.type_params,
                        sig.params,
                        sig.ret,
                        sig.err,
                        sig.is_async,
                        sig.is_generator
                    )
                })
                .collect();
            fns.sort();
            format!(
                "{}|id:{:?}|m:{}|f:{}",
                unit.interner.resolve(ns),
                unit.resolver.namespace_file_identity(ns),
                members.join(","),
                fns.join(",")
            )
        })
        .collect();
    ns_exports.sort();
    for (idx, row) in ns_exports.into_iter().enumerate() {
        entries.push((format!("ns_iface:{idx}"), row));
    }

    if let Some(pkg) = &unit.package_import_identities {
        entries.push(("pkg_product".to_owned(), pkg.product.clone()));
        entries.push(("pkg_module".to_owned(), pkg.module_segments.join("::")));
        for (alias, segments) in &pkg.imports {
            entries.push((format!("pkg_import:{alias}"), segments.join("::")));
        }
    }

    hash_provider_revisions(&entries)
}

fn collect_provider_view_entries(
    view: &ProviderUnitView,
    prefix: &str,
    visited: &mut BTreeMap<usize, String>,
    out: &mut Vec<(String, String)>,
) {
    let empty_libs = LibraryRegistry::default();
    for (import_path, carried) in view.iter() {
        let key = format!("{prefix}/{import_path}");
        match carried {
            CarriedProviderUnit::Failed { message } => {
                out.push((key, format!("failed:{message}")));
            }
            CarriedProviderUnit::Unit(shared) => {
                let ptr = std::sync::Arc::as_ptr(shared) as usize;
                if let Some(first_key) = visited.get(&ptr) {
                    out.push((key, format!("cycle:{first_key}")));
                    continue;
                }
                visited.insert(ptr, key.clone());
                let guard = shared
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mod_rev = compute_module_revision(&guard.hir, &empty_libs, &guard.interner, None);
                let ty_rev = compute_type_arena_revision(&guard.types);
                #[cfg(feature = "hir-fhir")]
                let res_rev = resolver_snapshot_digest(&guard.resolver).unwrap_or_default();
                #[cfg(not(feature = "hir-fhir"))]
                let res_rev = String::new();
                out.push((key.clone(), format!("unit:{mod_rev}:{ty_rev}:{res_rev}")));
                collect_provider_view_entries(&guard.nested, &key, visited, out);
            }
        }
    }
}

#[cfg(all(test, feature = "hir-fhir"))]
#[path = "dependency_facts_reload_test.rs"]
mod reload_tests;
