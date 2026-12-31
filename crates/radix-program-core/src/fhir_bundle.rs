//! FHIR bundle reader and neutral analysis-policy helpers.

use radix_hir_fhir::decode_sexp;
pub use radix_hir_fhir::{BUNDLE_SCHEMA_VERSION, BundleManifest, BundleModule, SCHEMA_VERSION};
use radix_module::driver::{Config, split_frontmatter};
use std::fs;
use std::path::{Component, Path};

/// File name of the manifest indexing the bundled `.fab` documents.
pub const BUNDLE_MANIFEST_FILE: &str = "faber-hir.toml";

/// Bundle cache refusal, distinguishing stale source caches from malformed packages.
#[derive(Debug)]
pub enum BundleLoadError {
    /// Source or an older schema requires source analysis.
    Stale(String),
    /// The bundle is malformed or cannot be read.
    Invalid(String),
}

impl std::fmt::Display for BundleLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stale(detail) | Self::Invalid(detail) => f.write_str(detail),
        }
    }
}

impl std::error::Error for BundleLoadError {}

/// Load a bundle and reconstruct its analyzed units without analyzing source.
pub fn load_bundle(
    root: &Path,
) -> Result<radix_module::hir::package::LoadedHirPackage, BundleLoadError> {
    use radix_module::hir::package::{
        LoadedHirModule, LoadedHirPackage, nucleum_metadata_from_loaded_modules,
    };
    let invalid = |error: String| BundleLoadError::Invalid(error);
    let text =
        fs::read_to_string(root.join(BUNDLE_MANIFEST_FILE)).map_err(|e| invalid(e.to_string()))?;
    let index: BundleManifest =
        toml::from_str(&text).map_err(|e: toml::de::Error| invalid(e.to_string()))?;
    let canonical_root = root.canonicalize().map_err(|e| invalid(e.to_string()))?;
    if index.modules.iter().all(|module| !module.is_entry) {
        let manifest = crate::manifest::read_manifest(&root.join(crate::MANIFEST_FILE))
            .map_err(|e| invalid(e.message.clone()))?;
        let entry = Path::new(&index.entry_path);
        if manifest.build.kind != "lib"
            || !entry
                .components()
                .all(|c| matches!(c, Component::Normal(_)))
            || !root
                .join(entry)
                .canonicalize()
                .is_ok_and(|path| path.starts_with(&canonical_root))
        {
            return Err(invalid(
                "entryless bundle is not a library with a safe source path".to_owned(),
            ));
        }
        radix_hir_fhir::package::validate_library_bundle_manifest(&index)
            .map_err(|e| invalid(e.to_string()))?;
    } else {
        radix_hir_fhir::validate_bundle_manifest(&index).map_err(|e| invalid(e.to_string()))?;
    }
    let mut modules = Vec::with_capacity(index.modules.len());
    for record in index.modules {
        let path = Path::new(&record.path);
        if path.as_os_str().is_empty()
            || !path.components().all(|c| matches!(c, Component::Normal(_)))
        {
            return Err(invalid(format!(
                "unsafe bundle module path: {}",
                record.path
            )));
        }
        let path = root
            .join(path)
            .canonicalize()
            .map_err(|e| invalid(e.to_string()))?;
        if !path.starts_with(&canonical_root) {
            return Err(invalid(format!(
                "bundle module escapes root: {}",
                record.path
            )));
        }
        if record.unit_schema_version < SCHEMA_VERSION {
            return Err(BundleLoadError::Stale(format!(
                "old unit schema: {}",
                record.path
            )));
        }
        if record.unit_schema_version != SCHEMA_VERSION {
            return Err(invalid(format!("unsupported unit schema: {}", record.path)));
        }
        let document = fs::read_to_string(path).map_err(|e| invalid(e.to_string()))?;
        let split = split_frontmatter(&document).map_err(|e| invalid(e.to_string()))?;
        let section = split
            .hir_section()
            .ok_or_else(|| BundleLoadError::Stale(format!("missing HIR: {}", record.path)))?;
        if section.digest != record.freshness_stamp.as_deref()
            || bundle_section_prefix_hash(&document, &section).as_deref()
                != Some(record.source_hash.as_str())
        {
            return Err(BundleLoadError::Stale(format!(
                "stale HIR: {}",
                record.path
            )));
        }
        let artifact = decode_sexp(section.content).map_err(|e| match e {
            radix_hir_fhir::HirArtifactError::UnsupportedSchemaVersion { found, expected }
                if found < expected =>
            {
                BundleLoadError::Stale(format!("old unit schema: {}", record.path))
            }
            other => invalid(other.to_string()),
        })?;
        if artifact.source_identity.content_hash != record.source_hash
            || artifact.source_identity.relative_path != record.path
        {
            return Err(invalid(format!("unit identity mismatch: {}", record.path)));
        }
        let unit = radix_module::hir::artifact::load_package_unit_sexp(section.content)
            .map_err(|e| invalid(e.to_string()))?;
        modules.push(LoadedHirModule {
            relative_path: record.path,
            module_segments: record.module_segments,
            is_entry: record.is_entry,
            export_names: record.export_names,
            local_links: record.local_links,
            library_imports: record.library_imports,
            unit,
        });
    }
    let nucleum =
        nucleum_metadata_from_loaded_modules(&modules).map_err(|e| invalid(e.to_string()))?;
    Ok(LoadedHirPackage {
        identity: index.identity,
        entry_path: index.entry_path,
        entry_frontmatter: index.entry_frontmatter,
        dependencies: index.dependencies,
        modules,
        nucleum,
    })
}

/// Target qualification is reapplied at admission; the remaining analysis policy is not.
pub fn bundle_analysis_policy_is_neutral(config: &Config) -> bool {
    !config.edition_explicit
        && config.edition == radix_module::diagnostics::Edition::DEFAULT
        && config.diagnostic_policy == radix_module::driver::DiagnosticPolicy::default()
        && !config.identity_library_member_surfaces
        && !config.allow_bodyless_functions
        && config.import_path_templates.is_none()
        && config.complexity_budget.is_none()
        && config.kernel_complexity_budget.is_none()
        && config.header_comment_budget.is_none()
        && !config.deny_kernel_tiers
        && !config.deterministic_kernels
        && !config.providers_none
        && !config.defer_imported_praefixum
        && config.preserve_imported_param_access_markers
        && !config.keep_authored_constants
        && config.cross_module_numeric_specialize == Default::default()
        && config.device_mode == radix_module::driver::DeviceMode::Explicit
        && !config.has_explicit_target_bindings()
        && config.lint_annotation_bindings.is_empty()
}

/// Compute the portable bundle reader-policy digest from a reader pack and manifest bytes.
pub fn bundle_reader_policy(
    reader: &radix_module::locale::LocalePack,
    manifest: &[u8],
) -> Option<String> {
    let image = postcard::to_allocvec(&reader.to_image()).ok()?;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(image.len() as u64).to_be_bytes());
    bytes.extend_from_slice(&image);
    bytes.extend_from_slice(manifest);
    Some(format!("bundle-v1:{}", handroll::sha256_hex(&bytes)))
}

/// Hash the authored prefix before `section`'s marker line when nothing non-whitespace follows `section`.
pub fn bundle_section_prefix_hash(
    document: &str,
    section: &radix_module::driver::IrSection<'_>,
) -> Option<String> {
    let start = document
        .split_inclusive('\n')
        .take(section.line.checked_sub(1)?)
        .map(str::len)
        .sum::<usize>();
    let end = section.byte_offset as usize + section.content.len();
    if !document.get(end..)?.trim().is_empty() {
        return None;
    }
    Some(handroll::sha256_hex(document.get(..start)?.as_bytes()))
}

/// Verify that an unstamped bundle HIR section matches the document's authored prefix,
/// has no trailing content after the section, and carries the expected package-relative
/// source identity.
pub fn unstamped_section_source_matches(
    document: &str,
    section: &radix_module::driver::IrSection<'_>,
    source_identity: &radix_hir_fhir::SourceIdentity,
    relative_path: &str,
) -> bool {
    if relative_path.is_empty()
        || source_identity.content_hash.is_empty()
        || source_identity.relative_path != relative_path
    {
        return false;
    }
    bundle_section_prefix_hash(document, section).as_deref()
        == Some(source_identity.content_hash.as_str())
}
