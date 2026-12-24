//! Build-time precompilation of `native/norma/src/**/*.fab` into stamped copies.
//!
//! Each Norma source module is analyzed through [`LibraryInterfaceCache`] under a policy-neutral
//! configuration and written into a caller-supplied output directory with a fresh
//! `+++ sexp hir sha256:<stamp>` section and, when eligible for plain-host library lowering, a
//! fresh `+++ sexp mir sha256:<stamp>` section. The input tree under `lib_root` is never mutated.

use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};

use radix_mir::sexp::serde_codec::{
    ARENA_SCHEMA_VERSION, decode_self_contained, encode_arena_document,
};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_module::codegen::Target;
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::{
    Config, PortableMirLoweringPolicy, body_after_hir_splice, portable_hir_freshness_stamp,
    portable_hir_imported_interface_digests, portable_mir_freshness_stamp, splice_hir_section,
    split_frontmatter,
};
use radix_semantic::locale::LocalePack;

use crate::LibraryImportBinding;
use crate::library::{
    LibraryInterfaceCache, LibraryResolver, library_cached_analysis,
    library_mir_import_contract_result,
};

/// Summary of one build-time Norma precompilation pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NormaPrecompileReport {
    /// Total `.fab` modules written under `out_src_dir` with `+++ sexp hir` sections.
    pub modules: usize,
    /// Modules that additionally received a `+++ sexp mir` section.
    pub mir_modules: usize,
}

thread_local! {
    static PRECOMPILE_EN_PACK: RefCell<Option<LocalePack>> = const { RefCell::new(None) };
}

struct EnPackGuard {
    previous: Option<LocalePack>,
}

impl EnPackGuard {
    fn install(pack: LocalePack) -> Self {
        let previous = PRECOMPILE_EN_PACK.with(|slot| slot.replace(Some(pack)));
        Self { previous }
    }
}

impl Drop for EnPackGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        PRECOMPILE_EN_PACK.with(|slot| {
            slot.replace(previous);
        });
    }
}

fn precompile_en_locale_loader(
    interface_path: &Path,
    locale: Option<&str>,
) -> Result<Option<LocalePack>, Box<Diagnostic>> {
    match locale {
        None | Some("en") => PRECOMPILE_EN_PACK.with(|slot| {
            slot.borrow().clone().map(Some).ok_or_else(|| {
                Box::new(
                    crate::package_diagnostic_error(
                        "norma precompiler missing installed English reader locale pack",
                    )
                    .with_file(interface_path.display().to_string()),
                )
            })
        }),
        Some(other) => Err(Box::new(
            crate::package_diagnostic_error(format!(
                "norma precompiler expects reader locale `en`, found `{other}`"
            ))
            .with_file(interface_path.display().to_string()),
        )),
    }
}

/// Precompile every `.fab` module under `lib_root/norma/src` into `out_src_dir`, writing copies
/// with fresh, policy-neutral `+++ sexp hir` sections and (for plain-host eligible modules)
/// `+++ sexp mir` sections.
///
/// The source tree under `lib_root` is read-only; no files under `lib_root` are created or
/// modified.
///
/// # Errors
///
/// Returns a descriptive error string if Norma sources, `faber.toml`, analysis, encoding, or
/// output writes fail.
pub fn precompile_norma_sources(
    lib_root: &Path,
    out_src_dir: &Path,
    en_pack: &LocalePack,
) -> Result<NormaPrecompileReport, String> {
    process_norma_sources(lib_root, Some(out_src_dir), en_pack, &mut |_, _| Ok(()))
}

/// Visit each successfully lowered plain-host module without encoding or
/// writing portable artifacts.
///
/// The callback receives the path relative to `norma/src`, without the
/// extension, and its MIR and symbol arena. Callback errors abort the pass.
///
/// # Errors
///
/// Returns an error if module discovery, analysis, or the callback fails.
pub fn visit_norma_mir(
    lib_root: &Path,
    en_pack: &LocalePack,
    visit: &mut impl FnMut(&str, &radix_mir_lower::lower::LoweredMirUnit<'_>) -> Result<(), String>,
) -> Result<(), String> {
    process_norma_sources(lib_root, None, en_pack, visit)?;
    Ok(())
}

fn process_norma_sources(
    lib_root: &Path,
    out_src_dir: Option<&Path>,
    en_pack: &LocalePack,
    visit: &mut impl FnMut(&str, &radix_mir_lower::lower::LoweredMirUnit<'_>) -> Result<(), String>,
) -> Result<NormaPrecompileReport, String> {
    let norma_root = lib_root.join("norma");
    let norma_src = norma_root.join("src");
    let policy = if out_src_dir.is_some() {
        let manifest_path = norma_root.join(crate::MANIFEST_FILE);
        let manifest_bytes = fs::read(&manifest_path)
            .map_err(|err| format!("read {}: {err}", manifest_path.display()))?;
        Some(
            crate::fhir::bundle_reader_policy(en_pack, &manifest_bytes)
                .ok_or_else(|| "encode norma bundle reader policy failed".to_owned())?,
        )
    } else {
        None
    };

    let mut rel_files = Vec::new();
    collect_fab_files(&norma_src, &norma_src, &mut rel_files)?;
    rel_files.sort();
    if rel_files.is_empty() {
        return Err(format!(
            "no .fab modules found under {}",
            norma_src.display()
        ));
    }

    let config = Config::default()
        .with_target(Target::HirFhir)
        .with_library_home(lib_root.to_path_buf());
    debug_assert!(crate::fhir::bundle_analysis_policy_is_neutral(&config));

    let _guard = EnPackGuard::install(en_pack.clone());
    let resolver = LibraryResolver::new(lib_root.to_path_buf());
    let mut cache =
        LibraryInterfaceCache::with_config(&config).with_locale_loader(precompile_en_locale_loader);

    let mut mir_modules = 0usize;
    for rel in &rel_files {
        let rel_unix = rel.to_string_lossy().replace('\\', "/");
        let module_path = rel_unix
            .strip_suffix(".fab")
            .ok_or_else(|| format!("expected .fab path, got {rel_unix}"))?;
        let specifier = format!("norma:{module_path}");
        let resolved = resolver
            .resolve(&specifier)
            .map_err(|err| format!("resolve {specifier}: {err:?}"))?
            .ok_or_else(|| format!("resolve {specifier}: module not found"))?;
        let binding = module_path
            .rsplit('/')
            .next()
            .unwrap_or(module_path)
            .to_owned();
        let import = LibraryImportBinding {
            binding,
            selective: false,
            visibility: radix_module::syntax::Visibility::Private,
            import_span: radix_module::lexer::Span::default(),
            module: resolved,
        };

        let contract = library_mir_import_contract_result(&import, &resolver, &mut cache)
            .map_err(|diag| format!("rebuild import contract for {specifier}: {diag:?}"))?;
        let analysis = library_cached_analysis(&import, &resolver, &mut cache)
            .map_err(|diag| format!("analyze {specifier}: {diag:?}"))?;

        let Some(out_src_dir) = out_src_dir else {
            if crate::mir::lower::is_cacheable_plain_host_library_mir(&analysis)
                && let Ok(lowered) = lower_analyzed_unit(
                    analysis.application_view(),
                    MirLoweringOptions::canonical(),
                )
            {
                visit(module_path, &lowered)?;
                mir_modules += 1;
            }
            continue;
        };
        let source_path = norma_src.join(rel);
        let source = fs::read_to_string(&source_path)
            .map_err(|err| format!("read {}: {err}", source_path.display()))?;
        let (stamped, has_mir) = stamp_norma_module(
            &specifier,
            &rel_unix,
            &source,
            &analysis,
            &contract,
            policy.as_deref().expect("portable artifact policy"),
        )?;
        if has_mir {
            mir_modules += 1;
        }

        let dest = out_src_dir.join(rel);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| format!("create {}: {err}", parent.display()))?;
        }
        fs::write(&dest, stamped).map_err(|err| format!("write {}: {err}", dest.display()))?;
    }

    Ok(NormaPrecompileReport {
        modules: rel_files.len(),
        mir_modules,
    })
}

fn stamp_norma_module(
    specifier: &str,
    rel_unix: &str,
    source: &str,
    analysis: &radix_module::driver::AnalyzedModule,
    contract: &radix_module::driver::ModuleImportContract,
    policy: &str,
) -> Result<(String, bool), String> {
    let source_hash = handroll::sha256_hex(source.as_bytes());
    let artifact_path = format!("src/{rel_unix}");
    let mut artifact =
        radix_module::hir::serialize::from_analyzed(analysis, &source_hash, &artifact_path);
    artifact.analysis_stamp = 0;
    artifact.portable_policy = policy.to_owned();

    let hir_payload = radix_hir_fhir::encode_sexp(&artifact)
        .map_err(|err| format!("encode HIR sexp for {specifier}: {err}"))?;
    radix_hir_fhir::decode_sexp(&hir_payload)
        .map_err(|err| format!("verify HIR sexp for {specifier}: {err}"))?;

    let split = split_frontmatter(source)
        .map_err(|err| format!("split frontmatter for {specifier}: {err}"))?;
    let body = body_after_hir_splice(source, &split);
    let digests =
        portable_hir_imported_interface_digests(&analysis.hir, &analysis.interner, contract)
            .ok_or_else(|| format!("compute imported interface digests for {specifier}"))?;
    let hir_stamp = portable_hir_freshness_stamp(&body, &digests);
    let mut stamped = splice_hir_section(source, &hir_stamp, &hir_payload)
        .map_err(|err| format!("splice HIR section for {specifier}: {err}"))?;

    let mut has_mir = false;
    if crate::mir::lower::is_cacheable_plain_host_library_mir(analysis) {
        let options = MirLoweringOptions::canonical();
        let infer_kernel_helpers = options.infer_kernel_helpers;
        if let Ok(lowered) = lower_analyzed_unit(analysis.application_view(), options) {
            let mir_payload =
                encode_arena_document(lowered.validated.program(), lowered.validated.validation())
                    .map_err(|err| format!("encode MIR sexp for {specifier}: {err}"))?;
            decode_self_contained(&mir_payload)
                .map_err(|err| format!("verify MIR sexp for {specifier}: {err}"))?;
            let mir_policy = PortableMirLoweringPolicy {
                schema_version: ARENA_SCHEMA_VERSION,
                device_kernels: false,
                infer_kernel_helpers,
            };
            let mir_stamp = portable_mir_freshness_stamp(&body, &digests, &mir_policy);
            append_mir_section(&mut stamped, &mir_stamp, &mir_payload);
            has_mir = true;
        }
    }

    split_frontmatter(&stamped)
        .map_err(|err| format!("verify stamped frontmatter for {specifier}: {err}"))?;
    Ok((stamped, has_mir))
}

fn append_mir_section(document: &mut String, stamp: &str, payload: &str) {
    if !document.ends_with('\n') {
        document.push('\n');
    }
    document.push('\n');
    document.push_str("+++ sexp mir sha256:");
    document.push_str(stamp);
    document.push('\n');
    document.push_str(payload);
    if !payload.ends_with('\n') {
        document.push('\n');
    }
}

fn collect_fab_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|err| format!("read {}: {err}", dir.display()))?;
    for entry in entries {
        let path = entry
            .map_err(|err| format!("read {}: {err}", dir.display()))?
            .path();
        if path.is_dir() {
            collect_fab_files(root, &path, out)?;
        } else if path.extension().is_some_and(|ext| ext == "fab") {
            let rel = path
                .strip_prefix(root)
                .map_err(|err| format!("strip prefix {}: {err}", path.display()))?;
            out.push(rel.to_path_buf());
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "norma_precompile_test.rs"]
pub(crate) mod tests;
