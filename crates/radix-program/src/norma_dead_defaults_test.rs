//! WHY: the checker records authored `⊥` defaults whose whole failable body
//! the interval facts prove in range. Norma must not carry such a default: a
//! dead default hides a proof the library should rely on, and it can only be
//! removed safely when the checker itself reports it. This walks every module
//! in the in-tree `native/norma/src` tree through the production library-analysis
//! path and holds that record at zero.

use std::fs;
use std::path::{Path, PathBuf};

use radix_module::codegen::Target;
use radix_module::diagnostics::Diagnostic;
use radix_module::driver::Config;
use radix_module::locale::LocalePack;
use radix_module::syntax::Visibility;

use crate::LibraryImportBinding;
use crate::library::{LibraryInterfaceCache, LibraryResolver, library_cached_analysis};

/// The dev-tree reader pack for the library cache seam: each Norma module
/// declares its locale in frontmatter, and the loader reads it from `locale/`.
fn dev_locale_pack(
    _input: &Path,
    locale: Option<&str>,
) -> Result<Option<LocalePack>, Box<Diagnostic>> {
    let locale = locale.unwrap_or("en");
    let path = radix_module::locale::workspace_locale_pack_path(locale);
    let pack = LocalePack::from_toml_path(path).map_err(|err| {
        Box::new(Diagnostic::error(format!(
            "failed to load reader locale '{locale}' pack: {err}"
        )))
    })?;
    Ok(Some(pack))
}

/// Every `.fab` under `root`, sorted by tree-relative path.
fn fab_files(root: &Path) -> Vec<(String, PathBuf)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(root, &path, out);
            } else if path.extension().and_then(|ext| ext.to_str()) == Some("fab") {
                let rel = path
                    .strip_prefix(root)
                    .expect("walked path under root")
                    .to_string_lossy()
                    .replace('\\', "/");
                out.push((rel, path));
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out.sort();
    out
}

/// One-based line containing `offset` in `source`, for a failure message.
/// Spans use the peeled body, so a module with frontmatter can report a nearby line.
fn line_of(source: &str, offset: u32) -> usize {
    source
        .as_bytes()
        .iter()
        .take(offset as usize)
        .filter(|byte| **byte == b'\n')
        .count()
        + 1
}

#[test]
fn norma_holds_no_dead_call_defaults() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source_root = repo_root.join("native/norma/src");
    assert!(
        source_root.is_dir(),
        "Norma source tree missing at {}",
        source_root.display()
    );

    let resolver = LibraryResolver::with_optional_home(None);
    let mut cache =
        LibraryInterfaceCache::with_config(&Config::default().with_target(Target::HirRust))
            .with_locale_loader(dev_locale_pack);
    let mut findings = Vec::new();

    for (rel, path) in fab_files(&source_root) {
        let specifier = format!("norma:{}", rel.trim_end_matches(".fab"));
        let module = resolver
            .resolve(&specifier)
            .unwrap_or_else(|err| panic!("resolve {specifier}: {err:?}"))
            .unwrap_or_else(|| panic!("resolver did not claim {specifier:?}"));
        let binding = LibraryImportBinding {
            binding: module
                .module_name()
                .unwrap_or(module.package.as_str())
                .to_owned(),
            selective: false,
            visibility: Visibility::Private,
            import_span: radix_module::lexer::Span::default(),
            module,
        };
        let analysis = library_cached_analysis(&binding, &resolver, &mut cache)
            .unwrap_or_else(|diag| panic!("analyze {specifier}: {diag:?}"));
        if analysis.dead_call_defaults.is_empty() {
            continue;
        }
        let source = fs::read_to_string(&path).unwrap_or_default();
        for span in &analysis.dead_call_defaults {
            findings.push(format!("{rel}:{}", line_of(&source, span.start)));
        }
    }

    assert!(
        findings.is_empty(),
        "Norma carries dead call defaults at provably in-range sites: {findings:?}"
    );
}
