//! Generate the embedded Norma bundle from the checked source modules.

use std::cell::RefCell;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::write::GzEncoder;

thread_local! {
    static EN_PACK: RefCell<Option<radix_semantic::locale::LocalePack>> = const { RefCell::new(None) };
}

fn locale_loader(
    path: &Path,
    locale: Option<&str>,
) -> Result<Option<radix_semantic::locale::LocalePack>, Box<radix_module::diagnostics::Diagnostic>>
{
    match locale {
        None | Some("en") => EN_PACK.with(|pack| Ok(pack.borrow().clone())),
        Some(other) => Err(Box::new(
            radix_module::diagnostics::Diagnostic::from_id_bridged_with_message(
                radix_module::diagnostics::DiagnosticId::PackageBuildFailed,
                format!("Norma bundle expects reader locale en, found {other}"),
            )
            .with_file(path.display().to_string()),
        )),
    }
}

fn collect_sources(dir: &Path, root: &Path, paths: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read Norma source directory") {
        let path = entry.expect("read Norma source entry").path();
        if path.is_dir() {
            collect_sources(&path, root, paths);
        } else if path.extension().is_some_and(|ext| ext == "fab") {
            paths.push(
                path.strip_prefix(root)
                    .expect("Norma source path")
                    .to_owned(),
            );
        }
    }
}

/// Compile all interfaces once, preserving the source for source-emitting targets.
/// The bundle is serialized with the same typed HIR representation used by the
/// portable artifact codec. No generated files are written into the source tree.
pub(super) fn generate(repo: &Path, out: &Path) {
    use radix_program::LibraryImportBinding;
    use radix_program::library::{LibraryInterfaceCache, LibraryResolver, library_cached_analysis};
    use radix_program::stdlib_bundle::{StdlibBundle, StdlibModule};

    let norma = repo.join("native/norma");
    let src = norma.join("src");
    let en_path = repo.join("locale/en/pack.toml");
    let watched = [
        src.clone(),
        norma.join("locale"),
        norma.join("faber.toml"),
        norma.join("cista.toml"),
        repo.join("locale/en"),
    ];
    let mut inputs = Vec::new();
    for path in &watched {
        println!("cargo:rerun-if-changed={}", path.display());
        if path.is_dir() {
            super::collect_runtime_files(path, &mut inputs);
        } else {
            inputs.push(path.clone());
        }
    }
    inputs.sort();
    let mut hasher = super::Fnv1a64::new();
    hasher.feed_build_script_identity();
    for path in &inputs {
        hasher.feed_file_contents(path);
    }
    let stamp = hasher.finish_hex();
    let stamp_path = out.join(".stdlib-interface.stamp");
    let bundle_path = out.join("stdlib_interface.postcard.gz");
    if super::stamp_matches(&stamp_path, &stamp) && bundle_path.is_file() {
        return;
    }
    let en = radix_semantic::locale::LocalePack::from_toml_path(&en_path)
        .expect("load English reader pack");
    EN_PACK.with(|pack| pack.replace(Some(en.clone())));

    let config = radix_module::driver::Config::default()
        .with_target(radix_module::codegen::Target::HirFhir)
        .with_library_home(repo.join("native"));
    let resolver = LibraryResolver::new(repo.join("native"));
    let mut cache = LibraryInterfaceCache::with_config(&config).with_locale_loader(locale_loader);
    let mut paths = Vec::new();
    collect_sources(&src, &src, &mut paths);
    paths.sort();
    let mut modules = std::collections::BTreeMap::new();
    for path in paths {
        let relative = path.to_str().expect("UTF-8 Norma path").replace('\\', "/");
        let name = relative.strip_suffix(".fab").expect("Norma extension");
        let specifier = format!("norma:{name}");
        let module = resolver
            .resolve(&specifier)
            .expect("resolve Norma module")
            .expect("Norma module");
        let import = LibraryImportBinding {
            binding: name.rsplit('/').next().unwrap_or(name).to_owned(),
            selective: false,
            visibility: radix_module::syntax::Visibility::Private,
            import_span: radix_module::lexer::Span::default(),
            module,
        };
        let analysis = library_cached_analysis(&import, &resolver, &mut cache)
            .unwrap_or_else(|err| panic!("analyze {specifier}: {err:?}"));
        let source = fs::read_to_string(src.join(&path)).expect("read Norma source");
        let hash = handroll::sha256_hex(source.as_bytes());
        let hir = radix_module::hir::serialize::from_analyzed(
            analysis,
            &hash,
            &format!("src/{relative}"),
        );
        let hir_bytes = postcard::to_allocvec(&hir).expect("serialize Norma HIR");
        let hir_zstd =
            zstd::stream::encode_all(hir_bytes.as_slice(), 3).expect("compress Norma HIR");
        let module = StdlibModule {
            source,
            hir_zstd: Some(hir_zstd),
        };
        assert!(
            module.decode_hir().is_some(),
            "decode Norma HIR for {specifier}"
        );
        modules.insert(name.to_owned(), module);
    }
    let mut locales = std::collections::BTreeMap::new();
    for entry in fs::read_dir(norma.join("locale")).expect("read Norma locales") {
        let path = entry.expect("read Norma locale entry").path();
        let pack = path.join("pack.toml");
        if pack.is_file() {
            let id = path
                .file_name()
                .expect("locale id")
                .to_str()
                .expect("UTF-8 locale id");
            locales.insert(
                id.to_owned(),
                fs::read_to_string(pack).expect("read Norma locale pack"),
            );
        }
    }
    let bundle = StdlibBundle { modules, locales };
    let bytes = postcard::to_allocvec(&bundle).expect("serialize Norma interface bundle");
    // Check the actual runtime decoder before publishing the bundle.
    let _: StdlibBundle = postcard::from_bytes(&bytes).expect("decode Norma interface bundle");
    let mut gzip = GzEncoder::new(Vec::new(), Compression::default());
    gzip.write_all(&bytes)
        .expect("compress Norma interface bundle");
    let compressed = gzip.finish().expect("finish Norma interface bundle");
    super::write_if_changed(&bundle_path, &compressed);
    super::write_if_changed(&stamp_path, stamp.as_bytes());
}
