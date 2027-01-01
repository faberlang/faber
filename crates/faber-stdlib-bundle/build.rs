//! Generate the embedded Norma interface bundle from the checked source modules.

use flate2::Compression;
use flate2::write::GzEncoder;
use std::cell::RefCell;
use std::env;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

thread_local! {
    static EN_PACK: RefCell<Option<radix_locale::LocalePack>> = const { RefCell::new(None) };
}

fn main() {
    // Windows defaults to a 1 MiB main-thread stack (vs 8 MiB on macOS/Linux),
    // which overflows while precompiling Norma in debug-mode build scripts.
    const BUILD_STACK_BYTES: usize = 16 * 1024 * 1024;
    let handle = std::thread::Builder::new()
        .name("faber-stdlib-bundle-build".to_owned())
        .stack_size(BUILD_STACK_BYTES)
        .spawn(run_build)
        .expect("spawn faber-stdlib-bundle build thread");
    if let Err(payload) = handle.join() {
        std::panic::resume_unwind(payload);
    }
}

fn run_build() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    generate(&manifest_dir.join("../.."), &out_dir);
}

struct Fnv1a64(u64);

impl Fnv1a64 {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn feed(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn feed_len_bytes(&mut self, bytes: &[u8]) {
        self.feed(&(bytes.len() as u64).to_le_bytes());
        self.feed(bytes);
    }

    fn feed_file_contents(&mut self, path: &Path) {
        self.feed_len_bytes(path.to_string_lossy().as_bytes());
        if let Ok(bytes) = fs::read(path) {
            self.feed_len_bytes(&bytes);
        } else {
            self.feed(&[0xff]);
        }
    }

    fn feed_build_script_identity(&mut self) {
        self.feed(b"build-script-v1");
        if let Ok(exe) = env::current_exe()
            && let Ok(meta) = fs::metadata(&exe)
        {
            self.feed(&meta.len().to_le_bytes());
            if let Ok(modified) = meta.modified()
                && let Ok(dur) = modified.duration_since(std::time::UNIX_EPOCH)
            {
                self.feed(&dur.as_nanos().to_le_bytes());
            }
        }
    }

    fn finish_hex(self) -> String {
        format!("{:016x}", self.0)
    }
}

fn write_if_changed(path: &Path, bytes: &[u8]) {
    if let Ok(existing) = fs::read(path)
        && existing == bytes
    {
        return;
    }
    fs::write(path, bytes).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
}

fn stamp_matches(stamp_path: &Path, expected: &str) -> bool {
    fs::read_to_string(stamp_path).is_ok_and(|stored| stored == expected)
}

fn collect_runtime_paths(dir: &Path, dirs: &mut Vec<PathBuf>, files: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|err| {
        panic!("read {}: {err}", dir.display());
    });
    for entry in entries {
        let path = entry
            .unwrap_or_else(|err| panic!("read {}: {err}", dir.display()))
            .path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if path.is_dir() {
            if !matches!(name, "target" | "node_modules" | ".git") {
                dirs.push(path.clone());
                collect_runtime_paths(&path, dirs, files);
            }
        } else if path.is_file() {
            files.push(path);
        }
    }
}

fn locale_loader(
    path: &Path,
    locale: Option<&str>,
) -> Result<Option<radix_locale::LocalePack>, Box<radix_module::diagnostics::Diagnostic>> {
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

fn generate(repo: &Path, out: &Path) {
    use radix_program_core::LibraryImportBinding;
    use radix_program_core::library::{
        LibraryInterfaceCache, LibraryResolver, library_cached_analysis,
    };
    use radix_program_core::stdlib_bundle::{StdlibBundle, StdlibModule};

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
    println!("cargo:rerun-if-changed=build.rs");
    let mut dirs = Vec::new();
    let mut inputs = Vec::new();
    for path in &watched {
        println!("cargo:rerun-if-changed={}", path.display());
        if path.is_dir() {
            collect_runtime_paths(path, &mut dirs, &mut inputs);
        } else {
            inputs.push(path.clone());
        }
    }
    dirs.sort();
    for dir in &dirs {
        println!("cargo:rerun-if-changed={}", dir.display());
    }
    inputs.sort();
    for path in &inputs {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let mut hasher = Fnv1a64::new();
    hasher.feed_build_script_identity();
    for path in &inputs {
        hasher.feed_file_contents(path);
    }
    let stamp = hasher.finish_hex();
    let stamp_path = out.join(".stdlib-interface.stamp");
    let bundle_path = out.join("stdlib_interface.postcard.gz");
    if stamp_matches(&stamp_path, &stamp) && bundle_path.is_file() {
        return;
    }
    let en = radix_locale::LocalePack::from_toml_path(&en_path).expect("load English reader pack");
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
    let _: StdlibBundle = postcard::from_bytes(&bytes).expect("decode Norma interface bundle");
    let mut gzip = GzEncoder::new(Vec::new(), Compression::default());
    gzip.write_all(&bytes)
        .expect("compress Norma interface bundle");
    let compressed = gzip.finish().expect("finish Norma interface bundle");
    write_if_changed(&bundle_path, &compressed);
    write_if_changed(&stamp_path, stamp.as_bytes());
}
