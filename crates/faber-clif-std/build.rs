//! Build the host-target Norma object archive and its explicit JIT symbol table.

use std::collections::HashSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

#[path = "../faber-cli-core/src/build_env.rs"]
#[allow(dead_code)]
mod build_env;
#[path = "src/policy.rs"]
mod policy;

fn main() {
    const BUILD_STACK_BYTES: usize = 16 * 1024 * 1024;
    let handle = std::thread::Builder::new()
        .name("faber-clif-std-build".to_owned())
        .stack_size(BUILD_STACK_BYTES)
        .spawn(run_build)
        .expect("spawn faber-clif-std build thread");
    if let Err(payload) = handle.join() {
        std::panic::resume_unwind(payload);
    }
}

fn run_build() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    build(&manifest_dir.join("../.."), &out_dir);
}

fn collect_watched_files(dir: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !matches!(name, "target" | "node_modules" | ".git") {
                collect_watched_files(&path, files);
            }
        } else if path.is_file() {
            files.push(path);
        }
    }
}

fn emit_rerun_directives(repo_root: &Path) {
    println!("cargo:rerun-if-env-changed=FABER_VERIFY_ONLY");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/policy.rs");
    let norma = repo_root.join("native/norma");
    let watched = [
        repo_root.join("crates/faber-cli-core/src/build_env.rs"),
        norma.join("src"),
        norma.join("faber.toml"),
        norma.join("cista.toml"),
        repo_root.join("locale/en"),
    ];
    let mut files = Vec::new();
    for path in &watched {
        println!("cargo:rerun-if-changed={}", path.display());
        if path.is_dir() {
            collect_watched_files(path, &mut files);
        }
    }
    files.sort();
    for file in files {
        println!("cargo:rerun-if-changed={}", file.display());
    }
}

fn build(repo_root: &Path, out_dir: &Path) {
    emit_rerun_directives(repo_root);
    let enabled = env::var_os("FABER_VERIFY_ONLY").is_none()
        && env::var_os("CARGO_FEATURE_MIR_CLIF").is_some();
    let host = env::var("HOST").expect("HOST");
    let target = env::var("TARGET").expect("TARGET");
    let source = policy::table_for_target(enabled, &host, &target, || {
        build_archive(repo_root, out_dir, &target)
    });
    fs::write(out_dir.join("clif_std_prebuilt.rs"), source).expect("write Norma CLIF symbol table");
}

fn build_archive(repo_root: &Path, out_dir: &Path, target: &str) -> Option<String> {
    let root = repo_root.canonicalize().expect("repository root");
    let objects_dir = out_dir.join("norma-clif-objects");
    fs::create_dir_all(&objects_dir).expect("create Norma object directory");
    let pack_path = root.join("locale/en/pack.toml");
    let pack = radix_locale::LocalePack::from_toml_path(&pack_path)
        .expect("load English pack for Norma CLIF compilation");
    let mut objects = Vec::new();
    let mut signatures = Vec::new();
    let mut unique_names = HashSet::new();
    radix_program_core::norma_precompile::visit_norma_mir(
        &root.join("native"),
        &pack,
        &mut |module, lowered| {
            if !lowered.monomorphizations.is_empty() {
                println!("cargo:warning=Norma CLIF skipped {module}: specialized definitions");
                return Ok(());
            }
            let mut bindings = Vec::new();
            for function in &lowered.validated.program().functions {
                let Some(source) = function.source else {
                    continue;
                };
                let Some(name) = radix_mir::norma_symbol(module, source.0) else {
                    continue;
                };
                bindings.push((function.id, name));
            }
            if let Err(reason) = policy::validate_exports(&bindings, &unique_names) {
                println!("cargo:warning=Norma CLIF skipped {module}: {reason}");
                return Ok(());
            }
            let object = match radix_mir_clif::emit_library_object(
                &lowered.validated,
                &lowered.interner,
                &bindings,
                &[],
                target,
            ) {
                Ok(object) => object,
                Err(error) => {
                    println!(
                        "cargo:warning=Norma CLIF skipped {module}: {}",
                        error.message
                    );
                    return Ok(());
                }
            };
            if object.bytes.is_empty() {
                println!("cargo:warning=Norma CLIF skipped {module}: empty object");
                return Ok(());
            }
            if object.norma_signatures.len() != bindings.len()
                || bindings.iter().any(|(_, name)| {
                    !object
                        .norma_signatures
                        .iter()
                        .any(|(symbol, _)| symbol == name)
                })
            {
                println!("cargo:warning=Norma CLIF skipped {module}: incomplete export signatures");
                return Ok(());
            }
            let path = objects_dir.join(format!("norma_{:04}.o", objects.len()));
            fs::write(&path, object.bytes)
                .map_err(|error| format!("write {}: {error}", path.display()))?;
            for (name, signature) in object.norma_signatures {
                unique_names.insert(name.clone());
                signatures.push((name, signature));
            }
            objects.push(path);
            Ok(())
        },
    )
    .unwrap_or_else(|error| panic!("compile Norma CLIF archive: {error}"));
    if objects.is_empty() {
        return None;
    }
    cc::Build::new()
        .out_dir(out_dir)
        .objects(&objects)
        .cargo_metadata(false)
        .try_compile("faber_std_clif")
        .unwrap_or_else(|error| panic!("archive Norma CLIF objects for {target}: {error}"));
    let archive = out_dir.join(if target.contains("-windows-msvc") {
        "faber_std_clif.lib"
    } else {
        "libfaber_std_clif.a"
    });
    assert!(
        archive.is_file(),
        "missing Norma CLIF archive {}",
        archive.display()
    );
    let embedded_archive = policy::prepare_embedded_archive(
        target,
        &archive,
        out_dir,
        build_env::sanitize_coff_archive_paths,
    )
    .unwrap_or_else(|err| panic!("sanitize {}: {err}", archive.display()));
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=faber_std_clif");
    signatures.sort_by(|a, b| a.0.cmp(&b.0));
    let mut source = format!(
        "pub static PREBUILT_CLIF_STD: Option<(&str, &[u8])> = Some(({target:?}, include_bytes!({:?})));\n",
        embedded_archive.to_str().expect("UTF-8 archive path")
    );
    source.push_str("unsafe extern \"C\" {\n");
    for (index, (name, _)) in signatures.iter().enumerate() {
        writeln!(
            source,
            "    #[link_name = {name:?}] fn norma_entry_{index}();"
        )
        .expect("write generated source");
    }
    source.push_str("}\npub fn symbols() -> Vec<(&'static str, *const u8)> {\n    vec![\n");
    for (index, (name, _)) in signatures.iter().enumerate() {
        writeln!(
            source,
            "        ({name:?}, norma_entry_{index} as *const u8),"
        )
        .expect("write generated source");
    }
    source.push_str(
        "    ]\n}\npub fn signatures() -> &'static [(&'static str, &'static str)] {\n    &[\n",
    );
    for (name, signature) in signatures {
        writeln!(source, "        ({name:?}, {signature:?}),").expect("write generated source");
    }
    source.push_str("    ]\n}\n");
    Some(source)
}
