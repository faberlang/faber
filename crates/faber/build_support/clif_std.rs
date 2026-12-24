//! Build the host-target Norma object archive and its explicit JIT symbol table.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

pub(super) fn build(repo_root: &Path, out_dir: &Path) {
    println!("cargo:rerun-if-env-changed=FABER_VERIFY_ONLY");
    let generated = out_dir.join("clif_std_prebuilt.rs");
    let target = std::env::var("TARGET").expect("TARGET");
    // Match the native targets accepted by the CLIF linker. A compiler built
    // for another target can still use ordinary MIR compilation.
    let supported_target = matches!(
        target.as_str(),
        "aarch64-apple-darwin"
            | "x86_64-apple-darwin"
            | "aarch64-unknown-linux-gnu"
            | "x86_64-unknown-linux-gnu"
            | "aarch64-pc-windows-msvc"
            | "x86_64-pc-windows-msvc"
    );
    if std::env::var_os("FABER_VERIFY_ONLY").is_some()
        || std::env::var_os("CARGO_FEATURE_PREBUILT_CLIF_RUNTIME").is_none()
        || std::env::var_os("CARGO_FEATURE_MIR_CLIF").is_none()
        || !supported_target
    {
        fs::write(
            generated,
            "pub(crate) static PREBUILT_CLIF_STD: Option<(&str, &[u8])> = None;\n\
             pub(crate) fn symbols() -> Vec<(&'static str, *const u8)> { Vec::new() }\n\
             pub(crate) fn signatures() -> &'static [(&'static str, &'static str)] { &[] }\n",
        )
        .expect("write empty CLIF standard library table");
        return;
    }
    let host = std::env::var("HOST").expect("HOST");
    let root = repo_root.canonicalize().expect("repository root");
    let objects_dir = out_dir.join("norma-clif-objects");
    fs::create_dir_all(&objects_dir).expect("create Norma object directory");
    let pack_path = root.join("locale/en/pack.toml");
    let pack = radix_semantic::locale::LocalePack::from_toml_path(&pack_path)
        .expect("load English pack for Norma CLIF compilation");
    let mut objects = Vec::new();
    let mut signatures = Vec::new();
    let mut unique_names = HashSet::new();
    radix_program::norma_precompile::visit_norma_mir(
        &root.join("native"),
        &pack,
        &mut |module, lowered| {
            // A specialized body can share a source definition with another
            // instance. Such modules retain ordinary MIR compilation.
            if !lowered.monomorphizations.is_empty() {
                return Ok(());
            }
            let mut bindings = Vec::new();
            let mut sources = HashSet::new();
            for function in &lowered.validated.program().functions {
                let Some(source) = function.source else {
                    continue;
                };
                let Some(name) = radix_mir::norma_symbol(module, source.0) else {
                    continue;
                };
                if !sources.insert(source) || unique_names.contains(&name) {
                    return Err(format!("duplicate Norma CLIF symbol {name}"));
                }
                bindings.push((function.id, name));
            }
            if bindings.is_empty() {
                return Ok(());
            }
            let object = match radix_mir_clif::emit_library_object(
                &lowered.validated,
                &lowered.interner,
                &bindings,
                &[],
                &target,
            ) {
                Ok(object) => object,
                Err(error) => {
                    // A missing object cannot enter the registry. The consumer
                    // retains its ordinary MIR for this module.
                    println!(
                        "cargo:warning=Norma CLIF skipped {module}: {}",
                        error.message
                    );
                    return Ok(());
                }
            };
            if object.norma_signatures.len() != bindings.len()
                || bindings.iter().any(|(_, name)| {
                    !object
                        .norma_signatures
                        .iter()
                        .any(|(symbol, _)| symbol == name)
                })
            {
                return Err(format!("incomplete Norma CLIF signatures for {module}"));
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
    assert!(!objects.is_empty(), "no Norma CLIF objects were emitted");
    cc::Build::new()
        .target(&target)
        .host(&host)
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
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=faber_std_clif");
    signatures.sort_by(|a, b| a.0.cmp(&b.0));
    let mut source = format!(
        "pub(crate) static PREBUILT_CLIF_STD: Option<(&str, &[u8])> = Some(({target:?}, include_bytes!({:?})));\n",
        archive.to_str().expect("UTF-8 archive path")
    );
    source.push_str("unsafe extern \"C\" {\n");
    for (index, (name, _)) in signatures.iter().enumerate() {
        writeln!(
            source,
            "    #[link_name = {name:?}] fn norma_entry_{index}();"
        )
        .expect("write generated source");
    }
    source.push_str("}\npub(crate) fn symbols() -> Vec<(&'static str, *const u8)> {\n    vec![\n");
    for (index, (name, _)) in signatures.iter().enumerate() {
        writeln!(
            source,
            "        ({name:?}, norma_entry_{index} as *const u8),"
        )
        .expect("write generated source");
    }
    source.push_str("    ]\n}\npub(crate) fn signatures() -> &'static [(&'static str, &'static str)] {\n    &[\n");
    for (name, signature) in signatures {
        writeln!(source, "        ({name:?}, {signature:?}),").expect("write generated source");
    }
    source.push_str("    ]\n}\n");
    fs::write(generated, source).expect("write Norma CLIF symbol table");
}
