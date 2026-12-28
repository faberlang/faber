//! Staged assembly and publication of zero-TypeScript WebAssembly browser products.
//!
//! Handles `[product] kind = "browser-app"` with `emit = "wasm"`: copies static assets
//! (`templates`, `styles`, `public`), invokes the caller-supplied `faber-emit-wasm` plugin
//! callback to emit `generated/wasm/<entry>.wasm`, validates its binary imports, generates `generated/wasm/browser.mjs`,
//! writes `assets.json`, `controllers.json`, a plain-JS `faber-esm/faber-browser.js`, and
//! `product.json`, then atomically publishes the staged directory.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use handroll::sha256_hex;
use radix::module::diagnostics::Diagnostic;
use radix::program::paths::normalize_path;

use super::manifest::{ManifestProduct, ManifestProductWasm};

const WASM_MAGIC: &[u8; 4] = b"\0asm";
const FABER_ESM_DIR: &str = "faber-esm";
const BROWSER_ENTRY_JS: &str = "faber-browser.js";
const GENERATED_DIR: &str = "generated";
const WASM_DIR: &str = "wasm";
const WGSL_FILE: &str = "kernel.wgsl";
const REFLECTION_FILE: &str = "reflection.json";

/// Published locations of a WebAssembly browser-app product build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmBrowserProductBuild {
    /// Final published product output root.
    pub out_dir: PathBuf,
    /// Compiled WebAssembly 1.0 module under `<out_dir>/generated/wasm/<entry>.wasm`.
    pub wasm_module: PathBuf,
    /// Generated browser host and loader beside the Wasm module.
    pub glue_path: PathBuf,
    /// Written controller metadata at the recipe's configured relative path.
    pub controllers_json: PathBuf,
    /// Plain-JS ESM bootstrap under `<out_dir>/faber-esm/faber-browser.js`.
    pub esm_entry: PathBuf,
}

#[derive(Debug, Clone)]
struct StagedAsset {
    kind: &'static str,
    relative: String,
    size: u64,
    sha256: String,
}

/// Assemble, validate, and publish a WebAssembly browser-application product.
///
/// The caller supplies `emit_wasm(entry_path, wasm_output_path)`, typically backed by
/// the external `faber-emit-wasm` plugin handshake. No TypeScript or `tsc` toolchain is
/// invoked. Failures before publication remove staging and leave any prior `out_dir` untouched.
///
/// # Errors
///
/// Returns a product, I/O, or plugin diagnostic if preflight, asset copying, wasm emission,
/// binary validation, manifest rendering, or atomic publication fails.
pub fn build_wasm_browser_product<F>(
    package_root: &Path,
    entry_path: &Path,
    product: &ManifestProduct,
    emit_wasm: F,
) -> Result<WasmBrowserProductBuild, Box<Diagnostic>>
where
    F: FnOnce(&Path, &Path) -> Result<(), Box<Diagnostic>>,
{
    let out_dir = normalize_path(&package_root.join(&product.out));
    let staging_parent = out_dir.parent().ok_or_else(|| {
        Box::new(
            product_diag("browser product output has no parent directory")
                .with_arg("issue", "product_output_path_invalid"),
        )
    })?;
    fs::create_dir_all(staging_parent).map_err(|err| write_io_diag(staging_parent, &err))?;

    let static_sources = plan_static_sources(package_root, product)?;
    let module_file_name = compiled_wasm_filename(entry_path);
    let temp = unique_product_temp(staging_parent, &out_dir)?;

    let staged = (|| {
        let mut static_assets = Vec::with_capacity(static_sources.len());
        for (relative, (kind, source)) in &static_sources {
            let dest = temp.join(relative);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|err| write_io_diag(parent, &err))?;
            }
            fs::copy(source, &dest).map_err(|err| write_io_diag(&dest, &err))?;
            let bytes = fs::read(&dest).map_err(|err| io_diag(&dest, &err))?;
            static_assets.push(StagedAsset {
                kind,
                relative: relative.clone(),
                size: bytes.len() as u64,
                sha256: sha256_hex(&bytes),
            });
        }

        let assets_manifest_path = temp.join(&product.assets_manifest);
        if let Some(parent) = assets_manifest_path.parent() {
            fs::create_dir_all(parent).map_err(|err| write_io_diag(parent, &err))?;
        }
        fs::write(&assets_manifest_path, render_assets_json(&static_assets)?)
            .map_err(|err| write_io_diag(&assets_manifest_path, &err))?;

        let wasm_dir = temp.join(GENERATED_DIR).join(WASM_DIR);
        let esm_root = temp.join(FABER_ESM_DIR);
        fs::create_dir_all(&wasm_dir).map_err(|err| write_io_diag(&wasm_dir, &err))?;
        fs::create_dir_all(&esm_root).map_err(|err| write_io_diag(&esm_root, &err))?;

        let mut extra_artifacts = copy_shader_artifacts(package_root, product, &temp)?;
        let prebuilt_wasm = copy_wasm_modules(package_root, product, &temp)?;

        let wasm_rel = format!("{GENERATED_DIR}/{WASM_DIR}/{module_file_name}");
        if prebuilt_wasm.iter().any(|asset| asset.relative == wasm_rel) {
            return Err(Box::new(
                product_diag(format!(
                    "compiled wasm module `{module_file_name}` collides with a prebuilt [product.wasm] module"
                ))
                .with_arg("issue", "product_wasm_name_collision"),
            ));
        }
        extra_artifacts.extend(prebuilt_wasm);

        let wasm_output = wasm_dir.join(&module_file_name);
        emit_wasm(entry_path, &wasm_output)?;
        let wasm_bytes = fs::read(&wasm_output).map_err(|err| io_diag(&wasm_output, &err))?;
        if !wasm_bytes.starts_with(WASM_MAGIC) {
            return Err(Box::new(
                product_diag(format!(
                    "emitted wasm module `{}` does not start with WebAssembly magic header",
                    wasm_output.display()
                ))
                .with_arg("issue", "product_wasm_invalid_binary"),
            ));
        }
        let glue = radix::program::wasm_glue::generate_browser_glue(&wasm_bytes, &module_file_name)
            .map_err(Box::new)?;
        let glue_rel = format!("{GENERATED_DIR}/{WASM_DIR}/browser.mjs");
        if extra_artifacts
            .iter()
            .any(|asset| asset.relative == glue_rel)
        {
            return Err(Box::new(
                product_diag("prebuilt module collides with browser glue")
                    .with_arg("issue", "product_wasm_name_collision"),
            ));
        }
        if let Some(emitter) = faber_emitter_protocol::faber_emitter_api::get("wasm") {
            for &(name, contents) in emitter.runtime_assets() {
                if name == "browser.mjs" {
                    continue;
                }
                let path = Path::new(name);
                if path.components().count() != 1
                    || !matches!(
                        path.components().next(),
                        Some(std::path::Component::Normal(_))
                    )
                {
                    return Err(Box::new(product_diag("invalid runtime asset name")));
                }
                let relative = format!("{GENERATED_DIR}/{WASM_DIR}/{name}");
                if relative == wasm_rel
                    || extra_artifacts
                        .iter()
                        .any(|asset| asset.relative == relative)
                {
                    return Err(Box::new(
                        product_diag("runtime asset collides with wasm module")
                            .with_arg("issue", "product_wasm_name_collision"),
                    ));
                }
                let destination = wasm_dir.join(name);
                fs::write(&destination, contents)
                    .map_err(|err| write_io_diag(&destination, &err))?;
                extra_artifacts.push(StagedAsset {
                    kind: "js",
                    relative,
                    size: contents.len() as u64,
                    sha256: sha256_hex(contents.as_bytes()),
                });
            }
        }
        let glue_path = wasm_dir.join("browser.mjs");
        fs::write(&glue_path, &glue).map_err(|err| write_io_diag(&glue_path, &err))?;
        extra_artifacts.push(StagedAsset {
            kind: "js",
            relative: glue_rel,
            size: glue.len() as u64,
            sha256: sha256_hex(glue.as_bytes()),
        });
        extra_artifacts.push(StagedAsset {
            kind: "wasm",
            relative: wasm_rel,
            size: wasm_bytes.len() as u64,
            sha256: sha256_hex(&wasm_bytes),
        });

        let controllers_json = temp.join(&product.controllers_json);
        if let Some(parent) = controllers_json.parent() {
            fs::create_dir_all(parent).map_err(|err| write_io_diag(parent, &err))?;
        }
        fs::write(&controllers_json, "[]\n")
            .map_err(|err| write_io_diag(&controllers_json, &err))?;

        let esm_entry = esm_root.join(BROWSER_ENTRY_JS);
        let esm_content = render_wasm_browser_entry(&module_file_name)?;
        fs::write(&esm_entry, &esm_content).map_err(|err| write_io_diag(&esm_entry, &err))?;

        let product_json_path = temp.join("product.json");
        let product_json_content = render_product_json(
            &format!("{FABER_ESM_DIR}/{BROWSER_ENTRY_JS}"),
            esm_content.as_bytes(),
            &product.controllers_json,
            b"[]\n",
            &product.assets_manifest,
            &static_assets,
            &extra_artifacts,
        )?;
        fs::write(&product_json_path, product_json_content)
            .map_err(|err| write_io_diag(&product_json_path, &err))?;

        publish_product_directory(&temp, &out_dir)?;
        Ok(())
    })();

    match staged {
        Ok(()) => Ok(WasmBrowserProductBuild {
            wasm_module: out_dir
                .join(GENERATED_DIR)
                .join(WASM_DIR)
                .join(&module_file_name),
            glue_path: out_dir
                .join(GENERATED_DIR)
                .join(WASM_DIR)
                .join("browser.mjs"),
            controllers_json: out_dir.join(&product.controllers_json),
            esm_entry: out_dir.join(FABER_ESM_DIR).join(BROWSER_ENTRY_JS),
            out_dir,
        }),
        Err(error) => {
            if fs::symlink_metadata(&temp).is_ok() {
                remove_product_temp(&temp)?;
            }
            Err(error)
        }
    }
}

fn plan_static_sources(
    package_root: &Path,
    product: &ManifestProduct,
) -> Result<BTreeMap<String, (&'static str, PathBuf)>, Box<Diagnostic>> {
    let mut planned = BTreeMap::new();
    for (kind, rel_root) in [
        ("template", product.templates.as_str()),
        ("style", product.styles.as_str()),
        ("public", product.public.as_str()),
    ] {
        let root_dir = normalize_path(&package_root.join(rel_root));
        if !root_dir.exists() {
            continue;
        }
        collect_tree(&root_dir, rel_root, kind, &mut planned)?;
    }
    Ok(planned)
}

fn collect_tree(
    dir: &Path,
    rel_prefix: &str,
    kind: &'static str,
    planned: &mut BTreeMap<String, (&'static str, PathBuf)>,
) -> Result<(), Box<Diagnostic>> {
    let meta = fs::symlink_metadata(dir).map_err(|err| io_diag(dir, &err))?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(Box::new(
            product_diag(format!(
                "browser product asset root `{}` must be a regular directory",
                dir.display()
            ))
            .with_arg("issue", "product_asset_root_invalid"),
        ));
    }
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir).map_err(|err| io_diag(dir, &err))? {
        entries.push(entry.map_err(|err| io_diag(dir, &err))?);
    }
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let path = entry.path();
        let file_type = entry.file_type().map_err(|err| io_diag(&path, &err))?;
        if file_type.is_symlink() {
            return Err(Box::new(
                product_diag(format!(
                    "browser product static asset `{}` may not be a symlink",
                    path.display()
                ))
                .with_arg("issue", "product_asset_symlink_unsupported"),
            ));
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let rel = format!("{rel_prefix}/{name}");
        if file_type.is_dir() {
            collect_tree(&path, &rel, kind, planned)?;
        } else if file_type.is_file() {
            if planned.insert(rel.clone(), (kind, path)).is_some() {
                return Err(Box::new(
                    product_diag(format!(
                        "browser product static asset path `{rel}` collides with another asset"
                    ))
                    .with_arg("issue", "product_asset_collision"),
                ));
            }
        }
    }
    Ok(())
}

fn copy_shader_artifacts(
    package_root: &Path,
    product: &ManifestProduct,
    out_dir: &Path,
) -> Result<Vec<StagedAsset>, Box<Diagnostic>> {
    let Some(shaders) = &product.shaders else {
        return Ok(Vec::new());
    };
    let source_dir = normalize_path(&package_root.join(&shaders.source));
    if !source_dir.is_dir() {
        return Err(Box::new(
            product_diag(format!(
                "shader source directory `{}` does not exist",
                source_dir.display()
            ))
            .with_arg("issue", "product_shader_source_missing"),
        ));
    }
    let generated_dir = out_dir.join(GENERATED_DIR);
    fs::create_dir_all(&generated_dir).map_err(|err| write_io_diag(&generated_dir, &err))?;
    let mut out = Vec::with_capacity(2);
    for (file_name, kind, issue) in [
        (WGSL_FILE, "wgsl", "product_shader_wgsl_missing"),
        (
            REFLECTION_FILE,
            "reflection",
            "product_shader_reflection_missing",
        ),
    ] {
        let source = source_dir.join(file_name);
        if !source.is_file() {
            return Err(Box::new(
                product_diag(format!(
                    "shader artifact `{}` does not exist",
                    source.display()
                ))
                .with_arg("issue", issue),
            ));
        }
        let dest = generated_dir.join(file_name);
        fs::copy(&source, &dest).map_err(|err| write_io_diag(&dest, &err))?;
        let bytes = fs::read(&dest).map_err(|err| io_diag(&dest, &err))?;
        out.push(StagedAsset {
            kind,
            relative: format!("{GENERATED_DIR}/{file_name}"),
            size: bytes.len() as u64,
            sha256: sha256_hex(&bytes),
        });
    }
    Ok(out)
}

fn copy_wasm_modules(
    package_root: &Path,
    product: &ManifestProduct,
    out_dir: &Path,
) -> Result<Vec<StagedAsset>, Box<Diagnostic>> {
    let Some(ManifestProductWasm { source }) = &product.wasm else {
        return Ok(Vec::new());
    };
    let source_dir = normalize_path(&package_root.join(source));
    if !source_dir.is_dir() {
        return Err(Box::new(
            product_diag(format!(
                "wasm source directory `{}` does not exist",
                source_dir.display()
            ))
            .with_arg("issue", "product_wasm_source_missing"),
        ));
    }
    let mut modules = Vec::new();
    for entry in fs::read_dir(&source_dir).map_err(|err| io_diag(&source_dir, &err))? {
        let entry = entry.map_err(|err| io_diag(&source_dir, &err))?;
        let file_type = entry
            .file_type()
            .map_err(|err| io_diag(&entry.path(), &err))?;
        if file_type.is_file() && entry.path().extension().is_some_and(|ext| ext == "wasm") {
            modules.push((entry.path(), entry.file_name()));
        }
    }
    modules.sort_by(|(_, left), (_, right)| left.cmp(right));
    if modules.is_empty() {
        return Err(Box::new(
            product_diag(format!(
                "wasm source directory `{}` contains no top-level .wasm modules",
                source_dir.display()
            ))
            .with_arg("issue", "product_wasm_module_missing"),
        ));
    }
    let generated_dir = out_dir.join(GENERATED_DIR).join(WASM_DIR);
    fs::create_dir_all(&generated_dir).map_err(|err| write_io_diag(&generated_dir, &err))?;
    let mut assets = Vec::with_capacity(modules.len());
    for (src, file_name) in modules {
        let dest = generated_dir.join(&file_name);
        fs::copy(&src, &dest).map_err(|err| write_io_diag(&dest, &err))?;
        let bytes = fs::read(&dest).map_err(|err| io_diag(&dest, &err))?;
        assets.push(StagedAsset {
            kind: "wasm",
            relative: format!("{GENERATED_DIR}/{WASM_DIR}/{}", file_name.to_string_lossy()),
            size: bytes.len() as u64,
            sha256: sha256_hex(&bytes),
        });
    }
    Ok(assets)
}

fn compiled_wasm_filename(entry_path: &Path) -> String {
    let stem = entry_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("app");
    format!("{stem}.wasm")
}

fn render_wasm_browser_entry(module_file_name: &str) -> Result<String, Box<Diagnostic>> {
    let filename = serde_json::to_string(module_file_name)
        .map_err(|err| Box::new(product_diag(format!("invalid module name: {err}"))))?;
    Ok(format!(
        "// Generated by faber browser-app (emit = \"wasm\"). Zero TypeScript.\n\
         export {{ loadFaber }} from '../{GENERATED_DIR}/{WASM_DIR}/browser.mjs';\n\
         export const WASM_MODULE_URL = new URL('../{GENERATED_DIR}/{WASM_DIR}/' + encodeURIComponent({filename}), import.meta.url);\n"
    ))
}

fn render_assets_json(assets: &[StagedAsset]) -> Result<String, Box<Diagnostic>> {
    let entries: Vec<_> = assets
        .iter()
        .map(|asset| {
            serde_json::json!({
                "path": asset.relative,
                "kind": asset.kind,
                "size": asset.size,
                "sha256": asset.sha256,
            })
        })
        .collect();
    serde_json::to_string_pretty(&serde_json::json!({ "assets": entries }))
        .map(|mut json| {
            json.push('\n');
            json
        })
        .map_err(|err| Box::new(product_diag(format!("failed to render assets.json: {err}"))))
}

fn render_product_json(
    esm_rel: &str,
    esm_bytes: &[u8],
    controllers_rel: &str,
    controllers_bytes: &[u8],
    assets_manifest: &str,
    static_assets: &[StagedAsset],
    extra_artifacts: &[StagedAsset],
) -> Result<String, Box<Diagnostic>> {
    let mut artifacts = vec![
        serde_json::json!({
            "path": esm_rel,
            "kind": "esm-entry",
            "size": esm_bytes.len() as u64,
            "sha256": sha256_hex(esm_bytes),
        }),
        serde_json::json!({
            "path": controllers_rel,
            "kind": "controllers",
            "size": controllers_bytes.len() as u64,
            "sha256": sha256_hex(controllers_bytes),
        }),
    ];
    for asset in static_assets.iter().chain(extra_artifacts.iter()) {
        artifacts.push(serde_json::json!({
            "path": asset.relative,
            "kind": asset.kind,
            "size": asset.size,
            "sha256": asset.sha256,
        }));
    }
    let body = serde_json::json!({
        "version": 1,
        "stage": 2,
        "emit": "wasm",
        "artifacts": artifacts,
        "assets_manifest": assets_manifest,
    });
    serde_json::to_string_pretty(&body)
        .map(|mut json| {
            json.push('\n');
            json
        })
        .map_err(|err| {
            Box::new(product_diag(format!(
                "failed to render product.json: {err}"
            )))
        })
}

fn unique_product_temp(parent: &Path, out_dir: &Path) -> Result<PathBuf, Box<Diagnostic>> {
    let name = out_dir
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("product");
    for attempt in 0..128_u32 {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| {
                Box::new(
                    product_diag("system clock precedes epoch")
                        .with_arg("issue", "product_temp_path_invalid"),
                )
            })?
            .as_nanos();
        let path = parent.join(format!(
            ".{name}.faber.tmp-{}-{nonce}-{attempt}",
            std::process::id()
        ));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(write_io_diag(&path, &error)),
        }
    }
    Err(Box::new(
        product_diag("could not create a unique temporary product directory")
            .with_arg("issue", "product_temp_path_invalid"),
    ))
}

fn publish_product_directory(temp: &Path, target: &Path) -> Result<(), Box<Diagnostic>> {
    match fs::symlink_metadata(target) {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return fs::rename(temp, target).map_err(|err| write_io_diag(target, &err));
        }
        Err(error) => return Err(write_io_diag(target, &error)),
    }
    let quarantine = unique_product_quarantine(target)?;
    fs::rename(target, &quarantine).map_err(|err| write_io_diag(target, &err))?;
    match fs::rename(temp, target) {
        Ok(()) => {
            drop(fs::remove_dir_all(&quarantine));
            Ok(())
        }
        Err(error) => {
            let restored = fs::rename(&quarantine, target);
            drop(fs::remove_dir_all(temp));
            match restored {
                Ok(()) => Err(write_io_diag(target, &error)),
                Err(restore_error) => Err(Box::new(
                    product_diag(format!(
                        "product publish rename failed ({error}); restoring previous product failed ({restore_error})"
                    ))
                    .with_arg("issue", "product_publish_failed"),
                )),
            }
        }
    }
}

fn unique_product_quarantine(target: &Path) -> Result<PathBuf, Box<Diagnostic>> {
    let parent = target.parent().ok_or_else(|| {
        Box::new(
            product_diag("browser product output has no parent directory")
                .with_arg("issue", "product_output_path_invalid"),
        )
    })?;
    let name = target
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("product");
    for attempt in 0..128_u32 {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| {
                Box::new(
                    product_diag("system clock precedes epoch")
                        .with_arg("issue", "product_output_path_invalid"),
                )
            })?
            .as_nanos();
        let path = parent.join(format!(
            ".{name}.faber.old-{}-{nonce}-{attempt}",
            std::process::id()
        ));
        match fs::symlink_metadata(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(path),
            Ok(_) => {}
            Err(error) => return Err(write_io_diag(&path, &error)),
        }
    }
    Err(Box::new(
        product_diag("could not allocate a quarantine path for the previous product")
            .with_arg("issue", "product_output_path_invalid"),
    ))
}

fn remove_product_temp(temp: &Path) -> Result<(), Box<Diagnostic>> {
    fs::remove_dir_all(temp).map_err(|err| write_io_diag(temp, &err))
}

fn product_diag(message: impl Into<String>) -> Diagnostic {
    crate::package_diagnostic_error(message.into())
}

fn io_diag(path: &Path, err: &std::io::Error) -> Box<Diagnostic> {
    Box::new(Diagnostic::io_error(path, err))
}

fn write_io_diag(path: &Path, err: &std::io::Error) -> Box<Diagnostic> {
    Box::new(crate::exit_status::write_diagnostic_error(path, err))
}

#[cfg(test)]
#[path = "browser_wasm_test.rs"]
mod tests;
