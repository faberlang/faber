//! Unit tests for `[product] kind = "browser-app"` with `emit = "wasm"`.

use std::fs;
use std::path::Path;

use super::super::manifest::{ManifestProduct, ManifestProductEmit, read_manifest};
use super::build_wasm_browser_product;

const VALID_WASM: &[u8] = b"\0asm\x01\x00\x00\x00";

fn write_wasm_browser_app(root: &Path) -> ManifestProduct {
    fs::create_dir_all(root.join("src")).expect("create src");
    fs::create_dir_all(root.join("pages")).expect("create pages");
    fs::create_dir_all(root.join("styles")).expect("create styles");
    fs::create_dir_all(root.join("public")).expect("create public");
    fs::write(root.join("src/main.fab"), "main {}\n").expect("write main.fab");
    fs::write(root.join("pages/index.html"), "<!doctype html>\n").expect("write index.html");
    fs::write(root.join("styles/app.css"), "body {}\n").expect("write app.css");
    fs::write(root.join("public/wasm-dom.mjs"), "export {};\n").expect("write wasm-dom.mjs");
    let manifest_path = root.join("faber.toml");
    fs::write(
        &manifest_path,
        "[package]\nname = \"counter-wasm\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nentry = \"main.fab\"\n\n[build]\ntarget = \"wasm\"\nkind = \"bin\"\n\n[product]\nkind = \"browser-app\"\nemit = \"wasm\"\nout = \"dist\"\ntemplates = \"pages\"\nstyles = \"styles\"\npublic = \"public\"\n",
    )
    .expect("write faber.toml");
    let manifest = read_manifest(&manifest_path).expect("read manifest");
    let product = manifest.product.expect("product table");
    assert_eq!(product.emit, ManifestProductEmit::Wasm);
    product
}

#[test]
fn wasm_browser_product_builds_publishes_and_rebuilds_cleanly() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let product = write_wasm_browser_app(dir.path());
    let entry = dir.path().join("src/main.fab");

    let first = build_wasm_browser_product(dir.path(), &entry, &product, |_in, out| {
        fs::write(out, VALID_WASM).expect("write wasm");
        Ok(())
    })
    .expect("first wasm product build");

    assert!(first.wasm_module.is_file());
    assert!(first.wasm_module.ends_with("generated/wasm/main.wasm"));
    assert!(first.controllers_json.is_file());
    assert!(first.esm_entry.is_file());
    assert!(first.out_dir.join("pages/index.html").is_file());
    assert!(first.out_dir.join("styles/app.css").is_file());
    assert!(first.out_dir.join("public/wasm-dom.mjs").is_file());
    assert!(first.out_dir.join("assets.json").is_file());
    assert!(first.out_dir.join("product.json").is_file());

    let entry_js = fs::read_to_string(&first.esm_entry).expect("read faber-browser.js");
    assert!(entry_js.contains("../generated/wasm/"));
    assert!(entry_js.contains("main.wasm"));

    let product_json =
        fs::read_to_string(first.out_dir.join("product.json")).expect("read product.json");
    assert!(product_json.contains("generated/wasm/main.wasm"));

    let second = build_wasm_browser_product(dir.path(), &entry, &product, |_in, out| {
        fs::write(out, VALID_WASM).expect("rewrite wasm");
        Ok(())
    })
    .expect("rebuild wasm product");
    assert_eq!(second.wasm_module, first.wasm_module);
}

#[test]
fn wasm_browser_product_rejects_non_wasm_binary_and_preserves_prior_output() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let product = write_wasm_browser_app(dir.path());
    let entry = dir.path().join("src/main.fab");

    let first = build_wasm_browser_product(dir.path(), &entry, &product, |_in, out| {
        fs::write(out, VALID_WASM).expect("write wasm");
        Ok(())
    })
    .expect("initial build");

    let err = build_wasm_browser_product(dir.path(), &entry, &product, |_in, out| {
        fs::write(out, b"not-wasm").expect("write bad binary");
        Ok(())
    })
    .expect_err("invalid magic must fail closed");

    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "product_wasm_invalid_binary")
    );
    assert_eq!(
        fs::read(&first.wasm_module).expect("prior wasm preserved"),
        VALID_WASM
    );
}
