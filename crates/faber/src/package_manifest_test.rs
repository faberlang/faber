use super::*;

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_supports_manifest_example() {
    let dir = test_temp_dir("manifest");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("main.fab"), "main {}").expect("write package entry");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "manifest-example"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");

    let result = compile_with_faber_seams(&Config::default(), &dir.join("faber.toml"));
    assert!(result.success(), "expected package compile success");
}

#[test]
fn compile_package_rejects_name_only_binary_manifest_without_entry() {
    let dir = test_temp_dir("minimal-valid");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { print \"ok\" }").expect("write entry");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "minimal"
"#,
    )
    .expect("write manifest");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "missing_binary_entry")
    }));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_discovers_faber_toml_from_directory() {
    let dir = test_temp_dir("manifest-dir");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("main.fab"), "main { print \"ok\" }").expect("write package entry");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "manifest-dir"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(
        result.success(),
        "expected package directory compile success"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn binding_manifest_verifies_bodyless_declarations_and_shim() {
    let dir = test_temp_dir("binding-manifest-valid");
    fs::create_dir_all(dir.join("src/sqlite")).expect("create source");
    fs::create_dir_all(dir.join("bindings")).expect("create bindings");
    fs::create_dir_all(dir.join("rust")).expect("create rust shim");
    fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "sqlite"
version = "0.1.0"
edition = "balbus"

[library]
provider = "sqlite"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]

[target.rust]
bindings = "bindings/rust.toml"

[target.rust.dependencies]
rusqlite = "0.32"
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("src/sqlite.fab"),
        "@ public\nfn exec(string via) → string\n@ public\nfn local() → string { return \"ok\" }\n",
    )
    .expect("write source");
    fs::write(
        dir.join("rust/shim.rs"),
        "pub fn exec(via: String) -> String { via }\n",
    )
    .expect("write shim");
    fs::write(
        dir.join("bindings/rust.toml"),
        r#"[functions."sqlite:sqlite.exec"]
symbol = "crate::shim::exec"

[shim]
path = "rust/shim.rs"
"#,
    )
    .expect("write bindings");

    let report = verify_library_binding_shapes(&dir, "rust").expect("verify bindings");
    assert_eq!(report.declarations, 2);
    assert_eq!(report.bindings, 1);
    assert_eq!(report.shim, Some(dir.join("rust/shim.rs")));
}

#[test]
fn binding_manifest_requires_bodyless_declaration_binding() {
    let dir = test_temp_dir("binding-manifest-missing");
    fs::create_dir_all(dir.join("src")).expect("create source");
    fs::create_dir_all(dir.join("bindings")).expect("create bindings");
    fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "sqlite"

[library]
provider = "sqlite"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]

[target.rust]
bindings = "bindings/rust.toml"
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("src/sqlite.fab"),
        "@ public\nfn exec(string via) → string\n",
    )
    .expect("write source");
    fs::write(dir.join("bindings/rust.toml"), "").expect("write bindings");

    let diagnostics = verify_library_bindings(&dir, "rust").expect_err("missing binding");
    assert!(diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "binding_required_missing")
    }));
}

#[test]
fn binding_manifest_rejects_unknown_declaration_rows() {
    let dir = test_temp_dir("binding-manifest-unknown");
    fs::create_dir_all(dir.join("src")).expect("create source");
    fs::create_dir_all(dir.join("bindings")).expect("create bindings");
    fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "sqlite"

[library]
provider = "sqlite"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]

[target.rust]
bindings = "bindings/rust.toml"
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("src/sqlite.fab"),
        "fn local() → string { return \"ok\" }\n",
    )
    .expect("write source");
    fs::write(
        dir.join("bindings/rust.toml"),
        r#"[functions."sqlite:sqlite.missing"]
symbol = "crate::shim::missing"
"#,
    )
    .expect("write bindings");

    let diagnostics = verify_library_bindings(&dir, "rust").expect_err("unknown binding");
    assert!(diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "binding_unknown_declaration")
    }));
}

#[test]
fn read_manifest_applies_default_paths_and_build_values() {
    let dir = test_temp_dir("manifest-defaults");
    let manifest = dir.join("faber.toml");
    fs::write(
        &manifest,
        r#"
[package]
name = "defaults"
"#,
    )
    .expect("write manifest");

    let manifest = read_manifest(&manifest).expect("read manifest");
    assert_eq!(manifest.package.name, "defaults");
    assert_eq!(manifest.package.version, "0.1.0");
    assert_eq!(manifest.package.edition, "balbus");
    assert_eq!(manifest.paths.source, "src");
    assert_eq!(manifest.paths.entry, None);
    assert!(manifest.library.is_none());
    // Implicit portable default: no explicit [build] target in the manifest.
    assert_eq!(manifest.build.target, None);
    assert_eq!(manifest.build.targets, [] as [String; 0]);
    assert_eq!(manifest.build.kind, "bin");
    assert!(manifest.product.is_none());
    assert!(manifest.locale.locale.is_none());
    assert!(manifest.locale.pack.is_none());
}

#[test]
fn read_manifest_rejects_nonexistent_path() {
    let dir = test_temp_dir("manifest-missing");
    let missing = dir.join("faber.toml");
    let err = read_manifest(&missing).expect_err("non-existent manifest should fail");
    assert_eq!(err.phase, DiagnosticPhase::Io);
    assert!(err.is_error());
}

#[test]
fn g10_web_product_manifest_accepts_browser_app_recipe_without_web_target() {
    let dir = test_temp_dir("g10-web-product-manifest");
    let manifest = dir.join("faber.toml");
    fs::write(
        &manifest,
        r#"
[package]
name = "browser-product"

[paths]
entry = "main.fab"

[build]
target = "ts"
kind = "bin"

[product]
kind = "browser-app"
emit = "typescript"
out = "dist"
templates = "pages"
styles = "styles"
public = "public"
controllers_json = "controllers.json"

[product.wasm]
source = "modules"
"#,
    )
    .expect("write manifest");

    let manifest = read_manifest(&manifest).expect("read manifest");
    validate_manifest(&manifest, &dir.join("faber.toml")).expect("product recipe validates");
    assert_eq!(manifest.build.target.as_deref(), Some("ts"));
    let product = manifest.product.expect("product table");
    assert_eq!(product.kind, ManifestProductKind::BrowserApp);
    assert_eq!(product.emit, ManifestProductEmit::TypeScript);
    assert_eq!(product.out, "dist");
    assert_eq!(product.wasm.expect("wasm recipe").source, "modules");
}

#[test]
fn g10_web_product_manifest_rejects_unknown_and_unsafe_packaging_fields() {
    let dir = test_temp_dir("g10-web-product-bad-manifest");
    let unknown = dir.join("unknown.toml");
    fs::write(
        &unknown,
        r#"
[package]
name = "bad-product"

[paths]
entry = "main.fab"

[build]
target = "ts"

[product]
kind = "browser-app"
emit = "typescript"
bundler = "vite"
"#,
    )
    .expect("write unknown manifest");
    let err = read_manifest(&unknown).expect_err("unknown product fields fail closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "invalid_package_manifest")
    );

    let traversal = dir.join("traversal.toml");
    fs::write(
        &traversal,
        r#"
[package]
name = "bad-path"

[paths]
entry = "main.fab"

[build]
target = "ts"

[product]
kind = "browser-app"
emit = "typescript"
out = "../dist"
"#,
    )
    .expect("write traversal manifest");
    let manifest = read_manifest(&traversal).expect("read traversal manifest");
    let err = validate_manifest(&manifest, &traversal).expect_err("unsafe product path rejects");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "invalid_product_path")
    );

    let wasm_unknown = dir.join("wasm-unknown.toml");
    fs::write(
        &wasm_unknown,
        r#"
[package]
name = "bad-wasm-field"

[paths]
entry = "main.fab"

[build]
target = "ts"

[product]
kind = "browser-app"
emit = "typescript"

[product.wasm]
source = "modules"
wat2wasm = true
"#,
    )
    .expect("write unknown wasm manifest");
    let err = read_manifest(&wasm_unknown).expect_err("unknown wasm fields fail closed");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "invalid_package_manifest")
    );

    let wasm_traversal = dir.join("wasm-traversal.toml");
    fs::write(
        &wasm_traversal,
        r#"
[package]
name = "bad-wasm-path"

[paths]
entry = "main.fab"

[build]
target = "ts"

[product]
kind = "browser-app"
emit = "typescript"

[product.wasm]
source = "../x"
"#,
    )
    .expect("write wasm traversal manifest");
    let manifest = read_manifest(&wasm_traversal).expect("read wasm traversal manifest");
    let err =
        validate_manifest(&manifest, &wasm_traversal).expect_err("unsafe wasm source path rejects");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "invalid_product_path")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| { arg.name == "field" && arg.value == "wasm.source" })
    );
}

#[test]
fn read_manifest_accepts_source_library_without_entry() {
    let dir = test_temp_dir("manifest-library");
    let manifest = dir.join("faber.toml");
    fs::write(
        &manifest,
        r#"
[package]
name = "norma"
version = "0.1.0"

[library]
provider = "norma"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]
"#,
    )
    .expect("write manifest");

    let manifest = read_manifest(&manifest).expect("read manifest");
    assert_eq!(manifest.package.name, "norma");
    assert_eq!(
        manifest
            .library
            .as_ref()
            .map(|library| library.provider.as_str()),
        Some("norma")
    );
    assert_eq!(manifest.paths.source, "src");
    assert_eq!(manifest.paths.entry, None);
    assert_eq!(manifest.build.kind, "lib");
    assert_eq!(manifest.build.targets, vec!["rust".to_owned()]);
}

#[test]
fn discover_package_accepts_library_manifest_without_entry() {
    let dir = test_temp_dir("manifest-library-discover");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "libpkg"

[library]
provider = "libpkg"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]
"#,
    )
    .expect("write manifest");

    let spec = discover_package(&dir).expect("discover library manifest");
    assert_eq!(spec.source_root, src);
    assert_eq!(spec.entry, spec.source_root);
}

#[test]
fn validate_manifest_rejects_nested_source_root() {
    let dir = test_temp_dir("manifest-nested-source-root");
    let manifest_path = dir.join("faber.toml");
    fs::write(
        &manifest_path,
        r#"
[package]
name = "nested-root"

[paths]
source = "components/faber"
"#,
    )
    .expect("write manifest");

    let manifest = read_manifest(&manifest_path).expect("read manifest");
    let err = validate_manifest(&manifest, &manifest_path)
        .expect_err("nested source root must be rejected");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageFeatureNotYet)
            && diagnostic_has_arg(&err, "issue", "package_member_unsupported_source_root")
    );
    assert!(
        diagnostic_has_arg(&err, "source", "components/faber"),
        "diagnostic must name the rejected source root, got: {err:?}"
    );
    assert!(
        diagnostic_has_arg(&err, "supported_source_roots", "src,."),
        "diagnostic must name the supported default and package-root values, got: {err:?}"
    );
    assert!(
        diagnostic_has_arg(&err, "reason", "custom_source_root_usage_contract_pending"),
        "diagnostic must name the pending usage contract, got: {err:?}"
    );
}

#[test]
fn validate_manifest_rejects_custom_depth1_source_root() {
    let dir = test_temp_dir("manifest-custom-depth1-source");
    let manifest_path = dir.join("faber.toml");
    fs::write(
        &manifest_path,
        r#"
[package]
name = "custom-root"

[paths]
source = "lib"
"#,
    )
    .expect("write manifest");

    let manifest = read_manifest(&manifest_path).expect("read manifest");
    let err =
        validate_manifest(&manifest, &manifest_path).expect_err("depth-1 custom root rejected");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageFeatureNotYet)
            && diagnostic_has_arg(&err, "issue", "package_member_unsupported_source_root")
    );
}

#[test]
fn compile_package_rejects_unsupported_source_root_no_compile_proceeds() {
    let dir = test_temp_dir("manifest-unsupported-source");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "bad-source"

[paths]
source = "components/faber"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { }\n").expect("write entry");

    let spec = discover_package(&dir)
        .expect_err("discovery must reject an unsupported source root before resolution");
    assert!(
        diagnostic_has_id(&spec, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&spec, "issue", "package_member_unsupported_source_root")
    );

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "package_member_unsupported_source_root")
    }));
}

#[cfg(feature = "hir-rust")]
#[test]
fn discover_package_accepts_package_root_source_dot() {
    let dir = test_temp_dir("manifest-dot-source");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "dot-pkg"

[paths]
source = "."
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(dir.join("main.fab"), "main { }\n").expect("write entry");

    let manifest = read_manifest(&dir.join("faber.toml")).expect("read manifest");
    validate_manifest(&manifest, &dir.join("faber.toml"))
        .expect("package-root source is in the supported set");

    let spec = discover_package(&dir).expect("discover dot-source package");
    assert!(spec.manifest_backed);
    assert_eq!(spec.source_root, dir.path().to_path_buf());
    assert_eq!(spec.entry, dir.join("main.fab"));

    // Full compile proceeds with `source = "."` (examples/automation canary shape).
    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(
        result.output.is_some(),
        "dot-source package must compile, got {:?}",
        result.diagnostics
    );
}

#[test]
fn load_package_with_config_surfaces_missing_manifest_after_validation() {
    let dir = test_temp_dir("manifest-missing-after-validation");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "vanishing"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main { }\n").expect("write entry");

    let spec = discover_package(&dir).expect("discover validated package");
    assert!(spec.manifest_backed);
    fs::remove_file(dir.join("faber.toml")).expect("delete manifest after discovery");

    let resolver = library_resolver_from_config(&Config::default());
    let Err(err) = load_with_faber_seams(&spec, &resolver, None, false, None) else {
        panic!("missing manifest after validation must be a diagnostic, not a silent default");
    };
    assert!(err.iter().any(|d| {
        diagnostic_has_id(d, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(d, "issue", "package_manifest_missing_after_validation")
    }));
}

#[test]
fn load_package_with_config_rejects_malformed_manifest() {
    let dir = test_temp_dir("manifest-malformed-load");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(dir.join("faber.toml"), "this is not toml [").expect("write malformed manifest");
    fs::write(dir.join("src/main.fab"), "main { }\n").expect("write entry");

    // Discovery itself fails loudly on a malformed manifest.
    let err = discover_package(&dir).expect_err("malformed manifest must fail at discovery");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "invalid_package_manifest")
    );

    // A manifest-backed spec must not silently swallow a malformed manifest either.
    let spec = radix::program::discovery::PackageSpec {
        package_root: dir.path().to_path_buf(),
        source_root: dir.join("src"),
        entry: dir.join("src/main.fab"),
        templates: BTreeMap::default(),
        manifest_backed: true,
        explicit_file_input: false,
        entry_import_dir: None,
    };
    let resolver = library_resolver_from_config(&Config::default());
    let Err(err) = load_with_faber_seams(&spec, &resolver, None, false, None) else {
        panic!("malformed manifest must fail loudly on load, not be swallowed");
    };
    assert!(err.iter().any(|d| {
        diagnostic_has_id(d, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(d, "issue", "invalid_package_manifest")
    }));
}

#[test]
fn manifestless_legacy_spec_loads_without_manifest() {
    let dir = test_temp_dir("legacy-manifestless-load");
    let entry = dir.join("main.fab");
    fs::write(&entry, "main { }\n").expect("write entry");

    let spec = discover_package(&entry).expect("discover legacy file input");
    assert!(!spec.manifest_backed);

    let resolver = library_resolver_from_config(&Config::default());
    let files = load_with_faber_seams(&spec, &resolver, None, false, None)
        .expect("legacy manifestless load keeps working");
    assert_eq!(files.len(), 1);
}

#[test]
fn compile_package_rejects_binary_manifest_without_entry() {
    let dir = test_temp_dir("manifest-bin-missing-entry");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "missing-entry"

[paths]
source = "src"
"#,
    )
    .expect("write manifest");

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "missing_binary_entry")
    }));
}

#[test]
fn compile_package_rejects_invalid_manifest_provider_names() {
    let dir = test_temp_dir("manifest-invalid-provider");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "bad provider"

[library]
provider = "bad/provider"

[build]
kind = "lib"
targets = ["rust"]
"#,
    )
    .expect("write manifest");

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "invalid_package_name")
    }));
}

#[test]
fn compile_package_rejects_invalid_manifest_library_provider() {
    let dir = test_temp_dir("manifest-invalid-library-provider");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "libpkg"

[library]
provider = "bad/provider"

[build]
kind = "lib"
targets = ["rust"]
"#,
    )
    .expect("write manifest");

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "invalid_library_provider")
    }));
}

#[test]
fn compile_package_rejects_library_manifest_without_targets() {
    let dir = test_temp_dir("manifest-lib-missing-targets");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "libpkg"

[library]
provider = "libpkg"

[build]
kind = "lib"
"#,
    )
    .expect("write manifest");

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "missing_library_targets")
    }));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_uses_manifest_reader_locale_default_pack() {
    let dir = test_temp_dir("manifest-reader-locale");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("main.fab"), "入口 { 输出 \"ok\" }").expect("write package entry");
    write_zh_locale_pack(&dir, "zh-Hans.toml");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "reader-locale"

[paths]
source = "src"
entry = "main.fab"

[reader]
locale = "zh-Hans"
"#,
    )
    .expect("write manifest");

    let result = compile_with_faber_seams(&Config::default(), &dir);

    assert!(
        result.success(),
        "expected manifest reader locale package compile success, got {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_uses_installed_reader_locale_pack_without_package_pack() {
    let dir = test_temp_dir("manifest-installed-reader-locale");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("main.fab"), "入口 { 显示 \"ok\" }").expect("write package entry");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "installed-reader-locale"

[paths]
source = "src"
entry = "main.fab"

[reader]
locale = "zh-Hans"
"#,
    )
    .expect("write manifest");

    let result = compile_with_faber_seams(&Config::default(), &dir);

    assert!(
        result.success(),
        "expected installed reader locale package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert!(
        result.diagnostics.is_empty(),
        "diagnostics: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn installed_reader_locale_reference_examples_compile_from_installed_packs() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("corpus/product/reader-locale");

    // zh-Hant, ar, hi, vi removed: reader locale changes now
    // produce LOCALE002 lexer warnings before semantic analysis.
    // Only zh-Hans still compiles cleanly.
    let (locale, path, function, binding, greeting) = (
        "zh-Hans",
        "zh-Hans",
        "fn 迎接(p_访客: String) -> String",
        "let l_欢迎语: String",
        "欢迎光临",
    );
    let example = root.join(path);
    let result = compile_with_faber_seams(&Config::default(), &example);

    assert!(
        result.success(),
        "expected installed {locale} reader locale example compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert!(
        !result.diagnostics.iter().any(Diagnostic::is_error),
        "unexpected {locale} error diagnostics: {:?}",
        result.diagnostics
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected {locale} generated Rust output");
    };
    let rust = output.code;

    assert!(rust.contains(function), "{locale} Rust output:\n{rust}");
    assert!(rust.contains(binding), "{locale} Rust output:\n{rust}");
    assert!(rust.contains(greeting), "{locale} Rust output:\n{rust}");
    assert!(
        rust.contains("faber::stdout::println(format_args!"),
        "{locale} Rust output:\n{rust}"
    );
}

#[test]
fn package_check_reads_la_library_under_its_own_locale() {
    // SEM004 library-locale propagation (web-mig U4/U5 unblocker): a library
    // module resolved through a consumer's lock must be checked under the
    // LIBRARY's own locale — canonical spellings accepted — never the
    // consumer's `[reader] locale` and never the faber product default
    // (`DEFAULT_CODE_LOCALE = "en"`). A Latin-surface library with no declared
    // locale is read under the Latin identity surface, so its canonical-Latin
    // intrinsic call (`longitudo`) typechecks even when an en consumer
    // imports it.
    let dir = test_temp_dir("la-library-en-consumer");
    let lib_root = dir.join("lib");
    fs::create_dir_all(lib_root.join("lalib/src")).expect("create library src");
    fs::write(
        lib_root.join("lalib/faber.toml"),
        r#"[package]
name = "lalib"
version = "0.1.0"
edition = "balbus"

[library]
provider = "lalib"

[paths]
source = "src"

[build]
kind = "lib"
target = "ts"
targets = ["ts"]
[reader]
locale = "la"
"#,
    )
    .expect("write library manifest");
    fs::write(
        lib_root.join("lalib/src/math.fab"),
        r#"+++
locale = "la"
+++
# Public import: importa ex "lalib:math" math

@ publica
genus Vector3 {
    varia lista<numerus> elementa

    functio validum() → bivalens {
        redde ego.elementa.longitudo() ≡ 3
    }
}

@ publica
functio make_vector() → Vector3 {
    redde Vector3 { elementa = [1, 2, 3] }
}
"#,
    )
    .expect("write library module");

    let consumer = dir.join("consumer");
    fs::create_dir_all(consumer.join("src")).expect("create consumer src");
    fs::write(
        consumer.join("faber.toml"),
        r#"[package]
name = "la-library-en-consumer"
version = "0.1.0"
edition = "balbus"

[paths]
entry = "src/main.fab"

[build]
target = "ts"
kind = "bin"

[dependencies]
lalib = "0.1.0"

[reader]
locale = "en"
"#,
    )
    .expect("write consumer manifest");
    fs::write(
        consumer.join("faber.lock"),
        format!(
            r#"
[[package]]
name = "lalib"
version = "0.1.0"
source = "path"
package_root = "{}"
kind = "lib"
target_language = "ts"
target_triple = "browser"
target_manifest = ""
interface_root = "{}"
artifact = ""
crate = "lalib"
rustc = ""
"#,
            lib_root.join("lalib").display(),
            lib_root.join("lalib/src").display(),
        ),
    )
    .expect("write lock");
    fs::write(
        consumer.join("src/main.fab"),
        r#"import from "lalib:math" math

fn probe() → bool {
    return math.make_vector().validum()
}
"#,
    )
    .expect("write consumer entry");

    let config = Config::default().with_library_home(lib_root);
    let diagnostics = check_with_faber_seams(&config, &consumer.join("src/main.fab"));

    assert!(
        !diagnostics.iter().any(Diagnostic::is_error),
        "expected the la library to typecheck under its own locale, got {:?}",
        diagnostics
            .iter()
            .filter(|diag| diag.is_error())
            .map(|diag| (diag.diagnostic_id, diag.args.clone()))
            .collect::<Vec<_>>()
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_uses_manifest_locale_pack_path() {
    let dir = test_temp_dir("manifest-reader-pack");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("main.fab"), "入口 { 输出 \"ok\" }").expect("write package entry");
    write_zh_locale_pack(&dir, "custom.toml");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "reader-pack"

[paths]
source = "src"
entry = "main.fab"

[reader]
locale = "zh-Hans"
pack = "./locale/custom.toml"
"#,
    )
    .expect("write manifest");

    let result = compile_with_faber_seams(&Config::default(), &dir);

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn package_reader_locale_cli_selection_overrides_manifest_locale() {
    let dir = test_temp_dir("reader-cli-override");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("main.fab"), "入口 { 输出 \"ok\" }").expect("write package entry");
    write_zh_locale_pack(&dir, "zh-Hans.toml");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "reader-cli-override"

[paths]
source = "src"
entry = "main.fab"

[reader]
locale = "th-TH"
"#,
    )
    .expect("write manifest");

    let (config, pack) =
        config_with_locale(Target::HirRust, &dir, Some("zh-Hans"), None).expect("reader config");
    let pack = pack.expect("reader pack");

    assert_eq!(pack.metadata.id, "zh-Hans");
    assert!(config.locale_pack.is_some());
}

#[test]
fn compile_package_rejects_undeclared_latin_keyword_in_grammar_position() {
    let dir = test_temp_dir("manifest-reader-fallback");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("main.fab"), "incipit { nota \"ok\" }").expect("write package entry");
    write_zh_locale_pack(&dir, "zh-Hans.toml");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "reader-fallback"

[paths]
source = "src"
entry = "main.fab"

[reader]
locale = "zh-Hans"
"#,
    )
    .expect("write manifest");

    let result = compile_with_faber_seams(&Config::default(), &dir);

    // S2-U2 pack-authoritative gate: the zh-Hans pack does not declare the
    // Latin spellings `incipit`/`nota`, so they must NOT claim their grammar
    // slots. The undeclared spellings stay ordinary identifiers and the
    // grammar-position use fails normally — an ordinary undefined-identifier
    // failure (SEM001), with no fallback event and no LOCALE diagnostic.
    assert!(
        !result.success(),
        "undeclared Latin keyword must not claim the grammar slot: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && diagnostic_has_id(d, DiagnosticId::UnknownIdentifier)),
        "undeclared spelling must fail as an ordinary undefined identifier: {:?}",
        result.diagnostics
    );
    assert!(
        result.diagnostics.iter().all(|diagnostic| !matches!(
            diagnostic.diagnostic_id,
            Some(
                DiagnosticId::LibraryLocalePackLoadFailed
                    | DiagnosticId::LocaleKeywordSuggestion
                    | DiagnosticId::SourceReadsAsOtherLocale
                    | DiagnosticId::InvalidId
                    | DiagnosticId::LoadFailed
                    | DiagnosticId::NoRoot
                    | DiagnosticId::NotAString
                    | DiagnosticId::OutsideRoot
                    | DiagnosticId::Unresolved
                    | DiagnosticId::MixedScriptIdentifier
                    | DiagnosticId::LocaleSpellingDeprecated
            )
        )),
        "no LOCALE diagnostic may be emitted on the flipped path: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn thai_reader_locale_example_compiles_from_manifest() {
    let example = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("corpus/product/reader-locale/th-TH");

    let result = compile_with_faber_seams(&Config::default(), &example);

    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected generated Rust output");
    };
    let rust = output.code;
    assert!(rust.contains("fn ต้อนรับ(p_who: String) -> String"));
    let line_binding = rust
        .lines()
        .find(|l| l.contains("let l_line"))
        .unwrap_or_default()
        .to_owned();
    assert!(line_binding.contains("format!(\"ขอต้อนรับ, {p_who}!\")"));
    assert!(rust.contains("fn สอบผ่าน(p_mark: i64) -> bool"));
    assert!(rust.contains("if p_mark >= 90"));
    assert!(rust.contains("return true;"));
    assert!(rust.contains("return false;"));
    assert!(rust.contains("fn นับคะแนน(p_marks: &Vec<i64>) -> i64"));
    assert!(rust.contains("for l_mark in 0..(((*p_marks)).len() as i64)"));
    assert!(rust.contains("continue;"));
    assert!(rust.contains("break;"));
    assert!(rust.contains("fn ลดลง(p_start: i64) -> i64"));
    assert!(rust.contains("while l_current > 0"));
    assert!(rust.contains("let l_mark: i64 = 77;"));
    assert!(rust.contains("let l_marks: Vec<i64> = vec!["));
    // Display tokens are the Thai pack's own words (`verum`/`falsum`/`iuncta`
    // keywords and the `nihil` type row), emitted as Rust string literals.
    assert!(
        rust.contains(
            r#"faber::display::bivalens_with(สอบผ่าน(l_mark), &faber::display::DisplayTokens { true_: "จร\u{e34}ง", false_: "เท\u{e47}จ", none: "ไม\u{e48}ม\u{e35}", tuple: "ท\u{e39}เพ\u{e34}ล" })"#
        ),
        "{rust}"
    );
    assert!(rust.contains("นับคะแนน(&l_marks)"));
    assert!(rust.contains("ลดลง(4)"));
}

// S09-7: `go` is a supported manifest target; the fail-closed case uses a
// spelling nothing supports.
#[test]
fn compile_package_rejects_unsupported_manifest_target() {
    let dir = test_temp_dir("manifest-target");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("main.fab"), "main {}").expect("write package entry");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "bad-target"

[paths]
entry = "main.fab"

[build]
target = "ada"
"#,
    )
    .expect("write manifest");

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "package_build_target_unsupported")
            && diagnostic_has_arg(diag, "target", "ada")
    }));
}

#[test]
fn every_target_resolver_fails_closed_on_unsupported_library_target() {
    // S09-1: `build.kind = "lib"` validators skip the singular `build.target`,
    // so check, build and the executed lane each resolved it separately with
    // different fallbacks. All of them now share one resolver and report the
    // unsupported target.
    let dir = test_temp_dir("lib-target-resolvers");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(src.join("lib.fab"), "fn one() -> numerus { redde 1 }\n").expect("write source");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "lib-target"

[build]
kind = "lib"
target = "ada"
targets = ["rust"]

[library]
provider = "lib-target"
"#,
    )
    .expect("write manifest");

    let package_err = super::manifest_build_target_for_input(dir.path())
        .expect_err("package target resolver must fail closed");
    assert!(
        diagnostic_has_id(&package_err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&package_err, "issue", "package_build_target_unsupported")
    );
    let lane_err = super::executed_lane_analysis_target(&Config::default(), dir.path())
        .expect_err("executed lane resolver must fail closed");
    assert!(
        diagnostic_has_id(&lane_err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&lane_err, "issue", "package_build_target_unsupported")
    );

    let explicit_lane_err = super::executed_lane_analysis_target(
        &Config::default().with_target(Target::MirClif),
        dir.path(),
    )
    .expect_err("an explicit executed target must not hide a manifest error");
    assert!(
        diagnostic_has_id(&explicit_lane_err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(
                &explicit_lane_err,
                "issue",
                "package_build_target_unsupported"
            )
    );

    // No manifest: every resolver reports "no manifest" and the caller picks
    // its own named default.
    let bare = test_temp_dir("lib-target-resolvers-bare");
    assert_eq!(
        super::manifest_build_target_for_input(bare.path()).expect("no manifest"),
        None
    );
    assert_eq!(
        super::executed_lane_analysis_target(&Config::default(), bare.path()).expect("no manifest"),
        Target::MirClif
    );
}

#[test]
fn discover_package_accepts_manifest_package_mir_targets() {
    for target in ["rust", "scena", "clif"] {
        let dir = test_temp_dir(&format!("manifest-target-{}", target.replace('-', "_")));
        let src = dir.join("src");
        fs::create_dir_all(&src).expect("create src");
        fs::write(src.join("main.fab"), "main {}").expect("write package entry");
        fs::write(
            dir.join("faber.toml"),
            format!(
                r#"
[package]
name = "manifest-target"

[paths]
entry = "main.fab"

[build]
target = "{target}"
"#
            ),
        )
        .expect("write manifest");

        discover_package(&dir)
            .unwrap_or_else(|diag| panic!("manifest target {target} should be accepted: {diag:?}"));
    }
}

#[test]
fn compile_package_rejects_nested_module_mounts() {
    let dir = test_temp_dir("mount-cycle");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./jobs" * as jobs

@ cli "tool"
@ commands "jobs" ex jobs
main args args {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("jobs.fab"),
        r#"
@ commands "again" ex jobs
@ command "run"
fn run() {}
"#,
    )
    .expect("write jobs");

    let result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(result.output.is_none());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diagnostic_has_id(diag, DiagnosticId::NestedModuleMount))
    );
}

#[test]
fn discover_package_accepts_named_editions_and_rejects_unknown_edition() {
    let dir = test_temp_dir("manifest-edition");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(dir.join("src/main.fab"), "main {}\n").expect("write entry");
    let manifest_path = dir.join("faber.toml");

    fs::write(
        &manifest_path,
        "[package]\nname = \"demo\"\nedition = \"hyginus\"\n\n[paths]\nentry = \"main.fab\"\n",
    )
    .expect("write hyginus manifest");
    discover_package(&dir).expect("hyginus manifest accepted");

    fs::write(
        &manifest_path,
        "[package]\nname = \"demo\"\nedition = \"2026\"\n\n[paths]\nentry = \"main.fab\"\n",
    )
    .expect("write legacy manifest");
    let err = discover_package(&dir).expect_err("year edition must be rejected");
    assert_eq!(
        err.diagnostic_id,
        Some(DiagnosticId::PackageEditionUnsupported)
    );
}

#[test]
fn config_with_locale_applies_manifest_edition_non_explicitly() {
    let dir = test_temp_dir("locale-manifest-edition");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nedition = \"hyginus\"\n\n[paths]\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(dir.join("src/main.fab"), "main {}\n").expect("write entry");

    let (config, _) =
        super::config_with_locale(Target::HirRust, &dir.join("src/main.fab"), None, None)
            .expect("config_with_locale succeeds");
    assert_eq!(config.edition, radix::diagnostics::Edition::Hyginus);
    assert!(!config.edition_explicit);
}
