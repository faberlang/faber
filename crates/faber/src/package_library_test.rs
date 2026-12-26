use super::*;

/// Output sinks must not lower through `format!`. Two legitimate sources of
/// `format!(` exist in a package build: the generated `Debug` impl of a genus,
/// which prints its construction literal (design note, rd4a/pr3) — imported norma
/// genera such as `scrinium` carry one, with `format!` for optional fields —

#[test]
fn compile_package_refuses_removed_norma_yaml_module() {
    let dir = test_temp_dir("norma-yaml-import");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:yaml" yaml

main {}
"#,
    )
    .expect("write entry");

    // Q2: yaml left core. The specifier is an unknown library module.
    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(result.output.is_none());
    let unknown_module = result
        .diagnostics
        .iter()
        .find(|diag| diagnostic_has_id(diag, DiagnosticId::UnknownLibraryModule))
        .expect("unknown built-in library module diagnostic");
    assert!(diagnostic_has_arg(
        unknown_module,
        "specifier",
        "norma:yaml"
    ));
    let known_modules = unknown_module
        .args
        .iter()
        .find(|arg| arg.name == "known_modules")
        .map(|arg| arg.value.as_str())
        .expect("known_modules arg");
    assert!(!known_modules.contains("yaml"));
}

#[test]
fn compile_package_rejects_removed_norma_time_method_calls() {
    let dir = test_temp_dir("norma-tempus-removed-method");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:time" time

main {
  time.siste(1)
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);

    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diag.is_error()
            && diagnostic_has_id(diag, DiagnosticId::NamespaceMissingExport)
            && diagnostic_has_arg(diag, "member", "siste")
            && diag
                .source_line
                .as_deref()
                .is_some_and(|line| line.contains("siste"))
    }));
}

#[test]
fn compile_package_rejects_removed_norma_vector_placeholder_calls() {
    for (method, args) in [("crea", "[0]"), ("shuffle", "null, [0]")] {
        let dir = test_temp_dir(&format!("norma-vector-removed-{method}"));
        let entry = dir.join("main.fab");
        fs::write(
            &entry,
            format!(
                r#"
import from "norma:vector" vector

main {{
  vector.{method}({args})
}}
"#
            ),
        )
        .expect("write entry");

        let result = compile_with_faber_seams(&Config::default(), &entry);

        assert!(result.output.is_none());
        assert!(
            result.diagnostics.iter().any(|diag| diag.is_error()
                && diagnostic_has_id(diag, DiagnosticId::NamespaceMissingExport)
                && diagnostic_has_arg(diag, "member", method)
                && diag
                    .source_line
                    .as_deref()
                    .is_some_and(|line| line.contains(method))),
            "expected removed vector.{method} namespace-export diagnostic, got {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn library_resolver_discovers_builtin_norma_modules_without_allowlist() {
    let resolved = crate::library::default_library_resolver()
        .resolve("norma:fs")
        .expect("resolve should not fail")
        .expect("norma:fs should resolve");

    assert_eq!(resolved.package, "norma");
    assert_eq!(resolved.module_path, vec!["fs"]);
    assert!(resolved.interface_path.ends_with("norma/src/fs.fab"));
}

#[test]
fn library_resolver_rejects_retired_norma_hal_paths() {
    let err = crate::library::default_library_resolver()
        .resolve("norma:hal/solum")
        .expect_err("norma:hal/solum should be rejected");

    assert!(matches!(
        err,
        LibraryResolveError::ModuleUnknown {
            specifier,
            package,
            ..
        } if specifier == "norma:hal/solum" && package == "norma"
    ));
}

#[test]
fn check_package_typechecks_builtin_library_file_imports_against_interfaces() {
    let dir = test_temp_dir("norma-json-solve-interface");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "norma-json-solve-interface"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    let entry = dir.join("src/main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:json/solve" solve

main {
  solve.nonexistent("{}")
}
"#,
    )
    .expect("write entry");

    let diagnostics = check_with_faber_seams(&Config::default(), &dir.join("faber.toml"));
    assert!(diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::NamespaceMissingExport)
            && diagnostic_has_arg(diag, "member", "nonexistent")
    }));
}

#[test]
fn check_package_resolves_wildcard_library_import_bindings() {
    // `public * as <alias>` library imports must resolve in the check path the
    // same way the driver/emit path handles them (PKG001 regression guard).
    let dir = test_temp_dir("wildcard-lib-import-check");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "wildcard-lib-import-check"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    let entry = dir.join("src/main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:fs/path" public * as path

main {
    let string name ← path.file_name("/usr/bin/faber")
    print name
}
"#,
    )
    .expect("write entry");

    let diagnostics = check_with_faber_seams(&Config::default(), &dir.join("faber.toml"));
    assert!(
        !diagnostics.iter().any(radix::Diagnostic::is_error),
        "expected wildcard library import to resolve in check, got {:?}",
        diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.args.clone()))
            .collect::<Vec<_>>()
    );
}

#[test]
fn compile_package_rejects_faber_kernel_imports() {
    let dir = test_temp_dir("faber-kernel-package");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "faber:json" json
main {}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "kernel_import_script_mode_only")
    }));
}

#[test]
fn compile_package_reports_unknown_library_modules() {
    let dir = test_temp_dir("norma-nope");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:nope" nope
main {}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(result.output.is_none());
    let unknown_module = result
        .diagnostics
        .iter()
        .find(|diag| diagnostic_has_id(diag, DiagnosticId::UnknownLibraryModule))
        .expect("unknown built-in library module diagnostic");
    assert!(diagnostic_has_arg(
        unknown_module,
        "specifier",
        "norma:nope"
    ));
    let known_modules = unknown_module
        .args
        .iter()
        .find(|arg| arg.name == "known_modules")
        .map(|arg| arg.value.as_str())
        .expect("known_modules arg");
    assert!(known_modules.contains("fs"));
    assert!(!known_modules.contains("nope"));
}

#[test]
fn compile_package_rejects_old_norma_slash_library_imports() {
    let dir = test_temp_dir("norma-old-slash");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma/http" http
main {}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "old_builtin_norma_specifier")
            && diagnostic_has_arg(diag, "replacement", "norma:http")
    }));
}

#[test]
fn compile_package_reports_unknown_provider_without_local_fallback() {
    let dir = test_temp_dir("unknown-provider");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "sqlite:client" client
main {}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "unknown_library_provider")
            && diagnostic_has_arg(diag, "provider", "sqlite")
            && diagnostic_has_arg(diag, "specifier", "sqlite:client")
    }));
    assert!(!result.diagnostics.iter().any(|diag| diagnostic_has_arg(
        diag,
        "issue",
        "package_import_unsupported_path"
    )));
}

#[test]
fn aliased_norma_import_preserves_provider_identity_in_analysis() {
    let dir = test_temp_dir("aliased-norma-provider");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:http" http as rete
import from "norma:http/response" response

main async {
  let _ responsum ↢ rete.get("http://127.0.0.1:9")
}
"#,
    )
    .expect("write entry");

    let package = analyze_with_faber_seams(&Config::default(), &entry).expect("analyze package");
    let analysis = &package.entry_node().expect("entry unit").analysis;

    let binding = library_binding_by_module(analysis, &["http"]);
    assert_eq!(
        binding.identity.provider,
        LibraryProvider::Builtin("norma".to_owned())
    );
    assert_eq!(binding.identity.module_path, vec!["http"]);
    assert!(binding.rust_runtime_module.is_none());

    assert!(
        analysis.hir.items.iter().all(|item| {
            let name = match &item.kind {
                HirItemKind::Interface(interface) => analysis.interner.resolve(interface.name),
                HirItemKind::Struct(strukt) => analysis.interner.resolve(strukt.name),
                HirItemKind::TypeAlias(alias) => analysis.interner.resolve(alias.name),
                _ => return true,
            };
            name != "Response"
        }),
        "library types should not be source-spliced into importer HIR"
    );
    assert!(
        analysis.libraries.items.values().all(|item| {
            !(library_path_eq(&item.identity.module_path, &["http"])
                && item.exported_name == "Response")
        }),
        "Response must not be exported at [http] (no facade interface or type-alias)"
    );
    assert!(
        package
            .entry_node()
            .expect("entry unit")
            .expanded_library_imports
            .iter()
            .any(
                |import| library_path_eq(&import.module.module_path, &["http", "response"])
                    && import.module.package == "norma"
            ),
        "rete import closure must include the Response leaf at [http, response]"
    );
    let item = library_item_by_export(
        analysis,
        &["http", "response"],
        "Response",
        LibraryItemKind::Struct,
    );
    assert_eq!(
        item.identity.provider,
        LibraryProvider::Builtin("norma".to_owned())
    );
    assert_eq!(item.identity.module_path, vec!["http", "response"]);
    assert_eq!(item.exported_name, "Response");
    assert_eq!(item.kind, LibraryItemKind::Struct);
    assert_eq!(item.rust_runtime_type.as_deref(), None);
    assert!(!item.elide_rust_decl);
}

#[test]
fn resolved_library_module_shape_can_describe_future_sqlite_without_rust_metadata() {
    let module = ResolvedLibraryModule::new(
        "sqlite",
        vec!["transactio".to_owned()],
        "/tmp/faber-libs/sqlite/transactio.fab",
    );

    assert_eq!(module.package, "sqlite");
    assert_eq!(module.module_path, vec!["transactio"]);
    assert_eq!(module.module_name(), Some("transactio"));
    assert!(module.interface_path.ends_with("sqlite/transactio.fab"));
}

fn write_installed_library_manifest(
    library_home: &Path,
    provider: &str,
    source_root: &str,
    module_path: Option<&str>,
) {
    let package_root = library_home.join(provider);
    fs::create_dir_all(&package_root).expect("create installed package root");
    fs::write(
        package_root.join("faber.toml"),
        format!(
            r#"
[package]
name = "{provider}"
version = "0.1.0"

[library]
provider = "{provider}"

[paths]
source = "{source_root}"

[build]
kind = "lib"
targets = ["rust"]
"#
        ),
    )
    .expect("write installed manifest");
    if let Some(module_path) = module_path {
        let path = package_root
            .join(source_root)
            .join(format!("{module_path}.fab"));
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create installed source root");
        }
        fs::write(
            path,
            r#"
fn label() → string {
    return "installed"
}
"#,
        )
        .expect("write installed module");
    }
}

#[test]
fn library_resolver_reports_installed_manifest_missing_source_root() {
    let library_home = test_temp_dir("installed-missing-source-root-home");
    // A supported `src` root that was never materialized still surfaces the
    // missing-source-root diagnostic; an unsupported root is rejected even
    // earlier (see installed_library_with_unsupported_source_root_is_rejected).
    write_installed_library_manifest(library_home.path(), "altlib", "src", None);

    let dir = test_temp_dir("installed-missing-source-root-app");
    fs::create_dir_all(dir.join("src")).expect("create app src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "installed-missing-source-root-app"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write app manifest");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "altlib:math/add" add

main {
    print add.label()
}
"#,
    )
    .expect("write app entry");

    let result = compile_with_faber_seams(&config_with_library_home(library_home.path()), &dir);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "missing_installed_library_source_root")
            && diagnostic_has_arg(diag, "provider", "altlib")
    }));
}

#[test]
fn installed_library_with_unsupported_source_root_is_rejected() {
    let library_home = test_temp_dir("installed-unsupported-source-root-home");
    // validation step 0 restricts `[paths].source` to `src` and `.`, so an installed
    // library whose manifest declares a depth-1 custom root is rejected at
    // discovery instead of silently resolving (or dropping) a source dir.
    write_installed_library_manifest(library_home.path(), "altlib", "interfaces", None);

    let dir = test_temp_dir("installed-unsupported-source-root-app");
    fs::create_dir_all(dir.join("src")).expect("create app src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "installed-unsupported-source-root-app"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write app manifest");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "altlib:math/add" add

main {
    print add.label()
}
"#,
    )
    .expect("write app entry");

    let result = compile_with_faber_seams(&config_with_library_home(library_home.path()), &dir);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "invalid_installed_library_manifest")
            && diagnostic_has_arg(diag, "provider", "altlib")
            && diagnostic_has_arg(
                diag,
                "cause_issue",
                "package_member_unsupported_source_root",
            )
    }));
}

#[test]
fn transitive_library_import_cycle_is_rejected() {
    let library_home = test_temp_dir("transitive-cycle-library_home");
    write_temp_library_fixture(
        library_home.path(),
        "cycle_a",
        r#"+++
locale = "la"
+++
importa ex "norma:cycle_b" cycle_b

functio label() → textus {
    redde "a"
}
"#,
    );
    write_temp_library_fixture(
        library_home.path(),
        "cycle_b",
        r#"+++
locale = "la"
+++
importa ex "norma:cycle_a" cycle_a

functio label() → textus {
    redde "b"
}
"#,
    );

    let dir = test_temp_dir("transitive-cycle-entry");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:cycle_a" cycle_a

main {
    print cycle_a.label()
}
"#,
    )
    .expect("write entry");

    let config = config_with_library_home(library_home.path());
    let spec = discover_package(&entry).expect("package");
    let resolver = library_resolver_from_config(&config);
    let files = load_with_faber_seams(&spec, &resolver, Some(&english_pack()), false, None);
    assert!(files.is_err(), "cycle should fail package load");
    let err = files.err().expect("diagnostics");
    assert!(err.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "library_import_cycle")
            && diagnostic_has_arg(diag, "cycle", "cycle_a -> cycle_b -> cycle_a")
    }));

    let result = compile_with_faber_seams(&config, &entry);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "library_import_cycle")
    }));
}

#[test]
fn transitive_library_conflicting_aliases_are_rejected() {
    let dir = test_temp_dir("transitive-alias-conflict");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:csv" csv
import from "norma:text" text as ropes

main {
    print csv.parse("a,b").longitudo()
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "library_conflicting_aliases")
            && diagnostic_has_arg(diag, "module", "text")
            && diagnostic_has_arg(diag, "alias", "ropes")
    }));
}

#[test]
fn latin_transitive_library_import_closure_preserves_public_visibility() {
    let library_home = test_temp_dir("transitive-publica-library_home");
    write_temp_library_fixture(
        library_home.path(),
        "child",
        r#"+++
locale = "la"
+++
functio label() → textus {
    redde "child"
}
"#,
    );
    write_temp_library_fixture(
        library_home.path(),
        "parent",
        r#"+++
locale = "la"
+++
importa ex "norma:child" publica child

functio parent_label() → textus {
    redde "parent"
}
"#,
    );

    let dir = test_temp_dir("transitive-publica-entry");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:parent" parent

main {
    print parent.label()
}
"#,
    )
    .expect("write entry");

    let config = config_with_library_home(library_home.path());
    let spec = discover_package(&entry).expect("package");
    let resolver = library_resolver_from_config(&config);
    let files = load_with_faber_seams(&spec, &resolver, Some(&english_pack()), false, None)
        .expect("load package");
    let file = files
        .iter()
        .find(|file| file.path == entry)
        .expect("entry file");

    let child = file
        .expanded_library_imports
        .iter()
        .find(|import| import.binding == "child")
        .expect("child import");
    let parent = file
        .expanded_library_imports
        .iter()
        .find(|import| import.binding == "parent")
        .expect("parent import");
    assert_eq!(child.visibility, radix::module::syntax::Visibility::Public);
    assert_eq!(
        parent.visibility,
        radix::module::syntax::Visibility::Private
    );
}

#[test]
fn latin_private_transitive_library_import_does_not_surface_as_nested_namespace_binding() {
    let library_home = test_temp_dir("privata-transitive-library_home");
    write_temp_library_fixture(
        library_home.path(),
        "child",
        r#"+++
locale = "la"
+++
functio label() → textus {
    redde "child"
}
"#,
    );
    write_temp_library_fixture(
        library_home.path(),
        "parent",
        r#"+++
locale = "la"
+++
importa ex "norma:child" child

functio parent_label() → textus {
    redde "parent"
}
"#,
    );

    let dir = test_temp_dir("privata-transitive-entry");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:parent" parent

main {
    print parent.child.label()
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&config_with_library_home(library_home.path()), &entry);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::NamespaceMissingExport)
            && diagnostic_has_arg(diag, "member", "child.label")
    }));
}

#[test]
fn library_import_refuses_unstable_method_and_function_with_sem017() {
    // F1b: an importer of a locked library provider whose
    // interface declares a bodiless `@ unstable` genus method and a bodiless
    // `@ unstable` free function is refused for each call. The importer reads
    // the provider's gates from its extracted file interface.
    let dir = test_temp_dir("library-nondum-method-and-function");
    let lib_root = dir.join("libs");
    let provider = lib_root.join("prov");
    fs::create_dir_all(provider.join("src")).expect("create provider src");
    fs::write(
        provider.join("src/module.fab"),
        r#"+++
locale = "en"
+++
@ public
class Socket {
    mut string host

    @ unstable "pending host dispatch"
    fn send(string data) → void

    fn name() → string {
        return self.host
    }
}

@ public
@ unstable "pending host dispatch"
fn parse_later(string text) → string
"#,
    )
    .expect("write provider module");

    let consumer = dir.join("consumer");
    fs::create_dir_all(consumer.join("src")).expect("create consumer src");
    fs::write(
        consumer.join("faber.toml"),
        r#"[package]
name = "nondum-consumer"
version = "0.1.0"
edition = "balbus"

[paths]
entry = "src/main.fab"

[build]
target = "ts"
kind = "bin"

[dependencies]
prov = "0.1.0"
"#,
    )
    .expect("write consumer manifest");
    fs::write(
        consumer.join("faber.lock"),
        format!(
            r#"
[[package]]
name = "prov"
version = "0.1.0"
source = "path"
package_root = "{}"
kind = "lib"
target_language = "ts"
target_triple = "browser"
target_manifest = ""
interface_root = "{}"
artifact = ""
crate = "prov"
rustc = ""
"#,
            provider.display(),
            provider.join("src").display(),
        ),
    )
    .expect("write lock");
    fs::write(
        consumer.join("src/main.fab"),
        r#"import from "prov:module" module

main {
    let module.Socket s ← module.Socket { host = "h" }
    s.send("x")
    print module.parse_later("a")
}
"#,
    )
    .expect("write consumer entry");

    let config = Config::default().with_library_home(lib_root);
    let diagnostics = check_with_faber_seams(&config, &consumer.join("src/main.fab"));
    let refused = diagnostics
        .iter()
        .filter(|diag| diagnostic_has_id(diag, DiagnosticId::NondumFunctionForTarget))
        .count();
    assert_eq!(
        refused,
        2,
        "expected SEM017 for the method call and the function call, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

fn build_library_tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut compressed = Vec::new();
    {
        let encoder =
            flate2::write::GzEncoder::new(&mut compressed, flate2::Compression::default());
        let mut builder = tar::Builder::new(encoder);
        for (name, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder
                .append_data(&mut header, name, *data)
                .expect("append library tar entry");
        }
        let encoder = builder.into_inner().expect("finish tar");
        encoder.finish().expect("finish gzip");
    }
    compressed
}

#[test]
fn managed_any_library_install_aliased_nested_and_offline_locked_rebuild() {
    use super::release_registry::{
        FaberCompatibility, FetchError, InstallOptions, PackageRole, RegistryTransport,
        ScopedInstallOutcome, ScopedSpec, install_scoped, list_installed,
    };
    use handroll::sha256_hex;
    use radix::program::library::LibraryHomeKind;
    use semver::Version;
    use std::collections::HashMap;

    struct LocalMirrorTransport {
        routes: HashMap<String, Vec<u8>>,
    }

    impl RegistryTransport for LocalMirrorTransport {
        fn fetch_bytes(&mut self, url: &str) -> Result<Vec<u8>, FetchError> {
            self.routes
                .get(url)
                .cloned()
                .ok_or_else(|| FetchError::NotFound(format!("404 {url}")))
        }
    }

    let root = test_temp_dir("managed-any-library-e2e");
    let managed_root = root.join("faber-home");
    let download_base = "https://github.com/acme/releases/releases/download";
    let catalog_url = "https://github.com/acme/releases/releases/download/catalog/slabkit.json";

    // Synthetic pure-Faber `"any"`-target library with nested `slab/*` modules + self-import.
    let lib_manifest = br#"[package]
name = "slabkit"
version = "1.0.0"

[library]
provider = "slabkit"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust", "clif"]
"#;
    let id_fab = r#"+++
locale = "en"
+++
@ public
fn slab_tag() → text {
    return "slab-001"
}
"#
    .as_bytes();
    let kernels_fab = r#"+++
locale = "en"
+++
import from "slabkit:slab/id" id

@ public
fn kernel_summary() → text {
    return id.slab_tag()
}
"#
    .as_bytes();
    let archive = build_library_tar_gz(&[
        ("slabkit-v1.0.0/faber.toml", lib_manifest),
        ("slabkit-v1.0.0/src/slab/id.fab", id_fab),
        ("slabkit-v1.0.0/src/slab/kernels.fab", kernels_fab),
    ]);
    let archive_sha = sha256_hex(&archive);
    let archive_name = "slabkit-v1.0.0-any.tar.gz";
    let sha_name = "slabkit-v1.0.0-any.tar.gz.sha256";
    let id_name = "slabkit-v1.0.0-any.identity.json";

    let mut routes = HashMap::new();
    routes.insert(
        format!("{download_base}/slabkit-v1.0.0/{archive_name}"),
        archive,
    );
    routes.insert(
        format!("{download_base}/slabkit-v1.0.0/{sha_name}"),
        format!("{archive_sha}  {archive_name}\n").into_bytes(),
    );
    routes.insert(
        format!("{download_base}/slabkit-v1.0.0/{id_name}"),
        serde_json::to_vec(&serde_json::json!({
            "schemaVersion": 1,
            "package": "@acme/slabkit",
            "component": "slabkit",
            "version": "1.0.0",
            "role": "library",
            "provider": "slabkit",
            "faber": ">=1.35.0, <2.0.0",
            "protocol_version": 1,
            "schema_versions": {},
            "commit": "abcdef01",
            "target_triple": "any",
            "archive": archive_name,
            "archiveSha256": archive_sha,
        }))
        .expect("serialize identity json"),
    );
    routes.insert(
        catalog_url.to_owned(),
        serde_json::to_vec(&serde_json::json!({
            "schemaVersion": 1,
            "package": "@acme/slabkit",
            "component": "slabkit",
            "role": "library",
            "provider": "slabkit",
            "releases": [{
                "version": "1.0.0",
                "tag": "slabkit-v1.0.0",
                "faber": ">=1.35.0, <2.0.0",
                "protocol_version": 1,
                "schema_versions": {},
                "assets": {
                    "any": {
                        "archive": archive_name,
                        "sha256": sha_name,
                        "identity": id_name,
                    }
                }
            }]
        }))
        .expect("serialize catalog json"),
    );

    let mut transport = LocalMirrorTransport { routes };
    let spec = ScopedSpec::parse("@acme/slabkit").expect("parse scoped spec");
    let compat = FaberCompatibility::new(Version::new(1, 39, 0), 167, 2, 4, Some(1));
    let options = InstallOptions {
        force: false,
        host_triple: Some("x86_64-unknown-linux-gnu"),
        base_url: None,
    };
    let ScopedInstallOutcome::Installed(summary) = install_scoped(
        &managed_root,
        &spec,
        &compat,
        &options,
        &mut transport,
        &|_, _| Ok(()),
    )
    .expect("install any-target library into clean managed home") else {
        panic!("expected Installed outcome");
    };
    assert_eq!(summary.role, PackageRole::Library);
    assert_eq!(summary.package, "@acme/slabkit");
    assert_eq!(summary.version, "1.0.0");
    let receipts = list_installed(&managed_root).expect("list installed receipts");
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0].installed_versions[0].target_triple, "any");

    // 1. Unlocked consumer resolving against the managed home (no `--library-home`) via alias + scoped.
    let unlocked_app = root.join("unlocked-app");
    fs::create_dir_all(unlocked_app.join("src")).expect("create unlocked app src");
    fs::write(
        unlocked_app.join("faber.toml"),
        r#"[package]
name = "unlocked-app"
version = "0.1.0"

[paths]
entry = "src/main.fab"

[dependencies]
slab = "@acme/slabkit"
"#,
    )
    .expect("write unlocked app manifest");
    fs::write(
        unlocked_app.join("src/main.fab"),
        r#"import from "slab:slab/kernels" kernels
import from "@acme/slabkit:slab/id" id

main {
    print kernels.kernel_summary()
    print id.slab_tag()
}
"#,
    )
    .expect("write unlocked app entry");

    let managed_libs = managed_root.join("libraries");
    thread_local! {
        static TEST_MANAGED_LIBS: std::cell::RefCell<Option<PathBuf>> =
            const { std::cell::RefCell::new(None) };
    }
    TEST_MANAGED_LIBS.with(|slot| *slot.borrow_mut() = Some(managed_libs));
    fn managed_resolver_for_test(
        _config: &Config,
        package_root: &Path,
    ) -> Result<LibraryResolver, Vec<Diagnostic>> {
        let manifest_path = package_root.join(super::MANIFEST_FILE);
        let manifest = super::read_manifest(&manifest_path).map_err(|diag| vec![*diag])?;
        let aliases = radix::program::manifest::validate_dependencies_table(
            &manifest.dependencies,
            &manifest_path,
        )
        .map_err(|diag| vec![*diag])?;
        let libs = TEST_MANAGED_LIBS.with(|slot| slot.borrow().clone().expect("managed libs"));
        Ok(crate::library::with_embedded_norma_fallback(
            LibraryResolver::new(libs)
                .with_home_kind(LibraryHomeKind::Managed)
                .with_dependency_aliases(aliases),
        ))
    }
    // Verify managed home check succeeds without setting `Config.library_home`.
    let managed_seams = radix::program::analyze::AnalysisSeams {
        locale_loader: faber_analysis_seams().locale_loader,
        manifest_validator: faber_analysis_seams().manifest_validator,
        resolver_for_package: managed_resolver_for_test,
    };
    let unlocked_diags =
        radix::program::analyze::check_package(&Config::default(), &unlocked_app, &managed_seams);
    TEST_MANAGED_LIBS.with(|slot| *slot.borrow_mut() = None);
    assert!(
        !unlocked_diags.iter().any(Diagnostic::is_error),
        "managed home aliased + nested self-import check failed: {unlocked_diags:?}"
    );

    // Drop transport to enforce offline boundary from here onward.
    drop(transport);

    // 2. Locked offline rebuild (`faber.lock`, `Config::default()`, NO `--library-home`, NO network).
    let locked_app = root.join("locked-app");
    fs::create_dir_all(locked_app.join("src")).expect("create locked app src");
    fs::write(
        locked_app.join("faber.toml"),
        r#"[package]
name = "locked-app"
version = "0.1.0"

[paths]
entry = "src/main.fab"

[build]
kind = "bin"
target = "rust"

[dependencies]
slab = "@acme/slabkit"
"#,
    )
    .expect("write locked app manifest");
    fs::write(
        locked_app.join("faber.lock"),
        format!(
            r#"[[package]]
name = "@acme/slabkit"
version = "1.0.0"
source = "release:@acme/slabkit"
package_root = "{}"
kind = "lib"
target_language = "faber"
target_triple = "any"
target_manifest = ""
interface_root = "{}"
artifact = ""
crate = "slabkit"
rustc = ""
content_sha256 = "{archive_sha}"
"#,
            summary.active_path.display(),
            summary.active_path.join("src").display(),
        ),
    )
    .expect("write locked app faber.lock");
    fs::write(
        locked_app.join("src/main.fab"),
        r#"import from "slab:slab/kernels" kernels
import from "@acme/slabkit:slab/id" id

main {
    print kernels.kernel_summary()
    print id.slab_tag()
}
"#,
    )
    .expect("write locked app entry");

    let locked_check = check_with_faber_seams(&Config::default(), &locked_app);
    assert!(
        !locked_check.iter().any(Diagnostic::is_error),
        "locked offline check failed: {locked_check:?}"
    );

    let locked_compile = compile_with_faber_seams(&Config::default(), &locked_app);
    assert!(
        !locked_compile.diagnostics.iter().any(Diagnostic::is_error),
        "locked offline compile failed: {:?}",
        locked_compile.diagnostics
    );
    assert!(
        locked_compile
            .output
            .as_deref()
            .is_some_and(|out| !out.is_empty()),
        "locked offline compile produced empty output"
    );
}
