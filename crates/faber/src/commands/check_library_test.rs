use std::path::Path;
use std::process::Command;

use super::check_library::{
    CheckLibraryError, check_dev_library, check_dev_library_with_policy, check_target,
    render_checkout, resolve_dev_library_from,
};
use super::format_test::faber_binary;
use faber_cli::library::{
    LibraryHomeSource, LibraryRootRule, ResolvedLibraryHome, SpecifierIdentity, specifier_identity,
};

fn kv(report: &str, key: &str) -> String {
    let prefix = format!("{key}=");
    for line in report.lines() {
        if let Some(value) = line.strip_prefix(&prefix) {
            return value.to_owned();
        }
    }
    panic!("missing key {key} in:\n{report}");
}

fn write_file(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create parent");
    }
    std::fs::write(path, contents).expect("write file");
}

fn configured_home(path: &Path) -> ResolvedLibraryHome {
    ResolvedLibraryHome {
        path: path.to_path_buf(),
        source: LibraryHomeSource::Configured,
    }
}

const LIB_FAB: &str = "+++\nlocale = \"en\"\n+++\n@ public\nfn one() → signed {\n    return 1\n}\n";

#[test]
fn check_library_src_fallback_ignores_garbage_cista_toml() {
    let root = tempfile::tempdir().expect("temp home");
    write_file(
        &root.path().join("norma/cista.toml"),
        "this is not toml {{{",
    );
    write_file(
        &root.path().join("norma/not-src/hidden.fab"),
        "fn hidden() → signed { return 0 }\n",
    );
    write_file(&root.path().join("norma/src/solum.fab"), LIB_FAB);

    let checkout =
        resolve_dev_library_from("norma", configured_home(root.path())).expect("resolve norma");
    assert_eq!(checkout.root_rule, LibraryRootRule::SrcFallback);
    assert_eq!(checkout.source_root, root.path().join("norma/src"));
    assert_eq!(
        specifier_identity(&checkout.name),
        SpecifierIdentity::Builtin
    );
    assert_eq!(kv(&render_checkout(&checkout), "identity"), "builtin");
    assert_eq!(kv(&render_checkout(&checkout), "root_rule"), "src-fallback");

    let diagnostics = check_dev_library(&checkout);
    assert!(
        !diagnostics
            .iter()
            .any(radix::module::diagnostics::Diagnostic::is_error),
        "src-fallback norma fixture must check clean: {diagnostics:?}"
    );
}

#[test]
fn check_library_uses_faber_toml_source_dot_not_src_fallback() {
    let root = tempfile::tempdir().expect("temp home");
    write_file(
        &root.path().join("triga/faber.toml"),
        "[package]\nname = \"triga\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"triga\"\n\n[paths]\nsource = \".\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    );
    write_file(&root.path().join("triga/math.fab"), LIB_FAB);

    let checkout =
        resolve_dev_library_from("triga", configured_home(root.path())).expect("resolve triga");
    assert_eq!(checkout.root_rule, LibraryRootRule::FaberToml);
    assert_eq!(checkout.source_root, root.path().join("triga"));
    assert_eq!(
        specifier_identity(&checkout.name),
        SpecifierIdentity::Package
    );
    assert_eq!(kv(&render_checkout(&checkout), "identity"), "package");

    let diagnostics = check_dev_library(&checkout);
    assert!(
        !diagnostics
            .iter()
            .any(radix::module::diagnostics::Diagnostic::is_error),
        "faber.toml library fixture must check clean: {diagnostics:?}"
    );
}

#[test]
fn check_library_malformed_faber_toml_does_not_fall_back_to_src() {
    let root = tempfile::tempdir().expect("temp home");
    write_file(
        &root.path().join("triga/faber.toml"),
        "this is not toml {{{",
    );
    write_file(&root.path().join("triga/src/math.fab"), LIB_FAB);

    let err = resolve_dev_library_from("triga", configured_home(root.path()))
        .expect_err("malformed faber.toml must not src-fallback");
    assert!(matches!(err, CheckLibraryError::Diagnostic(_)));
}

#[test]
fn check_library_refuses_bin_package() {
    let root = tempfile::tempdir().expect("temp home");
    write_file(
        &root.path().join("app/faber.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n",
    );
    write_file(&root.path().join("app/src/main.fab"), "main {}\n");

    let err =
        resolve_dev_library_from("app", configured_home(root.path())).expect_err("bin refused");
    assert!(matches!(err, CheckLibraryError::NotALibrary { .. }));
}

#[test]
fn check_library_missing_provider_is_unknown() {
    let root = tempfile::tempdir().expect("temp home");
    let err = resolve_dev_library_from("nope", configured_home(root.path())).expect_err("missing");
    assert!(matches!(err, CheckLibraryError::UnknownProvider { .. }));
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_library_cli_reports_selected_root() {
    let root = tempfile::tempdir().expect("temp home");
    write_file(&root.path().join("norma/cista.toml"), "not-toml");
    write_file(&root.path().join("norma/src/solum.fab"), LIB_FAB);

    let binary = faber_binary();
    let output = Command::new(&binary)
        .args(["library", "check", "norma", "--library-home"])
        .arg(root.path())
        .output()
        .expect("run library check");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        output.status.success(),
        "check-library norma fixture must succeed:\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert_eq!(kv(&stdout, "name"), "norma");
    assert_eq!(kv(&stdout, "identity"), "builtin");
    assert_eq!(kv(&stdout, "root_rule"), "src-fallback");
    assert_eq!(
        kv(&stdout, "root"),
        root.path().join("norma/src").display().to_string()
    );
    assert!(
        stderr.contains("ok: norma"),
        "successful check-library must report ok:\n{stderr}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn check_library_cli_unknown_name_exits_nonzero() {
    let root = tempfile::tempdir().expect("temp home");
    let binary = faber_binary();
    let output = Command::new(&binary)
        .args(["library", "check", "nope", "--library-home"])
        .arg(root.path())
        .output()
        .expect("run library check");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "missing library must fail:\n{stderr}"
    );
    assert!(
        stderr.contains("nope"),
        "missing library must name the provider:\n{stderr}"
    );
}

#[test]
fn norma_module_invalid_provider_suggests_doc() {
    let error = resolve_dev_library_from("norma:fs", configured_home(Path::new("/missing")))
        .expect_err("module is not a provider");
    let message = error.into_message();
    assert!(message.contains("faber doc norma:fs"), "{message}");
}

#[test]
fn check_library_defaults_to_clif_and_honors_manifest_target() {
    use radix::module::codegen::Target;
    use radix::module::diagnostics::DiagnosticId;

    let root = tempfile::tempdir().expect("temp home");
    let air_lib = "+++\nlocale = \"en\"\n+++\n@ public\n@ faber { lane = \"air\" }\nfn sum2(tf32[2] x) → f32 {\n    return x.sum()\n}\n";

    // Src-fallback library (no faber.toml) defaults to MirClif and accepts AIR.
    write_file(&root.path().join("airlib/src/ops.fab"), air_lib);
    let src_checkout =
        resolve_dev_library_from("airlib", configured_home(root.path())).expect("resolve airlib");
    assert_eq!(src_checkout.root_rule, LibraryRootRule::SrcFallback);
    assert_eq!(
        check_target(&src_checkout.provider_repo, src_checkout.root_rule).expect("target"),
        Target::MirClif
    );
    let src_diags = check_dev_library(&src_checkout);
    assert!(
        !src_diags
            .iter()
            .any(radix::module::diagnostics::Diagnostic::is_error),
        "src-fallback AIR library must check clean under default MirClif: {src_diags:?}"
    );

    // Manifest with explicit `[build] target = "python"` takes precedence over MirClif default.
    write_file(
        &root.path().join("pylib/faber.toml"),
        "[package]\nname = \"pylib\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"pylib\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntarget = \"python\"\ntargets = [\"python\"]\n",
    );
    write_file(&root.path().join("pylib/src/ops.fab"), air_lib);
    let py_checkout =
        resolve_dev_library_from("pylib", configured_home(root.path())).expect("resolve pylib");
    assert_eq!(py_checkout.root_rule, LibraryRootRule::FaberToml);
    assert_eq!(
        check_target(&py_checkout.provider_repo, py_checkout.root_rule).expect("target"),
        Target::HirPython
    );
    let py_diags = check_dev_library(&py_checkout);
    assert!(
        py_diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::LaneRequiresMirBackedTarget)),
        "manifest target = python must take precedence over MirClif default and emit E1667: {py_diags:?}"
    );
}

#[test]
fn check_library_surfaces_base64_section_warnings_and_respects_deny_warnings() {
    use radix::module::diagnostics::DiagnosticId;

    let home = tempfile::tempdir().expect("library home");
    write_file(
        &home.path().join("b64lib/faber.toml"),
        "[package]\nname = \"b64lib\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"b64lib\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n",
    );

    let long_bytes = vec![b'x'; 60];
    let long_b64 = handroll::base64::encode_wrapped(&long_bytes).replace('\n', "");
    write_file(
        &home.path().join("b64lib/src/line_warn.fab"),
        &format!(
            "@ public\nfn one() → signed {{ return 1 }}\n\n+++ base64 stdout sha256:{}\n{long_b64}\n",
            handroll::sha256_hex(&long_bytes),
        ),
    );

    let big_bytes = vec![0u8; radix::module::driver::BASE64_SECTION_CAP + 1];
    write_file(
        &home.path().join("b64lib/src/cap_warn.fab"),
        &format!(
            "@ public\nfn two() → signed {{ return 2 }}\n\n+++ base64 stdout sha256:{}\n{}\n",
            handroll::sha256_hex(&big_bytes),
            handroll::base64::encode_wrapped(&big_bytes),
        ),
    );

    let checkout =
        resolve_dev_library_from("b64lib", configured_home(home.path())).expect("resolve b64lib");

    let (default_diags, _) = check_dev_library_with_policy(
        &checkout,
        None,
        radix::module::driver::DiagnosticPolicy::default(),
    );
    let default_w0005: Vec<_> = default_diags
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::Base64LineTooLong))
        .collect();
    let default_w0006: Vec<_> = default_diags
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::Base64SectionOverCap))
        .collect();
    assert_eq!(default_w0005.len(), 1, "{default_diags:?}");
    assert!(!default_w0005[0].is_error());
    assert_eq!(default_w0006.len(), 1, "{default_diags:?}");
    assert!(!default_w0006[0].is_error());

    let (denied_diags, _) = check_dev_library_with_policy(
        &checkout,
        None,
        radix::module::driver::DiagnosticPolicy::deny_warnings(),
    );
    let denied_w0005: Vec<_> = denied_diags
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::Base64LineTooLong))
        .collect();
    let denied_w0006: Vec<_> = denied_diags
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::Base64SectionOverCap))
        .collect();
    assert_eq!(denied_w0005.len(), 1, "{denied_diags:?}");
    assert!(denied_w0005[0].is_error());
    assert_eq!(denied_w0006.len(), 1, "{denied_diags:?}");
    assert!(denied_w0006[0].is_error());
}
