//! A package-local module whose file stem matches a transitive library
//! closure binding must not collide with that library module's interface.
//!
//! prior work: `src/client.fab` imports `norma:http`; every module importing
//! `./client` emitted eight spurious `W0027` skips at `span 0..0` for
//! `norma:http` exports referencing `norma:http/client` nominals (`Client`,
//! `Url`, …). The transitive library closure installed `norma:http/client`
//! under its producer-side binding `client`, which the importer's direct
//! local binding had already taken, so the interface that declares those
//! nominals was dropped from the consumer's install. A renamed local module
//! (`api.fab`) leaves the closure binding free and stays clean, which pins
//! the collision to the binding spelling.

use super::*;
use crate::test_support::test_analysis_seams;
use radix_module::diagnostics::DiagnosticId;
use std::fs;
use std::path::Path;

const MANIFEST: &str = r#"
[package]
name = "repro"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[locale]
locale = "en"
"#;

/// The issue's layout: `client.fab` imports `norma:http`, `commands.fab`
/// imports `./client`, `main.fab` imports `./commands`.
const COMMANDS_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
import from "./client"

@ public
fn ready() → bool {
    return true
}
"#;

const MAIN_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
import from "./commands"

main {
}
"#;

/// Write the issue's package under `dir` with the local provider module named
/// `module_stem`; return the package directory.
fn write_package(dir: &Path, module_stem: &str) -> std::path::PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(dir.join("faber.toml"), MANIFEST).expect("write manifest");
    let provider = format!(
        r#"+++ toml
locale = "en"

+++ faber
import from "norma:http"

import from "norma:http/response"

import from "norma:fault"

@ public
fn fetch_status(string method, string url) async → response.Response ⇥ fault.IoFault {{
    let map<string, string> headers ← empty
    return await http.send_request(method, url, headers, "")
}}
"#
    );
    fs::write(src.join(format!("{module_stem}.fab")), provider).expect("write provider module");
    let commands = COMMANDS_SOURCE.replace("./client", &format!("./{module_stem}"));
    fs::write(src.join("commands.fab"), commands).expect("write commands.fab");
    fs::write(src.join("main.fab"), MAIN_SOURCE).expect("write main.fab");
    dir.to_path_buf()
}

fn skip_diagnostics(diagnostics: &[Diagnostic]) -> Vec<&Diagnostic> {
    diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::FileInterfaceExportSkipped))
        .collect()
}

fn analyze_package_diagnostics(dir: &Path) -> Vec<Diagnostic> {
    let library_home = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native");
    let config = Config::default().with_library_home(library_home);
    match analyze_package(&config, dir, &test_analysis_seams()) {
        Ok(program) => program.diagnostics,
        Err(diagnostics) => diagnostics,
    }
}

#[test]
fn local_module_stem_matching_library_leaf_installs_without_skips() {
    let dir = crate::test_support::test_temp_dir("issue-13107-client");
    let package = write_package(dir.path(), "client");
    let diagnostics = analyze_package_diagnostics(&package);
    assert!(
        !diagnostics.iter().any(Diagnostic::is_error),
        "the issue's package checks clean apart from skips: {diagnostics:?}"
    );
    assert!(
        skip_diagnostics(&diagnostics).is_empty(),
        "a local module named `client.fab` must not skip `norma:http` exports: {:?}",
        skip_diagnostics(&diagnostics)
    );
}

#[test]
fn renamed_local_module_importing_same_library_stays_clean() {
    let dir = crate::test_support::test_temp_dir("issue-13107-api");
    let package = write_package(dir.path(), "api");
    let diagnostics = analyze_package_diagnostics(&package);
    assert!(
        !diagnostics.iter().any(Diagnostic::is_error),
        "{diagnostics:?}"
    );
    assert!(
        skip_diagnostics(&diagnostics).is_empty(),
        "the renamed control must stay clean: {:?}",
        skip_diagnostics(&diagnostics)
    );
}

/// The consumer itself imports `norma:http` beside `./client`. Its expanded
/// closure carries `norma:http/client` under the producer binding `client`;
/// installing it over the local module's interface made every local member
/// uncallable (`imported file exports no member`). The local binding wins and
/// the closure entry migrates to its inert path key.
#[test]
fn consumer_direct_library_import_keeps_local_module_binding() {
    let dir = crate::test_support::test_temp_dir("issue-13107-both");
    let package = write_package(dir.path(), "client");
    let src = package.join("src");
    fs::write(
        src.join("client.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "norma:http"

import from "norma:http/response"

import from "norma:fault"

@ public
fn fetch_status(string method, string url) async → response.Response ⇥ fault.IoFault {
    let map<string, string> headers ← empty
    return await http.send_request(method, url, headers, "")
}

@ public
fn ready() → bool {
    return true
}
"#,
    )
    .expect("write client.fab");
    fs::write(
        src.join("commands.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "norma:http"
import from "./client"

@ public
fn probe() → bool {
    return client.ready()
}
"#,
    )
    .expect("write commands.fab");

    let diagnostics = analyze_package_diagnostics(&package);
    assert!(
        !diagnostics.iter().any(Diagnostic::is_error),
        "local member access beside a direct library import must resolve: {diagnostics:?}"
    );
    assert!(
        skip_diagnostics(&diagnostics).is_empty(),
        "no export may skip in the both-imports layout: {:?}",
        skip_diagnostics(&diagnostics)
    );
}

/// Import order must not matter: when a sibling local module analyzed earlier
/// has already parked `norma:http/client` under the free `client` binding, the
/// later direct `./client` import takes the binding and the library leaf keeps
/// its canonical registrations under its inert path key.
#[test]
fn local_import_after_library_closure_reaches_keeps_leaf_interface() {
    let dir = crate::test_support::test_temp_dir("issue-13107-order");
    let package = write_package(dir.path(), "client");
    let src = package.join("src");
    fs::write(
        src.join("api.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "norma:http"

import from "norma:http/response"

import from "norma:fault"

@ public
fn fetch_status(string method, string url) async → response.Response ⇥ fault.IoFault {
    let map<string, string> headers ← empty
    return await http.send_request(method, url, headers, "")
}
"#,
    )
    .expect("write api.fab");
    fs::write(
        src.join("commands.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "./api"
import from "./client"

@ public
fn probe() → bool {
    return client.ready()
}
"#,
    )
    .expect("write commands.fab");
    let client = r#"+++ toml
locale = "en"

+++ faber
import from "norma:http"

@ public
fn ready() → bool {
    return true
}
"#;
    fs::write(src.join("client.fab"), client).expect("rewrite client.fab");

    let diagnostics = analyze_package_diagnostics(&package);
    assert!(
        !diagnostics.iter().any(Diagnostic::is_error),
        "local member access must resolve regardless of import order: {diagnostics:?}"
    );
    assert!(
        skip_diagnostics(&diagnostics).is_empty(),
        "the leaf interface must survive the later local import: {:?}",
        skip_diagnostics(&diagnostics)
    );
}

/// Same contention reached transitively: the consumer imports only
/// `./commands`, whose imports are `./api` (library closure first) then
/// `./client`. The walk must not drop the local interface behind the library
/// row, and the main unit's contract must keep both resolvable.
#[test]
fn transitive_local_binding_displaces_library_row_kept_for_nominals() {
    let dir = crate::test_support::test_temp_dir("issue-13107-transitive");
    let package = write_package(dir.path(), "client");
    let src = package.join("src");
    fs::write(
        src.join("api.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "norma:http"

import from "norma:http/response"

import from "norma:fault"

@ public
fn fetch_status(string method, string url) async → response.Response ⇥ fault.IoFault {
    let map<string, string> headers ← empty
    return await http.send_request(method, url, headers, "")
}
"#,
    )
    .expect("write api.fab");
    fs::write(
        src.join("commands.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "./api"
import from "./client"

@ public
fn probe() → bool {
    return client.ready()
}
"#,
    )
    .expect("write commands.fab");
    fs::write(
        src.join("client.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "norma:http"

@ public
fn ready() → bool {
    return true
}
"#,
    )
    .expect("write client.fab");
    fs::write(
        src.join("main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
import from "./commands"
import from "./client"

main {
    let bool ? ← client.ready()
}
"#,
    )
    .expect("write main.fab");

    let diagnostics = analyze_package_diagnostics(&package);
    assert!(
        !diagnostics.iter().any(Diagnostic::is_error),
        "transitive local access must resolve: {diagnostics:?}"
    );
    assert!(
        skip_diagnostics(&diagnostics).is_empty(),
        "no export may skip when the walk displaces the library row: {:?}",
        skip_diagnostics(&diagnostics)
    );
}

const LOCAL_CLIENT: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
class Seal {
    let signed n
}

@ public
fn mint() → Seal {
    return Seal { n ← 1 }
}
"#;

const COMMANDS_WITH_LOCAL_NOMINAL: &str = r#"+++ toml
locale = "en"

+++ faber
import from "./client"

@ public
fn issue() → client.Seal {
    return client.mint()
}
"#;

/// Direct `norma:http/client` must keep the `client` namespace when `./commands`
/// also imports a local `./client` with a different export. Both statement
/// orders: the library-only member resolves, `commands.issue` still names the
/// local nominal, and the installed `Url` identity stays the library leaf.
#[test]
fn direct_library_survives_transitive_local() {
    let orders = [
        (
            "library-first",
            "import from \"norma:http/client\"\nimport from \"./commands\"\n",
        ),
        (
            "commands-first",
            "import from \"./commands\"\nimport from \"norma:http/client\"\n",
        ),
    ];
    for (label, imports) in orders {
        let dir = crate::test_support::test_temp_dir(&format!("issue-13794-{label}"));
        let package = dir.path();
        let src = package.join("src");
        fs::create_dir_all(&src).expect("create src");
        fs::write(package.join("faber.toml"), MANIFEST).expect("write manifest");
        fs::write(src.join("client.fab"), LOCAL_CLIENT).expect("write client.fab");
        fs::write(src.join("commands.fab"), COMMANDS_WITH_LOCAL_NOMINAL)
            .expect("write commands.fab");
        let main = format!(
            r#"+++ toml
locale = "en"

+++ faber
{imports}
main {{
    let client.Url ? ← client.split("https://example")
    let signed ? ← commands.issue().n
}}
"#
        );
        fs::write(src.join("main.fab"), main).expect("write main.fab");

        let library_home = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native");
        let config = Config::default().with_library_home(library_home);
        let program = analyze_package(&config, package, &test_analysis_seams())
            .unwrap_or_else(|diagnostics| panic!("{label}: {diagnostics:?}"));
        assert!(
            !program.diagnostics.iter().any(Diagnostic::is_error),
            "{label}: {diagnostics:?}",
            diagnostics = program.diagnostics
        );
        assert!(
            skip_diagnostics(&program.diagnostics).is_empty(),
            "{label}: {:?}",
            skip_diagnostics(&program.diagnostics)
        );
        let node = program.node_by_path(&program.spec.entry).expect("entry").1;
        let client = node
            .namespace_exports
            .get("client")
            .unwrap_or_else(|| panic!("{label}: client namespace missing"));
        assert!(client.contains_key("Url"), "{label}: {client:?}");
        assert!(client.contains_key("split"), "{label}: {client:?}");
        assert!(!client.contains_key("mint"), "{label}: {client:?}");
        assert!(!client.contains_key("Seal"), "{label}: {client:?}");
        let url = node
            .analysis
            .interner
            .lookup("Url")
            .unwrap_or_else(|| panic!("{label}: Url was not interned"));
        let identity = node
            .analysis
            .resolver
            .imported_nominal_identities()
            .find_map(|(_, _, identity, name)| (name == url).then(|| identity.clone()))
            .unwrap_or_else(|| panic!("{label}: Url has no library identity"));
        assert_eq!(identity.provider, "package", "{label}");
        assert_eq!(identity.package.as_deref(), Some("norma"), "{label}");
        assert_eq!(
            identity.module_path,
            ["http".to_owned(), "client".to_owned()],
            "{label}"
        );
    }
}

/// A genuine interface-install skip must survive: a public export whose
/// signature names a nominal the provider does not export still warns with
/// its named arguments, and now points at the consumer's import statement.
#[test]
fn private_nominal_export_still_skips_with_named_args_at_import_span() {
    let dir = crate::test_support::test_temp_dir("issue-13107-genuine");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(dir.path().join("faber.toml"), MANIFEST).expect("write manifest");
    fs::write(
        src.join("priv.fab"),
        r#"+++ toml
locale = "en"

+++ faber
class Hidden {
    let signed v
}

@ public
fn make(signed n) → Hidden {
    return Hidden { v ← n }
}
"#,
    )
    .expect("write priv.fab");
    let main_source = r#"+++ toml
locale = "en"

+++ faber
import from "./priv"

main {
}
"#;
    fs::write(src.join("main.fab"), main_source).expect("write main.fab");

    let diagnostics = analyze_package_diagnostics(dir.path());
    let skips = skip_diagnostics(&diagnostics);
    assert_eq!(
        skips.len(),
        1,
        "one genuine skip must remain: {diagnostics:?}"
    );
    let skip = skips[0];
    let arg = |name: &str| {
        skip.args
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| arg.value.clone())
    };
    assert_eq!(arg("namespace").as_deref(), Some("priv"), "{skip:?}");
    assert_eq!(arg("export").as_deref(), Some("make"), "{skip:?}");

    // The skip must point at the consumer's `import from "./priv"` statement
    // instead of a synthesized `0..0` span. Spans are relative to the peeled
    // body, where the import is the first statement.
    let import = "import from \"./priv\"";
    let span = skip.span.expect("skip carries a span");
    assert_eq!(
        span.start, 0,
        "skip span must start at the import statement: {span:?}"
    );
    assert_eq!(
        u32::try_from(import.len()).expect("fixture import length"),
        span.end,
        "skip span must cover the import statement: {span:?}"
    );
}
