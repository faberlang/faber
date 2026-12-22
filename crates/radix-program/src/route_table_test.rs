//! A3/U4: the program-wide `@ ad` route table across modules and packages.

use std::fs;
use std::path::Path;

use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::Config;

use crate::analyze::{AnalyzedProgram, analyze_package};
use crate::test_support::{test_analysis_seams, test_temp_dir};

const SERVE_ORDERS: &str = "+++\nlocale = \"en\"\n[routes]\norders = \"@demo/orders\"\n+++\n\n@ answer 'orders:list'\nfn list_orders(signed limit) → signed {\n    return limit\n}\n\n@ public\nfn marker() → signed {\n    return 1\n}\n";

/// Library package `shop` (provider `shop`) with `modules`, and consumer
/// package `app` whose `main.fab` is `main_source`, lock-pinned to `shop`.
fn write_two_packages(dir: &Path, modules: &[(&str, &str)], main_source: &str) {
    let library = dir.join("libhome").join("shop");
    fs::create_dir_all(library.join("src")).expect("create library src");
    fs::write(
        library.join("faber.toml"),
        "[package]\nname = \"shop\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"shop\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write library manifest");
    for (name, body) in modules {
        fs::write(library.join("src").join(format!("{name}.fab")), body)
            .expect("write library module");
    }
    let package = dir.join("app");
    fs::create_dir_all(package.join("src")).expect("create package src");
    fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"app\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[dependencies]\nshop = \"1.0.0\"\n\n[routes]\norders = \"@demo/orders\"\nclock = \"@demo/clock\"\nx = \"@demo/x\"\nmissing = \"@demo/missing\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write package manifest");
    let lib = library.display();
    fs::write(
        package.join("faber.lock"),
        format!(
            "[[package]]\nname = \"shop\"\nversion = \"1.0.0\"\nsource = \"path:{lib}\"\npackage_root = \"{lib}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{lib}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"
        ),
    )
    .expect("write lock");
    fs::write(package.join("src").join("main.fab"), main_source).expect("write main");
}

fn analyze(dir: &Path) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    let config = Config::default().with_library_home(dir.join("libhome"));
    analyze_package(&config, &dir.join("app"), &test_analysis_seams())
}

fn duplicate(diagnostics: &[Diagnostic]) -> &Diagnostic {
    diagnostics
        .iter()
        .find(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::AdRouteDuplicate))
        .unwrap_or_else(|| panic!("expected AdRouteDuplicate, got {diagnostics:?}"))
}

fn arg<'a>(diagnostic: &'a Diagnostic, name: &str) -> &'a str {
    diagnostic
        .args
        .iter()
        .find(|arg| arg.name == name)
        .map_or_else(
            || panic!("missing arg {name}: {:?}", diagnostic.args),
            |arg| arg.value.as_str(),
        )
}

const CALLER: &str = "+++\nlocale = \"en\"\n+++\n\nimport from \"shop:serve\" serve\n\nmain {\n    print serve.marker()\n    let signed n ← call 'orders:list' (3) ↦ signed\n    print n\n}\n";

#[test]
fn library_handler_joins_the_program_table() {
    let dir = test_temp_dir("route-table-library");
    write_two_packages(&dir, &[("serve", SERVE_ORDERS)], CALLER);
    let program = analyze(&dir).unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
    let entry = program
        .routes
        .get("@demo/orders:list")
        .expect("library route served");
    assert_eq!(entry.export.handler, "list_orders");
    assert_eq!(entry.origin.package.as_deref(), Some("shop"));
    assert!(entry.origin.path.ends_with("serve.fab"));
    assert_eq!(program.routes.len(), 1);
}

#[test]
fn local_handler_is_in_file_interface_and_table() {
    let dir = test_temp_dir("route-table-local");
    write_two_packages(
        &dir,
        &[],
        "+++\nlocale = \"en\"\n+++\n\n@ answer 'clock:now'\nfn now() → signed {\n    return 1\n}\n\nmain {\n    let signed n ← call 'clock:now' ↦ signed\n    print n\n}\n",
    );
    let program = analyze(&dir).unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
    let entry = program.entry_node().expect("entry node");
    assert_eq!(
        entry.file_interface.routes.keys().collect::<Vec<_>>(),
        ["@demo/clock:now"]
    );
    let served = program
        .routes
        .get("@demo/clock:now")
        .expect("local route served");
    assert_eq!(served.origin.package.as_deref(), Some("app"));
}

#[test]
fn duplicate_route_across_packages_names_both_definitions() {
    let dir = test_temp_dir("route-table-duplicate-packages");
    let main = format!(
        "{CALLER}\n@ answer 'orders:list'\nfn mine(signed limit) → signed {{\n    return limit\n}}\n",
    );
    write_two_packages(&dir, &[("serve", SERVE_ORDERS)], &main);
    let Err(diagnostics) = analyze(&dir) else {
        panic!("duplicate route across packages must fail");
    };
    let diagnostic = duplicate(&diagnostics);
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::AdRouteDuplicate)
    );
    assert_eq!(arg(diagnostic, "route"), "@demo/orders:list");
    let both = format!("{} {}", arg(diagnostic, "first"), arg(diagnostic, "second"));
    assert!(
        both.contains("`app`") && both.contains("main.fab"),
        "{both}"
    );
    assert!(
        both.contains("`shop`") && both.contains("serve.fab"),
        "{both}"
    );
}

#[test]
fn duplicate_route_across_local_modules_is_rejected() {
    let dir = test_temp_dir("route-table-duplicate-modules");
    write_two_packages(
        &dir,
        &[],
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./other\" other\n\n@ answer 'x:y'\nfn first() {\n}\n\nmain {\n    print other.marker()\n}\n",
    );
    fs::write(
        dir.join("app").join("src").join("other.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ answer 'x:y'\nfn second() {\n}\n\n@ public\nfn marker() → signed {\n    return 1\n}\n",
    )
    .expect("write sibling");
    let Err(diagnostics) = analyze(&dir) else {
        panic!("duplicate route across modules must fail");
    };
    assert_eq!(arg(duplicate(&diagnostics), "route"), "@demo/x:y");
}

#[test]
fn checked_source_offsets_do_not_wrap() {
    assert_eq!(super::source_byte_offset(12, 7), Some(19));
    assert_eq!(super::source_byte_offset(u32::MAX, 1), None);
}

// ---- A5/U10: imported handlers type the caller's conversation (design note) ----

fn id_present(diagnostics: &[Diagnostic], id: DiagnosticId) -> bool {
    diagnostics
        .iter()
        .any(|diagnostic| diagnostic.diagnostic_id == Some(id))
}

fn caller_body(body: &str) -> String {
    format!(
        "+++\nlocale = \"en\"\n+++\n\nimport from \"shop:serve\" serve\n\nmain {{\n    print serve.marker()\n{body}\n}}\n"
    )
}

#[test]
fn imported_handler_types_the_opener() {
    let dir = test_temp_dir("route-typing-imported-opener");
    write_two_packages(
        &dir,
        &[("serve", SERVE_ORDERS)],
        &caller_body("    let signed n ← call 'orders:list' (\"three\") ↦ signed\n    print n"),
    );
    let Err(diagnostics) = analyze(&dir) else {
        panic!("opener mismatch must fail");
    };
    assert!(
        id_present(&diagnostics, DiagnosticId::AdRouteOpenerTypeMismatch),
        "{diagnostics:?}"
    );
}

#[test]
fn imported_handler_types_the_reply() {
    let dir = test_temp_dir("route-typing-imported-reply");
    write_two_packages(
        &dir,
        &[("serve", SERVE_ORDERS)],
        &caller_body("    let string n ← call 'orders:list' (3) ↦ string\n    print n"),
    );
    let Err(diagnostics) = analyze(&dir) else {
        panic!("reply mismatch must fail");
    };
    assert!(
        id_present(&diagnostics, DiagnosticId::StreamReplyTypeMismatch),
        "{diagnostics:?}"
    );
}

#[test]
fn unknown_calls_are_rejected_after_package_route_collection() {
    let dir = test_temp_dir("route-table-unknown-call");
    let source = "+++\nlocale = \"en\"\n+++\n\nimport from \"shop:serve\" serve\n\nmain {\n    let signed n ← call 'orders:list' (3) ↦ signed\n    let _ ? ← call 'runtime:echo' (1)\n    let _ ? ← call 'tempus:activum'\n    let _ ? ← call 'orders:lsit' (1)\n    let _ ? ← call 'missing:op' (1)\n}\n";
    write_two_packages(&dir, &[("serve", SERVE_ORDERS)], source);
    let Err(diagnostics) = analyze(&dir) else {
        panic!("unknown calls must fail");
    };
    let unknown: Vec<_> = diagnostics
        .iter()
        .filter(|d| d.diagnostic_id == Some(DiagnosticId::UnknownCallRoute))
        .collect();
    assert_eq!(unknown.len(), 2, "{diagnostics:?}");
    assert_eq!(arg(unknown[0], "route"), "@demo/orders:lsit");
    assert_eq!(arg(unknown[1], "route"), "@demo/missing:op");
}

#[test]
fn imported_library_calls_are_checked_against_package_routes() {
    let dir = test_temp_dir("route-table-library-unknown-call");
    let library = "+++\nlocale = \"en\"\n[routes]\nmissing = \"@demo/missing\"\n+++\n\n@ public\nfn marker() → signed {\n    let _ ? ← call 'missing:library' (1)\n    return 1\n}\n";
    let main = "+++\nlocale = \"en\"\n+++\n\nimport from \"shop:serve\" serve\nmain { print serve.marker() }\n";
    write_two_packages(&dir, &[("serve", library)], main);
    let Err(diagnostics) = analyze(&dir) else {
        panic!("unknown imported call must fail")
    };
    let diagnostic = diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(DiagnosticId::UnknownCallRoute))
        .expect("unknown route diagnostic");
    assert_eq!(arg(diagnostic, "route"), "@demo/missing:library");
    assert!(diagnostic.file.ends_with("serve.fab"));
}

#[test]
fn manifest_routes_table_rejects_reserved_keys_and_malformed_targets() {
    use std::collections::BTreeMap;
    let path = Path::new("faber.toml");
    assert!(
        crate::manifest::validate_routes_table(
            &BTreeMap::from([("ui".to_owned(), "@org/app/ui".to_owned())]),
            path,
        )
        .is_ok()
    );
    for reserved in ["faber", "runtime", "norma"] {
        assert!(
            crate::manifest::validate_routes_table(
                &BTreeMap::from([(reserved.to_owned(), "@org/app".to_owned())]),
                path,
            )
            .is_err(),
            "{reserved} must be rejected"
        );
    }
    assert!(
        crate::manifest::validate_routes_table(
            &BTreeMap::from([("ui".to_owned(), "org/app".to_owned())]),
            path,
        )
        .is_err()
    );
}

#[test]
fn manifest_route_aliases_inherit_scoped_dependencies_and_let_routes_override() {
    let manifest: crate::manifest::FaberManifest = toml::from_str(
        "[package]\nname = \"app\"\n\n[dependencies]\napple = \"@aidenzepp/apple\"\nui = \"@org/dep-ui\"\nshop = \"1.0.0\"\n\n[routes]\nui = \"@org/app/ui\"\n",
    )
    .expect("manifest parses");
    let aliases = crate::manifest::manifest_route_aliases(&manifest);
    assert_eq!(
        aliases.get("apple").map(String::as_str),
        Some("@aidenzepp/apple")
    );
    assert_eq!(aliases.get("ui").map(String::as_str), Some("@org/app/ui"));
    assert!(!aliases.contains_key("shop"));
}

const EXTERNAL_ORDERS: &str = "+++\nlocale = \"en\"\n[routes]\norders = \"@demo/orders\"\n+++\n\nanswer 'orders:fetch' (signed id) external → string\n\n@ public\nfn marker() → signed {\n    return 1\n}\n";

#[test]
fn bodied_answer_overrides_imported_external_route_across_packages() {
    let dir = test_temp_dir("route-table-external-override");
    write_two_packages(
        &dir,
        &[("serve", EXTERNAL_ORDERS)],
        "+++\nlocale = \"en\"\n+++\n\nimport from \"shop:serve\" serve\n\nanswer 'orders:fetch' (signed id) → string {\n    return \"mock\"\n}\n\nmain {\n    print serve.marker()\n    let string s ← call 'orders:fetch' (7) ↦ string\n    print s\n}\n",
    );
    let program = analyze(&dir).unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
    let entry = program
        .routes
        .get("@demo/orders:fetch")
        .expect("overridden route served");
    assert!(!entry.export.external);
    assert_eq!(entry.origin.package.as_deref(), Some("app"));
}

#[test]
fn mismatched_override_of_imported_external_route_is_rejected() {
    let dir = test_temp_dir("route-table-external-mismatch");
    write_two_packages(
        &dir,
        &[("serve", EXTERNAL_ORDERS)],
        "+++\nlocale = \"en\"\n+++\n\nimport from \"shop:serve\" serve\n\nanswer 'orders:fetch' (string id) → string {\n    return id\n}\n\nmain {\n    print serve.marker()\n}\n",
    );
    let Err(diagnostics) = analyze(&dir) else {
        panic!("mismatched override signature must fail");
    };
    assert!(
        id_present(&diagnostics, DiagnosticId::AnswerOverrideSignatureMismatch),
        "{diagnostics:?}"
    );
}

#[test]
fn imported_external_override_error_types_must_match() {
    let external = EXTERNAL_ORDERS.replace("external → string", "external → string ⇥ string");
    for (i, error) in [" ⇥ value", "", " ⇥ string"].into_iter().enumerate() {
        let dir = test_temp_dir(&format!("route-table-error-override-{i}"));
        let handler = format!(
            "+++\nlocale = \"en\"\n[routes]\norders = \"@demo/orders\"\n+++\n\nanswer 'orders:fetch' (signed id) → string{error} {{\n    return \"mock\"\n}}\n\n@ public\nfn marker() → signed {{ return 1 }}\n"
        );
        let main = "+++\nlocale = \"en\"\n+++\n\nimport from \"shop:serve\" serve\nimport from \"shop:handler\" handler\n\nmain {\n    print serve.marker()\n    print handler.marker()\n}\n";
        write_two_packages(&dir, &[("serve", &external), ("handler", &handler)], main);
        let result = analyze(&dir);
        if i == 2 {
            result.unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
        } else {
            let Err(diagnostics) = result else {
                panic!("mismatched error must fail")
            };
            assert!(
                id_present(&diagnostics, DiagnosticId::AnswerOverrideSignatureMismatch),
                "{diagnostics:?}"
            );
        }
    }
}

#[test]
fn external_route_from_library_satisfies_call_and_enforces_implicit_error_channel() {
    let dir = test_temp_dir("route-table-external-implicit-error");
    write_two_packages(
        &dir,
        &[("serve", EXTERNAL_ORDERS)],
        "+++\nlocale = \"en\"\n+++\n\nimport from \"shop:serve\" serve\n\nfn helper() → string {\n    return call 'orders:fetch' (7) ↦ string ⊥ \"fallback\"\n}\n\nmain {\n    print serve.marker()\n    print helper()\n}\n",
    );
    let program = analyze(&dir).unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
    let entry = program
        .routes
        .get("@demo/orders:fetch")
        .expect("external route in program table");
    assert!(entry.export.external);
    assert!(entry.export.failable);

    let dir_unhandled = test_temp_dir("route-table-external-unhandled");
    write_two_packages(
        &dir_unhandled,
        &[("serve", EXTERNAL_ORDERS)],
        "+++\nlocale = \"en\"\n+++\n\nimport from \"shop:serve\" serve\n\nfn helper() → string {\n    return call 'orders:fetch' (7) ↦ string\n}\n\nmain {\n    print serve.marker()\n    print helper()\n}\n",
    );
    let Err(diagnostics) = analyze(&dir_unhandled) else {
        panic!("unhandled external route call outside main must fail");
    };
    assert!(
        id_present(
            &diagnostics,
            DiagnosticId::FailableConversionRequiresHandler
        ),
        "{diagnostics:?}"
    );
}
