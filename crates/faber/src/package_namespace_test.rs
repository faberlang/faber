use super::*;

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_exports_imported_module_functions_to_entry() {
    let dir = test_temp_dir("package-import-function");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./auxilium" aux

main {
    print aux.saluta("Marcus")
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("auxilium.fab"),
        r#"
@ public
fn saluta(string nomen) → string {
    return "Salve, §!"(nomen)
}
"#,
    )
    .expect("write module");

    let result = compile_with_faber_seams(&Config::default(), &dir.join("main.fab"));
    assert!(
        result.success(),
        "expected package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(
        output
            .code
            .contains("crate::auxilium::saluta(\"Marcus\".to_string())")
    );
    assert!(!output.code.contains("use crate::auxilium::aux"));
    assert!(output.code.contains("pub(crate) fn saluta"));
    assert!(!output.code.contains("#![allow(non_snake_case)]"));
    let main_pos = output.code.find("fn main()").expect("entry main");
    let module_pos = output.code.find("pub mod auxilium").expect("module");
    // SCR-09 recorded-suppressions prelude: the emitted carrier always opens
    // with a crate-level `#![allow(...)]` inner attribute, so module blocks
    // precede the entry body (inner attributes must head the file).
    assert!(
        module_pos < main_pos,
        "package modules follow the inner-attribute prelude and precede the entry body. code:\n{}",
        output.code
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_calls_top_level_function_through_file_namespace_alias() {
    let dir = test_temp_dir("package-file-namespace-function");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./auxilium" Aux

main {
    print Aux.adde(2, 3)
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("auxilium.fab"),
        r"
@ public
fn adde(int left, int right) → int {
    return left + right
}
",
    )
    .expect("write module");

    let result = compile_with_faber_seams(&Config::default(), &dir.join("main.fab"));
    assert!(
        result.success(),
        "expected file namespace function package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("crate::auxilium::adde(2, 3)"));
    assert!(!output.code.contains("use crate::auxilium::Aux"));
    assert!(!output.code.contains("Aux.adde"));
}

#[test]
fn check_package_types_top_level_function_through_file_namespace_alias() {
    let dir = test_temp_dir("package-file-namespace-function-type");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./auxilium" Aux

main {
    let string label ← Aux.label("Marcus")
    print label
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("auxilium.fab"),
        r#"
@ public
fn label(string nomen) → string {
    return "Salve, §!"(nomen)
}
"#,
    )
    .expect("write module");

    let diagnostics = check_with_faber_seams(&Config::default(), &entry);
    assert!(
        !diagnostics.iter().any(radix::Diagnostic::is_error),
        "expected typed file namespace function call, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn check_package_selective_type_import_binds_the_type() {
    // D22.5: a selective import binds a type export; check must close the
    // emit def table over the imported nominal (no DEFID001).
    let dir = test_temp_dir("package-selective-type-import");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./auxilium" const Canis, Felis as Cattus

fn nomen(Canis c) → string {
    return c.nomen
}

fn felis(Cattus c) → string {
    return c.nomen
}

main {
    let Canis c ← Canis { nomen = "rex" }
    print nomen(c)
    print felis(Cattus { nomen = "tom" })
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("auxilium.fab"),
        r"
@ public
class Canis {
    mut string nomen
}

@ public
class Felis {
    mut string nomen
}
",
    )
    .expect("write module");

    let diagnostics = check_with_faber_seams(&Config::default(), &entry);
    assert!(
        !diagnostics.iter().any(radix::Diagnostic::is_error),
        "expected selective type import to check, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn check_package_admits_est_against_imported_types() {
    // D23.1/D23.5 (supersedes D18.1): `x is aux.Felis` / `x is Canis` on
    // imported types is a legal type test.
    let dir = test_temp_dir("package-est-imported-type");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./auxilium" aux
import from "./auxilium" const Canis

fn qualified(aux.Felis ∪ aux.Canis x) → bool {
    return x is aux.Felis
}

fn bare(aux.Felis ∪ Canis x) → bool {
    return x is Canis
}

main {
    print qualified(aux.Felis { nomen = "tom" })
    print bare(Canis { nomen = "rex" })
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("auxilium.fab"),
        r"
@ public
class Canis {
    mut string nomen
}

@ public
class Felis {
    mut string nomen
}
",
    )
    .expect("write module");

    let diagnostics = check_with_faber_seams(&Config::default(), &entry);
    assert!(
        !diagnostics.iter().any(radix::Diagnostic::is_error),
        "expected imported-type est targets to check, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn check_package_rejects_wrong_argument_type_for_file_namespace_alias() {
    let dir = test_temp_dir("package-file-namespace-function-arg-type");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./auxilium" Aux

main {
    print Aux.label(42)
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("auxilium.fab"),
        r"
@ public
fn label(string nomen) → string {
    return nomen
}
",
    )
    .expect("write module");

    let diagnostics = check_with_faber_seams(&Config::default(), &entry);
    assert!(
        diagnostics
            .iter()
            .any(|diag| diagnostic_has_id(diag, DiagnosticId::SemanticArgumentTypeMismatch)),
        "expected argument mismatch, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn check_package_types_norma_fs_path_namespace_call() {
    let dir = test_temp_dir("package-file-namespace-solum-path-type");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:fs/path" path

main {
    let string name ← path.file_name("/usr/bin/faber")
    print name
}
"#,
    )
    .expect("write entry");

    let diagnostics = check_with_faber_seams(&Config::default(), &entry);
    assert!(
        !diagnostics.iter().any(radix::Diagnostic::is_error),
        "expected typed fs/path namespace call, got {:?}",
        diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[test]
fn check_package_types_top_level_json_solve_namespace_call() {
    let library_home = test_temp_dir("top-level-json-solve-library_home");
    write_temp_library_fixture(
        library_home.path(),
        "json/solve",
        r#"+++
locale = "la"
+++
@ publica
functio solve(textus json) → valor {
    redde json ↦ valor
}
"#,
    );

    let dir = test_temp_dir("top-level-json-solve-entry");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:json/solve" solve

main {
    let value doc ← solve.solve("{}")
    print doc
}
"#,
    )
    .expect("write entry");

    let diagnostics =
        check_with_faber_seams(&config_with_library_home(library_home.path()), &entry);
    assert!(
        !diagnostics.iter().any(radix::Diagnostic::is_error),
        "expected typed top-level json/solve namespace call, got {:?}",
        diagnostics
            .iter()
            .map(|diag| (diag.diagnostic_id, diag.args.clone()))
            .collect::<Vec<_>>()
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn build_package_routes_duplicate_stem_file_namespace_imports_by_path() {
    let dir = test_temp_dir("package-file-namespace-duplicate-stems");
    fs::create_dir_all(dir.join("a")).expect("create a dir");
    fs::create_dir_all(dir.join("b")).expect("create b dir");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./a/util" A
import from "./b/util" B

main {
    print A.label()
    print B.label()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("a").join("util.fab"),
        r#"
@ public
fn label() → string {
    return "A"
}
"#,
    )
    .expect("write a util");
    fs::write(
        dir.join("b").join("util.fab"),
        r#"
@ public
fn label() → string {
    return "B"
}
"#,
    )
    .expect("write b util");

    let code = compile_package_rust_code(&entry);

    assert!(
        code.contains("crate::a::util::label()"),
        "expected A import routed through a/util namespace:\n{code}"
    );
    assert!(
        code.contains("crate::b::util::label()"),
        "expected B import routed through b/util namespace:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn build_package_supplies_namespace_metadata_to_non_entry_modules() {
    let dir = test_temp_dir("package-file-namespace-non-entry");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./service" Service

main {
    Service.run()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("service.fab"),
        r#"
import from "./util" U

@ public
fn run() → void {
    print U.adde(2, 3)
}
"#,
    )
    .expect("write service");
    fs::write(
        dir.join("util.fab"),
        r"
@ public
fn adde(int left, int right) → int {
    return left + right
}
",
    )
    .expect("write util");

    let code = compile_package_rust_code(&entry);

    assert!(
        code.contains("pub mod service"),
        "expected generated service module:\n{code}"
    );
    assert!(
        code.contains("crate::util::adde(2, 3)"),
        "expected non-entry module import to route through crate util namespace:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn build_package_keeps_duplicate_qualified_type_names_namespace_scoped() {
    let dir = test_temp_dir("package-file-namespace-duplicate-types");
    fs::create_dir_all(dir.join("a")).expect("create a dir");
    fs::create_dir_all(dir.join("b")).expect("create b dir");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./a/types" A
import from "./b/types" B

main {
    let A.Thing a ← A.Thing { label = "A" }
    let B.Thing b ← B.Thing { label = "B" }
    print a.label
    print b.label
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("a").join("types.fab"),
        r"
@ public
class Thing {
    mut string label
}
",
    )
    .expect("write a types");
    fs::write(
        dir.join("b").join("types.fab"),
        r"
@ public
class Thing {
    mut string label
}
",
    )
    .expect("write b types");

    let code = compile_package_rust_code(&entry);

    assert!(
        code.contains("crate::a::types::Thing"),
        "expected A.Thing to stay in a/types namespace:\n{code}"
    );
    assert!(
        code.contains("crate::b::types::Thing"),
        "expected B.Thing to stay in b/types namespace:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_calls_file_function_through_file_namespace_alias() {
    let dir = test_temp_dir("package-file-namespace-function");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./auxilium" Aux

main {
    print Aux.dupla(4)
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("auxilium.fab"),
        r"
@ public
fn dupla(int n) → int {
    return n * 2
}
",
    )
    .expect("write module");

    let result = compile_with_faber_seams(&Config::default(), &dir.join("main.fab"));
    assert!(
        result.success(),
        "expected file namespace function package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("crate::auxilium::dupla(4)"));
    assert!(!output.code.contains("use crate::auxilium::Aux"));
    assert!(!output.code.contains("Aux.dupla"));
}

#[test]
fn compile_package_rejects_private_function_through_file_namespace_alias() {
    let dir = test_temp_dir("package-private-file-namespace-function");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./auxilium" Aux

main {
    print Aux.secretum()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("auxilium.fab"),
        r#"
@ private
fn secretum() → string {
    return "hidden"
}

fn publicum() → string {
    return secretum()
}
"#,
    )
    .expect("write module");

    let result = compile_with_faber_seams(&Config::default(), &dir.join("main.fab"));
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::ImportModulePrivate)
            && diagnostic_has_arg(diag, "name", "secretum")
    }));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_exports_public_function_through_file_namespace_alias() {
    let dir = test_temp_dir("package-publica-file-namespace-function");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./auxilium" Aux

main {
    print Aux.publicum()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("auxilium.fab"),
        r#"
@ public
fn publicum() → string {
    return "visible"
}
"#,
    )
    .expect("write module");

    let result = compile_with_faber_seams(&Config::default(), &dir.join("main.fab"));
    assert!(
        result.success(),
        "expected explicit publica function export success, got {:?}",
        transitive_test_diagnostic_facts(&result)
    );
}

#[test]
fn compile_package_rejects_private_function_from_parser_file_namespace_alias() {
    let dir = test_temp_dir("package-private-parser-file-namespace");
    fs::write(
        dir.join("main.fab"),
        r#"
import from "./parser" P

main {
    print P.scan("{}")
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("parser.fab"),
        r"
@ private
fn scan(string input) → string {
    return input
}

fn solve(string input) → string {
    return input
}
",
    )
    .expect("write module");

    let result = compile_with_faber_seams(&Config::default(), &dir.join("main.fab"));
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::ImportModulePrivate)
            && diagnostic_has_arg(diag, "name", "scan")
    }));
}

#[test]
fn compile_package_rejects_private_library_type_through_file_namespace_alias() {
    let library_home = test_temp_dir("private-library-type-library_home");
    write_temp_library_fixture(
        library_home.path(),
        "types",
        r#"+++
locale = "la"
+++
@ privata
genus Secretum {
}

genus Publicum {
}
"#,
    );

    let dir = test_temp_dir("private-library-type-entry");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:types" types

main {
    let types.Secretum secretum ← types.Secretum {}
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&config_with_library_home(library_home.path()), &entry);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        matches!(
            diag.diagnostic_id,
            Some(
                DiagnosticId::SemanticQualifiedTypeNotExported
                    | DiagnosticId::SemanticQualifiedTypeNotExported008
            )
        )
    }));
}

#[test]
fn compile_package_rejects_private_library_function_through_file_namespace_alias() {
    let library_home = test_temp_dir("private-library-function-library_home");
    write_temp_library_fixture(
        library_home.path(),
        "helpers",
        r#"+++
locale = "la"
+++
@ privata
functio secretum() → textus {
    redde "hidden"
}

functio publicum() → textus {
    redde secretum()
}
"#,
    );

    let dir = test_temp_dir("private-library-function-entry");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:helpers" helpers

main {
    print helpers.secretum()
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&config_with_library_home(library_home.path()), &entry);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::NamespaceMissingExport)
            && diagnostic_has_arg(diag, "member", "secretum")
    }));
}
