use super::*;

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
    // design note: a selective import binds a type export; check must close the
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
    // design note/design note (supersedes design note): `x is aux.Felis` / `x is Canis` on
    // imported types is a legal type test.
    let dir = test_temp_dir("package-est-imported-type");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./auxilium" aux
import from "./auxilium" const Canis

fn qualified(aux.Felis ∪ aux.Canis x) → bool {
    return x ⊨ aux.Felis
}

fn bare(aux.Felis ∪ Canis x) → bool {
    return x ⊨ Canis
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
