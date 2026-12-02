use super::*;

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_builtin_norma_text_native_body() {
    let dir = test_temp_dir("norma-chorda-import");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:text" text

main {
  let string reversed ← text.reverse("roma")
  print reversed
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:text package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("fn reverse"));
    assert!(output.code.contains("reverse(\"roma\".to_string())"));
    assert!(output.code.contains("pub mod text"));
    assert!(output.code.contains("crate::text::reverse"));
    assert!(!output.code.contains("norma::text::reverse"));
    assert!(!output.code.contains("panic!(\"unimplemented\")"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_type_only_norma_file_namespace_import() {
    let dir = test_temp_dir("norma-net-endpoint-import");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:net/endpoint" endpoint

main {
  let endpoint.Endpoint endpoint ← endpoint.Endpoint {
    host = "localhost",
    port = 8080
  }
  print endpoint.host
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:net/endpoint package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert!(!result.diagnostics.iter().any(|diag| {
        matches!(
            diag.diagnostic_id,
            Some(DiagnosticId::WarnUnusedImport | DiagnosticId::WarnUnusedImport002)
        )
    }));
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("pub mod net"));
    assert!(output.code.contains("pub mod endpoint"));
    assert!(output.code.contains("pub struct Endpoint"));
    assert!(output.code.contains(
        "let l_endpoint: crate::net::endpoint::Endpoint = crate::net::endpoint::Endpoint"
    ));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_type_only_local_file_namespace_import() {
    let dir = test_temp_dir("local-type-only-import");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./thing" Alias

main {
  let Alias.Thing item ← Alias.Thing { name = "ok" }
  print item.name
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("thing.fab"),
        r"
@ public
class Thing {
    mut string name
}
",
    )
    .expect("write type module");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected local type-only package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    assert!(!result.diagnostics.iter().any(|diag| {
        matches!(
            diag.diagnostic_id,
            Some(DiagnosticId::WarnUnusedImport | DiagnosticId::WarnUnusedImport002)
        )
    }));
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("pub mod thing"));
    assert!(output.code.contains("pub struct Thing"));
    assert!(
        output
            .code
            .contains("let l_item: crate::thing::Thing = crate::thing::Thing")
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_preserves_file_stem_named_type_under_import_alias() {
    let library_home = test_temp_dir("alias-stem-type-library_home");
    write_temp_library_fixture(
        library_home.path(),
        "Thing",
        r#"+++
locale = "la"
+++
@ publica
genus Thing {
    varia textus name
}
"#,
    );

    let dir = test_temp_dir("alias-stem-type-entry");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:Thing" alias

main {
    let alias.Thing item ← alias.Thing { name = "ok" }
    print item.name
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&config_with_library_home(library_home.path()), &entry);
    assert!(
        result.success(),
        "expected aliased file-stem type package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(!output.code.contains("pub mod alias"));
    assert!(output.code.contains("pub struct Thing"));
    assert!(
        output
            .code
            .contains("let l_item: crate::Thing::Thing = crate::Thing::Thing")
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_builtin_norma_text_diducta_native_body() {
    let dir = test_temp_dir("norma-chorda-diducta-import");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:text" text

main {
  do {
    let [meta, corpus] ← text.split_frontmatter("+++\na = 1\n+++\nbody", "+++")
    print meta, corpus
  } catch err {
    warn err
  }
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:text diducta package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("fn split_frontmatter"));
    assert!(output.code.contains("fn delimiter_end"));
    assert!(!output.code.contains("norma::text::split_frontmatter"));
    assert!(!output.code.contains("faber::frame::sermo_open"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_chorda_retenta_filters_codegen() {
    let dir = test_temp_dir("norma-chorda-retenta-filters");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:text" text

main {
  print text.keep_between("hello7!", "a", "z")
  print text.keep_if("hello7!", string c ∴ c ≽ "a" and c ≼ "z")
  print text.drop_between("hello7!", "0", "9")
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected retenta filter compile success, got {:?}",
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
        output.code.contains("fn keep_between("),
        "interval filter should export retenta: {}",
        output.code
    );
    assert!(
        output.code.contains("fn keep_if("),
        "predicate filter should export retenta_iudicio: {}",
        output.code
    );
    assert!(
        !output.code.contains("Some(|"),
        "predicate overload should not wrap closure in Some: {}",
        output.code
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_builtin_norma_tensor_native_body() {
    let dir = test_temp_dir("norma-tensor-import");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:tensor" tensor

main {
  print "tensor"
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:tensor package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("pub mod tensor"));
    assert!(output.code.contains("fn flatten"));
    assert!(output.code.contains("fn construct"));
    assert!(!output.code.contains("norma::tensor::flatten"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_emits_imported_norma_text_functions() {
    let dir = test_temp_dir("norma-chorda-mixed");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:text" text

main {
  print text.reverse("Salve")
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:text package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("fn reverse"));
    assert!(output.code.contains("pub mod text"));
    assert!(output.code.contains("crate::text::reverse"));
    // N4a: encode/decode are ordinary Faber bodies and must be emitted.
    assert!(output.code.contains("pub(crate) fn encode"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_emits_norma_text_encode() {
    let dir = test_temp_dir("norma-text-encode");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:text" text

main {
  let list<b8> raw ← text.encode("Salve")
  print text.decode(raw)
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:text encode/decode compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_emits_norma_toml_parse() {
    let dir = test_temp_dir("norma-toml-import");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:toml" toml

main {
  let _ parsed ← toml.parse("name = \"faber\"")
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:toml parse compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_builtin_norma_value_native_navigation_body() {
    let dir = test_temp_dir("norma-value-native-nav");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:value" value

main {
  let value doc ← { "id": "sample" } ↦ value
  do {
    let string id ← value.require_string(doc, "id")
    print id
  } catch err {
    warn err
  }
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:value native navigation compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("fn get"));
    assert!(output.code.contains("fn require_string"));
    assert!(!output.code.contains("norma::value::get"));
    assert!(!output.code.contains("norma::value::require_string"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_builtin_norma_value_exige_claves_native_body() {
    let dir = test_temp_dir("norma-value-exige-claves");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:value" value

main {
  let value doc ← { "id": "sample" } ↦ value
  do {
    value.require_strings(doc, ["id", "name"])
    print "ok"
  } catch err {
    warn err
  }
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:value require_strings compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("fn require_strings"));
    assert!(!output.code.contains("norma::value::require_strings"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_builtin_norma_fs_explora_contract() {
    let dir = test_temp_dir("norma-solum-explora-contract");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:fs" fs

main {
  print "fs"
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:fs explora contract compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("fn glob"));
    assert!(!output.code.contains("norma::fs::glob"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_builtin_norma_console_ad_wrapped_imports() {
    let dir = test_temp_dir("norma-consolum-ad-import");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:console" console

main {
  console.write_partial("salve")
  let _ tty ← console.stdin_is_tty()
  console.write_bytes(|48 65 6c 6c 6f|)
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:console package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("consolum:dic"));
    assert!(output.code.contains("consolum:audit"));
    assert!(output.code.contains("faber::frame::sermo_open"));
    assert!(output.code.contains("fn write_partial"));
    assert!(output.code.contains("crate::console::write_bytes"));
    assert!(output.code.contains("pub(crate) fn write_bytes"));
    assert!(!output.code.contains("norma::console::write_bytes"));
    assert!(!output.code.contains("norma::console::write_partial"));
    assert!(!output.code.contains("norma::console::stdin_is_tty"));
    assert!(!output.code.contains("crate::norma::hal::console"));
}

/// Output sinks must not lower through `format!`. Two legitimate sources of
/// `format!(` exist in a package build: the generated `Debug` impl of a genus,
/// which prints its construction literal (D2.8, rd4a/pr3) — imported norma
/// genera such as `scrinium` carry one, with `format!` for optional fields —

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_builtin_norma_fs_ad_wrapped_imports() {
    let dir = test_temp_dir("norma-solum-ad-import");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:fs" fs as terra

main async {
  let _ exists ← terra.exists(".")
  let _ parent ← terra.parent("a/b")
  await terra.write_bytes_async("fundet.bin", |41 42 43|)
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:fs package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("solum:exstat"));
    assert!(output.code.contains("solum:parens"));
    assert!(output.code.contains("solum:funde"));
    assert!(output.code.contains("faber::frame::sermo_open"));
    assert!(output.code.contains("fn exists"));
    assert!(output.code.contains("crate::fs::write_bytes_async"));
    assert!(output.code.contains(".await"));
    assert!(!output.code.contains("solum:fundet"));
    assert!(!output.code.contains("norma::fs::exists"));
    assert!(!output.code.contains("norma::fs::parent"));
    assert!(!output.code.contains("crate::norma::hal::fs"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_builtin_norma_process_ad_wrapped_imports() {
    let dir = test_temp_dir("norma-processus-ad-import");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:process" process as proc

main {
  let _ out ← proc.exec("echo hi")
  let _ env ← proc.read_env("PATH")
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:process package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("processus:exsequi"));
    assert!(output.code.contains("processus:lege"));
    assert!(output.code.contains("faber::frame::sermo_open"));
    assert!(output.code.contains("fn exec"));
    // core-norma N4b: `process.spawn` is a Norma body over `processus:genera`
    // (it returns the child pid), so it is emitted like `exec`.
    assert!(output.code.contains("pub(crate) fn spawn"));
    assert!(output.code.contains("processus:genera"));
    assert!(!output.code.contains("norma::process::exec"));
    assert!(!output.code.contains("norma::process::read_env"));
    assert!(!output.code.contains("crate::norma::hal::process"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_builtin_norma_time_ad_wrapped_imports() {
    let dir = test_temp_dir("norma-tempus-ad-import");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:time" time

main async {
  let _ now ← time.now()
  let _ mono ← time.monotonic()
  let _ active ← time.active()
  let _ ms ← time.MILLISECOND()
  await time.sleep_async(0)
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:time package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("tempus:nunc"));
    assert!(output.code.contains("tempus:monotonicum"));
    assert!(output.code.contains("tempus:activum"));
    assert!(output.code.contains("faber::frame::sermo_open"));
    assert!(output.code.contains("fn now"));
    assert!(output.code.contains("crate::time::sleep_async(0).await"));
    assert!(!output.code.contains("crate::time::sleep_async(0).expect"));
    assert!(!output.code.contains("norma::time::now"));
    assert!(!output.code.contains("norma::time::monotonic"));
    assert!(!output.code.contains("norma::time::millisecond"));
    assert!(!output.code.contains("crate::norma::hal::time"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_builtin_norma_random_ad_wrapped_imports() {
    let dir = test_temp_dir("norma-aleator-ad-import");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:random" random

main {
  let _ f ← random.random_float()
  let _ n ← random.random_int(1, 6)
  let _ id ← random.uuid()
  let _ bytes ← random.random_bytes(8)
  random.seed(42)
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:random package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("aleator:fractum"));
    assert!(output.code.contains("aleator:sortire"));
    assert!(output.code.contains("aleator:octetos"));
    assert!(output.code.contains("aleator:uuid"));
    assert!(output.code.contains("aleator:semina"));
    assert!(output.code.contains("faber::frame::sermo_open"));
    assert!(output.code.contains("fn random_float"));
    assert!(!output.code.contains("norma::random::random_float"));
    assert!(!output.code.contains("norma::random::random_int"));
    assert!(!output.code.contains("norma::random::uuid"));
    assert!(!output.code.contains("crate::norma::hal::random"));
}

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

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns rustfmt; run with scripta/toolchain-tests"]
fn package_fixture_runs_norma_http_runtime_against_local_server() {
    let dir = test_temp_dir("norma-http-fixture");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "norma-http-fixture"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "norma:http" http

main async {
    let _ responsum ↢ http.get("http://127.0.0.1:9/test")
    print responsum.status
    let _ caput ← responsum.header("x-faber-test")
    if caput ≡ null { print "header:missing" } else { print "header:present" }
    print responsum.body
}
"#,
    )
    .expect("entry");

    let layout = discover_build_layout(&dir).expect("layout");
    let compile_result = compile_with_faber_seams(&Config::default(), &dir);
    assert!(
        compile_result.success(),
        "expected HTTP package compile success, got {:?}",
        compile_result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = compile_result.output else {
        panic!("expected rust output");
    };
    assert!(output.code.contains("crate::http::get"));
    assert!(output.code.contains("faber::r#gen::block_on"));
    assert!(
        output.code.contains("crate::http::response::Response"),
        "expected leaf Response path crate::http::response::Response, got:\n{}",
        output.code
    );
    assert!(
        output.code.contains(".status") && output.code.contains(".body"),
        "expected field reads of status/body on the Response carrier, got:\n{}",
        output.code
    );
    assert!(
        output.code.contains(".header("),
        "expected header() method read on the Response carrier, got:\n{}",
        output.code
    );
    assert!(
        !output.code.contains("body_json")
            && !output.code.contains(".status()")
            && !output.code.contains(".body()"),
        "H1 Response has fields status/body and header(); no body_json/status()/body():\n{}",
        output.code
    );
    assert!(
        !output.code.contains(&["Faber", "Value"].concat()),
        "generated code must not reference legacy valor type:\n{}",
        output.code
    );

    emit_generated_crate(
        &layout,
        &output.code,
        Some(&read_manifest(&layout.manifest_path).expect("manifest")),
    )
    .expect("emit generated crate");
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

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_keeps_relative_norma_paths_as_local_imports() {
    let dir = test_temp_dir("relative-norma-path");
    fs::create_dir_all(dir.join("norma")).expect("norma dir");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./norma/json" local
main {}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("norma/json.fab"),
        r#"
fn salve() → string {
    return "salve"
}
"#,
    )
    .expect("write local module");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected relative local import success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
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

#[cfg(feature = "hir-rust")]
#[test]
fn dual_norma_format_imports_scope_provenance_by_binding() {
    let dir = test_temp_dir("norma-json-csv-provenance");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"import from "norma:csv" csv_mod
import from "norma:json" json_mod

main {
  let list<list<string>> csv_rows ← csv_mod.parse("count,1")
  let _ csv_text ← csv_mod.stringify(csv_rows)
  do {
    let json json_doc ← json_mod.parse("{\"count\": 1}")
    let _ json_text ← json_mod.stringify(json_doc)
  }
  catch err {
    print err
  }
}

"#,
    )
    .expect("write entry");

    let package = analyze_with_faber_seams(&Config::default(), &entry).expect("analyze package");
    let analysis = &package.entry_node().expect("entry unit").analysis;

    let csv_item =
        library_item_by_export(analysis, &["csv"], "stringify", LibraryItemKind::Function);
    let json_item =
        library_item_by_export(analysis, &["json"], "stringify", LibraryItemKind::Function);
    assert_ne!(
        csv_item.def_id, json_item.def_id,
        "overlapping function names must keep distinct DefIds"
    );
    assert_eq!(csv_item.identity.module_path, vec!["csv"]);
    assert_eq!(json_item.identity.module_path, vec!["json"]);
    assert_eq!(csv_item.exported_name, "stringify");
    assert_eq!(json_item.exported_name, "stringify");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected json+csv package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };
    assert!(output.code.contains("crate::csv::stringify"));
    assert!(output.code.contains("crate::csv::parse"));
    assert!(output.code.contains("pub(crate) fn stringify"));
    assert!(output.code.contains("pub(crate) fn parse"));
    assert!(!output.code.contains("norma::csv::stringify"));
    assert!(!output.code.contains("norma::csv::parse"));
    assert!(!output.code.contains("norma::json::stringify"));
    assert!(!output.code.contains("norma::json::parse"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_preserves_norma_runtime_types_and_failable_calls() {
    let dir = test_temp_dir("norma-runtime-type-and-failable-calls");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:json" json
import from "norma:value" value

main {
    let json doc ← { "wire_name": "Ada" }
    let string wire ← json.stringify(doc)
    let value tree ← { "wire_name": "Ada" } ↦ value
    let value child ← value.get(tree, "wire_name")
    do {
        let json parsed ← json.parse(wire)
        print parsed, child
    }
    catch err {
        print err
    }
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected typed Norma package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| diag.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };
    assert!(!output.code.contains("use faber::Valor as valor;"));
    assert!(output.code.contains("let l_tree: faber::Valor"));
    assert!(
        output.code.contains("crate::json::parse") || output.code.contains("json::parse"),
        "expected json::parse in generated code"
    );
    // `value.find` splits its dotted path with the string `split` intrinsic.
    assert!(output.code.contains("path.split("));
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

#[cfg(feature = "hir-rust")]
#[test]
fn aliased_norma_http_import_lowers_by_provider_identity() {
    let dir = test_temp_dir("aliased-norma-http-lowering");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:http" http as rete

main async {
  let _ responsum ↢ rete.get("http://127.0.0.1:9")
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected aliased HTTP package compile success, got {:?}",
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
            .contains("crate::http::get(\"http://127.0.0.1:9\".to_string()).await")
    );
    assert!(
        output
            .code
            .contains("let _: crate::http::response::Response ="),
        "expected the typed leaf struct crate::http::response::Response on the \
         await binding (cf. crate::caelum::terminus::Endpoint); the name itself \
         collapses to `_` for an unused binding per SCR-09P-04, got:\n{}",
        output.code
    );
    assert!(
        output.code.contains("pub struct Response"),
        "Response must lower as a leaf struct, got:\n{}",
        output.code
    );
    assert!(!output.code.contains("rete.get"));
    assert!(
        !output.code.contains("Box<dyn crate::http::Response>")
            && !output.code.contains("pub trait Response"),
        "H1 forbids Box<dyn crate::http::Response> and pub trait Response:\n{}",
        output.code
    );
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

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_relative_input_from_current_working_directory() {
    let dir = test_temp_dir("relative-input");
    let project_dir = dir.join("project");
    fs::create_dir_all(&project_dir).expect("create project dir");
    fs::write(project_dir.join("main.fab"), "main { print \"salve\" }").expect("write entry");

    let original_cwd = std::env::current_dir().expect("current dir");
    std::env::set_current_dir(&dir).expect("set current dir");

    let result = compile_with_faber_seams(&Config::default(), Path::new("./project/main.fab"));

    std::env::set_current_dir(original_cwd).expect("restore current dir");

    assert!(
        result.success(),
        "expected relative package compile success"
    );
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
    // Stage 0 restricts `[paths].source` to `src` and `.`, so an installed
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

#[cfg(feature = "hir-rust")]
pub(super) fn transitive_test_diagnostic_facts(
    result: &radix::module::CompileResult,
) -> Vec<Option<DiagnosticId>> {
    result
        .diagnostics
        .iter()
        .map(|diag| diag.diagnostic_id)
        .collect()
}

#[cfg(feature = "hir-rust")]
#[test]
fn transitive_nested_lists_of_text_typecheck() {
    let library_home = test_temp_dir("transitive-nested-lista-library_home");
    write_temp_library_fixture(
        library_home.path(),
        "nested_lista_probe",
        r#"+++
locale = "la"
+++
@ publica
functio vacua_tabula() → lista<lista<textus>> {
    redde vacua
}
"#,
    );

    let dir = test_temp_dir("transitive-nested-lista-entry");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:nested_lista_probe" nested_lista_probe

main {
    let list<list<string>> grid ← nested_lista_probe.vacua_tabula()
    print grid.length()
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&config_with_library_home(library_home.path()), &entry);
    assert!(
        result.success(),
        "expected nested lista<lista<textus>> typecheck success, got {:?}",
        transitive_test_diagnostic_facts(&result)
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn transitive_import_text_via_fixture_library_compiles() {
    let library_home = test_temp_dir("transitive-chorda-library_home");
    seed_temp_library_text(library_home.path());
    write_temp_library_fixture(
        library_home.path(),
        "transitive_fixture",
        r#"+++
locale = "la"
+++
importa ex "norma:text" chorda

@ publica
functio join_fields(lista<textus> parts) → textus {
    redde chorda.join(parts, ",")
}
"#,
    );

    let dir = test_temp_dir("transitive-chorda-entry");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:transitive_fixture" transitive_fixture

main {
    let string wire ← transitive_fixture.join_fields(["alpha", "beta"])
    print wire
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&config_with_library_home(library_home.path()), &entry);
    assert!(
        result.success(),
        "expected transitive chorda fixture compile success, got {:?}",
        transitive_test_diagnostic_facts(&result)
    );

    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };
    assert!(output.code.contains("pub mod text"));
    assert!(output.code.contains("crate::text::join"));
    assert!(output.code.contains("pub mod transitive_fixture"));
    assert!(!output.code.contains("unresolved_def"));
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

#[cfg(feature = "hir-rust")]
#[test]
fn transitive_library_diamond_dedupes_shared_dependency() {
    let library_home = test_temp_dir("transitive-diamond-library_home");
    write_temp_library_fixture(
        library_home.path(),
        "shared_d",
        r#"+++
locale = "la"
+++
@ publica
functio tag() → textus {
    redde "d"
}
"#,
    );
    write_temp_library_fixture(
        library_home.path(),
        "dep_b",
        r#"+++
locale = "la"
+++
importa ex "norma:shared_d" shared_d

@ publica
functio via_b() → textus {
    redde shared_d.tag()
}
"#,
    );
    write_temp_library_fixture(
        library_home.path(),
        "dep_c",
        r#"+++
locale = "la"
+++
importa ex "norma:shared_d" shared_d

@ publica
functio via_c() → textus {
    redde shared_d.tag()
}
"#,
    );
    write_temp_library_fixture(
        library_home.path(),
        "leaf_a",
        r#"+++
locale = "la"
+++
importa ex "norma:dep_b" dep_b
importa ex "norma:dep_c" dep_c

@ publica
functio both() → textus {
    redde dep_b.via_b() + dep_c.via_c()
}
"#,
    );

    let dir = test_temp_dir("transitive-diamond-entry");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:leaf_a" leaf_a

main {
    print leaf_a.both()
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
    let shared_d_count = file
        .expanded_library_imports
        .iter()
        .filter(|import| import.binding == "shared_d")
        .count();
    assert_eq!(shared_d_count, 1, "shared_d should appear once in closure");

    let package = analyze_with_faber_seams(&config, &entry).expect("analyze package");
    let analysis = &package.entry_node().expect("entry unit").analysis;
    let leaf_a = library_binding_by_module(analysis, &["leaf_a"]);
    assert_eq!(leaf_a.identity.module_path, vec!["leaf_a"]);

    let result = compile_with_faber_seams(&config, &entry);
    assert!(
        result.success(),
        "expected diamond package compile success, got {:?}",
        transitive_test_diagnostic_facts(&result)
    );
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

#[cfg(feature = "hir-rust")]
#[test]
fn latin_public_library_import_surfaces_as_nested_namespace_binding() {
    let library_home = test_temp_dir("publica-reexport-library_home");
    write_temp_library_fixture(
        library_home.path(),
        "child",
        r#"+++
locale = "la"
+++
@ publica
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

    let dir = test_temp_dir("publica-reexport-entry");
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
    assert!(
        result.success(),
        "expected public child re-export compile success, got {:?}",
        transitive_test_diagnostic_facts(&result)
    );

    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };
    assert!(output.code.contains("crate::child::label()"));
    assert!(!output.code.contains("crate::parent::child::label()"));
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

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns rustfmt; run with scripta/toolchain-tests"]
fn transitive_csv_text_closure_compiles_with_mixed_provenance() {
    let dir = test_temp_dir("transitive-csv-chorda");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:csv" csv

main {
    let list<list<string>> grid ← csv.parse("name,count\nalpha,1")
    let string wire ← csv.stringify(grid)
    print wire
}
"#,
    )
    .expect("write entry");

    let config = Config::default();
    let spec = discover_package(&entry).expect("package");
    let resolver = library_resolver_from_config(&config);
    let files = load_with_faber_seams(&spec, &resolver, Some(&english_pack()), false, None)
        .expect("load package");
    let file = files
        .iter()
        .find(|file| file.path == entry)
        .expect("entry file");
    assert_eq!(file.expanded_library_imports.len(), 2);

    let package = analyze_with_faber_seams(&config, &entry).expect("analyze package");
    let analysis = &package.entry_node().expect("entry unit").analysis;

    let csv_binding = library_binding_by_module(analysis, &["csv"]);
    assert_eq!(csv_binding.identity.module_path, vec!["csv"]);

    let result = compile_with_faber_seams(&config, &entry);
    assert!(
        result.success(),
        "expected norma:csv transitive compile success, got {:?}",
        transitive_test_diagnostic_facts(&result)
    );

    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };
    assert!(output.code.contains("pub mod csv"));
    assert!(output.code.contains("pub mod text"));
    // N4a: split_n is an ordinary Faber body and must be emitted.
    assert!(output.code.contains("fn split_n"));
    assert!(output.code.contains("pub(crate) fn join"));

    let layout = discover_build_layout(&entry).expect("layout");
    emit_generated_crate(&layout, &output.code, None).expect("emit generated crate");
    let cargo = fs::read_to_string(&layout.generated_cargo_manifest).expect("cargo toml");
    assert!(!cargo.contains("norma = { path = "));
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
