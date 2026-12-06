use super::{
    defines_module_inline, publish_module_items, references_module, resolve_module,
    resolve_module_with_fallback, valid_module_name,
};
use std::path::Path;

#[test]
fn module_emission_exposes_declarations_across_the_synthetic_package_boundary() {
    let source = "#![allow(dead_code)]\nfn print() {}\nconst BASE: i32 = 5;\n";
    assert_eq!(
        publish_module_items(source),
        "#![allow(dead_code)]\npub(crate) fn print() {}\npub(crate) const BASE: i32 = 5;\n"
    );
}

#[test]
fn detects_exact_crate_module_paths() {
    assert!(references_module(
        "use crate::constantia::BASE;",
        "constantia"
    ));
    assert!(references_module(
        "crate::console::print(\"x\");",
        "console"
    ));
    assert!(!references_module(
        "crate::constantian::BASE;",
        "constantia"
    ));
    assert!(!references_module("other::constantia::BASE;", "constantia"));
}

#[test]
fn detects_modules_the_emitter_already_defined_inline() {
    let code = "pub mod time {\n    pub fn now() {}\n}\nfn main() {}\n";
    assert!(defines_module_inline(code, "time"));
    assert!(!defines_module_inline(code, "consolex"));
    assert!(!defines_module_inline("mod time;\n", "time"));
}

#[test]
fn resolves_relative_siblings_and_norma_sources() -> Result<(), Box<dyn std::error::Error>> {
    let entry = Path::new("corpus/reference/keyword/importa/example.fab");
    let (name, path) =
        resolve_module(entry, "./constantia", None)?.ok_or("a relative sibling resolves")?;
    assert_eq!(name, "constantia");
    assert_eq!(
        path,
        Path::new("corpus/reference/keyword/importa/constantia.fab")
    );
    let (name, path) =
        resolve_module(entry, "norma:console", None)?.ok_or("a built-in module resolves")?;
    assert_eq!(name, "console");
    assert!(path.ends_with("lib/norma/src/console.fab"));
    Ok(())
}

#[test]
fn resolves_norma_from_the_installed_fallback_before_the_source_tree()
-> Result<(), Box<dyn std::error::Error>> {
    let fallback = tempfile::tempdir()?;
    let norma = fallback.path().join("norma/src");
    std::fs::create_dir_all(&norma)?;
    std::fs::write(norma.join("console.fab"), "")?;
    let entry = Path::new("case/main.fab");
    let (name, path) =
        resolve_module_with_fallback(entry, "norma:console", None, Some(fallback.path()))?
            .ok_or("the installed fallback resolves a Norma module")?;
    assert_eq!(name, "console");
    assert_eq!(path, norma.join("console.fab"));
    let other = tempfile::tempdir()?;
    let (_, path) = resolve_module_with_fallback(
        entry,
        "norma:console",
        Some(other.path()),
        Some(fallback.path()),
    )?
    .ok_or("a home without Norma defers to the installed fallback")?;
    assert_eq!(path, norma.join("console.fab"));
    Ok(())
}

#[test]
fn rejects_non_identifier_module_names() {
    assert!(valid_module_name("constantia"));
    assert!(valid_module_name("module_2"));
    assert!(!valid_module_name("2module"));
    assert!(!valid_module_name("module-name"));
}

#[test]
fn source_policy_sibling_norma_prefers_explicit_home_and_retains_fallback() {
    let home = tempfile::tempdir().expect("home");
    let src = home.path().join("norma/src");
    std::fs::create_dir_all(&src).expect("source directory");
    std::fs::write(src.join("console.fab"), "").expect("module");
    let entry = Path::new("case/main.fab");
    let (_, selected) = resolve_module(entry, "norma:console", Some(home.path()))
        .unwrap()
        .unwrap();
    assert_eq!(selected, src.join("console.fab"));
    assert!(resolve_module(entry, "norma:missing", Some(home.path())).is_err());
    let custom = home.path().join("norma");
    std::fs::create_dir_all(&custom).unwrap();
    std::fs::write(custom.join("console.fab"), "").unwrap();
    std::fs::write(home.path().join("norma/faber.toml"), "[package]\nname = \"norma\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[library]\nprovider = \"norma\"\n[paths]\nsource = \".\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n").unwrap();
    let (_, selected) = resolve_module(entry, "norma:console", Some(home.path()))
        .unwrap()
        .unwrap();
    assert_eq!(selected, custom.join("console.fab"));
    let empty = tempfile::tempdir().expect("empty home");
    let (_, fallback) = resolve_module(entry, "norma:console", Some(empty.path()))
        .unwrap()
        .unwrap();
    assert!(fallback.ends_with("lib/norma/src/console.fab"));
    let (_, local) = resolve_module(entry, "./local", Some(home.path()))
        .unwrap()
        .unwrap();
    assert_eq!(local, Path::new("case/local.fab"));
}

#[test]
fn source_policy_sibling_emit_forwards_home_for_formatted_and_plain_routes() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().expect("directory");
    let entry = dir.path().join("main.fab");
    let module = dir.path().join("local.fab");
    std::fs::write(&entry, r#"import from "./local""#).expect("entry");
    std::fs::write(&module, "").expect("module");
    let compiler = dir.path().join("compiler");
    let log = dir.path().join("log");
    std::fs::write(
        &compiler,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\necho 'fn value() {{}}'\n",
            log.display()
        ),
    )
    .expect("script");
    std::fs::set_permissions(&compiler, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    let home = dir.path().join("providers");
    for (format, selected) in [(false, Some(home.as_path())), (true, None)] {
        let staged = super::stage_rust_modules(
            selected,
            &compiler,
            &entry,
            "import from \"./local\"\n",
            "crate::local::value();",
            dir.path(),
            std::time::Duration::from_secs(5),
            format,
        )
        .expect("stage");
        assert_eq!(staged.len(), 1);
    }
    let missing_home = dir.path().join("missing-home");
    std::fs::create_dir_all(missing_home.join("norma/src")).unwrap();
    let unused = super::stage_rust_modules(
        Some(&missing_home),
        &compiler,
        &entry,
        "import from \"norma:missing\"\n",
        "fn main() {}",
        dir.path(),
        std::time::Duration::from_secs(5),
        false,
    )
    .expect("unused imports do not require staging");
    assert!(unused.is_empty());
    let log = std::fs::read_to_string(log).expect("read log");
    let lines: Vec<_> = log.lines().collect();
    assert_eq!(lines.len(), 2);
    assert!(lines[0].contains(&format!("--library-home {}", home.display())));
    assert!(!lines[1].contains("--library-home"));
    assert!(lines[1].contains("--format"));
}

#[cfg(feature = "hir-python")]
#[test]
fn python_sibling_staging_writes_local_norma_and_nested_module_files() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().expect("directory");
    let entry = dir.path().join("main.fab");
    let local = dir.path().join("local.fab");
    let other = dir.path().join("other.fab");
    let home = dir.path().join("providers");
    let norma = home.join("norma/src");
    std::fs::create_dir_all(&norma).expect("norma source");
    std::fs::write(
        &entry,
        "import from \"./local\"\nimport from \"norma:console\"\n",
    )
    .expect("entry");
    std::fs::write(&local, "import from \"./other\"\n").expect("local");
    std::fs::write(&other, "").expect("other");
    std::fs::write(norma.join("console.fab"), "").expect("norma module");
    let compiler = dir.path().join("compiler");
    std::fs::write(
        &compiler,
        "#!/bin/sh\nprintf 'import other as other\nimport norma.console as console\ndef value():\\n    return 1\\n'\n",
    )
    .expect("script");
    std::fs::set_permissions(&compiler, std::fs::Permissions::from_mode(0o755)).expect("chmod");

    super::stage_python_modules(
        Some(&home),
        &compiler,
        &entry,
        "import from \"./local\"\nimport from \"norma:console\"\n",
        "import local as local\nimport norma.console as console\n",
        dir.path(),
        std::time::Duration::from_secs(5),
        false,
    )
    .expect("stage");

    for relative in [
        "local.py",
        "other.py",
        "norma/console.py",
        "norma/__init__.py",
    ] {
        assert!(
            dir.path().join(relative).is_file(),
            "missing staged Python module {relative}"
        );
    }
    assert_eq!(
        std::fs::read_to_string(dir.path().join("local.py")).expect("local code"),
        "import other as other\nimport norma.console as console\ndef value():\n    return 1\n"
    );
}

#[cfg(feature = "hir-python")]
#[test]
fn python_sibling_staging_skips_imports_the_emitted_python_never_names() {
    let dir = tempfile::tempdir().expect("directory");
    let entry = dir.path().join("main.fab");
    let local = dir.path().join("local.fab");
    let home = dir.path().join("providers");
    let norma = home.join("norma/src");
    std::fs::create_dir_all(&norma).expect("norma source");
    std::fs::write(
        &entry,
        "import from \"norma:json\"\nimport from \"norma:crypto\"\nimport from \"./ghost\"\nimport from \"./local\"\nimport from \"norma:console\"\n",
    )
    .expect("entry");
    std::fs::write(&local, "").expect("local");
    // The bridge-covered Norma modules exist, so only the reference filter
    // (not a resolution failure) can explain their absence below. `ghost.fab`
    // does not exist at all: an unfiltered stager would fail on it.
    std::fs::write(norma.join("json.fab"), "").expect("norma json");
    std::fs::write(norma.join("crypto.fab"), "").expect("norma crypto");
    std::fs::write(norma.join("console.fab"), "").expect("norma console");

    // The emitted entry bridges `norma:json` and `norma:crypto` inline and
    // never names `ghost`; only `local` and `norma.console` are spelled.
    let entry_python = "import json as _faber_norma_json_stdlib\nimport hashlib as _faber_norma_crypto_hashlib\nclass _FaberNormaJson:\n    pass\nimport local as local\nimport norma.console as console\n";

    let emitted_paths = std::cell::RefCell::new(Vec::new());
    let mut emit = |imported_path: &Path| -> Result<Vec<u8>, String> {
        emitted_paths.borrow_mut().push(imported_path.to_path_buf());
        Ok(b"def value():\n    return 1\n".to_vec())
    };
    super::stage_python_modules_with(
        Some(&home),
        &entry,
        &std::fs::read_to_string(&entry).expect("entry source"),
        entry_python,
        dir.path(),
        &mut emit,
    )
    .expect("stage");

    assert_eq!(
        emitted_paths.borrow().as_slice(),
        [local.as_path(), norma.join("console.fab").as_path()],
        "only the imports the emitted Python names may be emitted"
    );
    assert!(dir.path().join("local.py").is_file());
    assert!(dir.path().join("norma/console.py").is_file());
    assert!(!dir.path().join("norma/json.py").exists());
    assert!(!dir.path().join("norma/crypto.py").exists());
    assert!(!dir.path().join("ghost.py").exists());
}

#[test]
fn detects_only_exact_python_import_statements() {
    let code = "import norma.console as console\nfrom norma.crypto import digest__sha256\n";
    assert!(super::references_python_module(code, "norma.console"));
    assert!(super::references_python_module(code, "norma.crypto"));
    assert!(!super::references_python_module(code, "norma"));
    assert!(!super::references_python_module(code, "norma.consol"));
    assert!(!super::references_python_module(code, "console"));
    // The inlined bridge imports only the host stdlib module, never the
    // staged dotted path, and a comment is not a statement.
    assert!(!super::references_python_module(
        "import json as _faber_norma_json_stdlib\n",
        "norma.json",
    ));
    assert!(!super::references_python_module(
        "# import norma.console as console\n",
        "norma.console",
    ));
    assert!(super::references_python_module(
        "    from norma.math import PI\n",
        "norma.math",
    ));
}

#[cfg(feature = "hir-python")]
#[test]
fn python_sibling_staging_rejects_one_module_name_from_two_files() {
    let dir = tempfile::tempdir().expect("directory");
    let entry = dir.path().join("main.fab");
    let first_dir = dir.path().join("first");
    let second_dir = dir.path().join("second");
    std::fs::create_dir_all(&first_dir).expect("first directory");
    std::fs::create_dir_all(&second_dir).expect("second directory");
    let first = first_dir.join("other.fab");
    let second = second_dir.join("other.fab");
    std::fs::write(&entry, "").expect("entry");
    std::fs::write(first_dir.join("one.fab"), "import from \"./other\"\n").expect("one");
    std::fs::write(second_dir.join("two.fab"), "import from \"./other\"\n").expect("two");
    std::fs::write(&first, "").expect("first other");
    std::fs::write(&second, "").expect("second other");

    let emit =
        |_path: &Path| -> Result<Vec<u8>, String> { Ok(b"import other as other\n".to_vec()) };
    let error = super::stage_python_modules_with(
        None,
        &entry,
        "import from \"./first/one\"\nimport from \"./second/two\"\n",
        "import first.one as one\nimport second.two as two\n",
        dir.path(),
        emit,
    )
    .expect_err("one Python module name from two files collides");
    assert_eq!(
        error,
        format!(
            "Python module `other` resolves to both {} and {}",
            first.display(),
            second.display()
        )
    );
}

#[cfg(feature = "hir-python")]
fn run_python_corpus_case_with_staged_modules(corpus: &Path, name: &str) {
    use radix::module::codegen::{OutputMode, Target};

    let entry = corpus.join(name);
    let source = std::fs::read_to_string(&entry).expect("read corpus case");
    let oracle = crate::commands::corpus::fixture::read_input_sections(&entry)
        .expect("read case sections")
        .stdout
        .expect("every case pins stdout");
    let locale_base = crate::commands::emit::emit_locale_base();
    let emit = |path: &Path| -> Result<Vec<u8>, String> {
        let result = radix::services::compile_cli_input_with_locale_pack(
            &[path.display().to_string()],
            false,
            Target::HirPython,
            None,
            OutputMode::Application,
            None,
            Some(&locale_base),
        );
        result
            .output
            .map(radix::services::output_code)
            .map(String::into_bytes)
            .ok_or_else(|| {
                let ids: Vec<_> = result
                    .diagnostics
                    .iter()
                    .map(|diagnostic| diagnostic.diagnostic_id)
                    .collect();
                format!("Python emission of {} reported {ids:?}", path.display())
            })
    };

    let work = tempfile::tempdir().expect("case working directory");
    let entry_python =
        String::from_utf8(emit(&entry).expect("emit entry")).expect("UTF-8 entry emission");
    let entry_python =
        super::stage_python_modules_with(None, &entry, &source, &entry_python, work.path(), &emit)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
    std::fs::write(work.path().join("main.py"), entry_python).expect("write entry");
    let output = std::process::Command::new("python3")
        .arg(work.path().join("main.py"))
        .current_dir(work.path())
        .output()
        .expect("run emitted Python");
    assert!(
        output.status.success(),
        "{name}: Python exited with {}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let mismatch = oracle.read().stdout_mismatch(&output.stdout);
    assert!(
        mismatch.is_none(),
        "{name}: {} (stdout: {:?})",
        mismatch.unwrap_or_default(),
        String::from_utf8_lossy(&output.stdout)
    );
}

#[cfg(feature = "hir-python")]
#[test]
fn python_corpus_importa_cases_run_with_staged_modules() {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let corpus = workspace.join("corpus/reference/keyword/importa");
    for name in [
        "public.fab",
        "braced-wildcard-la.fab",
        "imported-failable-record-call.fab",
    ] {
        run_python_corpus_case_with_staged_modules(&corpus, name);
    }
}

#[cfg(feature = "hir-python")]
#[test]
fn python_corpus_sibling_named_after_a_standard_library_module_runs() {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let corpus = workspace.join("corpus/reference/concept/imported-function-value");
    run_python_corpus_case_with_staged_modules(&corpus, "imported-function-value.fab");
}

#[cfg(not(feature = "hir-python"))]
#[test]
fn python_sibling_staging_reports_unavailable_without_emitter() {
    let path = Path::new("unused");
    let error = super::stage_python_modules_with(None, path, "", "", path, |_| unreachable!())
        .expect_err("Python staging requires the emitter");
    assert_eq!(error, "Python target is unavailable in this build");
}
