//! Library-home dispatch wiring, proven at the process level.
//!
//! The unit tests pin the predicates (`Command::library_home_inputs`,
//! `Command::installs_embedded_library_fallback`); nothing pinned the dispatch
//! call itself, so deleting `configure_library_home` in `commands/dispatch`
//! left them green. These cases run the real binary and observe library-home
//! selection through import resolution: each fixture imports a provider that
//! exists only in its package's `[paths] library_home`, so a run that ignores
//! the owning manifest refuses with PKG001 `unknown_library_module`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

fn faber() -> Command {
    Command::new(env!("CARGO_BIN_EXE_faber"))
}

fn write(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    fs::write(path, contents).expect("write file");
}

/// A package whose `[paths] library_home` selects `home`, holding a provider
/// `mylib` with one public function in `module`.
fn package_with_provider_module(root: &Path, home: &str, module: &str, function: &str) -> PathBuf {
    write(
        &root.join("faber.toml"),
        &format!(
            "[package]\nname = \"pkg\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\nlibrary_home = \"{home}\"\n"
        ),
    );
    write(
        &root.join(home).join("mylib/faber.toml"),
        "[package]\nname = \"mylib\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"mylib\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    );
    write(
        &root
            .join(home)
            .join("mylib/src")
            .join(format!("{module}.fab")),
        &format!(
            "+++\nlocale = \"en\"\n+++\n\n@ public\nfn {function}() → int {{\n    return 1\n}}\n"
        ),
    );
    write(
        &root.join("src/main.fab"),
        &format!(
            "import from \"mylib:{module}\" mylib\n\nmain {{\n    print mylib.{function}()\n}}\n"
        ),
    );
    root.join("src/main.fab")
}

#[test]
fn check_package_resolves_plain_provider_imports_through_the_library_home_flag() {
    let work = TempDir::new("faber-libhome-check-flag", "dispatch");
    // Library home holding a plain (non-norma) provider checkout; the embedded
    // Norma fallback cannot serve it, so the run only passes when the
    // `--library-home` flag reaches the consumer check's resolver.
    let home = work.join("vendor");
    write(
        &home.join("gradus/faber.toml"),
        "[package]\nname = \"gradus\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"gradus\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    );
    write(
        &home.join("gradus/src/gradient.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn marker() → int {\n    return 1\n}\n",
    );
    // Consumer tool package: no `[paths] library_home`, so resolution relies
    // entirely on the CLI flag.
    let consumer = work.join("consumer");
    write(
        &consumer.join("faber.toml"),
        "[package]\nname = \"consumer\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    );
    write(
        &consumer.join("src/main.fab"),
        "import from \"gradus:gradient\" gradient\n\nmain {\n    print gradient.marker()\n}\n",
    );
    let output = faber()
        .args(["check", "--no-diagnostics"])
        .arg("--library-home")
        .arg(&home)
        .arg(&consumer)
        .current_dir(&*work)
        .output()
        .expect("check consumer package with --library-home");
    assert!(
        output.status.success(),
        "check must resolve plain provider imports through the --library-home flag: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The `scripta/check-compile` consumer shape: a tool exemplum nested inside the
/// provider checkout itself, checked from the provider root with `--library-home`
/// naming the provider's parent. The library's modules self-import through the
/// provider specifier, and the exemplum imports two of them.
#[test]
fn check_consumer_nested_in_provider_resolves_library_through_flag() {
    let work = TempDir::new("faber-libhome-nested-consumer", "dispatch");
    let home = work.join("vendor");
    let provider = home.join("gradus");
    write(
        &provider.join("faber.toml"),
        "[package]\nname = \"gradus\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"gradus\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    );
    write(
        &provider.join("src/math.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn math_marker() → int {\n    return 1\n}\n",
    );
    // The library module self-imports a sibling through the provider specifier.
    write(
        &provider.join("src/gradient.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"gradus:math\" math\n\n@ public\nfn gradient_marker() → int {\n    return math.math_marker()\n}\n",
    );
    let consumer = provider.join("exempla/gradient-seam");
    write(
        &consumer.join("faber.toml"),
        "[package]\nname = \"gradient-seam\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    );
    write(
        &consumer.join("src/main.fab"),
        "import from \"gradus:gradient\" gradient\nimport from \"gradus:math\" math\n\nmain {\n    print gradient.gradient_marker()\n    print math.math_marker()\n}\n",
    );
    let output = faber()
        .args(["check", "--no-diagnostics"])
        .arg("--library-home")
        .arg(&home)
        .arg("exempla/gradient-seam")
        .current_dir(&provider)
        .output()
        .expect("check nested exemplum with --library-home");
    assert!(
        output.status.success(),
        "check must resolve provider imports for an exemplum nested in the provider: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    // The same exemplum checked through its entry file keeps the same provider
    // resolution: the single-file route also honors the flag's home.
    let output = faber()
        .args(["check", "--no-diagnostics"])
        .arg("--library-home")
        .arg(&home)
        .arg("exempla/gradient-seam/src/main.fab")
        .current_dir(&provider)
        .output()
        .expect("check nested exemplum entry file with --library-home");
    assert!(
        output.status.success(),
        "single-file check must resolve provider imports for an exemplum nested in the provider: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The `scripta/check-compile` manifest shape: a `fmir`-declaring `bin` consumer whose
/// manifest selects `[locale] locale` (the analysis target and reader selection the real
/// consumers declare), nested inside a provider checkout that itself declares `[paths]
/// library_home`, a `cista.toml` beside its `faber.toml`, and `[locale]` + fmir build rows.
/// The flag's home must still resolve the provider imports through that analysis lane.
#[test]
fn check_fmir_declaring_consumer_resolves_library_through_flag() {
    let work = TempDir::new("faber-libhome-fmir-consumer", "dispatch");
    let home = work.join("vendor");
    let provider = home.join("gradus");
    write(
        &provider.join("faber.toml"),
        "[package]\nname = \"gradus\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[library]\nprovider = \"gradus\"\n\n[paths]\nsource = \"src\"\nlibrary_home = \"..\"\n\n[build]\nkind = \"lib\"\ntarget = \"fmir\"\ntargets = [\"fmir\", \"rust\"]\n\n[locale]\nlocale = \"en\"\n",
    );
    // A source-only cista manifest beside the Faber manifest, as the real checkout carries.
    write(
        &provider.join("cista.toml"),
        "[source]\npackage = \"gradus\"\nversion = \"0.1.0\"\nkind = \"source\"\ninterfaces = \"src\"\n",
    );
    write(
        &provider.join("src/math.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn math_marker() → int {\n    return 1\n}\n",
    );
    write(
        &provider.join("src/gradient.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"gradus:math\" let math\n\n@ public\nfn gradient_marker() → int {\n    return math.math_marker()\n}\n",
    );
    let consumer = provider.join("exempla/gradient-seam");
    write(
        &consumer.join("faber.toml"),
        "[package]\nname = \"gradient-seam\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\ntarget = \"fmir\"\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    );
    write(
        &consumer.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"gradus:gradient\" let gradient\nimport from \"gradus:math\" let math\n\nmain {\n    print gradient.gradient_marker()\n    print math.math_marker()\n}\n",
    );
    for target in [
        "exempla/gradient-seam",
        "exempla/gradient-seam/src/main.fab",
    ] {
        let output = faber()
            .args(["check", "--no-diagnostics"])
            .arg("--library-home")
            .arg(&home)
            .arg(target)
            .current_dir(&provider)
            .output()
            .unwrap_or_else(|err| panic!("check {target} with --library-home: {err}"));
        assert!(
            output.status.success(),
            "check {target} must resolve provider imports for the fmir-declaring consumer: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// The `scripta/check-compile` library step: checking the provider checkout
/// itself. The provider root is a library package whose modules self-import
/// through the provider specifier, so only a run that honors the flag's home
/// resolves its own `gradus:math` import; ignoring the flag refuses with PKG001
/// `unknown_library_provider` (the embedded fallback cannot serve `gradus`).
#[test]
fn check_library_root_resolves_provider_self_imports_through_the_flag() {
    let work = TempDir::new("faber-libhome-library-root", "dispatch");
    let home = work.join("vendor");
    let provider = home.join("gradus");
    write(
        &provider.join("faber.toml"),
        "[package]\nname = \"gradus\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"gradus\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    );
    write(
        &provider.join("src/math.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn math_marker() → int {\n    return 1\n}\n",
    );
    // The library module self-imports a sibling through the provider specifier,
    // so checking the provider root must resolve its own imports.
    write(
        &provider.join("src/gradient.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"gradus:math\" math\n\n@ public\nfn gradient_marker() → int {\n    return math.math_marker()\n}\n",
    );
    let output = faber()
        .args(["check", "--no-diagnostics"])
        .arg("--library-home")
        .arg(&home)
        .arg(".")
        .current_dir(&provider)
        .output()
        .expect("check library root with --library-home");
    assert!(
        output.status.success(),
        "check must resolve the provider's own self-imports through the --library-home flag: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The `scripta/check-compile` run step: a consumer tool package nested inside
/// the provider checkout, executed by a plain `faber run` with the flag's home
/// and no `--target` (the default engine; distinct from the `--target clif-jit`
/// route `clif_jit_test` pins). Ignoring the flag refuses the plain `gradus:*`
/// imports with PKG001 `unknown_library_provider`.
#[test]
fn run_default_engine_resolves_plain_provider_imports_through_the_flag() {
    let work = TempDir::new("faber-libhome-run-default-engine", "dispatch");
    let home = work.join("vendor");
    let provider = home.join("gradus");
    write(
        &provider.join("faber.toml"),
        "[package]\nname = \"gradus\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"gradus\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    );
    write(
        &provider.join("src/math.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn math_marker() → int {\n    return 1\n}\n",
    );
    write(
        &provider.join("src/gradient.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"gradus:math\" math\n\n@ public\nfn gradient_marker() → int {\n    return math.math_marker()\n}\n",
    );
    let consumer = provider.join("exempla/gradient-seam");
    write(
        &consumer.join("faber.toml"),
        "[package]\nname = \"gradient-seam\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    );
    write(
        &consumer.join("src/main.fab"),
        "import from \"gradus:gradient\" gradient\nimport from \"gradus:math\" math\n\nmain {\n    print gradient.gradient_marker()\n    print math.math_marker()\n}\n",
    );
    let output = faber()
        .arg("run")
        .arg("--library-home")
        .arg(&home)
        .arg("exempla/gradient-seam")
        .current_dir(&provider)
        .output()
        .expect("run consumer with --library-home");
    assert!(
        output.status.success(),
        "plain run must resolve plain provider imports through the --library-home flag: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "1\n1\n",
        "plain run must execute both provider markers"
    );
}

#[test]
fn configured_library_home_layers_embedded_norma_and_keeps_local_precedence() {
    let work = TempDir::new("faber-libhome-embedded-norma", "dispatch");

    let without_local_norma = work.join("without-local-norma");
    write(
        &without_local_norma.join("faber.toml"),
        "[package]\nname = \"embedded-norma-consumer\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\nlibrary_home = \"vendor\"\n",
    );
    fs::create_dir_all(without_local_norma.join("vendor")).expect("create empty library home");
    write(
        &without_local_norma.join("src/main.fab"),
        "import from \"norma:fs\" let fs\nimport from \"norma:fault\" let fault\n\nmain {\n}\n",
    );
    let output = faber()
        .args(["check", "--no-diagnostics"])
        .arg(&without_local_norma)
        .current_dir(&*work)
        .output()
        .expect("check package using embedded Norma fallback");
    assert!(
        output.status.success(),
        "configured home without norma/ must fall back to embedded Norma: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let entry = without_local_norma.join("src/main.fab");
    let mut commands = vec![vec!["check", "--air"]];
    if cfg!(feature = "hir-faber") {
        commands.push(vec!["format", "--stdout"]);
    }
    if cfg!(feature = "hir-rust") {
        commands.push(vec!["emit", "--target", "rust"]);
    }
    for args in commands {
        let output = faber()
            .args(args)
            .arg(&entry)
            .current_dir(&*work)
            .output()
            .expect("run standalone command with configured home");
        assert!(
            output.status.success(),
            "standalone command must resolve embedded Norma with a configured home: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let with_local_norma = work.join("with-local-norma");
    write(
        &with_local_norma.join("faber.toml"),
        "[package]\nname = \"local-norma-consumer\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\nlibrary_home = \"vendor\"\n",
    );
    write(
        &with_local_norma.join("vendor/norma/src/fs.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn marker() → int {\n    return 1\n}\n",
    );
    write(
        &with_local_norma.join("src/main.fab"),
        "import from \"norma:fs\" let fs\n\nmain {\n    print fs.marker()\n}\n",
    );
    let output = faber()
        .args(["check", "--no-diagnostics"])
        .arg(&with_local_norma)
        .current_dir(&*work)
        .output()
        .expect("check package using local Norma override");
    assert!(
        output.status.success(),
        "configured norma/ must take precedence over embedded Norma: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(feature = "hir-faber")]
#[test]
fn convert_resolves_norma_console_import_and_rechecks_output() {
    let work = TempDir::new("faber-libhome-convert-norma", "wiring");
    let source = work.join("main.fab");
    let original = concat!(
        "+++\nlocale = \"en\"\n+++\n",
        "import from \"norma:console\" const print\n\n",
        "main {\n",
        "    print(\"hello\")\n",
        "}\n",
    );
    write(&source, original);

    for locale in ["la", "zh-Hans"] {
        let output = faber()
            .args(["convert", "--to", locale, "--stdout"])
            .arg(&source)
            .current_dir(&*work)
            .output()
            .expect("run faber convert");
        assert!(
            output.status.success(),
            "converting a norma:console import to {locale} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let converted = String::from_utf8(output.stdout).expect("UTF-8 conversion output");
        assert!(
            converted.contains(match locale {
                "la" => "importa ex \"norma:console\" sit { print }",
                "zh-Hans" => "导入 取自 \"norma:console\" 设 { print }",
                _ => unreachable!("only the target locales above are tested"),
            }),
            "conversion to {locale} must retain the built-in import:\n{converted}"
        );
        assert_eq!(fs::read_to_string(&source).expect("read source"), original);

        let converted_path = work.join(format!("converted-{locale}.fab"));
        write(&converted_path, &converted);
        let checked = faber()
            .args(["check", "--no-diagnostics"])
            .arg(&converted_path)
            .current_dir(&*work)
            .output()
            .expect("check converted file");
        assert!(
            checked.status.success(),
            "converted norma:console source in {locale} must re-check:\n{}",
            String::from_utf8_lossy(&checked.stderr)
        );
    }
}

#[cfg(feature = "hir-faber")]
#[test]
fn convert_resolves_input_manifest_library_home_and_rechecks_output() {
    let work = TempDir::new("faber-libhome-convert-manifest", "wiring");
    let source = package_with_provider_module(&work.join("pkg"), "vendor", "alpha", "one");

    let output = faber()
        .args(["convert", "--to", "la", "--stdout"])
        .arg(&source)
        .current_dir(&*work)
        .output()
        .expect("run faber convert");
    assert!(
        output.status.success(),
        "conversion ignored the input's [paths] library_home: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let converted = String::from_utf8(output.stdout).expect("UTF-8 conversion output");
    assert!(
        converted.contains("mylib:alpha"),
        "import was lost:\n{converted}"
    );

    let converted_path = source
        .parent()
        .expect("source directory")
        .join("converted.fab");
    write(&converted_path, &converted);
    let checked = faber()
        .args(["check", "--no-diagnostics"])
        .arg(&converted_path)
        .current_dir(&*work)
        .output()
        .expect("check converted file");
    assert!(
        checked.status.success(),
        "converted custom-provider source must re-check:\n{}",
        String::from_utf8_lossy(&checked.stderr)
    );
}

/// `faber format` over several inputs: each file is resolved through its own
/// package's `[paths] library_home`, not the first input's.
#[cfg(feature = "hir-faber")]
#[test]
fn format_gives_each_input_its_own_manifest_library_home() {
    let work = TempDir::new("faber-libhome-format-multi", "wiring");
    let first = package_with_provider_module(&work.join("first"), "vendor-a", "alpha", "one");
    let second = package_with_provider_module(&work.join("second"), "vendor-b", "beta", "two");

    let output = faber()
        .arg("format")
        .arg("--write")
        .arg(&first)
        .arg(&second)
        .output()
        .expect("run faber format");

    // Both packages provide the provider under a different name, so the run
    // only passes when each file walks to its own manifest: sharing the first
    // input's home refuses the second file with PKG001.
    assert!(
        output.status.success(),
        "stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
}

/// `faber format .` from a package subdirectory: the relative root must reach
/// the manifest above the working directory.
#[cfg(feature = "hir-faber")]
#[test]
fn format_relative_root_reaches_the_owning_manifest() {
    let work = TempDir::new("faber-libhome-format-relative", "wiring");
    let source = package_with_provider_module(&work.join("pkg"), "vendor", "alpha", "one");
    let subdir = source.parent().expect("src dir");

    let output = faber()
        .arg("format")
        .arg("--write")
        .arg(".")
        .current_dir(subdir)
        .output()
        .expect("run faber format");

    // A relative probe that is not absolutized walks ancestors that stop at
    // the empty path, so the manifest at the package root is never seen and
    // the import refuses with PKG001.
    assert!(
        output.status.success(),
        "stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
}

#[cfg(feature = "hir-faber")]
#[test]
fn refused_emit_does_not_materialize_embedded_runtime_but_convert_does() {
    let work = TempDir::new("faber-libhome-cache", "admission");
    let cache = work.join("cold-cache");
    let source = work.join("main.fab");
    write(
        &source,
        r#"+++
locale = "en"
+++
import from "norma:console" const print

main {
    print("hello")
}
"#,
    );

    let refused = faber()
        .args(["emit", "--target", "clif-jit"])
        .arg(&source)
        .env("XDG_CACHE_HOME", &cache)
        .current_dir(&*work)
        .output()
        .expect("run refused emit");
    assert!(!refused.status.success(), "clif-jit emit must be refused");
    assert!(
        !cache.exists()
            || fs::read_dir(&cache)
                .expect("cache listing")
                .next()
                .is_none(),
        "input admission refusal must not materialize the embedded table: {}",
        cache.display()
    );

    let converted = faber()
        .args(["convert", "--to", "la", "--stdout"])
        .arg(&source)
        .env("XDG_CACHE_HOME", &cache)
        .current_dir(&*work)
        .output()
        .expect("run library-using conversion");
    assert!(
        converted.status.success(),
        "conversion should resolve norma imports: {}",
        String::from_utf8_lossy(&converted.stderr)
    );
    let runtime_root = fs::read_dir(cache.join("faber"))
        .expect("runtime cache directory")
        .map(|entry| entry.expect("cache entry").path())
        .find(|path| path.join(".faber-runtime-complete").is_file())
        .expect("completed embedded runtime tree");
    assert!(
        runtime_root.join("lib/norma/src/console.fab").is_file(),
        "the command needing Norma must find the embedded library"
    );
}
